#!/usr/bin/env python3
"""The recorder: CmdStan's own answers, written down for the corpus oracle.

For each model: stanc emits C++, clang++ compiles it with tools/ref_driver.cpp
against the CmdStan tree (with -ffp-contract=off, matching CmdStan's own
build flags), both sides evaluate at the same deterministic unconstrained
points, and gradients are compared (relative 1e-10 pass threshold; measured
diffs are typically at or near bitwise).
lp must match exactly in policy terms: both sides use propto=false +
jacobian, so no propto constant is expected either.

CmdStan's values at EVERY point in verify_refs.POINTS are written to
docs/internal/artifacts/corpus-refs.json.gz, including the points CmdStan refuses (recorded
as a refusal, which stanli then has to reproduce) and the points where
stanli disagrees with them. What gets recorded is a property of CmdStan
alone; whether stanli matches it is a separate field, and never a reason
to leave a point out. The one exception is the write_array row, which is
recorded only where stanli already reproduces it -- stanli's write_array
is still incomplete for much of the corpus, and a reference nothing can
replay is a permanent red gate rather than an oracle.

Recording is a reviewed act: regenerating references to make a diff go
away defeats the whole oracle. See TESTING.md.

Usage: tools/verify_sample.py CMDSTAN_DIR PDB_DIR model1 model2 ...
       tools/verify_sample.py CMDSTAN_DIR PDB_DIR --from-refs [--jobs N]
       tools/verify_sample.py CMDSTAN_DIR PDB_DIR --output PATH model1 ...
       tools/verify_sample.py CMDSTAN_DIR --corpus NAME [--model M ...]

--corpus records one of the local corpora verify_refs.py --corpus replays.
Every point must be accepted by CmdStan, and strict corpora need the full
write_array row too; stanli is not run. Without --model it records the
models whose reference is missing or whose source or data changed, and
--from-refs records all of them.
"""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import math
import pathlib
import platform
import subprocess
import sys
import tempfile
import threading

from corpus_inventory import corpus_cases, source_digest
from cmdstan_ref import compile_cmd, driver_digest
import toolchain
# The deviation arithmetic and the reference format live in the replay
# script, not here, so a change to either cannot land in the recorder
# without landing in the CI gate.
import check_status
from check_status import accepted
from verify_refs import (CORPORA, POINTS, REFS_PATH, SCHEMA,
                         default_check_bin, fixture_models, load_refs,
                         model_files, pair_dev)

REPO = pathlib.Path(__file__).resolve().parent.parent
# Everything the recorded numbers depend on, by revision. Read from the
# checkouts themselves rather than from dev_setup.sh's pins: the pins say
# what should be there, and a reference has to say what was.
PINNED = {"cmdstan": REPO / "deps" / "cmdstan",
          "stan": REPO / "deps" / "stan",
          "math": REPO / "deps" / "math",
          "posteriordb": REPO / "deps" / "posteriordb"}
WRITE_LOCK = threading.Lock()


def head_sha(repo):
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def cmdstan_version(cs):
    for line in (cs / "makefile").read_text().splitlines():
        if line.startswith("CMDSTAN_VERSION"):
            return line.split(":=")[1].strip()
    return "unknown"


def provenance(cs, cxx="clang++"):
    """The revisions this run's numbers came out of."""
    p = {name: head_sha(path) for name, path in PINNED.items()}
    p.update(cmdstan=head_sha(cs), stan=head_sha(cs / "stan"),
             math=head_sha(cs / "stan/lib/stan_math"))
    p["cmdstan_version"] = cmdstan_version(cs)
    p["stanc3"] = pathlib.Path(f"{toolchain.PINNED_STANC}.src").read_text().strip()
    p["stanc_sha256"] = hashlib.sha256(toolchain.PINNED_STANC.read_bytes()).hexdigest()
    p["compiler"] = subprocess.run([cxx, "--version"], capture_output=True,
                                    text=True, check=True).stdout.splitlines()[0]
    version = p["compiler"].lower()
    p["compiler_family"] = ("clang" if "clang" in version else
                            "gcc" if "gcc" in version or "g++" in version else "unknown")
    p["reference_flags"] = "-O1 -ffp-contract=off; stanc default optimization"
    # The libm is part of the answer: transcendentals round differently
    # per platform, which is why the replay gate is 1e-9 and not 1e-10.
    p["platform"] = f"{platform.system()} {platform.machine()}"
    return p


def inside_support(lp_grad):
    """Is this lp_grad list from a point the model is defined at?

    A point outside a declared support prints a finite gradient next to an
    lp of -inf. Both engines agree on it and the density is never
    exercised, so it is a poor choice for the ONE point the scoreboard in
    docs/internal/artifacts/verification.json summarizes -- dogs_log's priors are uniform,
    and only its third point is in range. Every point is recorded either
    way; this only picks the primary one.
    """
    try:
        return bool(lp_grad) and math.isfinite(float(lp_grad[0]))
    except (IndexError, ValueError):
        return False


def write_results(results):
    """Merge into the machine-readable record the corpus scoreboard reads.

    One entry per model, describing the PRIMARY point only -- the point
    the old single-point recorder would have chosen. docs/corpus-status.md
    and the README counts derived from it have always meant "at the shared
    deterministic point", and the three-point references do not change
    what that sentence says. The per-point detail lives in the reference
    file, and the replay is what reports it.
    """
    out = REPO / "docs" / "internal" / "artifacts" / "verification.json"
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(results)
    out.write_text(json.dumps(prev, indent=1, sort_keys=True) + "\n")


def write_refs(refs, recorded, fresh=False, path=None, drop=()):
    """Merge the raw CmdStan values into the committed reference file.

    tools/verify_refs.py replays these without CmdStan installed, which is
    what lets CI run the differential corpus check on every push. New values
    are stored as the exact %.17g strings ref_driver printed. Imported JSON
    floats remain unchanged; both representations round-trip bitwise.

    A merge into a file recorded against different revisions is refused:
    legacy entries inherit the file-level provenance, and stamping this
    run's revisions onto values another CmdStan produced would make the
    file say something false about the models this run did not touch.
    Explicit per-model overrides preserve independently imported rigs.
    A --from-refs run (fresh) re-records every model, so its first write
    under drift replaces the file instead.
    """
    path = REFS_PATH if path is None else path
    blob = {"schema": SCHEMA, "recorded": recorded, "models": {}}
    if path.exists():
        prev = json.loads(gzip.decompress(path.read_bytes()))
        if prev.get("schema") == SCHEMA:
            drift = [k for k, v in recorded.items()
                     if prev["recorded"].get(k) != v]
            if drift and fresh:
                prev["models"] = {}
            if drift and set(prev["models"]) - set(refs):
                raise SystemExit(
                    f"{path} was recorded against a "
                    f"different {', '.join(drift)}; re-record every model "
                    f"(--from-refs) rather than mixing two rigs in one "
                    f"file.")
            blob["models"] = prev["models"]
    # Per-model overrides are authoritative for values imported from another
    # recording rig. Never stamp the default rig over those retained values.
    blob["models"].update({name: {**entry, "recorded": entry.get("recorded", recorded)}
                           for name, entry in refs.items()})
    for name in drop:
        blob["models"].pop(name, None)
    text = json.dumps(blob, indent=0, sort_keys=True).encode()
    path.write_bytes(gzip.compress(text, mtime=0))


def build_ref(cs, work, model, stan, cxx="clang++"):
    """Compile ref_driver against this model. (exe, error).

    Cache identity includes source, driver, compiler, and dependency pins.
    Compiling the corpus dominates recording time, but reusing an executable
    from another source or rig would falsify the reference provenance.
    """
    identity = {"source": source_digest(stan),
                "driver": driver_digest(REPO / "tools/ref_driver.cpp"),
                "rig": provenance(cs, cxx)}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    exe = work / f"{model}_{key}_ref"
    if exe.exists():
        return exe, None
    hpp = work / f"{model}.hpp"
    stanc = subprocess.run([str(toolchain.PINNED_STANC), str(stan),
                            f"--o={hpp}"], capture_output=True, text=True)
    if stanc.returncode != 0:
        return None, f"stanc: {stanc.stderr.strip().splitlines()[-1][:120]}"
    # ODE models pull in CVODES; CmdStan ships it prebuilt.
    tmp_exe = work / f"{model}_ref.part"
    cmd = compile_cmd(cs, hpp, REPO / "tools/ref_driver.cpp", tmp_exe)
    cmd[0] = cxx
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr.strip().splitlines()[-1][:120]
    tmp_exe.rename(exe)  # only a complete binary lands in the cache
    return exe, None


def _check_driver_crash(label, proc, status, point):
    if status.torn:
        raise RuntimeError(f"{label} wrote torn status output at point {point}")
    if status.compile and status.compile.get("ok") is False:
        return
    if point not in status.points and getattr(proc, "returncode", 0) != 0:
        raise RuntimeError(
            f"{label} exited with code {proc.returncode} at point {point} "
            "without writing a point status record"
        )


def evaluate(exe, check_bin, stan, dj, point, timeout=600):
    """Both engines at one point. (ref lp_grad, ref wa, got lp_grad, got wa)."""
    ref_proc, ref_status = check_status.run_check(
        [str(exe), str(dj), "--point", str(point)], timeout=timeout)
    _check_driver_crash("CmdStan reference", ref_proc, ref_status, point)
    got_proc, got_status = check_status.run_check(
        [str(check_bin), str(stan), str(dj), "--point", str(point),
         "--wa-values"], timeout=timeout, cwd=REPO)
    _check_driver_crash("stanli_check", got_proc, got_status, point)
    return (ref_status.point_lp_grad(point), ref_status.point_wa(point),
            got_status.point_lp_grad(point), got_status.point_wa(point))


def compare(ref, got):
    """(status, max_rel, max_ulp, n) for one point's two lp_grad lists."""
    rv = [float(x) for x in ref]
    gv = [float(x) for x in got]
    if len(rv) != len(gv):
        return ("SHAPE_FAIL", None, 0, len(rv))
    worst, worst_ulp = 0.0, 0
    for a, b in zip(rv, gv):
        rel, ulp = pair_dev(a, b)
        worst = max(worst, rel)
        worst_ulp = max(worst_ulp, ulp)
    if not math.isfinite(worst):
        # One side nonfinite where the other is not. There is no gate
        # above infinity, so the point is recorded with no deviation at
        # all and verify_refs holds it to the clean threshold, where it
        # fails until it is fixed.
        finite_ulp = worst_ulp if math.isfinite(worst_ulp) else None
        return ("MISMATCH", None, finite_ulp, len(rv))
    return ("VERIFIED" if worst < 1e-10 else "MISMATCH", worst, worst_ulp,
            len(rv))


def _wa_csv_pair(wa):
    """(names_csv, values_list) from either (list[str], list[str]) or None."""
    if not wa:
        return None
    names = wa[0] if isinstance(wa[0], str) else ",".join(wa[0])
    return (names, list(wa[1]))


def record_wa(_stan, point_entry, ref_wa, got_wa):
    """CmdStan's write_array row, when stanli reproduces it. Returns a note.

    Both drivers start Stan's RNG stream from the same seed and chain, so RNG
    values are part of the oracle too. A generated quantities block is not
    required -- the parameter columns are the row too, and the order they
    come out in is exactly what a transposed array of matrices got wrong while
    every gradient stayed right.
    """
    wa, got_wa = _wa_csv_pair(ref_wa), _wa_csv_pair(got_wa)
    if not wa:
        return ""
    if not got_wa:
        return "; WA not recorded (stanli produced none)"
    if wa[0] != got_wa[0]:
        return "; WA not recorded (column names differ)"
    if len(wa[1]) != len(got_wa[1]):
        return "; WA not recorded (widths differ)"
    worst = 0.0
    for a, b in zip(map(float, wa[1]), map(float, got_wa[1])):
        worst = max(worst, pair_dev(a, b)[0])
    if not worst < 1e-9:
        return f"; WA not recorded (rel {worst:.2e})"
    point_entry["wa"] = {"names": wa[0], "values": wa[1]}
    return f"; WA {len(wa[1])} values recorded (max rel {worst:.2e})"


def strict_outputs(model, point, ref_lp_grad, ref_wa):
    """Require a complete finite CmdStan oracle independently of Stanli."""
    wa = _wa_csv_pair(ref_wa)
    if not accepted(ref_lp_grad) or wa is None:
        raise ValueError(f"Incomplete CmdStan outputs: {model} point {point}")
    names = wa[0].split(",") if wa[0] else []
    if len(names) != len(wa[1]) or len(names) != len(set(names)):
        raise ValueError(f"Invalid CmdStan output shape/names: {model} point {point}")
    if not all(math.isfinite(float(v)) for v in ref_lp_grad + wa[1]):
        raise ValueError(f"Nonfinite CmdStan outputs: {model} point {point}")
    return {"names": wa[0], "values": wa[1]}


def record_model(model, stan, dj, exe, check_bin, strict=False):
    """Every point of one model. (entry, result, lines).

    `entry` is the reference file's record for the model, `result` the
    scoreboard row for its primary point, `lines` what to print.
    """
    points, lines, primary, fallback = {}, [], None, None
    for point in POINTS:
        try:
            ref, ref_wa, got, got_wa = evaluate(exe, check_bin, stan, dj,
                                                point)
        except subprocess.TimeoutExpired:
            lines.append(f"  point {point}: TIMEOUT, not recorded")
            continue
        full_wa = strict_outputs(model, point, ref, ref_wa) if strict else None
        ref_ok, got_ok = accepted(ref), accepted(got)
        if not ref_ok:
            # CmdStan refuses the point. Recorded as a refusal rather than
            # skipped: both engines refusing is agreement, and the replay
            # can hold stanli to it. Only stanli accepting it is news.
            status = "REJECTED_BOTH" if not got_ok else "STANLI_ONLY"
            points[str(point)] = {"status": status}
            lines.append(f"  point {point}: {status}"
                         + ("  (CmdStan rejects it and stanli does not)"
                            if got_ok else ""))
            continue
        entry = {"values": list(ref)}
        if full_wa is not None:
            entry["wa"] = full_wa
        points[str(point)] = entry
        if not got_ok:
            entry["status"] = "CMDSTAN_ONLY"
            entry["max_rel"] = None
            lines.append(f"  point {point}: CMDSTAN_ONLY, {len(ref)} "
                         f"values recorded; stanli refuses this point")
            continue
        status, worst, worst_ulp, n = compare(ref, got)
        entry["status"] = status
        entry["max_rel"] = worst
        entry["max_ulp"] = (worst_ulp if worst_ulp is None
                            or math.isfinite(worst_ulp) else None)
        note = record_wa(stan, entry, ref_wa, got_wa)
        shown = "no finite deviation" if worst is None else f"{worst:.2e}"
        shown_ulp = "inf" if entry["max_ulp"] is None else str(entry["max_ulp"])
        lines.append(f"  point {point}: {status}, max rel diff {shown} "
                     f"({shown_ulp} ulp) over lp + {n - 1} grads{note}")
        if status == "SHAPE_FAIL":
            continue
        # The primary point: the first one both engines accept and put
        # inside the support, exactly the point the single-point recorder
        # would have stopped at. It is what docs/internal/artifacts/verification.json
        # summarizes, so the scoreboard means what it always meant.
        if primary is None and inside_support(ref) and inside_support(got):
            primary = point
        if fallback is None:
            fallback = point
    if primary is None:
        primary = fallback
    if primary is None:
        # CmdStan may have valid answers even when Stanli rejects every
        # point. Preserve that disagreement in the scoreboard as well.
        primary = next((int(p) for p, pt in points.items() if "values" in pt), None)
    if primary is None:
        result = {"status": "REJECTED_BOTH", "max_rel": 0.0, "max_ulp": 0,
                  "n_values": 0, "point": POINTS[0]}
        return {"points": points}, result, lines
    pt = points[str(primary)]
    result = {"status": pt["status"], "max_rel": pt["max_rel"],
              "max_ulp": pt.get("max_ulp", 0), "n_values": len(pt["values"]),
              "point": primary}
    return {"primary": primary, "points": points}, result, lines


def one(model, cs, pdb, work, cases, check_bin, cxx="clang++"):
    """(model, entry, result, lines) for one model, or entry None if it
    could not be built."""
    case = cases[model]
    stan, dj = model_files(model, {"data": case.metadata.get("data_name")}, pdb, work)
    exe, why = build_ref(cs, work, model, stan, cxx)
    if exe is None:
        return (model, None, None, [f"BUILD_FAIL {model}: {why}"])
    entry, result, lines = record_model(model, stan, dj, exe, check_bin,
                                         strict=case.metadata.get("sampling_smoke", False))
    entry.update(source_sha256=source_digest(stan), data_sha256=source_digest(dj))
    if case.collection == "posteriordb":
        entry["data"] = case.metadata["data_name"]
    if case.metadata.get("sampling_smoke"):
        entry["strict"] = True
        # Strict fixtures retain full output references even if Stanli fails.
        # A recording must never turn its failure into missing coverage.
        if set(entry["points"]) != {str(p) for p in POINTS}:
            raise ValueError(f"Incomplete reference points: {model}")
        info = subprocess.run([str(toolchain.PINNED_STANC), "--info", str(stan)],
                              capture_output=True, text=True, check=True)
        parameters = json.loads(info.stdout)["parameters"]
        entry["parameter_names"] = [name for name in entry["points"]["0"]["wa"]["names"].split(",")
                                    if name.split(".")[0] in parameters]
    return (model, entry, result, lines)


def record_local(model, stan, dj, exe, strict, allow_rejects=False):
    """One local corpus entry, from CmdStan alone."""
    points = {}
    for point in POINTS:
        proc, ref_status = check_status.run_check(
            [str(exe), str(dj), "--point", str(point)], timeout=600)
        ref = ref_status.point_lp_grad(point)
        wa = _wa_csv_pair(ref_status.point_wa(point))
        if strict:
            points[str(point)] = {"values": list(ref or []), "wa": strict_outputs(
                model, point, ref, wa)}
            continue
        if not accepted(ref):
            if not allow_rejects:
                raise ValueError(f"CmdStan rejects {model} at point {point}")
            if proc.returncode != 0 or ref_status.torn:
                raise RuntimeError(
                    f"CmdStan driver failed for {model} at point {point}: "
                    f"rc={proc.returncode} torn={ref_status.torn}")
            rec = ref_status.points.get(point)
            raw_err = rec.get("error") if isinstance(rec, dict) else None
            err_cls = raw_err.strip() if isinstance(raw_err, str) else ""
            if not isinstance(rec, dict) or rec.get("ok") is not False or not err_cls:
                raise RuntimeError(
                    f"CmdStan rejection missing explicit error class for {model} "
                    f"at point {point}: {rec!r}")
            msg = str(rec.get("message", "")).replace(str(REPO) + "/", "")
            points[str(point)] = {
                "error": err_cls,
                "message": msg,
            }
            continue
        points[str(point)] = {"values": list(ref)}
        if wa:
            points[str(point)]["wa"] = {"names": wa[0], "values": wa[1]}
    return {"source_sha256": source_digest(stan),
            "data_sha256": source_digest(dj), "points": points}


def record_corpus(cs, name, wanted, everything, work, jobs, cxx):
    corpus = CORPORA[name]
    if corpus.refs == REFS_PATH:
        raise SystemExit(f"the {name} models are corpus models; record them "
                         "by name without --corpus")
    refs = load_refs(corpus.refs)[0] if corpus.refs.exists() else {}
    models = (corpus.models(work) if corpus.models
              else fixture_models(sorted(set(refs) | set(wanted)))(work))
    unknown = sorted(set(wanted) - set(models))
    if unknown:
        raise SystemExit(f"not in the {name} corpus: " + " ".join(unknown))

    def current(model):
        source, data = models[model][:2]
        ref = refs.get(model, {})
        return (ref.get("source_sha256") == source_digest(source)
                and ref.get("data_sha256") == source_digest(data))

    todo = wanted or [m for m in sorted(models) if everything or not current(m)]
    for model in todo:
        source, _, _, *manifest = models[model]
        if manifest and source_digest(source) != manifest[0]:
            raise SystemExit(f"{source} disagrees with its manifest; rerun "
                             "the signature generators")

    def one(model):
        source, data = models[model][:2]
        exe, why = build_ref(cs, work, model, source, cxx)
        if exe is None:
            raise SystemExit(f"BUILD_FAIL {model}: {why}")
        entry = record_local(model, source, data, exe, corpus.strict,
                             allow_rejects=corpus.allow_rejects)
        print(f"recorded {model}", flush=True)
        return model, entry

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        entries = dict(pool.map(one, todo))
    stale = [] if wanted else sorted(set(refs) - set(models))
    write_refs(entries, provenance(cs, cxx), fresh=everything,
               path=corpus.refs, drop=stale)
    print(f"recorded {len(entries)} {name} models into {corpus.refs}; replay "
          f"with tools/verify_refs.py --corpus {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmdstan", type=pathlib.Path)
    ap.add_argument("pdb", type=pathlib.Path, nargs="?")
    ap.add_argument("models", nargs="*")
    ap.add_argument("--corpus", choices=sorted(CORPORA),
                    help="record a local corpus's archive instead")
    ap.add_argument("--model", action="append", default=[],
                    help="with --corpus, record only this model")
    ap.add_argument("--from-refs", action="store_true",
                    help="record every model already in the output reference file")
    ap.add_argument("--output", type=pathlib.Path, default=REFS_PATH,
                    help="reference destination; an alternate file leaves the "
                         "primary reference and scoreboard unchanged")
    ap.add_argument("--cxx", default="clang++", help="CmdStan C++ compiler")
    ap.add_argument("--jobs", type=int, default=1,
                    help="models recorded in parallel; the CmdStan "
                         "compiles are the wall time")
    ap.add_argument("--work", type=pathlib.Path,
                    help="reusable directory for the compiled reference "
                         "binaries (default: a fresh temporary one)")
    args = ap.parse_intermixed_args()

    cs = args.cmdstan
    try:
        toolchain.require_pinned_toolchain(cs.resolve(), toolchain.PINNED_STANC)
    except ValueError as exc:
        ap.error(str(exc))
    work = args.work or pathlib.Path(
        tempfile.mkdtemp(prefix="stanli_verify_"))
    work.mkdir(parents=True, exist_ok=True)
    if args.corpus:
        if args.pdb or args.models:
            ap.error("--corpus takes models with --model")
        return record_corpus(cs.resolve(), args.corpus, args.model,
                             args.from_refs, work, args.jobs, args.cxx)
    if args.pdb is None:
        ap.error("the posteriordb checkout is required without --corpus")
    pdb = args.pdb / "posterior_database"
    models = list(args.models)
    if args.from_refs:
        models += sorted(load_refs(args.output)[0])
    models = list(dict.fromkeys(models))
    if not models:
        ap.error("name at least one model, or pass --from-refs")
    check_bin = default_check_bin()
    recorded = provenance(cs, args.cxx)
    print(f"recording against CmdStan {recorded['cmdstan_version']} "
          f"({recorded['cmdstan'][:12]}), math {recorded['math'][:12]}, "
          f"on {recorded['platform']}")

    cases = corpus_cases(pdb, include_language=True)
    missing = sorted(set(models) - set(cases))
    if missing:
        ap.error("unknown corpus models: " + " ".join(missing))

    n_pass = 0
    incomplete = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futs = [pool.submit(one, m, cs, pdb, work, cases, check_bin, args.cxx)
                for m in models]
        for fut in concurrent.futures.as_completed(futs):
            model, entry, result, lines = fut.result()
            if entry is None:
                incomplete.append(model)
                print(lines[0])
                continue
            if len(entry["points"]) < len(POINTS):
                incomplete.append(model)
            statuses = {p.get("status") for p in entry["points"].values()}
            print(f"{model}: " + " ".join(sorted(s for s in statuses if s)))
            print("\n".join(lines))
            n_pass += result["status"] == "VERIFIED"
            # Incremental, under a lock: a later hang keeps the rest, and
            # two workers must not read-modify-write the same file.
            with WRITE_LOCK:
                write_refs({model: entry}, recorded, fresh=args.from_refs,
                           path=args.output)
                if args.output.resolve() == REFS_PATH.resolve():
                    write_results({model: result})

    if incomplete:
        print(f"\n{n_pass}/{len(models)} models verified against CmdStan; "
              f"incomplete recordings: {', '.join(incomplete)}")
        sys.exit(1)
    print(f"\n{n_pass}/{len(models)} models verified against CmdStan at "
          f"their primary point, all {len(POINTS)} points recorded")


if __name__ == "__main__":
    main()
