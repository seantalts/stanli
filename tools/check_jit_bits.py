#!/usr/bin/env python3
"""Check that the JIT and the interpreter give the same bits on the corpus.

A runner switches from the interpreter to compiled code at a point that can
depend on timing, so the two must agree exactly. For each corpus model this
runs stanli_check at five points with write_array values twice, once with
STANLI_JIT_FORCE=1 (every program compiles before its first run) and once
with STANLI_DISABLE_JIT=1, and compares the output text: lp, the gradient
and the write_array values, each printed with 17 significant digits, and the
error messages. NaN prints without its sign, which is the one documented
difference ("Known differences" in runtime/src/jit_veclift.hpp).

Both runs must exit with 0, and the forced run (with STANLI_JIT_STATS=1)
must have compiled every program that it ran: at least one compiled, none
fell back to the interpreter and none ran interpreted. A case that cannot
meet this is named in check_jit_bits_expected.json, under "rejected" with
the text that stanli_check prints after COMPILE_FAIL (both runs must exit
with that text). A listed case that no longer fails that way fails the
check too, so the list cannot go stale.

On Linux the runs of one model share one CPU: on a CPU with performance and
efficiency cores, a process that starts on the other kind of core can take
other BLAS and Eigen blocking and round differently, whichever path runs
(test_blas_determinism shows the same). The pinning goes through
`taskset -c CPU`, so the runs are unpinned where taskset is missing. It is
not a preexec_fn: the worker threads start processes concurrently, and a
preexec_fn makes Python fork and run Python code in the child, which can
deadlock on a lock that another thread held at the fork.

    tools/check_jit_bits.py --check STANLI_CHECK [--pdb deps/posteriordb]
                            [--models a,b] [--shard I/N] [--jobs N]
                            [--batch] [--no-fixtures]

The corpus is corpus_inventory's: posteriordb when --pdb holds a checkout,
and the local collections under tests/ always. The MIR fixtures under
tests/fixtures join it as fixtures/NAME (the programs that test_lower and
the verify_refs fixtures corpus compile), each with its own data file, the
data of the _o0 fixture it was inlined from, or empty data.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import types

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import check_batch  # noqa: E402
import check_status  # noqa: E402
from corpus_inventory import corpus_cases, materialize_data  # noqa: E402
from stan_source import blocks, strip_comments  # noqa: E402

FIXTURES = REPO / "tests" / "fixtures"
EMPTY_DATA = REPO / "tests" / "function_coverage" / "empty.json"
EXPECTED = pathlib.Path(__file__).with_name("check_jit_bits_expected.json")


class FixtureCase:
    """A MIR fixture: stanli_check reads the .mir, not the Stan source."""

    def __init__(self, mir):
        self.name = "fixtures/" + mir.stem
        self.mir = mir
        stan = mir.with_suffix(".stan")
        self.source = stan if stan.exists() else mir
        self.data = fixture_data(mir)


def fixture_data(mir):
    stem, names = mir.stem, [mir.stem]
    for suffix in ("_inline_o0", "_inline", "_o1", "_o0"):
        if stem.endswith(suffix):
            names += [stem[:-len(suffix)] + "_o0", stem[:-len(suffix)]]
    for name in names:
        if (FIXTURES / f"{name}.json").exists():
            return FIXTURES / f"{name}.json"
    return None


def needs_inline_data(mir):
    """True when `mir` has no sibling .json and its .stan declares a non-empty
    data block (without #include), i.e. a C++ inline-DataMap unit-test fixture."""
    stan = mir.with_suffix(".stan")
    if not stan.exists():
        return False
    stripped = strip_comments(stan.read_text())
    if "#include" in stripped:
        return False
    return bool(blocks(stripped).get("data", "").strip())


def _is_empty_json(path):
    try:
        return json.loads(path.read_text()) == {}
    except (OSError, ValueError):
        return False


def fixture_cases():
    """(runnable_cases_dict, skipped_inline_data_count)."""
    cases, skipped = {}, 0
    for mir in sorted(FIXTURES.glob("*.mir")):
        data = fixture_data(mir)
        if (data is None or _is_empty_json(data)) and needs_inline_data(mir):
            skipped += 1
            continue
        case = FixtureCase(mir)
        case.data = data if data is not None else EMPTY_DATA
        cases[case.name] = case
    return cases, skipped


def check_skipped_inline_allowlist(expected):
    """Fail loudly if any skipped inline-data MIR fixture is neither
    referenced by a C++/Python test nor listed in skipped_inline_allowlist,
    or if an allowlist entry is stale."""
    skipped = []
    for mir in sorted(FIXTURES.glob("*.mir")):
        data = fixture_data(mir)
        if (data is None or _is_empty_json(data)) and needs_inline_data(mir):
            skipped.append(mir.stem)
    corpus_text = "\n".join(
        p.read_text(errors="ignore")
        for base in (REPO / "tests", REPO / "tools")
        for p in base.glob("*.cpp")
    ) + "\n" + "\n".join(
        p.read_text(errors="ignore")
        for base in (REPO / "tests", REPO / "tools")
        for p in base.glob("*.hpp")
    ) + "\n" + "\n".join(
        p.read_text(errors="ignore")
        for base in (REPO / "tests", REPO / "tools")
        for p in base.glob("*.py")
        if p.name != "check_jit_bits.py"
    )
    unreferenced = {s for s in skipped if s not in corpus_text}
    allowed = set(expected.get("skipped_inline_allowlist", []))
    unexpected = sorted(unreferenced - allowed)
    if unexpected:
        return (
            "unreferenced skipped inline-data MIR fixtures (wire them, delete "
            "them, or record in skipped_inline_allowlist): "
            + ", ".join(unexpected)
        )
    stale = sorted(allowed - unreferenced)
    if stale:
        return (
            "stale skipped_inline_allowlist entries (now referenced, populated, "
            "or deleted): " + ", ".join(stale)
        )
    return None


POINTS = "0,1,2,3,4"
SWITCHES = ("STANLI_DISABLE_JIT", "STANLI_JIT_FORCE", "STANLI_JIT_STATS",
            "STANLI_JIT_SYNC")
SUMMARY = re.compile(r"stanli_jit summary: compiled=(\d+) fallback=(\d+) "
                     r"jit_runs=(\d+) interp_runs=(\d+)")
FALLBACK = re.compile(r"stanli_jit: stanlir island fallback=(\w+)")
TIMEOUT = 900


def pinned(argv, cpu):
    """argv run on CPU `cpu` through taskset, or argv itself when cpu is
    None or there is no taskset."""
    taskset = shutil.which("taskset") if cpu is not None else None
    return argv if taskset is None else [taskset, "-c", str(cpu)] + argv


def run(check, case, data, env, cpu):
    base = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    base["STAN_NUM_THREADS"] = "1"
    argv = [check, str(case.source), str(data), "--points", POINTS,
            "--wa-values"]
    if isinstance(case, FixtureCase):
        argv += ["--mir", str(case.mir)]
    try:
        return check_status.run_check(
            pinned(argv, cpu), timeout=TIMEOUT, env={**base, **env})
    except subprocess.TimeoutExpired:
        return None


def _normalize_status(status):
    """Normalize NaN signs in JSONL records for JIT-vs-interpreter diff."""
    def norm_val(s):
        return "nan" if s in ("-nan", "nan", "NaN", "-NaN") else s

    points = {}
    for k, rec in sorted(status.points.items()):
        r = dict(rec)
        if "lp_grad" in r:
            r["lp_grad"] = [norm_val(x) for x in r["lp_grad"]]
        if "wa" in r:
            r["wa"] = {"names": r["wa"]["names"],
                       "values": [norm_val(x) for x in r["wa"]["values"]]}
        points[k] = r
    return {"compile": status.compile, "points": points, "torn": status.torn}


def _worker_env():
    base = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    base["STAN_NUM_THREADS"] = "1"
    return base


def _batch_payload(case, data):
    return {
        "id": case.name,
        "model": str(case.source),
        "data": str(data),
        "mir": str(case.mir) if isinstance(case, FixtureCase) else "",
        "points": [int(x) for x in POINTS.split(",")],
        "wa_values": True,
        "jit_bits": True,
    }


def parse_shard(spec):
    """Parse a 0-based shard spec "I/N" (empty means all cases)."""
    if not spec:
        return 0, 1
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"bad --shard {spec!r}; expected I/N (0-based)")
    index, count = (int(x) for x in parts)
    if count < 1 or not (0 <= index < count):
        raise ValueError(f"bad --shard {spec!r}; expected 0 <= I < N")
    return index, count


def compare_pair(case, expected, jit, jit_status, interp, interp_status):
    """Compare forced-JIT and interpreter results for one case."""
    at = case.name
    jit_norm = _normalize_status(jit_status)
    interp_norm = _normalize_status(interp_status)
    if (jit.returncode != interp.returncode or jit.stdout != interp.stdout
            or jit_norm != interp_norm):
        if jit.stdout != interp.stdout:
            a, b = jit.stdout.splitlines(), interp.stdout.splitlines()
            first = next((i for i in range(min(len(a), len(b)))
                          if a[i] != b[i]), min(len(a), len(b)))
            show = lambda ls: ls[first][:160] if first < len(ls) else "-"
            return [f"{at}: the JIT and the interpreter differ on stdout "
                    f"(exit {jit.returncode} vs {interp.returncode}), line "
                    f"{first + 1}:\n  jit:    {show(a)}\n  interp: {show(b)}"]
        return [f"{at}: the JIT and the interpreter differ "
                f"(exit {jit.returncode} vs {interp.returncode}):\n"
                f"  jit:    {json.dumps(jit_norm, sort_keys=True)[:320]}\n"
                f"  interp: {json.dumps(interp_norm, sort_keys=True)[:320]}"]
    if interp.returncode < 0:
        return [f"{at}: killed by signal {-interp.returncode}"]
    if interp_status.torn or jit_status.torn:
        return [f"{at}: torn status record (exit {interp.returncode})"]
    rejected = expected["rejected"].get(case.name)
    compile_rec = interp_status.compile or {}
    fail_msg = (compile_rec.get("message", "").split("\n")[0]
                if compile_rec.get("ok") is False else None)
    if rejected is not None:
        if interp.returncode == 0 or fail_msg != rejected:
            got = fail_msg if fail_msg is not None else f"exit {interp.returncode}"
            return [f"{at}: expected COMPILE_FAIL {rejected!r}, got {got!r}; "
                    "update check_jit_bits_expected.json"]
        return []
    if interp.returncode != 0:
        why = fail_msg if fail_msg is not None else (
            interp.stderr.strip()[-160:] or "-")
        return [f"{at}: exit {interp.returncode}: {why}"]
    if not (interp_status.compile or {}).get("ok") or not interp_status.points:
        return [f"{at}: empty or torn status record on exit 0"]
    problems = []
    stats = SUMMARY.search(jit.stderr)
    if not stats:
        return [f"{at}: the forced run printed no JIT summary"]
    compiled, fallbacks, jit_runs, interp_runs = (int(x) for x in stats.groups())
    reasons = sorted(set(FALLBACK.findall(jit.stderr)))
    if compiled == 0:
        problems.append(f"{at}: nothing compiled, so nothing was compared")
    if jit_runs <= 0:
        problems.append(f"{at}: jit_runs={jit_runs}, so no native runs executed")
    if fallbacks:
        problems.append(f"{at}: {fallbacks} programs fell back to the "
                        f"interpreter ({', '.join(reasons)})")
    if interp_runs:
        problems.append(f"{at}: {interp_runs} runs were interpreted")
    return problems


def check_case(check, case, data, expected, cpu):
    """The problems of one case (empty: none)."""
    jit_res = run(check, case, data,
                  {"STANLI_JIT_FORCE": "1", "STANLI_JIT_STATS": "1"}, cpu)
    interp_res = run(check, case, data, {"STANLI_DISABLE_JIT": "1"}, cpu)
    if jit_res is None or interp_res is None:
        return [f"{case.name}: timeout"]
    jit, jit_status = jit_res
    interp, interp_status = interp_res
    return compare_pair(case, expected, jit, jit_status, interp, interp_status)


def check_case_batch(worker, case, data, expected):
    """Run one case through a persistent `stanli_check --batch` worker."""
    resp, err_kind, detail = worker.request(_batch_payload(case, data),
                                            timeout=TIMEOUT)
    if err_kind == "timeout":
        return [f"{case.name}: timeout"]
    if err_kind is not None:
        return [f"{case.name}: {detail}"]
    jit_raw = resp.get("jit")
    interp_raw = resp.get("interp")
    if not isinstance(jit_raw, dict) or not isinstance(interp_raw, dict):
        worker.close()
        return [f"{case.name}: malformed batch response"]
    jit = types.SimpleNamespace(
        returncode=jit_raw["returncode"],
        stdout=jit_raw["stdout"],
        stderr=jit_raw["stderr"],
    )
    interp = types.SimpleNamespace(
        returncode=interp_raw["returncode"],
        stdout=interp_raw["stdout"],
        stderr=interp_raw["stderr"],
    )
    jit_status = check_batch.status_from_text(jit_raw.get("status_jsonl", ""))
    interp_status = check_batch.status_from_text(
        interp_raw.get("status_jsonl", ""))
    return compare_pair(case, expected, jit, jit_status, interp, interp_status)


def worker_cpu(cpus, shard_idx, n_workers, worker_idx):
    """Map (shard, worker) to a pinned CPU without colliding across shards."""
    if not cpus:
        return None
    return cpus[(shard_idx * max(1, n_workers) + worker_idx) % len(cpus)]


def check_model(check, case, expected, tmp, cpu):
    data = case.data if isinstance(case, FixtureCase) else \
        materialize_data(case, tmp)
    return check_case(check, case, data, expected, cpu)


def check_model_batch(workers, case, expected, tmp):
    data = case.data if isinstance(case, FixtureCase) else \
        materialize_data(case, tmp)
    worker = workers.get()
    try:
        return check_case_batch(worker, case, data, expected)
    finally:
        workers.put(worker)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", required=True)
    ap.add_argument("--pdb", default=str(REPO / "deps" / "posteriordb"))
    ap.add_argument("--models", default="")
    ap.add_argument("--shard", default="",
                    help="0-based I/N: check cases whose sorted index is I mod N")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--batch", action="store_true",
                    help="reuse persistent stanli_check --batch worker(s)")
    ap.add_argument("--no-fixtures", action="store_true",
                    help="leave out the MIR fixtures of tests/fixtures")
    a = ap.parse_args()
    try:
        i, n = parse_shard(a.shard)
    except ValueError as exc:
        sys.exit(str(exc))
    cases = corpus_cases(a.pdb, "all")
    fixtures, skipped_inline = fixture_cases()
    if not a.no_fixtures:
        cases.update(fixtures)
    if a.models:
        wanted = a.models.split(",")
        missing = [m for m in wanted if m not in cases]
        if missing:
            sys.exit(f"unknown models: {missing}")
        cases = {m: cases[m] for m in wanted}
    expected = json.loads(EXPECTED.read_text())
    unknown = sorted(k for k in expected["rejected"]
                     if k.startswith("fixtures/") and k not in fixtures)
    if unknown:
        sys.exit(f"check_jit_bits_expected.json names no fixture {unknown}")
    if not a.no_fixtures and not a.models:
        skip_err = check_skipped_inline_allowlist(expected)
        if skip_err:
            sys.exit(skip_err)
    names = sorted(cases)[i::n]
    if not names:
        sys.exit(f"check_jit_bits: empty model selection (shard={a.shard})")
    cpus = (sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_setaffinity") else [None])
    with tempfile.TemporaryDirectory() as tmp:
        if a.batch:
            n_workers = max(1, min(a.jobs, len(names) or 1))
            env = _worker_env()
            pool_workers = [
                check_batch.BatchWorker(
                    pinned([a.check, "--batch"],
                           worker_cpu(cpus, i, n_workers, w)),
                    env=env)
                for w in range(n_workers)
            ]
            worker_q = queue.Queue()
            for w in pool_workers:
                worker_q.put(w)
            try:
                with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
                    results = list(pool.map(
                        lambda name: check_model_batch(
                            worker_q, cases[name], expected, tmp),
                        names))
            finally:
                for w in pool_workers:
                    w.close()
        else:
            with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
                results = list(pool.map(
                    lambda k: check_model(a.check, cases[names[k]], expected,
                                          tmp,
                                          worker_cpu(cpus, i, a.jobs, k)),
                    range(len(names))))
    problems = [p for r in results for p in r]
    rejected = sum(name in expected["rejected"] for name in names)
    for p in problems:
        print(p)
    note = (f"; {skipped_inline} fixtures without populated .json belong to C++ "
            "inline-DataMap tests" if not a.no_fixtures and skipped_inline else "")
    print(f"check_jit_bits: {len(names) - sum(bool(r) for r in results)} of "
          f"{len(names)} cases pass ({rejected} of them are expected "
          f"rejections){note}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
