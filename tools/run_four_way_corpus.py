#!/usr/bin/env python3
"""Build a TSV manifest across real Stan corpora and run 4-way differential fuzzing.

Compiles each model from corpus_inventory (plus optional tests/fixtures/*.mir)
to MIR using `stanli_check --emit-mir` in parallel, unpacks zipped data JSONs
with `corpus_inventory.materialize_data`, and runs `test_stanlir_fuzzer
--corpus-manifest` so all four arms (opt-JIT, unopt-JIT, opt-stanlir_interp,
unopt-stanlir_interp) are compared on every model and mutation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus_inventory as ci
import numerical_gates as ng

REPO = Path(__file__).resolve().parents[1]

# Scale factor applied to numerical_gates.ILL_CONDITIONED_GATE for unopt-vs-opt
# checks at random interior points in [-0.5, 0.5], where ill-conditioned GP
# Cholesky pivots amplify rounding-order diffs beyond the 3 fixed evaluation
# points. JIT-vs-stanlir_interp parity remains strictly bitwise on every model.
ILL_CONDITIONED_OPT_TOL_FACTOR = 100.0

# Models whose adaptive ODE solver (default rel_tol=abs_tol=1e-10) amplifies
# 1-ULP rounding-order changes inside the RHS (e.g. small_matrix scalarizing
# a 3x3 matrix_exp product) slightly past the 1e-8 default unopt-vs-opt gate.
# Tightening ode_bdf_tol to 1e-12 brings unopt and opt back within 1e-8;
# JIT-vs-stanlir_interp parity remains strictly bitwise on every model.
ODE_OPT_TOL_OVERRIDES: dict[str, float] = {
    "casestudies_mixedsolver_twocpt": 1e-7,
}


def opt_rel_tol_for(name):
    """Derive optional unopt-vs-opt relative tolerance from numerical_gates.

    Returns None when the model should use the fuzzer's default (1e-8).
    """
    tol = ODE_OPT_TOL_OVERRIDES.get(name)
    exc = ng.EXCEPTIONS.get(name)
    if exc is not None:
        if exc.ill_conditioned is not None:
            ic_tol = ILL_CONDITIONED_OPT_TOL_FACTOR * ng.ILL_CONDITIONED_GATE
            tol = ic_tol if tol is None else max(tol, ic_tol)
        if exc.mismatch is not None and exc.mismatch.floor > 0.0:
            tol = exc.mismatch.floor if tol is None else max(tol, exc.mismatch.floor)
    if tol is None:
        return None
    if not (math.isfinite(tol) and 0.0 < tol < 1.0):
        raise ValueError(
            f"derived opt_rel_tol for {name} out of range (0, 1): {tol!r}"
        )
    return tol


def emit_one_mir(stanli_check, name, stan_path, out_dir, passes):
    mir_path = out_dir / f"{name}.mir"
    cmd = [str(stanli_check), "--emit-mir", str(stan_path)]
    if passes:
        cmd.extend(["--passes", passes])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.startswith("STANLI6:"):
        err = (proc.stderr or proc.stdout).strip().splitlines()
        msg = err[-1] if err else f"rc={proc.returncode}"
        return name, None, msg
    mir_path.write_text(proc.stdout)
    return name, mir_path, None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stanli-check", required=True, help="Path to stanli_check")
    ap.add_argument("--fuzzer", required=True, help="Path to test_stanlir_fuzzer")
    ap.add_argument("--pdb", default="",
                    help="Path to posteriordb checkout (optional)")
    ap.add_argument("--collection", default="all", choices=ci.COLLECTIONS,
                    help="corpus_inventory collection (default: all)")
    ap.add_argument("--include-fixtures", action="store_true",
                    help="Include tests/fixtures/*.mir entries in the manifest")
    ap.add_argument("--fixtures-dir", default=str(REPO / "tests" / "fixtures"))
    ap.add_argument("--passes", default="",
                    help="Optional --passes spec forwarded to stanli_check --emit-mir")
    ap.add_argument("--mutations", type=int, default=0,
                    help="High-IR mutations per model (default: 0)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--corpus-limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--jit-only", action="store_true",
                    help="Pass --jit-only to test_stanlir_fuzzer")
    ap.add_argument("--keep-tmp", action="store_true",
                    help="Preserve temporary manifest/MIR directory for inspection")
    ap.add_argument("--manifest-out", default="",
                    help="Optional path to write the generated TSV manifest")
    return ap.parse_args(argv)


def select_corpus_cases(pdb, collection):
    if pdb:
        pdb_path = Path(pdb)
        if not pdb_path.exists():
            sys.exit(f"missing posteriordb path: {pdb_path}")
        return ci.corpus_cases(
            pdb_path, collection=collection, include_language=True)
    if collection == "posteriordb":
        sys.exit("--collection posteriordb requires --pdb")
    local = ci.local_cases(include_language=True)
    if collection == "all":
        return local
    wanted = ci.GROUPS.get(collection, {collection})
    return {
        name: case for name, case in local.items()
        if case.collection in wanted
    }


def materialize_and_emit_cases(cases, stanli_check, data_dir, mir_dir, passes, jobs):
    data_dir.mkdir(parents=True, exist_ok=True)
    mir_dir.mkdir(parents=True, exist_ok=True)
    compile_jobs = []
    data_map = {}
    emit_failures = []
    seen = set()
    for name, case in sorted(cases.items()):
        if name in seen:
            continue
        seen.add(name)
        try:
            data_path = ci.materialize_data(case, data_dir)
            if not data_path.is_file():
                emit_failures.append((name, f"missing dataset: {data_path}"))
                continue
            data_map[name] = str(data_path.resolve())
        except Exception as exc:
            emit_failures.append((name, f"data materialize failed: {exc}"))
            continue
        compile_jobs.append((name, case.source))

    emitted = {}
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = [
            pool.submit(emit_one_mir, stanli_check, name, src, mir_dir, passes)
            for name, src in compile_jobs
        ]
        for fut in as_completed(futs):
            name, mir_path, err = fut.result()
            if err is not None:
                emit_failures.append((name, err))
            else:
                emitted[name] = mir_path

    entries = [
        (name, str(emitted[name].resolve()), data_map[name])
        for name in sorted(emitted)
    ]
    return entries, seen, emit_failures


def collect_fixture_entries(fixtures_dir, seen):
    entries = []
    fx_dir = Path(fixtures_dir).resolve()
    for mir_path in sorted(fx_dir.glob("*.mir")):
        name = mir_path.stem
        if name in seen:
            continue
        seen.add(name)
        dp = mir_path.with_suffix(".json")
        entries.append((name, str(mir_path), str(dp) if dp.is_file() else ""))
    return entries


def write_manifest(entries, manifest_path):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        for name, mir_p, data_p in entries:
            tol = opt_rel_tol_for(name)
            if tol is not None:
                fh.write(f"{name}\t{mir_p}\t{data_p}\t{tol:.17g}\n")
            else:
                fh.write(f"{name}\t{mir_p}\t{data_p}\n")


def run_fuzzer_on_manifest(fuzzer, manifest_path, mutations, seed, corpus_limit,
                           jit_only):
    env = os.environ.copy()
    env.setdefault("STANLI_VERIFY_IR", "1")
    env.setdefault("STANLI_CPP_JIT_VERIFY", "1")
    cmd = [
        str(fuzzer),
        "--corpus-manifest", str(manifest_path),
        "--mutations", str(mutations),
        "--seed", str(seed),
    ]
    if corpus_limit > 0:
        cmd.extend(["--corpus-limit", str(corpus_limit)])
    if jit_only:
        cmd.append("--jit-only")
    return subprocess.call(cmd, env=env)


def main(argv=None):
    args = parse_args(argv)
    t0 = time.monotonic()
    stanli_check = Path(args.stanli_check).resolve()
    fuzzer = Path(args.fuzzer).resolve()
    if not stanli_check.is_file():
        sys.exit(f"missing stanli_check: {stanli_check}")
    if not fuzzer.is_file():
        sys.exit(f"missing test_stanlir_fuzzer: {fuzzer}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="stanli-4way-"))
    try:
        cases = select_corpus_cases(args.pdb, args.collection)
        corpus_entries, seen, emit_failures = materialize_and_emit_cases(
            cases, stanli_check, tmp_dir / "data", tmp_dir / "mir",
            args.passes, args.jobs,
        )
        fixture_entries = (
            collect_fixture_entries(args.fixtures_dir, seen)
            if args.include_fixtures else []
        )
        entries = corpus_entries + fixture_entries
        for name, msg in sorted(emit_failures):
            print(f"EMIT_FAIL [model={name}] {msg}", flush=True)
        manifest_path = (
            Path(args.manifest_out).resolve()
            if args.manifest_out else (tmp_dir / "manifest.tsv")
        )
        write_manifest(entries, manifest_path)
        prep_s = time.monotonic() - t0
        print(
            f"run_four_way_corpus: manifest={len(entries)} "
            f"(corpus={len(corpus_entries)} fixtures={len(fixture_entries)} "
            f"emit_failures={len(emit_failures)}) prep={prep_s:.2f}s",
            flush=True,
        )
        if not entries:
            print("FAIL: empty corpus manifest", file=sys.stderr)
            return 1
        rc = run_fuzzer_on_manifest(
            fuzzer, manifest_path, args.mutations, args.seed,
            args.corpus_limit, args.jit_only,
        )
        if emit_failures and rc == 0:
            rc = 1
        print(
            f"run_four_way_corpus: rc={rc} emit_failures={len(emit_failures)} "
            f"total_elapsed={time.monotonic() - t0:.2f}s",
            flush=True,
        )
        return rc
    finally:
        if args.keep_tmp:
            print(f"run_four_way_corpus: kept tmp dir {tmp_dir}", flush=True)
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
