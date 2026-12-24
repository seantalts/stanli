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
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus_inventory as ci

REPO = Path(__file__).resolve().parents[1]

# Documented unopt-vs-opt relative tolerances for the four ill_conditioned GP
# Cholesky models in tools/numerical_gates.py plus kronecker_gp (near-degenerate
# eigenvectors in tests/ulp_ledger.json), where 1-ULP rounding order changes
# between unoptimized and optimized IR are amplified by condition numbers
# ~1e10..1e17. JIT-vs-stanlir_interp parity remains strictly bitwise on every
# model.
OPT_REL_TOL_OVERRIDES = {
    "brms_gp": (
        "1e-4",
        "ill_conditioned GP Cholesky (1e-12 jitter, pivot 1.1e-12; tools/numerical_gates.py)",
    ),
    "brms_gp_by_gr": (
        "1e-4",
        "ill_conditioned GP Cholesky (1e-12 jitter, pivot 1.8e-12; tools/numerical_gates.py)",
    ),
    "brms_gp_expquad": (
        "1e-4",
        "ill_conditioned GP Cholesky (1e-12 jitter, pivot 3.7e-12; tools/numerical_gates.py)",
    ),
    "examplemodels_gp_fit_multi_output": (
        "1e-4",
        "ill_conditioned exp-quad GP (1e-9 jitter, cond 5.6e10; tools/numerical_gates.py)",
    ),
    "kronecker_gp": (
        "1e-2",
        "eigenvectors_sym with eigenvalue gaps down to 6.5e-17 (tests/ulp_ledger.json)",
    ),
}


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


def main(argv=None):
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
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    stanli_check = Path(args.stanli_check).resolve()
    fuzzer = Path(args.fuzzer).resolve()
    if not stanli_check.is_file():
        sys.exit(f"missing stanli_check: {stanli_check}")
    if not fuzzer.is_file():
        sys.exit(f"missing test_stanlir_fuzzer: {fuzzer}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="stanli-4way-"))
    mir_dir = tmp_dir / "mir"
    data_dir = tmp_dir / "data"
    mir_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    try:
        entries = []
        seen = set()

        cases = {}
        if args.pdb:
            pdb_path = Path(args.pdb)
            if not pdb_path.exists():
                sys.exit(f"missing posteriordb path: {pdb_path}")
            cases = ci.corpus_cases(
                pdb_path, collection=args.collection, include_language=True)
        else:
            if args.collection == "posteriordb":
                sys.exit("--collection posteriordb requires --pdb")
            local = ci.local_cases(include_language=True)
            if args.collection == "all":
                cases = local
            else:
                wanted = ci.GROUPS.get(args.collection, {args.collection})
                cases = {
                    name: case for name, case in local.items()
                    if case.collection in wanted
                }

        compile_jobs = []
        data_map = {}
        emit_failures = []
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
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = [
                pool.submit(emit_one_mir, stanli_check, name, src, mir_dir, args.passes)
                for name, src in compile_jobs
            ]
            for fut in as_completed(futs):
                name, mir_path, err = fut.result()
                if err is not None:
                    emit_failures.append((name, err))
                else:
                    emitted[name] = mir_path

        for name in sorted(emitted):
            entries.append((name, str(emitted[name].resolve()), data_map[name]))

        fixture_count = 0
        if args.include_fixtures:
            fx_dir = Path(args.fixtures_dir).resolve()
            for mir_path in sorted(fx_dir.glob("*.mir")):
                name = mir_path.stem
                if name in seen:
                    continue
                seen.add(name)
                dp = mir_path.with_suffix(".json")
                entries.append((name, str(mir_path), str(dp) if dp.is_file() else ""))
                fixture_count += 1

        if emit_failures:
            for name, msg in sorted(emit_failures):
                print(f"EMIT_FAIL [model={name}] {msg}", flush=True)

        manifest_path = Path(args.manifest_out).resolve() if args.manifest_out else (tmp_dir / "manifest.tsv")
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", encoding="utf-8") as fh:
            for name, mir_p, data_p in entries:
                tol_entry = OPT_REL_TOL_OVERRIDES.get(name)
                if tol_entry is not None:
                    fh.write(f"{name}\t{mir_p}\t{data_p}\t{tol_entry[0]}\n")
                else:
                    fh.write(f"{name}\t{mir_p}\t{data_p}\n")

        prep_s = time.monotonic() - t0
        print(
            f"run_four_way_corpus: manifest={len(entries)} "
            f"(corpus={len(emitted)} fixtures={fixture_count} "
            f"emit_failures={len(emit_failures)}) prep={prep_s:.2f}s",
            flush=True,
        )
        if not entries:
            print("FAIL: empty corpus manifest", file=sys.stderr)
            return 1

        env = os.environ.copy()
        env.setdefault("STANLI_VERIFY_IR", "1")
        env.setdefault("STANLI_CPP_JIT_VERIFY", "1")
        cmd = [
            str(fuzzer),
            "--corpus-manifest", str(manifest_path),
            "--mutations", str(args.mutations),
            "--seed", str(args.seed),
        ]
        if args.corpus_limit > 0:
            cmd.extend(["--corpus-limit", str(args.corpus_limit)])
        if args.jit_only:
            cmd.append("--jit-only")
        rc = subprocess.call(cmd, env=env)
        if emit_failures and rc == 0:
            rc = 1
        total_s = time.monotonic() - t0
        print(
            f"run_four_way_corpus: rc={rc} emit_failures={len(emit_failures)} "
            f"total_elapsed={total_s:.2f}s",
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
