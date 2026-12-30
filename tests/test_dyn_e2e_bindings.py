#!/usr/bin/env python3
"""End-to-end binding & CLI tests for dynamic-container Stan models.

Runs real `.stan` fixtures from tests/fixtures/dyn_e2e/ through:
  1. `stanli_check --cross` (JIT vs Interp vs Unopt + write_array)
  2. `stanli_run` (short NUTS sampling + CSV schema & posterior sanity)
  3. Python `stanli` package (graceful skip unless installed, or strict with
     STANLI_REQUIRE_E2E_BINDINGS=1)
  4. Optional R (`Rscript`) and JS/WASM (`node`) hooks using the exact same
     fixtures (strict with STANLI_REQUIRE_E2E_BINDINGS=1).

Zero mocks: every enabled lane compiles and executes real dynamic models.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO / "tests" / "fixtures" / "dyn_e2e"
DEFAULT_MODELS = ("issue1010_nk3", "all_four_blocks_wa_rng")


def _parse_stan_csv(csv_text: str) -> tuple[list[str], list[list[float]]]:
    header: list[str] = []
    rows: list[list[float]] = []
    for line in csv_text.splitlines():
        if not line or line.startswith("#"):
            continue
        if not header:
            header = [c.strip() for c in line.split(",")]
            continue
        vals = [float(x) for x in next(csv.reader([line]))]
        if len(vals) == len(header):
            rows.append(vals)
    return header, rows


def run_stanli_check_cross(check_bin: pathlib.Path, models: tuple[str, ...],
                           timeout_s: float) -> tuple[int, int]:
    passed = failed = 0
    for name in models:
        stan = FIXTURES_DIR / f"{name}.stan"
        data = FIXTURES_DIR / f"{name}.json"
        try:
            proc = subprocess.run(
                [str(check_bin), str(stan), str(data), "--cross"],
                capture_output=True, text=True, timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            print(f"  FAIL cross:{name} TIMEOUT({timeout_s:.0f}s)")
            failed += 1
            continue
        out = proc.stdout.strip()
        if proc.returncode == 0 and "CROSS SKIP" not in out and "CROSS FAIL" not in out and "COMPILE_FAIL" not in out:
            print(f"  PASS cross:{name}")
            passed += 1
        else:
            tail = (proc.stderr.strip() or out).splitlines()
            msg = tail[-1][:140] if tail else f"rc={proc.returncode}"
            print(f"  FAIL cross:{name} {msg}")
            failed += 1
    return passed, failed


def run_stanli_run_nuts(run_bin: pathlib.Path, models: tuple[str, ...],
                        timeout_s: float) -> tuple[int, int]:
    passed = failed = 0
    with tempfile.TemporaryDirectory(prefix="dyn_e2e_nuts_") as tmp:
        work = pathlib.Path(tmp)
        for name in models:
            stan = FIXTURES_DIR / f"{name}.stan"
            data = FIXTURES_DIR / f"{name}.json"
            out_csv = work / f"{name}.csv"
            try:
                proc = subprocess.run(
                    [
                        str(run_bin), str(stan), str(data),
                        "sample", "--warmup", "100", "--samples", "100",
                        "--seed", "20261230", "-o", str(out_csv),
                    ],
                    capture_output=True, text=True, timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                print(f"  FAIL nuts:{name} TIMEOUT({timeout_s:.0f}s)")
                failed += 1
                continue
            if proc.returncode != 0:
                tail = (proc.stderr.strip() or proc.stdout.strip()).splitlines()
                msg = tail[-1][:140] if tail else f"rc={proc.returncode}"
                print(f"  FAIL nuts:{name} {msg}")
                failed += 1
                continue
            text = out_csv.read_text(encoding="utf-8") if out_csv.is_file() else proc.stdout
            header, rows = _parse_stan_csv(text)
            if len(rows) != 100 or "lp__" not in header:
                print(f"  FAIL nuts:{name} bad CSV (rows={len(rows)}, cols={len(header)})")
                failed += 1
                continue
            bad = sum(1 for r in rows for v in r if not math.isfinite(v))
            if bad:
                print(f"  FAIL nuts:{name} {bad} non-finite draw entries")
                failed += 1
                continue
            # Check posterior mean/sd sanity for sigma (positive, finite, non-degenerate).
            sig_col = next((i for i, c in enumerate(header) if c == "sigma"), None)
            if sig_col is not None:
                sigs = [r[sig_col] for r in rows]
                mean_s = sum(sigs) / len(sigs)
                var_s = sum((v - mean_s) ** 2 for v in sigs) / len(sigs)
                if not (0.05 < mean_s < 10.0 and math.sqrt(var_s) > 1e-4):
                    print(f"  FAIL nuts:{name} degenerate sigma mean={mean_s:.4g} sd={math.sqrt(var_s):.4g}")
                    failed += 1
                    continue
            print(f"  PASS nuts:{name} (100 draws, {len(header)} cols)")
            passed += 1
    return passed, failed


def run_python_binding(models: tuple[str, ...], strict: bool) -> tuple[int, int, int]:
    try:
        import stanli  # type: ignore
    except ImportError:
        if strict:
            print("  FAIL python:stanli not importable (STANLI_REQUIRE_E2E_BINDINGS=1)")
            return 0, 1, 0
        print("  SKIP python:stanli not installed")
        return 0, 0, 1
    passed = failed = 0
    for name in models:
        stan = FIXTURES_DIR / f"{name}.stan"
        data = json.loads((FIXTURES_DIR / f"{name}.json").read_text(encoding="utf-8"))
        try:
            m = stanli.compile(stan.read_text(encoding="utf-8"), data=data)
            p = [0.1] * m.n_unconstrained
            lp, grad = m.log_prob_grad(p)
            if not math.isfinite(lp) or any(not math.isfinite(g) for g in grad):
                raise RuntimeError("non-finite lp/grad")
            print(f"  PASS python:{name}")
            passed += 1
        except Exception as exc:
            print(f"  FAIL python:{name} {str(exc)[:140]}")
            failed += 1
    return passed, failed, 0


def run_external_binding_hook(label: str, env_var: str, binary: str,
                              models: tuple[str, ...], strict: bool) -> tuple[int, int, int]:
    script = os.environ.get(env_var, "").strip()
    if not script:
        if strict:
            print(f"  FAIL {label}: {env_var} not set (STANLI_REQUIRE_E2E_BINDINGS=1)")
            return 0, 1, 0
        print(f"  SKIP {label}: set {env_var} to enable")
        return 0, 0, 1
    exe = shutil.which(binary)
    if not exe:
        if strict:
            print(f"  FAIL {label}: {binary} not found")
            return 0, 1, 0
        print(f"  SKIP {label}: {binary} not found")
        return 0, 0, 1
    proc = subprocess.run(
        [exe, script, str(FIXTURES_DIR), *models],
        capture_output=True, text=True, timeout=180,
    )
    if proc.returncode == 0:
        print(f"  PASS {label}")
        return 1, 0, 0
    tail = (proc.stderr.strip() or proc.stdout.strip()).splitlines()
    msg = tail[-1][:140] if tail else f"rc={proc.returncode}"
    print(f"  FAIL {label}: {msg}")
    return 0, 1, 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stanli-check", type=pathlib.Path, default=REPO / "build-rel" / "stanli_check")
    ap.add_argument("--stanli-run", type=pathlib.Path, default=REPO / "build-rel" / "stanli_run")
    ap.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args(argv)

    strict = os.environ.get("STANLI_REQUIRE_E2E_BINDINGS", "") == "1"
    models = tuple(args.models)
    passed = failed = skipped = 0

    if args.stanli_check.is_file():
        p, f = run_stanli_check_cross(args.stanli_check, models, args.timeout)
        passed += p
        failed += f
    else:
        print(f"  FAIL cross: missing {args.stanli_check}")
        failed += 1

    if args.stanli_run.is_file():
        p, f = run_stanli_run_nuts(args.stanli_run, models, args.timeout)
        passed += p
        failed += f
    else:
        print(f"  FAIL nuts: missing {args.stanli_run}")
        failed += 1

    p, f, s = run_python_binding(models, strict)
    passed += p
    failed += f
    skipped += s

    p, f, s = run_external_binding_hook("r", "STANLI_DYN_R_SCRIPT", "Rscript", models, strict)
    passed += p
    failed += f
    skipped += s

    p, f, s = run_external_binding_hook("js_wasm", "STANLI_DYN_JS_SCRIPT", "node", models, strict)
    passed += p
    failed += f
    skipped += s

    print(f"test_dyn_e2e_bindings: {passed} PASS, {failed} FAIL, {skipped} SKIP")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
