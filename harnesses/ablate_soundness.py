#!/usr/bin/env python3
"""Pass-ablation soundness checker using stanli_check --ablate-pass.

Compares the full optimization pipeline against `--ablate-pass <P>` for every
registered pass (or a selected subset) over a set of Stan models, asserting
tight `lp` and full `grad` agreement on every evaluated parameter point.

Python 3.9+, standard library only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Optional

REPO = Path(__file__).resolve().parents[1]

# Fallback list mirroring runtime/include/stanli/ablate_pass.hpp.
DEFAULT_ABLATE_PASSES: tuple[str, ...] = (
    "loop_data_tables",
    "loop_data_hoist",
    "partition_selects",
    "fold_target_terms",
    "hoist_inv_div",
    "hoist_unary_gather",
    "vectorize_loops",
    "reroll_densities",
    "fused_glm",
    "row_panel",
    "unique_rows",
    "inline_stdlib",
    "sroa",
    "small_matrix",
    "sparse_mv",
    "algebra",
    "block_loops",
    "remat_tape",
    "jit",
    "avx2",
)

_POINT_RE = re.compile(r"^POINT\s+(\d+)\s*$")
_OK_RE = re.compile(r"^OK\s+(.+)$")


@dataclass(frozen=True)
class ModelResult:
    status: str  # "ok", "compile_fail", "eval_error", "crash", "timeout"
    points: dict[int, tuple[float, list[float]]]
    detail: str = ""
    returncode: int = 0


@dataclass(frozen=True)
class CheckFailure:
    model: str
    ablate_pass: str
    kind: str  # "lp_mismatch", "grad_mismatch", "status_mismatch", "missing_point", "dim_mismatch", "crash", "timeout"
    point: Optional[int]
    detail: str


def discover_ablate_passes(stanli_check: Path, timeout_s: float = 15.0) -> list[str]:
    """Query `stanli_check --ablate-pass list`, falling back to DEFAULT_ABLATE_PASSES."""
    try:
        proc = subprocess.run(
            [str(stanli_check), "--ablate-pass", "list"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            passes = []
            for line in proc.stdout.splitlines():
                toks = line.strip().split()
                if toks and re.match(r"^[a-z0-9_]+$", toks[0]):
                    passes.append(toks[0])
            if passes:
                return passes
    except (OSError, subprocess.SubprocessError):
        pass
    return list(DEFAULT_ABLATE_PASSES)


def parse_stanli_check_output(
    stdout: str, stderr: str, returncode: int
) -> ModelResult:
    """Parse stdout/stderr from `stanli_check model.stan data.json --points ...`."""
    if returncode < 0:
        detail = (stderr or stdout).strip().splitlines()
        return ModelResult(
            status="crash",
            points={},
            detail=f"signal {-returncode}" + (f": {detail[-1]}" if detail else ""),
            returncode=returncode,
        )
    points: dict[int, tuple[float, list[float]]] = {}
    cur_point: Optional[int] = 0
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        mp = _POINT_RE.match(line)
        if mp:
            cur_point = int(mp.group(1))
            continue
        mo = _OK_RE.match(line)
        if mo:
            try:
                vals = [float(tok) for tok in mo.group(1).split()]
            except ValueError:
                return ModelResult(
                    status="eval_error",
                    points=points,
                    detail=f"unparseable OK line: {line}",
                    returncode=returncode,
                )
            if vals:
                points[cur_point if cur_point is not None else 0] = (vals[0], vals[1:])
            cur_point = None
    if points and returncode == 0:
        return ModelResult(status="ok", points=points, returncode=0)
    combined = (stderr or stdout).strip()
    if "COMPILE_FAIL" in combined:
        line = next(
            (ln.strip() for ln in combined.splitlines() if "COMPILE_FAIL" in ln),
            combined.splitlines()[-1] if combined else "compile failed",
        )
        return ModelResult(
            status="compile_fail", points=points, detail=line, returncode=returncode
        )
    if returncode != 0:
        last = combined.splitlines()[-1] if combined else f"rc={returncode}"
        return ModelResult(
            status="eval_error", points=points, detail=last, returncode=returncode
        )
    return ModelResult(
        status="eval_error",
        points=points,
        detail="exit 0 without OK output",
        returncode=returncode,
    )


def run_stanli_check(
    stanli_check: Path,
    stan_path: Path,
    data_path: Path,
    points_spec: str,
    ablate_pass: Optional[str],
    timeout_s: float,
    env: Optional[dict[str, str]] = None,
) -> ModelResult:
    """Invoke stanli_check on one (model, data) pair with optional --ablate-pass."""
    cmd = [
        str(stanli_check),
        str(stan_path),
        str(data_path),
        "--points",
        points_spec,
    ]
    if ablate_pass:
        cmd.extend(["--ablate-pass", ablate_pass])
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return ModelResult(
            status="timeout",
            points={},
            detail=f"timeout after {timeout_s:.1f}s",
            returncode=124,
        )
    return parse_stanli_check_output(proc.stdout or "", proc.stderr or "", proc.returncode)


def compare_results(
    model_name: str,
    ablate_pass: str,
    base: ModelResult,
    ablated: ModelResult,
    rel_tol: float = 1e-8,
    abs_tol: float = 1e-9,
) -> list[CheckFailure]:
    """Compare baseline full-pipeline result against an ablated-pass result."""
    if ablated.status == "timeout":
        return [CheckFailure(model_name, ablate_pass, "timeout", None, ablated.detail)]
    if ablated.status == "crash":
        return [CheckFailure(model_name, ablate_pass, "crash", None, ablated.detail)]
    if base.status != ablated.status:
        return [
            CheckFailure(
                model_name,
                ablate_pass,
                "status_mismatch",
                None,
                f"baseline={base.status} ({base.detail}) "
                f"ablated={ablated.status} ({ablated.detail})",
            )
        ]
    if base.status != "ok":
        return []
    failures: list[CheckFailure] = []
    all_pts = sorted(set(base.points) | set(ablated.points))
    for pt in all_pts:
        if pt not in base.points or pt not in ablated.points:
            failures.append(
                CheckFailure(
                    model_name,
                    ablate_pass,
                    "missing_point",
                    pt,
                    f"baseline_has={pt in base.points} ablated_has={pt in ablated.points}",
                )
            )
            continue
        lp_b, g_b = base.points[pt]
        lp_a, g_a = ablated.points[pt]
        if len(g_b) != len(g_a):
            failures.append(
                CheckFailure(
                    model_name,
                    ablate_pass,
                    "dim_mismatch",
                    pt,
                    f"baseline_dim={len(g_b)} ablated_dim={len(g_a)}",
                )
            )
            continue
        if math.isfinite(lp_b) != math.isfinite(lp_a):
            failures.append(
                CheckFailure(
                    model_name,
                    ablate_pass,
                    "lp_mismatch",
                    pt,
                    f"finiteness mismatch: baseline={lp_b:.15g} ablated={lp_a:.15g}",
                )
            )
        elif math.isfinite(lp_b):
            tol = abs_tol + rel_tol * max(1.0, abs(lp_b), abs(lp_a))
            diff = abs(lp_b - lp_a)
            if diff > tol:
                failures.append(
                    CheckFailure(
                        model_name,
                        ablate_pass,
                        "lp_mismatch",
                        pt,
                        f"baseline={lp_b:.15g} ablated={lp_a:.15g} "
                        f"diff={diff:.3e} tol={tol:.3e}",
                    )
                )
        elif not (math.isnan(lp_b) and math.isnan(lp_a)) and lp_b != lp_a:
            failures.append(
                CheckFailure(
                    model_name,
                    ablate_pass,
                    "lp_mismatch",
                    pt,
                    f"non-finite mismatch: baseline={lp_b} ablated={lp_a}",
                )
            )
        for i, (vb, va) in enumerate(zip(g_b, g_a)):
            if math.isfinite(vb) != math.isfinite(va):
                failures.append(
                    CheckFailure(
                        model_name,
                        ablate_pass,
                        "grad_mismatch",
                        pt,
                        f"grad[{i}] finiteness mismatch: baseline={vb:.15g} ablated={va:.15g}",
                    )
                )
                break
            if not math.isfinite(vb):
                if not (math.isnan(vb) and math.isnan(va)) and vb != va:
                    failures.append(
                        CheckFailure(
                            model_name,
                            ablate_pass,
                            "grad_mismatch",
                            pt,
                            f"grad[{i}] non-finite mismatch: baseline={vb} ablated={va}",
                        )
                    )
                    break
                continue
            tol = abs_tol + rel_tol * max(1.0, abs(vb), abs(va))
            diff = abs(vb - va)
            if diff > tol:
                failures.append(
                    CheckFailure(
                        model_name,
                        ablate_pass,
                        "grad_mismatch",
                        pt,
                        f"grad[{i}] baseline={vb:.15g} ablated={va:.15g} "
                        f"diff={diff:.3e} tol={tol:.3e}",
                    )
                )
                break
    return failures


def discover_models(
    models_arg: str = "",
    models_dir: str = "",
    corpus: bool = False,
    limit: int = 0,
) -> list[tuple[str, Path, Path]]:
    """Collect (name, stan_path, json_path) tuples from CLI selection."""
    out: list[tuple[str, Path, Path]] = []
    if models_arg:
        for raw in models_arg.split(","):
            item = raw.strip()
            if not item:
                continue
            if ":" in item:
                sp_s, jp_s = item.split(":", 1)
                sp, jp = Path(sp_s), Path(jp_s)
            else:
                sp = Path(item)
                jp = sp.with_suffix(".json")
            out.append((sp.stem, sp, jp))
    if models_dir:
        d = Path(models_dir)
        for sp in sorted(d.glob("*.stan")):
            jp = sp.with_suffix(".json")
            if jp.is_file():
                out.append((sp.stem, sp, jp))
    if corpus or (not models_arg and not models_dir):
        fix_dir = REPO / "tests" / "fixtures"
        for sp in sorted(fix_dir.glob("*.stan")):
            jp = sp.with_suffix(".json")
            if jp.is_file():
                out.append((sp.stem, sp, jp))
    if limit > 0:
        out = out[:limit]
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stanli-check", required=True, help="Path to stanli_check binary")
    ap.add_argument("--models", default="", help="Comma-separated model.stan[:data.json]")
    ap.add_argument("--models-dir", default="", help="Directory of matching .stan/.json pairs")
    ap.add_argument("--corpus", action="store_true", help="Include tests/fixtures/*.stan pairs")
    ap.add_argument("--limit", type=int, default=0, help="Cap number of models (0 = all)")
    ap.add_argument("--passes", default="", help="Comma-separated ablate passes (default: all)")
    ap.add_argument("--points", default="0,1", help="Point indices passed to stanli_check --points")
    ap.add_argument("--rel-tol", type=float, default=1e-8)
    ap.add_argument("--abs-tol", type=float, default=1e-9)
    ap.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 2))
    ap.add_argument("--timeout", type=float, default=30.0, help="Per-invocation timeout (seconds)")
    ap.add_argument("--json-out", default="", help="Optional path for JSON report")
    ap.add_argument("--repro-dir", default="", help="Optional directory to save mismatch repro JSONs")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.monotonic()
    stanli_check = Path(args.stanli_check).resolve()
    if not stanli_check.is_file():
        sys.exit(f"missing --stanli-check: {stanli_check}")

    models = discover_models(
        models_arg=args.models,
        models_dir=args.models_dir,
        corpus=args.corpus,
        limit=args.limit,
    )
    if not models:
        sys.exit("no models found with matching data JSON")

    if args.passes:
        passes = [p.strip() for p in args.passes.split(",") if p.strip()]
    else:
        passes = discover_ablate_passes(stanli_check)

    env = os.environ.copy()
    env.setdefault("STANLI_VERIFY_IR", "1")
    env.setdefault("STANLI_POISON_SCRATCH", "1")

    baselines: dict[str, ModelResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = {
            pool.submit(
                run_stanli_check,
                stanli_check,
                sp,
                jp,
                args.points,
                None,
                args.timeout,
                env,
            ): name
            for name, sp, jp in models
        }
        for fut in as_completed(futs):
            baselines[futs[fut]] = fut.result()

    # Compare every ablated pass for every model whose baseline succeeded
    # (or errored deterministically so unexpected ablated crashes are caught).
    checked_models = [
        (name, sp, jp) for name, sp, jp in models
        if baselines[name].status != "compile_fail"
    ]
    skipped_compile = len(models) - len(checked_models)
    failures: list[CheckFailure] = []
    checks_run = 0
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = {}
        for name, sp, jp in checked_models:
            for p in passes:
                fut = pool.submit(
                    run_stanli_check,
                    stanli_check,
                    sp,
                    jp,
                    args.points,
                    p,
                    args.timeout,
                    env,
                )
                futs[fut] = (name, sp, jp, p)
        for fut in as_completed(futs):
            name, sp, jp, p = futs[fut]
            ablated = fut.result()
            checks_run += 1
            model_fails = compare_results(
                name,
                p,
                baselines[name],
                ablated,
                rel_tol=args.rel_tol,
                abs_tol=args.abs_tol,
            )
            for mf in model_fails:
                print(
                    f"FAIL_ABLATE [model={mf.model}] [pass={mf.ablate_pass}] "
                    f"[{mf.kind}] pt={mf.point}: {mf.detail}",
                    flush=True,
                )
                failures.append(mf)
                if args.repro_dir:
                    rdir = Path(args.repro_dir) / f"{mf.model}__{mf.ablate_pass}"
                    rdir.mkdir(parents=True, exist_ok=True)
                    (rdir / "repro.json").write_text(
                        json.dumps(
                            {
                                **asdict(mf),
                                "stan_path": str(sp),
                                "data_path": str(jp),
                                "points": args.points,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

    elapsed = time.monotonic() - t0
    report = {
        "models_total": len(models),
        "models_checked": len(checked_models),
        "models_skipped_compile": skipped_compile,
        "passes": passes,
        "checks_run": checks_run,
        "failures": [asdict(f) for f in failures],
        "elapsed_s": round(elapsed, 3),
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"ablate_soundness: DONE models={len(checked_models)}/{len(models)} "
        f"skipped_compile={skipped_compile} passes={len(passes)} "
        f"checks={checks_run} fails={len(failures)} elapsed={elapsed:.2f}s",
        flush=True,
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
