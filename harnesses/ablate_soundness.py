#!/usr/bin/env python3
"""Pass-ablation soundness checker using stanli_check --ablate-pass.

Compares the full optimization pipeline against `--ablate-pass <P>` for every
registered pass (or an explicit `--passes` subset), asserting tight `lp` and
full `grad` agreement across exact model/pass/point inventories.

Reuses `tools/corpus_inventory.py` (`corpus_cases` + `materialize_data`) for
`--corpus` discovery, strips ambient `STANLI_DISABLE_JIT` /
`STANLI_ABLATE_PASS`, keys models by unique relative path, and fails on
unexpected baseline compile failures or equal `eval_error`s unless allowlisted.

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
import tempfile
import time
from typing import Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import corpus_inventory  # noqa: E402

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
    kind: str
    point: Optional[int]
    detail: str


def clean_subprocess_env(base_env: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Return a clean env with ambient ablation/JIT overrides scrubbed."""
    env = dict(os.environ if base_env is None else base_env)
    env.pop("STANLI_DISABLE_JIT", None)
    env.pop("STANLI_ABLATE_PASS", None)
    env.setdefault("STANLI_VERIFY_IR", "1")
    env.setdefault("STANLI_POISON_SCRATCH", "1")
    return env


def discover_ablate_passes(stanli_check: Path, timeout_s: float = 15.0) -> list[str]:
    """Query `stanli_check --ablate-pass list`; fail loudly if unavailable."""
    proc = subprocess.run(
        [str(stanli_check), "--ablate-pass", "list"],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"stanli_check --ablate-pass list failed (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    passes: list[str] = []
    for line in proc.stdout.splitlines():
        toks = line.strip().split()
        if toks and re.match(r"^[a-z0-9_]+$", toks[0]):
            passes.append(toks[0])
    if not passes:
        raise RuntimeError("stanli_check --ablate-pass list returned 0 passes")
    return passes


def parse_points_spec(points_spec: str) -> list[int]:
    pts = [int(tok.strip()) for tok in points_spec.split(",") if tok.strip()]
    if not pts:
        raise ValueError(f"empty --points spec: {points_spec!r}")
    return pts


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
                pid = cur_point if cur_point is not None else 0
                if pid in points:
                    return ModelResult(
                        status="eval_error",
                        points=points,
                        detail=f"duplicate POINT {pid} record",
                        returncode=returncode,
                    )
                points[pid] = (vals[0], vals[1:])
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
    last = combined.splitlines()[-1] if combined else f"rc={returncode}"
    return ModelResult(
        status="eval_error",
        points=points,
        detail=(last if returncode != 0 else "exit 0 without OK output"),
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
    cmd = [str(stanli_check), str(stan_path), str(data_path), "--points", points_spec]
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


def _nonfinite_kind(v: float) -> str:
    if math.isfinite(v):
        return "finite"
    if math.isnan(v):
        return "nan"
    return "+inf" if v > 0 else "-inf"


def compare_results(
    model_name: str,
    ablate_pass: str,
    base: ModelResult,
    ablated: ModelResult,
    expected_points: Optional[list[int]] = None,
    allow_fail: bool = False,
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
        if allow_fail:
            return []
        return [
            CheckFailure(
                model_name,
                ablate_pass,
                f"unexpected_{base.status}",
                None,
                f"baseline and ablated both returned {base.status}: {base.detail}",
            )
        ]
    failures: list[CheckFailure] = []
    req_pts = sorted(set(expected_points or []) | set(base.points) | set(ablated.points))
    for pt in req_pts:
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
        kb, ka = _nonfinite_kind(lp_b), _nonfinite_kind(lp_a)
        if kb != ka:
            failures.append(
                CheckFailure(
                    model_name,
                    ablate_pass,
                    "lp_mismatch",
                    pt,
                    f"non-finite/kind mismatch: baseline={lp_b:.15g} ({kb}) ablated={lp_a:.15g} ({ka})",
                )
            )
        elif kb == "finite":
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
        for i, (vb, va) in enumerate(zip(g_b, g_a)):
            kgb, kga = _nonfinite_kind(vb), _nonfinite_kind(va)
            if kgb != kga:
                failures.append(
                    CheckFailure(
                        model_name,
                        ablate_pass,
                        "grad_mismatch",
                        pt,
                        f"grad[{i}] non-finite/kind mismatch: baseline={vb:.15g} ({kgb}) ablated={va:.15g} ({kga})",
                    )
                )
                break
            if kgb != "finite":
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


def _unique_key(path: Path, root: Optional[Path] = None) -> str:
    rp = path.resolve()
    if root is not None:
        try:
            return rp.relative_to(root.resolve()).as_posix()
        except ValueError:
            pass
    try:
        return rp.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return rp.as_posix()


def discover_models(
    models_arg: str = "",
    models_dir: str = "",
    fixtures: bool = False,
    corpus: bool = False,
    pdb: str = "",
    collection: str = "all",
    limit: int = 0,
    tmp_dir: Optional[Path] = None,
) -> list[tuple[str, Path, Path]]:
    """Collect uniquely-keyed `(key, stan_path, json_path)` model pairs."""
    out: list[tuple[str, Path, Path]] = []
    seen: set[str] = set()

    def _add(key: str, sp: Path, jp: Path) -> None:
        if key in seen:
            raise ValueError(f"duplicate model key: {key}")
        seen.add(key)
        out.append((key, sp, jp))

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
            _add(_unique_key(sp), sp, jp)
    if models_dir:
        d = Path(models_dir).resolve()
        for sp in sorted(d.rglob("*.stan")):
            jp = sp.with_suffix(".json")
            if jp.is_file():
                _add(_unique_key(sp, d), sp, jp)
    if fixtures:
        fix_dir = REPO / "tests" / "fixtures"
        for sp in sorted(fix_dir.glob("*.stan")):
            jp = sp.with_suffix(".json")
            if jp.is_file():
                _add(_unique_key(sp, REPO), sp, jp)
    if corpus:
        if pdb:
            cases = corpus_inventory.corpus_cases(pdb, collection=collection, include_language=True)
        else:
            cases = corpus_inventory.local_cases(include_language=True)
        for name, case in sorted(cases.items()):
            data_path = (
                corpus_inventory.materialize_data(case, tmp_dir)
                if tmp_dir is not None
                else case.data
            )
            _add(f"{case.collection}/{name}", case.source, data_path)
    if limit > 0:
        out = out[:limit]
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stanli-check", required=True, help="Path to stanli_check binary")
    ap.add_argument("--models", default="", help="Comma-separated model.stan[:data.json]")
    ap.add_argument("--models-dir", default="", help="Directory of matching .stan/.json pairs")
    ap.add_argument("--fixtures", action="store_true", help="Include tests/fixtures/*.stan pairs")
    ap.add_argument("--corpus", action="store_true",
                    help="Use tools/corpus_inventory.py (local_cases, or corpus_cases with --pdb)")
    ap.add_argument("--pdb", default="", help="Optional posterior_database path for --corpus")
    ap.add_argument("--collection", default="all", help="Collection filter for --corpus --pdb")
    ap.add_argument("--limit", type=int, default=0, help="Cap number of models (0 = all)")
    ap.add_argument("--passes", default="", help="Comma-separated ablate passes (default: query binary)")
    ap.add_argument("--points", default="0,1", help="Point indices passed to stanli_check --points")
    ap.add_argument("--allow-fail", default="", help="Comma-separated model keys allowed to fail/error")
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
    expected_points = parse_points_spec(args.points)
    allow_fail = {k.strip() for k in args.allow_fail.split(",") if k.strip()}

    if args.passes != "":
        passes = list(dict.fromkeys(p.strip() for p in args.passes.split(",") if p.strip()))
        if not passes:
            sys.exit("empty --passes specification")
    else:
        try:
            passes = discover_ablate_passes(stanli_check)
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            sys.exit(f"failed to discover passes: {exc}")
        if not passes:
            sys.exit("no ablation passes discovered")

    env = clean_subprocess_env()
    with tempfile.TemporaryDirectory(prefix="stanli-ablate-data-") as tmp:
        models = discover_models(
            models_arg=args.models,
            models_dir=args.models_dir,
            fixtures=args.fixtures or (not args.models and not args.models_dir and not args.corpus),
            corpus=args.corpus,
            pdb=args.pdb,
            collection=args.collection,
            limit=args.limit,
            tmp_dir=Path(tmp),
        )
        if not models:
            sys.exit("no models found with matching data JSON")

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

        failures: list[CheckFailure] = []
        checks_run = 0
        for name, _sp, _jp in models:
            b = baselines[name]
            if b.status != "ok" and name not in allow_fail:
                failures.append(
                    CheckFailure(
                        name,
                        "baseline",
                        f"baseline_{b.status}",
                        None,
                        b.detail,
                    )
                )
            elif b.status == "ok":
                for pt in expected_points:
                    if pt not in b.points:
                        failures.append(
                            CheckFailure(
                                name,
                                "baseline",
                                "missing_point",
                                pt,
                                f"baseline missing requested point {pt}",
                            )
                        )

        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {
                pool.submit(
                    run_stanli_check,
                    stanli_check,
                    sp,
                    jp,
                    args.points,
                    p,
                    args.timeout,
                    env,
                ): (name, sp, jp, p)
                for name, sp, jp in models
                if baselines[name].status != "compile_fail" or name in allow_fail
                for p in passes
            }
            for fut in as_completed(futs):
                name, sp, jp, p = futs[fut]
                ablated = fut.result()
                checks_run += 1
                model_fails = compare_results(
                    name,
                    p,
                    baselines[name],
                    ablated,
                    expected_points=expected_points,
                    allow_fail=(name in allow_fail),
                    rel_tol=args.rel_tol,
                    abs_tol=args.abs_tol,
                )
                for mf in model_fails:
                    failures.append(mf)
                    if args.repro_dir:
                        safe = mf.model.replace("/", "__")
                        rdir = Path(args.repro_dir) / f"{safe}__{mf.ablate_pass}"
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

    for mf in failures:
        print(
            f"FAIL_ABLATE [model={mf.model}] [pass={mf.ablate_pass}] "
            f"[{mf.kind}] pt={mf.point}: {mf.detail}",
            flush=True,
        )

    elapsed = time.monotonic() - t0
    report = {
        "models_total": len(models),
        "passes": passes,
        "expected_points": expected_points,
        "checks_run": checks_run,
        "failures": [asdict(f) for f in failures],
        "elapsed_s": round(elapsed, 3),
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"ablate_soundness: DONE models={len(models)} passes={len(passes)} "
        f"checks={checks_run} fails={len(failures)} elapsed={elapsed:.2f}s",
        flush=True,
    )
    if checks_run == 0 and not failures:
        sys.exit("no ablation checks were executed")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
