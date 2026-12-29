#!/usr/bin/env python3
"""Reproducible alternating paired optimization ROI ablation sweep using bench_grad.

Example:
  python3 harnesses/ablate_roi.py PDB OUT_DIR \\
      --bin build-rel/bench_grad \\
      --rounds 3 --pin-cores 0,2,4,6 --load-limit 3.0 \\
      --arms loop_data_tables,unique_rows,inline_stdlib,block_loops

For each arm, runs alternating paired rounds (e.g. AB, BA, AB for --rounds 3)
interleaving baseline (`bench_grad`) and ablated (`bench_grad --ablate-pass <arm>`)
on the exact same binary and pinned CPU core, writes full raw per-model JSONL to
OUT_DIR/<arm>.jsonl, and computes family-deduplicated capped effective total via
tools/hillclimb/scorecard.py.
"""
import argparse
import hashlib
import json
import math
import pathlib
import queue
import shutil
import statistics
import sys
import threading
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "harnesses"))

from ab_bench_corpus import (  # noqa: E402
    append_result,
    external_load,
    parse_pin_cores,
    pin_command,
    rotation,
    wait_for_quiet,
)
from corpus_bench import PhaseFailure, Runner, STANLI_COMPILE, parse_timing  # noqa: E402
from corpus_inventory import corpus_cases, materialize_data  # noqa: E402
from tools.hillclimb.scorecard import compute_family_metrics  # noqa: E402

DEFAULT_ARMS = [
    "jit",
    "block_loops",
    "inline_stdlib",
    "vectorize_loops",
    "loop_data_hoist",
    "fused_glm",
    "algebra",
    "fold_target_terms",
    "hoist_inv_div",
    "hoist_unary_gather",
    "partition_selects",
    "reroll_densities",
    "loop_data_tables",
    "small_matrix",
    "sroa",
    "unique_rows",
    "remat_tape",
    "sparse_mv",
    "row_panel",
    "avx2",
]

# Audited per-pass own C++ LOC (excluding shared libs/veclift core, 14,195 LOC).
# Sub-passes that live inside a shared source file are accounted by their own
# line ranges rather than the entire parent file.
SHARED_VECLIFT_CORE_LOC = 14195
ARM_OWN_LOC = {
    "jit": 10860,               # non-block frontend (+14,195 shared veclift core)
    "block_loops": 5995,        # jit_veclift_block + block_plan + block_prog + formulas + mark_block_loops
    "fused_glm": 4481,          # stanlir_fuse_glm.{cpp,hpp} + fused_glm_gather.cpp + fused_glm_math.hpp
    "vectorize_loops": 3560,    # vectorize/unroll/stripmine/runtime-sum-fold slice of stanlir_pass_loops.cpp
    "loop_data_tables": 2814,   # stanlir_loop_tables.cpp:1-2756,3001-3058
    "algebra": 2397,            # stanlir_pass_algebra.cpp
    "reroll_densities": 2283,   # stanlir_reroll.cpp (1,793) + pass_sum_density_runs (~490)
    "sroa": 2209,               # stanlir_pass_sroa.cpp:1-2209
    "row_panel": 1264,          # stanlir_row_panel.cpp + kernels/row_panel.cpp
    "fold_target_terms": 1223,  # stanlir_pass_data.cpp:1057-2279
    "inline_stdlib": 1170,      # stanlir_stdlib_inline.cpp
    "loop_data_hoist": 1006,    # stanlir_loop_tables.cpp:3059-4064
    "unique_rows": 989,         # stanlir_unique_row.{cpp,hpp}
    "small_matrix": 839,        # stanlir_small_matrix.{cpp,hpp}
    "hoist_unary_gather": 540,  # stanlir_pass_data.cpp:2752-3291
    "partition_selects": 517,   # stanlir_loop_tables.cpp:4065-4581
    "avx2": 514,                # avx2_dispatch_kernels.cpp + avx2_dispatch.hpp
    "hoist_inv_div": 311,       # stanlir_pass_data.cpp:3574-3884
    "remat_tape": 210,          # stanlir_ad.cpp remat helpers
    "sparse_mv": 164,           # stanlir_sparse_mv.cpp
}


def geomean(vals):
    pos = [v for v in vals if v > 0.0 and math.isfinite(v)]
    if not pos:
        return float("nan")
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


PROVENANCE_KEYS = (
    "binary_sha256",
    "rounds",
    "warmup_ms",
    "measure_ms",
    "points",
    "timeout",
    "pin_cores",
)


def record_status(arm, rec, expected_rounds=None):
    base_s = rec.get("samples", {}).get("base", [])
    abl_s = rec.get("samples", {}).get(arm, [])
    if rec.get("timed_out"):
        return "timeout"
    if rec.get("errors"):
        return "fail"
    if not base_s or not abl_s:
        return "fail"
    if expected_rounds is not None and (
        len(base_s) < expected_rounds or len(abl_s) < expected_rounds
    ):
        return "incomplete"
    if any(not math.isfinite(x) or x <= 0.0 for x in base_s) or any(
        not math.isfinite(x) or x <= 0.0 for x in abl_s
    ):
        return "fail"
    return "ok"


def validate_or_prepare_out_dir(out_dir, manifest, force):
    manifest_path = out_dir / "manifest.json"
    all_jsonl = sorted(p for p in out_dir.glob("*.jsonl") if p.is_file())
    result_jsonl = [p for p in all_jsonl if p.name != "events.jsonl"]
    if force:
        for p in [manifest_path, out_dir / "summary.json", out_dir / "summary.md", *all_jsonl]:
            if p.exists():
                p.unlink()
        return
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(
                f"refusing to resume with unreadable {manifest_path}: {exc}; pass --force to overwrite"
            ) from exc
        mismatches = []
        for key in PROVENANCE_KEYS:
            if key not in existing or existing[key] != manifest[key]:
                mismatches.append(f"{key}: existing={existing.get(key)!r} != current={manifest[key]!r}")
        if mismatches:
            raise SystemExit(
                f"refusing to resume {out_dir}: manifest provenance mismatch ({'; '.join(mismatches)}); "
                "pass --force or choose a fresh out_dir"
            )
    elif result_jsonl:
        names = ", ".join(p.name for p in result_jsonl)
        raise SystemExit(
            f"refusing to resume {out_dir}: found existing result file(s) ({names}) without manifest.json; "
            "pass --force or choose a fresh out_dir"
        )


def summarize_arm(arm, records, expected_rounds=None, requested_models=None, grad_counts=None):
    by_model = {}
    allowed = set(requested_models) if requested_models is not None else None
    for rec in records:
        name = rec.get("model")
        if allowed is not None and name not in allowed:
            continue
        by_model[name] = rec
    filtered = [by_model[n] for n in sorted(by_model)]

    ok_rows = []
    n_fail = 0
    n_incomplete = 0
    n_timeout = 0
    for rec in filtered:
        status = record_status(arm, rec, expected_rounds=expected_rounds)
        if status == "timeout":
            n_timeout += 1
            continue
        if status == "incomplete":
            n_incomplete += 1
            continue
        if status != "ok":
            n_fail += 1
            continue
        base_s = rec["samples"]["base"]
        abl_s = rec["samples"][arm]
        base_ms = statistics.median(base_s) / 1e6
        abl_ms = statistics.median(abl_s) / 1e6
        if base_ms <= 0.0 or abl_ms <= 0.0:
            n_fail += 1
            continue
        ok_rows.append(
            dict(
                model=rec["model"],
                base_ms=base_ms,
                cand_ms=abl_ms,
                ratio=abl_ms / base_ms,
                delta_pct=(abl_ms / base_ms - 1.0) * 100.0,
            )
        )

    ratios = [r["ratio"] for r in ok_rows]
    all_gm = geomean(ratios)
    helped_gt5 = sum(1 for x in ratios if x > 1.05)
    helped_gt20 = sum(1 for x in ratios if x > 1.20)
    helped_gt2x = sum(1 for x in ratios if x > 2.0)
    regressed_lt95 = sum(1 for x in ratios if x < 0.95)
    regressed_lt80 = sum(1 for x in ratios if x < 0.80)

    legacy_saved_s = None
    legacy_saved_pct = None
    if grad_counts:
        base_s_tot = sum(
            r["base_ms"] * grad_counts[r["model"]] / 1000.0
            for r in ok_rows
            if r["model"] in grad_counts
        )
        abl_s_tot = sum(
            r["cand_ms"] * grad_counts[r["model"]] / 1000.0
            for r in ok_rows
            if r["model"] in grad_counts
        )
        legacy_saved_s = abl_s_tot - base_s_tot
        legacy_saved_pct = (
            100.0 * legacy_saved_s / abl_s_tot if abl_s_tot > 0 else 0.0
        )

    fam_metrics = compute_family_metrics(ok_rows) if ok_rows else {}
    fam_gm = (
        1.0 + fam_metrics["family_geomean_pct"] / 100.0
        if fam_metrics.get("family_geomean_pct") is not None
        else float("nan")
    )
    eff_pct = fam_metrics.get("effective_total_delta_pct")

    top3 = sorted(ok_rows, key=lambda r: r["ratio"], reverse=True)[:3]
    own_loc = ARM_OWN_LOC.get(arm, 0)
    return dict(
        arm=arm,
        own_loc=own_loc,
        n_ok=len(ok_rows),
        n_fail=n_fail,
        n_incomplete=n_incomplete,
        n_timeout=n_timeout,
        all_gm_ratio=all_gm,
        all_gm_pct=(all_gm - 1.0) * 100.0 if math.isfinite(all_gm) else None,
        fam_gm_ratio=fam_gm,
        fam_gm_pct=fam_metrics.get("family_geomean_pct"),
        eff_total_pct=eff_pct,
        capped_families=fam_metrics.get("capped_families", []),
        legacy_saved_s=legacy_saved_s,
        legacy_saved_pct=legacy_saved_pct,
        helped_gt5=helped_gt5,
        helped_gt20=helped_gt20,
        helped_gt2x=helped_gt2x,
        regressed_lt95=regressed_lt95,
        regressed_lt80=regressed_lt80,
        top3=[
            dict(model=r["model"], ratio=round(r["ratio"], 3)) for r in top3
        ],
    )


def completed_models(arm, out_path, expected_rounds):
    if not out_path.exists():
        return set()
    by_model = {}
    with out_path.open() as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                by_model[rec["model"]] = rec
    return {
        name
        for name, rec in by_model.items()
        if record_status(arm, rec, expected_rounds=expected_rounds) == "ok"
    }


def run_ablation_arm(
    *,
    arm,
    binary,
    selected,
    cases,
    out_path,
    work,
    runner,
    rounds,
    warmup_ms,
    measure_ms,
    timeout,
    load_limit,
    pin_cores,
    taskset_path,
):
    done = completed_models(arm, out_path, rounds)
    pending = [(i, name) for i, name in enumerate(selected) if name not in done]
    pauses = []
    lock = threading.Lock()
    active_lock = threading.Lock()
    active = [0]
    stop_event = threading.Event()
    errors = []

    def run_one(index, name, core_id):
        case = cases[name]
        rec = dict(
            model=name,
            arm=arm,
            core=core_id,
            samples={"base": [], arm: []},
            order=[],
            timed_out=False,
            errors={},
        )
        mir_path = work / f"{name}.sexp"
        data_path = work / f"{name}.json"
        if not data_path.exists():
            case_dir = work / name
            case_dir.mkdir(exist_ok=True)
            shutil.copyfile(materialize_data(case, case_dir), data_path)
        if not mir_path.exists():
            source_path = work / f"{name}.stan"
            source_path.write_bytes(case.source.read_bytes())
            runner.require(
                f"{name}/mir",
                pin_command(
                    [str(STANLI_COMPILE), "--output", str(mir_path),
                     str(source_path)],
                    core_id,
                    taskset_path,
                ),
                timeout,
            )
        names = ["base", arm]
        for r in range(rounds):
            wait_for_quiet(
                load_limit,
                pauses,
                active_workers_fn=lambda: active[0],
                log_lock=lock,
                stop_event=stop_event,
            )
            order = rotation(names, r)
            rec["order"].append(order)
            for tag in order:
                cmd = [
                    str(binary),
                    str(mir_path),
                    str(data_path),
                    "--timed",
                    "--warmup-ms",
                    str(warmup_ms),
                    "--measure-ms",
                    str(measure_ms),
                    "--points",
                    "1",
                ]
                if tag != "base":
                    cmd.extend(["--ablate-pass", arm])
                cmd = pin_command(cmd, core_id, taskset_path)
                try:
                    with active_lock:
                        active[0] += 1
                    event = runner.require(
                        f"{name}/gradient/{r}/{tag}",
                        cmd,
                        timeout,
                    )
                    timing = parse_timing(
                        runner.text(event), warmup_ms, measure_ms, 1
                    )
                    point = timing["points"][0]
                    ns = point["elapsed_ns"] / point["iterations"]
                    rec["samples"][tag].append(float(ns))
                except (PhaseFailure, ValueError) as exc:
                    if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                        rec["timed_out"] = True
                    rec["errors"][f"{r}/{tag}"] = str(exc)
                finally:
                    with active_lock:
                        active[0] -= 1
        append_result(out_path, rec, lock=lock)

    if not pin_cores:
        for index, name in pending:
            run_one(index, name, None)
    else:
        q = queue.Queue()
        for item in pending:
            q.put(item)

        def worker(core_id):
            while not stop_event.is_set():
                try:
                    index, name = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    run_one(index, name, core_id)
                except Exception as exc:
                    with lock:
                        errors.append((core_id, name, exc))
                    stop_event.set()
                finally:
                    q.task_done()

        threads = [
            threading.Thread(target=worker, args=(cid,), daemon=True)
            for cid in pin_cores
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            cid, name, exc = errors[0]
            raise RuntimeError(f"worker core {cid} failed on {name}: {exc}") from exc

    records = []
    if out_path.exists():
        with out_path.open() as fh:
            records = [json.loads(line) for line in fh if line.strip()]
    return records


def load_grad_counts(path):
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        data = json.load(fh)
    models = data.get("models", data)
    out = {}
    for name, entry in models.items():
        if isinstance(entry, dict):
            grads = entry.get("gradients", {})
            if isinstance(grads, dict) and isinstance(grads.get("total"), (int, float)):
                out[name] = float(grads["total"])
    return out


def format_markdown(summaries, shared_veclift_loc, show_raw_seconds=False):
    raw_hdr = " Raw Saved (s / %) |" if show_raw_seconds else ""
    raw_sep = "---:|" if show_raw_seconds else ""
    lines = [
        f"Shared `libs/veclift/` core (excluded from per-pass own LOC): **{shared_veclift_loc}** LOC.",
        "",
        f"| Arm | Own LOC | OK/Fail/Inc/TO | All GM | Fam GM | v3 Eff % |{raw_hdr} Helped (>5/>20/>2x) | Regr (<0.95/<0.80) | Top 3 (`off/on`) |",
        f"|---|---:|---|---:|---:|---:|{raw_sep}---|---|---|",
    ]
    for s in sorted(
        summaries,
        key=lambda x: x["all_gm_ratio"] if math.isfinite(x["all_gm_ratio"]) else 0.0,
        reverse=True,
    ):
        top3 = ", ".join(f"{t['model']} {t['ratio']:.2f}x" for t in s["top3"])
        eff = f"{s['eff_total_pct']:+.2f}%" if s["eff_total_pct"] is not None else "n/a"
        fam_gm = f"{s['fam_gm_ratio']:.3f}x" if math.isfinite(s["fam_gm_ratio"]) else "n/a"
        all_gm = f"{s['all_gm_ratio']:.3f}x" if math.isfinite(s["all_gm_ratio"]) else "n/a"
        raw_col = ""
        if show_raw_seconds:
            if s["legacy_saved_s"] is not None:
                raw_col = f" {s['legacy_saved_s']:+.1f}s ({s['legacy_saved_pct']:+.1f}%) |"
            else:
                raw_col = " n/a |"
        lines.append(
            f"| `{s['arm']}` | {s['own_loc']} | {s['n_ok']}/{s['n_fail']}/{s['n_incomplete']}/{s['n_timeout']} "
            f"| {all_gm} | {fam_gm} | {eff} |{raw_col} "
            f"{s['helped_gt5']}/{s['helped_gt20']}/{s['helped_gt2x']} "
            f"| {s['regressed_lt95']}/{s['regressed_lt80']} | {top3} |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdb", type=pathlib.Path)
    ap.add_argument("out_dir", type=pathlib.Path)
    ap.add_argument("--bin", type=pathlib.Path, required=True, help="path to bench_grad")
    ap.add_argument("--arms", default="", help="comma-separated list (default: all)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup-ms", type=int, default=150)
    ap.add_argument("--measure-ms", type=int, default=200)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--load-limit", type=float, default=3.0)
    ap.add_argument("--filter", default="")
    ap.add_argument("--models-limit", type=int, default=0)
    ap.add_argument("--pin-cores", default=None, metavar="CORES")
    ap.add_argument(
        "--force",
        action="store_true",
        help="discard existing manifest.json and per-arm JSONL files before running",
    )
    ap.add_argument(
        "--show-raw-seconds",
        action="store_true",
        help="include optional total seconds saved weighted by benchmark-points.json.gz gradients.total",
    )
    ap.add_argument(
        "--benchmark-points",
        type=pathlib.Path,
        default=REPO / "docs/internal/artifacts/benchmark-points.json.gz",
        help="gradient-count artifact used when --show-raw-seconds is set",
    )
    args = ap.parse_args()

    binary = args.bin.resolve()
    arms = (
        [a.strip() for a in args.arms.split(",") if a.strip()]
        if args.arms
        else list(DEFAULT_ARMS)
    )
    pin_cores = parse_pin_cores(args.pin_cores) if args.pin_cores else None
    taskset_path = shutil.which("taskset") if pin_cores else None
    grad_counts = (
        load_grad_counts(args.benchmark_points)
        if args.show_raw_seconds and args.benchmark_points.exists()
        else None
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    work = args.out_dir / "work"
    work.mkdir(exist_ok=True)
    cases = corpus_cases(args.pdb, "all")
    selected = [n for n in sorted(cases) if args.filter in n]
    if args.models_limit:
        selected = selected[: args.models_limit]

    runner = Runner(args.out_dir)
    shared_veclift_loc = SHARED_VECLIFT_CORE_LOC
    manifest = dict(
        binary=str(binary),
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        arms=arms,
        n_models=len(selected),
        rounds=args.rounds,
        warmup_ms=args.warmup_ms,
        measure_ms=args.measure_ms,
        points=1,
        timeout=args.timeout,
        pin_cores=pin_cores,
        shared_veclift_loc=shared_veclift_loc,
        started=time.ctime(),
    )
    validate_or_prepare_out_dir(args.out_dir, manifest, args.force)
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    summaries = []
    for arm in arms:
        print(f"=== ablate_roi: {arm} ({len(selected)} models, {args.rounds}r) ===", flush=True)
        out_path = args.out_dir / f"{arm}.jsonl"
        records = run_ablation_arm(
            arm=arm,
            binary=binary,
            selected=selected,
            cases=cases,
            out_path=out_path,
            work=work,
            runner=runner,
            rounds=args.rounds,
            warmup_ms=args.warmup_ms,
            measure_ms=args.measure_ms,
            timeout=args.timeout,
            load_limit=args.load_limit,
            pin_cores=pin_cores,
            taskset_path=taskset_path,
        )
        summaries.append(
            summarize_arm(
                arm,
                records,
                expected_rounds=args.rounds,
                requested_models=selected,
                grad_counts=grad_counts,
            )
        )

    md = format_markdown(
        summaries, shared_veclift_loc, show_raw_seconds=args.show_raw_seconds
    )
    (args.out_dir / "summary.json").write_text(
        json.dumps(
            dict(shared_veclift_loc=shared_veclift_loc, arms=summaries),
            indent=2,
        )
    )
    (args.out_dir / "summary.md").write_text(md)
    print(md, flush=True)


if __name__ == "__main__":
    main()
