#!/usr/bin/env python3
"""Compare two metrics.json scorecards and classify the candidate move.

Verdicts follow docs/hill-climbing.md:
  - COMPRESS: passes all hard invariants, keeps speed flat-or-faster, and
    strictly reduces code size, LOC, build cost, or architectural surface area.
  - LAYER_LOWER: passes all hard invariants, adds bounded code only when it
    delivers a general speed win, reduces a higher-layer mechanism count, or
    explicitly records unlocked deletions for the next cycle.
  - REJECT: fails correctness, causes a >+5% regression, fails the blind
    held-out aggregate veto, or adds complexity without qualifying gain.

Optionally appends a structured entry to a JSONL ledger so kept and rejected
hypotheses are never silently lost or repeated.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
from typing import Any

COMPRESS = "COMPRESS"
LAYER_LOWER = "LAYER_LOWER"
REJECT = "REJECT"

UNITY_KEYS = (
    "op_opcodes",
    "stanlir_op_kinds",
    "stanlir_passes",
    "aot_jit_mirrors",
    "dispatch_tiers",
)
HIGHER_LAYER_KEYS = ("op_opcodes", "aot_jit_mirrors", "dispatch_tiers")


def _get(card: dict[str, Any], *keys: str) -> Any:
  cur: Any = card
  for k in keys:
    if not isinstance(cur, dict) or k not in cur:
      return None
    cur = cur[k]
  return cur


def _delta(base: Any, cand: Any) -> Any:
  if base is None or cand is None:
    return None
  return cand - base


def _pct_delta(base: Any, cand: Any) -> float | None:
  if base is None or cand is None or base == 0:
    return None
  return round((cand - base) / base * 100.0, 4)


def compute_deltas(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
  unity_d = {k: _delta(_get(base, "unity", k), _get(cand, "unity", k)) for k in UNITY_KEYS}
  base_text = _get(base, "simplicity", "library", "text_bytes")
  cand_text = _get(cand, "simplicity", "library", "text_bytes")
  base_loc = _get(base, "simplicity", "loc", "total")
  cand_loc = _get(cand, "simplicity", "loc", "total")
  base_fn = _get(base, "simplicity", "loc", "max_function_loc", "loc")
  cand_fn = _get(cand, "simplicity", "loc", "max_function_loc", "loc")
  base_rss = _get(base, "build_cost", "peak_tu_rss_mib")
  cand_rss = _get(cand, "build_cost", "peak_tu_rss_mib")
  base_build = _get(base, "build_cost", "serial_build_sec")
  cand_build = _get(cand, "build_cost", "serial_build_sec")
  base_tar = _get(base, "build_cost", "tarball_bytes")
  cand_tar = _get(cand, "build_cost", "tarball_bytes")

  perf: dict[str, Any] = {}
  for arch in ("arm64", "x86_64"):
    entry = _get(cand, "performance", arch)
    if isinstance(entry, dict):
      perf[arch] = {
          "median_pct": entry.get("median_pct"),
          "geomean_pct": entry.get("geomean_pct"),
          "n_gt_5pct": entry.get("n_gt_5pct", 0),
          "n_fail": entry.get("n_fail", 0),
          "worst_delta_pct": entry.get("worst_delta_pct"),
      }
    else:
      perf[arch] = None

  idioms = _get(cand, "performance", "idioms")
  idioms_delta = idioms.get("geomean_delta_pct") if isinstance(idioms, dict) else None
  if idioms_delta is None:
    idioms_delta = _pct_delta(
        _get(base, "performance", "idioms", "geomean_ns"),
        _get(cand, "performance", "idioms", "geomean_ns"),
    )

  return {
      "text_bytes": _delta(base_text, cand_text),
      "text_pct": _pct_delta(base_text, cand_text),
      "loc_total": _delta(base_loc, cand_loc),
      "max_function_loc": _delta(base_fn, cand_fn),
      "peak_tu_rss_mib": _delta(base_rss, cand_rss),
      "serial_build_sec": _delta(base_build, cand_build),
      "tarball_bytes": _delta(base_tar, cand_tar),
      "unity": unity_d,
      "performance": perf,
      "idioms_geomean_delta_pct": idioms_delta,
  }


def _is_finite_num(v: Any) -> bool:
  return isinstance(v, (int, float)) and not isinstance(v, bool) and (v == v) and abs(v) != float("inf")


def _is_nonneg_int(v: Any) -> bool:
  return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _is_pos_int(v: Any) -> bool:
  return isinstance(v, int) and not isinstance(v, bool) and v >= 1


def _validate_heldout(
    heldout: dict[str, Any] | None,
    *,
    max_regression_pct: float,
    heldout_max_geomean_pct: float,
    require_heldout: bool,
) -> list[str]:
  if heldout is None:
    return ["heldout_veto:missing_evidence"] if require_heldout else []
  if not isinstance(heldout, dict) or not heldout:
    return ["heldout_veto:empty_or_invalid"]
  errs: list[str] = []
  if heldout.get("pass") is not True:
    errs.append("heldout_veto:failed_or_missing_pass")
  if not _is_pos_int(heldout.get("n_ok")):
    errs.append("heldout_veto:missing_or_zero_n_ok")
  has_nf = "n_fail" in heldout and heldout["n_fail"] is not None
  has_nfd = "n_failed" in heldout and heldout["n_failed"] is not None
  if not has_nf and not has_nfd:
    errs.append("heldout_veto:missing_n_fail")
  else:
    if has_nf and not _is_nonneg_int(heldout["n_fail"]):
      errs.append("heldout_veto:invalid_n_fail")
    elif has_nf and heldout["n_fail"] > 0:
      errs.append(f"heldout_veto:failures={heldout['n_fail']}")
    if has_nfd and not _is_nonneg_int(heldout["n_failed"]):
      errs.append("heldout_veto:invalid_n_failed")
    elif has_nfd and heldout["n_failed"] > 0:
      errs.append(f"heldout_veto:failures={heldout['n_failed']}")
  if "n_value_mismatch" in heldout and heldout["n_value_mismatch"] is not None:
    if not _is_nonneg_int(heldout["n_value_mismatch"]):
      errs.append("heldout_veto:invalid_value_mismatch")
    elif heldout["n_value_mismatch"] > 0:
      errs.append(f"heldout_veto:value_mismatch={heldout['n_value_mismatch']}")
  hg = heldout.get("geomean")
  if hg is None:
    hg = heldout.get("geomean_pct")
  if not _is_finite_num(hg):
    errs.append("heldout_veto:missing_or_nonfinite_geomean")
  elif hg > heldout_max_geomean_pct:
    errs.append(f"heldout_veto:geomean={hg:+.2f}%")
  hw = heldout.get("worst_delta")
  if hw is None:
    hw = heldout.get("worst_delta_pct")
  if not _is_finite_num(hw):
    errs.append("heldout_veto:missing_or_nonfinite_worst_delta")
  elif hw > max_regression_pct:
    errs.append(f"heldout_veto:worst_delta={hw:+.2f}%")
  ng5 = heldout.get("n_gt_5pct")
  if not _is_nonneg_int(ng5):
    errs.append("heldout_veto:missing_or_invalid_n_gt_5pct")
  elif ng5 > 0:
    errs.append(f"heldout_veto:n_gt_5pct={ng5}")
  return errs


def classify(
    base: dict[str, Any],
    cand: dict[str, Any],
    *,
    heldout: dict[str, Any] | None = None,
    max_regression_pct: float = 5.0,
    compress_speed_tol_pct: float = 0.5,
    layer_lower_win_pct: float = 1.0,
    max_layer_lower_loc: int = 400,
    heldout_max_geomean_pct: float = 0.5,
    require_heldout: bool = True,
    allow_partial: bool = False,
) -> dict[str, Any]:
  """Classify candidate relative to baseline under Pareto + hard ratchets."""
  deltas = compute_deltas(base, cand)
  reasons: list[str] = []
  hard_fail = False
  provisional = False

  # 1. Correctness invariant (fail closed unless allow_partial explicitly set).
  corr_ok = _get(cand, "correctness", "ok")
  if corr_ok is False:
    hard_fail = True
    reasons.append("correctness_failed")
  elif corr_ok is not True:
    if allow_partial:
      provisional = True
      reasons.append("provisional:missing_correctness_evidence")
    else:
      hard_fail = True
      reasons.append("missing_correctness_evidence")

  has_perf_evidence = False
  for arch in ("arm64", "x86_64"):
    entry = _get(cand, "performance", arch)
    if isinstance(entry, dict):
      c_ok = entry.get("n_ok")
      c_fail = entry.get("n_fail")
      c_med = entry.get("median_pct")
      c_geo = entry.get("geomean_pct")
      c_worst = entry.get("worst_delta_pct")
      c_ng5 = entry.get("n_gt_5pct")
      if (
          _is_pos_int(c_ok)
          and _is_finite_num(c_med)
          and _is_finite_num(c_geo)
          and _is_finite_num(c_worst)
          and _is_nonneg_int(c_ng5)
      ):
        has_perf_evidence = True
      if c_fail is not None:
        if not _is_nonneg_int(c_fail):
          hard_fail = True
          reasons.append(f"{arch}_invalid_n_fail")
        else:
          b_fail = _get(base, "performance", arch, "n_fail")
          base_floor = b_fail if _is_nonneg_int(b_fail) else 0
          if c_fail > base_floor:
            hard_fail = True
            reasons.append(f"{arch}_new_failures:{c_fail - base_floor}")
      if c_ng5 is not None and not _is_nonneg_int(c_ng5):
        hard_fail = True
        reasons.append(f"{arch}_invalid_n_gt_5pct")
  if not has_perf_evidence:
    if allow_partial:
      provisional = True
      reasons.append("provisional:missing_performance_evidence")
    else:
      hard_fail = True
      reasons.append("missing_performance_evidence")

  # 2. Zero non-alignment regression > +5% invariant (reject non-finite metrics).
  for arch in ("arm64", "x86_64"):
    p = deltas["performance"][arch]
    if not p:
      continue
    for metric_key in ("median_pct", "geomean_pct", "worst_delta_pct"):
      val = p.get(metric_key)
      if val is not None and not _is_finite_num(val):
        hard_fail = True
        reasons.append(f"{arch}_nonfinite_{metric_key}")
    if _is_nonneg_int(p.get("n_gt_5pct")) and p["n_gt_5pct"] > 0:
      hard_fail = True
      reasons.append(f"{arch}_regressions_gt_{max_regression_pct:g}pct:{p['n_gt_5pct']}")
    worst = p.get("worst_delta_pct")
    if _is_finite_num(worst) and worst > max_regression_pct:
      hard_fail = True
      reasons.append(f"{arch}_worst_delta:{worst:+.2f}%")

  # 3. Blind held-out aggregate veto (fail closed unless explicitly waived).
  ho_errs = _validate_heldout(
      heldout,
      max_regression_pct=max_regression_pct,
      heldout_max_geomean_pct=heldout_max_geomean_pct,
      require_heldout=require_heldout and not allow_partial,
  )
  if ho_errs:
    hard_fail = True
    reasons.extend(ho_errs)
  elif heldout is None:
    provisional = True
    reasons.append("provisional:missing_heldout_evidence")

  gen = cand.get("generalization") or {}
  net_concepts = gen.get("net_concepts_delta")
  if net_concepts is None:
    net_concepts = sum(v for v in deltas["unity"].values() if v is not None)
  improved_count = (gen.get("idioms_improved") or 0) + (gen.get("models_improved") or 0)
  gen_ratio = (
      round(improved_count / max(1, abs(net_concepts)), 3) if improved_count > 0 else None
  )

  if hard_fail:
    return {
        "verdict": REJECT,
        "provisional": provisional,
        "reasons": reasons,
        "generalization_ratio": gen_ratio,
        "deltas": deltas,
    }

  # Evaluate speed signals across measured architectures & basis idioms.
  speed_deltas: list[float] = []
  for arch in ("arm64", "x86_64"):
    p = deltas["performance"][arch]
    if p:
      for k in ("median_pct", "geomean_pct"):
        if p.get(k) is not None:
          speed_deltas.append(float(p[k]))
  idioms_d = deltas["idioms_geomean_delta_pct"]
  speed_flat_or_faster = all(d <= compress_speed_tol_pct for d in speed_deltas) and (
      idioms_d is None or idioms_d <= compress_speed_tol_pct
  )
  has_speed_win = any(d <= -layer_lower_win_pct for d in speed_deltas) or (
      idioms_d is not None and idioms_d <= -layer_lower_win_pct
  )

  # Strict Pareto non-regression across every measured compression axis.
  unity_d = deltas["unity"]
  axis_checks: list[tuple[str, float | int | None, float]] = [
      ("text_bytes", deltas["text_bytes"], 0.0),
      ("loc", deltas["loc_total"], 0.0),
      ("max_function_loc", deltas["max_function_loc"], 0.0),
      ("peak_tu_rss_mib", deltas["peak_tu_rss_mib"], 0.0),
      ("serial_build_sec", deltas["serial_build_sec"], 0.0),
      ("tarball_bytes", deltas["tarball_bytes"], 0.0),
  ]
  for k in UNITY_KEYS:
    axis_checks.append((f"unity.{k}", unity_d.get(k), 0.0))

  reduced_axes: list[str] = []
  regressed_axes: list[str] = []
  for label, val, tol in axis_checks:
    if val is None:
      continue
    if val < -tol:
      reduced_axes.append(f"{label}:{val:+}")
    elif val > tol:
      regressed_axes.append(f"{label}:{val:+}")

  higher_layer_reduced = any(
      unity_d.get(k) is not None and unity_d[k] < 0 for k in HIGHER_LAYER_KEYS
  )
  loc_added = deltas["loc_total"] or 0
  unlocked_loc = gen.get("unlocked_deletions_loc") or 0

  if speed_flat_or_faster and reduced_axes and not regressed_axes:
    reasons.append("pareto_compression:" + ",".join(reduced_axes))
    return {
        "verdict": COMPRESS,
        "provisional": provisional,
        "reasons": reasons,
        "generalization_ratio": gen_ratio,
        "deltas": deltas,
    }

  if loc_added <= max_layer_lower_loc and (
      has_speed_win or higher_layer_reduced or unlocked_loc > 0
  ):
    if has_speed_win:
      reasons.append("general_speed_win")
    if higher_layer_reduced:
      reasons.append("higher_layer_mechanism_reduced")
    if unlocked_loc > 0:
      reasons.append(f"unlocked_deletions_loc:{unlocked_loc}")
    return {
        "verdict": LAYER_LOWER,
        "provisional": provisional,
        "reasons": reasons,
        "generalization_ratio": gen_ratio,
        "deltas": deltas,
    }

  if loc_added > max_layer_lower_loc:
    reasons.append(f"loc_growth_exceeds_cap:{loc_added}>{max_layer_lower_loc}")
  if not speed_flat_or_faster:
    reasons.append("speed_regression_beyond_tolerance")
  if regressed_axes:
    reasons.append("compression_axis_regressed:" + ",".join(regressed_axes))
  if not reduced_axes and not has_speed_win and not higher_layer_reduced:
    reasons.append("no_pareto_or_layer_lowering_gain")
  return {
      "verdict": REJECT,
      "provisional": provisional,
      "reasons": reasons or ["no_qualifying_improvement"],
      "generalization_ratio": gen_ratio,
      "deltas": deltas,
  }


def append_ledger(
    ledger_path: pathlib.Path,
    *,
    hypothesis: str,
    base: dict[str, Any],
    cand: dict[str, Any],
    result: dict[str, Any],
    note: str | None = None,
) -> dict[str, Any]:
  entry = {
      "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
      "hypothesis": hypothesis,
      "verdict": result["verdict"],
      "reasons": result["reasons"],
      "baseline_sha": _get(base, "meta", "git_sha"),
      "candidate_sha": _get(cand, "meta", "git_sha"),
      "generalization_ratio": result["generalization_ratio"],
      "deltas": result["deltas"],
      "note": note or "",
  }
  ledger_path.parent.mkdir(parents=True, exist_ok=True)
  with ledger_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(entry, sort_keys=True) + "\n")
  return entry


def format_markdown(result: dict[str, Any], hypothesis: str = "") -> str:
  d = result["deltas"]
  lines = [f"### Scorecard verdict: **{result['verdict']}**"]
  if hypothesis:
    lines.append(f"- Hypothesis: {hypothesis}")
  lines.append(f"- Reasons: {', '.join(result['reasons'])}")
  if result.get("generalization_ratio") is not None:
    lines.append(f"- Generalization ratio: `{result['generalization_ratio']}`")
  lines.extend(["", "| Metric | Delta |", "| --- | ---: |"])
  for label, val in (
      ("`.text` bytes", d["text_bytes"]),
      ("non-comment LOC", d["loc_total"]),
      ("max function LOC", d["max_function_loc"]),
      ("peak TU RSS (MiB)", d["peak_tu_rss_mib"]),
      ("serial build (s)", d["serial_build_sec"]),
      ("basis-idiom geomean (%)", d["idioms_geomean_delta_pct"]),
  ):
    if val is not None:
      lines.append(f"| {label} | `{val:+}` |")
  for arch in ("arm64", "x86_64"):
    p = d["performance"][arch]
    if p and p.get("geomean_pct") is not None:
      lines.append(f"| {arch} geomean (%) | `{p['geomean_pct']:+.3f}%` |")
  for k, v in d["unity"].items():
    if v is not None:
      lines.append(f"| unity.{k} | `{v:+d}` |")
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("baseline", type=pathlib.Path)
  ap.add_argument("candidate", type=pathlib.Path)
  ap.add_argument("--heldout-json", type=pathlib.Path, default=None)
  ap.add_argument("--hypothesis", default="")
  ap.add_argument("--note", default="")
  ap.add_argument("--ledger", type=pathlib.Path, default=None)
  ap.add_argument("--max-regression-pct", type=float, default=5.0)
  ap.add_argument("--max-layer-lower-loc", type=int, default=400)
  ap.add_argument("--allow-partial", action="store_true")
  ap.add_argument("--allow-missing-heldout", action="store_true")
  ap.add_argument("--markdown", action="store_true")
  args = ap.parse_args(argv)

  base = json.loads(args.baseline.read_text(encoding="utf-8"))
  cand = json.loads(args.candidate.read_text(encoding="utf-8"))
  heldout = (
      json.loads(args.heldout_json.read_text(encoding="utf-8"))
      if args.heldout_json
      else None
  )
  result = classify(
      base,
      cand,
      heldout=heldout,
      max_regression_pct=args.max_regression_pct,
      max_layer_lower_loc=args.max_layer_lower_loc,
      require_heldout=not args.allow_missing_heldout,
      allow_partial=args.allow_partial,
  )
  if args.ledger:
    append_ledger(
        args.ledger,
        hypothesis=args.hypothesis,
        base=base,
        cand=cand,
        result=result,
        note=args.note,
    )
  if args.markdown:
    print(format_markdown(result, args.hypothesis))
  else:
    print(json.dumps(result, indent=2, sort_keys=True))
  return 0 if result["verdict"] != REJECT else 1


if __name__ == "__main__":
  sys.exit(main())
