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
) -> dict[str, Any]:
  """Classify candidate relative to baseline under Pareto + hard ratchets."""
  deltas = compute_deltas(base, cand)
  reasons: list[str] = []
  hard_fail = False

  # 1. Correctness invariant.
  if _get(cand, "correctness", "ok") is False:
    hard_fail = True
    reasons.append("correctness_failed")

  for arch in ("arm64", "x86_64"):
    b_fail = _get(base, "performance", arch, "n_fail")
    c_fail = _get(cand, "performance", arch, "n_fail")
    if c_fail is not None and b_fail is not None and c_fail > b_fail:
      hard_fail = True
      reasons.append(f"{arch}_new_failures:{c_fail - b_fail}")

  # 2. Zero non-alignment regression > +5% invariant.
  for arch in ("arm64", "x86_64"):
    p = deltas["performance"][arch]
    if not p:
      continue
    if p.get("n_gt_5pct", 0) > 0:
      hard_fail = True
      reasons.append(f"{arch}_regressions_gt_{max_regression_pct:g}pct:{p['n_gt_5pct']}")
    worst = p.get("worst_delta_pct")
    if worst is not None and worst > max_regression_pct:
      hard_fail = True
      reasons.append(f"{arch}_worst_delta:{worst:+.2f}%")

  # 3. Blind held-out aggregate veto.
  if heldout is not None:
    if heldout.get("pass") is False:
      hard_fail = True
      reasons.append("heldout_veto:failed")
    hg = heldout.get("geomean")
    if hg is None:
      hg = heldout.get("geomean_pct")
    if hg is not None and hg > heldout_max_geomean_pct:
      hard_fail = True
      reasons.append(f"heldout_veto:geomean={hg:+.2f}%")
    hw = heldout.get("worst_delta")
    if hw is None:
      hw = heldout.get("worst_delta_pct")
    if hw is not None and hw > max_regression_pct:
      hard_fail = True
      reasons.append(f"heldout_veto:worst_delta={hw:+.2f}%")
    if heldout.get("n_gt_5pct", 0) > 0:
      hard_fail = True
      reasons.append(f"heldout_veto:n_gt_5pct={heldout['n_gt_5pct']}")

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

  # Evaluate simplicity / build / unity deltas.
  unity_d = deltas["unity"]
  reduced_axes: list[str] = []
  if deltas["text_bytes"] is not None and deltas["text_bytes"] < 0:
    reduced_axes.append(f"text_bytes:{deltas['text_bytes']}")
  if deltas["loc_total"] is not None and deltas["loc_total"] < 0:
    reduced_axes.append(f"loc:{deltas['loc_total']}")
  if deltas["peak_tu_rss_mib"] is not None and deltas["peak_tu_rss_mib"] < -1.0:
    reduced_axes.append(f"peak_tu_rss_mib:{deltas['peak_tu_rss_mib']:+.1f}")
  if deltas["serial_build_sec"] is not None and deltas["serial_build_sec"] < -1.0:
    reduced_axes.append(f"serial_build_sec:{deltas['serial_build_sec']:+.1f}")
  for k in UNITY_KEYS:
    if unity_d.get(k) is not None and unity_d[k] < 0:
      reduced_axes.append(f"unity.{k}:{unity_d[k]}")

  higher_layer_reduced = any(
      unity_d.get(k) is not None and unity_d[k] < 0 for k in HIGHER_LAYER_KEYS
  )
  loc_added = deltas["loc_total"] or 0
  unlocked_loc = gen.get("unlocked_deletions_loc") or 0

  # Check whether candidate grew significantly without compensating reduction.
  grew_badly = loc_added > 0 and deltas["text_bytes"] is not None and deltas["text_bytes"] > 0
  no_unity_bloat = all(v is None or v <= 0 for v in unity_d.values())

  if speed_flat_or_faster and reduced_axes and not grew_badly and no_unity_bloat:
    reasons.append("pareto_compression:" + ",".join(reduced_axes))
    return {
        "verdict": COMPRESS,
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
        "reasons": reasons,
        "generalization_ratio": gen_ratio,
        "deltas": deltas,
    }

  if loc_added > max_layer_lower_loc:
    reasons.append(f"loc_growth_exceeds_cap:{loc_added}>{max_layer_lower_loc}")
  if not speed_flat_or_faster:
    reasons.append("speed_regression_beyond_tolerance")
  if not reduced_axes and not has_speed_win and not higher_layer_reduced:
    reasons.append("no_pareto_or_layer_lowering_gain")
  if grew_badly:
    reasons.append("both_loc_and_text_increased")
  if not no_unity_bloat:
    bloated = [k for k, v in unity_d.items() if v is not None and v > 0]
    reasons.append("unity_count_increased:" + ",".join(bloated))
  return {
      "verdict": REJECT,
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
