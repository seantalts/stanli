#!/usr/bin/env python3
"""Compare two metrics.json scorecards and classify the candidate move.

Verdicts follow docs/hill-climbing.md:
  - COMPRESS: passes all hard invariants, keeps speed flat-or-faster, and
    strictly reduces source simplicity, LOC, build cost, or architectural
    surface area.
  - LAYER_LOWER: passes all hard invariants, adds bounded code only when it
    delivers a general speed win, reduces a higher-layer mechanism count, or
    explicitly records unlocked deletions for the next cycle.
  - REJECT: fails correctness, regresses family-deduplicated 10%-capped
    effective total time (`effective_total_delta_pct > 0.0%`), has a verified
    per-model regression >+3.0% (models >+3.0% are flagged for pinned 7r/15r
    recheck) or any >+5.0% hard regression, fails the blind held-out aggregate
    veto, exceeds binary `.text` growth/hard-cap guardrails (>+10% per
    overnight session or >2x anchor by default), or adds complexity without
    qualifying gain.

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
STROKE_1 = "stroke1"
STROKE_2 = "stroke2"
BANNED_MIXED_KINDS = frozenset({"mixed_perf_debloat", "mixed"})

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
  base_rt_loc = _get(base, "simplicity", "loc", "runtime_plus_veclift")
  cand_rt_loc = _get(cand, "simplicity", "loc", "runtime_plus_veclift")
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
          "family_geomean_pct": entry.get("family_geomean_pct"),
          "effective_total_delta_pct": entry.get("effective_total_delta_pct"),
          "raw_total_ms": entry.get("raw_total_ms"),
          "raw_total_pct": entry.get("raw_total_pct"),
          "n_gt_3pct": entry.get("n_gt_3pct"),
          "n_gt_5pct": entry.get("n_gt_5pct", 0),
          "models_gt_3pct": entry.get("models_gt_3pct"),
          "n_verified_gt_3pct": entry.get("n_verified_gt_3pct"),
          "max_verified_model_delta_pct": entry.get("max_verified_model_delta_pct"),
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

  rt_loc_delta = _delta(base_rt_loc, cand_rt_loc)
  loc_total_delta = _delta(base_loc, cand_loc)
  best_geo_win = _best_geomean_win_pct(perf, idioms_delta)
  scoped_loc = rt_loc_delta if rt_loc_delta is not None else loc_total_delta
  loc_per_geo = (
      round(scoped_loc / best_geo_win, 3)
      if scoped_loc is not None and scoped_loc > 0 and best_geo_win > 0.0
      else None
  )

  return {
      "text_bytes": _delta(base_text, cand_text),
      "text_pct": _pct_delta(base_text, cand_text),
      "loc_total": loc_total_delta,
      "runtime_plus_veclift_loc": rt_loc_delta,
      "loc_per_geomean_pct": loc_per_geo,
      "best_geomean_win_pct": round(best_geo_win, 4) if best_geo_win > 0.0 else None,
      "max_function_loc": _delta(base_fn, cand_fn),
      "peak_tu_rss_mib": _delta(base_rss, cand_rss),
      "serial_build_sec": _delta(base_build, cand_build),
      "tarball_bytes": _delta(base_tar, cand_tar),
      "unity": unity_d,
      "performance": perf,
      "idioms_geomean_delta_pct": idioms_delta,
  }


def _best_geomean_win_pct(
    perf: dict[str, Any] | None,
    idioms_delta: float | None,
) -> float:
  """Return the largest positive geomean speedup magnitude (in %) across inputs."""
  wins: list[float] = []
  if isinstance(perf, dict):
    for arch in ("arm64", "x86_64"):
      p = perf.get(arch)
      if isinstance(p, dict):
        gm = p.get("geomean_pct")
        if _is_finite_num(gm) and gm < 0:
          wins.append(-float(gm))
  if _is_finite_num(idioms_delta) and idioms_delta < 0:
    wins.append(-float(idioms_delta))
  return max(wins) if wins else 0.0


def _normalize_cycle_stroke(cycle_stroke: str | None) -> tuple[str | None, str | None]:
  if cycle_stroke is None:
    return None, None
  norm = str(cycle_stroke).strip().lower()
  if not norm:
    return None, None
  if norm in BANNED_MIXED_KINDS:
    return norm, f"banned_mixed_cycle:{norm}"
  if norm in (STROKE_1, "1", "stroke-1", "stroke_1"):
    return STROKE_1, None
  if norm in (STROKE_2, "2", "stroke-2", "stroke_2"):
    return STROKE_2, None
  return norm, f"invalid_cycle_stroke:{cycle_stroke}"


def _is_finite_num(v: Any) -> bool:
  return isinstance(v, (int, float)) and not isinstance(v, bool) and (v == v) and abs(v) != float("inf")


def _is_nonneg_int(v: Any) -> bool:
  return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _is_pos_int(v: Any) -> bool:
  return isinstance(v, int) and not isinstance(v, bool) and v >= 1


def _check_v3_perf_gates(
    arch: str,
    p: dict[str, Any],
    *,
    max_regression_pct: float,
    max_verified_regression_pct: float,
    max_effective_total_delta_pct: float,
) -> tuple[list[str], list[dict[str, Any]]]:
  """Enforce v3 effective total-time and verified per-model regression caps."""
  errs: list[str] = []
  recheck_flags: list[dict[str, Any]] = []

  eff_total = p.get("effective_total_delta_pct")
  if eff_total is not None:
    if not _is_finite_num(eff_total):
      errs.append(f"{arch}_nonfinite_effective_total_delta_pct")
    elif float(eff_total) > max_effective_total_delta_pct:
      errs.append(
          f"{arch}_effective_total_regression:"
          f"{float(eff_total):+.4f}%>{max_effective_total_delta_pct:+.2f}%"
      )

  fam_geo = p.get("family_geomean_pct")
  if fam_geo is not None and not _is_finite_num(fam_geo):
    errs.append(f"{arch}_nonfinite_family_geomean_pct")

  n_ver_gt3 = p.get("n_verified_gt_3pct")
  if n_ver_gt3 is not None:
    if not _is_nonneg_int(n_ver_gt3):
      errs.append(f"{arch}_invalid_n_verified_gt_3pct")
    elif n_ver_gt3 > 0:
      errs.append(
          f"{arch}_verified_regressions_gt_{max_verified_regression_pct:g}pct:{n_ver_gt3}"
      )

  max_ver = p.get("max_verified_model_delta_pct")
  if max_ver is not None:
    if not _is_finite_num(max_ver):
      errs.append(f"{arch}_nonfinite_max_verified_model_delta_pct")
    elif float(max_ver) > max_verified_regression_pct:
      errs.append(
          f"{arch}_max_verified_model_delta:"
          f"{float(max_ver):+.2f}%>{max_verified_regression_pct:g}%"
      )

  n_gt3 = p.get("n_gt_3pct")
  if n_gt3 is not None and not _is_nonneg_int(n_gt3):
    errs.append(f"{arch}_invalid_n_gt_3pct")

  raw_flagged = p.get("models_gt_3pct")
  unverified_models: list[dict[str, Any]] = []
  if isinstance(raw_flagged, list):
    for item in raw_flagged:
      if not isinstance(item, dict):
        continue
      d_val = item.get("delta_pct")
      if not _is_finite_num(d_val) or float(d_val) <= max_verified_regression_pct:
        continue
      if item.get("verified") is True:
        if n_ver_gt3 is None and max_ver is None:
          errs.append(
              f"{arch}_verified_model_regression:{item.get('model', '<unknown>')}"
              f"={float(d_val):+.2f}%>{max_verified_regression_pct:g}%"
          )
      else:
        unverified_models.append(item)

  ver_count = n_ver_gt3 if _is_nonneg_int(n_ver_gt3) else 0
  unverified_count = (
      len(unverified_models)
      if unverified_models
      else (max(0, n_gt3 - ver_count) if _is_nonneg_int(n_gt3) else 0)
  )
  worst = p.get("worst_delta_pct")
  if (
      unverified_count == 0
      and n_gt3 is None
      and raw_flagged is None
      and max_ver is None
      and n_ver_gt3 is None
      and _is_finite_num(worst)
      and max_verified_regression_pct < float(worst) <= max_regression_pct
  ):
    unverified_count = 1

  if unverified_count > 0:
    recheck_flags.append({
        "arch": arch,
        "reason": f"{arch}_needs_pinned_recheck_gt_{max_verified_regression_pct:g}pct",
        "count": unverified_count,
        "models": unverified_models,
        "recommended_rounds": [7, 15],
    })

  return errs, recheck_flags


def _validate_heldout(
    heldout: dict[str, Any] | None,
    *,
    max_regression_pct: float,
    heldout_max_geomean_pct: float,
    require_heldout: bool,
    max_effective_total_delta_pct: float = 0.0,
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
  heff = heldout.get("effective_total_delta_pct")
  if heff is not None:
    if not _is_finite_num(heff):
      errs.append("heldout_veto:nonfinite_effective_total_delta_pct")
    elif float(heff) > max_effective_total_delta_pct:
      errs.append(f"heldout_veto:effective_total_delta_pct={float(heff):+.2f}%")
  return errs


def _validate_targeted_abba(
    abba: Any,
    *,
    max_regression_pct: float,
    required: bool,
) -> tuple[bool | None, list[str]]:
  """Validate a targeted-family ABBA pre-gate report for a track."""
  if abba is None:
    if required:
      return False, ["targeted_abba_gate:missing"]
    return None, []
  if not isinstance(abba, dict) or not abba:
    return False, ["targeted_abba_gate:empty_or_invalid"]
  errs: list[str] = []
  family = abba.get("family")
  if not isinstance(family, str) or not family.strip():
    errs.append("targeted_abba_gate:missing_family")
  if not _is_pos_int(abba.get("n_ok")):
    errs.append("targeted_abba_gate:missing_or_zero_n_ok")
  n_fail = abba.get("n_fail")
  if not _is_nonneg_int(n_fail):
    errs.append("targeted_abba_gate:invalid_n_fail")
  elif n_fail > 0:
    errs.append(f"targeted_abba_gate:failures={n_fail}")
  n_gt5 = abba.get("n_gt_5pct")
  if not _is_nonneg_int(n_gt5):
    errs.append("targeted_abba_gate:invalid_n_gt_5pct")
  elif n_gt5 > 0:
    errs.append(f"targeted_abba_gate:n_gt_5pct={n_gt5}")
  worst = abba.get("worst_delta_pct")
  if not _is_finite_num(worst):
    errs.append("targeted_abba_gate:missing_or_nonfinite_worst_delta")
  elif worst > max_regression_pct:
    errs.append(f"targeted_abba_gate:worst_delta={worst:+.2f}%")
  geo = abba.get("geomean_pct")
  if geo is not None and not _is_finite_num(geo):
    errs.append("targeted_abba_gate:nonfinite_geomean")
  elif _is_finite_num(geo) and geo > max_regression_pct:
    errs.append(f"targeted_abba_gate:geomean={geo:+.2f}%")
  return (len(errs) == 0), errs


def _check_binary_size_guardrails(
    base_text: Any,
    cand_text: Any,
    *,
    night_start_text_bytes: int | None,
    max_nightly_text_growth_pct: float,
    anchor_text_bytes: int | None,
    max_text_multiplier: float,
    max_text_bytes: int | None,
    allow_partial: bool = False,
) -> tuple[dict[str, Any], list[str], bool]:
  """Enforce nightly `.text` growth cap and absolute hard cap."""
  errs: list[str] = []
  provisional_missing: list[str] = []
  if not _is_finite_num(max_nightly_text_growth_pct) or max_nightly_text_growth_pct < 0.0:
    errs.append(f"binary_size_invalid_nightly_growth_pct:{max_nightly_text_growth_pct}")
  if not _is_finite_num(max_text_multiplier) or max_text_multiplier < 1.0:
    errs.append(f"binary_size_invalid_multiplier:{max_text_multiplier}")
  if night_start_text_bytes is not None and not _is_pos_int(night_start_text_bytes):
    errs.append(f"binary_size_invalid_night_start:{night_start_text_bytes}")
  if anchor_text_bytes is not None and not _is_pos_int(anchor_text_bytes):
    errs.append(f"binary_size_invalid_anchor:{anchor_text_bytes}")
  if max_text_bytes is not None and not _is_pos_int(max_text_bytes):
    errs.append(f"binary_size_invalid_max_bytes:{max_text_bytes}")

  if cand_text is None:
    if allow_partial:
      provisional_missing.append("provisional:binary_size_missing_candidate")
    else:
      errs.append("binary_size_missing_candidate")
  elif not _is_finite_num(cand_text) or cand_text <= 0:
    errs.append(f"binary_size_invalid_candidate:{cand_text}")
  if base_text is not None and (not _is_finite_num(base_text) or base_text <= 0):
    errs.append(f"binary_size_invalid_baseline:{base_text}")

  nightly_ref = night_start_text_bytes if _is_pos_int(night_start_text_bytes) else (
      int(base_text) if _is_finite_num(base_text) and base_text > 0 else None
  )
  if nightly_ref is None:
    if allow_partial:
      provisional_missing.append("provisional:binary_size_missing_nightly_ref")
    else:
      errs.append("binary_size_missing_nightly_ref")
  nightly_limit: float | None = None
  nightly_growth_pct: float | None = None
  if (
      nightly_ref is not None
      and _is_finite_num(max_nightly_text_growth_pct)
      and max_nightly_text_growth_pct >= 0.0
  ):
    nightly_limit = nightly_ref * (1.0 + float(max_nightly_text_growth_pct) / 100.0)
    if _is_finite_num(cand_text) and cand_text > 0:
      nightly_growth_pct = round((cand_text - nightly_ref) / nightly_ref * 100.0, 4)
      if cand_text > nightly_limit:
        errs.append(
            f"binary_size_nightly_cap:{int(cand_text)}>{int(nightly_limit)}"
            f"({nightly_growth_pct:+.2f}%>{max_nightly_text_growth_pct:g}%)"
        )

  hard_caps: list[int] = []
  if _is_pos_int(max_text_bytes):
    hard_caps.append(max_text_bytes)
  if (
      _is_pos_int(anchor_text_bytes)
      and _is_finite_num(max_text_multiplier)
      and max_text_multiplier >= 1.0
  ):
    hard_caps.append(int(anchor_text_bytes * float(max_text_multiplier)))
  hard_cap = min(hard_caps) if hard_caps else None
  if hard_cap is not None and _is_finite_num(cand_text) and cand_text > hard_cap:
    errs.append(f"binary_size_hard_cap:{int(cand_text)}>{hard_cap}")

  info = {
      "candidate_text_bytes": cand_text,
      "nightly_ref_text_bytes": nightly_ref,
      "nightly_growth_pct": nightly_growth_pct,
      "max_nightly_text_growth_pct": max_nightly_text_growth_pct,
      "nightly_limit_text_bytes": int(nightly_limit) if nightly_limit is not None else None,
      "anchor_text_bytes": anchor_text_bytes,
      "max_text_multiplier": max_text_multiplier,
      "hard_cap_text_bytes": hard_cap,
      "ok": len(errs) == 0 and len(provisional_missing) == 0,
  }
  if provisional_missing:
    return info, errs + provisional_missing, (len(errs) == 0)
  return info, errs, False


def evaluate_track(
    track: dict[str, Any],
    *,
    max_regression_pct: float = 5.0,
    max_verified_regression_pct: float = 3.0,
    max_effective_total_delta_pct: float = 0.0,
    compress_speed_tol_pct: float = 0.5,
    layer_lower_win_pct: float = 1.0,
    max_layer_lower_loc: int = 400,
    cycle_stroke: str | None = None,
    max_loc_per_geomean_pct: float = 250.0,
) -> dict[str, Any]:
  """Evaluate one individual track separately as COMPRESS or LAYER_LOWER."""
  if not isinstance(track, dict):
    return {
        "id": "<invalid>",
        "declared_kind": None,
        "stroke": None,
        "verdict": REJECT,
        "reasons": ["track_invalid_object"],
        "tradeoffs": [],
        "targeted_abba_ok": None,
        "text_bytes_delta": None,
        "loc_delta": None,
        "runtime_plus_veclift_loc_delta": None,
        "unity_delta": {},
    }
  tid = track.get("id")
  if not isinstance(tid, str) or not tid.strip():
    tid = "<unnamed>"
  declared = track.get("kind")
  track_stroke = track.get("stroke")
  reasons: list[str] = []
  tradeoffs: list[str] = []
  hard_fail = False

  if isinstance(declared, str) and declared.strip().lower() in BANNED_MIXED_KINDS:
    hard_fail = True
    reasons.append(f"banned_mixed_track_kind:{declared}")
  elif declared not in (COMPRESS, LAYER_LOWER):
    hard_fail = True
    reasons.append(f"invalid_declared_kind:{declared}")
  if track_stroke is not None and (
      isinstance(track_stroke, bool) or track_stroke not in (1, 2)
  ):
    hard_fail = True
    reasons.append(f"invalid_track_stroke:{track_stroke}")
  if tid == "<unnamed>":
    hard_fail = True
    reasons.append("missing_track_id")

  if track_stroke == 2 and declared != COMPRESS:
    hard_fail = True
    reasons.append(f"track_stroke_kind_mismatch:stroke=2,kind={declared}")
  elif track_stroke == 1 and declared != LAYER_LOWER:
    hard_fail = True
    reasons.append(f"track_stroke_kind_mismatch:stroke=1,kind={declared}")
  if cycle_stroke == STROKE_2:
    if declared != COMPRESS or track_stroke == 1:
      hard_fail = True
      reasons.append("mixed_track_disallowed_in_stroke2")
  elif cycle_stroke == STROKE_1:
    if declared != LAYER_LOWER or track_stroke == 2:
      hard_fail = True
      reasons.append("mixed_track_disallowed_in_stroke1")

  def _opt_num(key: str) -> float | int | None:
    nonlocal hard_fail
    val = track.get(key)
    if val is None:
      return None
    if not _is_finite_num(val):
      hard_fail = True
      reasons.append(f"nonfinite_{key}")
      return None
    return val

  text_d = _opt_num("text_bytes_delta")
  loc_d = _opt_num("loc_delta")
  rt_loc_d = _opt_num("runtime_plus_veclift_loc_delta")
  max_fn_d = _opt_num("max_function_loc_delta")
  rss_d = _opt_num("peak_tu_rss_mib_delta")
  build_d = _opt_num("serial_build_sec_delta")
  tar_d = _opt_num("tarball_bytes_delta")
  idioms_d = _opt_num("idioms_geomean_delta_pct")
  unlocked_loc = _opt_num("unlocked_deletions_loc") or 0

  raw_unity = track.get("unity")
  unity_d: dict[str, int | None] = {}
  if raw_unity is not None:
    if not isinstance(raw_unity, dict):
      hard_fail = True
      reasons.append("invalid_unity_dict")
    else:
      for k, v in raw_unity.items():
        if v is None:
          unity_d[k] = None
        elif _is_finite_num(v) and isinstance(v, int):
          unity_d[k] = v
        else:
          hard_fail = True
          reasons.append(f"invalid_unity_{k}")

  is_template_collapse = bool(
      track.get("is_template_collapse") or track.get("hot_template")
  )
  abba_ok, abba_errs = _validate_targeted_abba(
      track.get("targeted_abba"),
      max_regression_pct=max_regression_pct,
      required=is_template_collapse,
  )
  if abba_errs:
    hard_fail = True
    reasons.extend(abba_errs)

  speed_deltas: list[float] = []
  perf = track.get("performance")
  if perf is not None and not isinstance(perf, dict):
    hard_fail = True
    reasons.append("invalid_performance_dict")
    perf = None
  if isinstance(perf, dict):
    for arch in ("arm64", "x86_64"):
      p = perf.get(arch)
      if p is None:
        continue
      if not isinstance(p, dict) or not p:
        hard_fail = True
        reasons.append(f"{arch}_invalid_perf_entry")
        continue
      if not _is_pos_int(p.get("n_ok")):
        hard_fail = True
        reasons.append(f"{arch}_missing_or_zero_n_ok")
      n_fail = p.get("n_fail")
      if not _is_nonneg_int(n_fail):
        hard_fail = True
        reasons.append(f"{arch}_invalid_n_fail")
      elif n_fail > 0:
        hard_fail = True
        reasons.append(f"{arch}_failures:{n_fail}")
      n_gt5 = p.get("n_gt_5pct")
      if not _is_nonneg_int(n_gt5):
        hard_fail = True
        reasons.append(f"{arch}_invalid_n_gt_5pct")
      elif n_gt5 > 0:
        hard_fail = True
        reasons.append(f"{arch}_regressions_gt_{max_regression_pct:g}pct:{n_gt5}")
      worst = p.get("worst_delta_pct")
      if not _is_finite_num(worst):
        hard_fail = True
        reasons.append(f"{arch}_missing_or_nonfinite_worst_delta_pct")
      elif worst > max_regression_pct:
        hard_fail = True
        reasons.append(f"{arch}_worst_delta:{worst:+.2f}%")
      has_agg = False
      for mk in ("median_pct", "geomean_pct"):
        mv = p.get(mk)
        if mv is not None:
          if not _is_finite_num(mv):
            hard_fail = True
            reasons.append(f"{arch}_nonfinite_{mk}")
          else:
            has_agg = True
            speed_deltas.append(float(mv))
      if not has_agg:
        hard_fail = True
        reasons.append(f"{arch}_missing_aggregate_perf_metric")
      v3_errs, _ = _check_v3_perf_gates(
          arch,
          p,
          max_regression_pct=max_regression_pct,
          max_verified_regression_pct=max_verified_regression_pct,
          max_effective_total_delta_pct=max_effective_total_delta_pct,
      )
      if v3_errs:
        hard_fail = True
        reasons.extend(v3_errs)

  if idioms_d is not None:
    speed_deltas.append(float(idioms_d))

  if hard_fail:
    return {
        "id": tid,
        "declared_kind": declared,
        "stroke": track_stroke,
        "verdict": REJECT,
        "reasons": reasons,
        "tradeoffs": tradeoffs,
        "targeted_abba_ok": abba_ok,
        "text_bytes_delta": text_d,
        "loc_delta": loc_d,
        "runtime_plus_veclift_loc_delta": rt_loc_d,
        "unity_delta": unity_d,
    }

  axis_checks: list[tuple[str, float | int | None]] = [
      ("loc", loc_d),
      ("max_function_loc", max_fn_d),
      ("peak_tu_rss_mib", rss_d),
      ("serial_build_sec", build_d),
      ("tarball_bytes", tar_d),
  ]
  for k, v in unity_d.items():
    axis_checks.append((f"unity.{k}", v))
  reduced_axes = [f"{k}:{v:+}" for k, v in axis_checks if v is not None and v < 0]
  regressed_axes = [f"{k}:{v:+}" for k, v in axis_checks if v is not None and v > 0]
  speed_flat_or_faster = all(d <= compress_speed_tol_pct for d in speed_deltas)
  has_speed_win = any(d <= -layer_lower_win_pct for d in speed_deltas)
  higher_layer_reduced = any(
      unity_d.get(k) is not None and unity_d[k] < 0 for k in HIGHER_LAYER_KEYS
  )
  scoped_loc_d = rt_loc_d if rt_loc_d is not None else loc_d
  best_geo_win = _best_geomean_win_pct(perf, idioms_d)
  strict_stroke2 = cycle_stroke == STROKE_2 or track_stroke == 2
  strict_stroke1 = cycle_stroke == STROKE_1 or track_stroke == 1

  if declared == COMPRESS:
    if strict_stroke2:
      if scoped_loc_d is None:
        reasons.append("stroke2_missing_runtime_plus_veclift_loc_delta")
      elif scoped_loc_d >= 0:
        reasons.append(f"stroke2_requires_negative_loc:{scoped_loc_d:+}")
      if not speed_flat_or_faster:
        reasons.append("speed_regression_beyond_tolerance")
      non_loc_reg = [r for r in regressed_axes if not r.startswith("loc:")]
      if non_loc_reg:
        reasons.append("compression_axis_regressed:" + ",".join(non_loc_reg))
      if not reasons:
        reasons.append(f"strict_stroke2:loc={scoped_loc_d:+}")
        return {
            "id": tid,
            "declared_kind": declared,
            "stroke": track_stroke or 2,
            "verdict": COMPRESS,
            "reasons": reasons,
            "tradeoffs": tradeoffs,
            "targeted_abba_ok": abba_ok,
            "text_bytes_delta": text_d,
            "loc_delta": loc_d,
            "runtime_plus_veclift_loc_delta": rt_loc_d,
            "unity_delta": unity_d,
        }
      return {
          "id": tid,
          "declared_kind": declared,
          "stroke": track_stroke or 2,
          "verdict": REJECT,
          "reasons": reasons,
          "tradeoffs": tradeoffs,
          "targeted_abba_ok": abba_ok,
          "text_bytes_delta": text_d,
          "loc_delta": loc_d,
          "runtime_plus_veclift_loc_delta": rt_loc_d,
          "unity_delta": unity_d,
      }
    if speed_flat_or_faster and reduced_axes and not regressed_axes:
      reasons.append("track_compress:" + ",".join(reduced_axes))
      return {
          "id": tid,
          "declared_kind": declared,
          "stroke": track_stroke,
          "verdict": COMPRESS,
          "reasons": reasons,
          "tradeoffs": tradeoffs,
          "targeted_abba_ok": abba_ok,
          "text_bytes_delta": text_d,
          "loc_delta": loc_d,
          "runtime_plus_veclift_loc_delta": rt_loc_d,
          "unity_delta": unity_d,
      }
    if not speed_flat_or_faster:
      reasons.append("speed_regression_beyond_tolerance")
    if regressed_axes:
      reasons.append("compression_axis_regressed:" + ",".join(regressed_axes))
    if not reduced_axes:
      reasons.append("no_compression_gain")
    return {
        "id": tid,
        "declared_kind": declared,
        "stroke": track_stroke,
        "verdict": REJECT,
        "reasons": reasons,
        "tradeoffs": tradeoffs,
        "targeted_abba_ok": abba_ok,
        "text_bytes_delta": text_d,
        "loc_delta": loc_d,
        "runtime_plus_veclift_loc_delta": rt_loc_d,
        "unity_delta": unity_d,
    }

  # declared == LAYER_LOWER
  if loc_d is None and rt_loc_d is None:
    reasons.append("missing_loc_delta")
    return {
        "id": tid,
        "declared_kind": declared,
        "stroke": track_stroke,
        "verdict": REJECT,
        "reasons": reasons,
        "tradeoffs": tradeoffs,
        "targeted_abba_ok": abba_ok,
        "text_bytes_delta": text_d,
        "loc_delta": loc_d,
        "runtime_plus_veclift_loc_delta": rt_loc_d,
        "unity_delta": unity_d,
    }
  loc_added = scoped_loc_d if scoped_loc_d is not None else 0
  roi_ok = True
  if strict_stroke1 and loc_added > 0:
    if best_geo_win < layer_lower_win_pct:
      roi_ok = False
      reasons.append(f"stroke1_no_geomean_win:{best_geo_win:.3f}%<{layer_lower_win_pct:.3f}%")
    else:
      ratio = loc_added / best_geo_win
      if ratio > max_loc_per_geomean_pct:
        roi_ok = False
        reasons.append(
            f"stroke1_roi_exceeds_cap:{ratio:.1f}>{max_loc_per_geomean_pct:.1f}_loc_per_pct"
        )
  if roi_ok and loc_added <= max_layer_lower_loc and (
      has_speed_win or higher_layer_reduced or unlocked_loc > 0
  ):
    if has_speed_win:
      reasons.append("general_speed_win")
    if higher_layer_reduced:
      reasons.append("higher_layer_mechanism_reduced")
    if unlocked_loc > 0:
      reasons.append(f"unlocked_deletions_loc:{unlocked_loc}")
    if strict_stroke1 and loc_added > 0 and best_geo_win > 0:
      reasons.append(f"stroke1_roi:{loc_added / best_geo_win:.1f}_loc_per_pct")
    return {
        "id": tid,
        "declared_kind": declared,
        "stroke": track_stroke or (1 if strict_stroke1 else None),
        "verdict": LAYER_LOWER,
        "reasons": reasons,
        "tradeoffs": tradeoffs,
        "targeted_abba_ok": abba_ok,
        "text_bytes_delta": text_d,
        "loc_delta": loc_d,
        "runtime_plus_veclift_loc_delta": rt_loc_d,
        "unity_delta": unity_d,
    }
  if loc_added > max_layer_lower_loc:
    reasons.append(f"loc_growth_exceeds_cap:{loc_added}>{max_layer_lower_loc}")
  if not has_speed_win and not higher_layer_reduced and unlocked_loc <= 0:
    reasons.append("no_layer_lowering_gain")
  return {
      "id": tid,
      "declared_kind": declared,
      "stroke": track_stroke,
      "verdict": REJECT,
      "reasons": reasons,
      "tradeoffs": tradeoffs,
      "targeted_abba_ok": abba_ok,
      "text_bytes_delta": text_d,
      "loc_delta": loc_d,
      "runtime_plus_veclift_loc_delta": rt_loc_d,
      "unity_delta": unity_d,
  }


def evaluate_tracks(
    tracks: list[dict[str, Any]],
    *,
    max_regression_pct: float = 5.0,
    max_verified_regression_pct: float = 3.0,
    max_effective_total_delta_pct: float = 0.0,
    compress_speed_tol_pct: float = 0.5,
    layer_lower_win_pct: float = 1.0,
    max_layer_lower_loc: int = 400,
    cycle_stroke: str | None = None,
    max_loc_per_geomean_pct: float = 250.0,
) -> dict[str, Any]:
  """Score each track individually so COMPRESS and LAYER_LOWER stay distinct."""
  if not isinstance(tracks, list) or not tracks:
    return {
        "tracks": [],
        "summary": {
            "n_tracks": 0,
            "n_compress": 0,
            "n_layer_lower": 0,
            "n_reject": 0,
            "compress_text_bytes_delta": None,
            "compress_loc_delta": None,
            "layer_lower_text_bytes_delta": None,
            "layer_lower_loc_delta": None,
            "targeted_abba_passed": 0,
            "targeted_abba_failed": 0,
        },
        "all_passed": False,
        "error": "tracks_empty_or_invalid",
    }
  results = [
      evaluate_track(
          t,
          max_regression_pct=max_regression_pct,
          max_verified_regression_pct=max_verified_regression_pct,
          max_effective_total_delta_pct=max_effective_total_delta_pct,
          compress_speed_tol_pct=compress_speed_tol_pct,
          layer_lower_win_pct=layer_lower_win_pct,
          max_layer_lower_loc=max_layer_lower_loc,
          cycle_stroke=cycle_stroke,
          max_loc_per_geomean_pct=max_loc_per_geomean_pct,
      )
      for t in tracks
  ]

  def _sum_delta(kind: str, field: str) -> int | float | None:
    vals = [r[field] for r in results if r["declared_kind"] == kind and r[field] is not None]
    return sum(vals) if vals else None

  abba_passed = sum(1 for r in results if r["targeted_abba_ok"] is True)
  abba_failed = sum(1 for r in results if r["targeted_abba_ok"] is False)
  summary = {
      "n_tracks": len(results),
      "n_compress": sum(1 for r in results if r["verdict"] == COMPRESS),
      "n_layer_lower": sum(1 for r in results if r["verdict"] == LAYER_LOWER),
      "n_reject": sum(1 for r in results if r["verdict"] == REJECT),
      "compress_text_bytes_delta": _sum_delta(COMPRESS, "text_bytes_delta"),
      "compress_loc_delta": _sum_delta(COMPRESS, "loc_delta"),
      "layer_lower_text_bytes_delta": _sum_delta(LAYER_LOWER, "text_bytes_delta"),
      "layer_lower_loc_delta": _sum_delta(LAYER_LOWER, "loc_delta"),
      "targeted_abba_passed": abba_passed,
      "targeted_abba_failed": abba_failed,
  }
  return {
      "tracks": results,
      "summary": summary,
      "all_passed": all(r["verdict"] != REJECT for r in results),
  }


def classify(
    base: dict[str, Any],
    cand: dict[str, Any],
    *,
    heldout: dict[str, Any] | None = None,
    tracks: list[dict[str, Any]] | None = None,
    max_regression_pct: float = 5.0,
    max_verified_regression_pct: float = 3.0,
    max_effective_total_delta_pct: float = 0.0,
    compress_speed_tol_pct: float = 0.5,
    layer_lower_win_pct: float = 1.0,
    max_layer_lower_loc: int = 400,
    heldout_max_geomean_pct: float = 0.5,
    require_heldout: bool = True,
    allow_partial: bool = False,
    cycle_stroke: str | None = None,
    max_loc_per_geomean_pct: float = 250.0,
    night_start_text_bytes: int | None = None,
    max_nightly_text_growth_pct: float = 10.0,
    anchor_text_bytes: int | None = None,
    max_text_multiplier: float = 2.0,
    max_text_bytes: int | None = None,
) -> dict[str, Any]:
  """Classify candidate relative to baseline under Pareto + hard ratchets."""
  deltas = compute_deltas(base, cand)
  reasons: list[str] = []
  recheck_flags: list[dict[str, Any]] = []
  hard_fail = False
  provisional = False

  norm_stroke, stroke_err = _normalize_cycle_stroke(cycle_stroke)
  if stroke_err is not None:
    hard_fail = True
    reasons.append(stroke_err)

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
    v3_errs, arch_flags = _check_v3_perf_gates(
        arch,
        p,
        max_regression_pct=max_regression_pct,
        max_verified_regression_pct=max_verified_regression_pct,
        max_effective_total_delta_pct=max_effective_total_delta_pct,
    )
    if v3_errs:
      hard_fail = True
      reasons.extend(v3_errs)
    recheck_flags.extend(arch_flags)

  # 3. Blind held-out aggregate veto (fail closed unless explicitly waived).
  ho_errs = _validate_heldout(
      heldout,
      max_regression_pct=max_regression_pct,
      heldout_max_geomean_pct=heldout_max_geomean_pct,
      require_heldout=require_heldout and not allow_partial,
      max_effective_total_delta_pct=max_effective_total_delta_pct,
  )
  if ho_errs:
    hard_fail = True
    reasons.extend(ho_errs)
  elif heldout is None:
    provisional = True
    reasons.append("provisional:missing_heldout_evidence")

  # 3.5. Binary `.text` size hard guardrails (removed from Pareto frontier):
  #      at most +10% growth per overnight session and <= 2x anchor hard cap.
  binary_size_info, bin_msgs, bin_provisional = _check_binary_size_guardrails(
      _get(base, "simplicity", "library", "text_bytes"),
      _get(cand, "simplicity", "library", "text_bytes"),
      night_start_text_bytes=night_start_text_bytes,
      max_nightly_text_growth_pct=max_nightly_text_growth_pct,
      anchor_text_bytes=anchor_text_bytes,
      max_text_multiplier=max_text_multiplier,
      max_text_bytes=max_text_bytes,
      allow_partial=allow_partial,
  )
  if bin_msgs:
    if bin_provisional:
      provisional = True
    else:
      hard_fail = True
    reasons.extend(bin_msgs)

  gen = cand.get("generalization") or {}
  net_concepts = gen.get("net_concepts_delta")
  if net_concepts is None:
    net_concepts = sum(v for v in deltas["unity"].values() if v is not None)
  improved_count = (gen.get("idioms_improved") or 0) + (gen.get("models_improved") or 0)
  gen_ratio = (
      round(improved_count / max(1, abs(net_concepts)), 3) if improved_count > 0 else None
  )

  # 4. Optional per-track Pareto accounting and targeted-family ABBA pre-gates.
  track_accounting: dict[str, Any] | None = None
  if tracks is not None:
    if not isinstance(tracks, list) or not tracks:
      hard_fail = True
      reasons.append("tracks_empty_or_invalid")
    else:
      track_accounting = evaluate_tracks(
          tracks,
          max_regression_pct=max_regression_pct,
          max_verified_regression_pct=max_verified_regression_pct,
          max_effective_total_delta_pct=max_effective_total_delta_pct,
          compress_speed_tol_pct=compress_speed_tol_pct,
          layer_lower_win_pct=layer_lower_win_pct,
          max_layer_lower_loc=max_layer_lower_loc,
          cycle_stroke=norm_stroke,
          max_loc_per_geomean_pct=max_loc_per_geomean_pct,
      )
      for tr in track_accounting["tracks"]:
        if tr["verdict"] == REJECT:
          hard_fail = True
          reasons.append(f"track_rejected:{tr['id']}")
      # Reconcile track-claimed LOC (and any claimed text_bytes) deltas against
      # the measured scorecard so contradictory claims cannot hide a regression.
      trs = track_accounting["tracks"]
      for sc_key, tr_key, tag, optional in (
          ("text_bytes", "text_bytes_delta", "text_bytes", True),
          ("loc_total", "loc_delta", "loc", False),
          ("runtime_plus_veclift_loc", "runtime_plus_veclift_loc_delta", "runtime_plus_veclift_loc", False),
      ):
        measured = deltas.get(sc_key)
        if measured is None:
          continue
        if optional and all(tr[tr_key] is None for tr in trs):
          continue
        if any(tr[tr_key] is None for tr in trs):
          hard_fail = True
          reasons.append(f"track_reconciliation:missing_{tag}_delta")
        else:
          claimed = sum(tr[tr_key] for tr in trs)
          if claimed != measured:
            hard_fail = True
            reasons.append(
                f"track_reconciliation:{tag}_mismatch(claimed={claimed:+},measured={measured:+})"
            )
      for uk in UNITY_KEYS:
        claimed_vals = [
            tr["unity_delta"][uk]
            for tr in trs
            if tr["unity_delta"].get(uk) is not None
        ]
        if not claimed_vals:
          continue
        measured_u = deltas["unity"].get(uk)
        if measured_u is None:
          hard_fail = True
          reasons.append(f"track_reconciliation:unity.{uk}_unmeasured")
        else:
          claimed_u = sum(claimed_vals)
          if claimed_u != measured_u:
            hard_fail = True
            reasons.append(
                f"track_reconciliation:unity.{uk}_mismatch(claimed={claimed_u:+},measured={measured_u:+})"
            )

  # 5. Strictly separated Stroke-1 (ROI-bounded) and pure Stroke-2 (net -LOC).
  scoped_loc_d = (
      deltas["runtime_plus_veclift_loc"]
      if deltas["runtime_plus_veclift_loc"] is not None
      else deltas["loc_total"]
  )
  if norm_stroke == STROKE_2:
    if scoped_loc_d is None:
      hard_fail = True
      reasons.append("stroke2_missing_runtime_plus_veclift_loc_delta")
    elif scoped_loc_d >= 0:
      hard_fail = True
      reasons.append(f"stroke2_requires_negative_loc:{scoped_loc_d:+}")
  elif norm_stroke == STROKE_1 and scoped_loc_d is not None and scoped_loc_d > 0:
    if scoped_loc_d > max_layer_lower_loc:
      hard_fail = True
      reasons.append(f"loc_growth_exceeds_cap:{scoped_loc_d}>{max_layer_lower_loc}")
    best_win = deltas["best_geomean_win_pct"] or 0.0
    if best_win < layer_lower_win_pct:
      hard_fail = True
      reasons.append(f"stroke1_no_geomean_win:{best_win:.3f}%<{layer_lower_win_pct:.3f}%")
    else:
      roi = scoped_loc_d / best_win
      if roi > max_loc_per_geomean_pct:
        hard_fail = True
        reasons.append(
            f"stroke1_roi_exceeds_cap:{roi:.1f}>{max_loc_per_geomean_pct:.1f}_loc_per_pct"
        )

  def _result(verdict: str, out_reasons: list[str], *, include_stroke: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "verdict": verdict,
        "provisional": provisional,
        "reasons": out_reasons,
        "recheck_required": bool(recheck_flags),
        "recheck_flags": recheck_flags,
        "generalization_ratio": gen_ratio,
        "binary_size_guardrail": binary_size_info,
        "deltas": deltas,
    }
    if include_stroke:
      payload["cycle_stroke"] = norm_stroke
    if track_accounting is not None:
      payload["track_accounting"] = track_accounting
    return payload

  if hard_fail:
    return _result(REJECT, reasons)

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

  # Strict Pareto non-regression across every measured compression axis
  # (binary `.text` size is enforced via the hard guardrails above).
  unity_d = deltas["unity"]
  axis_checks: list[tuple[str, float | int | None, float]] = [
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
  loc_added = scoped_loc_d if scoped_loc_d is not None else 0
  unlocked_loc = gen.get("unlocked_deletions_loc") or 0

  if norm_stroke == STROKE_2:
    non_loc_regressed = [r for r in regressed_axes if not r.startswith("loc:")]
    if speed_flat_or_faster and not non_loc_regressed and (
        scoped_loc_d is not None and scoped_loc_d < 0
    ):
      reasons.append(f"strict_stroke2:loc={scoped_loc_d:+}")
      return _result(COMPRESS, reasons)
    if not speed_flat_or_faster:
      reasons.append("speed_regression_beyond_tolerance")
    if non_loc_regressed:
      reasons.append("compression_axis_regressed:" + ",".join(non_loc_regressed))
    return _result(REJECT, reasons or ["stroke2_failed"])

  if speed_flat_or_faster and reduced_axes and not regressed_axes:
    reasons.append("pareto_compression:" + ",".join(reduced_axes))
    return _result(COMPRESS, reasons)

  if loc_added <= max_layer_lower_loc and (
      has_speed_win or higher_layer_reduced or unlocked_loc > 0
  ):
    if has_speed_win:
      reasons.append("general_speed_win")
    if higher_layer_reduced:
      reasons.append("higher_layer_mechanism_reduced")
    if unlocked_loc > 0:
      reasons.append(f"unlocked_deletions_loc:{unlocked_loc}")
    return _result(LAYER_LOWER, reasons)

  # When per-track accounting was supplied, every individual track passed its
  # own COMPRESS or LAYER_LOWER Pareto rule, and track deltas reconciled with
  # the measured scorecard, allow the combined branch.
  if track_accounting is not None and track_accounting["all_passed"]:
    s = track_accounting["summary"]
    non_loc_regressed = [r for r in regressed_axes if not r.startswith("loc:")]
    if not non_loc_regressed and (
        s["n_layer_lower"] > 0 or speed_flat_or_faster
    ):
      reasons.append(
          f"per_track_pareto_passed:compress={s['n_compress']},layer_lower={s['n_layer_lower']}"
      )
      overall = (
          LAYER_LOWER
          if s["n_layer_lower"] > 0
          else COMPRESS
      )
      return _result(overall, reasons, include_stroke=False)

  if loc_added > max_layer_lower_loc:
    reasons.append(f"loc_growth_exceeds_cap:{loc_added}>{max_layer_lower_loc}")
  if not speed_flat_or_faster:
    reasons.append("speed_regression_beyond_tolerance")
  if regressed_axes:
    reasons.append("compression_axis_regressed:" + ",".join(regressed_axes))
  if not reduced_axes and not has_speed_win and not higher_layer_reduced:
    reasons.append("no_pareto_or_layer_lowering_gain")
  return _result(REJECT, reasons or ["no_qualifying_improvement"])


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
  if result.get("recheck_flags"):
    flag_desc = ", ".join(
        f"{f['arch']}:{f['count']} model(s)" for f in result["recheck_flags"]
    )
    lines.append(f"- Pinned 7r/15r recheck required (>+3%): {flag_desc}")
  lines.extend(["", "| Metric | Delta |", "| --- | ---: |"])
  if d.get("text_bytes") is not None:
    pct = f" ({d['text_pct']:+.2f}%)" if d.get("text_pct") is not None else ""
    lines.append(f"| `.text` bytes (guardrail) | `{d['text_bytes']:+}{pct}` |")
  for label, val in (
      ("non-comment LOC", d["loc_total"]),
      ("`runtime/`+`libs/veclift/` LOC", d.get("runtime_plus_veclift_loc")),
      ("LOC per geomean %", d.get("loc_per_geomean_pct")),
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
    if p and p.get("family_geomean_pct") is not None:
      lines.append(f"| {arch} family geomean (%) | `{p['family_geomean_pct']:+.3f}%` |")
    if p and p.get("effective_total_delta_pct") is not None:
      lines.append(
          f"| {arch} effective total (10%-capped, %) | `{p['effective_total_delta_pct']:+.3f}%` |"
      )
    if p and p.get("raw_total_pct") is not None:
      raw_ms = p.get("raw_total_ms")
      ms_part = f"{raw_ms:+.3f} ms, " if raw_ms is not None else ""
      lines.append(f"| {arch} raw total (info) | `{ms_part}{p['raw_total_pct']:+.3f}%` |")
    if p and p.get("max_verified_model_delta_pct") is not None:
      lines.append(
          f"| {arch} max verified model Δ (%) | `{p['max_verified_model_delta_pct']:+.2f}%` |"
      )
  for k, v in d["unity"].items():
    if v is not None:
      lines.append(f"| unity.{k} | `{v:+d}` |")
  ta = result.get("track_accounting")
  if isinstance(ta, dict) and ta.get("tracks"):
    s = ta["summary"]
    lines.extend([
        "",
        "#### Per-track Pareto accounting",
        f"- `COMPRESS`: `{s['n_compress']}` track(s) "
        f"(text `{s['compress_text_bytes_delta']}`, loc `{s['compress_loc_delta']}`)",
        f"- `LAYER_LOWER`: `{s['n_layer_lower']}` track(s) "
        f"(text `{s['layer_lower_text_bytes_delta']}`, loc `{s['layer_lower_loc_delta']}`)",
        f"- Targeted ABBA pre-gates: `{s['targeted_abba_passed']}` pass, "
        f"`{s['targeted_abba_failed']}` fail",
        "",
        "| Track | Declared | Verdict | Text Δ | LOC Δ | Pre-gate | Tradeoffs |",
        "| --- | --- | --- | ---: | ---: | --- | --- |",
    ])
    for tr in ta["tracks"]:
      gate = (
          "pass"
          if tr["targeted_abba_ok"] is True
          else "fail"
          if tr["targeted_abba_ok"] is False
          else "-"
      )
      td = "-" if tr["text_bytes_delta"] is None else f"{tr['text_bytes_delta']:+}"
      ld = "-" if tr["loc_delta"] is None else f"{tr['loc_delta']:+}"
      to = ", ".join(tr["tradeoffs"]) if tr["tradeoffs"] else "-"
      lines.append(
          f"| {tr['id']} | {tr['declared_kind']} | **{tr['verdict']}** | `{td}` | `{ld}` | {gate} | {to} |"
      )
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("baseline", type=pathlib.Path)
  ap.add_argument("candidate", type=pathlib.Path)
  ap.add_argument("--heldout-json", type=pathlib.Path, default=None)
  ap.add_argument(
      "--tracks-json",
      type=pathlib.Path,
      default=None,
      help="Optional JSON list (or {\"tracks\": [...]}) for per-track Pareto accounting.",
  )
  ap.add_argument("--hypothesis", default="")
  ap.add_argument("--note", default="")
  ap.add_argument("--ledger", type=pathlib.Path, default=None)
  ap.add_argument("--max-regression-pct", type=float, default=5.0)
  ap.add_argument(
      "--max-verified-regression-pct",
      type=float,
      default=3.0,
      help="Maximum allowed verified per-model regression percentage after pinned 7r/15r recheck (default: 3.0).",
  )
  ap.add_argument(
      "--max-effective-total-delta-pct",
      type=float,
      default=0.0,
      help="Maximum allowed family-deduplicated 10%%-capped effective total delta percentage (default: 0.0).",
  )
  ap.add_argument("--max-layer-lower-loc", type=int, default=400)
  ap.add_argument(
      "--night-start-text-bytes",
      type=int,
      default=None,
      help="Session-start library `.text` size in bytes for the nightly growth cap.",
  )
  ap.add_argument(
      "--max-nightly-text-growth-pct",
      type=float,
      default=10.0,
      help="Maximum allowed `.text` growth percentage per overnight session (default: 10.0).",
  )
  ap.add_argument(
      "--anchor-text-bytes",
      type=int,
      default=None,
      help="Reference anchor library `.text` size in bytes for the absolute hard cap.",
  )
  ap.add_argument(
      "--max-text-multiplier",
      type=float,
      default=2.0,
      help="Maximum allowed `.text` multiplier relative to --anchor-text-bytes (default: 2.0).",
  )
  ap.add_argument(
      "--max-text-bytes",
      type=int,
      default=None,
      help="Explicit absolute hard cap on library `.text` bytes.",
  )
  ap.add_argument(
      "--cycle-stroke",
      default=None,
      help="Enforce strict cycle stroke separation ('stroke1' or 'stroke2'; mixed kinds rejected).",
  )
  ap.add_argument(
      "--max-loc-per-geomean-pct",
      type=float,
      default=250.0,
      help="ROI cap for positive LOC in Stroke-1 cycles.",
  )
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
  tracks = None
  if args.tracks_json:
    raw_tracks = json.loads(args.tracks_json.read_text(encoding="utf-8"))
    if isinstance(raw_tracks, dict):
      if "tracks" not in raw_tracks:
        raise SystemExit(f"{args.tracks_json}: missing 'tracks' key")
      tracks = raw_tracks["tracks"]
    else:
      tracks = raw_tracks
    if not isinstance(tracks, list) or not tracks:
      raise SystemExit(f"{args.tracks_json}: tracks must be a non-empty list")
  result = classify(
      base,
      cand,
      heldout=heldout,
      tracks=tracks,
      max_regression_pct=args.max_regression_pct,
      max_verified_regression_pct=args.max_verified_regression_pct,
      max_effective_total_delta_pct=args.max_effective_total_delta_pct,
      max_layer_lower_loc=args.max_layer_lower_loc,
      require_heldout=not args.allow_missing_heldout,
      allow_partial=args.allow_partial,
      cycle_stroke=args.cycle_stroke,
      max_loc_per_geomean_pct=args.max_loc_per_geomean_pct,
      night_start_text_bytes=args.night_start_text_bytes,
      max_nightly_text_growth_pct=args.max_nightly_text_growth_pct,
      anchor_text_bytes=args.anchor_text_bytes,
      max_text_multiplier=args.max_text_multiplier,
      max_text_bytes=args.max_text_bytes,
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
