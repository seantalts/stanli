#!/usr/bin/env python3
"""Unit tests for Hill-Climber v3 family-deduplicated 10%-capped scorecard gates."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"
if str(TOOLS) not in sys.path:
  sys.path.insert(0, str(TOOLS))

from hillclimb import compare_scorecard, scorecard


def _good_heldout() -> dict:
  return {
      "pass": True,
      "n_ok": 59,
      "n_failed": 0,
      "n_value_mismatch": 0,
      "geomean": -0.2,
      "worst_delta": 1.5,
      "n_gt_5pct": 0,
  }


def _make_card(
    *,
    arm64: dict | None = None,
    x86_64: dict | None = None,
    text_bytes: int = 10000,
    loc_total: int = 10000,
    correctness_ok: bool = True,
) -> dict:
  default_arch = {
      "median_pct": 0.0,
      "geomean_pct": 0.0,
      "family_geomean_pct": 0.0,
      "effective_total_delta_pct": 0.0,
      "raw_total_ms": 0.0,
      "raw_total_pct": 0.0,
      "n_ok": 20,
      "n_fail": 0,
      "n_gt_3pct": 0,
      "n_gt_5pct": 0,
      "models_gt_3pct": [],
      "n_verified_gt_3pct": 0,
      "max_verified_model_delta_pct": None,
      "worst_delta_pct": 0.5,
  }
  return {
      "schema_version": 1,
      "meta": {"git_sha": "abc123", "timestamp": "2026-12-29T00:00:00+00:00"},
      "correctness": {"ok": correctness_ok},
      "performance": {
          "arm64": arm64 if arm64 is not None else dict(default_arch),
          "x86_64": x86_64 if x86_64 is not None else dict(default_arch),
          "idioms": None,
      },
      "simplicity": {
          "library": {"text_bytes": text_bytes, "on_disk_bytes": text_bytes * 2},
          "loc": {"total": loc_total, "max_function_loc": {"loc": 100}},
      },
      "build_cost": {"peak_tu_rss_mib": 1800.0, "serial_build_sec": 600.0},
      "unity": {
          "op_opcodes": 50,
          "stanlir_op_kinds": 30,
          "stanlir_passes": 20,
          "aot_jit_mirrors": 2,
          "dispatch_tiers": 3,
      },
      "generalization": {
          "idioms_improved": None,
          "models_improved": 15,
          "net_concepts_delta": 0,
          "unlocked_deletions_loc": None,
      },
  }


def _jsonl_row(
    model: str,
    base_ms: float,
    cand_ms: float,
    *,
    rounds: int = 3,
    core: int | None = None,
    verified: bool | None = None,
) -> str:
  # ab_bench_corpus.py stores ns/grad in samples.
  rec: dict = {
      "model": model,
      "status": "ok",
      "samples": {
          "base": [base_ms * 1e6] * rounds,
          "new": [cand_ms * 1e6] * rounds,
      },
  }
  if core is not None:
    rec["core"] = core
  if verified is not None:
    rec["verified"] = verified
  return json.dumps(rec)


class ModelFamilyTests(unittest.TestCase):
  def test_known_multi_variant_families(self) -> None:
    # ctsem_ctsm variants collapse into one family.
    for name in ("ctsem_ctsm", "ctsem_ctsm_400", "ctsem_ctsm_post4_100"):
      self.assertEqual(scorecard.model_family(name), "ctsem_ctsm")

    # covid19imperial variants collapse.
    for name in ("covid19imperial_v2", "covid19imperial_v3"):
      self.assertEqual(scorecard.model_family(name), "covid19imperial")

    # radon variants collapse.
    for name in (
        "radon_county",
        "radon_pooled",
        "radon_hierarchical_intercept_centered",
        "radon_variable_intercept_noncentered",
        "radon_variable_intercept_slope_noncentered",
    ):
      self.assertEqual(scorecard.model_family(name), "radon")

    # mcycle_gp variants collapse.
    for name in ("mcycle_gp", "mcycle_gp_accel", "mcycle_gp_400", "mcycle_gp2"):
      self.assertEqual(scorecard.model_family(name), "mcycle_gp")

    # eight_schools variants collapse.
    for name in ("eight_schools_centered", "eight_schools_noncentered"):
      self.assertEqual(scorecard.model_family(name), "eight_schools")

    # brms_* collapses to brms_<subfamily>.
    self.assertEqual(scorecard.model_family("brms_cumulative"), "brms_cumulative")
    self.assertEqual(scorecard.model_family("brms_cumulative_probit"), "brms_cumulative")
    self.assertEqual(scorecard.model_family("brms_cumulative_cauchit"), "brms_cumulative")
    self.assertEqual(scorecard.model_family("brms_gp_expquad"), "brms_gp")
    self.assertEqual(scorecard.model_family("brms_gp_matern32"), "brms_gp")
    self.assertEqual(scorecard.model_family("brms_gaussian"), "brms_gaussian")

  def test_generic_suffix_stripping_and_singletons(self) -> None:
    self.assertEqual(scorecard.model_family("my_model_100"), "my_model")
    self.assertEqual(scorecard.model_family("my_model_400"), "my_model")
    self.assertEqual(scorecard.model_family("my_model_v2"), "my_model")
    self.assertEqual(scorecard.model_family("my_model_v3"), "my_model")
    self.assertEqual(scorecard.model_family("my_model_post4_100"), "my_model")
    self.assertEqual(scorecard.model_family("my_model_centered"), "my_model")
    self.assertEqual(scorecard.model_family("my_model_noncentered"), "my_model")
    self.assertEqual(scorecard.model_family("my_model_full"), "my_model")
    self.assertEqual(scorecard.model_family("my_model_small"), "my_model")
    self.assertEqual(scorecard.model_family("my_model_v2_centered.stan"), "my_model")

    # Singletons and distinct models remain distinct.
    for singleton in (
        "diamonds",
        "kronecker_gp",
        "prophet",
        "sir",
        "bym2_offset_only",
        "examplemodels_radon_group",
        "ch11_m11_10",
        "ch11_m11_11",
    ):
      self.assertEqual(scorecard.model_family(singleton), singleton)


class CapFamilyWeightsTests(unittest.TestCase):
  def test_ctsem_at_73pct_raw_is_capped_to_10pct_and_sums_to_one(self) -> None:
    # 3 ctsem_ctsm variants = 730 ms raw (~73% of 1000 ms total).
    rows = [
        {"model": "ctsem_ctsm", "base_ms": 250.0, "cand_ms": 250.75, "delta_pct": 0.3},
        {"model": "ctsem_ctsm_400", "base_ms": 240.0, "cand_ms": 240.72, "delta_pct": 0.3},
        {"model": "ctsem_ctsm_post4_100", "base_ms": 240.0, "cand_ms": 240.72, "delta_pct": 0.3},
    ]
    # 15 independent singleton families totaling 270 ms raw (18 ms each).
    for i in range(15):
      rows.append({
          "model": f"model_fam_{i}",
          "base_ms": 18.0,
          "cand_ms": 18.0 * 0.98,
          "delta_pct": -2.0,
      })

    metrics = scorecard.compute_family_metrics(rows)
    weights = metrics["family_weights"]
    self.assertIsNotNone(weights)
    self.assertEqual(metrics["n_families"], 16)
    self.assertAlmostEqual(sum(weights.values()), 1.0, places=12)
    self.assertTrue(all(w <= 0.10 + 1e-12 for w in weights.values()))
    self.assertAlmostEqual(weights["ctsem_ctsm"], 0.10, places=12)
    self.assertIn("ctsem_ctsm", metrics["capped_families"])
    # Each of the 15 equal uncapped families shares the remaining 0.90 -> 0.06 each.
    for i in range(15):
      self.assertAlmostEqual(weights[f"model_fam_{i}"], 0.06, places=12)

    # Raw total is positive (730*0.003 - 270*0.02 = +2.19 - 5.40 = -3.21; make noise larger
    # in the next test too) — verify effective total formula exactly:
    # 0.10 * 1.003 + 0.90 * 0.98 = 0.1003 + 0.882 = 0.9823 -> -1.77%.
    self.assertAlmostEqual(metrics["effective_total_delta_pct"], -1.77, places=3)

  def test_cascading_iterative_redistribution_converges(self) -> None:
    # fam_a=700 (70%), fam_b=120 (12%), fam_c=60 (6% initially, but after capping a & b
    # to 0.10 each, remaining 0.80 * (60 / 180) = 0.2667 > 0.10, so fam_c MUST also cap!).
    family_base = {"fam_a": 700.0, "fam_b": 120.0, "fam_c": 60.0}
    for i in range(12):
      family_base[f"small_{i}"] = 10.0  # total small = 120.0

    weights = scorecard.cap_family_weights(family_base, max_family_share=0.10)
    self.assertAlmostEqual(sum(weights.values()), 1.0, places=12)
    self.assertTrue(all(w <= 0.10 + 1e-12 for w in weights.values()))
    self.assertAlmostEqual(weights["fam_a"], 0.10, places=12)
    self.assertAlmostEqual(weights["fam_b"], 0.10, places=12)
    self.assertAlmostEqual(weights["fam_c"], 0.10, places=12)
    # Remaining 0.70 splits equally across 12 small families.
    for i in range(12):
      self.assertAlmostEqual(weights[f"small_{i}"], 0.70 / 12.0, places=12)

  def test_small_family_count_and_invalid_inputs(self) -> None:
    # With 4 families and cap 0.10, uniform 0.25 preserves normalization to 1.0.
    w4 = scorecard.cap_family_weights({"a": 900.0, "b": 50.0, "c": 30.0, "d": 20.0})
    self.assertAlmostEqual(sum(w4.values()), 1.0, places=12)
    for val in w4.values():
      self.assertAlmostEqual(val, 0.25, places=12)

    # Exact 10 families with cap 0.10 -> exact 0.10 each.
    w10 = scorecard.cap_family_weights({f"f{i}": float((i + 1) * 10) for i in range(10)})
    self.assertAlmostEqual(sum(w10.values()), 1.0, places=12)
    for val in w10.values():
      self.assertAlmostEqual(val, 0.10, places=12)

    with self.assertRaises(ValueError):
      scorecard.cap_family_weights({"a": 0.0, "b": 10.0})
    with self.assertRaises(ValueError):
      scorecard.cap_family_weights({"a": 10.0}, max_family_share=0.0)


class HillclimbV3GateTests(unittest.TestCase):
  def test_pass_when_broad_models_win_and_ctsem_has_plus_0_3pct_noise(self) -> None:
    # Realistic scenario: 3 ctsem_ctsm variants = 73% of raw time with +0.3% noise,
    # while 15 other families win -0.7% (so raw total is POSITIVE, yet effective total is NEGATIVE!).
    lines = [
        _jsonl_row("ctsem_ctsm", 250.0, 250.0 * 1.003),
        _jsonl_row("ctsem_ctsm_400", 240.0, 240.0 * 1.003),
        _jsonl_row("ctsem_ctsm_post4_100", 240.0, 240.0 * 1.003),
    ]
    # 15 independent models totaling 270 ms (18 ms each), each faster by -0.7%.
    # Raw delta: +730*0.003 - 270*0.007 = +2.19 - 1.89 = +0.30 ms (+0.03% raw!).
    # Effective delta: 0.10*(+0.3%) + 0.90*(-0.7%) = +0.03% - 0.63% = -0.60% (<= 0.0%!).
    for i in range(15):
      lines.append(_jsonl_row(f"broad_model_{i}", 18.0, 18.0 * 0.993))

    with tempfile.TemporaryDirectory() as tmp:
      jl = pathlib.Path(tmp) / "results.jsonl"
      jl.write_text("\n".join(lines) + "\n", encoding="utf-8")
      summary = scorecard.parse_abba_summary(jl)

    self.assertGreater(summary["raw_total_ms"], 0.0)
    self.assertGreater(summary["raw_total_pct"], 0.0)
    self.assertAlmostEqual(summary["effective_total_delta_pct"], -0.60, places=3)
    self.assertLess(summary["family_geomean_pct"], 0.0)
    self.assertEqual(summary["n_gt_3pct"], 0)
    self.assertEqual(summary["n_verified_gt_3pct"], 0)

    base = _make_card(loc_total=10000)
    cand = _make_card(arm64=summary, x86_64=summary, loc_total=9950)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.COMPRESS)
    self.assertFalse(res["recheck_required"])
    md = compare_scorecard.format_markdown(res, "broad win despite ctsem noise")
    self.assertIn("effective total (10%-capped, %)", md)
    self.assertIn("raw total (info)", md)
    self.assertIn("family geomean (%)", md)

  def test_fail_when_effective_total_is_positive(self) -> None:
    # Even if median/geomean look slightly negative, positive effective_total_delta_pct REJECTs.
    # 3 heavy families (capped at 10% each = 30% total) regress +2.5%, while
    # 12 tiny families (70% total) improve only -0.5% -> effective total = +0.40% > 0.0%!
    lines = [
        _jsonl_row("heavy_a", 100.0, 102.5),
        _jsonl_row("heavy_b", 100.0, 102.5),
        _jsonl_row("heavy_c", 100.0, 102.5),
    ]
    for i in range(12):
      lines.append(_jsonl_row(f"tiny_{i}", 1.0, 0.995))

    with tempfile.TemporaryDirectory() as tmp:
      jl = pathlib.Path(tmp) / "pos_eff.jsonl"
      jl.write_text("\n".join(lines) + "\n", encoding="utf-8")
      summary = scorecard.parse_abba_summary(jl)

    self.assertLess(summary["median_pct"], 0.0)
    self.assertAlmostEqual(summary["effective_total_delta_pct"], 0.40, places=3)

    base = _make_card(loc_total=10000)
    cand = _make_card(arm64=summary, loc_total=9900)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)
    self.assertTrue(
        any("arm64_effective_total_regression:" in r for r in res["reasons"]),
        res["reasons"],
    )

  def test_per_model_3pct_flag_and_verified_recheck_gate(self) -> None:
    # 12 models: 11 win by -2%, 1 model (m_reg) shifts +3.6% on 3-round unpinned sweep.
    lines_3r = [_jsonl_row(f"win_{i}", 20.0, 20.0 * 0.98, rounds=3) for i in range(11)]
    lines_3r.append(_jsonl_row("m_reg", 20.0, 20.0 * 1.036, rounds=3))

    with tempfile.TemporaryDirectory() as tmp:
      p3 = pathlib.Path(tmp) / "sweep_3r.jsonl"
      p3.write_text("\n".join(lines_3r) + "\n", encoding="utf-8")
      s_unverified = scorecard.parse_abba_summary(p3)

      # Unverified >+3% (and <=+5%) flags for pinned 7r/15r recheck without hard-failing.
      self.assertEqual(s_unverified["n_gt_3pct"], 1)
      self.assertEqual(s_unverified["n_verified_gt_3pct"], 0)
      self.assertIsNone(s_unverified["max_verified_model_delta_pct"])

      base = _make_card(loc_total=10000)
      cand_unv = _make_card(arm64=s_unverified, loc_total=10100)
      res_unv = compare_scorecard.classify(base, cand_unv, heldout=_good_heldout())
      self.assertEqual(res_unv["verdict"], compare_scorecard.LAYER_LOWER)
      self.assertTrue(res_unv["recheck_required"])
      self.assertEqual(res_unv["recheck_flags"][0]["count"], 1)
      self.assertEqual(res_unv["recheck_flags"][0]["models"][0]["model"], "m_reg")
      md_unv = compare_scorecard.format_markdown(res_unv)
      self.assertIn("Pinned 7r/15r recheck required", md_unv)

      # Pinned 7-round recheck confirms real +3.4% regression -> REJECT!
      recheck_bad = pathlib.Path(tmp) / "recheck_7r_bad.jsonl"
      recheck_bad.write_text(
          _jsonl_row("m_reg", 20.0, 20.0 * 1.034, rounds=7, core=2) + "\n",
          encoding="utf-8",
      )
      s_ver_bad = scorecard.parse_abba_summary(p3, recheck_path=recheck_bad)
      self.assertEqual(s_ver_bad["n_verified_gt_3pct"], 1)
      self.assertAlmostEqual(s_ver_bad["max_verified_model_delta_pct"], 3.4, places=2)
      cand_bad = _make_card(arm64=s_ver_bad, loc_total=10100)
      res_bad = compare_scorecard.classify(base, cand_bad, heldout=_good_heldout())
      self.assertEqual(res_bad["verdict"], compare_scorecard.REJECT)
      self.assertTrue(
          any("arm64_verified_regressions_gt_3pct:1" in r for r in res_bad["reasons"]),
          res_bad["reasons"],
      )
      self.assertTrue(
          any("arm64_max_verified_model_delta:+3.40%>3%" in r for r in res_bad["reasons"]),
          res_bad["reasons"],
      )

      # Pinned 7-round recheck clears m_reg to +0.8% -> PASS with no recheck flags!
      recheck_ok = pathlib.Path(tmp) / "recheck_7r_ok.jsonl"
      recheck_ok.write_text(
          _jsonl_row("m_reg", 20.0, 20.0 * 1.008, rounds=7, core=2) + "\n",
          encoding="utf-8",
      )
      s_ver_ok = scorecard.parse_abba_summary(p3, recheck_path=recheck_ok)
      self.assertEqual(s_ver_ok["n_gt_3pct"], 0)
      self.assertEqual(s_ver_ok["n_verified_gt_3pct"], 0)
      self.assertAlmostEqual(s_ver_ok["max_verified_model_delta_pct"], 0.8, places=2)
      cand_ok = _make_card(arm64=s_ver_ok, loc_total=10100)
      res_ok = compare_scorecard.classify(base, cand_ok, heldout=_good_heldout())
      self.assertEqual(res_ok["verdict"], compare_scorecard.LAYER_LOWER)
      self.assertFalse(res_ok["recheck_required"])

  def test_pinned_7r_single_jsonl_auto_detects_verified_regression(self) -> None:
    lines = [_jsonl_row(f"m_{i}", 15.0, 15.0 * 0.98, rounds=7, core=0) for i in range(11)]
    lines.append(_jsonl_row("slow_one", 15.0, 15.0 * 1.035, rounds=7, core=0))
    with tempfile.TemporaryDirectory() as tmp:
      p = pathlib.Path(tmp) / "pinned_7r.jsonl"
      p.write_text("\n".join(lines) + "\n", encoding="utf-8")
      summary = scorecard.parse_abba_summary(p)
    self.assertEqual(summary["n_verified_gt_3pct"], 1)
    self.assertAlmostEqual(summary["max_verified_model_delta_pct"], 3.5, places=2)
    res = compare_scorecard.classify(
        _make_card(loc_total=10000),
        _make_card(arm64=summary, loc_total=9950),
        heldout=_good_heldout(),
    )
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)

  def test_tsv_with_timings_computes_effective_total_and_cli_enforces_gate(self) -> None:
    rows = ["model\tstatus\tbase_ms\tcand_ms\tverified"]
    rows.append("ctsem_ctsm\tOK\t250.0\t251.0\tfalse")
    rows.append("ctsem_ctsm_400\tOK\t250.0\t251.0\tfalse")
    for i in range(11):
      rows.append(f"m_{i}\tOK\t20.0\t20.4\tfalse")
    with tempfile.TemporaryDirectory() as tmp:
      tsv = pathlib.Path(tmp) / "abba.tsv"
      tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
      summary = scorecard.parse_abba_summary(tsv)
      self.assertGreater(summary["effective_total_delta_pct"], 0.0)
      self.assertEqual(summary["n_families"], 12)

      bp = pathlib.Path(tmp) / "base.json"
      cp = pathlib.Path(tmp) / "cand.json"
      hp = pathlib.Path(tmp) / "ho.json"
      bp.write_text(json.dumps(_make_card(loc_total=10000)), encoding="utf-8")
      cp.write_text(json.dumps(_make_card(arm64=summary, loc_total=9900)), encoding="utf-8")
      hp.write_text(json.dumps(_good_heldout()), encoding="utf-8")
      rc = compare_scorecard.main([
          str(bp),
          str(cp),
          "--heldout-json",
          str(hp),
          "--max-effective-total-delta-pct",
          "0.0",
      ])
      self.assertEqual(rc, 1)

  def test_backward_compatibility_with_legacy_json_scorecards(self) -> None:
    legacy_arch = {
        "median_pct": -0.5,
        "geomean_pct": -0.6,
        "n_ok": 100,
        "n_fail": 0,
        "n_gt_5pct": 0,
        "worst_delta_pct": 1.8,
    }
    base = _make_card(arm64=legacy_arch, x86_64=legacy_arch, loc_total=10000)
    cand = _make_card(arm64=legacy_arch, x86_64=legacy_arch, loc_total=9900)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.COMPRESS)
    self.assertFalse(res["recheck_required"])


if __name__ == "__main__":
  unittest.main()
