#!/usr/bin/env python3
"""Unit tests for tools/hillclimb/ multi-objective scorecard and Stroke-2 tools."""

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

from unittest import mock

from hillclimb import compare_scorecard, probe_structure, residual_ablation, scorecard
import binary_size


def _make_card(
    *,
    sha: str = "aaa",
    text_bytes: int = 1000,
    loc_total: int = 1000,
    max_fn: int = 100,
    op_opcodes: int = 50,
    op_kinds: int = 30,
    passes: int = 20,
    mirrors: int = 2,
    tiers: int = 3,
    arm64_median: float = 0.0,
    arm64_geomean: float = 0.0,
    arm64_gt5: int = 0,
    arm64_worst: float = 1.0,
    arm64_fail: int = 0,
    x64_geomean: float = 0.0,
    x64_gt5: int = 0,
    x64_worst: float = 1.0,
    idioms_delta: float | None = None,
    peak_rss: float | None = 1800.0,
    correctness_ok: bool | None = True,
    unlocked_loc: int | None = None,
) -> dict:
  return {
      "schema_version": 1,
      "meta": {"git_sha": sha, "timestamp": "2026-12-26T00:00:00+00:00"},
      "correctness": {"ok": correctness_ok},
      "performance": {
          "arm64": {
              "median_pct": arm64_median,
              "geomean_pct": arm64_geomean,
              "n_gt_5pct": arm64_gt5,
              "worst_delta_pct": arm64_worst,
              "n_ok": 100,
              "n_fail": arm64_fail,
          },
          "x86_64": {
              "median_pct": x64_geomean,
              "geomean_pct": x64_geomean,
              "n_gt_5pct": x64_gt5,
              "worst_delta_pct": x64_worst,
              "n_ok": 100,
              "n_fail": 0,
          },
          "idioms": {"geomean_delta_pct": idioms_delta} if idioms_delta is not None else None,
      },
      "simplicity": {
          "library": {"text_bytes": text_bytes, "on_disk_bytes": text_bytes * 2},
          "loc": {"total": loc_total, "max_function_loc": {"loc": max_fn}},
      },
      "build_cost": {"peak_tu_rss_mib": peak_rss, "serial_build_sec": 600.0},
      "unity": {
          "op_opcodes": op_opcodes,
          "stanlir_op_kinds": op_kinds,
          "stanlir_passes": passes,
          "aot_jit_mirrors": mirrors,
          "dispatch_tiers": tiers,
      },
      "generalization": {
          "idioms_improved": 3 if idioms_delta and idioms_delta < 0 else None,
          "models_improved": None,
          "net_concepts_delta": None,
          "unlocked_deletions_loc": unlocked_loc,
      },
  }


class CompareScorecardStrokeTests(unittest.TestCase):
  def test_mixed_perf_debloat_unconditionally_rejected(self) -> None:
    base = _make_card(text_bytes=1000, loc_total=1000)
    cand = _make_card(text_bytes=800, loc_total=900, arm64_geomean=-5.0)
    res_cycle = compare_scorecard.classify(
        base, cand, heldout=_good_heldout(), cycle_stroke="mixed_perf_debloat"
    )
    self.assertEqual(res_cycle["verdict"], compare_scorecard.REJECT)
    self.assertIn("banned_mixed_cycle:mixed_perf_debloat", res_cycle["reasons"])

    res_track = compare_scorecard.evaluate_track(
        {"id": "mix", "kind": "mixed_perf_debloat", "text_bytes_delta": -200, "loc_delta": -100}
    )
    self.assertEqual(res_track["verdict"], compare_scorecard.REJECT)
    self.assertIn("banned_mixed_track_kind:mixed_perf_debloat", res_track["reasons"])

  def test_strict_stroke2_requires_negative_loc_and_allows_bounded_text(self) -> None:
    base = _make_card(text_bytes=10000, loc_total=10000)
    base["simplicity"]["loc"]["runtime_plus_veclift"] = 8000

    # Hiding +50 runtime LOC behind -900 text bytes must REJECT in stroke2.
    cand_pos_loc = _make_card(text_bytes=9100, loc_total=10050)
    cand_pos_loc["simplicity"]["loc"]["runtime_plus_veclift"] = 8050
    r1 = compare_scorecard.classify(
        base, cand_pos_loc, heldout=_good_heldout(), cycle_stroke="stroke2"
    )
    self.assertEqual(r1["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("stroke2_requires_negative_loc" in r for r in r1["reasons"]))

    # Zero LOC delta also rejects (must be strictly < 0).
    cand_zero_loc = _make_card(text_bytes=9500, loc_total=10000)
    cand_zero_loc["simplicity"]["loc"]["runtime_plus_veclift"] = 8000
    r2 = compare_scorecard.classify(
        base, cand_zero_loc, heldout=_good_heldout(), cycle_stroke="stroke2"
    )
    self.assertEqual(r2["verdict"], compare_scorecard.REJECT)

    # Negative LOC with small +text bytes inside the 10% / 2x guardrails PASSES stroke2!
    cand_pos_text = _make_card(text_bytes=10010, loc_total=9900)
    cand_pos_text["simplicity"]["loc"]["runtime_plus_veclift"] = 7900
    r3 = compare_scorecard.classify(
        base, cand_pos_text, heldout=_good_heldout(), cycle_stroke="stroke2"
    )
    self.assertEqual(r3["verdict"], compare_scorecard.COMPRESS)
    self.assertEqual(r3["deltas"]["text_bytes"], 10)
    self.assertTrue(r3["binary_size_guardrail"]["ok"])

    # Negative runtime+veclift LOC passes pure Stroke-2!
    cand_ok = _make_card(text_bytes=10000, loc_total=9800)
    cand_ok["simplicity"]["loc"]["runtime_plus_veclift"] = 7800
    r4 = compare_scorecard.classify(
        base, cand_ok, heldout=_good_heldout(), cycle_stroke="stroke2"
    )
    self.assertEqual(r4["verdict"], compare_scorecard.COMPRESS)
    self.assertEqual(r4["deltas"]["runtime_plus_veclift_loc"], -200)

    # Mixing a LAYER_LOWER track into stroke2 rejects.
    r5 = compare_scorecard.classify(
        base,
        cand_ok,
        heldout=_good_heldout(),
        cycle_stroke="stroke2",
        tracks=[
            {
                "id": "t-mix",
                "kind": "LAYER_LOWER",
                "text_bytes_delta": 0,
                "loc_delta": -200,
                "runtime_plus_veclift_loc_delta": -200,
                "idioms_geomean_delta_pct": -5.0,
            }
        ],
    )
    self.assertEqual(r5["verdict"], compare_scorecard.REJECT)
    self.assertIn(
        "mixed_track_disallowed_in_stroke2",
        r5["track_accounting"]["tracks"][0]["reasons"],
    )

  def test_strict_stroke1_roi_cap_and_separation(self) -> None:
    base = _make_card(text_bytes=10000, loc_total=10000)
    base["simplicity"]["loc"]["runtime_plus_veclift"] = 8000

    # +300 LOC for only -0.5% geomean win -> rejected (ROI cap & win threshold).
    cand_low_roi = _make_card(text_bytes=10000, loc_total=10300, arm64_geomean=-0.5)
    cand_low_roi["simplicity"]["loc"]["runtime_plus_veclift"] = 8300
    r1 = compare_scorecard.classify(
        base,
        cand_low_roi,
        heldout=_good_heldout(),
        cycle_stroke="stroke1",
        max_loc_per_geomean_pct=200.0,
    )
    self.assertEqual(r1["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("stroke1_no_geomean_win" in r for r in r1["reasons"]))

    # +300 LOC for -1.0% geomean win (300 LOC/% > 200 cap) -> rejected.
    cand_bad_ratio = _make_card(text_bytes=10000, loc_total=10300, arm64_geomean=-1.0)
    cand_bad_ratio["simplicity"]["loc"]["runtime_plus_veclift"] = 8300
    r2 = compare_scorecard.classify(
        base,
        cand_bad_ratio,
        heldout=_good_heldout(),
        cycle_stroke="stroke1",
        max_loc_per_geomean_pct=200.0,
    )
    self.assertEqual(r2["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("stroke1_roi_exceeds_cap" in r for r in r2["reasons"]))

    # +300 LOC for -2.0% geomean win (150 LOC/% <= 200 cap) -> LAYER_LOWER.
    cand_ok = _make_card(text_bytes=10000, loc_total=10300, arm64_geomean=-2.0)
    cand_ok["simplicity"]["loc"]["runtime_plus_veclift"] = 8300
    r3 = compare_scorecard.classify(
        base,
        cand_ok,
        heldout=_good_heldout(),
        cycle_stroke="stroke1",
        max_loc_per_geomean_pct=200.0,
    )
    self.assertEqual(r3["verdict"], compare_scorecard.LAYER_LOWER)
    self.assertEqual(r3["deltas"]["loc_per_geomean_pct"], 150.0)

    # Mixing a COMPRESS track into stroke1 rejects.
    r4 = compare_scorecard.classify(
        base,
        cand_ok,
        heldout=_good_heldout(),
        cycle_stroke="stroke1",
        tracks=[
            {
                "id": "t-c",
                "kind": "COMPRESS",
                "text_bytes_delta": 0,
                "loc_delta": 300,
                "runtime_plus_veclift_loc_delta": 300,
            }
        ],
    )
    self.assertEqual(r4["verdict"], compare_scorecard.REJECT)
    self.assertIn(
        "mixed_track_disallowed_in_stroke1",
        r4["track_accounting"]["tracks"][0]["reasons"],
    )

    # Scoped Stroke-1 LOC > max_layer_lower_loc rejects even when total LOC is 0 and ROI passes.
    cand_scoped_cap = _make_card(text_bytes=10000, loc_total=10000, arm64_geomean=-5.0)
    cand_scoped_cap["simplicity"]["loc"]["runtime_plus_veclift"] = 9000
    r5 = compare_scorecard.classify(
        base,
        cand_scoped_cap,
        heldout=_good_heldout(),
        cycle_stroke="stroke1",
        max_layer_lower_loc=400,
        max_loc_per_geomean_pct=250.0,
    )
    self.assertEqual(r5["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("loc_growth_exceeds_cap:1000>400" in r for r in r5["reasons"]))

    # Strict Stroke-2 rejects non-LOC/text Pareto regressions (e.g. doubled RSS).
    cand_rss_reg = _make_card(text_bytes=10000, loc_total=9900, peak_rss=3600.0)
    cand_rss_reg["simplicity"]["loc"]["runtime_plus_veclift"] = 7900
    r6 = compare_scorecard.classify(
        base,
        cand_rss_reg,
        heldout=_good_heldout(),
        cycle_stroke="stroke2",
    )
    self.assertEqual(r6["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("compression_axis_regressed:peak_tu_rss_mib" in r for r in r6["reasons"]))

    # Incompatible (kind, stroke) pairs reject even when cycle_stroke is omitted.
    r7 = compare_scorecard.evaluate_track(
        {
            "id": "bad-s2",
            "kind": "LAYER_LOWER",
            "stroke": 2,
            "text_bytes_delta": 100,
            "loc_delta": 100,
            "idioms_geomean_delta_pct": -5.0,
        }
    )
    self.assertEqual(r7["verdict"], compare_scorecard.REJECT)
    self.assertIn("track_stroke_kind_mismatch:stroke=2,kind=LAYER_LOWER", r7["reasons"])

    r8 = compare_scorecard.evaluate_track(
        {
            "id": "bad-s1",
            "kind": "COMPRESS",
            "stroke": 1,
            "text_bytes_delta": -100,
            "loc_delta": -10,
        }
    )
    self.assertEqual(r8["verdict"], compare_scorecard.REJECT)
    self.assertIn("track_stroke_kind_mismatch:stroke=1,kind=COMPRESS", r8["reasons"])

    # +100 scoped / +500 total LOC with -2% win passes LAYER_LOWER acceptance cap using scoped metric.
    cand_scoped_ok = _make_card(text_bytes=10000, loc_total=10500, arm64_geomean=-2.0)
    cand_scoped_ok["simplicity"]["loc"]["runtime_plus_veclift"] = 8100
    r9 = compare_scorecard.classify(
        base,
        cand_scoped_ok,
        heldout=_good_heldout(),
        cycle_stroke="stroke1",
        max_layer_lower_loc=400,
        max_loc_per_geomean_pct=250.0,
    )
    self.assertEqual(r9["verdict"], compare_scorecard.LAYER_LOWER)

    # Contradictory/missing per-track runtime_plus_veclift_loc_delta rejects in reconciliation.
    cand_rec = _make_card(text_bytes=10000, loc_total=9900)
    cand_rec["simplicity"]["loc"]["runtime_plus_veclift"] = 7900
    r10 = compare_scorecard.classify(
        base,
        cand_rec,
        heldout=_good_heldout(),
        cycle_stroke="stroke2",
        tracks=[
            {
                "id": "t-bad-rt",
                "kind": "COMPRESS",
                "text_bytes_delta": 0,
                "loc_delta": -100,
                "runtime_plus_veclift_loc_delta": -50,
            }
        ],
    )
    self.assertEqual(r10["verdict"], compare_scorecard.REJECT)
    self.assertTrue(
        any(
            "track_reconciliation:runtime_plus_veclift_loc_mismatch" in r
            for r in r10["reasons"]
        )
    )
    r11 = compare_scorecard.classify(
        base,
        cand_rec,
        heldout=_good_heldout(),
        cycle_stroke="stroke2",
        tracks=[{"id": "t-no-rt", "kind": "COMPRESS", "text_bytes_delta": 0, "loc_delta": -100}],
    )
    self.assertEqual(r11["verdict"], compare_scorecard.REJECT)
    self.assertIn("track_reconciliation:missing_runtime_plus_veclift_loc_delta", r11["reasons"])


class ScorecardTests(unittest.TestCase):
  def test_strip_c_comments_handles_literals_and_blocks(self) -> None:
    src = """
    // line comment
    int a = 1; /* block
    comment */ int b = 2;
    const char* s = "not // a comment /* either */";
    """
    lines = scorecard.strip_c_comments(src)
    self.assertEqual(len(lines), 3)
    self.assertIn("int a = 1;", lines[0])
    self.assertIn("int b = 2;", lines[1])
    self.assertIn('"not // a comment /* either */"', lines[2])

  def test_max_function_loc(self) -> None:
    src = """
    int tiny(int x) {
      return x;
    }
    double bigger(double x) {
      double a = x + 1.0;
      double b = a * 2.0;
      double c = b - 3.0;
      return c;
    }
    """
    best = scorecard.scan_max_function_in_file(pathlib.Path("f.cpp"), "f.cpp", src)
    self.assertEqual(best["name"], "bigger")
    self.assertEqual(best["loc"], 6)

  def test_real_repo_scorecard_schema(self) -> None:
    card = scorecard.build_scorecard(REPO, correctness_ok=True)
    self.assertEqual(card["schema_version"], 1)
    self.assertGreater(card["simplicity"]["loc"]["total"], 10000)
    self.assertGreater(card["unity"]["op_opcodes"], 20)
    self.assertGreater(card["unity"]["stanlir_op_kinds"], 10)
    self.assertGreater(card["unity"]["stanlir_passes"], 10)
    self.assertIsNone(card["performance"]["arm64"])
    self.assertTrue(card["correctness"]["ok"])

  def test_parse_abba_tsv(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      tsv = pathlib.Path(tmp) / "abba.tsv"
      tsv.write_text(
          "model\tstatus\tdelta_pct\n"
          "m1\tOK\t-2.0\n"
          "m2\tOK\t0.0\n"
          "m3\tOK\t+6.0\n"
          "m4\tFAIL\t0.0\n"
          "m5\tOK\tnan\n"
          "m6\tOK\n",
          encoding="utf-8",
      )
      summary = scorecard.parse_abba_summary(tsv)
      self.assertEqual(summary["n_ok"], 3)
      self.assertEqual(summary["n_fail"], 3)
      self.assertEqual(summary["n_gt_5pct"], 1)
      self.assertEqual(summary["median_pct"], 0.0)
      self.assertEqual(summary["worst_delta_pct"], 6.0)

  def test_parse_abba_jsonl_producer_format(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      jl = pathlib.Path(tmp) / "results.jsonl"
      jl.write_text(
          json.dumps({"model": "m1", "status": "ok", "samples": {"base": [100, 100], "new": [90, 92]}}) + "\n"
          + json.dumps({"model": "m2", "status": "ok", "samples": {"base": [200, 200], "new": [200, 200]}}) + "\n"
          + json.dumps({"model": "m3", "status": "failed", "samples": {"base": [], "new": []}}) + "\n"
          + "{bad json\n",
          encoding="utf-8",
      )
      summary = scorecard.parse_abba_summary(jl)
      self.assertEqual(summary["n_ok"], 2)
      self.assertEqual(summary["n_fail"], 2)
      self.assertAlmostEqual(summary["worst_delta_pct"], 0.0, places=3)

  def test_parse_abba_jsonl_arms_and_malformed_format(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      # Distinct arm selection when `new` appears before `old` (never self-compare).
      jl = pathlib.Path(tmp) / "swap.jsonl"
      jl.write_text(
          json.dumps({"model": "m1", "status": "ok", "samples": {"new": [110, 110], "old": [100, 100]}}) + "\n",
          encoding="utf-8",
      )
      s = scorecard.parse_abba_summary(jl)
      self.assertAlmostEqual(s["median_pct"], -9.0909, places=3)
      s_explicit = scorecard.parse_abba_summary(jl, base_arm="old", cand_arm="new")
      self.assertAlmostEqual(s_explicit["median_pct"], 10.0, places=3)
      with self.assertRaises(ValueError):
        scorecard.parse_abba_summary(jl, base_arm="new", cand_arm="new")

      # Single failed model row is treated as JSONL (n_fail=1), not summary.
      one_fail = pathlib.Path(tmp) / "one.jsonl"
      one_fail.write_text(json.dumps({"model": "m", "status": "failed"}) + "\n", encoding="utf-8")
      with self.assertRaises(ValueError) as ctx:
        scorecard.parse_abba_summary(one_fail)
      self.assertIn("n_fail=1", str(ctx.exception))

      # Valid row followed by garbage line increments n_fail instead of raising.
      mixed = pathlib.Path(tmp) / "mixed.txt"
      mixed.write_text(
          json.dumps({"model": "m1", "status": "ok", "samples": {"base": [100], "new": [100]}}) + "\n"
          + "not json\n",
          encoding="utf-8",
      )
      ms = scorecard.parse_abba_summary(mixed)
      self.assertEqual(ms["n_ok"], 1)
      self.assertEqual(ms["n_fail"], 1)

  def test_parse_pretty_printed_json_summary(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      js = pathlib.Path(tmp) / "summary.json"
      js.write_text(
          json.dumps(
              {
                  "median_pct": -0.5,
                  "geomean_pct": -0.4,
                  "n_ok": 400,
                  "n_fail": 0,
                  "n_gt_5pct": 0,
                  "worst_delta_pct": 2.1,
              },
              indent=2,
          )
          + "\n",
          encoding="utf-8",
      )
      s = scorecard.parse_abba_summary(js)
      self.assertEqual(s["n_ok"], 400)
      self.assertEqual(s["median_pct"], -0.5)

  def test_max_function_loc_handles_digit_separators(self) -> None:
    src = """
    int big_fn(int x) {
      double limit = 500'000.0;
      double a = x + limit;
      return (int)a;
    }
    """
    best = scorecard.scan_max_function_in_file(pathlib.Path("f.cpp"), "f.cpp", src)
    self.assertEqual(best["name"], "big_fn")
    self.assertEqual(best["loc"], 5)

  def test_max_function_loc_ignores_multiline_raw_string_braces(self) -> None:
    src = """
    void has_raw(int x) {
      const char* s = R"TAG(
        }}}}}}}}
      )TAG";
      int y = x + 1;
    }
    """
    best = scorecard.scan_max_function_in_file(pathlib.Path("f.cpp"), "f.cpp", src)
    self.assertEqual(best["name"], "has_raw")
    self.assertEqual(best["loc"], 6)

  def test_max_function_loc_ignores_literal_braces(self) -> None:
    src = """
    void has_braces(int x) {
      const char* s = "}}}}}}";
      int y = x + 1;
    }
    """
    best = scorecard.scan_max_function_in_file(pathlib.Path("f.cpp"), "f.cpp", src)
    self.assertEqual(best["name"], "has_braces")
    self.assertEqual(best["loc"], 4)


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


class CompareScorecardTests(unittest.TestCase):
  def test_compress_verdict(self) -> None:
    base = _make_card(text_bytes=1000, loc_total=1000, mirrors=2)
    cand = _make_card(text_bytes=920, loc_total=950, mirrors=1, arm64_geomean=-0.3)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.COMPRESS)
    self.assertEqual(res["deltas"]["text_bytes"], -80)
    self.assertEqual(res["deltas"]["unity"]["aot_jit_mirrors"], -1)

  def test_compress_rejects_mixed_loc_regression(self) -> None:
    base = _make_card(text_bytes=1000, loc_total=1000, peak_rss=1800.0)
    cand = _make_card(text_bytes=999, loc_total=1600, peak_rss=1800.0)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)

  def test_compress_rejects_rss_regression(self) -> None:
    base = _make_card(text_bytes=1000, loc_total=1000, peak_rss=1800.0)
    cand = _make_card(text_bytes=900, loc_total=950, peak_rss=1950.0)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("compression_axis_regressed" in r for r in res["reasons"]))

  def test_layer_lower_verdict_on_idiom_win(self) -> None:
    base = _make_card(loc_total=1000, op_kinds=30)
    cand = _make_card(loc_total=1120, op_kinds=31, idioms_delta=-12.5)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.LAYER_LOWER)
    self.assertIn("general_speed_win", res["reasons"])
    self.assertEqual(res["generalization_ratio"], 3.0)

  def test_reject_on_correctness_failure(self) -> None:
    base = _make_card()
    cand = _make_card(loc_total=800, correctness_ok=False)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)
    self.assertIn("correctness_failed", res["reasons"])

  def test_reject_on_missing_correctness_or_perf(self) -> None:
    base = _make_card()
    cand = _make_card(loc_total=800, correctness_ok=None)
    cand["performance"]["arm64"] = None
    cand["performance"]["x86_64"] = None
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)
    self.assertIn("missing_correctness_evidence", res["reasons"])
    self.assertIn("missing_performance_evidence", res["reasons"])
    prov = compare_scorecard.classify(base, cand, allow_partial=True)
    self.assertTrue(prov["provisional"])

  def test_reject_on_missing_empty_or_failing_heldout(self) -> None:
    base = _make_card()
    cand = _make_card(loc_total=950, text_bytes=950)
    for bad in (
        None,
        {},
        {"pass": True, "n_ok": 10, "n_fail": 1, "geomean": -0.1, "worst_delta": 1.0, "n_gt_5pct": 0},
    ):
      res = compare_scorecard.classify(base, cand, heldout=bad)
      self.assertEqual(res["verdict"], compare_scorecard.REJECT)
      self.assertTrue(any("heldout_veto" in r for r in res["reasons"]))

  def test_reject_on_empty_perf_and_missing_base_failures(self) -> None:
    base = _make_card(loc_total=1000)
    cand = _make_card(loc_total=900, text_bytes=900)
    cand["performance"]["arm64"] = {}
    cand["performance"]["x86_64"] = None
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)
    self.assertIn("missing_performance_evidence", res["reasons"])

    base2 = _make_card(loc_total=1000)
    base2["performance"]["arm64"] = None
    cand2 = _make_card(loc_total=900, text_bytes=900, arm64_fail=2)
    res2 = compare_scorecard.classify(base2, cand2, heldout=_good_heldout())
    self.assertEqual(res2["verdict"], compare_scorecard.REJECT)
    self.assertIn("arm64_new_failures:2", res2["reasons"])

  def test_reject_on_invalid_heldout_counters(self) -> None:
    base = _make_card()
    cand = _make_card(loc_total=900, text_bytes=900)
    for patch in (
        {"n_failed": float("nan")},
        {"n_value_mismatch": float("nan")},
        {"n_gt_5pct": -1},
        {"n_ok": True},
    ):
      ho = _good_heldout() | patch
      res = compare_scorecard.classify(base, cand, heldout=ho)
      self.assertEqual(res["verdict"], compare_scorecard.REJECT)
      self.assertTrue(any("heldout_veto" in r for r in res["reasons"]))

  def test_allow_missing_heldout_marks_provisional(self) -> None:
    base = _make_card(text_bytes=1000, loc_total=1000)
    cand = _make_card(text_bytes=920, loc_total=950)
    res = compare_scorecard.classify(base, cand, heldout=None, require_heldout=False)
    self.assertTrue(res["provisional"])
    self.assertIn("provisional:missing_heldout_evidence", res["reasons"])

  def test_reject_on_nonfinite_arch_metric(self) -> None:
    base = _make_card(loc_total=1000)
    cand = _make_card(loc_total=900, text_bytes=900, x64_worst=float("inf"))
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)
    self.assertIn("x86_64_nonfinite_worst_delta_pct", res["reasons"])

  def test_reject_on_gt_5pct_regression(self) -> None:
    base = _make_card()
    cand = _make_card(loc_total=900, x64_gt5=1, x64_worst=7.2)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("x86_64_regressions" in r for r in res["reasons"]))

  def test_reject_on_heldout_veto(self) -> None:
    base = _make_card()
    cand = _make_card(arm64_geomean=-3.0, loc_total=950)
    heldout = _good_heldout() | {"geomean": 1.2, "worst_delta": 2.0}
    res = compare_scorecard.classify(base, cand, heldout=heldout)
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("heldout_veto" in r for r in res["reasons"]))

  def test_reject_on_bloat_without_gain(self) -> None:
    base = _make_card(loc_total=1000, text_bytes=1000)
    cand = _make_card(loc_total=1150, text_bytes=1200, arm64_geomean=-0.1)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)

  def test_append_ledger_and_markdown(self) -> None:
    base = _make_card(sha="111")
    cand = _make_card(sha="222", text_bytes=900, loc_total=980)
    res = compare_scorecard.classify(base, cand, heldout=_good_heldout())
    md = compare_scorecard.format_markdown(res, "drop mirror")
    self.assertIn("COMPRESS", md)
    with tempfile.TemporaryDirectory() as tmp:
      ledger = pathlib.Path(tmp) / "ledger.jsonl"
      compare_scorecard.append_ledger(
          ledger, hypothesis="drop mirror", base=base, cand=cand, result=res
      )
      rows = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines()]
      self.assertEqual(len(rows), 1)
      self.assertEqual(rows[0]["verdict"], "COMPRESS")
      self.assertEqual(rows[0]["baseline_sha"], "111")
      self.assertEqual(rows[0]["candidate_sha"], "222")

  def test_text_bytes_removed_from_pareto_and_enforced_as_guardrails(self) -> None:
    base = _make_card(text_bytes=10000, loc_total=10000)

    # Shrinking .text alone is NOT a Pareto compression win.
    cand_text_only = _make_card(text_bytes=8000, loc_total=10000)
    r_text = compare_scorecard.classify(base, cand_text_only, heldout=_good_heldout())
    self.assertEqual(r_text["verdict"], compare_scorecard.REJECT)
    self.assertIn("no_pareto_or_layer_lowering_gain", r_text["reasons"])

    # COMPRESS track cannot trade +LOC for -.text (loc_vs_text escape hatch removed).
    tr_bad = compare_scorecard.evaluate_track(
        {"id": "no-tradeoff", "kind": "COMPRESS", "text_bytes_delta": -900, "loc_delta": 50}
    )
    self.assertEqual(tr_bad["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("compression_axis_regressed:loc:+50" in r for r in tr_bad["reasons"]))

    # Huge speedup that exceeds +10% nightly growth cap (vs base_text fallback) REJECTs.
    cand_nightly_base = _make_card(text_bytes=11100, loc_total=9900, arm64_geomean=-25.0)
    r_nb = compare_scorecard.classify(base, cand_nightly_base, heldout=_good_heldout())
    self.assertEqual(r_nb["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("binary_size_nightly_cap:" in r for r in r_nb["reasons"]))

    # Nightly growth cap relative to explicit night_start_text_bytes also REJECTs.
    cand_nightly_start = _make_card(text_bytes=10600, loc_total=9900, arm64_geomean=-25.0)
    r_ns = compare_scorecard.classify(
        base,
        cand_nightly_start,
        heldout=_good_heldout(),
        night_start_text_bytes=9500,
        max_nightly_text_growth_pct=10.0,
    )
    self.assertEqual(r_ns["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("binary_size_nightly_cap:" in r for r in r_ns["reasons"]))

    # Growth <= +10% inside 2x anchor passes.
    cand_ok = _make_card(text_bytes=10900, loc_total=9900, arm64_geomean=-5.0)
    r_ok = compare_scorecard.classify(
        base,
        cand_ok,
        heldout=_good_heldout(),
        night_start_text_bytes=10000,
        anchor_text_bytes=10000,
    )
    self.assertEqual(r_ok["verdict"], compare_scorecard.COMPRESS)
    self.assertTrue(r_ok["binary_size_guardrail"]["ok"])

    # Exceeding 2x anchor hard cap REJECTs even when nightly growth is <= +10%.
    base_near_cap = _make_card(text_bytes=19500, loc_total=10000)
    cand_over_2x = _make_card(text_bytes=20100, loc_total=9900, arm64_geomean=-25.0)
    r_cap = compare_scorecard.classify(
        base_near_cap,
        cand_over_2x,
        heldout=_good_heldout(),
        night_start_text_bytes=19500,
        anchor_text_bytes=10000,
        max_text_multiplier=2.0,
    )
    self.assertEqual(r_cap["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("binary_size_hard_cap:" in r for r in r_cap["reasons"]))

    # Explicit max_text_bytes cap REJECTs too.
    r_max = compare_scorecard.classify(
        base,
        cand_ok,
        heldout=_good_heldout(),
        max_text_bytes=10500,
    )
    self.assertEqual(r_max["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("binary_size_hard_cap:10900>10500" in r for r in r_max["reasons"]))

    # Missing candidate or nightly reference fails closed unless allow_partial=True.
    cand_no_text = _make_card(loc_total=9500)
    cand_no_text["simplicity"]["library"]["text_bytes"] = None
    r_miss_cand = compare_scorecard.classify(base, cand_no_text, heldout=_good_heldout())
    self.assertEqual(r_miss_cand["verdict"], compare_scorecard.REJECT)
    self.assertIn("binary_size_missing_candidate", r_miss_cand["reasons"])
    self.assertFalse(r_miss_cand["binary_size_guardrail"]["ok"])

    base_no_text = _make_card(loc_total=10000)
    base_no_text["simplicity"]["library"]["text_bytes"] = None
    r_miss_ref = compare_scorecard.classify(base_no_text, cand_ok, heldout=_good_heldout())
    self.assertEqual(r_miss_ref["verdict"], compare_scorecard.REJECT)
    self.assertIn("binary_size_missing_nightly_ref", r_miss_ref["reasons"])
    self.assertFalse(r_miss_ref["binary_size_guardrail"]["ok"])

    r_prov = compare_scorecard.classify(
        base_no_text, cand_no_text, heldout=_good_heldout(), allow_partial=True
    )
    self.assertTrue(r_prov["provisional"])
    self.assertFalse(r_prov["binary_size_guardrail"]["ok"])
    self.assertIn("provisional:binary_size_missing_candidate", r_prov["reasons"])
    self.assertIn("provisional:binary_size_missing_nightly_ref", r_prov["reasons"])

    # Hard cap violation must still REJECT even when allow_partial=True and nightly_ref is missing.
    r_prov_hard = compare_scorecard.classify(
        base_no_text, cand_ok, heldout=_good_heldout(), max_text_bytes=500, allow_partial=True
    )
    self.assertEqual(r_prov_hard["verdict"], compare_scorecard.REJECT)
    self.assertTrue(any("binary_size_hard_cap:10900>500" in r for r in r_prov_hard["reasons"]))

    # CLI flags enforce caps cleanly.
    with tempfile.TemporaryDirectory() as tmp:
      bp = pathlib.Path(tmp) / "base.json"
      cp = pathlib.Path(tmp) / "cand.json"
      hp = pathlib.Path(tmp) / "ho.json"
      bp.write_text(json.dumps(base_near_cap), encoding="utf-8")
      cp.write_text(json.dumps(cand_over_2x), encoding="utf-8")
      hp.write_text(json.dumps(_good_heldout()), encoding="utf-8")
      rc = compare_scorecard.main([
          str(bp),
          str(cp),
          "--heldout-json",
          str(hp),
          "--night-start-text-bytes",
          "19500",
          "--anchor-text-bytes",
          "10000",
          "--max-text-multiplier",
          "2.0",
      ])
      self.assertEqual(rc, 1)

  def test_per_track_pareto_separates_compress_and_layer_lower(self) -> None:
    base = _make_card(text_bytes=10000, loc_total=10000)
    cand = _make_card(text_bytes=10020, loc_total=10350, arm64_geomean=-0.3)
    tracks = [
        {
            "id": "t-compress",
            "kind": "COMPRESS",
            "is_template_collapse": True,
            "text_bytes_delta": 20,
            "loc_delta": -50,
            "targeted_abba": {
                "family": "glm_rows",
                "n_ok": 8,
                "n_fail": 0,
                "n_gt_5pct": 0,
                "geomean_pct": 0.4,
                "worst_delta_pct": 4.2,
            },
        },
        {
            "id": "t-lower",
            "kind": "LAYER_LOWER",
            "text_bytes_delta": 0,
            "loc_delta": 400,
            "idioms_geomean_delta_pct": -12.0,
        },
    ]
    res = compare_scorecard.classify(
        base, cand, heldout=_good_heldout(), tracks=tracks
    )
    self.assertEqual(res["verdict"], compare_scorecard.LAYER_LOWER)
    ta = res["track_accounting"]
    self.assertTrue(ta["all_passed"])
    self.assertEqual(ta["summary"]["n_compress"], 1)
    self.assertEqual(ta["summary"]["n_layer_lower"], 1)
    self.assertEqual(ta["summary"]["compress_text_bytes_delta"], 20)
    self.assertEqual(ta["summary"]["compress_loc_delta"], -50)
    self.assertEqual(ta["summary"]["layer_lower_loc_delta"], 400)
    self.assertEqual(ta["summary"]["targeted_abba_passed"], 1)
    self.assertEqual(ta["tracks"][0]["tradeoffs"], [])
    md = compare_scorecard.format_markdown(res, "combined cycle")
    self.assertIn("Per-track Pareto accounting", md)
    self.assertIn("t-compress", md)
    self.assertIn("t-lower", md)

  def test_template_collapse_requires_passing_targeted_abba(self) -> None:
    base = _make_card(text_bytes=10000, loc_total=10000)
    cand = _make_card(text_bytes=9500, loc_total=9950)
    # Missing pre-gate rejects.
    missing = [
        {
            "id": "t-hot",
            "kind": "COMPRESS",
            "is_template_collapse": True,
            "text_bytes_delta": -500,
            "loc_delta": -50,
        }
    ]
    r1 = compare_scorecard.classify(
        base, cand, heldout=_good_heldout(), tracks=missing
    )
    self.assertEqual(r1["verdict"], compare_scorecard.REJECT)
    self.assertIn("track_rejected:t-hot", r1["reasons"])
    self.assertIn(
        "targeted_abba_gate:missing", r1["track_accounting"]["tracks"][0]["reasons"]
    )
    # >+5% regression in targeted ABBA rejects.
    regressed = [
        {
            "id": "t-hot",
            "kind": "COMPRESS",
            "is_template_collapse": True,
            "text_bytes_delta": -500,
            "loc_delta": -50,
            "targeted_abba": {
                "family": "hot_tpl",
                "n_ok": 6,
                "n_fail": 0,
                "n_gt_5pct": 1,
                "geomean_pct": 2.0,
                "worst_delta_pct": 9.5,
            },
        }
    ]
    r2 = compare_scorecard.classify(
        base, cand, heldout=_good_heldout(), tracks=regressed
    )
    self.assertEqual(r2["verdict"], compare_scorecard.REJECT)
    self.assertEqual(r2["track_accounting"]["summary"]["targeted_abba_failed"], 1)

  def test_track_accounting_rejects_empty_and_nonfinite(self) -> None:
    base = _make_card()
    cand = _make_card(text_bytes=900, loc_total=900)
    r_empty = compare_scorecard.classify(
        base, cand, heldout=_good_heldout(), tracks=[]
    )
    self.assertEqual(r_empty["verdict"], compare_scorecard.REJECT)
    self.assertIn("tracks_empty_or_invalid", r_empty["reasons"])
    r_nan = compare_scorecard.evaluate_track(
        {
            "id": "bad",
            "kind": "COMPRESS",
            "text_bytes_delta": float("nan"),
        }
    )
    self.assertEqual(r_nan["verdict"], compare_scorecard.REJECT)
    self.assertIn("nonfinite_text_bytes_delta", r_nan["reasons"])
    # Direct evaluate_tracks rejects empty/invalid collections.
    for bad_col in ([], {}, ""):
      ev = compare_scorecard.evaluate_tracks(bad_col)  # type: ignore[arg-type]
      self.assertFalse(ev["all_passed"])
      self.assertEqual(ev.get("error"), "tracks_empty_or_invalid")

  def test_track_reconciliation_rejects_contradictory_claims(self) -> None:
    base = _make_card(text_bytes=1000, loc_total=1000)
    cand = _make_card(text_bytes=2000, loc_total=2000)
    bogus = [
        {
            "id": "fake-compress",
            "kind": "COMPRESS",
            "text_bytes_delta": -1,
            "loc_delta": 0,
        }
    ]
    res = compare_scorecard.classify(
        base, cand, heldout=_good_heldout(), tracks=bogus
    )
    self.assertEqual(res["verdict"], compare_scorecard.REJECT)
    self.assertTrue(
        any("track_reconciliation:text_bytes_mismatch" in r for r in res["reasons"])
    )
    self.assertTrue(
        any("track_reconciliation:loc_mismatch" in r for r in res["reasons"])
    )
    # Contradictory unity claim cannot qualify LAYER_LOWER when measured unity
    # is unchanged.
    base_u = _make_card(text_bytes=1000, loc_total=1000, tiers=3)
    cand_u = _make_card(text_bytes=1100, loc_total=1100, tiers=3)
    bogus_u = [
        {
            "id": "fake-lower",
            "kind": "LAYER_LOWER",
            "text_bytes_delta": 100,
            "loc_delta": 100,
            "unity": {"dispatch_tiers": -1},
        }
    ]
    res_u = compare_scorecard.classify(
        base_u, cand_u, heldout=_good_heldout(), tracks=bogus_u
    )
    self.assertEqual(res_u["verdict"], compare_scorecard.REJECT)
    self.assertTrue(
        any(
            "track_reconciliation:unity.dispatch_tiers_mismatch" in r
            for r in res_u["reasons"]
        )
    )

  def test_track_rejects_missing_perf_evidence_and_missing_loc(self) -> None:
    r_empty_perf = compare_scorecard.evaluate_track(
        {
            "id": "c1",
            "kind": "COMPRESS",
            "text_bytes_delta": -100,
            "loc_delta": -10,
            "performance": {"arm64": {}},
        }
    )
    self.assertEqual(r_empty_perf["verdict"], compare_scorecard.REJECT)
    self.assertIn("arm64_invalid_perf_entry", r_empty_perf["reasons"])
    r_zero_ok = compare_scorecard.evaluate_track(
        {
            "id": "c2",
            "kind": "COMPRESS",
            "text_bytes_delta": -100,
            "loc_delta": -10,
            "performance": {
                "arm64": {
                    "n_ok": 0,
                    "n_fail": 0,
                    "n_gt_5pct": 0,
                    "median_pct": 0.0,
                    "worst_delta_pct": 0.0,
                }
            },
        }
    )
    self.assertEqual(r_zero_ok["verdict"], compare_scorecard.REJECT)
    self.assertIn("arm64_missing_or_zero_n_ok", r_zero_ok["reasons"])
    r_no_loc = compare_scorecard.evaluate_track(
        {
            "id": "ll1",
            "kind": "LAYER_LOWER",
            "idioms_geomean_delta_pct": -10.0,
        }
    )
    self.assertEqual(r_no_loc["verdict"], compare_scorecard.REJECT)
    self.assertIn("missing_loc_delta", r_no_loc["reasons"])

  def test_cli_rejects_null_tracks_json(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      base_p = pathlib.Path(tmp) / "base.json"
      cand_p = pathlib.Path(tmp) / "cand.json"
      ho_p = pathlib.Path(tmp) / "ho.json"
      base_p.write_text(json.dumps(_make_card()), encoding="utf-8")
      cand_p.write_text(
          json.dumps(_make_card(text_bytes=900, loc_total=900)), encoding="utf-8"
      )
      ho_p.write_text(json.dumps(_good_heldout()), encoding="utf-8")
      for payload in ("null", '{"tracks": null}', "[]"):
        tr_p = pathlib.Path(tmp) / "tracks.json"
        tr_p.write_text(payload, encoding="utf-8")
        with self.assertRaises(SystemExit):
          compare_scorecard.main(
              [str(base_p), str(cand_p), "--heldout-json", str(ho_p), "--tracks-json", str(tr_p)]
          )


class BinarySizeTests(unittest.TestCase):
  def test_macho_symbol_sizes_fallback(self) -> None:
    nm_out = (
        "0000000000001000 (__TEXT,__text) external __ZN6stanli3fooEv\n"
        "0000000000001000 (__TEXT,__text) non-external __ZN6stanli8foo_dupEv\n"
        "0000000000001040 (__TEXT,__text) non-external __ZN5Eigen3barEv\n"
        "0000000000002000 (__DATA,__data) non-external _global_x\n"
    )
    otool_out = (
        "Section\n"
        "  sectname __text\n"
        "   segname __TEXT\n"
        "      addr 0x0000000000001000\n"
        "      size 0x00000000000000a0\n"
    )
    def fake_run(cmd, **kwargs):
      cp = mock.Mock()
      if cmd[0] == "nm" and "-n" in cmd:
        cp.returncode, cp.stdout = 0, nm_out
      elif cmd[0] == "nm":
        cp.returncode, cp.stdout = 1, ""
      elif cmd[0] == "otool":
        cp.returncode, cp.stdout = 0, otool_out
      elif cmd[0] == "c++filt":
        cp.returncode, cp.stdout = 0, "stanli::foo()\nEigen::bar()\n"
      else:
        cp.returncode, cp.stdout = 1, ""
      return cp

    with mock.patch("binary_size.subprocess.run", side_effect=fake_run):
      rows = binary_size.symbol_sizes(pathlib.Path("fake.dylib"))
    self.assertEqual(rows, [(0x40, "stanli::foo()"), (0x60, "Eigen::bar()")])
    buckets = binary_size.attribute(rows)
    self.assertEqual(buckets["stanli itself"], 0x40)
    self.assertEqual(buckets["Eigen (out-of-line)"], 0x60)

  def test_macho_caml_prefix_attributed_to_stanc3(self) -> None:
    buckets = binary_size.attribute(
        [(100, "_camlStanc__entry"), (50, "camlFoo__bar")]
    )
    self.assertEqual(buckets["embedded stanc3 (all OCaml)"], 150)
    self.assertEqual(buckets["unattributed"], 0)

  def test_macho_fat_binary_selects_single_arch_slice(self) -> None:
    seen_cmds = []

    def fake_run(cmd, **kwargs):
      seen_cmds.append(cmd)
      cp = mock.Mock()
      if cmd[0] == "lipo":
        cp.returncode, cp.stdout = 0, "x86_64 arm64\n"
      elif cmd[0] == "nm" and "-n" in cmd:
        cp.returncode = 0
        cp.stdout = "0000000000001000 (__TEXT,__text) external __ZN6stanli3fooEv\n"
      elif cmd[0] == "nm":
        cp.returncode, cp.stdout = 1, ""
      elif cmd[0] == "otool":
        cp.returncode = 0
        cp.stdout = (
            "  sectname __text\n   segname __TEXT\n"
            "      addr 0x0000000000001000\n      size 0x0000000000000020\n"
        )
      elif cmd[0] == "c++filt":
        cp.returncode, cp.stdout = 0, "stanli::foo()\n"
      else:
        cp.returncode, cp.stdout = 1, ""
      return cp

    with mock.patch("binary_size.platform.machine", return_value="arm64"), mock.patch(
        "binary_size.subprocess.run", side_effect=fake_run
    ):
      rows = binary_size.symbol_sizes(pathlib.Path("fat.dylib"))
    self.assertEqual(rows, [(0x20, "stanli::foo()")])
    nm_cmd = [c for c in seen_cmds if c[0] == "nm" and "-n" in c][0]
    ot_cmd = [c for c in seen_cmds if c[0] == "otool"][0]
    self.assertEqual(nm_cmd[1:3], ["-arch", "arm64"])
    self.assertEqual(ot_cmd[1:3], ["-arch", "arm64"])


class ProbeStructureTests(unittest.TestCase):
  def test_detects_overlapping_switches_and_duplicate_helpers(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      rt = root / "runtime/src"
      rt.mkdir(parents=True)
      sw = """
      void handle_one(int op) {
        switch (op) {
          case OP_A: break;
          case OP_B: break;
          case OP_C: break;
          case OP_D: break;
          case OP_E: break;
        }
      }
      double shared_helper_fn(double x) {
        return x * x;
      }
      """
      (rt / "a.cpp").write_text(sw, encoding="utf-8")
      (rt / "b.cpp").write_text(
          sw.replace("handle_one", "handle_two") + "\n#ifdef STANLI_FGLM_NEON\n#endif\n",
          encoding="utf-8",
      )
      rep = probe_structure.probe_repo(root, min_switch_ops=5, min_jaccard=0.8)
      self.assertEqual(rep["switch_count"], 2)
      self.assertEqual(len(rep["overlapping_switches"]), 1)
      self.assertEqual(rep["overlapping_switches"][0]["jaccard"], 1.0)
      names = [d["name"] for d in rep["duplicate_helpers"]]
      self.assertIn("shared_helper_fn", names)
      self.assertEqual(rep["arch_mirror_guard_count"], 1)

  def test_normalizes_nested_templates(self) -> None:
    rows = [
        (120, "stan::math::foo<Eigen::Matrix<double, -1, 1>>(int)"),
        (80, "stan::math::foo<Eigen::Matrix<float, 2, 2>>(double)"),
        (60, "stanli::(anonymous namespace)::alpha<int>(int)"),
        (50, "stanli::(anonymous namespace)::beta<double>(double)"),
        (40, "plain_symbol"),
    ]
    fams = probe_structure.scan_template_families(rows)
    by_name = {f["family"]: f for f in fams}
    self.assertEqual(len(by_name), 3)
    self.assertEqual(by_name["stan::math::foo<*>"]["instantiations"], 2)
    self.assertEqual(by_name["stan::math::foo<*>"]["bytes"], 200)
    self.assertIn("stanli::(anonymous namespace)::alpha<*>", by_name)
    self.assertIn("stanli::(anonymous namespace)::beta<*>", by_name)

  def test_same_line_nested_switch_lexical_ownership(self) -> None:
    src = "void f(int a, int b) { switch (a) { case OP_A: switch (b) { case OP_X: case OP_Y: break; } case OP_B: break; } }\n"
    sws = probe_structure.extract_opcode_switches(src, "s.cpp", min_ops=2)
    self.assertEqual(len(sws), 2)
    ops_sets = [set(s["ops"]) for s in sws]
    self.assertIn({"OP_A", "OP_B"}, ops_sets)
    self.assertIn({"OP_X", "OP_Y"}, ops_sets)

  def test_nested_switches_and_preserved_line_numbers(self) -> None:
    src = (
        "\n"
        "// comment line 2\n"
        "// comment line 3\n"
        "void outer(int a, int b) {\n"
        "  switch (a) {\n"
        "    case OP_A: break;\n"
        "    case OP_B:\n"
        "      switch (b) {\n"
        "        case OP_X: break;\n"
        "        case OP_Y: break;\n"
        "      }\n"
        "      break;\n"
        "  }\n"
        "}\n"
    )
    sws = probe_structure.extract_opcode_switches(src, "x.cpp", min_ops=2)
    self.assertEqual(len(sws), 2)
    self.assertEqual(sws[0]["line"], 5)
    self.assertEqual(sws[0]["ops"], ["OP_A", "OP_B"])
    self.assertEqual(sws[1]["line"], 8)
    self.assertEqual(sws[1]["ops"], ["OP_X", "OP_Y"])

  def test_source_loc_bloat_scanner(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      rt = root / "runtime/src"
      vl = root / "libs/veclift/src"
      rt.mkdir(parents=True)
      vl.mkdir(parents=True)
      tiled_loop = (
          "  for (int i = 0; i < n; i += 4) {\n"
          "    double acc = 0.0;\n"
          "    for (int k = 0; k < m; ++k) {\n"
          "      acc += x[i * m + k] * b[k];\n"
          "    }\n"
          "    out[i] = acc;\n"
          "  }\n"
      )
      (rt / "big.cpp").write_text(
          "void inline_short_concat_demo(int n, int op) {\n"
          "  if (n <= 4 && op == OP_A) return;\n"
          "  if (n == 2 && op == OP_B) return;\n"
          "}\n"
          "void tile_a(int n, int m, double* x, double* b, double* out) {\n"
          + tiled_loop
          + "}\n",
          encoding="utf-8",
      )
      (vl / "dup.cpp").write_text(
          "void tile_b(int n, int m, double* x, double* b, double* out) {\n"
          + tiled_loop
          + "}\n",
          encoding="utf-8",
      )
      fake_proc = mock.Mock(
          returncode=0,
          stdout="120\t20\truntime/src/big.cpp\n5\t15\tlibs/veclift/src/dup.cpp\n",
      )
      with mock.patch("hillclimb.probe_structure.subprocess.run", return_value=fake_proc):
        rep = probe_structure.probe_repo(root, base_ref="HEAD~1", min_dup_window=5, top_n=10)
      bloat = rep["source_loc_bloat"]
      self.assertEqual(bloat["top_files_by_loc"][0]["file"], "runtime/src/big.cpp")
      self.assertEqual(bloat["recent_loc_growth"]["net"], 90)
      self.assertEqual(bloat["recent_loc_growth"]["top_growing_files"][0]["net"], 100)
      self.assertTrue(
          any(m["name"] == "inline_short_concat_demo" for m in bloat["narrow_matchers"])
      )
      self.assertGreaterEqual(bloat["duplicated_block_count"], 1)
      self.assertTrue(any(d["has_loop"] for d in bloat["duplicated_blocks"]))
      md = probe_structure.format_markdown(rep)
      self.assertIn("Net LOC growth vs `HEAD~1`", md)
      self.assertIn("inline_short_concat_demo", md)

  def test_reflection_packet_and_markdown(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      rt = root / "runtime/src"
      rt.mkdir(parents=True)
      (rt / "foo.cpp").write_text(
          "void inline_short_demo(int n) { if (n <= 4) return; }\n",
          encoding="utf-8",
      )
      ledger = root / "ledger.jsonl"
      ledger.write_text(
          json.dumps({
              "id": "kept-1",
              "outcome": "keep",
              "verdict": "COMPRESS",
              "deltas": {"text_bytes": -100, "runtime_plus_veclift_loc": -50, "performance": {"x86_64": {"geomean_pct": -1.2}}},
          }) + "\n"
          + json.dumps({
              "id": "rej-1",
              "outcome": "reject",
              "verdict": "REJECT",
              "reason": "missing_lower_primitive",
              "deltas": {"text_bytes": 200, "runtime_plus_veclift_loc": 300},
          }) + "\n",
          encoding="utf-8",
      )
      fake_proc = mock.Mock(
          returncode=0,
          stdout="1200\t100\truntime/src/foo.cpp\n50\t20\truntime/kernels/bar.cpp\n",
      )
      with mock.patch("hillclimb.probe_structure.subprocess.run", return_value=fake_proc):
        pkt = probe_structure.build_reflection_packet(
            root, base_ref="HEAD~5", ledger_path=ledger, ledger_tail=10
        )
      self.assertEqual(pkt["kind"], "reflection_packet")
      self.assertEqual(pkt["net_loc_delta"], 1130)
      self.assertEqual(pkt["recommended_next_stroke"], "stroke2")
      self.assertEqual(pkt["net_loc_by_dir"][0]["dir"], "runtime/src")
      self.assertEqual(len(pkt["forcing_questions"]), 5)
      self.assertEqual(len(pkt["ledger_summary"]["recent_kept"]), 1)
      self.assertEqual(len(pkt["ledger_summary"]["recent_rejected"]), 1)
      self.assertEqual(len(pkt["ledger_summary"]["scorecard_trajectory"]), 2)
      md = probe_structure.format_reflection_markdown(pkt)
      self.assertIn("Architectural Reflection Packet", md)
      self.assertIn("Five Architectural Forcing Questions", md)
      self.assertIn("rej-1", md)
      self.assertIn("`stroke2`", md)


class ResidualAblationTests(unittest.TestCase):
  def test_parse_perf_stat_comma_grouped_and_csv(self) -> None:
    human = "   1,234 instructions\n   1,234,567 cycles\n"
    c1 = residual_ablation.parse_perf_stat(human)
    self.assertEqual(c1["instructions"], 1234.0)
    self.assertEqual(c1["cycles"], 1234567.0)
    csv_txt = "9876,,branch-misses,123,100.00,,\n"
    c2 = residual_ablation.parse_perf_stat(csv_txt)
    self.assertEqual(c2["branch-misses"], 9876.0)

  def test_delete_now_within_threshold(self) -> None:
    res = residual_ablation.diagnose(name="mirror_x", delta_pct=0.4)
    self.assertEqual(res["verdict"], residual_ablation.VERDICT_DELETE_NOW)
    self.assertIsNone(res["bucket"])

  def test_classifies_all_five_buckets(self) -> None:
    # 1. Missing lower-layer primitive.
    r1 = residual_ablation.diagnose(
        name="m1",
        delta_pct=15.0,
        jit_why="unsupported scalar fallback for gather op",
        base_asm=residual_ablation.summarize_asm("fadd v0.2d, v1.2d, v2.2d\n"),
        cand_asm=residual_ablation.summarize_asm("bl foo\n"),
    )
    self.assertEqual(r1["bucket"], residual_ablation.BUCKET_MISSING_PRIMITIVE)

    # 2. Codegen or regalloc defect.
    r2 = residual_ablation.diagnose(
        name="m2",
        delta_pct=8.0,
        base_asm=residual_ablation.summarize_asm("fmla v0.2d, v1.2d, v2.2d\n"),
        cand_asm=residual_ablation.summarize_asm(
            "mov v3.16b, v0.16b\nmov v4.16b, v1.16b\nstr d0, [sp, #8]\nfmla v0.2d, v1.2d, v2.2d\n"
        ),
    )
    self.assertEqual(r2["bucket"], residual_ablation.BUCKET_CODEGEN_REGALLOC)

    # 3. Pass-ordering blind spot.
    r3 = residual_ablation.diagnose(
        name="m3",
        delta_pct=22.0,
        jit_why="contracted fma hid reduction loop from matcher",
    )
    self.assertEqual(r3["bucket"], residual_ablation.BUCKET_PASS_ORDERING)

    # 4. Allocation or buffer overhead.
    r4 = residual_ablation.diagnose(
        name="m4",
        delta_pct=11.0,
        cand_manifest={"note": "alloc scratch tile_buf copy"},
        base_perf=residual_ablation.parse_perf_stat("100 cache-misses\n"),
        cand_perf=residual_ablation.parse_perf_stat("250 cache-misses\n"),
    )
    self.assertEqual(r4["bucket"], residual_ablation.BUCKET_ALLOC_BUFFER)

    # 5. Domain specialization (no defect signals).
    r5 = residual_ablation.diagnose(name="m5", delta_pct=35.0)
    self.assertEqual(r5["bucket"], residual_ablation.BUCKET_DOMAIN_SPEC)


class AbBenchCorpusPinCoresTests(unittest.TestCase):
  def _load_ab(self):
    harnesses = REPO / "harnesses"
    if str(harnesses) not in sys.path:
      sys.path.insert(0, str(harnesses))
    import ab_bench_corpus  # noqa: PLC0415

    return ab_bench_corpus

  def test_parse_pin_cores_valid_and_invalid(self) -> None:
    ab = self._load_ab()
    self.assertEqual(ab.parse_pin_cores("0,2,4,6"), [0, 2, 4, 6])
    self.assertEqual(ab.parse_pin_cores(" 3 , 1 "), [3, 1])
    for bad in ("", " ", "-1", "0,0", "0,,2", "abc"):
      with self.assertRaises(ValueError):
        ab.parse_pin_cores(bad)

  def test_pin_command_and_external_load(self) -> None:
    ab = self._load_ab()
    self.assertEqual(
        ab.pin_command(["bench_grad", "a"], 4, "/usr/bin/taskset"),
        ["/usr/bin/taskset", "-c", "4", "bench_grad", "a"],
    )
    self.assertEqual(
        ab.pin_command(["bench_grad", "a"], 4, None),
        ["bench_grad", "a"],
    )
    self.assertEqual(
        ab.pin_command(["bench_grad", "a"], None, "/usr/bin/taskset"),
        ["bench_grad", "a"],
    )
    self.assertEqual(ab.external_load(5.2, 4), 1.2000000000000002)
    self.assertEqual(ab.external_load(2.0, 6), 0.0)

  def test_wait_for_quiet_subtracts_active_workers(self) -> None:
    ab = self._load_ab()
    log: list = []
    # Raw load 5.0 with 4 active workers -> external 1.0 <= 2.5 (no pause).
    with mock.patch("ab_bench_corpus.os.getloadavg", return_value=(5.0, 5.0, 5.0)), mock.patch(
        "ab_bench_corpus.time.sleep"
    ) as sleep_mock:
      ab.wait_for_quiet(2.5, log, minutes=1, active_workers_fn=lambda: 4)
    self.assertEqual(log, [])
    sleep_mock.assert_not_called()

    # Raw load 8.0 with 4 active workers -> external 4.0 > 2.5 (pauses once).
    loads = iter([(8.0, 8.0, 8.0), (5.0, 5.0, 5.0)])
    with mock.patch("ab_bench_corpus.os.getloadavg", side_effect=lambda: next(loads)), mock.patch(
        "ab_bench_corpus.time.sleep"
    ) as sleep_mock:
      ab.wait_for_quiet(2.5, log, minutes=1, active_workers_fn=lambda: 4)
    self.assertEqual(len(log), 1)
    self.assertEqual(log[0]["active_workers"], 4)
    sleep_mock.assert_called_once()

  def test_same_core_pairing_and_resumable_append(self) -> None:
    ab = self._load_ab()
    import threading  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      src = root / "m.stan"
      src.write_text("model {}\n", encoding="utf-8")
      data_src = root / "d.json"
      data_src.write_text("{}\n", encoding="utf-8")
      results = root / "results.jsonl"
      work = root / "work"
      work.mkdir()
      recorded_cmds: list[list[str]] = []

      class FakeRunner:
        def require(self, phase, argv, timeout):
          recorded_cmds.append(list(map(str, argv)))
          return phase

        def text(self, event):
          return json.dumps({
              "points": [{"elapsed_ns": 1000.0, "iterations": 10, "values": [1.0]}]
          })

      fake_case = mock.Mock(source=src)
      with mock.patch("ab_bench_corpus.materialize_data", return_value=data_src), mock.patch(
          "ab_bench_corpus.parse_timing",
          return_value={"points": [{"elapsed_ns": 1000.0, "iterations": 10, "values": [1.0]}]},
      ), mock.patch("ab_bench_corpus.os.getloadavg", return_value=(0.5, 0.5, 0.5)):
        rec = ab.run_model_record(
            index=0,
            total=1,
            name="m1",
            case=fake_case,
            names=["base", "new"],
            binaries={"base": root / "base", "new": root / "new"},
            arm_env={"base": [], "new": []},
            rounds=3,
            warmup_ms=10,
            measure_ms=10,
            timeout=10,
            load_limit=3.0,
            runner=FakeRunner(),
            work=work,
            results=results,
            pauses=[],
            core=6,
            taskset_path="/usr/bin/taskset",
            results_lock=threading.Lock(),
        )
      self.assertEqual(rec["status"], "ok")
      self.assertEqual(rec["core"], 6)
      # 1 MIR compile + 3 rounds * 2 arms = 7 commands, all pinned to core 6.
      self.assertEqual(len(recorded_cmds), 7)
      for cmd in recorded_cmds:
        self.assertEqual(cmd[:3], ["/usr/bin/taskset", "-c", "6"])
      self.assertEqual(rec["orders"], [["base", "new"], ["new", "base"], ["base", "new"]])
      self.assertEqual(ab.load_done_models(results), {"m1"})

      # Concurrent lock-safe appends keep every JSONL row intact.
      lock = threading.Lock()
      def add_many(prefix: str) -> None:
        for i in range(25):
          ab.append_result(results, {"model": f"{prefix}_{i}", "status": "ok"}, lock=lock)

      ts = [threading.Thread(target=add_many, args=(f"t{k}",)) for k in range(4)]
      for t in ts:
        t.start()
      for t in ts:
        t.join()
      self.assertEqual(len(ab.load_done_models(results)), 101)

  def test_parallel_interrupt_kills_active_and_joins_without_partial_rows(self) -> None:
    ab = self._load_ab()
    import threading  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      src = root / "m.stan"
      src.write_text("model {}\n", encoding="utf-8")
      data_src = root / "d.json"
      data_src.write_text("{}\n", encoding="utf-8")
      results = root / "results.jsonl"
      work = root / "work"
      work.mkdir()
      killed = threading.Event()
      entered = threading.Event()

      class FakeRunner:
        def kill_active(self):
          killed.set()

        def require(self, phase, argv, timeout):
          entered.set()
          killed.wait(timeout=5.0)
          raise ab.PhaseFailure("killed")

        def text(self, event):
          return ""

      fake_case = mock.Mock(source=src)
      orig_join = threading.Thread.join
      raised = [False]

      def interrupt_once(self_t, timeout=None):
        if not raised[0] and entered.wait(timeout=5.0):
          raised[0] = True
          raise KeyboardInterrupt()
        return orig_join(self_t, timeout=timeout)

      common = dict(
          total=2,
          names=["base", "new"],
          binaries={"base": root / "base", "new": root / "new"},
          arm_env={"base": [], "new": []},
          rounds=2,
          warmup_ms=10,
          measure_ms=10,
          timeout=10,
          load_limit=3.0,
          runner=FakeRunner(),
          work=work,
          results=results,
          pauses=[],
          taskset_path=None,
      )
      with mock.patch("ab_bench_corpus.materialize_data", return_value=data_src), mock.patch(
          "ab_bench_corpus.os.getloadavg", return_value=(0.5, 0.5, 0.5)
      ), mock.patch.object(threading.Thread, "join", interrupt_once):
        with self.assertRaises(KeyboardInterrupt):
          ab.run_parallel_pinned(
              [0],
              [(0, "m1"), (1, "m2")],
              {"m1": fake_case, "m2": fake_case},
              common["runner"],
              common,
          )
      self.assertTrue(killed.is_set())
      self.assertEqual(ab.load_done_models(results), set())

  def test_runner_kill_active_blocks_subsequent_launch(self) -> None:
    ab = self._load_ab()
    with tempfile.TemporaryDirectory() as tmp:
      runner = ab.Runner(pathlib.Path(tmp))
      runner.kill_active()
      self.assertTrue(runner.cancelled)
      with mock.patch("corpus_bench.subprocess.Popen") as popen_mock:
        rec = runner.run("m/mir", [sys.executable, "-c", "pass"], timeout=5.0)
      self.assertEqual(rec["status"], "interrupted")
      popen_mock.assert_not_called()
      self.assertEqual(runner.active, set())

  def test_failed_records_are_retried_and_latest_wins(self) -> None:
    ab = self._load_ab()
    with tempfile.TemporaryDirectory() as td:
      results = pathlib.Path(td) / "results.jsonl"
      cfg = ab.compute_config_hash(
          {"base": "aaa", "new": "bbb"},
          {"base": [], "new": []},
          3,
          200,
          250,
          "benchmark_points",
          "ccc",
      )
      in_hashes = {
          "m_fail": ab.compute_input_hash("s1", "d1", [[0.1]]),
          "m_ok": ab.compute_input_hash("s2", "d2", [[0.2]]),
          "m_retry_ok": ab.compute_input_hash("s3", "d3", [[0.3]]),
          "m_regressed": ab.compute_input_hash("s4", "d4", [[0.4]]),
      }
      rows = [
          {"model": "m_fail", "status": "failed", "config_hash": cfg, "input_hash": in_hashes["m_fail"]},
          {"model": "m_ok", "status": "ok", "config_hash": cfg, "input_hash": in_hashes["m_ok"]},
          {"model": "m_retry_ok", "status": "failed", "config_hash": cfg, "input_hash": in_hashes["m_retry_ok"]},
          {"model": "m_retry_ok", "status": "ok", "config_hash": cfg, "input_hash": in_hashes["m_retry_ok"]},
          {"model": "m_regressed", "status": "ok", "config_hash": cfg, "input_hash": in_hashes["m_regressed"]},
          {"model": "m_regressed", "status": "failed", "config_hash": cfg, "input_hash": in_hashes["m_regressed"]},
      ]
      results.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
      self.assertEqual(ab.load_done_models(results, cfg, in_hashes), {"m_ok", "m_retry_ok"})
      self.assertEqual(ab.load_done_models(results), {"m_ok", "m_retry_ok"})

  def test_changed_config_or_input_hash_invalidates_reuse(self) -> None:
    ab = self._load_ab()
    with tempfile.TemporaryDirectory() as td:
      results = pathlib.Path(td) / "results.jsonl"
      cfg1 = ab.compute_config_hash(
          {"base": "aaa", "new": "bbb"},
          {"base": [], "new": []},
          3,
          200,
          250,
          "benchmark_points",
          "ccc",
      )
      cfg2 = ab.compute_config_hash(
          {"base": "aaa", "new": "ddd"},
          {"base": [], "new": []},
          3,
          200,
          250,
          "benchmark_points",
          "ccc",
      )
      in1 = ab.compute_input_hash("s1", "d1", [[0.1]])
      in2 = ab.compute_input_hash("s1", "d1", [[0.2]])
      results.write_text(
          json.dumps({
              "model": "m1",
              "status": "ok",
              "config_hash": cfg1,
              "input_hash": in1,
          })
          + "\n"
      )
      self.assertEqual(ab.load_done_models(results, cfg1, {"m1": in1}), {"m1"})
      self.assertEqual(ab.load_done_models(results, cfg2, {"m1": in1}), set())
      self.assertEqual(ab.load_done_models(results, cfg1, {"m1": in2}), set())
      self.assertEqual(ab.load_done_models(results, cfg1, {}), set())

  def test_summarize_timing_points_aggregates_finite_only(self) -> None:
    ab = self._load_ab()
    timing = {
        "points": [
            {"point": 0, "finite": False},
            {"point": 1, "finite": True, "elapsed_ns": 1000, "iterations": 10, "values": [1.5, 2.5]},
            {"point": 2, "finite": True, "elapsed_ns": 3000, "iterations": 30, "values": [3.5, 4.5]},
        ]
    }
    ns, vals, finite_ids, dropped_ids = ab.summarize_timing_points(timing)
    self.assertAlmostEqual(ns, 100.0)
    self.assertEqual(vals, [1.5, 2.5])
    self.assertEqual(finite_ids, (1, 2))
    self.assertEqual(dropped_ids, (0,))
    with self.assertRaises(ValueError):
      ab.summarize_timing_points({"points": [{"point": 0, "finite": False}]})

  def test_config_hash_tracks_pin_load_compiler_and_env(self) -> None:
    ab = self._load_ab()
    base = ab.compute_config_hash(
        {"a": "1"}, {"a": []}, 3, 200, 250, "benchmark_points", "p",
        pin_cores=[0, 2], load_limit=2.5, compiler_sha256="c1", env_vars={"STANLI_FOO": "1"},
    )
    self.assertNotEqual(
        base,
        ab.compute_config_hash(
            {"a": "1"}, {"a": []}, 3, 200, 250, "benchmark_points", "p",
            pin_cores=[1, 3], load_limit=2.5, compiler_sha256="c1", env_vars={"STANLI_FOO": "1"},
        ),
    )
    self.assertNotEqual(
        base,
        ab.compute_config_hash(
            {"a": "1"}, {"a": []}, 3, 200, 250, "benchmark_points", "p",
            pin_cores=[0, 2], load_limit=4.0, compiler_sha256="c1", env_vars={"STANLI_FOO": "1"},
        ),
    )
    self.assertNotEqual(
        base,
        ab.compute_config_hash(
            {"a": "1"}, {"a": []}, 3, 200, 250, "benchmark_points", "p",
            pin_cores=[0, 2], load_limit=2.5, compiler_sha256="c2", env_vars={"STANLI_FOO": "1"},
        ),
    )
    self.assertNotEqual(
        base,
        ab.compute_config_hash(
            {"a": "1"}, {"a": []}, 3, 200, 250, "benchmark_points", "p",
            pin_cores=[0, 2], load_limit=2.5, compiler_sha256="c1", env_vars={"STANLI_FOO": "2"},
        ),
    )

  def test_truncated_trailing_jsonl_warned_and_interior_raises(self) -> None:
    ab = self._load_ab()
    with tempfile.TemporaryDirectory() as td:
      results = pathlib.Path(td) / "results.jsonl"
      for suffix in ('{"model": "m2", "sta\n', '{"model": "m2", "sta'):
        results.write_text('{"model": "m1", "status": "ok"}\n' + suffix)
        self.assertEqual(ab.load_latest_records(results), {"m1": {"model": "m1", "status": "ok"}})
        # Subsequent append must stay valid JSONL and reload cleanly.
        ab.append_result(results, {"model": "m2", "status": "ok"})
        self.assertEqual(
            ab.load_latest_records(results),
            {"m1": {"model": "m1", "status": "ok"}, "m2": {"model": "m2", "status": "ok"}},
        )
      results.write_text('{"model": "m1", "status": "ok"}\n{bad}\n{"model": "m2", "status": "ok"}\n')
      with self.assertRaisesRegex(ValueError, r"results\.jsonl:2: corrupt JSONL"):
        ab.load_latest_records(results)

  def test_ab_bench_rejects_unknown_models_and_nonpositive_rounds(self) -> None:
    ab = self._load_ab()
    with tempfile.TemporaryDirectory() as td:
      root = pathlib.Path(td)
      base_bin = root / "base"
      new_bin = root / "new"
      base_bin.write_bytes(b"base")
      new_bin.write_bytes(b"new")
      models_f = root / "models.txt"
      models_f.write_text("known\nmissing_model\n")
      out_dir = root / "out"
      argv_rounds = [
          "ab_bench_corpus.py", str(root), str(out_dir),
          "--arm", f"base={base_bin}", "--arm", f"new={new_bin}",
          "--synthetic", "--rounds", "0",
      ]
      with mock.patch.object(sys, "argv", argv_rounds):
        with self.assertRaisesRegex(SystemExit, "--rounds must be >= 1"):
          ab.main()
      argv_unknown = [
          "ab_bench_corpus.py", str(root), str(out_dir),
          "--arm", f"base={base_bin}", "--arm", f"new={new_bin}",
          "--synthetic", "--models", str(models_f), "--rounds", "1",
      ]
      with mock.patch.object(sys, "argv", argv_unknown), mock.patch.object(
          ab, "corpus_cases", return_value={"known": mock.Mock()}
      ):
        with self.assertRaisesRegex(SystemExit, "missing_model"):
          ab.main()

  def test_run_model_record_rejects_mismatched_finite_points(self) -> None:
    ab = self._load_ab()
    with tempfile.TemporaryDirectory() as td:
      root = pathlib.Path(td)
      src = root / "m.stan"
      data_src = root / "m.json"
      src.write_text("parameters { real x; } model { x ~ normal(0, 1); }")
      data_src.write_text("{}")
      work = root / "work"
      work.mkdir()
      results = root / "results.jsonl"

      class FakeRunner:
        def __init__(self):
          self.calls = 0

        def require(self, phase, cmd, timeout):
          return {"phase": phase}

        def text(self, event):
          if event["phase"].endswith("/base"):
            return json.dumps({
                "points": [
                    {"point": 0, "finite": True, "elapsed_ns": 1000, "iterations": 10, "values": [1.0]},
                    {"point": 1, "finite": True, "elapsed_ns": 1000, "iterations": 10, "values": [2.0]},
                ]
            })
          return json.dumps({
              "points": [
                  {"point": 0, "finite": True, "elapsed_ns": 1000, "iterations": 10, "values": [1.0]},
                  {"point": 1, "finite": False},
              ]
          })

      fake_case = mock.Mock(source=src)
      with mock.patch("ab_bench_corpus.materialize_data", return_value=data_src), mock.patch(
          "ab_bench_corpus.parse_timing",
          side_effect=lambda txt, *a: json.loads(txt),
      ), mock.patch("ab_bench_corpus.os.getloadavg", return_value=(0.5, 0.5, 0.5)):
        rec = ab.run_model_record(
            index=0,
            total=1,
            name="m1",
            case=fake_case,
            names=["base", "new"],
            binaries={"base": root / "base", "new": root / "new"},
            arm_env={"base": [], "new": []},
            rounds=1,
            warmup_ms=10,
            measure_ms=10,
            timeout=10,
            load_limit=3.0,
            runner=FakeRunner(),
            work=work,
            results=results,
            pauses=[],
            points_data=[[0.1], [0.2]],
            point_source="reference_run",
        )
      self.assertEqual(rec["status"], "failed")
      self.assertIn("finite point set mismatch", rec["note"])

  def test_ab_bench_main_exits_nonzero_when_any_model_fails(self) -> None:
    ab = self._load_ab()
    with tempfile.TemporaryDirectory() as td:
      root = pathlib.Path(td)
      base_bin = root / "base"
      new_bin = root / "new"
      base_bin.write_bytes(b"base")
      new_bin.write_bytes(b"new")
      src = root / "m.stan"
      data = root / "m.json"
      src.write_text("parameters { real x; } model { x ~ normal(0, 1); }")
      data.write_text("{}")
      out_dir = root / "out"
      fake_case = mock.Mock(source=src)

      def fake_run(**kwargs):
        rec = {
            "model": kwargs["name"],
            "status": "failed",
            "note": "boom",
            "config_hash": kwargs["config_hash"],
            "input_hash": kwargs["input_hash"],
        }
        ab.append_result(kwargs["results"], rec)
        return rec

      argv = [
          "ab_bench_corpus.py",
          str(root),
          str(out_dir),
          "--arm",
          f"base={base_bin}",
          "--arm",
          f"new={new_bin}",
          "--synthetic",
          "--rounds",
          "1",
      ]
      with mock.patch.object(sys, "argv", argv), mock.patch.object(
          ab, "corpus_cases", return_value={"m_bad": fake_case}
      ), mock.patch.object(
          ab, "materialize_data", return_value=data
      ), mock.patch.object(
          ab, "run_model_record", side_effect=fake_run
      ):
        with self.assertRaises(SystemExit) as ctx:
          ab.main()
      self.assertEqual(ctx.exception.code, 1)


if __name__ == "__main__":
  unittest.main()
