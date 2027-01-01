#!/usr/bin/env python3
"""Tests for the speedup charts in docs/benchmarks.md."""

import csv
import pathlib
import sys
import unittest
import xml.etree.ElementTree as ET

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import benchmark_charts as charts


def row(model, speedup, total=None):
    return {"model": model, "paired_speedup": "" if speedup is None else str(speedup),
            "stanli_estimated_s": "" if total is None else "1",
            "cmdstan_estimated_s": "" if total is None else str(total)}


class SpeedupTests(unittest.TestCase):
    def test_a_model_without_a_category_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "new_model"):
            charts.speedups([row("a", 2), row("new_model", None)], {"a": "glm"})

    def test_an_unknown_category_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "regresion"):
            charts.speedups([row("a", 2)], {"a": "regresion"})

    def test_unmeasured_models_are_left_out(self):
        points = charts.speedups([row("a", 2), row("b", None)], {"a": "glm", "b": "ode"})
        self.assertEqual(points, [charts.Point("a", 2.0, None, "glm")])

    def test_total_sampling_is_the_ratio_of_the_two_estimates(self):
        points = charts.speedups([row("a", 2, total=30)], {"a": "glm"})
        self.assertEqual(points[0].total, 30.0)

    def test_small_categories_fold_into_other(self):
        points = [charts.Point(f"g{i}", 2.0, None, "glm") for i in range(5)]
        points.append(charts.Point("o", 0.5, None, "ode"))
        folded = charts.fold_small(points)
        self.assertEqual([p.category for p in folded], ["glm"] * 5 + ["other"])


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row(f"glm_{i}", 2 + i, total=20 + i) for i in range(5)]
        self.rows += [row(f"ode_{i}", 0.5 + i / 10) for i in range(5)]
        self.rows += [row("unmeasured", None)]
        self.categories = {r["model"]: r["model"].split("_")[0] for r in self.rows}
        self.categories["unmeasured"] = "other"
        self.out = charts.render(self.rows, self.categories)

    def test_all_three_charts_are_well_formed_and_repeatable(self):
        self.assertEqual(
            sorted(self.out),
            ["benchmark-by-category.svg", "benchmark-by-model.svg", "benchmark-time-saved.svg"],
        )
        for text in self.out.values():
            ET.fromstring(text)
        self.assertEqual(self.out, charts.render(self.rows, self.categories))

    def test_by_model_draws_aligned_speedup_histograms_and_medians(self):
        text = self.out["benchmark-by-model.svg"]
        root = ET.fromstring(text)
        grad_bars = [e for e in root.iter("{http://www.w3.org/2000/svg}rect")
                     if e.get("class") == "grad" and e.get("rx") == "1.2"]
        total_bars = [e for e in root.iter("{http://www.w3.org/2000/svg}rect")
                      if e.get("class") == "total" and e.get("rx") == "1.2"]
        self.assertGreater(len(grad_bars), 0)
        self.assertGreater(len(total_bars), 0)
        self.assertIn("median 1.45x", text)
        self.assertIn("median 22x", text)
        self.assertIn("· geomean 1.6x</tspan>", text)
        self.assertIn("· geomean 22x</tspan>", text)
        self.assertIn("5/10 faster", text)
        self.assertIn("5/5 faster", text)
        self.assertIn("glm_4 6x", text)

    def test_time_saved_handles_wins_losses_and_setup_breakdown(self):
        text = self.out["benchmark-time-saved.svg"]
        self.assertIn("Faster on 5 of 5 models", text)
        self.assertIn("median 22x (+21s saved)", text)
        self.assertIn("Binned median", text)
        self.assertIn("Constant Stanli time", text)
        mixed = [
            {"model": "win_compile", "paired_speedup": "2",
             "cmdstan_stanc_s": "0.5", "cmdstan_build_s": "4.5",
             "stanli_compile_s": "0.01", "stanli_prep_s": "0.01",
             "cmdstan_estimated_s": "5.2", "stanli_estimated_s": "0.12"},
            {"model": "win_sample", "paired_speedup": "3",
             "cmdstan_stanc_s": "0.5", "cmdstan_build_s": "2.5",
             "stanli_compile_s": "0.02", "stanli_prep_s": "0.03",
             "cmdstan_estimated_s": "93.0", "stanli_estimated_s": "30.05"},
            {"model": "slow_model", "paired_speedup": "0.5",
             "cmdstan_stanc_s": "0.5", "cmdstan_build_s": "1.0",
             "stanli_compile_s": "0.1", "stanli_prep_s": "0.1",
             "cmdstan_estimated_s": "10.0", "stanli_estimated_s": "22.0"},
        ]
        svg = charts.render_time_saved(mixed)
        root = ET.fromstring(svg)
        self.assertIn("Time lost (1)", svg)
        self.assertIn("Mostly compile time saved (1)", svg)
        self.assertIn("Mostly sampling time saved (1)", svg)
        self.assertIn("2/3 faster", svg)
        self.assertIn("1 slower", svg)
        self.assertIn("prefers-color-scheme:dark", svg)
        loss_dots = [e for e in root.iter("{http://www.w3.org/2000/svg}circle")
                     if e.get("class") == "loss" and e.get("r") == "3.2"]
        grad_dots = [e for e in root.iter("{http://www.w3.org/2000/svg}circle")
                     if e.get("class") == "grad" and e.get("r") == "3.2"]
        total_dots = [e for e in root.iter("{http://www.w3.org/2000/svg}circle")
                      if e.get("class") == "total" and e.get("r") == "3.2"]
        self.assertEqual((len(grad_dots), len(total_dots), len(loss_dots)), (1, 1, 1))
        # Constant Stanli-time iso-lines are clipped to the plot area.
        clips = list(root.iter("{http://www.w3.org/2000/svg}clipPath"))
        self.assertEqual(len(clips), 1)
        clipped_iso = [e for e in root.findall(".//{http://www.w3.org/2000/svg}g[@clip-path]/"
                                                "{http://www.w3.org/2000/svg}line")
                       if e.get("class") == "iso"]
        self.assertGreaterEqual(len(clipped_iso), 1)

    def test_time_saved_binned_median_curve_and_edge_cases(self):
        # Empty / invalid rows render a clean placeholder SVG.
        for bad in ([], [row("a", 2)],
                    [{"model": "zero", "cmdstan_estimated_s": "0", "stanli_estimated_s": "1"}],
                    [{"model": "neg", "cmdstan_estimated_s": "5", "stanli_estimated_s": "-1"}]):
            svg = charts.render_time_saved(bad)
            ET.fromstring(svg)
            self.assertIn("No total sampling estimates available.", svg)
        # Single row and identical rows render without division-by-zero.
        single = charts.render_time_saved([row("only", 2, total=10)])
        ET.fromstring(single)
        self.assertIn("All 1 models:", single)
        identical = charts.render_time_saved([row(f"m{i}", 2, total=10) for i in range(6)])
        ET.fromstring(identical)
        self.assertIn("All 6 models:", identical)
        # Larger dataset draws a crisp binned median polyline with markers.
        spread = [{"model": f"m{i}", "paired_speedup": "2",
                   "cmdstan_estimated_s": str(2.0 * (1.8 ** i)),
                   "stanli_estimated_s": str(0.1 * (1.5 ** i))}
                  for i in range(20)]
        svg = charts.render_time_saved(spread)
        root = ET.fromstring(svg)
        medlines = [e for e in root.iter("{http://www.w3.org/2000/svg}polyline")
                    if e.get("class") == "medline"]
        self.assertEqual(len(medlines), 1)
        meddots = [e for e in root.iter("{http://www.w3.org/2000/svg}circle")
                   if e.get("class") == "meddot" and e.get("r") == "3.4"]
        self.assertGreaterEqual(len(meddots), 2)
        self.assertEqual(len(medlines[0].get("points").split()), len(meddots))

    def test_time_saved_corpus_callouts_do_not_overlap(self):
        with (REPO / "output/corpus-performance/benchmark-summary.tsv").open(newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        svg = charts.render_time_saved(rows)
        root = ET.fromstring(svg)
        cmd_h = sum(float(r["cmdstan_estimated_s"]) for r in rows
                    if r.get("cmdstan_estimated_s")) / 3600.0
        stn_h = sum(float(r["stanli_estimated_s"]) for r in rows
                    if r.get("stanli_estimated_s")) / 3600.0
        sav_h = cmd_h - stn_h
        pct = round(100.0 * sav_h / cmd_h)
        self.assertIn(f"{cmd_h:.1f}h → {stn_h:.1f}h ({sav_h:.1f}h saved, {pct}%)", svg)
        card = next(e for e in root.iter("{http://www.w3.org/2000/svg}rect")
                    if e.get("class") == "card")
        cx, cy = float(card.get("x")), float(card.get("y"))
        card_rect = (cx, cy, cx + float(card.get("width")), cy + float(card.get("height")))
        callouts = {}
        for t in root.iter("{http://www.w3.org/2000/svg}text"):
            if "halo" not in (t.get("class") or "").split():
                continue
            x, y = float(t.get("x")), float(t.get("y"))
            w = len(t.text) * 6.0 + 4.0
            anchor = t.get("text-anchor", "start")
            if anchor == "start":
                rect = (x, y - 10.0, x + w, y + 3.0)
            elif anchor == "end":
                rect = (x - w, y - 10.0, x, y + 3.0)
            else:
                rect = (x - w / 2, y - 10.0, x + w / 2, y + 3.0)
            callouts[t.text] = rect
        self.assertIn("cm_ddm", callouts)
        self.assertIn("ctsem_ctsm_400", callouts)
        names = sorted(callouts)
        for name, rect in callouts.items():
            self.assertFalse(charts._rects_overlap(rect, card_rect),
                             f"{name} overlaps summary card")
            self.assertGreaterEqual(rect[0], 58.0, f"{name} clips left axis")
            self.assertLessEqual(rect[2], 828.0, f"{name} clips right plot edge")
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(charts._rects_overlap(callouts[a], callouts[b]),
                                 f"{a} overlaps {b}")

    def test_hours_keep_one_decimal_below_100h(self):
        # A summed total keeps the precision of its parts: 5.5h + 19.3h
        # renders as 24.8h, not 25h.
        hour = 3600
        self.assertEqual(charts.format_duration(5.5 * hour), "5.5h")
        self.assertEqual(charts.format_duration(19.3 * hour), "19.3h")
        self.assertEqual(charts.format_duration(24.8 * hour), "24.8h")
        self.assertEqual(charts.format_duration(36.3 * hour), "36.3h")
        self.assertEqual(charts.format_duration(24.8 * hour, signed=True),
                         "+24.8h")
        self.assertEqual(charts.format_duration(99.94 * hour), "99.9h")
        self.assertEqual(charts.format_duration(123.4 * hour), "123h")
        self.assertEqual(charts.format_duration(25 * hour, tick=True), "25h")

    def test_singleton_has_x_axis_ticks_and_card_avoids_curve(self):
        ns = "{http://www.w3.org/2000/svg}"
        for cs in (0.001, 5.0, 60.0, 1000.0, 1e6):
            svg = charts.render_time_saved([
                dict(model="one", cmdstan_estimated_s=str(cs),
                     stanli_estimated_s=str(cs / 2.0)),
            ])
            root = ET.fromstring(svg)
            xticks = [e.text for e in root.iter(ns + "text") if e.get("y") == "433"]
            self.assertTrue(xticks, f"missing x-axis tick for singleton cs={cs}")

        spread = [
            dict(model=f"m{i}", cmdstan_estimated_s=str(2 * 1.8 ** i),
                 stanli_estimated_s=str(0.1 * 1.5 ** i))
            for i in range(20)
        ]
        root = ET.fromstring(charts.render_time_saved(spread))
        card = next(e for e in root.iter(ns + "rect") if e.get("class") == "card")
        cx, cy = float(card.get("x")), float(card.get("y"))
        cw, ch = float(card.get("width")), float(card.get("height"))
        card_rect = (cx, cy, cx + cw, cy + ch)
        for dot in root.iter(ns + "circle"):
            if dot.get("class") in ("grad", "total", "loss"):
                px, py = float(dot.get("cx")), float(dot.get("cy"))
                self.assertFalse(cx <= px <= cx + cw and cy <= py <= cy + ch,
                                 f"dot ({px},{py}) overlaps summary card {card_rect}")

    def test_by_category_orders_rows_by_median(self):
        text = self.out["benchmark-by-category.svg"]
        self.assertLess(text.index("GLMs"), text.index("ODEs and solvers"))
        self.assertIn(">4x<", text)
        self.assertIn(">0.7x<", text)
        self.assertIn(">22x<", text)

    def test_by_category_subtitle_pairs_overall_medians_with_geomeans(self):
        text = self.out["benchmark-by-category.svg"]
        self.assertIn("All 10 models: median gradient 1.45x (geomean 1.6x), "
                      "median total sampling 22x (geomean 22x).", text)


class CheckedInLabelTests(unittest.TestCase):
    def test_every_benchmark_model_has_a_category(self):
        with (REPO / "output/corpus-performance/benchmark-summary.tsv").open(newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        categories = charts.load_categories()
        charts.speedups(rows, categories)
        self.assertLessEqual({r["model"] for r in rows}, set(categories))
        pdb = REPO / "deps" / "posteriordb"
        if pdb.exists():
            sys.path.insert(0, str(REPO / "tools"))
            from corpus_inventory import corpus_cases  # noqa: PLC0415
            inventory = set(corpus_cases(pdb, "all"))
            self.assertEqual(sorted(categories), sorted(inventory))
            self.assertEqual(set(categories.values()) - set(charts.CATEGORIES), set())


if __name__ == "__main__":
    unittest.main()
