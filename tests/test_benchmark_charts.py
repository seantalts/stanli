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

    def test_both_charts_are_well_formed_and_repeatable(self):
        self.assertEqual(sorted(self.out), ["benchmark-by-category.svg", "benchmark-by-model.svg"])
        for text in self.out.values():
            ET.fromstring(text)
        self.assertEqual(self.out, charts.render(self.rows, self.categories))

    def test_by_model_draws_one_bar_per_measured_model_and_the_median(self):
        root = ET.fromstring(self.out["benchmark-by-model.svg"])
        bars = [e for e in root.iter("{http://www.w3.org/2000/svg}rect")
                if e.get("class") == "grad" and e.get("rx") is None]
        dots = [e for e in root.iter("{http://www.w3.org/2000/svg}circle")
                if e.get("class") == "total" and e.get("r") == "1.7"]
        self.assertEqual((len(bars), len(dots)), (10, 5))
        self.assertIn("median gradient 1.45x", self.out["benchmark-by-model.svg"])
        self.assertIn("median total sampling 22x", self.out["benchmark-by-model.svg"])
        self.assertIn("faster in 5 of 10 models", self.out["benchmark-by-model.svg"])
        self.assertIn("glm_4 6x", self.out["benchmark-by-model.svg"])

    def test_by_category_orders_rows_by_median(self):
        text = self.out["benchmark-by-category.svg"]
        self.assertLess(text.index("GLMs"), text.index("ODEs and solvers"))
        self.assertIn(">4x<", text)
        self.assertIn(">0.7x<", text)
        self.assertIn(">22x<", text)


class CheckedInLabelTests(unittest.TestCase):
    def test_every_benchmark_model_has_a_category(self):
        with (REPO / "output/corpus-performance/benchmark-summary.tsv").open(newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        categories = charts.load_categories()
        charts.speedups(rows, categories)
        self.assertEqual(sorted(categories), sorted(r["model"] for r in rows))


if __name__ == "__main__":
    unittest.main()
