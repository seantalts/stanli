#!/usr/bin/env python3
"""Unit tests for tools/bench_interp_wasm.py."""
from __future__ import annotations

import contextlib
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import bench_interp_wasm as biw  # noqa: E402


class BenchInterpWasmTest(unittest.TestCase):
    def test_default_suite_covers_all_tiers_with_unique_names(self):
        names = [e.name for e in biw.DEFAULT_SUITE]
        self.assertEqual(len(names), len(set(names)))
        tiers = {e.tier for e in biw.DEFAULT_SUITE}
        self.assertEqual(tiers, {"tiny", "medium", "large"})
        self.assertGreaterEqual(len(biw.DEFAULT_SUITE), 10)

    def test_cli_validation_single_and_abba_modes(self):
        ap = biw.build_arg_parser()
        args = ap.parse_args(["--native-bench", "/tmp/bench_grad"])
        self.assertEqual(biw.validate_args(args), "single")

        args = ap.parse_args(["--wasm-dir", "/tmp/build-wasm"])
        self.assertEqual(biw.validate_args(args), "single")

        args = ap.parse_args(["--base-native", "/tmp/a", "--new-native", "/tmp/b"])
        self.assertEqual(biw.validate_args(args), "abba")

        args = ap.parse_args([
            "--base-native", "/tmp/a", "--new-native", "/tmp/b",
            "--base-wasm", "/tmp/wa", "--new-wasm", "/tmp/wb",
        ])
        self.assertEqual(biw.validate_args(args), "abba")

        with self.assertRaises(ValueError):
            biw.validate_args(ap.parse_args([]))
        with self.assertRaises(ValueError):
            biw.validate_args(ap.parse_args(["--base-native", "/tmp/a"]))
        with self.assertRaises(ValueError):
            biw.validate_args(ap.parse_args(["--base-wasm", "/tmp/wa"]))
        with self.assertRaises(ValueError):
            biw.validate_args(ap.parse_args([
                "--native-bench", "/tmp/n",
                "--base-native", "/tmp/a", "--new-native", "/tmp/b",
            ]))
        with self.assertRaises(ValueError):
            biw.validate_args(ap.parse_args([
                "--native-bench", "/tmp/n", "--rounds", "0",
            ]))

    def test_abba_order_interleaves_base_and_new(self):
        seq = [biw.abba_order(i) for i in range(5)]
        self.assertEqual(seq, [
            ("base", "new"),
            ("new", "base"),
            ("base", "new"),
            ("new", "base"),
            ("base", "new"),
        ])

    def test_summarize_ab_speedup_range_and_regression(self):
        # 2x speedup (base 1000 ns -> new 500 ns)
        fast = biw.summarize_ab([1000.0, 1020.0, 980.0], [500.0, 510.0, 490.0],
                                regression_threshold_pct=5.0)
        self.assertAlmostEqual(fast["base"]["median_us"], 1.0)
        self.assertAlmostEqual(fast["new"]["median_us"], 0.5)
        self.assertAlmostEqual(fast["speedup"], 2.0)
        self.assertAlmostEqual(fast["paired_speedup_median"], 2.0)
        self.assertAlmostEqual(fast["delta_pct"], -50.0)
        self.assertFalse(fast["regression"])

        # 8% slower -> regression flagged at 5% threshold, not at 10%
        slow = biw.summarize_ab([1000.0, 1000.0, 1000.0], [1080.0, 1070.0, 1090.0],
                                regression_threshold_pct=5.0)
        self.assertTrue(slow["regression"])
        self.assertAlmostEqual(slow["delta_pct"], 8.0)
        self.assertAlmostEqual(slow["new"]["min_us"], 1.07)
        self.assertAlmostEqual(slow["new"]["max_us"], 1.09)

        slow_ok = biw.summarize_ab([1000.0, 1000.0, 1000.0], [1080.0, 1070.0, 1090.0],
                                   regression_threshold_pct=10.0)
        self.assertFalse(slow_ok["regression"])

    def test_parse_bench_grad_timed_and_prep(self):
        timed_stdout = (
            "some Stan print output\n"
            + json.dumps({
                "protocol": "stanli-gradient-v3",
                "warmup_iterations": 100,
                "warmup_elapsed_ns": 50_000_000,
                "points": [{
                    "point": 0,
                    "finite": True,
                    "iterations": 200,
                    "elapsed_ns": 100_000,
                    "batch": 10,
                    "values": [-4.0, 0.1, 0.2, 0.3],
                }],
            })
            + "\n"
        )
        ns, n_params = biw.parse_bench_grad_timed(timed_stdout)
        self.assertAlmostEqual(ns, 500.0)
        self.assertEqual(n_params, 3)

        prep = biw.parse_bench_grad_prep("0.001250000 10 11370496 0.000019500\n")
        self.assertAlmostEqual(prep["prep_s"], 0.00125)
        self.assertEqual(prep["n_params"], 10)
        self.assertEqual(prep["rss_bytes"], 11370496)
        self.assertAlmostEqual(prep["first_grad_s"], 1.95e-5)

    def test_parse_bench_wasm_output_json_and_legacy(self):
        json_out = json.dumps({
            "protocol": "stanli-wasm-bench-v1",
            "rows": [{
                "model": "es",
                "params": 10,
                "ns_per_grad": 1350.5,
                "iters": 1000,
                "prep_s": 0.045,
                "first_grad_s": 0.0002,
            }],
            "geomean_ns": 1350.5,
        })
        parsed = biw.parse_bench_wasm_output(json_out)
        self.assertAlmostEqual(parsed["ns_per_grad"], 1350.5)
        self.assertEqual(parsed["n_params"], 10)
        self.assertAlmostEqual(parsed["prep_s"], 0.045)
        self.assertAlmostEqual(parsed["first_grad_s"], 0.0002)

        legacy = (
            "model           params   ns/gradient\n"
            "es                  10          1400\n"
            "geomean                         1400\n"
        )
        parsed_legacy = biw.parse_bench_wasm_output(legacy)
        self.assertAlmostEqual(parsed_legacy["ns_per_grad"], 1400.0)
        self.assertEqual(parsed_legacy["n_params"], 10)
        self.assertIsNone(parsed_legacy["prep_s"])

    def test_measure_and_compare_wasm_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d1 = root / "base"
            d2 = root / "new"
            d1.mkdir()
            d2.mkdir()
            wasm1 = b"A" * 4096 + bytes(range(256)) * 8
            js1 = b"console.log('stanli');\n" * 50
            # Make wasm2 significantly larger with incompressible bytes
            wasm2 = wasm1 + bytes((i * 73 + 19) % 256 for i in range(2048))
            js2 = js1

            (d1 / "stanli.wasm").write_bytes(wasm1)
            (d1 / "stanli.js").write_bytes(js1)
            (d2 / "stanli.wasm").write_bytes(wasm2)
            (d2 / "stanli.js").write_bytes(js2)

            s1 = biw.measure_wasm_sizes(d1)
            self.assertEqual(s1["wasm_bytes"], len(wasm1))
            self.assertEqual(s1["wasm_gzip_bytes"], len(gzip.compress(wasm1, compresslevel=9)))
            self.assertEqual(s1["js_bytes"], len(js1))

            s2 = biw.measure_wasm_sizes(d2)
            comp = biw.compare_wasm_sizes(s1, s2, size_threshold_pct=5.0)
            self.assertGreater(comp["wasm_bytes"]["delta_bytes"], 0)
            self.assertGreater(comp["wasm_gzip_bytes"]["delta_pct"], 5.0)
            self.assertTrue(comp["regression"])

    def test_markdown_tsv_and_regression_reporting_abba(self):
        report = {
            "protocol": "stanli-interp-wasm-bench-v1",
            "mode": "abba",
            "metadata": {
                "rounds": 3,
                "warmup_ms": 100,
                "measure_ms": 100,
                "regression_threshold_pct": 5.0,
                "wasm_size_threshold_pct": 5.0,
                "base_native": "/tmp/base",
                "new_native": "/tmp/new",
                "base_wasm": "/tmp/wbase",
                "new_wasm": "/tmp/wnew",
            },
            "wasm_sizes": {
                "wasm_bytes": {"base": 1000, "new": 1020, "delta_bytes": 20, "delta_pct": 2.0},
                "wasm_gzip_bytes": {"base": 500, "new": 550, "delta_bytes": 50, "delta_pct": 10.0},
                "js_bytes": {"base": 200, "new": 200, "delta_bytes": 0, "delta_pct": 0.0},
                "js_gzip_bytes": {"base": 100, "new": 100, "delta_bytes": 0, "delta_pct": 0.0},
                "regression": True,
            },
            "models": [
                {
                    "tier": "tiny",
                    "model": "eight_schools-eight_schools_noncentered",
                    "params": 10,
                    "native_interp": biw.summarize_ab(
                        [500.0, 510.0, 490.0], [250.0, 255.0, 245.0], 5.0),
                    "wasm": biw.summarize_ab(
                        [1000.0, 1000.0, 1000.0], [1120.0, 1100.0, 1110.0], 5.0),
                }
            ],
        }
        report["regressions"] = biw.evaluate_regressions(report, 5.0, 5.0)
        self.assertEqual(len(report["regressions"]), 2)
        self.assertTrue(any("WASM" in r for r in report["regressions"]))
        self.assertTrue(any("stanli.wasm gzip size" in r for r in report["regressions"]))

        md = biw.format_ab_markdown(report)
        self.assertIn("2.000x", md)
        self.assertIn("REGRESSION", md)
        self.assertIn("## WASM Binary Size Delta", md)

        tsv = biw.format_tsv(report)
        lines = tsv.strip().splitlines()
        self.assertEqual(len(lines), 3)  # header + native_interp + wasm
        self.assertIn("native_interp", lines[1])
        self.assertIn("wasm", lines[2])

    def test_end_to_end_mocked_wasm_and_native_fail_on_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Minimal fake posteriordb layout
            pdb = root / "pdb" / "posterior_database"
            (pdb / "posteriors").mkdir(parents=True)
            (pdb / "models" / "stan").mkdir(parents=True)
            (pdb / "data" / "data").mkdir(parents=True)
            (pdb / "models" / "stan" / "eight_schools_noncentered.stan").write_text("model {}")
            (pdb / "data" / "data" / "eight_schools.json").write_text("{}")

            compiler = root / "stanli-compile"
            compiler.write_text("#!/bin/sh\n")
            base_w = root / "wbase"
            new_w = root / "wnew"
            base_w.mkdir()
            new_w.mkdir()
            for d in (base_w, new_w):
                (d / "stanli.wasm").write_bytes(b"WASM" * 256)
                (d / "stanli.js").write_bytes(b"JS" * 128)

            json_out = root / "out.json"
            tsv_out = root / "out.tsv"

            def fake_materialize(case, comp, work_dir, timeout):
                mir = work_dir / f"{case.model_name}.mir"
                dat = work_dir / f"{case.data_name}.json"
                mir.write_text("STANLI5:fake")
                dat.write_text("{}")
                return mir, dat

            def fake_wasm_timed(node_bin, wasm_dir, mir, data, measure_ms, timeout):
                ns = 1000.0 if Path(wasm_dir) == base_w.resolve() else 1200.0
                return {"ns_per_grad": ns, "n_params": 10, "prep_s": 0.01, "first_grad_s": 0.001}

            buf = io.StringIO()
            with mock.patch.object(biw, "materialize_case", side_effect=fake_materialize), \
                 mock.patch.object(biw, "_run_wasm_timed", side_effect=fake_wasm_timed), \
                 contextlib.redirect_stdout(buf):
                rc = biw.main([
                    "--base-wasm", str(base_w),
                    "--new-wasm", str(new_w),
                    "--pdb", str(root / "pdb"),
                    "--compiler", str(compiler),
                    "--models", "eight_schools_noncentered",
                    "--rounds", "3",
                    "--regression-threshold", "5.0",
                    "--fail-on-regression",
                    "--json-out", str(json_out),
                    "--tsv-out", str(tsv_out),
                    "--quiet",
                ])
            self.assertEqual(rc, 1)
            self.assertIn("REGRESSION", buf.getvalue())
            saved = json.loads(json_out.read_text())
            self.assertEqual(saved["mode"], "abba")
            self.assertEqual(len(saved["regressions"]), 1)
            self.assertTrue(tsv_out.is_file())


if __name__ == "__main__":
    unittest.main()
