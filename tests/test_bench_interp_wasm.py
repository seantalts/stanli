#!/usr/bin/env python3
"""Unit tests for tools/bench_interp_wasm.py."""
from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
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

        # Non-proportional samples: arm medians are both 200, but 2 of 3 paired
        # rounds are 10% slower -> paired median ratio is 10/11 (0.909x), +10%.
        nonprop = biw.summarize_ab([100.0, 200.0, 300.0], [110.0, 200.0, 330.0],
                                   regression_threshold_pct=5.0)
        self.assertAlmostEqual(nonprop["median_ratio"], 1.0)
        self.assertAlmostEqual(nonprop["speedup"], 10.0 / 11.0)
        self.assertAlmostEqual(nonprop["paired_speedup_median"], 10.0 / 11.0)
        self.assertAlmostEqual(nonprop["delta_pct"], 10.0)
        self.assertTrue(nonprop["regression"])

        with self.assertRaises(ValueError):
            biw.summarize_ab([100.0, 200.0], [100.0])

    def test_parse_jit_stats_ran(self):
        self.assertTrue(biw.parse_jit_stats_ran(
            "stanli_jit summary: compiled=1 fallback=0 jit_runs=100 interp_runs=0\n"
        ))
        self.assertFalse(biw.parse_jit_stats_ran(
            "stanli_jit summary: compiled=0 fallback=1 jit_runs=0 interp_runs=5\n"
        ))
        self.assertFalse(biw.parse_jit_stats_ran(""))

    def test_explicit_compiler_does_not_fallback_and_stderr_is_surfaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "does-not-exist"
            with self.assertRaises(FileNotFoundError):
                biw.find_compiler(missing, [])

            nonexec = root / "stanli-compile"
            nonexec.write_text("#!/bin/sh\n")
            if os.name != "nt":
                nonexec.chmod(0o644)
                with self.assertRaises(PermissionError):
                    biw.find_compiler(nonexec, [])
            else:
                with mock.patch("os.access", return_value=False):
                    with self.assertRaises(PermissionError):
                        biw.find_compiler(nonexec, [])

            with self.assertRaises(RuntimeError) as ctx:
                biw._run_subprocess(
                    [sys.executable, "-c",
                     "import sys; sys.stderr.write('boom details\\n'); sys.exit(7)"],
                    context="my_model [new native interp round 2]",
                )
            msg = str(ctx.exception)
            self.assertIn("my_model [new native interp round 2]", msg)
            self.assertIn("exit 7", msg)
            self.assertIn("boom details", msg)

            with self.assertRaises(RuntimeError) as ctx2:
                biw._run_subprocess(
                    [str(missing)],
                    context="my_model [compile]",
                )
            self.assertIn("my_model [compile]", str(ctx2.exception))

            with self.assertRaises(RuntimeError) as ctx3:
                biw._run_subprocess(
                    [sys.executable, "-c",
                     "import sys, time; sys.stderr.write('partial stderr\\n'); "
                     "sys.stderr.flush(); time.sleep(5)"],
                    context="my_model [timeout test]",
                    timeout=0.5,
                )
            msg3 = str(ctx3.exception)
            self.assertIn("my_model [timeout test]", msg3)
            self.assertIn("timed out", msg3)
            self.assertIn("partial stderr", msg3)

    def test_materialize_case_hashes_source_and_compiler_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stan = root / "m.stan"
            data = root / "d.json"
            work = root / "work"
            if os.name == "nt":
                comp1 = root / "comp1.cmd"
                comp2 = root / "comp2.cmd"
                comp1.write_text("@echo off\r\necho STANLI6:v1:%1\r\n")
                comp2.write_text("@echo off\r\necho STANLI6:v2:%1\r\n")
            else:
                comp1 = root / "comp1"
                comp2 = root / "comp2"
                comp1.write_text("#!/bin/sh\necho \"STANLI6:v1:$1\"\n")
                comp2.write_text("#!/bin/sh\necho \"STANLI6:v2:$1\"\n")
                comp1.chmod(0o755)
                comp2.chmod(0o755)
            stan.write_text("model { }")
            data.write_text('{"x": 1}')
            case = biw.ResolvedCase("m-m", "tiny", "m", "d", stan, data)

            mir1, dat1 = biw.materialize_case(case, comp1, work, timeout=10.0)
            self.assertEqual(mir1.read_text().strip(), "STANLI6:v1:--model-only")
            self.assertEqual(dat1.read_text(), '{"x": 1}')

            # Different compiler produces a distinct hashed MIR file (no stale reuse).
            mir2, dat2 = biw.materialize_case(case, comp2, work, timeout=10.0)
            self.assertNotEqual(mir1, mir2)
            self.assertEqual(dat1, dat2)
            self.assertEqual(mir2.read_text().strip(), "STANLI6:v2:--model-only")

            # Same-path replacement of Stan source invalidates cache without clearing globals.
            stan.write_text("parameters { real x; } model { x ~ std_normal(); }")
            mir3, _ = biw.materialize_case(case, comp2, work, timeout=10.0)
            self.assertNotEqual(mir2, mir3)

    def test_bench_wasm_cjs_legacy_json_and_error_checks(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mir = root / "example.mir"
            dat = root / "example.json"
            mir.write_text("STANLI6:stub")
            dat.write_text("{}")

            def write_stub(name: str, grad_body: str) -> Path:
                p = root / name
                p.write_text(
                    "module.exports = async function() {\n"
                    "  const buf = new ArrayBuffer(65536);\n"
                    "  const f64 = new Float64Array(buf);\n"
                    "  let ptr = 64;\n"
                    "  return {\n"
                    "    HEAPF64: f64,\n"
                    "    stringToNewUTF8: () => 8,\n"
                    "    UTF8ToString: () => 'err',\n"
                    "    _malloc: (n) => { const p = ptr; ptr += ((n + 7) & ~7); return p; },\n"
                    "    _free: () => {},\n"
                    "    _stanli_model_new_with_opts: () => 1,\n"
                    "    _stanli_model_free: () => {},\n"
                    "    _stanli_n_unconstrained: () => 2,\n"
                    f"    _stanli_grad: (m, q, lp, g) => {{ {grad_body} }},\n"
                    "  };\n"
                    "};\n"
                )
                return p

            ok_mod = write_stub(
                "ok.js",
                "f64[lp/8] = -1.5; f64[g/8] = 0.25; f64[g/8 + 1] = -0.5; return 0;"
            )
            # Legacy CLI: example.mir stays example.mir for --filter matching
            legacy = subprocess.run(
                [node, str(biw.BENCH_WASM_CJS), "--module", str(ok_mod),
                 "--mir", str(mir), "--data", str(dat),
                 "--filter", "example.mir", "--iters", "5"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("example.mir", legacy.stdout)
            self.assertIn("geomean", legacy.stdout)

            # --json mode with --target-ms
            js_proc = subprocess.run(
                [node, str(biw.BENCH_WASM_CJS), "--module", str(ok_mod),
                 "--mir", str(mir), "--data", str(dat),
                 "--target-ms", "20", "--json"],
                capture_output=True, text=True, check=True,
            )
            parsed = biw.parse_bench_wasm_output(js_proc.stdout)
            self.assertEqual(parsed["n_params"], 2)
            self.assertGreater(parsed["ns_per_grad"], 0.0)
            self.assertIsNotNone(parsed["prep_s"])

            # Non-zero status fails cleanly with model name
            err_mod = write_stub("err.js", "return 2;")
            err_proc = subprocess.run(
                [node, str(biw.BENCH_WASM_CJS), "--module", str(err_mod),
                 "--mir", str(mir), "--data", str(dat), "--iters", "5", "--json"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(err_proc.returncode, 0)
            self.assertIn("example", err_proc.stderr)

            # Non-finite gradient fails cleanly with model name
            nan_mod = write_stub(
                "nan.js",
                "f64[lp/8] = -1.0; f64[g/8] = NaN; f64[g/8 + 1] = 0.0; return 0;"
            )
            nan_proc = subprocess.run(
                [node, str(biw.BENCH_WASM_CJS), "--module", str(nan_mod),
                 "--mir", str(mir), "--data", str(dat), "--iters", "5", "--json"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(nan_proc.returncode, 0)
            self.assertIn("non-finite gradient", nan_proc.stderr)

            # Non-finite gradient on a single mid-batch timed call (not the last call)
            mid_nan_mod = root / "mid_nan.js"
            mid_nan_mod.write_text(
                "module.exports = async function() {\n"
                "  const buf = new ArrayBuffer(65536);\n"
                "  const f64 = new Float64Array(buf);\n"
                "  let ptr = 64, calls = 0;\n"
                "  return {\n"
                "    HEAPF64: f64,\n"
                "    stringToNewUTF8: () => 8,\n"
                "    UTF8ToString: () => 'err',\n"
                "    _malloc: (n) => { const p = ptr; ptr += ((n + 7) & ~7); return p; },\n"
                "    _free: () => {},\n"
                "    _stanli_model_new_with_opts: () => 1,\n"
                "    _stanli_model_free: () => {},\n"
                "    _stanli_n_unconstrained: () => 2,\n"
                "    _stanli_grad: (m, q, lp, g) => {\n"
                "      ++calls;\n"
                "      f64[lp/8] = -1.0;\n"
                "      // 200 warmup calls (1 + 199), then fail on timed call #2 of 5\n"
                "      f64[g/8] = (calls === 202) ? NaN : 0.25;\n"
                "      f64[g/8 + 1] = 0.5;\n"
                "      return 0;\n"
                "    },\n"
                "  };\n"
                "};\n"
            )
            mid_proc = subprocess.run(
                [node, str(biw.BENCH_WASM_CJS), "--module", str(mid_nan_mod),
                 "--mir", str(mir), "--data", str(dat), "--iters", "5", "--json"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(mid_proc.returncode, 0)
            self.assertIn("non-finite gradient", mid_proc.stderr)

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
            compiler.chmod(0o755)
            base_n = root / "bench_base"
            new_n = root / "bench_new"
            base_n.write_text("#!/bin/sh\n")
            new_n.write_text("#!/bin/sh\n")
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
                mir.write_text("STANLI6:fake")
                dat.write_text("{}")
                return mir, dat

            def fake_probe_jit(bench_bin, mir, data, timeout, *, context=""):
                # Simulate STANLI_ENABLE_JIT=OFF on new_n
                return Path(bench_bin) == base_n.resolve()

            def fake_native_timed(bench_bin, mir, data, disable_jit, warmup_ms,
                                  measure_ms, timeout, *, context=""):
                ns = 500.0 if Path(bench_bin) == base_n.resolve() else 450.0
                return ns, 10

            def fake_wasm_timed(node_bin, wasm_dir, mir, data, measure_ms,
                                timeout, *, context=""):
                ns = 1000.0 if Path(wasm_dir) == base_w.resolve() else 1200.0
                return {"ns_per_grad": ns, "n_params": 10, "prep_s": 0.01, "first_grad_s": 0.001}

            buf = io.StringIO()
            with mock.patch.object(biw, "materialize_case", side_effect=fake_materialize), \
                 mock.patch.object(biw, "_probe_native_jit_available", side_effect=fake_probe_jit), \
                 mock.patch.object(biw, "_run_native_timed", side_effect=fake_native_timed), \
                 mock.patch.object(biw, "_run_wasm_timed", side_effect=fake_wasm_timed), \
                 contextlib.redirect_stdout(buf):
                rc = biw.main([
                    "--base-native", str(base_n),
                    "--new-native", str(new_n),
                    "--base-wasm", str(base_w),
                    "--new-wasm", str(new_w),
                    "--include-jit",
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
            md_out = buf.getvalue()
            self.assertIn("REGRESSION", md_out)
            self.assertIn("## Native JIT", md_out)
            self.assertIn("Unavailable", md_out)
            saved = json.loads(json_out.read_text())
            self.assertEqual(saved["mode"], "abba")
            self.assertFalse(saved["models"][0]["native_jit_available"])
            self.assertIsNone(saved["models"][0]["native_jit"])
            self.assertEqual(len(saved["regressions"]), 1)
            self.assertTrue(tsv_out.is_file())


if __name__ == "__main__":
    unittest.main()
