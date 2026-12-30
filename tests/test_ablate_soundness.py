#!/usr/bin/env python3
"""Deterministic unit tests for harnesses/ablate_soundness.py."""
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "harnesses"))

import ablate_soundness as ab


class TestAblateSoundness(unittest.TestCase):
    def test_clean_subprocess_env_scrubs_ambient_overrides(self):
        env = ab.clean_subprocess_env(
            {"STANLI_DISABLE_JIT": "1", "STANLI_ABLATE_PASS": "jit", "KEEP": "yes"}
        )
        self.assertNotIn("STANLI_DISABLE_JIT", env)
        self.assertNotIn("STANLI_ABLATE_PASS", env)
        self.assertEqual(env["KEEP"], "yes")
        self.assertEqual(env["STANLI_VERIFY_IR"], "1")
        self.assertEqual(env["STANLI_POISON_SCRATCH"], "1")

    def test_discover_ablate_passes_fails_loudly_instead_of_fallback(self):
        with mock.patch.object(
            ab.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="bad flag"),
        ):
            with self.assertRaises(RuntimeError):
                ab.discover_ablate_passes(Path("stanli_check"))

    def test_discover_models_uses_unique_relative_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("a", "b"):
                d = root / sub
                d.mkdir()
                (d / "same.stan").write_text("model {}", encoding="utf-8")
                (d / "same.json").write_text("{}", encoding="utf-8")
            found = ab.discover_models(models_dir=str(root))
            keys = [k for k, _, _ in found]
            self.assertEqual(keys, ["a/same.stan", "b/same.stan"])

    def test_parse_stanli_check_output_multi_point_ok(self):
        out = (
            "POINT 0\n"
            "write_array: 4 columns, 5 values, 0 nonfinite\n"
            "OK -10.75 6.9 -7.5 0.4\n"
            "POINT 1\n"
            "OK -11.5 7.25 -7.8 0.0\n"
        )
        res = ab.parse_stanli_check_output(out, "", 0)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.points[0], (-10.75, [6.9, -7.5, 0.4]))
        self.assertEqual(res.points[1], (-11.5, [7.25, -7.8, 0.0]))

    def test_parse_stanli_check_output_compile_fail_and_crash(self):
        cf = ab.parse_stanli_check_output("", "COMPILE_FAIL bad model\n", 1)
        self.assertEqual(cf.status, "compile_fail")
        self.assertIn("COMPILE_FAIL", cf.detail)

        cr = ab.parse_stanli_check_output("", "segfault", -signal.SIGSEGV)
        self.assertEqual(cr.status, "crash")
        self.assertIn("signal", cr.detail)

        dup = ab.parse_stanli_check_output(
            "POINT 0\nOK -1.0 0.5\nPOINT 0\nOK -2.0 0.5\n", "", 0
        )
        self.assertEqual(dup.status, "eval_error")
        self.assertIn("duplicate POINT 0", dup.detail)

    def test_cli_rejects_empty_passes_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_check = root / "stanli_check"
            fake_check.write_text("", encoding="utf-8")
            (root / "m1.stan").write_text("model {}", encoding="utf-8")
            (root / "m1.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                ab.main([
                    "--stanli-check", str(fake_check),
                    "--models-dir", str(root),
                    "--passes", ",",
                ])
            self.assertIn("empty --passes", str(ctx.exception))

    def test_compare_results_strict_on_equal_eval_error_and_nonfinite_kinds(self):
        base = ab.ModelResult("ok", {0: (-2.5, [1.0, -0.5])})
        good = ab.ModelResult("ok", {0: (-2.5 + 1e-11, [1.0, -0.5 + 1e-11])})
        self.assertEqual(ab.compare_results("m", "sroa", base, good, expected_points=[0]), [])

        # Missing requested point must fail.
        miss = ab.compare_results("m", "sroa", base, good, expected_points=[0, 1])
        self.assertTrue(any(f.kind == "missing_point" and f.point == 1 for f in miss))

        # Unexpected equal eval_error must fail unless allow_fail=True.
        err = ab.ModelResult("eval_error", {}, detail="boom", returncode=2)
        self.assertEqual(
            ab.compare_results("m", "jit", err, err, allow_fail=False)[0].kind,
            "unexpected_eval_error",
        )
        self.assertEqual(ab.compare_results("m", "jit", err, err, allow_fail=True), [])

        # Distinguish NaN vs +inf vs -inf.
        b_inf = ab.ModelResult("ok", {0: (float("inf"), [0.0])})
        a_ninf = ab.ModelResult("ok", {0: (float("-inf"), [0.0])})
        self.assertEqual(ab.compare_results("m", "jit", b_inf, a_ninf)[0].kind, "lp_mismatch")

    def test_cli_negative_self_test_catches_simulated_miscompile_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_check = root / "stanli_check"
            fake_check.write_text("", encoding="utf-8")
            m_stan = root / "m1.stan"
            m_json = root / "m1.json"
            m_stan.write_text("model {}", encoding="utf-8")
            m_json.write_text("{}", encoding="utf-8")
            json_out = root / "report.json"
            repro_dir = root / "repros"

            def fake_run(check, sp, jp, pts, ablate_pass, timeout_s, env=None):
                if ablate_pass == "bad_pass":
                    return ab.ModelResult(
                        "ok", {0: (-1.0, [0.5, -0.25]), 1: (-2.0, [0.1, 0.2])}
                    )
                return ab.ModelResult(
                    "ok", {0: (-1.0, [0.5, -0.25]), 1: (-1.5, [0.1, 0.2])}
                )

            with mock.patch.object(ab, "run_stanli_check", side_effect=fake_run):
                rc = ab.main([
                    "--stanli-check", str(fake_check),
                    "--models-dir", str(root),
                    "--passes", "good_pass,bad_pass",
                    "--json-out", str(json_out),
                    "--repro-dir", str(repro_dir),
                    "--jobs", "2",
                ])
            self.assertEqual(rc, 1)
            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(report["checks_run"], 2)
            self.assertEqual(len(report["failures"]), 1)
            self.assertEqual(report["failures"][0]["ablate_pass"], "bad_pass")
            self.assertEqual(report["failures"][0]["kind"], "lp_mismatch")
            self.assertEqual(report["failures"][0]["point"], 1)
            self.assertTrue((repro_dir / "m1.stan__bad_pass" / "repro.json").is_file())


if __name__ == "__main__":
    unittest.main()
