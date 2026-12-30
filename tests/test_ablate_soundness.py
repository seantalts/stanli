#!/usr/bin/env python3
"""Deterministic unit tests for harnesses/ablate_soundness.py."""
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "harnesses"))

import ablate_soundness as ab


class TestAblateSoundness(unittest.TestCase):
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

    def test_compare_results_passes_within_tol_and_catches_miscompile(self):
        base = ab.ModelResult("ok", {0: (-2.5, [1.0, -0.5])})
        good = ab.ModelResult("ok", {0: (-2.5 + 1e-11, [1.0, -0.5 + 1e-11])})
        self.assertEqual(ab.compare_results("m", "sroa", base, good), [])

        bad_lp = ab.ModelResult("ok", {0: (-2.4, [1.0, -0.5])})
        fails_lp = ab.compare_results("m", "sroa", base, bad_lp)
        self.assertEqual(len(fails_lp), 1)
        self.assertEqual(fails_lp[0].kind, "lp_mismatch")

        bad_g = ab.ModelResult("ok", {0: (-2.5, [1.0, -0.49])})
        fails_g = ab.compare_results("m", "vectorize_loops", base, bad_g)
        self.assertEqual(len(fails_g), 1)
        self.assertEqual(fails_g[0].kind, "grad_mismatch")

        bad_st = ab.ModelResult("eval_error", {}, detail="size mismatch", returncode=2)
        fails_st = ab.compare_results("m", "jit", base, bad_st)
        self.assertEqual(len(fails_st), 1)
        self.assertEqual(fails_st[0].kind, "status_mismatch")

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
            self.assertTrue((repro_dir / "m1__bad_pass" / "repro.json").is_file())


if __name__ == "__main__":
    unittest.main()
