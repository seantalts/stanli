#!/usr/bin/env python3
"""Regression tests for tests/lit/run.py --status-json handling."""
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as lit_run  # noqa: E402


class TestLitRunStatusJson(unittest.TestCase):
    def test_missing_or_truncated_status_fails_expect_ok(self):
        done = subprocess.CompletedProcess([], 0, stdout="OK nan nan\n", stderr="")
        res_missing = lit_run.result_from_status(None, [], done, allow_nonfinite=False)
        self.assertEqual(res_missing, "MISSING_STATUS")
        self.assertFalse(lit_run.matches("OK", res_missing, 0))

        res_no_pts = lit_run.result_from_status(
            {"ok": True}, [], done, allow_nonfinite=False
        )
        self.assertEqual(res_no_pts, "MISSING_STATUS")
        self.assertFalse(lit_run.matches("OK", res_no_pts, 0))

        res_bad_compile = lit_run.result_from_status(
            {"ok": None}, [{"ok": True, "lp_grad": [1.0, 2.0]}], done, allow_nonfinite=False
        )
        self.assertTrue(res_bad_compile.startswith("MISSING_STATUS"))
        self.assertFalse(lit_run.matches("OK", res_bad_compile, 0))

        res_false_compile = lit_run.result_from_status(
            {"ok": False, "message": "failed"}, [], done, allow_nonfinite=False
        )
        self.assertEqual(res_false_compile, "MISSING_STATUS compile_ok=False")
        self.assertFalse(lit_run.matches("OK", res_false_compile, 0))

    def test_complete_finite_status_passes_expect_ok(self):
        done = subprocess.CompletedProcess([], 0, stdout="OK -1.5 0.5\n", stderr="")
        res = lit_run.result_from_status(
            {"ok": True},
            [{"ok": True, "lp_grad": [-1.5, 0.5], "write_array": {"ok": True}}],
            done,
            allow_nonfinite=False,
        )
        self.assertEqual(res, "OK -1.5 0.5")
        self.assertTrue(lit_run.matches("OK", res, 0))

    def test_complete_status_rejects_nonfinite_and_wa_fail(self):
        done = subprocess.CompletedProcess([], 0, stdout="OK nan 0.5\n", stderr="")
        res_nf = lit_run.result_from_status(
            {"ok": True},
            [{"ok": True, "lp_grad": ["nan", 0.5], "write_array": {"ok": True}}],
            done,
            allow_nonfinite=False,
        )
        self.assertTrue(res_nf.startswith("NONFINITE_LP"))
        self.assertFalse(lit_run.matches("OK", res_nf, 0))

        res_wa = lit_run.result_from_status(
            {"ok": True},
            [{"ok": True, "lp_grad": [-1.5, 0.5], "write_array": {"ok": False, "message": "boom"}}],
            done,
            allow_nonfinite=False,
        )
        self.assertEqual(res_wa, "WA_FAIL boom")
        self.assertFalse(lit_run.matches("OK", res_wa, 0))


if __name__ == "__main__":
    unittest.main()
