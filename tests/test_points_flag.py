#!/usr/bin/env python3
"""stanli_check --points: one compile, same JSONL records as separate --point runs.

Also verifies that a Stan model printing protocol-like lines (POINT 0, OK 1.0,
WANAMES x) and U+2028 on stdout never interferes with the unified JSONL stream.

Usage: tests/test_points_flag.py [STANLI_CHECK]. Without the argument the
test runs build-rel/stanli_check or build/stanli_check (or $STANLI_CHECK),
and skips when none is built.
"""
import base64
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_status  # noqa: E402
from check_status import eval_point  # noqa: E402

FIX = ROOT / "tests" / "fixtures"


def find_check():
    if os.environ.get("STANLI_CHECK"):
        return pathlib.Path(os.environ["STANLI_CHECK"]).resolve()
    for build in ("build-rel", "build"):
        path = ROOT / build / "stanli_check"
        if path.exists():
            return path
    return None


# ctest passes the binary; `python3 -m unittest` passes test files instead.
if __name__ == "__main__" and len(sys.argv) > 1 \
        and not sys.argv[1].startswith("-"):
    CHECK = pathlib.Path(sys.argv.pop(1)).resolve()
else:
    CHECK = find_check()


@unittest.skipIf(CHECK is None, "no stanli_check built")
class PointsFlag(unittest.TestCase):
    def run_full(self, model, *flags, returncode=0, mir=None, stan=None,
                 data=None):
        """(stdout, CheckStatus) of one run with --status-json."""
        stan_path = pathlib.Path(stan) if stan else FIX / (model + ".stan")
        data_path = pathlib.Path(data) if data else FIX / (model + ".json")
        cmd = [str(CHECK), str(stan_path), str(data_path)]
        if mir is not None:
            cmd += ["--mir", str(mir)]
        elif stan is None:
            cmd += ["--mir", str(FIX / (model + ".mir"))]
        cmd += list(flags)
        proc, read = check_status.run_check(cmd, timeout=120)
        self.assertEqual(proc.returncode, returncode,
                         (model, flags, proc.stdout, proc.stderr))
        self.assertFalse(read.torn, (model, flags, proc.stderr))
        self.assertTrue(read.compile and read.compile["ok"], (model, flags))
        return proc.stdout, read

    def assert_same_as_alone(self, model, points, *flags, mir=None):
        """Every point of one --points run records exactly what a separate
        --point run records, including error class, message, lp_grad and wa."""
        out, status = self.run_full(
            model, "--points", ",".join(map(str, points)), *flags, mir=mir)
        self.assertEqual(sorted(status.points), sorted(points), model)
        for k, rec in status.points.items():
            alone_out, alone_status = self.run_full(
                model, "--point", str(k), *flags, mir=mir,
                returncode=0 if rec["ok"] else 1)
            self.assertEqual(rec, alone_status.points[k], (model, k, flags))
            self.assertEqual(status.compile, alone_status.compile,
                             (model, k, flags))
            if not out:
                self.assertEqual(alone_out, "")
        return out, status

    def test_points_record_what_each_point_records_alone(self):
        # gq_scalar_rng_complete draws RNG columns, alg_noparam has no
        # parameters at all, ar1 has 24 of them.
        for model in ("gq_scalar_rng_complete", "alg_noparam", "ar1"):
            out, status = self.run_full(model, "--wa-values",
                                        "--points", "0,3,1")
            self.assertEqual(out, "", model)
            self.assertEqual(sorted(status.points), [0, 1, 3], model)
            self.assert_same_as_alone(model, [0, 1, 2], "--wa-values")
            self.assert_same_as_alone(model, [4, 0])

    def test_mixed_outcomes_match_separate_runs(self):
        # Points 0, 3 and 4 throw, point 1 is lp = -inf with an infinite
        # gradient, point 2 is finite. A throw must not leave state behind
        # for the next point, in any order, with or without --wa-values.
        model = "points_mixed_outcomes"
        for points in ([0, 1, 2], [0, 1, 2, 3, 4], [2, 0, 1], [3, 2, 4, 1]):
            for flags in ((), ("--wa-values",)):
                self.assert_same_as_alone(model, points, *flags)
        out, status = self.run_full(model, "--points", "0,1,2", "--wa-values")
        self.assertEqual(out, "transformed data runs once\n")
        self.assertFalse(status.points[0]["ok"])
        self.assertEqual(status.points[0]["error"], "domain_error")
        self.assertTrue(status.points[1]["ok"] and status.points[2]["ok"])
        self.assertEqual(status.points[1]["lp_grad"][0], "-inf")

    def patched_mir(self, tmp, new):
        """points_mixed_outcomes' MIR with its rejection message replaced
        by `new`, of the same length. No Stan string literal can hold a
        newline, so the message is patched into the MIR."""
        wire = (FIX / "points_mixed_outcomes.mir").read_text().strip()
        magic, _, payload = wire.partition(":")
        old = b"x is above 0.05; found x = "
        self.assertEqual(len(old), len(new))
        raw = base64.b64decode(payload)
        self.assertEqual(raw.count(old), 1)
        mir = pathlib.Path(tmp) / "patched.mir"
        mir.write_text(magic + ":" + base64.b64encode(
            raw.replace(old, new)).decode())
        return mir

    def test_a_multiline_error_stays_intact_in_jsonl(self):
        model = "points_mixed_outcomes"
        with tempfile.TemporaryDirectory() as tmp:
            mir = self.patched_mir(tmp, b"x is above\nOK 7 8\nfound x= ")
            alone, status = self.run_full(model, "--point", "0", mir=mir,
                                          returncode=1)
            self.assertEqual(alone, "transformed data runs once\n")
            self.assertEqual(status.points[0]["message"],
                             "x is above\nOK 7 8\nfound x= 0.1")
            for flags in ((), ("--wa-values",)):
                self.assert_same_as_alone(model, [0, 2, 3], *flags, mir=mir)

    def test_a_line_separator_in_an_error_stays_intact_in_jsonl(self):
        model = "points_mixed_outcomes"
        with tempfile.TemporaryDirectory() as tmp:
            mir = self.patched_mir(
                tmp, "x is\u2028COMPILE_FAIL y; x = ".encode())
            alone, status = self.run_full(model, "--point", "0", mir=mir,
                                          returncode=1)
            self.assertEqual(alone, "transformed data runs once\n")
            self.assertEqual(status.points[0]["message"],
                             "x is\u2028COMPILE_FAIL y; x = 0.1")
            self.assert_same_as_alone(model, [0, 2, 3], mir=mir)

    def test_printed_protocol_lines_and_u2028_do_not_interfere(self):
        # Model prints spoofed POINT / OK / WANAMES lines and U+2028 in both
        # transformed data and model blocks. Under --status-json, stdout keeps
        # strictly the model prints and JSONL keeps clean structured records.
        with tempfile.TemporaryDirectory() as tmp:
            stan = pathlib.Path(tmp) / "spoof.stan"
            data = pathlib.Path(tmp) / "spoof.json"
            stan.write_text(
                "transformed data {\n"
                '  print("POINT 0");\n'
                '  print("OK 1.0");\n'
                '  print("WANAMES x");\n'
                '  print("sep\u2028OK 99.0");\n'
                "}\n"
                "parameters { real x; }\n"
                "model {\n"
                '  print("POINT 1");\n'
                '  print("OK 1.0");\n'
                '  print("WANAMES x");\n'
                '  print("model\u2028EVAL_FAIL fake");\n'
                "  x ~ std_normal();\n"
                "}\n",
                encoding="utf-8",
            )
            data.write_text("{}", encoding="utf-8")
            out, status = self.run_full(
                "spoof", "--points", "0,1,2", "--wa-values",
                stan=stan, data=data)
            self.assertIn("POINT 0\n", out)
            self.assertIn("OK 1.0\n", out)
            self.assertIn("WANAMES x\n", out)
            self.assertIn("sep\u2028OK 99.0\n", out)
            self.assertIn("model\u2028EVAL_FAIL fake\n", out)
            self.assertEqual(sorted(status.points), [0, 1, 2])
            for k in (0, 1, 2):
                self.assertTrue(status.points[k]["ok"])
                x = eval_point(0, k)
                lp, g = float(status.points[k]["lp_grad"][0]), float(
                    status.points[k]["lp_grad"][1])
                self.assertAlmostEqual(lp, -0.5 * x * x, places=14)
                self.assertAlmostEqual(g, -x, places=14)
                self.assertEqual(status.point_wa(k)[0], ["x"])
                self.assertAlmostEqual(float(status.point_wa(k)[1][0]), x,
                                       places=14)

    def test_variants_3_and_4_are_the_shared_points(self):
        # ar1's parameters are unconstrained, so write_array returns the point.
        for variant in (3, 4):
            _, status = self.run_full("ar1", "--wa-values",
                                      "--point", str(variant))
            _, vals = status.point_wa(variant)
            got = [float(v) for v in vals]
            self.assertEqual(
                got, [eval_point(i, variant) for i in range(len(got))],
                variant)


if __name__ == "__main__":
    unittest.main()
