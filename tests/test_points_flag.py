#!/usr/bin/env python3
"""stanli_check --points: one compile, same numbers as separate --point runs.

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
from check_status import eval_point, split_points  # noqa: E402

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
    def run_full(self, model, *flags, returncode=0, mir=None):
        """(stdout, {point: status record}) of one run. `mir` replaces the
        model's fixture MIR."""
        with tempfile.TemporaryDirectory() as tmp:
            status = pathlib.Path(tmp) / "status.jsonl"
            proc = subprocess.run(
                [str(CHECK), str(FIX / (model + ".stan")),
                 str(FIX / (model + ".json")),
                 "--mir", str(mir or FIX / (model + ".mir")), *flags,
                 "--status-json", str(status)],
                capture_output=True, text=True, encoding="utf-8",
                timeout=120)
            self.assertEqual(proc.returncode, returncode,
                             (model, flags, proc.stdout, proc.stderr))
            read = check_status.read(status)
        self.assertTrue(read.compile and read.compile["ok"], (model, flags))
        return proc.stdout, read.points

    def run_check(self, model, *flags):
        return self.run_full(model, "--wa-values", *flags)[0]

    def assert_same_as_alone(self, model, points, *flags, mir=None):
        """Every point of one --points run prints, and records, exactly what
        a separate --point run does. The status records compare whole, so a
        point that throws must report the same error class and message."""
        out, records = self.run_full(
            model, "--points", ",".join(map(str, points)), *flags, mir=mir)
        together = split_points(out)
        self.assertEqual(list(together), points, (model, out))
        self.assertEqual(sorted(records), sorted(points), model)
        # What the model printed before the first point (transformed data)
        # leads the output of every separate run.
        head = check_status.prelude(out)
        for k, text in together.items():
            text = head + text
            kind = check_status.parse_status(text)[0]
            alone, alone_records = self.run_full(
                model, "--point", str(k), *flags, mir=mir,
                returncode=1 if kind == "EVAL_FAIL" else 0)
            self.assertEqual(text, alone, (model, k, flags))
            self.assertEqual(records[k], alone_records[k], (model, k, flags))
        return out, records

    def test_points_print_what_each_point_prints_alone(self):
        # gq_scalar_rng_complete draws RNG columns, alg_noparam has no
        # parameters at all, ar1 has 24 of them.
        for model in ("gq_scalar_rng_complete", "alg_noparam", "ar1"):
            together = split_points(self.run_check(model, "--points", "0,3,1"))
            self.assertEqual(list(together), [0, 3, 1], model)
            for k, text in together.items():
                alone = self.run_check(model, "--point", str(k))
                self.assertEqual(text, alone, (model, k))

    def test_mixed_outcomes_match_separate_runs(self):
        # Points 0, 3 and 4 throw, point 1 is lp = -inf with an infinite
        # gradient, point 2 is finite. A throw must not leave state behind
        # for the next point, in any order, with or without --wa-values.
        model = "points_mixed_outcomes"
        for points in ([0, 1, 2], [0, 1, 2, 3, 4], [2, 0, 1], [3, 2, 4, 1]):
            for flags in ((), ("--wa-values",)):
                self.assert_same_as_alone(model, points, *flags)
        out, records = self.run_full(model, "--points", "0,1,2",
                                     "--wa-values")
        self.assertEqual(check_status.prelude(out),
                         "transformed data runs once\n")
        results = check_status.point_results(out)
        self.assertEqual(results[0][0], "EVAL_FAIL")
        self.assertEqual(results[1][:2], ["OK", "-inf"])
        self.assertEqual(results[2][0], "OK")
        self.assertEqual(records[0]["error"], "domain_error")
        self.assertTrue(records[1]["ok"] and records[2]["ok"])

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

    def test_a_multiline_error_is_one_line_alone_and_together(self):
        # A rejection whose message has a line that reads as a result.
        # Both --point and --points must print it on one line, so that no
        # reader takes `OK 7 8` for the result.
        model = "points_mixed_outcomes"
        with tempfile.TemporaryDirectory() as tmp:
            mir = self.patched_mir(tmp, b"x is above\nOK 7 8\nfound x= ")
            alone, records = self.run_full(model, "--point", "0", mir=mir,
                                           returncode=1)
            self.assertEqual(alone, "transformed data runs once\n"
                             "EVAL_FAIL x is above | OK 7 8 | found x= 0.1\n")
            self.assertEqual(check_status.parse_status(alone)[0], "EVAL_FAIL")
            self.assertEqual(records[0]["message"],
                             "x is above\nOK 7 8\nfound x= 0.1")
            for flags in ((), ("--wa-values",)):
                out, _ = self.assert_same_as_alone(model, [0, 2, 3], *flags,
                                                   mir=mir)
                self.assertEqual(
                    check_status.point_results(out)[0][0], "EVAL_FAIL")

    def test_a_line_separator_in_an_error_is_not_a_line_break(self):
        # U+2028 in a rejection message, before a word that reads as a
        # result. stanli_check prints it as it is; the readers split lines
        # only at "\n", so the result is still the rejection.
        model = "points_mixed_outcomes"
        with tempfile.TemporaryDirectory() as tmp:
            mir = self.patched_mir(
                tmp, "x is\u2028COMPILE_FAIL y; x = ".encode())
            alone, records = self.run_full(model, "--point", "0", mir=mir,
                                           returncode=1)
            self.assertEqual(alone, "transformed data runs once\n"
                             "EVAL_FAIL x is\u2028COMPILE_FAIL y; x = 0.1\n")
            self.assertEqual(check_status.parse_status(alone)[0], "EVAL_FAIL")
            self.assertEqual(records[0]["message"],
                             "x is\u2028COMPILE_FAIL y; x = 0.1")
            out, _ = self.assert_same_as_alone(model, [0, 2, 3], mir=mir)
            self.assertEqual(
                check_status.strict_points(out, [0, 2, 3]),
                check_status.split_points(out))
            self.assertEqual(
                check_status.point_results(out)[0][0], "EVAL_FAIL")

    def test_points_record_what_each_point_records_alone(self):
        for model in ("gq_scalar_rng_complete", "alg_noparam", "ar1"):
            self.assert_same_as_alone(model, [0, 1, 2], "--wa-values")
            self.assert_same_as_alone(model, [4, 0])

    def test_variants_3_and_4_are_the_shared_points(self):
        # ar1's parameters are unconstrained, so write_array prints the point.
        for variant in (3, 4):
            ar1 = self.run_check("ar1", "--point", str(variant))
            wavals = [line for line in ar1.splitlines()
                      if line.startswith("WAVALS")][0].split()[1:]
            got = [float(v) for v in wavals]
            self.assertEqual(
                got, [eval_point(i, variant) for i in range(len(got))],
                variant)


if __name__ == "__main__":
    unittest.main()
