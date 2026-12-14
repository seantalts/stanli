#!/usr/bin/env python3
"""stanli_check --points: one compile, same numbers as separate --point runs.

Usage: tests/test_points_flag.py [STANLI_CHECK]. Without the argument the
test runs build-rel/stanli_check or build/stanli_check (or $STANLI_CHECK),
and skips when none is built.
"""
import os
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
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
    def run_check(self, model, *flags):
        proc = subprocess.run(
            [str(CHECK), str(FIX / (model + ".stan")),
             str(FIX / (model + ".json")),
             "--mir", str(FIX / (model + ".mir")), "--wa-values", *flags],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, (model, proc.stdout, proc.stderr))
        return proc.stdout

    def test_points_print_what_each_point_prints_alone(self):
        # gq_scalar_rng_complete draws RNG columns, alg_noparam has no
        # parameters at all, ar1 has 24 of them.
        for model in ("gq_scalar_rng_complete", "alg_noparam", "ar1"):
            together = split_points(self.run_check(model, "--points", "0,3,1"))
            self.assertEqual(list(together), [0, 3, 1], model)
            for k, text in together.items():
                alone = self.run_check(model, "--point", str(k))
                self.assertEqual(text, alone, (model, k))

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
