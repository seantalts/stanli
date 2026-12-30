#!/usr/bin/env python3
"""Unit tests for tools/run_four_way_corpus.py tolerance derivation."""
from pathlib import Path
import sys
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import numerical_gates as ng
import run_four_way_corpus as rf


class TestRunFourWayCorpus(unittest.TestCase):
    def test_standard_model_uses_default_tolerance(self):
        self.assertIsNone(rf.opt_rel_tol_for("eight_schools_centered"))

    def test_ode_opt_tol_overrides(self):
        self.assertEqual(
            rf.opt_rel_tol_for("casestudies_mixedsolver_twocpt"), 1e-7)

    def test_ill_conditioned_models_derive_from_gate(self):
        expected = 100.0 * ng.ILL_CONDITIONED_GATE
        for name, exc in ng.EXCEPTIONS.items():
            if exc.ill_conditioned is not None:
                got = rf.opt_rel_tol_for(name)
                self.assertIsNotNone(got, msg=name)
                self.assertEqual(got, expected, msg=name)
                self.assertGreater(got, 0.0, msg=name)
                self.assertLess(got, 1.0, msg=name)

    def test_mismatch_floor_positive_and_zero(self):
        saw_positive = False
        saw_zero = False
        for name, exc in ng.EXCEPTIONS.items():
            if exc.mismatch is None or exc.ill_conditioned is not None:
                continue
            got = rf.opt_rel_tol_for(name)
            if exc.mismatch.floor > 0.0:
                saw_positive = True
                self.assertEqual(got, exc.mismatch.floor, msg=name)
                self.assertGreater(got, 0.0, msg=name)
                self.assertLess(got, 1.0, msg=name)
            else:
                saw_zero = True
                self.assertIsNone(got, msg=name)
        self.assertTrue(saw_positive)
        self.assertTrue(saw_zero)

    def test_both_ill_conditioned_and_floor_takes_max(self):
        fake = {
            "both_model": ng.ModelException(
                ill_conditioned="synthetic",
                mismatch=ng.Mismatch((1,), "synthetic", floor=0.05),
            )
        }
        with mock.patch.dict(ng.EXCEPTIONS, fake, clear=True):
            self.assertEqual(rf.opt_rel_tol_for("both_model"), 0.05)

    def test_out_of_range_tolerance_rejected(self):
        fake = {
            "bad_model": ng.ModelException(
                mismatch=ng.Mismatch((1,), "synthetic", floor=1.0),
            )
        }
        with mock.patch.dict(ng.EXCEPTIONS, fake, clear=True):
            with self.assertRaises(ValueError):
                rf.opt_rel_tol_for("bad_model")


if __name__ == "__main__":
    unittest.main()
