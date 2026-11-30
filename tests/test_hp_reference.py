#!/usr/bin/env python3
"""Tests for the pure parts of tools/hp: error metrics, validity and
comparison flags, direction sampling, and a few builtins and densities
against values known in closed form. No stanc, build or corpus is needed."""

from __future__ import annotations

import math
import os
import pathlib
import sys
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "hp"))

import metrics  # noqa: E402

try:
    from mpmath import mp, mpf
    import mpdens
    import mpextra
    import mpfun
    import mptrans
    from mpvals import Mat, Vec
    HAVE_MP = True
except ImportError:
    HAVE_MP = False


class MpmathPresent(unittest.TestCase):
    """CI sets STANLI_REQUIRE_MPMATH so that a missing mpmath fails here
    instead of silently skipping the classes that need it."""

    def test_mpmath_is_importable_when_required(self):
        if os.environ.get("STANLI_REQUIRE_MPMATH") != "1":
            self.skipTest("STANLI_REQUIRE_MPMATH is not set")
        self.assertTrue(HAVE_MP, "mpmath or the tools/hp modules do not import")


class LpError(unittest.TestCase):
    def test_scaled_by_larger_magnitude_with_floor_of_one(self):
        self.assertEqual(metrics.lp_error(100.0, 101.0), 1.0 / 101.0)
        self.assertEqual(metrics.lp_error(0.25, 0.5), 0.25)

    def test_equal_and_matching_nonfinite_are_zero(self):
        self.assertEqual(metrics.lp_error(-math.inf, -math.inf), 0.0)
        self.assertEqual(metrics.lp_error(math.nan, math.nan), 0.0)

    def test_one_sided_nonfinite_is_infinite(self):
        self.assertEqual(metrics.lp_error(math.nan, 1.0), math.inf)
        self.assertEqual(metrics.lp_error(-math.inf, 3.0), math.inf)


class GradError(unittest.TestCase):
    def test_scaled_by_largest_entry_of_either_side(self):
        self.assertEqual(metrics.grad_error([1000.0, 0.0], [1000.0, 1e-3]), 1e-6)
        self.assertEqual(metrics.grad_error([0.0], [0.5]), 0.5)

    def test_floor_of_one(self):
        self.assertEqual(metrics.grad_error([1e-5], [2e-5]), 1e-5)

    def test_nonfinite_mismatch_is_infinite(self):
        self.assertEqual(metrics.grad_error([math.nan], [1.0]), math.inf)

    def test_empty_gradient_is_zero(self):
        self.assertEqual(metrics.grad_error([], []), 0.0)


class GateAgreement(unittest.TestCase):
    def test_metrics_match_verify_refs(self):
        import random
        sys.path.insert(0, str(REPO / "tools"))
        import verify_refs
        rng = random.Random(7)
        for _ in range(200):
            n = rng.randint(1, 8)
            a = [rng.uniform(-1e3, 1e3) * rng.choice([1, 1e-6]) for _ in range(n)]
            b = [x * (1 + rng.uniform(-1e-9, 1e-9)) for x in a]
            self.assertEqual(metrics.grad_error(a, b), verify_refs.fast_dev([0.0] + a, [0.0] + b)[0])
            x, y = rng.uniform(-1e4, 1e4), rng.uniform(-1e4, 1e4)
            self.assertEqual(metrics.lp_error(x, y), verify_refs.pair_dev(x, y)[0])


class WriteArrayScale(unittest.TestCase):
    def test_distance_from_truth_in_ulps_of_the_scale(self):
        from fractions import Fraction
        # One ULP of 2**54 is 4, and one ULP of 1 is 2**-52.
        self.assertEqual(metrics.ulps_from_truth(2.0 ** 54 + 12, Fraction(2 ** 54), 2.0 ** 54), 3.0)
        self.assertEqual(metrics.ulps_from_truth(0.5, Fraction(1, 2) + Fraction(1, 2 ** 54), 1.0), 0.25)
        self.assertEqual(metrics.ulps_from_truth(math.nan, Fraction(1), 1.0), math.inf)


class LedgerWriteArray(unittest.TestCase):
    """How ledger_accuracy.py picks the write_array value that an entry covers."""

    @staticmethod
    def point(values):
        return {"values": [0.0], "wa": {"names": ",".join(values), "values": [repr(x) for x in values.values()]}}

    def setUp(self):
        sys.path.insert(0, str(REPO / "tools"))
        import ledger_accuracy
        self.la = ledger_accuracy
        self.ref = {0: self.point({"y.1": 100.0, "y.2": 1.0, "m": 3.0}),
                    1: self.point({"y.1": 100.0, "y.2": 2.0, "m": 3.0})}

    def test_kind_entry_covers_the_columns_without_their_own(self):
        cols = self.la.wa_columns("wa", {"wa": {}, "wa m": {}}, self.la.wa_ref(self.ref[0]))
        self.assertEqual(cols, ["y.1", "y.2"])
        self.assertEqual(self.la.wa_columns("wa m", {}, self.la.wa_ref(self.ref[0])), ["m"])

    def test_picks_the_column_farthest_from_cmdstan_in_its_own_ulps(self):
        got = {0: [0.0, {"y.1": 100.0, "y.2": 1.0 + 2 ** -45, "m": 3.0}],
               1: [0.0, {"y.1": 100.0 + 2 ** -40, "y.2": 2.0, "m": 3.0 + 2 ** -40}]}
        u, p, c, sc = self.la.pick_wa("wa", {"wa": {}, "wa m": {}}, self.ref, got)
        # One ULP of 100 is 2**-46, so y.1 at point 1 is 64 of its ULPs
        # away. y.2 at point 0 is 128 of its own.
        self.assertEqual((u, p, c, sc), (128, 0, "y.2", 1.0))

    def test_nonfinite_truth_is_not_scored(self):
        self.assertIsNone(metrics.exact("nan"))
        self.assertIsNone(metrics.exact("-Infinity"))
        self.assertEqual(metrics.exact("0.25"), 0.25)


class LedgerTrueValues(unittest.TestCase):
    """How ledger_accuracy.py --write-true-values decides which entries get
    true values, and what it stores."""

    def setUp(self):
        sys.path.insert(0, str(REPO / "tools"))
        import ledger_accuracy
        self.la = ledger_accuracy
        from decimal import Decimal
        exact = lambda x: str(Decimal(x))
        u = math.ulp(2.0)
        self.true = 2.0 + 30 * u
        self.ref = {"points": {
            "0": {"values": ["-3.5", "1", "2"],
                  "wa": {"names": "a,b", "values": ["0.5", "4"]}},
            "1": {"values": ["-3.5", "1", "2"],
                  "wa": {"names": "a,b", "values": ["0", "4"]}},
            "2": {"status": "REJECTED_BOTH"}}}
        hp = {"lp": "-3.5", "method": "fd", "grad": ["1", exact(self.true)],
              "wa": {"names": ["a", "b"], "values": ["0.5", "4"]}}
        self.h = {"points": {"0": hp, "1": {**hp, "wa": {"names": ["a", "b"],
                                                         "values": ["0", "4"]}}}}
        row = [-3.5, 1.0, 2.0 + 29 * u, {"a": 0.5, "b": 4.0}]
        self.got = {0: row, 1: row[:3] + [{"a": 0.0, "b": 4.0}]}

    def entry(self, label, reason, h=None):
        entries = {label: {"bound": 30, "closer": "stanli", "reason": reason}}
        return self.la.truth_entry("m", label, entries, h or self.h, self.ref, self.got)

    def test_a_model_on_the_exclusion_list_gets_no_true_value(self):
        entries = {"grad[2]": {"bound": 30, "closer": "stanli",
                               "reason": "at point 0: stanli 29, CmdStan 0 scaled ULP"}}
        model = [m for m, why in self.la.NO_TRUE_VALUE.items()
                 if isinstance(why, str)][0]
        entry, why = self.la.truth_entry(model, "grad[2]", entries, self.h, self.ref, self.got)
        self.assertIsNone(entry)
        self.assertEqual(why, self.la.NO_TRUE_VALUE[model])

    def test_single_labels_of_a_model_can_be_excluded(self):
        # A pattern names the values that get no true value; the model's
        # other values still get theirs.
        entries = {"grad[2]": {"bound": 30, "closer": "stanli",
                               "reason": "at point 0: stanli 1, CmdStan 30"}}
        excluded = {"m": {"grad[*": "amplifies a libm rounding"}}
        with mock.patch.dict(self.la.NO_TRUE_VALUE, excluded):
            entry, why = self.la.truth_entry("m", "grad[2]", entries, self.h,
                                             self.ref, self.got)
            self.assertIsNone(entry)
            self.assertEqual(why, "amplifies a libm rounding")
        with mock.patch.dict(self.la.NO_TRUE_VALUE, {"m": {"wa *": "other"}}):
            entry, why = self.la.truth_entry("m", "grad[2]", entries, self.h,
                                             self.ref, self.got)
            self.assertIsNone(why)
            self.assertEqual(entry["bound"], 1)

    def test_reasons_state_their_distances_in_four_phrasings(self):
        stated = self.la.stated
        self.assertEqual(stated("grad[10]", "at point 1: stanli 1, CmdStan 15 scaled ULP"),
                         (1, "grad[10]", "1", "15"))
        self.assertEqual(stated("grad", "at point 2 (grad[7]): stanli 0, CmdStan 157"),
                         (2, "grad[7]", "0", "157"))
        self.assertEqual(stated("wa", "at point 0: log_lik.9 is 0.6 (stanli) and 43.4 (CmdStan)"),
                         (0, "wa log_lik.9", "0.6", "43.4"))
        self.assertEqual(stated("grad[17]", "at point 0 stanli is 8413 and CmdStan 8470 scaled"),
                         (0, "grad[17]", "8413", "8470"))
        self.assertEqual(stated("lp", "over the three points stanli is at most 0.9 and CmdStan "
                                      "at most 44.1 scaled ULP from the true value"),
                         (None, "lp", "0.9", "44.1"))
        self.assertEqual(stated("grad[2]", "over the three points stanli is at most 0.9 and "
                                           "CmdStan at most 13.2 scaled ULP from the true "
                                           "value in the gradient")[1], "grad")
        self.assertIsNone(stated("lp", "cholesky_decompose runs LAPACK"))

    def test_a_distance_agrees_within_one_unit_of_its_last_digit(self):
        self.assertTrue(self.la.agrees(109.46, "110"))
        self.assertTrue(self.la.agrees(15.8, "15.8"))
        self.assertFalse(self.la.agrees(0.4, "4"))
        self.assertFalse(self.la.agrees(12.1, "13.2"))

    def test_an_entry_gets_every_point_that_cmdstan_accepts(self):
        entry, why = self.entry("grad[2]", "at point 0: stanli 1, CmdStan 30")
        self.assertIsNone(why)
        self.assertEqual(entry["bound"], 1)
        self.assertEqual(entry["method"], "fd")
        self.assertEqual(set(entry["points"]), {"0", "1"})
        stored = entry["points"]["0"]["grad[2]"]
        self.assertEqual(stored["scale"], 2.0)
        self.assertEqual(metrics.exact(stored["value"]), self.true)

    def test_a_reason_that_disagrees_leaves_the_entry_without_true_values(self):
        _, why = self.entry("grad[2]", "at point 0: stanli 1, CmdStan 20")
        self.assertTrue(why.startswith("stale reference: CmdStan is 30.0"), why)
        _, why = self.entry("grad[2]", "at point 0: stanli 5, CmdStan 30")
        self.assertTrue(why.startswith("stanli moved: it is 1.0"), why)
        _, why = self.entry("grad[2]", "no numbers here")
        self.assertEqual(why, "the reason states no distances")

    def test_directional_gradients_do_not_qualify(self):
        h = {"points": {p: {**o, "method": "directional"} for p, o in self.h["points"].items()}}
        for o in h["points"].values():
            del o["grad"]
        _, why = self.entry("grad[2]", "at point 0: stanli 1, CmdStan 30", h)
        self.assertEqual(why, "directional derivatives only")

    def test_a_write_array_true_value_uses_the_value_s_own_scale(self):
        ref = {"points": {p: {**rp, "wa": {"names": "y.1,y.2", "values": ["1000", "0.5"]}}
                          for p, rp in self.ref["points"].items() if "values" in rp}}
        hp = {p: {**o, "wa": {"names": ["y.1", "y.2"], "values": ["1000", "0.5"]}}
              for p, o in self.h["points"].items()}
        got = {p: row[:3] + [{"y.1": 1000.0, "y.2": 0.5}] for p, row in self.got.items()}
        entries = {"wa y.2": {"bound": 30, "closer": "stanli",
                              "reason": "at point 0 y.2 is 0.0 (stanli) and 0.0 (CmdStan)"}}
        entry, why = self.la.truth_entry("m", "wa y.2", entries, {"points": hp}, ref, got)
        self.assertIsNone(why)
        self.assertEqual(entry["points"]["0"]["wa y.2"]["scale"], 0.5)

    def test_an_output_with_zero_scale_keeps_the_cmdstan_gate_at_that_point(self):
        entry, why = self.entry("wa a", "at point 0 a is 0.0 (stanli) and 0.0 (CmdStan)")
        self.assertIsNone(why)
        self.assertEqual(set(entry["points"]), {"0"})
        self.assertEqual(entry["method"], "direct")
        entry, _ = self.entry("wa", "at point 0: b is 0.0 (stanli) and 0.0 (CmdStan)")
        self.assertEqual({p: set(x) for p, x in entry["points"].items()},
                         {"0": {"wa a", "wa b"}, "1": {"wa b"}})


    def test_an_output_that_cmdstan_rounds_to_zero_is_scaled_by_its_true_value(self):
        # CmdStan's value is exactly 0 where the true value is 1.39e-16, as
        # in a bounded parameter whose lb + (ub - lb) * inv_logit(x) cancels;
        # the true value's own size is the scale there.
        t = 1.3877787807814457e-16
        ref = {"points": {p: {**rp, "wa": {"names": "y", "values": ["0"]}}
                          for p, rp in self.ref["points"].items() if "values" in rp}}
        from decimal import Decimal
        hp = {p: {**o, "wa": {"names": ["y"], "values": [str(Decimal(t))]}}
              for p, o in self.h["points"].items()}
        got = {p: row[:3] + [{"y": t}] for p, row in self.got.items()}
        entries = {"wa y": {"bound": 30, "closer": "stanli",
                            "reason": "at point 0 y is 0.0 (stanli) and 5629499534213120 (CmdStan)"}}
        entry, why = self.la.truth_entry("m", "wa y", entries, {"points": hp}, ref, got)
        self.assertIsNone(why)
        self.assertEqual(set(entry["points"]), {"0", "1"})
        self.assertEqual(entry["points"]["0"]["wa y"]["scale"], t)
        self.assertEqual(entry["bound"], 0)

class Directions(unittest.TestCase):
    def test_unit_length_and_deterministic(self):
        a = metrics.direction("m:0:1", 50)
        b = metrics.direction("m:0:1", 50)
        self.assertEqual(a, b)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in a)), 1.0, places=14)

    def test_different_seeds_differ(self):
        self.assertNotEqual(metrics.direction("m:0:1", 5), metrics.direction("m:0:2", 5))

    def test_directional_error_uses_stated_scale(self):
        g = [3.0, 4.0]
        v = [0.6, 0.8]
        self.assertAlmostEqual(metrics.directional_error(g, v, 5.0, 5.0), 0.0, places=15)
        self.assertAlmostEqual(metrics.directional_error(g, v, 4.0, 5.0), 0.2, places=15)
        self.assertAlmostEqual(metrics.directional_error(g, v, 4.0, 0.5), 1.0, places=15)

    def test_scale_is_the_l2_norm(self):
        self.assertAlmostEqual(metrics.l2([3.0, 4.0]), 5.0, places=15)


class Validity(unittest.TestCase):
    def test_valid_when_both_arms_under_limit(self):
        self.assertEqual(metrics.validity([1e-14, 2e-13], [3e-14], ill=False), "valid")

    def test_over_limit_on_ill_conditioned_model(self):
        self.assertEqual(metrics.validity([2e-10], [2e-10], ill=True), "ill_conditioned")

    def test_over_limit_elsewhere_is_gate_failure(self):
        self.assertEqual(metrics.validity([2e-12], [1e-14], ill=False), "gate_fail")
        self.assertEqual(metrics.validity([1e-14], [2e-12], ill=False), "gate_fail")

    def test_limit_is_strict(self):
        self.assertEqual(metrics.validity([1e-12], [1e-12], ill=False), "gate_fail")

    def test_no_points_is_unscored(self):
        self.assertEqual(metrics.validity([], [], ill=False), "unscored")


class Compare(unittest.TestCase):
    def test_fast_worse_needs_ratio_and_floor(self):
        self.assertEqual(metrics.compare(1e-15, 1e-13), "fast_worse")
        self.assertEqual(metrics.compare(1e-16, 1e-15), "similar")
        self.assertEqual(metrics.compare(1e-13, 1.5e-13), "similar")

    def test_fast_better(self):
        self.assertEqual(metrics.compare(1e-13, 1e-15), "fast_better")
        self.assertEqual(metrics.compare(1e-15, 1e-16), "similar")

    def test_zero_default_error(self):
        self.assertEqual(metrics.compare(0.0, 5e-14), "fast_worse")
        self.assertEqual(metrics.compare(0.0, 5e-15), "similar")


class Percentiles(unittest.TestCase):
    def test_nearest_rank(self):
        xs = [float(i) for i in range(1, 101)]
        self.assertEqual(metrics.percentile(xs, 50), 50.0)
        self.assertEqual(metrics.percentile(xs, 100), 100.0)
        self.assertEqual(metrics.percentile(xs, 90), 90.0)

    def test_empty(self):
        self.assertTrue(math.isnan(metrics.percentile([], 50)))


@unittest.skipUnless(HAVE_MP, "mpmath not installed")
class Builtins(unittest.TestCase):
    def setUp(self):
        mp.dps = 50

    def close(self, a, b, tol=None):
        tol = mpf(10) ** -45 if tol is None else tol
        self.assertLess(abs(a - b), tol * max(1, abs(b)))

    def test_gp_periodic_cov(self):
        f = mpextra.F["gp_periodic_cov"]
        x = [mpf("0.1"), mpf("0.9"), mpf("3.2")]
        sg, ell, per = mpf("1.3"), mpf("0.8"), mpf("2.7")
        k = f(x, sg, ell, per)
        self.close(k[0][0], sg ** 2)
        want = sg ** 2 * mp.exp(-2 * mp.sin(mp.pi * mpf("0.8") / per) ** 2 / ell ** 2)
        self.close(k[0][1], want)
        self.close(k[1][0], want)
        # One full period apart is the same as no distance at all.
        self.close(f([mpf(0)], [per], sg, ell, per)[0][0], sg ** 2, mpf(10) ** -40)

    def test_student_t_lccdf_at_center_is_log_half(self):
        f = mpextra.CDFS["student_t_lccdf"]
        self.close(f(mpf(0), mpf(3), mpf(0), mpf(1)), -mp.log(2))

    def test_student_t_cdf_with_one_df_is_cauchy(self):
        f = mpextra.CDFS["student_t_cdf"]
        self.close(f(mpf(1), mpf(1), mpf(0), mpf(1)), mpf(3) / 4)

    def test_gamma_lcdf_exponential_case(self):
        f = mpextra.CDFS["gamma_lcdf"]
        self.close(f(mpf(2), mpf(1), mpf(1)), mp.log(1 - mp.exp(-2)))

    def test_poisson_lcdf(self):
        f = mpextra.CDFS["poisson_lcdf"]
        self.close(f(2, mpf(1)), mp.log(mp.exp(-1) * (1 + 1 + mpf(1) / 2)))

    def test_fma_on_vectors(self):
        r = mpfun.F["fma"](Vec([mpf(1), mpf(2)]), Vec([mpf(3), mpf(4)]), mpf(10))
        self.assertEqual([float(x) for x in r], [13.0, 18.0])

    def test_log2_without_argument_is_ln_two(self):
        self.close(mpfun.F["log2"](), mp.log(2))

    def test_append_col_of_two_vectors_is_a_matrix(self):
        r = mpfun.F["append_col"](Vec([mpf(1), mpf(2)]), Vec([mpf(3), mpf(4)]))
        self.assertIsInstance(r, Mat)
        self.assertEqual([[float(x) for x in row] for row in r], [[1.0, 3.0], [2.0, 4.0]])

    def test_csr_matrix_times_vector(self):
        # [[1, 0, 2], [0, 3, 0]] in compressed rows: values w, 1-based
        # column indices v and row starts u.
        w = Vec([mpf(1), mpf(2), mpf(3)])
        r = mpextra.F["csr_matrix_times_vector"](
            2, 3, w, [1, 3, 2], [1, 3, 4], Vec([mpf(5), mpf(7), mpf(11)]))
        self.assertIsInstance(r, Vec)
        self.assertEqual([float(x) for x in r], [27.0, 21.0])

    def test_sort_and_rank(self):
        x = Vec([mpf(2), mpf(-1), mpf(7), mpf(0)])
        self.assertIsInstance(mpfun.F["sort_asc"](x), Vec)
        self.assertEqual([float(v) for v in mpfun.F["sort_asc"](x)], [-1.0, 0.0, 2.0, 7.0])
        self.assertEqual([float(v) for v in mpfun.F["sort_desc"](x)], [7.0, 2.0, 0.0, -1.0])
        self.assertEqual(mpfun.F["sort_indices_asc"](x), [2, 4, 1, 3])
        self.assertEqual(mpfun.F["sort_indices_desc"](x), [3, 1, 4, 2])
        self.assertEqual([mpfun.F["rank"](x, k) for k in range(1, 5)], [2, 0, 3, 1])

    def test_matrix_exp_of_nilpotent(self):
        r = mpfun.F["matrix_exp"](Mat([[mpf(0), mpf(1)], [mpf(0), mpf(0)]]))
        self.assertEqual([[float(x) for x in row] for row in r], [[1.0, 1.0], [0.0, 1.0]])

    def test_linspaced_gamma_p_and_to_int(self):
        self.assertEqual([float(x) for x in mpfun.F["linspaced_vector"](3, 0, 1)], [0.0, 0.5, 1.0])
        self.close(mpfun.F["gamma_p"](mpf(1), mpf(2)), 1 - mp.exp(-2))
        self.close(mpfun.F["gamma_q"](mpf(1), mpf(2)), mp.exp(-2))
        self.assertEqual(mpfun.F["to_int"](mpf("-2.7")), -2)

    def test_eigenvalues_sym_ascending(self):
        r = mpfun.F["eigenvalues_sym"](Mat([[mpf(2), mpf(1)], [mpf(1), mpf(2)]]))
        self.assertEqual([float(x) for x in r], [1.0, 3.0])


@unittest.skipUnless(HAVE_MP, "mpmath not installed")
class Densities(unittest.TestCase):
    def setUp(self):
        mp.dps = 50

    def close(self, a, b, tol=None):
        tol = mpf(10) ** -45 if tol is None else tol
        self.assertLess(abs(a - b), tol * max(1, abs(b)))

    def test_skew_normal_with_zero_shape_is_normal(self):
        args = [mpf("0.3"), mpf("-0.2"), mpf("1.7"), mpf(0)]
        a = mpextra.EXTRA_DENS["skew_normal"](args, [True] * 4, False)
        b = mpdens.lpdf("normal", args[:3], [True] * 3, False)
        self.close(a, b)

    def test_dirichlet_uniform_on_simplex(self):
        theta = Vec([mpf(1) / 3] * 3)
        alpha = Vec([mpf(1)] * 3)
        a = mpextra.EXTRA_DENS["dirichlet"]([theta, alpha], [True, False], False)
        self.close(a, mp.log(2))

    def test_dirichlet_propto_drops_constant_for_data_alpha(self):
        theta = Vec([mpf(1) / 3] * 3)
        alpha = Vec([mpf(2)] * 3)
        a = mpextra.EXTRA_DENS["dirichlet"]([theta, alpha], [True, False], True)
        self.close(a, 3 * mp.log(mpf(1) / 3))

    def test_lkj_corr_cholesky_uniform_two_by_two(self):
        L = Mat([[mpf(1), mpf(0)], [mpf("0.6"), mpf("0.8")]])
        a = mpextra.EXTRA_DENS["lkj_corr_cholesky"]([L, mpf(1)], [True, False], False)
        self.close(a, -mp.log(2) + mp.log(mpf("0.8")) * 0)

    def test_binomial_propto_with_data_probability_is_zero(self):
        a = mpdens.lpdf("binomial", [3, 10, mpf("0.4")], [False, False, False], True)
        self.assertEqual(a, 0)

    def test_lognormal_keeps_its_constant_under_propto(self):
        a = mpdens.lpdf("lognormal", [mpf(1), mpf(0), mpf(1)], [False, False, True], True)
        self.close(a, -mp.log(2 * mp.pi) / 2)

    def test_lognormal_with_all_data_arguments_is_dropped_under_propto(self):
        a = mpdens.lpdf("lognormal", [mpf(1), mpf(0), mpf(1)], [False, False, False], True)
        self.assertEqual(a, 0)

    def test_von_mises_zero_concentration_is_uniform(self):
        a = mpextra.EXTRA_DENS["von_mises"]([mpf("0.4"), mpf(0), mpf(0)], [True, True, True], False)
        self.close(a, -mp.log(2 * mp.pi))

    def test_multi_normal_identity_at_mean(self):
        S = Mat([[mpf(1), mpf(0)], [mpf(0), mpf(1)]])
        a = mpextra.EXTRA_DENS["multi_normal"]([Vec([mpf(0), mpf(0)]), Vec([mpf(0), mpf(0)]), S],
                                               [True, True, True], False)
        self.close(a, -mp.log(2 * mp.pi))


@unittest.skipUnless(HAVE_MP, "mpmath not installed")
class Transforms(unittest.TestCase):
    def setUp(self):
        mp.dps = 50

    def test_cholesky_corr_is_a_cholesky_factor_of_a_correlation_matrix(self):
        L, _ = mptrans.cholesky_corr([mpf("0.3"), mpf("-0.2"), mpf("0.5")], 3)
        for i in range(3):
            self.assertLess(abs(sum(L[i][k] ** 2 for k in range(3)) - 1), mpf(10) ** -45)

    def test_corr_matrix_has_unit_diagonal(self):
        C, _ = mptrans.corr_matrix([mpf("0.3"), mpf("-0.2"), mpf("0.5")], 3)
        for i in range(3):
            self.assertLess(abs(C[i][i] - 1), mpf(10) ** -45)

    def test_corr_matrix_of_zero_is_identity(self):
        C, _ = mptrans.corr_matrix([mpf(0)] * 3, 3)
        self.assertEqual([[float(x) for x in r] for r in C], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])


class Report(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(REPO / "tools"))
        import report
        self.report = report

    def result(self, model, errs):
        points = {}
        for pt, (c, d, f) in enumerate(errs):
            points[str(pt)] = {"arms": {"cmdstan": {"lp": c, "grad": c},
                                        "default": {"lp": d, "grad": d},
                                        "fast": {"lp": f, "grad": f}}, "method": "fd"}
        return {"model": model, "n": 3, "points": points}

    def test_summary_takes_max_over_points(self):
        r = self.result("m", [(1e-16, 2e-16, 3e-16), (1e-15, 1e-15, 5e-14)])
        row = self.report.summarize({"m": r})["m"]
        self.assertEqual(row["fast", "lp"], 5e-14)
        self.assertEqual(row["default", "grad"], 1e-15)
        self.assertEqual(row["validity"], "valid")

    def test_excluded_point_is_not_scored(self):
        r = self.result("s2_com_poisson", [(1e-16, 1e-16, 1e-16), (0.9, 0.9, 0.9)])
        row = self.report.summarize({"s2_com_poisson": r})["s2_com_poisson"]
        self.assertEqual(row["default", "grad"], 1e-16)
        self.assertEqual(row["default", "lp"], 0.9)
        self.assertEqual(row["validity"], "gate_fail")

    def test_rejection_is_counted_not_scored(self):
        r = self.result("m", [(1e-16, 1e-16, 1e-16)])
        r["points"]["0"]["arms"]["fast"] = {"rejected": True}
        row = self.report.summarize({"m": r})["m"]
        self.assertEqual(row["fast", "rej"], 1)
        self.assertIsNone(row["fast", "lp"])
        self.assertEqual(row["rej_parity"], 1)

    def test_driver_names_the_restoring_switch(self):
        t = {"COLLAPSE": {"restores": True, "changes": True}, "CSE": {"restores": False, "changes": False}}
        self.assertEqual(self.report.drivers({"toggles": t}), "collapse")
        t["COLLAPSE"]["restores"] = False
        self.assertIn("collapse", self.report.drivers({"toggles": t}))


STANC = REPO / "deps" / "stanc3" / "stanc"
INTERP_MODEL = """
functions {
  real tri(int n) {
    if (n <= 0) return 0;
    return n + tri(n - 1);
  }
  real pick(real x) { return 2 * x; }
  real pick(vector x) { return sum(x); }
}
parameters {
  real<lower=0, upper=positive_infinity()> a;
  vector<lower=[negative_infinity(), 1]'>[2] b;
}
model {
  target += tri(3) + pick(a) + pick(b);
}
"""


PROPTO_MODEL = """
functions {
  void prior_lp(real x, real s) { x ~ normal(0, s); }
  void scaled_lp(real x, vector s) { x ~ normal(0, s[1] * 2); }
}
data { real s; vector[1] v; }
parameters { real x; }
model {
  prior_lp(x, s);
  scaled_lp(x, v);
  prior_lp(x, x * x);
}
"""

WRITE_ARRAY_MODEL = """
data { int N; }
parameters { real<lower=0> s; vector[N] z; }
transformed parameters {
  vector[N] y = s * z;
}
model { z ~ normal(0, s); }
generated quantities {
  real m = mean(y);
  matrix[2, N] M;
  array[2] vector[N] a;
  for (i in 1:2) {
    M[i] = (i * y)';
    a[i] = i + y;
  }
  real d = normal_rng(0, 1);
  real e = d + 1;
  real after = 2 * m;
}
"""


def interp(model, data):
    import subprocess
    import tempfile
    from mpinterp import Interp
    from sexp import parse
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp) / "model.stan").write_text(model)
        out = subprocess.run([str(STANC), "--O0", "--debug-optimized-mir", "model.stan"],
                             cwd=tmp, capture_output=True, text=True, check=True).stdout
    return Interp(parse(out), data)


@unittest.skipUnless(HAVE_MP and STANC.exists(), "needs mpmath and deps/stanc3/stanc")
class Interpreter(unittest.TestCase):
    """A recursive function, an overloaded one and infinite bounds."""

    def test_log_density(self):
        mp.dps = 50
        it = interp(INTERP_MODEL, {})
        self.assertEqual(it.nparams(), 3)
        u = [mpf("0.5"), mpf("0.3"), mpf("-0.2")]
        # a = exp(u0) with log Jacobian u0; b1 = u1 is unbounded; b2 = 1 + exp(u2).
        want = 6 + 2 * mp.exp(u[0]) + u[1] + 1 + mp.exp(u[2]) + u[0] + u[2]
        self.assertLess(abs(it.logp(u) - want), mpf(10) ** -45)

    def test_propto_follows_each_argument_of_a_function(self):
        # Stan drops a term of `~` inside a function when the arguments
        # that it depends on are data at the call: here -log(s) and the
        # normal constant for the first two calls, but not -log(x * x).
        mp.dps = 50
        it = interp(PROPTO_MODEL, {"s": 0.25, "v": [1.5]})
        x = mpf("0.7")
        want = (-(x / mpf("0.25")) ** 2 / 2 - (x / 3) ** 2 / 2
                - (1 / x) ** 2 / 2 - mp.log(x * x))
        self.assertLess(abs(it.logp([x]) - want), mpf(10) ** -45)

    def test_write_array_row(self):
        mp.dps = 50
        it = interp(WRITE_ARRAY_MODEL, {"N": 3})
        u = [mpf("0.2"), mpf(1), mpf(2), mpf("-0.5")]
        row = it.write_array(u)
        s = mp.exp(u[0])
        y = [s * z for z in u[1:]]
        m = sum(y) / 3
        want = {"s": s, "z.1": u[1], "z.3": u[3], "y.2": y[1], "m": m,
                "M.2.1": 2 * y[0], "M.1.3": y[2], "a.2.1": 2 + y[0], "a.1.3": 1 + y[2]}
        got = dict(row.columns)
        for name, value in want.items():
            self.assertLess(abs(got[name] - value), mpf(10) ** -45, name)
        # Stan writes each variable in column-major order, first index fastest.
        self.assertEqual([c for c, _ in row.columns if c.split(".")[0] in ("M", "a")],
                         ["M.1.1", "M.2.1", "M.1.2", "M.2.2", "M.1.3", "M.2.3",
                          "a.1.1", "a.2.1", "a.1.2", "a.2.2", "a.1.3", "a.2.3"])
        self.assertEqual(row.refused, {"d": "normal_rng", "e": "normal_rng"})
        self.assertLess(abs(got["after"] - 2 * m), mpf(10) ** -45)
        self.assertIsNone(row.stopped)


@unittest.skipUnless(HAVE_MP, "needs mpmath")
class HpOracleFixes(unittest.TestCase):
    def test_common_paths_are_repo_relative(self):
        import common
        self.assertEqual(common.PDB, REPO / "deps" / "posteriordb" / "posterior_database")
        self.assertEqual(common.STANC, REPO / "deps" / "stanc3" / "stanc")

    def test_trunc_round_and_log_diff_exp(self):
        mp.dps = 50
        f = mpfun.mkF()
        self.assertEqual(f["trunc"](mpf("1.9")), mpf(1))
        self.assertEqual(f["trunc"](mpf("-1.9")), mpf(-1))
        self.assertEqual(f["round"](mpf("1.5")), mpf(2))
        self.assertEqual(f["round"](mpf("-1.5")), mpf(-2))
        self.assertEqual(f["round"](mpf("-0.5")), mpf(-1))
        self.assertEqual(f["log_diff_exp"](mpf(2), mpf(2)), mpf("-inf"))
        self.assertTrue(mp.isnan(f["log_diff_exp"](mpf(1), mpf(2))))
        self.assertLess(abs(f["log_diff_exp"](mpf(2), mpf(1)) - mp.log(mp.exp(2) - mp.exp(1))),
                        mpf(10) ** -45)

    def test_ordered_probit_array_of_cutpoints(self):
        mp.dps = 50
        cuts = [[mpf("-0.5"), mpf("0.5")], [mpf("-1.0"), mpf("1.0")]]
        got = mpextra.ordered_probit(([1, 3], [mpf("0.2"), mpf("0.3")], cuts), [False, True, True], False)
        want = mp.log(mpfun.Phi(mpf("-0.5") - mpf("0.2"))) + mp.log(mpfun.Phi(mpf("0.3") - mpf("1.0")))
        self.assertLess(abs(got - want), mpf(10) ** -45)

    def test_modulo_exact_precision_and_sign(self):
        import mpinterp
        ev = mpinterp.Interp.__new__(mpinterp.Interp)
        # Exercise Modulo__ directly via operator() with big ints exceeding 53-bit double.
        big = (1 << 80) + 7
        fn = ev.operator("Modulo__", [lambda _: big, lambda _: 10])
        self.assertEqual(fn({}), big % 10)
        fn_neg = ev.operator("Modulo__", [lambda _: -7, lambda _: 3])
        self.assertEqual(fn_neg({}), -1)


if __name__ == "__main__":
    unittest.main()
