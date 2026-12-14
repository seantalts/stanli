#!/usr/bin/env python3
"""Tests for the default tier's executable contract and the strengthened
80-digit reference in tools/hp: the gate formula and the condition scale
(contract.py), the evaluation points, full and directional gradients, the
exact dense product (mpdense.py), QR and CSR products, wiener_lpdf, the
algebraic solver, integrate_1d and ODE solves.

Only the gate tests run without mpmath. The dense-product tests need numpy
and skip without it. The classes that compile a model need deps/stanc3/stanc,
which configuring the build requires, and fail without it."""

from __future__ import annotations

import math
import os
import pathlib
import random
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "hp"))

import contract  # noqa: E402

try:
    from mpmath import mp, mpf
    import mpdense
    import mpextra
    import mpsolve
    import mptrans
    import mpvals
    from mpvals import Mat, Vec
    HAVE_MP = True
except ImportError:
    HAVE_MP = False

HAVE_NP = HAVE_MP and mpdense.np is not None
STANC = REPO / "deps" / "stanc3" / "stanc"
U = 2.0 ** -53


class Gate(unittest.TestCase):
    """|y - t| <= max(K U S, |c - t|) or |y - c| <= 10 ULP of c,
    S = max(|t|, min(A, CAP B), F)."""

    def test_constants_match_the_documented_contract(self):
        self.assertEqual(contract.U, 2.0 ** -53)
        self.assertEqual(contract.K, 20)
        self.assertEqual(contract.KAPPA_CAP, 2 ** 19)
        # The cap keeps the bound within the benchmark's 1e-9 gate.
        self.assertLess(contract.K * contract.U * contract.KAPPA_CAP, 1.2e-9)

    def test_well_conditioned_bound_is_between_10_and_20_ulp(self):
        for t in (1.0, 1.75, 3.0, 1e10, 0.3):
            ulp = math.ulp(t)
            bound = contract.K * U * abs(t)
            self.assertGreaterEqual(bound / ulp, 10.0 - 1e-12)
            self.assertLess(bound / ulp, 20.0)

    def test_pass_and_fail_at_the_bound(self):
        t = 1.0
        ok = 1.0 + 18 * U  # 9 ULP of 1.0
        edge = 1.0 + 20 * U
        bad = 1.0 + 22 * U
        self.assertEqual(contract.check(ok, t)["verdict"], "pass")
        self.assertEqual(contract.check(edge, t)["verdict"], "pass")
        self.assertEqual(contract.check(bad, t)["verdict"], "fail")
        self.assertEqual(contract.check(ok, t)["ratio"], 18.0)

    def test_condition_scale_widens_the_bound(self):
        t = 1e-3
        y = t + 1e-15  # 9e-3 relative: fails at A = 0
        self.assertEqual(contract.check(y, t)["verdict"], "fail")
        r = contract.check(y, t, A=1.0)
        self.assertEqual(r["verdict"], "pass")
        self.assertAlmostEqual(r["kappa"], 1000.0)

    def test_gradient_floor_handles_zero_crossings(self):
        # An entry that cancels to 1e-20 with a largest entry of 2.
        self.assertEqual(contract.check(1e-15, 1e-20, floor=2.0)["verdict"], "pass")
        self.assertEqual(contract.check(1e-12, 1e-20, floor=2.0)["verdict"], "fail")

    def test_cmdstan_arm_never_requires_beating_cmdstan(self):
        t = 1.0
        y = 1.0 + 1e-10
        self.assertEqual(contract.check(y, t)["verdict"], "fail")
        self.assertEqual(contract.check(y, t, cmdstan=1.0 - 2e-10)["verdict"], "cmdstan")
        self.assertEqual(contract.check(y, t, cmdstan=1.0 + 1e-11)["verdict"], "fail")

    def test_kappa_above_the_cap_needs_an_exception(self):
        t = 1.0
        A = 1e7  # kappa 1e7 > 2^19
        y = 1.0 + 10 * U * A
        r = contract.check(y, t, A=A)
        self.assertTrue(r["capped"])
        self.assertEqual(r["verdict"], "ill_conditioned")
        self.assertEqual(contract.check(1.0 + 100 * U * A, t, A=A)["verdict"], "fail")

    def test_exact_zero_without_sensitivity_counts_subnormals(self):
        self.assertEqual(contract.check(0.0, 0.0)["verdict"], "pass")
        self.assertEqual(contract.check(5e-324 * 3, 0.0)["verdict"], "pass")
        self.assertEqual(contract.check(1e-300, 0.0)["verdict"], "fail")

    def test_non_finite_values_must_match_in_class(self):
        self.assertEqual(contract.check(math.nan, "nan")["verdict"], "pass")
        self.assertEqual(contract.check(-math.inf, "-inf")["verdict"], "pass")
        self.assertEqual(contract.check(math.inf, "-inf")["verdict"], "fail")
        self.assertEqual(contract.check(1.0, "nan")["verdict"], "fail")

    def test_reference_is_read_exactly_from_80_digit_text(self):
        t = "0.1000000000000000000000000000000000000000000000000000000001"
        self.assertEqual(contract.to_fraction(t), Fraction(1, 10) + Fraction(1, 10 ** 58))
        r = contract.check(0.1, t)
        self.assertEqual(r["err"], float(abs(Fraction(0.1) - contract.to_fraction(t))))

    def test_a_value_within_10_ulp_of_cmdstan_passes(self):
        # CmdStan is 24 ULP from t, outside K U S (19.5 ULP at t = 1000), and
        # y is 8 ULP from CmdStan: 32 ULP from t. The second clause accepts y.
        t = 1000.0
        ulp = math.ulp(t)
        c = t + 24 * ulp
        self.assertGreater(abs(c - t), contract.K * U * t)
        y = c + 8 * ulp
        self.assertEqual(contract.check(y, t)["verdict"], "fail")
        r = contract.check(y, t, cmdstan=c)
        self.assertEqual(r["verdict"], "cmdstan")
        self.assertEqual(r["reason"], "cmdstan_ulps")
        # The edge: 10 ULP from CmdStan, away from t, passes; 11 does not.
        self.assertEqual(contract.check(c + 10 * ulp, t, cmdstan=c)["verdict"], "cmdstan")
        self.assertEqual(contract.check(c + 11 * ulp, t, cmdstan=c)["verdict"], "fail")
        # Toward t the value is inside the first clause already.
        self.assertEqual(contract.check(c - 10 * ulp, t, cmdstan=c)["verdict"], "pass")
        # The same for a value that goes through a method (a solver's error).
        self.assertEqual(contract.check(y, t, cmdstan=c, method=True)["verdict"], "cmdstan")
        # The window is in ULPs of c, so it scales with c.
        u1 = math.ulp(1.0)
        c1 = 1.0 + 40 * u1
        self.assertEqual(contract.check(c1 + 10 * u1, 1.0, cmdstan=c1)["verdict"], "cmdstan")
        self.assertEqual(contract.check(c1 + 11 * u1, 1.0, cmdstan=c1)["verdict"], "fail")

    def test_nesting_does_not_apply_without_a_finite_cmdstan_value(self):
        t = 1000.0
        ulp = math.ulp(t)
        y = t + 32 * ulp
        for c in (None, math.nan, math.inf):
            self.assertEqual(contract.check(y, t, cmdstan=c)["verdict"], "fail")

    def test_infinite_condition_scale_cannot_make_a_failure_ill_conditioned(self):
        t = 1.0
        y = 1.0 + 1e-3
        self.assertEqual(contract.check(y, t, A=1e7)["verdict"], "fail")  # 1e-3 > 20 U 1e7
        for A in (math.inf, math.nan):
            r = contract.check(y, t, A=A)
            self.assertEqual(r["verdict"], "fail", A)
        # A finite A that does cover the error still reports ill_conditioned.
        self.assertEqual(contract.check(1.0 + 10 * U * 1e7, t, A=1e7)["verdict"], "ill_conditioned")

    def test_summary_takes_the_worst_verdict(self):
        cs = [contract.check(1.0, 1.0), contract.check(1.0 + 1e-10, 1.0, cmdstan=1.0 + 2e-10)]
        s = contract.summarize(cs)
        self.assertEqual(s["worst"], "cmdstan")
        self.assertEqual(s["counts"], {"pass": 1, "cmdstan": 1})


class ConditionScale(unittest.TestCase):
    def test_term_scale_is_the_sum_of_magnitudes(self):
        self.assertEqual(contract.term_scale([1.0, -2.0, 3.5]), 6.5)

    def test_term_derivative_scale(self):
        h = 1e-3
        self.assertAlmostEqual(contract.term_derivative_scale([1.0, 2.0], [0.0, 2.004], h),
                               (1.0 + 0.004) / (2 * h))
        self.assertIsNone(contract.term_derivative_scale([1.0], [1.0, 2.0], h))

    def test_nudge_moves_each_coordinate_one_ulp(self):
        theta = [0.25, -3.0, 0.0, 1e-300]
        nudged = contract.nudge(theta, "seed")
        for x, y in zip(theta, nudged):
            if x == 0.0:
                self.assertEqual(abs(y), U)
            else:
                self.assertIn(y, (math.nextafter(x, math.inf), math.nextafter(x, -math.inf)))
        self.assertEqual(nudged, contract.nudge(theta, "seed"))

    def test_nudge_scale(self):
        self.assertEqual(contract.nudge_scale(1.0, [1.0 + 4 * U, 1.0 - 2 * U]), 4.0)


class Points(unittest.TestCase):
    # stanli_check's eval_point (tools/check_protocol.hpp), printed by C++ with
    # %.17g and built with -ffp-contract=off as CMakeLists.txt builds stanli.
    # (With contraction, clang fuses -1.5 + 3.0 * u into an FMA and variant 3
    # moves by an ULP.)
    CPP = {(3, 0): "1.1499324246409279", (3, 1): "0.19968472551684258",
           (3, 7): "-0.33051075482618542", (3, 1000): "-0.7954683522899364",
           (4, 0): "0.80664864657091406", (4, 2): "0.57295178735846353",
           (4, 1000): "0.28787510605601696"}

    def test_variants_3_and_4_match_stanli_check(self):
        for (variant, i), text in self.CPP.items():
            self.assertEqual(contract.point_value(i, variant), float(text), (variant, i))

    def test_recorded_points_are_unchanged(self):
        self.assertEqual(contract.point_value(4, 0), 0.1 + 0.05 * 4 - 0.15 * 1)
        self.assertEqual(contract.point_value(3, 1), 0.02)
        self.assertEqual(contract.point_value(9, 2), 0.0)

    def test_profiles(self):
        self.assertEqual(contract.profile_points("0,1,2"), ["0", "1", "2"])
        self.assertEqual(contract.profile_points("default"), ["0", "1", "2"])
        self.assertEqual(contract.profile_points("extended"), ["0", "1", "2", "3", "4"])
        allp = contract.profile_points("all")
        self.assertIn("near0", allp)
        self.assertIn("tail8", allp)
        self.assertEqual(len(allp), len(set(allp)))

    def test_near_mode_points_are_seeded_and_close_to_the_center(self):
        center = [0.5, -1.0, 2.0]
        a = contract.theta_of("near0", 3, center, "m")
        self.assertEqual(a, contract.theta_of("near0", 3, center, "m"))
        self.assertNotEqual(a, contract.theta_of("near1", 3, center, "m"))
        for x, c in zip(a, center):
            self.assertAlmostEqual(abs(x - c), contract.NEAR_DELTA, places=12)
        with self.assertRaises(ValueError):
            contract.theta_of("near0", 4, center, "m")
        self.assertEqual([abs(x) for x in contract.theta_of("near2", 2, None, "m")],
                         [contract.NEAR_DELTA] * 2)

    def test_tail_points_reach_their_scale(self):
        t = contract.theta_of("tail8", 2000)
        self.assertLessEqual(max(abs(x) for x in t), 8.0)
        self.assertGreater(max(abs(x) for x in t), 7.5)

    def test_coordinate_sample_is_seeded_and_distinct(self):
        s = contract.coordinate_sample("m", "0", 1000, 25)
        self.assertEqual(s, contract.coordinate_sample("m", "0", 1000, 25))
        self.assertEqual(len(set(s)), 25)
        self.assertEqual(contract.coordinate_sample("m", "0", 5, 25), [0, 1, 2, 3, 4])


class _Quadratic:
    """A stand-in for Interp: log density sum_i c_i x_i^2 / 2 + x_0 x_1,
    with one recorded term per summand."""

    def __init__(self, c):
        self.c = c
        self.terms = None

    def logp(self, theta, record=False):
        terms = [ci * x * x / 2 for ci, x in zip(self.c, theta)] + [theta[0] * theta[1]]
        self.terms = terms if record else None
        return mp.fsum(terms)

    def grad(self, theta):
        g = [ci * x for ci, x in zip(self.c, theta)]
        g[0] += theta[1]
        g[1] += theta[0]
        return g


@unittest.skipUnless(HAVE_MP, "mpmath is not installed")
class Gradients(unittest.TestCase):
    def setUp(self):
        self._dps = mp.dps
        mp.dps = 50

    def tearDown(self):
        mp.dps = self._dps

    def test_full_gradient_and_its_condition_scale(self):
        it = _Quadratic([mpf(1), mpf(-3), mpf("0.5")])
        theta = [mpf("0.3"), mpf("-1.2"), mpf(2)]
        h = mpf(10) ** -16
        got = contract.fd_gradient(it, theta, h, [0, 1, 2])
        want = it.grad(theta)
        for j in range(3):
            self.assertLess(abs(got[j][0] - want[j]), mpf(10) ** -25)
            self.assertGreaterEqual(got[j][1] + 1e-12, abs(float(want[j])))
        # d/dx0: |c0 x0| + |x1| = 0.3 + 1.2
        self.assertAlmostEqual(got[0][1], 1.5, places=12)

    def test_parallel_evaluation_matches_serial(self):
        it = _Quadratic([mpf(2), mpf(1)])
        theta = [mpf("0.7"), mpf("0.1")]
        h = mpf(10) ** -16
        serial = contract.fd_gradient(it, theta, h, [0, 1], jobs=1)
        forked = contract.fd_gradient(it, theta, h, [0, 1], jobs=2)
        self.assertEqual({k: mp.nstr(v[0], 40) for k, v in serial.items()},
                         {k: mp.nstr(v[0], 40) for k, v in forked.items()})

    def test_directional_derivative_is_the_projection(self):
        it = _Quadratic([mpf(1), mpf(4), mpf(-2), mpf(3)])
        theta = [mpf("0.1"), mpf("0.2"), mpf("-0.3"), mpf("0.4")]
        v = [0.5, -0.5, 0.5, 0.5]
        (D, A), = contract.directional(it, theta, mpf(10) ** -16, [v])
        g = it.grad(theta)
        self.assertLess(abs(D - mp.fsum(gi * mpf(vi) for gi, vi in zip(g, v))), mpf(10) ** -25)
        self.assertGreaterEqual(A + 1e-12, abs(float(D)))


@unittest.skipUnless(HAVE_MP, "mpmath is not installed")
class Functions(unittest.TestCase):
    def setUp(self):
        self._dps = mp.dps
        mp.dps = 60

    def tearDown(self):
        mp.dps = self._dps

    def close(self, a, b, tol=None):
        # The default is computed here: a default argument runs when the class
        # is defined, which raises NameError when mpmath is missing.
        if tol is None:
            tol = mpf(10) ** -50
        self.assertLess(abs(a - b), tol, (a, b))

    def test_csr_matrix_times_vector(self):
        # [[1, 0, 2], [0, 0, 3]] in CSR with 1-based indices.
        got = mpextra.csr_matrix_times_vector(2, 3, Vec([mpf(1), mpf(2), mpf(3)]), [1, 3, 3],
                                              [1, 3, 4], Vec([mpf(5), mpf(7), mpf("0.25")]))
        self.assertEqual([float(x) for x in got], [5.5, 0.75])

    def _qr_case(self, rows):
        A = Mat([[mpf(x) for x in r] for r in rows])
        Q, R = mpextra.qr_thin_Q(A), mpextra.qr_thin_R(A)
        k = min(len(rows), len(rows[0]))
        self.assertEqual((len(Q), len(Q[0]), len(R), len(R[0])),
                         (len(rows), k, k, len(rows[0])))
        QR = mpvals.matmul(Q, R)
        for i in range(len(rows)):
            for j in range(len(rows[0])):
                self.close(QR[i][j], A[i][j])
        QtQ = mpvals.matmul(mpvals.transpose(Q), Q)
        for i in range(k):
            self.assertGreater(R[i][i], 0)
            for j in range(k):
                self.close(QtQ[i][j], mpf(int(i == j)))
            for j in range(i):
                self.assertEqual(R[i][j], 0)
        return Q, R

    def test_qr_thin_against_ground_truth(self):
        _, R = self._qr_case([[3, 1], [4, 2], [0, 5]])
        # R[0][0] is the norm of the first column, made non-negative as Stan does.
        self.close(R[0][0], mpf(5))
        self.close(R[0][1], (3 * 1 + 4 * 2) / mpf(5))
        self._qr_case([[-2, 1, 0], [1, 3, 1]])  # more columns than rows
        self._qr_case([[-1, 0], [0, -2]])  # negative diagonal flips

    def test_qr_r_pads_and_qr_q_refuses_a_non_unique_completion(self):
        R = mpextra.qr_R(Mat([[mpf(3)], [mpf(4)]]))
        self.assertEqual([[float(x) for x in r] for r in R], [[5.0], [0.0]])
        with self.assertRaises(mpvals.Unsupported):
            mpextra.qr_Q(Mat([[mpf(3)], [mpf(4)]]))

    def test_rows_dot_product_and_vector_quad_form(self):
        a = Mat([[mpf(1), mpf(2)], [mpf(3), mpf(4)]])
        self.assertEqual([float(x) for x in mpextra.rows_dot_product(a, a)], [5.0, 25.0])
        self.assertEqual([float(x) for x in mpextra.columns_dot_product(a, a)], [10.0, 20.0])
        self.assertEqual(float(mpextra.quad_form(a, Vec([mpf(1), mpf(-1)]))), 0.0)

    def test_unit_vector_transform(self):
        x, j = mptrans.unit_vector([mpf(3), mpf(4)])
        self.assertEqual([float(e) for e in x], [0.6, 0.8])
        self.assertEqual(float(j), -12.5)
        with self.assertRaises(mpvals.StanReject):
            mptrans.unit_vector([mpf(0), mpf(0)])

    def test_vectorized_cdf_is_a_product(self):
        y = Vec([mpf(0), mpf(1)])
        got = mpextra.CDFS["normal_cdf"](y, mpf(0), mpf(1))
        self.close(got, mpf("0.5") * mp.ncdf(1))
        g = mpextra.CDFS["gumbel_lcdf"](mpf(1), mpf(0), mpf(2))
        self.close(g, -mp.exp(mpf(-1) / 2))

    def test_wiener_series_each_equal_the_other(self):
        # Below x = 1 the code sums the small-time series, above it the
        # large-time one; each must equal a direct sum of the other.
        w = mpf("0.62")
        x = mpf("0.73")
        large = mp.pi * mp.nsum(lambda k: k * mp.exp(-(k * k) * mp.pi ** 2 * x / 2)
                                * mp.sin(k * mp.pi * w), [1, mp.inf])
        self.close(mpextra.wiener_first_passage(x, w), large, mpf(10) ** -45)
        x = mpf("1.7")
        small = mp.nsum(lambda k: (w + 2 * k) * mp.exp(-(w + 2 * k) ** 2 / (2 * x)),
                        [-mp.inf, mp.inf]) / mp.sqrt(2 * mp.pi * x ** 3)
        self.close(mpextra.wiener_first_passage(x, w), small, mpf(10) ** -45)

    def test_wiener_density_is_a_probability(self):
        mp.dps = 20
        # With no drift the upper boundary is hit with probability beta.
        beta = mpf("0.35")

        def dens(t):
            if t <= mpf("1e-9"):
                return mpf(0)
            return mp.exp(mpextra.wiener([t, mpf("1.3"), mpf("1e-9"), beta, mpf(0)],
                                         [True] * 5, False))
        p = mp.quad(dens, [0, 0.5, 2, mp.inf])
        self.assertLess(abs(p - beta), mpf(10) ** -12)
        with self.assertRaises(mpvals.StanReject):
            mpextra.wiener([mpf("0.1"), mpf(1), mpf("0.2"), beta, mpf(0)], [True] * 5, False)

    def test_newton_finds_the_root_to_working_precision(self):
        def f(x):
            return [x[0] * x[0] - 2, x[1] - mp.exp(x[0])]
        root = mpsolve.newton(f, [mpf(1), mpf(0)])
        self.close(root[0], mp.sqrt(2), mpf(10) ** -55)
        self.close(root[1], mp.exp(mp.sqrt(2)), mpf(10) ** -54)
        with self.assertRaises(mpvals.StanReject):
            mpsolve.newton(lambda x: [x[0] * x[0] + 1], [mpf(1)])


@unittest.skipUnless(HAVE_MP, "mpmath is not installed")
class OdeCheck(unittest.TestCase):
    """check_ode compares mp.odefun with a Dormand-Prince integrator: a
    smooth right-hand side passes, and a kink, which makes the Taylor series
    silently wrong, is refused."""

    def setUp(self):
        self._dps = mp.dps
        mp.dps = 40

    def tearDown(self):
        mp.dps = self._dps

    def solve(self, F, ts):
        sol = mp.odefun(F, 0, [mpf(1)])
        return [list(sol(t)) for t in ts]

    def test_smooth_right_hand_side_passes(self):
        import mpinterp
        ts = [mpf(1), mpf(2)]
        F = lambda t, y: [-y[0]]  # noqa: E731
        ys = self.solve(F, ts)
        mpinterp.check_ode(F, 0, [1], ts, ys)
        self.assertLess(abs(ys[1][0] - mp.exp(-2)), mpf(10) ** -30)

    def test_kink_is_refused(self):
        import mpinterp
        ts = [mpf(1)]
        F = lambda t, y: [abs(t - mpf("0.3")) * y[0]]  # noqa: E731
        with self.assertRaises(mpvals.Unsupported):
            mpinterp.check_ode(F, 0, [1], ts, self.solve(F, ts))
        # y(1) = exp(0.3^2/2 + 0.7^2/2); the integrator with error control
        # finds it, and the Taylor series misses it by about 4%.
        exact = mp.exp(mpf("0.3") ** 2 / 2 + mpf("0.7") ** 2 / 2)
        y = mpinterp.dormand_prince(F, 0, [mpf(1)], ts, mpinterp.ODE_CHECK_STEP_TOL, mpf(1))
        self.assertLess(abs(y[0][0] - exact), mpf(10) ** -14)


@unittest.skipUnless(HAVE_NP, "numpy is not installed")
class DenseProduct(unittest.TestCase):
    """mpdense.product is the exact product rounded once; it must equal the
    mp.fsum of mpf products whenever both round the same exact value."""

    def setUp(self):
        self._dps = mp.dps
        mp.dps = 80
        self._min = mpdense.FAST_MIN
        mpdense.FAST_MIN = 1

    def tearDown(self):
        mp.dps = self._dps
        mpdense.FAST_MIN = self._min

    def naive(self, A, B):
        with mock.patch.dict(os.environ, {"STANLI_HP_DENSE": "0"}):
            return mpvals.matmul(A, B)

    def exact(self, A, B):
        out = []
        for r in A:
            out.append([sum((contract.to_fraction(a) * contract.to_fraction(b[j])
                             for a, b in zip(r, B)), Fraction(0)) for j in range(len(B[0]))])
        return out

    def assert_rounded_exact(self, got, A, B):
        ex = self.exact(A, B)
        for gr, er in zip(got, ex):
            for g, e in zip(gr, er):
                err = abs(contract.to_fraction(g) - e)
                self.assertLessEqual(err, abs(e) * Fraction(2) ** (1 - mp.prec))

    def rand_mat(self, rng, r, c, kind):
        def one():
            if kind == "double":
                return mpf(rng.choice([0.0, rng.uniform(-3, 3), rng.randint(-255, 255) * 1.0]))
            x = mpf(rng.uniform(-1, 1)) + mpf(rng.uniform(-1, 1)) * mpf(10) ** -30
            return x * mpf(2) ** rng.randint(-60, 60) if rng.random() < 0.2 else x
        return Mat([[one() for _ in range(c)] for _ in range(r)])

    def test_matches_the_exact_product_and_the_mpmath_path(self):
        rng = random.Random(7)
        for kind_a, kind_b in (("double", "mp"), ("mp", "mp"), ("double", "double")):
            A = self.rand_mat(rng, 9, 13, kind_a)
            B = self.rand_mat(rng, 13, 5, kind_b)
            fast = mpdense.product(A, B)
            self.assertIsNotNone(fast)
            self.assert_rounded_exact(fast, A, B)
            slow = self.naive(A, B)
            for fr, sr in zip(fast, slow):
                for f, s in zip(fr, sr):
                    self.assertLessEqual(abs(f - s), abs(s) * mpf(2) ** (4 - mp.prec) + mpf(10) ** -300)

    def test_dmat_times_mat_and_vector(self):
        rng = random.Random(3)
        arr = mpdense.np.array([[rng.randint(0, 255) for _ in range(20)] for _ in range(30)],
                               dtype=float)
        D = mpdense.DMat(arr)
        B = self.rand_mat(rng, 20, 4, "mp")
        self.assert_rounded_exact(mpdense.product(D, B), D.materialize(), B)
        v = Vec([mpf(rng.uniform(-1, 1)) for _ in range(20)])
        got = mpvals.matmul(D, v)
        self.assertIsInstance(got, Vec)
        self.assert_rounded_exact([[g] for g in got], D.materialize(), [[e] for e in v])

    def dmat_case(self, arr, expect_fast):
        """The product of DMat(arr) with an mp matrix and with a DMat, and
        whether the float64 limb path took the rows (True) or fell back
        to the exponents one by one (False)."""
        rng = random.Random(11)
        D = mpdense.DMat(mpdense.np.array(arr, dtype=float))
        self.assertEqual(mpdense._limbs_of_doubles(D.a, 16) is not None, expect_fast)
        B = self.rand_mat(rng, len(arr[0]), 3, "mp")
        self.assert_rounded_exact(mpdense.product(D, B), D.materialize(), B)
        E = mpdense.DMat(mpdense.np.array(arr, dtype=float).T.copy())
        self.assert_rounded_exact(mpdense.product(D, E), D.materialize(), E.materialize())

    def test_dmat_of_doubles_with_several_limbs(self):
        # Rows of 40-bit integers times powers of two within one row span
        # 53 bits or fewer, so the limb path splits each into several limbs.
        rng = random.Random(5)
        arr = [[rng.randint(-2 ** 40, 2 ** 40) * 2.0 ** rng.randint(-12, 0) for _ in range(17)]
               for _ in range(12)]
        self.dmat_case(arr, True)

    def test_dmat_of_arbitrary_doubles_falls_back(self):
        # Full 53-bit mantissas at different exponents span more than 53
        # bits in a row, and 1e-30 beside 1 spans about 100.
        rng = random.Random(6)
        arr = [[rng.uniform(-3, 3) * 10.0 ** rng.randint(-5, 5) for _ in range(15)]
               for _ in range(10)]
        self.dmat_case(arr, False)
        self.dmat_case([[1.0, 1e-30, -1.0], [0.0, 3.0, 1e-30]], False)

    def test_cancellation_to_zero_is_exact(self):
        A = Mat([[mpf(1), mpf(1)]])
        B = Mat([[mpf("0.1")], [-mpf("0.1")]])
        self.assertEqual(mpdense.product(A, B)[0][0], 0)

    def test_falls_back_on_non_finite_entries(self):
        A = Mat([[mpf(1), mpf("inf")]])
        B = Mat([[mpf(1)], [mpf(2)]])
        self.assertIsNone(mpdense.product(A, B))

    def test_dmat_reads_like_a_mat(self):
        arr = mpdense.np.arange(12.0).reshape(3, 4)
        D = mpdense.DMat(arr)
        self.assertIsInstance(D, Mat)
        self.assertEqual((len(D), mpvals.mat_cols(D)), (3, 4))
        self.assertEqual([float(x) for x in D[1]], [4.0, 5.0, 6.0, 7.0])
        self.assertEqual([float(x) for x in mpvals.flat(D)][:4], [0.0, 4.0, 8.0, 1.0])
        self.assertIs(mpvals.copy(D), D)
        self.assertEqual(float(mpvals.transpose(D)[3][2]), 11.0)
        doubled = mpvals.map1(lambda x: 2 * x, D)
        self.assertNotIsInstance(doubled, mpdense.DMat)
        self.assertEqual(float(doubled[2][3]), 22.0)
        import mpinterp
        self.assertEqual(float(mpinterp.get_idx(D, [("S", 2), ("S", 3)])), 6.0)
        self.assertEqual([float(x) for x in mpinterp.get_idx(D, [("S", 3)])], [8.0, 9.0, 10.0, 11.0])
        m = mpinterp.set_idx(D, [("S", 1), ("S", 1)], mpf(-1))
        self.assertNotIsInstance(m, mpdense.DMat)
        self.assertEqual(float(m[0][0]), -1.0)
        self.assertEqual(float(D.entry(0, 0)), 0.0)


@unittest.skipUnless(HAVE_MP, "mpmath is not installed")
class Interpreter(unittest.TestCase):
    """Small models through stanc and the interpreter."""

    def interp(self, code, data=None):
        from common import compile_mir
        from mpinterp import Interp
        d = pathlib.Path(tempfile.mkdtemp())
        (d / "m.stan").write_text(code)
        mp.dps = 50
        return Interp(compile_mir(d / "m.stan"), data or {})

    def tearDown(self):
        mp.dps = 15

    def test_terms_sum_to_the_target(self):
        it = self.interp("""
data { int N; vector[N] y; }
parameters { real mu; real<lower=0> sigma; }
model { y ~ normal(mu, sigma); mu ~ normal(0, 10); target += -sigma; }
""", {"N": 4, "y": [1.0, -2.0, 0.5, 3.0]})
        theta = [mpf("0.2"), mpf("-0.1")]
        lp = it.logp(theta, record=True)
        self.assertLess(abs(mp.fsum(it.terms) - lp), mpf(10) ** -45)
        # Four normal terms for y, one for mu, one increment and one Jacobian.
        self.assertGreaterEqual(len(it.terms), 6)
        self.assertGreaterEqual(contract.term_scale(it.terms), abs(float(lp)))

    def test_int_valued_call_on_an_empty_array_stays_an_int(self):
        it = self.interp("""
data { array[0] int e; }
transformed data { int n = sum(e); }
parameters { vector[n + 1] x; }
model { x ~ std_normal(); }
""", {"e": []})
        self.assertEqual(it.nparams(), 1)

    def test_algebra_solver_and_integrate_1d_and_ode(self):
        it = self.interp("""
functions {
  vector sys(vector x, real a) { return [x[1] * x[1] - a]'; }
  real f(real x, real xc, array[] real th, array[] real xr, array[] int xi) {
    return exp(-th[1] * x);
  }
  vector rhs(real t, vector y, real k) { return -k * y; }
}
parameters { real<lower=0> a; }
model {
  target += solve_newton(sys, [1.0]', a)[1];
  target += integrate_1d(f, 0.0, 1.0, {a}, {0.0}, {0});
  target += ode_rk45(rhs, [1.0]', 0.0, {0.5}, a)[1][1];
}
""")
        x = mpf("0.3")
        a = mp.exp(x)
        want = mp.sqrt(a) + (1 - mp.exp(-a)) / a + mp.exp(-a * mpf("0.5")) + x
        self.assertLess(abs(it.logp([x]) - want), mpf(10) ** -40)


    def test_empty_data_keeps_the_declared_shape(self):
        # CmdStan accepts [] for an array[2, 0]; indexing its first row must
        # give an empty array, not leave the reference's support.
        it = self.interp("""
data { int K; array[2, K] real x; array[2] vector[K] v; }
parameters { real mu; }
model { mu ~ normal(sum(x[1]) + sum(v[2]) + size(x), 1); }
""", {"K": 0, "x": [], "v": []})
        x = mpf("0.5")
        want = -(x - 2) ** 2 / 2  # ~ drops the constant
        self.assertLess(abs(it.logp([x]) - want), mpf(10) ** -40)

    def test_variadic_quadratures(self):
        # g uses xc where it is defined: double-exponential passes the
        # distance to the nearest limit, Gauss-Kronrod passes NaN, and the
        # integral of exp(-k x) over (-1, 1) splits at 0.
        it = self.interp("""
functions {
  real g(real x, real xc, real k) {
    return is_nan(xc) ? exp(-k * x) : exp(-k * x) + 0 * xc;
  }
  real h(real x, real xc, real k) { return is_nan(xc) ? 1.0 : 0.0; }
}
parameters { real<lower=0> k; }
model {
  target += integrate_1d_double_exponential(g, -1.0, 1.0, k);
  target += integrate_1d_double_exponential_tol(g, -1.0, 1.0, 1e-8, 0.0, 15, k);
  target += integrate_1d_gauss_kronrod(g, -1.0, 1.0, k);
  target += integrate_1d_gauss_kronrod_tol(h, 0.0, 2.0, 1e-8, 0.0, 15, k);
}
""")
        x = mpf("0.3")
        k = mp.exp(x)
        want = 3 * (mp.exp(k) - mp.exp(-k)) / k + 2 + x
        lp = it.logp([x])
        self.assertLess(abs(lp - want), mpf(10) ** -40)
        self.assertIn("integrate_1d_gauss_kronrod_tol", it.methods)


@unittest.skipUnless(HAVE_MP, "mpmath is not installed")
class ReviewFixes(unittest.TestCase):
    """The fixes that the review of the first version asked for."""

    def setUp(self):
        self._dps = mp.dps
        mp.dps = 60

    def tearDown(self):
        mp.dps = self._dps

    # -- hp_eval.gate_arm -----------------------------------------------------

    def test_nan_in_the_reference_gradient_does_not_change_the_floor(self):
        import hp_eval
        floors = []
        real = contract.check

        def spy(y, t, A=0.0, floor=0.0, cmdstan=None, method=False):
            floors.append(floor)
            return real(y, t, A, floor, cmdstan, method)
        # NaN first, where max() of the old code kept it.
        for grad in ([mpf("nan"), mpf(1), mpf(2)], [mpf(1), mpf("nan"), mpf(2)],
                     [mpf(2), mpf(1), mpf("nan")]):
            floors.clear()
            ref = {"lp": mpf(1), "A_lp": 0.0, "method": None, "grad": grad,
                   "A_grad": [0.0, 0.0, 0.0], "dirs": None, "coords": {}}
            with mock.patch.object(hp_eval.contract, "check", spy):
                out = hp_eval.gate_arm([1.0, 1.0, 1.0, 2.0], ref, None)
            self.assertEqual(floors[1:], [2.0, 2.0, 2.0], grad)
            self.assertEqual(out["lp"]["verdict"], "pass")

    def _run_model(self, code, points, seed_methods=()):
        import argparse
        import hp_eval
        from mpinterp import Interp
        d = pathlib.Path(tempfile.mkdtemp())
        (d / "m.stan").write_text(code)

        class Seeded(Interp):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.methods.update(seed_methods)
        args = argparse.Namespace(dps=40, points=points, center=None, engine_values=None,
                                  nudges=0, dps_check=False, no_grad=True, skip_stanli=True,
                                  wa=None, jobs=1)
        res = {}
        with mock.patch.object(hp_eval, "Interp", Seeded):
            hp_eval.run_model(str(d / "m.stan"), args, {}, str(d), res)
        return res

    def test_method_flags_do_not_leak_between_points(self):
        res = self._run_model("parameters { real x; } model { x ~ normal(0, 1); }",
                              ["0", "1"], seed_methods={"stale_method"})
        for pt in ("0", "1"):
            self.assertNotIn("method_error", res["points"][pt], pt)

    def test_method_flags_still_reach_the_points_that_call_the_method(self):
        res = self._run_model("""
functions { real f(real x, real xc, array[] real th, array[] real xr, array[] int xi) {
  return exp(-th[1] * x); } }
parameters { real<lower=0> a; }
model { target += integrate_1d(f, 0.0, 1.0, {a}, {0.0}, {0}); }
""", ["0", "1"], seed_methods={"stale_method"})
        for pt in ("0", "1"):
            self.assertEqual(res["points"][pt]["method_error"], ["integrate_1d"], pt)

    # -- wiener ---------------------------------------------------------------

    def test_wiener_large_time_series_is_exact_where_the_sine_vanishes(self):
        def reference(x, w):
            # Both series as fixed, long sums at twice the precision.
            with mp.workdps(160):
                x, w = mpf(x), mpf(w)
                large = mp.pi * mp.fsum(k * mp.exp(-k * k * mp.pi ** 2 * x / 2) * mp.sin(k * mp.pi * w)
                                        for k in range(1, 41))
                small = mp.fsum((w + 2 * k) * mp.exp(-(w + 2 * k) ** 2 / (2 * x))
                                for k in range(-60, 61)) / mp.sqrt(2 * mp.pi * x ** 3)
                self.assertLess(abs(large - small) / abs(large), mpf(10) ** -150)
                return large
        for w in (mpf(1) / 2, mpf(1) / 3, mpf("0.25")):
            mp.dps = 80
            got = mpextra.wiener_first_passage(mpf(1), w)
            want = reference(1, w)
            rel = abs(got - want) / abs(want)
            self.assertLess(rel, mpf(10) ** -70, (w, mp.nstr(rel, 5)))

    def test_wiener_at_w_zero_terminates(self):
        mp.dps = 40
        self.assertEqual(mpextra.wiener_first_passage(mpf(2), mpf(0)), 0)

    # -- qr and csr -----------------------------------------------------------

    def test_qr_thin_refuses_a_numerically_rank_deficient_matrix(self):
        mp.dps = 80
        # The second column is pi x the first, rounded to 80 digits, so
        # R[1][1] is about 1e-80 and not exactly 0.
        c1 = [mpf(1), mp.e, mp.sqrt(2)]
        A = Mat([[a, mp.pi * a] for a in c1])
        r22 = abs(mp.qr(mpextra.to_mp(A), mode="skinny")[1][1, 1])
        self.assertTrue(0 < r22 < mpf(10) ** -70, r22)
        for fn in (mpextra.qr_thin_Q, mpextra.qr_thin_R):
            with self.assertRaises(mpvals.Unsupported):
                fn(A)
        # A column that is small, not dependent, is still factored.
        B = Mat([[mpf(1), mpf(1)], [mpf(1), mpf(1) + mpf(2) ** -52], [mpf(0), mpf(0)]])
        R = mpextra.qr_thin_R(B)
        self.assertGreater(R[1][1], mpf(10) ** -17)
        # And so is a matrix of tiny entries: the test is relative.
        C = Mat([[mpf("1e-200"), mpf("3e-200")], [mpf("2e-200"), mpf("1e-200")]])
        self.assertGreater(mpextra.qr_thin_R(C)[1][1], 0)

    def test_csr_matrix_times_vector_rejects_bad_indices(self):
        w = Vec([mpf(1), mpf(2), mpf(3)])
        b = Vec([mpf(5), mpf(7), mpf(1)])
        ok = (2, 3, w, [1, 3, 3], [1, 3, 4], b)
        mpextra.csr_matrix_times_vector(*ok)
        bad = {
            "v below 1": (2, 3, w, [0, 3, 3], [1, 3, 4], b),
            "v above n": (2, 3, w, [1, 4, 3], [1, 3, 4], b),
            "u does not start at 1": (2, 3, w, [1, 3, 3], [2, 3, 4], b),
            "u decreases": (2, 3, w, [1, 3, 3], [1, 4, 3], b),
            "u does not end at size(w) + 1": (2, 3, w, [1, 3, 3], [1, 3, 3], b),
            "u has the wrong length": (2, 3, w, [1, 3, 3], [1, 3], b),
            "v has the wrong length": (2, 3, w, [1, 3], [1, 3, 4], b),
            "b has the wrong length": (2, 3, w, [1, 3, 3], [1, 3, 4], Vec([mpf(5)])),
        }
        for name, args in bad.items():
            with self.assertRaises(mpvals.StanReject, msg=name):
                mpextra.csr_matrix_times_vector(*args)

    # -- the solver and the ODE check -----------------------------------------

    def test_solver_checks_the_residual_before_it_accepts_a_root(self):
        x = [mpf(1)]
        self.assertEqual(mpsolve._accepted(x, mpf(0), mpf(10) ** -40), x)
        with self.assertRaises(mpvals.StanReject):
            mpsolve._accepted(x, mpf("1e-30"), mpf(10) ** -40)
        with self.assertRaises(mpvals.StanReject):
            mpsolve._accepted(x, mpf("nan"), mpf(10) ** -40)
        # A true root and a root of a large function still pass.
        root = mpsolve.newton(lambda v: [mpf(10) ** 20 * (v[0] * v[0] - 2)], [mpf(1)])
        self.assertLess(abs(root[0] - mp.sqrt(2)), mpf(10) ** -50)

    def test_ode_check_scales_each_component(self):
        import mpinterp
        # y1 stays at 1e12, y2 has a kink at 0.3 and is about 1: the Taylor
        # series is wrong in y2 by about 4%, which one scale of 1e12 would
        # accept (1e-12 * 1e12 = 1) and a scale for y2 refuses.
        F = lambda t, y: [mpf(0), abs(t - mpf("0.3")) * y[1]]  # noqa: E731
        y0 = [mpf(10) ** 12, mpf(1)]
        ts = [mpf(1)]
        mp.dps = 40
        sol = mp.odefun(F, 0, y0)
        ys = [list(sol(t)) for t in ts]
        with self.assertRaises(mpvals.Unsupported):
            mpinterp.check_ode(F, 0, y0, ts, ys)
        # A smooth system with the same two scales passes.
        G = lambda t, y: [mpf(0), -y[1]]  # noqa: E731
        sol = mp.odefun(G, 0, y0)
        mpinterp.check_ode(G, 0, y0, ts, [list(sol(t)) for t in ts])


    def test_neg_binomial_2_propto_masks_and_phi_derivative(self):
        import mpdens
        mp.dps = 50
        n = mpf(7)
        mu = mpf("3.5")
        eta = mp.log(mu)
        phi = mpf("2.25")
        h = mpf("1e-12")

        lchoose = mpdens.lchoose
        xlogy = mpdens.xlogy

        # neg_binomial_2: all 4 (ads[1], ads[2]) combinations
        full_nb = mpdens.lpdf("neg_binomial_2", [n, mu, phi], [False, True, True], False)
        shared_nb = -n * mp.log(mu + phi) + phi * (mp.log(phi) - mp.log(mu + phi))
        want_nb = {
            (False, False): mpf(0),
            (True, False): xlogy(n, mu) + shared_nb,
            (False, True): lchoose(n + phi - 1, n) + shared_nb,
            (True, True): full_nb,
        }
        for (a1, a2), want in want_nb.items():
            got = mpdens.lpdf("neg_binomial_2", [n, mu, phi], [False, a1, a2], True)
            self.assertLess(abs(got - want), mpf(10) ** -45, ("neg_binomial_2", a1, a2))
            got_full = mpdens.lpdf("neg_binomial_2", [n, mu, phi], [False, a1, a2], False)
            self.assertLess(abs(got_full - full_nb), mpf(10) ** -45)

        # Finite-difference d/d(phi) with mu data (ads[1]=False, ads[2]=True)
        dphi_propto = (
            mpdens.lpdf("neg_binomial_2", [n, mu, phi + h], [False, False, True], True)
            - mpdens.lpdf("neg_binomial_2", [n, mu, phi - h], [False, False, True], True)
        ) / (2 * h)
        dphi_full = (
            mpdens.lpdf("neg_binomial_2", [n, mu, phi + h], [False, False, True], False)
            - mpdens.lpdf("neg_binomial_2", [n, mu, phi - h], [False, False, True], False)
        ) / (2 * h)
        self.assertLess(abs(dphi_propto - dphi_full), mpf(10) ** -20)

        # neg_binomial_2_log: all 4 (ads[1], ads[2]) combinations
        full_nbl = mpdens.lpdf("neg_binomial_2_log", [n, eta, phi], [False, True, True], False)
        shared_nbl = -n * mp.log(mp.exp(eta) + phi) + phi * (mp.log(phi) - mp.log(mp.exp(eta) + phi))
        want_nbl = {
            (False, False): mpf(0),
            (True, False): n * eta + shared_nbl,
            (False, True): lchoose(n + phi - 1, n) + shared_nbl,
            (True, True): full_nbl,
        }
        for (a1, a2), want in want_nbl.items():
            got = mpdens.lpdf("neg_binomial_2_log", [n, eta, phi], [False, a1, a2], True)
            self.assertLess(abs(got - want), mpf(10) ** -45, ("neg_binomial_2_log", a1, a2))
            got_full = mpdens.lpdf("neg_binomial_2_log", [n, eta, phi], [False, a1, a2], False)
            self.assertLess(abs(got_full - full_nbl), mpf(10) ** -45)

        # Finite-difference d/d(phi) with eta data (ads[1]=False, ads[2]=True)
        dphi_log_propto = (
            mpdens.lpdf("neg_binomial_2_log", [n, eta, phi + h], [False, False, True], True)
            - mpdens.lpdf("neg_binomial_2_log", [n, eta, phi - h], [False, False, True], True)
        ) / (2 * h)
        dphi_log_full = (
            mpdens.lpdf("neg_binomial_2_log", [n, eta, phi + h], [False, False, True], False)
            - mpdens.lpdf("neg_binomial_2_log", [n, eta, phi - h], [False, False, True], False)
        ) / (2 * h)
        self.assertLess(abs(dphi_log_propto - dphi_log_full), mpf(10) ** -20)


if __name__ == "__main__":
    unittest.main()
