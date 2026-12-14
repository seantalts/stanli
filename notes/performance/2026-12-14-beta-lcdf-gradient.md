# beta_lcdf and beta_lccdf partials in alpha and beta

Dated 2026-12-14, macOS arm64 (M3 Ultra), base `488c73e6c`. Revised the
same day after review: each section describes the revised version first,
and the first version (commit `a2f5db3a6`) under "First version".

## Cause

`cm_betadiscrete` (cogmod) was the one cogmod model at parity with CmdStan
(paired gradient speedup 0.997x in a fresh paired run, 1.0006x in another).
Its likelihood is two `beta_lcdf` calls per observation, 353 per gradient.
The `bench_grad --profile` breakdown of one gradient (2.04 ms) was:

| Op | Share |
| --- | --- |
| `CallKernel OP_BETA_LCDF fwd_save` | 96.5% (5.6 us per call) |
| everything else (index, mul, log_diff_exp, adjoint sweep) | 3.5% |

The kernel called Stan Math's `beta_lcdf`, and almost all of that time went to
`grad_reg_inc_beta`, the partials of I_z(a, b) in a and b. It sums
2F1(a + b, 1; a + 1; z) in log space with several exp/log calls per term,
for four partials of which `grad_reg_inc_beta` uses two (`grad_2F1<true>`
also evaluates a `hypergeometric_2F1` for the z partial). It always uses the
I side, where the ratio of terms tends to z. At z = 0.9 that is about 300 terms
(15 us); at z = 1 - 2^-53 it reaches `grad_2F1`'s limit of 1e6 terms (40 to
57 ms) and returns the unconverged sum without an error. It also evaluates
`inc_beta` a second time.

## Change

`runtime/kernels/inc_beta_grad.hpp` (`log_inc_beta_grad`) computes the
partials of log P in y, alpha and beta, where P is I_z(a, b) for `beta_lcdf`
and 1 - I_z(a, b) for `beta_lccdf`:

- the 2F1 series of Stan Math's `grad_reg_inc_beta`, summed in linear space
  (two divisions and a few multiplications per term), with a tail bound that
  stops at 2^-56 of each sum;
- on the side with the smaller estimated rounding error: the I side
  (a, b, z) or the complement 1 - I = I_{1-z}(b, a). The estimate is
  V * (sum of the magnitudes of the terms in d log V + kbar log1p(kbar/A) for
  the rounding of the series), with V that side's regularized value and
  kbar = rho/(1 - rho) the mean term index for the largest term ratio rho;
- the partials of log P directly. Where the series is of P's own side no
  regularized value enters at all; otherwise d log P = -(V/P) d log V with
  V and P from Boost's `ibeta` and `ibetac` (never 1 - I), scaled through
  logs where V/P or the product would overflow or underflow. If Boost gives
  0 or a subnormal for V or P, P's own series is used if its kbar is in
  bounds. Otherwise this step fails and the next method runs, because Boost
  can return 0 for a value far above the smallest double: at y = 0.5 and
  at y = 0.995, with a = 1e-200, b = 1e-150, `ibetac` returns 0 where 1 - I is about 1e-50.
  Only in step 3 below, with no better method left, is a subnormal V or P
  used as it is (P must be positive);
- the partial in y from the same series: dV/dx = V p / (x (1 - x) F);
- psi(p + q) - psi(q) and psi(p + q) - psi(p + 1) from
  `digamma_diff_less_log`, which takes the offset q (not p + q) and returns
  the difference less log1p(q/p). The log part is added to log x in one
  logarithm (`log_mul1p`) where |log x| >= 1/2, since near rho = 1 the two
  cancel; otherwise it is added with the exact offset. Where b + a rounds to
  b (a = 1, b = 1e16) the offset a/b is kept;
- 1 - z carried with its rounding error on the complement side, so the error
  of x^k does not grow with k.

Which method runs:

1. the series, on a side whose kbar is at most 100;
2. otherwise (both sides long: large a and b near the mean, or a large shape
   with z in a narrow band near the mean) tanh-sinh quadrature of
   d log P/da = E[log t - psi(a) + psi(a + b) | region], and likewise for b,
   with the integrand normalized at the mode and split there, its exponent
   summed as v c1 + (a-1) log1pmx(v/t0) + (b-1) log1pmx(-v/u0) so that it
   does not cancel for large a and b, and the smaller region's integral used
   (E over [0, 1] is 0) where the larger one's would cancel. Where a < 1
   at t = 0 (or b < 1 at t = 1) the first 2^-56 of the interval next to
   that end is integrated exactly as a power law (round 5). A direction of
   nodes stops only at a negligible term that is smaller than the one
   before it. It returns false if a sum does not converge in 10 halvings
   of the step or a term at the end of the node range is not negligible;
3. otherwise the series on a side whose ratio bound proves that it stops
   within 1e6 terms with its terms decaying from the first;
4. otherwise the series on a side whose terms first grow (first ratio
   A x / P1 >= 1) but provably stop within 1e6 terms once the ratio has
   fallen to (1 + x)/2. Here a non-finite partial in y does not reject the
   partials in a and b, and the result is kept only where the estimated
   rounding error, 2^-53 (|lead| + |series part|) V/P, is within 1e-9 of
   each shape partial (round 4);
5. otherwise, and at y = 0 and y = 1, Stan Math's formulas
   (`grad_reg_inc_beta` and its y partial), so the endpoints keep CmdStan's
   values, including -inf in beta at y = 1 and NaN in alpha at y = 0.

A series that does not stop within its 1e6-term limit, or partials that are
not finite (in steps 1 to 3, any of the three), count as failure of that
step, never as a result.

`beta_lcdf` and `beta_lccdf` in `runtime/kernels/densities_cdf_a.cpp` keep
Stan Math's checks, messages and values (`inc_beta`, then `log` of I or
1 - I). Where that value is -inf (I or 1 - I is 0), the partials are Stan
Math's too, so that a non-finite value keeps Stan Math's non-finite
partials: at y = 1 - 2^-53, `beta_lccdf(y | 2, 3)` is -inf because I rounds
to 1, and its partials are Stan Math's (they were finite, +1.08333 and
-36.4868, before the round 3 change below), and likewise at y = 0.5,
a = 1e-200, b = 1e-150, where 1 - I is about 1e-50 but rounds to 0. Where
only the partial in y overflows after step 4, the kernel takes Stan Math's
density over P for it. The X-list macro calls `cdf_impl::fn`, which finds
these two and Stan Math's functions for the other CDFs.

### Round 3 fixes (against `e63fd5404`)

- At y = 1e-15, a = 1, b = 1e16 every step failed and the partials were
  Stan Math's: d/d(log beta) = -10 for `beta_lcdf` (true: 4.540e-4) and
  +220254.66 for `beta_lccdf` (true: -10). The I side's first term ratio is
  5, so steps 1 and 3 do not apply, and quadrature misses the layer of
  width 1/b next to z: past |tau| = 3 the node scan stops at the first
  negligible term, before it reaches the layer, so each halving of the step
  halves the sum. (Fixing the scan is left for later.) Step 4 takes the I
  side, which stops within 75 terms. I is 1 - e^-10 there and the partials
  of log I are differences of terms about e^10 times larger, so they are
  accurate to 1.6e-12 (d alpha) and 2.6e-11 (d beta) relative, not to
  20 ULP. The `a2f5db3a6` version, whose complement series stopped
  unconverged at 1e6 terms, had d beta right only because a = 1 removes
  the series from it, and d alpha 3% off.
- Growing series are not admitted before quadrature: at y = 1e-3, a = 1,
  b = 1e4, the I side's series gives d beta to 4.9e-12 relative, quadrature
  to 1.5e-15.
- At y = 1e-310, a = b = 1, d log I/dy = 1/y overflows, and the finite
  shape partials (log y and 1) were rejected with it, whether or not y is a
  parameter. The kernel cannot tell: every argument reaches it as an
  autodiff type. Step 4 accepts them; d_y is then Stan Math's density over
  P (+inf for the CDF, -1 for the CCDF).
- `scale_by_ratio` formed d V/P through exp(log |d| + log V - log P) where
  V/P is subnormal, which loses about |log V| ULP (1.6e-13 relative at
  V = 1e-310); it now splits off the exponents with `frexp`.

On 300000 random (y, a, b) with a, b from 1e-4 to 1e16 and y from 1e-320
to 1 - 1e-16, against `e63fd5404`: every point where it gave partials gives
the same bits, except 38 subnormal results, which changed through
`scale_by_ratio`. Step 4 gives partials at 2644 points where it used Stan
Math's formulas. On 52 of those sampled at random and checked against
mpmath at 60 digits, the largest error is 1.2e-9 of the larger shape
partial (most are below 1e-10). Stan Math's errors at the same points run
from 1.3e-11 to 1.3 of the larger partial, and its partials are not finite
at 8 of them. At one point, `beta_lcdf(0.99995798 | 215486.5, 0.0104)`, the
new error (7.9e-11) is larger than Stan Math's (1.35e-11). Without the error estimate, step 4 gave partials near 1e110 at
y = 1 - 7.8e-8, a = 3.6e9, b = 0.0015, where V/P is 1e122.

`cm_betadiscrete`, paired and interleaved (e63fd5404, new, new, e63fd5404)
`bench_grad --timed`, 3 rounds of 10 points, median of the means: 182.1 us
per gradient at e63fd5404, 181.3 us now (0.995). Its gradients are the same
bits.

Not routed here, though they share Stan Math's routine: `beta_proportion_lcdf`
and `_lccdf`, `neg_binomial_lcdf` and `_lccdf`, and the `student_t` CDFs call
`grad_reg_inc_beta` with their own parameter maps, and `beta_cdf` uses
`inc_beta_dda`/`inc_beta_ddb`. Each needs its own sweep of the argument
ranges it reaches before it switches.

### Review fixes (against `a2f5db3a6`)

The first version computed dI/da and dI/db and let the caller divide by
I or 1 - I. Review found:

- (A + k)^2 in the term ratio overflowed at y = 1e-155, a = 1, b = 1e155,
  and d/(x y) in the digamma difference underflowed at y = 0.5,
  a = 1e-200, b = 1e-150. Both gave NaN, which a zero seed does not clear.
- psi(b + a) - psi(b) was formed from the rounded b + a, which drops a/b at
  a = 1, b = 1e16. That reversed the sign of d/d(log beta) of `beta_lcdf`
  (-0.418 instead of +0.582).
- At y = 0.5, a = b = 1e12, the series ran to its 1e6-term limit and
  returned the unconverged sum (-2.40e-7 instead of -5.64e-7 for
  d/dalpha `beta_lcdf`). Stan Math's `grad_reg_inc_beta` and
  `inc_beta_dda` return NaN there.
- `beta_lccdf` divided by 1 - I from `inc_beta`: -11.0716 instead of
  -11.0629 for d/dbeta at y = 0.99999, a = b = 3. With P subnormal,
  1/P and the subnormal dI/da lost bits: 1.833333313 instead of 11/6 at
  `beta_lcdf(2^-350 | 3, 1)`.

### First version

`runtime/kernels/inc_beta_grad.hpp` computes dI/da and dI/db:

- the same series in linear space: one division and a few multiplications per
  term, with a tail bound that stops at 2^-56 of each sum;
- on the side with the smaller estimated rounding error: the I side
  (a, b, z) or the complement 1 - I = I_{1-z}(b, a). The estimate is
  V * (sum of the magnitudes of the terms in d log V + kbar log1p(kbar/A) for
  the rounding of the series), with V that side's regularized value and
  kbar = rho/(1 - rho) the mean term index. A side whose terms grow
  (rho >= 1) is never taken, and at least one side always has rho < 1;
- V from Boost (`ibeta`, the value the CDF already has, or `ibetac`)
  instead of exp(p log x + q log1m x)/B(p, q), which loses about |exponent|
  ULP;
- psi(p + q) - psi(q) and psi(p + q) - psi(p + 1) from `digamma_diff`
  (recurrence up to 10, then the asymptotic series with 8 Bernoulli terms,
  written as differences), not the difference of two rounded digamma values.
  On 3000 random pairs it is within 0.7 ULP at the median and 5.9 ULP at
  worst;
- 1 - z carried with its rounding error, so the error of x^k does not grow
  with k.

At z = 0 and z = 1 it calls Stan Math's `grad_reg_inc_beta`, which runs no
series there, so the endpoints keep CmdStan's partials (including -inf in
beta at z = 1 and NaN in alpha at z = 0).

`beta_lcdf` and `beta_lccdf` in `runtime/kernels/densities_cdf_a.cpp` are Stan
Math's templates with the same checks, messages and values (`inc_beta`, then
`log`); only the alpha and beta partials changed. The X-list macro calls
`cdf_impl::fn`, which finds these two and Stan Math's functions for the other
CDFs.

Not routed here, though they share Stan Math's routine: `beta_proportion_lcdf`
and `_lccdf`, `neg_binomial_lcdf` and `_lccdf`, and the `student_t` CDFs call
`grad_reg_inc_beta` with their own parameter maps, and `beta_cdf` uses
`inc_beta_dda`/`inc_beta_ddb`. Each needs its own sweep of the argument
ranges it reaches before it switches.

## Accuracy

Reference: mpmath at 40 to 400 digits from the exact doubles, by two methods
that do not share the code's algebra: log I from the 2F1 series of DLMF
8.17.8 (the faster side, the other through log1p(-V)), differentiated
numerically at a relative step; and, for large a and b, mp.quad of
E[log t - psi(a) + psi(a + b) | region]. The two agree to the printed digits
at a = b = 1e4 and 1e12. mpmath's own `betainc` is not a usable reference
at these extremes (at y = 1e-155, a = 1, b = 1e155 it gives -0.4228 for
d log I/da, as does Stan Math; the true value is -0.6830).

The measure below is the contract's: |g - t| / (2^-53 S) with
S = max(|t_alpha|, |t_beta|, A), where A, the sum over 1-ULP nudges of y,
alpha and beta of |change in t| / 2^-53, comes from the reference. The
default tier passes at 20.

| Sweep | Stan Math max / over 20 / non-finite | first version | revised |
| --- | --- | --- | --- |
| 400 points: a, b log-uniform in [1e-3, 1e4]; y uniform, within 1e-12 of 0 or of 1 (1600 partials) | non-finite / 519 / 312 | non-finite / 62 / 264 | 10 / 0 / 0 |
| 71 points near the mean, a + b from 30 to 1e6 (284) | non-finite / 45 / 160 | 1e13 / 33 / 0 | 8.7 / 0 / 0 |
| 40 points near the mean, a + b from 1e5 to 1e9 (160) | all non-finite | 4.9e5 / 46 / 0 | 18 / 0 / 0 |
| 26 points near the mean with one shape in [0.01, 3], the other in [1e3, 1e8] (104) | 1.2e13 / 70 / 0 | 4e8 / 7 / 0 | 12 / 0 / 0 |

The fourth sweep generated 29 points; 3 were dropped because the reference
computation failed for them, so they are not checked. The partial in y was
swept separately on 542 points from the same ranges (both CDFs, 1084
partials). Its reference is the density over P (or minus the density
over 1 - I) with P from the same series, and its scale comes from the same
nudges. The revised maximum is 18.1, with none over 20 and none
non-finite.

Not swept: shapes below 1e-3, and shapes above 1e4 more than about 6
standard deviations from the mean. Only the regression points of the test
below reach there.

In the first sweep 201 partials are 0 in both the result and the
double-rounded reference (the true values underflow); the maximum is over
the rest.

Quadrature against the series, both run on every point of the near-mean
sweeps: below a + b of about 1e4 the series is as accurate; above it the
series misses the tier at up to 4.5e3 while quadrature stays within 18.
With a kbar bound of 300 instead of 100, eight partials of the second sweep
miss (by up to 50; none of the third); with the series wherever it
converges, 44 of the two sweeps (up to 4.5e3). Five
more points with one shape in [3e4, 1e6] and the other in [0.3, 3], near
the mean, where the quadrature runs, agree with the series reference to
about 1e-15.

`tests/test_densities.cpp` (`check_beta_log_cdf_partials`) checks values
against Stan Math bit for bit and partials against these
references at 28 points within 20 * 2^-53 of the larger shape partial
(and, where the beta partial matters on the log scale, within 20 * 2^-53 of
itself): every
reproduction above, both CDFs at y = 0 and y = 1 against Stan Math
(including its NaN and infinities), a symmetric pair
(beta_lcdf(0.75 | 2.5, 4) and beta_lccdf(0.25 | 4, 2.5)), the y partial at
four points, and a vector y and beta with scalar alpha under seeds 1,
-2.75 and 0 (every partial finite and equal to the seed times the scalar
kernel's). Against the first version, 38 of these checks fail.

`cm_betadiscrete`: `tools/verify_refs.py` passes at all 3 evaluation
points, worst 8.1e-14 from CmdStan's own (less accurate) gradient.

### First version

Reference: mpmath at 40 to 50 digits, inputs converted from the exact
doubles. Error of each partial as the ULP of max(|t|, 1e-3 I):

| Sweep | Stan Math p50 / p90 / p99 | New p50 / p90 / p99 |
| --- | --- | --- |
| 651 points: a, b log-uniform in [1e-3, 1e4]; z uniform, near 0 or near 1 | 8.8e3 / 6e19 / inf (ga) | 0.8 / 44 / 3.6e3 |
| | 7.4e3 / 2e20 / inf (gb) | 1.2 / 73 / 570 |

Against the default tier's first clause, |g - t| <= 20 U S with S the
larger of the two partials, Stan Math's partials miss at 771 of the 1302
(the second clause, |c - t|, always passes CmdStan's own values). The new
partials pass the contract (within max(20 U S, |c - t|), c = Stan Math's
value) at all 1302. Six partials are still more than twice max(Stan Math's
error, 20 ULP) by the relative measure, between 58 and 461 ULP. Each is the
small partial of a pair (the large one is 1e2 to 1e4 times bigger), so each
passes the contract. They come from cancellation in log1m(x) + (d F/d A)/F
when p is small, which the 2F1 form has on either side; another series
(Euler's transformation) would be needed to remove it.

An edge sweep (z in {0, 1, 1e-300, 0.5, 1 - 2^-53}; a, b in {1e-3, 0.5, 3,
200}; a, b near 1e-3; a, b from 1e3 to 1e6 near the mean) gave identical
endpoint results and no change in which inputs throw (neither version throws
for 0 < z < 1). Of its 85 points with a, b < 1e4, none is worse than twice
max(Stan Math's error, 20 ULP). Points with a or b of 1e4 to 1e6 near the
mean take the new code up to 96 us (Stan Math: 0 to 46000 us). Accuracy
there was checked only for a, b in [1e3, 1e4] (24 points, mpmath at 25
digits; larger arguments were too slow for mpmath). Where one of a, b is 5,
Stan Math's error was 12 to 1e5 ULP of the larger partial (6.9e23 at
z = 1 - 1e-6) and the new code's 0 to 456. Where both are 1e3 to 1e4 near
the mean, Stan Math returned NaN for both partials and the new code a
finite value with errors of 1 to 8e3 ULP of the larger partial (the worst at
a = b = 1e4, z = 0.4995). The series there runs about 1/(1 - rho) ~ a terms;
that is outside the 20 ULP bound, and is the open item below.

`cm_betadiscrete` reference points (gradient error against the 40-digit model
gradient; the value is unchanged):

| Point | CmdStan | New |
| --- | --- | --- |
| 0 (3 partials) | 2.5e-14, 8.5e-13, 1.7e-12 | 2.0e-14, 3.5e-14, 5.3e-14 |
| 1 | 2.6e-14, 5.5e-13, 1.1e-12 | 5.7e-14, 3.4e-14, 5.4e-14 |
| 2 | 7.9e-14, 6.1e-13, 1.1e-12 | 4.9e-15, 8.1e-15, 2.6e-14 |

The one partial that moved away (point 1, b) is within 20 U S (S >= 74, bound
1.6e-13). At the benchmark's evaluation point 2 the old gradient was 0.071
from the truth in b and the new one 0.0011. The rest is the model's own
condition: for y = k it forms log1m(I) as log_diff_exp(0, log I) with
I = 1 - 1.5e-13, where rounding I to a double already costs 7e-4 relative.

`tests/test_densities.cpp` (`check_beta_log_cdf_partials`) checks the
kernel's values against Stan Math bit for bit and its partials at 11 points
against mpmath under that bound; Stan Math's partials fail 3 of its 7
`beta_lcdf` cases (6.5, 2e12 and 6e49 times the bound).

## Speed

Paired, interleaved (base, new, first version, first version, new, base)
`bench_grad --timed` on `cm_betadiscrete`, 3 rounds of 10 points each,
mean over points: base `2bef635c1` (Stan Math) 2200.6 us per gradient,
first version 183.8 us, revised 183.0 us (12.0x faster than base). Its
calls all take the series.

The final revision (after the change to Boost's zero complement above), paired
and interleaved (base, revised, first, first, revised, base), 2 rounds,
median, us per gradient:

| Model | Base | First version | Revised | Revised / first |
| --- | --- | --- | --- | --- |
| cm_betadiscrete | 2093.71 | 172.09 | 173.27 | 1.007 |
| cm_betagate | 36.60 | 37.39 | 37.09 | 0.992 |
| epinow2_estimate_secondary | 12.67 | 12.87 | 12.75 | 0.990 |
| epinow2_estimate_infections | 35.96 | 35.38 | 35.69 | 1.009 |
| s2_zi_beta | 2.79 | 2.76 | 2.76 | 1.00 |
| hdbayes_pwe_npp | 2.38 | 2.37 | 2.39 | 1.01 |

All are within 1% of the first version. Points that need quadrature (both
sides long) now take 26 to 160 us where the first version's series took up
to 96 us and missed the tier; none of these models reaches them at its
evaluation points. `bench_grad` grew by 1056 bytes over the first version
(1808 over base).

Per call of the helper on single points (mean of 20 calls): 0.1 to 1.5 us
for the regression points that take the series, and 2.4 to 8.8 us (median
by bin) for series with kbar from 30 to 300. Quadrature takes 26 to 98 us
on the near-mean points with a + b from 1e3 to 1e9, 85 us at a = b = 1e12,
160 us at 1e16, and 12 to 140 us with one shape below 3 and the other from
3e4 to 1e6. For comparison, the first version measured Stan Math's
`grad_reg_inc_beta` at 2 to 15 us on cm_betadiscrete's points and up to
46 ms near the mean at a, b of 1e4 to 1e6.

Not rerun for the revision: the `corpus_bench.py` comparison against
CmdStan below.

### First version

Per call of the helper on the 353 (a, b, z) of the benchmark's point 2: 335 ns,
of which Boost's `ibetac` (complement side only) takes about 224 ns; the CDF's
own `inc_beta` takes 240 ns. Stan Math's `grad_reg_inc_beta` took 2 to 15 us
in the same range.

Paired, interleaved (base, new, new, base) `bench_grad --timed` on
`cm_betadiscrete`, 3 rounds: 2114 us to 180 us per gradient (11.8x).

`harnesses/corpus_bench.py --rounds 2` against CmdStan 2.40.0, same machine:

| Model | Base speedup | New speedup | Stanli ns/grad base -> new |
| --- | --- | --- | --- |
| cm_betadiscrete | 0.997x | 10.38x | 2298639 -> 221416 |
| cm_betagate | 1.585x | 1.571x | 35013 -> 35073 |
| cm_choco | 2.180x | 2.190x | 35724 -> 35949 |
| epinow2_estimate_secondary | 1.574x | 1.611x | 12721 -> 12572 |
| hdbayes_pwe_npp | 3.497x | 3.472x | 2392 -> 2401 |
| s2_zi_beta | 2.477x | 2.385x | 2566 -> 2510 |

The other models are within run-to-run noise: their CmdStan times moved by
as much as their stanli times. The preparation path is unchanged; the binaries
grew by 752 bytes.

### Round 5 fixes (against `84da4b114`)

Round 4 refused the late series at `beta_lcdf(1.1e-13 | 0.05, 1e14)`
(estimated error 2.5e-9 in d beta, measured 4.5e-10) and so left Stan
Math's beta d beta = -1.508, against +9.6708e-7. The estimate does not order
the errors: at `beta_lcdf(0.99995798 | 215486.5, 0.0104)` it was 1.6e-9
with 2.6e-9 measured. Rather than tune it, quadrature now takes all three
of these points:

- The node scan past |tau| = 3 stopped at the first negligible term. On
  [z, 1] at y = 1e-15, a = 1, b = 1e16, w has a layer of width 1/b next to
  z, and the terms before it are negligible but rising, so the scan
  stopped before the layer and each halving of the step halved the sum.
  It now stops only where the terms fall (comparing logs where both
  underflow).
- Where a < 1 at t = 0 (b < 1 at t = 1) the share of the integral within s
  of that end falls as s^a, so at a = 0.05 a term 1e-300 of the length
  from the end is still not negligible. The first
  c = 2^-56 min(length, 1/|b - 1|) next to such an end is integrated
  exactly as a power law. Results do not depend on c below that (2^-48 to
  2^-64 agree to 5e-16 on [t0, 1] at y = 0.99944, a = 767062, b = 0.0252,
  which matches the 2F1 form to 1.4e-15).
- log(1 - t0) was taken from the rounded 1 - t0. The partials in b add it
  to E[log((1 - t)/(1 - t0))], so for t0 below 1/2 the rounding of 1 - t0,
  up to 5.5e-17, is an absolute error in d beta. At t0 = 1e-15 that is 5%
  of log(1 - t0). It is now log1p(-t0).

Measured against mpmath (60 digits; the series forms of I and 1 - I, and
d log P = -(Q/P) d log Q where the complement Q is the smaller):

| point | before | after |
|---|---|---|
| `beta_lcdf(1e-15 \| 1, 1e16)` | late series, 1.6e-12 / 2.6e-11 | 4.7e-15 / 4.7e-15 |
| `beta_lcdf(1.1e-13 \| 0.05, 1e14)` | Stan Math, wrong sign in d beta | 2.7e-15 / 5.4e-15 |
| `beta_lcdf(0.99995798 \| 215486.5, 0.0104)` | Stan Math, 4.3e-11 | 2.3e-16 / 3e-16 |

(relative errors in d alpha / d beta).

Random sweep of 837 points, each as CDF and CCDF (small y with b from 1e3
to 1e17; shapes from 1e-4; b < 1 near y = 1 with a up to 1e9; generic):
109 results changed. 69 of them were checked against mpmath; on 2 more its
`hyp2f1` raised an error, and on the other 38 it did not finish. Of the
69, 26 that took Stan Math's partials or missed 1e-9 now meet it. The
largest new error is 1.95e-13, leaving out one point where the true
partials (about 1e-938) underflow and the kernel returns -0 and 0. 7 are 2
to 6 times worse than before, all at most 9.7e-14. At one of them
(y = 0.99944, a = 767062, b = 0.0252, CCDF) every interval matches the 2F1
form to 1.4e-15, and w(z)/w(t0) is about e^-416: the absolute error of its
log becomes the relative error of the partials (see Open), and the old
result was closer only because two errors cancelled. Of the 40 unchecked,
17 took Stan Math's partials before. Five of those, and the -0 point above,
are CDFs with b y from 2e3 to 5e8, where I rounds to 1 (the value is 0)
and the true shape partials underflow: the kernel now returns -0 and 0,
where Stan Math gave d alpha from 8.2 to 18.8 and d beta = -y. The other
23 changed by up to 3.3e-7 relative in d beta. With log(1 - t0) restored,
17 of them give the old bits again. The other 6 (three points, a below
0.04) took the series of step 3 before and now take quadrature; the two
agree to 1.1e-13, and at y = 9.7e-16, a = 0.039, b = 1.6e15 an earlier
mpmath run put quadrature at 6.9e-15 against 1.1e-13. An mpmath series
check at
y = 2.77e-9, a = 3.41, b = 1.8e10 gives the new d beta to 8e-15 and the
old one to 1.5e-8.

On 800 points near the mean with a and b from 300 to 1e9, 296 results
changed, by up to 2.8e-10 relative. The 30 that changed most had d beta
errors from 2.8e-11 to 2.8e-10 before and at most 6e-14 after.

Timing (`log_inc_beta_grad` alone, same flags, arm64): on the 800 points
near the mean, which all take quadrature, the node counts are the same and
the time is 43.9 ms against 44.6 ms; on the 1674 sweep inputs 27.2 to 27.4
ms for both. Computing the log of every term to decide where the terms
fall cost 7%; it is computed only where two terms in a row underflow.

## Open

- The values stay Stan Math's: log(1 - I) for `beta_lccdf` is -inf where I
  rounds to 1 even though `ibetac` is finite, and Boost's `inc_beta` is off
  by 1e-5 at a = b = 1e12, y = 0.5 (0.311 at 1e16, against 0.5). The
  partials there are right for the true function, not for that value.
- The error estimate of step 4 does not order the errors (round 5 has two
  points where it points the wrong way). Since round 5 the points that
  reached step 4 on the sweeps take quadrature, so it matters less.
- Quadrature normalizes the region that does not hold t0 at z, and the log
  of w(z)/w(t0) can be several hundred; its absolute error then becomes the
  relative error of the partials that it scales (about 5e-14 at
  z = 0.99944, a = 767062, b = 0.0252, where it is -416).
- `ibetac` is the larger part of a call on the complement side. Deriving
  the complement from the series and a log-beta would remove it, at the cost
  of about one ULP per unit of the exponent.
- Route the other `grad_reg_inc_beta` and `inc_beta_dda`/`ddb` callers after
  sweeping their ranges.
