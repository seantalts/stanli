# beta_lcdf and beta_lccdf partials in alpha and beta

Dated 2026-12-14, macOS arm64 (M3 Ultra), base `488c73e6c`.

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

## Open

- Large a and b near the mean: finite but up to 8e3 ULP (see Accuracy);
  an asymptotic (normal-approximation) expansion would be needed there.

- `ibetac` is now the larger part of a call on the complement side. Deriving
  the complement from the series and a log-beta would remove it, at the cost
  of about one ULP per unit of the exponent.
- Route the other `grad_reg_inc_beta` and `inc_beta_dda`/`ddb` callers after
  sweeping their ranges.
