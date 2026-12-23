# Comparing `lp__` and numerical accuracy against CmdStan and `rstan`

When you compare `stanli` against CmdStan or `rstan` (for example in a package
test suite using `rstan::log_prob()`), two kinds of discrepancy can show up
even when `stanli` is computing the exact mathematical posterior:

1. **A fixed additive constant in `lp__` under `~` / `_lupdf` / `_lupmf`**
   (while posterior draws, gradients, and `lp__` differences between any two
   points remain identical).
2. **Numerical differences where `stanli` is more accurate than CmdStan /
   `rstan`**, especially in distribution tails — so if `stanli` disagrees with
   CmdStan, do not assume CmdStan is the ground truth without checking an
   arbitrary-precision reference.

---

## 1. Why `lp__` can differ by a constant under `~`

Stan drops data-only normalizing constants under `~` and `_lupdf` / `_lupmf`,
and keeps them under `_lpdf` / `_lpmf`:

```stan
y ~ normal(mu, sigma);                  // drops data-only constants (same posterior & gradients)
target += normal_lupdf(y | mu, sigma);  // same: drops data-only constants
target += normal_lpdf(y | mu, sigma);   // keeps every term so lp__ matches the exact log density
```

Stan Math implements `propto` with per-distribution `include_summand` guards
that are not completely uniform across all distributions. For example, Stan
Math's `lognormal_lpdf.hpp` does not guard `-0.5 * log(2 * pi)` with
`include_summand<propto>`, so CmdStan and `rstan` keep `-0.5 * log(2 * pi)` on
`y ~ lognormal(mu, sigma)` even when `propto = true`, whereas they drop it on
`y ~ normal(mu, sigma)`. `stanli` drops data-only additive constants uniformly
across densities, so each `~ lognormal(...)` prior shifts `stanli`'s `lp__` by
`+0.5 * log(2 * pi) ≈ +0.9189385` relative to CmdStan/`rstan` while leaving
gradients and posterior draws identical.

<a id="automatic-stagedata-propto-pruning"></a>

## How stanli drops data-only constants automatically

In StanLIR, densities implemented in stanli's Stan standard library
([`runtime/stdlib/`](../runtime/stdlib/)) are written as plain textbook math
with no manual `include_summand` guards. Instead, StanLIR handles `propto`
automatically during lowering:

1. **Data vs. parameter analysis** classifies every operation as data-only
   (depends only on data and constants) or parameter-dependent.
2. **Additive pruning** (`prune_additive_terms` in
   [`runtime/src/stanlir_lower_mir.cpp`](../runtime/src/stanlir_lower_mir.cpp))
   walks the additive expression trees (`Add`, `Sub`, `Neg`, `Select`, `If`,
   `For`) of any `propto = true` density call and drops pure finite data-only
   terms automatically.
3. **Checks and non-finite guards stay intact.** Domain and support checks run
   before any pruning, so invalid inputs reject identically whether `propto` is
   `true` or `false`.

For `propto = true` calls, this preserves:

- **The mathematical gradient** (verified against CmdStan within the
  floating-point tolerances documented in
  [TESTING.md](../TESTING.md#numerical-policy), rather than bit-exactness
  across platforms).
- **The mathematical `lp__` differences** between any two parameter points
  (agreeing with CmdStan up to a parameter-independent additive constant
  within those same tolerances).
- **Zero extra template instantiations** for different data/parameter argument
  splits, because pruning happens in StanLIR rather than via combinatorial C++
  template instantiations.

For `propto = false` calls (`foo_lpdf` / `foo_lpmf`), pruning is disabled and
stanli computes the exact `lp__` including all data-only normalizing constants.

Specialized C++ kernels that remain outside the Stan stdlib (such as GLMs in
[`runtime/kernels/densities.cpp`](../runtime/kernels/densities.cpp) and matrix
helpers in [`runtime/kernels/matrix_fns.cpp`](../runtime/kernels/matrix_fns.cpp))
likewise drop data-only terms when called with `propto = true`.

## 2. When `stanli` is more accurate than CmdStan / `rstan`

It is natural to treat CmdStan or `rstan` as an exact oracle when testing a
model against `stanli`, but double-precision Stan Math is not always the closer
of the two engines to the true mathematical value.

Across the corpus models scored against an 80-digit arbitrary-precision oracle
([`TESTING.md#how-accurate-each-engine-is`](../TESTING.md#how-accurate-each-engine-is)):

- **Log density:** `stanli` is closer to the 80-digit true value on **176
  models** vs CmdStan on **82** (112 tied).
- **Gradients:** `stanli` is closer on **221 models** vs CmdStan on **56** (60
  tied).
- **Generated outputs:** `stanli` is closer on **125 models** vs CmdStan on
  **16** (226 tied).

### Concrete example: `lognormal_lcdf` in the upper tail

Interval-censored likelihoods commonly evaluate:

```stan
target += log_diff_exp(
  lognormal_lcdf(7.3 | mu, sigma),
  lognormal_lcdf(5.3 | mu, sigma)
);
```

In Stan Math (`lognormal_lcdf.hpp`), `lognormal_lcdf(y | mu, sigma)` computes
`log(0.5 * erfc(-z / sqrt(2)))` for all `z = (log(y) - mu) / sigma`. When `z`
is large and positive (`z > 6`), `erfc(-z / sqrt(2)) = 2 - erfc(z / sqrt(2))`
rounds against `2.0`, quantizing `0.5 * erfc(-z / sqrt(2))` to `1 - k * 2^-53`
(or `1.0` exactly). Inside `log_diff_exp(...)`, that cancellation produces
large errors or `-Inf`.

`stanli`'s [`log_Phi_std.stanfunctions`](../runtime/stdlib/common/log_Phi_std.stanfunctions)
evaluates `log1p(-0.5 * erfc(z / sqrt(2)))` for `z > 0`, keeping full 53-bit
precision in the upper tail. Comparing the expression above against 60-digit
`mpmath` (using `stanli 0.44.1` vs `rstan 2.32.7` / Stan 2.39.0):

| `(mu, log(sigma))` | 60-digit `mpmath` | `stanli` (error) | CmdStan / `rstan` (error) |
| --- | ---: | ---: | ---: |
| `(-1.50, -0.95)` | `-36.581425296931` | `-36.581425296931` (`0.0`) | `-36.736800569677` (`-0.155`) |
| `(-1.62, -0.92)` | `-37.073885005172` | `-37.073885005172` (`0.0`) | `-36.736800569677` (`+0.337`) |
| `(-1.02, -1.83)` | `-144.103819529198` | `-144.103819529198` (`-2.8e-14`) | `-Inf` (`-Inf`) |

Notice that CmdStan/`rstan` returns the exact same quantized value
`-36.736800569677` (`log(2^-53)`) for the first two distinct points and `-Inf`
at the third, while `stanli` stays within machine precision of the true value.

## Practical guidance for parity tests

If you maintain an R or Python package and test `stanli` against CmdStan or
`rstan`:

- **Compare `log_prob()` up to an additive constant** whenever the model uses
  `~`, `_lupdf`, or `_lupmf` (fix the offset at one point and check differences
  at additional points). Models that use only `_lpdf` / `_lpmf` match directly.
- **Compare `grad_log_prob()` directly** — dropped additive constants have zero
  gradient.
- **Check an arbitrary-precision oracle if a tail value disagrees** (e.g.,
  `mpmath` in Python or `Rmpfr` in R) before assuming `stanli` is the one
  drifting.

## How it is checked

- [`tests/fixtures/propto_data_arguments.stan`](../tests/fixtures/propto_data_arguments.stan)
  and [`tests/fixtures/propto_multi_gp.stan`](../tests/fixtures/propto_multi_gp.stan)
  (generated by [`tools/gen_propto_fixtures.py`](../tools/gen_propto_fixtures.py))
  test densities under `~` across every data/parameter argument split against
  CmdStan references.
- Stdlib density and matrix test suites verify `lp__` for `propto = false`,
  non-finite rejection parity for `propto = true`, and two-point `lp__`
  differences plus gradients for `propto = true` against CmdStan within the
  documented tolerances in [`TESTING.md`](../TESTING.md#numerical-policy).
- The corpus replay verifies every model against CmdStan references within
  those tolerances, checking `lp__` directly for models without `propto` calls
  and constant-offset `lp__` agreement across all evaluated points for models
  with `propto` calls.
