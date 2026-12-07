# 2026-12-06 · The default tier's gate and the 80-digit oracle

**Decision.** stanli's numerical contract has three tiers: strict (10 ULP
from CmdStan, in CmdStan's order), default (the gate below, against the
80-digit value) and fast (`--fast-math`). [TESTING.md](../../TESTING.md#three-tiers)
holds the contract, and `tools/hp/contract.py` makes it executable. CI still
enforces only the strict tier. A change that needs the default tier cannot
merge until the replay checks stored 80-digit values on every platform.

**Baseline.** `origin/main` at `d0b4b654`, macOS arm64 (Apple M3 Ultra, 32
cores), Python 3.9, mpmath 1.4.1 with gmpy2 2.3.2 and numpy 2.0.2. The tests
also pass with mpmath 1.3.0 alone, as CI installs it.

**Limit of this evidence.** `tools/hp` compiles MIR with `deps/stanc3/stanc`.
In this checkout that binary was built from stanc3 `1083383` while
`deps/pins.env` pins `6909f36`. For the same reason CMake refuses to
configure, so no stanli arm was built or scored here. Every number below
scores CmdStan's recorded values against the 80-digit value. Rerun with a
current stanc before taking these numbers into a ledger.

## The gate

    |y - t| <= max(k * u * S, |c - t|)    or    |y - c| <= 10 ULP of c
    S = max(|t|, min(A, 2^19 * B), F),   B = max(|t|, F),   u = 2^-53,   k = 20

`A` is the sum of the magnitudes of the target's terms (or of their
derivatives), and optionally the response to 1-ULP nudges of the point; `F`
is 0 for a log density and the largest reference entry for a gradient entry.
A value that depends on a solver, a quadrature, an ODE or `wiener_lpdf`'s
series passes within `|c - t| + k * u * S`.

## Calibration over the corpus

`hp_eval.py --skip-stanli --timeout 600` (one process for each model, 22 at
once) with the final code, over the 415 corpus models other than
`nn_rbm1bJ100` (timed separately below): 383 scored and 30 stopped.

- 25 need something that the evaluator does not have: sized tuples (8), the
  `Covariance` transform (4), `gaussian_dlm_obs` (2), and one each of
  `multi_student_t`, `multi_normal_prec`, `scaled_inv_chi_square`,
  `exponential_cdf`, `csr_extract_w`, `hmm_marginal`, `ode_adjoint_tol_ctl`,
  a 9-argument `wiener_lpdf` and a tuple projection.
- 2 are ODE models that the smoothness check refuses (below).
- 3 reach the timeout: `ctsem_ctsm_post4_100`, and the ODE models
  `examplemodels_ode_one_comp_mm` and `one_comp_mm_elim_abs`, which score
  in about 180 s with `--jobs 8`.
- 2 stop with a `ZeroDivisionError` (`hdbayes_pwe_npp`,
  `multinma_ndmm_mspline`), as they did before this change.

CmdStan rejects every point of `s2_invgaussian` and `sir`. CmdStan's own
verdicts, leaving out the values with method error:

| `k` | log density values within `k * u * S` (1,131) | points whose largest gradient ratio is within `k` (1,132) |
| --- | --- | --- |
| 10 | 80.4% | 79.7% |
| **20** | **86.7%** | **85.3%** |
| 50 | 92.3% | 90.1% |
| 100 | 94.3% | 91.9% |
| 1000 | 98.7% | 94.9% |

Of 16,004 full-gradient entries, 15,094 pass, 909 fail and 1 is
ill-conditioned. Of 420 directional and sampled-coordinate derivatives, 389
pass and 31 fail. An earlier run scored CmdStan's directional derivatives
with a floor of 0 instead of the 2-norm of CmdStan's gradient. With the floor
fixed, the gradient column at `k = 20` moved from 82.5% to 85.3%.

**Unchanged truths.** The base `tools/hp` (`d0b4b654`) and the final code
gave the same 80-digit log density, gradient and directional derivatives at
2,003 of 2,004 stored values over the 343 models that the base code ran
within 20 s. The exception is one
directional derivative of `nn_rbm1bJ10`, which differs by 2e-55 relative, in
the last printed digit: the dense path rounds the product once. Seven models
that stopped in the base code now score.

**A mismatch found.** The reference rejected every point of
`oncobayes2_blrm_exnex_sa`, which CmdStan accepts: the data write an
`array[1, 0]` as `[]`, and the reader lost the declared shape. With that
fixed, every CmdStan value of the model passes (largest ratio 1.3).

- The distribution has a heavy tail (log density p90 46, p99 7.9e6), so no
  constant `k` covers CmdStan. `k = 20` stays tied to the strict tier, and the
  `|c - t|` term covers values where CmdStan itself is far from the true
  value.
- The term scale rarely moves a verdict: 981 log density values pass with
  it and 975 with `A = 0`. Nearly every corpus log density is a sum of terms
  with one sign, so `A` is about `|t|`. CmdStan's misses come from
  cancellation inside one term (Gaussian-process covariances such as
  `examplemodels_gp_fit_multi_output` and `s2_gp_by_gr`) and from long sums
  added in order (`nn_rbm1bJ100`, 60,000 rows: 1,007 and 7,365 times
  `u * S` at points 0 and 2, every term of one sign).
- Method error is where expected. CmdStan's log density is 1.8e-7 and
  1.4e-6 relative from the exact solution in `lotka_volterra` (points 0 and
  1), 5.5e-8 in `soil_incubation` (point 0), 5e-11 to 5e-10 in
  `examplemodels_ode_one_comp_mm`, 2e-12 to 8e-12 in `one_comp_mm_elim_abs`,
  and 7e-12 to 2.8e-11 in `s2_wiener`. For the four ODE models, the Taylor
  solutions at 80 and 160 digits agree to 2e-80 at point 0, and the
  Dormand-Prince solution agrees with them to 1e-12 of the solution's scale.
  The 160-digit check agrees to 5e-82 or better for `s2_wiener` and the
  solver fixtures, and to 4e-98 for `tests/fixtures/quadrature_region.stan`.
  The second ODE solve roughly doubles the cost of each evaluation of an ODE
  model.
- An earlier run reported much larger errors for `rbioacc_odetk` (4.7e-4
  relative) and `beeguts_guts_sd` (a gradient error as large as its largest
  entry). Both models interpolate data linearly inside the right-hand side,
  and a Taylor series is wrong across a kink without warning. The reference
  now solves each ODE again with a Dormand-Prince integrator and refuses the
  model when the two differ; both are refused, and the four smooth models
  above pass the check.

**Nudges.** `--nudges 2` over the 125 models where CmdStan failed some value
(123 scored; `election88_full` reached the 900 s timeout): of 369 log
densities without method error, 149 fail with the term scale alone, and the
nudge scale turns 3 of them into passes (`GLMM_Poisson_model` point 0,
`GLM_Poisson_model` point 1, `nn_rbm1bJ10` point 2). The nudge scale is larger
than the term scale at 34 values, and its median is 0.11 of the term scale. So
`hp_eval.py` leaves nudges off by default (`--nudges 0`). A nudge measures
how the value responds to a change of the input, not the rounding of a sum,
and it costs `R` more evaluations at each point.

## nn_rbm1bJ100

Before: the interpreter held the 60,000 x 785 data matrix as mpf objects (9 GB
after 11 minutes, still in the first log density), and one log density needs
4.7e9 mpf multiply-adds, so the model never finished within its 1,800 s.

After (`mpdense.py`): the data stay a float64 array and the products are
exact limb products in BLAS, rounded once. With the final code, alone on
the machine, one log density takes 32 to 54 s, and preparation 40 s. The
whole model at 3 points with 4 directions
(`/usr/bin/time -l hp_eval.py nn_rbm1bJ100 --skip-stanli --jobs 8 --timeout 1800`)
takes **449 s** wall and 1,825 s of CPU. `time -l` reports a maximum resident
set of 12.3 GB, which is the size of one worker process, not the sum over the
8 workers: with `--jobs 8` the total is larger, up to about 8 times as much
(the workers are forked from one process, so some pages may be shared; the
total was not measured). It is more than the 9 GB that the old code held when
it was stopped.
That is within the timeout, but far from a run of a couple of minutes. CmdStan's
log density is 1,007 and 7,365 times `u * S` from the true value at points 0
and 2 (recursive summation over 60,000 rows), and its directional
derivatives all pass. At `nn_rbm1bJ10`, the fast and the
mpmath paths give the same log density in all 80 digits, at the base points
and at points moved by 1e-26.

## rstanarm fixtures

`qr_thin_R` and `qr_thin_Q` (with Stan's non-negative diagonal), the
`unit_vector` transform, `rows_dot_product`, the Gumbel CDFs, a vector
`quad_form`, `target +=` of a container, and int-valued calls on empty
arrays were missing or wrong; `csr_matrix_times_vector` was already there.
All four fixtures now score at 80 digits, and the 160-digit check agrees to
1e-81 or better:

| fixture | n | CmdStan lp ratio (points 0, 1, 2) | largest gradient ratio | time, 5 points, `--nudges 1 --jobs 8` |
| --- | --- | --- | --- | --- |
| `rstanarm_glm_gaussian` | 4 | 0.5, 0.0, 0.5 | 1.4 | 0.7 s |
| `rstanarm_glmer_bernoulli` | 71 | 3.3, 3.2, 7.5 | 0.6 | 5.0 s |
| `rstanarm_glmer_nb_count` | 25 | 0.6, 6.8, 3.0 | 4.1 | 2.2 s |
| `rstanarm_polr` | 9 | 3.8, 2.4, rejected by CmdStan | 8.6 | 0.6 s |

Every recorded CmdStan value passes the default gate.

## Large data

`tools/gen_size_sweep.py` data at 10^5 rows, `--jobs 8`, 3 points:

| model | n | one log density | whole run |
| --- | --- | --- | --- |
| `linear` | 3 | 1.6 s | 22 s |
| `logistic_glm` | 2 | 2.3 s | 21 s |
| `logistic_loop` | 4 | 5.6 s | 44 s |
| `hierarchical` | 162 | 5.3 s | 409 s (point 2 took the full gradient, 325 evaluations) |

At 10^5 rows an 80-digit log density costs seconds, so the log density and
`O(1)` directional and sampled-coordinate derivatives at the full size are
cheap. A full gradient at the full size costs `2n + 1` of them.

## Review fixes

A review of the first version (Fable 5.2, `/tmp/q1_fable_result.txt`) found
that the two tiers were not nested: `t = 1000`, `c = t * (1 + 25u)` and
`y = c + 8 ULP` failed the default gate although the strict tier accepts it,
and CmdStan is outside `k * u * S` at 13.3% of the log densities. The gate
now also passes a `y` within 10 ULP of a finite `c`. The review's other
findings were fixed as follows, each with a test in `tests/test_hp_oracle.py`:

- `A = inf` no longer turns a `fail` into `ill_conditioned`.
- The gradient floor ignores non-finite reference entries.
- `Interp.methods` is cleared at each point, so a method flag stays with its
  point.
- `wiener_first_passage` stops on `k * exp(-k^2 pi^2 x / 2)`, without the sine
  that is 0 at every even `k` for `w = 1/2` (its relative error was 1.8e-51
  at `w = 1/2` and 2.9e-32 at `w = 1/3`).
- `_qr_thin` refuses a matrix whose R diagonal is below `2^30 * eps` of the
  column's norm, and `csr_matrix_times_vector` rejects bad `u`, `v` and sizes.
- The ODE check compares each component with that component's own scale.
- The algebraic solver checks the residual before it returns a root.

Not fixed here, and still open: the stanli arm has not been scored
(blocking for a ledger); `--coord-sample` is 0 by default and samples
coordinates uniformly, which can miss the global parameters of a hierarchical
model; and `--dps-check` covers only the log density at the first point.

## Next questions

- Store the 80-digit values that the replay would need, and measure the
  size and the time of a survey that produces them.
- Rerun the calibration with stanli arms from a build whose stanc matches
  the pin.
- Parallelize the base log density of a point with its derivatives, and
  convert products to mpf faster; `tanh` on 6 million values and that
  conversion take most of the remaining time in `nn_rbm1bJ100`.
- Reverse-mode AD in the evaluator would give a full gradient in one
  evaluation and make the term scale exact; it was not attempted.
