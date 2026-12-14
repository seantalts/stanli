# 2026-12-14 · Mixture, capture-recapture and HMM models after StanLIR

Eight corpus models ran 0.55x to 0.96x as fast as the pre-StanLIR
revision 5a5af0e99: stanguide_changepoint, Mth_model, Mt_model,
normal_mixture_k, examplemodels_hmm_marginal, Mb_model, Mtbh_model and
normal_mixture. This note records what the profiles showed, what the
change on branch `perf/mixture-hmm-speedup` fixed, and the causes that
remain. The branch first also changed the AOT density kernels in
`stdlib_density.hpp`. #835 retired those kernels, and that part was
dropped when the branch was rebased onto it. The profiles, causes and
timings below were all taken on main 2bef635c and the branch on top of
it, before #835, and have not been checked again since. Measurements:
Linux x86-64 (no AVX2), Release with the JIT, `bench_grad --timed` on a
pinned P-core.

## What the profiles showed

- **Elementwise densities ran one element at a time.** A density that
  feeds a row reduction (`log_sum_exp` over mixture components, the
  capture-recapture likelihoods) used the elementwise form of the AOT
  kernels' `density_fwd_impl`. That form checked arguments with the
  scalar checks and called `element()` through a pointer for each
  element. The summed form already worked a block at a time. Since #835,
  every stdlib density reaches the runtime as MIR instead, so this path
  no longer exists.
- **Four special functions were out of line.** `special_value` and
  `special_pullback` for `log1m`, `log_sum_exp`, `log_diff_exp` and
  `multiply_log` were calls into `stanlir_interp.cpp` from the inline
  operator templates. In stanguide_changepoint these calls took 17% of
  the time.
- **The JIT called the runtime for each `log1m`.** `LOG1M` can throw,
  so the JIT lowered it, and its pullback, as a callout for each
  element. In Mb_model these callouts took about 22% of the time.

## What changed

- The four special functions are now inline templates in
  `stanlir_semantics.hpp` that call the same Stan Math functions and
  derivative rules.
- The JIT computes `log1m(x)` inline as `log1p(-x)` and keeps a cold
  callout for `x > 1`, so the error is the runtime's error. The pullback
  `t / (x - 1)` is inline.
- When a unary rule overwrites an adjoint cell, the JIT stores
  `0.0 + term`, as the interpreter does, so that a `-0.0` term stores
  `+0.0`. `test_jit_vector_log1m` checks the bits of `log1m`'s value, its
  seed and its pullback against the interpreter, `±0.0` and signed NaNs
  included.

## Causes that remain

- **stanguide_changepoint evaluates 112 × 112 Poisson terms.** The model
  selects `Select(t < s, early, late)` inside a loop. Neither arm depends
  on the loop over `s`, so the old engine evaluated 2 × 112 terms. A pass
  that moves the density through the select, or hoists both arms through
  `Concat(Select ...)`, would recover this. It is the largest remaining
  gap on that model.
- **`lgamma(y + 1)` of data runs every gradient.** The cache for the
  normalizing term of an LPMF on data (#773) lived in
  `densities_lpmf.cpp`, which #775 deleted when the generated stdlib
  families replaced it. The families did not cache it. #835 retired
  those families, and whether the MIR densities that replaced them
  cache it has not been checked. Because rate
  equals stage, this term belongs in preparation.
- **Mb_model computes both `log` and `log1m` on 840 lanes** and then
  selects one by a data mask. Splitting the lanes by the mask at
  preparation would halve that work.

## Results

These timings were taken before the rebase onto #835. They measure the
branch with the change to the elementwise AOT kernels, which this
commit no longer contains, and have not been measured again on top of
#835. They show what the whole branch gave against main 2bef635c, not
what this commit gives against the main that it is based on.

Paired ABBA gradient timings (4 rounds, `abba.py --slot`) of the branch
against main 2bef635c and against 5a5af0e99. The column "block
functions" is a first version against main that ran the families'
block functions in elementwise mode. It gave different bits from the
scalar call, so `test_tile_calls` failed, and it was dropped.

| model | vs main | vs pre | block functions, vs main |
|---|---|---|---|
| stanguide_changepoint | 1.455x | 0.863x | 1.455x |
| Mth_model | 1.163x | 0.831x | 1.325x |
| Mt_model | 1.313x | 1.020x | 1.099x |
| normal_mixture_k | 0.980x | 0.997x | 0.982x |
| examplemodels_hmm_marginal | 1.070x | 0.950x | 1.069x |
| Mb_model | 1.244x | 0.785x | 1.240x |
| Mtbh_model | 1.077x | 0.902x | 1.131x |
| normal_mixture | 1.200x | 1.199x | 1.154x |

Six of the eight models measure below 1.0x against pre-StanLIR. One of
them, normal_mixture_k at 0.997x, is flat within the noise of the
timings, so five of the eight are still slower than before StanLIR:
stanguide_changepoint, Mth_model, examplemodels_hmm_marginal, Mb_model
and Mtbh_model. On the branch, Mth_model
spent about half its time in libm `log1p` and `exp`, which each
element must call to keep the scalar bits.

normal_mixture_k (K = 5) has too few elements for the elementwise
block path, which ran only from 8 elements up and never ran in its
profile. It measures 0.98x in every timed run, and
the cause is not identified. In the timed runs it does 0.4% more
instructions per gradient and 1.8% more cycles, with no more branch,
instruction-cache or DSB misses than main. Over a fixed 2000 gradients
at one point it uses 0.4% fewer cycles than main.

Other models against main (2 rounds): Survey_model 1.295x, M0_model
1.165x, low_dim_gauss_mix_collapse 1.147x, low_dim_gauss_mix 1.099x,
Mh_model 1.039x. hmm_drive_0, hmm_example, hmm_gaussian, iohmm_reg,
ldaK2, multi_occupancy and the controls eight_schools_noncentered, arK,
diamonds and kidscore_momiq fall between 0.99x and 1.01x.

## A finding on this machine

`test_blas_determinism` fails on this Linux box in every recent build,
including base-main 0a3c404b. Pinned to a P-core (CPU 2 or 3), a child
process always prints one gradient; pinned to an E-core (CPU 16 or 20),
it always prints another, which differs in the last digits. The bits
depend on the core type that a process lands on, which fits a library
that sizes its blocks from the caches it detects at run time. That
cause has not been confirmed.
