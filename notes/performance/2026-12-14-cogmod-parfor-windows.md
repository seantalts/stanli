# cogmod and special-density models: chunk windows and two pullbacks

Date: 2026-12-14. Machine: Apple arm64 laptop. Release build with the JIT
(`-DSTANLI_ENABLE_JIT=ON`), `bench_grad --timed` at the corpus benchmark's
points (`docs/internal/artifacts/benchmark-points.json.gz`; cm_invgaussian
and cm_ddm have no reference run and use the fixed points). Baseline:
`origin/main` at d4615b577.

## Where the time went

`sample` profiles of `bench_grad` at the benchmark points, with
`STANLI_PARFOR_CHUNKS=-1` (no outlining) as a bound:

| model | main us | share in memmove, memset, `jit_bulk_add_adj`, merge | without outlining us |
| --- | ---: | --- | ---: |
| cm_invgaussian | 63.4 | about 45% | 22.8 |
| cm_rdm | 142.8 | about 25% at the default point, 8% at the benchmark points | 131.0 |
| cm_lnr | 129.1 | about 25% at the default point, 9% at the benchmark points | 117.3 |

The other models do not outline a loop, or (cm_ddm) spend 160 ms per
gradient in `wiener_lpdf`'s series, so chunking does not show.

**Root cause 1: every chunk of an outlined loop handled every row.**
`pass_outline_parfor_loops` passes each captured vector (the brms
per-observation vectors `mu`, `boundary`, ...) whole to the child program.
Each of the up to 32 chunks then zeroed, read back and returned the adjoints
of all N rows of all captures, and the parent added all of them into its
partials: for cm_invgaussian 6 x 200 doubles, eight passes over them, 32
times per gradient. The chunk-count heuristic already charged 1.5 ns per
captured active double per chunk, so it knew about this cost.

The fix gives each chunk only its own rows. A captured rank-1 vector that the
loop body reads only as `v[iv + k]`, with constant k and every such element
inside v on every trip, becomes a row window (`ParForSpec::Binding::rows`):
the child's slot holds the longest chunk plus `kmax - kmin` elements, the
child indexes it at `(iv - lo) + (k - kmin)`, and the kernel copies and
returns `trips + span` elements starting at `offset + (c_lo - lo)`. Anything
else stays whole. Every Stan-level `CheckIndex` is unchanged and still checks
the original index. The partition does not depend on the thread count, and
each element's partial is still the chunk-ordered sum of its contributions
(the dropped terms were exact zeros), so results are bit-identical across
`threads_per_chain`; `test_parfor_loops` checks tpc 1, 2, 4 and 8. The
heuristic no longer charges windows per chunk.

The work estimate that picks the chunk count is far from the measured cost
for branchy bodies: 33 ms for cm_invgaussian (whose fixed point returns early
on every row), 908 us for cm_rdm and 617 us for cm_lnr, against 23 to 130 us
measured; cm_ddm is estimated at 1.6 ms and takes 160 ms. With windows the
remaining cost per chunk is about 160 ns (cm_rdm with 2 to 30 forced chunks),
plus a fixed 4 to 5% for running the body as a separate child program.

**Root cause 2: the log1p_exp pullback of a vector went element by element
through the runtime.** brms's softplus link is `log1p_exp`, applied to whole
vectors. The JIT has a block path that computes 64 slopes per call
(`block_inv_logit`), but #835 switched it off for log1p_exp because the
interpreter's rule used Stan Math's `inv_logit` and the bits differed. Now
one function, `inv_logit_lane` (exp_normal and one division, at most 4 ULP;
Stan Math's `inv_logit` beyond |x| = 700 and for NaN), is both the block
kernel's lane and the `OP_LOG1P_EXP` table pullback. The interpreter, the JIT
callout and the JIT block path give the same bits, and the block path is on
again.

**Root cause 3: erfc's pullback was a runtime callout.** Phi, log Phi and the
ex-Gaussian density reach erfc. The JIT now computes `seed * erfc_slope(x)`
inline (ad.rs), operation for operation as optable.hpp does, with one call
to exp. `erfc_slope_from_exp` now multiplies by `-2/sqrt(pi)` instead of
negating the product. The two agree on every number, and the new form keeps
the sign of a NaN the same under every compiler, which the JIT copy relies on
(clang already folded the negation this way; GCC need not).

## Results

Two paired runs of `main` against this change, both with one thread and
the first binary alternating each round. Speedup is main / new.

At the benchmark points above (`bench_grad --timed --points-file`, 3
rounds, geometric mean over the points, median of rounds):

| model | main us | new us | speedup |
| --- | ---: | ---: | ---: |
| cm_invgaussian | 62.8 | 31.7 | 1.93 |
| cm_exgaussian | 13.0 | 10.5 | 1.24 |
| cm_gamma | 15.5 | 14.6 | 1.06 |
| cm_lnr | 133.2 | 125.6 | 1.06 |
| cm_rdm | 146.3 | 139.2 | 1.05 |
| s2_wiener | 25.0 | 23.9 | 1.03 |
| cm_lognormal | 38.1 | 36.6 | 1.03 |
| cm_geg | 26.5 | 25.5 | 1.03 |
| cm_betagate | 34.8 | 34.3 | 1.02 |

At the single evaluation point of `harnesses/ab_bench_corpus.py --rounds 3`
(the corpus protocol; the times differ from the table above because the
point differs). The models were those whose lowered program uses
LOG1P_EXP, ERFC, INV_LOGIT or PAR_FOR, the other cm_* models, and
controls. 101 were listed, 12 of them (all controls) were not reached
before the sweep stopped, and sir and dogs_log fail on `main` too (no
point with a finite density and gradient), leaving 87 timed models.

| model | main us | new us | speedup |
| --- | ---: | ---: | ---: |
| cm_invgaussian | 59.7 | 32.3 | 1.85 |
| cm_lnr | 22.5 | 15.9 | 1.42 |
| cm_rdm | 22.6 | 17.2 | 1.31 |
| cm_lba1 | 11.4 | 8.9 | 1.28 |
| cm_exgaussian | 13.1 | 10.4 | 1.26 |
| cm_lba2 | 10.7 | 8.6 | 1.25 |
| cm_gamma | 7.2 | 5.9 | 1.21 |
| cm_invgamma | 7.8 | 6.5 | 1.21 |
| cm_bisa | 6.2 | 5.1 | 1.21 |
| cm_exwald | 13.5 | 11.6 | 1.17 |
| cm_weibull | 6.8 | 5.8 | 1.17 |
| cm_invweibull | 7.0 | 6.2 | 1.14 |
| cm_loggamma | 7.1 | 6.5 | 1.09 |
| cm_lognormal | 11.2 | 10.3 | 1.08 |
| cm_lnr_bench | 70.1 | 65.8 | 1.07 |
| cm_betadiscrete | 2020 | 1901 | 1.06 |
| cm_geg | 26.7 | 25.4 | 1.05 |
| cm_logstudent | 6.6 | 6.2 | 1.05 |
| s2_wiener | 30.6 | 29.3 | 1.05 |
| cm_logweibull | 5.6 | 5.4 | 1.03 |
| cm_ddm | 17950 | 17530 | 1.02 |
| cm_choco | 35.3 | 34.6 | 1.02 |
| cm_betagate | 34.3 | 35.2 | 0.97 |

Over the 87 models the median speedup is 1.016 and the geomean is 1.041.
cm_betagate's 0.97 here and its 1.02 at the benchmark points are both
within the noise of 3 rounds. The four slowest controls (ch11_m11_9 0.90,
hmm_example 0.91, ch11_m11_10 0.92, ch13_m13_6 0.92) were rerun with 7
paired rounds and came out at 1.05, 0.98, 0.97 and 1.00, each with a range
of paired ratios that contains 1. The machine was not idle (load average
2.7 to 4.9 during both runs). Ten models changed a density or gradient
value in the last bit or two.

## Accuracy

`verify_refs.py` (418/418 within 1e-9 at all three points, IR verification
on). Comparing each model's worst scaled error with main's, no model got
worse; ctsem_ctsm_400 moved from 2.38e-14 to 2.36e-14.

## Not addressed

- cm_ddm and s2_wiener spend their time in Stan Math's `wiener_lpdf` (series
  and its var-based gradient); nothing here changes them.
- cm_geg and cm_betagate are bound by libm (`exp`, `erfc`, `lgamma`,
  digamma) and the per-element `Table` callouts for lgamma, log1p and expm1.
- The binary `log_sum_exp` and `log_diff_exp` value and pullback are still
  runtime callouts (cm_rdm makes about 5400 per gradient). Inlining erfc's
  pullback gained about 1% on cm_rdm and cm_lnr, so these are likely worth a
  few percent at most.
- The work estimate behind the chunk count counts every `If` arm and every
  nested trip. It is 100 to 1000 times off on these models in both
  directions.
