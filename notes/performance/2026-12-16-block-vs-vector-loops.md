# 2026-12-16 · Block loops against whole-container loops

A hierarchical Student-t model with a hand-written `t_lpdf` (a user
function: a reject when `sigma <= 0`, `lgamma` terms of the data `nu`,
`log(sigma)` and `(nu + 1) / 2 * log1p(square((y - mu) / sigma) / nu)`)
and the loop `for (n in 1:N) target += t_lpdf(y[n] | nu, mu[g[n]], sigma)`
over 5000 observations took 76 µs per gradient on the JIT. The same
likelihood written as a carried sum (`s += t_lpdf(...); target += s`)
took 42 µs. This note records
why, what changed, and how the two loop schedules compare over the
corpus. Measurements: Mac M3 Ultra (loaded, paired, 2 to 3 rounds) and
Linux x86-64 (i9-13900K, one pinned P-core, no other timing run), Release with
the JIT, `bench_grad --timed`.

## Why the plain loop was slow

The first guess was that the block engines (`plan_block_loop`, 64-lane
tiles) lose to scalar code on this body. The opposite holds: the plain
loop never reached the block engines.

- **`vectorize_loops` took the loop.** It turned the body into
  whole-container ops: a gather of `mu`, subtract, divide, square, a
  vector `log1p`, multiply and one vector `TargetAdd`. Each op has its own
  forward and backward sweep over a 5000-element temporary. The carried
  sum is not a form that `vectorize_loops` takes, so it stayed a loop,
  got the `kForBlock` bit, and AD fused its forward and backward trips.
- **Kept as a loop, AD still taped it.** `pass_hoist_loop_inv_div`
  computed `1 / sigma` inside the If arm that loop unswitching made.
  `ReverseAd::plan_fused_loops` fuses a loop only when every active
  value that it reads from outside belongs to the function body or a
  fused body, so the loop fell back to the taped schedule (61 µs JIT,
  330 µs interpreter).

## What changed

- `vectorize_loops` and the loop-table recorder leave a loop alone when
  it only adds elementwise terms to `target`, calls no kernel, inserts
  nothing, `plan_block_loop` accepts it, and no op's value or pullback
  runs as one scalar call per lane (`block_lane_call`,
  `block_pullback_lane_call`). The rule runs before AD, so it takes every
  real value as active and also refuses two shapes that would fall out of
  the blocks later: a body that reads a real value defined in an If arm
  (AD tapes the loop) and a body that reads one real container at two
  indices (the block planner refuses the two adjoint writes). Kept loops
  of those shapes ran faster on the JIT than base (41 against 45 µs, 64
  against 84 µs) but far slower in the interpreter (246 against 54 µs,
  392 against 81 µs). `PassOptions::block_loops` turns the rule off.
- `pass_hoist_loop_inv_div` puts the guard and the reciprocals in the
  outermost region where every denominator is defined, in front of the If
  that holds the loop. It no longer rewrites a quotient that feeds `exp`,
  `expm1`, `cosh` or `sinh`: those overflow near 710, and the one-ULP
  difference between `x / d` and `x * (1 / d)` turned a finite term into
  `inf` at `x = 408.42642439962145`, `d = 0.575424586962251`.
- Developer switches `STANLI_NO_VECTORIZE_LOOPS` and
  `STANLI_NO_BLOCK_LOOPS` compare the schedules over the corpus.

Student-t loop, 5000 terms, Mac median:

| form | JIT before | JIT after | interpreter before | interpreter after |
|---|---|---|---|---|
| plain loop, `target +=` | 75.6 µs | 25.2 µs | 78 µs | 41.4 µs |
| plain loop, `~` | 77.3 µs | 25.4 µs | 80.9 µs | 41.3 µs |
| carried sum | 42.5 µs | 42.5 µs | 80 µs | 80 µs |

The kept loop is faster at every length from 16 to 1024 terms too (JIT
1.6x to 2.8x).

## Why the rule refuses lane calls

A body whose op runs as one scalar call per lane in a block loses to the
whole-container form. `s2_discrete_weibull` (a `pow` whose value has a
block form but whose pullback calls `jit_binary_pullback` once per lane)
ran 19% to 25% slower as a kept loop. A body with `pow` lost 25% at 40
terms, and a two-normal mixture with a density call lost 2.6x.

## Corpus: loops vectorized or not

`STANLI_NO_VECTORIZE_LOOPS=1` against the default, Mac, 2 rounds, the 49
models whose program changes: geomean default/off 0.763. Vectorizing
loops is a large net win. It is 4.7x faster on arK and
grsm_latent_reg_irt and 2.3x to 2.7x faster on the mixtures, ldaK2,
ldaK5 and state_space_stochastic_level_stochastic_seasonal. Three models
are faster with no loop vectorized: sw_hurdle_gamma and
sw_hurdle_lognormal (1.39x; a density under a data If, inlined into a
loop that carries a vector and can reject, which no block takes),
ch12_m12_2 (1.08x) and ch11_m11_11 (1.07x).

## Corpus: blocks or one trip at a time

`STANLI_NO_BLOCK_LOOPS=1` (every loop runs one trip at a time) against
the default, the 309 models whose program changes and that evaluate at
the fixed point:

| machine | geomean default/off | median | > 10% faster blocked | > 10% slower blocked |
|---|---|---|---|---|
| Mac | 0.770 | 0.910 | 149 | 0 |
| Linux x86-64 | 0.740 | 0.923 | 142 | 0 |

No density or function family loses when blocked. The largest gains are
the regression families (radon, earnings, kidscore, ch14: 3x to 6.5x).
The worst ratios, 1.07 on ch09_m9_3 (60 µs, Mac) and 1.06 on
ch11_m11_11 (Linux), are within the noise of those runs.

## Gates

Full 404-model paired ABBA on Linux x86-64 (3 rounds): 400 models
evaluate, geomean base/new 1.002, median 1.000, none more than 10%
slower; the four models between 5% and 8% slower have unchanged
programs. The 23 models that bench_select picks (changed programs,
slower preparation, controls) are flat on the Mac too (geomean 1.002).
s2_shifted_lognormal is 2% to 3% slower on both machines: the guarded
reciprocal now sits at the top level, and AD carries its adjoint
through a cell.

## Open questions

- AD tapes a loop that reads an active value defined in an If arm
  (`plan_fused_loops`). With that relaxed, such loops could stay loops
  (a hand-written vector form takes 34 µs against 45 µs vectorized).
- A body that reads a parameter vector at two data indices
  (`mu[g[n]] - mu[h[n]]`) gives two indexed adjoint writes that the block
  planner refuses. A block form for them would let such loops stay loops.
- `pow`'s pullback has no block form; with one, bodies with `pow` could
  stay loops too.
- **Resolved (2026-12-18, `veclift`):** `loop_runs_better_in_blocks` now
  keeps loops whose stdlib density terms feed other ops (rather than only
  `TargetAdd`) when trial-inlining the density yields a block-plannable loop.
  Across all 404 corpus models, only `sw_hurdle_gamma`, `sw_hurdle_lognormal`,
  and `sw_weights` change program; under `veclift` all three speed up on both
  Linux x86-64 (1.35x, 1.11x, 1.21x) and macOS ARM64 (1.35x, 1.11x, 1.13x) as
  well as the bytecode interpreter (2.09x, 2.63x, 2.41x).
