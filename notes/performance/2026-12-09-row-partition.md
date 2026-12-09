# Row-partitioned fused GLM and its chain team (#757)

Date: 2026-12-09. Branch perf/757-row-partition on feat/stanlir-phase2
(c10f5f3b4). Diagnosis: `~/claud/stanli-lir/diag/757-autopar.md` (not in
the repository): on brms models with 10^5 rows, one `OP_FUSED_GLM_GATHER`
call is 89 to 99.8% of the gradient, and no `For` loop is left, so the
parallel unit is a row range of that kernel.

## What changed

- `runtime/include/stanli/row_kernel.hpp`: a kernel declares its rows and a
  fixed cost per row (`Kernel::row_cost`); `row_plan` cuts a call of at
  least 100 us of estimated work into chunks of about 20 us (at most 32).
  The partition depends on the call's shapes only, so draws do not depend
  on threads_per_chain. `row_for` runs the chunks on the chain's team when
  the work is at least 200 us and the chain may use more than one thread
  (threads_per_chain, capped by the P-cores shared between running chains),
  else in order on the caller.
- The fused GLM keeps lane sums per chunk and adds them in chunk order.
  With sorted groups of at least 32 rows on average it sums d * Z per group
  in the forward, so the backward is one multiply per group. The lowering
  marks sorted groups, data roles and valid integer outcomes, and keeps data
  out of a packed input that holds a parameter.
- `ParForTeam`: one claim word with a generation; the caller runs whatever
  no worker has claimed and waits only for chunks in flight; a run wakes
  only the workers it takes; a team takes fewer workers after runs in which
  they did not help (a busy machine), and probes for more later.
- `performance_cores()` counts P-cores on hybrid Intel Linux (capped by the
  CPU mask) and on Windows (highest efficiency class; not compiled here).

## Measurements

Data: `tools/gen_realistic_brms_corpus.py`, N = 10^5, 3 posterior draws per
model. Speedup = base-main / candidate. All timings under the bench lock.

Mac (M3 Ultra), load average 4 to 8 from other work; commits 16f9d285
and d5624bf5 except where noted.

| model | tpc 1 vs base-main | bench_grad, 1 process, t = 2 / 4 / 8 | 4 chains, stanli_run, tpc 2 / 4 / 6 |
|---|---:|---:|---:|
| sw_re_bern | 1.03x | 1.91 / 3.39 / 5.38x | 1.94 / 3.32 / 4.08x |
| i319_pois_re | 1.35x | 1.63 / 2.26 / 2.86x | 2.17 / 2.22 / 3.54x |
| i319_negbin_re | 1.08x | 1.89 / 3.33 / 5.31x | 2.03 / 3.82 / 4.77x |
| vb_item_bern | 1.05x | 1.96 / 3.74 / 5.98x | 2.22 / 3.81 / 4.07x |
| ss_slope_gauss | 1.21x | 2.09 / 3.23 / 4.37x | 1.98 / 2.74 / 2.82x |

The bench_grad scaling column predates the outcome flag (d5624bf5's
tpc-1 gains for pois come mostly from that flag). Shuffled rows: 1.01x,
1.22x and 1.05x at tpc 1 (sw, pois, ss). Groups of 4 and 10 rows:
1.21x and 1.04x after the 32-rows rule (0.54x and 0.61x before it).
N = 10^4 and 10^3: 0.99x to 1.26x. With 24 busy background processes,
4 chains at tpc 2 to 6 ran 1.11x to 1.24x faster than tpc 1 (before the
throttle, ss lost: 0.74x at tpc 4). Draws hashed the same for every tpc.

Linux (i9-13900K, GCC 13), e02b4f48 (on phase2b 54a0aa98), exclusive lock,
3 draws, tpc 1:

| model | N = 10^5 vs base-main | vs phase2b | N = 10^4 vs base-main | vs phase2b |
|---|---:|---:|---:|---:|
| sw_re_bern | 1.013x | 1.012x | 1.004x | 1.001x |
| i319_pois_re | 1.053x | 1.043x | 1.025x | 1.024x |
| i319_negbin_re | 1.067x | 1.065x | 1.079x | 1.070x |
| vb_item_bern | 1.031x | 1.027x | 1.009x | 1.009x |
| ss_slope_gauss | 1.138x | 1.122x | 1.032x | 1.037x |

4 chains, stanli_run wall time vs base-main at tpc 1 / 2 / 4: sw 0.96 /
1.82 / 2.05x, negbin 1.00 / 1.95 / 2.08x, ss 1.17 / 2.12 / 2.30x, pois
1.14 / 2.12 / 2.15x, vb 1.05 / 2.01 / 2.12x (tpc 4 is close to tpc 2: four
chains share 8 P-cores). With 24 busy processes: sw 1.28 / 1.79 / 1.80x,
ss 1.20 / 1.96 / 1.76x. Draw hashes were the same for every tpc.

Small corpus models (refer points; 7fe6afe0 vs phase2b 17a4d3e2,
2-3 ABBA rounds), Mac / Linux slot: sw_re_bern (N = 40) 0.95x / 0.965x,
i319_pois_re (N = 236) 1.13x / 0.96x, kidscore_momiq 1.00x / 0.92x,
eight_schools_centered 1.00x / 1.03x, ldaK5 1.00x / 0.99x. With rdtsc
around the kernel on Linux, the fused GLM of sw_re_bern costs about 110
cycles more per gradient (fwd +82, bwd +29, of about 2500); that of
i319_pois_re costs less than phase2b's. kidscore_momiq runs no changed
kernel (the same lowered program, no fused GLM), so its Linux loss is code
layout.

## Limits

- Strict mode keeps the unfused GLM and never partitions.
- A fused GLM below the threshold keeps a fixed cost of about 110 cycles
  per gradient (sw_re_bern at N = 40: 3 to 5% slower).
- Calls between 100 and 200 us of estimated work are partitioned but never
  dispatched; that band was not timed separately.
- The bits change once for calls above the threshold (chunk-order sums);
  below it they are those of base-main (checked bit for bit at N = 10^3 and
  10^4, except negbin at 10^4, whose 151 us estimate is above it).
- A For loop analysis (milestone 5 of the diagnosis) is not done; the
  unused `kParallelSafe` flag was removed.
