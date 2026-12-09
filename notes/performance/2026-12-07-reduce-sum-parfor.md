# reduce_sum on a fixed ParFor partition (StanLIR M4, part 2)

Date: 2026-12-07. Machine: Apple arm64, 32 cores (24 performance, 8
efficiency). Build: `build-rel` of `feat/stanlir-m4-graph` (merge of
`origin/HEAD` f68a927b pending, uncommitted). Data:
`/tmp/q1_corpus_data/{s2,ml}_threading_N100000.json` (N = 10^5).

## What changed

- `runtime/{include/stanli,src}/stanlir_parfor.*`: the partition, a worker
  team and the ordered sum. The partition depends only on `(N, grainsize)`:
  `max(ceil(N / 4096), min(ceil(N / grainsize), 32))`, further capped by the
  work estimate (but never below the 4096-element bound) and by
  `reduce_sum_max_chunks`. The thread count is not an input, so
  `threads_per_chain = 1` runs the same chunks in order.
- Each chunk computes its gradient during the forward pass with a unit
  adjoint, as Stan Math does. Stanli adds the chunk gradients for each input
  in chunk order, and adds the partial sums pairwise in chunk order. When
  chunks throw, Stanli rethrows the error of the lowest chunk index.
- Children are constant-folded with their imported slots marked live, so
  data-only gathers and slices run once at preparation. Folded results of
  64 elements or more go into the shared blocks.
- `MirInterp` reads the size of a named value without copying it. A loop
  bound such as `num_elements(seq)` had copied the array on every trip,
  which made brms's `sequence(1, N)` cost O(N^2) during preparation.

## Root causes

- **Non-determinism:** the old chunk count was
  `min(needed, threads_per_chain)`, and one thread used the whole-slice
  lowering. So each `threads_per_chain` value summed in a different order.
- **Contention with 4 chains (0.63x):** two causes.
  1. Every evaluation of every child re-gathered and re-sliced constant
     data. Constant folding removes this work.
  2. The macOS allocator serves blocks of 32 KiB or less from per-thread
     caches. Larger blocks take a process-wide lock. A microbenchmark of 6
     allocations and frees cost 0.15 us at any thread count for small
     blocks, but 27 us with 4 threads and 177 us with 16 threads for large
     ones. Stan Math's GLM allocates one double per row on every call, so
     chunks of more than 4096 rows serialised on that lock. Because the
     bound is part of the partition, changing it later changes the draws.
- **Preparation time (1.7 to 2.2 s):** the O(N^2) size query above.

## Results (4 chains, 100 warmup + 100 draws, seed 1, under the bench lock)

| model | tpc | prep s | sample s | gradients per chain | us per gradient | draws sha256 |
|---|---|---|---|---|---|---|
| s2_threading | 1 | 0.158 | 0.790 | 2675 | 295 | 433d068a67d12951 |
| s2_threading | 2 | 0.157 | 0.428 | 2675 | 160 | 433d068a67d12951 |
| s2_threading | 4 | 0.158 | 0.246 | 2675 | 92 | 433d068a67d12951 |
| s2_threading | 8 | 0.164 | 0.206 | 2675 | 77 | 433d068a67d12951 |
| ml_threading | 1 | 0.412 | 117.47 | 176179 | 667 | 8e1bd61e47b468d9 |
| ml_threading | 2 | 0.413 | 57.67 | 176179 | 327 | 8e1bd61e47b468d9 |
| ml_threading | 4 | 0.410 | 32.92 | 176179 | 187 | 8e1bd61e47b468d9 |

`stanli_run` prints the gradient count of one chain. The chains overlap:
3.07 s of user CPU in 0.94 s of wall time for s2 at tpc = 1.

Matched baseline: the same binary and settings, with the `reduce_sum` call
replaced by a direct call of the partial sum over `1:N` (the whole-slice
lowering that tpc = 1 used before):

| model | prep s | sample s | gradients per chain | us per gradient |
|---|---|---|---|---|
| s2 direct | 0.152 | 0.710 | 2623 | 270.5 |
| s2 reduce_sum, tpc = 1 | 0.167 | 0.799 | 2675 | 298.7 |
| ml direct | 0.421 | 97.61 | 174069 | 560.8 |
| ml reduce_sum, tpc = 1 | 0.412 | 117.47 | 176179 | 667 |

So at tpc = 1 with 4 chains, the chunked graph costs about 10% more per
gradient for s2 and about 19% more for ml than the whole slice. Q1 recorded
s2 0.70 s and ml 87.32 s at tpc = 1; those runs follow a different
trajectory, so compare per gradient.

Oversubscription (30 + 30 for ml, 100 + 100 for s2): ml with 4 chains x 8
threads took 11.1 s against 9.3 s with 4 x 4; 8 x 8 (64 threads on 32 cores)
took 23.8 s with no collapse. s2 with 8 x 8 took 0.87 s against 0.80 s with
8 x 1. Draws matched across tpc in every case.

## Open: the cost at tpc = 1 with several chains

Single `rsprobe` runs (us per gradient, one compiled model, not medians):

| model | chains | chunked tpc=1 | whole slice |
|---|---|---|---|
| s2 | 1 | 269 | 256 |
| s2 | 4 | 279 | 262 |
| ml | 1 | 433 to 534 | 441 to 469 |
| ml | 4 | 638 to 645 | 441 to 447 |

With one chain the chunked graph costs about the same as the whole slice.
With 4 chains at once it costs more. What was ruled out for ml:

- system time, page faults and context switches (`getrusage`: 0.02 s sys,
  0 faults, 22 involuntary switches over 1.4 s);
- lock waits on chain threads;
- sharing one spec across chains (separate compilations are just as slow);
- a different kernel: the whole-slice graph runs the same ADD, GATHER, MUL,
  ADD and NORMAL_ID_GLM_LPDF ops as each child.

Chunk length is not settled. With 4 chains, 5 chunks of 20000 rows cost
564 us, 10 chunks 579 us, 25 chunks 638 us and 49 chunks 687 us. Chunks of
more than 4096 rows also take the allocator lock, so these runs mix two
effects. The remaining cost is user-mode time that grows with concurrency,
most likely memory stalls. Using the whole slice at tpc = 1 would bring back
draws that depend on `threads_per_chain`. The decision is open.

## Open: preparation grows faster than N for very long slices

Lowering each chunk copies the full data arguments three times: into the
trial's fills, into its data environment (`DataMap::Entry`), and into the
value buffer of the executor that `const_fold` builds. The chunk count grows
as `N / 4096`, so preparation grows as `N^2 / 4096`. For
`tests/fixtures/reduce_sum_parallel_probe.stan` at tpc = 1:

| N | chunks | prep with reduce_sum | prep with a direct call |
|---|---|---|---|
| 10^5 | 25 | 0.028 to 0.041 s | 0.021 s |
| 10^6 | 245 | 0.60 to 0.63 s | 0.168 s |
| 3 x 10^6 | 733 | 4.85 s | not measured |

Before this change the chunk count was at most the thread count. Fixes to
consider: share the data between the trial and the parent without copying,
or cap the chunk count and accept longer chunks above about 2.6 x 10^5
elements.

## Other limits

- ml preparation is 0.41 s against the 0.25 s target. About 0.15 s is the
  plain model. The rest comes from unrolling the offset-index loop
  (`nn = n + start - 1`) about 10^5 times, at about 2.5 us per trip, with or
  without reduce_sum. The loop retention policy is in
  `lower_structured_loop.cpp`, which this task could not change.
- Large reduce_sum slices at default options now sum in chunk order, not in
  CmdStan's whole-slice order. The corpus replays pass, but the strict tier
  says "computed in CmdStan's order".
