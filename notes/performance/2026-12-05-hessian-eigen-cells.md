# 2026-12-05 · Streaming Hessian, shared eigendecomposition, matrix-cell index path

Workstream 6 of the November performance audit, landed in one PR (branch
`perf/audit-phase-4-ws6`, base `368985f1`). Every change keeps the output
bits; none edits `tests/ulp_ledger.json` or a tolerance. The PR body has the
full tables, commands and the triage of the items that were dropped. The raw
results are in [`data/2026-12-05-hessian-eigen-cells/`](data/2026-12-05-hessian-eigen-cells/README.md).

## What shipped

| Change | Proof that bits are kept | Measured gain (Apple M3 Ultra, paired against base) |
| --- | --- | --- |
| `stanli_hessian_with_poll` keeps one pair of gradients, not two n x n matrices | each cell is still `T(j, i) + T(i, j)` in the same operand order; `test_capi_algorithms` compares with `memcmp` | peak scratch at n = 4000: 244.4 MB -> 0.1 MB; iid n = 4000: 74 -> 51 ms; dense gradients unchanged |
| `share_symmetric_eigensolves`: the second of `eigenvalues_sym` / `eigenvectors_sym` on one matrix copies the first one's decomposition | both forwards run the same statements on a copy of the same input; the backwards and the reverse sweep are unchanged; off under `values_only` | kronecker_gp 160.7 -> 111.9 us per gradient (1.46x -> 2.07x against CmdStan) |
| `fixed_scalar_cell`: a scalar cell `x[i, j]` / `a[k][i, j]` with fixed Single selectors skips `validate_index` | the descriptor is proved with `validate_index`'s checks before any selector is read; selectors are then checked in axis order with the same error | covid19imperial_v2 `stanli_wa_row` median 19.79 -> 16.24 ms; 4-chain sampling shows no measurable change with one run per arm (8.3% fewer instructions, 1.8% fewer cycles) |

## Proof obligations kept for later changes

- The eigen pass pairs two ops only when the key (input slot, its write
  version, n) matches and the owner is the only writer of its output slot.
  It reads only the top-level log-density graph. `STANLI_NO_EIGEN_SHARE=1`
  turns it off.
- `fixed_scalar_cell` returns -1 for any descriptor that it has not proved
  (rank 1 or above 4, a runtime extent or count, a non-Single axis, wrong
  strides, input counts or storage). The general path then decides the error.

## Deferred or dropped (see the PR for numbers)

- Binding each forward-only loop site once per execution (design commit 4):
  not attempted. Its share of `stanli_wa_row` came from code offsets only;
  profile again before starting it.
- covid SLICE -> DOT view fusion, ch12_m12_6 reduction hoisting, a parallel
  Hessian: deferred, each needs its own proof or interface work.
- s2_wiener: no change. Paired ratios range from 0.961 to 1.031 around a
  median of 1.007x. Both engines spend the time in Stan Math's `wiener_lpdf`.
- Accelerate for nn_rbm1bJ10, and smaller thresholds: dropped. They change
  rounding beyond the 10-ULP gate or give no gain.
- nn_rbm1bJ100 is unresolved and was not changed here. The shipped Accelerate
  path is 3.7x faster but misses the benchmark's 1e-9 check at point 1
  (2.19e-9). A decision needs an exact-sum reference.

## Limits

One machine, with background load from other users' jobs. Both benchmark
builds are Release with `STANLI_ACCELERATE=ON`, `STANLI_DEBUG_SWITCHES=ON` and
`STANLI_STAN_DENSITY_ORACLE=OFF`; the shipped build also turns the debug
switches off. A first set of timings used a candidate built with the oracle
on, which keeps 3.7 MB more Stan Math code in the library. That build made
eight_schools_noncentered look 6-7% slower (122 -> 130 ns per gradient); with
matched builds the model is unchanged. Those timings were replaced.

In a Debug-SW build on this machine, `test_wa_parallel`,
`test_prep_deep_expression` and the compiled `wapar_deep` fixture of
`test_interp_oracle` crash with SIGBUS or SIGSEGV for main `368985f1` as well.
In Debug, `test_interp_oracle` also needs more than its 600 s limit.
