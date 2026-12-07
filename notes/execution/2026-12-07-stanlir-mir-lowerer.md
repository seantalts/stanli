# 2026-12-07 · StanLIR Milestone 1, phase 1: the MIR lowerer and the runner

Branch `feat/stanlir-unified-engine`, uncommitted on top of merge `035f624d`
(base `origin/HEAD` = `b01778b1`). Phase 1 adds the code that phase 2 wires
in. No shipped path calls it yet, so no corpus benchmark or corpus replay
was run.

## What phase 1 adds

- `stanlir_runner.{hpp,cpp}`: `StanLirProgram`, an immutable value that
  several threads can share, and `StanLirRunner`, the state for one
  activation. A runner provides forward, reverse, forward-only values, and
  the callback forward, backward and Jacobian calls that read the tape
  through cursors. Runners nest: a kernel can drive an inner runner, and a
  reject from the inner runner reaches the outer caller.
- `stanlir_lower_mir.{hpp,cpp}`:
  - `lower_mir_island` lowers a MIR statement span.
  - `lower_mir_region_map` lowers a loop into a region map.
  - Four functions compile the ODE, DAE, algebra and quadrature callbacks.
    These use multi-sweep AD.
  - `lower_graph_run` turns a run of graph ops into a program.
  - `exact_direct_callback` is the StanLIR form of the whitelist that
    decides whether a callback can use the direct RK adjoint.
- Core IR additions:
  - `KernelSite::adjoint_mask`, which the activity pass and the interpreter
    respect and which SLR1 v2 writes as one byte after `out_mask`
  - `is_table_unary`
  - a TargetAdd that adds one element at a time, in the legacy order

## Lowering model

- Containers are rank-1 F64 vectors in graph order: arrays outer-major,
  matrix leaves column-major. Int scalars are I32; int containers are F64.
- Break, continue and return are I32 flags. The statements that follow a
  statement that may set a flag run inside an If on the flags. A loop that
  can exit early becomes a While. A loop with a known bound unrolls up to
  256 trips, or up to 32 trips when the body may exit early.
- UDFs are inlined up to a depth of 32.
- A whole assignment in straight-line code does not make its target a
  live-in. The right-hand side is lowered before the target is bound, so
  `s = s + x` reads the caller's `s`.
- Density arguments use the legacy scalar rule (`unsized.depth == 0`), the
  same as `lower_funapp.cpp` and `mir_prog_call.cpp`.
- `log1m` lowers to the native `Log1m` op. Its value and pullback are the
  same as those of the register program (`stan::math::log1m` and
  `seed / (x - 1)`), and it rejects x > 1.

## What the lowerer refuses

Each refusal returns `ok = false` with a reason, and the caller keeps its
legacy engine:

- `target()`
- RNG functions
- higher-order calls (`reduce_sum`, `map_rect`, the solvers) inside a lowered
  body
- MultiAssign and tuples
- wiener densities
- runtime range indexes and runtime multi-indexes
- `to_int` of a runtime value
- unconstraining transforms
- extrema of data containers in the packet layout
- `tcrossprod`, `diag_pre_multiply`, `diag_post_multiply`
- complex values
- in-place ops in `lower_graph_run`

## Evidence

`tests/test_stanlir_lower.cpp` has 22 cases. They cover:

- control flow, with known and runtime bounds and with nested breaks
- returns from UDFs
- messages and rejects
- indexing
- kernels and densities, including `_lupdf`
- transforms (`lower_bound_jacobian`, `ordered_jacobian`) and extrema ties
- the pullbacks of the special functions
- static-var activity and refusals
- each callback type, with a bitwise comparison against `run_rhs` for five
  bodies
- a nested runner, reentrant runners, and graph runs with an adjoint mask

The gradients are checked against finite differences. `test_stanlir` and
`test_stanlir_lower` pass in `build-rel` and `build-dbgsw`. Ninja builds
`libstanli`, `stanli_run` and `stanli_check` in both builds with no
warnings.

The test binaries were built with a helper outside the build graph. The
complete ctest suite could not run in this worktree: the local stanc is at
stanc3 `1083383`, while `deps/pins.env` pins `6909f36`. Every test that needs
fixtures or stanc fails or does not run for that reason, and phase 1 was not
allowed to change `deps/`.

## Open risks

- `exec_for` copies the carried values on each trip. Phase 2 should measure
  this on loops with large carried containers.
- A sum whose elements are all -0.0 may differ in sign from the legacy sum.
- CheckIndex messages may be worded differently from the legacy messages.
  Rejections still match.
- `exact_direct_callback` has not yet been checked against
  `exact_ode_adjoint_opcode` on the corpus callbacks.

## Phase 3B: fixes for the debug build

Nine tests failed only in `build-dbgsw` (Debug, debug switches on). Each fix
below was made in shared code and checked in both builds.

- **Stack per nesting level.** At -O0 one level of graph lowering
  (`lower_expr_impl`, `lower_funapp`, `lower_eltwise_fn`) takes 55,888 bytes
  on arm64. `large_stack.cpp` allowed 24 KB, so a 20000-deep expression
  overflowed the 1 GiB thread, and `test_wa_parallel` overflowed the 8 MB
  main thread. HEAD's `lower_funapp.cpp` compiles to the same frame sizes, so
  the overflow already existed at HEAD. Unoptimized builds now allow 64 KB per
  level and reserve a 4 GiB stack on 64-bit POSIX. Optimized builds are
  unchanged.
- **Region-map effects.** The lowerer's "not assigned on this path" check
  (`require_assigned`) emitted a `Reject` that counted as an effect, so
  `cm_lnr` lost its region map under the fixtures' O1 passes. The status of an
  inlined function's return through `for (1:1) { ... break; }` is a runtime
  value that is always 0. The check is now `Builder::unsupported_check`: like
  `CheckIndex` it may throw and DCE keeps it, but `has_effect` ignores it.
  User `reject`, `print` and `fatal_error` are still effects.
- **`log_sum_exp` adjoint.** The interpreter's `ReduceRule` used scalar
  `std::exp`. Stan Math's reverse mode and `OP_LOG_SUM_EXP` use Eigen's
  packet exp, which can round to a different last bit. Matching it made
  `cm_invgaussian` (1-4 ULP) and `region_map_lse` bitwise between the
  region map and the unmapped loop. The five `default/no_region_map` ledger
  entries of `region_map_acc_init`, `_density`, `_lse` and `_multi` were then
  stale: all four maps are still selected and now agree bitwise.
- **Carved islands with more than six live-ins.** `pack_live_ins` joins the
  extra live-ins with `OP_CONCAT2`. A packed live-in's adjoint then starts
  from zero in the island and reaches its slot as one total, so under
  `island_always`, `library_functions` differed by 1-30 ULP on 11 gradient
  entries. Only live-ins whose adjoint is still zero when the island's
  backward runs are now packed: inactive ones, or ones that nothing after the
  run reads. A run that needs more stays as ops. Shortening runs instead
  broke `test_island`'s packing cases.
- **Size limits that the register machine used to impose.** Region-map bodies
  are refused past 16,384 plain ops, before AD runs (HEAD capped at 16,384
  register instructions). The largest cogmod body is 6,236 (`cm_lnr`). Of the
  416 posteriordb models, one maps a loop (`nn_rbm1bJ100`, 66 ops).
  Runtime-control islands are refused past 2^20 value cells in their plain
  function, as HEAD's `kMaxRegs` refused them. Without that limit,
  write_array lowered `structured_wa_block_order`'s whole block, with its
  1100 x 1000 local, as one island instead of retaining the loop.
- **Test expectations of the old carver.** It refused `OP_EXTREMA_VEC`
  because the opcode had no backward (b2fd51ec). An outlined run now calls
  each op's registered kernel, so `test_pass_safety` checks that the chain
  outlines and matches the uncarved gradient bit for bit. `test_brmsmono`
  accepts several forced islands, and `no_island` has a floor of 0 in
  `test_cross_path`, because the default compilation carves nothing.
  `test_prep_work` turns the region map off with `STANLI_REGION_MAP=0`,
  since `STANLI_REGION_MAP_LANES` no longer exists.
