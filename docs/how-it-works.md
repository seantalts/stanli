# How stanli works and why it is fast

## The big picture

HMC and NUTS evaluate the exact same log density and gradient thousands of times
per chain. Only the unconstrained parameter vector `q` changes between leapfrog
steps; the model, the data, and every tensor shape stay fixed.

CmdStan pays two separate costs for that loop:

1. **Per-model C++ compilation:** `stanc3` emits C++, and a C++ compiler and
   linker build a model binary before sampling can start.
2. **Per-gradient autodiff tape construction:** on every single leapfrog step,
   Stan Math allocates `var`/`vari` tape nodes, records the forward pass
   dynamically, walks the tape in reverse, copies out the gradient, and rewinds
   the arena ([`tools/bench_cmdstan_grad.cpp`](../tools/bench_cmdstan_grad.cpp)).

stanli eliminates both. It embeds `stanc3` directly, lowers the model once at
load time into **StanLIR** (Stan's Linear/Loop IR), specializes it against the
loaded data, differentiates the IR statically into a fixed forward program and a
fixed reverse program, and executes them over preallocated storage with zero C++
compilation and zero per-gradient tape reconstruction:

| Stage | CmdStan (dynamic Stan Math reverse mode) | stanli (`0.36.0` StanLIR) |
| --- | --- | --- |
| Model load | `stanc3` → C++ codegen → C++ compile & link. | Embedded `stanc3` → Portable MIR (`STANLI6:`) → StanLIR-High passes → static reverse-mode AD → StanLIR-Core. |
| Before a call | Arena blocks and tape capacity may be reused. | Forward/reverse programs, value frame, tape storage, `EvalState`, `ScratchArena`, and kernel contexts already exist. |
| Forward | Compute values while building dynamic `vari` records / callbacks. | Run the fixed forward program, pushing only the values the reverse program actually needs onto the tape. |
| Reverse | Walk dynamically recorded callbacks and operand pointers. | Run the fixed reverse program, popping values and accumulating adjoints into preassigned slots. |
| Cleanup | Rewind the Stan Math tape and arena. | Keep the programs, frame, tape, and scratch slabs for the next leapfrog step. |

At startup, gradients run immediately on a flat pre-decoded bytecode VM
(`VmFunc`) while the native **Cranelift JIT** compiles hot loops and programs in
the background and hands off seamlessly with identical bits. In browsers, Node,
and webR, a built-in **WASM SIMD128 JIT** compiles StanLIR-Core directly into a
WebAssembly module sharing linear memory zero-copy with `stanli.wasm`.

## End-to-end architecture

```text
  Stan source + data    +    runtime/stdlib/*.stanfunctions (@vjp pullbacks)
         |                                      |
         v                                      v
  +-------------------------------------------------------------------------+
  | FRONTEND                                                                |
  |  Embedded stanc3 (native) or stanc.js (browser/QuickJS) + --stdlib      |
  |  -> streaming binary Portable MIR ("STANLI6:")                          |
  +-------------------------------------------------------------------------+
         |
         |  (transformed data, init, data-only probes -> double-only MirInterp)
         v
  +-------------------------------------------------------------------------+
  | STANLIR-HIGH & OPTIMIZATION PIPELINE (stanlir_pipeline.cpp)             |
  |  1. Lower MIR -> StanLIR-High (stanlir_lower_mir.cpp)                   |
  |  2. Loop-table recorder & data folding (stanlir_loop_tables.cpp)        |
  |  3. AnalysisCache / ValueFacts fixed point: DCE, store forwarding,      |
  |     const/data fold, LICM, CSE, GP jitter & eigendecomp sharing, GLM    |
  |  4. Stdlib density inlining + automatic Stage::Data propto pruning      |
  |  5. High-IR parallel loop outlining (OP_PAR_FOR / ParForTeam)           |
  |  6. Static reverse-mode AD (ReverseAd -> fwd + bwd, kForBlock loops)    |
  |  7. 64-lane BlockLoopPlan ("PLN1") + lower_to_core -> StanLIR-Core      |
  +-------------------------------------------------------------------------+
         |
         +-----------------------------+-----------------------------+
         v                             v                             v
  +------------------+      +---------------------+      +-------------------+
  | Native Cranelift |      |  WASM SIMD128 JIT   |      | Flat Pre-Decoded  |
  | JIT (SLR1+PLN1)  |      | (stanlir_wasm_emit) |      | Bytecode VM       |
  | Async background |      | Zero-copy shared    |      | (VmFunc)          |
  | compile, 64-lane |      | WebAssembly.Memory, |      | Instant startup,  |
  | SIMD, W^X safe   |      | f64x2 + scalar f64  |      | fallback & oracle |
  +------------------+      +---------------------+      +-------------------+
         \                             |                             /
          +----------------------------+----------------------------+
                                       v
  +-------------------------------------------------------------------------+
  | KERNELS & RUNTIME                                                       |
  |  Pure-double analytic & stdlib kernels, fused GLMs, canonical Apple     |
  |  Accelerate BLAS/LAPACK dispatch inside dense kernels, recorder.hpp &   |
  |  legacy.hpp fallback, per-runner EvalState + 64B-aligned ScratchArena   |
  +-------------------------------------------------------------------------+
```

## Frontend: embedded `stanc3`, `--stdlib`, and Portable MIR

stanli does not reimplement a Stan parser or type checker. Native builds link
`stanc3` directly ([`compiler/native/stanc_embed.ml`](../compiler/native/stanc_embed.ml)),
and browser/QuickJS builds use `stanc.js`
([`compiler/js/stanli_stancjs.ml`](../compiler/js/stanli_stancjs.ml)). The
compiler runs parsing, type checking, AD-level taint analysis (`DataOnly` vs.
`AutoDiffable`), and Stan-level optimizations, then serializes the MIR into a
versioned streaming binary wire format prefixed with **`STANLI6:`**
([`compiler/ocaml/portable_mir.ml`](../compiler/ocaml/portable_mir.ml),
[`compiler/portable_ir/SCHEMA.md`](../compiler/portable_ir/SCHEMA.md)).

Standard library distributions and special functions live as readable
`.stanfunctions` files under [`runtime/stdlib/`](../runtime/stdlib/README.md)
(scalar densities, matrix densities, and special functions). Functions that need
hand-crafted, cancellation-free derivatives carry a **`@vjp(pullback)`**
annotation: the forward pass runs the primal Stan body, and the reverse pass
runs the custom pullback directly without differentiating the primal body. At
build time, `stanc --stdlib` compiles these files into embedded Portable MIR
(`gen/stdlib_mir.inc`), and the runtime decodes only the functions a model
actually calls.

## From Stan source to a StanLIR program

Consider a typical hierarchical sampling statement:

```stan
y ~ normal(mu + tau * theta_tilde, sigma);
```

Most of what is model-specific is which operations run, in what order, with what
shapes, and how they connect. Lowering
([`runtime/src/stanlir_lower_mir.cpp`](../runtime/src/stanlir_lower_mir.cpp))
translates `log_prob` and `write_array` from Portable MIR into **StanLIR-High**,
a typed SSA-like IR with explicit arithmetic ops, structured control flow
(`For`, `While`, `If`), and `CallKernel` ops for precompiled C++ kernels.
Written informally, the statement above becomes:

```text
scaled = tau * theta_tilde                         # vector scale
theta  = mu + scaled                               # scalar broadcast
target += CallKernel NORMAL_LPDF(y, theta, sigma)  # summed vector density
```

### The `ModelPipeline` (`stanlir_pipeline.cpp`)

Once lowered to StanLIR-High,
[`runtime/src/stanlir_pipeline.cpp`](../runtime/src/stanlir_pipeline.cpp) runs a
canonical 7-phase optimization and lowering schedule (each stage is verified and
inspectable via `--dump-passes`):

1. **Normalize (`lower`):** verify the lowered StanLIR-High function.
2. **Prep-Data:** record data-only expressions inside constant-bound loops into
   precomputed tables (`pass_loop_data_tables`,
   [`runtime/src/stanlir_loop_tables.cpp`](../runtime/src/stanlir_loop_tables.cpp))
   and hoist loop-invariant data expressions.
3. **Scalar & Loop fixed point:** reroll unrolled scalar density runs into
   vector calls, then iterate the core optimization passes
   ([`runtime/include/stanli/stanlir_passes.hpp`](../runtime/include/stanli/stanlir_passes.hpp)):
   dead-code elimination, target-sum splitting, store-to-load forwarding,
   constant and data folding, loop-invariant code motion (LICM), loop
   unswitching, common subexpression elimination (CSE), GP covariance-plus-jitter
   fusion, shared eigendecomposition (values + vectors), and fused GLM gathers
   ([`runtime/src/stanlir_fuse_glm.cpp`](../runtime/src/stanlir_fuse_glm.cpp)).
   All passes share an **`AnalysisCache`** and interval/finiteness
   **`ValueFacts`**
   ([`runtime/src/stanlir_passes_internal.hpp`](../runtime/src/stanlir_passes_internal.hpp))
   that automatically invalidate only when a pass mutates the IR.
4. **Stdlib density inlining & automatic `Stage::Data` `propto` pruning:**
   when the native JIT is available, `pass_inline_stdlib_densities`
   ([`runtime/src/stanlir_stdlib_inline.cpp`](../runtime/src/stanlir_stdlib_inline.cpp))
   expands eligible vectorized stdlib densities into StanLIR `kForBlock` loops
   so surrounding arithmetic, gathers, and broadcasts fuse directly into one
   pass over memory. Every StanLIR value carries a **`Stage`** (`Build`, `Data`,
   or `Gradient`, plus its loop nesting depth in
   [`runtime/include/stanli/stanlir_stage.hpp`](../runtime/include/stanli/stanlir_stage.hpp)).
   For `propto = true` (`~`) calls, StanLIR automatically prunes top-level
   additive `Stage::Data` terms—so stdlib `.stanfunctions` are written as plain
   textbook math with no manual `include_summand` guards, while `propto = false`
   keeps every constant exact.
5. **Loop cleanup:** fuse elementwise producers into loops, hoist loop-invariant
   divisions and unary ops past gathers, lower integer powers, and batch
   whole-container gathers into kernel calls.
6. **High-IR parallel loop outlining (`OP_PAR_FOR`):** when multi-threaded
   within-chain parallelism is enabled, `pass_outline_parfor_loops`
   ([`runtime/src/parfor_loop.cpp`](../runtime/src/parfor_loop.cpp)) outlines
   eligible high-IR `log_prob` loops into `OP_PAR_FOR` kernel calls backed by a
   deterministic chunk-partitioning **`ParForTeam`**
   ([`runtime/src/stanlir_parfor.cpp`](../runtime/src/stanlir_parfor.cpp)) with
   fixed pairwise summation (`parfor_sum`).
7. **Reverse-Mode AD, `BlockLoopPlan`, and StanLIR-Core:**
   - **`ReverseAd`** ([`runtime/src/stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp))
     differentiates the optimized `log_prob` function at the IR level into a
     paired forward function and backward function. `CustomVjp` ops expand to
     their primal forward and hand-written `@vjp` reverse sweep. Reduction and
     map loops with enough trips become 64-lane **`kForBlock`** loops.
   - **`BlockLoopPlan`** (`PLN1`,
     [`runtime/src/stanlir_block_plan.cpp`](../runtime/src/stanlir_block_plan.cpp))
     computes a verified 64-lane SIMD execution plan once in C++ (tile layout,
     affine induction variables, contiguous-bounds checks, uniform-arm skipping,
     and compensated shadow-write reductions) and shares it with all three
     backends so they produce identical bits.
   - **`lower_to_core`** ([`runtime/src/stanlir_core.cpp`](../runtime/src/stanlir_core.cpp))
     lowers the post-AD module into **StanLIR-Core**, the minimal, verified
     backend dialect executed by every engine.

[`docs/hacking.md`](hacking.md#life-of-a-gradient) maps every source file in
this pipeline.

## Three execution engines over StanLIR-Core

Every StanLIR-Core program can execute on three engines, all sharing the same
precompiled C++ kernels and `IrFrame` layout:

### 1. Native Cranelift JIT (`rust/stanli_jit`)

The native JIT ([`rust/stanli_jit/src/`](../rust/stanli_jit/src/),
[`runtime/src/stanlir_jit_runner.cpp`](../runtime/src/stanlir_jit_runner.cpp))
serializes StanLIR-Core into the compact `SLR1` wire format with trailing `PLN1`
`BlockLoopPlan` records and compiles it to native x86-64 or AArch64 machine code
via Cranelift:

- **Instant startup with async background handoff:** under `JitMode::Auto`
  (`JitCompile::Background`), a model starts running immediately on the bytecode
  VM so short runs and tests pay zero JIT latency. Once a hot program hits
  `min_runs` (16 evaluations by default), a background worker compiles it while
  sampling continues, and each runner swaps to native code at the next
  evaluation (`STANLI_JIT_SYNC=1` forces synchronous compilation;
  `STANLI_DISABLE_JIT=1` forces VM-only execution).
- **64-lane SIMD `kForBlock` lowering:**
  [`rust/stanli_jit/src/lower/block_simd.rs`](../rust/stanli_jit/src/lower/block_simd.rs)
  lowers `PLN1` plans into 64-lane `f64x2` SIMD loops with exact horizontal
  chunk reductions and Knuth `two_sum` compensated outer folds, matching the
  bytecode VM bit-for-bit.
- **16-byte explicit stack-slot alignment:**
  [`rust/stanli_jit/src/lower/mod.rs`](../rust/stanli_jit/src/lower/mod.rs)
  rounds every explicit stack slot to a 16-byte boundary so 128-bit vector
  spills never straddle cache lines or 16 KB page boundaries on Apple silicon
  (avoiding up to 7× environment-dependent slowdowns).
- **Clean W^X and `fork()` fallback:**
  [`rust/stanli_jit/src/memory.rs`](../rust/stanli_jit/src/memory.rs) handles
  OS-specific W^X transitions (`MAP_JIT` + `pthread_jit_write_protect_np` on
  macOS arm64, `mmap` RW → `mprotect` RX on Linux/macOS x86-64, `VirtualAlloc` →
  `VirtualProtect` on Windows) and tracks a `pthread_atfork` epoch so forked
  children safely reinstall code. If the OS denies executable mappings (e.g.
  seccomp or hardened entitlements), the runner falls back cleanly to the
  bytecode VM.

### 2. WASM SIMD128 JIT (`stanlir_wasm_emit.cpp`)

For browser, Node.js, and webR builds,
[`runtime/src/stanlir_wasm_emit.cpp`](../runtime/src/stanlir_wasm_emit.cpp) is a
zero-dependency C++ emitter that compiles StanLIR-Core directly into a compact
WebAssembly binary module:

- **Zero-copy shared memory:** generated modules import `env.memory` directly
  from `stanli.wasm`, reading and writing the `IrFrame` value buffer, tape, and
  kernel contexts in place with no marshaling copies.
- **SIMD128 (`f64x2`) with scalar fallback:** `kForBlock` loops and vector ops
  emit `v128` / `f64x2` instructions when `emit_simd128` is enabled, or pure
  scalar `f64` instructions on runtimes without SIMD128.

### 3. Flat pre-decoded bytecode VM (`VmFunc`)

[`runtime/src/stanlir_interp.cpp`](../runtime/src/stanlir_interp.cpp) compiles
each StanLIR-Core function into a flat, pre-decoded **`VmFunc`** instruction
array with resolved frame offsets, direct kernel descriptors, and cached 64-lane
`BlockLoopPlan` executors. It serves three roles:

1. **Instant startup:** executes the first evaluations immediately while the
   background Cranelift JIT compiles.
2. **Universal fallback:** runs anywhere native JIT mappings are disabled or
   unavailable.
3. **Bit-exact oracle:** cross-checked against both the Cranelift JIT and the
   WASM JIT in CI.

## Kernels, memory reuse, and linear algebra

### Preallocated frames, `EvalState`, and `ScratchArena`

A compiled model runner allocates its value frame, adjoint frame, tape storage,
and kernel call contexts once. On each leapfrog step:

1. Copy the unconstrained parameters into the frame.
2. Run the forward program, computing values and pushing only needed reverse
   state onto the tape (which retains its high-water capacity across calls).
3. Seed the log density adjoint with `1.0`.
4. Run the reverse program, popping tape values and accumulating adjoints.
5. Copy parameter adjoints to the caller's gradient buffer.

Per-evaluation resources—RNG streams, parallel reduction context, evaluation
flags, and working scratch—travel in **`EvalState`**, which carries a
per-runner 64-byte-aligned bump-allocating **`ScratchArena`**
([`runtime/include/stanli/kernel_types.hpp`](../runtime/include/stanli/kernel_types.hpp)).
Owned per chain/worker and never shared across threads, `ScratchArena` hands out
aligned slab buffers and rewinds via a `Mark` at the end of each kernel scope,
eliminating hot-path heap and thread-local storage churn.

### Precompiled kernels and canonical Apple Accelerate dispatch

All three execution engines call the same precompiled C++ kernels under
[`runtime/kernels/`](../runtime/kernels/):

- **Pure-double analytic & stdlib-generated kernels:** scalar and vectorized
  densities generated from `runtime/stdlib/scalar/`
  ([`runtime/kernels/stdlib_densities.cpp`](../runtime/kernels/stdlib_densities.cpp)),
  fused GLM gather kernels
  ([`runtime/kernels/fused_glm_gather.cpp`](../runtime/kernels/fused_glm_gather.cpp),
  [`runtime/kernels/glm_kernels.cpp`](../runtime/kernels/glm_kernels.cpp)), and
  analytic linear algebra kernels.
- **Canonical Apple Accelerate BLAS/LAPACK dispatch:** dense matrix kernels such
  as Cholesky decomposition, GEMM, triangular solves, and multivariate normal
  factorizations dispatch directly to pure-double BLAS/LAPACK (and Apple
  Accelerate on macOS builds above size thresholds) *inside* the canonical dense
  kernels themselves
  ([`runtime/kernels/matrix_fns.cpp`](../runtime/kernels/matrix_fns.cpp),
  [`runtime/kernels/matrix_solve.cpp`](../runtime/kernels/matrix_solve.cpp))—no
  separate BLAS IR opcodes or lowering pass are needed.
- **Recording-scalar generic kernels:** densities without a bespoke analytic
  kernel instantiate Stan Math's own template with a lightweight recording
  scalar ([`runtime/include/stanli/recorder.hpp`](../runtime/include/stanli/recorder.hpp))
  that writes partials directly into scratch in plain doubles.
- **Nested Stan Math fallback:** long-tail functions with no analytic or
  recorder implementation run a localized Stan Math autodiff tape inside their
  kernel ([`runtime/include/stanli/legacy.hpp`](../runtime/include/stanli/legacy.hpp)),
  preserving full Stan language coverage while keeping dynamic autodiff confined
  to that single call.

## Recovering vector operations from scalar loops

Explicit `for` loops are idiomatic in Stan and often clearer than
hand-vectorized code. stanli optimizes them at several layers:

1. **Compiler vectorization:** `stanc3`'s pipeline rewrites simple elementwise
   loops into vector statements before lowering.
2. **Loop-data tables:** when a loop has constant bounds and data-only
   expressions (including data-dependent branches such as
   `if (group[n] == 1)`), `pass_loop_data_tables`
   ([`runtime/src/stanlir_loop_tables.cpp`](../runtime/src/stanlir_loop_tables.cpp))
   evaluates the data-only values once at model load and stores them in compact
   per-trip tables (capped at 64 MiB per program). When a data-only guard skips
   at least half of the trips, the loop iterates only over active trips. A loop
   whose data-only computation throws on some trip is left intact so it throws
   at runtime just as CmdStan does.
3. **Stdlib inlining & 64-lane `kForBlock` SIMD:** inlined vectorized densities
   and reduction/map loops lower into `kForBlock` loops executed in 64-lane
   chunks via `BlockLoopPlan` (`PLN1`), fusing gathers, broadcasts, and target
   accumulations in registers.
4. **Within-chain parallelism (`OP_PAR_FOR`):** long independent `log_prob`
   loops can be outlined at the high-IR level into `OP_PAR_FOR` chunks run by
   `ParForTeam` with deterministic reduction order.

<a id="retained-loops"></a>

### Loops with control flow, recurrences, and solver callbacks

Every loop that cannot be vectorized stays a structured loop in StanLIR—including
`while` loops, `for` loops with `break` or `continue` (carried as loop flags),
loops whose body branches on a parameter, and sequential recurrences (such as
HMM forward passes, GARCH filters, or AR recursions) where trip `t` depends on
trip `t - 1`.

- **Parameter-dependent branches** stay as runtime `If` ops in both the forward
  and backward functions, differentiating whichever arm ran on that evaluation
  (inside loops, branch bits are recorded on the tape).
- **ODE, DAE, algebraic, and quadrature callbacks** stay callable StanLIR
  programs of their own. The state solve runs on plain doubles, sensitivities
  come from the callback's reverse pass (or Stan Math autodiff where required),
  and the JIT compiles solver callbacks on their first run.

## Measured behavior, accuracy, and limits

The [benchmark page](benchmarks.md#full-corpus-results) reports model load time
and warm gradient throughput across the application corpus, and
[how we measure](benchmarks.md#appendix-how-we-measure) documents the numerical
checks every model must pass.

- **Workload shape matters more than parameter count:** models with medium-to-large
  vector operations and independent observations gain the most from fixed
  forward/reverse programs and 64-lane `kForBlock` fusion. Models dominated by a
  single large Cholesky factorization or ODE solve spend most of their time in
  the same underlying numerical routines as CmdStan.
- **Floating-point accuracy:** stanli may fuse `a * b + c` into an FMA and
  uses compensated chunk reductions in `kForBlock` loops, so results can differ
  from CmdStan's scalar evaluation order in the last bits while staying accurate
  to the mathematical value. Cross-path tests verify exact bit parity between
  the bytecode VM and Cranelift JIT, and the
  [corpus replay](../TESTING.md#every-model) checks log density, every gradient
  component, and `write_array` output against CmdStan ([`TESTING.md`](../TESTING.md)).
- **Library size:** because stanli embeds `stanc3` and all precompiled kernels
  in one library, the shared binary is larger than a single compiled CmdStan
  model; see [install size](install-size.md).

## Where the MIR interpreter fits

Alongside StanLIR, stanli includes a double-only tree-walking MIR interpreter,
**`MirInterp`**
([`runtime/include/stanli/mir_interp.hpp`](../runtime/include/stanli/mir_interp.hpp)).
It never runs in the sampler's `log_prob` gradient hot loop. stanli uses it only
for:

- `transformed data` (evaluated once at model load);
- constrained initial values supplied by the caller;
- data-only MIR probes and size expressions during lowering;
- standalone Stan functions that return a tuple or use constructs not lowered to
  StanLIR;
- `stanli_check --interp`, the reference oracle for testing.

For a concrete step-by-step trace of three small Stan models through every layer
of this architecture, see [lowering-walkthrough.md](lowering-walkthrough.md).
