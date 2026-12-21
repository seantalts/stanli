# How stanli works and why it is fast

If you have iterated on a Stan model with CmdStan, you know the rhythm: tweak
one line, hit run, and wait while `clang++` expands C++ expression templates—
only to catch a shape bug or run a short chain. Once sampling starts, HMC and
NUTS evaluate the exact same log density and gradient thousands of times per
chain while only the unconstrained parameter vector `q` changes; the model,
data, and every tensor shape stay fixed.

CmdStan pays two separate costs for that loop:

1. **Per-model C++ compilation:** `stanc3` emits C++, and a C++ compiler and
   linker build a binary before the first draw can run.
2. **Per-gradient autodiff tape construction:** on every leapfrog step, Stan
   Math allocates `var`/`vari` tape nodes, records the forward pass
   dynamically, walks the tape in reverse, copies out the gradient, and rewinds
   the arena ([`tools/bench_cmdstan_grad.cpp`](../tools/bench_cmdstan_grad.cpp)).

stanli eliminates both. It embeds `stanc3`, lowers your model once at load time
into a small, verified, staged IR called **StanLIR**, specializes it against
the loaded data, differentiates the IR statically, and evaluates gradients over
preallocated storage—with no C++ or OCaml toolchain installed, on macOS, Linux,
Windows, and in the browser.

| Stage | CmdStan (dynamic Stan Math reverse mode) | stanli (StanLIR) |
| --- | --- | --- |
| Model load | `stanc3` → C++ codegen → C++ compile & link. | Embedded `stanc3` → Portable MIR (`STANLI6:`) → StanLIR-High passes → static reverse-mode AD → StanLIR-Core. |
| Before a call | Arena blocks and tape capacity may be reused. | Compiled programs, `IrFrame` slots, tape storage, `EvalState`, `ScratchArena`, and kernel contexts already exist. |
| Forward | Compute values while building dynamic `vari` records / callbacks. | Run the fixed forward sweep, pushing only the values the reverse sweep actually needs onto the tape. |
| Reverse | Walk dynamically recorded callbacks and operand pointers. | Run the fixed reverse sweep, popping values and accumulating adjoints into preassigned frame slots. |
| Cleanup | Rewind the Stan Math tape and arena. | Keep the programs, frame, tape, and scratch slabs for the next leapfrog step. |

## Why StanLIR: one core IR, backend-specific lowering

Everything in stanli obeys three design principles from
[`AGENTS.md`](../AGENTS.md):

1. **Compute once at the earliest legal stage.** Run every op once at the
   earliest semantically legal stage where its inputs are known and its effects
   and control-dependence allow execution (build time, data load, once per
   gradient, or once per loop trip)—never more often, and never unsafely
   hoisted across guards.
2. **Storage follows lifetime.** Values live in registers, frame slots, tape
   entries, or prep-time constant tables based on the lifetime boundaries they
   cross, not arbitrary size cutoffs.
3. **The IR fixes meaning; engines choose a schedule.** *What* a program
   computes—including floating-point reduction associativity and FMA
   contraction—is locked in the IR so the interpreter and JIT agree bit-for-bit
   on finite values (comparing NaNs by class) on the same prepared program and platform.

```text
  Stan source + data    +    runtime/stdlib/*.stanfunctions (@vjp pullbacks)
         |                                      |
         v                                      v
  +-------------------------------------------------------------------------+
  | FRONTEND                                                                |
  |  Embedded stanc3 (native) or stanc.js (browser/QuickJS)                 |
  |  -> base64-wrapped Portable MIR ("STANLI6:")                            |
  |  (build-time stanc3 --stdlib -> embedded stdlib_mir.inc)                |
  +-------------------------------------------------------------------------+
         |
         |  (transformed data, init, data-only probes -> double-only MirInterp)
         v
  +-------------------------------------------------------------------------+
  | STANLIR-HIGH & OPTIMIZATION PIPELINE (stanlir_pipeline.cpp)             |
  |  1. Lower MIR -> StanLIR-High (stanlir_lower_mir.cpp)                   |
  |  2. Staging & Loop-Table Recorder (stanlir_loop_tables.cpp)             |
  |  3. AnalysisCache / ValueFacts fixed point: DCE, store forwarding,      |
  |     const/data fold, LICM, CSE, GP jitter & eigendecomp sharing, GLM    |
  |  4. Stdlib density inlining + automatic Stage::Data propto pruning      |
  |  5. High-IR parallel loop outlining (OP_PAR_FOR / ParForTeam)           |
  |  6. Joint FwdBwd reverse AD (ReverseAd -> kForBlock loops)              |
  |  7. 64-lane BlockLoopPlan + lower_to_core -> StanLIR-Core               |
  +-------------------------------------------------------------------------+
         |
         +-----------------------------+-----------------------------+
         v                             v                             v
  +------------------+      +---------------------+      +-------------------+
  | Native JIT       |      |  WASM SIMD128 JIT   |      | Flat Pre-Decoded  |
  | (jit_veclift +   |      | (jit_veclift +      |      | Bytecode VM       |
  |  libs/veclift)   |      |  compile_wasm)      |      | (VmFunc)          |
  | Async background |      | Zero-copy shared    |      | Instant startup,  |
  | compile, 64-lane |      | memory, f64x2       |      | fallback & oracle |
  | SIMD, W^X safe   |      |                     |      |                   |
  +------------------+      +---------------------+      +-------------------+
         \                             |                             /
          +----------------------------+----------------------------+
                                       v
  +-------------------------------------------------------------------------+
  | KERNELS & RUNTIME                                                       |
  |  Pure-double BLAS/LAPACK primitives (Apple Accelerate on Apple silicon  |
  |  for selected dense kernels), fused GLMs, recording-scalar kernels,     |
  |  pure-double solvers/pullbacks, per-runner EvalState + ScratchArena     |
  +-------------------------------------------------------------------------+
```

StanLIR eliminates whole classes of structural compiler bugs by construction:

- **One C++17 op schema ([`stanlir_ops.hpp`](../runtime/include/stanli/stanlir_ops.hpp)):**
  every opcode, sub-op, `BLOCK_*` callout descriptor, effect trait (`Pure`,
  `MayThrow`, `NonDet`, `WritesAdj`), arity bound, and legal stage is declared
  once with X-macros directly in C++17.
- **Safe-by-construction C++ IR ([`stanlir.hpp`](../runtime/include/stanli/stanlir.hpp)):**
  `Module::op(OpId)` returns `Op` by value (preventing dangling references),
  typed IDs (`OpId`, `ValueId`, `RegionId`, `FuncId`, `SiteId`) prevent index
  mixups, and `-Werror=switch-enum` bans silent `default:` fallthroughs.
- **MLIR-style stage verification ([`stanlir_verify.hpp`](../runtime/include/stanli/stanlir_verify.hpp)):**
  modules progress through `High` → `PostAD` → `Core`, and `verify_module`
  checks SSA dominance, `Yield` types, `kForBlock` contracts, and AD invariants
  after every pass in debug/CI builds and under `STANLI_VERIFY_IR=1`.
- **Explicit SSA contracts & shared analyses:** `CheckIndex(idx, bound)`
  returns an SSA token consumed by indexing ops so illegal hoisting fails
  dominance immediately; all passes share a unified `AnalysisCache` and
  interval/finiteness `ValueFacts` lattice
  ([`stanlir_passes_internal.hpp`](../runtime/src/stanlir_passes_internal.hpp)).

## From Stan source to a StanLIR program

stanli does not reimplement a Stan parser or type checker. Native builds link
`stanc3` directly ([`stanc_embed.ml`](../compiler/native/stanc_embed.ml)), and
browser/QuickJS builds use `stanc.js`
([`stanli_stancjs.ml`](../compiler/js/stanli_stancjs.ml)). `stanc3` runs
parsing, type checking, AD taint analysis (`DataOnly` vs. `AutoDiffable`), and
Stan-level optimizations, then emits base64-wrapped Portable MIR prefixed with **`STANLI6:`**.
The standard library (`runtime/stdlib/*.stanfunctions`) is precompiled offline by
[`tools/stdlib_emit/gen_stdlib_mir.py`](../tools/stdlib_emit/gen_stdlib_mir.py)
invoking `stanc --stdlib` to generate the checked-in `stdlib_mir.inc`, which
normal builds embed as-is ([`portable_mir.ml`](../compiler/ocaml/portable_mir.ml),
[`SCHEMA.md`](../compiler/portable_ir/SCHEMA.md)).

Consider a typical hierarchical sampling statement:

```stan
y ~ normal(mu + tau * theta_tilde, sigma);
```

Lowering ([`stanlir_lower_mir.cpp`](../runtime/src/stanlir_lower_mir.cpp))
translates `log_prob` and `write_array` into **StanLIR-High**, a typed SSA-like
IR with structured control flow (`For`, `While`, `If`) and `CallKernel` ops:

```text
scaled = tau * theta_tilde                         # vector scale
theta  = mu + scaled                               # scalar broadcast
target += CallKernel NORMAL_LPDF(y, theta, sigma)  # summed vector density
```

[`stanlir_pipeline.cpp`](../runtime/src/stanlir_pipeline.cpp) then runs a
canonical 7-phase schedule (inspectable via `--dump-passes`):

1. **Normalize (`lower`):** verify the lowered StanLIR-High function.
2. **Prep-Data:** run the Loop-Table Recorder (`pass_loop_data_tables`) and
   hoist loop-invariant data expressions.
3. **Scalar & Loop fixed point:** reroll scalar density runs into vector calls,
   then iterate core passes ([`stanlir_passes.hpp`](../runtime/include/stanli/stanlir_passes.hpp)):
   DCE, target-sum splitting, store-to-load forwarding, constant/data folding,
   LICM, loop unswitching, CSE, GP covariance-plus-jitter fusion, shared
   eigendecomposition, and fused GLM gathers
   ([`stanlir_fuse_glm.cpp`](../runtime/src/stanlir_fuse_glm.cpp)).
4. **Stdlib density inlining & `Stage::Data` `propto` pruning:** expand
   eligible stdlib densities into StanLIR loops and drop data-only normalizing
   constants on `~` calls.
5. **Loop cleanup:** substitute single-loop elementwise producers into loops,
   hoist invariant ops past gathers, and batch whole-container gathers.
6. **High-IR parallel loop outlining (`OP_PAR_FOR`):** outline heavy
   independent `log_prob` loops into deterministic parallel chunks.
7. **Reverse-Mode AD, `BlockLoopPlan`, and StanLIR-Core:** run `ReverseAd`
   ([`stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp)) for Joint `FwdBwd` (or
   split `Fwd`/`Bwd` for multi-sweep callbacks), build 64-lane `BlockLoopPlan`
   ([`stanlir_block_plan.cpp`](../runtime/src/stanlir_block_plan.cpp)),
   and lower to **StanLIR-Core** ([`stanlir_core.cpp`](../runtime/src/stanlir_core.cpp)).

See [hacking.md](hacking.md#the-stanlir-pipeline) for the full file map and
[lowering-walkthrough.md](lowering-walkthrough.md) for three worked examples.

## Stan-Math-in-Stan: distributions in Stan, BLAS/LAPACK in pure-double C++

Historically, probabilistic programming runtimes maintain two worlds: a
high-level distribution spec plus thousands of lines of hand-fused C++ SIMD
kernels and `var`-tape expression templates. Opaque vectorized kernels block
the compiler from optimizing across them, while C++ template instantiations
bloat binary size and compile times.

stanli draws a sharp boundary between **distributions (in Stan)** and
**structured linear algebra / solvers (in pure-double C++)**:

- **Over 100 distributions and helpers (<!--gen:stdlib_files-->130<!--/gen--> `.stanfunctions` files) in [`runtime/stdlib/`](../runtime/stdlib/README.md):**
  univariate densities, multivariate distributions (`wishart*`, `inv_wishart*`,
  `lkj_corr*`, `multi_gp*`, `multi_student_t*`, `multi_normal*` over arrays
  of vectors, `multinomial*`, etc.), and
  elementary CDFs live as readable `.stanfunctions` files. Functions needing
  hand-crafted, cancellation-free derivatives carry a **`@vjp(pullback)`**
  annotation (such as `std_normal_lcdf` and `log_inv_logit_diff`): the forward
  pass runs the primal Stan body, and the reverse pass runs the custom pullback
  directly. At build time, `stanc --stdlib` compiles these files into embedded
  Portable MIR, and the runtime decodes only what a model calls.
- **Compiler optimizations for free:** when
  [`pass_inline_stdlib_densities`](../runtime/src/stanlir_stdlib_inline.cpp)
  lowers a stdlib density into a StanLIR `For` loop, general passes compose on
  it automatically:
  - **Automatic `Stage::Data` `propto` pruning:** authors write textbook math
    with no manual `include_summand` guards; on `~` calls, StanLIR drops
    top-level additive `Stage::Data` constants while `propto = false` keeps
    every constant exact.
  - **Two-phase speculative checked loops:** to preserve exact argument-ordered
    rejections (`arg0` before `arg1`), untouched `lp` on error, and exact `0.0`
    density adjoints out of support, StanLIR emits an inactive check-scan (zero
    AD/tape) → cold exact-order error block → pure unchecked body loop ready
    for 64-lane `kForBlock` tiling.
  - **Zero-buffer elementwise fusion:** surrounding expressions like
    `gamma(y | alpha, a + b * x)` substitute straight into the density loop,
    eliminating temporary value and adjoint buffers without hardcoded density
    tables.
- **No generated C++ density kernels:** the scalar densities, CDFs and LPMFs
  of `runtime/stdlib/scalar/` run only as the StanLIR that the inline pass
  makes, on the interpreter, the native JIT and the WASM JIT alike.
- **Pure-double BLAS/LAPACK primitives underneath:** matrix multiplication,
  Cholesky decompositions, triangular solves, QR/SVD, and eigendecompositions
  stay as pure-double C++ kernels under [`runtime/kernels/`](../runtime/kernels/)—
  with canonical **Apple Accelerate BLAS/LAPACK** dispatch enabled by default
  on Apple silicon for selected dense kernels
  ([`matrix_product.cpp`](../runtime/kernels/matrix_product.cpp),
  [`matrix_factor.cpp`](../runtime/kernels/matrix_factor.cpp),
  [`matrix_mvn.cpp`](../runtime/kernels/matrix_mvn.cpp),
  [`glm_kernels.cpp`](../runtime/kernels/glm_kernels.cpp))—alongside fused
  GLM kernels ([`fused_glm_gather.cpp`](../runtime/kernels/fused_glm_gather.cpp),
  [`glm_kernels.cpp`](../runtime/kernels/glm_kernels.cpp)), a recording-scalar
  path ([`recorder.hpp`](../runtime/include/stanli/recorder.hpp)), and
  pure-double analytic pullbacks and solvers across every remaining kernel.

## The flat register/slot machine: `IrFrame` and the `VmFunc` bytecode VM

Replacing `clang++` with a blocking JIT still stalls short runs and fails where
native JIT is disallowed. stanli executes `StanLIR-Core` on a **flat
preallocated register/slot machine** from millisecond zero:

- **Preallocated `IrFrame`, `EvalState`, and `ScratchArena`:** a compiled
  runner preallocates its flat value frame, adjoint frame, and kernel contexts
  once (`IrFrame` in [`stanlir.hpp`](../runtime/include/stanli/stanlir.hpp)),
  and retains high-water tape storage that grows only if a call needs more
  capacity (zero allocation in steady state).
  Per-evaluation resources—RNG streams, parallel reduction state, flags, and
  working scratch—travel in `EvalState`, backed by a per-runner 64-byte-aligned
  bump-allocating `ScratchArena`
  ([`kernel_types.hpp`](../runtime/include/stanli/kernel_types.hpp)) that
  rewinds via a `Mark` at each kernel scope. Each leapfrog step copies `q` into
  the frame, runs the fixed sweeps, and copies out the gradient with zero
  hot-path heap or tape reconstruction.
- **Flat pre-decoded bytecode VM (`VmFunc`):**
  [`stanlir_interp.cpp`](../runtime/src/stanlir_interp.cpp) lazily compiles
  each StanLIR-Core function on first evaluation into a flat, pre-decoded
  **`VmFunc`** instruction array
  with resolved frame offsets, direct kernel descriptors, and cached 64-lane
  `BlockLoopPlan` executors—never a recursive tree-walker. It serves three
  roles:
  1. **Instant startup with no compile wait** while the JIT compiles in the
     background.
  2. **Universal W^X / no-JIT fallback** where executable mappings are denied.
  3. **Bit-exact reference oracle** cross-checked against the native and WASM
     `veclift` JIT targets in CI.

Alongside StanLIR, a double-only tree-walking MIR interpreter, **`MirInterp`**
([`mir_interp.hpp`](../runtime/include/stanli/mir_interp.hpp)), handles
`transformed data`, constrained initial values, data-only lowering probes and
standalone tuple-returning functions, and never runs in the sampler's
`log_prob` gradient hot loop.

## One unified `veclift` JIT over the same Core IR, with no C++ compiler

A single pure-C++17 frontend ([`jit_veclift.hpp`](../runtime/src/jit_veclift.hpp))
lowers verified `StanLIR-Core` to
[`veclift`](https://github.com/seantalts/veclift) SSA IR and targets three
architectures — **ARM64 (NEON)**, **x86-64 (SSE2 / SSE4.1 / AVX2+FMA, opt-in
AVX-512)**, and **WebAssembly SIMD128** — sharing the single-source C++
`BlockLoopPlan` planner
([`stanlir_block_plan.cpp`](../runtime/src/stanlir_block_plan.cpp)) so every
backend agrees bit-for-bit on tiles, bounds checks, and compensated reductions.
Process-once `veclift` Layer 2 micro-kernels also accelerate BLAS/LAPACK, block
math, fused GLMs, mixtures, and small-matrix linear algebra.

### Native targets (ARM64 NEON, x86-64 SSE2/SSE4.1/AVX2+FMA, opt-in AVX-512)

[`jit_veclift.hpp`](../runtime/src/jit_veclift.hpp),
[`libs/veclift`](../libs/veclift/README.md), and
[`stanlir_jit_runner.cpp`](../runtime/src/stanlir_jit_runner.cpp) need no
external toolchain. `veclift` emits ARM64 (NEON) or x86-64 (SSE2, SSE4.1,
AVX2 with FMA, or opt-in AVX-512 via `VECLIFT_AVX512=1`) machine code under
the AAPCS64, Apple, SysV or Win64 calling convention:

- **Background compilation with seamless handoff:** under
  `JitMode::Auto`, sampling starts immediately on `VmFunc`. Heavy or
  dynamic-loop programs queue for compilation on the first evaluation (running
  asynchronously on a background worker when cores are free, or inline when
  chains occupy all available cores), while short programs apply a `min_runs`
  threshold (16 evaluations by default); once compiled, each runner swaps to
  native code at the next evaluation
  (`STANLI_JIT_SYNC=1` forces synchronous compile; `STANLI_DISABLE_JIT=1`
  forces VM-only). Because `VmFunc` and the JIT agree bit-for-bit on finite
  values (comparing NaNs by class), draws never depend on which step the
  handoff occurs.
- **The interpreter's arithmetic, in machine code:** generated code computes
  each op in the interpreter's order with the interpreter's own functions,
  and it runs `FOR_BLOCK` loops from the interpreter's block programs. An op
  that the JIT does not lower yet calls the interpreter for that op alone.
- **64-lane SIMD loops + native `BLOCK_*` callouts:** vector loops take their
  width from the target (two lanes with NEON or SSE, four with AVX2). Heavy
  transcendentals (`log`, `exp`, `log1p`, `log1m`, `pow`, `lgamma`,
  `digamma`, `erfc`, `log1p_exp`, `inv_logit`) go to native C++ `BLOCK_*`
  routines.
- **Clean W^X and `fork()` safety:**
  [`exec.hpp`](../libs/veclift/include/veclift/exec.hpp) handles the
  W^X rules of each OS (`MAP_JIT` + `pthread_jit_write_protect_np` on macOS
  arm64, `mmap`/`mprotect` on other POSIX systems, `VirtualAlloc`/`VirtualProtect`
  with registered unwind data on Windows). A child process after `fork()`
  installs its own copy of the code. If the OS denies executable mappings,
  the runner falls back cleanly to `VmFunc`.

### WebAssembly SIMD128 target (`veclift::compile_wasm`)

For browser and Node.js WebAssembly builds, the same frontend
([`jit_veclift.hpp`](../runtime/src/jit_veclift.hpp)) lowers
StanLIR-Core to [veclift](../libs/veclift/README.md)'s SSA IR, as it does
for ARM64 and x86-64, and `veclift::compile_wasm` encodes it as one
WebAssembly module per program (export `e<k>` is entry k):

- **Zero-copy shared linear memory:** generated modules import `env.memory`
  directly from `stanli.wasm`, reading and writing the `IrFrame`, tape, and
  kernel contexts in place with no marshaling copies. Pointers in the frame
  are 4 bytes there, and the frontend loads and stores them at that width.
- **Helpers through the function table:** generated code calls the same C
  helpers (interpreter fallback, kernels, block lane loops) as native code,
  with `call_indirect` through the imported `env.table` at their function
  pointers, which are table indices.
- **WASM SIMD128 (`f64x2`):** shipped `stanli.wasm` is compiled with
  `-msimd128` (requiring a SIMD128-capable browser or engine). Generated
  modules run vector code as `v128` / `f64x2`. An engine without SIMD128
  falls back to the `VmFunc` bytecode interpreter, as does a program that
  the JIT is disabled for or cannot run. The webR runtime, a side module,
  runs the same JIT: generated modules import webR's memory and reach
  stanli's helpers through the shared function table.
- **Content-Security-Policy:** compiling a generated module needs
  `'wasm-unsafe-eval'` (or `'unsafe-eval'`), which stanli.wasm and webR
  need anyway. The browser build compiles its JavaScript hooks in at link
  time, so it needs nothing more. The webR runtime contains no EM_JS code,
  because webR's loader would install it with `eval()` inside `dyn.load()`.
  Instead, the first JIT attempt installs the hooks with `eval()`. On a page
  whose policy omits `'unsafe-eval'`, that call fails, and the model runs
  on the interpreter. `dyn.load()` still succeeds. Compiling Stan code in
  webR is a separate limit: the R package runs stanc.js through
  `webr::eval_js`, which itself calls `eval()`.

## Staging, loop-table recorder, and automatic within-chain parallelism

> For a plain-English, Stan-first walkthrough of the major optimization passes in
> `ModelPipeline`—with concrete Stan snippets and safety guardrails—see
> [Optimization passes](optimizations.md).

In MCMC, data loads once ("preparation") and gradients run tens of thousands of
times. [`StageMap`](../runtime/include/stanli/stanlir_stage.hpp) assigns every
SSA value a binding-time order (`Build < Data < Gradient`, per loop depth)
paired with effect traits (`MayThrow`, `NonDet`) and control-dependence so
values move only to the earliest **semantically legal** stage—never hoisting a
throwing data op past a parameter guard like
`if (theta > 0) target += log(data_value);`.

Within those rules, prep-time staging unlocks five wins before sampling starts:

1. **Zero-memory data check deletion & `O(1)` data reductions:** pure
   `Stage::Data` validation loops run once at prep time and disappear when all
   trips pass; pure data reductions collapse into a single constant.
2. **The Loop-Table Recorder (`stanlir_loop_tables.cpp`):** for constant-bound
   loops with ragged indexing, missing-data masks, or data branches (`if
   (group[n] == 1)`), `pass_loop_data_tables`
   ([`stanlir_loop_tables.cpp`](../runtime/src/stanlir_loop_tables.cpp))
   partially evaluates the loop once with concrete data and symbolic
   parameters. Pure-data ops run immediately; parameter-dependent ops read
   precomputed operands from compact per-trip constant tables (capped at 64 MiB
   per program), erasing data branches and skipping dead trips when a guard
   skips at least half. Loops that throw on some data trip stay intact so
   rejections match CmdStan.
3. **`ValueFacts` bound propagation:** transform bounds (`<lower=0>`,
   `<lower=0, upper=1>`) and monotonic ops (`exp`, `inv_logit`, `square`) prove
   domain checks safe or hoist `O(N)` element checks out to `O(K)` leaf checks.
4. **Automatic `O(1)` sufficient statistics (`pass_fold_loop_target_terms`):**
   general reduction algebra over `target +=` loops hoists loop-invariant and
   data-weighted terms (omitting zero-weight terms to avoid `0 * -Inf = NaN`),
   collapsing scalar-parameter `bernoulli`, `binomial`, `poisson`,
   `exponential`, `gamma`, and `beta` likelihoods out of their loops with zero
   distribution-specific passes.
5. **Prep-time data partitioning (`pass_partition_data_select_loops`):** for
   `bernoulli(y | theta_vec)`, stanli partitions `[0, N)` once at prep time
   into constant index arrays for `y == 1` and `y == 0`, emitting two dense
   branch-free loops with half the transcendentals.

### Joint `FwdBwd` reverse AD and automatic `OP_PAR_FOR` parallelism

Traditional reverse AD splits evaluation into separate `Fwd` and `Bwd`
functions connected by a tape, blinding cross-sweep CSE and spilling
intermediates to RAM. StanLIR's **Joint `FwdBwd`** mode
([`stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp)) puts forward and reverse
into **one** function (keeping split `Fwd`/`Bwd` for multi-sweep callbacks such
as ODEs):

- **Cross-sweep CSE** shares forward intermediates (`1 / sigma`, `exp(x)`)
  directly with pullbacks with no tape traffic.
- **Register-fused 64-lane `kForBlock` tiles** run primal and pullback together
  while values stay hot in registers and L1.
- **Reduction loops** (a loop that adds one term per iteration into a sum, as
  an inlined density does) also run primal and pullback in one loop when the
  sum reaches `target` only through additions and branch results, so its
  derivative is the log density's seed. Otherwise the reverse is a second
  block loop that recomputes each iteration's term, with nothing on the tape.
- **Automatic within-chain parallelism (`OP_PAR_FOR`):** `pass_outline_parfor_loops`
  and `v0.41`'s data-segmented `pass_outline_segmented_parfor_loops`
  ([`parfor_loop.cpp`](../runtime/src/parfor_loop.cpp)) outline heavy
  independent `log_prob` loops — including resetting recurrences split at
  data-determined boundaries — at High-IR into `OP_PAR_FOR` chunks executed by
  **`ParForTeam`** ([`stanlir_parfor.cpp`](../runtime/src/stanlir_parfor.cpp))
  with fixed pairwise summation (`parfor_sum`). Outlining runs for `auto` and
  `threads_per_chain > 1` (with pinned `threads_per_chain == 1` skipping
  outlining so loops run inline without chunk overhead), delivering
  multi-thread speedups with **byte-identical** draws across `auto` and all
  `threads_per_chain > 1` (pinned `threads_per_chain == 1` agrees to
  floating-point tolerance on log density and gradients; see
  [within-chain-parallelism.md](within-chain-parallelism.md)).

### Recovering vector operations from scalar loops

Explicit `for` loops are idiomatic in Stan and optimized at four layers:

1. **Compiler vectorization:** `stanc3` rewrites simple elementwise loops into
   vector statements before lowering.
2. **Loop-table recording & data folding:** `pass_loop_data_tables` collapses
   data-driven indexing and branching into flat constant tables at model load.
3. **Stdlib inlining & 64-lane `kForBlock` SIMD:** inlined densities and
   reduction/map loops lower into 64-lane `BlockLoopPlan` chunks
   fusing gathers, broadcasts, and target accumulations in registers.
4. **Within-chain parallelism (`OP_PAR_FOR`):** long independent `log_prob`
   loops outline automatically into deterministic parallel chunks.

<a id="retained-loops"></a>

### Loops with control flow, recurrences, and solver callbacks

Every loop that cannot be vectorized stays structured in StanLIR—including
`while` loops, `for` loops with `break`/`continue`, parameter-dependent
branches (`If` ops in both sweeps, recording branch bits inside loops), and
sequential recurrences (HMMs, GARCH, AR). ODE, DAE, algebraic, and quadrature
callbacks stay callable StanLIR programs compiled by the JIT on first run.

## Accuracy, pragmatic numerics, and verification

stanli never enables `--fast-math` and pairs its IR discipline with strict
numerical guarantees:

- **Accurate first, fast always:** `kForBlock` reductions pair **pairwise SIMD
  accumulation inside each 64-element tile** with **Knuth `two_sum` compensated
  accumulation across tiles**, plus a **cold sequential scalar replay** if any
  tile turns non-finite—replicated identically across `VmFunc` and the native
  and WASM `veclift` targets.
- **Bit-identical interpreter and JIT:** fixed reduction order,
  `-ffp-contract=off` in C++, shared `BlockLoopPlan`, and shared math callouts
  guarantee **`VmFunc == JIT` bit-for-bit** on finite values (and
  matching NaN class, per [`TESTING.md`](../TESTING.md#numerical-policy)) on
  the same prepared program and platform.
- **Verification is not correctness:** schema codegen and `verify_module`
  prevent structural IR bugs; layered differential testing catches semantic
  bugs ([`TESTING.md`](../TESTING.md)):

| Comparison | What it catches |
| --- | --- |
| **Unoptimized vs. optimized IR** | Pass transformation bugs |
| **Reverse AD vs. finite differences** | Differentiation and pullback bugs |
| **stanli vs. CmdStan corpus** | Language semantics, log density, gradient, and `write_array` parity ([every model](../TESTING.md#every-model)) |
| **Interpreter (`VmFunc`) vs. native & WASM JITs** | Backend semantic divergence and bit-exactness regressions |
| **stanli vs. 80-digit `mpmath`** | Tail accuracy, overflow, and cancellation bugs across extreme edge grids |
| **Randomized differential fuzzer** | Nested loops, broadcasting, conditional guards, and boundary edge cases |

### Measured behavior and limits

For live corpus speedups, compile+sample timings, and browser WASM results, see
[benchmarks.md](benchmarks.md#full-corpus-results)
([how we measure](benchmarks.md#appendix-how-we-measure)) and
[interpreter-wasm-benchmarks.md](interpreter-wasm-benchmarks.md).

- **Workload shape matters more than parameter count:** models with
  medium-to-large vector operations and independent observations gain the most
  from fixed forward/reverse programs and 64-lane `kForBlock` fusion; models
  dominated by a single large Cholesky factorization or ODE solve spend most
  of their time in the same underlying numerical routines as CmdStan.
- **Library size:** embedding `stanc3` and precompiled kernels makes the shared
  library larger than a single CmdStan binary; see
  [install-size.md](install-size.md).
- **Keeping passes general:** every pass is an instance of general compiler
  principles—binding-time staging, interval facts, reduction algebra, loop
  transformations, and liveness—so adding a new Stan distribution in
  `runtime/stdlib/` composes automatically across every engine.
