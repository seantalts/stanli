# Hacking on stanli

A contributor guide: how the StanLIR compiler and runtime fit together, which
file owns what, how to build and test, and recipes for common changes. It
assumes you know Stan; the handful of compiler terms are explained as they come
up.

Companion documents:

- [`docs/how-it-works.md`](how-it-works.md) — design overview and why stanli is
  fast.
- [`docs/lowering-walkthrough.md`](lowering-walkthrough.md) — follows three
  small models end to end through every compiler layer.
- [`docs/benchmarks.md`](benchmarks.md) — benchmark harnesses and numbers.
- [`runtime/stdlib/README.md`](../runtime/stdlib/README.md) — the Stan-authored
  standard library (`.stanfunctions`, `stanc --stdlib`, `@vjp`).
- [`libs/veclift/README.md`](../libs/veclift/README.md) — the code generator
  that the JIT uses for ARM64, x86-64 and WebAssembly.
- [`TESTING.md`](../TESTING.md) — inventory of every oracle, accuracy tier, and
  CI gate.
- [`RELEASING.md`](../RELEASING.md) — release process and CI layout.

## Core concepts

stanli never generates C++ for a model. Library operations (`normal_lpdf`,
matrix products, `exp`, ODE solvers) are compiled once into the stanli library
(or authored in `runtime/stdlib/`). Loading a model lowers it into **StanLIR**,
stanli's typed, structured intermediate representation (IR), optimizes it,
differentiates it, and runs it in a flat bytecode interpreter or in code from
stanli's own JIT: native machine code, or WebAssembly in the browser.

Five terms cover most of the vocabulary in the codebase:

- **Kernel**: a precompiled C++ function implementing one library operation.
  Each kernel has an **opcode** declared once in
  [`optable.hpp`](../runtime/include/stanli/optable.hpp).
- **StanLIR**: a structured IR of typed values, `For`/`While`/`If` ops with
  nested regions, scalar/vector arithmetic, and `CallKernel` ops
  ([`stanlir.hpp`](../runtime/include/stanli/stanlir.hpp)).
- **Lowering**: translating from `stanc3`'s portable MIR into StanLIR.
- **Pass**: a transformation that rewrites a StanLIR function into an
  equivalent, faster one
  ([`stanlir_passes.hpp`](../runtime/include/stanli/stanlir_passes.hpp)).
- **Adjoint & tape**: reverse-mode automatic differentiation runs a **forward**
  function (computing the log density and pushing needed values onto a reusable
  value-only **tape**) followed by a **backward** function (reading the tape
  and propagating adjoints back to the parameters). Unlike CmdStan, stanli
  generates the backward program once at model load time.

## The StanLIR pipeline

```
model.stan + data.json
  |  stanc3 parse / typecheck / Stan-Math transform (forked OCaml)
  v  compiler/ocaml/stanli_pipeline.ml + portable_mir.ml (O1 + vectorize_loops)
compact portable MIR
  |  mir_decode.cpp + mir_reader.cpp (decode, resolve, validate)
  v
compile_model (lower.cpp, lower_direct.cpp, lower_host.cpp)
  |  bind data, run transformed data once in MIR interpreter, lay out params
  v
ir::lower_mir_model (stanlir_lower_mir.cpp)
  |  one StanLIR program for log_prob, one for write_array
  v
run_model_pipeline (stanlir_pipeline.cpp)
  |  Prep-Data -> Scalar/Loop fixed point -> Stdlib-Inline -> Loop cleanup -> ParFor
  v
build_reverse_ad + lower_to_core (stanlir_ad.cpp, stanlir_core.cpp)
  |  forward + backward StanLIR-Core functions; 64-lane SIMD block plan (stanlir_block_plan.cpp)
  v
Executor (stanlir_model_runner.hpp) -> ir::StanLirRunner
  |  flat VmFunc bytecode VM (stanlir_interp.cpp),
  |  native JIT (jit_veclift*.cpp over libs/veclift), or
  |  browser WASM SIMD128 JIT (the same code over veclift::compile_wasm)
  v
forward()  -> log density
backward() -> gradient
```

### Stage by stage

1. **OCaml front end (`compiler/ocaml/`).** stanli pins its `stanc3` fork in
   [`deps/pins.env`](../deps/pins.env) (upstream `stanc3` plus a small set of
   commits such as `Int64`-checked integer constant folding so native 63-bit
   and `js_of_ocaml` 32-bit builds stay identical).
   [`stanli_pipeline.ml`](../compiler/ocaml/stanli_pipeline.ml) applies O1
   (minus function inlining, which stanli performs at lowering time when data
   activity is known) plus `vectorize_loops`, and
   [`portable_mir.ml`](../compiler/ocaml/portable_mir.ml) serializes compact
   portable MIR. Native releases embed this compiler directly
   (`compiler/native/`); browser and fallback R builds use `js_of_ocaml`
   (`compiler/js/`), and standalone `stanli-compile` wraps the same pipeline
   ([`docs/stanli-compile.md`](stanli-compile.md)).
2. **Decode & validate (`mir_decode.cpp`, `mir_reader.cpp`).** Decodes compact
   portable MIR into `mir::Stmt` / `mir::Expr`, resolves names, and rejects
   unrecognized nodes loudly.
3. **Data preparation (`lower.cpp`, `lower_direct.cpp`, `lower_host.cpp`).**
   Binds data, evaluates `transformed data` once in the MIR interpreter
   ([`mir_interp.hpp`](../runtime/include/stanli/mir_interp.hpp)), computes
   parameter/output layouts, and prepares solver hooks
   ([`lower_solver_hooks.cpp`](../runtime/src/lower_solver_hooks.cpp)). In
   threaded builds, `write_array` can lower on a second thread in parallel with
   `log_prob` (`CompileOptions::parallel_write_array` / `STANLI_PARALLEL_WA`).
4. **MIR-to-StanLIR lowering (`stanlir_lower_mir.cpp`).** Four entry points
   share this lowerer: whole-model `log_prob` and `write_array`, solver
   callbacks ([`callback_compile.cpp`](../runtime/src/callback_compile.cpp)),
   `reduce_sum` partial-sum chunks
   ([`reduce_sum.cpp`](../runtime/src/reduce_sum.cpp),
   [`docs/native-reduce-sum.md`](native-reduce-sum.md)), and standalone Stan
   functions ([`function.cpp`](../runtime/src/function.cpp)). Loops stay loops
   (`For` / `While`); calls to functions in `runtime/stdlib/` inline directly;
   other library calls become `CallKernel` ops.
5. **Optimization pipeline (`stanlir_pipeline.cpp`).** Runs the canonical
   schedule over StanLIR:
   - **Prep-Data**: precomputes data-only loops into tables
     (`stanlir_loop_tables.cpp`).
   - **Scalar/Loop**: density rerolling (`stanlir_reroll.cpp`), the fixed point
     of [`stanlir_passes.cpp`](../runtime/src/stanlir_passes.cpp) (DCE, target
     sum splitting, store forwarding, constant folding, LICM, CSE, GP
     covariance+jitter fusion, shared eigendecompositions), and GLM/dot fusions
     ([`stanlir_fuse_glm.cpp`](../runtime/src/stanlir_fuse_glm.cpp)).
   - **Stdlib-Inline**: lowers vectorized stdlib densities into StanLIR loops
     ([`stanlir_stdlib_inline.cpp`](../runtime/src/stanlir_stdlib_inline.cpp))
     and cleans up the resulting loops.
   - **Loop cleanup & ParFor**: elementwise fusion, container gathers, and
     parallel `For` outlining (`stanlir_parfor.cpp`).
   - **AD & Core**: [`stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp) builds
     the forward and backward functions;
     [`stanlir_core.cpp`](../runtime/src/stanlir_core.cpp) lowers high-level
     ops to StanLIR-Core.
6. **SIMD block planning (`stanlir_block_plan.cpp`).** Single-source-of-truth
   64-lane SIMD eligibility and tile planner for forward block loops. The
   bytecode interpreter and the JIT (native and WebAssembly) read the same
   plan, so every backend produces identical bits.
7. **Execution backends (`stanlir_model_runner.cpp`, `stanlir_runner.cpp`).**
   An [`Executor`](../runtime/include/stanli/stanlir_model_runner.hpp) owns
   parameter/gradient buffers and an `ir::StanLirRunner` backed by `EvalState`
   and a bump-allocated `ScratchArena`
   ([`kernel_types.hpp`](../runtime/include/stanli/kernel_types.hpp)).
   - **Interpreter** ([`stanlir_interp.cpp`](../runtime/src/stanlir_interp.cpp)):
     compiles StanLIR-Core into a flat `VmFunc` bytecode stream and executes it
     on plain `double`s, with a reusable `malloc`/`realloc` tape arena.
   - **Native JIT** ([`jit_veclift.hpp`](../runtime/src/jit_veclift.hpp),
     [`libs/veclift`](../libs/veclift/README.md),
     [`stanlir_jit_runner.cpp`](../runtime/src/stanlir_jit_runner.cpp)):
     the JIT is plain C++17 and needs no other toolchain. It lowers
     StanLIR-Core from the `ir::Module` to veclift's SSA IR, and veclift
     emits ARM64 (NEON) or x86-64 (SSE2, SSE4.1, or AVX2 with FMA) machine
     code. `JitRunner` compiles hot programs on a background worker thread
     (or inline when all cores are busy with chains) and runs the
     interpreter until the code is ready. CMake turns `STANLI_ENABLE_JIT` on
     for ARM64 and x86-64 on macOS and Linux, and for x86-64 on Windows.
     Other hosts build the interpreter only. The runtime and the generated
     code share frame offsets, the callout table and entry indices through
     [`stanli_jit.h`](../runtime/include/stanli/stanli_jit.h). See
     [JIT switches](#jit-switches) for the environment variables.
   - **WASM JIT**: in browser, Node and webR builds, the same frontend
     lowers StanLIR-Core to veclift's IR, and `veclift::compile_wasm` turns
     it into a WebAssembly module with `f64x2` SIMD128. An engine without
     SIMD128, or a page whose Content-Security-Policy blocks compiling, runs
     the bytecode interpreter.

### Dense BLAS, ODEs, and the sampler

- **Apple Accelerate dispatch (`dense_blas.cpp` and the `matrix_*.cpp` kernels).** On macOS
  with `STANLI_ACCELERATE=ON` (default on Apple silicon, macOS 15+ where
  `BLASSetThreading` is available), six canonical dense kernels (matrix
  product, data matrix-vector product, Cholesky factor,
  `multi_normal_cholesky`, `multi_normal`, `normal_id_glm`) dispatch directly
  to Accelerate BLAS/LAPACK above calibrated size thresholds. Calls run
  single-threaded by default for bitwise determinism; opt-in `parallel_blas`
  (on `stanli_model_opts`, Python `Model`, R `stanli_model()`) lets Accelerate
  use spare performance cores when few chains run in parallel. Use
  `STANLI_NO_ACCELERATE=1` (in `STANLI_DEBUG_SWITCHES=ON` builds) to force the
  plain paths.
- **ODE solvers (`runtime/kernels/ode.cpp`).** Active ODE solves default to a
  direct all-double coupled RK45/CKRK path when `exact_direct_callback`
  ([`stanlir_lower_mir.hpp`](../runtime/include/stanli/stanlir_lower_mir.hpp))
  proves exact rounding equivalence with Stan Math's `var` solver, falling back
  to the canonical Stan Math `var` solve for BDF, Adams, or ineligible
  callbacks. Set `STANLI_NO_ODE_DIRECT_RK=1` before model load to force the
  canonical oracle.
- **NUTS sampler (`runtime/src/nuts.cpp`).** Delegates directly to Stan's own
  `adapt_diag_e_nuts` with CmdStan's exact initialization, dual-averaging
  center, adaptation schedule, and RNG stream layout.
  [`test_sampler_parity.cpp`](../tests/test_sampler_parity.cpp) checks bitwise
  parity against Stan's sampling service;
  [`tools/sampler_trace.py`](../tools/sampler_trace.py) compares full traces
  against CmdStan.

## Layout

| Path | Owns |
| --- | --- |
| [`runtime/include/stanli/`](../runtime/include/stanli/README.md) | Public and internal headers: `capi.h` (stable C ABI), `stanlir.hpp` (IR), `stanlir_ops_gen.hpp` (generated op enums), `kernel_types.hpp` (`KernelShape`, `KernelCtx`, `ScratchArena`), `optable.hpp` (opcodes). |
| [`compiler/ocaml/`](../compiler/ocaml/), [`compiler/native/`](../compiler/native/), [`compiler/js/`](../compiler/js/) | Shared OCaml O1 + `vectorize_loops` pipeline, portable MIR encoder, native embed callback, and `js_of_ocaml` / CLI wrappers. |
| [`runtime/src/mir_decode.cpp`](../runtime/src/mir_decode.cpp), [`mir_reader.cpp`](../runtime/src/mir_reader.cpp) | Compact portable MIR decoder, name resolution, and validation. |
| [`runtime/src/lower.cpp`](../runtime/src/lower.cpp), [`lower_direct.cpp`](../runtime/src/lower_direct.cpp), [`lower_host.cpp`](../runtime/src/lower_host.cpp), [`lower_solver_hooks.cpp`](../runtime/src/lower_solver_hooks.cpp) | `compile_model`: data binding, transformed data, parameter layout, solver hooks. |
| [`runtime/src/stanlir_lower_mir.cpp`](../runtime/src/stanlir_lower_mir.cpp), [`callback_compile.cpp`](../runtime/src/callback_compile.cpp) | MIR-to-StanLIR lowering for models, solver callbacks, and standalone functions. |
| [`runtime/src/stanlir_pipeline.cpp`](../runtime/src/stanlir_pipeline.cpp), [`stanlir_passes.cpp`](../runtime/src/stanlir_passes.cpp), [`stanlir_fuse_glm.cpp`](../runtime/src/stanlir_fuse_glm.cpp), [`stanlir_stdlib_inline.cpp`](../runtime/src/stanlir_stdlib_inline.cpp) | Canonical pass schedule, scalar/loop optimizations, GLM fusion, stdlib density inlining. |
| [`runtime/src/stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp), [`stanlir_core.cpp`](../runtime/src/stanlir_core.cpp), [`stanlir_block_plan.cpp`](../runtime/src/stanlir_block_plan.cpp), [`stanlir_verify.cpp`](../runtime/src/stanlir_verify.cpp) | Reverse-mode AD, StanLIR-Core lowering, 64-lane SIMD block planner, IR verifier. |
| [`runtime/src/stanlir_model_runner.cpp`](../runtime/src/stanlir_model_runner.cpp), [`stanlir_runner.cpp`](../runtime/src/stanlir_runner.cpp), [`stanlir_interp.cpp`](../runtime/src/stanlir_interp.cpp), [`stanlir_jit_runner.cpp`](../runtime/src/stanlir_jit_runner.cpp) | `Executor`, `StanLirRunner`, flat `VmFunc` bytecode interpreter, JIT bridge (`JitRunner`). |
| [`runtime/src/jit_veclift.hpp`](../runtime/src/jit_veclift.hpp), [`jit_veclift.cpp`](../runtime/src/jit_veclift.cpp), [`jit_veclift_ops.cpp`](../runtime/src/jit_veclift_ops.cpp), [`jit_veclift_vec.cpp`](../runtime/src/jit_veclift_vec.cpp), [`jit_veclift_block.cpp`](../runtime/src/jit_veclift_block.cpp), [`jit_helpers.cpp`](../runtime/src/jit_helpers.cpp) | The JIT: lowers StanLIR-Core to veclift IR (scalar ops, vector loops, 64-lane block loops) and holds the helpers that generated code calls. |
| [`libs/veclift/`](../libs/veclift/README.md) | SSA IR, optimizer, register allocator, and the ARM64, x86-64 and WebAssembly code generators. |
| [`runtime/stdlib/`](../runtime/stdlib/README.md) | Stan-authored stdlib functions (`.stanfunctions`), `@vjp` pullbacks, and generated MIR/kernel tables. |
| [`runtime/kernels/`](../runtime/kernels/), [`runtime/src/dense_blas.cpp`](../runtime/src/dense_blas.cpp) | Precompiled C++ kernels (`densities.cpp`, `elementwise.cpp`, `constrain.cpp`, `matrix_fns.cpp` and its `matrix_*.cpp` pieces, `library_fns.cpp` and its `library_*.cpp` pieces, `probability_fns.cpp`, `ode.cpp`, etc.) and Accelerate BLAS/LAPACK dispatch. |
| [`runtime/src/reduce_sum.cpp`](../runtime/src/reduce_sum.cpp), [`stanlir_parfor.cpp`](../runtime/src/stanlir_parfor.cpp), [`row_kernel.cpp`](../runtime/src/row_kernel.cpp), [`whiten.cpp`](../runtime/src/whiten.cpp) | Deterministic within-chain parallelism (`reduce_sum`, `ParFor`, row-separable kernels) and Laplace whitening. |
| [`runtime/src/nuts.cpp`](../runtime/src/nuts.cpp), [`algorithms.cpp`](../runtime/src/algorithms.cpp), [`rng_draw.cpp`](../runtime/src/rng_draw.cpp) | NUTS sampler, Laplace/ADVI/Pathfinder/fixed_param services, shared RNG draws. |
| [`runtime/src/capi.cpp`](../runtime/src/capi.cpp), [`python/`](../python/), [`r/`](../r/), [`js/`](../js/), [`web/`](../web/) | Stable C ABI, Python ctypes package, R package (`r/src/stanli_capi.h` mirrors `capi.h`), npm package, and browser demo. |
| [`tools/`](../tools/), [`harnesses/`](../harnesses/), [`tests/`](../tests/) | CLI binaries (`stanli_check`, `stanli`/`stanli_run`, `bench_grad`, `execution_manifest`), codegen/verification scripts, conformance harnesses, and C++/JS tests. |

For a quick code tour, start with [`stanlir.hpp`](../runtime/include/stanli/stanlir.hpp),
[`optable.hpp`](../runtime/include/stanli/optable.hpp),
[`stanlir_pipeline.cpp`](../runtime/src/stanlir_pipeline.cpp), and
[`runtime/src/README.md`](../runtime/src/README.md).

## The IR and kernel contract

The kernel-facing types in
[`kernel_types.hpp`](../runtime/include/stanli/kernel_types.hpp) are kept
minimal:

- `KernelShape`: one call's opcode, variant, input and output lengths
  (up to six inputs), integer immediates (`idata`), and opaque payload
  (`udata`, e.g. ODE specs). Kernels size their scratch and state from it.
  For a call with dynamic extents, the lengths are the bound capacities,
  not the live lengths of one evaluation.
- `KernelCtx`: raw `double*` and length for each input, output, adjoint, and
  private scratch, plus a pointer to `EvalState` / `ScratchArena` for
  O(1) bump-allocated temporary buffers (`ScratchMark`).

Each `CallKernel` op carries a `KernelSite` with its opcode, bound lengths,
immediates, and **variant byte**. Density kernels interpret the variant byte as
a `DensityMode`: which arguments are active (differentiated), whether the call
is elementwise, and whether `~`-style `propto` constant dropping is enabled.
(Bugs in `variant` leave gradients exact while shifting `lp__` by a constant —
only a direct `lp__` comparison against CmdStan catches them.)

A kernel in [`optable.hpp`](../runtime/include/stanli/optable.hpp) provides
these function pointers, among other optional metadata:

```cpp
struct Kernel {
  void (*forward)(KernelCtx&);                     // writes ctx.out, stashes partials
  void (*backward)(KernelCtx&);                    // accumulates into ctx.in_adj[k]
  int64_t (*scratch_size)(const KernelShape&);     // doubles needed
  KernelState* (*make_state)(const KernelShape&);  // optional mutable state
};
```

`make_state` may be null. When it is set, each runner calls it once per
kernel site and passes the result to every call as `ctx.state`.

Rules every kernel and pass must uphold:

- **Check for null `in_adj[k].data`.** Null means input `k` is data; skip it.
- **Preserve floating-point summation order.** stanli targets bitwise or tight
  ULP parity with CmdStan (`-ffp-contract=off` is enabled on Stan Math builds).
  Reordering a sum can pass a `1e-9` corpus check while failing
  [`test_matvec.cpp`](../tests/test_matvec.cpp) at 1 ULP.
- **Keep scratch private.** Never alias scratch across ops; use `ScratchMark`
  on `EvalState`'s `ScratchArena` for transient work inside a kernel call.
- **Never clobber live values needed by backward.** Any pass that reuses
  storage in place must prove no backward step reads the overwritten value, and
  any value-only mode must close the reverse gate so `reverse()` cannot consume
  an incomplete tape.
- **Mutation-test safety guards.** When adding a guard or invariant, break it
  on purpose to confirm the new test fails before restoring it.

## Adding or modifying a function

First decide which layer owns the function:

1. **Stan-authored stdlib (`runtime/stdlib/`) — preferred for densities,
   distributions, and pure Stan Math functions.**
   Write or edit the `.stanfunctions` file under `runtime/stdlib/scalar/`,
   `matrix/`, or `special/` (using `@vjp(pullback_fn)` when a hand-written
   derivative avoids cancellation). `stanc --stdlib` compiles it to the
   embedded portable MIR (`runtime/stdlib/gen/stdlib_mir.inc`), which the
   StanLIR passes inline; no C++ kernel is generated. Regenerate after edits:
   ```sh
   python3 tools/stdlib_emit/gen_stdlib_mir.py
   ```
   See [`runtime/stdlib/README.md`](../runtime/stdlib/README.md) for the full
   conventions, intrinsics, check ordering, and tests.

2. **Transformed-data-only (MIR interpreter).**
   A function that appears only in `transformed data` needs no StanLIR form or
   kernel: add a branch to `eval_fun` in
   [`runtime/src/mir_interp.cpp`](../runtime/src/mir_interp.cpp), or for `_rng`
   functions to [`runtime/src/rng_draw.cpp`](../runtime/src/rng_draw.cpp).
   Generated quantities and solver callbacks lower to StanLIR and have no
   interpreter fallback.

3. **Native C++ kernel.**
   - For simple scalar densities, CDFs, or unary/binary math functions, add one
     entry to the matching X-macro list in
     [`optable.hpp`](../runtime/include/stanli/optable.hpp) — this generates
     the opcode, registration, and
     [`function_registry.cpp`](../runtime/src/function_registry.cpp) entry
     together.
   - For general kernels: add an opcode in `optable.hpp`, implement the kernel
     in [`runtime/kernels/`](../runtime/kernels/) (wrapping Stan Math via
     [`legacy.hpp`](../runtime/include/stanli/legacy.hpp) when a native port is
     not yet needed), register its signature in `function_specs()` in
     `function_registry.cpp`, and add a parity test (see
     [`tests/test_lower.cpp`](../tests/test_lower.cpp) and
     [`tests/test_adjoint.cpp`](../tests/test_adjoint.cpp)).
   - Verify with `build-rel/execution_manifest model.mir data.json --program`
     that lowering and passes emit the expected op, and check ULP parity with
     `harnesses/fn_sweep.py deps/cmdstan --filter yourfn`.

4. **StanLIR op schema changes.**
   If you add or modify an IR op kind, edit `tools/ir_schema/ops.py` and run
   `python3 tools/ir_schema/gen_ir.py` to regenerate `stanlir_ops_gen.hpp`.

## Building

Developer builds on Linux and macOS use `clang`/`clang++` (C++17). The native
JIT is C++ too, so no other toolchain is needed. CMake builds it by default on
ARM64 and x86-64; configure with `-DSTANLI_ENABLE_JIT=OFF` for an
interpreter-only build.

### One-command setup

```sh
./tools/dev_setup.sh               # pinned stanc3 (embedded) + build/build-rel + ctest
./tools/dev_setup.sh --no-embed    # standalone stanli-compile (required on Windows ARM64)
./tools/dev_setup.sh --corpus      # + posteriordb and CmdStan
./tools/dev_setup.sh --conformance # + Stan conformance reference stack (.venv-conformance)
./tools/dev_setup.sh --all
```

### Manual CMake + Ninja build

```sh
./tools/dev_setup.sh --no-build
build_jobs=$(tools/build_jobs.sh)
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DSTANLI_EMBED_STANC=ON \
  -DSTANLI_DEBUG_SWITCHES=ON
cmake --build build --parallel "$build_jobs"
ctest --test-dir build --parallel "$build_jobs"
```

`tools/build_jobs.sh` caps concurrency by CPU count and usable RAM (override
with `STANLI_JOBS=N` or `STANLI_JOB_MEMORY_GIB=N`). Embedded `stanc3` objects
live under `deps/stanc3/embed/<hash>/` so switching branches does not clobber
them; configure verifies their provenance stamp automatically.

### Browser WebAssembly build

Requires Emscripten (`emcc`), Node, and `stancjs` dependencies:

```sh
./tools/build_web.sh
```

### Local Python and R dev installs

Build `stanli_shared` first (`cmake --build build-rel --target stanli_shared`),
then point the language binding at it:

```sh
# Python (editable install using the local shared library)
cp build-rel/libstanli.* python/stanli/_bin/
pip install -e python --no-build-isolation

# R (source install pointing at the local runtime library)
STANLI_RUNTIME="$PWD/build-rel/libstanli.so" R CMD INSTALL r
```

On macOS replace `.so` with `.dylib`. If you edit `runtime/include/stanli/capi.h`,
sync the R package's copy (`cp runtime/include/stanli/capi.h r/src/stanli_capi.h`)
and run `tools/check_r_capi_copy.sh`. Then regenerate the Python package's
ctypes bindings (`python3 tools/gen_python_abi.py`), which writes
`python/stanli/_abi.py` from `capi.h`, `cli.h` and the `extern "C"` block of
`function.hpp`. Do the same after editing either of those two headers.

### Developer switches (`STANLI_DEBUG_SWITCHES`)

Diagnostic and override environment variables (`STANLI_NO_DATA_PRELOAD`,
`STANLI_NO_ODE_DIRECT_RK`, `STANLI_DISABLE_FUSED_GLM`, `STANLI_NO_ACCELERATE`,
`STANLI_PARALLEL_WA`, `STANLI_DUMP_PASSES`, `STANLI_EXECUTION_REPORT`,
`STANLI_PROFILE`, and `STANLI_NO_VECTORIZE_LOOPS` and `STANLI_NO_BLOCK_LOOPS`,
which keep every loop a loop or run every loop one trip at a time, to compare
schedules over the corpus with `harnesses/ab_bench_corpus.py --arm-env`) are
read through `debug_env()` in
[`debug_switch.hpp`](../runtime/include/stanli/debug_switch.hpp). They are
compiled out when `STANLI_DEBUG_SWITCHES=OFF` (the release default) and enabled
when `ON` (set by `dev_setup.sh`).

### Tests that need developer switches

Tests that require switches carry the CTest
label `debug_switches` (`STANLI_DEBUG_SWITCH_TESTS` in `CMakeLists.txt`, or
`DEBUG_SWITCHES_ONLY` on `stanli_add_test`) and skip in OFF builds via
`SKIP_WITHOUT_DEBUG_SWITCHES()` in
[`tests/env_helpers.hpp`](../tests/env_helpers.hpp):

```sh
ctest --test-dir build -L debug_switches
```

`STANLI_VERIFY_IR`, `STANLI_NO_INTERPRETER`, `STANLI_NO_FUSED_DENSITY`, and
the `STANLI_JIT_FORCE`, `STANLI_JIT_SYNC`, `STANLI_JIT_STATS` and
`STANLI_DISABLE_JIT` variables are always compiled in and work in every build.

## Debugging, inspection, and profiling

- **`stanli_check`** ([`tools/stanli_check.cpp`](../tools/stanli_check.cpp)):
  runs one deterministic gradient evaluation. Pass `--interp` to compare
  against the MIR interpreter with finite differences
  ([`tools/check_interp.py`](../tools/check_interp.py)), or `--cross` for
  cross-path checks.
- **`stanli`** and **`stanli_run`** ([`tools/stanli_run.cpp`](../tools/stanli_run.cpp),
  [`tools/cli/`](../tools/cli/)): one program under two names. It runs a
  model with CmdStan's arguments and every method, writes CmdStan CSV files
  or plain CSV on stdout, and summarizes or diagnoses CSV files
  ([command line](cli.md)). `--threads-per-chain N` enables within-chain
  `reduce_sum` parallelism.
- **`execution_manifest`**
  ([`tools/execution_manifest.cpp`](../tools/execution_manifest.cpp)):
  prints JSON describing which engines, kernels, and callbacks a model uses.
  Pass `--program` to dump the final StanLIR `log_prob` and `write_array`
  programs as deterministic text — usually the first thing to diff when
  changing lowering or passes. Pass `--forbid-mir` to assert the MIR
  interpreter is never constructed.
- **`bench_grad`** ([`tools/bench_grad.cpp`](../tools/bench_grad.cpp)):
  measures warm gradient time, or file-to-bound-executor prep time and peak RSS
  with `--prep` (`STANLI_PROFILE_PREP=1` prints per-stage compile timings).
- **Op-level profiling (`STANLI_PROFILE=1`)**: forces the `VmFunc` bytecode VM
  and records per-op counts, self/total CPU-counter times, tape pushes/pops,
  and loop trips ([`stanlir_profile.hpp`](../runtime/include/stanli/stanlir_profile.hpp)).
  The bytecode VM emits profiling instructions only when profiling is enabled,
  so unprofiled runs pay zero overhead.
  Use [`tools/profile_report.py`](../tools/profile_report.py) to compare before
  and after:
  ```sh
  python3 tools/profile_report.py run eight_schools_noncentered --out base.jsonl
  # rebuild with your change
  python3 tools/profile_report.py run eight_schools_noncentered --out cand.jsonl
  python3 tools/profile_report.py diff base.jsonl cand.jsonl --role reverse
  ```
- **MIR dumps (`STANLI_DUMP_PASSES=<dir>|-`)**: writes the input portable MIR
  (`mir.txt`, or to stdout with `-`).

### JIT switches

These four variables work in every build. Each one is on when it is set to
`1`, `true`, `yes` or `on`. They change speed and what stanli prints, not
results.

- `STANLI_DISABLE_JIT=1` turns the JIT off, so every program runs in the
  interpreter.
- `STANLI_JIT_FORCE=1` compiles every program, however small it is.
- `STANLI_JIT_SYNC=1` compiles on the thread that runs the program, instead
  of on a background worker.
- `STANLI_JIT_STATS=1` prints one line for each compile and a summary at
  exit.

The JIT must give the interpreter's results bit for bit, apart from the
sign bit of a NaN that arithmetic produces. To check a change, run
`test_jit_bits` and `verify_refs.py`.

The switches below are developer switches: they work only in builds with
`-DSTANLI_DEBUG_SWITCHES=ON`. The code that reads them is in
`runtime/src/jit_veclift*.cpp`.

- `STANLI_CPP_JIT_TARGET=avx2|sse41|sse2` picks the x86-64 tier (default:
  the best tier that the CPU has). It has no effect on other CPUs.
- `STANLI_CPP_JIT_WHY=1` prints each op that falls back to the interpreter,
  and the plan of each block program.
- `STANLI_CPP_JIT_COUNT=1` counts the calls of each fallback at run time and
  prints the counts when the code is freed.
- `STANLI_CPP_JIT_LIST=1` lists every op and marks the ones that the JIT
  lowers natively.
- `STANLI_CPP_JIT_DUMP_IR=1` prints the veclift IR as the JIT builds it.
  `STANLI_CPP_JIT_DUMP_OPT=1` prints it after veclift's optimizer, with the
  memory tags, the hoisted loads and the cells that loops keep in registers.
- `STANLI_CPP_JIT_DUMP_CODE=<path>` writes the machine code of entry n to
  `<path>.<n>` (for `llvm-objdump -D -b binary`). It also prints the address
  where each entry runs, so that you can place `perf` samples.
- `STANLI_CPP_JIT_NO_HOIST=1` turns off veclift's hoisting of loads and
  pure ops that do not change inside a loop.
- `STANLI_CPP_JIT_NO_PROMOTE=1` turns off veclift's promotion of memory
  words to registers across loops. Promotion runs on AArch64 and x86-64.
- `STANLI_CPP_JIT_LOOP_ALIGN=<n>` starts each hot loop header at a multiple
  of n bytes (0: no padding; default: veclift's choice for the target).
- `STANLI_CPP_JIT_TIMES=1` prints the IR size of each entry and the time
  that each compile phase takes.
- `STANLI_CPP_JIT_NO_BLOCK=1` keeps loops that could become block loops as
  ordinary loops.
- `STANLI_CPP_JIT_FORCE_SLOW=1` sends every op that has a fast path and a
  slow path (an index check, or scratch memory for a kernel) down its slow
  path. The slow path is the interpreter's helper, and it must give the same
  results.
- `STANLI_CPP_JIT_NATIVE_LIMIT=<n>` lowers only the first n ops natively and
  leaves the rest to the interpreter. Use it to find the op that causes a
  mismatch by bisection.

## Testing and verification

### Core C++ and corpus checks

```sh
build_jobs=$(tools/build_jobs.sh)
cmake --build build-rel --parallel "$build_jobs"
STANLI_VERIFY_IR=1 ctest --test-dir build-rel --parallel "$build_jobs"
python3 tools/verify_refs.py deps/posteriordb --check build-rel/stanli_check --jobs 8
```

`STANLI_VERIFY_IR=1` enables structural IR verification after every pass and
before execution in release builds (it is on by default in debug builds).
`verify_refs.py` replays the recorded CmdStan corpus (`lp__`, gradients, and
`write_array` across posteriordb, regressions, brms, cogmod, ctsem,
examplemodels, stanguide, and CRAN packages in
[`tools/corpus_inventory.py`](../tools/corpus_inventory.py)). Add `--wa-report`
for generated-quantities coverage or `--wa-headers deps/cmdstan` for live
column-name checks.

### JIT, WASM, and hygiene gates

```sh
# The JIT against the interpreter, and veclift's own tests
ctest --test-dir build-rel -R 'test_stanli_jit|test_jit_bits'
ctest --test-dir build-rel -L veclift

# Browser WASM JIT parity (interp, SIMD128, scalar, CSP fallback, async compile)
node tests/test_wasm_jit_parity.cjs
python3 tools/verify_refs.py deps/posteriordb \
  --check tools/wasm_check.sh --target-platform 'WebAssembly wasm32' \
  --no-wa --skip nn_rbm1bJ100

# Formatting, codegen, ABI, and ISA baseline checks
./tools/format.sh --check
python3 tools/ir_schema/gen_ir.py --check
python3 tools/gen_docs.py --check
python3 tools/stdlib_emit/gen_stdlib_mir.py --check
tools/check_r_capi_copy.sh
python3 tools/gen_python_abi.py --check
python3 tools/check_isa_baseline.py build-rel/libstanli.so
```

### Targeted checks (ASan, fuzzing, conformance, densities, ULP ledger)

- **AddressSanitizer** (run when touching pointers, `Eigen::Map`, frames, or
  the tape; uses standalone `stanli-compile`):
  ```sh
  asan_jobs=$(STANLI_JOB_MEMORY_GIB=12 tools/build_jobs.sh)
  cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DSTANLI_SANITIZE=address,signed-integer-overflow \
    -DSTANLI_DEBUG_SWITCHES=ON \
    -DSTANLI_PORTABLE_COMPILER="$PWD/deps/stanc3/stanli-compile"
  cmake --build build-asan --parallel "$asan_jobs" && \
    ctest --test-dir build-asan --parallel "$asan_jobs"
  ```
- **Fuzzing** (`tests/fuzz/`, requires LLVM Clang for libFuzzer):
  ```sh
  cmake -B build-fuzz -DCMAKE_BUILD_TYPE=None -DCMAKE_CXX_FLAGS="-O1 -g1" \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DSTANLI_SANITIZE=address,signed-integer-overflow -DSTANLI_FUZZ=ON
  cmake --build build-fuzz --target fuzz_manifest fuzz_lowrank fuzz_data
  mkdir -p /tmp/fuzz-manifest
  build-fuzz/fuzz_manifest -max_total_time=300 \
    -dict=tests/fuzz/manifest.dict /tmp/fuzz-manifest tests/fuzz/corpus/manifest
  ```
- **Stdlib density oracle**: build with `-DSTANLI_STAN_DENSITY_ORACLE=ON` (the
  default for `build/`) and run `ctest --test-dir build -R test_stdlib_density`
  to compare every stdlib scalar density against Stan Math across all activity
  masks and shapes.
- **Stan language conformance & sampling**:
  ```sh
  python3 tools/check_corpus_sampling.py --build build-rel
  python3 tools/sampler_trace.py deps/cmdstan deps/posteriordb eight_schools_noncentered
  .venv-conformance/bin/python harnesses/stan_conformance.py \
    --stanc deps/stanc3/stanc-pinned --cmdstan deps/cmdstan \
    --build build-rel --stanli-pythonpath python --filter log1p
  ```
  See [`harnesses/conformance/README.md`](../harnesses/conformance/README.md)
  for setup details. To re-record CmdStan references or `stanc3` good fixtures,
  use [`tools/verify_sample.py`](../tools/verify_sample.py) and
  [`tools/check_stanc3_good.py`](../tools/check_stanc3_good.py).
- **ULP ledger**: [`tests/ulp_ledger.json`](../tests/ulp_ledger.json) records
  high-precision reference values and platform bounds
  ([`tools/hp/README.md`](../tools/hp/README.md)). After updating it (e.g. via
  `tools/verify_refs.py --truth-bounds-from LOG...`), regenerate tables with
  `python3 tools/gen_docs.py`.

## Landing a change

`main` is protected; all work lands by pull request:

```sh
git checkout -b my-change
git push -u origin my-change
gh pr create --fill
gh pr merge --auto --merge
```

Pull requests run the Linux (`manylinux_2_28_x86_64`) and Windows (`win_amd64`)
native builds, CTest, recorded CmdStan replay (plus conditional macOS replay
when runtime/JIT paths change), installed Python/R checks, lint
(`clang-format`), and native/JS compiler
parity. Full multi-platform wheels, WASM,
benchmarks, ASan, and the R-version matrix run after merge (or on demand via
`gh workflow run wheels.yml --ref my-change`). See
[`TESTING.md`](../TESTING.md#the-checks) and [`AGENTS.md`](../AGENTS.md) for
the full check split and project priorities.
