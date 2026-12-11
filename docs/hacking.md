# Hacking on stanli

A guide for contributors: how the pieces fit together, which file owns
what, and recipes for the most common changes. It assumes you know
Stan. It does not assume you have worked on a compiler or an
interpreter; the handful of terms of art are explained as they come up.

Companion documents:

- [`docs/how-it-works.md`](how-it-works.md) explains the design and why
  an interpreter can outrun a compiled model. If you are here for the
  performance story rather than to change the code, start there.
- [`docs/internal/archive/graph-engine-optimizations.md`](internal/archive/graph-engine-optimizations.md)
  is history: the passes of the op-graph engine that StanLIR replaced, with
  the measurements behind them. None of it describes the current code.
- [`docs/benchmarks.md`](benchmarks.md) has the numbers.
- [`docs/lowering-walkthrough.md`](lowering-walkthrough.md) follows
  three small models through the layers described here: a regression, a
  branch on a parameter, and a recurrence.
- [`TESTING.md`](../TESTING.md) is the inventory of every oracle: what
  each one checks, what it gates, what it cannot see, and the known
  limits. Read it before changing anything a gate depends on.

## The idea, and five words for it

stanli never generates C++ for a model. Every library operation that a
Stan model can call (`normal_lpdf`, a matrix product, `exp` over a
vector) is compiled once, into the stanli library itself. Loading a
model translates it into a program in stanli's own small language,
StanLIR: arithmetic, loops and branches, plus calls of those
precompiled operations. Evaluating the model means running that
program. stanli's interpreter runs it, and a build that includes the
Cranelift JIT also translates a program that runs often into machine
code (see [StanLIR programs](#stanlir-programs)).

Five terms cover most of the vocabulary in this document and in the
code:

- A **kernel** is the precompiled C++ function that does the work of
  one library operation. Each kernel has an **opcode**, a number that
  names it. [`optable.hpp`](../runtime/include/stanli/optable.hpp) lists
  every opcode once.
- **StanLIR** is the language of the programs. A StanLIR program is a
  list of **ops**: arithmetic on typed values, `For`, `While` and `If`
  ops that hold nested lists of ops, and `CallKernel` ops that call a
  kernel. [`stanlir.hpp`](../runtime/include/stanli/stanlir.hpp) defines
  it.
- **Lowering** is the translation from the Stan compiler's output into
  StanLIR. Compiler people call any translation from a richer form into
  a simpler one "lowering", and call the simpler form an **IR**
  (intermediate representation). StanLIR is stanli's IR.
- A **pass** is a function that rewrites a program into an equivalent
  program that runs faster.
  [`stanlir_passes.hpp`](../runtime/include/stanli/stanlir_passes.hpp)
  describes each one and what it may change in each floating-point mode.
- An **adjoint** is the derivative of the log density with respect to one
  value. The reverse sweep (below) computes the adjoints.

Gradients come from reverse-mode automatic differentiation, the same
technique CmdStan uses. Run the program forward and you have the log
density. Then go back through it: each op is handed the adjoint of its
output and converts it, by the chain rule, into contributions to the
adjoints of its inputs. At the start of the program, the adjoints of
the parameters are the gradient. The record of values that reverse mode
reads on the way back is called the **tape**. CmdStan builds a fresh
tape on every gradient evaluation, and that tape also records which
operations ran. stanli writes the reverse program once, at load:
[`stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp) turns the program for
the log density into a forward function, which also saves the values that the
reverse sweep needs, and a backward function. At each gradient the
forward function pushes those values onto a tape, and the backward
function reads them back. The tape holds values only, because the
backward function already contains the steps that use them, and its
storage stays allocated from one evaluation to the next.

## Life of a gradient

```
model.stan + data.json
  |  stanc3 parse/typecheck/Stan-Math transform (upstream OCaml)
  v  stanli-owned O1 + vectorize_loops policy (typed OCaml)
compiler/ocaml/stanli_pipeline.ml + portable_mir.ml
  |  canonical compact portable MIR v3
  v
decode_program (compact portable MIR)
  |  decoded into mir::Stmt / mir::Expr structs
  v
compile_model (lower.cpp, lower_direct.cpp, lower_host.cpp)
  |  data bound, transformed data run once, parameters laid out
  v
ir::lower_mir_model (stanlir_lower_mir.cpp)
  |  one StanLIR program for log_prob, one for write_array
  v
StanLIR passes, then reverse-mode AD
  |  folding, CSE, per-trip data tables, GLM fusion, ...;
  |  log_prob gets a forward and a backward function
  v
Executor (stanlir_model_runner.hpp) -> ir::StanLirRunner
  |  the interpreter, or Cranelift code once the program has run enough
  v
forward function    = log density
backward function   = gradient
```

Step by step:

1. **stanc3 and the stanli OCaml pipeline compile the model.** stanli builds
   stanc3 from its fork, [seantalts/stanc3](https://github.com/seantalts/stanc3)
   (`STANC3_SRC_REPO` and `STANC3_SRC_SHA` in
   [`deps/pins.env`](../deps/pins.env)): the stanc3 release CmdStan uses
   (`STANC3_UPSTREAM_SHA`) plus a few compiler commits on its `stanli`
   branch. It parses and typechecks with the same code CmdStan uses.
   [`stanli_pipeline.ml`](../compiler/ocaml/stanli_pipeline.ml) owns stanli's
   optimization policy: upstream O1 plus the separately selected upstream
   `vectorize_loops` pass. Every model gets O1, without O1's function
   inlining: user function calls stay calls in the MIR. The runtime inlines
   every call itself when it lowers the model. It knows the data then, so an
   argument that is data makes the matching formal data in the body, as the
   `data` qualifier would. Three O1 passes that change no portable MIR
   (`optimize_soa`, `allow_uninitialized_decls` and `block_fixing`) are off.
   The pipeline passes the selected typed MIR value to
   [`portable_mir.ml`](../compiler/ocaml/portable_mir.ml), which encodes the
   runtime's consumed slice. [`compiler/native/`](../compiler/native/) is the
   callback linked into native libraries; [`compiler/js/`](../compiler/js/)
   exports the same pipeline through js_of_ocaml and provides the CLI entry
   point cross-built for Windows as `stanli-compile.exe` for the parity gate
   (Windows ARM64 development builds compile it natively). The CLI prints MIR
   on stdout and messages for people on stderr; with `--messages-json PATH`
   it also writes `{"warnings": [...]}` to PATH, which the Python, R and
   native-tool callers read. `--passes none` gives the unoptimized MIR and
   `--passes LIST` runs only the named passes, for comparing the optimizer
   with unoptimized output.

   One of the fork's commits fixes integer folding. Upstream's partial
   evaluator folds with the host OCaml `int` width (63 bits natively and 32
   bits under js_of_ocaml), even though Stan integer literals and the portable
   contract are int32. The fork computes folds in `Int64`: representable int32
   results still fold, while an overflowing expression remains in MIR for
   runtime evaluation. The producer parity gate covers that no-fold path so
   the correction cannot silently disappear.

2. **[`mir_decode.cpp`](../runtime/src/mir_decode.cpp) decodes the MIR.**
   Native embedded compilation, the browser and R JavaScript compiler, and
   `stanli-compile` emit the stanli-owned compact portable format, and the
   runtime reads nothing else. It decodes into plain C++ structs
   (`mir::Stmt`, `mir::Expr`) and runs name resolution and validation
   (`mir_reader.cpp`). Anything it does not recognize is a loud error, never
   a guess. Stock stanc's `--debug-optimized-mir` s-expressions are refused
   with a message that names the supported compilers.

   The Windows x64 wheel and R runtime link the compiler into `stanli.dll`
   like the other releases, so no separate program is started (endpoint
   security software blocked a shipped `stanli-compile.exe`, #669). The
   `stanc-embed-windows` CI job builds the embed archive natively, and the
   `win_amd64` job links it with MinGW GCC. The cross-built
   `stanli-compile.exe` is still built for the parity gate but is not
   packaged. Native R without an embedded compiler, such as a source build,
   uses `stanli-compile` beside the runtime
   ([its command line](stanli-compile.md)), and otherwise the bundled
   JavaScript compiler through V8, or QuickJSR when V8 is missing. A failure from the selected compiler is
   surfaced without trying another.

3. **[`compile_model`](../runtime/src/lower.cpp) prepares the data.** It
   hands the decoded program to
   [`lower_direct.cpp`](../runtime/src/lower_direct.cpp). The host there
   ([`lower_host.cpp`](../runtime/src/lower_host.cpp)) binds the data,
   runs transformed data once in the MIR interpreter described below,
   evaluates sizes and data-only expressions, lays out the unconstrained
   parameters, names the output columns, and prepares the calls of ODE,
   DAE, algebra and quadrature solvers
   ([`lower_solver_hooks.cpp`](../runtime/src/lower_solver_hooks.cpp)).
   `write_array` is lowered from the prepared data, so in a build with
   threads and a model with enough to lower on both sides it is lowered on a
   second thread beside the log density and joined before
   `compile_model` returns. `CompileOptions::parallel_write_array` (and
   `parallel_write_array` in the C ABI's `stanli_model_opts`, or
   `bench_grad --parallel-wa=`) chooses: `Off` lowers the two one after the
   other and `Force` always uses the second thread. Left at `Auto`, the
   developer switch decides: `STANLI_PARALLEL_WA=0` is `Off`, `1` or `force`
   is `Force`, and any other value but `auto` is `Off`.

4. **[`lower_mir_model`](../runtime/src/stanlir_lower_mir.cpp) writes one
   StanLIR program for each entry point.** The `log_prob` program reads
   the parameters with their Jacobians, then runs transformed parameters
   and the model block. The `write_array` program reads the parameters
   without Jacobians, then runs transformed parameters and generated
   quantities, forward only. A loop stays a loop: a `For`, or a `While`
   when its bound may change in the body or the body can leave early.
   When the lowerer cannot lower a loop body in that form, it lowers the
   model again with that loop unrolled. A call of a library function
   becomes a `CallKernel` op for the kernel that the function registry
   names. `~` statements follow CmdStan's dropped-constant rules (see
   "the variant byte" below). A `reduce_sum` in `log_prob` gets child
   programs for its partial sums
   ([`reduce_sum.hpp`](../runtime/include/stanli/reduce_sum.hpp),
   [native-reduce-sum.md](native-reduce-sum.md)). When the lowerer does
   not cover some code, it refuses the model with the reason. For code in
   `write_array` only, `compile_model` keeps `log_prob` and records the
   reason in `WriteArray::truncated`; the C API, BridgeStan and
   `stanli_run` then refuse the model with that reason, because their
   draws must carry every column, and `stanli_check` reports it at each
   point.

5. **The passes rewrite each program, and AD differentiates it.**
   `run_model_passes` in `stanlir_lower_mir.cpp` sets the order. For
   `log_prob`, fast mode first unrolls small density loops, and every mode
   then records its loops once with data known and parameters unknown, and
   replaces each by a loop over table rows (`pass_loop_data_tables`). Both
   programs then go through `run_stanlir_passes`: dead-code removal,
   splitting of target sums, store forwarding, constant folding and
   loop-invariant hoisting, common-subexpression elimination, the fusion
   of a GP covariance kernel with the jitter on its diagonal, shared
   eigendecompositions and the selection of Accelerate kernels. `log_prob`
   then gets the fused GLM pass
   ([`stanlir_fuse_glm.cpp`](../runtime/src/stanlir_fuse_glm.cpp)), the
   observation collapse in fast mode
   ([`stanlir_collapse.cpp`](../runtime/src/stanlir_collapse.cpp)), and,
   when the build has no JIT or `STANLI_DISABLE_JIT` is set, a pass that
   turns simple loops into vector ops for the interpreter. stanli then
   turns a multiply whose only use is an add or a subtract in the same
   region, together with that add, into one fused multiply-add, in both
   programs ([TESTING.md](../TESTING.md#three-tiers)). Last, reverse-mode AD
   ([`stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp)) builds the forward
   and backward functions of `log_prob`.

6. **The [`Executor`](../runtime/include/stanli/stanlir_model_runner.hpp)
   runs the program.** It holds the parameters, the outputs and the
   gradient, and runs the program with one `ir::StanLirRunner`
   ([`stanlir_runner.hpp`](../runtime/include/stanli/stanlir_runner.hpp)),
   which owns the frame of values, the tape and a context for each kernel
   call. The runner interprets a program until the program has run a
   number of times that its static work decides: once for a long program
   or a loop of unknown length, 16 times for a short one. Then, in a
   build with the JIT, a worker thread compiles the program while the
   runners keep interpreting, and each runner switches to the Cranelift
   code at the start of its next evaluation once the code is ready. Both
   give the same bits. When the program has as many runners as the process
   has cores (chains on every core), the runner that reaches the count
   compiles instead, so that the worker does not take a core from them. `STANLI_DISABLE_JIT=1` keeps the interpreter. Copies of an `Executor`
   share the program and keep their own parameters, outputs and runner.

7. **Forward, then reverse.** The forward function computes the log
   density and pushes onto the tape what the backward function needs. A
   kernel call may also save partial derivatives in its scratch space on
   the tape. The backward function runs the ops in reverse order, and each
   kernel call adds its output's adjoint, through the chain rule, into
   its inputs' adjoints. The unconstrained parameters are the program's
   first input, in declaration order, so the finished gradient is one
   contiguous vector.

To follow three small models through these layers, read
[lowering-walkthrough.md](lowering-walkthrough.md).

## Layout

| Path | Owns |
|---|---|
| [`runtime/include/stanli/`](../runtime/include/stanli/) | Public headers. [`stanlir.hpp`](../runtime/include/stanli/stanlir.hpp) defines the IR; [`kernel_types.hpp`](../runtime/include/stanli/kernel_types.hpp) defines what a kernel sees. |
| [`compiler/portable_ir/SCHEMA.md`](../compiler/portable_ir/SCHEMA.md), [`compiler/ocaml/`](../compiler/ocaml/) | The stanli-owned portable MIR contract, shared optimization policy, and typed-OCaml encoder. |
| [`compiler/native/`](../compiler/native/), [`compiler/js/`](../compiler/js/) | Thin native callback, js_of_ocaml, and Windows CLI entry points around the shared OCaml pipeline. |
| [`runtime/src/mir_decode.cpp`](../runtime/src/mir_decode.cpp), [`portable_mir_reader.cpp`](../runtime/src/portable_mir_reader.cpp), [`mir_reader.cpp`](../runtime/src/mir_reader.cpp) | Decodes compact portable MIR into the MIR representation, then resolves names and validates it. |
| [`runtime/src/lower.cpp`](../runtime/src/lower.cpp), [`lower_direct.cpp`](../runtime/src/lower_direct.cpp), [`lower_host.cpp`](../runtime/src/lower_host.cpp), [`lower_solver_hooks.cpp`](../runtime/src/lower_solver_hooks.cpp) | `compile_model`: prepares the data, lays out the parameters and output columns, and asks the StanLIR lowerer for the two programs. |
| [`runtime/src/stanlir_lower_mir.cpp`](../runtime/src/stanlir_lower_mir.cpp), [`callback_compile.cpp`](../runtime/src/callback_compile.cpp) | The one MIR-to-StanLIR lowerer, for whole models, solver callbacks and standalone functions. |
| [`runtime/src/stanlir_passes.cpp`](../runtime/src/stanlir_passes.cpp), [`stanlir_fuse_glm.cpp`](../runtime/src/stanlir_fuse_glm.cpp), [`stanlir_collapse.cpp`](../runtime/src/stanlir_collapse.cpp) | The StanLIR passes. |
| [`runtime/src/stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp) | Reverse-mode AD on StanLIR, and the SLR1 serialization that the JIT reads. |
| [`runtime/src/stanlir_model_runner.cpp`](../runtime/src/stanlir_model_runner.cpp), [`stanlir_runner.cpp`](../runtime/src/stanlir_runner.cpp), [`stanlir_interp.cpp`](../runtime/src/stanlir_interp.cpp), [`stanlir_jit_runner.cpp`](../runtime/src/stanlir_jit_runner.cpp), [`rust/stanli_jit/`](../rust/stanli_jit/README.md), [`stanlir_profile.cpp`](../runtime/src/stanlir_profile.cpp) | Running a program: the `Executor`, the runner, the interpreter, the Cranelift JIT, and the interpreter's op profiler. |
| [`runtime/src/reduce_sum.cpp`](../runtime/src/reduce_sum.cpp), [`stanlir_parfor.cpp`](../runtime/src/stanlir_parfor.cpp), [`whiten.cpp`](../runtime/src/whiten.cpp) | `reduce_sum` child programs and their deterministic parallel loops; the change of variables for Laplace whitening (`whiten_program`). |
| [`runtime/src/row_kernel.cpp`](../runtime/src/row_kernel.cpp) | The fixed row partition of row-separable kernels (`row_plan`, `Kernel::row_cost`) and the dispatch of their chunks to a chain's team (`row_for`). |
| [`runtime/kernels/`](../runtime/kernels/) | The kernels: [`densities.cpp`](../runtime/kernels/densities.cpp), [`elementwise.cpp`](../runtime/kernels/elementwise.cpp), [`constrain.cpp`](../runtime/kernels/constrain.cpp), and friends. [`ode.cpp`](../runtime/kernels/ode.cpp) owns the canonical Stan Math solves and the direct all-double coupled RK path. [`matrix_fns.cpp`](../runtime/kernels/matrix_fns.cpp) and [`legacy_fns.cpp`](../runtime/kernels/legacy_fns.cpp) wrap stan-math functions that have no native kernel yet. |
| [`runtime/include/stanli/mir_interp.hpp`](../runtime/include/stanli/mir_interp.hpp) | The MIR interpreter: runs MIR directly, without lowering it. stanli uses it for transformed data at load time, for constrained inits ([`init_interp.cpp`](../runtime/src/init_interp.cpp)), for standalone functions that return a tuple or that the lowerer refuses ([`function.cpp`](../runtime/src/function.cpp)), and in `stanli_check --interp`. |
| [`runtime/src/rng_draw.cpp`](../runtime/src/rng_draw.cpp) | The RNG draws that the compiled `write_array` and transformed data share. `write_array` has no interpreter: generated quantities lower to StanLIR, or the model is refused. |
| [`runtime/src/nuts.cpp`](../runtime/src/nuts.cpp) | The sampler: Stan's own `adapt_diag_e_nuts`, configured to match CmdStan exactly. |
| [`runtime/src/capi.cpp`](../runtime/src/capi.cpp), [`capi.h`](../runtime/include/stanli/capi.h) | The C ABI. [`python/stanli/__init__.py`](../python/stanli/__init__.py) is a thin ctypes wrapper over it. |
| [`runtime/src/stanc_embed_c.cpp`](../runtime/src/stanc_embed_c.cpp), [`tools/stanc_embed/`](../tools/stanc_embed/) | The native OCaml-runtime bridge plus exact-source overlay, provenance, and the Windows cross-build and native embed tooling. |
| [`js/`](../js/), [`web/`](../web/) | The npm package (a one-call `sample()` over a worker) and the demo page. The worker loads `stanli-compiler.js` when a request carries Stan source. [`tools/build_web.sh`](../tools/build_web.sh) builds the page from the package, so the two cannot drift. |
| [`tools/`](../tools/) | Small programs and scripts; the important ones are listed below. |
| [`harnesses/`](../harnesses/) | Corpus sweeps that need a local posteriordb: [`fn_sweep.py`](../harnesses/fn_sweep.py), benchmarks. |
| [`tests/`](../tests/) | One `test_*.cpp` per subsystem, plus [`fixtures/`](../tests/fixtures/) with checked-in `.stan` sources. CMake generates ignored MIR before its consumers; run [`tools/gen_fixtures.sh`](../tools/gen_fixtures.sh) to do so explicitly. |

The tools you will reach for most:

- [`stanli_check`](../tools/stanli_check.cpp): one deterministic
  gradient evaluation, printed. With `--interp` it runs the whole model
  through the MIR interpreter instead, with a finite-difference gradient;
  [`tools/check_interp.py`](../tools/check_interp.py) compares the two
  ([the interpreter oracle](../TESTING.md#the-interpreter-oracle)).
- [`stanli_run`](../tools/stanli_run.cpp): a full sampling run,
  CmdStan-style CSV out.
- [`bench_grad`](../tools/bench_grad.cpp): gradient/forward timing. Pass
  `--prep` instead of an evaluation count to measure file-to-bound-executor
  preparation without warmup. It prints the preparation seconds, the
  parameter count, peak RSS in bytes after preparation (-1 where the
  platform has no getrusage), and the seconds of one gradient.
  `STANLI_PROFILE_PREP=1` prints `stanli_prep` rows to stderr: the
  runtime's MIR parsing and its whole compilation (`graph=compile`), and
  `bench_grad`'s own steps (`graph=driver`: reading and parsing the data and
  the MIR, compilation, `Executor` construction and warmup). For compile
  timing, use `graph=compile stage=total`: the enclosing driver row also
  includes the time to print the buffered rows.
- [`execution_manifest`](../tools/execution_manifest.cpp)
  `model.mir data.json`: JSON that says which engine runs each part of
  `log_prob` and `write_array`, which kernels each program calls, how each
  solver callback runs, and which parts ran in the MIR interpreter while
  the model compiled. `--forbid-mir` refuses to construct the MIR
  interpreter at all, which is stricter than `STANLI_NO_INTERPRETER`.
  `--execution-report` also emits the compiler's own manifest. The
  interpreter entries count constructions, not instructions or
  evaluations. With `--program` instead, it prints the prepared `log_prob`
  and `write_array` programs as text: every op of every function with its
  operands and value types, every kernel call with its immediates, and the
  constants. This is usually the first thing to look at, and two builds
  that prepare the same programs print the same text.
- `STANLI_EXECUTION_REPORT=1`: emit the same manifest through the diagnostic
  sink when a model compiles. `CompileOptions::execution_report`,
  `execution_report` in `stanli_model_opts`, `execution_manifest
  --execution-report` and `stanli_function_set_execution_report` for a
  standalone function handle turn it on without the environment. The C API
  and BridgeStan also emit a separate event that says which `write_array`
  they selected. The report describes the compiled structure; it adds no
  clocks or counters to evaluation. C++ diagnostic callers can open an
  `ExecutionTrace` scope around initialization, `write_array` or callback
  evaluation. Scopes are thread-local, and a nested scope counts what its
  inner scopes count. Call `trace.check()` after any speculative catches
  when you use its strict policy. A kernel's `derivative` field comes from
  the registered kernel; most kernels say `unclassified`, and a missing
  value never proves that a kernel builds no tape.
- `STANLI_DUMP_PASSES=<dir>`: a developer switch read by anything that
  compiles a model. Today it writes only the input MIR, as
  `<dir>/00-mir.txt` (an encoded `STANLI5:` document).
  `STANLI_DUMP_PASSES=-` writes it to stdout instead, between the lines
  `;; mir` and `;; end mir`. The StanLIR passes have a hook for a dump
  after each stage (`ModelPasses::after_stage` in
  [`stanlir_lower_mir.hpp`](../runtime/include/stanli/stanlir_lower_mir.hpp)),
  but `compile_model` does not connect it yet; `execution_manifest
  --program` prints the programs after all passes. `STANLI_DUMP_STAGES=<list>` selects stages by name; the MIR is
  the stage `mir`. `stanli_check` takes the same two as
  `--dump-passes=<list>` and `--dump-dir=<dir>`, and hands them to the
  runtime as `CompileOptions::dump_passes` and `dump_stages`.
- `STANLI_PROFILE=1`: a developer switch that profiles the interpreter op
  by op ([`stanlir_profile.hpp`](../runtime/include/stanli/stanlir_profile.hpp)).
  Every StanLIR runner built afterwards interprets, without the JIT, and
  counts for each op of each function how often it ran (an op of a block
  loop once per live lane), its time with and without the ops nested in it,
  and the tape elements it pushed and popped, and for each loop its trips.
  At exit it prints a table per function of each program through the
  diagnostic sink: `forward`, `reverse`, `values` (`log_prob<double>`) and
  `write_array`, and a solver callback as a program of its own. The tables
  list the op keys (kind with sub-op, or kernel opcode and call) and the ops
  with the most self time, the loops with their trips and the keys inside
  them, the tape by key, the adjoint array zeroed before each sweep and the
  `AdjZero` work, and the compensated folds: a key ends in ` folded` for a
  `kCompensated` op and in ` comp` for an op on a compensation cell. When
  [`stanlir_stage.hpp`](../runtime/include/stanli/stanlir_stage.hpp) is in
  the build, each op of a forward function also shows its stage
  (`data@1` is data stage, varying with a depth-1 loop), and the report
  lists the build- and data-stage ops that run at gradient rate and the ops
  in a loop deeper than their stage's. `STANLI_PROFILE_OUT=<file>` also
  writes the profile as JSON lines. A runner without the switch runs the
  code it ran before: the interpreter has a second instantiation of its
  dispatch loop, which `InterpRunner::run_or_throw` picks once per
  evaluation. Times come from the CPU's counter (the TSC on x86-64,
  `cntvct_el0` on arm64, 1 GHz on an M3 Ultra), and each op's time
  includes the profiler's own cost, which the first line of each table
  states (about 5 ns on an M3 Ultra; a sub-microsecond model runs about
  1.3x slower). `bench_grad MIR DATA [N] --profile [--points-file P]
  [--profile-out F]` profiles N gradients (by default, a quarter of a
  second of them) at the file's first point after one warm-up gradient, in
  every build. [`tools/profile_report.py`](../tools/profile_report.py)
  `run MODEL` does that for a corpus model at its reference point, `show`
  prints a saved profile, and `diff` compares two profiles key by key,
  which is how to find what a regression added. For example, at the parent
  of ebb142870 bones_model zeroed, read and flushed a 1768-element
  compensation cell on each of 442 outer trips:

  ```
  python3 tools/profile_report.py run bones_model --out base.jsonl
  # rebuild with the change
  python3 tools/profile_report.py run bones_model --out cand.jsonl
  python3 tools/profile_report.py diff base.jsonl cand.jsonl --role reverse
  island p0 reverse: base 608.604 us/run, candidate 272.202 us/run (2.24x faster)
    key                                   base count  cand count   base us   cand us  delta us  base elems  cand elems
    AdjZero comp                               886.0         2.0   124.869     0.069  -124.801     1562938          26
    AdjAccum.Whole                             443.0         1.0   117.270     0.017  -117.253      781469          13
    AdjRead comp                               443.0         1.0    86.931     0.012   -86.919      781469          13
  ```
- [`verify_refs.py`](../tools/verify_refs.py): replay the whole model
  corpus against recorded CmdStan values and report write_array coverage.
  Runs in CI; `--wa-headers` compares column names with a live CmdStan.
- [`verify_sample.py`](../tools/verify_sample.py): record those
  reference values (needs a CmdStan checkout).
- [`sampler_trace.py`](../tools/sampler_trace.py): compare sampler
  behavior against CmdStan.

For orientation, start with [`stanlir.hpp`](../runtime/include/stanli/stanlir.hpp)
(the IR) and [`optable.hpp`](../runtime/include/stanli/optable.hpp) (every
opcode, listed once). [`runtime/src/README.md`](../runtime/src/README.md)
maps the source files. Lowering begins in
[`lower.cpp`](../runtime/src/lower.cpp) (`compile_model`) and
[`lower_direct.cpp`](../runtime/src/lower_direct.cpp), and the StanLIR
itself comes from
[`stanlir_lower_mir.cpp`](../runtime/src/stanlir_lower_mir.cpp); a change
to what a model compiles to usually belongs there.
[`stanlir_model_runner.cpp`](../runtime/src/stanlir_model_runner.cpp) runs
the result. Transformed data and constrained inits go through the
[MIR interpreter](../runtime/include/stanli/mir_interp.hpp). The kernels are
repetitive by design: read one and you have read them all. Several files are
large, so run `wc -l` before opening one.

## The IR

A compiled model is one StanLIR program for `log_prob` and one for
`write_array` (see [StanLIR programs](#stanlir-programs) below). The types
that a kernel sees are in
[`kernel_types.hpp`](../runtime/include/stanli/kernel_types.hpp), kept
deliberately small:

- `Slot`: a flat buffer, described by a length.
- `Op`: an opcode, up to six inputs, one output (occasionally two: a
  constraint transform also produces its Jacobian term), integer
  immediates (`idata`: index arrays, dimensions, outcome counts), and an
  opaque payload (`udata`: e.g. ODE specifications). A kernel's
  `scratch_size` reads its sizes from an `Op` and its `Slot`s.
- `KernelCtx`: what a kernel sees at run time. A raw `double*` and a
  length for each input, the output, and each adjoint, plus scratch.

Each kernel call in a StanLIR program is a `CallKernel` op whose
`KernelSite` ([`stanlir.hpp`](../runtime/include/stanli/stanlir.hpp)) holds
the opcode, the variant byte, the immediates, the payload and the bound
lengths. `bind_kernel_site` sizes a site from the registered kernel.

### The variant byte

In Stan, `y ~ normal(mu, sigma);` is allowed to drop additive
constants from the log density, and which terms count as constant
depends on which arguments are parameters: if `sigma` is data, its
`log(sigma)` term is a constant and gets dropped; if `sigma` is a
parameter, that term must stay. CmdStan's generated C++ makes this
decision through template types at compile time. stanli's kernels are
compiled before your model exists, so the decision is made at lowering
time instead and carried on the op, in the `variant` byte. Density
kernels read and write it as a `DensityMode`
([`kernel_types.hpp`](../runtime/include/stanli/kernel_types.hpp)): which
arguments are being differentiated, whether the op writes the
elementwise form (each element's log density rather than their sum),
and whether `~`-style dropping (propto) is in effect. Every field is
written explicitly; a zero byte means no argument is active. The ODE,
DAE and quadrature kernels use `SolverActivity` the same way.

Bugs here are nasty in a specific way: the gradient stays perfect
while the log density is off by a constant. Sampling still works,
every gradient test passes, and only a direct comparison of `lp__`
against CmdStan notices.

## The kernel contract

A kernel is, at its core, three function pointers
([`optable.hpp`](../runtime/include/stanli/optable.hpp)):

```cpp
struct Kernel {
  void (*forward)(KernelCtx&);            // writes ctx.out, stashes partials
  void (*backward)(KernelCtx&);           // accumulates into ctx.in_adj[k]
  int64_t (*scratch_size)(const Op&, const Slot*);   // doubles needed
};
```

The rules:

- **`in_adj[k].data` may be null.** Null means input k is data and
  nothing needs its derivative. Skip it.
- **Add numbers in the same order the reference does.** Floating-point
  addition is not associative: `(a+b)+c` and `a+(b+c)` can differ in
  the last bit. stanli promises bitwise agreement with CmdStan on much
  of the test corpus, so several kernels deliberately sum in a
  particular direction to match the stan-math code they are checked
  against. The trap: a reordered sum usually still passes the corpus
  check at its 1e-9 tolerance, and fails
  [`test_matvec`](../tests/test_matvec.cpp) at 1 ULP (one "unit in the
  last place": the gap between a double and the next representable
  double). Bitwise parity is a feature. Do not trade it for a tidier
  loop. For the same reason the build compiles stan-math with
  `-ffp-contract=off`, so the compiler never fuses a multiply and an add.
- **Scratch is private.** Sized at bind by `scratch_size`, never
  touched by any other op. The usual use: `forward` stashes partial
  derivatives there so `backward` does not have to recompute them.

## StanLIR programs

A StanLIR program ([`stanlir.hpp`](../runtime/include/stanli/stanlir.hpp))
is a structured IR with typed values. `For`, `While` and `If` ops hold
their bodies as nested regions, so a loop stays a loop and a branch on a
parameter picks its arm anew at every evaluation. One lowerer,
[`stanlir_lower_mir.cpp`](../runtime/src/stanlir_lower_mir.cpp), turns
MIR into StanLIR for every front end below. Reverse-mode AD
([`stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp)) then rewrites a
program into a forward function, which records what the reverse pass
needs, and a backward function. Because the IR keeps its branches, the
backward reverses the arm that actually ran, as stan-math's autodiff
does for the code that CmdStan generates. The interpreter
([`stanlir_interp.cpp`](../runtime/src/stanlir_interp.cpp), behind
`StanLirRunner` in
[`stanlir_runner.hpp`](../runtime/include/stanli/stanlir_runner.hpp))
runs both functions on plain doubles. A library function without a
StanLIR form becomes a `CallKernel` op, which runs the kernel's own
forward and backward. Each derivative rule of a StanLIR op transcribes
the matching stan-math derivative expression for expression;
[`test_adjoint.cpp`](../tests/test_adjoint.cpp) holds the interpreter to
stan-math's `var` bit for bit.

Four front ends produce these programs:

- `lower_mir_model`, for a whole model's `log_prob` and `write_array`
  (see [Life of a gradient](#life-of-a-gradient)).
- `compile_callback_program`
  ([`callback_compile.cpp`](../runtime/src/callback_compile.cpp)), through
  `compile_ode_callback` and its siblings, for ODE and DAE right-hand
  sides, algebraic systems and 1D integrands. A solver calls such a
  program at times that it picks while it integrates. When the lowerer
  refuses a callback body in the model, the model is refused with the
  reason.
- The children of `reduce_sum`
  ([`reduce_sum.hpp`](../runtime/include/stanli/reduce_sum.hpp)): one
  program for each chunk of the partial sums.
- `compile_standalone_function`, for standalone Stan functions
  ([`function.cpp`](../runtime/src/function.cpp)), called from the C API
  and the R and Python bindings.

[`stanli_jit.h`](../runtime/include/stanli/stanli_jit.h) defines the C ABI
and the SLR1 serialization that the Cranelift JIT
([`rust/stanli_jit/`](../rust/stanli_jit/README.md)) reads. CMake builds
the JIT when `cargo` and `rustc` are on the `PATH`; on Windows that also
needs MinGW GCC with GNU ld (MSYS2 UCRT64), and the browser builds have
none. The runner switches a program to generated
code after the number of runs described in
[Life of a gradient](#life-of-a-gradient), and falls back to the
interpreter, with a recorded reason, when the build, the process or the
program rules generated code out. `STANLI_DISABLE_JIT=1` interprets every
program, `STANLI_JIT_FORCE=1` compiles every program before its first run,
`STANLI_JIT_SYNC=1` compiles on the thread that reaches the run count
instead of on the worker thread, and `STANLI_JIT_STATS=1` prints one line
per compilation and a summary at exit. These four work in every build. A
solver callback compiles on the calling
thread. On Windows the worker thread cannot be joined when the library
unloads: FreeLibrary (R's `dyn.unload`) runs the DLL's exit handlers under
the loader lock, and a thread needs that lock to exit. The Windows worker
therefore holds a reference to its own DLL, which keeps FreeLibrary from
unloading it during a compile, and ends when its queue is empty with
`FreeLibraryAndExitThread`; the next compile starts a new thread. After
FreeLibrary the DLL can stay loaded for as long as the compile in flight
takes. At process exit Windows ends the other threads first, and the exit
handler then leaves the worker alone. `test_jit_unload` covers the unload.
`bench_grad` compiles on the calling thread too, except with
`--prep`, so that its warm timings measure compiled code. The README of the crate lists where the
generated code and the interpreter can differ.

ODE right-hand sides have two paths. For active sensitivities, the
canonical path runs the compiled right-hand side as a stan-math `var`
function, and its Stan Math solve remains the oracle for every solver and
shape. A narrower, default-on RK45/CKRK path runs the same program's reverse
function to get local Jacobians. At each solver callback
it computes `f`, `J_y`, and `J_theta` on doubles, then advances one coupled
state containing the primal system and the active initial-state and parameter
sensitivity lanes. The coupled vector uses the same Boost tableau, controller,
error norm, observation schedule, and scalar accumulation order as the pinned
Stan Math implementation. Its observer writes values and the complete solution
Jacobian directly into the ODE kernel's output and scratch; the kernel's
backward is unchanged.

This ODE path fails closed. `exact_direct_callback`
([`stanlir_lower_mir.hpp`](../runtime/include/stanli/stanlir_lower_mir.hpp))
admits only programs whose every op rounds as its `var` overload does: kernel
calls, signed-zero-sensitive `fmax`/`fmin`, Table unaries outside the core
list and reductions that are not in order retain the canonical solve. BDF,
Adams, data-only solves, and malformed runtime shapes do too.
`STANLI_NO_ODE_DIRECT_RK=1`, set before the model is loaded, selects the oracle
without suppressing payload construction or eligibility diagnostics. Selection
is recorded in the ODE specification at lowering, so gradient evaluation does
not read the environment.

Do not confuse this with the rejected Phase 0 callback bridge. That experiment
wrapped generated rows in `precomputed_gradients_vari` callback results and
failed its speed gate. The direct RK path creates no callback vars or
precomputed-gradient nodes: generated reverse is only a local-Jacobian provider
inside an all-double coupled solve. The bridge remains stopped. Admission was
based on exact macOS arm64 model and synthetic results plus integrated 1.86x
and 1.80x oracle/direct gains on Lotka--Volterra and soil. Linux x86-64 exact
default/oracle agreement and the focused ODE tests remain a merge gate; do not
turn an architecture disagreement into a tolerance.

## The sampler

stanli does not reimplement NUTS.
[`nuts.cpp`](../runtime/src/nuts.cpp) delegates sampling to Stan's classes:
it instantiates the same
`adapt_diag_e_nuts` CmdStan uses. The driver reproduces CmdStan's initial
step size, dual-averaging center, initialization acceptance rules and
adaptation schedule. In particular, initial dual averaging is centered
on the requested step size before the step-size search.

[`test_sampler_parity`](../tests/test_sampler_parity.cpp) compares every
draw and diagnostic bitwise with Stan's actual sampling service, using
the same executor for numerical evaluation in both drivers. It covers
short and metric-adapting warmup, thinning, saved warmup, different chain
IDs, zero initialization, random generated quantities and continuation
after generated-quantity domain errors. The CLI and full-output C API
evaluate generated quantities on the sampler's RNG between saved draws,
matching CmdStan's stream schedule. Parameter-only APIs skip generated
quantities and can therefore follow different trajectories. This isolates
configuration from compiler numerics. Cross-compiler traces can still
split after tiny numerical differences.

Configuration bugs are invisible to every gradient test: the gradient
can be perfect at every point while the chain visits different points.
The broader oracle is [`tools/sampler_trace.py`](../tools/sampler_trace.py):
run the same model with the same seed under stanli and CmdStan, and
compare the sampler diagnostic columns distributionally.

## Where the bugs have lived

The bugs worth recording share a shape: the program looked right, its
size did not change, and the numbers were silently wrong.

- **A destructive write whose old value the backward still needs.** The
  op-graph engine that StanLIR replaced had an in-place pass that turned
  "copy the vector, then modify it" into "modify it in place", which
  destroys the old value. The reverse sweep runs after all forward
  writes, so such a write is safe only if no backward step reads the
  destroyed value. Before the engine checked this, eight corpus models
  were wrong by up to 1.7e+05 relative, with their op counts unchanged.
  Any StanLIR pass that lets a new value reuse the storage of an old one
  needs the same proof.
- **Propto inside the register machine.** Which constants `~` drops
  depends on which arguments are parameters (see the variant byte).
  The register machine that StanLIR replaced bound every value the same
  way and could not make that distinction, so it rejected a `~`
  statement inside a parameter-conditional region and told the user to
  write `target += normal_lpdf(y | mu, 1)` instead. StanLIR plans each
  density from the activity of its arguments and accepts the statement.
  The bug that the refusal prevented had a perfect gradient and an lp
  off by exactly log(2*pi)/2.
- **Reordered sums.** See the kernel contract. Cheap to do by
  accident, invisible in the corpus check, caught only by the ULP
  tests.
- **Modes that skip work.** `forward_value_only()` runs the program
  without saving what the backward function needs. It is safe because
  it closes the reverse gate: `reverse()` refuses to run without a fresh
  `forward()`, and `gradient()` always runs a complete forward first, so
  the skipped work can never be consumed. If you add a mode that skips
  work, write down why the skipped work cannot survive into a reverse
  sweep.

Any change that claims a safety property is expected to come with a
mutation test: break the guard on purpose, watch the test fail, put
the guard back. If the test still passes with the guard broken, the
test is not testing the guard. One mechanical trap while doing this:
delete the object file and `touch` the source before rebuilding,
because make's file-timestamp granularity can hand you a stale binary
and a green run that tested nothing.

## Adding a stan-math function

First decide where the function needs to run.

**Interpreter only.** A function that appears only in transformed
data never needs a kernel, because transformed data runs once, in the
MIR interpreter, and needs no gradient. Add a branch to `eval_fun` in
[`mir_interp.hpp`](../runtime/include/stanli/mir_interp.hpp), or for
`_rng` functions to
[`rng_draw.cpp`](../runtime/src/rng_draw.cpp). Generated quantities
and solver callbacks (ODE right-hand sides, for example) have no
interpreter, so a function that they call needs a kernel or a StanLIR
form. The interpreter fails loudly on anything
unhandled, and `python3 tools/verify_refs.py deps/posteriordb
--wa-report --check build-rel/stanli_check` reports what the corpus needs
that is still missing.

**A kernel.** Anything in the log density needs a StanLIR form or a
kernel, because those are the only paths with a backward. A function
that StanLIR does not compute itself becomes a `CallKernel` op.

For a density, a distribution function (the `_cdf` family), or a
scalar math function, a kernel is one line: add the function to the
matching X-macro list in
[`optable.hpp`](../runtime/include/stanli/optable.hpp)
(`STANLI_SCALAR_DENSITY_LIST` and friends). An X-macro is a C
preprocessor idiom: the list is written once and expanded several
times with different definitions of `X`, so that one line generates
the opcode, the kernel, its registration, and its entry in the
function registry
([`function_registry.cpp`](../runtime/src/function_registry.cpp)) that the
lowerer reads, so they cannot drift apart. Then check the result against
CmdStan: `harnesses/fn_sweep.py deps/cmdstan --filter yourfn`
generates a one-function model, compiles and runs it under CmdStan,
and reports the worst ULP difference.

Not every stan-math function fits the one-line path. The generated
density kernels call stan-math's own code with a recording scalar type
that computes in plain doubles and has no arithmetic operators, so a
function whose implementation does arithmetic on the scalar type
itself (`von_mises_cdf`, `wiener_lpdf`) fails to compile rather than
silently losing derivatives. Those go on `STANLI_TAIL_CDF_LIST` or
beside `wiener` instead, and get a nested var tape in
[`matrix_fns.cpp`](../runtime/kernels/matrix_fns.cpp);
[`docs/coverage.md`](coverage.md) says how to tell which list a
function belongs on.

Everything else takes four steps:

1. An opcode in
   [`optable.hpp`](../runtime/include/stanli/optable.hpp) and a kernel
   in [`runtime/kernels/`](../runtime/kernels/). For a stan-math
   function with no native port, wrap the stan-math call with
   [`legacy.hpp`](../runtime/include/stanli/legacy.hpp) (examples in
   [`matrix_fns.cpp`](../runtime/kernels/matrix_fns.cpp)): the wrapper
   runs stan-math's own autodiff inside the kernel, so it is correct
   by construction, and it can be replaced with a native kernel if it
   ever shows up in a profile.
2. An entry in `function_specs()` in
   [`function_registry.cpp`](../runtime/src/function_registry.cpp) (a
   `builtin(...)` entry, for example), which tells the lowerer which
   opcode a Stan function name and its argument shapes call.
3. A test in the matching `tests/test_*.cpp`, asserting parity against
   the same stan-math call on `var` (the house pattern is in
   [`test_lower.cpp`](../tests/test_lower.cpp)).
4. Run `build-rel/execution_manifest model.mir data.json --program` and
   check that the program calls the new kernel where you expect it. The passes
   rewrite aggressively, so check what actually lowered.

## C++ entry points

Native builds with embedded stanc expose a value-only function entry
point. `Function` compiles the source once; later calls bind named
`DataMap` arguments to the Stan formals and return a `DataMap::Entry`
with integer identity and logical dimensions.

```cpp
#include <stanli/function.hpp>

const std::string source = R"stan(
functions {
  vector affine(vector x, real a, real b) {
    return a * x + b;
  }
}
model {}
)stan";

stanli::Function affine(source, "affine");
stanli::DataMap args;
args.set_real_array("x", {1, 2, 4});
args.set_real("a", 2.5);
args.set_real("b", -1);
stanli::DataMap::Entry result = affine(args);  // {1.5, 4, 9}
```

`Function::from_mir(mir, name)` skips source compilation for cached
portable MIR and works in builds without embedded stanc.
Arguments are matched by formal name. This surface evaluates pure,
value-returning functions on doubles; `_lp`, void, RNG, and autodiff
entry points are not part of it.

Native C++, C, Python, R and `stanli_run` support opt-in within-chain
`reduce_sum` parallelism with reusable per-chain workers
([`native-reduce-sum.md`](native-reduce-sum.md)). Pass
`threads_per_chain=N` when you build the model (`stanli.Model()` in Python,
`stanli_model()` in R), or `--threads-per-chain N` to the CLI; the default is
one.

## Building

Developer builds on Linux and macOS use `clang` and `clang++` with
C++17, matching pull-request validation. The Linux and Windows release
wheels keep their GCC toolchains, and macOS uses AppleClang. One command
fetches the pinned dependencies, builds, and runs the tests:

```
./tools/dev_setup.sh               # build + tests + source-pinned stanc3, embedded in the library
./tools/dev_setup.sh --no-embed    # standalone stanli-compile instead (required on Windows ARM64, which has no release build)
./tools/dev_setup.sh --corpus      # + posteriordb and CmdStan
./tools/dev_setup.sh --conformance # + the Stan conformance reference stack
./tools/dev_setup.sh --all
```

Embedding the compiler is the default, and `--embed` selects it
explicitly. With `--no-embed`, setup builds `stanli-compile` from the
same pipeline and CMake copies it beside `stanli_check` and `stanli_run`,
including in `cmake --install` deployments; keep those executables
together when moving an installation. `--all` respects `--no-embed` in
either order. The tools also accept `--stanli-compile PATH`.
`--conformance` stages the standalone compiler with the
Python library when embedding is disabled, and makes the differential
Stan language sweep runnable locally; see
[`harnesses/conformance/README.md`](../harnesses/conformance/README.md).

The embedded compiler object and the vectorization probe live in
`deps/stanc3/embed/<key>/`, where `<key>` hashes the stanc3 pin, the OCaml
version and the files in `compiler/native`, `compiler/ocaml` and
`tools/stanc_embed`. Switching branches selects another directory instead of
overwriting the object. The OCaml headers and C link libraries it was built
against sit beside it. Configure with `-DSTANLI_EMBED_STANC=ON` to link the
object for the current tree, as `dev_setup.sh` does; the default, `OFF`,
builds without embedding. Every configure checks the object's provenance stamp and fails with the
rebuild command if it is missing or stale. A change to any of those inputs
reruns the configure on the next `cmake --build`. When
`STANLI_STANC_EXECUTABLE` is left at `deps/stanc3/stanc`, configure also
requires its `stanc.src` to match `STANC3_SRC_SHA` in `deps/pins.env`.
CmdStan references compile with `deps/stanc3/stanc-pinned` instead, built
from `STANC3_UPSTREAM_SHA` by
[`harnesses/conformance/build_stanc.sh`](../harnesses/conformance/build_stanc.sh),
so a fork commit never changes the oracle.
Old key directories are not pruned; delete `deps/stanc3/embed` to reclaim
the space.

On Windows, run `bash tools/dev_setup.sh` from Git Bash or MSYS2 Bash.
Setup reuses the installation providing `pacman` on `PATH`, or checks
`C:/msys64` and installs `MSYS2.MSYS2` with winget if absent. It prepends
the CLANG64 directories on x86_64, or the CLANGARM64 directories on ARM64,
to `PATH`. Pacman provides Git, Python, make, Clang, LLD and CMake, and a
missing opam comes from winget. Windows ARM64 needs `--no-embed` because
its OCaml compiler runs under x64 emulation while the runtime is native
ARM64. On x64, `tools/dev_setup.sh --embed --no-build` under MSYS2 CLANG64
is also how CI builds the embed archive that the release wheel links.
MinGW `RelWithDebInfo` builds use `-g1` to keep objects and
`.exe.debug` files small while retaining source lines and backtraces; use
`-DCMAKE_BUILD_TYPE=Debug` for full variable and type information.

Full native Windows setup runs in CI after pushes to `main` and on manual
dispatch, covering x64 embedding and ARM64 standalone deployment. Pull
requests run the fast setup contract tests, the `win_amd64` wheel build
and Windows compiler parity instead. Windows CI caches the OCaml toolchain and validated compiler
artifacts, keyed on compiler versions and the source pin, before building
C++. A failed compiler launch keeps the cache and reports the error; only
a successfully reported incompatible version replaces the switch. CI uses
`--no-build` for compiler preparation and `--no-test` to save the build
before a separate test step.

Or manually:

```
./tools/dev_setup.sh --no-build
build_jobs=$(tools/build_jobs.sh)
cmake -B build -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DSTANLI_DEBUG_SWITCHES=ON
cmake --build build --parallel "$build_jobs"
ctest --test-dir build --parallel "$build_jobs"
```

The runtime's `STANLI_*` environment variables that turn a pass off, force
an engine, set a tuning limit or print a diagnostic are developer switches,
read through `debug_env()` in
[`debug_switch.hpp`](../runtime/include/stanli/debug_switch.hpp). Examples
are `STANLI_NO_COLLAPSE`, `STANLI_NO_DATA_PRELOAD`,
`STANLI_NO_ODE_DIRECT_RK`, `STANLI_NO_QUADRATURE_DIRECT`,
`STANLI_DISABLE_FUSED_GLM`, `STANLI_NO_ACCELERATE`, `STANLI_PARALLEL_WA`,
`STANLI_DUMP_PASSES`, `STANLI_EXECUTION_REPORT` and `STANLI_PROFILE`. Build and tool
variables such as `STANLI_JOBS` are not. CMake's
`STANLI_DEBUG_SWITCHES` compiles them in. It defaults to OFF, which is what
the wheels, the R runtime and the browser builds ship: there a set switch is
ignored, with a one-time notice. `tools/dev_setup.sh` configures both of its
builds ON. Tests that set a switch carry the CTest label `debug_switches`. In
an OFF build a case that needs a switch skips itself and the rest of the test
runs; tests where no case can run are disabled. `ctest -L debug_switches` runs
them all in an ON build. See [Tests that need developer switches](#tests-that-need-developer-switches). `STANLI_NO_INTERPRETER`, `STANLI_ISA`, `STANLI_NO_FUSED_DENSITY`
and the four JIT switches (`STANLI_DISABLE_JIT`,
`STANLI_JIT_FORCE`, `STANLI_JIT_SYNC`, `STANLI_JIT_STATS`) are not developer
switches and work in every build.

`tools/build_jobs.sh` caps parallelism by CPU count and usable RAM: 4 GiB
per concurrent Stan Math compile on macOS and Windows, 6 GiB elsewhere,
with container limits honored. Override the result with `STANLI_JOBS=12`,
or raise the per-job budget with `STANLI_JOB_MEMORY_GIB` (the
AddressSanitizer recipe below uses 12 GiB). The measured scaling curve is
in [`notes/performance/build-performance.md`](../notes/performance/build-performance.md).

## Verifying a change

```
build_jobs=$(tools/build_jobs.sh)
cmake --build build-rel --parallel "$build_jobs" && \
  ctest --test-dir build-rel --parallel "$build_jobs"
python3 tools/verify_refs.py deps/posteriordb --check build-rel/stanli_check --jobs 8
```

The second command is the corpus replay: every model with a recorded reference
([TESTING.md](../TESTING.md#every-model) lists them), log density, every
gradient component and every `write_array` value, compared against recorded
CmdStan values.
That is the 119 runnable posteriordb posteriors, the lowering
regressions in [`tests/regressions/`](../tests/regressions/README.md), the brms
output in [`tests/brms/`](../tests/brms/README.md), cogmod's custom
brms families in [`tests/cogmod/`](../tests/cogmod/README.md), ctsem's
state-space template in [`tests/ctsem/`](../tests/ctsem/README.md),
programs from stan-dev/example-models in
[`tests/examplemodels/`](../tests/examplemodels/README.md), programs from the
Stan User's Guide in [`tests/stanguide/`](../tests/stanguide/README.md), and
models from CRAN packages, one directory per package (such as
[`tests/oncobayes2/`](../tests/oncobayes2/README.md)), listed in
`CRAN_PACKAGES` in [`tools/corpus_inventory.py`](../tools/corpus_inventory.py). It is the
strongest oracle in the project. It
runs in CI on every push, and
[`tools/wasm_check.sh`](../tools/wasm_check.sh) drives the same replay
through the WASM build. A change that claims to be a pure refactor
should leave the replay's worst-deviation line exactly as it found it.
For kernel changes, see [the default tier in `TESTING.md`](../TESTING.md#the-default-tier):
every value within the default gate of its true value, or within 10 ULP of
CmdStan, and no more than 2 ULP of movement from a change that does not
reorder a sum.

To add a CRAN package, put its `.stan`/`.json` pairs, a README and
`licenses/` in `tests/<package>/` and its generator in
`tools/gen_<package>_data.R`, add the name to `CRAN_PACKAGES`, record the
references with [`tools/verify_sample.py`](../tools/verify_sample.py), and
regenerate the docs.

If the change touches raw pointers, an `Eigen::Map` over a buffer
somebody else sized, or the interpreter's frame or tape, run the suite with
AddressSanitizer as well. CI does this after merges and nightly, and it is
one flag locally. Its compiler uses much more memory than Release, and the
build compiles Stan source through `stanli-compile`, which
`./tools/dev_setup.sh --no-embed` builds:

```
asan_jobs=$(STANLI_JOB_MEMORY_GIB=12 tools/build_jobs.sh)
cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DSTANLI_SANITIZE=address,signed-integer-overflow \
  -DSTANLI_DEBUG_SWITCHES=ON \
  -DSTANLI_PORTABLE_COMPILER="$PWD/deps/stanc3/stanli-compile"
cmake --build build-asan --parallel "$asan_jobs" && \
  ctest --test-dir build-asan --parallel "$asan_jobs"
```

`address,undefined` also passes clean. What ASan cannot see is a stale
`var`: stan-math's arena recovers a nested tape by rewinding a bump
pointer, so reading a `vari` from a tape that was already recovered
lands inside a live allocation and reports nothing.

If the change reads sizes, indices or bytes that a caller supplies, run the
fuzzers in [`tests/fuzz`](../tests/fuzz/) too. They need LLVM's Clang,
because Apple's Clang and GCC ship no libFuzzer. On Linux that is `clang`;
on macOS, use Homebrew's `llvm` (`llvm=$(brew --prefix llvm)/bin/`):

```
cmake -B build-fuzz -DCMAKE_BUILD_TYPE=None -DCMAKE_CXX_FLAGS="-O1 -g1" \
  -DCMAKE_C_COMPILER="${llvm}clang" -DCMAKE_CXX_COMPILER="${llvm}clang++" \
  -DSTANLI_SANITIZE=address,signed-integer-overflow -DSTANLI_FUZZ=ON
cmake --build build-fuzz --target fuzz_manifest fuzz_lowrank fuzz_data
mkdir -p /tmp/fuzz-manifest
build-fuzz/fuzz_manifest -max_total_time=300 \
  -dict=tests/fuzz/manifest.dict /tmp/fuzz-manifest tests/fuzz/corpus/manifest
```

Name a scratch directory first, as here, so that new inputs go there and not
into the checked-in seeds. A crash writes a `crash-*` file. Once the bug is
fixed, add that file to the target's directory in `tests/fuzz/corpus/`, and
CTest replays it from then on.

If the change touches `runtime/kernels/density_fused.cpp`, build with the
Stan Math kernels kept, which is the default of a plain `cmake -B build`
(`-DSTANLI_STAN_DENSITY_ORACLE=ON`), and run `test_density_fused`. It compares
each fused kernel with Stan Math's own over every activity mask and shape and
requires bitwise equal results, except 2 ULP for normal and cauchy.
`tools/dev_setup.sh` configures `build-rel` with the option OFF, as the release scripts and CI do, so the
corpus replay there runs the fused kernels alone; its `build` keeps them.
`STANLI_NO_FUSED_DENSITY=1` selects Stan Math's kernels in an ON build and
prints a notice, then is ignored, in an OFF build.

On macOS, `STANLI_ACCELERATE` (on by default on Apple silicon, off by
default on Intel Macs, unavailable on other systems) links Apple's
Accelerate framework. A StanLIR pass (`pass_dense_blas`) gives a
matrix product, a matrix-vector product with data, a Cholesky factor, a
`multi_normal_cholesky` with data `y` and `mu`, a `multi_normal` of one
vector with an active covariance, or a `normal_id_glm` with data `y` and `X`
and an active `beta` an accelerated kernel when the call is at least as large
as that operation's threshold; the kernel then calls BLAS or LAPACK. Every smaller call runs the same code as a build with
`-DSTANLI_ACCELERATE=OFF`, and so do Linux, Windows and the browser builds.
The thresholds and the sweep behind them are in
[`notes/performance/2026-11-26-accelerate-thresholds.md`](../notes/performance/2026-11-26-accelerate-thresholds.md).
Every accelerated BLAS or LAPACK call runs on the calling thread alone
(`BLASSetThreading`, macOS 15 or later), and the thread's previous setting
is restored afterwards, so results are the same in every run. The model
option `parallel_blas` (C API `stanli_model_opts`, Python `Model`, R
`stanli_model()`) lets a model's accelerated calls use Accelerate's own
threads while the chains that run in parallel leave cores free: twice the
number of parallel chains at most the number of performance cores, with a
single gradient outside a sampler counted as one chain. `dpotri` comes
from Accelerate's newer LAPACK interface (`dpotri$NEWLAPACK`, a weak import,
since it exists only from macOS 13.3); the other routines keep their legacy
names. With Accelerate's threads, the legacy `dpotri_` (through `dlauum`)
sometimes returns a wrong inverse: 265 of 192,000 calls at n = 151 on macOS
26.6, and 1 in 18 to 1 in 45 at n = 512. The newer one gave the right
inverse in all 192,000 calls at n = 151 and in all 100,000 at n = 64 to
2048 (`tests/test_blas_determinism.cpp`).
`tools/stress_blas_threads.cpp` (`make stress_blas_threads`) makes the calls
that the kernels make, with the same arguments, at many shapes from the
thresholds to n = 4096 with threads on (`--kernel-shapes`, `--sweep`,
`--tri-range`), and compares each result with the single-threaded one. With threads, `dgemm`,
`dsymm`, `dpotrf` and `dpotri` gave other bits for some shapes, at
rounding level ([the thresholds note](../notes/performance/2026-11-26-accelerate-thresholds.md#threads)),
so with `parallel_blas` on, results can differ by rounding from those with
it off, and with the number of chains that run in parallel. The
compiled program carries the option (`ModelProgram::parallel_blas`). On
macOS 11 to 14, which lack `BLASSetThreading`, the selection pass keeps
every call on the plain kernels (`kAccelerateWithoutThreadControl` in
`runtime/include/stanli/dense_blas.hpp`), so those systems get no speedup
and the results of a build without the option. In a build with developer
switches, `STANLI_NO_ACCELERATE` keeps every call on the plain kernels and
`STANLI_PERFORMANCE_CORES` sets the core count that `parallel_blas` uses.
`stanli_accelerated_kernels()` in the C API says whether the pass can
select the accelerated kernels in this process. Where it cannot,
`test_blas_chains_*` and `test_blas_determinism_parallel_blas` skip, and
`test_blas_determinism_parallel_blas_plain` checks instead that
`parallel_blas` leaves the gradient's bits unchanged. These tests fail
instead of skipping when the library says no on macOS 15 or later in a
build with `STANLI_ACCELERATE`.

For sampler changes, use
[`tools/sampler_trace.py`](../tools/sampler_trace.py). For
generated-quantities coverage, run the verifier with `--wa-report`.
For a live CmdStan column-name comparison, use `--wa-headers deps/cmdstan`.
Both modes default to `build-rel/stanli_check`. For any
performance claim, measure before and after with `bench_grad` for
evaluation work, or with `STANLI_PROFILE_PREP=1` for compilation; to see
where an evaluation's time goes, compare `bench_grad --profile` before and
after (`tools/profile_report.py diff`);
[`docs/benchmarks.md`](benchmarks.md) has the harnesses. When the question is
what a pass did rather than what it cost, compare the output of
`execution_manifest --program` before and after the change.

### Updating the ULP ledger

[`tests/ulp_ledger.json`](../tests/ulp_ledger.json) holds the true values
([TESTING.md](../TESTING.md#true-values)) under its `true_values` key. They
do not depend on the platform, so its keys are the corpus, then the model,
then the label of an entry: one value, such as `lp`, `grad[3]` or `wa mu.2`,
or a `grad` or `wa` entry that covers several values of that kind. Each
entry has four fields, and may have a fifth:

- `points` maps each point to the values that the entry covers there. Each
  value has the true value as a decimal string (`value`) and the scale `S`
  of its distance (`scale`). A `grad` or `wa` entry lists every value that
  it covered when the tool wrote it. A point where `S` is 0 has no values.
- `bound` is the largest distance of stanli from the true value, in ULP of
  `S`, over the points.
- `method` is `fd` for a gradient entry (a full finite-difference gradient)
  and `direct` for `lp` and outputs.
- `platform` is where the bound was measured.
- `platform_bounds`, when present, maps a platform to the largest distance
  that a replay there measured, an integer over 10. That platform uses it
  in place of `bound`. It is for a value that amplifies one rounding of a
  libm function, which rounds differently on each platform.

After you change the ledger, run `python3 tools/gen_docs.py` to rewrite the
tables in TESTING.md. To refresh the entries from a set of 80-digit results,
run

    PYTHONPATH=... tools/hp/ledger_accuracy.py HP_DIR --write-true-values

on macOS arm64 ([tools/hp](../tools/hp/README.md#the-ulp-ledger)). It keeps
the entries' `platform_bounds`.

A replay prints one `TRUTH_MEASURED` line, a JSON object, for each entry
that fails the default gate on that platform. A replay that is over the
1e-9 limit at one point still runs the other points, so one run measures
every value. To set the platform bounds from the logs of a CI run, give it
the logs of every leg of one platform:

    tools/verify_refs.py --truth-bounds-from LOG...

It raises each bound to the largest distance over the logs, so a Linux
x86-64 bound holds for the GCC and the Clang build, and it never lowers
one. It writes nothing if a line names a value without a true value or a
value that stanli gave no finite answer for.

### Tests that need developer switches

A test that sets a switch is listed in `STANLI_DEBUG_SWITCH_TESTS` in
[`CMakeLists.txt`](../CMakeLists.txt) and carries the CTest label
`debug_switches`. Such a test builds and runs in every configuration. In an
OFF build, a case that needs a switch skips itself: it starts with
`SKIP_WITHOUT_DEBUG_SWITCHES()` or tests `debug_switches_available()`, both
in [`tests/env_helpers.hpp`](../tests/env_helpers.hpp), and prints a `SKIP` line,
while the cases that need no switch run. A case that sets a switch and does
not skip still runs in an OFF build, where the switch is ignored, so it passes
only if its checks hold without it. Some cases that compare a run with and
without a switch are like that today: they pass by comparing the default with
itself, and only an ON build tests them.

Some tests are disabled in an OFF build, because almost every case in
them needs a switch. They are in `STANLI_DEBUG_SWITCH_ONLY_TESTS` in
[`CMakeLists.txt`](../CMakeLists.txt), and CTest reports them as
`Not Run (Disabled)`: `test_cross_path`, `test_wa_parallel_switches`,
`test_pass_dump_switches`, the 22 cogmod runs of the cross-path matrix
(`test_cross_path_cm_*`), and, except on Windows,
`test_blas_chains_*_parallel_*`. That list is the authority when it and
this paragraph disagree.

CI runs CTest in the shipped OFF `build-rel/` on every platform, so the
switch-free cases of the pass, lowering, write_array and sampler-parity tests
run on macOS, Linux aarch64 and Windows x64 as well. The `oracle` job of
`wheels.yml` builds ON on Linux x86-64 and runs `ctest -L debug_switches`, which
is where the skipped cases and the disabled tests run. The
AddressSanitizer job and the Windows ARM64 setup job, which run after a merge,
also build ON. Locally:

```sh
cmake -B build -DSTANLI_DEBUG_SWITCHES=ON
cmake --build build --parallel "$(tools/build_jobs.sh)"
ctest --test-dir build -L debug_switches
```

A test that needs only pass dumps, an execution report or a write_array
thread policy sets the typed fields instead, and runs in every build. The
fields are `CompileOptions::dump_passes`, `dump_stages`, `execution_report`
and `parallel_write_array`; the last two are also in `stanli_model_opts`.
`test_wa_parallel --switches` and `test_pass_dump --switches` are the labeled
halves that check the environment switches themselves.

### Other checks to run by hand

The cross-path, sampler and recording tools use release-build targets:

```sh
./tools/dev_setup.sh --conformance   # sweep stack and .venv-conformance
cmake --build build-rel --parallel "$(tools/build_jobs.sh)" \
  --target stanli_check execution_manifest stanli_shared
build-rel/stanli_check model.stan data.json --cross        # cross-path
python3 tools/check_corpus_sampling.py --build build-rel   # sampling smoke
python3 tools/sampler_trace.py deps/cmdstan deps/posteriordb eight_schools_noncentered
python3 tools/verify_sample.py deps/cmdstan --corpus functions  # re-record
python3 tools/check_stanc3_good.py --record     # stanc3 good references
cp build-rel/libstanli.* python/stanli/_bin/   # the sweep loads this copy
.venv-conformance/bin/python harnesses/stan_conformance.py \
  --stanc deps/stanc3/stanc-pinned --cmdstan deps/cmdstan \
  --build build-rel --stanli-pythonpath python --filter log1p
```

The WebAssembly replay also needs Node, Emscripten and stancjs's dependencies:

```sh
./tools/build_web.sh
python3 tools/verify_refs.py deps/posteriordb \
  --check tools/wasm_check.sh --target-platform 'WebAssembly wasm32' \
  --no-wa --skip nn_rbm1bJ100
```

## Landing a change

`main` is protected; work lands by pull request.

```
git checkout -b my-change
git push -u origin my-change
gh pr create --fill
gh pr merge --auto --rebase
```

The merge happens when CI goes green. Release tags (`v*`, `npm-v*`)
are not gated by this; they point at commits that already passed on
main.

Pull requests keep one Linux native build, CTest, recorded CmdStan replay,
installed Python/R checks, and native/JavaScript compiler parity. Performance
comparisons, Windows/compiler and browser runtime builds, and the full
R-version matrix run after merge. See
[`TESTING.md`](../TESTING.md#checks-run-before-and-after-merge) for the exact
split and [`AGENTS.md`](../AGENTS.md) for project priorities.

When a change needs additional platform or optimization evidence before
landing, run its focused check or dispatch the full workflow on the branch:

```
gh workflow run wheels.yml --ref my-change
```

Release process and CI layout: [`RELEASING.md`](../RELEASING.md).
