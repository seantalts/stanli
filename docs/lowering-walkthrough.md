# Lowering walkthrough: three models through the `0.36.0` StanLIR pipeline

This walkthrough traces three small Stan models step by step through every
layer of stanli's `0.36.0` architecture—from Stan source to Portable MIR
(`STANLI6:`), StanLIR-High, optimization passes and reverse-mode AD,
`BlockLoopPlan` and StanLIR-Core, and execution on the bytecode VM, the native
JIT, or the WASM SIMD128 JIT:

1. **A linear regression.** The normal path taken by nearly every real model.
2. **A branch on a parameter.** Control flow that can change at every leapfrog
   step.
3. **A sequential recurrence.** A loop where trip `t` reads what trip `t - 1`
   wrote, so it stays sequential.

The MIR snippets below show what `stanc3` produces. `execution_manifest
--program` and `stanli_check --dump-passes=...` print the live StanLIR IR, so
the final section gives commands to inspect all three models yourself.

If you have not read [how-it-works.md](how-it-works.md), the short version is:
stanli does not generate or compile C++ for a model. It lowers the model's
Portable MIR into **StanLIR-High**, runs data-aware optimization passes,
differentiates the IR statically with `ReverseAd` into paired forward and
backward programs, lowers to **StanLIR-Core**, and runs immediately on a flat
pre-decoded bytecode VM (`VmFunc`) while handing off to the native JIT (or the
WASM SIMD128 JIT in browsers/Node/webR).

### Key terms

| Term | Meaning |
| --- | --- |
| `Value` | One SSA-like result in StanLIR: a scalar, vector, or matrix with a fixed type and shape. |
| `Stage` | When a value is first known (`Build`, `Data`, or `Gradient`, plus loop nesting depth in [`stanlir_stage.hpp`](../runtime/include/stanli/stanlir_stage.hpp)). |
| `Op` | One step of a StanLIR program; `For`, `While`, and `If` hold nested regions of ops. |
| Kernel | Precompiled C++ invoked by a `CallKernel` op (pure-double analytic, stdlib-generated, recorder, or nested Stan Math). |
| Adjoint | The running derivative of the log density with respect to a value; accumulated by the backward program. |
| Tape | Forward values saved for the reverse pass in a reusable buffer kept across evaluations. |
| `ScratchArena` | Per-runner 64-byte-aligned bump allocator inside `EvalState` ([`kernel_types.hpp`](../runtime/include/stanli/kernel_types.hpp)) for temporary kernel workspace. |

## Part 1: linear regression (the normal path)

### The model

```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  y ~ normal(alpha + beta * x, sigma);
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ normal(0, 1);
}
```

This model has no branches and no explicit loops. Everything stanli does here
carries over directly to GLMs and hierarchical models.

### Layer 1: embedded `stanc3` and Portable MIR (`STANLI6:`)

stanli links `stanc3` directly ([`compiler/native/stanc_embed.ml`](../compiler/native/stanc_embed.ml),
or `stanc.js` in browser/QuickJS builds) and serializes the typed, optimized
MIR into its streaming binary **`STANLI6:`** wire format
([`compiler/ocaml/portable_mir.ml`](../compiler/ocaml/portable_mir.ml)). Here
is the sampling statement in MIR (trimmed):

```text
(FunApp (StanLib normal_lpdf (FnLpdf true) AoS)
  ((Var y)   ... (adlevel DataOnly) ...
   (FunApp (StanLib Plus ...))  ... (adlevel AutoDiffable) ...))
```

Two compiler annotations drive lowering:

- **`adlevel`:** `DataOnly` means an expression is fixed once the data loads;
  `AutoDiffable` means a parameter reaches it. Lowering trusts these labels so
  `DataOnly` subtrees fold at load time into constants or per-trip data tables,
  while `AutoDiffable` subtrees become differentiable StanLIR ops.
- **`(FnLpdf true)`:** indicates a `~` sampling statement (`propto = true`), so
  additive terms that depend only on constants and data can be dropped.

### Layer 2: lowering to StanLIR-High (`stanlir_lower_mir.cpp`)

[`runtime/src/stanlir_lower_mir.cpp`](../runtime/src/stanlir_lower_mir.cpp)
walks the decoded MIR and emits the `log_prob` function in **StanLIR-High**:

1. Reads the three unconstrained parameters from the input buffer. `sigma`
   passes through its `<lower=0>` transform kernel (`exp`), returning both the
   positive `sigma` and the log Jacobian adjustment.
2. Computes `alpha + beta * x` as a scalar-vector multiply followed by a
   broadcast add. `x` and `y` are bound directly from the loaded data pool.
3. Emits a `normal_lpdf` call for the sampling statement (`y`, mean vector,
   `sigma`) and three scalar `normal_lpdf` calls for the priors. Each density
   carries a `DensityMode` variant byte
   ([`runtime/include/stanli/kernel_types.hpp`](../runtime/include/stanli/kernel_types.hpp))
   encoding which arguments are active (bits 0–5), elementwise mode (bit 6),
   and `propto` (bit 7): `0x86` for the likelihood (mean and `sigma` active,
   `propto` on) and `0x81` for each prior (argument 0 active, `propto` on).
4. Adds the log Jacobian term to `target`.

The op count does not grow with `N`; only the vector lengths do.

### Layer 3: `ModelPipeline` passes and automatic `Stage::Data` pruning

[`runtime/src/stanlir_pipeline.cpp`](../runtime/src/stanlir_pipeline.cpp) now
optimizes the StanLIR-High function through its canonical phases, sharing a
single [`AnalysisCache` and `ValueFacts`](../runtime/src/stanlir_passes_internal.hpp)
across passes:

- **Scalar & loop fixed point:** folds constants and data, forwards stores,
  hoists loop invariants, eliminates dead code and common subexpressions, and
  checks for fused GLM or dot-product patterns.
- **Stdlib density inlining & `Stage::Data` `propto` pruning:** `normal_lpdf`
  is defined as plain textbook Stan in
  [`runtime/stdlib/scalar/normal_lpdf.stanfunctions`](../runtime/stdlib/scalar/normal_lpdf.stanfunctions)
  with no manual `include_summand` guards. When `pass_inline_stdlib_densities`
  ([`runtime/src/stanlir_stdlib_inline.cpp`](../runtime/src/stanlir_stdlib_inline.cpp))
  inlines the density (on JIT-enabled builds), StanLIR inspects each value's
  `Stage` (`Build` / `Data` / `Gradient`) and automatically drops top-level
  additive `Stage::Data` terms for `propto = true` calls—so `-0.5 * log(2 * pi())`
  disappears automatically while `propto = false` keeps it exact. Inlining also
  lets `alpha + beta * x` fuse directly into the density's loop body, avoiding
  an intermediate length-`N` vector write and read.

### Layer 3½: what if you wrote it as a loop?

Real Stan models often write the likelihood element by element:

```stan
for (n in 1:N) {
  y[n] ~ normal(alpha + beta * x[n], sigma);
}
```

Several layers cooperate on this loop:

1. `stanc3`'s optimization pipeline vectorizes simple elementwise loops before
   lowering.
2. Any loop that remains becomes a StanLIR `For` op. `pass_loop_data_tables`
   ([`runtime/src/stanlir_loop_tables.cpp`](../runtime/src/stanlir_loop_tables.cpp))
   precomputes data-only loop expressions into tables, and LICM hoists
   loop-invariant work out of the body.
3. For independent loops with enough iterations, `ReverseAd` marks the loop
   `kForBlock`, and [`plan_block_loop`](../runtime/src/stanlir_block_plan.cpp)
   builds a 64-lane SIMD **`BlockLoopPlan`** that the bytecode VM, the native
   JIT, and the WASM SIMD128 JIT share.
4. When within-chain parallelism is enabled and the loop is large enough,
   `pass_outline_parfor_loops`
   ([`runtime/src/parfor_loop.cpp`](../runtime/src/parfor_loop.cpp)) outlines
   the high-IR loop into an `OP_PAR_FOR` kernel run across threads by
   `ParForTeam`.

### Layer 4: static reverse-mode AD and StanLIR-Core

[`ReverseAd`](../runtime/src/stanlir_ad.cpp) differentiates the optimized
StanLIR-High function once at load time into two fixed functions:

- **Forward function:** computes the log density and pushes onto the tape only
  the intermediate values (or kernel scratch) the reverse sweep needs. If a
  density stayed as a kernel call, its precompiled kernel under
  [`runtime/kernels/`](../runtime/kernels/) or recording-scalar kernel
  ([`runtime/include/stanli/recorder.hpp`](../runtime/include/stanli/recorder.hpp))
  computes both the value and partials in plain doubles using `EvalState`'s
  `ScratchArena`. (Long-tail functions with no analytic or recorder path use a
  localized nested Stan Math tape in
  [`runtime/include/stanli/legacy.hpp`](../runtime/include/stanli/legacy.hpp).)
- **Backward function:** seeds the log density adjoint with `1.0` and walks the
  operations in reverse:
  - target additions pass the adjoint unchanged to each term;
  - each density pullback (inlined loop body or kernel backward) accumulates
    partials into the adjoints of active inputs—skipping `DataOnly` `y`;
  - the broadcast add and scalar-vector multiply reduce vector adjoints back
    onto `alpha` and `beta`;
  - the `<lower=0>` transform pullback multiplies `sigma`'s adjoint by the
    transform derivative and adds the log Jacobian adjoint.

Finally, [`lower_to_core`](../runtime/src/stanlir_core.cpp) lowers the module
into **StanLIR-Core** (stripping `CustomVjp` ops into their primal/pullback
forms and canonicalizing `Copy` and `Reduce` ops) and verifies every invariant.

### Layer 5: executing StanLIR-Core

- **Bytecode VM (`VmFunc`):**
  [`runtime/src/stanlir_interp.cpp`](../runtime/src/stanlir_interp.cpp)
  compiles the StanLIR-Core functions into a flat, pre-decoded instruction
  array and runs the first evaluations immediately with zero JIT startup delay.
- **Native JIT:** once the program reaches `min_runs` (16 by default),
  [`runtime/src/stanlir_jit_runner.cpp`](../runtime/src/stanlir_jit_runner.cpp)
  compiles it on a background thread. The JIT's frontend
  ([`runtime/src/jit_microjit.hpp`](../runtime/src/jit_microjit.hpp)) reads
  StanLIR-Core and its block plans directly and lowers them to
  [microjit](../libs/microjit/README.md)'s IR, and microjit emits ARM64 or
  x86-64 machine code. Block loops become 64-lane SIMD loops with compensated
  outer reductions. Each runner swaps to native machine code at the start of
  the next evaluation with bit-identical results.
- **WASM SIMD128 JIT:** in browser, Node, and webR builds, the same
  frontend ([`runtime/src/jit_microjit.hpp`](../runtime/src/jit_microjit.hpp))
  lowers StanLIR-Core to microjit's IR, and `microjit::compile_wasm` emits a
  WebAssembly module that shares `env.memory` zero-copy with `stanli.wasm`
  and runs vector code as `f64x2` (`v128`) SIMD128.

### Where `MirInterp` runs

`transformed data` (not present in this small model) runs once at model load on
the double-only MIR interpreter
([`runtime/include/stanli/mir_interp.hpp`](../runtime/include/stanli/mir_interp.hpp)),
which also answers data-only size/condition probes during lowering. `log_prob`
and `write_array` always execute as StanLIR-Core.

## Part 2: a branch on a parameter

### The model

```stan
data {
  real y;
}
parameters {
  real theta;
}
model {
  real m;
  if (theta > 0) {
    m = 2 * theta;
  } else {
    m = -theta;
  }
  y ~ normal(m, 1);
}
```

### A branch that stays a branch

In the Portable MIR, the condition carries `adlevel AutoDiffable`:

```text
(IfElse ((FunApp (StanLib Greater__ ...)
           (Var theta) ... (adlevel AutoDiffable) ...
           (Lit Int 0) ... (adlevel DataOnly) ...)) ...)
```

Because `theta > 0` depends on a parameter (`Stage::Gradient`), no load-time
pass can fold it away. Lowering emits a StanLIR `If` op holding two nested
regions (one per arm), each yielding its value of `m` into the same output
`ValueId`. (Per Stan semantics, an unassigned local starts as `NaN`.)

### The backward of a branch

`ReverseAd` emits a matching `If` op in the backward function on the same
condition, running the reverse of whichever arm ran in the forward pass. Inside
a loop where the condition can flip from trip to trip, the forward pass pushes
one condition bit per trip onto the tape and the backward pass pops it in
reverse order.

### Check it by hand

Evaluate at `theta = 0.1` with `y = 0.7`:

- `theta > 0` is true, so `m = 2 * 0.1 = 0.2`.
- The `propto` log density is `-(0.7 - 0.2)^2 / 2 = -0.125`.
- The gradient is `(0.7 - 0.2) * d(m)/d(theta) = 0.5 * 2 = 1.0`.

The factor `2` comes from the taken arm's backward region, flows through the
`normal_lpdf` pullback, and accumulates onto `theta`'s adjoint.

## Part 3: a sequential recurrence

### The model

```stan
data {
  real y;
}
parameters {
  real theta;
  real<lower=0> sigma;
}
model {
  vector[2] w = [0.8, 0.2]';
  vector[2] s = [theta, theta * 0.5]';
  real lp = 0;
  for (t in 1:10) {
    real a = dot_product(s, w);
    s[1] = tanh(a);
    s[2] = s[2] * 0.9;
    lp += normal_lpdf(y | a, sigma) + lgamma(a + 2);
  }
  target += lp;
}
```

This is a miniature HMM forward pass, GARCH volatility filter, or AR recursion.
The explicit `lp += normal_lpdf(...)` keeps all normalizing constants
(`propto = false`).

### A loop that stays sequential

Trip `t` reads the `s` written by trip `t - 1`, so neither vectorization nor
`kForBlock` SIMD can run iterations concurrently without changing the math. The
loop stays a sequential StanLIR `For` op with 10 trips carrying `(s, lp)`.
Meanwhile, `w = [0.8, 0.2]'` has `Stage::Data`, so constant/data folding
materializes it once at load time and no ops compute `w` during sampling.

### The backward of a loop

Each trip overwrites `s`, yet the backward pass of `tanh(a)`, `dot_product`,
`normal_lpdf`, and `lgamma` needs the intermediate values from each trip.
`ReverseAd` analyzes the loop once at load time: the forward loop pushes only
the required per-trip values onto the tape, and the backward loop runs from
`t = 10` down to `1`, popping those values in reverse and accumulating adjoints
into the carried state.

At startup, `VmFunc` interprets the 10-trip loop immediately; after `min_runs`
evaluations, the native JIT compiles the entire forward and backward loops
into native machine code (still calling precompiled kernels where needed, such
as `lgamma`).

## Reproduce it yourself

From a built checkout (see [hacking.md](hacking.md)), save the three models as
`ex1.stan`, `ex2.stan`, and `ex3.stan`. Save `ex1.json`:

```json
{"N": 5, "x": [-2, -1, 0, 1, 2], "y": [-1.9, -1.1, 0.2, 0.9, 2.1]}
```

and save `{"y": 0.7}` as `ex23.json`. Then emit Portable MIR (`STANLI6:`),
inspect the StanLIR programs and pipeline stages, and evaluate `log_prob` and
its gradient:

```bash
# Emit Portable MIR (unoptimized stanc3 passes)
build-rel/stanli_check --emit-mir ex1.stan --passes none > ex1.mir

# Inspect the prepared StanLIR-Core programs and execution summary
build-rel/execution_manifest ex1.mir ex1.json --program
build-rel/execution_manifest ex1.mir ex1.json

# Evaluate log density and gradient at one point (and optionally dump passes)
build-rel/stanli_check ex1.stan ex1.json
build-rel/stanli_check ex1.stan ex1.json --dump-passes=lower,stanlir_passes,inline_stdlib_densities
```

Run the same commands on `ex2.stan` and `ex3.stan` with `ex23.json`. Set
`STANLI_DISABLE_JIT=1` to run on the flat bytecode VM alone, or
`STANLI_JIT_SYNC=1` to compile on the thread that runs the model instead of
on a background thread.
