# How stanli works and why it is fast

## Abstract

HMC and NUTS evaluate the same log density and its gradient many times. Only
the parameter values change between calls. stanli reads the Stan program and
its data once, prepares a plan for computing the gradient, and reuses that
plan for every gradient.

stanli uses the official `stanc` compiler to parse and optimize your program,
then translates the result into two programs in its own small language,
StanLIR. One computes the log density and the other writes the outputs that
CmdStan writes. When the model loads, stanli simplifies both programs using
the data, and writes a reverse program that computes the gradient. Each
gradient loads the new parameters and runs the forward and reverse programs.
stanli's interpreter runs them at first. In a build that includes the
Cranelift JIT, a program that runs often is translated into machine code.

stanli's speed rests on four ideas:

1. No C++ build for each model. stanli does not compile and link generated
   C++, so preparing a model takes much less time.
2. A reverse program that stanli writes once. Stan Math rebuilds an autodiff
   tape for the whole model at every gradient. stanli's reverse program is
   fixed when the model loads, and the tape that it reads holds only values,
   in storage that stanli reuses.
3. Operations over whole vectors. One call of a precompiled kernel can
   evaluate a vector expression or a density over all observations. The
   cost of starting a kernel is then paid once per vector, instead of once
   per element.
4. Simplifying the model with the loaded data. stanli computes expressions
   that depend only on data once, when the model loads. Inside a loop, it
   computes the data-only values of every trip ahead of time and reads them
   from a table ([example](#using-the-data-inside-loops)).

Models with large vector operations gain the most. The
[benchmark page](benchmarks.md) reports the measured effects.

## What each gradient repeats

At an HMC position `q`, each leapfrog step needs `log p(q)` and its gradient.
It helps to separate the work done once per model from the work done once per
gradient.

Reverse-mode autodiff works in two steps. It first computes values and saves
the local information that the derivatives need. It then sets the derivative
of the result to 1 and applies the chain rule in reverse order. The saved
record is called the autodiff tape.

CmdStan does its work in two parts. Once per model, `stanc` translates the
model to C++, and a C++ compiler builds and links it. Then, at every gradient
call, CmdStan creates the autodiff inputs and records that call's work on
Stan Math's reverse-mode tape. It runs the reverse pass, copies out the
gradient, and frees the autodiff memory.
[`tools/bench_cmdstan_grad.cpp`](../tools/bench_cmdstan_grad.cpp) shows this
sequence. Compiling and recording are separate costs. Compiling fixes the
machine code, but Stan Math still builds the tape each time that code runs.

Stan Math stores each `var`'s `vari` in an arena that hands out memory in
blocks, and `recover_memory()` frees it all at once. So memory itself is
cheap. The cost is in building the tape again at every gradient, and in
writing and reading its records through cache and memory. Vectorized
functions and `var_value` matrices cut the number of records a lot, so there
is not one tape object per observation.

stanli still uses `stanc` for parsing, type checking and Stan-specific
optimization. It replaces the C++ build for each model, and the tape that is
built at each gradient, with programs that stanli writes once:

| stage | CmdStan with dynamic Stan Math reverse mode | stanli |
| --- | --- | --- |
| Before a call | Arena blocks and tape-vector capacity may be available for reuse. | The forward and reverse programs, the frame of values, the tape storage and a context for each kernel call already exist. |
| Forward | Compute values while creating autodiff records or callback state. | Run the forward program, which computes values and pushes onto the tape only the values that the reverse program needs. |
| Reverse | Traverse the work registered during this evaluation and follow its operand references. | Run the reverse program, a fixed list of ops that reads those values back. |
| Cleanup | Rewind the tape and arena; the retained memory is empty again. | Keep the programs and their storage for the next call. |

## From Stan source to a StanLIR program

Consider this statement:

```stan
y ~ normal(mu + tau * theta_tilde, sigma);
```

CmdStan's generated C++ calls arithmetic and probability functions from Stan
Math. What is specific to the model is mostly which functions run, in what
order, with what shapes, and how they connect. stanli stores that arrangement
as a StanLIR program. Written informally, the statement becomes three ops:

```text
scaled = tau * theta_tilde                       # vector scale
theta  = mu + scaled                             # scalar broadcast
target += CallKernel NORMAL_LPDF(y, theta, sigma) # summed vector density
```

The C++ code for each kernel, such as `NORMAL_LPDF`, is already compiled into
the stanli shared library. StanLIR also has its own ops for arithmetic, for
loops (`For` and `While`) and for branches (`If`), so a loop in the model
stays a loop in the program.

Preparing a model goes through these stages:

```text
Stan source + data
        |
        v
stanc: parse, type check, optimize
        |
        v
lowering: compiler representation -> one StanLIR program
          for log_prob and one for write_array
        |
        v
StanLIR passes: fold data and constants, remove repeated work,
                build per-trip data tables
        |
        v
reverse-mode AD: a forward and a reverse program for log_prob
```

[`docs/hacking.md`](hacking.md#life-of-a-gradient) names the files for each
stage.

### Storage is assigned once

The runner that runs a program keeps, from one evaluation to the next, a
frame that holds every value of the program, a tape, and a context for each
kernel call. A kernel call may save partial derivatives in scratch space on
the tape. The tape keeps the largest size that it has needed, so a gradient
allocates tape memory only when it needs more than every earlier gradient
did.

A gradient evaluation is then:

1. Read the unconstrained parameters.
2. Run the forward program, computing values and pushing onto the tape what
   the reverse program needs.
3. Seed the log density with adjoint 1.
4. Run the reverse program, which pops those values and accumulates
   adjoints.
5. Copy the parameter adjoints to the caller's gradient vector.

stanli does not rebuild names, shapes, offsets or kernel lookups in this loop.

The kernels come in several kinds:

- Analytic kernels work directly on arrays of doubles. They save what the
  reverse pass needs in fixed scratch.
- Generic probability kernels use a small recording scalar type
  ([`recorder.hpp`](../runtime/include/stanli/recorder.hpp)), so that the
  existing Stan Math template computes its usual partial derivatives. The
  kernel reads vector arguments in place and writes the partials of a vector
  input straight into scratch. The Stan Math code still allocates its own
  Eigen temporaries.
- `normal_lpdf`, `cauchy_lpdf`, `student_t_lpdf`, `lognormal_lpdf`,
  `beta_lpdf`, `gamma_lpdf` and `ordered_logistic_lpmf` (shared cutpoints)
  have fused kernels
  ([`density_fused.cpp`](../runtime/kernels/density_fused.cpp)).
  `normal_lpdf` allocates nothing. `cauchy_lpdf` allocates one work array
  above 512 elements, and only when both the outcome and the location are
  parameters. The others use stack scratch up to 128 elements and one work
  array above that.
- A function with no analytic or recorder path builds a nested Stan Math
  tape inside its kernel
  ([`legacy.hpp`](../runtime/include/stanli/legacy.hpp)). This keeps
  language coverage, and the cost of dynamic autodiff stays inside that one
  kernel.

So stanli keeps the frame and reuses the tape storage. Some kernels
still allocate temporaries.

## Why interpretation is cheap enough

An interpreter adds a cost to dispatch each operation. What matters is how
much work each dispatch does.

A vector operation makes the dispatch cost small. One `NORMAL_LPDF` call can
process 1,000 observations in compiled C++ and pay the dispatch cost once.
Its kernel loops over contiguous values and partials. Eigen or the compiler
may use SIMD instructions in some kernels, but stanli does not require SIMD.
Some kernels keep a scalar order of summation so that their results agree
with Stan Math.

Scalar code, such as a recurrence that must run one step at a time, pays the
dispatch cost for every op in the interpreter. In a build that includes the
Cranelift JIT, the runner translates a program that has run a few times into
machine code, loops included, and runs that instead of interpreting it. Kernel calls
from the generated code still run the same precompiled kernels.

CmdStan has no interpreter dispatch. But its reverse mode still builds and
traverses the autodiff state that each expression needs. For models with many
medium or large vector operations, that cost can be larger than stanli's
dispatch cost. When one large Cholesky factorization or matrix multiplication
dominates a model, both runtimes spend most of their time in the same
numerical code, so their speed is usually similar.

## Recovering vector operations from scalar loops

Explicit loops are common in Stan and are often clearer than hand-vectorized
code. Before stanli sees a model, a pass of stanc3 that stanli's compiler
pipeline selects rewrites some elementwise loops into vector statements. A loop that remains becomes a StanLIR `For` loop, and the StanLIR passes then work on the
loop as a whole: they move values that do not change between trips out of
the loop, and they fold expressions that depend only on data. In a build
without the JIT, one more pass turns simple loops that map whole containers
element by element into vector ops, so that the interpreter dispatches one op
for the whole vector instead of one op per element.

A recurrence, such as an HMM forward recursion, computes the state at time
`t` from the state at time `t - 1`. Evaluating all time steps as one vector
would change the calculation, so such a loop stays sequential. The JIT
compiles it into machine code.

### Using the data inside loops

Sometimes the data selects different work for each observation. For example:

```stan
for (n in 1:N) {
  if (group[n] == 1)
    y[n] ~ normal(mu_1, sigma_1);
  else
    y[n] ~ student_t(nu, mu_2, sigma_2);
}
```

If `group` is data, stanli knows the outcome of every branch when the model
loads. For a loop with constant bounds, a pass computes
each scalar that depends only on the trip index, constants and data once for
every trip, with the interpreter, and the loop then reads it from a table.
The values in the tables have the bits that the loop would compute, so the log
density and its gradient do not change. When the whole body of a loop runs
under one condition that depends only on data, and that condition skips at
least half the trips, the loop runs only the trips where the condition holds.
A loop where the data-only part throws on some trip keeps its form, so it
throws at run time as CmdStan would. The tables of one program are limited
to 64 MiB in all.

This works only when the condition depends on data alone. If the branch
depends on a parameter, its outcome can change at every gradient evaluation,
so it stays a runtime `If`.

### The passes

[`stanlir_passes.hpp`](../runtime/include/stanli/stanlir_passes.hpp)
describes every StanLIR pass and what it may change in each floating-point
mode. In order, they remove dead code, split the sums that are added to the
target, forward stores to the loads that follow them, fold constants and
data and hoist loop-invariant values, eliminate repeated work, fuse a GP
covariance kernel with the jitter that is added to its diagonal, share one eigendecomposition between
its values and vectors, select Accelerate kernels for large dense calls on
Apple silicon in builds with Accelerate, and remove dead code again. In the log density, two more
passes follow: the fused GLM pass (not under `STANLI_STRICT=1`) and, in
[fast mode](fast-mode.md) only, the
observation collapse, which evaluates a repeated likelihood once per
distinct row or group. The archived
[op-graph optimization notes](internal/archive/graph-engine-optimizations.md)
describe the passes of the engine that StanLIR replaced, with their
measurements.

The default tier fuses a multiply and the add that uses it into one fused
multiply-add, so its results may differ from the scalar order in their last
bits. `STANLI_STRICT=1` keeps CmdStan's order of evaluation. Differential and
cross-path tests check for exact equality where it is expected, and for
documented bounds otherwise; see [`TESTING.md`](../TESTING.md).

## Scalar recurrences and branches on parameters

When control flow depends on a parameter, the branch that runs may change
between evaluations. StanLIR keeps the branch as an `If` op. Reverse-mode
differentiation keeps the program's branches, so the reverse program runs on
plain doubles and differentiates the branch that actually ran, as CmdStan's
autodiff does.

An ODE solver calls the right-hand side at times that it picks during
integration, so the right-hand side stays a callable StanLIR program of its
own. The state solve runs on doubles, and the Jacobian comes from the
program's reverse pass or from Stan Math autodiff. A right-hand side that the
lowerer does not accept makes the model fail to load, with the reason.
In a build with the JIT, the runner compiles a solver callback into machine
code on its first run. The [corpus table](benchmarks.md#full-corpus) reports
the resulting timings.

<a id="retained-loops"></a>

## Loops with control flow

Every loop stays a loop in StanLIR, including a `while`, a loop with `break`
or `continue`, and a loop whose body branches on a parameter: a `break` or
`continue` becomes a flag that the loop carries. When the lowerer cannot
lower a loop body in rolled form, it lowers the model again with that loop
unrolled. The archived
[op-graph optimization notes](internal/archive/graph-engine-optimizations.md#retained-loops)
describe how the engine that StanLIR replaced handled such loops.

## Measured behavior and limits

The [benchmark page](benchmarks.md) reports setup time and warm gradients
across the application corpus.
[How we measure](benchmarks.md#how-we-measure) describes the numerical check
that each pair must pass.

The shape of the computation matters more than the number of parameters.
With large vector operations and independent observations, the dispatch cost
is spread over many elements. Dense linear algebra and ODEs share most of
their Stan Math work with CmdStan. Sequential models have less work to batch.

The shared library contains stanc and all the precompiled operations, so it
is larger than a runtime that contains one model.
[Install size](install-size.md) has the size breakdown.

stanli tests correctness separately from performance. The
[corpus replay](../TESTING.md#every-model) compares stanli with recorded CmdStan
output: the log density, every gradient component and, where available, the
complete `write_array` output, including generated quantities. Cross-path
tests compare configurations of the compiled path with each other, and the
interpreter oracle compares the compiled path with the MIR interpreter.
[`TESTING.md`](../TESTING.md) has the evidence and the known limits.

## Appendix: where the MIR interpreter fits

The MIR interpreter walks stanc's intermediate representation (called MIR in
the source) and keeps variables in an environment. Gradient speed comes from
the StanLIR programs. stanli uses the interpreter in these places:

- transformed data, at model load;
- constrained initial values, when a caller supplies them;
- standalone functions that return a tuple or that the StanLIR lowerer
  refuses;
- `stanli_check --interp`, the oracle that checks the compiled path.

The log density and `write_array` never run in the MIR interpreter. A
construct that the StanLIR lowerer does not support makes the model fail to
compile, with the reason.

For the three small models followed through each layer, see
[lowering-walkthrough.md](lowering-walkthrough.md).
