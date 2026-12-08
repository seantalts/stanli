# Tutorial: three small models through every layer

This tutorial follows three small models through each layer of stanli,
from Stan source to gradient. The models are in order of how often their
shape occurs in practice:

1. **A linear regression.** This is the normal path. Nearly every real
   model takes it.
2. **A branch on a parameter.** The branch that runs can change at every
   evaluation. You will see how stanli keeps it.
3. **A recurrence.** Each step reads what the previous step wrote, so no
   pass can turn the loop into vector operations.

The MIR listings below are what stanc prints. `execution_manifest
--program` prints a StanLIR program as text, but its exact form changes
as the compiler changes, so this tutorial describes the programs in
words. The last section shows how to print them yourself.

If you have not read [how-it-works.md](how-it-works.md), here is the one
paragraph that you need from it. stanli does not generate C++ for a model.
It translates a model into a program in its own small language, StanLIR,
whose operations are arithmetic, loops, branches and calls of precompiled
kernels. When the model loads, stanli also writes a reverse program for
the gradient. It runs the program forward to get the value and the
reverse program to get the gradient, first in its interpreter and, in a
build with the Cranelift JIT, later as machine code.

These terms appear throughout:

| word | meaning |
| --- | --- |
| value | one result in a StanLIR program: a scalar, vector or matrix with a fixed type and size |
| op | one step of a program: reads some values and writes others; a `For`, `While` or `If` op holds nested lists of ops |
| kernel | the precompiled C++ that a `CallKernel` op runs: a `forward` function and a `backward` function |
| adjoint | the running derivative of the final answer with respect to some value; the reverse program reads and updates these |
| tape | the values that the forward program saves for the reverse program, in storage that stanli keeps between evaluations |
| scratch | working memory of one kernel call, on the tape, where a forward saves what its backward will need |

## Part 1: the normal path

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

This is a linear regression with priors. It has no branches and no
loops. Most models that people run have this shape, and what stanli
does here carries over directly to GLMs and hierarchical models.

### Layer 1: the compiler's tree

stanli does not parse Stan itself. It links in the official compiler,
stanc3, and asks it for its typed intermediate representation, the MIR.
`stanc --debug-transformed-mir` prints the MIR. Here is the sampling
statement, trimmed:

```
(FunApp (StanLib normal_lpdf (FnLpdf true) AoS)
  ((Var y)   ... (adlevel DataOnly) ...
   (FunApp (StanLib Plus ...))  ... (adlevel AutoDiffable) ...))
```

Two annotations on this tree control everything that follows.

**`adlevel`** is the result of the compiler's taint analysis.
`AutoDiffable` means that a parameter reaches this expression.
`DataOnly` means that the expression is fixed once the data is read.
Lowering trusts these labels completely. stanli computes a `DataOnly`
subtree when the model loads, either directly or through the passes
that fold data, so its result becomes a constant, or a table of values
inside a loop. The gradient has to flow through an `AutoDiffable`
subtree, so that subtree must become something differentiable.

**`(FnLpdf true)`** says that the model wrote this density with `~`, so
its constant terms are dropped. This is the `lup` ("log unnormalized
probability") in the internal name that CmdStan uses. Which terms get
dropped depends on which arguments are parameters. The `adlevel` of
each argument gives exactly that information, and Layer 2 uses it.

### Layer 2: the StanLIR program

Lowering ([`stanlir_lower_mir.cpp`](../runtime/src/stanlir_lower_mir.cpp))
walks the tree and writes the `log_prob` program. For this model, the
program does these things in order:

- It reads the three unconstrained parameters from its input. `sigma`
  goes through the kernel of its `<lower=0>` transform, which returns the
  positive `sigma` that the model sees and the log Jacobian of the
  transform.
- It computes `alpha + beta * x`: one multiply of a scalar by a vector,
  then one broadcast add. The data vector `x` is not computed by any op.
  stanli loads the data into the program when the model loads.
- It calls the `normal_lpdf` kernel once for the sampling statement, with
  the observed `y`, the vector of means and `sigma`. One number comes out,
  the summed log density, and the program adds it to the target. This is
  one call for any N.
- It calls the density three more times for the priors, with scalar
  arguments.
- It adds the Jacobian term to the target last, as CmdStan adds it to its
  accumulator.

The number of ops does not grow with N. Only the sizes of the vectors
grow. CmdStan's generated C++ builds autodiff records for the same
statement on every evaluation. stanli runs the same short list of ops over
vectors that already exist.

Each density call carries a *variant* byte. It is worth decoding once,
because this is where the `adlevel` labels end up. For a density call,
bits 0-5 mark which arguments are autodiffable, bit 6 marks the
elementwise form, and bit 7 marks the dropped-constants form
(`DensityMode` in
[`kernel_types.hpp`](../runtime/include/stanli/kernel_types.hpp)). The
sampling statement gets `0x86`: propto, with arguments 1 and 2 (the mean
and `sigma`) active and argument 0 (the data `y`) inactive. The priors get
`0x81`: propto with only argument 0 active, because in a prior the
"observation" is the parameter. The kernel uses this byte to compute
exactly the data/parameter combination that CmdStan's generated code
would have used. That is why the dropped constants, and therefore the log
density, match CmdStan.

### Layer 2½: write it as a loop

Real models often say the same thing element by element:

```stan
  for (n in 1:N) {
    y[n] ~ normal(alpha + beta * x[n], sigma);
  }
```

A pass of stanc3 that stanli's compiler pipeline selects rewrites some
loops like this into the vectorized statement before stanli sees the
model. A loop that stays a loop becomes a StanLIR `For` op whose body
calls the density once per trip. The passes move work that does not
change between trips out of the loop. In a build with the JIT, the loop
becomes a loop in machine code. In a build without the JIT, a pass turns
a loop whose body maps containers element by element, or adds one term
to the target per trip, into whole-vector ops, so that the interpreter
dispatches one op for the whole vector instead of one op per element.

### Layer 3: forward, or where the math lives

Reverse-mode AD ([`stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp)) turns
the program into a forward function and a backward function. The forward
function computes the same values as the program and also pushes onto the
tape what the backward function will need.

Most ops do what you would write yourself: an add adds and a multiply
multiplies. A density call is more interesting, because a density forward
has a second job. It must save what the backward will need. The
`normal_lpdf` kernel's forward computes the summed log density. It also
writes into its scratch the partial derivative of the result with respect
to every element of every active argument: here one partial for each mean
and one accumulated partial for `sigma`.

stanli does not write its own derivatives for most densities. A generic
density kernel binds each active argument as a small recording scalar
([`recorder.hpp`](../runtime/include/stanli/recorder.hpp)) and calls the
same `stan::math` template that CmdStan calls. stan-math's
operands-and-partials code computes the value and the partials in plain
doubles, and the recorder points them at the scratch. A few common
densities, `normal_lpdf` among them, have fused kernels
([`density_fused.cpp`](../runtime/kernels/density_fused.cpp)) that
[`test_density_fused`](../tests/test_density_fused.cpp) compares with the
Stan Math code.

### Layer 4: backward, or the program read in reverse

The backward function runs the ops in reverse order. It starts with the
adjoint of the log density set to 1, and each step adds contributions to
the adjoints of its inputs:

- The additions to the target pass their adjoint to every term unchanged.
- Each density call's backward multiplies each partial saved in its
  scratch by the output adjoint and adds the product into the argument's
  adjoint. The data argument gets nothing, as the variant byte said.
- The broadcast add and the scalar-times-vector multiply sum the vector
  adjoints back onto `alpha` and `beta`.
- The transform of `sigma` multiplies the adjoint of the constrained
  `sigma` by the slope of the transform, adds the Jacobian term's adjoint,
  and writes the result to the adjoint of the unconstrained `sigma`.

At the end, the adjoints of the three unconstrained parameters are the
gradient, in declaration order.

### The MIR interpreter

One more part of the runtime belongs here. Transformed data runs once,
when the model loads, on a plain tree-walking interpreter over the MIR.
The interpreter keeps names and Stan semantics and does no lowering. It
also computes data-only expressions that the lowerer asks it for. It is
slow, but none of its work is inside the sampler's inner loop. The log
density and generated quantities always run as StanLIR.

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

The model has one decision and one density. This example is about the
decision. The density gives the branch something downstream that uses
its result.

### A branch that stays a branch

In the MIR, the condition has the annotation that causes the problem:

```
(IfElse ((FunApp (StanLib Greater__ ...)
           (Var theta)  ... (adlevel AutoDiffable) ...
           (Lit Int 0)  ... (adlevel DataOnly) ...)) ...)
```

`adlevel AutoDiffable` on an `if` condition means that stanli cannot
resolve the branch at load time. If the condition depended only on
data, stanli would know which arm runs. This condition changes with
`theta` at every leapfrog step.

StanLIR has an op for this: `If`. It takes the condition and holds two
nested lists of ops, one for each arm. Each arm ends by yielding its value
of `m`, so the result is in the same place whichever arm ran. The density
call after the `If` is the same kind of call as in Part 1, whether its mean
came out of a branch or not. Stan defines an unassigned local
variable to be NaN, so `m` starts as NaN.

### The backward: the arm that ran

The backward function has an `If` too, on the same condition. It runs the
reverse of the arm that the forward ran, so the gradient is the derivative
of the branch that ran, which is what CmdStan's generated C++ computes for
the same statement. (Inside a loop, where the condition can change from
trip to trip, the forward pushes one bit per trip onto the tape, or the
backward computes the condition again.)

### Check it by hand

This model is small enough to check on paper. `stanli_check` evaluates it
at `theta` = 0.1, and the data below sets `y` = 0.7.

At `theta` = 0.1 the condition is true, so `m` = 0.2. The
dropped-constants log density is -(0.7 - 0.2)²/2 = -0.125. The gradient
is (0.7 - 0.2) · d(m)/d(theta) = 0.5 · 2 = 1. The 2 in that product is the
derivative of the arm that ran. It flows through the density's backward
(from Part 1), into the reverse of the `If`, and out to `theta`.
`stanli_check` prints these two values, up to the last-bit error of
computing 0.7 - 0.2 in floating point.

## Part 3: a recurrence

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

The model keeps a two-element state and updates it ten times. Each step
reads what the previous step wrote. This is a miniature HMM forward pass,
GARCH volatility update or AR filter, all of which are *sequential*
models. The density is written as an explicit `lp += normal_lpdf(...)`,
which keeps all constants.

### A loop that stays a loop

No pass can turn this loop into vector operations: iteration t reads the
`s` that iteration t-1 wrote, so computing the iterations together would
change the math. The loop becomes a StanLIR `For` op with ten trips. The
state `s` and the running `lp` are values that the loop carries from one
trip to the next. The body computes the dot product, the `tanh`, the
scaled second element, the density and an `lgamma` call.

`w` does not appear as a computation anywhere. `[0.8, 0.2]'` is
`DataOnly`, so stanli computes it when the model loads, and its values
become constants of the program.

In [fast mode](fast-mode.md), a pass unrolls a short loop like this one
that calls a density (at most 32 trips), so the later passes see one
straight-line copy per trip. The default mode keeps the loop.

### The backward of a loop

The dot product's derivative with respect to `w` needs the values of `s`
at the moment the dot product ran. But each trip writes a new `s`, so by
the time the backward runs, the values that an earlier trip read are gone
from the loop's carried values. Reverse-mode AD handles this when it
writes the forward function: in a loop body, the forward pushes each value
that the backward will need onto the tape, once per trip. The backward
function runs the trips in reverse order and pops those values as it goes.

Reverse-mode autodiff always makes this trade. It must remember enough of
the forward pass to run the chain rule backward. CmdStan remembers by
recording a tape node for every operation, on every evaluation. stanli
decides once, at load, which values to remember, and the tape holds only
those values.

In a build with the JIT, the runner compiles both functions into machine
code once the program has run often enough, loop included. The kernel
calls, such as `lgamma`, still run the same precompiled kernels, and their
backward functions are the same code that the interpreter calls.

## Reproduce it

From a built checkout (see [hacking.md](hacking.md)), save the three
models as `ex1.stan`, `ex2.stan` and `ex3.stan`. Save this data as
`ex1.json`:

```json
{"N": 5, "x": [-2, -1, 0, 1, 2], "y": [-1.9, -1.1, 0.2, 0.9, 2.1]}
```

Save `{"y": 0.7}` as `ex23.json`. Then write the unoptimized MIR of each
model (an encoded document that `execution_manifest` reads, not the tree
printed above), and evaluate the model:

```
build-rel/stanli_check --emit-mir ex1.stan --passes none > ex1.mir
build-rel/execution_manifest ex1.mir ex1.json --program  # the StanLIR programs
build-rel/execution_manifest ex1.mir ex1.json            # which engine runs each part
build-rel/stanli_check ex1.stan ex1.json                 # lp and gradient at one point
```

Use the same commands for `ex2` and `ex3`, with `ex23.json`.
`STANLI_DISABLE_JIT=1` runs the interpreter alone, and `STANLI_STRICT=1`
keeps CmdStan's order of evaluation.
