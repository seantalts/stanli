# Why should I trust this?

stanli reimplements the Stan runtime. We test it against CmdStan at the
versions pinned in [`deps/pins.env`](deps/pins.env).

## TL;DR

- **Whole-model parity:** <!--gen:testing_models-->457<!--/gen--> reference models
  checked against CmdStan at 3 points each (<!--gen:testing_points-->1371<!--/gen-->
  points, <!--gen:testing_values-->1,616,721<!--/gen--> values), plus 80-digit
  true-value checks on <!--gen:testing_truth_entries-->521<!--/gen--> entries
  across <!--gen:testing_truth_models-->96<!--/gen--> models.
- **posteriordb match:** <!--gen:corpus_verified-->118/120<!--/gen-->
  posteriordb models match CmdStan's log density and full gradient
  (<!--gen:corpus_bitwise-->5<!--/gen--> bitwise identical; worst relative
  deviation <!--gen:corpus_worst-->2.0e-11<!--/gen-->).
- **Benchmarked corpus:** <!--gen:benchmark_models-->415<!--/gen--> application
  models are timed and numerically gated against CmdStan (median
  gradient <!--gen:corpus_median-->4.80x<!--/gen--> faster; see
  [benchmarks](docs/benchmarks.md)).
- **Language & distributions:** stanc3's language suites (1,382 `good` and 1,200
  `bad` models), **73/73 densities**, and **108/108 CDF/LCDF/LCCDF functions**
  (zero unexpected unsupported signatures; see
  [coverage](docs/coverage.md)).

## What this means for your models & downstream packages

- **Distributional correctness:** Your posterior distribution matches CmdStan's.
  stanli checks log densities, full gradients, and generated quantities against
  CmdStan and (where available) 80-digit reference math.
- **Deterministic multi-chain and multi-thread draws:** On one machine and
  build with the same seed and data, draws are bit-identical whether you run
  chains sequentially or in parallel, and across `threads_per_chain="auto"`
  and every count above 1 (`threads_per_chain = 1` skips loop outlining and
  matches to floating-point tolerance).
- **Why single-point ULPs can differ across CPUs or releases:** Fused
  multiply-add, SIMD summation order, and platform `libm`/BLAS updates can
  shift individual evaluations by a few ULPs — and change individual NUTS draws
  across releases or hardware — without changing the posterior distribution.
- **Testing downstream R packages:** Assert distributional and convergence
  properties rather than pinning exact draw bits. stanli exports three helpers
  for this: `stanli_check_fit_ok()` (R-hat, ESS, divergences, treedepth),
  `stanli_check_draws_close()` (MCSE-aware posterior summary comparisons), and
  `stanli_check_log_prob_close()` (log densities and gradients).

This page has five detailed parts:

- [Two tiers](#two-tiers) of numerical contract
- [What the replay checks](#the-rule) for every model, and where CI runs it
- [Every model](#every-model), with how accurate each engine is on it
- [The checks](#the-checks) that CI and we run
- [Known limits](#known-limits)

<a id="three-tiers"></a>

## Two tiers

stanli's numerical contract has two tiers. Each tier names the value that
a result is checked against, the changes that it allows, and its gate.

| tier | checked against | allows | gate | status |
| --- | --- | --- | --- | --- |
| `default` | the true value, from an 80-digit evaluation ([`tools/hp`](tools/hp/README.md)), and CmdStan's value | any change that keeps every value within the gate: FMA, vectorized or blocked reductions, SIMD kernels, reassociation and other algebraic rewrites | [the default gate](#the-default-tier) on every value that the ledger stores a true value for, and 1e-9 relative error against CmdStan on every value ([the replay](#the-rule)) | CI runs it on the shipped build in every pull request and after every merge |

The goal is to be accurate, not to match Stan Math. stanli does not have to
compute in CmdStan's order or match CmdStan's bits. Where the ledger stores
a true value, a result that is at least as close to it as CmdStan's passes.

There used to be a third tier, `strict`, which computed in CmdStan's order
and held every value to within 10 ULP of CmdStan. It has been removed.
`STANLI_STRICT=1` is ignored, and setting it prints a deprecation notice.

<a id="the-default-tier"></a>

### The default tier

Call an engine's value `y`, its 80-digit value `t` and CmdStan's value `c`.
The value can be a log density, a gradient entry, a directional derivative
or an output. It passes when

    |y - t| <= max(k * u * S, |c - t|)    or    |y - c| <= 10 ULP of c
    S = max(|t|, min(A, kappa_max * B), F),   B = max(|t|, F)

with `u = 2^-53`, `k = 20` and `kappa_max = 2^19`:

- `A` is the value's absolute condition scale (below). `A / B` is its
  condition number.
- `F` is a floor: 0 for a log density and an output, and the largest entry
  of the 80-digit gradient for a gradient entry. For a derivative along a
  unit vector it is the 2-norm of CmdStan's gradient, and for a sampled
  coordinate CmdStan's largest gradient entry, both over CmdStan's finite
  entries. At a point without a CmdStan gradient (points 3 and 4, and the
  near-mode and tail points) it is the largest 80-digit derivative measured
  there, which is smaller than the gradient's norm by about `sqrt(n)`, so
  these points are scored more strictly. The floor of a gradient
  entry is the scale that [the distance](#the-ulp-gate) uses, and it keeps an
  entry that cancels to nearly zero from failing on rounding that is small
  next to the gradient.
- `|c - t|` means that stanli never has to be closer to the true value than
  CmdStan. A value without a CmdStan value drops this term.
- By the second clause, a value `y` within 10 ULP of a finite CmdStan value
  `c` (`|y - c| <= 10 * ulp(c)`) always passes, as `cmdstan`, even when `c`
  is itself farther from `t` than `k * u * S`. Without the clause,
  `t = 1000`, `c = t * (1 + 25u)` and `y = c + 8 ULP` would fail a value
  that differs from CmdStan only by rounding. The price is that a `y` that
  matches CmdStan also passes
  where `t` is wrong, so the checks on the 80-digit evaluator itself carry
  that risk. When the gate scores CmdStan's own values, it drops both
  clauses that use `c`.
- If `S` is 0, `y` must be within `k` subnormal steps of 0. Non-finite values
  must match: both NaN, or the same infinity.

Why `k = 20`: when `A` and `F` are at most `|t|`, the bound is
`20 * 2^-53 * |t|`, which is between 10 and 20 ULP of `t`. So at condition
number 1 the first clause allows about 10 ULP, measured from the true value.
CmdStan can be farther than that from `t`, and the `|c - t|` term and the
second clause keep a value that matches CmdStan from failing there. The
calibration over the corpus is in
[the note](notes/validation/2026-12-06-default-tier-oracle.md).

**Provenance of the calibration numbers.** Every number that this page and
[`tools/hp/README.md`](tools/hp/README.md) quote from that calibration was
measured against CmdStan, on MIR that `deps/stanc3/stanc` compiled from stanc3
`1083383`. `deps/pins.env` holds the current stanc3 pin. No stanli arm was built or scored
for that calibration: that needs a build against the current pin. The
replay checks the shipped build against the default gate only on the values
that the ledger stores true values for, and with `A = 0` (see
[CI](#default-tier-platforms)).

Why `kappa_max = 2^19`: `k * u * kappa_max` is 1.16e-9, close to the 1e-9
that the corpus benchmark ([`tools/numerical_gates.py`](tools/numerical_gates.py))
allows. The two gates measure different things. The benchmark compares stanli
with CmdStan by `|a - b| / max(|a|, |b|, 1)`, and the default gate compares a
value with the true value. They are independent, and a model must pass both:
the default gate does not relax the benchmark's gate or its named exceptions.
A value with a larger condition number is ill-conditioned. Its bound is capped there, and a value that passes only with
the uncapped `A` is reported as `ill_conditioned`. It needs a named exception
with its measured cause, as `ILL_CONDITIONED` in `tools/verify_refs.py` and
the gates in `tools/numerical_gates.py` have today.

**How `tools/hp` computes `A`.** `A` is the larger of two estimates. Both
come from the 80-digit evaluation and never from the engine under test, so a
wrong value cannot widen its own bound.

1. **Terms.** The evaluator records the terms that make up the target: each
   element of a density, each Jacobian term and each other increment of
   `target`. For the log density, `A = sum |term|`. For gradient coordinate
   `i`, `A_i = sum |d term / d theta_i|`, from the same central differences
   that give the gradient, so it costs no extra evaluations. Adding `n`
   terms in any order has an error of at most about `(n - 1) * u * A`, and a
   pairwise or blocked sum about `log2(n) * u * A`. Reverse mode adds up a
   gradient entry from the same terms, so `A_i` plays the same role for it.
2. **1-ULP nudges** (`hp_eval.py --nudges R`). The point moves by one ULP in
   every coordinate, up or down by a seeded draw (a coordinate at 0 moves by
   `u`), and `A = max |y(nudged) - y| / u` over `R` nudges. The reasons in
   `tools/numerical_gates.py` quote this measurement. It costs `R`
   evaluations for the log density, and `2nR` for a full gradient.

By default `hp_eval.py` uses only the terms (`--nudges 0`). The nudges rarely
change a verdict: over 123 models where CmdStan failed some value, two nudges
per point turned 3 of 149 failing log densities into passes. The terms
themselves pass 981 log densities over the corpus, against 975 with `A = 0`.
These counts are CmdStan's values scored on MIR from stanc3 `1083383`, not
from the current stanc3 pin (see the provenance paragraph above).

The limits of these estimates:

- The terms do not see cancellation inside one term, such as a dot product
  in a linear predictor or a matrix factorization. The nudge sees some of
  it, and the CmdStan term covers the rest.
- A larger `A` passes more values. The cap at `kappa_max` limits that.
  Each term counts once, so the term scale is never smaller than `|t|`, but
  it can be much larger than the error of a well-ordered sum.
- `A` too small fails good values. Gradient entries near zero have the floor
  `F`. When the two finite differences take different branches, their term
  lists differ in length, and the coordinate falls back to `A = 0`.
- Data are not nudged. Both engines read the same doubles.
- For a sum of many terms, `k` does not grow with `n`. CmdStan adds up a
  target in order, and at large `n` its error can exceed `k * u * A`. In
  `nn_rbm1bJ100` it is 1,007 and 7,365 times `u * S` at points 0 and 2, with
  every term of one sign. Values like these pass by the CmdStan term.

**Approximation by design.** Some functions compute an approximation on
purpose: the ODE solvers stop at their tolerances, the algebraic solvers at
theirs, `integrate_1d`, `integrate_1d_double_exponential` and
`integrate_1d_gauss_kronrod` at theirs, and `wiener_lpdf` stops its
series at an error bound of 1e-6. `tools/hp` computes their exact values with
a Taylor-series ODE integrator, Newton's method, tanh-sinh quadrature and the
full series. CmdStan's distance from those values is method error, not
rounding: the log density of `brms_wiener` is 2.8e-11 from it, and that of
`examplemodels_ode_one_comp_mm` 1.6e-10. A value that depends on one of these
functions passes within `|c - t| + k * u * S`. Without a CmdStan value it is
reported as `method`, which the gate cannot score.

A Taylor series is exact only where the ODE's right-hand side is smooth.
Linear interpolation of data or a branch on the state makes it wrong without
warning, so `tools/hp` also solves each ODE with a Dormand-Prince integrator
at a tolerance of 1e-16 for each step. If the two solutions differ in any component by
more than 1e-12 of that component's largest value, the model gets no reference value.
`beeguts_guts_sd` and `rbioacc_odetk` interpolate data and are refused.

`tools/hp` has no reference for the adjoint ODE solver, for DAEs or for
`wiener_lpdf` with 5 or 7 parameters. Stiff ODEs need so many Taylor steps
that they reach the timeout.

<a id="default-tier-large-models"></a>

### Large models

An evaluation at 80 digits costs about a microsecond for each operation. A
full finite-difference gradient takes `2n + 1` evaluations of the full data.
At `N = 10^5` to `10^6` rows, or with thousands of parameters, that is too
slow. The default tier is checked with three kinds of evidence instead:

1. **Full data, `O(1)` evaluations.** `hp_eval.py` evaluates the log
   density, `--dirs D` derivatives along seeded unit vectors (`2D`
   evaluations) and `--coord-sample K` seeded coordinates (`2K`
   evaluations), each with its condition scale, at the full `N`. The cost
   does not depend on `n`, and `--jobs` runs the evaluations in parallel. A
   projection on a random unit vector has the size of the whole gradient
   error, so `D = 4` directions find an error spread over many coordinates,
   but they dilute an error in one coordinate by about `1/sqrt(n)`. The
   sampled coordinates catch such an error with probability about `K / n`
   for each coordinate that has it.
2. **Smaller data, every coordinate.** The same program on smaller data
   gets the full finite-difference gradient. This checks every
   coordinate's code, but not how the error grows with `N`.
3. **Full data, every coordinate, against CmdStan.** CmdStan's gradient at
   the full `N` costs one evaluation, and the replay and the corpus
   benchmark compare every entry within 1e-9.

The first kind finds error that grows with `N`, the second finds an error in
one coordinate's code, and the third bounds every coordinate at the full
size. For dense models, `tools/hp` multiplies matrices exactly with BLAS
([the dense path](tools/hp/README.md#the-dense-path)): one 80-digit log density
of `nn_rbm1bJ100` (a 60,000 x 785 data matrix, 79,411 parameters) takes 30
to 54 s, and the whole model, at 3 points with 4 directions, 449 s with
`--jobs 8`; each worker process reaches 12.3 GB, so `--jobs 8` needs
proportionally more memory in total. It did not finish within 1,800 s before.

<a id="default-tier-platforms"></a>

### Platforms and identical bits

The true values do not depend on the platform, so the default gate is the
same formula on every platform. One libm can differ from another by an ULP
or so in a transcendental function. At condition number 1 the bound leaves at
least 10 ULP for that. FMA is allowed. Where a platform's libm moves a value
past its bound, the ledger gives that value a bound for that platform
(`platform_bounds`, see [true values](#true-values)).

**CI.** The replay checks the shipped build on Linux x86-64 in each pull
request, and on macOS arm64 after a merge and for a pull request that can
move a value of the replay. It holds every value that the ledger stores a
true value for to the default gate, and every value to 1e-9 against
CmdStan. The replay scores the default gate with `A = 0`, so
`S = max(|t|, F)`, because the ledger stores no condition scale. The second
clause still passes a value within 10 ULP of CmdStan. A value that the gate
fails still passes within its entry's measured bound, which is
`max(bound, 10)` ULP, or the platform's own `platform_bounds` entry where it
has one. Only [`tools/hp/hp_eval.py`](tools/hp/hp_eval.py) scores the full
condition scale `A`, with the condition number `A / B` capped at
`kappa_max = 2^19`. A value without a stored true value is held only to
1e-9 (see [Known limits](#most-values-have-no-true-value)). Windows does not replay
the main corpus; it runs CTest, which includes the local corpora. The CI
runners' CPUs vary, and hosted runners do not guarantee AVX-512, so the
check must hold on whichever CPU a runner has.

**Identical bits.** The default tier does not promise the same bits on
different instruction sets, operating systems or CPU models. It promises the
default gate on each of them. On one machine, one build with one seed and the
same data must give the same draws: a kernel may choose its order of
summation by instruction set, but not by thread timing. The `veclift` JIT and `veclift::blas` select an x86-64 tier (AVX-512, AVX2,
SSE4.1, or SSE2) and FMA path from the CPU at run time. The libraries that
stanli calls can choose, though. glibc on x86-64 selects FMA builds of `exp`, `log`, `log2`, `pow`,
`atan`, `atan2`, `asin`, `atanh`, `sinh`, `expm1` and `log1p` at load time
when the CPU has FMA and AVX2 (`sysdeps/x86_64/fpu/multiarch/ifunc-fma.h`),
and the system BLAS and LAPACK (Accelerate on macOS) choose their own
kernels. We have
not compared results across CPU models, so the same bits on every CPU of a
platform is not measured, and not promised.

<a id="multiply-add-contraction"></a>

**Multiply-add contraction.** In the default tier, StanLIR turns a multiply
whose only use is an add or a subtract in the same region into one fused
multiply-add: `a*b + c`, `c - a*b` and `a*b - c`. It contracts once per
program, after cleanup and before AD, so a values-only evaluation and a
gradient evaluation fuse the same pairs and give the same bits. The JIT
fuses on aarch64, and on x86-64 when the CPU has FMA and AVX. The
interpreter fuses when the compiler targets FMA (`__aarch64__` or
`__FMA__`). A baseline x86-64 build asks the CPU at run time, as the JIT
does, and then calls libm's `fma`, which rounds once as the instruction
does, so the interpreter and the JIT give the same bits on an FMA CPU.
Without FMA both compute `(a*b) + c` with two roundings. Lowering also
folds `x + 0.0` and `x - 0.0` to `x`, so the default tier does not keep the
sign of a zero there. No switch turns either off: `STANLI_STRICT`, which
once did, is ignored and prints a deprecation notice. The
same caveats about libm and the system BLAS apply. On other operating systems,
results can differ wherever the libms differ. To reproduce a run bit for bit,
use the same build on the same machine.

**JIT and interpreter.** A program runs in the interpreter until its
machine code from the JIT is ready, so the two must give the same bits.
`test_jit_bits` (`tools/check_jit_bits.py`, in builds with the JIT) runs
every corpus model at five points, once with every program compiled
(`STANLI_JIT_FORCE=1`) and once interpreted (`STANLI_DISABLE_JIT=1`), and
compares lp, the gradient, the write_array values and the error messages
as text with 17 significant digits. NaN prints without its sign, which is
the one difference that the JIT allows: the sign bit of a NaN that
arithmetic produces (see `runtime/src/jit_veclift.hpp`). It
also runs the MIR fixtures under `tests/fixtures`. Both runs must exit with 0, and the
forced run must compile every program that it runs. The cases that cannot
(fixtures without data, programs that stanli rejects, and programs that the
JIT does not take) are listed in `tools/check_jit_bits_expected.json` with
the message or reason, and a listed case that stops failing that way fails
the test. It replays posteriordb too when `deps/posteriordb` holds a
checkout.
`test_stanlir_background_jit` checks the switch itself: a runner switches
only between evaluations, every gradient before and after it has the
interpreter's bits, and a program can be destroyed, many threads can reach
the run count at once, and a process can fork while a compile is queued or
running. `test_jit_unload` unloads the library while a compile runs; on
Windows it also checks that the library goes away once the worker thread
has given its reference back. `tests/test_wheel_jit.py` runs against the
installed wheel and fails when the library did not run generated code.

<a id="numerical-policy"></a>
<a id="the-rule"></a>

## What the replay checks

Each model has three fixed test points in unconstrained space. At each
point stanli computes the log density, every gradient entry and every value
that a draw writes. A draw writes the constrained parameters, the
transformed parameters and the generated quantities. The code calls these
values `write_array`, and this page calls them outputs.

**Each of those numbers must be within 1e-9 relative error of the number
that CmdStan computes. Where [`tests/ulp_ledger.json`](tests/ulp_ledger.json)
stores the true value of a number, the number must also pass
[the default gate](#the-default-tier) against it.**

This applies to every model in every corpus. Some details:

- A ULP is one step between adjacent doubles.
- stanli and CmdStan call the same Stan Math with the same floating-point
  flags. Most differences come from the order in which each engine adds up a
  sum.
- If CmdStan rejects a point, stanli must reject it too. If CmdStan returns
  NaN or an infinity, stanli must return the same. One kind of point breaks
  this on purpose, and no corpus model has one: a vectorised density whose
  value is finite, but which Stan Math computes from a part summed over all
  elements that overflows, such as a sum of squares near 1e308. CmdStan then
  returns -inf, and stanli, which adds each element's term, returns the
  finite value (`test_sum_accuracy`). The replay would report such a point
  as a failure.
- stanli does not have to match CmdStan in every bit.

<a id="true-values"></a>

**The ledger stores the true value of some values at each point, from an
80-digit evaluation of the model ([`tools/hp`](tools/hp/README.md)). The run
checks each of those values with the default gate, with `A = 0`. A value
that fails the gate still passes if it is within the bound of its ledger
entry, which is at least 10 ULP of the true value.**

- The bound of an entry is the largest distance of stanli from its true
  values over the three points, as `tools/hp/ledger_accuracy.py
  --write-true-values` last measured it. The bound matters only where the
  gate is too tight for a value, such as a value that one platform's libm
  moves.
- Some values amplify one rounding of an input. On Linux, for example,
  glibc's `tanh` is one ULP from macOS's at two parameters of
  `GLM_Poisson_model`, and its output `log_lambda.11` sums terms near 1 to
  0.0019, so it is 590 ULP from the true value there and 78 on macOS. Such
  an entry stores a bound for each platform that measures more
  (`platform_bounds`), and that platform uses it in place of the bound. We
  have <!--gen:testing_truth_platform-->7<!--/gen--> such entries, for
  the platforms <!--gen:testing_truth_platforms-->Linux aarch64, Linux x86_64<!--/gen-->.
- A replay prints a `TRUTH_MEASURED` line for each entry with a value that
  fails the gate and is farther from its true value than the entry's bound
  on that platform. `tools/verify_refs.py --truth-bounds-from LOG ...`
  raises the platform bounds to what those lines measured, and takes the
  largest over the logs, so that a Linux x86-64 bound holds for the GCC and
  the Clang build. Nothing lowers a platform bound.
- A change that moves stanli closer to the true value can move it away from
  CmdStan. With a true value, such a change passes.
- A value within 10 ULP of CmdStan passes the gate, even where CmdStan is
  far from the true value.
- The entries came from the earlier ledger of bounds against CmdStan. An
  entry got true values where stanli was closer to the true value than
  CmdStan. A gradient entry also needed a full finite-difference gradient
  from the 80-digit evaluation at every point that CmdStan accepts.
- <!--gen:testing_truth_entries-->521<!--/gen--> entries of <!--gen:testing_truth_models-->96<!--/gen--> models store true
  values. The bounds of <!--gen:testing_truth_over-->36<!--/gen--> of them are over 10.
- `tools/hp/ledger_accuracy.py --write-true-values` refreshes the existing
  entries ([`tools/hp`](tools/hp/README.md#the-ulp-ledger)). It never raises
  a bound, and it adds no entries.

<a id="the-ulp-gate"></a>

### How we count the distance

Call the true value `t`, CmdStan's value `a` and stanli's value `b`. The
distance of `b` from the true value is `|b - t| / ulp(S)`. For a gradient
entry, `S` is the largest CmdStan gradient entry in magnitude. For the log
density and for an output, `S` is `|a|`, so each output is measured by its
own size.

We need this `S` for gradient entries that cancel to nearly zero. When one
term of such an entry rounds differently, the entry can move by millions of
its own ULP. Measured against the largest gradient entry, the same move is a
few ULP. `S` uses only CmdStan's values, so a wrong stanli value cannot make
`S` larger.

The ledger stores `S` with `t`. We took `S` from the macOS arm64 recording of
CmdStan, so the distance does not depend on the CmdStan recording of the
platform that runs the check. An output or log density that is exactly 0 in
CmdStan but not in the true value has `S = |t|` there. One that is exactly
0 in both has no true value at that point. If either value is NaN or
infinite, the two must be the same.

<a id="where-ci-enforces-the-rule"></a>

### Where CI runs the replay

Pull requests replay the main corpus on Linux x86-64. macOS arm64 replays it
after a merge to `main`. It also replays it for a pull request that changes
a file that can move a value of the replay: the runtime, the compiler and
its pins, the build files, `stanli_check`, the replay script and the modules
it uses, `tools/hp`, the ULP ledger, the CmdStan references or a local
corpus model. The `changes` job in
[`wheels.yml`](.github/workflows/wheels.yml) has the list.

Most CmdStan references come from macOS arm64. Linux x86-64 has its own
recording of the <!--gen:testing_brms_models-->124<!--/gen--> brms models,
with Clang and with GCC. Every other platform replays the macOS arm64
recording.

On every platform, the relative error `|a - b| / max(|a|, |b|, 1)` of every
value must be below 1e-9. A true value can stand in for this check, one
value at a time. A value may miss 1e-9 if the ledger stores its true value
in an entry of its own (not a `grad` or `wa` entry), and either the entry's
bound on this platform is 10 or less and stanli is within it, or the value
passes the default gate by its first clause or by being no farther from the
true value than CmdStan. The run then prints a `TRUE VALUE EXCUSES` line
with the value's distance from CmdStan and from its true value. Every other
value keeps the 1e-9 limit. `--no-wa` and the local corpora use
no true values, so they excuse nothing.

| limit | applies to |
| --- | --- |
| the default gate, or the entry's bound, from the true value | the values whose ledger entries store true values, with a platform's own bound where it has one |
| 1e-9 relative error | every value of every model, except a value that its true value excuses |
| rejections and non-finite values match | every point |

The checks are the same on every platform, because the true values do not
depend on the platform. The bounds can, through each platform's libm. The
three points are the same parameter values on every platform. The replay in
WebAssembly does not use the true values.

Windows runs the `fixtures` corpus and the other local corpora in CTest. It
does not run the main corpus. On pull requests the Windows x64 job runs only
the 10 signature models that carry the CTest label `signature_refs_smoke`
([see below](#the-local-corpora)). It runs all 74 after merge.

### The limit of each kind of comparison

This table gives the limit for each kind of numerical comparison and the file
that lists its exceptions.

| comparison | limit | exceptions |
| --- | --- | --- |
| a model's values against their true values, where the ledger stores them | the default gate, or at least 10 ULP | the bounds of `true_values` in [`tests/ulp_ledger.json`](tests/ulp_ledger.json) |
| a model's values against CmdStan | 1e-9 relative error | `ILL_CONDITIONED` and `MISMATCH_OUTPUTS` in [`tools/verify_refs.py`](tools/verify_refs.py), and a value that its true value excuses. They name <!--gen:testing_floored_models-->7<!--/gen--> models, which the table below marks. |
| two gradient entries of the `fixtures` corpus against a value computed from the model's outputs | 2 ULP | none (`INDEPENDENT_VALUES` in `tools/verify_refs.py`) |
| stanli's execution paths against each other | every bit | [`tests/cross_path_ledger.json`](tests/cross_path_ledger.json) |
| one kernel against the Stan Math call that it replaces | every bit | the budget written at the assertion |
| a generated signature case against BridgeStan | 10 ULP | the per-case entries of the conformance baseline |
| stanli's NUTS against Stan's NUTS services | every bit | none |

<a id="comparison-with-cmdstan-on-complete-models"></a>

## Every model

The main corpus has <!--gen:testing_models-->457<!--/gen--> models. We recorded CmdStan's
answers at 3 points for each model. That makes <!--gen:testing_points-->1371<!--/gen--> points
and <!--gen:testing_values-->1,616,721<!--/gen--> values. CmdStan rejects <!--gen:testing_rejected_points-->12<!--/gen-->
of the points.

The ledger stores [true values](#true-values) for <!--gen:testing_truth_entries-->521<!--/gen-->
entries of <!--gen:testing_truth_models-->96<!--/gen--> models, and the run checks those values
against them.

<!--gen:testing_collections-->
| source | models | models with true values |
| --- | ---: | ---: |
| posteriordb | 120 | 45 |
| educational | 13 | 1 |
| brms | 124 | 5 |
| rethinking | 62 | 20 |
| cogmod | 22 | 11 |
| ctsem | 3 | 0 |
| examplemodels | 27 | 7 |
| stanguide | 6 | 0 |
| casestudies | 7 | 0 |
| workloads | 26 | 0 |
| oncobayes2 | 3 | 1 |
| rstanarm | 4 | 1 |
| multinma | 2 | 0 |
| epinow2 | 2 | 1 |
| mlumr | 2 | 1 |
| rbioacc | 1 | 0 |
| beeguts | 1 | 0 |
| hdbayes | 2 | 0 |
| ecoensemble | 2 | 0 |
| hbayesdm | 4 | 2 |
| bmgarch | 2 | 0 |
| walker | 2 | 0 |
| bayesdfa | 2 | 1 |
| rmsb | 2 | 0 |
| regressions | 16 | 0 |
| all | 457 | 96 |
<!--/gen-->

The models come from posteriordb, brms formulas, the code of Statistical
Rethinking, cogmod's brms families, the Aalto Bayesian data analysis course
(`educational`), ctsem's state-space template, stan-dev/example-models, the
Stan User's Guide and 13 CRAN packages. The `regressions` models are programs
that stanli once failed to compile.
[`tools/corpus_inventory.py`](tools/corpus_inventory.py) lists them all.

### How accurate each engine is

We also evaluated each model with 80 digits of precision
([`tools/hp`](tools/hp/README.md)). That gives the true value of the log
density, of each gradient entry and of each output. For each model, the big
table gives the mean distance of CmdStan's values from the true values, and
the mean distance of stanli's values, in ULP. The mean is over all values at
all three points.

This table counts the models where one engine has the smaller mean:

| values | models scored | stanli closer | CmdStan closer | the same |
| --- | ---: | ---: | ---: | ---: |
| log density | <!--gen:testing_scored_lp-->370<!--/gen--> | <!--gen:testing_scored_lp_stanli-->176<!--/gen--> | <!--gen:testing_scored_lp_cmdstan-->82<!--/gen--> | <!--gen:testing_scored_lp_same-->112<!--/gen--> |
| gradient | <!--gen:testing_scored_grad-->337<!--/gen--> | <!--gen:testing_scored_grad_stanli-->221<!--/gen--> | <!--gen:testing_scored_grad_cmdstan-->56<!--/gen--> | <!--gen:testing_scored_grad_same-->60<!--/gen--> |
| outputs | <!--gen:testing_scored_wa-->367<!--/gen--> | <!--gen:testing_scored_wa_stanli-->125<!--/gen--> | <!--gen:testing_scored_wa_cmdstan-->16<!--/gen--> | <!--gen:testing_scored_wa_same-->226<!--/gen--> |

We scored <!--gen:testing_scored_values-->826,207<!--/gen--> values in total. stanli is closer to
the true value in <!--gen:testing_values_stanli_closer-->27,058<!--/gen--> of them and CmdStan is
closer in <!--gen:testing_values_cmdstan_closer-->17,866<!--/gen-->. The two engines are the same
distance away in the rest.

We measured these numbers on macOS arm64 on <!--gen:testing_accuracy_date-->2026-11-28<!--/gen-->, at
commit <!--gen:testing_accuracy_source-->`b4900908`<!--/gen-->. CI does not measure them again.

### How to read the table

- **parameters** is the number of gradient entries.
- **outputs** is the number of `write_array` values at one point.
- The **lp**, **gradient** and **outputs** columns come in pairs. The first
  column of a pair is CmdStan's mean distance from the true value, in ULP. The
  second is stanli's. A smaller number is more accurate. We count the distance
  as [above](#the-ulp-gate).
- If both columns of a pair are large, double arithmetic loses digits at those
  points in both engines.
- An empty cell means that we have no 80-digit value. The 80-digit evaluator
  gives no gradient for a model with more than 300 parameters. It does not
  implement some functions, such as the ODE solvers and the wiener density. It
  skips an output that depends on a random draw.
- **limit** gives, for each kind of value with true values, the largest
  bound from the true value in ULP, on macOS arm64 and on each platform with
  a larger bound of its own. A value with a true value passes within that
  bound or by the default gate. `1e-9` means that the model has no true
  values, so the replay holds its values only to 1e-9 relative error
  against CmdStan.
- **also** lists other limits on the model. An ill-conditioned model and a
  known mismatch have their own relative-error limit for the values that the
  cell names.

`python3 tools/gen_docs.py` writes the table. It reads the CmdStan references,
the ledger, `tools/verify_refs.py` and the recorded measurements in
[`accuracy.json`](docs/internal/artifacts/accuracy.json). CI fails when the
table and those files disagree.

<!--gen:testing_corpus_table-->
| model | source | parameters | outputs | lp: CmdStan | lp: stanli | gradient: CmdStan | gradient: stanli | outputs: CmdStan | outputs: stanli | limit | also |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `2pl_latent_reg_irt` | posteriordb | 531 | 549 | 226 | 0.55 |  |  | 0.01 | 0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `accel_gp` | posteriordb | 66 | 72 | 1.51 | 0.29 | 0.06 | 0.02 | 0.02 | 0.02 | 1e-9 |  |
| `accel_splines` | posteriordb | 82 | 160 | 0.58 | 0.21 | 0.09 | 0.07 | 0.06 | 0.06 | 1e-9 |  |
| `arK` | posteriordb | 7 | 7 | 3.76 | 1.76 | 0.56 | 0.18 | 0.02 | 0.02 | 1e-9 |  |
| `arma11` | posteriordb | 4 | 4 | 0.60 | 0.93 | 0.60 | 0.60 | 0.05 | 0.05 | 1e-9 |  |
| `blr` | posteriordb | 6 | 6 | 0.90 | 1.24 | 0.65 | 0.65 | 0.04 | 0.04 | 1e-9 |  |
| `bones_model` | posteriordb | 13 | 13 | 0.64 | 0.64 | 0.58 | 0.57 | <0.01 | <0.01 | 1e-9 |  |
| `bym2_offset_only` | posteriordb | 3845 | 9610 | 2.18 | 2.63 |  |  | 3.9e302 | 3.9e302 | 1e-9 |  |
| `covid19imperial_v2` | posteriordb | 51 | 8457 | 0.56 | 0.99 | 0.13 | 0.05 | 1.30 | 1.12 | 1e-9 |  |
| `covid19imperial_v3` | posteriordb | 51 | 8457 | 0.56 | 0.99 | 0.13 | 0.05 | 1.30 | 1.12 | 1e-9 |  |
| `diamonds` | posteriordb | 26 | 27 | 1.63 | 1.96 | 0.60 | 0.09 | 2.43 | 0.16 | outputs 12 from the true value |  |
| `dogs` | posteriordb | 3 | 2253 | 25.1 | 1.18 | 4.55 | 0.21 | 0.06 | 0.06 | lp 10 from the true value, gradient 10 from the true value |  |
| `dogs_hierarchical` | posteriordb | 2 | 752 | 9.39 | 4.28 | 3.52 | 1.54 | 0.27 | 0.27 | lp 10 from the true value |  |
| `dogs_log` | posteriordb | 2 | 2252 |  |  |  |  |  |  | 1e-9 |  |
| `dogs_nonhierarchical` | posteriordb | 65 | 946 | 10.1 | 1.99 | 0.04 | 0.04 | 0.32 | 0.32 | lp 10 from the true value |  |
| `dugongs_model` | posteriordb | 4 | 6 | 0.18 | 0.67 | 0.43 | 0.34 | 0.15 | 0.15 | 1e-9 |  |
| `earn_height` | posteriordb | 3 | 3 | 3.33 | 0.33 | 0.91 | 0.91 | 0.04 | 0.04 | 1e-9 |  |
| `eight_schools_centered` | posteriordb | 10 | 10 | 0.70 | 0.30 | 0.06 | 0.06 | <0.01 | <0.01 | 1e-9 |  |
| `eight_schools_noncentered` | posteriordb | 10 | 18 | 0.56 | 0.23 | 0.10 | 0.10 | 0.86 | 0.86 | 1e-9 |  |
| `election88_full` | posteriordb | 90 | 11656 | 255 | 0.82 | 1.96 | 0.04 | 0.49 | 0.49 | lp 10 from the true value, gradient 10 from the true value |  |
| `garch11` | posteriordb | 4 | 4 | 0.45 | 0.27 | 3.02 | 3.25 | 0.15 | 0.15 | 1e-9 |  |
| `GLM_Binomial_model` | posteriordb | 3 | 83 | 2.52 | 0.23 | 0.46 | 0.16 | 0.29 | 0.29 | 1e-9 |  |
| `GLM_Poisson_model` | posteriordb | 4 | 84 | 14.5 | 0.51 | 0.51 | 0.21 | 1.1e305 | 7.2e270 | lp 10 from the true value, outputs 78 from the true value, outputs 590 from the true value on Linux aarch64 and Linux x86_64 |  |
| `GLMM1_model` | posteriordb | 237 | 2395 | 16.9 | 0.52 | 0.07 | 0.07 | <0.01 | <0.01 | lp 10 from the true value |  |
| `GLMM_Poisson_model` | posteriordb | 45 | 125 | 13.2 | 10.2 | 1.03 | 0.55 | 7.5e304 | 4.8e270 | lp 14 from the true value, gradient 16 from the true value, gradient 37 from the true value on Linux aarch64 and Linux x86_64, outputs 19 from the true value, outputs 20 from the true value on Linux aarch64 and Linux x86_64 |  |
| `gp_pois_regr` | posteriordb | 13 | 24 | 0.73 | 0.73 | 0.21 | 0.21 | 0.28 | 0.28 | 1e-9 |  |
| `gp_regr` | posteriordb | 3 | 3 | 0.80 | 0.80 | 0.69 | 0.69 | 0.17 | 0.17 | 1e-9 |  |
| `gpcm_latent_reg_irt` | posteriordb | 530 | 550 | 56.2 | 0.94 |  |  | 0.03 | 0.04 | lp 10 from the true value, gradient 16 from the true value |  |
| `grsm_latent_reg_irt` | posteriordb | 408 | 418 | 182 | 1.55 |  |  | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `hier_2pl` | posteriordb | 669 | 804 | 602 | 0.67 |  |  | 0.01 | 0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `hierarchical_gp` | posteriordb | 933 | 3279 | 0.33 | 0.44 |  |  | 6.41 | 6.41 | 1e-9 |  |
| `hmm_drive_0` | posteriordb | 6 | 429 | 32.6 | 32.9 | 10,568 | 10,568 | 0.09 | 0.09 | 1e-9 |  |
| `hmm_drive_1` | posteriordb | 6 | 429 | 36.7 | 37.0 | 55,945 | 55,945 | 0.09 | 0.09 | 1e-9 |  |
| `hmm_example` | posteriordb | 4 | 111 | 10.4 | 11.1 | 423 | 423 | 0.11 | 0.11 | 1e-9 |  |
| `hmm_gaussian` | posteriordb | 14 | 9519 | 18.1 | 17.7 | 10,342 | 10,342 | 6,087 | 6,087 | 1e-9 |  |
| `iohmm_reg` | posteriordb | 29 | 18031 | 4.43 | 4.43 | 14,117 | 14,117 | 184 | 184 | 1e-9 |  |
| `irt_2pl` | posteriordb | 144 | 144 | 2.23 | 1.44 | 0.10 | 0.04 | 0.02 | 0.02 | 1e-9 |  |
| `kidscore_interaction` | posteriordb | 5 | 5 | 1.04 | 0.53 | 2.03 | 0.35 | 0.04 | 0.04 | 1e-9 |  |
| `kidscore_interaction_c` | posteriordb | 5 | 5 | 0.89 | 0.22 | 0.20 | 0.13 | 0.04 | 0.04 | 1e-9 |  |
| `kidscore_interaction_c2` | posteriordb | 5 | 5 | 0.37 | 0.32 | 0.10 | 0.08 | 0.04 | 0.04 | 1e-9 |  |
| `kidscore_interaction_z` | posteriordb | 5 | 5 | 0.38 | 0.31 | 0.07 | 0.07 | 0.04 | 0.04 | 1e-9 |  |
| `kidscore_mom_work` | posteriordb | 5 | 5 | 0.45 | 0.22 | 0.08 | 0.07 | 0.04 | 0.04 | 1e-9 |  |
| `kidscore_momhs` | posteriordb | 3 | 3 | 0.26 | 0.56 | 0.28 | 0.19 | 0.04 | 0.04 | 1e-9 |  |
| `kidscore_momhsiq` | posteriordb | 4 | 4 | 0.92 | 0.79 | 1.36 | 0.43 | 0.05 | 0.05 | 1e-9 |  |
| `kidscore_momiq` | posteriordb | 3 | 3 | 0.27 | 0.27 | 1.58 | 0.24 | 0.04 | 0.04 | 1e-9 |  |
| `kilpisjarvi` | posteriordb | 3 | 3 | 0.74 | 1.08 | 0.29 | 0.29 | 0.04 | 0.04 | 1e-9 |  |
| `kronecker_gp` | posteriordb | 438 | 0 | 5.35 | 6.68 |  |  |  |  | 1e-9 | known mismatch in grad[1], grad[2], which have their own relative limit |
| `ldaK2` | posteriordb | 7 | 12 | 105 | 0.68 | 113 | 3.08 | 0.37 | 0.37 | lp 10 from the true value, gradient 13 from the true value |  |
| `ldaK5` | posteriordb | 7714 | 7780 | 290 | 2.18 |  |  | 3.88 | 3.88 | lp 10 from the true value, gradient 10 from the true value |  |
| `log10earn_height` | posteriordb | 3 | 3 | 0.86 | 0.81 | 3.43 | 0.32 | 0.04 | 0.04 | gradient 10 from the true value |  |
| `logearn_height` | posteriordb | 3 | 3 | 1.31 | 0.80 | 3.70 | 0.43 | 0.04 | 0.04 | gradient 10 from the true value |  |
| `logearn_height_male` | posteriordb | 4 | 4 | 1.51 | 0.84 | 1.47 | 0.18 | 0.05 | 0.05 | 1e-9 |  |
| `logearn_interaction` | posteriordb | 5 | 5 | 2.88 | 1.12 | 2.89 | 0.47 | 0.04 | 0.04 | gradient 10 from the true value |  |
| `logearn_interaction_z` | posteriordb | 5 | 5 | 2.70 | 1.00 | 0.61 | 0.47 | 0.04 | 0.04 | 1e-9 |  |
| `logearn_logheight_male` | posteriordb | 4 | 4 | 2.09 | 0.84 | 1.09 | 0.63 | 0.05 | 0.05 | 1e-9 |  |
| `logistic_regression_rhs` | posteriordb | 3075 | 4719 | 3,219 | 3,102 |  |  | 147 | 147 | lp 10 from the true value |  |
| `logmesquite` | posteriordb | 8 | 8 | 1.12 | 0.79 | 0.22 | 0.19 | <0.01 | <0.01 | 1e-9 |  |
| `logmesquite_logva` | posteriordb | 5 | 5 | 0.50 | 0.66 | 0.20 | 0.16 | 0.04 | 0.04 | 1e-9 |  |
| `logmesquite_logvas` | posteriordb | 8 | 8 | 0.39 | 0.72 | 0.14 | 0.12 | <0.01 | <0.01 | 1e-9 |  |
| `logmesquite_logvash` | posteriordb | 7 | 7 | 0.35 | 1.02 | 0.14 | 0.12 | 0.02 | 0.02 | 1e-9 |  |
| `logmesquite_logvolume` | posteriordb | 3 | 3 | 0.93 | 0.97 | 0.37 | 0.39 | 0.04 | 0.04 | 1e-9 |  |
| `losscurve_sislob` | posteriordb | 15 | 384 | 0.86 | 0.42 | 0.10 | 0.08 | 0.38 | 0.38 | 1e-9 |  |
| `lotka_volterra` | posteriordb | 8 | 90 |  |  |  |  |  |  | 1e-9 |  |
| `low_dim_gauss_mix` | posteriordb | 5 | 5 | 6.35 | 0.08 | 1.80 | 0.68 | 0.19 | 0.18 | lp 10 from the true value, gradient 10 from the true value |  |
| `low_dim_gauss_mix_collapse` | posteriordb | 5 | 5 | 7.00 | 0.33 | 1.52 | 0.60 | 0.12 | 0.11 | 1e-9 |  |
| `lsat_model` | posteriordb | 1006 | 1012 | 55.7 | 0.58 |  |  | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `M0_model` | posteriordb | 2 | 4 | 49.0 | 0.29 | 73.2 | 3.78 | 0.69 | 0.69 | lp 10 from the true value, gradient 10 from the true value |  |
| `Mb_model` | posteriordb | 3 | 1596 | 27.8 | 0.47 | 21.0 | 6.74 | 0.21 | 0.21 | lp 10 from the true value, gradient 22 from the true value |  |
| `mesquite` | posteriordb | 8 | 8 | 0.91 | 0.58 | 0.12 | 0.12 | <0.01 | <0.01 | 1e-9 |  |
| `Mh_model` | posteriordb | 388 | 1159 | 24.2 | 2.43 |  |  | 2.6e13 | 2.6e13 | lp 10 from the true value, gradient 10 from the true value |  |
| `Mt_model` | posteriordb | 4 | 7 | 15.7 | 0.99 | 11.9 | 0.54 | 0.53 | 0.39 | lp 10 from the true value, gradient 10 from the true value |  |
| `Mtbh_model` | posteriordb | 154 | 1912 | 21.3 | 0.10 | 0.08 | 0.05 | 1.1e303 | 1.1e303 | lp 10 from the true value |  |
| `Mth_model` | posteriordb | 394 | 5044 | 19.1 | 0.56 |  |  | 4.0e302 | 4.0e302 | lp 10 from the true value, gradient 10 from the true value |  |
| `multi_occupancy` | posteriordb | 106 | 312 | 14.2 | 2.44 | 0.02 | 0.01 | 0.07 | 0.03 | lp 10 from the true value, outputs 10 from the true value |  |
| `nes` | posteriordb | 10 | 10 | 2.64 | 0.97 | 1.51 | 0.21 | <0.01 | <0.01 | 1e-9 |  |
| `nes_logit_model` | posteriordb | 2 | 2 | 17.8 | 17.8 | 4.04 | 4.04 | <0.01 | <0.01 | 1e-9 |  |
| `nn_rbm1bJ10` | posteriordb | 7951 | 7951 | 21.1 | 16.1 |  |  | <0.01 | <0.01 | lp 10 from the true value |  |
| `nn_rbm1bJ100` | posteriordb | 79411 | 79411 |  |  |  |  |  |  | lp 10 from the true value |  |
| `normal_mixture` | posteriordb | 3 | 3 | 4.11 | 0.26 | 7.44 | 6.98 | 0.11 | 0.11 | 1e-9 |  |
| `normal_mixture_k` | posteriordb | 14 | 15 | 7.20 | 6.53 | 14.9 | 15.3 | 0.21 | 0.21 | gradient 15 from the true value |  |
| `one_comp_mm_elim_abs` | posteriordb | 4 | 44 |  |  |  |  |  |  | 1e-9 |  |
| `pilots` | posteriordb | 18 | 58 | 0.69 | 0.64 | 0.05 | 0.06 | 0.05 | 0.05 | 1e-9 |  |
| `prophet` | posteriordb | 62 | 62 | 0.78 | 0.53 | 0.41 | 0.37 | <0.01 | <0.01 | 1e-9 |  |
| `radon_county` | posteriordb | 389 | 389 | 0.38 | 0.42 |  |  | <0.01 | <0.01 | 1e-9 |  |
| `radon_county_intercept` | posteriordb | 388 | 388 | 53.8 | 0.29 |  |  | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `radon_hierarchical_intercept_centered` | posteriordb | 391 | 391 | 31.7 | 0.48 |  |  | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `radon_hierarchical_intercept_noncentered` | posteriordb | 391 | 777 | 52.6 | 0.40 |  |  | 7.3e12 | 7.3e12 | lp 10 from the true value, gradient 10 from the true value |  |
| `radon_partially_pooled_centered` | posteriordb | 389 | 389 | 55.8 | 0.43 |  |  | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `radon_partially_pooled_noncentered` | posteriordb | 389 | 775 | 43.3 | 0.75 |  |  | 0.11 | 0.11 | lp 10 from the true value, gradient 10 from the true value |  |
| `radon_pooled` | posteriordb | 3 | 3 | 136 | 0.26 | 54.3 | 5.75 | 0.04 | 0.04 | lp 10 from the true value, gradient 29 from the true value |  |
| `radon_variable_intercept_centered` | posteriordb | 390 | 390 | 73.1 | 0.86 |  |  | <0.01 | <0.01 | lp 10 from the true value, gradient 11 from the true value |  |
| `radon_variable_intercept_noncentered` | posteriordb | 390 | 776 | 79.2 | 0.65 |  |  | 0.14 | 0.14 | lp 10 from the true value, gradient 10 from the true value |  |
| `radon_variable_intercept_slope_centered` | posteriordb | 777 | 777 | 55.9 | 0.54 |  |  | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `radon_variable_intercept_slope_noncentered` | posteriordb | 777 | 1549 | 63.3 | 0.30 |  |  | 4.4e303 | 4.4e303 | lp 10 from the true value, gradient 12 from the true value |  |
| `radon_variable_slope_centered` | posteriordb | 390 | 390 | 78.7 | 0.60 |  |  | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `radon_variable_slope_noncentered` | posteriordb | 390 | 776 | 80.7 | 0.38 |  |  | 0.14 | 0.14 | lp 10 from the true value, gradient 10 from the true value |  |
| `Rate_1_model` | posteriordb | 1 | 1 | 0.53 | 0.53 | 24.2 | 24.2 | 0.33 | 0.33 | 1e-9 |  |
| `Rate_2_model` | posteriordb | 2 | 3 | 0.23 | 0.23 | 0.47 | 0.47 | 10.5 | 10.5 | 1e-9 |  |
| `Rate_3_model` | posteriordb | 1 | 1 | 0.57 | 0.57 | 1.87 | 1.87 | 0.33 | 0.33 | 1e-9 |  |
| `Rate_4_model` | posteriordb | 2 | 4 | 0.62 | 0.95 | 0.31 | 0.31 | 0.27 | 0.27 | 1e-9 |  |
| `Rate_5_model` | posteriordb | 1 | 3 | 0.64 | 0.64 | 22.5 | 22.5 | 0.33 | 0.33 | 1e-9 |  |
| `rats_model` | posteriordb | 65 | 66 | 0.75 | 0.25 | 0.01 | <0.01 | 0.01 | 0.01 | 1e-9 |  |
| `seeds_centered_model` | posteriordb | 26 | 47 | 0.54 | 0.46 | 0.23 | 0.22 | 2.3e13 | 2.3e13 | 1e-9 |  |
| `seeds_model` | posteriordb | 26 | 27 | 0.22 | 0.56 | 0.20 | 0.20 | 0.01 | 0.01 | 1e-9 |  |
| `seeds_stanified_model` | posteriordb | 26 | 26 | 0.38 | 0.66 | 0.21 | 0.20 | 0.01 | 0.01 | 1e-9 |  |
| `sesame_one_pred_a` | posteriordb | 3 | 3 | 6.58 | 0.58 | 7.17 | 0.64 | 0.04 | 0.04 | lp 10 from the true value, gradient 10 from the true value |  |
| `sir` | posteriordb |  |  |  |  |  |  |  |  |  | CmdStan rejects every point, and stanli must too |
| `soil_incubation` | posteriordb | 6 | 31 |  |  |  |  |  |  | lp 10 from the true value, gradient 10 from the true value |  |
| `state_space_stochastic_level_stochastic_seasonal` | posteriordb | 389 | 581 | 6.01 | 1.01 |  |  | 0.16 | 0.16 | 1e-9 |  |
| `surgical_model` | posteriordb | 14 | 28 | 0.37 | 0.32 | 0.09 | 0.09 | 0.12 | 0.12 | 1e-9 |  |
| `Survey_model` | posteriordb | 1 | 1002 | 2.58 | 2.58 | 57.9 | 72.2 | 85.1 | 85.1 | 1e-9 |  |
| `wells_daae_c_model` | posteriordb | 6 | 6 | 1.82 | 1.49 | 1.40 | 0.97 | <0.01 | <0.01 | 1e-9 |  |
| `wells_dae_c_model` | posteriordb | 5 | 5 | 1.37 | 1.71 | 1.56 | 1.46 | <0.01 | <0.01 | 1e-9 |  |
| `wells_dae_inter_model` | posteriordb | 7 | 7 | 1.48 | 1.48 | 1.27 | 1.20 | <0.01 | <0.01 | 1e-9 |  |
| `wells_dae_model` | posteriordb | 4 | 4 | 3.49 | 3.49 | 1.73 | 1.73 | <0.01 | <0.01 | 1e-9 |  |
| `wells_dist` | posteriordb | 2 | 2 | 117 | 0.59 | 33.4 | 1.64 | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `wells_dist100_model` | posteriordb | 2 | 2 | 9.38 | 9.38 | 15.0 | 15.0 | <0.01 | <0.01 | 1e-9 |  |
| `wells_dist100ars_model` | posteriordb | 3 | 3 | 3.25 | 3.25 | 2.16 | 2.16 | <0.01 | <0.01 | 1e-9 |  |
| `wells_interaction_c_model` | posteriordb | 4 | 4 | 2.09 | 2.09 | 1.75 | 1.35 | <0.01 | <0.01 | 1e-9 |  |
| `wells_interaction_model` | posteriordb | 4 | 4 | 1.60 | 1.60 | 1.17 | 1.17 | <0.01 | <0.01 | 1e-9 |  |
| `aalto_bern` | educational | 1 | 12 | 0.33 | 0.33 | 0.84 | 0.84 | 0.40 | 0.40 | 1e-9 |  |
| `aalto_binom` | educational | 1 | 1 | 0.33 | 0.33 | 1.17 | 1.17 | 0.33 | 0.33 | 1e-9 |  |
| `aalto_binom2` | educational | 2 | 3 | 0.35 | 0.68 | 0.27 | 0.27 | 0.49 | 0.49 | 1e-9 |  |
| `aalto_binomb` | educational | 1 | 2 | 0.52 | 0.52 | 0.91 | 0.91 | 0.17 | 0.17 | 1e-9 |  |
| `aalto_gpareto` | educational | 2 | 30 | 0.57 | 0.57 | 2.66 | 1.51 | 0.68 | 0.68 | 1e-9 |  |
| `aalto_grp_aov` | educational | 4 | 4 | 0.70 | 0.70 | 0.08 | 0.08 | 0.05 | 0.05 | 1e-9 |  |
| `aalto_grp_prior_mean` | educational | 6 | 6 | 0.52 | 0.68 | 0.12 | 0.12 | 0.07 | 0.07 | 1e-9 |  |
| `aalto_grp_prior_mean_var` | educational | 10 | 10 | 0.59 | 0.59 | 0.19 | 0.19 | 0.05 | 0.05 | 1e-9 |  |
| `aalto_lin` | educational | 3 | 20 | 0.22 | 0.42 | 0.31 | 0.28 | 0.27 | 0.27 | 1e-9 |  |
| `aalto_lin_std` | educational | 3 | 29 | 0.25 | 0.92 | 4.72 | 4.74 | 3.69 | 3.69 | 1e-9 |  |
| `aalto_lin_std_t` | educational | 4 | 30 | 1.20 | 1.07 | 2.56 | 2.52 | 2.91 | 2.91 | 1e-9 |  |
| `aalto_poisson_hurdle` | educational | 2 | 1002 | 13.8 | 0.64 | 13.2 | 0.39 | 0.26 | 0.26 | lp 10 from the true value, gradient 10 from the true value |  |
| `aalto_poisson_simple` | educational | 1 | 1001 | 1.08 | 1.08 | 1.63 | 1.63 | 0.59 | 0.59 | 1e-9 |  |
| `brms_acat` | brms | 4 | 9 | 15.2 | 15.2 | 9.35 | 9.35 | 0.03 | 0.01 | 1e-9 |  |
| `brms_acat_cs` | brms | 7 | 12 | 21.9 | 21.9 | 6.54 | 6.54 | 0.03 | 0.01 | 1e-9 |  |
| `brms_ar` | brms | 4 | 6 | 0.93 | 0.87 | 0.68 | 0.74 | 0.27 | 0.14 | 1e-9 |  |
| `brms_ar_cov` | brms | 4 | 70 | 0.61 | 0.61 | 0.76 | 0.57 | 3.06 | 0.10 | outputs 10 from the true value |  |
| `brms_arma` | brms | 5 | 7 | 0.48 | 0.48 | 0.64 | 0.59 | 0.21 | 0.10 | 1e-9 |  |
| `brms_asymlaplace` | brms | 4 | 6 | 0.37 | 0.71 | 0.96 | 0.91 | 0.27 | 0.16 | 1e-9 |  |
| `brms_bernoulli` | brms | 3 | 5 | 0.59 | 0.59 | 1.74 | 1.12 | 0.18 | 0.10 | 1e-9 |  |
| `brms_beta` | brms | 3 | 5 | 2.20 | 0.95 | 1.27 | 0.39 | 0.43 | 0.27 | 1e-9 |  |
| `brms_beta_binomial` | brms | 3 | 5 | 4.19 | 4.19 | 1.19 | 0.83 | 0.31 | 0.24 | 1e-9 |  |
| `brms_binomial` | brms | 2 | 4 | 4.55 | 4.89 | 0.60 | 0.48 | 0.37 | 0.18 | 1e-9 |  |
| `brms_car` | brms | 10 | 12 | 0.66 | 0.52 | 0.35 | 0.29 | 0.07 | 0.05 | 1e-9 |  |
| `brms_car_esicar` | brms | 8 | 15 | 0.71 | 0.05 | 0.31 | 0.33 | 0.05 | 0.03 | 1e-9 |  |
| `brms_car_icar` | brms | 9 | 16 | 1.15 | 0.90 | 14.8 | 14.8 | 0.11 | 0.09 | 1e-9 |  |
| `brms_categorical` | brms | 4 | 7 | 3.64 | 0.97 | 1.55 | 1.08 | 0.24 | 0.13 | 1e-9 |  |
| `brms_categorical_re` | brms | 16 | 29 | 1.29 | 1.63 | 0.61 | 0.64 | 0.17 | 0.15 | 1e-9 |  |
| `brms_cens` | brms | 3 | 5 | 0.57 | 0.57 | 1.8e9 | 1.8e9 | 0.28 | 0.13 | 1e-9 |  |
| `brms_cens_interval` | brms | 3 | 5 | 2.04 | 1.04 | 5.0e10 | 5.0e10 | 0.16 | 0.10 | 1e-9 |  |
| `brms_com_poisson` | brms | 3 | 5 | 1.38 | 1.38 | 1.4e15 | 1.4e15 | 0.31 | 0.31 | 1e-9 |  |
| `brms_cosy` | brms | 4 | 70 | 0.87 | 0.60 | 0.79 | 0.77 | 0.33 | 0.32 | 1e-9 |  |
| `brms_cox` | brms | 6 | 9 | 0.94 | 0.26 | 0.50 | 0.17 | 0.51 | 0.47 | 1e-9 |  |
| `brms_cox_cens` | brms | 6 | 9 | 0.35 | 0.35 | 0.86 | 0.63 | 0.51 | 0.47 | 1e-9 |  |
| `brms_cratio` | brms | 4 | 9 | 16.7 | 16.7 | 8.09 | 8.09 | 0.03 | 0.01 | 1e-9 |  |
| `brms_cratio_cs` | brms | 7 | 12 | 3.18 | 3.18 | 4.86 | 4.86 | 0.03 | 0.01 | 1e-9 |  |
| `brms_cumulative` | brms | 5 | 10 | 21.3 | 21.3 | 7.79 | 7.79 | 0.15 | 0.15 | 1e-9 |  |
| `brms_cumulative_cauchit` | brms | 4 | 9 | 1.42 | 1.06 | 0.71 | 0.44 | 0.15 | 0.15 | 1e-9 |  |
| `brms_cumulative_cloglog` | brms | 4 | 9 | 11.8 | 11.8 | 173 | 173 | 0.15 | 0.15 | 1e-9 |  |
| `brms_cumulative_cs` | brms | 7 | 12 | 19.2 | 19.2 | 7.95 | 7.95 | 0.06 | 0.08 | 1e-9 |  |
| `brms_cumulative_probit` | brms | 4 | 9 | 0.83 | 0.83 | 5.3e9 | 5.3e9 | 0.15 | 0.15 | 1e-9 |  |
| `brms_custom_vint` | brms | 3 | 5 | 3.52 | 3.52 | 1.08 | 1.05 | 0.31 | 0.24 | 1e-9 |  |
| `brms_custom_vreal` | brms | 3 | 5 | 1.18 | 0.15 | 0.55 | 0.39 | 0.17 | 0.10 | 1e-9 |  |
| `brms_dirichlet` | brms | 5 | 8 | 0.13 | 0.65 | 0.31 | 0.29 | 0.18 | 0.14 | 1e-9 |  |
| `brms_discrete_weibull` | brms | 3 | 5 | 0.70 | 0.70 | 0.80 | 0.68 | 0.31 | 0.24 | 1e-9 |  |
| `brms_dist_sigma` | brms | 4 | 7 | 0.65 | 0.84 | 0.78 | 0.64 | 0.17 | 0.06 | 1e-9 |  |
| `brms_dist_sigma_re` | brms | 9 | 17 | 0.33 | 0.33 | 0.47 | 0.36 | 0.12 | 0.10 | 1e-9 |  |
| `brms_exgaussian` | brms | 4 | 6 | 0.57 | 0.57 | 0.48 | 0.65 | 0.25 | 0.12 | 1e-9 |  |
| `brms_fcor` | brms | 3 | 5 | 0.78 | 0.78 | 0.61 | 1.57 | 0.17 | 0.10 | 1e-9 |  |
| `brms_frechet` | brms | 3 | 5 | 0.92 | 0.92 | 2.00 | 1.91 | 0.16 | 0.10 | 1e-9 |  |
| `brms_gamma` | brms | 3 | 5 | 0.83 | 0.83 | 0.89 | 0.81 | 0.40 | 0.25 | 1e-9 |  |
| `brms_gauss_re` | brms | 66 | 127 | 0.79 | 0.79 | 0.02 | 0.02 | 0.03 | 0.03 | 1e-9 |  |
| `brms_gaussian` | brms | 4 | 6 | 0.71 | 0.71 | 0.63 | 0.59 | 0.14 | 0.07 | 1e-9 |  |
| `brms_gev` | brms | 4 | 6 | 0.29 | 0.29 | 1.32 | 1.43 | 0.14 | 0.09 | 1e-9 |  |
| `brms_gp` | brms | 44 | 46 | 2.0e5 | 2.0e5 | 1.6e6 | 1.6e6 | 0.02 | 0.02 | 1e-9 | ill-conditioned, so the 1e-9 limit is 1.5e-6 for the gradient |
| `brms_gp_approx` | brms | 9 | 11 | 0.30 | 0.42 | 0.33 | 0.29 | 0.07 | 0.07 | 1e-9 |  |
| `brms_gp_by_approx` | brms | 16 | 18 | 0.43 | 0.76 | 0.15 | 0.14 | 0.09 | 0.09 | 1e-9 |  |
| `brms_gp_by_gr` | brms | 52 | 54 | 1.7e6 | 1.7e6 | 1.9e7 | 1.9e7 | 0.04 | 0.04 | 1e-9 | ill-conditioned, so the 1e-9 limit is 1.5e-6 for the gradient |
| `brms_gp_expquad` | brms | 34 | 36 | 36,641 | 36,642 | 34,870 | 34,870 | 0.04 | 0.04 | 1e-9 | ill-conditioned, so the 1e-9 limit is 1.5e-6 for the gradient |
| `brms_gp_matern32` | brms | 34 | 36 | 1.53 | 1.04 | 0.66 | 0.66 | 0.04 | 0.04 | 1e-9 |  |
| `brms_gr_by` | brms | 10 | 17 | 0.39 | 0.37 | 0.28 | 0.25 | 0.14 | 0.12 | 1e-9 |  |
| `brms_gr_student` | brms | 15 | 27 | 0.83 | 1.17 | 0.31 | 0.36 | 0.20 | 0.19 | 1e-9 |  |
| `brms_hurdle_cumulative` | brms | 4 | 8 | 1.44 | 1.60 | 0.96 | 0.76 | 0.11 | 0.20 | 1e-9 |  |
| `brms_hurdle_gamma` | brms | 4 | 6 | 0.91 | 1.25 | 0.96 | 0.47 | 0.37 | 0.26 | 1e-9 |  |
| `brms_hurdle_lognormal` | brms | 4 | 6 | 0.80 | 0.13 | 1.02 | 0.48 | 0.27 | 0.16 | 1e-9 |  |
| `brms_hurdle_negbin` | brms | 4 | 6 | 1.10 | 1.10 | 1.70 | 1.58 | 0.21 | 0.17 | 1e-9 |  |
| `brms_hurdle_pois` | brms | 3 | 5 | 1.95 | 0.16 | 0.35 | 0.17 | 0.31 | 0.16 | 1e-9 |  |
| `brms_index_mi` | brms | 9 | 12 | 0.30 | 0.35 | 0.36 | 0.37 | 0.06 | 0.06 | 1e-9 |  |
| `brms_invgaussian` | brms |  |  |  |  |  |  |  |  |  | CmdStan rejects every point, and stanli must too |
| `brms_logistic_normal` | brms | 7 | 18 | 1.57 | 1.90 | 0.65 | 0.69 | 0.11 | 0.09 | 1e-9 |  |
| `brms_lognormal` | brms | 3 | 5 | 0.51 | 0.37 | 0.79 | 0.85 | 0.28 | 0.13 | 1e-9 |  |
| `brms_ma` | brms | 4 | 6 | 1.08 | 1.02 | 0.73 | 0.78 | 0.27 | 0.14 | 1e-9 |  |
| `brms_me` | brms | 45 | 87 | 0.67 | 0.36 | 0.08 | 0.08 | 0.78 | 0.78 | 1e-9 |  |
| `brms_me2` | brms | 89 | 259 | 0.45 | 0.88 | 0.05 | 0.06 | 1.72 | 1.72 | 1e-9 |  |
| `brms_me2_nomecor` | brms | 88 | 170 | 0.61 | 0.28 | 0.06 | 0.05 | 0.32 | 0.32 | 1e-9 |  |
| `brms_mi` | brms | 9 | 12 | 0.68 | 0.39 | 0.72 | 0.72 | 0.15 | 0.12 | 1e-9 |  |
| `brms_mi_lognormal` | brms | 9 | 12 | 0.36 | 0.39 | 0.59 | 0.58 | 2.06 | 0.25 | outputs 10 from the true value |  |
| `brms_mi_nhanes` | brms | 27 | 30 | 0.68 | 1.07 | 0.06 | 0.06 | 0.04 | 0.04 | 1e-9 |  |
| `brms_mi_trunc_lb` | brms | 9 | 12 | 0.75 | 0.75 | 1.2e8 | 1.2e8 | 2.06 | 0.25 | outputs 10 from the true value |  |
| `brms_mixture` | brms | 7 | 15 | 0.93 | 1.42 | 0.95 | 0.70 | 0.22 | 0.18 | 1e-9 |  |
| `brms_mixture_theta` | brms | 8 | 14 | 0.54 | 0.63 | 0.39 | 0.32 | 0.11 | 0.11 | 1e-9 |  |
| `brms_mm` | brms | 9 | 16 | 0.51 | 0.51 | 0.50 | 0.48 | 0.11 | 0.09 | 1e-9 |  |
| `brms_mm_weights` | brms | 9 | 16 | 0.53 | 0.53 | 0.36 | 0.32 | 0.11 | 0.09 | 1e-9 |  |
| `brms_mmc` | brms | 16 | 46 | 0.22 | 0.89 | 0.23 | 0.27 | 0.15 | 0.14 | 1e-9 |  |
| `brms_mo_simo_prior` | brms | 5 | 8 | 0.59 | 0.77 | 1.00 | 0.88 | 0.23 | 0.23 | 1e-9 |  |
| `brms_mono` | brms | 5 | 8 | 0.51 | 0.35 | 0.63 | 0.70 | 0.19 | 0.19 | 1e-9 |  |
| `brms_multinomial` | brms | 4 | 7 | 1.03 | 1.03 | 0.92 | 0.46 | 0.15 | 0.11 | 1e-9 |  |
| `brms_mv_norescor` | brms | 6 | 9 | 0.43 | 0.72 | 0.64 | 0.48 | 0.23 | 0.11 | 1e-9 |  |
| `brms_mv_rescor` | brms | 7 | 18 | 0.57 | 0.44 | 0.57 | 0.44 | 0.16 | 0.10 | 1e-9 |  |
| `brms_mv_shared_re` | brms | 19 | 50 | 0.51 | 1.42 | 0.40 | 0.38 | 0.11 | 0.11 | 1e-9 |  |
| `brms_mv_subset` | brms | 6 | 9 | 0.37 | 0.49 | 0.74 | 0.74 | 0.32 | 0.32 | 1e-9 |  |
| `brms_negbin_fixed` | brms | 6 | 8 | 9.87 | 9.87 | 0.49 | 0.49 | 0.16 | 0.16 | 1e-9 |  |
| `brms_negbin_re` | brms | 66 | 127 | 9.29 | 9.29 | 0.08 | 0.07 | 0.03 | 0.03 | 1e-9 |  |
| `brms_negbinomial` | brms | 4 | 6 | 2.61 | 2.61 | 0.48 | 0.57 | 0.16 | 0.10 | 1e-9 |  |
| `brms_nl_noloop` | brms | 5 | 6 | 0.81 | 0.53 | 1.07 | 1.07 | 0.13 | 0.12 | 1e-9 |  |
| `brms_nlf` | brms | 3 | 4 | 1.84 | 2.84 | 0.62 | 0.62 | 0.20 | 0.20 | 1e-9 | CmdStan rejects point 1 and 2, and stanli must too |
| `brms_nonlinear` | brms | 3 | 4 | 0.59 | 0.59 | 0.76 | 0.76 | 0.10 | 0.10 | 1e-9 |  |
| `brms_pois_fixed` | brms | 5 | 7 | 3.04 | 3.04 | 0.37 | 0.37 | 0.07 | 0.07 | 1e-9 |  |
| `brms_pois_re` | brms | 65 | 126 | 2.10 | 2.10 | 0.06 | 0.04 | 0.11 | 0.11 | 1e-9 |  |
| `brms_pois_re2` | brms | 302 | 599 | 1.21 | 1.54 |  |  | 0.10 | 0.10 | 1e-9 |  |
| `brms_pois_trunc_both` | brms | 4 | 6 | 4.94 | 4.94 | 2.61 | 0.63 | 0.09 | 0.09 | gradient 10 from the true value |  |
| `brms_pois_trunc_ub` | brms | 4 | 6 | 4.94 | 4.94 | 2.61 | 0.63 | 0.09 | 0.09 | gradient 10 from the true value |  |
| `brms_poisson` | brms | 3 | 5 | 0.21 | 0.21 | 0.21 | 0.23 | 0.20 | 0.12 | 1e-9 |  |
| `brms_rate` | brms | 2 | 4 | 1.75 | 0.62 | 2.71 | 2.22 | 0.20 | 0.12 | 1e-9 |  |
| `brms_re_bern` | brms | 8 | 15 | 0.20 | 0.20 | 0.45 | 0.30 | 0.17 | 0.12 | 1e-9 |  |
| `brms_re_gauss` | brms | 9 | 16 | 0.49 | 0.49 | 0.64 | 0.66 | 0.16 | 0.12 | 1e-9 |  |
| `brms_re_negbin` | brms | 9 | 16 | 1.70 | 1.70 | 0.27 | 0.26 | 0.15 | 0.11 | 1e-9 |  |
| `brms_re_pois` | brms | 8 | 15 | 0.42 | 0.42 | 0.13 | 0.10 | 0.15 | 0.10 | 1e-9 |  |
| `brms_re_slope` | brms | 16 | 46 | 0.52 | 0.85 | 0.49 | 0.46 | 0.17 | 0.16 | 1e-9 |  |
| `brms_s_by` | brms | 52 | 94 | 1.73 | 1.73 | 0.10 | 0.09 | 0.08 | 0.08 | 1e-9 |  |
| `brms_s_cc` | brms | 11 | 21 | 0.30 | 0.30 | 0.21 | 0.21 | 0.11 | 0.11 | 1e-9 |  |
| `brms_sar` | brms | 4 | 6 | 1.45 | 1.45 | 2.90 | 2.80 | 6.3e13 | 6.3e13 | 1e-9 |  |
| `brms_sar_error` | brms | 4 | 6 | 1.81 | 1.81 | 2.22 | 2.64 | 6.3e13 | 6.3e13 | 1e-9 |  |
| `brms_se` | brms | 2 | 5 | 0.43 | 1.03 | 1.22 | 1.10 | 0.25 | 0.09 | 1e-9 |  |
| `brms_shifted_lognormal` | brms | 4 | 6 | 0.86 | 0.23 | 0.82 | 0.49 | 0.23 | 0.18 | 1e-9 |  |
| `brms_skewnormal` | brms | 4 | 6 | 1.29 | 1.29 | 1.91 | 1.53 | 0.23 | 0.10 | 1e-9 |  |
| `brms_spline_s` | brms | 12 | 22 | 0.92 | 0.94 | 0.11 | 0.13 | 0.13 | 0.13 | 1e-9 |  |
| `brms_spline_t2` | brms | 29 | 52 | 0.61 | 0.61 | 0.13 | 0.14 | 0.10 | 0.10 | 1e-9 |  |
| `brms_sratio` | brms | 4 | 9 | 16.7 | 16.7 | 8.09 | 8.09 | 0.03 | 0.01 | 1e-9 |  |
| `brms_sratio_cs` | brms | 8 | 13 | 8.10 | 8.10 | 3.32 | 3.32 | 0.07 | 0.06 | 1e-9 |  |
| `brms_sratio_plain` | brms | 6 | 11 | 4.73 | 4.73 | 2.43 | 2.43 | 0.06 | 0.08 | 1e-9 |  |
| `brms_student` | brms | 5 | 7 | 0.33 | 0.28 | 0.31 | 0.44 | 0.25 | 0.20 | 1e-9 |  |
| `brms_t2_by` | brms | 56 | 100 | 0.51 | 0.51 | 0.09 | 0.09 | 0.09 | 0.09 | 1e-9 |  |
| `brms_threading` | brms | 4 | 6 | 0.41 | 0.41 | 1.84 | 1.95 | 0.23 | 0.17 | 1e-9 |  |
| `brms_trunc` | brms | 3 | 5 | 0.31 | 0.31 | 1.1e9 | 1.1e9 | 0.28 | 0.13 | 1e-9 |  |
| `brms_unstr` | brms | 31 | 161 | 0.99 | 0.99 | 0.27 | 0.25 | 0.50 | 0.37 | 1e-9 |  |
| `brms_vonmises` | brms | 3 | 5 | 0.91 | 0.91 | 0.54 | 0.44 | 0.31 | 0.15 | 1e-9 |  |
| `brms_weibull` | brms | 3 | 5 | 1.11 | 1.11 | 0.38 | 0.40 | 0.40 | 0.25 | 1e-9 |  |
| `brms_weights` | brms | 3 | 5 | 1.62 | 0.50 | 2.17 | 1.38 | 0.28 | 0.13 | 1e-9 |  |
| `brms_weights_trunc` | brms | 3 | 5 | 1.14 | 1.48 | 5.0e8 | 5.0e8 | 0.16 | 0.10 | 1e-9 |  |
| `brms_wiener` | brms | 5 | 7 |  |  |  |  |  |  | 1e-9 |  |
| `brms_zi_asymlaplace` | brms | 5 | 7 | 1.62 | 1.26 | 1.02 | 1.19 | 0.20 | 0.15 | 1e-9 |  |
| `brms_zi_beta` | brms | 4 | 6 | 0.94 | 1.32 | 0.78 | 0.50 | 0.29 | 0.26 | 1e-9 |  |
| `brms_zi_binomial` | brms | 3 | 5 | 4.43 | 5.10 | 0.56 | 0.37 | 0.33 | 0.18 | 1e-9 |  |
| `brms_zi_negbin` | brms | 4 | 6 | 0.83 | 0.50 | 0.92 | 0.68 | 0.30 | 0.20 | 1e-9 |  |
| `brms_zi_poisson` | brms | 3 | 5 | 1.00 | 0.52 | 0.32 | 0.34 | 0.31 | 0.16 | 1e-9 |  |
| `brms_zoi_beta` | brms | 5 | 7 | 1.01 | 1.01 | 0.60 | 0.22 | 0.29 | 0.25 | 1e-9 |  |
| `ch09_m5_8s` | rethinking | 4 | 4 | 0.57 | 0.43 | 0.52 | 0.34 | 0.05 | 0.05 | 1e-9 |  |
| `ch09_m5_8s2` | rethinking | 4 | 4 | 0.70 | 0.68 | 1.02 | 0.66 | 0.07 | 0.07 | 1e-9 |  |
| `ch09_m9_1` | rethinking | 5 | 5 | 0.22 | 0.22 | 0.43 | 0.19 | 0.04 | 0.04 | 1e-9 |  |
| `ch09_m9_1_chains4` | rethinking | 5 | 5 | 0.22 | 0.22 | 0.43 | 0.19 | 0.04 | 0.04 | 1e-9 |  |
| `ch09_m9_2` | rethinking | 2 | 2 | 0.63 | 0.63 | 0.71 | 0.71 | 0.09 | 0.09 | 1e-9 |  |
| `ch09_m9_3` | rethinking | 2 | 2 | 0.53 | 0.53 | 6.29 | 6.29 | 0.09 | 0.09 | 1e-9 |  |
| `ch09_m9_4` | rethinking | 3 | 3 | 0.90 | 1.15 | 1.62 | 1.62 | 0.04 | 0.04 | 1e-9 |  |
| `ch09_m9_5` | rethinking | 3 | 3 | 0.66 | 0.94 | 1.67 | 1.67 | 0.04 | 0.04 | 1e-9 |  |
| `ch09_mp` | rethinking | 2 | 2 | 0.36 | 0.36 | 0.09 | 0.09 | <0.01 | <0.01 | 1e-9 |  |
| `ch11_m11_10` | rethinking | 4 | 24 | 0.94 | 0.61 | 0.33 | 0.25 | 0.34 | 0.34 | 1e-9 |  |
| `ch11_m11_11` | rethinking | 5 | 25 | 1.86 | 1.69 | 0.79 | 0.60 | 1.48 | 1.48 | 1e-9 |  |
| `ch11_m11_4` | rethinking | 11 | 1019 | 12.9 | 0.54 | 0.77 | 0.20 | 0.34 | 0.31 | lp 10 from the true value |  |
| `ch11_m11_5` | rethinking | 11 | 1019 | 15.1 | 0.31 | 1.73 | 0.23 | 0.34 | 0.32 | lp 10 from the true value, gradient 10 from the true value |  |
| `ch11_m11_6` | rethinking | 11 | 67 | 0.91 | 0.26 | 0.21 | 0.25 | 2.18 | 2.14 | 1e-9 |  |
| `ch11_m11_7` | rethinking | 2 | 2 | 0.70 | 0.26 | 0.35 | 0.41 | <0.01 | <0.01 | 1e-9 |  |
| `ch11_m11_8` | rethinking | 8 | 8 | 0.68 | 0.32 | 0.21 | 0.33 | <0.01 | <0.01 | 1e-9 |  |
| `ch11_m11_9` | rethinking | 1 | 12 | 9.65 | 9.65 | 0.62 | 0.62 | 0.60 | 0.60 | 1e-9 |  |
| `ch11_m_pois` | rethinking | 2 | 2 | 4.30 | 4.30 | 0.31 | 0.31 | <0.01 | <0.01 | 1e-9 |  |
| `ch12_m12_1` | rethinking | 3 | 4 | 1.30 | 1.30 | 4.20 | 3.93 | 0.05 | 0.05 | 1e-9 |  |
| `ch12_m12_2` | rethinking | 6 | 26 | 4.31 | 0.48 | 4.01 | 0.29 | 6.53 | 0.88 | gradient 10 from the true value, outputs 10 from the true value |  |
| `ch12_m12_3` | rethinking | 2 | 2 | 24.9 | 0.50 | 24.4 | 0.82 | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `ch12_m12_3_alt` | rethinking | 2 | 2 | 14.0 | 0.50 | 81.9 | 0.82 | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `ch12_m12_4` | rethinking | 6 | 6 | 296 | 0.38 | 71.0 | 0.65 | 0.14 | 0.14 | lp 10 from the true value, gradient 10 from the true value |  |
| `ch12_m12_5` | rethinking | 11 | 11 | 144 | 0.44 | 33.1 | 0.24 | 0.06 | 0.06 | lp 10 from the true value, gradient 10 from the true value |  |
| `ch12_m12_6` | rethinking | 16 | 17 | 148 | 0.86 | 24.5 | 7.71 | 0.19 | 0.19 | lp 10 from the true value, gradient 10 from the true value |  |
| `ch12_m12_7` | rethinking | 10 | 10 | 169 | 0.75 | 33.9 | 0.35 | 0.13 | 0.13 | lp 10 from the true value, gradient 10 from the true value |  |
| `ch13_m13_1` | rethinking | 48 | 144 | 1.43 | 0.68 | 0.15 | 0.15 | 1.14 | 1.14 | 1e-9 |  |
| `ch13_m13_2` | rethinking | 50 | 146 | 1.20 | 0.45 | 0.09 | 0.09 | 1.13 | 1.13 | 1e-9 |  |
| `ch13_m13_3` | rethinking | 62 | 62 | 0.71 | 1.01 | 0.08 | 0.08 | <0.01 | <0.01 | 1e-9 |  |
| `ch13_m13_4` | rethinking | 20 | 1028 | 15.8 | 0.77 | 0.36 | 0.12 | 0.37 | 0.36 | lp 10 from the true value |  |
| `ch13_m13_4b` | rethinking | 20 | 20 | 15.8 | 0.77 | 0.36 | 0.12 | 0.01 | 0.01 | lp 10 from the true value |  |
| `ch13_m13_4nc` | rethinking | 20 | 33 | 9.02 | 0.52 | 0.45 | 0.10 | 0.08 | 0.08 | lp 10 from the true value |  |
| `ch13_m13_5` | rethinking | 13 | 1021 | 21.4 | 0.30 | 0.85 | 0.19 | 0.32 | 0.30 | lp 10 from the true value |  |
| `ch13_m13_6` | rethinking | 21 | 1029 | 15.7 | 0.33 | 0.35 | 0.12 | 0.37 | 0.36 | lp 10 from the true value |  |
| `ch13_m13_7` | rethinking | 2 | 2 | 5.07 | 5.07 | 0.25 | 0.25 | <0.01 | <0.01 | 1e-9 |  |
| `ch13_m13_7nc` | rethinking | 2 | 3 | 0.52 | 0.52 | 0.35 | 0.35 | 0.07 | 0.07 | 1e-9 |  |
| `ch14_m14_1` | rethinking | 46 | 49 | 0.50 | 0.50 | 0.04 | 0.04 | 0.02 | 0.02 | 1e-9 |  |
| `ch14_m14_10` | rethinking | 4 | 4 | 3.57 | 2.39 | 5.96 | 5.15 | 0.05 | 0.05 | 1e-9 |  |
| `ch14_m14_11` | rethinking | 5 | 5 | 6.71 | 3.17 | 6.32 | 3.89 | 0.07 | 0.07 | 1e-9 |  |
| `ch14_m14_2` | rethinking | 76 | 96 | 14.0 | 0.73 | 0.15 | 0.12 | 0.10 | 0.10 | lp 10 from the true value |  |
| `ch14_m14_3` | rethinking | 76 | 1188 | 8.16 | 1.20 | 0.16 | 0.12 | 10.7 | 10.7 | lp 10 from the true value |  |
| `ch14_m14_4` | rethinking | 3 | 3 | 1.06 | 0.54 | 1.45 | 1.00 | 0.04 | 0.04 | 1e-9 |  |
| `ch14_m14_4x` | rethinking | 3 | 3 | 1.06 | 0.54 | 1.45 | 1.00 | 0.04 | 0.04 | 1e-9 |  |
| `ch14_m14_5` | rethinking | 4 | 4 | 1.41 | 0.53 | 1.20 | 0.46 | 0.05 | 0.05 | 1e-9 |  |
| `ch14_m14_6` | rethinking | 7 | 10 | 3.08 | 2.75 | 2.45 | 1.86 | 0.08 | 0.08 | 1e-9 |  |
| `ch14_m14_6x` | rethinking | 7 | 10 | 3.08 | 2.75 | 2.45 | 1.86 | 0.08 | 0.08 | 1e-9 |  |
| `ch14_m14_7` | rethinking | 656 | 1266 | 3.79 | 0.75 |  |  | 0.21 | 0.21 | lp 10 from the true value, gradient 10 from the true value |  |
| `ch14_m14_8` | rethinking | 15 | 15 | 4.08 | 3.64 | 0.27 | 0.29 | 0.06 | 0.06 | 1e-9 |  |
| `ch14_m14_8nc` | rethinking | 15 | 225 | 2.24 | 2.40 | 0.39 | 0.32 | 3.42 | 3.42 | 1e-9 |  |
| `ch14_m14_9` | rethinking | 4 | 4 | 0.37 | 0.56 | 0.71 | 0.33 | 0.05 | 0.05 | 1e-9 |  |
| `ch15_m15_1` | rethinking | 54 | 54 | 0.78 | 0.19 | 0.10 | 0.10 | <0.01 | <0.01 | 1e-9 |  |
| `ch15_m15_2` | rethinking | 104 | 104 | 0.56 | 0.29 | 0.06 | 0.06 | <0.01 | <0.01 | 1e-9 |  |
| `ch15_m15_3` | rethinking | 2 | 2 | 40.4 | 0.28 | 14.7 | 0.14 | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `ch15_m15_4` | rethinking | 2 | 2 | 31.4 | 0.76 | 14.3 | 0.33 | <0.01 | <0.01 | lp 10 from the true value, gradient 10 from the true value |  |
| `ch15_m15_5` | rethinking | 18 | 18 | 0.90 | 0.23 | 0.17 | 0.14 | 0.02 | 0.02 | 1e-9 |  |
| `ch15_m15_6` | rethinking | 6 | 6 | 0.39 | 0.35 | 0.83 | 0.80 | 0.07 | 0.07 | 1e-9 |  |
| `ch15_m15_7` | rethinking | 21 | 24 | 0.40 | 0.73 | 0.36 | 0.33 | 0.03 | 0.03 | 1e-9 |  |
| `ch15_m15_8` | rethinking | 3 | 3 | 5.86 | 0.42 | 0.93 | 0.14 | 0.06 | 0.06 | 1e-9 |  |
| `ch15_m15_9` | rethinking | 3 | 303 | 5.86 | 0.42 | 2.13 | 0.14 | 0.68 | 0.68 | gradient 10 from the true value |  |
| `ch16_m16_1` | rethinking | 3 | 3 | 0.40 | 1.06 | 2.96 | 2.30 | 0.21 | 0.21 | 1e-9 |  |
| `ch16_m16_4` | rethinking | 3 | 3 | 1.19 | 0.71 | 1.32 | 1.25 | 0.17 | 0.17 | 1e-9 |  |
| `extra_hurdle_poisson` | rethinking | 2 | 2 | 0.70 | 0.37 | 0.50 | 0.68 | 0.26 | 0.26 | 1e-9 |  |
| `cm_betadiscrete` | cogmod | 4 | 8 | 2.04 | 2.37 | 35.9 | 35.4 | 0.08 | 0.08 | 1e-9 |  |
| `cm_betagate` | cogmod | 5 | 10 | 1.37 | 1.08 | 1.41 | 0.65 | 0.09 | 0.09 | 1e-9 |  |
| `cm_bisa` | cogmod | 5 | 10 | 3.27 | 3.27 | 7.19 | 5.79 | 0.07 | 0.07 | gradient 10 from the true value |  |
| `cm_choco` | cogmod | 9 | 18 | 0.64 | 0.64 | 1.98 | 0.52 | 0.03 | 0.03 | gradient 10 from the true value |  |
| `cm_ddm` | cogmod | 9 | 18 |  |  |  |  |  |  | 1e-9 | known mismatch in lp, grad[1], grad[2], grad[3], grad[4], grad[5], grad[6], grad[7], grad[8], which have their own relative limit |
| `cm_exgaussian` | cogmod | 4 | 8 | 1.46 | 1.46 | 1.20 | 0.87 | 0.08 | 0.08 | 1e-9 |  |
| `cm_exwald` | cogmod | 6 | 12 | 2.54 | 2.54 | 2.07 | 0.14 | 0.05 | 0.05 | gradient 10 from the true value |  |
| `cm_gamma` | cogmod | 5 | 10 | 2.02 | 2.02 | 2.13 | 0.95 | 0.05 | 0.05 | gradient 10 from the true value |  |
| `cm_geg` | cogmod | 5 | 10 | 1.85 | 1.85 | 1.37 | 0.76 | 0.10 | 0.10 | 1e-9 |  |
| `cm_invgamma` | cogmod | 5 | 10 | 0.93 | 0.93 | 2.29 | 2.06 | 0.05 | 0.05 | 1e-9 |  |
| `cm_invgaussian` | cogmod | 7 | 14 | 2.17 | 2.50 | 1.31 | 0.44 | 0.04 | 0.04 | gradient 10 from the true value |  |
| `cm_invweibull` | cogmod | 5 | 10 | 0.29 | 0.62 | 4.89 | 4.62 | 0.05 | 0.05 | 1e-9 |  |
| `cm_lba1` | cogmod | 7 | 14 | 3.62 | 2.95 | 7.5e5 | 7.5e5 | 0.04 | 0.04 | gradient 10 from the true value |  |
| `cm_lba2` | cogmod | 9 | 18 | 2.28 | 2.59 | 1.45 | 0.07 | 0.04 | 0.04 | gradient 10 from the true value |  |
| `cm_lnr` | cogmod | 8 | 16 | 0.65 | 1.00 | 1.51 | 0.19 | 0.05 | 0.05 | gradient 10 from the true value |  |
| `cm_lnr_bench` | cogmod | 9 | 16 | 10.6 | 10.6 | 3.68 | 3.36 | 0.85 | 0.85 | 1e-9 |  |
| `cm_loggamma` | cogmod | 6 | 12 | 44.8 | 45.4 | 18.5 | 18.4 | 0.05 | 0.05 | 1e-9 |  |
| `cm_lognormal` | cogmod | 6 | 12 | 1.84 | 2.24 | 0.85 | 0.57 | 0.05 | 0.05 | 1e-9 |  |
| `cm_logstudent` | cogmod | 6 | 12 | 1.61 | 1.94 | 3.22 | 1.37 | 0.05 | 0.05 | gradient 10 from the true value |  |
| `cm_logweibull` | cogmod | 5 | 10 | 2.20 | 1.87 | 0.81 | 0.57 | 0.05 | 0.05 | 1e-9 |  |
| `cm_rdm` | cogmod | 7 | 14 | 2.45 | 2.78 | 1.11 | 0.16 | 0.05 | 0.05 | gradient 10 from the true value |  |
| `cm_weibull` | cogmod | 5 | 10 | 2.57 | 2.57 | 2.31 | 1.05 | 0.05 | 0.05 | gradient 10 from the true value |  |
| `ctsem_ctsm` | ctsem | 181 | 648 | 2.79 | 0.68 | 0.02 | 0.02 | 1.09 | 1.07 | 1e-9 |  |
| `ctsem_ctsm_400` | ctsem | 1621 | 4968 | 6.18 | 0.69 |  |  | 0.96 | 0.96 | 1e-9 |  |
| `ctsem_ctsm_post4_100` | ctsem | 580 | 4929 | 3.52 | 0.52 |  |  | 2.0e304 | 2.0e304 | 1e-9 |  |
| `examplemodels_arch1` | examplemodels | 3 | 3 | 0.72 | 0.72 | 0.34 | 0.34 | 0.13 | 0.13 | 1e-9 |  |
| `examplemodels_bym2_islands` | examplemodels | 116 | 284 |  |  |  |  |  |  | 1e-9 |  |
| `examplemodels_cjs_cov_raneff` | examplemodels | 23 | 16574 | 3.20 | 0.42 | 2.27 | 1.79 | 1.1e302 | 1.1e302 | gradient 10 from the true value |  |
| `examplemodels_cjs_mnl_ran` | examplemodels | 21 | 1790 | 0.29 | 0.94 | 0.47 | 0.26 |  |  | 1e-9 |  |
| `examplemodels_covid_sens_spec` | examplemodels | 23 | 41 | 1.31 | 0.64 | 0.05 | 0.07 | 0.38 | 0.23 | outputs 10 from the true value |  |
| `examplemodels_dlm_fx_equicorr` | examplemodels | 7 | 25 |  |  |  |  |  |  | 1e-9 |  |
| `examplemodels_dlm_fx_factor` | examplemodels | 7 | 10 |  |  |  |  |  |  | 1e-9 |  |
| `examplemodels_dlm_nile` | examplemodels | 2 | 2 |  |  |  |  |  |  | 1e-9 |  |
| `examplemodels_gp_fit_multi_output` | examplemodels | 311 | 326 | 1.8e7 | 1.4e6 |  |  | 0.02 | 0.01 | 1e-9 | ill-conditioned, so the 1e-9 limit is 1.5e-6 for the gradient and 5e-8 for lp |
| `examplemodels_hmm_marginal` | examplemodels | 10 | 0 |  |  |  |  |  |  | 1e-9 |  |
| `examplemodels_irt_1pl_hier` | examplemodels | 33 | 33 | 0.89 | 0.89 | 0.08 | 0.07 | 0.01 | 0.01 | 1e-9 |  |
| `examplemodels_irt_multilevel` | examplemodels | 55 | 55 | 6.15 | 0.82 | 0.09 | 0.07 | 0.04 | 0.03 | 1e-9 |  |
| `examplemodels_kidney` | examplemodels | 46 | 51 | 1.07 | 1.07 | 0.08 | 0.08 | <0.01 | <0.01 | 1e-9 |  |
| `examplemodels_mr_ss` | examplemodels | 2 | 19602 | 14.7 | 14.4 | 277 | 110 | 0.14 | 0.14 | gradient 233 from the true value |  |
| `examplemodels_ms` | examplemodels | 6 | 72036 | 7.19 | 1.01 | 36.4 | 13.2 | 0.18 | 0.19 | gradient 37 from the true value |  |
| `examplemodels_ode_one_comp_mm` | examplemodels | 4 | 44 |  |  |  |  |  |  | 1e-9 |  |
| `examplemodels_planetary_motion` | examplemodels | 1 | 241 |  |  |  |  |  |  | 1e-9 |  |
| `examplemodels_probit_multi_good` | examplemodels | 2038 | 2064 | 87.8 | 0.57 |  |  | 0.23 | 0.22 | lp 10 from the true value |  |
| `examplemodels_radon_group` | examplemodels | 92 | 92 | 4.99 | 4.33 | 0.09 | 0.07 | 0.92 | 0.97 | 1e-9 |  |
| `examplemodels_reduce_sum_redcard` | examplemodels | 2 | 2 |  |  |  |  |  |  | 1e-9 |  |
| `examplemodels_roaches_overdispersion` | examplemodels | 267 | 267 | 3.05 | 3.05 | 0.01 | 0.01 | 0.41 | 0.41 | 1e-9 |  |
| `examplemodels_sir_negbin` | examplemodels | 3 | 62 |  |  |  |  |  |  | 1e-9 |  |
| `examplemodels_ssm` | examplemodels | 28 | 55 | 1.92 | 2.17 | 1.13 | 1.13 | 0.33 | 0.33 | 1e-9 |  |
| `examplemodels_stagnant2` | examplemodels | 5 | 5 | 0.26 | 0.93 | 0.52 | 0.36 | 46.1 | 25.5 | outputs 356 from the true value |  |
| `examplemodels_stochvol_optimized` | examplemodels | 503 | 1003 | 1.05 | 0.71 |  |  | 9.3e302 | 6.0e268 | outputs 10 from the true value |  |
| `examplemodels_sum_to_zero_binomial` | examplemodels | 19 | 833 | 1.35 | 0.34 | 0.53 | 0.16 | 0.33 | 0.33 | 1e-9 |  |
| `examplemodels_sur` | examplemodels | 27 | 33 | 0.29 | 0.29 | 0.22 | 0.22 | 0.05 | 0.04 | 1e-9 |  |
| `stanguide_changepoint` | stanguide | 2 | 114 | 3.37 | 3.37 | 138 | 138 | 3.15 | 3.15 | 1e-9 |  |
| `stanguide_cjs_history` | stanguide | 5 | 8 | 0.57 | 0.90 | 1.02 | 1.07 | 0.22 | 0.23 | 1e-9 |  |
| `stanguide_copula` | stanguide | 6 | 21 |  |  |  |  |  |  | 1e-9 |  |
| `stanguide_integrate_1d_normal` | stanguide | 3 | 3 |  |  |  |  |  |  | 1e-9 |  |
| `stanguide_map_rect_logistic` | stanguide | 2 | 2 |  |  |  |  |  |  | 1e-9 |  |
| `stanguide_ode_adjoint` | stanguide | 5 | 5 |  |  |  |  |  |  | 1e-9 |  |
| `casestudies_birthdays_hsgp` | casestudies | 41 | 5892 |  |  |  |  |  |  | 1e-9 |  |
| `casestudies_gumbel_copula` | casestudies | 5 | 6 |  |  |  |  |  |  | 1e-9 |  |
| `casestudies_mixedsolver_twocpt` | casestudies | 11 | 305 |  |  |  |  |  |  | 1e-9 |  |
| `casestudies_mvgam_beta_var` | casestudies | 148 | 257 |  |  |  |  |  |  | 1e-9 |  |
| `casestudies_scr_marginalized` | casestudies | 3 | 3325 |  |  |  |  |  |  | 1e-9 |  |
| `casestudies_splines_b_spline` | casestudies | 15 | 127 |  |  |  |  |  |  | 1e-9 |  |
| `casestudies_stanecon_joint_iv` | casestudies | 13 | 616 |  |  |  |  |  |  | 1e-9 |  |
| `bmm_sdt_owens_map_rect` | workloads | 76 | 76 |  |  |  |  |  |  | 1e-9 |  |
| `cens_actuarial_nb2_pareto2` | workloads | 12 | 12 |  |  |  |  |  |  | 1e-9 |  |
| `comp_dirichlet_mult_csr` | workloads | 179 | 206 |  |  |  |  |  |  | 1e-9 |  |
| `complex_circulant_gp_fft` | workloads | 7 | 7 |  |  |  |  |  |  | 1e-9 |  |
| `complex_spatial_fft2_gp` | workloads | 869 | 869 |  |  |  |  |  |  | 1e-9 |  |
| `ctmc_hmm_capture_panel` | workloads | 30 | 35 |  |  |  |  |  |  | 1e-9 |  |
| `dae_kinetics_alg_ss` | workloads | 13 | 13 |  |  |  |  |  |  | 1e-9 |  |
| `dyn_2d_panel_matrix` | workloads | 10 | 10 |  |  |  |  |  |  | 1e-9 |  |
| `dyn_ragged_mmrm_subset` | workloads | 55 | 97 |  |  |  |  |  |  | 1e-9 |  |
| `dyn_segmented_threshold_reg` | workloads | 8 | 8 |  |  |  |  |  |  | 1e-9 |  |
| `flocker_nmixture_pois_binom` | workloads | 121 | 121 |  |  |  |  |  |  | 1e-9 |  |
| `glm_mrp_binomial_logit` | workloads | 269 | 273 |  |  |  |  |  |  | 1e-9 |  |
| `laplace_ard_matern52_udf` | workloads | 9 | 9 |  |  |  |  |  |  | 1e-9 |  |
| `laplace_gp_poisson` | workloads | 3 | 3 |  |  |  |  |  |  | 1e-9 |  |
| `map_rect_ragged_dyn_views` | workloads | 27 | 27 |  |  |  |  |  |  | 1e-9 |  |
| `measr_dina_dcm` | workloads | 55 | 56 |  |  |  |  |  |  | 1e-9 |  |
| `occrs_gp_periodic_tuple` | workloads | 33 | 33 |  |  |  |  |  |  | 1e-9 |  |
| `ode_poppk_mm_reduce_sum` | workloads | 36 | 42 |  |  |  |  |  |  | 1e-9 |  |
| `ode_seir_seasonal_bdf` | workloads | 9 | 10 |  |  |  |  |  |  | 1e-9 |  |
| `ode_seir_timevarying_adjoint` | workloads | 13 | 13 |  |  |  |  |  |  | 1e-9 |  |
| `quad_joint_longitudinal_surv` | workloads | 85 | 88 |  |  |  |  |  |  | 1e-9 |  |
| `rec_free_knot_bspline` | workloads | 8 | 201 |  |  |  |  |  |  | 1e-9 |  |
| `solver_mvchol_dists` | workloads | 52 | 80 |  |  |  |  |  |  | 1e-9 |  |
| `spatial_car_sem_factors` | workloads | 190 | 201 |  |  |  |  |  |  | 1e-9 |  |
| `spectral_special_linalg` | workloads | 79 | 83 |  |  |  |  |  |  | 1e-9 |  |
| `unwrap_circular_bessel` | workloads | 18 | 18 |  |  |  |  |  |  | 1e-9 |  |
| `oncobayes2_blrm_exnex_combo2` | oncobayes2 | 52 | 143 | 0.71 | 0.37 | 0.09 | 0.09 | 0.15 | 0.15 | 1e-9 |  |
| `oncobayes2_blrm_exnex_combo3` | oncobayes2 | 99 | 271 | 1.37 | 1.07 | 0.53 | 0.49 | 0.41 | 0.35 | outputs 14 from the true value |  |
| `oncobayes2_blrm_exnex_sa` | oncobayes2 | 9 | 23 |  |  |  |  |  |  | 1e-9 |  |
| `rstanarm_glm_gaussian` | rstanarm | 4 | 9 |  |  |  |  |  |  | 1e-9 |  |
| `rstanarm_glmer_bernoulli` | rstanarm | 71 | 142 |  |  |  |  |  |  | outputs 10 from the true value |  |
| `rstanarm_glmer_nb_count` | rstanarm | 25 | 51 |  |  |  |  |  |  | 1e-9 |  |
| `rstanarm_polr` | rstanarm | 9 | 113 |  |  |  |  |  |  | 1e-9 | CmdStan rejects point 2, and stanli must too |
| `multinma_ndmm_mspline` | multinma | 62 | 956 |  |  |  |  |  |  | 1e-9 |  |
| `multinma_smoking_re` | multinma | 59 | 375 |  |  |  |  |  |  | 1e-9 |  |
| `epinow2_estimate_infections` | epinow2 | 24 | 352 | 1.4e6 | 1.4e6 | 1.6e6 | 1.6e6 | 9.8e6 | 9.8e6 | 1e-9 |  |
| `epinow2_estimate_secondary` | epinow2 | 4 | 72 | 105 | 4.27 | 38.3 | 10.9 | 43.6 | 43.6 | lp 10 from the true value, gradient 10 from the true value |  |
| `mlumr_survival_mspline_relaxed` | mlumr | 32 | 1052 | 1.03 | 0.53 | 0.24 | 0.18 | 4.63 | 4.83 | 1e-9 |  |
| `mlumr_survival_relaxed` | mlumr | 12 | 925 | 1.52 | 2.23 | 0.69 | 0.69 | 11.0 | 11.0 | outputs 10 from the true value |  |
| `rbioacc_odetk` | rbioacc | 3 | 124 |  |  |  |  |  |  | 1e-9 | known mismatch in grad[1], grad[2], which have their own relative limit |
| `beeguts_guts_sd` | beeguts |  |  |  |  |  |  |  |  |  | CmdStan rejects every point, and stanli must too |
| `hdbayes_lm_npp` | hdbayes | 6 | 6 |  |  |  |  |  |  | 1e-9 |  |
| `hdbayes_pwe_npp` | hdbayes | 8 | 64 |  |  |  |  |  |  | 1e-9 |  |
| `ecoensemble_hierarchical_withdrivers` | ecoensemble | 63 | 612 |  |  |  |  |  |  | 1e-9 |  |
| `ecoensemble_hierarchical_withdrivers_conj` | ecoensemble | 63 | 612 |  |  |  |  |  |  | 1e-9 |  |
| `hbayesdm_dd_hyperbolic` | hbayesdm | 44 | 2266 | 42,015 | 0.37 | 39,048 | 0.03 | 8,537 | 0.42 | lp 10 from the true value, gradient 10 from the true value, outputs 10 from the true value |  |
| `hbayesdm_gng_m4` | hbayesdm | 72 | 14548 | 9.66 | 9.66 | 0.18 | 0.16 | 1.32 | 2.55 | outputs 19 from the true value |  |
| `hbayesdm_igt_pvl_delta` | hbayesdm | 24 | 448 | 1.81 | 1.81 | 0.32 | 0.28 | 0.27 | 0.29 | 1e-9 |  |
| `hbayesdm_prl_rp` | hbayesdm | 66 | 8149 | 3.02 | 3.02 | 0.06 | 0.06 | 2.26 | 2.26 | 1e-9 |  |
| `bmgarch_bekk_arma` | bmgarch | 27 | 3461 |  |  |  |  |  |  | 1e-9 |  |
| `bmgarch_ccc` | bmgarch | 22 | 3443 |  |  |  |  |  |  | 1e-9 |  |
| `walker_rw1_model` | walker | 4 | 410 |  |  |  |  |  |  | 1e-9 |  |
| `walker_rw1_model_naive` | walker | 304 | 607 |  |  |  |  |  |  | 1e-9 |  |
| `bayesdfa_dfa` | bayesdfa | 25 | 416 | 1.04 | 1.04 | 0.40 | 0.32 | 3.30 | 0.25 | outputs 10 from the true value |  |
| `bayesdfa_dfa_gp` | bayesdfa | 13 | 354 | 0.57 | 0.91 | 0.71 | 0.55 |  |  | 1e-9 |  |
| `rmsb_ormcon_logistic` | rmsb | 84 | 6164 |  |  |  |  |  |  | 1e-9 |  |
| `rmsb_ormcon_probit` | rmsb | 84 | 6164 |  |  |  |  |  |  | 1e-9 |  |
| `empty_return_shape` | regressions | 3 | 4 |  |  |  |  |  |  | 1e-9 |  |
| `issue1001_slice_offset` | regressions | 8 | 8 |  |  |  |  |  |  | 1e-9 |  |
| `issue1010_keep_multi_index` | regressions | 1 | 1 |  |  |  |  |  |  | 1e-9 |  |
| `partition_shared_store` | regressions | 2 | 18 |  |  |  |  |  |  | 1e-9 |  |
| `rbmi_mmrm` | regressions | 4 | 15 |  |  |  |  |  |  | 1e-9 |  |
| `reject_udf_data_size` | regressions | 1 | 1 | 0.31 | 0.31 | 0.32 | 0.32 | <0.01 | <0.01 | 1e-9 |  |
| `tuple_array_params` | regressions | 54 | 109 |  |  |  |  |  |  | 1e-9 |  |
| `tuple_coef_cont` | regressions | 40 | 49 |  |  |  |  |  |  | 1e-9 |  |
| `tuple_decompositions` | regressions | 9 | 30 |  |  |  |  |  |  | 1e-9 |  |
| `tuple_decompositions_more` | regressions | 3 | 68 |  |  |  |  |  |  | 1e-9 |  |
| `tuple_effect_once` | regressions | 1 | 4 |  |  |  |  |  |  | 1e-9 |  |
| `tuple_loops` | regressions | 6 | 96 |  |  |  |  |  |  | 1e-9 |  |
| `tuple_reduce_sum` | regressions | 4 | 5 |  |  |  |  |  |  | 1e-9 |  |
| `tuple_return_slices` | regressions | 4 | 100 |  |  |  |  |  |  | 1e-9 |  |
| `while_counter_size` | regressions | 7 | 8 | 0.29 | 0.25 | 0.05 | 0.05 | 0.02 | 0.02 | 1e-9 |  |
| `while_udf_slices` | regressions | 6 | 6 | 0.18 | 0.18 | 0.15 | 0.10 | <0.01 | <0.01 | 1e-9 |  |
<!--/gen-->

### The local corpora

CTest replays seven smaller corpora with the same tool
(`tools/verify_refs.py --corpus NAME`). We record their references from
CmdStan in the same way. The local corpora store no true values, so every
value is held to 1e-9 relative error against CmdStan.

| corpus | models | CTest |
| --- | --- | --- |
| `functions` | [10 models that call 468 function names](tests/function_coverage/README.md), including data-only helpers, RNGs, solvers and five operators | `test_function_models` |
| `signatures` | 74 generated models that cover 19,642 signatures, with one output for each case | `signature_refs_*` (label `signature_refs`; 10 also have `signature_refs_smoke`) |
| `sized_functions` | 5 models that call library functions at real sizes | `test_sized_functions_reference` |
| `container_flow` | 66 models that write each container shape in each block and read it back | `test_container_flow_reference` |
| `fixtures` | 63 models from `tests/fixtures` | `*_reference` |
| `cmdstan_replay` | 14 models for rewrites that only inlined `--O1` output reaches | `test_cmdstan_replay` |
| `oncobayes2` | the 3 OncoBayes2 models | `test_oncobayes2_reference` |

On pull requests with a full build, both Linux x86-64 and Windows x64 run
every other test and only the 10 models that
`STANLI_SIGNATURE_SMOKE_MODELS` in `CMakeLists.txt` lists, with the label
`signature_refs_smoke`: 5 builtin and 5 density models (leaving out the other
64 signature models via `-LE '^signature_refs_full_only$'`). Post-merge runs
on `main` run all 74 signature models on both Linux x86-64 and Windows x64. Between them they
cover scalar and vectorized builtins, matrix functions (Cholesky, eigen, QR,
`quad_form`), CDFs, LPDFs, LPMFs, GLMs and multivariate densities. The job
logs the counts that it runs. `tests/test_ci_policy.py` checks the stems
against the committed manifests and checks what they cover, and CMake fails
at configure time when a listed stem has no model. The test also checks that
no other CMake test carries a `signature_refs` label, so the pull request run
leaves out exactly the other 64 signature models. CTest reads a label as a
regular expression, so the job anchors both filters. To run the same subset
locally, use `ctest -L '^signature_refs_smoke$'`.

CTest runs `container_flow`, `cmdstan_replay` and `oncobayes2` a second time
with the O1 passes of the MIR fixtures. Those passes inline functions, as
stock stanc's O1 does. Those are the `_fixture_passes` CTests.

We compare a signature model's log density with the exact sum of its recorded
terms. CmdStan adds 360 to 1,440 terms in order there, and its sum has
rounding error of its own.

<a id="checks-run-before-and-after-merge"></a>

## The checks

The tables below use these words:

- "PR" means a pull request that changes source. CI builds and tests it on
  Linux x86-64 with Clang and on Windows x64.
- "Post-merge" means a push to `main`, a nightly run, a release tag or a
  manual run. These add macOS arm64, macOS x86-64, Linux aarch64 and a GCC
  build on Linux x86-64.
- "CTest" means that the check is a CTest and runs wherever the suite runs.

A pull request that touches only documentation runs only the static checks. A
pull request that touches only the R package runs the static checks and the R
tests. A pull request that can change a value of the corpus replay also
runs that replay on macOS arm64 ([see above](#where-ci-runs-the-replay)).
To run the post-merge jobs on a branch, use
`gh workflow run wheels.yml --ref BRANCH`. The jobs are in
[`.github/workflows`](.github/workflows).

#### Against CmdStan

| check | compares | against | when | cannot see |
| --- | --- | --- | --- | --- |
| [corpus replay](#every-model) | log density, gradient and `write_array` rows of <!--gen:testing_models-->457<!--/gen--> models at 3 points | recorded CmdStan values and stored true values, as [the replay](#the-rule) checks them | PR on Linux x86-64, and on macOS arm64 when the PR can change its values. Post-merge on macOS arm64 and x86-64, Linux aarch64 and Linux GCC | parameter values away from the 3 points, anything on Windows, and values without a true value beyond 1e-9 |
| [local corpus replays](#the-local-corpora) | log density, gradient and outputs of the function, signature, fixture and other local models | recorded CmdStan values | PR (CTest). On Windows x64, PRs run 10 of the 74 signature models and post-merge runs all of them | signatures and sizes the generators exclude |
| [stanc3 good models](#stan-language-coverage) | the 1,382 models in stanc3's `good` integration tests at up to 5 points | recorded CmdStan values and messages, within 1e-9, with a ledger of known differences | PR (CTest) | models whose generated data CmdStan rejects |
| [stanc3 bad models](#stan-language-coverage) | compile errors of the 1,200 models in stanc3's `bad` integration tests | stanc3's expected output, with a ledger of known differences | PR (CTest) | |
| [generated conformance sweep](#stan-language-coverage) | 24,322 generated signature and construct cases, and each case's status | BridgeStan built from the same pins, and the checked-in baseline | nightly | behavior that only operators use, and cases that the generator cannot build |
| [kernel unit tests](#unit-tests) | one operation's value and every gradient component | the stan-math `var` call CmdStan's generated C++ would make, with the limit stated at each assertion | PR (CTest) | whether lowering selects that kernel |
| [lowering and pass tests](#unit-tests) | log density, gradient, `write_array` rows and op counts of small compiled models | stan-math `var` references, hand-derived constants, or direct IR walker vs JIT | PR (CTest) | models outside the fixtures |
| [lit](#unit-tests) | each marked `.stan` file's compile or evaluation result | the expectation written in the file | PR (CTest) | values the file does not state |
| BridgeStan C ABI | 4 fixture models: values, names, counts, shapes | reference BridgeStan | post-merge | other models |
| WebAssembly replay | log density and gradient of the corpus through the wasm build | the same references and limits | by hand | outputs, and `nn_rbm1bJ100`, whose compile does not fit in 4 GB |

#### stanli against itself

| check | compares | against | when | cannot see |
| --- | --- | --- | --- | --- |
| [cross-path matrix](#comparing-stanlis-execution-paths) | every fixture at 3 points and the 22 cogmod models at 13, under 3 configurations of the StanLIR path | each other, in every bit, with a ledger | PR on Linux x86-64, in the build with developer switches. Post-merge under AddressSanitizer and on Windows ARM64 | transformed data, which has one engine, and an error that every path shares |
| [posteriordb cross-path](#comparing-stanlis-execution-paths) | the posteriordb models under the same configurations | each other, within 1e-11 | by hand after pass changes | an error present in both cells |
| [compiler producer parity](#stan-language-coverage) | compact MIR bytes from the native, JavaScript and Windows (`stanli-compile.exe`) compilers | each other, byte for byte | PR | numerical behavior |
| sparse data products ([`tests/test_sparse_indicator_mv.cpp`](tests/test_sparse_indicator_mv.cpp)) | `X * beta` and `X * B` whose data `X` the pass stores in sparse form: the sparse kernels, the pass on StanLIR programs in the interpreter and native code, data bound with `set_data`, and a Stan model compiled end to end and checked by the High and Core verifiers | the dense kernels, in every bit for infinity, operands near `DBL_MAX` that overflow in one order of adding but not the other (in both directions), signed zeros and rebound data, with any two NaNs counted as equal; otherwise within 2 spacings of the double at the sum of the terms' magnitudes from the exact sum | PR (CTest). The browser WebAssembly JIT runs the same products in `tests/test_wasm_jit_parity.cjs` on PRs with a full build and post-merge | overflow orders other than the tested ones, which the operand bounds rule out by argument rather than by test |
| Rethinking regeneration | the 62 Rethinking fixtures, regenerated from the book's code with pinned `rethinking` | the checked-in files, byte for byte | nightly, and pushes to `main` that touch them | |

#### Samplers and algorithms

| check | compares | against | when | cannot see |
| --- | --- | --- | --- | --- |
| [sampler parity](#samplers-and-other-algorithms) | NUTS draws and statistics across metrics and options | Stan's own NUTS services on the same executor, in every bit | PR (CTest) | compiler numerics, because both sides share the executor |
| [algorithm checks](#samplers-and-other-algorithms) | optimize, Laplace, Pathfinder, ADVI, fixed_param, RNG streams | a known Gaussian posterior, and Stan's generator | PR (CTest) | non-Gaussian posteriors |
| [reference posteriors](#samplers-and-other-algorithms) | NUTS means and standard deviations of the 39 posteriordb models with reference draws | posteriordb reference draws, within 4 Monte Carlo standard errors | by hand | WALNUTS, and models without reference draws |
| [sampler trace](#samplers-and-other-algorithms) | step counts, tree depth, step size, divergences, mean `lp__` | CmdStan with the same settings | by hand after sampler changes | statistical validity of NUTS |
| [sampling smoke](#every-model) | 100 saved draws of the 13 Aalto fixtures | reference output names, draw count, finiteness | PR (CTest) | convergence |
| [brms end to end](#samplers-and-other-algorithms) | `brm()` fits of the 124 brms formulas with the `stanli` backend | the same fits with brms's `cmdstanr` backend | by hand | anything beyond posterior means, and platforms other than macOS arm64 |

#### Packages, platforms and memory

| check | compares | against | when | cannot see |
| --- | --- | --- | --- | --- |
| [installed clients](#installed-clients) | the built wheel, R package and BridgeStan transport | API tests and R ecosystem consumers (`tools/test_r_ecosystem.R` fails on missing client packages) | PR: wheel on Linux x86-64 and Windows x64, R on Linux. Post-merge: wheel on macOS and Linux aarch64, R ecosystem subset on macOS arm64 and Windows x64 | the R suite with a runtime on macOS and Windows |
| browser runtime | in the `wasm (browser build)` job: `tests/test_wasm.cjs` compiles Eight Schools from source, evaluates a gradient and samples it; `tests/test_wasm_smoke.cjs` compiles, evaluates and samples a wider set of models; `tests/test_wasm_jit_parity.cjs` compares the interpreter with the JIT; `tests/test_worker_diagnostics.cjs` compiles, samples and diagnoses a two-parameter normal model through the worker; and `tests/test_worker_progress.cjs` checks that the worker reports live progress by elapsed time, with a clock that the test controls | expected values and API behavior | `wasm (browser build)`: PRs with a full build, pushes to `main` and manual runs on any branch. Pages deploy: pushes to `main` only. The packaged browser smoke (`test_wasm.cjs` on the npm package): `v*` and `npm-v*` tags | nightly runs |
| demo page logic | `tests/test_web_table.cjs`: how the results table sorts and filters, with the functions taken from `web/index.html`. `tests/test_web_group_plots.cjs`: which summary plot a container gets (caterpillar or heatmap), with its quantiles, pages, layouts, color scales and hover text, from `web/group_plots.mjs`, including values near the largest finite double; and, on a stand-in DOM, how closing a parent or pressing Enter changes the selected group plot. `tests/test_worker_abort.cjs`: an `AbortSignal` stops a call and the worker pool recovers, with stand-in workers | expected orders, counts and rejections | every pull request (static checks) | the page in a real browser |
| webR load | the WebAssembly side module | webR's loader and the C API symbols | post-merge | the R package flow |
| no-stdio build | undefined symbols of every runtime object, including the C API's (via [`tools/check_no_stdio.sh`](tools/check_no_stdio.sh)) | the stdout/stderr, `printf`, `sprintf`, `abort`, `exit`, `assert` and `rand` symbols `R CMD check` rejects | post-merge | |
| Windows dev setup | [`tools/dev_setup.sh`](tools/dev_setup.sh) on Windows, then CTest | the full suite on ARM64 (through `stanli-compile`), and six tests on x64 with the embedded compiler | scheduled and manual dispatch only | the rest of the suite with the embedded compiler on x64 |
| AddressSanitizer | the `san_pr` suite on relevant PRs and the non-embedded CTest suite post-merge (`STANLI_ENABLE_JIT=ON`), compiling through `stanli-compile` (including `test_bounded_containers`, `test_cf_matrix`, `test_novar_p3`, `test_quadrature`, `test_solver_runtime`, and `test_jit_unload` via the portable-compiler fallback), with UBSan's signed-integer-overflow check as well | no diagnostics | PR (`san_pr`) and post-merge (plus `test_jit_unload` in `tsan_threaded`) | a stale `vari` that points into reused arena memory, the remaining embedded-only lowering/math suites, and undefined behavior other than signed overflow |
| input fuzzers ([`tests/fuzz`](tests/fuzz/)) | libFuzzer on the `whiten` member of the BridgeStan manifest, the sizes and arrays given to the low-rank whitening and sparse-factor functions, and data JSON, under ASan and the signed-overflow check | no crash or diagnostic | nightly, Linux x86-64, 5 minutes per target. Every CTest run replays the seed corpora | inputs that take longer than 5 minutes to reach |
| ThreadSanitizer | all tests carrying the `tsan_threaded` CTest label (`STANLI_TSAN_THREADED_TESTS` in `CMakeLists.txt`, excluding `no_tsan`) | no diagnostics | PR (`san_pr`) and post-merge | the other tests |
| bundled compiler | `r/inst/js/stanc.js`, and the compiler loaded in a browser worker, in webR and through V8 in R | a fresh build, byte for byte, and expected compile results | PR | |
| Windows compiler | `stanli-compile.exe`, the Linux cross-build of the compiler for Windows (the release links the embedded compiler instead and does not ship it) | no integer folded past int32 | PR | |
| R ABI | the ABI constants in the runtime and in the R bridge | each other | PR and pushes that touch the R paths | |
| `R CMD check` matrix | the R package without a runtime, on 4 OS and R combinations, warnings as errors | R's own checks | post-merge | sampling, which skips without a runtime |
| packaging guards | glibc symbol versions, the macOS minimum version, the x86-64 instruction set of the Linux library | the wheel tag and the baseline ISA | every build | |
| signature watch | the signatures of upstream stanc3 | the signatures in the conformance baseline | nightly. It reports and does not fail | |
| Safari 17 bundle check | the js_of_ocaml bundles | no line ending in `static` | PR | |
| docs and formatting | stamped numbers, C/C++ formatting | their artifacts ([`tools/gen_docs.py --check`](tools/gen_docs.py)), the pinned formatter | every PR | |

<a id="installed-clients"></a>
The wheel jobs run `tests/test_python.py`, `tests/test_bridgestan_embed.py`
and six Laplace whitening and annotation tests on the installed wheel. The
Linux R job runs `R CMD check` with the runtime and then
[`tools/test_r_ecosystem.R`](tools/test_r_ecosystem.R). That script tests
bayesplot, bridgesampling, loo, posterior, stanfit and the registration of
the backend. It fails on any skip, failure, error or warning. The macOS and
Windows R jobs run only that script.

Two checks measure time and compare no numbers. They are
`test_prep_scaling` and `test_prep_deep_expression_time`. Release tags also
check the version strings, the runtime tarballs and the PyPI description.

The tables leave out a few things:

- the tests of CI's own scripts, such as `test_ci_policy` and
  `test_dev_setup`
- two measurements that cannot fail a run: the R time to first posterior, and
  a webR canary that only warns
- three harnesses that CI never runs: `fn_sweep.py`, `ode_sweep.py` and
  `transform_sweep.py` in [`harnesses`](harnesses)

The sections below say more about some of the checks.

### Recording and replaying the references

[`tools/verify_sample.py`](tools/verify_sample.py) records the references. It
uses CmdStan's own driver ([`tools/ref_driver.cpp`](tools/ref_driver.cpp))
with `propto=true` and the Jacobian. It seeds Stan's RNG the same way that
stanli does, so we can also compare generated quantities that draw random
numbers.

[`tools/verify_refs.py`](tools/verify_refs.py) replays the references and
does not need CmdStan. The replay fails if a point is missing, or if a model
or data file changed. It also fails if someone recorded a reference with a
CmdStan, Stan or Stan Math version other than the pinned one.

For models whose MIR contains `propto` density calls (`~`, `_lupdf`, or
`_lupmf`, reported as `has_propto` by `stanli_check`), `log_prob<propto=true>`
is defined only up to an additive constant independent of the parameters. When
such a model's `lp` differs from CmdStan's by a constant offset because
automatic `Stage::Data` pruning drops a different set of data-only summands
than Stan Math's `include_summand`, the replay checks that one single constant
offset across all evaluated points (requiring at least two distinct reference
`lp` values) brings every point within the same gate while gradients remain
unshifted. Models with `has_propto == false` always compare `lp` directly with
no offset. Note that `has_propto` is conservative at the MIR level (any
`fn_propto` expression in `log_prob` or a user function sets it, even if a
model also contains normalized `*_lpdf` terms).

Linux x86-64 has its own recording of the brms models, and a second one for
GCC. A CmdStan gradient can differ by hundreds of ULP between platforms and
compilers. The replay chooses the recording from the platform and compiler of
the binary that it tests. It chooses before it evaluates anything.

Every model and every point in `POINTS` must have a recorded CmdStan
reference and execute on StanLIR; missing references fail loudly with
`REFERENCE_INCOMPLETE`.

### Unit tests

A kernel is the runtime's implementation of one operation. Each kernel test
makes the call that CmdStan's generated C++ would make with
`stan::math::var`. It compares the value and every gradient component.

[`tests/expect.hpp`](tests/expect.hpp) has the assertions. `expect_eq`
compares every bit, so `+0` and `-0` differ. `expect_ulp` takes a budget as an
argument. Most comparisons use `expect_eq`. The largest budget in a kernel
test is 16 ULP, for the adjoints of the matrix solves. The largest budget in a
lowering test is 40 ULP, for a chain of matrix pullbacks.

stanli adds up `sum()` and `mean()` of more than 32 values with compensation.
Stan Math adds in order. [`tests/test_sum_accuracy.cpp`](tests/test_sum_accuracy.cpp)
compares stanli's sums with the exact sum of the same doubles. When we last
measured, these sums were why stanli was closer to the true value in most
ledger entries.

When a data matrix has many repeated rows, stanli computes `X * beta` once
for each distinct row. It can also add up a normal, bernoulli, binomial or
poisson likelihood over those distinct rows with sufficient statistics.
[`tests/test_stanlir_unique_row.cpp`](tests/test_stanlir_unique_row.cpp)
runs each family as a plain density and as a GLM, normalized and with
`propto`, with the rewrite on and off. lp and the gradient must agree to
1e-13 relative, or both runs must give the same error or the same non-finite
value. The test points include infinite and NaN coefficients and bad scales,
and outcomes outside the support must keep the original rejection. It also
checks the limits on the number of distinct rows, a data matrix with an
infinite entry (left alone), and trials shared by every row. The interpreter
and the JIT must give the same bits, a second gradient must repeat them, and
each rewritten program must emit as WebAssembly.

The compiler replaces small matrix products, quadratic forms, Cholesky
factors, triangular solves and diagonal scalings of at most 6 x 6 with
scalar operations.
[`tests/test_stanlir_small_matrix.cpp`](tests/test_stanlir_small_matrix.cpp)
runs each operation at sizes 1 to 6, for each activity mask, against the
kernel call that it replaces. The two must throw the same error. Otherwise
each value of the log density and the gradient must satisfy
`|got - want| <= 1e-11 * |want|`. A zero must be zero, and NaN and infinity
must be where the kernel has them. This is a relative bound, not an ULP
bound. The test compares gradients only where the log density is finite.
The edge points include matrices that are not positive definite or not
symmetric, zero and non-finite diagonals, and infinite or NaN entries.
Regression cases cover Cholesky pivots that are zero in exact arithmetic
or just above the margin where the kernel takes over, triangular solves
with a zero or subnormal diagonal entry, `quad_form_sym` with asymmetric
weights, and a solve whose pullback would underflow. On generated code the
inlined program must match the interpreter in every bit, except that any
NaN matches any other NaN. Whole models compare the pipeline with Stan
Math.

When we add a regression test, we first check that it fails against the
source from before the fix.

### Comparing stanli's execution paths

[`tests/cross_path.hpp`](tests/cross_path.hpp) compiles a model once for each
of its configurations of the StanLIR path (the default, and runs with
`STANLI_NO_ODE_DIRECT_RK` and with `STANLI_NO_DATA_PRELOAD`) and compares
the results at three points. Every bit must
match. [`tests/cross_path_ledger.json`](tests/cross_path_ledger.json) lists
the exceptions, each with a cause and a bound in ULP. A full run fails if an
entry excuses nothing.

The ledger has <!--gen:testing_cross_entries-->2<!--/gen--> entries, and <!--gen:testing_cross_unbounded-->2<!--/gen--> of them allow any
distance. They cover one open bug. On Windows x86-64, a gradient entry of
`higher_order_all_contexts` and one of `ode_adjoint_region` were far off in
some runs of the comparison between the default and `no_ode_direct_rk`. We
do not know the cause.

The matrix runs over every fixture, and over the 22 cogmod models at 13
points. It needs [developer switches](#developer-switches), so it runs only
in a build that has them.

<a id="mir-loop-vectorization-measurement"></a>
After you change a pass, run `stanli_check --cross --cross-corpus
--cross-rel-tol 1e-11` over posteriordb by hand.

### Samplers and other algorithms

A gradient at a fixed point cannot show a wrong sampler setting. These checks
can:

- [`tests/test_sampler_parity.cpp`](tests/test_sampler_parity.cpp) runs one
  executor through stanli's NUTS driver and through Stan's own `hmc_nuts_*`
  services, which CmdStan calls. Every saved row must match in every bit. The
  cases cover the three metrics, adaptation on and off, a supplied metric and
  step size, thinning, saved warmup and chain ids.
- [`tests/test_capi_algorithms.cpp`](tests/test_capi_algorithms.cpp) runs
  optimize, Laplace, Pathfinder, ADVI and fixed_param on a correlated
  Gaussian. The mode must be within 1e-4. The other algorithms must recover
  the means and standard deviations within five standard errors.
- [`tools/verify_posteriors.py`](tools/verify_posteriors.py) samples the 39
  posteriordb models that have reference draws, with 4 chains of 1000
  iterations. A model fails when a mean or standard deviation is more than 4
  Monte Carlo standard errors from the reference. We run it by hand.
- [`tools/sampler_trace.py`](tools/sampler_trace.py) compares leapfrog counts,
  tree depth, step size and divergences with a CmdStan run of the same model
  and seed. It finds large configuration errors. We run it by hand.
- [`harnesses/brms_compare_backends.R`](harnesses/brms_compare_backends.R)
  fits each brms formula with the `stanli` and `cmdstanr` backends and
  compares posterior means. We run it by hand. The
  [latest recording](output/brms-end-to-end/README.md) has the results.

The Python and R tests check only that each binding passes arguments, results
and errors through.

<a id="testing-stan-language-coverage"></a>

### Stan language coverage

[`harnesses/stan_conformance.py`](harnesses/stan_conformance.py) reads every
function signature that the pinned compiler knows, and a catalog of language
constructs. It generates a small model for each one. It evaluates the model
with stanli and with BridgeStan built from the same pins, and compares the log
density and gradient. The nightly run fails if a case that used to pass stops
passing. [docs/coverage.md](docs/coverage.md) summarizes the results by
function family.

stanc3's own integration tests cover syntax and type combinations that real
models do not use. [`tools/check_stanc3_good.py`](tools/check_stanc3_good.py)
compares the `good` models with recorded CmdStan values and messages.
[`tools/check_stanc3_bad.py`](tools/check_stanc3_bad.py) compares the error
text of the `bad` models with stanc3's expected output. Each tool has a ledger
of known differences. A model fails if it does better or worse than its ledger
entry. [`tests/stanc3_good/README.md`](tests/stanc3_good/README.md) has the
details.

The native, JavaScript and Windows (`stanli-compile.exe`) compilers must emit the same bytes for the
[compiler fixtures](tests/compiler/README.md).

### Developer switches

The `STANLI_*` developer switches (registered via `debug_env()` under `runtime/`) turn a pass off, force a path or
print a diagnostic. We call them developer switches. Shipped builds compile them out
(`STANLI_DEBUG_SWITCHES=OFF`).

A test that needs a switch has the CTest label `debug_switches`. In a shipped
build, such a test skips the cases that need the switch. CMake disables the
cross-path matrix and a few other tests there, because almost all of their
cases need one.

These tests run in builds that have the switches. For pull requests, that is a
second build on Linux x86-64. After a merge, the AddressSanitizer job and the
Windows ARM64 job also have them. No CI job runs these tests on macOS.
[docs/hacking.md](docs/hacking.md#tests-that-need-developer-switches) lists
the tests.

## Known limits

### Most values have no true value

The replay holds a value to its true value only where the ledger stores
one: <!--gen:testing_truth_entries-->521<!--/gen--> entries of <!--gen:testing_truth_models-->96<!--/gen--> models. Every other value is held
only to 1e-9 relative error against CmdStan, which is far looser than
10 ULP. When we removed the strict tier, we counted 3,921 of the 1,504,551
values that the replay compares that were more than 10 scaled ULP from
CmdStan in the default build on macOS arm64. They are in 117 models, and 56 of those models have such a
value with no stored true value. Closing this gap means computing true
values for those values with `tools/hp`.

A pull request runs the macOS arm64 replay before merge only when it changes
one of the files that the `changes` job lists. If someone adds a file that
can move a value and forgets to add it to that list, a pull request can move
a value past its true-value bound on macOS and still merge. The macOS run
after the merge then fails. Linux aarch64 and macOS x86-64 replay the corpus
only after a merge. We measured most bounds on macOS arm64 only, so a bound
near 10 leaves little room for another platform's libm. An entry has a bound
for another platform only where a replay there measured more
(`platform_bounds`).

### stanli is less accurate than CmdStan for some values

In <!--gen:testing_worse_models-->34<!--/gen--> models, <!--gen:testing_worse_values-->872<!--/gen--> values are
more than 10 ULP from the true value in stanli and farther from it than in
CmdStan.

In <!--gen:testing_worse_gt5_models-->14<!--/gen--> of those models, stanli is more than 5 ULP farther than CmdStan. These
issues track them:
[#643](https://github.com/seantalts/stanli/issues/643),
[#644](https://github.com/seantalts/stanli/issues/644),
[#645](https://github.com/seantalts/stanli/issues/645),
[#646](https://github.com/seantalts/stanli/issues/646),
[#647](https://github.com/seantalts/stanli/issues/647),
[#648](https://github.com/seantalts/stanli/issues/648),
[#649](https://github.com/seantalts/stanli/issues/649) and
[#650](https://github.com/seantalts/stanli/issues/650).

In the other models, both engines are far from the true value and stanli
differs from CmdStan by a ULP or two.
[#651](https://github.com/seantalts/stanli/issues/651) lists them.

### Some values have no 80-digit value

The accuracy columns are empty where the 80-digit evaluator cannot score a
value. For those values, the only evidence is the distance from CmdStan.

### We test three points for each model

Agreement at three points does not prove agreement over the whole parameter
space. The sampler checks cover a small part of that gap. `tools/hp` can
compute true values at more points (`--point-profile`: stanli_check's points
3 and 4, points near a given centre, and points far out in the tails), but
CmdStan has no values there, and only stanli_check's points 0 to 4 can be
scored without another engine's values.

### Three models have a known mismatch

Two gradient entries of `kronecker_gp` differ from CmdStan by 0.7%. They go
through `eigenvectors_sym` of a covariance matrix whose two closest
eigenvalues are 6.5e-17 apart. The derivative of an eigenvector grows as that
gap shrinks, so a difference in the last bit of the input becomes a large
difference in the output.

Three gradient entries of `stanguide_ode_adjoint` differ from CmdStan by up to
4e-6. They come from an adjoint ODE solve with a tolerance of 1e-6. When we
set the tolerance to 1e-11, the two engines agree to 1e-10.

The log density and most gradient entries of `cm_ddm` differ from CmdStan by
up to 2.2e-6. The model calls `wiener_lpdf` with seven parameters at a
precision of 1e-3, which integrates numerically. The pinned Stan Math never
tests the running error of its adaptive integral, so every integral that
needs more than one rule runs to the cap of 6000 evaluations. stanli stops
once the error is within the tolerance. At points 1 and 2 two gradient
entries differ by up to 157%, and there CmdStan is wrong: the variability of
the non-decision time is longer than many decision times, and Stan Math
integrates the partial of `sw` past the end of the density's support. A
finite difference agrees with stanli.

### Some models have nothing to compare

CmdStan and stanli both reject every point of the posteriordb model `sir` and
of the brms model `brms_invgaussian`. stanli rejects the points of `sir`
because the RK45 solution of its ODE goes slightly below 0, where the model
requires at least 0. Their
references record the rejections, and the replay checks that stanli rejects
every point too. The replay fails on a corpus model that has no reference.

Another <!--gen:testing_models_no_wa-->2<!--/gen--> models have no recorded outputs. For those
models the replay checks that stanli writes a row and does not check the
values in it. The big table shows 0 in their outputs column.

### Other gaps

- Windows never runs the main corpus. It runs CTest, which includes the local
  corpora. On pull requests it runs 10 of the 74 signature models.
- One cross-path bug is open on Windows x86-64. See
  [Comparing stanli's execution paths](#comparing-stanlis-execution-paths).
- CI builds the WebAssembly runtime and runs Eight Schools through it. We run
  the corpus through it by hand, and that run does not check outputs.
- The `cmdstan_replay` references do not record a CmdStan revision. A change
  of pin does not fail that corpus.
- Nothing tests the R interrupt path.
- A new release can move a value by its last bits, within the gates. The
  release notes give the largest distance that we measured.
