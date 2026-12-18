# stanli

Stanli is a Stan Language Interpreter. It runs upstream Stan (the `stanc3`
compiler, Stan Math, and Stan's algorithms and services) with **no C++
toolchain** on your machine. Across <!--gen:benchmark_models-->404<!--/gen-->
real models, median gradients are **<!--gen:corpus_median-->3.34x<!--/gen-->**
faster than CmdStan's, with an estimated
**<!--gen:corpus_total_median-->33x<!--/gen-->** speedup in total
compile+sample time (model setup plus warm gradient time over a fixed
gradient budget; see [docs/benchmarks.md](docs/benchmarks.md) for the
measured revision and [methodology](docs/benchmarks.md#total-sampling-estimate)).

[![PyPI](https://img.shields.io/pypi/v/stanli.svg)](https://pypi.org/project/stanli/)
[![npm](https://img.shields.io/npm/v/@seantalts/stanli.svg)](https://www.npmjs.com/package/@seantalts/stanli)
[![wheels](https://github.com/seantalts/stanli/actions/workflows/wheels.yml/badge.svg)](https://github.com/seantalts/stanli/actions/workflows/wheels.yml)
[![R](https://github.com/seantalts/stanli/actions/workflows/r.yml/badge.svg)](https://github.com/seantalts/stanli/actions/workflows/r.yml)
[![License](https://img.shields.io/pypi/l/stanli.svg)](LICENSE)

**Try it in your browser, no install:**
[seantalts.github.io/stanli](https://seantalts.github.io/stanli/) compiles and
samples Stan models directly in a browser tab via WebAssembly.

## Install

Every language package wraps the same StanLIR runtime and Stan algorithms
(see [TESTING.md](TESTING.md) for cross-platform numerical tolerances).

| Language | Install | Guide |
| --- | --- | --- |
| **Python** | `pip install stanli` | [python/README.md](python/README.md), [PyPI](https://pypi.org/project/stanli/) |
| **R** | `install.packages("stanli", repos = "https://seantalts.r-universe.dev")` then `stanli::stanli_install()` | [r/README.md](r/README.md) |
| **Browser (WASM)** | `npm install @seantalts/stanli` | [js/README.md](js/README.md), [npm](https://www.npmjs.com/package/@seantalts/stanli) |
| **Command line** | [Prebuilt binaries](https://github.com/seantalts/stanli/releases/latest), `brew install seantalts/tap/stanli`, or `pip install stanli` | [docs/cli.md](docs/cli.md) |

The Python wheel depends only on NumPy and bundles the compiler and runtime.
In R, `stanli::stanli_install()` downloads the matching prebuilt runtime once per
release. You never compile C++ or Stan Math.

### Command line

`stanli` takes a CmdStan model executable's arguments and writes CmdStan's
CSV files, with the Stan compiler built in. Download a prebuilt binary from
[GitHub Releases](https://github.com/seantalts/stanli/releases/latest),
install with Homebrew (`brew install seantalts/tap/stanli`), or install via
`pip install stanli`:

```sh
stanli model.stan sample num_chains=4 data file=data.json output file=out.csv
stanli model.stan data.json --chains 4 -o out.csv     # the same run, shorter
stanli summary out_*.csv
```

[docs/cli.md](docs/cli.md) covers prebuilt archives, Homebrew, Windows, the
optional `install.sh` downloader, every method, and the `summary` and
`diagnose` commands.

## 30-second example

```python
import stanli

model = stanli.Model(stan_file="eight_schools.stan", data={"J": 8, "y": y, "sigma": s})
fit = model.sample(seed=1, chains=4, warmup=1000, samples=1000)

fit["mu"].mean()          # every draw of a column, chains concatenated
print(fit.summary())      # stansummary-compatible table
print(fit.diagnose())     # divergences, treedepth, E-BFMI, R-hat, ESS
```

Four chains run in parallel by default, each with its own RNG stream, so
parallel runs are byte-identical to sequential runs. See the
[Python](python/README.md), [R](r/README.md), and [JavaScript](js/README.md)
guides for full language examples.

## What is included

- **Inference algorithms (Python & R):** NUTS with CmdStan adaptation
  (`diag_e`, `dense_e`, or `unit_e` metric, custom initial step size and
  inverse metric, chain continuation), L-BFGS optimization, mean-field and
  full-rank ADVI, single-path Pathfinder, Laplace approximation, and
  fixed-parameter sampling.
- **Extra samplers and geometry tools:** WALNUTS, a NUTS variant that adapts
  its step size within each trajectory (R and JavaScript), and experimental
  [Laplace whitening](docs/laplace-whitening.md) for hierarchical models with
  correlated random effects (Python and R; it reads `@latent` annotations, or
  you name the latent parameters).
- **Sampling starts at once, then speeds up:** the first gradients run on a
  bytecode VM with no compile wait. Meanwhile a JIT compiles the model to
  machine code (on a spare core when one is free), and the chains switch to
  it mid-run with bit-identical finite results. Native builds use stanli's own
  C++ JIT, which emits ARM64 NEON or x86-64 SSE2, SSE4.1 or AVX2/FMA code,
  whichever the CPU supports. In browsers, Node.js, and
  webR, a WebAssembly SIMD128 JIT does the same job (in webR, Eight Schools
  gradients run 3.1x–3.9x faster than on the interpreter).
- **Within-chain parallelism without rewriting your model:** stanli splits
  heavy independent `for` loops (at least 200 us of estimated work) into
  chunks that run on several threads, with no `reduce_sum` rewrite. Explicit
  `reduce_sum` and `reduce_sum_static` work too. Draws are bit-identical for
  every thread count. In Python and R, set `threads_per_chain` above 1 to turn
  it on. In the C API and `stanli_run`, the default gives a chain spare cores
  only when the loop is measured to be slow and fewer chains than cores are
  running, capped on Linux by the CPU mask and cgroup quota; set
  `threads_per_chain = 1` or `STAN_NUM_THREADS` to opt out
  ([docs/native-reduce-sum.md](docs/native-reduce-sum.md)).
- **Optimizations that adapt to your data:** with the data already bound,
  stanli compresses sparse and 0/1 design matrices in `X * beta`, computes
  repeated predictor rows once, collapses eligible likelihoods to sufficient
  statistics, lowers small fixed-size matrix operations inline, turns scalar
  loops into vector operations, and drops constant terms under `~`. You don't
  edit your `.stan` file for any of it
  ([docs/optimizations.md](docs/optimizations.md)).
- **A standard library written in Stan:** over 100 distributions and helpers
  live as 115 readable `.stanfunctions` files in
  [runtime/stdlib/](runtime/stdlib/README.md), and three [language extensions](#stan-language-extensions)
  (`@vjp` and `@grad` custom derivatives, `@vectorize` to call scalar
  functions on containers, and `@latent` annotations) are available to your
  models too.
- **Generated quantities & Stan functions:** Every CSV column CmdStan writes
  in CmdStan order, plus calling pure Stan functions directly from Python or
  C++.
- **Ecosystem integration:** Built-in BridgeStan interface (including
  `nutpie`), ArviZ in Python, and automatic `posterior::as_draws*`,
  `bayesplot`, `loo`, `tidybayes`, `rstan`, `brms`, and `rmsb` compatibility
  in R.
- **Platforms:** Prebuilt binaries for macOS (arm64, x86_64), Linux
  (manylinux_2_28 x86_64, aarch64), and Windows x86_64, plus WebAssembly
  (browser npm package, standalone Emscripten module for Node.js, and webR).

## Stan language extensions

stanli compiles models with its own fork of `stanc3` (pinned in
[deps/pins.env](deps/pins.env)). The fork adds features that released
Stan (stanc3 2.40) does not have. A model that uses them compiles only with
stanli, not with CmdStan.

- **Declaration annotations** (from stan-dev/stanc3#1439): you can write
  `@name` before a declaration. The compiler warns about an annotation that it
  does not recognize, and it keeps annotations in the Portable MIR, so the
  runtime can read them. Today the runtime uses one: `@latent` on a parameter
  marks it as a random effect for the experimental
  [Laplace whitening](docs/laplace-whitening.md) (`stanli.laplace_whiten` in
  Python, `laplace_whiten()` in R). You must call it yourself, since the
  default sampler ignores the annotation.

  ```stan
  parameters {
    real<lower=0> sigma;
    @latent vector[J] alpha;
  }
  ```

- **Custom reverse-mode derivatives with `@vjp(g)`:** put `@vjp(g)` above a
  function `f` to make stanli use your Stan function `g` as the derivative of
  `f`, instead of differentiating the body of `f`. `g` takes the arguments of
  `f`, then its result, then the incoming adjoint. It returns the adjoint of
  each argument that is neither data nor an integer, as a tuple when there are
  several.

  ```stan
  tuple(real, real) mul_vjp(real a, real b, real y, real dy) {
    return (dy * b, dy * a);
  }
  @vjp(mul_vjp)
  real mul(real a, real b) { return a * b; }
  ```

  stanli's own stdlib uses `@vjp` for derivatives that must stay accurate (see
  [runtime/stdlib/README.md](runtime/stdlib/README.md#vjp-means-a-hand-written-derivative)).
  You can also use it on your own functions, with some limits. `f` cannot end
  in `_lp`, `_jacobian` or `_rng`. `g` must not print or raise an error.
  `reduce_sum`, `reduce_sum_static` and `map_rect` use `g` when you pass
  them `f`. A user `@vjp` function cannot be an ODE or other solver
  callback, or be called inside one, when the gradient needs the solve's
  derivative. In generated quantities, or in a solve whose inputs are all
  data, it is allowed, and the solver differentiates the body of `f`.

- **Value and gradient in one pass with `@grad(vg)`:** for a function `f`
  that returns `real`, declare `f` without a body and write one function
  `vg` that returns `f`'s value and its partial derivatives together, as a
  tuple. `vg` takes the arguments of `f`. Its tuple holds the value first,
  then the partial derivative with respect to each argument that is neither
  data nor an integer, in order; a `vector` argument gets a `vector` of
  partials. Use it when the value and the derivatives share most of their
  work, such as a series or a loop that runs until it converges: `@vjp`
  would run that loop once for the value and again in the reverse pass.

  ```stan
  tuple(real, real, real) log_series_vg(real x, real y) {
    real v = 0;
    real dx = 0;
    real dy = 0;
    int k = 0;
    real term = 1;
    while (k < 100 && abs(term) > 1e-16) {
      k += 1;
      term = (x / y)^k / k;
      v += term;
      dx += term * k / x;
      dy -= term * k / y;
    }
    return (v, dx, dy);
  }
  @grad(log_series_vg)
  real log_series(real x, real y);
  ```

  The value of `f` is the first element of `vg`'s tuple. stanli computes the
  partials only for the arguments that are parameters at a call, and none in
  generated quantities, so the work for the others is removed, loops
  included. When the adjoint that reaches `f` is 0, every argument's adjoint
  is 0, even if a partial is infinite or NaN. `vg` runs as the forward pass,
  so it may reject its arguments, but a check in work that computes only
  partials that are not needed is removed with that work. `f` can be a density (`_lpdf`, `_lpmf`),
  but it cannot end in `_lp`, `_jacobian` or `_rng`, and its arguments must
  be `int`, `real`, `vector`, `row_vector`, `matrix` or arrays of them.
  Inside a solver callback, the gradient comes from differentiating the
  value that `vg` computes, as the fork's C++ backend does everywhere.

- **Vectorized user functions with `@vectorize`:** put `@vectorize` above a
  function that takes only `int` and `real` arguments and returns `real`, and
  you can call it with containers, the way you call Stan's built-in
  functions.

  ```stan
  @vectorize
  real my_normal_lpdf(real y, real mu, real sigma) {
    if (sigma <= 0) reject("sigma must be positive, found ", sigma);
    return -0.5 * square((y - mu) / sigma) - log(sigma)
           - 0.5 * log(2 * pi());
  }
  @vectorize
  real softplus(real x) { return log1p_exp(x); }
  ```

  A density (a name that ends in `_lpdf`, `_lpmf`, `_lcdf` or `_lccdf`)
  follows the rules of the built-in densities: each argument is a scalar
  or a one-dimensional container (`vector`, `row_vector` or a
  one-dimensional array), the containers must have the same size, and the
  call returns the sum of the element calls. So `y ~ my_normal(mu, sigma)`
  works with a `vector y`. Any other function follows the rules of `exp`
  and `log`: every container argument must have the same type and size,
  and the call returns a container of that shape with the function applied
  to each element, so `softplus(x)` returns a `matrix` for a `matrix x`. A
  size mismatch raises the error that Stan's built-ins raise. `@vectorize`
  works with `@vjp` and `@grad`, which then give the derivative of each
  element call.

  stanli runs a vectorized call as one loop and does not unroll it, so a
  model with a large `N` compiles as fast as one with a small `N`. A
  statement `target += f_lpdf(...)` or `y ~ f(...)` becomes the loop that
  you would write by hand, so it runs as fast as that loop. When you
  call an `_lpdf` or `_lpmf` function with `~` or as `_lupdf`/`_lupmf`,
  stanli drops the terms of its result that are constant, as Stan does for
  its own densities. A term is dropped when it is added to the returned
  value at the top level of the function, reads no parameter (directly or
  through a condition or loop that decides its value), and comes after
  the checks. The function may return early only by a support guard such
  as `if (y < 0) return negative_infinity();`; with any other early
  return, stanli keeps every term. A function call in a dropped term still
  runs, so its error still rejects the draw; only its value is dropped,
  even when that value is infinite or NaN, as in Stan. Other user
  functions, and functions with `@vjp` or `@grad`, keep every term. CmdStan
  cannot compile a model that calls a function with containers in this
  way: the fork's C++ backend reports an error instead.

These are changes to the Stan language. Laplace whitening itself is not:
it is an extra algorithm in the stanli runtime, like the samplers and
optimizers listed above, and you can also give it the latent parameters by
name (`latent=`) without any annotation.

## Verified correctness and speed

- **Speed:** Across <!--gen:benchmark_models-->404<!--/gen--> models, the
  median gradient is <!--gen:corpus_median-->3.34x<!--/gen--> faster than
  CmdStan's ([benchmarks](docs/benchmarks.md)).
- **Model coverage:** We compare <!--gen:corpus_reference_models-->418<!--/gen-->
  models against CmdStan's recorded log densities and gradients at three
  points each. In the posteriordb subset,
  the <!--gen:corpus_verified-->118/120<!--/gen--> verified models match
  CmdStan's log density and full gradient; of those
  all <!--gen:corpus_verified_n-->118<!--/gen-->,
  exactly <!--gen:corpus_bitwise-->55<!--/gen--> are bitwise identical, and
  the worst relative deviation is <!--gen:corpus_worst-->7.1e-13<!--/gen-->
  ([every model](TESTING.md#every-model)).
- **Language & distribution coverage:** We test stanc3's own language suite
  ([tests/stanc3_good/README.md](tests/stanc3_good/README.md)), all
  of the <!--gen:lang_verified-->14/14<!--/gen--> regression models
  ([tests/regressions/README.md](tests/regressions/README.md)), 73/73
  densities, and 108/108 CDF/LCDF/LCCDF functions (name metric: zero
  unexpected unsupported signatures; [docs/coverage.md](docs/coverage.md)).
- **Testing & install size:** See [TESTING.md](TESTING.md) for the full
  verification contract and [docs/install-size.md](docs/install-size.md) for
  the ~11 MB wheel / ~30 MB shared library breakdown.

## How it works

- **StanLIR (one core IR):** embedded `stanc3` lowers your model into a typed,
  staged IR (`Data` vs. `Gradient`), folds data-only work and loop tables at
  load time, differentiates statically into a Joint `FwdBwd` program, and
  outlines eligible heavy loops for deterministic within-chain parallelism
  (`OP_PAR_FOR`).
- **Flat register/slot machine (`IrFrame` + `VmFunc`):** every leapfrog step
  runs over preallocated value and adjoint slots (with high-water tape storage
  that grows only if needed, zero allocation in steady state). Before native
  code is ready—and on W^X-restricted or JIT-disabled paths—a flat pre-decoded
  bytecode VM (`VmFunc`, compiled lazily on first evaluation) executes
  immediately with no C++ compilation wait and serves as a reference oracle.
- **Two JITs that need no C++ compiler:** a **native JIT**, written in
  C++17 and built into stanli, compiles
  programs in the background when worker cores are free, or inline when chains
  occupy all cores (queuing heavy or dynamic-loop programs on the first
  evaluation, and short programs after 16 runs), with bit-identical handoff on
  finite values (NaNs compared by class), 64-lane SIMD register fusion, and native
  `BLOCK_*` transcendentals; in SIMD128-capable browsers and Node.js, a
  zero-dependency **WASM SIMD128 JIT** compiles StanLIR-Core directly into
  WebAssembly sharing linear memory zero-copy, in the browser build and in
  the webR runtime alike.
- **Stan-Math-in-Stan (`runtime/stdlib/` + `@vjp`):** over 100 distributions
  and helpers (115 `.stanfunctions` files) are written in ordinary readable
  Stan (getting staging, automatic `propto` pruning, SIMD, and JIT compilation
  for free) on top of pure-double BLAS/LAPACK primitives (with Apple Accelerate
  enabled by default on Apple silicon for selected dense kernels).

Read [docs/how-it-works.md](docs/how-it-works.md) for the full architectural
story or [docs/lowering-walkthrough.md](docs/lowering-walkthrough.md) to trace
three models step by step.

## Documentation

Browse the full map in [docs/README.md](docs/README.md).

- **User guides:** [Python](python/README.md), [R](r/README.md),
  [JavaScript](js/README.md), [Command line](docs/cli.md),
  [Coming from cmdstanr](docs/from-cmdstanr.md),
  [Teaching with stanli](docs/teaching.md),
  [Within-chain `reduce_sum`](docs/native-reduce-sum.md)
- **Reference & benchmarks:** [TESTING.md](TESTING.md),
  [Distribution coverage](docs/coverage.md),
  [Benchmarks](docs/benchmarks.md),
  [WASM & interpreter benchmarks](docs/interpreter-wasm-benchmarks.md),
  [`lp__` and dropped constants](docs/lp-constant.md)
- **Architecture & contributing:** [How it works](docs/how-it-works.md),
  [Optimization passes](docs/optimizations.md),
  [Lowering walkthrough](docs/lowering-walkthrough.md),
  [Hacking on stanli](docs/hacking.md), [Releasing](RELEASING.md)
