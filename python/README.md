# stanli

**The Stan Language Interpreter.** Compile and sample Stan models in Python
with no C++ toolchain on your machine.

[![PyPI](https://img.shields.io/pypi/v/stanli.svg)](https://pypi.org/project/stanli/)
[![Python](https://img.shields.io/pypi/pyversions/stanli.svg)](https://pypi.org/project/stanli/)
[![License](https://img.shields.io/pypi/l/stanli.svg)](https://github.com/seantalts/stanli/blob/main/LICENSE)
[![wheels](https://github.com/seantalts/stanli/actions/workflows/wheels.yml/badge.svg)](https://github.com/seantalts/stanli/actions/workflows/wheels.yml)

## Install

```console
pip install stanli
```

That is the entire install. The wheel (~11 MB; stripped runtime library is
18.4 MB on macOS / 24.2 MB on Linux, see
[install size](https://github.com/seantalts/stanli/blob/main/docs/install-size.md))
depends only on `numpy>=1.22` and bundles the embedded `stanc3` compiler, Stan
Math, and the StanLIR runtime with a native JIT that compiles in the background
(plus Apple Accelerate BLAS on macOS). No C++ compiler, no `make`, and no
CmdStan checkout required.

### Updating

```console
pip install -U stanli     # or: uv tool upgrade stanli
```

## Highlights

- **No compile wait:** sampling starts at once on a direct IR walker, and
  chains switch mid-run to native machine code once the JIT has compiled it,
  with bit-identical finite results.
- **Parallel loops without `reduce_sum`:** with `threads_per_chain > 1`,
  heavy independent `for` loops run on several threads per chain; draws are
  bit-identical across `"auto"` and every count above 1 (`threads_per_chain=1`
  skips outlining and matches to floating-point tolerance)
  ([within-chain parallelism](https://github.com/seantalts/stanli/blob/main/python/README.md#within-chain-parallelism)).
- **Optimizations that adapt to your data:** sparse and 0/1 design matrices,
  repeated rows, sufficient statistics, and constant terms under `~` are
  handled automatically, with no edits to your `.stan` file
  ([optimization passes](https://github.com/seantalts/stanli/blob/main/docs/optimizations.md)).
- **More than NUTS:** L-BFGS, ADVI, Pathfinder, Laplace, chain continuation,
  experimental [Laplace whitening](https://github.com/seantalts/stanli/blob/main/python/README.md#bridgestan-and-laplace-whitening), and a
  BridgeStan interface for samplers such as `nutpie`.
- **A standard library written in Stan:** distributions live in readable
  `.stanfunctions` files (<!--gen:stdlib_files-->131<!--/gen--> files), and models can use the `@vjp`, `@grad`,
  and `@vectorize`
  [language extensions](https://github.com/seantalts/stanli/blob/main/docs/language-extensions.md)
  (plus upstream `stanc3` declaration annotations such as `@latent`).

## Quick start

```python
import stanli

model = stanli.Model(stan_file="eight_schools.stan", data="data.json")
fit = model.sample(seed=1, chains=4, warmup=1000, samples=1000)

fit["mu"].mean()        # every draw of a column, chains concatenated
fit.draws("mu")         # (chains, draws), e.g. for a trace plot
print(fit.summary())    # stansummary-compatible table
print(fit.diagnose())   # divergences, treedepth, E-BFMI, R-hat, ESS
```

Pass `stan_code=` instead of `stan_file=` to compile from a string. `data`
accepts a JSON path or a `dict` of Python scalars, lists, and NumPy arrays.

For Stan `#include` directives, `stanli` searches `include_paths` in order,
then the directory of `stan_file` (or the current directory for `stan_code`):

```python
model = stanli.Model(
    stan_file="models/model.stan",
    data="data.json",
    include_paths=["shared", "vendor/stan"],
)
```

## Sampling and diagnostics

Four chains run in parallel by default (`seed=None` draws a fresh seed). Each
chain has its own executor and RNG stream, so parallel runs are byte-identical
to sequential runs. Sampling starts immediately in the StanLIR interpreter
while the JIT compiles hot programs to machine code in the
background.

Progress and per-chain timing print in CmdStan format every `refresh`
iterations (`refresh=0` silences progress, timing, and end-of-run warnings;
`show_messages=False` also drops sampler notices and model `print()` output).
Output goes to `sys.stdout` (notebook- and `redirect_stdout`-friendly), and
Ctrl-C cleanly stops all chains after their current transition.

`fit.summary()` computes rank-normalized split R-hat, bulk/tail ESS (Vehtari
et al. 2021), and MCSE using Stan's own estimators. `fit.diagnose()` checks
divergences, max treedepth, E-BFMI, R-hat, and ESS. Per-chain arrays are
available via `fit.divergences`, `fit.max_treedepth_hits`, `fit.stepsize`, and
`fit.ebfmi()`, and `fit.to_arviz()` returns an ArviZ `InferenceData` with
sampler statistics attached.

### Metric, step size, and continuing chains

`metric` accepts `"diag_e"` (default), `"dense_e"`, or `"unit_e"`. Pass
`inv_metric`, `step_size`, `adapt_engaged=False`, or `adapt_metric=False` to
control adaptation, or reuse adapted settings from a pilot fit:

```python
pilot = model.sample(seed=1, metric="dense_e")
fit = model.sample(
    seed=2, metric="dense_e", warmup=0, adapt_engaged=False,
    inv_metric=pilot.inv_metric, step_size=float(pilot.step_size.mean()),
)
```

To draw more samples from existing chains without new warmup (keeping each
chain's step size, metric, and RNG stream bit-for-bit):

```python
fit = model.sample(seed=1, samples=1000)
fit = model.sample(continue_from=fit, samples=1000)   # 2000 draws per chain
```

### Within-chain parallelism

Set `threads_per_chain` when constructing `Model` to give each chain several
threads. They run explicit `reduce_sum` and `reduce_sum_static` calls, and
also heavy independent `for` loops (at least 200 us of estimated work) that
stanli splits into chunks on its own, so you don't need to rewrite the model.
Draws are bit-identical across `"auto"` and every `threads_per_chain > 1`
(pinning `1` skips outlining and matches to floating-point tolerance, though
chaotic NUTS trajectories can diverge).

```python
model = stanli.Model(stan_file="model.stan", data="data.json", threads_per_chain=4)
fit = model.sample(parallel_chains=2)
```

With `threads_per_chain="auto"` (or 0), each `sample()` call decides
whether a chain gets spare cores: only for long outlined loops, and only when
the build has threads, `STAN_NUM_THREADS` is not set, and the chains running
at once are fewer than the performance cores. The default,
1, keeps every chain on one thread.

`model.reduce_sum_count` and `model.reduce_sum_fallbacks` report which
`reduce_sum` calls were parallelized. See
[within-chain parallelism](https://github.com/seantalts/stanli/blob/main/docs/within-chain-parallelism.md).

## Other algorithms

All six Stan inference methods are available directly on `Model`, each
defaulting to `seed=None`:

```python
opt = model.optimize(seed=1)                           # L-BFGS MLE (jacobian=False)
fp  = model.fixed_param(chains=4, samples=1000)        # fixed-parameter / GQ draws
la  = model.laplace(draws=1000)                        # Laplace approx (jacobian=True)
pf  = model.pathfinder(draws=1000)                     # single-path Pathfinder
vi  = model.variational(algorithm="meanfield")         # ADVI ("meanfield" or "fullrank")
fit = model.sample(pathfinder_init={})                 # NUTS started from Pathfinder
```

- **`optimize()`** defaults to `jacobian=False` (penalized maximum likelihood,
  matching CmdStan and CmdStanPy); pass `jacobian=True` for the unconstrained
  posterior mode. Pass `opt.unconstrained` to `model.sample(inits=...)` to
  start NUTS at the mode.
- **`laplace()`** defaults to `jacobian=True` and attaches the unconstrained
  mode as `la.mode`. **`variational()`** attaches the variational mean per
  column as `vi.mean`. Passing `calculate_lp=False` to `laplace()` or
  `pathfinder()` skips target log-density evaluation (keeping `lp_approx__`).
- **`fixed_param()`** (or `sample(fixed_param=True)`) evaluates generated
  quantities without moving parameters.
- **`pathfinder_init`** runs single-path Pathfinder under the same seed to
  initialize NUTS (`{}` uses CmdStan defaults; options are `num_iterations`,
  `num_elbo_draws`, `history_size`, and `init_radius`).

## BridgeStan and Laplace whitening

Every `Model` exposes the runtime's BridgeStan interface so external samplers
like `nutpie` can drive Stanli models directly:

```python
bs = model.bridgestan_model()                          # for the bridgestan package
lib, data_json = stanli.runtime_path(), model.bridgestan_data()
```

Models built from an in-memory dict or JSON string drop the serialized dataset
after construction when transformed data does not use an RNG; pass `data=...`
to `model.bridgestan_data(data=...)` or `model.bridgestan_model(data=...)` in
that case.

For hierarchical models with correlated random effects, `model.whiten(...)`
and the experimental `stanli.laplace_whiten(model, latent=...)` reparameterize
latent variables around a Laplace mode
([Laplace whitening](https://github.com/seantalts/stanli/blob/main/docs/laplace-whitening.md)).
Calling `whitened_model.bridgestan_data()` preserves the whitening transform
so BridgeStan clients sample in the whitened space.

## Calling pure Stan functions

`stanli.Function` calls a pure, value-returning Stan user-defined function
without building a model:

```python
source = """
functions {
  vector affine(vector x, real a, real b) { return a * x + b; }
}
model {}
"""
affine = stanli.Function("affine", stan_code=source)
affine(x=[1, 2, 4], a=2.5, b=-1)  # array([1.5, 4.0, 9.0])
```

Use `stan_file=` or `mir=stanli.stan_to_mir(source)` to reuse a compilation.
Scalars return as `float` or `int`; vectors, matrices, and arrays return as
NumPy arrays with their declared shape.

## API reference

```python
import stanli

model = stanli.Model(
    stan_file=None, data=None, stan_code=None, mir=None, seed=None,
    threads_per_chain=1, include_paths=None, parallel_blas=False,
)

model.n_unconstrained                         # length of unconstrained vector
model.constrained_names                       # ['mu', 'tau', 'theta[1]', ...]
model.unconstrain({"mu": 0.0, "tau": 1.0, "theta": [0.0] * 8})  # full constrained dict -> q
lp, grad = model.log_prob_grad(q)             # log density and gradient at q
lp, grad, hess = model.log_prob_hessian(q)    # and (n, n) Hessian at q

fit = model.sample(
    chains=4, seed=None, warmup=1000, samples=1000, delta=0.8, max_depth=10,
    thin=1, save_warmup=False, inits=None, init_radius=2.0,
    pathfinder_init=None, parallel_chains=None, refresh=100,
    show_messages=True, metric="diag_e", inv_metric=None, step_size=None,
    adapt_engaged=None, adapt_metric=True, continue_from=None,
    fixed_param=False, chain_id=1,
)
fit["theta"]          # (chains*draws, 8), declared shape
fit["theta[1]"]       # one column, chains concatenated
fit["lp__"]           # sampler columns by name
fit.summary(); fit.diagnose(); fit.to_arviz()

opt = model.optimize(seed=None, iter=2000, jacobian=False, init=None,
                     init_radius=2.0, show_messages=True)
fp  = model.fixed_param(chains=4, seed=None, samples=1000, thin=1, inits=None,
                        init_radius=2.0, chain_id=1, refresh=0, show_messages=True)
la  = model.laplace(seed=None, draws=1000, mode=None, jacobian=True, iter=2000,
                    init=None, init_radius=2.0, calculate_lp=True, refresh=0,
                    show_messages=True)
pf  = model.pathfinder(seed=None, num_paths=1, draws=1000, calculate_lp=True,
                       init=None, init_radius=2.0, chain_id=1, refresh=0,
                       show_messages=True)
vi  = model.variational(algorithm="meanfield", seed=None, iter=10000, draws=1000,
                        init=None, init_radius=2.0, chain_id=1, refresh=0,
                        show_messages=True)

w   = model.whiten(q_hat, perm, L, lowrank=None)
bs  = model.bridgestan_model()                         # pass data=... if built from a dict
lib, text = stanli.runtime_path(), model.bridgestan_data()
fn  = stanli.Function("name", stan_file="functions.stan")
mir = stanli.stan_to_mir(src, include_paths=None)
model.close()        # free the native model now; with Model(...) as m: does it too
```

`inits` are on the unconstrained scale (one vector for all chains, or one row
per chain); pass constrained values through `model.unconstrain()` first, or
use `init_radius=0` for CmdStan's `init=0`.

## Platforms and limits

- **Platforms:** Prebuilt wheels for macOS (arm64, x86_64), Linux
  (`manylinux_2_28` x86_64 and aarch64), and Windows x86_64. Every wheel
  embeds the Stan compiler in-process (no helper executable).
- **Multi-path Pathfinder:** `num_paths > 1` is not available because Stan
  2.40's multi-path service reads past an array bound while resampling; use
  `num_paths=1`.
- **Standalone generated quantities:** Not yet available over an earlier
  fit's draws.
- **fork():** `Model` and `Function` handles are bound to the process that
  created them. After `os.fork()`, native calls on an inherited handle in the
  child process raise `RuntimeError`, while `close()` and garbage collection
  return without freeing the parent's native handle. Build a fresh `Model` or
  `Function` in the child (for example from a fork-safe `stan_to_mir()`
  string), or use the `"spawn"` start method of `multiprocessing`. A child
  that forks from inside a callback, such as progress output, must leave with
  `os._exit()` or `exec()`. Other platforms, macOS among them, do not promise
  that native code works after `fork()`, and the native runtime's own shared
  locks are not reset across `fork()`.
- **Jacobian toggle:** The first `optimize(jacobian=False)` call compiles a
  second log-density program without Jacobian terms.

## More

- How it works: [docs/how-it-works.md](https://github.com/seantalts/stanli/blob/main/docs/how-it-works.md)
- Correctness: verified on <!--gen:corpus_verified_of-->118 of 120<!--/gen-->
  posteriordb models against CmdStan's log density and full gradient;
  of these, <!--gen:corpus_bitwise-->55<!--/gen--> match bitwise and the
  worst relative error is <!--gen:corpus_worst-->7.1e-13<!--/gen-->
  ([TESTING.md](https://github.com/seantalts/stanli/blob/main/TESTING.md)).
- Speed: across <!--gen:benchmark_models-->404<!--/gen--> models, the median
  gradient is <!--gen:corpus_median-->3.91x<!--/gen--> faster than CmdStan's
  ([benchmarks](https://github.com/seantalts/stanli/blob/main/docs/benchmarks.md)).
- Source and issues: [github.com/seantalts/stanli](https://github.com/seantalts/stanli) (BSD-3-Clause).
