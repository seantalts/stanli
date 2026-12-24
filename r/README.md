# stanli for R

Compile and sample Stan models in R with no C++ toolchain.

## Install

```r
# Prebuilt binaries from R-universe (recommended)
install.packages(
  "stanli",
  repos = c("https://seantalts.r-universe.dev", "https://cloud.r-project.org")
)
```

No second install step is needed. Prebuilt R-universe binaries (and the CRAN
source package) compile the StanLIR runtime directly into the package—including
the native `veclift` JIT on ARM64 and x86-64 (the direct IR walker runs on
other CPUs) and the bundled JavaScript `stanc3` compiler through `QuickJSR` or
`V8`—so models compile and sample completely offline out of the box.

### Updating

Re-run the same `install.packages(...)` command above.

### Optional standalone runtime

`stanli::stanli_install()` is optional for R-universe and CRAN installs. It
downloads the standalone prebuilt runtime (7.2–8.8 MB compressed, ~17.1–22.4 MB
unpacked; see [install size](https://github.com/seantalts/stanli/blob/main/docs/install-size.md))
into `tools::R_user_dir("stanli", "cache")`, which embeds the native `stanc3`
compiler, uses Apple Accelerate BLAS on Apple silicon Macs, and provides a
shared library for BridgeStan clients (`bridgestan_data()`).
`stanli_runtime_info()` reports which runtime a session is using, and
`STANLI_RUNTIME` points at a locally built library.

To track unreleased changes from `main`, install the prebuilt binary from
R-universe (`https://seantalts.r-universe.dev`) using the `install.packages(...)`
command above. To install a release from GitHub without compiling C++:

```r
# Latest release from GitHub
remotes::install_github("seantalts/stanli@*release", subdir = "r")
stanli::stanli_install()
```

## Highlights

- **No compile wait:** sampling starts at once on a direct IR walker, and
  chains switch mid-run to native machine code once the JIT has compiled it,
  with bit-identical finite results. In webR, a WebAssembly SIMD128 JIT does
  the same job.
- **Parallel loops without `reduce_sum`:** with `threads_per_chain > 1`,
  heavy independent `for` loops run on several threads per chain; draws are
  bit-identical across `"auto"` and every count above 1 (`threads_per_chain = 1`
  skips outlining and matches to floating-point tolerance)
  ([within-chain parallelism](#within-chain-parallelism)).
- **Optimizations that adapt to your data:** sparse and 0/1 design matrices,
  repeated rows, sufficient statistics, and constant terms under `~` are
  handled automatically, with no edits to your `.stan` file
  ([optimization passes](https://github.com/seantalts/stanli/blob/main/docs/optimizations.md)).
- **More than NUTS:** WALNUTS, L-BFGS, ADVI, Pathfinder, Laplace, chain
  continuation with `sample_more()`, BridgeStan export via `bridgestan_data()`,
  and experimental [Laplace whitening](#bridgestan-and-laplace-whitening).
- **Works with the R Stan ecosystem:** `posterior`, `bayesplot`, `loo`,
  `tidybayes`, and adapters for `rstan`, `brms`, `rmsb`, and `cmdstanr` code
  ([adapters](#fit-adapters)).
- **A standard library written in Stan:** distributions live in readable
  `.stanfunctions` files (<!--gen:stdlib_files-->131<!--/gen--> files), and models can use the `@vjp`, `@grad`,
  and `@vectorize`
  [language extensions](https://github.com/seantalts/stanli/blob/main/docs/language-extensions.md) (plus upstream `stanc3`
  declaration annotations such as `@latent`).

## Quick start

```r
library(stanli)

m <- stanli_model(file = "eight_schools.stan", data = list(J = 8L, y = y, sigma = s))
fit <- sample_model(m, chains = 4, seed = 1)

summary(fit)                     # mean, MCSE, sd, quantiles, bulk/tail ESS, R-hat
stanli_diagnose(fit)             # divergences, treedepth, E-BFMI, R-hat, ESS
posterior::as_draws_array(fit)   # works regardless of package load order
```

Pass `code =` instead of `file =` to compile from a string. For `#include`
directives, pass `include_paths = c("shared", "vendor/stan")` (also supported
by `cstan_model()`).

## Numerical Stability & Downstream Testing Contract

stanli guarantees **distributional correctness** and **mathematical accuracy
within documented tolerances**. It does **not** guarantee bit-exact draws,
sampler trajectories or rounding of single values across stanli versions,
compilers, operating systems or CPUs. A release may reorder sums, change the
width of SIMD vectors, let the compiler fuse a multiply and an add (FMA), or
rewrite a kernel. Each of these changes the last bits of a log density, and
under NUTS that changes every later draw, though not their distribution.
The bit-for-bit claims elsewhere in this README, such as a seed giving the
same draws, hold within one installation (the same stanli version, runtime
build and machine), not across upgrades.

Downstream packages, including CRAN packages, that test numeric output from
stanli **must** use stanli's test helpers or strictly looser tolerances.
Tests that assert tighter tolerances or compare draws with a stored snapshot
are **unsupported** and may break with any stanli release. The helpers need
no extra dependencies; the `expect_stanli_*()` forms need `testthat`, which
your package already has in `Suggests`.

```r
test_that("the model recovers its parameters", {
  skip_on_cran()                            # MCMC fits are slow
  fit <- sample_model(m, seed = 1, refresh = 0)
  expect_stanli_fit_ok(fit)                 # R-hat, ESS, divergences, finite draws
  expect_stanli_draws_close(fit, c(mu = 1, sigma = 2))  # within z * MCSE
})

test_that("the log density matches the closed form", {
  lg <- log_prob_grad(m, q)
  expect_stanli_log_prob_close(lg$lp, closed_form_lp(q))  # abs 1e-6, rel 1e-5
})
```

Each `expect_stanli_*()` has a `stanli_check_*()` form that returns `TRUE` or
`FALSE`, with the reason and a table of every value in its attributes, for use
without `testthat` or in `stopifnot()`. Read results through `summary()`,
`stanli_diagnose()` and the `posterior::as_draws_*()` methods rather than the
fields of a fit object. See `?stanli_testing` for the full contract and the
tolerances that each helper uses.

## Sampling and diagnostics

Four chains run in parallel by default, each with its own RNG stream so
parallel runs match sequential runs bit for bit. When `seed = NULL` (the
default across all inference functions), `stanli` draws a seed from R's
`.Random.seed`, so `set.seed()` controls reproducibility as expected in R.

Progress and timing print in CmdStan format every `refresh` iterations
(`refresh = 0` turns off progress, timing, and warnings; `show_messages = FALSE`
also drops rejected-proposal notices and model `print()` output). Ctrl-C (or
RStudio's Stop button) stops every chain cleanly after its current transition.

- **Draw filtering (`pars`, `include`):** Pass `pars = c("mu", "tau")` (or
  `pars = "big_gq", include = FALSE`) to `sample_model()` to filter columns
  *before* allocation, avoiding memory overhead on wide models.
- **Fast native diagnostics:** `summary(fit)` and `stanli_diagnose(fit)` run
  in native C++ using Stan's own estimators (rank-normalized split R-hat,
  bulk/tail ESS, MCSE, E-BFMI) and stay fast even on wide fits with thousands
  of parameters.
- **Starting values:** `init` takes an unconstrained vector or a
  chains-by-parameters matrix; `unconstrain(m, list(mu = 0.5, sigma = 1.2))`
  converts constrained values, and `init_radius = 0` starts at the origin.

### Metric, step size, and continuing chains

`metric` accepts `"diag_e"` (default), `"dense_e"`, or `"unit_e"`. Pass
`inv_metric`, `step_size`, `adapt_engaged = FALSE`, or `adapt_metric = FALSE`
to control adaptation, or reuse adapted settings from a pilot run:

```r
pilot <- sample_model(m, seed = 1, metric = "dense_e")
fit <- sample_model(
  m, seed = 2, metric = "dense_e", warmup = 0, adapt_engaged = FALSE,
  inv_metric = pilot$inv_metric, step_size = mean(pilot$step_size)
)
```

Continue existing chains without new warmup (bit-identical to requesting all
draws in one call):

```r
fit <- sample_model(m, seed = 1, samples = 1000)
fit <- sample_more(fit, samples = 1000)   # 2000 draws per chain
```

### Within-chain parallelism

Build the model with `stanli_model(..., threads_per_chain = 4)` (or pass
`threads_per_chain = 4` to `cstan_model(code)$sample()`) to
parallelize eligible `reduce_sum` calls and heavy independent `for` loops (at
least 200 us of estimated work), which stanli splits into chunks without a
`reduce_sum` rewrite. Draws are bit-identical across `"auto"` and every
`threads_per_chain > 1` (pinning `1` skips outlining and matches to
floating-point tolerance, though chaotic NUTS trajectories can diverge). Check
`fit$model$reduce_sum_count` and `fit$model$reduce_sum_fallbacks` for the
`reduce_sum` calls; see
[within-chain parallelism](https://github.com/seantalts/stanli/blob/main/docs/within-chain-parallelism.md).

## Ecosystem integration

`stanli` integrates directly with the R Stan ecosystem without requiring C++
compilation:

- **`posterior`:** All `posterior::as_draws*()` S3 methods (`as_draws`,
  `as_draws_array`, `as_draws_df`, `as_draws_matrix`, `as_draws_list`,
  `as_draws_rvars`) are registered automatically via `NAMESPACE`, regardless
  of package load order, without masking `posterior` generics.
- **`bayesplot`, `loo`, `tidybayes`:** `bayesplot::nuts_params(fit)`,
  `bayesplot::log_posterior(fit)`, `bayesplot::rhat(fit)`,
  `bayesplot::neff_ratio(fit)`, `tidybayes::spread_draws(fit, ...)`,
  `rstantools::log_lik(fit)`, and `loo::loo(fit)` (when `log_lik` is in
  `generated quantities`) work directly on a `stanli_fit` without masking
  `rstantools::log_lik()`.
- **Coming from `cmdstanr` or teaching (`brms`, `rmsb`, `rethinking`):** See
  [Coming from cmdstanr](https://github.com/seantalts/stanli/blob/main/docs/from-cmdstanr.md) and
  [Teaching with stanli](https://github.com/seantalts/stanli/blob/main/docs/teaching.md).

## Other algorithms

All Stan inference algorithms run on the same compiled `stanli_model`:

```r
op <- optimize_model(m)                              # L-BFGS MLE (jacobian = FALSE)
vi <- variational_model(m, algorithm = "meanfield")  # ADVI ("meanfield" or "fullrank")
pf <- pathfinder_model(m)                            # single-path Pathfinder
la <- laplace_model(m)                               # Laplace approx (jacobian = TRUE)
gq <- sample_model(m, fixed_param = TRUE)            # fixed-parameter / GQ draws
fit <- sample_model(m, pathfinder_init = list())     # NUTS started from Pathfinder
```

- `optimize_model()` defaults to `jacobian = FALSE` (penalized maximum
  likelihood, matching `cmdstanr` v1.0); pass `jacobian = TRUE` for the
  unconstrained posterior mode, and pass `op$unconstrained` to
  `sample_model(init = )` to start NUTS at the mode.
- `variational_model()`, `pathfinder_model()`, and `laplace_model()` return a
  one-chain `stanli_fit` (`summary()`, `posterior::as_draws_array()`, and
  `as_stanfit()` all work), with `lp__` and `lp_approx__` in `fit$sampler`.
- **WALNUTS:** `sample_walnuts(m, chains = 4, max_error = 0.5)` runs NUTS with
  within-trajectory step-size adaptation
  ([arXiv:2506.18746](https://arxiv.org/abs/2506.18746)), built into the
  runtime.

## BridgeStan and Laplace whitening

`stanli` implements the BridgeStan C interface, so external samplers (such as
`nutpieR`) can drive any `stanli_model` via `stanli_runtime_info()$path` and
`bridgestan_data(m)`.

```r
# Use the standalone runtime with any BridgeStan client
lib <- stanli_runtime_info()$path
data_json <- bridgestan_data(m)
```

For hierarchical models with correlated random effects, the experimental
internal helpers `stanli:::laplace_whiten(m, latent = "a")` (requires `Matrix`)
and `stanli:::whiten(...)` reparameterize random effects around a Laplace mode
([Laplace whitening](https://github.com/seantalts/stanli/blob/main/docs/laplace-whitening.md)).
`bridgestan_data(stanli:::whiten(...))` preserves the whitening transform, so
BridgeStan clients see the whitened parameter space.

<a id="fit-adapters"></a>

## RStan and CmdStanR adapters

Three adapters let existing `rstan`, `brms`, `rmsb`, or `cmdstanr` code work
with `stanli` fits:

| Adapter | Returns | Notes |
| --- | --- | --- |
| `as_stanfit(fit)` | S4 subclass of `rstan::stanfit` with live `log_prob()`, `grad_log_prob()`, `constrain_pars()`, `unconstrain_pars()` | Loads `rstan` only on conversion; supports `loo::loo_moment_match(sf, cores = 1)` and ShinyStan. Pass `plain = TRUE` if code checks `class(x) == "stanfit"`. |
| `as_stanmodel(code)` | Wraps Stan code so `rstan::sampling()`, `rstan::vb()`, and `rstan::optimizing()` run on `stanli` | Works for `rstan`, `brms`, and `rmsb` workflows without C++ compilation. |
| `as_cstanfit(fit)`, `cstan_model(code)$sample()` | `CmdStanMCMC`-style `$draws()`, `$summary()`, `$sampler_diagnostics()`, `$metadata()`, `$inv_metric()`, `$time()`, `$loo()` | Drop-in for most `cmdstanr` sampling calls (in-memory, no CSV files). |

<a id="rstan-style-code"></a>

To run `rstan`-style code without compiling C++, wrap the Stan source with
`as_stanmodel()` and pass it to `rstan::sampling()`:

```r
sm <- stanli::as_stanmodel(code)
sf <- rstan::sampling(sm, data = data, chains = 4, seed = 1)
```

<a id="as_stanfit"></a>

`saveRDS()` saves the draws of an `as_stanfit()` object but not the native
model pointer; after `readRDS()`, rebuild the model and reattach it with
`as_stanfit(saved, model = m)` if you need live density or transform methods.

When writing parity tests comparing `rstan::log_prob()` against `rstan` or
`cmdstanr`, compare `log_prob()` up to an additive constant for models using
`~` (while comparing `grad_log_prob()` directly), and check an
arbitrary-precision reference if an extreme tail value disagrees — see
[Comparing `lp__` & accuracy against CmdStan](../docs/lp-constant.md).

## API reference

```r
stanli_install(); stanli_available(); stanli_runtime_info()

m <- stanli_model(file = NULL, code = NULL, data = NULL, mir = NULL,
                  seed = NULL, threads_per_chain = 1, include_paths = NULL,
                  parallel_blas = FALSE)
stanli_check_syntax(code, include_paths = NULL)
log_prob_grad(m, q); log_prob_hessian(m, q); log_prob_batch(m, q)
parameter_names(m)
unconstrain(m, values)

fit <- sample_model(
  m, chains = 4, seed = NULL, warmup = 1000, samples = 1000, thin = 1,
  delta = 0.8, max_depth = 10, save_warmup = FALSE, init = NULL,
  init_radius = 2, pathfinder_init = NULL, parallel_chains = NULL,
  refresh = 100, fixed_param = FALSE, metric = "diag_e", inv_metric = NULL,
  step_size = NULL, adapt_engaged = NULL, adapt_metric = TRUE,
  chain_id = 1L, show_messages = TRUE, pars = NULL, include = TRUE
)
sample_more(fit, samples = 1000, refresh = 100, parallel_chains = NULL,
            show_messages = TRUE)

optimize_model(m, seed = NULL, iter = 2000, init = NULL, init_radius = 2,
               jacobian = FALSE)
variational_model(m, algorithm = "meanfield", seed = NULL, iter = 10000,
                  draws = 1000, ...)
pathfinder_model(m, seed = NULL, num_paths = 1, draws = 1000, ...)
laplace_model(m, seed = NULL, draws = 1000, mode = NULL, jacobian = TRUE, ...)
sample_walnuts(m, chains = 4, seed = NULL, warmup = 1000, samples = 1000,
               max_error = 0.5, ...)

bridgestan_data(m)

summary(fit); stanli_diagnose(fit); rstantools::log_lik(fit)

# Downstream tests (see ?stanli_testing); each expect_*() has a stanli_check_*()
expect_stanli_fit_ok(fit, max_rhat = 1.05, min_ess = 100,
                     max_divergences = 0, variables = NULL)
expect_stanli_draws_close(fit, expected, variables = NULL, z = 4.5,
                          abs_tol = 1e-3, rel_tol = 1e-2)
expect_stanli_log_prob_close(actual, expected, abs_tol = 1e-6, rel_tol = 1e-5)
posterior::as_draws_array(fit, include_sampler = FALSE, inc_warmup = FALSE)
as_stanfit(fit, plain = FALSE); as_cstanfit(fit)
as_stanmodel(code, model_name = NULL, include_paths = NULL)
cstan_model(model_code, include_paths = NULL)
```

Run `?sample_model` (or any function's help page) for full argument details.

<a id="limits"></a>

## Platforms and limits

- **Platforms:** Prebuilt R-universe binaries and runtimes for macOS (arm64,
  x86_64), Windows x86_64, and Linux (x86_64, arm64; see
  [Teaching](https://github.com/seantalts/stanli/blob/main/docs/teaching.md#linux-labs)), plus **webR** in the browser
  (running the WebAssembly SIMD128 JIT, or the StanLIR direct IR walker
  when the page's Content-Security-Policy blocks `eval()`). Native
  runtimes embed `stanc3` in-process; source builds without an embedded
  compiler use the bundled `stanc.js` via V8 / QuickJSR.
- **Multi-path Pathfinder:** `num_paths > 1` is an error because Stan 2.40's
  multi-path service reads past an array bound while resampling.
- **Ahead-of-time R packages:** Packages that ship precompiled C++ models
  (such as `rstanarm`, `RBesT`, `prophet`) do not call `rstan::sampling()` on
  Stan code and are not intercepted by `as_stanmodel()`.
- **Standalone generated quantities & CSV files:** Standalone GQ over an
  earlier fit is not yet available, and draws are kept in memory rather than
  written to per-chain CSV files.

See [docs/how-it-works.md](https://github.com/seantalts/stanli/blob/main/docs/how-it-works.md),
[TESTING.md](https://github.com/seantalts/stanli/blob/main/TESTING.md), and [docs/benchmarks.md](https://github.com/seantalts/stanli/blob/main/docs/benchmarks.md)
for architecture, verification, and speed numbers.

## Bundled compiler

`inst/js/stanc.js` is the `stanc3` Stan compiler, built from its OCaml source
with `js_of_ocaml` (the browser-compiler CI job, using this repository's
`compiler/js` wrapper). `inst/js/stanc.js.src` records the `stanc3` source
repository and revision, the SHA-256 of the `compiler/js` and `compiler/ocaml`
producer inputs, the OCaml, dune and `js_of_ocaml` versions that built it, and
the SHA-256 of the file, which `tools/check_bundled_stanc_js.sh` checks.
