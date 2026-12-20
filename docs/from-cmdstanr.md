# Coming from cmdstanr

stanli uses ordinary R functions and lists rather than R6 objects. You supply
the data when creating the model, then pass that model to sampling or
approximation functions. These examples assume `library(stanli)` and the
optional workflow packages (`posterior`, `bayesplot`, `loo`, `tidybayes`) are
installed.

## 5-line before / after

```r
# cmdstanr                                 # stanli
m <- cmdstan_model("model.stan")           m <- stanli_model("model.stan", data = data)
fit <- m$sample(data = data, chains = 4)   fit <- sample_model(m, chains = 4)
fit$summary()                              summary(fit)
fit$draws()                                posterior::as_draws(fit)
fit$cmdstan_diagnose()                     stanli_diagnose(fit)
```

## Quick reference

| Task | cmdstanr | stanli |
|---|---|---|
| Compile / load model | `cmdstan_model("model.stan")` | `stanli_model("model.stan", data = data)` |
| Sample with NUTS | `m$sample(data = data)` | `sample_model(m)` |
| Extract draws | `fit$draws()` | `posterior::as_draws(fit)` (or `as_draws_array(fit)`) |
| Posterior summary | `fit$summary()` | `summary(fit)` (native C++) or `posterior::summarise_draws(fit)` |
| LOO cross-validation | `fit$loo()` | `loo::loo(fit)` |
| Diagnostics | `fit$cmdstan_diagnose()` / `fit$diagnostic_summary()` | `stanli_diagnose(fit)` |

## Full call mapping

| cmdstanr | stanli |
|---|---|
| `m <- cmdstan_model("model.stan")` | `m <- stanli_model("model.stan", data = data)` |
| `m$compile()` | No separate call. `stanli_model()` compiles in milliseconds for small models. |
| `m$sample(data = data, chains = 4, parallel_chains = 4, iter_warmup = 1000, iter_sampling = 1000, seed = 1, adapt_delta = 0.8, max_treedepth = 10, init = init, refresh = 100)` | `sample_model(m, chains = 4, parallel_chains = 4, warmup = 1000, samples = 1000, seed = 1, delta = 0.8, max_depth = 10, init = q, refresh = 100)`; see initialization below. |
| `m$sample(data = data, metric = "dense_e", inv_metric = M, step_size = 0.5, adapt_engaged = FALSE)` | `sample_model(m, metric = "dense_e", inv_metric = M, step_size = 0.5, adapt_engaged = FALSE)`. `fit$inv_metric` and `fit$step_size` hold the adapted per-chain values (the equivalents of `fit$inv_metric()` and `fit$metadata()$step_size_adaptation`). |
| `fit$summary()` | `posterior::summarise_draws(fit)` for the cmdstanr default table; `summary(fit)` for the fast native summary table. |
| `fit$draws()` | `posterior::as_draws_array(fit)` (or `as_draws_array(fit)`) |
| `fit$draws("mu")` | `posterior::subset_draws(posterior::as_draws_array(fit), variable = "mu")`, or filter during sampling with `sample_model(m, pars = "mu")`. |
| `fit$diagnostic_summary()` or `fit$cmdstan_diagnose()` | `stanli_diagnose(fit)` prints a native C++ diagnostic report; `fit$report` holds per-chain timings, divergence counts, and treedepth counts. |
| `fit$sampler_diagnostics()` | `fit$sampler` is the raw array (including `lp__`); `bayesplot::nuts_params(fit)` returns the plotting table (excluding `lp__` by default). |
| `m$optimize(data = data)` | `optimize_model(m)` defaults to `jacobian = FALSE` (penalized maximum likelihood), matching cmdstanr 1.0 and `rstan::optimizing()`. Pass `jacobian = TRUE` for the unconstrained posterior mode (`m$optimize(data = data, jacobian = TRUE)`). |
| `m$pathfinder(data = data, num_paths = 1, draws = 1000)` | `pathfinder_model(m, draws = 1000)` runs single-path Pathfinder. `sample_model(m, pathfinder_init = list())` uses single-path Pathfinder to initialize NUTS. |
| `m$variational(data = data, algorithm = "meanfield", iter = 10000, draws = 1000)` | `variational_model(m, algorithm = "meanfield", iter = 10000, draws = 1000)` (`"fullrank"` likewise). |
| `m$laplace(data = data, mode = opt, draws = 1000)` | `laplace_model(m, mode = optimize_model(m, jacobian = TRUE), draws = 1000)`, or omit `mode` to find it first. `laplace_model()` defaults to `jacobian = TRUE`, matching cmdstanr; pass `jacobian = FALSE` to both for the other setting. |
| `m$sample(data = data, fixed_param = TRUE)` | `sample_model(m, fixed_param = TRUE)` |
| `fit$draws()` of those fits, with `lp__` and `lp_approx__` | `posterior::as_draws_array(fit, include_sampler = TRUE)`; both columns are also in `fit$sampler`. |
| `fit$loo()` | `loo::loo(fit)` with pointwise `log_lik` in generated quantities. |
| `fit$save_object("fit.rds")` | Strip `fit$model <- NULL`, then `saveRDS(saved, "fit.rds")`; see persistence below. |
| `bayesplot::mcmc_trace(fit$draws(), np = bayesplot::nuts_params(fit))` | `bayesplot::mcmc_trace(fit, np = bayesplot::nuts_params(fit))` |
| `rstan::read_stan_csv(fit$output_files())` | `as_stanfit(fit)`, built in memory with no CSV files. |

Code written against CmdStanR methods can use `sample_cstan()`, `cstan_model()`,
or `as_cstanfit()` without rewriting. Code written against RStan — including
downstream packages such as `rmsb` and `brms` — can use `as_stanfit()`,
`as_rfit()`, or `as_stanmodel()` followed by `rstan::sampling()`. See the
[fit adapters table](../r/README.md#fit-adapters) and
[rstan-style code](../r/README.md#rstan-style-code) for details.

## Seeds, draw filtering, and wide-fit diagnostics

- **Seeds (`seed = NULL`):** `stanli_model()`, `sample_model()`,
  `optimize_model()`, `pathfinder_model()`, `variational_model()`, and
  `laplace_model()` all default to `seed = NULL`. When `seed` is `NULL`, stanli
  draws a seed from R's RNG, so `set.seed()` controls reproducibility as in
  ordinary R code. Passing an explicit integer `seed` leaves `.Random.seed`
  untouched.
- **Draw filtering (`pars`, `include`):** `sample_model()` accepts `pars` and
  `include` (default `TRUE`), matching `rstan::sampling()`. Passing
  `pars = c("mu", "tau")` retains only those variables in `fit$draws`, and
  `pars = "y_rep", include = FALSE` drops large intermediate variables before
  allocating the R draw array.
- **Fast wide-fit summaries and diagnostics:** `summary(fit)` and
  `stanli_diagnose(fit)` compute R-hat, bulk/tail ESS, quantiles, MCSE,
  divergences, treedepth, and E-BFMI directly in native C++ over the draw array,
  staying fast even for models with thousands of parameters.

## Data

stanli writes an R data list from the data block's declarations, matching
cmdstanr 1.0's `write_stan_json()`. A tuple is a list of its parts, an array of
tuples is a list of tuples (with a `dim` for multiple array dimensions), a
factor goes out as integer codes for an `int`, a data frame goes through
`data.matrix()`, a logical maps to `1` or `0`, and any other list becomes an
array of its elements. `NA` is an error (`"Variable 'x' has NA values."`), as
in cmdstanr. Key differences:

- stanli accepts values whose dims differ from the declared ones only by extents
  of 1 (such as a length-1 vector for `vector[1]` or `matrix[1, 1]`, an N x 1
  matrix from `scale(x)` for `vector[N]`, or `array(x, 1)` for `real`). A
  transposed matrix or flat vector for a matrix is an error in both.
- Multi-dimensional arrays of tuples may also be nested lists with the first
  index outermost; stanli places each tuple in its own element either way.
- stanli rejects a non-integer value for an `int` (matching CmdStan), whereas
  cmdstanr truncates it with a warning.
- `NaN` goes out as Stan's `NaN`, whereas cmdstanr rejects it with the `NA`
  error.

## Initialization and saved warmup

In cmdstanr, initial values are constrained parameter lists, functions, or
files. stanli's `init` is an unconstrained numeric vector, or a matrix with one
row per chain. Convert a constrained list with `unconstrain()`:

```r
# Complete constrained start
q <- unconstrain(m, list(mu = 0, tau = 1, theta_tilde = rep(0, 8)))

# Partial constrained start: omitted parameters are drawn uniformly
# in (-init_radius, init_radius) on the unconstrained scale
q_part <- unconstrain(m, list(mu = 0, tau = 1), partial = TRUE, init_radius = 2)
```

Partial constrained initialization runs natively in the runtime. To start each
chain at a different point, apply `unconstrain()` to each list and combine the
vectors with `rbind()`. Omit `init` for random starts, or pass
`init_radius = 0` to start at the unconstrained origin. `sample_cstan()` takes
cmdstanr-style constrained lists (including partial lists), a numeric radius, a
`posterior` draws object, or a fit from `sample_cstan()` directly.

With `save_warmup = TRUE`, the raw `fit$draws` and `fit$sampler` include the
saved warmup. `summary(fit)`, `stanli_diagnose(fit)`, `posterior::as_draws*()`,
bayesplot, LOO, and tidybayes exclude warmup by default; pass
`inc_warmup = TRUE` where supported to include it. Within each chain, iteration
numbers count retained draws starting at 1 after warmup.

## Posterior, plotting, and tidy draws

`stanli_fit` registers S3 methods with `posterior` automatically
(`as_draws`, `as_draws_array`, `as_draws_df`, `as_draws_matrix`,
`as_draws_list`, `as_draws_rvars`), so `posterior`, `bayesplot`, and `tidybayes`
work directly on a fit:

```r
posterior::as_draws_df(fit)
posterior::summarise_draws(fit)

np <- bayesplot::nuts_params(fit)
lp <- bayesplot::log_posterior(fit)
bayesplot::mcmc_nuts_divergence(np, lp)
bayesplot::mcmc_nuts_energy(np)
bayesplot::mcmc_nuts_acceptance(np, lp)
bayesplot::mcmc_nuts_treedepth(np, lp)
bayesplot::mcmc_parcoord(posterior::as_draws_array(fit), np = np)
bayesplot::mcmc_rhat(bayesplot::rhat(fit))
bayesplot::mcmc_neff(bayesplot::neff_ratio(fit))
bayesplot::mcmc_trace(posterior::as_draws_array(fit), pars = "mu", np = np)
tidybayes::spread_draws(fit, mu, theta[j])
```

`nuts_params()` and `log_posterior()` return the same columns as
[bayesplot's CmdStanMCMC methods](https://github.com/stan-dev/bayesplot/blob/master/R/bayesplot-extractors.R).
stanli's `neff_ratio()` divides bulk ESS by the number of retained post-warmup
draws (bayesplot's `CmdStanMCMC` method uses basic ESS; compute that with
`posterior::summarise_draws(fit, ratio = function(x) posterior::ess_basic(x) / length(x))`).

For a posterior predictive check, declare `vector[N] y_rep` in
`generated quantities` and extract it directly:

```r
yrep <- posterior::as_draws_matrix(
  posterior::subset_draws(posterior::as_draws_array(fit), variable = "y_rep")
)
bayesplot::ppc_dens_overlay(y, yrep[1:50, , drop = FALSE])
```

## Pointwise log likelihood and LOO

Add a pointwise `log_lik` vector to `generated quantities`:

```stan
generated quantities {
  vector[N] log_lik;
  for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu, sigma);
}
```

Then compute LOO directly from the fit:

```r
ll <- log_lik(fit)  # iteration x chain x observation, in Stan column order
loo1 <- loo::loo(fit)
loo::loo_compare(fit, fit2)  # fits must describe the same observations
loo::loo_compare(list(model1 = loo1, model2 = loo::loo(fit2)))
```

`loo::loo(fit)` computes relative efficiency with chains kept separate. Pass
`variable = "pointwise"` if your generated quantity uses another name. stanli
never builds pointwise likelihoods from `lp__`.

## Persistence

The live model is an external pointer that R cannot serialize. Save a copy of
the fit with `model` cleared; the original fit remains usable in the current
session:

```r
saved <- fit
saved$model <- NULL
saveRDS(saved, "fit.rds")
fit <- readRDS("fit.rds")
```

The saved object keeps its class, draws, sampler statistics, unconstrained
draws, seed, and report. After loading, `posterior`, `bayesplot`, `tidybayes`,
and `loo` work immediately; `summary()`, `stanli_diagnose()`, `rhat()`, and
`neff_ratio()` need the stanli runtime installed, but no live model. Keep your
Stan source and data to rebuild and reattach `fit$model` later if needed. For
`as_stanfit()` objects, see [the adapter notes](../r/README.md#as_stanfit).

## Features without a stanli equivalent

- Standalone `generate_quantities()`.
- cmdstanr's `$output()` and per-chain CSV files (stanli keeps draws in memory;
  for ADVI's lower-bound trace, use `refresh = 1`).
- Passing a constrained `mode` file to `laplace_model()` (pass the result of
  `optimize_model(m, jacobian = TRUE)` or `unconstrain()` instead).
- Multi-path Pathfinder (`num_paths > 1` with PSIS resampling); see
  [Limits](../r/README.md#limits).

See [Teaching with stanli](teaching.md) for classroom setup and a self-contained
eight-schools example.
