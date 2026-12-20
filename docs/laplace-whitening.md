# Laplace whitening

> [!WARNING]
> **Experimental feature.** Laplace whitening is opt-in and not part of the
> default sampler. Its API and heuristics may change between releases, and it
> can slow down sampling on non-centered models or models with indefinite
> Hessians at the mode (see [When it hurts](#when-it-hurts)).

Laplace whitening is an experimental reparameterization for hierarchical models
with many correlated random effects. You must opt in to use it. (For Stan's
standard Gaussian Laplace approximation around a mode, use `model.laplace()` in
Python or `laplace_model()` in R instead.)

Laplace whitening works in three steps:

1. Find the marginal mode of the random effects.
2. Factor the negative Hessian at that mode with a sparse Cholesky-style factor
   `L`.
3. Return a new whitened model whose parameters are `z`, with
   `q = q_hat + P' L^-T z`.

The sampler then runs on `z` with an identity metric. Output rows, generated
quantities, and initial values still use the original parameters.

The default sampler does not change, and nothing here runs unless you call
`laplace_whiten()`. The first call in a session warns that the feature is
experimental (`ExperimentalWarning` in Python; a message in R).

## When it helps

In a centered hierarchical model, the posterior over the random effects is
strongly correlated with the hyperparameters. A diagonal metric cannot remove
that correlation, whereas a sparse Cholesky factor taken at the marginal mode
can.

The table below compares minimum bulk ESS per gradient against the default
sampler (including warmup and the gradients spent building the whitening
transform, measured on macOS arm64 across 2 seeds):

| model | ESS per gradient |
| --- | --- |
| radon hierarchical intercept, centered | 69x higher |
| `crossed_c` (two crossed random intercepts) | 51x higher |
| `gauss_slopes` | 13x higher |
| `spatial_binom_gmrf` | 2.8x higher |
| `bern_glmm` | 1.5x higher |
| `irt_2pl` | 14x lower |

In wall time, `gauss_slopes_c` (606 parameters) improved from 106 to 1,257 ESS/s,
and the 2,006-parameter version improved from 31 to 328 ESS/s.

## When it hurts

- **Non-centered models:** random effects are already close to independent, so
  there is little correlation to undo.
- **Indefinite Hessians at the marginal mode:** the builder repairs negative
  eigenvalues and warns, leaving whitened coordinates only approximately
  standard normal (`bern_glmm_big` needed repair and dropped from 231 to 37
  ESS/s).
- **Models like `irt_2pl`** where geometry varies strongly away from the mode.
  Run a short default fit before committing to a long whitened run.

The builder can also be slow for very large models (12,006 parameters took 64 s,
roughly half spent computing a dense Hessian to discover the sparsity pattern).

## Marking the random effects

The builder needs to know which parameters are the random effects (`u`); the
rest are treated as hyperparameters. Annotate them directly in the Stan file:

```stan
parameters {
  real mu;
  real<lower=0> sigma;
  @latent vector[J] alpha;
}
```

Or pass `latent=` (Python) / `latent =` (R) with the parameter names. An
explicit list takes precedence over `@latent` annotations.

`@latent` is an upstream `stanc3` declaration annotation feature
(`stan-dev/stanc3#1439`)—not a stanli-only language extension—though it is not
yet in released CmdStan (stanc3 2.40). If the same `.stan` file must also
compile with CmdStan, pass `latent=` instead. Annotations on
`transformed parameters` and `generated quantities` have no effect.

## Sampling, Laplace approximation, and BridgeStan

Python (requires `numpy`; `scipy` is optional and only used to wrap `report.L` as a `csc_matrix`):

```python
model = stanli.Model(stan_file="model.stan", data="data.json")
whitened, report = stanli.laplace_whiten(model, seed=1)

# NUTS sampling in whitened coordinates
fit = whitened.sample(chains=4, warmup=200, samples=1000, seed=1,
                      metric="unit_e", adapt_metric=False)

# Standard Laplace approximation around a mode (also works on unwhitened models)
lap = model.laplace(draws=1000, seed=1)

# BridgeStan payload preserves whitening via stanli_model_bridgestan_data
bs_model = whitened.bridgestan_model()
```

R (`Matrix` is optional and only used to wrap `report$L` as a `dgCMatrix`):

```r
m <- stanli_model(file = "model.stan", data = data)
out <- laplace_whiten(m, seed = 1)

# NUTS sampling in whitened coordinates
fit <- sample_model(out$model, chains = 4, warmup = 200, samples = 1000,
                    metric = "unit_e", adapt_metric = FALSE, seed = 1)

# BridgeStan payload (and sample_nutpie()) preserve whitening too
bs_json <- bridgestan_data(out$model)
```

Use `metric = "unit_e"` and `adapt_metric = FALSE` so warmup adapts only the
step size — the Cholesky factor already plays the role of the mass matrix. The
benchmark above used `warmup = 200`.

If the builder warns that the mode search stopped at `max_outer` (or
`inner_iter`) without converging, the whitened coordinates may still be
imperfectly scaled and `metric = "unit_e"` with `adapt_metric = FALSE` can hit
maximum tree depth. Either raise `max_outer` / `inner_iter` and rebuild, or
sample with `metric = "diag_e"` and `adapt_metric = TRUE` (the default).

The returned whitened model works with `log_prob`, `unconstrain`,
`laplace()` / `laplace_model()`, and BridgeStan (`bridgestan_data()` /
`bridgestan_model()` / `sample_nutpie()`, all backed by the unified C++
`stanli_model_bridgestan_data` API). In R, the model also keeps its whitening
when `sample_model()` rebuilds it for a new seed.

Its log density is the original model's at `q(z)` plus the constant
`log|det(dq/dz)| = -(sum(log|diag(L)|) + sum(log|c|))`, the change of variables
from `q` to `z`. So it is a density over `z` with the original normalizing
constant, and `lp__`, `log_prob`, BridgeStan's `log_density` and bridge
sampling (`bridge_sampler()` on a fit or on `as_stanfit()`) all give values
consistent with the unwhitened model. The constant is included with and
without the `jacobian` flag; it does not change the mode or the gradient.

## Reading the report

`report` holds:

- `n`, `n_latent`, and `n_theta`.
- `q_hat` and `theta_hat`, the marginal mode.
- `L`, the sparse factor, and `nnz_L`, its fill.
- `gradients`, the gradient evaluations spent building the transform (pattern
  Hessian, marginal mode search, final Hessian, and total).
- `n_clipped`, `min_eigenvalue`, and `max_eigenvalue`. Zero repaired eigenvalues
  is the healthy case; a large share of repaired eigenvalues indicates that
  whitening is unlikely to help.

`repair="abs_dense"` performs eigenvalue repair with dense linear algebra
(slower); `repair="clip"` is a cruder repair.

## Checking agreement

Whitening changes the sampler's coordinates without changing the target
distribution. Compare posterior means and standard deviations against a default
fit on the same data: treat a mean difference above ~0.3 posterior SDs or R-hat
above 1.05 as a sign of non-convergence.

[`tools/laplace_whiten_acceptance.py`](../tools/laplace_whiten_acceptance.py)
runs this comparison on six models and scores them by minimum bulk ESS per
gradient.
