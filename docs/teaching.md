# Teaching with stanli

stanli runs Stan models in R with no C++ toolchain, so a class can install the
package and start sampling in minutes.

## Before the first class

On macOS and Windows, students install stanli and the standard workflow packages
from prebuilt binaries in two lines:

```r
install.packages(
  c("stanli", "posterior", "bayesplot", "loo", "tidybayes"),
  repos = c("https://seantalts.r-universe.dev", "https://cloud.r-project.org"),
  type = "binary"
)
stanli::stanli_install()
```

`stanli_install()` downloads the prebuilt runtime (which includes the embedded
Stan compiler and native JIT) for the release matching the installed package.
Run it once per machine and again after upgrading stanli. Compiling and sampling
models require no network access. See the
[R package install notes](../r/README.md#install) for source installs and
`STANLI_RUNTIME`.

### Linux labs

On Linux, the default CRAN URL installs source packages. R-universe publishes
Linux binaries for Ubuntu 26.04 (`resolute`) for R-release and R-devel on
`x86_64` and `arm64` (see the
[R-universe binary guide](https://docs.r-universe.dev/install/binaries.html)).
On that target, replace the first line with:

```r
repos <- sprintf(
  "https://%s.r-universe.dev/bin/linux/resolute-%s/%s/",
  c("seantalts", "cran"),
  R.version$arch,
  paste(R.version$major, sub("\\..*$", "", R.version$minor), sep = ".")
)
install.packages(c("stanli", "posterior", "bayesplot", "loo", "tidybayes"), repos = repos)
```

Then run `stanli::stanli_install()`. Other Linux distributions work best with a
prepared lab image or hosted classroom session. Test the example below on the
exact lab image before class.

## Five-line eight-schools example

Paste these lines after installation — no model file or data download required.
The model is the non-centered parameterization of eight schools:

```r
library(stanli)
m <- stanli_model(code = "data { int J; vector[J] y; vector[J] sigma; } parameters { real mu; real<lower=0> tau; vector[J] z; } transformed parameters { vector[J] theta = mu + tau * z; } model { mu ~ normal(0,5); tau ~ cauchy(0,5); z ~ std_normal(); y ~ normal(theta,sigma); }", data = list(J=8L, y=c(28,8,-3,7,-1,1,18,12), sigma=c(15,10,16,11,9,11,10,18)))
fit <- sample_model(m, chains = 4, seed = 1, refresh = 0)
summary(fit); stanli_diagnose(fit)
bayesplot::mcmc_trace(posterior::as_draws_array(fit), pars = "mu", np = bayesplot::nuts_params(fit))
```

By default `seed = NULL` draws from R's RNG (so `set.seed()` works as students
expect); passing an explicit `seed = 1` keeps classroom output reproducible
without modifying `.Random.seed`. If the diagnostic report flags divergences,
rerun with `delta = 0.99` and check again. See
[Coming from cmdstanr](from-cmdstanr.md) for translating tutorial code,
including initial values, posterior predictive checks, LOO, tidybayes, and
saving fits.

In a fresh R session on current hardware, this example finishes in well under a
second. Run `tools/bench_r_first_posterior.R` on the classroom machines to
measure local timing before class.

## Models from brms, rmsb, and Rethinking

### brms

Generate Stan code and data with `brms`, then sample with stanli (passing the
same formula, data, family, and priors to both calls):

```r
library(stanli)
d <- data.frame(
  x = seq(-1, 1, length.out = 20),
  y = c(-1.0, -0.6, -0.8, -0.4, -0.5, -0.1, -0.3, 0.1, 0.0, 0.3,
        0.1, 0.5, 0.4, 0.8, 0.6, 1.0, 0.9, 1.3, 1.1, 1.5)
)
code <- brms::make_stancode(y ~ x, data = d, family = gaussian())
data <- brms::make_standata(y ~ x, data = d, family = gaussian())
model <- stanli_model(code = code, data = data)
fit <- sample_model(model, chains = 4, seed = 1, refresh = 0)
stanli_diagnose(fit)
```

The result is a `stanli_fit` using brms's parameter names (`fit$columns`). To
get a full `brmsfit` with released `brms` (2.23), pass `as_stanfit(fit)` to
brms's `"mock"` backend (needs `rstan` installed for the `stanfit` S4 class,
but no C++ toolchain):

```r
bf <- brms::brm(y ~ x, data = d, family = gaussian(),
                backend = "mock", mock_fit = as_stanfit(fit))
summary(bf)
brms::conditional_effects(bf)
brms::loo(bf)
```

`summary()`, `posterior_predict()`, `log_lik()`, `loo()`,
`conditional_effects()`, and `pp_check()` work on the resulting `brmsfit`
(methods that resample, like `update()` and `kfold()`, do not). Development
`brms` on GitHub also supports `backend = "stanli"`
([paul-buerkner/brms#1966](https://github.com/paul-buerkner/brms/pull/1966));
[output/brms-end-to-end](../output/brms-end-to-end/README.md) compares it with
the `cmdstanr` backend across the brms corpus formulas.

### rmsb and RStan-based packages

stanli provides `as_stanfit()`, `as_rfit()`, and `as_stanmodel()` (for use
with `rstan::sampling()`, `rstan::vb()`, and `rstan::optimizing()`) so
packages and course scripts built on `rstan` —
such as `rmsb` ordinal regression models — can run without a C++ compiler. See
[rstan-style code](../r/README.md#rstan-style-code) for details.

### Rethinking

With `rethinking` 2.42, `sample = FALSE` returns the prepared model and data
without fitting:

```r
prepared <- rethinking::ulam(
  alist(y ~ dnorm(mu, sigma), mu ~ dnorm(0, 1), sigma ~ dexp(1)),
  data = list(y = c(-0.8, -0.2, 0.1, 0.4, 0.9)),
  sample = FALSE
)
model <- stanli::stanli_model(code = prepared$model, data = prepared$data)
fit <- stanli::sample_model(model, chains = 4, seed = 1, refresh = 0)
stanli::stanli_diagnose(fit)
```

The result is a `stanli_fit`, so `ulam`-specific methods do not apply. Keep the
book's data preparation; models that are intentionally difficult to sample
produce the same diagnostics in stanli as in CmdStan. CI verifies the brms,
rmsb, and Rethinking models in the [corpus](../TESTING.md#every-model) against
CmdStan.

## Offline labs

Install R, stanli, and the tutorial packages on the lab image while online, and
download one runtime tarball per R architecture in the room from the release
pinned by the installed package:

| R platform | Runtime tarball | Library inside |
|---|---|---|
| macOS Apple Silicon | `stanli-runtime-darwin-arm64.tar.gz` | `libstanli.dylib` |
| macOS Intel | `stanli-runtime-darwin-x86_64.tar.gz` | `libstanli.dylib` |
| Windows x86_64 | `stanli-runtime-windows-x86_64.tar.gz` | `stanli.dll` |
| Linux x86_64 | `stanli-runtime-linux-x86_64.tar.gz` | `libstanli.so` |
| Linux arm64 | `stanli-runtime-linux-arm64.tar.gz` | `libstanli.so` |

Download on a connected machine with the lab's stanli version installed:

```r
tag <- stanli:::stanli_runtime_release
asset <- "stanli-runtime-darwin-arm64.tar.gz"
download.file(
  paste0("https://github.com/seantalts/stanli/releases/download/", tag, "/", asset),
  asset, mode = "wb"
)
```

Copy the tarball to the lab machine, extract all files (on Windows, keep
supporting DLLs alongside `stanli.dll`), and point `STANLI_RUNTIME` at the
library before loading stanli:

```r
dir.create("~/stanli-runtime", showWarnings = FALSE)
untar("stanli-runtime-darwin-arm64.tar.gz", exdir = "~/stanli-runtime")
Sys.setenv(STANLI_RUNTIME = path.expand("~/stanli-runtime/libstanli.dylib"))
library(stanli)
```

To persist this across sessions, set an absolute `STANLI_RUNTIME` path in the
lab's `.Renviron` and skip `stanli_install()`. For R running under Rosetta on
Apple Silicon, use the Intel runtime.

## Browser demo and webR

Students without a local install can use the
[browser build](https://seantalts.github.io/stanli/), which compiles and samples
Stan models directly in the browser using stanli's WASM SIMD128 JIT, with
built-in model presets, plots, and diagnostics. stanli also runs in
[webR](https://docs.r-wasm.org/webr/latest/) for browser-based R sessions,
using the bundled JavaScript compiler alongside the WebAssembly runtime,
running the WASM SIMD128 JIT (falling back to the StanLIR bytecode
interpreter only if the page's Content-Security-Policy blocks `eval()`).
