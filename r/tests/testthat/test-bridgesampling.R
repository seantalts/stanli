test_that("bridge sampling recovers a normal model's marginal likelihood", {
  skip_without_runtime()
  skip_if_not_installed("bridgesampling")
  y <- c(0.3, -1.2, 0.8, 1.5, 0.1)
  model <- stanli_model(code = "
    data { int N; vector[N] y; }
    parameters { real mu; }
    model {
      target += normal_lpdf(mu | 0, 1);
      target += normal_lpdf(y | mu, 1);
    }", data = list(N = length(y), y = y))
  fit <- sample_model(model, seed = 1, refresh = 0)
  S <- diag(length(y)) + 1
  exact <- -0.5 * (length(y) * log(2 * pi) +
                   as.numeric(determinant(S)$modulus) +
                   sum(y * solve(S, y)))
  set.seed(1)
  bridge <- bridgesampling::bridge_sampler(fit, silent = TRUE)
  expect_s3_class(bridge, "bridge")
  expect_equal(bridge$logml, exact, tolerance = 0.05, scale = 1)
})

test_that("bridge sampling includes the Jacobian of constrained parameters", {
  skip_without_runtime()
  skip_if_not_installed("bridgesampling")
  y <- c(0L, 1L, 0L, 0L, 0L, 0L, 0L, 0L, 0L, 1L)
  model <- stanli_model(code = "
    data { int N; array[N] int<lower=0, upper=1> y; }
    parameters { real<lower=0, upper=1> theta; }
    model {
      target += beta_lpdf(theta | 1, 1);
      target += bernoulli_lpmf(y | theta);
    }", data = list(N = length(y), y = y))
  fit <- sample_model(model, seed = 1, refresh = 0)
  set.seed(1)
  bridge <- bridgesampling::bridge_sampler(fit, silent = TRUE)
  expect_equal(bridge$logml, lbeta(3, 9), tolerance = 0.05, scale = 1)
})

test_that("bridge sampling needs the fit's live model", {
  skip_without_runtime()
  skip_if_not_installed("bridgesampling")
  model <- stanli_model(code = "
    parameters { real mu; }
    model { target += normal_lpdf(mu | 0, 1); }")
  fit <- sample_model(model, chains = 1, warmup = 50, samples = 50, refresh = 0)
  file <- tempfile(fileext = ".rds")
  on.exit(unlink(file))
  saveRDS(fit, file)
  restored <- readRDS(file)
  expect_error(bridgesampling::bridge_sampler(restored, silent = TRUE),
               "no live stanli model")
})

# The log density of y ~ normal(0, S) for the normal model below, where each
# location has a standard normal prior and unit noise.
normal_logml <- function(y) {
  S <- diag(length(y)) + 1
  -0.5 * (length(y) * log(2 * pi) + as.numeric(determinant(S)$modulus) +
            sum(y * solve(S, y)))
}

test_that("bridge sampling on a whitened model includes the whitening Jacobian", {
  skip_without_runtime()
  skip_if_not_installed("bridgesampling")
  y <- c(0.3, -1.2, 0.8, 1.5, 0.1)
  x <- c(-0.4, 2.2, 1.1)
  model <- stanli_model(code = "
    data { int N; vector[N] y; int M; vector[M] x; }
    parameters { real mu; real nu; }
    model {
      target += normal_lpdf(mu | 0, 1);
      target += normal_lpdf(nu | 0, 1);
      target += normal_lpdf(y | mu, 1);
      target += normal_lpdf(x | nu, 1);
    }", data = list(N = length(y), y = y, M = length(x), x = x))
  exact <- normal_logml(y) + normal_logml(x)
  q_hat <- c(sum(y) / (length(y) + 1), sum(x) / (length(x) + 1))
  # z = C' L' P (q - q_hat). log|det(L C)| is log(100) for the diagonal
  # factor and log(5 * 6) for the triangular one with its low-rank part, so
  # an estimate without the Jacobian is off by that much.
  cases <- list(
    diagonal = list(L = list(p = c(0, 1, 2), i = c(0, 1), x = c(10, 10)),
                    perm = 1:2, lowrank = NULL),
    lowrank = list(L = list(p = c(0, 2, 3), i = c(0, 1, 1),
                            x = c(10, 0.3, 0.5)),
                   perm = 2:1,
                   lowrank = list(c = c(2, -3), b = matrix(c(1, 0.5)),
                                  w = matrix(c(0.5, 1)))))
  set.seed(1)
  plain <- bridgesampling::bridge_sampler(
    sample_model(model, seed = 1, refresh = 0), silent = TRUE)
  expect_equal(plain$logml, exact, tolerance = 0.05, scale = 1)
  for (name in names(cases)) {
    case <- cases[[name]]
    whitened <- suppressMessages(whiten(model, q_hat, case$perm, case$L,
                                        lowrank = case$lowrank))
    fit <- sample_model(whitened, seed = 1, refresh = 0)
    set.seed(1)
    bridge <- bridgesampling::bridge_sampler(fit, silent = TRUE)
    expect_equal(bridge$logml, exact, tolerance = 0.05, scale = 1,
                 label = name)
    expect_equal(bridge$logml, plain$logml, tolerance = 0.05, scale = 1,
                 label = name)
  }
})

test_that("bridge sampling explains that a fit without unconstrained draws cannot be used", {
  skip_without_runtime()
  skip_if_not_installed("bridgesampling")
  model <- stanli_model(code = "
    parameters { real mu; }
    model { target += normal_lpdf(mu | 0, 1); }")
  fixed <- sample_model(model, chains = 1, samples = 10, fixed_param = TRUE,
                        refresh = 0)
  expect_error(bridgesampling::bridge_sampler(fixed, silent = TRUE),
               "unconstrained draws that NUTS stores.*fixed_param")
  advi <- suppressWarnings(variational_model(model, seed = 1, draws = 10,
                                            refresh = 0))
  expect_error(bridgesampling::bridge_sampler(advi, silent = TRUE),
               "unconstrained draws that NUTS stores")
})

test_that("bridge sampling on a laplace_whiten() model includes the Jacobian", {
  skip_without_runtime()
  skip_if_not_installed("bridgesampling")
  # y[j] ~ normal(a[j], 1), a[j] ~ normal(mu, 1), mu ~ normal(0, 1), so
  # y ~ normal(0, 2 I + 1 1') exactly. The whitening's log|det(L C)| is
  # about 2.8 here, so an estimate without the Jacobian misses by that much.
  y <- c(0.3, -1.2, 0.8, 1.5, 0.1, -0.6)
  J <- length(y)
  S <- 2 * diag(J) + 1
  exact <- -0.5 * (J * log(2 * pi) + as.numeric(determinant(S)$modulus) +
                     sum(y * solve(S, y)))
  model <- stanli_model(code = "
    data { int J; vector[J] y; }
    parameters { real mu; @latent vector[J] a; }
    model {
      target += normal_lpdf(mu | 0, 1);
      target += normal_lpdf(a | mu, 1);
      target += normal_lpdf(y | a, 1);
    }", data = list(J = J, y = y))
  out <- suppressMessages(suppressWarnings(laplace_whiten(model, seed = 3)))
  jacobian <- stanli:::whitening_log_jacobian(out$model$whitening, J + 1L)
  expect_gt(abs(jacobian), 1)
  set.seed(1)
  plain <- bridgesampling::bridge_sampler(
    sample_model(model, seed = 1, refresh = 0), silent = TRUE)
  set.seed(1)
  whitened <- bridgesampling::bridge_sampler(
    sample_model(out$model, seed = 1, refresh = 0), silent = TRUE)
  expect_equal(plain$logml, exact, tolerance = 0.05, scale = 1)
  expect_equal(whitened$logml, exact, tolerance = 0.05, scale = 1)
})
