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
    whitened <- suppressMessages(stanli:::whiten(model, q_hat, case$perm, case$L,
                                        lowrank = case$lowrank))
    fit <- sample_model(whitened, seed = 1, refresh = 0)
    set.seed(1)
    bridge <- bridgesampling::bridge_sampler(fit, silent = TRUE)
    expect_equal(bridge$logml, exact, tolerance = 0.05, scale = 1,
                 label = name)
    expect_equal(bridge$logml, plain$logml, tolerance = 0.05, scale = 1,
                 label = name)
    if (requireNamespace("rstan", quietly = TRUE)) {
      # rstan's log_prob on the stanfit is the whitened density too, so
      # bridgesampling's stanfit method gets the same answer.
      sf <- suppressMessages(as_stanfit(fit))
      z <- c(0.3, -0.4)
      expect_equal(rstan::log_prob(sf, z), log_prob_grad(whitened, z)$lp,
                   label = name)
      set.seed(1)
      via_stanfit <- bridgesampling::bridge_sampler(sf, silent = TRUE)
      expect_equal(via_stanfit$logml, exact, tolerance = 0.05, scale = 1,
                   label = name)
    }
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

test_that("bridge sampling on a stanli:::laplace_whiten() model includes the Jacobian", {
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
  out <- suppressMessages(suppressWarnings(stanli:::laplace_whiten(model, seed = 3)))
  expect_gt(abs(whitening_log_det(out$model$whitening)), 1)
  set.seed(1)
  plain <- bridgesampling::bridge_sampler(
    sample_model(model, seed = 1, refresh = 0), silent = TRUE)
  set.seed(1)
  whitened <- bridgesampling::bridge_sampler(
    sample_model(out$model, seed = 1, refresh = 0), silent = TRUE)
  expect_equal(plain$logml, exact, tolerance = 0.05, scale = 1)
  expect_equal(whitened$logml, exact, tolerance = 0.05, scale = 1)
})

test_that("log_prob_batch() matches one evaluation per point, bit for bit", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real<lower=0> s; real x; }
    model {
      if (x > 1) reject(\"x is too big\");
      target += exponential_lpdf(s | 1);
      target += normal_lpdf(x | 0, 1);
    }")
  q <- cbind(seq(-1.5, 1.5, length.out = 40), seq(-0.9, 0.9, length.out = 40))
  one <- vapply(seq_len(nrow(q)), function(i)
    .Call("stanli_r_log_prob", model$ptr, q[i, ]), numeric(1))
  for (cores in c(1L, 2L))
    expect_identical(log_prob_batch(model, q, cores = cores), one)
  expect_identical(log_prob_batch(model, q[3, ]), one[[3]])
  expect_identical(log_prob_batch(model, q[0, , drop = FALSE]), numeric(0))
  # Without the Jacobian the density drops log|ds/du| = u.
  expect_equal(log_prob_batch(model, q, jacobian = FALSE, cores = 2L) + q[, 1],
               one, tolerance = 1e-12)
  bad <- q
  bad[c(5, 9), 2] <- 2
  expect_warning(lp <- log_prob_batch(model, bad, cores = 2L),
                 "2 of 40 points.*point 5: x is too big")
  expect_identical(lp[-c(5, 9)], one[-c(5, 9)])
  expect_identical(lp[c(5, 9)], c(-Inf, -Inf))
  expect_error(log_prob_batch(model, q[, 1]), "matrix with 2 columns")
  expect_error(log_prob_batch(model, q, cores = 0), "cores")
  expect_error(log_prob_batch(model, q, jacobian = NA), "jacobian")
})

test_that("log_prob_batch() matches one evaluation per point with >2 cores", {
  skip_on_cran()
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real<lower=0> s; real x; }
    model {
      if (x > 1) reject(\"x is too big\");
      target += exponential_lpdf(s | 1);
      target += normal_lpdf(x | 0, 1);
    }")
  q <- cbind(seq(-1.5, 1.5, length.out = 40), seq(-0.9, 0.9, length.out = 40))
  one <- vapply(seq_len(nrow(q)), function(i)
    .Call("stanli_r_log_prob", model$ptr, q[i, ]), numeric(1))
  for (cores in c(4L, 64L))
    expect_identical(log_prob_batch(model, q, cores = cores), one)
  expect_equal(log_prob_batch(model, q, jacobian = FALSE, cores = 4L) + q[, 1],
               one, tolerance = 1e-12)
  bad <- q
  bad[c(5, 9), 2] <- 2
  expect_warning(lp <- log_prob_batch(model, bad, cores = 4L),
                 "2 of 40 points.*point 5: x is too big")
  expect_identical(lp[-c(5, 9)], one[-c(5, 9)])
  expect_identical(lp[c(5, 9)], c(-Inf, -Inf))
})

test_that("bridge_sampler() never forks on any OS or model configuration", {
  plain <- list(threads_per_chain = 1L, reduce_sum_count = 0L,
                parallel_blas = FALSE)
  expect_identical(stanli:::bridge_cores(plain, 1, os = "unix"),
                   list(fork = 1L, native = 1L))
  expect_no_warning(unix_plain <- stanli:::bridge_cores(plain, 4, os = "unix"))
  expect_identical(unix_plain, list(fork = 1L, native = 4L))
  expect_no_warning(native <- stanli:::bridge_cores(plain, 4, os = "windows"))
  expect_identical(native, list(fork = 1L, native = 4L))
  threaded <- list(
    threads = modifyList(plain, list(threads_per_chain = 2L)),
    reduce_sum = modifyList(plain, list(reduce_sum_count = 1L)),
    blas = modifyList(plain, list(parallel_blas = TRUE)))
  for (name in names(threaded)) {
    expect_no_warning(plan <- stanli:::bridge_cores(threaded[[name]], 3,
                                                    os = "unix"))
    expect_identical(plan, list(fork = 1L, native = 3L), label = name)
  }
  expect_error(stanli:::bridge_cores(plain, 0), "cores")
})

test_that("bridge_sampler() on a model that runs threads uses native threads", {
  skip_without_runtime()
  skip_without_threads()
  skip_if_not_installed("bridgesampling")
  # Long enough that the reduce_sum runs on the model's team.
  y <- seq(-1, 2, length.out = 100000)
  model <- stanli_model(code = "
    functions {
      real part(array[] real y, int start, int end, real mu) {
        return normal_lpdf(y | mu, 1);
      }
    }
    data { int N; array[N] real y; }
    parameters { real mu; }
    model {
      target += normal_lpdf(mu | 0, 1);
      target += reduce_sum(part, y, 1000, mu);
    }", data = list(N = length(y), y = y), threads_per_chain = 2)
  expect_equal(model$reduce_sum_count, 1L)
  fit <- sample_model(model, seed = 1, chains = 2, parallel_chains = 1,
                      warmup = 200, samples = 200, refresh = 0)
  # bridgesampling must be asked for one core, and the points evaluated
  # ahead must be the ones that it asks for, in its order.
  seen_cores <- NULL
  hits <- NA
  ahead <- NA
  real <- bridgesampling::bridge_sampler
  local_mocked_bindings(
    bridge_sampler = function(samples, ...) {
      if (inherits(samples, "mcmc.list")) {
        args <- list(...)
        seen_cores <<- args$cores
        state <- environment(args$log_posterior)
        on.exit({
          hits <<- state$next_point - 1L
          ahead <<- length(state$ahead$lp)
        })
      }
      real(samples, ...)
    },
    .package = "bridgesampling")
  set.seed(1)
  serial <- bridgesampling::bridge_sampler(fit, silent = TRUE)
  expect_identical(seen_cores, 1L)
  expect_identical(c(hits, ahead), c(0L, 0L))
  # Batch evaluation with cores > 1 spawns one threads_per_chain = 2 reduction
  # team per evaluator (>= 4 threads total), so guard it under CRAN's 2-core cap.
  skip_on_cran()
  set.seed(1)
  expect_no_warning(threaded <- bridgesampling::bridge_sampler(
    fit, cores = 4, silent = TRUE))
  expect_identical(seen_cores, 1L)
  expect_gt(ahead, 0L)
  expect_identical(hits, ahead)
  expect_identical(threaded$logml, serial$logml)
  # y ~ normal(0, I + 1 1'), by Sherman-Morrison.
  N <- length(y)
  exact <- -0.5 * (N * log(2 * pi) + log1p(N) + sum(y^2) - sum(y)^2 / (1 + N))
  expect_equal(threaded$logml, exact, tolerance = 0.05, scale = 1)
})

test_that("bridge_sampler() uses fork-free native threads for plain models, warp3, and repetitions", {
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
  fit <- sample_model(model, seed = 1, chains = 2, parallel_chains = 1,
                      warmup = 200, samples = 200, refresh = 0)
  exact <- normal_logml(y)
  seen_cores <- NULL
  hits <- NA
  ahead <- NA
  real <- bridgesampling::bridge_sampler
  local_mocked_bindings(
    bridge_sampler = function(samples, ...) {
      if (inherits(samples, "mcmc.list")) {
        args <- list(...)
        seen_cores <<- args$cores
        state <- environment(args$log_posterior)
        on.exit({
          hits <<- state$next_point - 1L
          ahead <<- length(state$ahead$lp)
        })
      }
      real(samples, ...)
    },
    .package = "bridgesampling")
  set.seed(1)
  serial <- bridgesampling::bridge_sampler(fit, silent = TRUE)
  expect_identical(seen_cores, 1L)
  expect_identical(c(hits, ahead), c(0L, 0L))
  set.seed(1)
  expect_no_warning(parallel <- bridgesampling::bridge_sampler(
    fit, cores = 2, silent = TRUE))
  expect_identical(seen_cores, 1L)
  expect_gt(ahead, 0L)
  expect_identical(hits, ahead)
  expect_identical(parallel$logml, serial$logml)
  expect_equal(parallel$logml, exact, tolerance = 0.05, scale = 1)
  set.seed(1)
  expect_no_warning(reps <- bridgesampling::bridge_sampler(
    fit, repetitions = 2, cores = 2, silent = TRUE))
  expect_identical(seen_cores, 1L)
  expect_gt(ahead, 0L)
  expect_identical(hits, ahead)
  expect_equal(median(reps$logml), exact, tolerance = 0.05, scale = 1)
  set.seed(1)
  expect_no_warning(warp <- bridgesampling::bridge_sampler(
    fit, method = "warp3", cores = 2, silent = TRUE))
  expect_identical(seen_cores, 1L)
  expect_identical(c(hits, ahead), c(0L, 0L))
  expect_equal(warp$logml, exact, tolerance = 0.05, scale = 1)
})

test_that("bridge_sampler() rejects fits with no post-warmup draws", {
  skip_without_runtime()
  skip_if_not_installed("bridgesampling")
  model <- stanli_model(code = "
    parameters { real mu; }
    model { target += normal_lpdf(mu | 0, 1); }")
  fit <- sample_model(model, chains = 1, warmup = 20, samples = 20,
                      save_warmup = TRUE, refresh = 0)
  fit$warmup_draws <- dim(fit$draws)[1L]
  expect_error(bridgesampling::bridge_sampler(fit, silent = TRUE),
               "at least one post-warmup draw")
})

test_that("bridge_sampler()'s precomputed draws are the ones it is asked for", {
  ahead <- list(points = matrix(c(1, 2, 3, 4), 2), lp = c(-1, -2))
  log_posterior <- stanli:::bridge_log_posterior(ahead)
  model <- list(ptr = NULL)
  expect_identical(log_posterior(c(x1 = 1, x2 = 2), model), -1)
  expect_identical(log_posterior(c(x1 = 3, x2 = 4), model), -2)
})

test_that("bridge_draws_ahead() sanitizes non-zero statuses, NAs, and empty draws", {
  u_empty <- array(0, dim = c(0L, 2L, 1L))
  expect_null(stanli:::bridge_draws_ahead(list(), u_empty, 2L))
  u <- array(seq_len(8L), dim = c(4L, 2L, 1L))
  local_mocked_bindings(
    log_prob_batch_raw = function(model, points, jacobian, cores) {
      expect_true(jacobian)
      expect_identical(cores, 2L)
      expect_identical(as.numeric(points[, 1L]), c(3, 4, 7, 8))
      list(lp = c(-1.5, 99.0, NaN, -2.5),
           status = c(0L, 1L, 0L, 0L),
           message = "domain error")
    },
    .package = "stanli")
  res <- stanli:::bridge_draws_ahead(list(), u, 2L)
  expect_identical(res$lp, c(-1.5, -Inf, -Inf, -2.5))
  expect_identical(dim(res$points), c(1L, 4L))
  expect_identical(as.numeric(res$points[1L, ]), c(3, 4, 7, 8))
})

test_that("bridge_log_posterior() falls back safely when draw order changes", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real mu; }
    model { target += normal_lpdf(mu | 0, 1); }")
  pts <- matrix(c(0.25, -0.75), nrow = 1L)
  exact <- vapply(seq_len(ncol(pts)), function(i)
    .Call("stanli_r_log_prob", model$ptr, pts[, i]), numeric(1))
  ahead <- list(points = pts, lp = c(-999, -888))
  log_posterior <- stanli:::bridge_log_posterior(ahead)
  # Per-call fallback: an unexpected point uses exact scalar eval without
  # advancing next_point, so a subsequent matching pending entry still hits.
  expect_identical(log_posterior(c(x1 = -0.75), model), exact[[2L]])
  expect_identical(environment(log_posterior)$next_point, 1L)
  expect_identical(log_posterior(c(x1 = 0.25), model), -999)
  expect_identical(environment(log_posterior)$next_point, 2L)
  expect_identical(log_posterior(c(x1 = 0.25), model), exact[[1L]])
  expect_identical(environment(log_posterior)$next_point, 2L)
  # Subsequent matching NA/NaN precomputed entry coerces cleanly to -Inf.
  na_lp <- stanli:::bridge_log_posterior(list(points = pts, lp = c(NA_real_, NaN)))
  expect_identical(na_lp(c(x1 = 0.25), model), -Inf)
  expect_identical(na_lp(c(x1 = -0.75), model), -Inf)
})
