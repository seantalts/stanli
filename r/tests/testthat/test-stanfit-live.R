test_that("live methods match the independently recorded RStan oracle", {
  skip_without_runtime()
  skip_if_not_installed("rstan")
  reference <- dget(test_path("fixtures", "stanfit-live-reference.R"))
  code <- paste(readLines(test_path("fixtures", "stanfit-live.stan")), collapse = "\n")
  expect_identical(code, reference$code)
  model <- stanli_model(code = code)
  fit <- sample_model(model, chains = 1, warmup = 50, samples = 50, refresh = 0)
  sf <- as_stanfit(fit)
  expect_s4_class(sf, "stanli_stanfit")
  expect_true(inherits(sf, "stanfit"))
  expect_false(rstan:::is_sfinstance_valid(sf))
  expect_identical(rstan::get_num_upars(sf), reference$n)
  # RStan fixture values are printed to 15 significant digits. Different Stan
  # Math builds may also round elementary operations differently: 1e-10 is the
  # numerical tolerance, while container dimensions/names are checked exactly.
  # Stan's log_prob<propto=true> is defined up to a parameter-independent
  # additive constant; automatic Stage::Data pruning drops lognormal's constant
  # -0.5 * log(2 * pi) that Stan Math's include_summand retains.
  lp_offset <- 0.5 * log(2 * pi)
  for (point in reference$points) {
    expected_lp <- point$lp + lp_offset
    expected_grad <- point$grad
    attr(expected_grad, "log_prob") <- attr(point$grad, "log_prob") + lp_offset
    expect_equal(rstan::log_prob(sf, point$q), as.numeric(expected_lp),
                 tolerance = 1e-10)
    expect_equal(rstan::log_prob(sf, point$q, gradient = TRUE), expected_lp,
                 tolerance = 1e-10)
    expect_equal(rstan::grad_log_prob(sf, point$q), expected_grad,
                 tolerance = 1e-10)
    constrained <- rstan::constrain_pars(sf, point$q)
    expect_identical(names(constrained), names(point$constrained))
    expect_identical(lapply(constrained, dim), lapply(point$constrained, dim))
    expect_equal(constrained, point$constrained, tolerance = 1e-10)
    expect_equal(rstan::unconstrain_pars(sf, constrained), point$unconstrained,
                 tolerance = 1e-10)
    expect_equal(rstan::unconstrain_pars(sf, constrained), point$q, tolerance = 1e-10)
  }
  # The retained model owns the native handle after the source fit is released.
  rm(model, fit)
  gc()
  expect_equal(rstan::log_prob(sf, reference$points[[2]]$q),
               as.numeric(reference$points[[2]]$lp) + lp_offset,
               tolerance = 1e-10)
})

test_that("live methods validate flags, coordinates, and model attachment", {
  skip_without_runtime()
  skip_if_not_installed("rstan")
  model <- stanli_model(code = "parameters { real<lower=0> sigma; }
                                model { sigma ~ normal(0, 1); }")
  fit <- sample_model(model, chains = 1, warmup = 50, samples = 50, refresh = 0)
  sf <- as_stanfit(fit)
  expect_equal(rstan::log_prob(sf, 0.2), -0.5 * exp(0.4) + 0.2)
  expect_equal(rstan::log_prob(sf, 0.2, adjust_transform = FALSE),
               -0.5 * exp(0.4))
  expect_equal(rstan::log_prob(sf, 0.2) -
                 rstan::log_prob(sf, 0.2, adjust_transform = FALSE), 0.2)
  expect_equal(as.numeric(rstan::grad_log_prob(sf, 0.2)), 1 - exp(0.4))
  lp_noj <- rstan::log_prob(sf, 0.2, adjust_transform = FALSE, gradient = TRUE)
  expect_equal(as.numeric(lp_noj), -0.5 * exp(0.4))
  expect_equal(attr(lp_noj, "gradient"), -exp(0.4))
  g_noj <- rstan::grad_log_prob(sf, 0.2, adjust_transform = FALSE)
  expect_equal(as.numeric(g_noj), -exp(0.4))
  expect_equal(attr(g_noj, "log_prob"), -0.5 * exp(0.4))
  direct_noj <- log_prob_grad(model, 0.2, jacobian = FALSE)
  expect_equal(direct_noj$lp, -0.5 * exp(0.4))
  expect_equal(direct_noj$grad, -exp(0.4))
  expect_error(log_prob_grad(model, 0, jacobian = NA), "jacobian must be")
  expect_error(rstan::log_prob(sf, 0, gradient = NA), "gradient must be")
  expect_error(rstan::log_prob(sf, 0, adjust_transform = c(TRUE, FALSE)),
               "adjust_transform must be")
  for (q in list(numeric(), c(0, 1), NA_real_, Inf, "0")) {
    expect_error(rstan::log_prob(sf, q), "finite numeric unconstrained")
    expect_error(rstan::constrain_pars(sf, q), "finite numeric unconstrained")
  }
  expect_error(rstan::unconstrain_pars(sf, list(1)), "unique parameter names")
  expect_error(rstan::unconstrain_pars(sf, list(sigma = -1)), "sigma")
  expect_error(rstan::unconstrain_pars(sf, list(other = 1)), "sigma")
  expect_error(as_stanfit(fit, model = es_model()), "model must match")
  expect_error(rstan::log_prob(as_stanfit(fit, model = NULL), 0), "no live stanli")
  restored <- unserialize(serialize(fit, NULL))
  expect_error(rstan::log_prob(as_stanfit(restored), 0), "no live stanli")
  reattached <- as_stanfit(restored, model = model)
  expect_identical(rstan::log_prob(reattached, 0.2), rstan::log_prob(sf, 0.2))
  saved_sf <- unserialize(serialize(sf, NULL))
  reattached_sf <- as_stanfit(saved_sf, model = model)
  expect_identical(as.array(reattached_sf), as.array(saved_sf))
  expect_identical(rstan::log_prob(reattached_sf, 0.2), rstan::log_prob(sf, 0.2))
  expect_error(rstan::log_prob(saved_sf, 0.2), "no live stanli")
  expect_identical(as_stanfit(sf), sf)
  expect_error(as_stanfit(sf, model = es_model()), "model must match")
})

test_that("a fresh session restores subclass draws and reports a missing handle", {
  skip_without_runtime()
  skip_if_not_installed("rstan")
  skip_if_not_installed("callr")
  skip_if_no_subprocess()
  fit <- sample_model(es_model(), chains = 2, warmup = 50, samples = 50, refresh = 0)
  sf <- as_stanfit(fit)
  file <- tempfile(fileext = ".rds")
  on.exit(unlink(file))
  saveRDS(sf, file)
  restored <- callr::r(function(file) {
    sf <- readRDS(file)  # No explicit library(stanli) or library(rstan).
    list(valid = methods::validObject(sf), draws = as.array(sf),
         n = rstan::get_num_upars(sf),
         error = tryCatch(rstan::log_prob(sf, rep(0, 10)), error = conditionMessage))
  }, list(file), libpath = .libPaths(), env = c(STANLI_RUNTIME = tempfile()))
  expect_true(restored$valid)
  expect_identical(restored$draws, as.array(sf))
  expect_identical(restored$n, 10L)
  expect_match(restored$error, "no live stanli model")
})

test_that("LOO moment matching uses the live density and transforms", {
  skip_without_runtime()
  skip_if_not_installed("rstan")
  skip_if_not_installed("loo")
  y <- c(0, 0.1, -0.1, 0.2, 7)
  model <- stanli_model(code = "
    data { int N; vector[N] y; }
    parameters { real mu; }
    model { mu ~ normal(0, 2); y ~ normal(mu, 1); }
    generated quantities {
      vector[N] log_lik;
      for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu, 1);
    }", data = list(N = length(y), y = y))
  fit <- sample_model(model, chains = 4, warmup = 500, samples = 1000,
                      seed = 42, refresh = 0)
  sf <- as_stanfit(fit)
  expect_warning(initial <- loo::loo(sf, cores = 1), "Pareto k diagnostic values")
  expect_gt(initial$diagnostics$pareto_k[5], 0.5)
  matched <- loo::loo_moment_match(sf, loo = initial, cores = 1, k_threshold = 0.5)
  expect_s3_class(matched, "psis_loo")
  expect_lt(matched$diagnostics$pareto_k[5], 0.5)
  # Analytic leave-one-out predictive density for the normal-normal model.
  # This is a Monte Carlo check (0.2 log units), distinct from the deterministic
  # 1e-10 density/transform oracle above.
  variance <- 1 / (1 / 4 + length(y) - 1)
  means <- (sum(y) - y) * variance
  exact <- sum(stats::dnorm(y, means, sqrt(1 + variance), log = TRUE))
  expect_lt(abs(matched$estimates["elpd_loo", "Estimate"] - exact), 0.2)
})

test_that("forward transforms execute random GQ and inverse transforms ignore them", {
  skip_without_runtime()
  skip_if_not_installed("rstan")
  model <- stanli_model(code = "parameters { real a; } model { a ~ std_normal(); }
    generated quantities { real y_rep = normal_rng(a, 1); }")
  sf <- as_stanfit(sample_model(model, chains = 1, warmup = 20, samples = 20,
                               refresh = 0))
  first <- rstan::constrain_pars(sf, 0)
  second <- rstan::constrain_pars(sf, 0)
  expect_identical(first$a, 0)
  expect_true(is.finite(first$y_rep))
  expect_false(identical(first$y_rep, second$y_rep))
  expect_identical(rstan::unconstrain_pars(sf, first), 0)
})

test_that("unconstrain_pars takes back what constrain_pars gives for tuples", {
  skip_without_runtime()
  skip_if_not_installed("rstan")
  model <- stanli_model(code = "
    parameters { real mu; vector[1] b; matrix[0, 3] m0;
      array[2] matrix[2, 3] A; tuple(real, vector[2]) tp;
      array[2] tuple(real, vector[2]) g; array[2, 2] tuple(real, real) w; }
    model { mu ~ normal(0, 1); b ~ normal(0, 1);
      for (i in 1:2) to_vector(A[i]) ~ normal(0, 1);
      tp.1 ~ normal(0, 1); tp.2 ~ normal(0, 1);
      for (i in 1:2) { g[i].1 ~ normal(0, 1); g[i].2 ~ normal(0, 1);
        for (j in 1:2) { w[i, j].1 ~ normal(0, 1); w[i, j].2 ~ normal(0, 1); } } }")
  fit <- sample_model(model, chains = 1, warmup = 20, samples = 5, seed = 1,
                      refresh = 0, show_messages = FALSE)
  sf <- as_stanfit(fit)
  u <- seq(-1, 1, length.out = rstan::get_num_upars(sf))
  constrained <- rstan::constrain_pars(sf, u)
  expect_identical(dim(constrained$m0), c(0L, 3L))
  expect_equal(rstan::unconstrain_pars(sf, constrained), u, tolerance = 1e-14)
})

test_that("constrain_pars works on approximate fits and zero-sized transformed parameters", {
  skip_without_runtime()
  skip_if_not_installed("rstan")
  model <- stanli_model(code = "
    parameters {
      real mu;
      real<lower=0> sigma;
    }
    transformed parameters {
      matrix[0, 3] ztp;
      real mu2 = 2 * mu;
    }
    model {
      mu ~ normal(0, 1);
      sigma ~ exponential(1);
    }
    generated quantities {
      matrix[0, 2] zgq;
    }")
  u <- c(0.25, log(1.5))
  fits <- list(
    variational = as_stanfit(suppressWarnings(
      variational_model(model, seed = 1, iter = 200, draws = 10, refresh = 0))),
    pathfinder = as_stanfit(pathfinder_model(model, seed = 1, draws = 10,
                                             refresh = 0)),
    laplace = as_stanfit(laplace_model(model, seed = 1, draws = 10,
                                       refresh = 0))
  )
  for (nm in names(fits)) {
    constrained <- rstan::constrain_pars(fits[[nm]], u)
    expect_equal(constrained$mu, 0.25, tolerance = 1e-14, info = nm)
    expect_equal(constrained$sigma, 1.5, tolerance = 1e-14, info = nm)
    expect_equal(constrained$mu2, 0.5, tolerance = 1e-14, info = nm)
    expect_identical(length(constrained$ztp), 0L, info = nm)
    expect_identical(length(constrained$zgq), 0L, info = nm)
  }
})
