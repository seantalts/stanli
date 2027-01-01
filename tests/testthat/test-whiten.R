skip_without_whiten <- function() {
  skip_without_runtime()
  skip_if_not_installed("Matrix")
  # Verify the loaded package exports the whitening annotation hook rather than
  # swallowing arbitrary runtime errors with a broad try().
  has_hook <- isTRUE("stanli_r_parameter_annotations" %in% names(getNamespaceInfo("stanli", "nativeRoutines")$dll) ||
                     exists("parameter_annotations", envir = asNamespace("stanli"), inherits = FALSE))
  if (!has_hook) {
    if (identical(Sys.getenv("STANLI_REQUIRE_RUNTIME"), "1"))
      stop("STANLI_REQUIRE_RUNTIME=1 but parameter_annotations() is missing")
    skip("loaded stanli package predates parameter_annotations()")
  }
}

es_whiten_model <- function() {
  stanli_model(code = "
    data { int<lower=0> J; vector[J] y; vector<lower=0>[J] sigma; }
    parameters { real mu; real<lower=0> tau; vector[J] theta_tilde; }
    transformed parameters { vector[J] theta = mu + tau * theta_tilde; }
    model {
      mu ~ normal(0, 5); tau ~ cauchy(0, 5);
      theta_tilde ~ normal(0, 1); y ~ normal(theta, sigma);
    }
    generated quantities {
      real tau_sq = square(tau);
      vector[J] y_rep;
      for (j in 1:J) y_rep[j] = normal_rng(theta[j], sigma[j]);
    }", data = list(J = 8L, y = c(28, 8, -3, 7, -1, 1, 18, 12),
                    sigma = c(15, 10, 16, 11, 9, 11, 10, 18)))
}

whiten_fixture <- function(inner, seed) {
  set.seed(seed)
  n <- inner$n_unconstrained
  lower <- matrix(0, n, n)
  lower[lower.tri(lower)] <- rnorm(n * (n - 1) / 2) * 0.3 *
    (runif(n * (n - 1) / 2) < 0.2)
  diag(lower) <- runif(n, 0.8, 1.6)
  q_hat <- 0.2 * rnorm(n)
  perm <- sample(n)
  fx <- list(inner = inner, n = n, q_hat = q_hat, perm = perm, dense = lower,
             model = stanli:::whiten(inner, q_hat, perm,
                            Matrix::Matrix(lower, sparse = TRUE)))
  fx$q_of_z <- function(z) {
    q <- q_hat
    q[perm] <- q[perm] + backsolve(t(lower), z, upper.tri = TRUE)
    q
  }
  fx$points <- function(count = 5, scale = 0.4)
    lapply(seq_len(count), function(i) scale * rnorm(n))
  fx
}

draw_at <- function(model, q) {
  fit <- sample_model(model, chains = 1, samples = 1, warmup = 0,
                      fixed_param = TRUE, init = q, refresh = 0)
  setNames(as.vector(fit$draws[1, 1, ]), dimnames(fit$draws)[[3]])
}

test_that("whitening says once per session that it is experimental", {
  skip_without_whiten()
  rm(list = ls(experimental_state), envir = experimental_state)
  inner <- es_whiten_model()
  expect_message(whiten_fixture(inner, 1), "Laplace whitening is experimental")
  expect_no_message(whiten_fixture(inner, 2))
})

test_that("whitened log density adds log|det dq/dz| to the inner one", {
  skip_without_whiten()
  fx <- whiten_fixture(es_whiten_model(), 1)
  # q = q_hat + P' L^-T z, so log|det dq/dz| = -sum(log|diag(L)|).
  log_det <- -sum(log(abs(diag(fx$dense))))
  expect_gt(abs(log_det), 0.5)
  for (z in fx$points()) {
    lp_z <- log_prob_grad(fx$model, z)$lp
    lp_q <- log_prob_grad(fx$inner, fx$q_of_z(z))$lp
    expect_lte(abs(lp_z - (lp_q + log_det)), 1e-10 * max(1, abs(lp_q)))
    expect_lte(abs(log_prob_batch(fx$model, z) - lp_z),
               1e-10 * max(1, abs(lp_z)))
    # tau > 0 gives this model Jacobian terms. Without them the whitened
    # density still adds the constant, so it differs from the inner one by
    # the same amount with either jacobian setting.
    lp_z0 <- log_prob_batch(fx$model, z, jacobian = FALSE)
    lp_q0 <- log_prob_batch(fx$inner, fx$q_of_z(z), jacobian = FALSE)
    expect_false(isTRUE(all.equal(lp_q0, lp_q)))
    expect_lte(abs(lp_z0 - (lp_q0 + log_det)), 1e-10 * max(1, abs(lp_q0)))
  }
})

test_that("a whitened normal density still integrates to one", {
  skip_without_whiten()
  # x ~ normal(1, 2) and y ~ normal(-1, 0.5), whitened with |det| far from 1,
  # a permutation, an off-diagonal L and a low-rank C with a negative c. A
  # wrong sign of the whitening Jacobian misses log Z = 0 by 2 log|det(L C)|.
  inner <- suppressMessages(stanli_model(code = "
    parameters { real x; real y; }
    model {
      target += normal_lpdf(x | 1, 2);
      target += normal_lpdf(y | -1, 0.5);
    }"))
  L <- Matrix::Matrix(matrix(c(0.25, 0.4, 0, 1.5), 2), sparse = TRUE)
  lowrank <- list(c = c(0.5, -3), b = matrix(c(0.7, 0.2)),
                  w = matrix(c(-0.4, 0.9)))
  model <- suppressMessages(stanli:::whiten(inner, c(0.8, -0.9), c(2L, 1L), L,
                                   lowrank = lowrank))
  log_det <- -(log(0.25 * 1.5) + log(0.5 * 3))
  # The density over z is normal with covariance A Sigma A', A = C' L' P,
  # whose principal standard deviations are about 9.3 and 0.06. The
  # trapezoid rule on this grid gives log Z within 1e-10 for that exact
  # normal density.
  g <- seq(-60, 60, length.out = 1201)
  h <- g[2] - g[1]
  pts <- as.matrix(expand.grid(g, g))
  lp <- log_prob_batch(model, pts)
  log_z <- log(sum(exp(lp)) * h * h)
  expect_lt(abs(log_z), 1e-6)
  # The same model without the constant would integrate to -log_det.
  expect_gt(abs(log_det), 0.5)
  inner_lp <- log_prob_batch(inner, c(0.3, -1.1))
  q_point <- unconstrain(inner, list(x = 0.3, y = -1.1))
  z_point <- unconstrain(model, list(x = 0.3, y = -1.1))
  expect_equal(q_point, c(0.3, -1.1), ignore_attr = TRUE)
  expect_equal(log_prob_batch(model, z_point), inner_lp + log_det,
               tolerance = 1e-12, scale = 1)
  # A model without Jacobian terms has one density for both settings.
  expect_identical(log_prob_batch(model, z_point, jacobian = FALSE),
                   log_prob_batch(model, z_point))
})

test_that("the whitened gradient is L^-1 P times the inner gradient", {
  skip_without_whiten()
  fx <- whiten_fixture(es_whiten_model(), 3)
  for (z in fx$points()) {
    g_z <- log_prob_grad(fx$model, z)$grad
    g_q <- log_prob_grad(fx$inner, fx$q_of_z(z))$grad
    want <- forwardsolve(fx$dense, g_q[fx$perm])
    scale <- max(1, abs(want))
    expect_lte(max(abs(g_z - want)), 1e-10 * scale)
    h <- 1e-6
    fd <- vapply(seq_len(fx$n), function(i) {
      e <- numeric(fx$n)
      e[i] <- h
      (log_prob_grad(fx$model, z + e)$lp - log_prob_grad(fx$model, z - e)$lp) /
        (2 * h)
    }, numeric(1))
    expect_lte(max(abs(fd - g_z)), 1e-6 * scale)
  }
})

test_that("output rows match the inner model at q(z)", {
  skip_without_whiten()
  fx <- whiten_fixture(es_whiten_model(), 5)
  expect_identical(fx$model$columns, fx$inner$columns)
  for (z in fx$points(3)) {
    a <- draw_at(fx$model, z)
    b <- draw_at(fx$inner, fx$q_of_z(z))
    expect_identical(names(a), names(b))
    exact <- !startsWith(names(a), "y_rep")
    expect_lte(max(abs(a[exact] - b[exact]) / (abs(b[exact]) + 1e-12)), 1e-10)
    expect_true(all(is.finite(a)))
  }
})

test_that("unconstrain on a whitened model returns z", {
  skip_without_whiten()
  fx <- whiten_fixture(es_whiten_model(), 7)
  n_par <- length(parameter_names(fx$inner, scalars = TRUE))
  for (z in fx$points(3)) {
    row <- draw_at(fx$model, z)[seq_len(n_par)]
    values <- list(mu = row[["mu"]], tau = row[["tau"]],
                   theta_tilde = unname(row[grepl("^theta_tilde", names(row))]))
    expect_equal(unconstrain(fx$model, values), z, tolerance = 1e-9)
    expect_equal(unconstrain(fx$inner, values), fx$q_of_z(z), tolerance = 1e-9)
  }
})

test_that("CSC arrays give the same model as a Matrix", {
  skip_without_whiten()
  fx <- whiten_fixture(es_whiten_model(), 14)
  L <- Matrix::Matrix(fx$dense, sparse = TRUE)
  again <- stanli:::whiten(fx$inner, fx$q_hat, fx$perm, list(p = L@p, i = L@i, x = L@x))
  z <- fx$points(1)[[1]]
  expect_identical(log_prob_grad(fx$model, z)$lp, log_prob_grad(again, z)$lp)
})

test_that("the inner model still works after whitening", {
  skip_without_whiten()
  inner <- es_whiten_model()
  fx <- whiten_fixture(inner, 13)
  fx$model <- NULL
  gc()
  expect_true(is.finite(log_prob_grad(inner, numeric(inner$n_unconstrained))$lp))
})

test_that("a whitened model keeps its whitening when a run rebuilds it", {
  skip_without_whiten()
  inner <- stanli_model(code = "
    transformed data { real r = normal_rng(0, 1); }
    parameters { vector[3] x; }
    model { x ~ normal(r, 1); }")
  fx <- whiten_fixture(inner, 2)
  z <- fx$points(1)[[1]]
  rebuilt <- stanli:::with_run_seed(fx$model, 99)
  expect_false(identical(rebuilt$ptr, fx$model$ptr))
  expect_false(is.null(rebuilt$whitening))
  inner_rebuilt <- stanli:::with_run_seed(inner, 99)
  expect_equal(log_prob_grad(rebuilt, z)$lp -
                 log_prob_grad(inner_rebuilt, fx$q_of_z(z))$lp,
               log_prob_grad(fx$model, z)$lp -
                 log_prob_grad(inner, fx$q_of_z(z))$lp, tolerance = 1e-10)
  expect_gt(abs(log_prob_grad(rebuilt, z)$lp - log_prob_grad(fx$model, z)$lp),
            1e-6)
})

test_that("invalid factors are refused", {
  skip_without_whiten()
  inner <- es_whiten_model()
  n <- inner$n_unconstrained
  ident <- seq_len(n)
  good <- Matrix::Diagonal(n)
  q_hat <- numeric(n)
  expect_error(stanli:::whiten(inner, q_hat, ident,
                      Matrix::Matrix(upper.tri(diag(n), TRUE) * 1,
                                     sparse = TRUE)), "lower")
  expect_error(stanli:::whiten(inner, q_hat[-1], ident, good), "q_hat")
  expect_error(stanli:::whiten(inner, q_hat, rep(1L, n), good), "permutation")
  expect_error(stanli:::whiten(inner, q_hat, ident,
                      Matrix::Matrix(diag(c(0, rep(1, n - 1))), sparse = TRUE)),
               "diagonal")
  expect_error(stanli:::whiten(inner, q_hat, ident, Matrix::Diagonal(n + 1)), "expected")
  expect_error(stanli:::whiten(fx <- stanli:::whiten(inner, q_hat, ident, good), q_hat, ident,
                      good), "already whitened")
})

test_that("parameter_annotations lists annotated parameters", {
  skip_without_whiten()
  m <- suppressWarnings(stanli_model(code = "
    parameters { real mu; @latent vector[3] a; real<lower=0> s; }
    model { a ~ normal(mu, s); }"))
  expect_identical(stanli:::parameter_annotations(m), list(a = "latent"))
  expect_identical(stanli:::parameter_annotations(es_whiten_model()), setNames(list(), character(0)))
})

test_that("the whitening routines leave R's protect stack balanced", {
  skip_without_whiten()
  inner <- es_whiten_model()
  n <- inner$n_unconstrained
  noise <- capture.output(type = "message", {
    for (i in 1:3) {
      suppressWarnings(stanli:::laplace_whiten(inner, latent = "theta_tilde",
                                      init = numeric(n), max_outer = 1L,
                                      inner_iter = 5L))
      whitened <- stanli:::whiten(inner, numeric(n), seq_len(n), Matrix::Diagonal(n))
      stanli:::parameter_annotations(inner)
      stanli:::parameter_annotations(whitened)
      stanli:::lw_latent_index(inner, "mu")
    }
  })
  expect_false(any(grepl("imbalance", noise)), info = paste(noise, collapse = "\n"))
})

test_that("lw_latent_index classifies tuple transformed parameters properly", {
  skip_without_whiten()
  m <- stanli_model(code = "
    parameters { real mu; }
    transformed parameters { tuple(real, real) tp_tup = (mu, mu + 1); }
    model { mu ~ std_normal(); }")
  expect_error(
    stanli:::lw_latent_index(m, "tp_tup"),
    "is a transformed parameter or generated quantity, not a parameter",
    fixed = TRUE)
  expect_error(
    stanli:::lw_latent_index(m, "missing_name"),
    "is not a parameter of this model",
    fixed = TRUE)
})

CENTRED_STAN <- "
  data { int<lower=1> J; int<lower=1> N; array[N] int<lower=1, upper=J> g;
         vector[N] y; }
  parameters {
    real mu; real<lower=0> sigma_a;
    @latent vector[J] a;
    real<lower=0> sigma_y;
  }
  model {
    sigma_a ~ normal(0, 1); sigma_y ~ normal(0, 1); mu ~ normal(0, 5);
    a ~ normal(mu, sigma_a);
    y ~ normal(a[g], sigma_y);
  }"

centred_model <- function(J = 12L, N = 120L) {
  set.seed(5)
  g <- c(seq_len(J), sample(J, N - J, replace = TRUE))
  a <- 1.3 + 0.4 * rnorm(J)
  suppressWarnings(stanli_model(code = CENTRED_STAN, data = list(
    J = J, N = N, g = g, y = a[g] + 0.7 * rnorm(N))))
}

test_that("laplace_whiten finds the latent block and whitens around the mode", {
  skip_without_whiten()
  m <- centred_model()
  out <- stanli:::laplace_whiten(m, seed = 3)
  r <- out$report
  expect_identical(r$n, 15L)
  expect_identical(r$n_latent, 12L)
  expect_identical(r$n_theta, 3L)
  expect_identical(r$latent_index, 3:14)
  expect_setequal(r$perm, seq_len(15))
  expect_identical(r$n_clipped, 0L)
  expect_equal(r$gradients$total, sum(unlist(r$gradients[-4])))
  expect_lt(abs(r$q_hat[2]) , 10)
  z <- numeric(15)
  expect_true(is.finite(log_prob_grad(out$model, z)$lp))
  # At z = 0, q = q_hat; the whitened density adds log|det dq/dz|.
  log_det <- whitening_log_det(out$model$whitening)
  expect_gt(abs(log_det), 1)
  expect_equal(log_prob_grad(out$model, z)$lp,
               log_prob_grad(m, r$q_hat)$lp + log_det, tolerance = 1e-9)
  expect_identical(out$model$columns, m$columns)
})

test_that("a latent argument wins over annotations and bad names are refused", {
  skip_without_whiten()
  m <- centred_model()
  same <- stanli:::laplace_whiten(m, latent = "a", seed = 3)
  expect_identical(same$report$latent_index, 3:14)
  expect_error(stanli:::laplace_whiten(m, latent = "nope"), "not a parameter")
  expect_error(stanli:::laplace_whiten(m, latent = c("a", "a")), "twice")
  plain <- stanli_model(code = "parameters { real x; } model { x ~ normal(0, 1); }")
  expect_error(stanli:::laplace_whiten(plain), "@latent")
  tuple_tp <- stanli_model(code = "
    parameters { real x; }
    transformed parameters { tuple(real, real) tp = (x, x + 1); }
    model { x ~ std_normal(); }")
  expect_error(stanli:::laplace_whiten(tuple_tp, latent = "tp"),
               "transformed parameter")
})

test_that("probe and dense patterns give the same whitening", {
  skip_without_whiten()
  m <- centred_model()
  a <- stanli:::laplace_whiten(m, seed = 3)$report
  b <- stanli:::laplace_whiten(m, seed = 3, pattern = "dense")$report
  expect_equal(a$q_hat, b$q_hat, tolerance = 1e-8)
  expect_identical(a$nnz_L, b$nnz_L)
  expect_lt(a$gradients$pattern_hessian, b$gradients$pattern_hessian)
  expect_identical(b$gradients$pattern_hessian, 1L + 2L * 15L)
})

test_that("laplace_whiten repairs saddles and passes the repair to whiten", {
  skip_without_whiten()
  m <- stanli_model(code = "
    data { int<lower=1> J; vector[J] c; }
    parameters { vector[J] x; vector[J] y; }
    model {
      target += sum(c .* square(x)) / 2 - sum(square(square(x))) / 4;
      y ~ normal(0.5 * x, 1);
    }", data = list(J = 3L, c = c(1, 1.2, 1.4)))
  expect_warning(out <- stanli:::laplace_whiten(m, latent = "y", init = numeric(6)),
                 "replaced by absolute values")
  r <- out$report
  expect_identical(r$n_clipped, 3L)
  expect_identical(r$rank, 3L)
  expect_lt(r$min_eigenvalue, 0)
  # The whitened Hessian is -|Q|^-1/2 Q |Q|^-1/2 in some basis, whose square
  # is the identity.
  h <- log_prob_hessian(out$model, numeric(6))$hessian
  expect_lt(max(abs(h %*% h - diag(6))), 1e-7)
  expect_warning(clip <- stanli:::laplace_whiten(m, latent = "y", init = numeric(6),
                                        repair = "clip"), "clipped")
  expect_identical(clip$report$rank, 0L)
  dense <- suppressWarnings(stanli:::laplace_whiten(m, latent = "y", init = numeric(6),
                                           hessian = "dense"))
  expect_identical(dense$report$gradients$final_hessian, 1L + 2L * 6L)
  expect_identical(dense$report$n_colours, 6L)
})

test_that("a whitened hierarchical model samples to the default posterior", {
  skip_without_whiten()
  m <- centred_model()
  out <- stanli:::laplace_whiten(m, seed = 3)
  reference <- sample_model(m, chains = 4, seed = 21, warmup = 1000,
                            samples = 1000, refresh = 0)
  fit <- sample_model(out$model, chains = 4, seed = 22, warmup = 200,
                      samples = 1000, metric = "unit_e", adapt_metric = FALSE,
                      refresh = 0)
  expect_identical(dimnames(fit$draws)[[3]], dimnames(reference$draws)[[3]])
  cols <- seq_len(length(m$columns))
  mean_of <- function(f, j) mean(f$draws[, , j])
  sd_of <- function(f, j) sd(as.vector(f$draws[, , j]))
  gap <- vapply(cols, function(j)
    abs(mean_of(fit, j) - mean_of(reference, j)) / sd_of(reference, j),
    numeric(1))
  expect_lt(max(gap), 0.15)
})

test_that("laplace_whiten warns when mode search hits max_outer or inner_iter", {
  skip_without_whiten()
  m <- centred_model()
  n <- m$n_unconstrained
  expect_warning(
    stanli:::laplace_whiten(m, init = numeric(n), max_outer = 1L),
    "max_outer.*diag_e"
  )
  expect_warning(
    stanli:::laplace_whiten(m, init = numeric(n), max_outer = 0L, inner_iter = 1L),
    "inner_iter.*diag_e"
  )
  expect_no_warning(stanli:::laplace_whiten(m, seed = 3))
})

test_that("laplace_whiten validates uint32 seeds and passes large seeds through", {
  skip_without_whiten()
  m <- centred_model()
  n <- m$n_unconstrained
  iu0 <- as.double(3:14 - 1L)

  bad_seeds <- list(-1, -1L, NA, NA_real_, NA_integer_, NaN, Inf, -Inf, 1.5,
                    numeric(0), integer(0), c(1, 2), "1", TRUE,
                    4294967296, 1e20)
  for (s in bad_seeds) {
    expect_error(stanli:::laplace_whiten(m, init = numeric(n), seed = s), "seed")
    expect_error(stanli:::laplace_whiten(m, seed = s), "seed")
  }
  for (s in c(bad_seeds, list(NULL))) {
    expect_error(
      .Call("stanli_r_pathfinder_mean", m$ptr, s, 100L, 1L, PACKAGE = "stanli"),
      "seed"
    )
    opts <- list(seed = s, max_outer = 1L, inner_iter = 10L,
                 pattern_tolerance = 1e-6, threshold = 1e-6, repair = 0L,
                 clip = 1e-8, dense_pattern = FALSE, dense_hessian = FALSE)
    expect_error(
      .Call("stanli_r_laplace_whiten", m$ptr, numeric(n), iu0, opts,
            PACKAGE = "stanli"),
      "seed"
    )
  }

  for (s in list(0, 0L, 2147483648, 4294967295)) {
    expect_no_warning(out <- stanli:::laplace_whiten(m, seed = s))
    expect_true(all(is.finite(out$report$q_hat)))
  }

  # Two distinct seeds above INT_MAX must actually produce different Pathfinder
  # starting points (proving the full uint32 seed is passed through).
  a <- stanli:::laplace_whiten(m, seed = 3000000000)
  b <- stanli:::laplace_whiten(m, seed = 3000000001)
  expect_true(all(is.finite(a$report$q_hat)) && all(is.finite(b$report$q_hat)))
  expect_false(isTRUE(all.equal(a$report$theta_start, b$report$theta_start,
                                tolerance = 0)))
})

test_that("laplace_whiten finds the latent block after the run seed resizes parameters", {
  skip_without_whiten()
  # K comes from the transformed data RNG, so the run seed changes the size of
  # b, which comes before the latent block a.
  m <- stanli_model(code = "
    data { int<lower=1> J; int<lower=1> N; array[N] int<lower=1, upper=J> g;
           vector[N] y; }
    transformed data { int K = discrete_range_rng(2, 6); }
    parameters { vector[K] b; real mu; real<lower=0> tau; @latent vector[J] a; }
    model {
      b ~ normal(0, 1); mu ~ normal(0, 1); tau ~ normal(0, 1);
      a ~ normal(mu, tau); y ~ normal(a[g], 1);
    }", data = list(J = 4L, N = 12L, g = rep(1:4, 3),
                    y = c(0.3, -0.2, 1.1, 0.4, 0.5, -0.1, 0.9, 0.2, 0.1, 0.0,
                          1.3, 0.6)))
  seeds <- Filter(function(s)
    stanli:::with_run_seed(m, s)$n_unconstrained != m$n_unconstrained, 1:40)
  expect_true(length(seeds) > 0)
  s <- seeds[[1]]
  n <- stanli:::with_run_seed(m, s)$n_unconstrained
  out <- suppressWarnings(stanli:::laplace_whiten(m, seed = s))
  expect_identical(out$report$n, n)
  expect_identical(out$report$latent_index, (n - 3L):n)
  expect_identical(out$report$n_theta, n - 4L)
  expect_true(is.finite(log_prob_grad(out$model, numeric(n))$lp))
})

test_that("laplace_whiten passes the builder's CSC arrays straight to the runtime", {
  skip_without_whiten()
  check <- function(m, out, lowrank, points) {
    r <- out$report
    via <- stanli:::whiten(stanli:::with_run_seed(m, r$seed), r$q_hat, r$perm, r$L,
                  lowrank)
    # The arrays from the builder are those that the Matrix round trip gives.
    for (f in c("q_hat", "perm", "col_ptr", "row_idx", "values"))
      expect_identical(as.double(out$model$whitening[[f]]),
                       as.double(via$whitening[[f]]), info = f)
    expect_identical(out$model$whitening$lowrank, via$whitening$lowrank)
    expect_identical(r$nnz_L, length(r$L@x))
    for (z in points)
      expect_identical(log_prob_grad(out$model, z), log_prob_grad(via, z))
  }
  m <- centred_model()
  out <- stanli:::laplace_whiten(m, seed = 3)
  expect_s4_class(out$report$L, "dgCMatrix")
  set.seed(1)
  check(m, out, NULL, lapply(1:3, function(i) 0.5 * rnorm(15)))

  saddle <- stanli_model(code = "
    data { int<lower=1> J; vector[J] c; }
    parameters { vector[J] x; vector[J] y; }
    model {
      target += sum(c .* square(x)) / 2 - sum(square(square(x))) / 4;
      y ~ normal(0.5 * x, 1);
    }", data = list(J = 3L, c = c(1, 1.2, 1.4)))
  out <- suppressWarnings(stanli:::laplace_whiten(saddle, latent = "y",
                                         init = numeric(6)))
  w <- out$model$whitening$lowrank
  k <- out$report$rank
  expect_identical(k, 3L)
  check(saddle, out, list(c = w$c, b = matrix(w$b, 6, k, byrow = TRUE),
                          w = matrix(w$w, 6, k, byrow = TRUE)),
        lapply(1:3, function(i) 0.3 * rnorm(6)))
})

test_that("laplace_whiten returns report$L as CSC arrays without Matrix", {
  skip_without_whiten()
  m <- centred_model()
  with_matrix <- stanli:::laplace_whiten(m, seed = 3)
  local_mocked_bindings(has_matrix = function() FALSE)
  out <- stanli:::laplace_whiten(m, seed = 3)
  L <- out$report$L
  expect_identical(names(L), c("p", "i", "x", "dims"))
  expect_identical(L$p, with_matrix$report$L@p)
  expect_identical(L$i, with_matrix$report$L@i)
  expect_identical(L$x, with_matrix$report$L@x)
  expect_identical(L$dims, c(15L, 15L))
  expect_identical(out$report$nnz_L, with_matrix$report$nnz_L)
  z <- 0.5 * seq(-1, 1, length.out = 15)
  expect_identical(log_prob_grad(out$model, z),
                   log_prob_grad(with_matrix$model, z))
  # stanli:::whiten() takes the list form back without the Matrix package.
  via <- stanli:::whiten(m, out$report$q_hat, out$report$perm, L)
  expect_identical(log_prob_grad(via, z), log_prob_grad(out$model, z))
  # A rebuild applies the whitening again.
  expect_identical(log_prob_grad(stanli:::with_run_seed(out$model, 99), z),
                   log_prob_grad(out$model, z))
})

test_that("Pathfinder's default draw count comes from the runtime", {
  skip_without_whiten()
  m <- centred_model()
  # n = 15 gives the floor of 1000 draws.
  expect_identical(.Call("stanli_r_pathfinder_mean", m$ptr, 3, 0L, 1L,
                         PACKAGE = "stanli"),
                   .Call("stanli_r_pathfinder_mean", m$ptr, 3, 1000L, 1L,
                         PACKAGE = "stanli"))
  big <- centred_model(J = 60L, N = 240L)
  expect_identical(big$n_unconstrained, 63L)
  expect_identical(.Call("stanli_r_pathfinder_mean", big$ptr, 3, 0L, 1L,
                         PACKAGE = "stanli"),
                   .Call("stanli_r_pathfinder_mean", big$ptr, 3, 1260L, 1L,
                         PACKAGE = "stanli"))
  for (bad in list(-1L, NA_integer_))
    expect_error(.Call("stanli_r_pathfinder_mean", m$ptr, 3, bad, 1L,
                       PACKAGE = "stanli"), "num_draws")
})
