check_named_option_validation <- function(invoke, valid_opts) {
  # Unnamed list (same length)
  expect_error(invoke(unname(valid_opts)), "options must be a named list")
  # Non-list input
  expect_error(invoke(NULL), "options must be a named list")
  expect_error(invoke(1L), "options must be a named list")
  # Missing required field (short list)
  expect_error(invoke(valid_opts[-1L]), "missing required option")
  # Extra unexpected field (long list)
  expect_error(invoke(c(valid_opts, list(extra_bogus_field = 1L))),
               "unexpected option 'extra_bogus_field'")
  # Duplicate field name (same length, dropping last field)
  dup_same_len <- valid_opts
  names(dup_same_len)[length(dup_same_len)] <- names(dup_same_len)[1L]
  expect_error(invoke(dup_same_len), "duplicate option")
  # Duplicate field name (extra element)
  expect_error(invoke(c(valid_opts, valid_opts[1L])), "duplicate option")
  # Empty option name
  empty_nm <- valid_opts
  names(empty_nm)[1L] <- ""
  expect_error(invoke(empty_nm), "is empty")
  # NA option name
  na_nm <- valid_opts
  names(na_nm)[1L] <- NA_character_
  expect_error(invoke(na_nm), "is NA")
}

test_that("option-bearing .Call entry points validate named option lists", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real theta; real y; }
    model {
      theta ~ normal(0, 1);
      y ~ normal(theta, 1);
    }
  ")

  sample_opts <- list(
    seed = 7L, chains = 1L, warmup = 10L, samples = 5L, thin = 1L,
    delta = 0.8, max_depth = 5L, save_warmup = FALSE, init_radius = 2,
    num_threads = 1L, chain_id = 1L
  )
  metric_opts <- list(
    metric = 1L, inv_metric = numeric(0), step_size = 1,
    adapt_engaged = TRUE, adapt_metric = TRUE
  )
  pf_init_opts <- list(
    num_iterations = 50L, num_elbo_draws = 5L, history_size = 3L,
    init_radius = 2
  )
  optimize_opts <- list(seed = 7L, iter = 100L, jacobian = FALSE,
                        init_radius = 2)
  fixed_param_opts <- list(
    seed = 7L, chains = 1L, samples = 4L, thin = 1L,
    init_radius = 2, refresh = 0L, chain_id = 1L
  )
  walnuts_opts <- list(
    seed = 7L, chains = 1L, warmup = 10L, samples = 4L, max_error = 0.3,
    refresh = 0L, chain_id = 1L, init_radius = 2, num_threads = 1L
  )
  laplace_opts <- list(
    seed = 7L, draws = 5L, jacobian = TRUE, calculate_lp = TRUE, refresh = 0L
  )
  pathfinder_opts <- list(
    seed = 7L, num_paths = 1L, num_draws = 5L, num_psis_draws = 5L,
    num_elbo_draws = 5L, max_lbfgs_iters = 50L, history_size = 3L,
    init_alpha = 0.001, tol_obj = 1e-12, tol_rel_obj = 1e4, tol_grad = 1e-8,
    tol_rel_grad = 1e7, tol_param = 1e-8, init_radius = 2,
    psis_resample = TRUE, calculate_lp = TRUE, refresh = 0L
  )
  variational_opts <- list(
    seed = 7L, fullrank = FALSE, iter = 100L, grad_samples = 1L,
    elbo_samples = 5L, eta = 1, adapt_engaged = TRUE, adapt_iter = 10L,
    tol_rel_obj = 0.01, eval_elbo = 10L, output_samples = 5L,
    init_radius = 2, refresh = 0L
  )
  whiten_opts <- list(
    seed = 7, max_outer = 1L, inner_iter = 10L, pattern_tolerance = 1e-6,
    threshold = 1e-6, repair = 0L, clip = 1e-8, dense_pattern = FALSE,
    dense_hessian = FALSE
  )

  check_named_option_validation(
    function(o) .Call("stanli_r_check_sample_options", o, PACKAGE = "stanli"),
    sample_opts
  )
  check_named_option_validation(
    function(o) .Call("stanli_r_sample", model$ptr, o, numeric(0), 0L,
                      metric_opts, NULL, FALSE, NULL, PACKAGE = "stanli"),
    sample_opts
  )
  check_named_option_validation(
    function(m) .Call("stanli_r_sample", model$ptr, sample_opts, numeric(0), 0L,
                      m, NULL, FALSE, NULL, PACKAGE = "stanli"),
    metric_opts
  )
  check_named_option_validation(
    function(o) .Call("stanli_r_pathfinder_inits", model$ptr, 7L, 1L, o, 1L,
                      PACKAGE = "stanli"),
    pf_init_opts
  )
  check_named_option_validation(
    function(o) .Call("stanli_r_optimize", model$ptr, o, numeric(0),
                      PACKAGE = "stanli"),
    optimize_opts
  )
  check_named_option_validation(
    function(o) .Call("stanli_r_fixed_param", model$ptr, o, numeric(0), NULL,
                      TRUE, PACKAGE = "stanli"),
    fixed_param_opts
  )
  check_named_option_validation(
    function(o) .Call("stanli_r_walnuts", model$ptr, o, numeric(0), NULL,
                      PACKAGE = "stanli"),
    walnuts_opts
  )
  check_named_option_validation(
    function(o) .Call("stanli_r_laplace", model$ptr, o, c(0, 0),
                      PACKAGE = "stanli"),
    laplace_opts
  )
  check_named_option_validation(
    function(o) .Call("stanli_r_pathfinder", model$ptr, o, numeric(0),
                      PACKAGE = "stanli"),
    pathfinder_opts
  )
  check_named_option_validation(
    function(o) .Call("stanli_r_variational", model$ptr, o, numeric(0),
                      PACKAGE = "stanli"),
    variational_opts
  )
  check_named_option_validation(
    function(o) .Call("stanli_r_laplace_whiten", model$ptr, c(0, 0), 1L, o,
                      PACKAGE = "stanli"),
    whiten_opts
  )
})

test_that("swapped-order named option lists produce identical results", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real theta; real y; }
    model {
      theta ~ normal(0, 1);
      y ~ normal(theta, 1);
    }
  ")

  sample_opts <- list(
    seed = 19L, chains = 1L, warmup = 15L, samples = 8L, thin = 1L,
    delta = 0.8, max_depth = 6L, save_warmup = FALSE, init_radius = 2,
    num_threads = 1L, chain_id = 1L
  )
  metric_opts <- list(
    metric = 1L, inv_metric = numeric(0), step_size = 1,
    adapt_engaged = TRUE, adapt_metric = TRUE
  )
  expect_null(.Call("stanli_r_check_sample_options", rev(sample_opts),
                    PACKAGE = "stanli"))
  s1 <- .Call("stanli_r_sample", model$ptr, sample_opts, numeric(0), 0L,
              metric_opts, NULL, FALSE, NULL, PACKAGE = "stanli")
  s2 <- .Call("stanli_r_sample", model$ptr, rev(sample_opts), numeric(0), 0L,
              rev(metric_opts), NULL, FALSE, NULL, PACKAGE = "stanli")
  expect_identical(s1$values, s2$values)
  expect_identical(s1$unconstrained, s2$unconstrained)

  opt_opts <- list(seed = 19L, iter = 200L, jacobian = FALSE, init_radius = 2)
  o1 <- .Call("stanli_r_optimize", model$ptr, opt_opts, numeric(0),
              PACKAGE = "stanli")
  o2 <- .Call("stanli_r_optimize", model$ptr, rev(opt_opts), numeric(0),
              PACKAGE = "stanli")
  expect_identical(o1, o2)

  fp_opts <- list(
    seed = 19L, chains = 1L, samples = 6L, thin = 1L,
    init_radius = 2, refresh = 0L, chain_id = 1L
  )
  f1 <- .Call("stanli_r_fixed_param", model$ptr, fp_opts, numeric(0), NULL,
              TRUE, PACKAGE = "stanli")
  f2 <- .Call("stanli_r_fixed_param", model$ptr, rev(fp_opts), numeric(0), NULL,
              TRUE, PACKAGE = "stanli")
  expect_identical(f1$values, f2$values)

  w_opts <- list(
    seed = 19L, chains = 1L, warmup = 15L, samples = 6L, max_error = 0.3,
    refresh = 0L, chain_id = 1L, init_radius = 2, num_threads = 1L
  )
  w1 <- .Call("stanli_r_walnuts", model$ptr, w_opts, numeric(0), NULL,
              PACKAGE = "stanli")
  w2 <- .Call("stanli_r_walnuts", model$ptr, rev(w_opts), numeric(0), NULL,
              PACKAGE = "stanli")
  expect_identical(w1$values, w2$values)

  lap_opts <- list(
    seed = 19L, draws = 6L, jacobian = TRUE, calculate_lp = TRUE, refresh = 0L
  )
  l1 <- .Call("stanli_r_laplace", model$ptr, lap_opts, c(0, 0),
              PACKAGE = "stanli")
  l2 <- .Call("stanli_r_laplace", model$ptr, rev(lap_opts), c(0, 0),
              PACKAGE = "stanli")
  expect_identical(l1$values, l2$values)

  pf_init_opts <- list(
    num_iterations = 50L, num_elbo_draws = 5L, history_size = 3L,
    init_radius = 2
  )
  pi1 <- .Call("stanli_r_pathfinder_inits", model$ptr, 19L, 1L, pf_init_opts,
               1L, PACKAGE = "stanli")
  pi2 <- .Call("stanli_r_pathfinder_inits", model$ptr, 19L, 1L,
               rev(pf_init_opts), 1L, PACKAGE = "stanli")
  expect_identical(pi1, pi2)

  pf_opts <- list(
    seed = 19L, num_paths = 1L, num_draws = 6L, num_psis_draws = 6L,
    num_elbo_draws = 5L, max_lbfgs_iters = 50L, history_size = 3L,
    init_alpha = 0.001, tol_obj = 1e-12, tol_rel_obj = 1e4, tol_grad = 1e-8,
    tol_rel_grad = 1e7, tol_param = 1e-8, init_radius = 2,
    psis_resample = TRUE, calculate_lp = TRUE, refresh = 0L
  )
  p1 <- .Call("stanli_r_pathfinder", model$ptr, pf_opts, numeric(0),
              PACKAGE = "stanli")
  p2 <- .Call("stanli_r_pathfinder", model$ptr, rev(pf_opts), numeric(0),
              PACKAGE = "stanli")
  expect_identical(p1$values, p2$values)

  var_opts <- list(
    seed = 19L, fullrank = FALSE, iter = 100L, grad_samples = 1L,
    elbo_samples = 5L, eta = 1, adapt_engaged = TRUE, adapt_iter = 10L,
    tol_rel_obj = 0.01, eval_elbo = 10L, output_samples = 6L,
    init_radius = 2, refresh = 0L
  )
  v1 <- .Call("stanli_r_variational", model$ptr, var_opts, numeric(0),
              PACKAGE = "stanli")
  v2 <- .Call("stanli_r_variational", model$ptr, rev(var_opts), numeric(0),
              PACKAGE = "stanli")
  expect_identical(v1$values, v2$values)

  whiten_opts <- list(
    seed = 19, max_outer = 2L, inner_iter = 20L, pattern_tolerance = 1e-6,
    threshold = 1e-6, repair = 0L, clip = 1e-8, dense_pattern = FALSE,
    dense_hessian = FALSE
  )
  lw1 <- .Call("stanli_r_laplace_whiten", model$ptr, c(0, 0), 1L, whiten_opts,
               PACKAGE = "stanli")
  lw2 <- .Call("stanli_r_laplace_whiten", model$ptr, c(0, 0), 1L,
               rev(whiten_opts), PACKAGE = "stanli")
  expect_identical(lw1$q_hat, lw2$q_hat)
  expect_identical(lw1$values, lw2$values)
})

test_that("distinct option values reach the right fields in any order", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real theta; real y; }
    model {
      theta ~ normal(0, 1);
      y ~ normal(theta, 1);
    }
  ")
  # Every count differs, so reading one field from another's slot changes
  # the shape of the result.
  sample_opts <- list(
    seed = 23L, chains = 2L, warmup = 11L, samples = 6L, thin = 3L,
    delta = 0.85, max_depth = 4L, save_warmup = FALSE, init_radius = 1.5,
    num_threads = 1L, chain_id = 5L
  )
  metric_opts <- list(
    metric = 2L, inv_metric = numeric(0), step_size = 0.5,
    adapt_engaged = TRUE, adapt_metric = FALSE
  )
  s1 <- .Call("stanli_r_sample", model$ptr, sample_opts, numeric(0), 0L,
              metric_opts, NULL, FALSE, NULL, PACKAGE = "stanli")
  s2 <- .Call("stanli_r_sample", model$ptr, rev(sample_opts), numeric(0), 0L,
              rev(metric_opts), NULL, FALSE, NULL, PACKAGE = "stanli")
  expect_identical(s1$chains, 2L)
  expect_identical(s1$draws, 2L)
  # Dense metric: one 2 x 2 matrix per chain.
  expect_length(s1$inv_metric, 2L * 4L)
  expect_identical(s1$values, s2$values)
  expect_identical(s1$stats, s2$stats)
  expect_identical(s1$inv_metric, s2$inv_metric)

  fp_opts <- list(
    seed = 23L, chains = 3L, samples = 8L, thin = 2L,
    init_radius = 1.5, refresh = 0L, chain_id = 4L
  )
  f1 <- .Call("stanli_r_fixed_param", model$ptr, fp_opts, numeric(0), NULL,
              TRUE, PACKAGE = "stanli")
  f2 <- .Call("stanli_r_fixed_param", model$ptr, rev(fp_opts), numeric(0),
              NULL, TRUE, PACKAGE = "stanli")
  expect_identical(f1$values, f2$values)
  expect_identical(dim(f1$values)[1:2], c(4L, 3L))
})

test_that("option lists stay valid under gctorture", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real theta; real y; }
    model {
      theta ~ normal(0, 1);
      y ~ normal(theta, 1);
    }
  ")
  sample_opts <- list(
    seed = 29L, chains = 1L, warmup = 3L, samples = 2L, thin = 1L,
    delta = 0.8, max_depth = 3L, save_warmup = FALSE, init_radius = 2,
    num_threads = 1L, chain_id = 1L
  )
  # A supplied inverse metric checks that the REAL() pointer into the list
  # element stays live while the sampler runs.
  metric_opts <- list(
    metric = 1L, inv_metric = c(0.5, 2), step_size = 0.3,
    adapt_engaged = FALSE, adapt_metric = FALSE
  )
  opt_opts <- list(seed = 29L, iter = 20L, jacobian = FALSE, init_radius = 2)
  ref_s <- .Call("stanli_r_sample", model$ptr, sample_opts, numeric(0), 0L,
                 metric_opts, NULL, FALSE, NULL, PACKAGE = "stanli")
  ref_o <- .Call("stanli_r_optimize", model$ptr, opt_opts, numeric(0),
                 PACKAGE = "stanli")

  gctorture(TRUE)
  on.exit(gctorture(FALSE), add = TRUE)
  chk <- .Call("stanli_r_check_sample_options", rev(sample_opts),
               PACKAGE = "stanli")
  s <- .Call("stanli_r_sample", model$ptr, rev(sample_opts), numeric(0), 0L,
             rev(metric_opts), NULL, FALSE, NULL, PACKAGE = "stanli")
  o <- .Call("stanli_r_optimize", model$ptr, rev(opt_opts), numeric(0),
             PACKAGE = "stanli")
  gctorture(FALSE)

  expect_null(chk)
  expect_identical(s$values, ref_s$values)
  expect_identical(s$step_size, ref_s$step_size)
  expect_identical(o, ref_o)
})
