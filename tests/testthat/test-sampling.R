test_that("a model compiles and reports its shape", {
  skip_without_runtime()
  m <- es_model()
  expect_s3_class(m, "stanli_model")
  expect_equal(m$n_unconstrained, 10L)
  expect_true(all(c("mu", "tau", "theta[1]") %in% m$columns))
})

test_that("columns index with brackets the way posterior reads them", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real s; vector[2] v; matrix[2, 3] M; }
    model { s ~ std_normal(); v ~ std_normal(); to_vector(M) ~ std_normal(); }")
  expect_equal(m$columns, c("s", "v[1]", "v[2]", "M[1,1]", "M[2,1]",
                            "M[1,2]", "M[2,2]", "M[1,3]", "M[2,3]"))
  fit <- sample_model(m, chains = 1, warmup = 20, samples = 5, refresh = 0)
  expect_equal(dimnames(fit$draws)[[3]], m$columns)
  skip_if_not_installed("posterior")
  rv <- posterior::as_draws_rvars(posterior::as_draws_array(fit))
  expect_equal(dim(rv$M), c(2L, 3L))
  expect_equal(length(rv$v), 2L)
})

test_that("log_prob_grad returns lp and a gradient of the right length", {
  skip_without_runtime()
  m <- es_model()
  g <- log_prob_grad(m, rep(0, m$n_unconstrained))
  expect_true(is.finite(g$lp))
  expect_length(g$grad, m$n_unconstrained)
})

test_that("a run seed rebuilds transformed data the way CmdStan seeds it", {
  skip_without_runtime()
  code <- "
    transformed data { real z = normal_rng(0, 1); }
    parameters { real mu; }
    model { mu ~ normal(z, 1); }"
  lp_at <- function(m) log_prob_grad(m, 0)$lp
  seven <- lp_at(stanli_model(code = code, seed = 7))
  expect_equal(lp_at(stanli_model(code = code, seed = 7)), seven)
  m <- stanli_model(code = code, seed = 8)
  expect_false(lp_at(m) == seven)
  fit <- sample_model(m, chains = 1, seed = 7, warmup = 10, samples = 10,
                      refresh = 0)
  expect_equal(fit$model$seed, 7)
  expect_identical(fit$model$model_code, code)
  expect_identical(fit$model$model_name, m$model_name)
  expect_equal(lp_at(fit$model), seven)
  # A model whose transformed data never draws keeps its handle.
  plain <- progress_model()
  fit <- sample_model(plain, chains = 1, seed = 7, warmup = 10, samples = 10,
                      refresh = 0)
  expect_identical(fit$model$ptr, plain$ptr)
})

test_that("a run-seed rebuild refreshes the free vector and the columns", {
  skip_without_runtime()
  # Transformed data can size a parameter, so the rebuild can change the
  # free vector and the columns, not only the draws. The model the fit
  # carries must describe what it now holds; the caller's object is a value
  # and keeps its own seed.
  code <- "
    transformed data { int k = 1 + poisson_rng(2.0); }
    parameters { vector[k] mu; }
    model { mu ~ normal(0, 1); }"
  first <- stanli_model(code = code, seed = 1)
  other <- 2
  while (stanli_model(code = code, seed = other)$n_unconstrained ==
         first$n_unconstrained) other <- other + 1
  fresh <- stanli_model(code = code, seed = other)
  fit <- sample_model(first, chains = 1, seed = other, warmup = 10,
                      samples = 10, refresh = 0)
  expect_equal(fit$model$n_unconstrained, fresh$n_unconstrained)
  expect_identical(fit$model$columns, fresh$columns)
  expect_identical(dimnames(fit$draws)[[3]], fresh$columns)
  q <- rep(0, fresh$n_unconstrained)
  expect_equal(log_prob_grad(fit$model, q)$lp, log_prob_grad(fresh, q)$lp)
  expect_equal(first$seed, 1)
})

test_that("unconstrain turns constrained starting values into the free vector", {
  skip_without_runtime()
  # A model whose free order differs from its serial order: the simplex has
  # one fewer free value than constrained, and the array batches sit
  # contiguously in the free vector while the CSV lists the first index
  # fastest.
  m <- stanli_model(code = "
    parameters { real mu; real<lower=0> sigma; array[2] simplex[3] s; }
    model {
      mu ~ normal(0, 1); sigma ~ normal(0, 1);
      for (i in 1:2) s[i] ~ dirichlet(rep_vector(1.0, 3));
    }")
  q <- unconstrain(m, list(
    mu = 0.5, sigma = 1.25,
    s = matrix(c(0.2, 0.3, 0.5, 0.1, 0.6, 0.3), nrow = 2, byrow = TRUE)))
  expect_length(q, m$n_unconstrained)
  expect_true(all(is.finite(q)))
  # sigma is log(1.25) because its only transform is the lower bound.
  expect_equal(q[2], log(1.25))
  expect_equal(q[1], 0.5)
  # Verify simplex coordinates round-trip through constrain back to the input.
  # Verify simplex coordinates match Stan's ILR simplex_free transform
  # (deps/math/stan/math/prim/constraint/simplex_free.hpp).
  s_in <- matrix(c(0.2, 0.3, 0.5, 0.1, 0.6, 0.3), nrow = 2, byrow = TRUE)
  expect_length(q[3:6], 4L)
  simplex_free_ref <- function(p) {
    km1 <- length(p) - 1L
    out <- numeric(km1)
    cs <- 0.0
    for (i in seq_len(km1)) {
      cs <- cs + log(p[i])
      out[i] <- (cs - i * log(p[i + 1L])) / sqrt(i * (i + 1))
    }
    out
  }
  expect_equal(q[3:4], simplex_free_ref(s_in[1, ]), tolerance = 1e-12)
  expect_equal(q[5:6], simplex_free_ref(s_in[2, ]), tolerance = 1e-12)
})

test_that("unconstrain names a parameter it cannot use", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real mu; real<lower=0> sigma; }
    model { mu ~ normal(0, 1); sigma ~ normal(0, 1); }")
  expect_error(unconstrain(m, list(mu = 0)), "sigma")
  expect_error(unconstrain(m, list(mu = 0, sigma = -1)), "sigma")
  expect_error(
    unconstrain(m, list(mu = 0, sigma = 1, not_a_parameter = 2)),
    "not_a_parameter")
})

test_that("parameter_names lists declared parameters, not outputs", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real mu; vector<lower=0>[2] sigma; matrix[2, 3] B; }
    transformed parameters { real tp = mu; }
    model { mu ~ normal(0, 1); sigma ~ normal(0, 1); to_vector(B) ~ normal(0, 1); }
    generated quantities { real g = mu; }")
  expect_identical(parameter_names(m), c("mu", "sigma", "B"))
  scalars <- parameter_names(m, scalars = TRUE)
  expect_length(scalars, m$n_unconstrained)
  expect_identical(scalars[1:3], c("mu", "sigma[1]", "sigma[2]"))
  expect_true("B[2,3]" %in% scalars)
  expect_false(any(c("tp", "g") %in% scalars))
  expect_error(parameter_names(m, scalars = NA), "scalars")
  expect_error(parameter_names(list()), "stanli_model")
  none <- stanli_model(code = "data { int N; } model { }", data = list(N = 1L))
  expect_identical(parameter_names(none), character(0))
})

test_that("partial starting values keep each parameter's shape", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real s; matrix[2, 3] P; vector[1] v1; matrix[0, 3] Z;
      array[2] tuple(real, vector[2]) atp; }
    model { s ~ normal(0, 1); to_vector(P) ~ normal(0, 1); v1 ~ normal(0, 1);
      for (k in 1:2) { atp[k].1 ~ normal(0, 1); atp[k].2 ~ normal(0, 1); } }")
  # The parameters a list leaves out start at the drawn point, so filling
  # in s alone gives that point back with s replaced.
  point <- local({ set.seed(4); stats::runif(m$n_unconstrained, -2, 2) })
  got <- unconstrain(m, list(s = 0.3), partial = TRUE, seed = 4)
  expect_equal(got, c(0.3, point[-1]))
  P <- matrix(1:6, 2, 3)
  expect_equal(unconstrain(m, list(P = P), partial = TRUE, seed = 4)[2:7],
               as.double(1:6))
  # CmdStan refuses a flat or transposed matrix rather than reorder it.
  expect_error(unconstrain(m, list(P = as.vector(P)), partial = TRUE),
               "number dimensions declared and found")
  expect_error(unconstrain(m, list(P = t(P)), partial = TRUE),
               "dims declared=\\(2,3\\); dims found=\\(3,2\\)")
})

test_that("partial starting values put each drawn tuple in its own element", {
  skip_without_runtime()
  # The JSON reader, like CmdStan's, takes the elements of an array of tuples
  # first index fastest, so a drawn value must come back where it was drawn.
  for (code in c(
    "parameters { real mu; array[2, 2] tuple(real, real) w; }",
    "parameters { real mu; array[3, 2, 2] tuple(real, vector[2]) w; }",
    "parameters { real mu; array[2, 3] tuple(real, array[2, 2] tuple(real, real)) n; }")) {
    m <- stanli_model(code = paste(code, "model { mu ~ normal(0, 1); }"))
    point <- local({ set.seed(5); stats::runif(m$n_unconstrained, -2, 2) })
    got <- unconstrain(m, list(mu = 0.1), partial = TRUE, seed = 5)
    expect_identical(got, c(0.1, point[-1]), label = code)
  }
})

test_that("starting values are written from the parameter declarations", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real mu; tuple(real, vector[2]) tp;
      array[2, 2] tuple(real, real) w; }
    model { mu ~ normal(0, 1); }")
  start_of <- function(q) {
    fit <- sample_model(m, chains = 1, samples = 1, fixed_param = TRUE,
                        init = q, refresh = 0)
    fit$draws[1, 1, ]
  }
  w <- vector("list", 4)
  dim(w) <- c(2, 2)
  for (i in 1:2) for (j in 1:2) w[[i, j]] <- list(10 * i + j, 100 + 10 * i + j)
  nested <- lapply(1:2, function(i) lapply(1:2, function(j)
    list(10 * i + j, 100 + 10 * i + j)))
  want <- c("tp:1" = 0.2, "tp:2[2]" = 0.4, "w[1,2:1]" = 12, "w[2,1:1]" = 21,
            "w[2,2:2]" = 122)
  pick <- function(draw) draw[c("tp:1", "tp:2[2]", "w[1,2:1]", "w[2,1:1]",
                                "w[2,2:2]")]
  # cmdstanr 1.0 takes a tuple as an unnamed list and an array of tuples as
  # a list with a dim; nested lists work too.
  for (value in list(w, nested)) {
    q <- unconstrain(m, list(mu = 0.1, tp = list(0.2, c(0.3, 0.4)), w = value))
    expect_equal(unname(pick(start_of(q))), unname(want))
  }
  q <- unconstrain(m, list(tp = list(0.2, c(0.3, 0.4)), w = w),
                   partial = TRUE, seed = 1)
  expect_equal(unname(pick(start_of(q))), unname(want))
  fit <- stanli:::sample_cstan(m$model_code, chains = 2, iter_warmup = 5,
                      iter_sampling = 1, refresh = 0, seed = 1,
                      init = function() list(tp = list(0.2, c(0.3, 0.4))))
  expect_s3_class(fit, "stanli_cstanfit")
  expect_error(unconstrain(m, list(mu = 0.1, tp = 0.2, w = w)),
               "Variable 'tp' is declared as a tuple and must be a list.",
               fixed = TRUE)
})

test_that("partial starting values keep a zero-size part of a tuple", {
  skip_without_runtime()
  skip_if_not_installed("posterior")
  for (code in c(
    "parameters { tuple(real, vector[0]) t; real s; } model { s ~ normal(0, 1); }",
    "parameters { array[2] tuple(real, vector[0]) t; real s; } model { s ~ normal(0, 1); }",
    "parameters { array[2, 2] tuple(matrix[0, 3], real) t; real s; } model { s ~ normal(0, 1); }")) {
    m <- stanli_model(code = code)
    point <- local({ set.seed(2); stats::runif(m$n_unconstrained, -2, 2) })
    got <- unconstrain(m, list(s = 1), partial = TRUE, seed = 2)
    expect_identical(got, c(point[-m$n_unconstrained], 1), label = code)
    fit <- stanli:::sample_cstan(code, chains = 2, iter_warmup = 5, iter_sampling = 3,
                        refresh = 0, seed = 1, init = list(s = 1))
    expect_s3_class(fit, "stanli_cstanfit")
    again <- stanli:::sample_cstan(code, chains = 2, iter_warmup = 5, iter_sampling = 1,
                          refresh = 0, seed = 2, init = fit)
    expect_s3_class(again, "stanli_cstanfit")
  }
})

test_that("an empty value is a starting value for any zero-size parameter", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real mu; matrix[0, 3] m0; array[0] vector[2] a0;
      vector[0] z0; vector[1] b; }
    model { mu ~ normal(0, 1); b ~ normal(0, 1); }")
  expect_equal(unconstrain(m, list(mu = 0.1, m0 = matrix(0, 0, 3),
                                   a0 = array(0, c(0, 2)), z0 = numeric(0),
                                   b = 0.2)), c(0.1, 0.2))
  expect_equal(unconstrain(m, list(mu = 0.1, m0 = matrix(0, 0, 3)),
                           partial = TRUE, seed = 1)[1], 0.1)
  expect_equal(unconstrain(m, list(mu = 0.1, a0 = list()), partial = TRUE,
                           seed = 1)[1], 0.1)
})

test_that("unconstrain can drop names that are not parameters", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real mu; real<lower=0> sigma; }
    transformed parameters { real tp = mu; }
    model { mu ~ normal(0, 1); sigma ~ normal(0, 1); }")
  values <- list(mu = 0.5, sigma = 2, tp = 9, extra = 1:3)
  expect_error(unconstrain(m, values), "extra")
  expect_equal(unconstrain(m, values, ignore_unknown = TRUE),
               c(0.5, log(2)))
  expect_equal(unconstrain(m, values, partial = TRUE, ignore_unknown = TRUE),
               c(0.5, log(2)))
  some <- unconstrain(m, list(sigma = 2, tp = 1), partial = TRUE,
                      ignore_unknown = TRUE, seed = 3)
  expect_equal(some, unconstrain(m, list(sigma = 2), partial = TRUE, seed = 3))
  expect_equal(unconstrain(m, list(other = 1), partial = TRUE,
                           ignore_unknown = TRUE, init_radius = 0),
               c(0, 0))
  expect_error(unconstrain(m, values, ignore_unknown = NA), "ignore_unknown")
  expect_error(unconstrain(m, '{"mu": 1, "sigma": 1}', ignore_unknown = TRUE),
               "list")
  q <- unconstrain(m, values, ignore_unknown = TRUE)
  fit <- sample_model(m, chains = 1, warmup = 50, samples = 20, seed = 1, init = q,
                      refresh = 0)
  expect_equal(dim(fit$draws)[1], 20)
})

test_that("refresh is a single nonnegative integer", {
  bad <- list(-1, 1.5, NA_real_, NaN, Inf, c(1, 2), "1", TRUE, NULL)
  for (value in bad)
    expect_error(sample_model(NULL, refresh = value),
                 "single nonnegative integer", fixed = TRUE)
})

test_that("sample_model rejects bad counts and options by name", {
  skip_without_runtime()
  m <- progress_model()
  bad <- list(
    list(list(chains = 0), "chains must be an integer >= 1"),
    list(list(parallel_chains = 0), "parallel_chains must be an integer >= 1"),
    list(list(seed = -1), "seed must be an integer >= 0"),
    list(list(seed = "a"), "seed must be an integer >= 0"),
    list(list(chains = "a"), "chains must be an integer"),
    list(list(samples = 2.5), "samples must be an integer"),
    list(list(samples = NA), "samples must be an integer"),
    list(list(delta = "a"), "delta must be a number"))
  quick <- list(m, warmup = 5, samples = 5, refresh = 0)
  for (case in bad)
    expect_error(
      do.call(sample_model, utils::modifyList(quick, case[[1]])),
      case[[2]], fixed = TRUE)
  expect_no_warning(try(sample_model(m, seed = "a", warmup = 5, samples = 5,
                                     refresh = 0), silent = TRUE))
  fit <- sample_model(m, chains = 1, warmup = 0, samples = 3, refresh = 0,
                      adapt_engaged = FALSE)
  expect_equal(dim(fit$draws)[1], 3)
})

test_that("fixed_param and optimize name the argument they reject", {
  skip_without_runtime()
  m <- progress_model()
  expect_error(sample_model(m, chains = 0, fixed_param = TRUE, refresh = 0),
               "chains must be an integer >= 1", fixed = TRUE)
  expect_error(optimize_model(m, iter = 0), "iter must be an integer >= 1",
               fixed = TRUE)
  expect_error(optimize_model(m, iter = "a"), "iter must be an integer",
               fixed = TRUE)
  expect_error(optimize_model(m, seed = "a"), "seed must be an integer >= 0",
               fixed = TRUE)
  expect_error(optimize_model(m, init_radius = -1),
               "init_radius must be a finite number >= 0", fixed = TRUE)
})

test_that("sampling progress shows running post-warmup problem counts", {
  skip_without_runtime()
  m <- progress_model()
  # A fixed step size of 5 is unstable for a standard normal, so the chains
  # diverge in warmup and sampling alike.
  args <- list(m, chains = 2, seed = 552, warmup = 20, samples = 40,
               parallel_chains = 2, adapt_engaged = FALSE, step_size = 5)
  fit <- NULL
  text <- capture.output(fit <- do.call(sample_model, c(args, refresh = 1)))
  quiet_text <- capture.output(
    quiet <- do.call(sample_model, c(args, refresh = 0)))
  expect_length(quiet_text, 0)
  expect_identical(fit$draws, quiet$draws)
  expect_identical(fit$sampler, quiet$sampler)
  progress <- grep("Iteration:", text, fixed = TRUE, value = TRUE)
  expect_true(all(grepl("\\(Warmup\\)$",
                        grep("(Warmup)", progress, fixed = TRUE,
                             value = TRUE))))
  for (chain in 1:2) {
    wanted <- fit$report$n_divergent[chain]
    expect_gt(wanted, 0)
    sampling <- grep(sprintf("^Chain \\[%d\\].*\\(Sampling\\)", chain),
                     progress, value = TRUE)
    expect_match(sampling[length(sampling)],
                 sprintf("\\(Sampling\\)  %d divergent$", wanted))
  }

  text <- capture.output(
    fit <- sample_model(m, chains = 1, seed = 553, warmup = 30, samples = 40,
                        max_depth = 1, refresh = 1))
  progress <- grep("Iteration:", text, fixed = TRUE, value = TRUE)
  hits <- fit$report$n_max_treedepth
  expect_gt(hits, 0)
  expect_match(progress[length(progress)],
               sprintf("\\(Sampling\\)  %d at max treedepth \\(1\\)$", hits))
})

test_that("sampling progress is informative and observational", {
  skip_without_runtime()
  m <- progress_model()
  loud <- NULL
  text <- capture.output({
    loud <- sample_model(m, chains = 1, seed = 9182, warmup = 3, samples = 4,
                         init = 0, init_radius = 0, parallel_chains = 1,
                         refresh = 2)
  })

  progress <- grep("^Chain \\[1\\] Iteration:", text, value = TRUE)
  iterations <- as.integer(sub("^.*Iteration: +([0-9]+) /.*$", "\\1",
                               progress))
  expect_identical(iterations, c(1L, 2L, 3L, 4L, 5L, 7L))
  expect_true(all(grepl("\\(Warmup\\)$", progress[1:3])))
  expect_true(all(grepl("\\(Sampling\\)$", progress[4:6])))
  expect_equal(sum(grepl("^Chain \\[1\\] Elapsed Time:", text)), 1)
  expect_length(loud$report$warmup_seconds, 1)
  expect_gte(loud$report$warmup_seconds, 0)
  expect_gte(loud$report$sampling_seconds, 0)
  expect_gte(loud$report$n_divergent, 0)
  expect_gte(loud$report$n_max_treedepth, 0)
  # Every producer puts the fields that all fits share first.
  expect_identical(names(loud)[seq_len(7)],
                   c("draws", "sampler", "unconstrained", "columns",
                     "model", "seed", "report"))

  quiet <- NULL
  quiet_text <- capture.output({
    quiet <- sample_model(m, chains = 1, seed = 9182, warmup = 3, samples = 4,
                          init = 0, init_radius = 0, parallel_chains = 1,
                          refresh = 0)
  })
  expect_false(any(grepl("Iteration:|Elapsed Time", quiet_text)))
  expect_true(any(grepl("^Chain \\[1\\] WARNING", quiet_text)))
  silent_text <- capture.output({
    silent <- sample_model(m, chains = 1, seed = 9182, warmup = 3, samples = 4,
                           init = 0, init_radius = 0, parallel_chains = 1,
                           refresh = 0, show_messages = FALSE)
  })
  expect_length(silent_text, 0)
  expect_identical(loud$draws, silent$draws)
  expect_identical(loud$draws, quiet$draws)
  expect_identical(loud$sampler, quiet$sampler)
  expect_identical(loud$unconstrained, quiet$unconstrained)
  expect_identical(loud$report$n_divergent, quiet$report$n_divergent)
  expect_identical(loud$report$n_max_treedepth,
                   quiet$report$n_max_treedepth)
})

test_that("problem output uses exact unthinned report counts", {
  skip_without_runtime()
  m <- progress_model()
  fit <- NULL
  text <- capture.output({
    fit <- sample_model(m, chains = 1, seed = 7, warmup = 10, samples = 20,
                        thin = 3, max_depth = 1, init = 0, init_radius = 0,
                        parallel_chains = 1, refresh = 100)
  })

  expect_gt(fit$report$n_max_treedepth, dim(fit$sampler)[1])
  expect_true(any(grepl(
    paste0("Warning: ", fit$report$n_max_treedepth, " of 20 (",
           sprintf("%.1f", 100 * fit$report$n_max_treedepth / 20),
           "%) transitions hit the maximum treedepth limit of 1."),
    text, fixed = TRUE)))
  expect_true(any(grepl("See https://mc-stan.org/misc/warnings for details.",
                        text, fixed = TRUE)))
})

sampling_output <- function(code, data, ...) {
  low_ebfmi <- FALSE
  text <- capture.output({
    m <- stanli_model(code = code, data = data)
    fit <- sample_model(m, ...)
    low_ebfmi <- any(grepl("E-BFMI is below",
                           capture.output(print(stanli_diagnose(fit))),
                           fixed = TRUE))
  })
  structure(paste(text, collapse = "\n"), low_ebfmi = low_ebfmi)
}

reject_code <- "
  parameters { real mu; }
  model {
    if (mu < 0) reject(\"mu must be >= 0, found mu = \", mu);
    mu ~ normal(0, 1);
  }"

funnel_code <- "
  parameters { real x; real y; }
  model { y ~ normal(0, 3); x ~ normal(0, exp(y / 2)); }"

test_that("rejected proposals are reported with their chain", {
  skip_without_runtime()
  loud <- sampling_output(reject_code, list(), chains = 2, seed = 3,
                          warmup = 100, samples = 100, refresh = 50)
  expect_match(loud, "Chain [1] Informational Message", fixed = TRUE)
  expect_match(loud, "Chain [2] Informational Message", fixed = TRUE)
  no_progress <- sampling_output(reject_code, list(), chains = 2, seed = 3,
                                 warmup = 100, samples = 100, refresh = 0)
  expect_match(no_progress, "Chain [1] Informational Message", fixed = TRUE)
  expect_false(grepl("Iteration:", no_progress, fixed = TRUE))
  quiet <- sampling_output(reject_code, list(), chains = 2, seed = 3,
                           warmup = 100, samples = 100, refresh = 50,
                           show_messages = FALSE)
  expect_false(grepl("Informational", quiet, fixed = TRUE))
  expect_match(quiet, "Iteration:", fixed = TRUE)
})

test_that("show_messages must be TRUE or FALSE and sample_more takes it too", {
  skip_without_runtime()
  m <- progress_model()
  for (bad in list("no", 0, NA, c(TRUE, FALSE), NULL))
    expect_error(sample_model(m, chains = 1, warmup = 5, samples = 5,
                              refresh = 0, show_messages = bad),
                 "show_messages must be TRUE or FALSE", fixed = TRUE)
  fit <- sample_model(m, chains = 1, seed = 1, warmup = 5, samples = 5,
                      refresh = 0, show_messages = FALSE)
  text <- capture.output(more <- sample_more(fit, samples = 5, refresh = 0,
                                             show_messages = FALSE))
  expect_length(text, 0)
  expect_identical(dim(more$draws)[1], 10L)
  expect_error(sample_more(fit, samples = 5, show_messages = NA),
               "show_messages must be TRUE or FALSE", fixed = TRUE)
})

test_that("divergence and low E-BFMI warnings come with every sampling run", {
  skip_without_runtime()
  loud <- sampling_output(funnel_code, list(), chains = 1, seed = 42,
                          warmup = 100, samples = 500, refresh = 1000)
  expect_match(loud, paste0(
    "Warning: [0-9]+ of 500 \\([0-9]+\\.[0-9]%\\) transitions ended with a ",
    "divergence\\.\nSee https://mc-stan.org/misc/warnings for details\\."))
  # The draws, and so the E-BFMI, differ across platforms' math libraries.
  expect_identical(grepl(paste0(
    "Warning: 1 of 1 chains had an E-BFMI less than 0.3.\n",
    "See https://mc-stan.org/misc/warnings for details."), loud, fixed = TRUE),
    attr(loud, "low_ebfmi"))
  quiet <- sampling_output(funnel_code, list(), chains = 1, seed = 42,
                           warmup = 100, samples = 500, refresh = 0)
  expect_false(grepl("Warning", quiet, fixed = TRUE))
})

test_that("threads_per_chain on a model without reduce_sum is noted once", {
  skip_without_runtime()
  skip_if_not(isTRUE(stanli_runtime_info()$thread_safe))
  note <- paste0("Note: threads_per_chain = 2 has no effect on this model, ",
                 "which has no reduce_sum call to run in parallel.")
  m <- stanli_model(code = "parameters { real x; } model { x ~ normal(0, 1); }",
                    threads_per_chain = 2)
  run <- function(refresh)
    paste(capture.output(sample_model(m, chains = 2, parallel_chains = 1,
                                      warmup = 50, samples = 50,
                                      refresh = refresh)), collapse = "\n")
  loud <- run(100)
  expect_equal(lengths(regmatches(loud, gregexpr(note, loud, fixed = TRUE))), 1L)
  quiet <- run(0)
  expect_false(grepl(note, quiet, fixed = TRUE))
})

test_that("parallel chains report through the R console", {
  skip_without_runtime()
  m <- progress_model()
  text <- capture.output(
    sample_model(m, chains = 2, seed = 7, warmup = 2, samples = 2,
                 init = 0, init_radius = 0, parallel_chains = 2, refresh = 1))

  for (chain in 1:2) {
    progress <- grep(paste0("^Chain \\[", chain, "\\] Iteration:"), text,
                     value = TRUE)
    iterations <- as.integer(sub("^.*Iteration: +([0-9]+) /.*$", "\\1",
                                 progress))
    expect_identical(iterations, 1:4)
    expect_equal(sum(grepl(paste0("^Chain \\[", chain,
                                  "\\] Elapsed Time:"), text)), 1)
  }
})

test_that("the run seed reaches the sampler", {
  skip_without_runtime()
  m <- progress_model()
  run <- function(seed) sample_model(m, chains = 1, seed = seed, warmup = 20,
                                     samples = 20, refresh = 0)$draws
  expect_identical(run(3), run(3))
  expect_false(identical(run(3), run(4)))
})

test_that("Pathfinder initialization starts each chain", {
  skip_without_runtime()
  options <- list(num_iterations = 100L, num_elbo_draws = 10L,
                  history_size = 5L, init_radius = 2)
  a <- sample_model(progress_model(), chains = 2, seed = 303, warmup = 30,
                    samples = 20, pathfinder_init = options, refresh = 0)
  expect_identical(dim(a$draws)[1:2], c(20L, 2L))
  expect_false(identical(a$draws[, 1, "x"], a$draws[, 2, "x"]))
})

test_that("Pathfinder initialization validates its dedicated options", {
  skip_without_runtime()
  expect_identical(
    stanli:::.pathfinder_init_options(list()),
    list(num_iterations = 1000L, num_elbo_draws = 25L,
         history_size = 5L, init_radius = 2))
  bad <- list(
    1,
    list(1),
    list(not_an_option = 1),
    list(num_iterations = 0),
    list(num_elbo_draws = 1.5),
    list(history_size = TRUE),
    list(init_radius = NaN),
    list(init_radius = -1))
  for (value in bad)
    expect_error(stanli:::.pathfinder_init_options(value), "pathfinder_init")
  expect_error(
    sample_model(NULL, init = 0, pathfinder_init = list(), refresh = 0),
    "mutually exclusive", fixed = TRUE)
})

test_that("the draws array is posterior-shaped and keeps its names", {
  skip_without_runtime()
  fit <- sample_model(es_model(), chains = 2, seed = 4, warmup = 200,
                      samples = 200, refresh = 0)
  a <- stanli:::as_draws_array(fit)
  # The dims carry names (iteration, chain, variable), which is what
  # posterior expects, so compare the values rather than the vector.
  expect_equal(unname(dim(a)[1:2]), c(200L, 2L))
  expect_true("mu" %in% dimnames(a)[[3]])
  b <- stanli:::as_draws_array(fit, include_sampler = TRUE)
  expect_true(all(c("lp__", "divergent__", "mu") %in% dimnames(b)[[3]]))
})

test_that("summary and diagnostics read the fit's draws", {
  skip_without_runtime()
  fit <- sample_model(es_model(), chains = 4, seed = 5, warmup = 300,
                      samples = 300, refresh = 0)
  s <- summary(fit)
  mu <- s[s$variable == "mu", ]
  expect_equal(mu$mean, mean(fit$draws[, , "mu"]), tolerance = 1e-12)
  expect_true(all(is.finite(s$rhat)) && all(is.finite(s$ess_bulk)))
  expect_identical(capture.output(res <- stanli_diagnose(fit)), character(0))
  expect_true(is.character(res))
  expect_s3_class(res, "stanli_diagnose")
  txt <- capture.output(print(res))
  expect_true(any(grepl("R-hat", txt)) && any(grepl("E-BFMI", txt)))
  named <- vapply(dimnames(fit$draws)[[3]], function(n)
    any(grepl(paste0(n, ")"), txt, fixed = TRUE)), logical(1))
  expect_true(any(named))

  # Long parameter name (> 64 KiB) exercises the buffer-overflow retry path
  # in stanli_r_diagnose() and must return the full untruncated name.
  long_fit <- fit
  long_name <- paste0("param_", paste(rep("x", 70000L), collapse = ""))
  long_fit$columns <- rep(long_name, length(fit$columns))
  long_txt <- paste(capture.output(print(stanli_diagnose(long_fit))),
                    collapse = "\n")
  expect_true(nchar(long_txt) > 65536L)
  expect_true(grepl(long_name, long_txt, fixed = TRUE))

  # Short column names vector fails cleanly instead of reading out of bounds.
  short_fit <- fit
  short_fit$columns <- character(0)
  expect_error(stanli_diagnose(short_fit), "names length")
})

test_that("optimize finds a mode the sampler can start from", {
  skip_without_runtime()
  m <- es_model()
  o <- optimize_model(m, seed = 1, jacobian = TRUE)
  expect_length(o$unconstrained, m$n_unconstrained)
  # The reported lp must be the model's lp there, not the objective the
  # optimizer minimizes.
  expect_equal(o$lp, log_prob_grad(m, o$unconstrained)$lp, tolerance = 1e-8)
  fit <- sample_model(m, chains = 1, seed = 2, warmup = 20, samples = 20,
                      init = o$unconstrained, refresh = 0)
  expect_equal(dim(fit$draws)[1], 20L)
})

test_that("data reaches the model in the right shape", {
  skip_without_runtime()
  # A matrix goes out row-major, which is what Stan's JSON reader wants;
  # transposing it silently would still compile and still sample.
  m <- stanli_model(code = "
    data { int N; int K; matrix[N, K] X; vector[N] y; }
    parameters { vector[K] b; real<lower=0> s; }
    model { y ~ normal(X * b, s); }",
    data = list(N = 3L, K = 2L,
                X = matrix(c(1, 2, 3, 4, 5, 6), nrow = 3, byrow = TRUE),
                y = c(1, 2, 3)))
  expect_equal(m$n_unconstrained, 3L)
  g <- log_prob_grad(m, c(0.1, 0.2, 0.3))
  expect_true(is.finite(g$lp))
})

test_that("the interpreter switches refuse nothing that compiles", {
  skip_without_runtime()
  # A large matrix in a draw-dependent branch of generated quantities once
  # ran in the MIR interpreter. write_array now lowers to StanLIR, so no
  # option or environment variable warns about or refuses this model.
  code <- "
    parameters { real mu; }
    model { mu ~ normal(0, 1); }
    generated quantities {
      real s = 0;
      if (mu > 0) {
        matrix[1100, 1000] big = rep_matrix(mu, 1100, 1000);
        s = big[1, 1];
      }
    }"
  expect_warning(m <- stanli_model(code = code), NA)
  expect_warning(es_model(), NA)
  want <- log_prob_grad(m, 0.3)
  Sys.setenv(STANLI_NO_INTERPRETER = "1")
  on.exit(Sys.unsetenv("STANLI_NO_INTERPRETER"), add = TRUE)
  expect_warning(env <- stanli_model(code = code), NA)
  expect_identical(log_prob_grad(env, 0.3), want)
})

test_that("rejected generated quantities preserve the chain", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real mu; }
    model { mu ~ normal(0, 1); }
    generated quantities { int k = categorical_rng([mu, 1 - mu]'); }")
  fit <- sample_model(m, chains = 1, warmup = 20, samples = 20, refresh = 0)
  expect_equal(dim(fit$draws)[1], 20L)
  expect_equal(dim(fit$sampler), c(20L, 1L, 7L))
  expect_true(all(is.finite(fit$sampler)))
  expect_true(any(is.nan(fit$draws)))
})

metric_model <- function() {
  stanli_model(code = "
    parameters { vector[2] x; }
    model { x ~ normal(0, [1, 3]'); }")
}

test_that("dense_e returns an SPD inverse metric and a step size per chain", {
  skip_without_runtime()
  fit <- sample_model(metric_model(), chains = 2, seed = 5, warmup = 300,
                      samples = 50, metric = "dense_e", refresh = 0)
  expect_identical(fit$metric, "dense_e")
  expect_length(fit$step_size, 2L)
  expect_true(all(is.finite(fit$step_size) & fit$step_size > 0))
  expect_length(fit$inv_metric, 2L)
  for (m in fit$inv_metric) {
    expect_true(is.matrix(m))
    expect_identical(dim(m), c(2L, 2L))
  }
})

test_that("diag_e and unit_e report what the sampler adapted", {
  skip_without_runtime()
  m <- metric_model()
  diag_fit <- sample_model(m, chains = 2, seed = 5, warmup = 300, samples = 50,
                           refresh = 0)
  expect_identical(diag_fit$metric, "diag_e")
  expect_length(diag_fit$inv_metric, 2L)
  for (v in diag_fit$inv_metric) {
    expect_true(is.numeric(v) && is.null(dim(v)))
    expect_length(v, 2L)
    expect_true(all(v > 0))
  }
  unit_fit <- sample_model(m, chains = 2, seed = 5, warmup = 100, samples = 20,
                           metric = "unit_e", refresh = 0)
  expect_identical(unit_fit$metric, "unit_e")
  expect_identical(unit_fit$inv_metric, list(NULL, NULL))
  expect_true(all(unit_fit$step_size > 0))
})

test_that("an adapted metric and step size feed a second fit", {
  skip_without_runtime()
  m <- metric_model()
  pilot <- sample_model(m, chains = 2, seed = 11, warmup = 300, samples = 30,
                        refresh = 0)
  eps <- mean(pilot$step_size)
  fit <- sample_model(m, chains = 2, seed = 12, warmup = 0, samples = 40,
                      inv_metric = pilot$inv_metric, step_size = eps,
                      adapt_engaged = FALSE, refresh = 0)
  expect_true(all(fit$sampler[, , "stepsize__"] == eps))
  expect_equal(fit$step_size, rep(eps, 2))
  expect_identical(fit$inv_metric, pilot$inv_metric)

  shared <- sample_model(m, chains = 2, seed = 12, warmup = 0, samples = 40,
                         inv_metric = pilot$inv_metric[[1]], step_size = eps,
                         adapt_engaged = FALSE, refresh = 0)
  expect_identical(shared$inv_metric,
                   list(pilot$inv_metric[[1]], pilot$inv_metric[[1]]))
  expect_true(all(shared$sampler[, , "stepsize__"] == eps))
})

test_that("a supplied dense metric round-trips with adaptation off", {
  skip_without_runtime()
  m <- metric_model()
  S <- matrix(c(2, 0.5, 0.5, 1.5), 2)
  fit <- sample_model(m, chains = 2, seed = 3, warmup = 0, samples = 20,
                      metric = "dense_e", inv_metric = S, step_size = 0.25,
                      adapt_engaged = FALSE, refresh = 0)
  expect_identical(fit$inv_metric, list(S, S))
  expect_true(all(fit$sampler[, , "stepsize__"] == 0.25))
})

test_that("adapt_metric = FALSE adapts only the step size", {
  skip_without_runtime()
  m <- metric_model()
  S <- matrix(c(2, 0.5, 0.5, 1.5), 2)
  fit <- sample_model(m, chains = 2, seed = 3, warmup = 300, samples = 20,
                      metric = "dense_e", inv_metric = S, adapt_metric = FALSE,
                      refresh = 0)
  expect_identical(fit$inv_metric, list(S, S))
  expect_false(fit$adapt_metric)
})

test_that("warmup = 0 needs adaptation turned off, as in cmdstanr", {
  skip_without_runtime()
  m <- metric_model()
  fixed <- sample_model(m, chains = 1, seed = 3, warmup = 0, samples = 10,
                        step_size = 0.25, adapt_engaged = FALSE, refresh = 0)
  expect_true(all(fixed$sampler[, , "stepsize__"] == 0.25))
  expect_false(fixed$adapt_engaged)
  # CmdStan's error, which cmdstanr shows for iter_warmup = 0.
  cmdstan <- paste("The number of warmup samples (num_warmup) must be",
                   "greater than zero if adaptation is enabled.")
  for (engaged in list(NULL, TRUE))
    expect_error(
      sample_model(m, chains = 1, seed = 3, warmup = 0, samples = 10,
                   adapt_engaged = engaged, refresh = 0),
      cmdstan, fixed = TRUE)
  expect_error(stanli:::sample_cstan("parameters { real mu; } model { mu ~ normal(0, 1); }",
                            chains = 1, iter_warmup = 0, iter_sampling = 5,
                            refresh = 0),
               cmdstan, fixed = TRUE)
  # fixed_param has no adaptation. RStan's sampling() runs warmup = 0
  # without it, as RStan does (test-stanmodel.R).
  expect_s3_class(sample_model(m, chains = 1, warmup = 0, samples = 2,
                               fixed_param = TRUE, refresh = 0), "stanli_fit")
  adapted <- sample_model(m, chains = 1, seed = 3, warmup = 20, samples = 10,
                          refresh = 0)
  expect_true(adapted$adapt_engaged)
})

test_that("a length-one inverse metric fits a one-parameter model", {
  skip_without_runtime()
  fit <- sample_model(progress_model(), chains = 2, seed = 3, warmup = 0,
                      samples = 10, inv_metric = 4, step_size = 0.5,
                      adapt_engaged = FALSE, refresh = 0)
  expect_identical(fit$inv_metric, list(4, 4))
  dense <- sample_model(progress_model(), chains = 1, seed = 3, warmup = 0,
                        samples = 10, metric = "dense_e", inv_metric = 4,
                        step_size = 0.5, adapt_engaged = FALSE, refresh = 0)
  expect_identical(dense$inv_metric, list(matrix(4, 1, 1)))
})

test_that("inverse metric shapes are checked before sampling", {
  skip_without_runtime()
  m <- metric_model()
  run <- function(...) sample_model(m, chains = 2, warmup = 10, samples = 10,
                                    refresh = 0, ...)
  expect_error(run(inv_metric = c(1, 1, 1)), "length 2")
  expect_error(run(inv_metric = matrix(1, 2, 2)), "length 2")
  expect_error(run(metric = "dense_e", inv_metric = c(1, 1)), "2 x 2")
  expect_error(run(metric = "dense_e", inv_metric = matrix(1, 2, 3)), "2 x 2")
  expect_error(run(inv_metric = list(c(1, 1), c(1, 1), c(1, 1))),
               "one element per chain")
  expect_error(run(inv_metric = list(c(1, 1), c(1, 1, 1))), "length 2")
  expect_error(run(metric = "unit_e", inv_metric = c(1, 1)), "unit_e")
  expect_error(run(inv_metric = c(1, NA)), "finite")
  expect_error(run(inv_metric = "a"), "numeric")
  expect_error(run(metric = "full_e"), "should be one of")
})

test_that("a non positive definite inverse metric surfaces Stan's message", {
  skip_without_runtime()
  m <- metric_model()
  expect_error(
    sample_model(m, chains = 2, warmup = 10, samples = 10, refresh = 0,
                 metric = "dense_e", inv_metric = matrix(c(1, 2, 2, 1), 2)),
    "^Inverse Euclidean metric not positive definite")
  expect_error(
    sample_model(m, chains = 2, warmup = 10, samples = 10, refresh = 0,
                 inv_metric = c(1, -1)),
    "positive")
})

test_that("step_size and adapt_engaged are validated", {
  skip_without_runtime()
  m <- metric_model()
  run <- function(...) sample_model(m, chains = 2, warmup = 10, samples = 10,
                                    refresh = 0, ...)
  for (bad in list(0, -1, NA_real_, Inf, "a", NULL))
    if (!is.null(bad)) expect_error(run(step_size = bad), "step_size")
  expect_error(run(step_size = c(0.1, 0.2)), "step_size")
  expect_error(run(adapt_engaged = NA), "adapt_engaged")
  expect_error(run(adapt_engaged = c(TRUE, FALSE)), "adapt_engaged")
  expect_error(run(adapt_metric = NA), "adapt_metric")
  expect_error(run(adapt_metric = c(TRUE, FALSE)), "adapt_metric")
  expect_error(run(adapt_metric = "no"), "adapt_metric")
})

test_that("fixed_param refuses metric options", {
  skip_without_runtime()
  m <- progress_model()
  for (args in list(list(metric = "dense_e"), list(inv_metric = 1),
                    list(step_size = 0.5), list(adapt_engaged = FALSE),
                    list(adapt_metric = FALSE)))
    expect_error(do.call(sample_model, c(list(m, chains = 1, samples = 5,
                                              fixed_param = TRUE, refresh = 0),
                                         args)),
                 "fixed_param")
})

chain_id_model <- function() {
  stanli_model(code = "
    parameters { real mu; real<lower=0> tau; }
    model { mu ~ normal(0, 3); tau ~ lognormal(0, 1); }
    generated quantities { real draw = normal_rng(mu, tau); }")
}

test_that("four chains equal four one-chain runs started at chain ids 1 to 4", {
  skip_without_runtime()
  m <- chain_id_model()
  args <- list(m, seed = 11, warmup = 60, samples = 40, refresh = 0)
  together <- do.call(sample_model, c(args, list(chains = 4)))
  for (k in 1:4) {
    alone <- do.call(sample_model, c(args, list(chains = 1, chain_id = k)))
    expect_identical(alone$draws[, 1, ], together$draws[, k, ])
    expect_identical(alone$sampler[, 1, ], together$sampler[, k, ])
    expect_identical(alone$unconstrained[, 1, ], together$unconstrained[, k, ])
    expect_identical(alone$step_size, together$step_size[k])
    expect_identical(alone$chain_id, as.integer(k))
  }
  expect_identical(together$chain_id, 1L)
})

test_that("chain_id continues across chains and defaults to 1", {
  skip_without_runtime()
  m <- chain_id_model()
  fit <- sample_model(m, chains = 3, chain_id = 5, seed = 2, warmup = 20,
                      samples = 10, refresh = 0)
  expect_identical(fit$chain_id, 5L)
  tail <- sample_model(m, chains = 2, chain_id = 7, seed = 2, warmup = 20,
                       samples = 10, refresh = 0)
  expect_identical(fit$draws[, 3, ], tail$draws[, 1, ])
})

test_that("chain_id is validated", {
  skip_without_runtime()
  m <- chain_id_model()
  for (bad in list(0, -1, 1.5, NA, NA_integer_, c(1, 2), "1", Inf, TRUE,
                   .Machine$integer.max))
    expect_error(sample_model(m, chains = 2, chain_id = bad, warmup = 5,
                              samples = 5, refresh = 0), "chain_id")
})

test_that("progress and timing report the chain ids in use", {
  skip_without_runtime()
  m <- chain_id_model()
  text <- capture.output(
    sample_model(m, chains = 2, chain_id = 3, seed = 7, warmup = 2,
                 samples = 2, init_radius = 0, parallel_chains = 1,
                 refresh = 1))
  expect_true(any(grepl("^Chain \\[3\\] Iteration:", text)))
  expect_true(any(grepl("^Chain \\[4\\] Iteration:", text)))
  expect_false(any(grepl("^Chain \\[[12]\\] ", text)))
  expect_true(any(grepl("^Chain \\[4\\] Elapsed Time", text)))
})

test_that("fixed_param chains follow chain_id", {
  skip_without_runtime()
  m <- chain_id_model()
  together <- sample_model(m, fixed_param = TRUE, chains = 3, seed = 4,
                           samples = 10, refresh = 0)
  alone <- sample_model(m, fixed_param = TRUE, chains = 1, chain_id = 3,
                        seed = 4, samples = 10, refresh = 0)
  expect_identical(alone$draws[, 1, ], together$draws[, 3, ])
  expect_identical(alone$chain_id, 3L)
})

test_that("Pathfinder starts are keyed on the first chain id", {
  skip_without_runtime()
  m <- chain_id_model()
  fit <- sample_model(m, chains = 1, chain_id = 2, seed = 5, warmup = 30,
                      samples = 10, refresh = 0, pathfinder_init = list())
  starts <- .Call("stanli_r_pathfinder_inits", m$ptr, 5L, 1L,
                  stanli:::.pathfinder_init_options(list()), 2L)
  explicit <- sample_model(m, chains = 1, chain_id = 2, seed = 5, warmup = 30,
                           samples = 10, refresh = 0, init = starts)
  expect_identical(fit$draws, explicit$draws)
})

test_that("sampling never touches the caller's random stream", {
  skip_without_runtime()
  m <- chain_id_model()
  set.seed(21)
  before <- random_state()
  sample_model(m, chains = 2, seed = 3, warmup = 10, samples = 5, refresh = 0)
  sample_model(m, chains = 2, seed = 3, warmup = 10, samples = 5, refresh = 0,
               pathfinder_init = list())
  sample_model(m, chains = 2, seed = 3, samples = 5, refresh = 0,
               fixed_param = TRUE)
  expect_identical(random_state(), before)
  without_random_state({
    sample_model(m, chains = 1, seed = 3, warmup = 10, samples = 5,
                 refresh = 0)
    expect_null(random_state())
  })
})

test_that("a model's variables and columns come from the runtime", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real mu; vector[2] v; }
    transformed parameters {
      array[2] vector[3] tp;
      for (i in 1:2) tp[i] = rep_vector(mu, 3);
    }
    model { mu ~ normal(0, 1); v ~ normal(0, 1); }
    generated quantities { matrix[2, 3] m = rep_matrix(mu, 2, 3); }")
  expect_identical(model$variables,
                   list(mu = integer(0), v = 2L, tp = c(2L, 3L),
                        m = c(2L, 3L)))
  expect_identical(model$columns[1:6],
                   c("mu", "v[1]", "v[2]", "tp[1,1]", "tp[2,1]", "tp[1,2]"))
  expect_identical(parameter_names(model), c("mu", "v"))
  expect_identical(parameter_names(model, scalars = TRUE),
                   c("mu", "v[1]", "v[2]"))
})

test_that("tuple columns have the names cmdstanr gives them", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real mu; }
    transformed parameters {
      tuple(real, tuple(real, vector[2])) tp = (mu, (2 * mu, [mu, 3 * mu]'));
    }
    model { mu ~ normal(0, 1); }
    generated quantities {
      tuple(real, tuple(int, real)) q = (mu, (2, mu));
      tuple(real, vector[3]) c = (mu, [1, 2, 3]');
      array[2] tuple(real, real) g;
      for (i in 1:2) g[i] = (i * mu, i);
      array[2, 2] tuple(real, matrix[2, 2]) h;
      for (i in 1:2) for (j in 1:2) h[i, j] = (i + j, rep_matrix(mu, 2, 2));
    }")
  # The CmdStan 2.40.0 CSV header of this model, and the names cmdstanr 0.9.0
  # gives its columns in draws(), summary() and as_draws_df().
  csv <- c("lp__", "mu", "tp:1", "tp:2:1", "tp:2:2.1", "tp:2:2.2", "q:1",
           "q:2:1", "q:2:2", "c:1", "c:2.1", "c:2.2", "c:2.3", "g.1:1",
           "g.1:2", "g.2:1", "g.2:2", "h.1.1:1", "h.1.1:2.1.1",
           "h.1.1:2.2.1", "h.1.1:2.1.2", "h.1.1:2.2.2", "h.2.1:1",
           "h.2.1:2.1.1", "h.2.1:2.2.1", "h.2.1:2.1.2", "h.2.1:2.2.2",
           "h.1.2:1", "h.1.2:2.1.1", "h.1.2:2.2.1", "h.1.2:2.1.2",
           "h.1.2:2.2.2", "h.2.2:1", "h.2.2:2.1.1", "h.2.2:2.2.1",
           "h.2.2:2.1.2", "h.2.2:2.2.2")
  cmdstanr <- c("lp__", "mu", "tp:1", "tp:2:1", "tp:2:2[1]", "tp:2:2[2]",
                "q:1", "q:2:1", "q:2:2", "c:1", "c:2[1]", "c:2[2]", "c:2[3]",
                "g[1:1]", "g[1:2]", "g[2:1]", "g[2:2]", "h[1,1:1]",
                "h[1,1:2,1,1]", "h[1,1:2,2,1]", "h[1,1:2,1,2]", "h[1,1:2,2,2]",
                "h[2,1:1]", "h[2,1:2,1,1]", "h[2,1:2,2,1]", "h[2,1:2,1,2]",
                "h[2,1:2,2,2]", "h[1,2:1]", "h[1,2:2,1,1]", "h[1,2:2,2,1]",
                "h[1,2:2,1,2]", "h[1,2:2,2,2]", "h[2,2:1]", "h[2,2:2,1,1]",
                "h[2,2:2,2,1]", "h[2,2:2,1,2]", "h[2,2:2,2,2]")
  expect_identical(model$columns, cmdstanr[-1])
  fit <- sample_model(model, chains = 1, warmup = 20, samples = 5, seed = 1,
                      refresh = 0)
  expect_identical(dimnames(fit$draws)[[3]], cmdstanr[-1])
  skip_if_not_installed("posterior")
  cfit <- as_cstanfit(fit)
  expect_identical(posterior::variables(cfit$draws()), cmdstanr)
  expect_identical(cfit$summary()$variable, cmdstanr)
  expect_identical(posterior::variables(cfit$draws(variables = "g")),
                   cmdstanr[startsWith(cmdstanr, "g[")])
  expect_identical(posterior::variables(cfit$draws(variables = "h")),
                   cmdstanr[startsWith(cmdstanr, "h[")])
  expect_identical(posterior::variables(posterior::as_draws_array(fit)), cmdstanr[-1])
  expect_identical(setdiff(names(posterior::as_draws_df(posterior::as_draws_array(fit))),
                           c(".chain", ".iteration", ".draw")),
                   cmdstanr[-1])
  skip_if_not_installed("rstan")
  sf <- as_stanfit(fit)
  expect_identical(sf@sim$fnames_oi, c(cmdstanr[-1], "lp__"))
  expect_identical(names(sf@sim$samples[[1]]), c(csv[-1], "lp__"))
})

test_that("tuple variables group under their base names", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real mu; }
    transformed parameters {
      tuple(real, tuple(real, vector[2])) tp = (1.5, (2.5, [3.5, 4.5]'));
    }
    model { mu ~ normal(0, 1); }
    generated quantities {
      tuple(real, tuple(int, real)) q = (5, (6, 7.5));
      tuple(real, vector[3]) c = (8, [9, 10, 11]');
      array[2] tuple(real, real) g;
      for (i in 1:2) g[i] = (10 * i + 0.5, 10 * i + 0.25);
      array[2, 2] tuple(real, matrix[2, 2]) h;
      for (i in 1:2) for (j in 1:2)
        h[i, j] = (10 * i + j, [[1, 2], [3, 4]] * (10 * i + j));
      tuple(real, array[2] tuple(int, vector[2])) w =
        (1, {(2, [3, 4]'), (5, [6, 7]')});
      matrix[2, 2] m = [[1, 2], [3, 4]];
    }")
  fit <- sample_model(model, chains = 2, warmup = 20, samples = 3, seed = 1,
                      refresh = 0)
  expect_identical(parameter_names(model), "mu")
  skip_if_not_installed("posterior")
  cfit <- as_cstanfit(fit)
  # cmdstanr 0.9.0 lists the slots of a plain tuple (tp:1, tp:2:1, tp:2:2)
  # and gives arrays of tuples NA sizes; these are the base names and sizes.
  metadata <- cfit$metadata()
  expect_identical(metadata$stan_variables,
                   c("lp__", "mu", "tp", "q", "c", "g", "h", "w", "m"))
  expect_identical(metadata$stan_variable_sizes,
                   list(lp__ = 1L, mu = 1L, tp = 1L, q = 1L, c = 1L, g = 2L,
                        h = c(2L, 2L), w = 1L, m = c(2L, 2L)))
  expect_identical(posterior::variables(cfit$draws(variables = "tp")),
                   c("tp:1", "tp:2:1", "tp:2:2[1]", "tp:2:2[2]"))
  expect_identical(posterior::variables(cfit$draws(variables = "w")),
                   c("w:1", "w:2[1:1]", "w:2[1:2,1]", "w:2[1:2,2]",
                     "w:2[2:1]", "w:2[2:2,1]", "w:2[2:2,2]"))
  expect_identical(cfit$summary("q")$variable, c("q:1", "q:2:1", "q:2:2"))

  # nest_tuple_slots() gives a tuple as CmdStan's JSON shape, a list keyed
  # "1", "2"; an array of tuples puts its array dims after the draws, before
  # each slot's own dims.
  schema <- stanli:::fit_variable_schema(fit)
  flat <- matrix(fit$draws, nrow = dim(fit$draws)[1L] * dim(fit$draws)[2L])
  bases <- stanli:::column_base(names(schema$variables))
  ex <- lapply(stats::setNames(nm = c("tp", "q", "g", "h", "w")), function(par) {
    slots <- names(schema$variables)[bases == par]
    stanli:::nest_tuple_slots(lapply(stats::setNames(nm = slots), function(slot) {
      index <- match(schema$columns[schema$col_vars == slot], fit$columns)
      array(flat[, index], dim = c(nrow(flat), schema$variables[[slot]]))
    }))
  })
  expect_identical(names(ex$tp), c("1", "2"))
  expect_equal(ex$tp[["2"]][["2"]][1, ], c(3.5, 4.5))
  expect_identical(dim(ex$tp[["2"]][["2"]]), c(6L, 2L))
  expect_equal(as.vector(ex$q[["2"]][["1"]]), rep(6, 6))
  expect_equal(ex$g[["1"]][2, ], c(10.5, 20.5))
  expect_equal(ex$g[["2"]][2, ], c(10.25, 20.25))
  expect_identical(dim(ex$h[["1"]]), c(6L, 2L, 2L))
  expect_equal(ex$h[["1"]][1, , ], rbind(c(11, 12), c(21, 22)))
  expect_identical(dim(ex$h[["2"]]), c(6L, 2L, 2L, 2L, 2L))
  expect_equal(ex$h[["2"]][1, 2, 1, , ], rbind(c(21, 42), c(63, 84)))
  expect_equal(ex$h[["2"]][1, 1, 2, , ], rbind(c(12, 24), c(36, 48)))
  expect_equal(ex$w[["2"]][["1"]][1, ], c(2, 5))
  expect_equal(ex$w[["2"]][["2"]][1, 2, ], c(6, 7))
})

test_that("tuple parameters take nested starting values", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real a; tuple(real, array[2] real<lower=0>) tp; }
    model { a ~ normal(0, 1); tp.1 ~ normal(0, 1); tp.2 ~ exponential(1); }")
  expect_identical(parameter_names(model), c("a", "tp"))
  tp <- list("1" = 0.5, "2" = c(1, 2))
  expect_equal(unconstrain(model, list(a = 1, tp = tp)),
               c(1, 0.5, 0, log(2)))
  expect_equal(unconstrain(model, list(a = 1, tp = tp, extra = 3),
                           ignore_unknown = TRUE),
               c(1, 0.5, 0, log(2)))
  expect_equal(unconstrain(model, list(tp = tp), partial = TRUE, seed = 1)[-1],
               c(0.5, 0, log(2)))
  drawn <- local({ set.seed(1); stats::runif(4, -2, 2) })
  expect_equal(unconstrain(model, list(a = 1), partial = TRUE, seed = 1),
               c(1, drawn[-1]))
})

# Runs `run()` under an elapsed time limit inside tryCatch(error = ), the way
# R.utils::withTimeout() does, and returns what the handler saw and what R
# printed to stderr.
under_time_limit <- function(run, seconds) {
  on.exit(setTimeLimit(elapsed = Inf), add = TRUE)
  caught <- NULL
  printed <- utils::capture.output(type = "message", tryCatch({
    setTimeLimit(elapsed = seconds, transient = TRUE)
    run()
  }, error = function(e) caught <<- conditionMessage(e)))
  setTimeLimit(elapsed = Inf)
  list(caught = caught, printed = printed)
}

# Rosenbrock, so the optimizer takes many iterations, with a loop that makes
# each gradient take about a quarter of a second.
slow_gradient_model <- function() {
  stanli_model(code = "
    parameters { vector[2] x; }
    model {
      real s = 0;
      for (i in 1:50000000) s += 1e-300 * i * x[1];
      target += -(square(1 - x[1]) + 100 * square(x[2] - square(x[1])))
                + 1e-300 * s;
    }")
}

test_that("a time limit during sampling is raised as that error", {
  skip_without_runtime()
  model <- stanli_model(
    code = "parameters { vector[100] x; } model { x ~ std_normal(); }")
  out <- under_time_limit(function()
    sample_model(model, chains = 1, warmup = 1e6, samples = 1e6, refresh = 0),
    seconds = 1)
  expect_match(out$caught, "time limit")
  expect_identical(out$printed, character(0))
})

test_that("a time limit during optimization or Pathfinder is raised as that error", {
  skip_without_runtime()
  model <- slow_gradient_model()
  out <- under_time_limit(function() optimize_model(model), seconds = 0.5)
  expect_match(out$caught, "time limit")
  expect_identical(out$printed, character(0))
  out <- under_time_limit(function() pathfinder_model(model, draws = 10),
                          seconds = 0.5)
  expect_match(out$caught, "time limit")
  expect_identical(out$printed, character(0))
})

test_that("a list of named starting values points to unconstrain()", {
  skip_without_runtime()
  # A list of three scalars used to be flattened and read as unconstrained
  # values, so tau = 0.5 started at log(tau) = 0.5.
  m <- stanli_model(code = "
    parameters { real mu; real<lower=0> tau; real z; }
    model { mu ~ normal(0, 1); tau ~ normal(0, 1); z ~ normal(0, 1); }")
  init <- list(mu = 0.1, tau = 0.5, z = 0.2)
  hint <- "init is a list. Starting values here are on the unconstrained scale"
  expect_error(sample_model(m, chains = 1, warmup = 10, samples = 10,
                            refresh = 0, init = init), hint, fixed = TRUE)
  expect_error(sample_model(m, chains = 1, samples = 5, fixed_param = TRUE,
                            refresh = 0, init = init), hint, fixed = TRUE)
  expect_error(optimize_model(m, init = init), hint, fixed = TRUE)
  expect_error(pathfinder_model(m, init = init), hint, fixed = TRUE)
  expect_error(sample_model(m, chains = 1, warmup = 10, samples = 10,
                            refresh = 0, init = init),
               "unconstrain(model, init)", fixed = TRUE)
  start <- unconstrain(m, init)
  expect_equal(start, c(0.1, log(0.5), 0.2))
  fit <- sample_model(m, chains = 1, warmup = 10, samples = 10, refresh = 0,
                      init = start, show_messages = FALSE)
  expect_s3_class(fit, "stanli_fit")
})

test_that("summary() and stanli_diagnose() exclude saved warmup draws", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real mu; real<lower=0> sigma; }
    model { mu ~ normal(0, 1); sigma ~ exponential(1); }")
  for (thin in c(1L, 3L)) {
    fit_no_w <- sample_model(model, chains = 2, seed = 11, warmup = 60,
                             samples = 90, thin = thin, save_warmup = FALSE,
                             refresh = 0, show_messages = FALSE)
    fit_with_w <- sample_model(model, chains = 2, seed = 11, warmup = 60,
                               samples = 90, thin = thin, save_warmup = TRUE,
                               refresh = 0, show_messages = FALSE)
    expect_gt(fit_with_w$warmup_draws, 0L)
    expect_identical(summary(fit_with_w), summary(fit_no_w))
    diag_no_w <- paste(capture.output(print(stanli_diagnose(fit_no_w))),
                       collapse = "\n")
    diag_with_w <- paste(capture.output(print(stanli_diagnose(fit_with_w))),
                         collapse = "\n")
    expect_identical(diag_with_w, diag_no_w)
  }
})

test_that("partial unconstrain skips transformed parameters/gq and preserves wa_rng and .Random.seed", {
  skip_without_runtime()
  code_reject_tp <- "
    parameters { real a; real<lower=0> b; real<lower=a> c; }
    transformed parameters {
      real check_tp = a;
      reject(\"transformed parameters must not run during partial init\");
    }
    model { a ~ std_normal(); b ~ exponential(1); c ~ normal(a, 1); }
    generated quantities { real g = normal_rng(0, 1); }"
  m <- stanli_model(code = code_reject_tp, seed = 99)

  # Preserve .Random.seed when seed is given
  set.seed(12345)
  seed_before <- .Random.seed
  drawn <- local({ set.seed(7); stats::runif(3, -2, 2) })
  set.seed(12345)
  c_val <- drawn[1L] + exp(0.5)
  got <- unconstrain(m, list(c = c_val), partial = TRUE, seed = 7)
  expect_identical(.Random.seed, seed_before)
  expect_equal(got, c(drawn[1L], drawn[2L], 0.5))

  # Supplying c below omitted a (drawn[1L]) must be rejected
  expect_error(
    unconstrain(m, list(c = drawn[1L] - 0.1), partial = TRUE, seed = 7),
    "c"
  )

  # Verify wa_rng is not mutated by partial unconstrain
  code_gq <- "
    parameters { real a; real<lower=0> b; }
    model { a ~ std_normal(); b ~ exponential(1); }
    generated quantities { real g = normal_rng(0, 1); }"
  m1 <- stanli_model(code = code_gq, seed = 55)
  m2 <- stanli_model(code = code_gq, seed = 55)
  q <- unconstrain(m1, list(a = 0.25), partial = TRUE, seed = 13)
  w1 <- .Call("stanli_r_write_array", m1$ptr, q)
  w2 <- .Call("stanli_r_write_array", m2$ptr, q)
  expect_identical(w1, w2)
})

test_that("partial unconstrain handles arrays of tuples with downstream parameter-dependent bounds", {
  skip_without_runtime()
  code <- "
    parameters {
      tuple(real, real<lower=0>) t;
      array[2] tuple(real, vector<lower=0>[2]) at;
      real<lower=at[2].1> after_at;
    }
    model {
      t.1 ~ std_normal(); t.2 ~ exponential(1);
      for (i in 1:2) { at[i].1 ~ std_normal(); at[i].2 ~ exponential(1); }
      after_at ~ normal(at[2].1, 1);
    }"
  m <- stanli_model(code = code)
  drawn <- local({ set.seed(19); stats::runif(9, -2, 2) })
  after_val <- drawn[6L] + exp(0.4)
  got <- unconstrain(m, list(after_at = after_val), partial = TRUE, seed = 19)
  expect_equal(got[1:8], drawn[1:8])
  expect_equal(got[9L], 0.4)
  expect_error(
    unconstrain(m, list(after_at = drawn[6L] - 0.5), partial = TRUE, seed = 19),
    "after_at"
  )
})

test_that("partial unconstrain preserves full-init fast path and enforces whole-tuple R lists", {
  skip_without_runtime()
  code <- "
    parameters {
      real a;
      tuple(real, tuple(real, real<lower=0>)) nt;
    }
    model {
      a ~ std_normal();
      nt.1 ~ std_normal();
      nt.2.1 ~ std_normal();
      nt.2.2 ~ exponential(1);
    }"
  m <- stanli_model(code = code)
  full_val <- list(a = 0.25, nt = list("1" = -0.5, "2" = list("1" = 1.25, "2" = 2)))
  want <- c(0.25, -0.5, 1.25, log(2))

  # Complete list with partial = TRUE skips RNG draw (does not advance .Random.seed
  # and does not fail on unused seed = NA).
  set.seed(42)
  seed_before <- .Random.seed
  expect_equal(unconstrain(m, full_val, partial = TRUE), want)
  expect_identical(.Random.seed, seed_before)
  expect_equal(unconstrain(m, full_val, partial = TRUE, seed = NA), want)

  # Whole-tuple omission draws nt from fallback_q; incomplete tuple list is rejected.
  drawn <- local({ set.seed(31); stats::runif(4, -2, 2) })
  expect_equal(unconstrain(m, list(a = 0.25), partial = TRUE, seed = 31),
               c(0.25, drawn[-1L]))
  expect_error(
    unconstrain(m, list(a = 0.25, nt = list("1" = -0.5)), partial = TRUE, seed = 31),
    "tuple with 2 elements"
  )
})

test_that("partial unconstrain treats omitted zero-size parameters as complete", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real x; vector[0] z; }
    model { x ~ std_normal(); }")
  set.seed(101)
  seed_before <- .Random.seed
  expect_equal(unconstrain(m, list(x = 1.25), partial = TRUE), 1.25)
  expect_identical(.Random.seed, seed_before)
  expect_equal(unconstrain(m, list(x = 1.25), partial = TRUE, seed = NA), 1.25)
  hopeless <- stanli_model(code = "
    parameters { real x; vector[0] z; }
    model { reject(\"always\"); }")
  expect_error(
    stanli:::rstan_init(hopeless, list(x = 1.25), chains = 1, seed = 1),
    "No usable starting values in 1 attempt"
  )
})

test_that("_R_CHECK_LIMIT_CORES_ caps default parallel_chains to min(chains, 2L)", {
  old <- Sys.getenv("_R_CHECK_LIMIT_CORES_", unset = NA_character_)
  on.exit(if (is.na(old)) Sys.unsetenv("_R_CHECK_LIMIT_CORES_") else
    Sys.setenv("_R_CHECK_LIMIT_CORES_" = old), add = TRUE)

  Sys.unsetenv("_R_CHECK_LIMIT_CORES_")
  expect_identical(stanli:::default_parallel_chains(1L), 1L)
  expect_identical(stanli:::default_parallel_chains(4L), 4L)

  Sys.setenv("_R_CHECK_LIMIT_CORES_" = "true")
  expect_identical(stanli:::default_parallel_chains(1L), 1L)
  expect_identical(stanli:::default_parallel_chains(2L), 2L)
  expect_identical(stanli:::default_parallel_chains(4L), 2L)

  captured <- NULL
  testthat::local_mocked_bindings(
    stanli_model = function(...) structure(list(n_unconstrained = 1L), class = "stanli_model"),
    sample_model = function(..., parallel_chains) {
      captured <<- parallel_chains
      list(parallel_chains = parallel_chains)
    },
    as_cstanfit = identity,
    .package = "stanli"
  )

  stanli:::sample_cstan("parameters { real x; } model { x ~ std_normal(); }", chains = 4)
  expect_identical(captured, 2L)

  stanli:::sample_cstan("parameters { real x; } model { x ~ std_normal(); }",
               chains = 4, parallel_chains = 4)
  expect_identical(captured, 4)

  Sys.unsetenv("_R_CHECK_LIMIT_CORES_")
  stanli:::sample_cstan("parameters { real x; } model { x ~ std_normal(); }", chains = 4)
  expect_identical(captured, 4L)
})

test_that("sample_model() and sample_more() cap default parallel_chains under _R_CHECK_LIMIT_CORES_", {
  old <- Sys.getenv("_R_CHECK_LIMIT_CORES_", unset = NA_character_)
  on.exit(if (is.na(old)) Sys.unsetenv("_R_CHECK_LIMIT_CORES_") else
    Sys.setenv("_R_CHECK_LIMIT_CORES_" = old), add = TRUE)

  real_check_integer <- stanli:::check_integer
  captured_pc <- NULL
  capture_parallel <- function(value, name, ...) {
    if (identical(name, "parallel_chains")) {
      captured_pc <<- value
      stop("stop_after_parallel_chains", call. = FALSE)
    }
    real_check_integer(value, name, ...)
  }
  run_capture <- function(expr) {
    captured_pc <<- NULL
    expect_error(expr, "stop_after_parallel_chains")
    captured_pc
  }

  model <- structure(list(threads_per_chain = 1L, n_unconstrained = 1L),
                     class = "stanli_model")
  fit <- structure(
    list(chains = 4L, algorithm = "sampling", model = model,
         resume = vector("list", 4L)),
    class = "stanli_fit"
  )

  testthat::local_mocked_bindings(
    load_runtime = function(...) invisible(NULL),
    check_integer = capture_parallel,
    .package = "stanli"
  )

  Sys.setenv("_R_CHECK_LIMIT_CORES_" = "true")
  expect_identical(run_capture(sample_model(model, chains = 4, seed = 1L)), 2L)
  expect_identical(
    run_capture(sample_model(model, chains = 4, parallel_chains = 4, seed = 1L)),
    4
  )
  expect_identical(run_capture(sample_more(fit)), 2L)
  expect_identical(run_capture(sample_more(fit, parallel_chains = 4)), 4)

  Sys.unsetenv("_R_CHECK_LIMIT_CORES_")
  expect_identical(run_capture(sample_model(model, chains = 4, seed = 1L)), 4L)
  expect_identical(run_capture(sample_more(fit)), 4L)
})

test_that("discrete densities accept runtime integer outcomes in adaptive while loops", {
  skip_without_runtime()
  code <- "
    data { int<lower=0> start; }
    parameters { real eta; }
    model {
      int n = start;
      int terms_done = 0;
      while (terms_done < 5) {
        if (terms_done == 0) {
          target += neg_binomial_2_log_lpmf(n | eta, 2.0);
        } else {
          target += normal_lpdf(eta | n, 1.0);
        }
        if (eta > 0) break;
        n += 1;
        terms_done += 1;
      }
    }"
  unrolled_code <- "
    data { int<lower=0> start; }
    parameters { real eta; }
    model {
      target += neg_binomial_2_log_lpmf(start | eta, 2.0);
      if (eta <= 0) {
        target += normal_lpdf(eta | start + 1, 1.0);
        target += normal_lpdf(eta | start + 2, 1.0);
        target += normal_lpdf(eta | start + 3, 1.0);
        target += normal_lpdf(eta | start + 4, 1.0);
      }
    }"
  m <- stanli_model(code = code, data = list(start = 2L))
  ref <- stanli_model(code = unrolled_code, data = list(start = 2L))

  g_neg <- log_prob_grad(m, -0.2)
  r_neg <- log_prob_grad(ref, -0.2)
  expect_equal(g_neg$lp, -52.41599, tolerance = 1e-4)
  expect_equal(g_neg$grad, 19.63816, tolerance = 1e-4)
  expect_equal(g_neg$lp, r_neg$lp, tolerance = 1e-12)
  expect_equal(g_neg$grad, r_neg$grad, tolerance = 1e-12)

  g_pos <- log_prob_grad(m, 0.5)
  r_pos <- log_prob_grad(ref, 0.5)
  expect_equal(g_pos$lp, r_pos$lp, tolerance = 1e-12)
  expect_equal(g_pos$grad, r_pos$grad, tolerance = 1e-12)

  long_code <- "
    data { int<lower=0> start; }
    parameters { real eta; }
    model {
      int n = start;
      int terms_done = 0;
      while (terms_done < 50) {
        target += neg_binomial_2_log_lpmf(n | eta, 2.0);
        if (eta > 0) break;
        n += 1;
        terms_done += 1;
      }
    }"
  m_long <- stanli_model(code = long_code, data = list(start = 2L))
  g_long_neg <- log_prob_grad(m_long, -0.2)
  g_long_pos <- log_prob_grad(m_long, 0.5)
  expect_true(is.finite(g_long_neg$lp) && is.finite(g_long_neg$grad))
  expect_equal(g_long_pos$lp, log_prob_grad(ref, 0.5)$lp, tolerance = 1e-12)
  expect_equal(g_long_pos$grad, log_prob_grad(ref, 0.5)$grad, tolerance = 1e-12)
})
