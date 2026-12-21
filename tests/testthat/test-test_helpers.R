# Tests for the exported downstream test helpers (?stanli_testing). Most use
# summary tables and synthetic 'posterior' draws, so they need no runtime;
# the last block runs real fits when a runtime is installed.

summary_df <- function(variable, mean, mcse_mean, sd = 1) {
  data.frame(variable = variable, mean = mean, mcse_mean = mcse_mean,
             sd = sd, stringsAsFactors = FALSE)
}

# A draws_array with iid normal columns (so R-hat is near 1 and ESS near
# the number of draws), plus any extra columns given.
synthetic_draws <- function(n = 1000, chains = 4, means = c(a = 0, b = 5),
                            extra = list(), seed = 1) {
  skip_if_not_installed("posterior")
  set.seed(seed)
  cols <- lapply(means, function(m) rnorm(n * chains, m))
  cols <- c(cols, lapply(extra, function(x) rep_len(x, n * chains)))
  arr <- array(unlist(cols), c(n, chains, length(cols)),
               dimnames = list(NULL, NULL, names(cols)))
  posterior::as_draws_array(arr)
}

test_that("check results are classed logical scalars", {
  res <- stanli_check_log_prob_close(1, 1)
  expect_s3_class(res, "stanli_check_result")
  expect_true(is.logical(res) && length(res) == 1L)
  expect_true(isTRUE(res))
  expect_silent(stopifnot(res))
  expect_true(if (res) TRUE else FALSE)
  expect_type(attr(res, "message"), "character")
  expect_s3_class(attr(res, "details"), "data.frame")
  bad <- stanli_check_log_prob_close(1, 2)
  expect_false(isTRUE(bad))
  expect_error(stopifnot(bad), "is not TRUE")
  expect_identical(as.logical(bad), FALSE)
  # Downstream tests may write expect_true() on a result.
  expect_true(res)
  expect_failure(expect_true(bad))
})

test_that("print shows status, message and failing rows", {
  expect_output(print(stanli_check_log_prob_close(1, 1)), "passed")
  out <- capture.output(print(stanli_check_log_prob_close(c(1, 2), c(1, 3))))
  expect_match(out[1], "FAILED")
  expect_true(any(grepl("[2]", out, fixed = TRUE)))
  many <- stanli_check_log_prob_close(rep(0, 30), rep(1, 30))
  expect_output(print(many), "10 more failing rows")
})

# --- stanli_check_draws_close -------------------------------------------

test_that("draws_close passes within z * mcse and fails beyond it", {
  s <- summary_df(c("mu", "tau"), c(0.1, 3.2), c(0.05, 0.1))
  res <- stanli_check_draws_close(s, c(mu = 0, tau = 3), abs_tol = 0,
                                  rel_tol = 0)
  expect_true(isTRUE(res))
  d <- attr(res, "details")
  expect_named(d, c("variable", "actual", "expected", "diff", "mcse",
                    "bound", "ok"))
  expect_equal(d$bound, c(0.225, 0.45))
  expect_equal(d$diff, c(0.1, 0.2))
  res <- stanli_check_draws_close(s, c(mu = 0, tau = 3), z = 1,
                                  abs_tol = 0, rel_tol = 0)
  expect_false(isTRUE(res))
  expect_equal(attr(res, "details")$ok, c(FALSE, FALSE))
  expect_match(attr(res, "message"), "2 of 2 posterior means")
  expect_match(attr(res, "message"), "mu: mean 0.1, expected 0, mcse 0.05")
})

test_that("draws_close bound is the max of z * mcse, abs_tol, rel_tol", {
  s <- summary_df("x", 100.5, 0.01)
  # z * mcse = 0.045, abs_tol = 1e-3, rel_tol * 100 = 1: rel_tol decides.
  expect_true(isTRUE(stanli_check_draws_close(s, c(x = 100))))
  expect_false(isTRUE(stanli_check_draws_close(s, c(x = 100),
                                               rel_tol = 1e-3)))
  # abs_tol decides; the boundary itself passes.
  s <- summary_df("x", 0.5, 0)
  expect_true(isTRUE(stanli_check_draws_close(s, c(x = 0), abs_tol = 0.5)))
  expect_false(isTRUE(stanli_check_draws_close(s, c(x = 0),
                                               abs_tol = 0.4999)))
})

test_that("draws_close with z = 0 ignores the mcse", {
  s <- summary_df("x", 0.01, 1)
  expect_false(isTRUE(stanli_check_draws_close(s, c(x = 0), z = 0)))
  expect_true(isTRUE(stanli_check_draws_close(s, c(x = 0), z = 0,
                                              abs_tol = 0.01)))
})

test_that("draws_close fails on a non-finite mean or mcse", {
  s <- summary_df(c("a", "b", "c"), c(NaN, 0, NA), c(0.1, NaN, 0.1))
  res <- stanli_check_draws_close(s, c(a = 0, b = 0, c = 0))
  expect_false(isTRUE(res))
  expect_equal(attr(res, "details")$ok, c(FALSE, FALSE, FALSE))
  msg <- attr(res, "message")
  expect_match(msg, "a: .*posterior mean is not finite")
  expect_match(msg, "b: .*MCSE is not finite")
})

test_that("draws_close treats a constant variable as having mcse 0", {
  s <- summary_df(c("c", "d"), c(3, 3), c(NaN, NaN), sd = c(0, 0))
  res <- stanli_check_draws_close(s, c(c = 3, d = 3.5))
  expect_equal(attr(res, "details")$ok, c(TRUE, FALSE))
  expect_equal(attr(res, "details")$mcse, c(0, 0))
})

test_that("draws_close reports variables missing from the fit", {
  s <- summary_df(c("mu", "tau"), c(0, 1), c(0.1, 0.1))
  res <- stanli_check_draws_close(s, c(mu = 0, sigma = 1, "theta[1]" = 2))
  expect_false(isTRUE(res))
  expect_match(attr(res, "message"),
               "not found in fit: sigma, theta\\[1\\] \\(fit has: mu, tau\\)")
  expect_equal(attr(res, "details")$ok, c(TRUE, FALSE, FALSE))

  empty <- data.frame(variable = character(0), mean = numeric(0),
                      mcse_mean = numeric(0), stringsAsFactors = FALSE)
  res_empty <- stanli_check_draws_close(empty, c(mu = 0, tau = 1))
  expect_false(isTRUE(res_empty))
  expect_match(attr(res_empty, "message"), "not found in fit: mu, tau")
  expect_equal(attr(res_empty, "details")$ok, c(FALSE, FALSE))
})

test_that("draws_close takes unnamed expected values with variables", {
  s <- summary_df(c("mu", "tau"), c(0, 1), c(0.1, 0.1))
  expect_true(isTRUE(stanli_check_draws_close(s, c(1, 0),
                                              variables = c("tau", "mu"))))
  res <- stanli_check_draws_close(s, c(tau = 1, mu = 0),
                                  variables = c("mu", "tau"))
  expect_equal(attr(res, "details")$variable, c("mu", "tau"))
  expect_true(isTRUE(res))
})

test_that("draws_close validates its arguments", {
  s <- summary_df("mu", 0, 0.1)
  expect_error(stanli_check_draws_close(s, numeric(0)), "non-empty numeric")
  expect_error(stanli_check_draws_close(s, "a"), "non-empty numeric")
  expect_error(stanli_check_draws_close(s, 0), "must be named")
  expect_error(stanli_check_draws_close(s, c(0, 1), variables = "mu"),
               "1 names but expected has 2 values")
  expect_error(stanli_check_draws_close(s, c(mu = NA)), "finite.*mu")
  expect_error(stanli_check_draws_close(s, c(mu = Inf)), "finite.*mu")
  expect_error(stanli_check_draws_close(s, c(mu = 0, mu = 1)),
               "more than once: mu")
  expect_error(stanli_check_draws_close(s, c(mu = 0), variables = "tau"),
               "same variables")
  expect_error(stanli_check_draws_close(s, stats::setNames(0, "")),
               "needs a name")
  expect_error(stanli_check_draws_close(s, matrix(0, 2, 2)), "not a matrix")
  for (arg in c("z", "abs_tol", "rel_tol")) {
    for (bad in list(-1, NA_real_, Inf, c(1, 2), "1")) {
      args <- list(s, c(mu = 0))
      args[[arg]] <- bad
      expect_error(do.call(stanli_check_draws_close, args),
                   paste(arg, "must be a single non-negative finite number"))
    }
  }
  expect_error(stanli_check_draws_close(data.frame(variable = "mu"),
                                        c(mu = 0)), "missing: mean, mcse_mean")
  expect_error(stanli_check_draws_close(list(1), c(mu = 0)),
               "fit must be a stanli_fit")
})

test_that("draws_close reads posterior draws objects", {
  draws <- synthetic_draws()
  expect_true(isTRUE(stanli_check_draws_close(draws, c(a = 0, b = 5))))
  res <- stanli_check_draws_close(draws, c(a = 0, b = 5.5))
  expect_equal(attr(res, "details")$ok, c(TRUE, FALSE))
  df <- posterior::as_draws_df(draws)
  expect_true(isTRUE(stanli_check_draws_close(df, c(a = 0))))
  s <- posterior::summarise_draws(draws, "mean", "mcse_mean")
  expect_true(isTRUE(stanli_check_draws_close(s, c(a = 0, b = 5))))
  # posterior's default summary has no MCSE, so it cannot be checked.
  expect_error(stanli_check_draws_close(posterior::summarise_draws(draws),
                                        c(a = 0)), "missing: mcse_mean")
})

test_that("expect_stanli_draws_close reports to testthat", {
  s <- summary_df("mu", 0.1, 0.05)
  expect_success(out <- expect_stanli_draws_close(s, c(mu = 0)))
  expect_identical(out, s)
  expect_failure(expect_stanli_draws_close(s, c(mu = 1)),
                 "mu: mean 0.1, expected 1")
})

# --- stanli_check_log_prob_close -----------------------------------------

test_that("log_prob_close passes within max(abs_tol, rel_tol * |e|)", {
  expect_true(isTRUE(stanli_check_log_prob_close(-1234.5678,
                                                 -1234.5678 + 1e-3)))
  expect_false(isTRUE(stanli_check_log_prob_close(-1234.5678,
                                                  -1234.5678 + 1e-1)))
  expect_true(isTRUE(stanli_check_log_prob_close(1e-7, 0)))
  expect_false(isTRUE(stanli_check_log_prob_close(1e-5, 0)))
  # The boundary passes: |diff| = abs_tol exactly.
  expect_true(isTRUE(stanli_check_log_prob_close(0.5, 0, abs_tol = 0.5,
                                                 rel_tol = 0)))
  expect_false(isTRUE(stanli_check_log_prob_close(0.5, 0, abs_tol = 0.25,
                                                  rel_tol = 0)))
  # Zero tolerances demand equality.
  expect_true(isTRUE(stanli_check_log_prob_close(2, 2, 0, 0)))
  expect_false(isTRUE(stanli_check_log_prob_close(2, 2 + 2^-51, 0, 0)))
})

test_that("log_prob_close allows the rounding of reordered sums", {
  set.seed(3)
  x <- rnorm(1e4, sd = 10)
  forward <- sum(x)
  pairwise <- function(v) if (length(v) <= 8L) sum(v) else {
    h <- length(v) %/% 2L
    pairwise(v[seq_len(h)]) + pairwise(v[-seq_len(h)])
  }
  expect_true(isTRUE(stanli_check_log_prob_close(pairwise(rev(x)),
                                                 forward)))
})

test_that("log_prob_close handles NA, NaN and infinities", {
  check <- function(a, e) isTRUE(stanli_check_log_prob_close(a, e))
  expect_true(check(Inf, Inf))
  expect_true(check(-Inf, -Inf))
  expect_false(check(Inf, -Inf))
  expect_false(check(-Inf, 0))
  expect_false(check(1e300, Inf))
  expect_true(check(NaN, NaN))
  expect_true(check(NA, NaN))
  expect_false(check(NaN, 0))
  expect_false(check(0, NaN))
  expect_false(check(NA, Inf))
  res <- stanli_check_log_prob_close(c(0, -Inf, NaN), c(0, -Inf, NaN))
  expect_equal(attr(res, "details")$diff, c(0, 0, 0))
  expect_match(attr(res, "message"), "max abs diff 0")
})

test_that("log_prob_close compares vectors, matrices and arrays", {
  m <- matrix(1:6 / 7, 2, 3)
  expect_true(isTRUE(stanli_check_log_prob_close(m, m + 1e-8)))
  bad <- m
  bad[2, 3] <- bad[2, 3] + 1
  res <- stanli_check_log_prob_close(bad, m)
  expect_false(isTRUE(res))
  expect_match(attr(res, "message"), "1 of 6 values")
  expect_match(attr(res, "message"), "worst at \\[2,3\\]")
  expect_equal(attr(res, "details")$index[6], "[2,3]")
  a <- array(0, c(2, 2, 2))
  expect_true(isTRUE(stanli_check_log_prob_close(a, a)))
  # A one-dimensional array has the shape of a vector of its length.
  expect_true(isTRUE(stanli_check_log_prob_close(array(1:3, 3), 1:3)))
})

test_that("log_prob_close reports the worst value and both maxima", {
  res <- stanli_check_log_prob_close(c(1, 2.1, 100, 0),
                                     c(1, 2, 101, NaN))
  msg <- attr(res, "message")
  expect_match(msg, "3 of 4 values")
  expect_match(msg, "worst at \\[4\\]")
  expect_match(msg, "max abs diff 1,")
  expect_match(msg, "max rel diff 0.05")
  res <- stanli_check_log_prob_close(c(1, 2.1, 100), c(1, 2, 101))
  expect_match(attr(res, "message"), "worst at \\[2\\]")
  d <- attr(res, "details")
  expect_named(d, c("index", "actual", "expected", "diff", "rel_diff",
                    "bound", "ok"))
  expect_equal(d$rel_diff, c(0, 0.05, 1 / 101))
})

test_that("log_prob_close fails on shape and name mismatches", {
  msg <- function(a, e) {
    res <- stanli_check_log_prob_close(a, e)
    expect_false(isTRUE(res))
    attr(res, "message")
  }
  expect_match(msg(1:3, 1:2), "actual has length 3 but expected has length 2")
  expect_match(msg(matrix(0, 2, 3), matrix(0, 3, 2)),
               "actual has dim 2x3 but expected has dim 3x2")
  expect_match(msg(matrix(0, 2, 3), numeric(6)), "dim 2x3 .* dim 6")
  expect_match(msg(c(a = 1, b = 2), c(b = 1, a = 2)), "names differ")
  expect_match(msg(list(lp = 1), 1), "actual is a list")
  expect_match(msg(list(lp = 1, grad = 2), list(lp = 1)),
               "2 list elements but expected has 1")
  expect_match(msg(list(lp = 1, grad = 2), list(lp = 1, g = 2)),
               "list names differ")
  expect_match(msg(list(lp = 1, grad = 1:2), list(lp = 1, grad = 1:3)),
               "element grad: actual has length 2")
  # Names on one side only are fine.
  expect_true(isTRUE(stanli_check_log_prob_close(c(a = 1), 1)))
})

test_that("log_prob_close compares lists such as log_prob_grad() output", {
  a <- list(lp = -10.5, grad = c(0.25, -1))
  e <- list(lp = -10.5 + 1e-8, grad = c(0.25, -1 - 1e-8))
  res <- stanli_check_log_prob_close(a, e)
  expect_true(isTRUE(res))
  expect_equal(attr(res, "details")$index, c("lp", "grad[1]", "grad[2]"))
  e$grad[2] <- -1.5
  res <- stanli_check_log_prob_close(a, e)
  expect_match(attr(res, "message"), "worst at grad\\[2\\]")
  named <- stanli_check_log_prob_close(list(values = c(mu = 1)),
                                       list(values = c(mu = 2)))
  expect_equal(attr(named, "details")$index, "values$mu")
  expect_error(stanli_check_log_prob_close(list(list(1)), list(list(1))),
               "list of lists")
})

test_that("log_prob_close validates its arguments", {
  expect_error(stanli_check_log_prob_close("1", 1), "actual must be numeric")
  expect_error(stanli_check_log_prob_close(1, TRUE), "expected must be numeric")
  expect_error(stanli_check_log_prob_close(data.frame(x = 1), 1),
               "actual must be numeric")
  expect_error(stanli_check_log_prob_close(list(), list()), "empty list")
  expect_error(stanli_check_log_prob_close(1, 1, abs_tol = -1), "abs_tol")
  expect_error(stanli_check_log_prob_close(1, 1, rel_tol = NA), "rel_tol")
  expect_true(isTRUE(stanli_check_log_prob_close(numeric(0), numeric(0))))
  m0 <- matrix(numeric(0), 0, 0)
  res_m0 <- stanli_check_log_prob_close(m0, m0)
  expect_true(isTRUE(res_m0))
  expect_equal(nrow(attr(res_m0, "details")), 0L)
})

test_that("expect_stanli_log_prob_close reports to testthat", {
  expect_success(out <- expect_stanli_log_prob_close(c(1, 2), c(1, 2)))
  expect_identical(out, c(1, 2))
  expect_failure(expect_stanli_log_prob_close(c(1, 2), c(1, 3)),
                 "worst at \\[2\\]")
})

# --- stanli_check_fit_ok -------------------------------------------------

test_that("fit_ok passes a well-mixed fit and skips constant variables", {
  draws <- synthetic_draws(extra = list(c = 3, lp__ = -1))
  res <- stanli_check_fit_ok(draws)
  expect_true(isTRUE(res))
  d <- attr(res, "details")
  expect_named(d, c("check", "variable", "value", "limit", "ok"))
  expect_setequal(unique(d$variable[d$variable != ""]), c("a", "b", "c"))
  expect_true("rhat (constant)" %in% d$check[d$variable == "c"])
  expect_true(is.na(d$value[d$check == "divergences"]))
  expect_match(attr(res, "message"), "records no divergences")
})

test_that("fit_ok fails on a large R-hat", {
  skip_if_not_installed("posterior")
  set.seed(2)
  n <- 500
  # Each chain sits at its own mean, so the chains disagree.
  x <- array(rnorm(n * 4) + rep(c(0, 0, 0, 5), each = n), c(n, 4, 1),
             dimnames = list(NULL, NULL, "a"))
  res <- stanli_check_fit_ok(posterior::as_draws_array(x))
  expect_false(isTRUE(res))
  expect_match(attr(res, "message"), "a: R-hat [0-9.]+ > 1.05")
  expect_true(isTRUE(stanli_check_fit_ok(posterior::as_draws_array(x),
                                         max_rhat = 100, min_ess = 0)))
})

test_that("fit_ok fails on a low ESS", {
  skip_if_not_installed("posterior")
  set.seed(4)
  n <- 1000
  # An AR(1) series with strong autocorrelation but stationary chains.
  ar <- matrix(0, n, 4)
  for (t in 2:n) ar[t, ] <- 0.99 * ar[t - 1, ] + rnorm(4, sd = 0.1)
  x <- array(ar, c(n, 4, 1), dimnames = list(NULL, NULL, "a"))
  res <- stanli_check_fit_ok(posterior::as_draws_array(x), max_rhat = 10)
  expect_false(isTRUE(res))
  expect_match(attr(res, "message"),
               "a: min\\(ess_bulk, ess_tail\\) [0-9.]+ < 100")
  expect_true(isTRUE(stanli_check_fit_ok(posterior::as_draws_array(x),
                                         max_rhat = 10, min_ess = 1)))
})

test_that("fit_ok counts divergences", {
  div <- rep(0, 4000)
  div[c(10, 2000, 3999)] <- 1
  draws <- synthetic_draws(extra = list(divergent__ = div))
  res <- stanli_check_fit_ok(draws)
  expect_false(isTRUE(res))
  expect_match(attr(res, "message"), "3 divergent transitions > 0")
  expect_true(isTRUE(stanli_check_fit_ok(draws, max_divergences = 3)))
  expect_false(isTRUE(stanli_check_fit_ok(draws, max_divergences = 2)))

  for (bad_val in list(NA_real_, NaN, Inf)) {
    draws_bad <- synthetic_draws(extra = list(divergent__ = c(1, bad_val)))
    res_bad <- stanli_check_fit_ok(draws_bad)
    expect_false(isTRUE(res_bad))
    expect_false(isTRUE(stanli_check_fit_ok(draws_bad, max_divergences = 10)))
    d_bad <- attr(res_bad, "details")
    expect_false(d_bad$ok[d_bad$check == "divergences"])
    expect_match(attr(res_bad, "message"),
                 "divergent__ has values that are NA, NaN or infinite")
  }
})

test_that("fit_ok fails on draws that are not finite", {
  bad <- rnorm(4000)
  bad[7] <- NaN
  draws <- synthetic_draws(extra = list(z = bad))
  res <- stanli_check_fit_ok(draws)
  expect_false(isTRUE(res))
  expect_match(attr(res, "message"), "z: has draws that are NA, NaN")
  expect_true(isTRUE(stanli_check_fit_ok(draws, variables = c("a", "b"))))
})

test_that("fit_ok selects variables by full or declared name", {
  skip_if_not_installed("posterior")
  set.seed(5)
  x <- array(rnorm(4000 * 3), c(1000, 4, 3),
             dimnames = list(NULL, NULL, c("theta[1]", "theta[2]", "mu")))
  draws <- posterior::as_draws_array(x)
  d <- attr(stanli_check_fit_ok(draws, variables = "theta"), "details")
  expect_setequal(unique(d$variable[d$variable != ""]),
                  c("theta[1]", "theta[2]"))
  d <- attr(stanli_check_fit_ok(draws, variables = "theta[2]"), "details")
  expect_setequal(unique(d$variable[d$variable != ""]), "theta[2]")
  expect_error(stanli_check_fit_ok(draws, variables = c("mu", "sigma")),
               "variables not found in fit: sigma")
  # Tuple slots are named with "." and ":".
  x <- array(rnorm(4000 * 3), c(1000, 4, 3),
             dimnames = list(NULL, NULL, c("tp.1", "tp.2:1", "tpx")))
  d <- attr(stanli_check_fit_ok(posterior::as_draws_array(x),
                                variables = "tp"), "details")
  expect_setequal(unique(d$variable[d$variable != ""]), c("tp.1", "tp.2:1"))
})

test_that("fit_ok fails on a fit with no draws", {
  skip_if_not_installed("posterior")
  x <- array(numeric(0), c(0, 4, 1), dimnames = list(NULL, NULL, "a"))
  res <- stanli_check_fit_ok(posterior::as_draws_array(x))
  expect_false(isTRUE(res))
  expect_match(attr(res, "message"), "the fit has no draws")
})

test_that("fit_ok fails when there is nothing to check", {
  skip_if_not_installed("posterior")
  x <- array(rnorm(400), c(100, 4, 1), dimnames = list(NULL, NULL, "lp__"))
  res <- stanli_check_fit_ok(posterior::as_draws_array(x))
  expect_false(isTRUE(res))
  expect_match(attr(res, "message"), "no variables to check")
})

test_that("fit_ok validates its arguments", {
  draws <- synthetic_draws(n = 100)
  expect_error(stanli_check_fit_ok(draws, max_rhat = -1), "max_rhat")
  expect_error(stanli_check_fit_ok(draws, min_ess = NA), "min_ess")
  expect_error(stanli_check_fit_ok(draws, max_divergences = Inf),
               "max_divergences")
  expect_error(stanli_check_fit_ok(draws, variables = 1), "variables must be")
  expect_error(stanli_check_fit_ok(draws, variables = character(0)),
               "variables must be")
  expect_error(stanli_check_fit_ok(summary_df("a", 0, 1)),
               "fit must be a stanli_fit or a 'posterior' draws object")
  expect_error(stanli_check_fit_ok(1), "fit must be")
})

test_that("expect_stanli_fit_ok reports to testthat", {
  draws <- synthetic_draws(n = 200)
  expect_success(out <- expect_stanli_fit_ok(draws))
  expect_identical(out, draws)
  expect_failure(expect_stanli_fit_ok(draws, min_ess = 1e6),
                 "min\\(ess_bulk, ess_tail\\)")
})

test_that("expect_stanli_*() stop clearly without testthat", {
  local_mocked_bindings(testthat_available = function() FALSE)
  msg <- "Package 'testthat' is required for expect_stanli_\\*\\(\\) helpers"
  expect_error(expect_stanli_log_prob_close(1, 1), msg)
  expect_error(expect_stanli_draws_close(summary_df("a", 0, 1), c(a = 0)),
               msg)
  expect_error(expect_stanli_fit_ok(NULL), msg)
  # The stanli_check_*() forms do not need it.
  expect_true(isTRUE(stanli_check_log_prob_close(1, 1)))
})

# --- real fits ----------------------------------------------------------

test_that("the helpers accept real stanli fits", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real mu; real<lower=0> sigma; }
    model { mu ~ normal(1, 2); sigma ~ lognormal(0, 0.5); }
    generated quantities { real c = 3; }")
  # Two chains, as CRAN allows two cores.
  fit <- sample_model(m, chains = 2, parallel_chains = 2, seed = 11,
                      refresh = 0)
  expect_stanli_fit_ok(fit)
  res <- stanli_check_fit_ok(fit)
  d <- attr(res, "details")
  expect_equal(d$value[d$check == "divergences"], 0)
  expect_true("rhat (constant)" %in% d$check[d$variable == "c"])
  expect_stanli_draws_close(fit, c(mu = 1, sigma = exp(0.125), c = 3))
  expect_false(isTRUE(stanli_check_draws_close(fit, c(mu = 1.5))))
  expect_stanli_draws_close(summary(fit), c(mu = 1))
  if (requireNamespace("posterior", quietly = TRUE)) {
    full <- posterior::as_draws_df(fit)
    expect_stanli_draws_close(full, c(mu = 1, sigma = exp(0.125)))
    expect_stanli_fit_ok(posterior::as_draws_array(fit,
                                                   include_sampler = TRUE))
  }

  # A deterministic value, against the closed form of the log density.
  q <- c(0.3, log(1.7))
  lg <- log_prob_grad(m, q)
  expect_stanli_log_prob_close(
    lg$lp, -0.5 * ((0.3 - 1) / 2)^2 - 0.5 * (log(1.7) / 0.5)^2)
  expect_stanli_log_prob_close(lg, log_prob_grad(m, q))
  expect_stanli_log_prob_close(log_prob_batch(m, rbind(q, q)),
                               rep(lg$lp, 2))

  # Divergences counted from the sampler's own column.
  funnel <- stanli_model(code = "
    parameters { real y; vector[2] x; }
    model { y ~ normal(0, 3); x ~ normal(0, exp(y / 2)); }")
  ffit <- sample_model(funnel, chains = 2, parallel_chains = 2, seed = 3,
                       refresh = 0, warmup = 100, samples = 300,
                       show_messages = FALSE)
  n_div <- sum(ffit$report$n_divergent)
  res <- stanli_check_fit_ok(ffit)
  d <- attr(res, "details")
  expect_equal(d$value[d$check == "divergences"], n_div)
  expect_identical(d$ok[d$check == "divergences"], n_div == 0)

  pf <- pathfinder_model(m, seed = 1, refresh = 0)
  res <- stanli_check_fit_ok(pf, min_ess = 50)
  expect_true(is.na(attr(res, "details")$value[
    attr(res, "details")$check == "divergences"]))
})
