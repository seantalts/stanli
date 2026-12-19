#' Numerical stability contract and helpers for downstream tests
#'
#' Checks that compare stanli's output with expected values at tolerances
#' that stanli supports. Each `stanli_check_*()` function returns a result
#' that you can inspect, print or pass to [stopifnot()]. Each
#' `expect_stanli_*()` function is the matching 'testthat' expectation. The
#' package needs no extra imports for any of them: 'testthat' is only
#' needed for the `expect_stanli_*()` forms, and 'posterior' only when the
#' fit is a 'posterior' draws object.
#'
#' @section Numerical Stability and Downstream Testing Contract:
#' stanli guarantees **distributional correctness** and **mathematical
#' accuracy within documented tolerances**. It does **not** guarantee
#' bit-exact draws, sampler trajectories or rounding of single values
#' across stanli versions, compilers, operating systems or CPUs. A release
#' may reorder sums, change the width of SIMD vectors, let the compiler
#' contract a multiply and an add into one fused multiply-add (FMA), or
#' rewrite a kernel, and any of these changes the last bits of a log
#' density or gradient. Under NUTS a change in the last bit changes the
#' trajectory, so every draw after it differs, while the distribution of
#' the draws stays the same.
#'
#' The reproducibility that this documentation describes, such as a seed
#' giving the same draws, holds within one installation (the same stanli
#' version, runtime build and machine), except where a page says otherwise,
#' as for `parallel_blas = TRUE` in [stanli_model()]. It is a promise about
#' repeating a run, not about matching a stored result after an upgrade.
#'
#' Downstream packages, including packages on CRAN, that test numeric
#' output from stanli **must** use these helpers, or tolerances strictly
#' looser than theirs. Tests that assert tighter tolerances, or that
#' compare draws with a stored snapshot, are **unsupported** and may break
#' with any stanli release. Specifically:
#'
#' * Compare posterior summaries, not draws. [stanli_check_draws_close()]
#'   allows each posterior mean to differ from its expected value by
#'   `max(z * mcse, abs_tol, rel_tol * abs(expected))`, where `mcse` is the
#'   Monte Carlo standard error of the mean. With the default `z = 4.5`
#'   and an accurate MCSE estimate, a correct sampler fails a single
#'   comparison about once in 150,000 runs.
#' * Compare deterministic values ([log_prob_grad()], [log_prob_batch()],
#'   [log_prob_hessian()], [unconstrain()], [optimize_model()]) with
#'   [stanli_check_log_prob_close()]. Its defaults, `abs_tol = 1e-6` and
#'   `rel_tol = 1e-5`, leave room for reordered sums, FMA and different
#'   SIMD code on different CPUs. Optimization results depend on the
#'   optimizer's path as well, so they often need a looser tolerance.
#' * Check convergence with [stanli_check_fit_ok()] rather than by pinning
#'   values.
#' * Read results through documented functions and methods (`summary()`,
#'   [stanli_diagnose()], `posterior::as_draws_array()` and the other
#'   `as_draws` methods) rather than through the fields of a fit object.
#' * Wrap tests that run a long MCMC fit in `testthat::skip_on_cran()`.
#'   Run them on your own CI instead.
#'
#' @section Fits that the helpers accept:
#' `fit` can be any of these:
#'
#' * A `stanli_fit`. The statistics are those of [summary.stanli_fit()],
#'   which uses Stan's own estimators. A loaded runtime is needed, as it is
#'   for `summary()`.
#' * A 'posterior' draws object, such as `posterior::as_draws_df(fit)` or
#'   the draws from another interface. The statistics come from
#'   `posterior::summarise_draws()`.
#' * For `stanli_check_draws_close()` only: a data frame of summary
#'   statistics, such as `summary(fit)` or `posterior::summarise_draws()`
#'   returns. It needs the columns `variable`, `mean` and `mcse_mean`, and
#'   can have `sd`.
#'
#' A variable whose draws are all the same (`sd == 0`) has no defined MCSE,
#' R-hat or ESS. `stanli_check_draws_close()` uses an MCSE of 0 for it, and
#' `stanli_check_fit_ok()` skips its R-hat and ESS checks and marks it
#' `"constant"` in the details.
#'
#' @section What `stanli_check_fit_ok()` checks:
#' 1. The fit has at least one draw, and every draw of each checked variable
#'    is finite.
#' 2. `rhat <= max_rhat` for each checked variable that is not constant.
#' 3. `min(ess_bulk, ess_tail) >= min_ess` for each checked variable that is
#'    not constant.
#' 4. The number of divergent transitions after warmup is at most
#'    `max_divergences`. The count comes from the sampler's `divergent__`
#'    column. Fits that do not record divergences pass this check, and the
#'    details record the count as `NA`. These are fits from WALNUTS, the
#'    fixed-parameter sampler, variational inference, Pathfinder and the
#'    Laplace approximation, and draws objects without a `divergent__`
#'    variable.
#'
#' `variables = NULL` checks every variable except the sampler's
#' diagnostics and `lp__` (the names that end in `__`). A name such as
#' `"theta"` selects every element `theta[1]`, `theta[2]` and so on, and
#' every slot of a tuple.
#'
#' @section How `stanli_check_log_prob_close()` compares values:
#' `actual` and `expected` must have the same shape: the same length, the
#' same `dim()` when either has one (a vector equals a one-dimensional array
#' of the same length) and the same names when both have names. A list, such
#' as the result of [log_prob_grad()], is compared element by element and
#' must have the same names. Each value then passes if any of these holds:
#'
#' * `abs(actual - expected) <= max(abs_tol, rel_tol * abs(expected))`.
#' * Both are the same infinity (`Inf` and `Inf`, or `-Inf` and `-Inf`).
#' * Both are `NA` or `NaN`.
#'
#' Any other combination fails, such as `NaN` against a finite value or a
#' finite value against an infinity.
#'
#' @param fit A `stanli_fit`, a 'posterior' draws object or, for
#'   `stanli_check_draws_close()`, a data frame of summary statistics. See
#'   "Fits that the helpers accept".
#' @param expected For `stanli_check_draws_close()`: the expected posterior
#'   means, a numeric vector named by variable (such as `c(mu = 0,
#'   "theta[1]" = 1)`), or an unnamed vector in the order of `variables`.
#'   For `stanli_check_log_prob_close()`: the expected values, of the same
#'   shape as `actual`.
#' @param variables For `stanli_check_draws_close()`: the variables that
#'   `expected` gives, when it has no names. For `stanli_check_fit_ok()`:
#'   the variables to check, by full name (`"theta[2]"`) or by declared
#'   name (`"theta"`); `NULL` checks every variable whose name does not end
#'   in `__`.
#' @param z Number of Monte Carlo standard errors allowed, a non-negative
#'   number.
#' @param abs_tol Absolute tolerance, a non-negative number.
#' @param rel_tol Tolerance relative to `abs(expected)`, a non-negative
#'   number.
#' @param actual Values computed by stanli: a number, a numeric vector,
#'   matrix or array, or a list of these (such as the result of
#'   [log_prob_grad()]).
#' @param max_rhat Largest allowed R-hat.
#' @param min_ess Smallest allowed bulk and tail effective sample size.
#' @param max_divergences Largest allowed number of divergent transitions
#'   after warmup.
#'
#' @return The `stanli_check_*()` functions return a logical scalar, `TRUE`
#'   when the check passes and `FALSE` when it fails, with class
#'   `"stanli_check_result"` and two attributes:
#'
#'   * `message`: a string describing the result and, on failure, each
#'     failing value.
#'   * `details`: a data frame with one row per value compared. For
#'     `stanli_check_draws_close()` the columns are `variable`, `actual`,
#'     `expected`, `diff`, `mcse`, `bound` and `ok`. For
#'     `stanli_check_log_prob_close()` they are `index`, `actual`,
#'     `expected`, `diff`, `rel_diff`, `bound` and `ok`. For
#'     `stanli_check_fit_ok()` they are `check`, `variable`, `value`,
#'     `limit` and `ok`.
#'
#'   Because the result is a logical scalar, `isTRUE(res)`, `if (res)` and
#'   `stopifnot(res)` all work. `print(res)` shows the message and the
#'   failing rows, and `attr(res, "details")` gives the whole table.
#'   Arguments that are not valid, such as a negative tolerance, are an
#'   error rather than a failed check.
#'
#'   The `expect_stanli_*()` functions report the check to 'testthat', with
#'   the message as the failure message, and return their first argument
#'   invisibly, as 'testthat' expectations do. They need 'testthat'
#'   installed; without it they stop with an error.
#'
#' @examples
#' # Deterministic values: log densities, gradients, transforms.
#' res <- stanli_check_log_prob_close(c(-1.2345678, 0.5), c(-1.2345679, 0.5))
#' isTRUE(res)
#' res
#' stanli_check_log_prob_close(c(lp = -Inf), c(lp = -Inf))
#'
#' # Posterior means, from a summary table (summary(fit) gives one).
#' s <- data.frame(variable = c("mu", "tau"), mean = c(0.04, 3.1),
#'                 mcse_mean = c(0.02, 0.05))
#' stanli_check_draws_close(s, c(mu = 0, tau = 3))
#'
#' \donttest{
#' if (stanli_available()) {
#'   m <- stanli_model(code = "parameters { real mu; }
#'                             model { mu ~ normal(1, 2); }")
#'   fit <- sample_model(m, chains = 2, samples = 500, seed = 1,
#'                       refresh = 0)
#'   stopifnot(stanli_check_fit_ok(fit))
#'   stanli_check_draws_close(fit, c(mu = 1))
#' }
#' }
#'
#' # In a 'testthat' test file:
#' # test_that("the model recovers mu", {
#' #   skip_on_cran()
#' #   fit <- sample_model(m, seed = 1, refresh = 0)
#' #   expect_stanli_fit_ok(fit)
#' #   expect_stanli_draws_close(fit, c(mu = 1))
#' # })
#' @md
#' @name stanli_testing
NULL

#' @rdname stanli_testing
#' @export
stanli_check_draws_close <- function(fit, expected, variables = NULL, z = 4.5,
                                     abs_tol = 1e-3, rel_tol = 1e-2) {
  check_tolerance(z, "z")
  check_tolerance(abs_tol, "abs_tol")
  check_tolerance(rel_tol, "rel_tol")
  expected <- expected_means(expected, variables)
  # A posterior draws_df is also a data frame, so look for draws first.
  stats <- if (!inherits(fit, "draws") && is.data.frame(fit))
    summary_table(fit) else fit_summary(fit)
  draws_close_result(stats, expected, z, abs_tol, rel_tol)
}

#' @rdname stanli_testing
#' @export
expect_stanli_draws_close <- function(fit, expected, variables = NULL,
                                      z = 4.5, abs_tol = 1e-3,
                                      rel_tol = 1e-2) {
  require_testthat()
  res <- stanli_check_draws_close(fit, expected, variables = variables,
                                  z = z, abs_tol = abs_tol, rel_tol = rel_tol)
  testthat::expect(isTRUE(res), attr(res, "message"))
  invisible(fit)
}

#' @rdname stanli_testing
#' @export
stanli_check_log_prob_close <- function(actual, expected, abs_tol = 1e-6,
                                        rel_tol = 1e-5) {
  check_tolerance(abs_tol, "abs_tol")
  check_tolerance(rel_tol, "rel_tol")
  a <- flatten_values(actual, "actual")
  e <- flatten_values(expected, "expected")
  shape <- shape_mismatch(a, e)
  if (!is.null(shape)) {
    details <- data.frame(index = character(0), actual = numeric(0),
                          expected = numeric(0), diff = numeric(0),
                          rel_diff = numeric(0), bound = numeric(0),
                          ok = logical(0))
    return(check_result(FALSE, shape, details))
  }
  log_prob_result(a$values, e$values, a$labels, abs_tol, rel_tol)
}

#' @rdname stanli_testing
#' @export
expect_stanli_log_prob_close <- function(actual, expected, abs_tol = 1e-6,
                                         rel_tol = 1e-5) {
  require_testthat()
  res <- stanli_check_log_prob_close(actual, expected, abs_tol = abs_tol,
                                     rel_tol = rel_tol)
  testthat::expect(isTRUE(res), attr(res, "message"))
  invisible(actual)
}

#' @rdname stanli_testing
#' @export
stanli_check_fit_ok <- function(fit, max_rhat = 1.05, min_ess = 100,
                                max_divergences = 0, variables = NULL) {
  check_tolerance(max_rhat, "max_rhat")
  check_tolerance(min_ess, "min_ess")
  check_tolerance(max_divergences, "max_divergences")
  if (!is.null(variables) &&
      (!is.character(variables) || !length(variables) || anyNA(variables)))
    stop("variables must be NULL or a character vector of variable names",
         call. = FALSE)
  fit_ok_result(fit_health(fit, variables), max_rhat, min_ess,
                max_divergences)
}

#' @rdname stanli_testing
#' @export
expect_stanli_fit_ok <- function(fit, max_rhat = 1.05, min_ess = 100,
                                 max_divergences = 0, variables = NULL) {
  require_testthat()
  res <- stanli_check_fit_ok(fit, max_rhat = max_rhat, min_ess = min_ess,
                             max_divergences = max_divergences,
                             variables = variables)
  testthat::expect(isTRUE(res), attr(res, "message"))
  invisible(fit)
}

#' @export
print.stanli_check_result <- function(x, ...) {
  cat("<stanli check: ", if (isTRUE(x)) "passed" else "FAILED", ">\n",
      attr(x, "message"), "\n", sep = "")
  details <- attr(x, "details")
  failing <- details[!details$ok %in% TRUE, , drop = FALSE]
  if (nrow(failing)) {
    shown <- utils::head(failing, 20L)
    print(shown, row.names = FALSE)
    if (nrow(failing) > nrow(shown))
      cat("... and", nrow(failing) - nrow(shown), "more failing rows;",
          "see attr(x, \"details\")\n")
  }
  invisible(x)
}

# The rest of this file is internal.

# testthat is in Suggests, so the expect_*() forms check for it at run time.
# Tests replace testthat_available() to reach the error.
testthat_available <- function() requireNamespace("testthat", quietly = TRUE)

require_testthat <- function() {
  if (!testthat_available())
    stop("Package 'testthat' is required for expect_stanli_*() helpers; ",
         "use stanli_check_*() for standalone checks.", call. = FALSE)
}

check_result <- function(ok, message, details) {
  structure(ok, message = message, details = details,
            class = "stanli_check_result")
}

check_tolerance <- function(x, name) {
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || !is.finite(x) || x < 0)
    stop(name, " must be a single non-negative finite number", call. = FALSE)
}

fmt <- function(x) format(x, digits = 6L)

# The expected means as a numeric vector named by variable.
expected_means <- function(expected, variables) {
  if (!(is.numeric(expected) || (is.logical(expected) && all(is.na(expected))))
      || !length(expected))
    stop("expected must be a non-empty numeric vector", call. = FALSE)
  if (!is.null(dim(expected)) && length(dim(expected)) > 1L)
    stop("expected must be a vector, not a matrix or array", call. = FALSE)
  if (!is.null(variables) &&
      (!is.character(variables) || anyNA(variables) || !length(variables)))
    stop("variables must be NULL or a character vector of variable names",
         call. = FALSE)
  nm <- names(expected)
  if (is.null(nm)) {
    if (is.null(variables))
      stop("expected must be named by variable, or variables must give ",
           "the variable of each value", call. = FALSE)
    if (length(variables) != length(expected))
      stop("variables has ", length(variables), " names but expected has ",
           length(expected), " values", call. = FALSE)
    nm <- variables
  } else {
    if (anyNA(nm) || any(!nzchar(nm)))
      stop("every value of expected needs a name", call. = FALSE)
    if (!is.null(variables)) {
      if (!setequal(variables, nm) || length(variables) != length(nm))
        stop("variables must name the same variables as names(expected)",
             call. = FALSE)
      expected <- expected[variables]
      nm <- variables
    }
  }
  if (anyDuplicated(nm))
    stop("expected names a variable more than once: ",
         paste(unique(nm[duplicated(nm)]), collapse = ", "), call. = FALSE)
  if (any(!is.finite(expected)))
    stop("expected must be finite; not finite for: ",
         paste(nm[!is.finite(expected)], collapse = ", "), call. = FALSE)
  stats::setNames(as.double(expected), nm)
}

# A summary data frame given by the caller, reduced to the columns used here.
summary_table <- function(df) {
  needed <- c("variable", "mean", "mcse_mean")
  missing <- setdiff(needed, names(df))
  if (length(missing))
    stop("a summary data frame needs the columns ",
         paste(needed, collapse = ", "), "; missing: ",
         paste(missing, collapse = ", "), call. = FALSE)
  data.frame(variable = as.character(df$variable),
             mean = as.double(df$mean), mcse_mean = as.double(df$mcse_mean),
             sd = if ("sd" %in% names(df)) as.double(df$sd) else
               rep(NA_real_, nrow(df)),
             stringsAsFactors = FALSE)
}

is_posterior_draws <- function(x) {
  if (!inherits(x, "draws")) return(FALSE)
  if (!requireNamespace("posterior", quietly = TRUE))
    stop("Package 'posterior' is needed to check a draws object",
         call. = FALSE)
  posterior::is_draws(x)
}

# Summary statistics of a stanli_fit or a posterior draws object:
# variable, mean, mcse_mean, sd, rhat, ess_bulk and ess_tail.
fit_summary <- function(fit) {
  if (inherits(fit, "stanli_fit")) {
    s <- summary(fit)
  } else if (is_posterior_draws(fit)) {
    s <- as.data.frame(posterior::summarise_draws(
      fit, "mean", "sd", "mcse_mean", "rhat", "ess_bulk", "ess_tail"))
  } else {
    stop("fit must be a stanli_fit, a 'posterior' draws object or a ",
         "summary data frame; got an object of class ",
         paste(class(fit), collapse = "/"), call. = FALSE)
  }
  s$variable <- as.character(s$variable)
  s[c("variable", "mean", "mcse_mean", "sd", "rhat", "ess_bulk", "ess_tail")]
}

draws_close_result <- function(stats, expected, z, abs_tol, rel_tol) {
  vars <- names(expected)
  pos <- match(vars, stats$variable)
  actual <- stats$mean[pos]
  sd <- stats$sd[pos]
  # A variable with constant draws has an exact mean, but Stan and posterior
  # report its MCSE as NaN.
  mcse <- ifelse(!is.na(sd) & sd == 0, 0, stats$mcse_mean[pos])
  diff <- abs(actual - expected)
  bound <- pmax(z * mcse, abs_tol, rel_tol * abs(expected))
  ok <- !is.na(pos) & is.finite(actual) & is.finite(mcse) & diff <= bound
  ok[is.na(ok)] <- FALSE
  details <- data.frame(variable = vars, actual = actual,
                        expected = unname(expected), diff = diff,
                        mcse = mcse, bound = bound, ok = ok,
                        stringsAsFactors = FALSE)
  rownames(details) <- NULL
  if (all(ok))
    return(check_result(TRUE, paste0(
      "all ", length(ok), " posterior means are within ",
      "max(z * mcse, abs_tol, rel_tol * |expected|) of the expected values ",
      "(z = ", z, ", abs_tol = ", abs_tol, ", rel_tol = ", rel_tol, ")"),
      details))
  lines <- character(0)
  missing <- vars[is.na(pos)]
  if (length(missing)) {
    available <- stats$variable
    shown <- utils::head(available, 10L)
    lines <- c(lines, paste0(
      "not found in fit: ", paste(missing, collapse = ", "),
      " (fit has: ", paste(shown, collapse = ", "),
      if (length(available) > length(shown)) ", ..." else "", ")"))
  }
  for (i in which(!ok & !is.na(pos))) {
    why <- if (!is.finite(actual[i])) "posterior mean is not finite" else
      if (!is.finite(mcse[i])) "MCSE is not finite" else
        paste0("|diff| ", fmt(diff[i]), " > bound ", fmt(bound[i]))
    lines <- c(lines, paste0(
      vars[i], ": mean ", fmt(actual[i]), ", expected ", fmt(expected[i]),
      ", mcse ", fmt(mcse[i]), "; ", why))
  }
  check_result(FALSE, paste0(
    sum(!ok), " of ", length(ok), " posterior means are not within ",
    "max(z * mcse, abs_tol, rel_tol * |expected|) of the expected values ",
    "(z = ", z, ", abs_tol = ", abs_tol, ", rel_tol = ", rel_tol, "):\n  ",
    paste(lines, collapse = "\n  ")), details)
}

# Numeric values in a flat vector, with a label for each and the shape
# they came from. A list (such as the result of log_prob_grad()) is
# flattened element by element; its elements cannot be lists.
flatten_values <- function(x, what) {
  if (!is.list(x) || is.data.frame(x)) {
    leaf <- flatten_leaf(x, what)
    return(list(values = leaf$values, labels = leaf$labels,
                shapes = list(leaf$shape), names = NULL, list = FALSE))
  }
  if (!length(x))
    stop(what, " is an empty list", call. = FALSE)
  nm <- names(x)
  tags <- if (is.null(nm)) paste0("[[", seq_along(x), "]]") else nm
  leaves <- Map(function(el, tag) {
    if (is.list(el))
      stop(what, " is a list of lists; compare its elements one at a time",
           call. = FALSE)
    leaf <- flatten_leaf(el, what)
    leaf$labels <- if (length(leaf$values) == 1L && is.null(leaf$shape$names))
      tag else ifelse(startsWith(leaf$labels, "["),
                      paste0(tag, leaf$labels), paste0(tag, "$", leaf$labels))
    leaf
  }, x, tags)
  list(values = unlist(lapply(leaves, `[[`, "values"), use.names = FALSE),
       labels = unlist(lapply(leaves, `[[`, "labels"), use.names = FALSE),
       shapes = lapply(leaves, `[[`, "shape"), names = nm, list = TRUE)
}

flatten_leaf <- function(x, what) {
  if (is.data.frame(x) || !(is.numeric(x) || (is.logical(x) && all(is.na(x)))))
    stop(what, " must be numeric (a vector, matrix or array) or a list of ",
         "numeric values", call. = FALSE)
  d <- dim(x)
  labels <- if (!length(x)) {
    character(0)
  } else if (length(d) > 1L) {
    idx <- arrayInd(seq_along(x), d)
    paste0("[", apply(idx, 1L, paste, collapse = ","), "]")
  } else if (!is.null(names(x))) {
    names(x)
  } else {
    sprintf("[%d]", seq_along(x))
  }
  list(values = as.double(x), labels = labels,
       shape = list(extents = as.integer(if (is.null(d)) length(x) else d),
                    names = names(x)))
}

# NULL when `a` and `e`, from flatten_values(), have the same shape; else a
# message saying how they differ.
shape_mismatch <- function(a, e) {
  if (a$list != e$list)
    return(paste0("actual is ", if (a$list) "a list" else "not a list",
                  " but expected is ", if (e$list) "a list" else "not a list"))
  if (a$list) {
    if (length(a$shapes) != length(e$shapes))
      return(paste0("actual has ", length(a$shapes),
                    " list elements but expected has ", length(e$shapes)))
    if (!identical(a$names, e$names))
      return(paste0("list names differ: actual has ",
                    paste(a$names, collapse = ", "), "; expected has ",
                    paste(e$names, collapse = ", ")))
  }
  for (i in seq_along(a$shapes)) {
    where <- if (!a$list) "" else paste0("element ", if (is.null(a$names))
      paste0("[[", i, "]]") else a$names[i], ": ")
    msg <- leaf_mismatch(a$shapes[[i]], e$shapes[[i]])
    if (!is.null(msg)) return(paste0(where, msg))
  }
  NULL
}

leaf_mismatch <- function(a, e) {
  if (!identical(a$extents, e$extents)) {
    what <- if (length(a$extents) == 1L && length(e$extents) == 1L)
      "length" else "dim"
    return(paste0("actual has ", what, " ", paste(a$extents, collapse = "x"),
                  " but expected has ", what, " ",
                  paste(e$extents, collapse = "x")))
  }
  if (!is.null(a$names) && !is.null(e$names) && !identical(a$names, e$names))
    return(paste0("names differ: actual has ",
                  paste(utils::head(a$names, 10L), collapse = ", "),
                  "; expected has ",
                  paste(utils::head(e$names, 10L), collapse = ", ")))
  NULL
}

log_prob_result <- function(a, e, labels, abs_tol, rel_tol) {
  diff <- abs(a - e)
  rel <- ifelse(e != 0, diff / abs(e), ifelse(diff == 0, 0, Inf))
  bound <- pmax(abs_tol, rel_tol * abs(e))
  both_na <- is.na(a) & is.na(e)
  same_inf <- !is.na(a) & !is.na(e) & is.infinite(a) & a == e
  ok <- both_na | same_inf | (is.finite(a) & is.finite(e) & diff <= bound)
  diff[same_inf | both_na] <- 0
  rel[same_inf | both_na] <- 0
  details <- data.frame(index = labels, actual = a, expected = e,
                        diff = diff, rel_diff = rel, bound = bound, ok = ok,
                        stringsAsFactors = FALSE)
  tol <- paste0("abs_tol = ", abs_tol, ", rel_tol = ", rel_tol)
  finite <- is.finite(diff)
  max_abs <- if (any(finite)) max(diff[finite]) else 0
  max_rel <- if (any(finite)) max(rel[finite]) else 0
  if (all(ok))
    return(check_result(TRUE, paste0(
      "all ", length(ok), " values are within max(abs_tol, rel_tol * ",
      "|expected|) of the expected values (", tol, "); max abs diff ",
      fmt(max_abs), ", max rel diff ", fmt(max_rel)), details))
  bad <- which(!ok)
  # The worst value: a non-finite mismatch first, then the largest excess
  # over its bound.
  excess <- ifelse(is.finite(diff), diff / pmax(bound, .Machine$double.xmin),
                   Inf)
  worst <- bad[which.max(excess[bad])]
  shown <- utils::head(bad, 5L)
  lines <- paste0(labels[shown], ": actual ", fmt(a[shown]), ", expected ",
                  fmt(e[shown]), ", |diff| ", fmt(diff[shown]), ", bound ",
                  fmt(bound[shown]))
  if (length(bad) > length(shown))
    lines <- c(lines, paste("...", length(bad) - length(shown), "more"))
  check_result(FALSE, paste0(
    length(bad), " of ", length(ok), " values differ from expected by more ",
    "than max(abs_tol, rel_tol * |expected|) (", tol, "); worst at ",
    labels[worst], " (actual ", fmt(a[worst]), ", expected ", fmt(e[worst]),
    "); max abs diff ", fmt(max_abs), ", max rel diff ", fmt(max_rel),
    " over finite pairs:\n  ", paste(lines, collapse = "\n  ")), details)
}

# Draws, summary statistics and the divergence count of a fit, for the
# variables that stanli_check_fit_ok() checks.
fit_health <- function(fit, variables) {
  if (inherits(fit, "stanli_fit")) {
    d <- dim(fit$draws)
    if (length(d) != 3L)
      stop("fit is not a valid stanli_fit: its draws are not a ",
           "draws x chains x variables array", call. = FALSE)
    rows <- post_warmup_rows(fit)
    columns <- dimnames(fit$draws)[[3L]]
    n_draws <- length(rows) * d[2L]
    get_draws <- function(v) fit$draws[rows, , v]
    div <- if ("divergent__" %in% dimnames(fit$sampler)[[3L]])
      fit$sampler[rows, , "divergent__"]
  } else if (is_posterior_draws(fit)) {
    fit <- posterior::as_draws_array(fit)
    columns <- posterior::variables(fit)
    n_draws <- posterior::ndraws(fit)
    get_draws <- function(v) unclass(fit[, , v])
    div <- if ("divergent__" %in% columns) get_draws("divergent__")
  } else {
    stop("fit must be a stanli_fit or a 'posterior' draws object; got an ",
         "object of class ", paste(class(fit), collapse = "/"),
         call. = FALSE)
  }
  has_divergent <- !is.null(div)
  divergent <- if (!has_divergent || !all(is.finite(div))) NA_integer_ else
    sum(div != 0)
  vars <- select_variables(columns, variables)
  finite <- vapply(vars, function(v) all(is.finite(get_draws(v))), TRUE)
  stats <- if (n_draws > 0L && length(vars)) fit_summary(fit) else NULL
  list(n_draws = n_draws, variables = vars, finite = finite,
       stats = stats[match(vars, stats$variable), , drop = FALSE],
       has_divergent = has_divergent, divergent = divergent)
}

select_variables <- function(columns, variables) {
  if (is.null(variables))
    return(columns[!grepl("__$", columns)])
  # A column's declared name ends at its first index ("[") or tuple slot
  # ("." or ":"); Stan identifiers contain none of these.
  base <- sub("[\\[.:].*$", "", columns, perl = TRUE)
  missing <- variables[!(variables %in% columns | variables %in% base)]
  if (length(missing))
    stop("variables not found in fit: ", paste(missing, collapse = ", "),
         call. = FALSE)
  columns[columns %in% variables | base %in% variables]
}

fit_ok_result <- function(h, max_rhat, min_ess, max_divergences) {
  rows <- list()
  add <- function(check, variable, value, limit, ok)
    rows[[length(rows) + 1L]] <<- data.frame(
      check = check, variable = variable, value = value, limit = limit,
      ok = ok, stringsAsFactors = FALSE)
  add("draws", "", h$n_draws, 1, h$n_draws >= 1L)
  if (!length(h$variables))
    add("variables", "", 0, 1, FALSE)
  if (h$n_draws >= 1L && length(h$variables)) {
    s <- h$stats
    add("finite", h$variables, as.double(h$finite), 1, h$finite)
    constant <- !is.na(s$sd) & s$sd == 0
    ess <- pmin(s$ess_bulk, s$ess_tail)
    rhat_ok <- constant | (!is.na(s$rhat) & s$rhat <= max_rhat)
    ess_ok <- constant | (!is.na(ess) & ess >= min_ess)
    add(ifelse(constant, "rhat (constant)", "rhat"), h$variables, s$rhat,
        max_rhat, rhat_ok)
    add(ifelse(constant, "ess (constant)", "ess"), h$variables, ess,
        min_ess, ess_ok)
  }
  div_ok <- !h$has_divergent ||
    (!is.na(h$divergent) && h$divergent <= max_divergences)
  add("divergences", "", h$divergent, max_divergences, div_ok)
  details <- do.call(rbind, rows)
  details$ok[is.na(details$ok)] <- FALSE
  rownames(details) <- NULL
  limits <- paste0("max_rhat = ", max_rhat, ", min_ess = ", min_ess,
                   ", max_divergences = ", max_divergences)
  div_note <- if (!h$has_divergent) "; this fit records no divergences"
  if (all(details$ok))
    return(check_result(TRUE, paste0(
      "fit is healthy: ", h$n_draws, " draws, ", length(h$variables),
      " variables checked (", limits, ")", div_note), details))
  bad <- details[!details$ok, , drop = FALSE]
  lines <- vapply(seq_len(nrow(bad)), function(i) {
    r <- bad[i, ]
    switch(r$check,
      draws = "the fit has no draws",
      variables = "no variables to check",
      finite = paste0(r$variable, ": has draws that are NA, NaN or infinite"),
      rhat = paste0(r$variable, ": R-hat ", fmt(r$value), " > ", r$limit),
      ess = paste0(r$variable, ": min(ess_bulk, ess_tail) ", fmt(r$value),
                   " < ", r$limit),
      divergences = if (is.na(r$value))
        "divergent__ has values that are NA, NaN or infinite"
      else
        paste0(r$value, " divergent transitions > ", r$limit))
  }, "")
  shown <- utils::head(lines, 10L)
  if (length(lines) > length(shown))
    shown <- c(shown, paste("...", length(lines) - length(shown), "more"))
  check_result(FALSE, paste0(
    "fit failed ", length(lines), " health checks (", limits, "):\n  ",
    paste(shown, collapse = "\n  ")), details)
}
