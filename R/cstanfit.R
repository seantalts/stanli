#' Native CmdStanR-style fit interface
#'
#' Wrap stored Stanli draws in a native object with CmdStanR-style methods.
#' Neither cmdstanr nor rstan is needed. The original fit is unchanged.
#'
#' @param x A `stanli_fit` or an existing `stanli_cstanfit`.
#' @return A `stanli_cstanfit` with methods described below. This is a native
#'   list of functions, not an R6 CmdStanMCMC or RStan S4 object.
#' @details
#' * `$draws(variables = NULL, inc_warmup = FALSE, format = "draws_array")`
#'   returns posterior draws, including `lp__` and excluding sampler diagnostics.
#'   Base names select all indexed elements. Supported formats are
#'   `draws_array`, `draws_matrix`, `draws_df`, `draws_list`, and `draws_rvars`.
#' * `$summary(variables = NULL, ...)` delegates to
#'   `posterior::summarise_draws()`, including custom functions and formulas.
#'   It uses rank-normalized R-hat and bulk/tail ESS by default, as CmdStanR does.
#' * `$sampler_diagnostics(inc_warmup = FALSE, format = "draws_array")`
#'   returns the six sampler diagnostics in stable alphabetical order;
#'   CmdStanR's CSV order may differ.
#' * `$metadata()` includes iteration counts **before** thinning, `thin`,
#'   `save_warmup`, variable names, chain IDs, and sampler settings, including
#'   `metric` (`"diag_e"` for current [sample_walnuts()] fits, `NA` for
#'   legacy ones without a recorded metric), `step_size_adaptation` (the
#'   step size each chain holds after warmup, `NA` when unavailable) and
#'   `adapt_engaged` (1 or 0).
#' * `$inv_metric(matrix = TRUE)` returns the inverse metric each chain holds
#'   after warmup, as a list named by chain id. A `diag_e` metric is a diagonal
#'   matrix when `matrix = TRUE` and a vector otherwise; a `dense_e` metric is
#'   always a matrix; a `unit_e` metric is the identity. Fits made by an older
#'   Stanli version or runtime do not carry it and the method errors.
#' * `$num_chains()` returns the number of chains.
#' * `$time()` returns `total` and a `chains` data frame with `chain_id`,
#'   `warmup`, `sampling`, and `total` seconds. Unavailable timings are `NA`;
#'   overall wall time is unavailable, rather than inferred from chain timings.
#' * `$loo(variables = "log_lik", r_eff = TRUE, moment_match = FALSE, ...)`
#'   computes LOO with optional relative efficiency. Moment matching is unsupported.
#' * `$stanli_fit()` retrieves the original fit for native Stanli operations.
#'
#' Draws and summaries require posterior; LOO also requires loo. Stored-draw
#' methods work after serialization without a runtime or live model. The Stanli
#' R package must remain installed. Requests for unsaved warmup fail explicitly.
#' Model recompilation, CSV output, and CmdStan's model methods are not provided.
#' Consumers that dispatch on CmdStanR class names must explicitly accept this
#' class or call the methods directly.
#' @export
as_cstanfit <- function(x) {
  if (inherits(x, "stanli_cstanfit")) return(x)
  if (!inherits(x, "stanli_fit")) stop("x must be a stanli_fit", call. = FALSE)
  if (is.null(fit_spec(x)$engine)) require_nuts_fit(x, "as_cstanfit()")
  validate_stanli_fit(x, require = "warmup_draws")
  cstan_methods(x)
}

# Keep only the fit in serialized closures. Method behavior is resolved from
# the installed namespace, so fixes also apply to previously saved fits.
cstan_methods <- function(x) {
  force(x)
  structure(list(
    draws = function(variables = NULL, inc_warmup = FALSE, format = "draws_array")
      cstan_draws(x, variables, inc_warmup, format),
    summary = function(variables = NULL, ...) cstan_summary(x, variables, ...),
    sampler_diagnostics = function(inc_warmup = FALSE, format = "draws_array")
      cstan_diagnostics(x, inc_warmup, format),
    metadata = function() cstan_metadata(x),
    inv_metric = function(matrix = TRUE) cstan_inv_metric(x, matrix),
    num_chains = function() x$chains,
    time = function() cstan_time(x),
    loo = function(variables = "log_lik", r_eff = TRUE, moment_match = FALSE, ...)
      cstan_loo(x, variables, r_eff, moment_match, ...),
    stanli_fit = function() x
  ), class = "stanli_cstanfit")
}

cstan_draws <- function(x, variables = NULL, inc_warmup = FALSE, format = "draws_array") {
  if (!is.null(variables) && (!is.character(variables) || anyNA(variables)))
    stop("variables must be character names", call. = FALSE)
  rows <- cstan_rows(x, inc_warmup)
  columns <- c("lp__", x$columns)
  selected <- columns[select_draw_variables(columns, variables)]
  # Allocate only requested variables, avoiding copies of all generated
  # quantities for a small summary or trace plot.
  arr <- array(NA_real_, dim = c(length(rows), x$chains, length(selected)),
               dimnames = list(NULL, NULL, selected))
  parameters <- which(selected != "lp__")
  if (length(parameters))
    arr[, , parameters] <- x$draws[rows, , selected[parameters], drop = FALSE]
  lp <- which(selected == "lp__")
  if (length(lp)) arr[, , lp] <- x$sampler[rows, , "lp__", drop = FALSE]
  cstan_format(arr, format)
}

cstan_summary <- function(x, variables = NULL, ...) {
  posterior::summarise_draws(cstan_draws(x, variables), ...)
}

# CmdStanR lists the diagnostics in alphabetical order.
cstan_diagnostic_names <- function(x) {
  diags <- sort(fit_spec(x)$diagnostics, method = "radix")
  present <- dimnames(x$sampler)[[3L]]
  if (all(diags %in% present)) diags else character(0)
}

cstan_diagnostics <- function(x, inc_warmup = FALSE, format = "draws_array") {
  cstan_format(x$sampler[cstan_rows(x, inc_warmup), , cstan_diagnostic_names(x), drop = FALSE], format)
}

cstan_metadata <- function(x) {
  schema <- fit_variable_schema(x)
  groups <- if (identical(x$columns, schema$columns)) {
    schema$groups
  } else {
    mapped <- fit_column_variables(schema$variables, x$columns, schema = schema)
    variable_groups(mapped$variables)
  }
  layout <- variable_layout(c(list(lp__ = integer(0)), groups))
  metric <- fit_metric(x)
  list(method = "sample", algorithm = "hmc", engine = fit_spec(x)$engine,
    model_name = x$model$model_name, iter_warmup = x$warmup, iter_sampling = x$samples,
    thin = x$thin, save_warmup = x$save_warmup, chains = x$chains,
    id = fit_chain_ids(x), variables = c("lp__", x$columns),
    stan_variables = layout$parameters,
    stan_variable_sizes = lapply(layout$dimensions, function(d) if (length(d)) d else 1L),
    sampler_diagnostics = cstan_diagnostic_names(x), adapt_delta = x$delta,
    max_treedepth = x$max_depth, seed = x$seed,
    metric = if (is.null(metric)) NA_character_ else metric,
    step_size_adaptation = if (is.null(x$step_size)) rep(NA_real_, x$chains) else x$step_size,
    adapt_engaged = if (is.null(x$adapt_engaged)) 1L else as.integer(x$adapt_engaged))
}

cstan_inv_metric <- function(x, matrix = TRUE) {
  check_flag(matrix, "matrix")
  spec <- fit_spec(x)
  if (is.null(x$inv_metric) && !is.null(spec$no_metric)) stop(spec$no_metric, call. = FALSE)
  if (is.null(x$metric) || length(x$inv_metric) != x$chains ||
      (x$metric != "unit_e" && any(vapply(x$inv_metric, is.null, logical(1)))))
    stop("this fit does not carry the adapted inverse metric; sample with ",
         "the current Stanli version and runtime", call. = FALSE)
  n <- dim(x$unconstrained)[3L]
  out <- lapply(x$inv_metric, function(m) {
    if (x$metric == "unit_e") m <- rep(1, n)
    if (matrix && !is.matrix(m)) {
      m <- if (x$metric == "unit_e") diag(n) else diag(m, nrow = length(m))
    } else if (!matrix && length(m) == 1L) {
      m <- array(m, dim = 1L)
    }
    m
  })
  names(out) <- as.character(fit_chain_ids(x))
  out
}

get_elapsed_time <- function(object) {
  out <- cbind(warmup = object$report$warmup_seconds,
               sample = object$report$sampling_seconds)
  rownames(out) <- paste0("chain:", fit_chain_ids(object, nrow(out)))
  out
}

cstan_time <- function(x) {
  elapsed <- get_elapsed_time(x)
  chains <- data.frame(chain_id = fit_chain_ids(x), warmup = elapsed[, "warmup"],
                        sampling = elapsed[, "sample"], row.names = NULL)
  chains$total <- chains$warmup + chains$sampling
  list(total = NA_real_, chains = chains)
}

cstan_loo <- function(x, variables = "log_lik", r_eff = TRUE, moment_match = FALSE, ...) {
  check_flag(moment_match, "moment_match")
  if (moment_match) stop("moment matching is not supported by as_cstanfit()", call. = FALSE)
  if (!requireNamespace("loo", quietly = TRUE)) stop("LOO needs the loo package", call. = FALSE)
  if (!is.character(variables) || length(variables) != 1L || is.na(variables))
    stop("variables must be one log-likelihood variable", call. = FALSE)
  ll <- cstan_draws(x, variables)
  if (is.logical(r_eff)) {
    check_flag(r_eff, "r_eff")
    r_eff <- if (r_eff) {
      cores <- list(...)$cores
      fit_loo_r_eff(ll, if (is.null(cores)) 1L else cores)
    } else NULL
  }
  loo::loo(ll, r_eff = r_eff, ...)
}

cstan_rows <- function(x, inc_warmup) {
  check_flag(inc_warmup, "inc_warmup")
  if (inc_warmup && !x$save_warmup)
    stop("warmup draws were not saved; sample with save_warmup = TRUE", call. = FALSE)
  post_warmup_rows(x, inc_warmup)
}

cstan_format <- function(arr, format) {
  formats <- c("draws_array", "draws_matrix", "draws_df", "draws_list", "draws_rvars")
  if (!is.character(format) || length(format) != 1L || is.na(format) || !format %in% formats)
    stop("unsupported draws format", call. = FALSE)
  if (!requireNamespace("posterior", quietly = TRUE)) stop("draws need the posterior package", call. = FALSE)
  # Use numeric chain IDs and posterior's standard dimension labels.
  dimnames(arr) <- list(NULL, NULL, dimnames(arr)[[3L]])
  getExportedValue("posterior", paste0("as_", format))(arr)
}

#' @rdname as_cstanfit
#' @param object A `stanli_cstanfit`.
#' @param variables Variables to summarize.
#' @param ... Arguments passed to `posterior::summarise_draws()`.
#' @export
summary.stanli_cstanfit <- function(object, variables = NULL, ...) {
  object$summary(variables, ...)
}

#' @rdname as_cstanfit
#' @param n Maximum number of summary rows to print (default 10).
#' @export
print.stanli_cstanfit <- function(x, variables = NULL, n = 10L, ...) {
  check_integer(n, "n", min = 1L)
  cat("Stanli fit with", x$num_chains(), "chains\n")
  if (!requireNamespace("posterior", quietly = TRUE)) {
    cat("Install posterior for a draw summary.\n")
  } else {
    if (is.null(variables)) variables <- utils::head(x$metadata()$variables, n)
    print(utils::head(x$summary(variables, ...), n))
  }
  invisible(x)
}
