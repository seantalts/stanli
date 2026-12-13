# Recover rectangular shapes from indexed column names, never from model source.
# Each group's coordinates must enumerate a complete array with its first
# index varying fastest. Zero-length declarations leave no columns to recover.
stanfit_column_layout <- function(columns) {
  if (!is.character(columns) || anyNA(columns) || anyDuplicated(columns))
    stop("columns must be unique, nonmissing Stan names", call. = FALSE)
  pattern <- "^([A-Za-z][A-Za-z0-9_]*)(\\[([1-9][0-9]*(,[1-9][0-9]*)*)\\])?$"
  if (any(!grepl(pattern, columns)))
    stop("invalid Stan column name", call. = FALSE)
  base <- sub("\\[.*$", "", columns)
  parameters <- unique(base)
  dims <- vector("list", length(parameters))
  names(dims) <- parameters
  cursor <- 1L
  for (parameter in parameters) {
    positions <- which(base == parameter)
    if (!identical(positions, seq.int(cursor, length.out = length(positions))))
      stop("columns for '", parameter, "' must be contiguous", call. = FALSE)
    cursor <- cursor + length(positions)
    names <- columns[positions]
    if (identical(names, parameter)) {
      dims[[parameter]] <- integer(0)
      next
    }
    if (parameter %in% names)
      stop("mixed scalar and indexed columns for '", parameter, "'", call. = FALSE)
    indices <- lapply(names, function(name) {
      text <- substr(name, nchar(parameter) + 2L, nchar(name) - 1L)
      suppressWarnings(as.integer(strsplit(text, ",", fixed = TRUE)[[1L]]))
    })
    rank <- lengths(indices)
    if (length(unique(rank)) != 1L || anyNA(unlist(indices)))
      stop("invalid index dimensions for '", parameter, "'", call. = FALSE)
    coordinates <- matrix(unlist(indices), nrow = length(positions), byrow = TRUE)
    shape <- as.integer(apply(coordinates, 2L, max))
    if (prod(shape) != length(positions))
      stop("incomplete rectangular columns for '", parameter, "'", call. = FALSE)
    stride <- 1
    for (axis in seq_along(shape)) {
      expected <- (seq_along(positions) - 1L) %/% stride %% shape[axis] + 1L
      if (!all(coordinates[, axis] == expected))
        stop("columns for '", parameter, "' are not in Stan column order",
             call. = FALSE)
      stride <- stride * shape[axis]
    }
    dims[[parameter]] <- shape
  }
  list(parameters = parameters, dimensions = dims)
}

stanfit_nuts_control <- function(x) {
  engaged <- if (is.null(x$adapt_engaged)) TRUE else isTRUE(x$adapt_engaged)
  start <- x$initial_step_size
  if (is.null(start) && !engaged && length(x$step_size) > 0L &&
      all(is.finite(x$step_size)) && length(unique(x$step_size)) == 1L)
    start <- x$step_size[1L]
  c(list(adapt_delta = x$delta, max_treedepth = x$max_depth,
         metric = if (is.null(x$metric)) "diag_e" else x$metric,
         adapt_engaged = engaged),
    if (identical(x$adapt_metric, FALSE)) list(adapt_metric = FALSE),
    if (!is.null(start)) list(stepsize = as.double(start)))
}

stanfit_adaptation_info <- function(x, chain, control) {
  if (!control$adapt_engaged || length(x$step_size) < chain ||
      !is.finite(x$step_size[chain]))
    return("")
  number <- function(values) formatC(values, digits = 6L, format = "g")
  inv_metric <- if (length(x$inv_metric) >= chain) x$inv_metric[[chain]]
  metric_lines <- switch(control$metric,
    unit_e = "No free parameters for unit metric",
    diag_e = if (is.numeric(inv_metric))
      c("Diagonal elements of inverse mass matrix:",
        paste(number(inv_metric), collapse = ", ")),
    dense_e = if (is.matrix(inv_metric))
      c("Elements of inverse mass matrix:",
        apply(inv_metric, 1L, function(row) paste(number(row), collapse = ", "))))
  paste0(paste0("# ", c("Adaptation terminated",
                         paste("Step size =", number(x$step_size[chain])),
                         metric_lines), collapse = "\n"), "\n")
}

# Keep this function in the namespace rather than capturing the conversion's
# evaluation frame, which contains the source fit and its runtime pointer.
stanfit_no_cppmodule <- function(...) {
  stop("as_stanfit() has no compiled RStan model", call. = FALSE)
}

# rstan::summary() and print() read these for a fit whose method is
# "variational", as rstan::vb() stores them when it does not resample: no
# effective sample size or standard error, and for each column the Pareto k
# of its importance-weighted second moment, which needs loo.
stanfit_vb_diagnostics <- function(samples, log_ratio) {
  n <- length(samples)
  khat <- rep(NaN, n)
  finite <- all(is.finite(log_ratio))
  if (finite && requireNamespace("loo", quietly = TRUE)) {
    special <- names(samples) %in% c("lp__", "lp_approx__")
    khat[!special] <- vapply(samples[!special], function(column) {
      if (any(!is.finite(column)) || all(column == column[1L])) return(NaN)
      suppressWarnings(
        loo::psis(log1p(column^2) / 2 + log_ratio, r_eff = 1)$diagnostics$pareto_k)
    }, numeric(1))
  }
  list(theta_pareto_k = khat, mcse = rep(NaN, n), n_eff = rep(NaN, n))
}

# cxxdso validity requires a nonempty signature list and the host system.
# RStan handles remain absent, including .MISC$stan_fit_instance. Subclass
# methods use the separately retained stanli model, never a fake Rcpp object.
# model_cpp names the model so that brms sees a fit with a model attached;
# rstan reaches the missing module only through mk_cppmodule, which stops.
stanfit_stanmodel <- function(name, code) {
  dso <- methods::new("cxxdso", sig = list(character(0)), dso_saved = FALSE,
                      system = R.version$system,
                      .CXXDSOMISC = new.env(parent = emptyenv()))
  methods::new("stanmodel", model_name = name, model_code = code,
               model_cpp = list(model_cppname = "stanli", model_cppcode = ""),
               dso = dso, mk_cppmodule = stanfit_no_cppmodule)
}

# A namespace parent makes serialized fits load RStan (and its registration
# hook) when restored, without loading RStan during ordinary stanli startup.
# The model's own output columns are kept for checking a model attached later:
# the stored draws may by then have lost variables (`exclude`) or been
# renamed by the package that holds the fit.
stanfit_misc <- function(model, n_unconstrained, columns) {
  misc <- new.env(parent = asNamespace("rstan"))
  misc$stanli_model <- model
  misc$stanli_n_unconstrained <- n_unconstrained
  misc$stanli_columns <- columns
  misc
}

stanfit_plain <- function(x) {
  plain <- methods::as(x, "stanfit", strict = TRUE)
  plain@.MISC <- new.env(parent = emptyenv())
  plain
}

stanfit_empty <- function(model) {
  layout <- variable_layout(c(model_variables(model),
                              list(lp__ = integer(0))))
  name <- if (is.null(model$model_name)) "stanli_model" else model$model_name
  code <- if (is.null(model$model_code)) character(0) else model$model_code
  methods::new("stanli_stanfit", model_name = name, model_pars = layout$parameters,
               par_dims = layout$dimensions, sim = list(), stan_args = list(),
               stanmodel = stanfit_stanmodel(name, code), mode = 2L, date = date(),
               inits = list(),
               .MISC = stanfit_misc(model, model$n_unconstrained, model$columns))
}

stanfit_empty_unbuilt <- function(object) {
  name <- object@model_name
  methods::new("stanli_stanfit", model_name = name, model_pars = character(0),
               par_dims = list(), sim = list(), stan_args = list(),
               stanmodel = stanfit_stanmodel(name, object@model_code), mode = 2L,
               date = date(), inits = list(),
               .MISC = stanfit_misc(NULL, 0L, character(0)))
}

#' Convert draws to an RStan fit without compilation
#'
#' Build a `stanli_stanfit`, an S4 subclass of `rstan::stanfit`, directly from
#' stored arrays. Requires optional rstan but never compiles a C++ model.
#'
#' @param x A fitted object. A `stanli_fit` must contain the sampling metadata
#'   recorded by the current [sample_model()]. A `stanli_stanfit` is returned
#'   unchanged unless a replacement `model` is supplied. A plain `stanfit`,
#'   such as `rstan::sflist2stanfit()` returns from fits of the same model,
#'   needs a `model` and becomes a `stanli_stanfit` with it.
#' @param model A `stanli_model` made with the original code and data. Defaults
#'   to the model retained by a `stanli_fit`. Use `NULL` for a draws-only result.
#'   A replacement must match the fit's output columns and parameter count.
#' @param ... Reserved for methods.
#' @return An S4 object inheriting from `stanfit`, with samples, sampler
#'   statistics, timings, and parameter dimensions. Initial values are empty:
#'   the first saved draw is not the initial state. Each chain's
#'   `adaptation_info` holds the step size and inverse metric after warmup,
#'   as RStan prints them, and is empty without adaptation.
#'
#'   A fit from [variational_model()], [pathfinder_model()] or
#'   [laplace_model()] becomes a one-chain fit without warmup or sampler
#'   statistics, whose draws end with `lp__` and `lp_approx__`, and whose
#'   `stan_args[[1]]$method` is `"variational"`, `"pathfinder"` or
#'   `"laplace"`. This is the layout brms builds from CmdStan's output for
#'   the same algorithms; unlike [rstan::vb()], no row of means precedes the
#'   draws. A fixed-parameter fit keeps its chains and has `accept_stat__`
#'   as its only sampler statistic.
#' @details Extraction, summaries, plots, and ordinary LOO inherit RStan's
#'   methods. With a live model, `rstan::log_prob`, `grad_log_prob`,
#'   `constrain_pars`, and `unconstrain_pars` call stanli directly.
#'   `get_num_upars` uses retained metadata and also works without a live model.
#'   LOO moment matching works with `cores = 1` and a live model.
#'
#'   If using rethinking, load rstan before rethinking in a fresh R session.
#'   Its placeholder `stanfit` class can otherwise conflict with RStan's class.
#'   Native [as_cstanfit()] and [as_rfit()] do not need this load order.
#'
#'   Density calls support `adjust_transform = TRUE` (the default).
#'   `adjust_transform = FALSE` is rejected because the
#'   graph includes the parameter-transform Jacobian. Native RStan resampling
#'   and operations requiring its C++ model instance remain unsupported.
#'   `constrain_pars` includes transformed parameters and generated quantities;
#'   RNG-based quantities advance the retained model's RNG stream.
#'
#'   `saveRDS()` preserves draws, but external pointers do not survive loading.
#'   Recreate the model with the same code and data and call
#'   `as_stanfit(saved_fit, model = model)` to restore model-dependent methods.
#'   Serialized workers likewise cannot use live handles. No model recompiles
#'   automatically on loading or conversion.
#'
#'   Per-chain permutations are fixed by the fit's `seed` and do not read or
#'   change R's random stream, so permuted extraction gives the same draws in
#'   every session. Stored draw order is unchanged. Empty variables cannot be
#'   inferred from column names and are omitted, as in CSV import. Packages that
#'   insist on exact class equality instead of checking inheritance may need
#'   adaptation.
#'
#'   The converted model reports a model name to `brms`, so `brms` treats the
#'   fit as holding a compiled model and does not recompile it with RStan.
#'   RStan itself still cannot sample from it.
#'
#'   Install rstan from a CRAN binary on supported macOS/Windows R versions to
#'   avoid a toolchain. On Linux, provision a compatible binary installation.
#' @param exclude Names of variables to leave out of the stored draws, as
#'   `pars` with `include = FALSE` does in `rstan::sampling()`. Every element
#'   of a named container is dropped. The live model is unaffected.
#' @param plain `TRUE` returns an object whose class is exactly `stanfit`, with
#'   the stored draws and no stanli model. Every `rstan` function that only
#'   reads draws works on it, and code that checks `class(x) == "stanfit"` or
#'   `identical(class(x), "stanfit")` accepts it. `log_prob()` and the other
#'   model methods do not. Attach a model again with
#'   `as_stanfit(plain_fit, model = model)`.
#' @examples
#' \dontrun{
#' m <- stanli_model(code = "parameters { real mu; } model { mu ~ normal(0, 1); }")
#' fit <- sample_model(m, refresh = 0)
#' sf <- as_stanfit(fit)
#' rstan::extract(sf, pars = "mu")
#' rstan::log_prob(sf, upars = 0, gradient = TRUE)
#' rstan::constrain_pars(sf, upars = 0)
#' }
#' @export
as_stanfit <- function(x, ..., plain = FALSE) UseMethod("as_stanfit")

#' @rdname as_stanfit
#' @export
as_stanfit.stanli_fit <- function(x, model = x$model, exclude = NULL, ...,
                                  plain = FALSE) {
  if (!requireNamespace("rstan", quietly = TRUE))
    stop("as_stanfit() needs rstan. Install a compatible binary with ",
         "install.packages('rstan', type = 'binary') on macOS/Windows; ",
         "use a provisioned binary on Linux.", call. = FALSE)
  if (!identical(methods::getClass("stanfit")@package, "rstan"))
    stop("as_stanfit() found a conflicting stanfit class. In a fresh R session, ",
         "load rstan before rethinking, then load stanli.", call. = FALSE)
  register_stanfit_class()
  live_model <- model
  model_columns <- if (!is.null(x$model$columns)) x$model$columns else x$columns
  stanfit_check_model(live_model, model_columns, dim(x$unconstrained)[3L])
  algorithm <- fit_algorithm(x)
  nuts <- algorithm == "sampling"
  # an approximation: independent draws, no chain to diagnose
  approximate <- !algorithm %in% c("sampling", "fixed_param", "walnuts")
  required <- c("warmup", "thin", "samples", "save_warmup", "chains",
                if (nuts) "delta")
  if (!all(required %in% names(x)))
    stop("this fit lacks sampling metadata; create it with the current ",
         "sample_model() before using as_stanfit()", call. = FALSE)
  shape <- dim(x$draws)
  saved_warmup <- if (x$save_warmup) ceiling(x$warmup / x$thin) else 0L
  kept <- ceiling(x$samples / x$thin)
  if (length(shape) != 3L || shape[1L] != kept + saved_warmup ||
      shape[2L] != x$chains || shape[3L] != length(x$columns) ||
      !identical(dim(x$sampler)[1:2], shape[1:2]) || kept < 1L)
    stop("sampling metadata does not match the stored draws", call. = FALSE)
  if (!is.null(exclude) && (!is.character(exclude) || anyNA(exclude)))
    stop("exclude must be a character vector of variable names", call. = FALSE)
  # Dropped variables leave the stored draws only: the live model, and so
  # log_prob and the transforms, still know every parameter.
  all_variables <- model_variables(x)
  all_col_vars <- column_variables(all_variables)
  all_cols <- variable_columns(all_variables)
  if (identical(x$columns, all_cols)) {
    variables <- all_variables
    col_vars <- all_col_vars
  } else {
    idx <- match(x$columns, all_cols)
    col_vars <- all_col_vars[idx]
    present <- unique(col_vars)
    full_match <- vapply(present, function(v) {
      identical(x$columns[col_vars == v], all_cols[all_col_vars == v])
    }, logical(1))
    if (all(full_match)) {
      variables <- all_variables[present]
    } else {
      variables <- stanfit_column_layout(x$columns)$dimensions
      col_vars <- column_variables(variables)
    }
  }
  kept_columns <- !(col_vars %in% exclude | variable_base(col_vars) %in% exclude)
  columns <- x$columns[kept_columns]
  # lp__ closes every fit; an approximation also has the density of the
  # approximation at each draw, as cmdstanr names it.
  special <- if (approximate) c("lp__", "lp_approx__") else "lp__"
  kept_vars <- !(names(variables) %in% exclude |
                 variable_base(names(variables)) %in% exclude)
  layout <- variable_layout(c(variables[kept_vars],
                              stats::setNames(rep(list(integer(0)),
                                                  length(special)), special)))
  flat_names <- c(columns, special)
  posterior_rows <- seq.int(saved_warmup + 1L, shape[1L])

  # Slot semantics checked against installed CRAN rstan 2.32.7 and
  # AllClass.R / stan_csv.R in the development source (no code reused):
  # https://github.com/stan-dev/rstan/tree/f070e44ec447b5caf1657f70d6c6e629ab43442c/rstan/rstan/R
  # stanfit-class.R reads each chain's sampler_params, elapsed_time, args,
  # mean_pars and mean_lp__ attributes. Samples use CSV dot names internally;
  # sim$fnames_oi uses bracket names. Diagnostics follow the CSV reader's order.
  # Fixed-parameter sampling has CmdStan's one diagnostic for it, and an
  # approximation has none, which is what brms builds from a CmdStan CSV of
  # a variational, Pathfinder or Laplace run.
  sampler_names <- if (nuts) c("accept_stat__", "treedepth__", "stepsize__",
                               "divergent__", "n_leapfrog__", "energy__")
                   else if (approximate || algorithm == "walnuts") character(0)
                   else "accept_stat__"
  control <- if (nuts) stanfit_nuts_control(x)
  sampler_t <- if (nuts) paste0("NUTS(", control$metric, ")") else
    if (algorithm == "walnuts") "WALNUTS" else if (!approximate) "Fixed_param"
  method_args <- switch(algorithm,
    sampling = list(method = "sampling", algorithm = "NUTS"),
    fixed_param = list(method = "sampling", algorithm = "Fixed_param"),
    walnuts = list(method = "sampling", algorithm = "WALNUTS"),
    meanfield = , fullrank = list(method = "variational", algorithm = algorithm),
    pathfinder = list(method = "pathfinder", algorithm = "lbfgs"),
    laplace = list(method = "laplace", algorithm = "lbfgs"),
    stop("unknown algorithm '", algorithm, "'", call. = FALSE))
  chains <- vector("list", x$chains)
  arguments <- vector("list", x$chains)
  chain_ids <- fit_chain_ids(x)
  for (chain in seq_len(x$chains)) {
    values <- cbind(matrix(x$draws[, chain, kept_columns], nrow = shape[1L]),
                    matrix(x$sampler[, chain, special], nrow = shape[1L]))
    colnames(values) <- flat_names
    draws <- as.data.frame(values, optional = TRUE)
    names(draws) <- gsub("\\[|,", ".", sub("\\]$", "", flat_names))
    diagnostics <- matrix(x$sampler[, chain, sampler_names], nrow = shape[1L])
    colnames(diagnostics) <- sampler_names
    attr(draws, "sampler_params") <- as.data.frame(diagnostics)
    # rstan keeps each chain's sampler settings here too, and brms reads
    # them from here (control_params()).
    attr(draws, "args") <- c(list(chain_id = chain_ids[chain]),
                             if (!is.null(sampler_t)) list(sampler_t = sampler_t),
                             if (nuts) list(control = control))
    attr(draws, "adaptation_info") <-
      if (nuts) stanfit_adaptation_info(x, chain, control) else ""
    attr(draws, "elapsed_time") <- c(warmup = x$report$warmup_seconds[chain],
                                     sample = x$report$sampling_seconds[chain])
    averages <- colMeans(values[posterior_rows, , drop = FALSE])
    names(averages) <- names(draws)
    attr(draws, "mean_pars") <- utils::head(averages, -length(special))
    attr(draws, "mean_lp__") <- averages["lp__"]
    chains[[chain]] <- draws
    arguments[[chain]] <- c(
      list(chain_id = chain_ids[chain], seed = x$seed, iter = x$warmup + x$samples,
           warmup = x$warmup, thin = x$thin, save_warmup = x$save_warmup),
      if (nuts) list(control = control), method_args,
      if (!is.null(sampler_t)) list(sampler_t = sampler_t))
  }
  simulation <- list(
    samples = chains, chains = x$chains, iter = x$warmup + x$samples,
    warmup = x$warmup, thin = x$thin,
    n_save = rep(shape[1L], x$chains), warmup2 = rep(saved_warmup, x$chains),
    permutation = fit_permutations(x$seed, x$chains, kept),
    pars_oi = layout$parameters, dims_oi = layout$dimensions,
    fnames_oi = flat_names, n_flatnames = length(flat_names)
  )
  if (algorithm %in% c("meanfield", "fullrank"))
    simulation$diagnostics <- stanfit_vb_diagnostics(
      chains[[1L]], x$sampler[, 1L, "lp__"] - x$sampler[, 1L, "lp_approx__"])
  description <- if (is.null(live_model)) x$model else live_model
  name <- if (is.null(description$model_name)) "stanli_model" else description$model_name
  code <- if (is.null(description$model_code)) character(0) else description$model_code
  misc <- stanfit_misc(live_model, dim(x$unconstrained)[3L], model_columns)
  result <- methods::new("stanli_stanfit", model_name = name, model_pars = layout$parameters,
               par_dims = layout$dimensions, sim = simulation, stan_args = arguments,
               stanmodel = stanfit_stanmodel(name, code), mode = 0L, date = date(),
               inits = list(), .MISC = misc)
  if (plain) stanfit_plain(result) else result
}

#' @rdname as_stanfit
#' @export
as_stanfit.stanli_stanfit <- function(x, model, ..., plain = FALSE) {
  if (missing(model)) return(if (plain) stanfit_plain(x) else x)
  columns <- x@.MISC$stanli_columns
  # a fit converted before the columns were recorded
  if (is.null(columns)) columns <- x@sim$fnames_oi[x@sim$fnames_oi != "lp__"]
  stanfit_check_model(model, columns, x@.MISC$stanli_n_unconstrained)
  # Clone the environment: attaching a model must not change other copies of
  # the saved fit that still share its original .MISC environment.
  misc <- list2env(as.list(x@.MISC, all.names = TRUE), parent = asNamespace("rstan"))
  misc$stanli_model <- model
  x@.MISC <- misc
  if (plain) stanfit_plain(x) else x
}

#' @rdname as_stanfit
#' @export
as_stanfit.stanfit <- function(x, model, ..., plain = FALSE) {
  if (missing(model) && plain) return(stanfit_plain(x))
  if (missing(model) || is.null(model))
    stop("a plain stanfit has nothing stanli can convert; supply the ",
         "stanli_model it was fitted with", call. = FALSE)
  if (!requireNamespace("rstan", quietly = TRUE))
    stop("as_stanfit() needs rstan.", call. = FALSE)
  register_stanfit_class()
  columns <- x@sim$fnames_oi[x@sim$fnames_oi != "lp__"]
  code <- as.character(x@stanmodel@model_code)
  if (length(code) == 1L && nzchar(code)) {
    if (!inherits(model, "stanli_model") ||
        !identical(as.character(model$model_code), code) ||
        length(columns) > length(model$columns))
      stop("model must match the fit's parameter dimensions and output columns",
           call. = FALSE)
  } else {
    stanfit_check_model(model, columns, model$n_unconstrained)
  }
  misc <- stanfit_misc(model, model$n_unconstrained, model$columns)
  result <- methods::new("stanli_stanfit", x)
  result@.MISC <- misc
  if (plain) stanfit_plain(result) else result
}
