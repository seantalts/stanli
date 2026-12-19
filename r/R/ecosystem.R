# Optional-package S3 methods are registered by .onLoad, without importing
# (or eagerly loading) the plotting and workflow packages.
register_ecosystem_methods <- function() {
  methods <- list(
    bayesplot = c("nuts_params", "log_posterior", "rhat", "neff_ratio"),
    loo = c("loo", "loo_compare"),
    tidybayes = "tidy_draws",
    bridgesampling = "bridge_sampler",
    shinystan = "launch_shinystan"
  )
  for (package in names(methods)) {
    local({
      pkg <- package
      generics <- methods[[pkg]]
      register <- function(...) {
        for (generic in generics)
          registerS3method(generic, "stanli_fit",
                           get(paste0(generic, ".stanli_fit"),
                               envir = asNamespace("stanli")),
                           envir = asNamespace(pkg))
      }
      if (pkg %in% loadedNamespaces()) register()
      setHook(packageEvent(pkg, "onLoad"), register)
    })
  }
  if ("shinystan" %in% loadedNamespaces()) register_shinystan_method()
  setHook(packageEvent("shinystan", "onLoad"), function(...) register_shinystan_method())
}

# as.shinystan() is an S4 generic, so its method needs an S4 view of the
# S3 class. Like the stanfit classes, it lives in a package-owned registry.
.shinystan_registry <- new.env(parent = emptyenv())

register_shinystan_method <- function() {
  registry <- .shinystan_registry
  if (exists(".__C__stanli_fit", envir = registry, inherits = FALSE))
    return(invisible(NULL))
  parent.env(registry) <- asNamespace("stanli")
  registry$.packageName <- "stanli"
  methods::setOldClass("stanli_fit", where = registry)
  methods::setMethod(methods::getGeneric("as.shinystan", where = asNamespace("shinystan")),
                     signature = "stanli_fit", definition = as_shinystan_stanli_fit,
                     where = registry)
  invisible(NULL)
}

as_shinystan_stanli_fit <- function(X, ...) {
  shinystan::as.shinystan(as_stanfit(X), ...)
}

post_warmup_rows <- function(fit, inc_warmup = FALSE) {
  n <- dim(fit$draws)[1L]
  warmup <- if (inc_warmup || is.null(fit$warmup_draws)) 0L else fit$warmup_draws
  seq_len(n)[seq_len(n) > warmup]
}

# The exact CmdStanMCMC table contract: chain, iteration, then parameter;
# lp has no Parameter column. Iteration varies fastest within each chain.
sampler_long <- function(object, pars, inc_warmup = FALSE, parameter = TRUE) {
  rows <- post_warmup_rows(object, inc_warmup)
  arr <- object$sampler[rows, , pars, drop = FALSE]
  d <- dim(arr)
  out <- data.frame(
    Chain = rep(rep(seq_len(d[2L]), each = d[1L]), times = d[3L]),
    Iteration = rep(seq_len(d[1L]), times = d[2L] * d[3L])
  )
  if (parameter)
    out$Parameter <- factor(rep(dimnames(arr)[[3L]], each = d[1L] * d[2L]),
                            levels = dimnames(arr)[[3L]])
  out$Value <- as.numeric(arr)
  out
}

#' R workflow integrations
#'
#' Optional methods for bayesplot, loo, tidybayes, bridgesampling, and
#' shinystan. Install the relevant package to use its generic; no plotting
#' package is needed to load stanli.
#' Saved warmup is excluded by default.
#'
#' @param object,x,model A `stanli_fit`.
#' @param pars Optional variable names (base names select all indexed elements).
#'   For `nuts_params`, exact sampler names such as `divergent__`.
#' @param inc_warmup Include saved warmup in sampler tables.
#' @param samples A `stanli_fit` for `bridge_sampler`.
#' @param repetitions,method,use_neff,maxiter,silent,verbose Passed to
#'   `bridgesampling::bridge_sampler()`.
#' @param cores Number of cores used by `loo::loo()` and `bridgesampling::bridge_sampler()`.
#' @param ... Further arguments passed to the underlying package where applicable.
#' @return `nuts_params` returns a data frame with `Chain`, `Iteration`,
#'   `Parameter` (a factor), and `Value`; `log_posterior` omits `Parameter`.
#'   `rhat` and `neff_ratio` return named numeric vectors. `tidy_draws` returns
#'   a tibble with draw indices. `loo` returns a `psis_loo` object and
#'   `loo_compare` compares fits via their LOO results. `bridge_sampler`
#'   returns a `bridge` object.
#' @details R-hat and effective sample size use [summary.stanli_fit()].
#'   The ESS ratio is bulk ESS divided by the number of retained post-warmup
#'   draws. Bayesplot's CmdStanMCMC method instead uses basic ESS.
#'
#'   `launch_shinystan` and `shinystan::as.shinystan()` convert the fit with
#'   [as_stanfit()] first, so they need rstan as well as shinystan.
#'
#'   `bridge_sampler` estimates the log marginal likelihood from the
#'   unconstrained post-warmup draws. Write the model with `target +=`
#'   statements: `~` drops normalizing constants, as in rstan, and the
#'   estimate is then wrong. It needs the fit's live model, so a fit restored
#'   with `readRDS()` must be sampled again from a new [stanli_model()].
#'   With `cores > 1`, bridgesampling forks this R session with
#'   `parallel::mclapply()`. A forked process cannot use threads that the
#'   model runs (`threads_per_chain > 1`, `reduce_sum` or
#'   `parallel_blas = TRUE`). For such a model, and on Windows, stanli passes
#'   `cores = 1` to bridgesampling instead (with a warning on Unix) and
#'   evaluates the posterior draws ahead of time with [log_prob_batch()] on
#'   `cores` native threads. The estimate is the same as with `cores = 1`,
#'   except that with `parallel_blas = TRUE` it can differ by rounding.
#' @name stanli-ecosystem
NULL

#' @rdname stanli-ecosystem
nuts_params.stanli_fit <- function(object, pars = NULL, inc_warmup = FALSE, ...) {
  require_nuts_fit(object, "nuts_params()")
  if (is.null(pars))
    pars <- setdiff(dimnames(object$sampler)[[3L]], "lp__")
  sampler_long(object, pars, inc_warmup)
}

#' @rdname stanli-ecosystem
log_posterior.stanli_fit <- function(object, inc_warmup = FALSE, ...) {
  sampler_long(object, "lp__", inc_warmup, parameter = FALSE)
}

select_draw_variables <- function(columns, pars) {
  if (is.null(pars)) return(seq_along(columns))
  indices <- lapply(pars, function(par) {
    selected <- which(columns == par | startsWith(columns, paste0(par, "[")) |
                      startsWith(columns, paste0(par, ":")))
    if (!length(selected)) stop("unknown variable: ", par, call. = FALSE)
    selected
  })
  unique(unlist(indices, use.names = FALSE))
}

fit_diagnostic <- function(object, pars, column) {
  # A deserialized fit needs the runtime for stansummary, but no live model.
  load_runtime()
  s <- summary.stanli_fit(object)
  values <- s[[column]]
  if (column == "ess_bulk")
    values <- values / (length(post_warmup_rows(object)) * dim(object$draws)[2L])
  names(values) <- s$variable
  values[select_draw_variables(s$variable, pars)]
}

#' @rdname stanli-ecosystem
rhat.stanli_fit <- function(object, pars = NULL, ...) {
  fit_diagnostic(object, pars, "rhat")
}

#' @rdname stanli-ecosystem
neff_ratio.stanli_fit <- function(object, pars = NULL, ...) {
  fit_diagnostic(object, pars, "ess_bulk")
}

#' Extract pointwise log likelihoods
#'
#' Declare the pointwise log likelihood in Stan's generated quantities block,
#' for example `vector[N] log_lik` with one log density per observation.
#'
#' @param object A fitted model.
#' @param variable Name of the pointwise log-likelihood variable.
#' @param ... Arguments passed to methods.
#' @return A numeric array (iteration, chain, observation), in Stan column order,
#'   excluding saved warmup. A scalar variable retains a singleton third axis.
#' @export
log_lik <- function(object, ...) UseMethod("log_lik")

# Other packages export a generic of this name too (rstantools, and brms and
# rstanarm through it). Whichever is attached last masks the rest, so an
# object this package has no method for is handed to that generic and not
# refused here.
#' @export
log_lik.default <- function(object, ...) {
  if (requireNamespace("rstantools", quietly = TRUE))
    return(rstantools::log_lik(object, ...))
  stop("no applicable method for 'log_lik' applied to an object of class \"",
       class(object)[1L], "\"", call. = FALSE)
}

#' @rdname log_lik
#' @export
log_lik.stanli_fit <- function(object, variable = "log_lik", ...) {
  if (!is.character(variable) || length(variable) != 1L ||
      is.na(variable) || !nzchar(variable))
    stop("variable must be a single nonempty name", call. = FALSE)
  columns <- object$columns
  selected <- which(columns == variable |
                    startsWith(columns, paste0(variable, "[")))
  if (!length(selected))
    stop("No variable '", variable, "' found. Declare pointwise log likelihoods ",
         "in the Stan generated quantities block (for example, vector[N] ",
         variable, ").", call. = FALSE)
  unclass(as_draws_array(object))[, , selected, drop = FALSE]
}

#' @rdname stanli-ecosystem
#' @param variable Pointwise log-likelihood variable passed to [log_lik()].
#' @param r_eff Optional relative effective sample sizes. By default computed
#'   from the likelihood with `loo::relative_eff()` using the chain axis.
loo.stanli_fit <- function(x, ..., variable = "log_lik", r_eff = NULL, cores = getOption("mc.cores", 1)) {
  ll <- log_lik(x, variable = variable)
  if (is.null(r_eff)) r_eff <- fit_loo_r_eff(ll, cores)
  loo::loo(ll, r_eff = r_eff, cores = cores, ...)
}

# loo::relative_eff() of the pointwise likelihood exp(ll), for an (iteration,
# chain, observation) array. Each observation is first shifted by its largest
# log-likelihood: the shift cancels in the relative efficiency, and without
# it exp() underflows to 0 below about -745 and the efficiency is NaN. A
# column whose largest value is not finite keeps its values unshifted.
fit_loo_r_eff <- function(ll, cores = 1L) {
  ll <- unclass(ll)
  shift <- apply(ll, 3L, max)
  shift[!is.finite(shift)] <- 0
  loo::relative_eff(exp(sweep(ll, 3L, shift, "-")), cores = cores)
}

#' @rdname stanli-ecosystem
loo_compare.stanli_fit <- function(x, ...) {
  fits <- list(x, ...)
  if (!all(vapply(fits, inherits, logical(1), "stanli_fit")))
    stop("supply stanli_fit objects, or compare their loo() results", call. = FALSE)
  loo::loo_compare(lapply(fits, loo::loo))
}

#' @rdname stanli-ecosystem
tidy_draws.stanli_fit <- function(model, ...) {
  tidybayes::tidy_draws(as_draws_array(model, include_sampler = TRUE), ...)
}

#' @rdname stanli-ecosystem
bridge_sampler.stanli_fit <- function(samples, repetitions = 1, method = "normal",
                                      cores = 1, use_neff = TRUE, maxiter = 1000,
                                      silent = FALSE, verbose = FALSE, ...) {
  model <- samples$model
  if (!model_is_live(model))
    stop("This fit has no live stanli model (saveRDS does not preserve native ",
         "handles). Recreate stanli_model() with the original code and data ",
         "and sample again.", call. = FALSE)
  du <- dim(samples$unconstrained)
  if (length(du) != 3L || du[1L] != dim(samples$draws)[1L] || du[1L] == 0L)
    stop("bridge_sampler() needs the unconstrained draws that NUTS stores; ",
         "this fit from algorithm '", fit_algorithm(samples), "' has none",
         call. = FALSE)
  if (du[3L] == 0L)
    stop("bridge_sampler() needs a model with parameters", call. = FALSE)
  plan <- bridge_cores(model, cores)
  u <- samples$unconstrained[post_warmup_rows(samples), , , drop = FALSE]
  n_par <- dim(u)[3L]
  p <- paste0("x", seq_len(n_par))
  chains <- coda::mcmc.list(lapply(seq_len(dim(u)[2L]), function(chain)
    coda::mcmc(matrix(u[, chain, ], ncol = n_par, dimnames = list(NULL, p)))))
  ahead <- if (plan$native > 1L && identical(method, "normal"))
    bridge_draws_ahead(model, u, plan$native)
  log_posterior <- bridge_log_posterior(
    whitening_log_jacobian(model$whitening, n_par), ahead)
  bridgesampling::bridge_sampler(
    chains, log_posterior = log_posterior, data = model,
    lb = stats::setNames(rep(-Inf, n_par), p),
    ub = stats::setNames(rep(Inf, n_par), p),
    repetitions = repetitions, method = method, cores = plan$fork,
    use_neff = use_neff, maxiter = maxiter, silent = silent, verbose = verbose)
}

# Whether a model runs threads of its own, which a forked child does not get.
model_runs_threads <- function(model) {
  isTRUE(model$threads_per_chain > 1L) ||
    isTRUE(model$reduce_sum_count > 0L) || isTRUE(model$parallel_blas)
}

# How bridge_sampler() uses `cores`: `fork` goes to bridgesampling, which
# forks with parallel::mclapply() when it is above 1 on Unix (and starts a
# PSOCK cluster on Windows, which cannot reach the model). `native` is the
# number of threads for log_prob_batch().
bridge_cores <- function(model, cores, os = .Platform$OS.type) {
  check_integer(cores, "cores", min = 1L)
  cores <- as.integer(cores)
  if (cores == 1L) return(list(fork = 1L, native = 1L))
  if (os == "unix" && !model_runs_threads(model))
    return(list(fork = cores, native = 1L))
  if (os == "unix")
    warning("bridge_sampler() does not fork this R session for cores = ",
            cores, ": the model runs threads of its own (threads_per_chain, ",
            "reduce_sum or parallel_blas), which a forked process cannot ",
            "use. Using cores = 1 in bridgesampling and ", cores,
            " native threads for the posterior draws instead.", call. = FALSE)
  list(fork = 1L, native = cores)
}

# The posterior draws whose log density bridgesampling's normal method asks
# for first, in the order it asks: the second half of each chain, chain after
# chain (bridge_sampler.mcmc.list). Evaluated now on native threads.
bridge_draws_ahead <- function(model, u, cores) {
  nr <- dim(u)[1L]
  later <- !(seq_len(nr) %in% seq_len(round(nr / 2)))
  points <- do.call(rbind, lapply(seq_len(dim(u)[2L]), function(chain)
    matrix(u[later, chain, ], ncol = dim(u)[3L])))
  res <- log_prob_batch_raw(model, points, TRUE, cores)
  list(points = t(points), lp = res$lp)
}

# bridgesampling's log_posterior. `ahead`, from bridge_draws_ahead(), holds
# values for the points that it expects to be asked for, in order. A call
# with exactly the next expected point takes its value; any other point is
# evaluated here, so a different order in bridgesampling costs only time.
# A point that cannot be evaluated has log density -Inf either way.
bridge_log_posterior <- function(log_jacobian, ahead = NULL) {
  next_point <- 1L
  function(pars, data) {
    pars <- as.double(pars)
    if (!is.null(ahead) && next_point <= length(ahead$lp) &&
        identical(pars, ahead$points[, next_point])) {
      lp <- ahead$lp[[next_point]]
      next_point <<- next_point + 1L
    } else {
      lp <- tryCatch(.Call("stanli_r_log_prob", data$ptr, pars),
                     error = function(e) -Inf)
    }
    if (is.na(lp)) -Inf else lp + log_jacobian
  }
}

#' @rdname stanli-ecosystem
launch_shinystan.stanli_fit <- function(object, ...) {
  shinystan::launch_shinystan(as_stanfit(object), ...)
}

#' @exportS3Method posterior::as_draws
as_draws.stanli_fit <- function(x, include_sampler = FALSE,
                                inc_warmup = FALSE, ...) {
  posterior::as_draws_array(
    fit_draws_raw_array(x, include_sampler = include_sampler,
                        inc_warmup = inc_warmup),
    ...
  )
}

#' @exportS3Method posterior::as_draws_array
as_draws_array.stanli_fit <- function(x, include_sampler = FALSE,
                                      inc_warmup = FALSE, ...) {
  posterior::as_draws_array(
    fit_draws_raw_array(x, include_sampler = include_sampler,
                        inc_warmup = inc_warmup),
    ...
  )
}

#' @exportS3Method posterior::as_draws_df
as_draws_df.stanli_fit <- function(x, include_sampler = FALSE,
                                   inc_warmup = FALSE, ...) {
  posterior::as_draws_df(
    fit_draws_raw_array(x, include_sampler = include_sampler,
                        inc_warmup = inc_warmup),
    ...
  )
}

#' @exportS3Method posterior::as_draws_matrix
as_draws_matrix.stanli_fit <- function(x, include_sampler = FALSE,
                                       inc_warmup = FALSE, ...) {
  posterior::as_draws_matrix(
    fit_draws_raw_array(x, include_sampler = include_sampler,
                        inc_warmup = inc_warmup),
    ...
  )
}

#' @exportS3Method posterior::as_draws_list
as_draws_list.stanli_fit <- function(x, include_sampler = FALSE,
                                     inc_warmup = FALSE, ...) {
  posterior::as_draws_list(
    fit_draws_raw_array(x, include_sampler = include_sampler,
                        inc_warmup = inc_warmup),
    ...
  )
}

#' @exportS3Method posterior::as_draws_rvars
as_draws_rvars.stanli_fit <- function(x, include_sampler = FALSE,
                                      inc_warmup = FALSE, ...) {
  posterior::as_draws_rvars(
    fit_draws_raw_array(x, include_sampler = include_sampler,
                        inc_warmup = inc_warmup),
    ...
  )
}
