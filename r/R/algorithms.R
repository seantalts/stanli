# Stan's inference algorithms other than NUTS: fixed-parameter sampling,
# Laplace sampling, Pathfinder, and ADVI. Each runs Stan's own service in the
# runtime and comes back as a `stanli_fit`, so the draws interface and the
# conversions are the ones a NUTS fit has.

# The algorithm a fit came from. Fits made before the others existed carry no
# field and are NUTS.
fit_algorithm <- function(fit) {
  if (is.null(fit$algorithm)) "sampling" else fit$algorithm
}

# For what only a NUTS fit can answer.
require_nuts_fit <- function(fit, what) {
  algorithm <- fit_algorithm(fit)
  if (algorithm != "sampling")
    stop(what, " needs a NUTS fit; this one is from algorithm '", algorithm,
         "'", call. = FALSE)
  invisible(fit)
}

# NUTS's sampler diagnostics, in the order of a CmdStan CSV file.
nuts_diagnostics <- c("accept_stat__", "treedepth__", "stepsize__",
                      "divergent__", "n_leapfrog__", "energy__")

# What each kind of fit has and what the adapters report for it, keyed by
# algorithm, with nutpie's NUTS separate from Stan's:
#   engine       CmdStan's engine name for an MCMC fit that as_cstanfit()
#                takes, or NULL
#   stan_metric  whether the sampler adapts a Stan metric (diag_e, dense_e
#                or unit_e) that another run can start from
#   no_metric    why the fit has no Stan inverse metric, when it has none
#   resumable    whether sample_more() can continue the chains
#   special      the columns of `sampler` that as_stanfit() keeps with draws
#   diagnostics  the other columns of `sampler`, the sampler's diagnostics
#   rstan        the method and algorithm that RStan records for the run
#   sampler_t    RStan's sampler name; Stan's NUTS adds its metric to "NUTS"
approximation_spec <- function(method, algorithm) {
  list(stan_metric = FALSE, resumable = FALSE,
       special = c("lp__", "lp_approx__"), diagnostics = character(0),
       rstan = list(method = method, algorithm = algorithm))
}
nuts_spec <- list(engine = "nuts", stan_metric = TRUE, resumable = TRUE,
                  special = "lp__", diagnostics = nuts_diagnostics,
                  rstan = list(method = "sampling", algorithm = "NUTS"),
                  sampler_t = "NUTS")
fit_specs <- list(
  sampling = nuts_spec,
  # Retained for saved fits produced by earlier versions of sample_nutpie().
  nutpie = utils::modifyList(nuts_spec, list(
    stan_metric = FALSE, resumable = FALSE,
    no_metric = paste("a fit from nutpie has no Stan inverse metric:",
                      "nutpie's mass matrix is not one another run can start",
                      "from"))),
  walnuts = list(engine = "walnuts", stan_metric = FALSE,
                 no_metric = paste("this WALNUTS fit does not carry the",
                                   "adapted inverse metric; sample with the",
                                   "current Stanli version and runtime"),
                 resumable = FALSE, special = "lp__",
                 diagnostics = c(nuts_diagnostics, "rev_fail__",
                                 "max_halvings__"),
                 rstan = list(method = "sampling", algorithm = "WALNUTS"),
                 sampler_t = "WALNUTS"),
  fixed_param = list(stan_metric = FALSE, resumable = FALSE, special = "lp__",
                     diagnostics = "accept_stat__",
                     rstan = list(method = "sampling",
                                  algorithm = "Fixed_param"),
                     sampler_t = "Fixed_param"),
  meanfield = approximation_spec("variational", "meanfield"),
  fullrank = approximation_spec("variational", "fullrank"),
  pathfinder = approximation_spec("pathfinder", "lbfgs"),
  laplace = approximation_spec("laplace", "lbfgs"))

fit_spec <- function(fit) {
  key <- if (identical(fit$sampler_backend, "nutpie")) "nutpie" else
    fit_algorithm(fit)
  spec <- fit_specs[[key]]
  if (is.null(spec)) stop("unknown algorithm '", key, "'", call. = FALSE)
  spec
}

# The Stan metric of a fit, or NULL when its sampler has none. NUTS fits
# made before the metric was recorded used diag_e.
fit_metric <- function(fit) {
  if (!is.null(fit$metric)) fit$metric else
    if (fit_spec(fit)$stan_metric) "diag_e"
}

strip_model_source <- function(model) {
  if (inherits(model, "stanli_model")) {
    model$source <- NULL
    model$cache <- NULL
  }
  model
}

# Every producer builds its fit here, so that every fit records the fields
# that the adapters read, including which algorithm and sampler made it.
# The rest of `...` are fields of that algorithm, such as `delta` for NUTS.
new_stanli_fit <- function(draws, sampler, unconstrained, columns, model,
                           seed, report, warmup, samples, thin, chains,
                           algorithm = "sampling", sampler_backend = "stan",
                           chain_id = 1L, save_warmup = FALSE,
                           warmup_draws = 0L, ...) {
  fit <- structure(list(
    draws = draws, sampler = sampler, unconstrained = unconstrained,
    columns = columns, model = strip_model_source(model), seed = seed,
    report = report,
    warmup = as.integer(warmup), samples = as.integer(samples),
    thin = as.integer(thin), chains = as.integer(chains),
    save_warmup = save_warmup, warmup_draws = as.integer(warmup_draws),
    algorithm = algorithm, sampler_backend = sampler_backend,
    chain_id = chain_id, ...), class = "stanli_fit")
  fit_spec(fit)
  fit
}

# Check that a fit's arrays agree with its metadata before an adapter reads
# them, and return the fit's spec. With `metadata = "warmup"` only the arrays
# and the warmup draw count are needed, which is all that as_stanfit() reads.
# `require` names further fields that the adapter reads. Fits from older
# versions, and hand-made ones, may lack `algorithm`; they are NUTS fits.
validate_stanli_fit <- function(x, metadata = c("sampling", "warmup"),
                                require = character(0)) {
  metadata <- match.arg(metadata)
  spec <- fit_spec(x)
  sampling <- metadata == "sampling"
  required <- c(require, if (sampling) c("warmup", "samples", "thin",
                                         "chains", "save_warmup") else
                  "warmup_draws")
  if (!all(required %in% names(x)))
    stop("fit lacks ", metadata, " metadata; sample with the current ",
         "Stanli version", call. = FALSE)
  if (sampling) {
    for (name in intersect(c("warmup", "samples", "thin", "chains",
                             "warmup_draws"), names(x)))
      check_integer(x[[name]], name,
                    min = if (name %in% c("warmup", "warmup_draws")) 0L else 1L)
    check_flag(x$save_warmup, "save_warmup")
    saved <- if (x$save_warmup) ceiling(x$warmup / x$thin) else 0L
  }
  d <- dim(x$draws)
  w <- if (is.null(x$warmup_draws)) saved else x$warmup_draws
  sampler_columns <- dimnames(x$sampler)[[3L]]
  needed <- if (sampling) c(spec$special, spec$diagnostics) else "lp__"
  # Legacy saved WALNUTS fits carry only lp__ and stepsize__.
  cols_ok <- all(needed %in% sampler_columns) ||
    (sampling && identical(spec$engine, "walnuts") &&
       identical(sampler_columns, c("lp__", "stepsize__")))
  agree <- length(d) == 3L && length(dim(x$sampler)) == 3L &&
    identical(dim(x$sampler)[1:2], d[1:2]) &&
    (!length(x$columns) || identical(dimnames(x$draws)[[3L]], x$columns)) &&
    cols_ok &&
    length(w) == 1L && is.numeric(w) && is.finite(w) && w >= 0 &&
    w == floor(w) && w < d[1L]
  if (agree && sampling) {
    agree <- d[1L] == saved + ceiling(x$samples / x$thin) &&
      d[2L] == x$chains && d[3L] == length(x$columns) && w == saved
  }
  if (!agree)
    stop("fit arrays and ", metadata, " metadata do not agree", call. = FALSE)
  invisible(spec)
}

# A named list of constrained values would otherwise be flattened and read
# on the unconstrained scale whenever its length happened to match.
check_unconstrained_init <- function(init) {
  if (is.list(init))
    stop("init is a list. Starting values here are on the unconstrained ",
         "scale, as a numeric vector or a matrix with one row per chain. To ",
         "start from constrained values such as list(sigma = 1), pass ",
         "unconstrain(model, init).", call. = FALSE)
  invisible(NULL)
}

# Starting points as the runtime reads them: `count` rows of unconstrained
# values, row-major, or nothing for random starts.
algorithm_inits <- function(model, init, count) {
  if (is.null(init)) return(numeric(0))
  check_unconstrained_init(init)
  n <- as.integer(model$n_unconstrained)
  count <- as.integer(count)
  m <- if (is.matrix(init)) init else if (is.numeric(init))
    matrix(rep(as.double(init), count), nrow = count, byrow = TRUE)
  if (!is.numeric(m) || !identical(dim(m), c(count, n)))
    stop("init must be a length-", n, " vector or a ", count, " x ", n,
         " matrix on the unconstrained scale", call. = FALSE)
  as.double(t(m))
}

# A stopped run returns no result. An R error that stopped it, such as a
# setTimeLimit() limit, is raised again; otherwise raise the interrupt the
# user sent.
algorithm_interrupt <- function(res, what) {
  if (!is.list(res) || !isTRUE(res$interrupted)) return(invisible(NULL))
  if (inherits(res$condition, "error")) stop(res$condition)
  signalCondition(structure(class = c("interrupt", "condition"),
                            list(message = paste(what, "interrupted"),
                                 call = NULL)))
  invokeRestart("abort")
}

# What Stan said that is worth more than a console line.
algorithm_notes <- function(res) {
  if (is.character(res$notes) && nzchar(res$notes))
    warning(res$notes, call. = FALSE)
  invisible(NULL)
}

# One `stanli_fit` for every algorithm that returns independent draws from an
# approximation: one chain, no warmup, and the per-draw log densities where a
# NUTS fit has its sampler columns.
approximation_fit <- function(model, algorithm, seed, values, diagnostics,
                              elapsed, extra = list()) {
  # C returns a (draw, 1, variable) array directly so R avoids aperm copies.
  arr <- values
  ndraw <- dim(arr)[1L]
  dimnames(arr) <- list(NULL, NULL, model$columns)
  sarr <- array(unlist(diagnostics, use.names = FALSE),
                dim = c(ndraw, 1L, length(diagnostics)),
                dimnames = list(NULL, NULL, names(diagnostics)))
  do.call(new_stanli_fit, c(list(
    draws = arr, sampler = sarr,
    unconstrained = array(numeric(0), dim = c(0L, 1L, model$n_unconstrained)),
    columns = model$columns, model = model, seed = seed,
    # the wall time of the whole run; there is no warmup
    report = list(warmup_seconds = 0, sampling_seconds = elapsed),
    warmup = 0L, samples = ndraw, thin = 1L, chains = 1L,
    algorithm = algorithm), extra))
}

# sample_model(fixed_param = TRUE), which has checked the arguments.
fixed_param_fit <- function(model, chains, seed, samples, thin, init,
                            init_radius, refresh, chain_id = 1L,
                            keep_cols = NULL, kept_columns = model$columns,
                            variable_schema = NULL, show_messages = TRUE) {
  chains <- as.integer(chains)
  samples <- as.integer(samples)
  thin <- as.integer(thin)
  opts <- list(seed = as.integer(seed), chains = chains, samples = samples,
               thin = thin, init_radius = as.double(init_radius),
               refresh = as.integer(refresh), chain_id = chain_id)
  res <- .Call("stanli_r_fixed_param", model$ptr, opts,
               algorithm_inits(model, init, chains), keep_cols, show_messages)
  algorithm_interrupt(res, "sampling")
  algorithm_notes(res)
  # C returns a (draw, chain, variable) array directly so R avoids aperm copies.
  arr <- res$values
  dimnames(arr) <- list(NULL, NULL, kept_columns)
  # CmdStan's two columns for this sampler, both zero by definition.
  sarr <- array(0, dim = c(res$draws, res$chains, 2L),
                dimnames = list(NULL, NULL, c("lp__", "accept_stat__")))
  new_stanli_fit(
    draws = arr, sampler = sarr,
    unconstrained = array(numeric(0),
                          dim = c(0L, res$chains, model$n_unconstrained)),
    columns = kept_columns, model = model, seed = seed,
    report = list(warmup_seconds = rep(0, res$chains),
                  sampling_seconds = res$seconds),
    warmup = 0L, samples = samples, thin = thin, chains = res$chains,
    algorithm = "fixed_param", chain_id = chain_id,
    variable_schema = variable_schema)
}

#' Variational inference with ADVI
#'
#' Fits a normal approximation on the unconstrained scale by stochastic
#' gradient ascent on the evidence lower bound, then draws from it. This is
#' Stan's own ADVI, the algorithm behind CmdStan's `variational` method and
#' `rstan::vb()`, with their defaults.
#'
#' @param model A `stanli_model`.
#' @param algorithm `"meanfield"` for independent normals, `"fullrank"` for a
#'   normal with a full covariance matrix.
#' @param seed Optional integer seed, or `NULL` (default) to draw one from
#'   R's RNG. Also the model-construction seed for this run when transformed
#'   data draws from it; see [stanli_model()].
#' @param iter Maximum number of iterations.
#' @param grad_samples,elbo_samples Monte Carlo draws for each gradient and
#'   for each evaluation of the lower bound.
#' @param eta Step size. Used as given when `adapt_engaged` is `FALSE`.
#' @param adapt_engaged Choose the step size by a short search first.
#' @param adapt_iter Iterations for each step size the search tries.
#' @param tol_rel_obj Relative change in the lower bound below which the fit
#'   is taken as converged.
#' @param eval_elbo Evaluate the lower bound every this many iterations.
#' @param draws Number of draws to take from the approximation.
#' @param init Optional starting point on the unconstrained scale; see
#'   [unconstrain()].
#' @param init_radius Random starts are drawn uniform(-r, r); 0 starts at the
#'   origin.
#' @param refresh Any positive value prints Stan's progress, including the
#'   table of lower-bound values. 0 prints nothing.
#' @details The approximation is not checked against the posterior. ADVI can
#'   stop early at a poor optimum, and a mean-field fit ignores correlation
#'   by construction, so compare with [sample_model()] before relying on the
#'   spread of the draws. Reaching `iter` without converging is reported as a
#'   warning and the fit reached so far is returned.
#'
#'   Stan measures the lower bound with every constant of the log density
#'   included. stanli evaluates the density `lp__` reports, which leaves out
#'   the constants of `~` statements, so for a model written with them the
#'   lower bound printed here differs from CmdStan's by a constant. The
#'   gradients and the random stream are the same, but the stopping rule is
#'   a relative change of the bound, so the fit can stop on a different
#'   iteration than CmdStan's with the same seed. A model that uses
#'   `target +=` throughout, as brms models do, is unaffected.
#' @return A `stanli_fit` with one chain of `draws` draws. Its `sampler`
#'   element holds `lp__`, the log density at each draw, and `lp_approx__`,
#'   the approximation's unnormalized log density there. `mean` holds every
#'   column at the mean of the approximation, and `report$sampling_seconds`
#'   the wall time of the run.
#' @export
variational_model <- function(model, algorithm = c("meanfield", "fullrank"),
                              seed = NULL, iter = 10000, grad_samples = 1,
                              elbo_samples = 100, eta = 1,
                              adapt_engaged = TRUE, adapt_iter = 50,
                              tol_rel_obj = 0.01, eval_elbo = 100,
                              draws = 1000, init = NULL, init_radius = 2,
                              refresh = 100) {
  algorithm <- match.arg(algorithm)
  seed <- resolve_run_seed(seed)
  # The runtime checks the ranges. Its options call draws output_samples,
  # and refresh is not one of them, so those two are checked here.
  opts <- list(
    seed = as.integer(seed),
    fullrank = algorithm == "fullrank",
    iter = check_integer(iter, "iter"),
    grad_samples = check_integer(grad_samples, "grad_samples"),
    elbo_samples = check_integer(elbo_samples, "elbo_samples"),
    eta = check_number(eta, "eta", finite = FALSE),
    adapt_engaged = check_flag(adapt_engaged, "adapt_engaged"),
    adapt_iter = check_integer(adapt_iter, "adapt_iter"),
    tol_rel_obj = check_number(tol_rel_obj, "tol_rel_obj", finite = FALSE),
    eval_elbo = check_integer(eval_elbo, "eval_elbo"),
    output_samples = check_integer(draws, "draws", min = 1L),
    init_radius = check_number(init_radius, "init_radius", finite = FALSE),
    refresh = check_integer(refresh, "refresh", min = 0L))
  load_runtime()
  model <- with_run_seed(model, seed)
  started <- proc.time()[["elapsed"]]
  res <- .Call("stanli_r_variational", model$ptr, opts,
               algorithm_inits(model, init, 1L))
  elapsed <- proc.time()[["elapsed"]] - started
  algorithm_interrupt(res, "variational inference")
  algorithm_notes(res)
  mean <- res$mean
  names(mean) <- model$columns
  approximation_fit(model, algorithm, seed, res$values,
                    list(lp__ = res$lp, lp_approx__ = res$lp_approx), elapsed,
                    list(mean = mean))
}

#' Pathfinder variational inference
#'
#' Follows an L-BFGS path towards the posterior mode, builds a normal
#' approximation at each point along it, keeps the one with the highest
#' evidence lower bound, and draws from that. This is Stan's own single-path
#' Pathfinder, what CmdStan's `pathfinder` method runs with `num_paths = 1`.
#'
#' @param model A `stanli_model`.
#' @param seed Optional integer seed, or `NULL` (default) to draw one from
#'   R's RNG.
#' @param num_paths Must be 1. Multi-path Pathfinder, which runs several
#'   paths and resamples their draws by importance, is not available in this
#'   version; see Details.
#' @param draws Number of draws to take from the approximation.
#' @param max_lbfgs_iters Maximum L-BFGS iterations.
#' @param num_elbo_draws Draws used to compare the approximations along the
#'   path.
#' @param history_size,init_alpha,tol_obj,tol_rel_obj,tol_grad,tol_rel_grad,tol_param
#'   L-BFGS settings, as in CmdStan.
#' @param calculate_lp Evaluate the log density at each draw. With `FALSE`,
#'   `lp__` is `NaN` except for the first `num_elbo_draws` draws, which Stan
#'   has already evaluated.
#' @param init Optional starting point on the unconstrained scale; see
#'   [unconstrain()].
#' @param init_radius A random start is drawn uniform(-r, r).
#' @param refresh Any positive value prints Stan's progress every that many
#'   L-BFGS iterations. 0 prints nothing.
#' @details Multi-path Pathfinder is held back because the multi-path
#'   service of Stan 2.40, the version stanli is built on, reads past the end
#'   of an array while it resamples. `num_paths` is kept as an argument so
#'   that code written for it says what it means; any value but 1 is an
#'   error. cmdstanr's default is four paths, so its default results are not
#'   what this function returns.
#'
#'   A single path is one normal approximation, with no importance
#'   resampling and no Pareto k diagnostic. It can be far from the posterior
#'   and nothing in the fit says so: compare with [sample_model()] before
#'   relying on it. `sample_model(pathfinder_init = )` uses the same
#'   algorithm to start NUTS.
#' @return A `stanli_fit` with one chain of `draws` draws. Its `sampler`
#'   element holds `lp__`, `lp_approx__`, and `path__`, which is 1 on every
#'   draw.
#' @export
pathfinder_model <- function(model, seed = NULL, num_paths = 1, draws = 1000,
                             max_lbfgs_iters = 1000, num_elbo_draws = 25,
                             history_size = 5, init_alpha = 0.001,
                             tol_obj = 1e-12, tol_rel_obj = 1e4,
                             tol_grad = 1e-8, tol_rel_grad = 1e7,
                             tol_param = 1e-8, calculate_lp = TRUE,
                             init = NULL, init_radius = 2, refresh = 0) {
  seed <- resolve_run_seed(seed)
  num_paths <- check_integer(num_paths, "num_paths", min = 1L)
  if (num_paths != 1L)
    stop("multi-path Pathfinder is not available in this version: Stan ",
         "2.40's multi-path service reads past the end of an array while ",
         "resampling. Use num_paths = 1 for single-path Pathfinder.",
         call. = FALSE)
  # The runtime checks the ranges; its options call draws num_draws.
  draws <- check_integer(draws, "draws", min = 1L)
  # The runtime's options keep the two multi-path fields (the resampled draw
  # count and the resampling switch); they are filled and not read.
  opts <- list(
    seed = as.integer(seed),
    num_paths = num_paths,
    num_draws = draws,
    num_psis_draws = draws,
    num_elbo_draws = check_integer(num_elbo_draws, "num_elbo_draws"),
    max_lbfgs_iters = check_integer(max_lbfgs_iters, "max_lbfgs_iters"),
    history_size = check_integer(history_size, "history_size"),
    init_alpha = check_number(init_alpha, "init_alpha", finite = FALSE),
    tol_obj = check_number(tol_obj, "tol_obj", finite = FALSE),
    tol_rel_obj = check_number(tol_rel_obj, "tol_rel_obj", finite = FALSE),
    tol_grad = check_number(tol_grad, "tol_grad", finite = FALSE),
    tol_rel_grad = check_number(tol_rel_grad, "tol_rel_grad", finite = FALSE),
    tol_param = check_number(tol_param, "tol_param", finite = FALSE),
    init_radius = check_number(init_radius, "init_radius", finite = FALSE),
    psis_resample = TRUE,
    calculate_lp = check_flag(calculate_lp, "calculate_lp"),
    refresh = check_integer(refresh, "refresh"))
  load_runtime()
  model <- with_run_seed(model, seed)
  started <- proc.time()[["elapsed"]]
  res <- .Call("stanli_r_pathfinder", model$ptr, opts,
               algorithm_inits(model, init, 1L))
  elapsed <- proc.time()[["elapsed"]] - started
  algorithm_interrupt(res, "Pathfinder")
  algorithm_notes(res)
  approximation_fit(model, "pathfinder", seed, res$values,
                    list(lp__ = res$lp, lp_approx__ = res$lp_approx,
                         path__ = res$path), elapsed)
}

#' Draws from a Laplace approximation
#'
#' Draws from the normal distribution, on the unconstrained scale, centred at
#' the posterior mode with the curvature of the log density there. This is
#' Stan's own Laplace sampling, the algorithm behind CmdStan's `laplace`
#' method.
#'
#' @param model A `stanli_model`.
#' @param seed Optional integer seed, or `NULL` (default) to draw one from
#'   R's RNG.
#' @param draws Number of draws.
#' @param mode The mode to expand around: the result of [optimize_model()],
#'   or a point on the unconstrained scale (see [unconstrain()]). `NULL` runs
#'   [optimize_model()] with `seed`, `iter`, `init` and `init_radius`.
#' @param jacobian `TRUE`, the default as in CmdStan's `laplace`, expands
#'   the posterior density of the unconstrained parameters, with the
#'   change-of-variables Jacobian. `FALSE` expands the density without it,
#'   about a penalized maximum likelihood. The mode must come from
#'   [optimize_model()] with the same `jacobian`.
#' @param iter,init,init_radius Settings for the optimizer when `mode` is
#'   `NULL`.
#' @param calculate_lp Evaluate the log density at each draw. `FALSE` leaves
#'   `lp__` as `NaN`.
#' @param refresh Any positive value prints Stan's progress every that many
#'   draws. 0 prints nothing.
#' @details The curvature is Stan's finite-difference Hessian of the
#'   gradient. A point that is not a mode, or a mode with a direction of zero
#'   or positive curvature, has no normal approximation; Stan does not check
#'   for it and the draws are then meaningless or not finite.
#' @return A `stanli_fit` with one chain of `draws` draws. Its `sampler`
#'   element holds `lp__`, the log density at each draw, and `lp_approx__`,
#'   the approximation's unnormalized log density there. `mode` holds the
#'   unconstrained point that was expanded around.
#' @export
laplace_model <- function(model, seed = NULL, draws = 1000, mode = NULL,
                          jacobian = TRUE, iter = 2000, init = NULL,
                          init_radius = 2, calculate_lp = TRUE, refresh = 0) {
  seed <- resolve_run_seed(seed)
  jacobian <- check_flag(jacobian, "jacobian")
  # Checked here because a NULL mode runs the optimizer first.
  draws <- check_integer(draws, "draws", min = 1L)
  load_runtime()
  model <- with_run_seed(model, seed)
  if (is.null(mode))
    mode <- optimize_model(model, seed = seed, iter = iter, init = init,
                           init_radius = init_radius, jacobian = jacobian)
  if (is.list(mode)) {
    if (!is.null(mode$jacobian) && !identical(mode$jacobian, jacobian))
      stop("mode was found with jacobian = ", mode$jacobian,
           "; pass the same jacobian to laplace_model()", call. = FALSE)
    mode <- mode$unconstrained
  }
  if (!is.numeric(mode) || length(mode) != model$n_unconstrained ||
      any(!is.finite(mode)))
    stop("mode must be the result of optimize_model() or ",
         model$n_unconstrained, " finite unconstrained values", call. = FALSE)
  opts <- list(seed = as.integer(seed), draws = draws, jacobian = jacobian,
               calculate_lp = check_flag(calculate_lp, "calculate_lp"),
               refresh = check_integer(refresh, "refresh", min = 0L))
  started <- proc.time()[["elapsed"]]
  res <- .Call("stanli_r_laplace", model$ptr, opts, as.double(mode))
  elapsed <- proc.time()[["elapsed"]] - started
  algorithm_interrupt(res, "Laplace sampling")
  algorithm_notes(res)
  approximation_fit(model, "laplace", seed, res$values,
                    list(lp__ = res$lp, lp_approx__ = res$lp_approx), elapsed,
                    list(mode = as.double(mode)))
}
