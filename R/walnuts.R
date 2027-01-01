#' Sample a model with WALNUTS
#'
#' Runs WALNUTS, the within-orbit adaptive step-length No-U-Turn sampler
#' (arXiv:2506.18746), through the walnutpie implementation built into the
#' runtime. NUTS uses one step size
#' for a whole trajectory. WALNUTS halves the step inside a trajectory where
#' the energy error grows too large, which helps on funnels and other
#' posteriors whose curvature changes from place to place. [sample_model()]
#' stays the default sampler.
#'
#' Chains run in parallel by default (`parallel_chains = NULL` runs up to
#' `chains` chains concurrently, capped at 2 under `_R_CHECK_LIMIT_CORES_`),
#' using the same thread pool as [sample_model()]. Draws are bitwise identical
#' across values of `parallel_chains` for a fixed `seed`. Each chain uses the
#' model's `threads_per_chain`.
#'
#' Chain `c` uses the random stream for `(seed, chain_id + c - 1)`, as in
#' [sample_model()]. Without `pathfinder_init`, a run of chains 1 to 4 gives
#' the same draws, chain for chain, as four one-chain runs with
#' `chain_id = 1:4` and the same `seed`.
#' Without `init` or `pathfinder_init`, a chain starts where the NUTS chain
#' with the same `seed` and chain id starts. With `pathfinder_init`, all
#' chains' starts come from one Pathfinder run seeded by the first chain's
#' id, so splitting the run into separate calls can change the starts.
#' Generated quantities draw from the stream that [sample_model()] would
#' give that seed and chain id, but they do not match its draws, because
#' NUTS shares that stream with the sampler.
#'
#' The result is a `stanli_fit`, so [summary.stanli_fit()],
#' `posterior::as_draws_array()`, `rstantools::log_lik()`, [as_stanfit()], and
#' [as_cstanfit()] work on it.
#' Compared with a NUTS run:
#' * `fit$sampler` holds the 7 standard columns (`lp__`, `accept_stat__`,
#'   `stepsize__`, `treedepth__`, `n_leapfrog__`, `divergent__`, `energy__`)
#'   plus two WALNUTS-specific columns: `rev_fail__` (1 when a reversibility
#'   check cut the trajectory short) and `max_halvings__` (peak step-halving
#'   depth in `0..5` during the transition). `divergent__` marks a true
#'   integrator failure (exhausting `max_step_halvings` with energy error above
#'   `max_error`), separate from `rev_fail__`.
#' * `fit$metric` is `"diag_e"` and `fit$inv_metric` holds each chain's adapted
#'   diagonal inverse mass matrix, so `as_cstanfit(fit)$inv_metric()` works.
#' * The maximum tree depth is 10 and a macro step can be halved at most 5
#'   times. Neither can be changed.
#' * There is no thinning and no saved warmup.
#' * `report$warmup_seconds` and `report$sampling_seconds` report per-chain
#'   wall times for each phase.
#' * [stanli_diagnose()] and `nuts_params()` work on WALNUTS fits;
#'   [stanli_diagnose()] also flags a high `rev_fail__` rate with a hint to
#'   raise `max_error`. [sample_more()] still requires a NUTS fit.
#'
#' Transformed data that draws random numbers uses `seed`, as it does in
#' [sample_model()], and the fit's `model` is the model built under it.
#'
#' @param model A `stanli_model`.
#' @param chains,seed,warmup,samples Number of chains, seed (`NULL` draws
#'   from R's RNG; an explicit integer leaves `.Random.seed` untouched),
#'   warmup iterations and post-warmup draws per chain.
#' @param max_error The largest change in the Hamiltonian allowed across one
#'   macro step before WALNUTS halves the step (default `2`). Smaller values
#'   halve more aggressively and increase reversibility-check failures; low ESS
#'   or a high `rev_fail__` rate calls for a *larger* `max_error`.
#' @param init Optional starting point on the unconstrained scale: one vector
#'   for every chain, or a matrix with one row per chain, as in
#'   [sample_model()]. See [unconstrain()].
#' @param init_radius Random starts are drawn uniform(-r, r); 0 starts at the
#'   origin.
#' @param chain_id Id of the first chain, a positive integer, as in
#'   [sample_model()].
#' @param refresh Print a progress update every `refresh` iterations within
#'   each phase, plus the first and last iteration of the phase. Set to 0 for
#'   no output.
#' @param pathfinder_init Optional named list enabling Pathfinder-generated
#'   starts, as in [sample_model()]. An empty list uses defaults; supported
#'   entries are `num_iterations` (1000), `num_elbo_draws` (25),
#'   `history_size` (5), and Pathfinder's own `init_radius` (2). Uses `seed`
#'   and the first `chain_id`, returns one start per chain, and cannot be
#'   combined with `init`. Single-path Pathfinder does not perform PSIS
#'   resampling.
#' @param pars Optional names of variables to keep, as in [sample_model()].
#' @param include If `TRUE` (default), keep only `pars`; if `FALSE`, drop
#'   `pars`.
#' @param parallel_chains Chains to run at once. Defaults to all of them
#'   (capped at 2 under `_R_CHECK_LIMIT_CORES_`), as in [sample_model()].
#' @param ... Not used. Options that WALNUTS lacks, such as `thin` or
#'   `delta`, are an error.
#' @details Interrupting R (Ctrl-C, or the stop button in RStudio) stops the
#'   running WALNUTS chain cooperatively on current runtimes, raises the usual
#'   interrupt, and returns no fit. An R error raised during the run, such as
#'   a time limit from setTimeLimit(), stops it the same way and is then
#'   raised as that error.
#' @return An object of class `stanli_fit` with `algorithm` and
#'   `sampler_backend` set to `"walnuts"`, `metric = "diag_e"`, `inv_metric`
#'   holding each chain's adapted diagonal inverse mass matrix, `max_error`
#'   recording the setting, and `step_size` the adapted macro step size of each
#'   chain.
#' @export
sample_walnuts <- function(model, chains = 4, seed = NULL, warmup = 1000,
                           samples = 1000, max_error = 2, init = NULL,
                           init_radius = 2, chain_id = 1L, refresh = 100,
                           pathfinder_init = NULL, pars = NULL,
                           include = TRUE, parallel_chains = NULL, ...) {
  if (!inherits(model, "stanli_model"))
    stop("model must be a stanli_model", call. = FALSE)
  extra <- names(list(...))
  if (length(list(...)))
    stop(if (is.null(extra) || !all(nzchar(extra))) "unnamed arguments are" else
           paste(paste(extra, collapse = ", "),
                 if (length(extra) > 1L) "are" else "is"),
         " not available in sample_walnuts(): supported arguments are ",
         "model, chains, seed, warmup, samples, max_error, init, init_radius, ",
         "chain_id, refresh, pathfinder_init, pars, include and ",
         "parallel_chains", call. = FALSE)
  seed <- resolve_run_seed(seed)
  chains <- check_integer(chains, "chains", min = 1L)
  chain_id <- check_chain_id(chain_id, chains)
  warmup <- check_integer(warmup, "warmup", min = 0L)
  samples <- check_integer(samples, "samples", min = 1L)
  max_error <- check_number(max_error, "max_error", min = 0, strict = TRUE)
  init_radius <- check_number(init_radius, "init_radius", min = 0)
  refresh <- check_integer(refresh, "refresh", min = 0L)
  pathfinder_init <- check_pathfinder_init(init, pathfinder_init)
  load_runtime()
  if (is.null(parallel_chains)) {
    parallel_chains <- default_parallel_chains(chains)
  }
  parallel_chains <- check_integer(parallel_chains, "parallel_chains", min = 1L)
  model <- with_run_seed(model, seed)
  selection <- select_sample_columns(model, pars, include)
  if (!is.null(pathfinder_init))
    init <- pathfinder_inits(model, seed, chains, pathfinder_init, chain_id)
  starts <- algorithm_inits(model, init, chains)
  res <- .Call("stanli_r_walnuts", model$ptr,
               list(seed = as.integer(seed), chains = chains, warmup = warmup,
                    samples = samples, max_error = max_error,
                    refresh = refresh, chain_id = chain_id,
                    init_radius = init_radius, num_threads = parallel_chains),
               starts, selection$indices)
  algorithm_interrupt(res, "sampling")
  dimnames(res$draws) <- list(NULL, NULL, selection$columns)
  sc <- .Call("stanli_r_sampler_columns")
  dimnames(res$sampler) <- list(NULL, NULL,
                                c(sc, "rev_fail__", "max_halvings__"))
  fit <- new_stanli_fit(
    draws = res$draws, sampler = res$sampler, unconstrained = res$unconstrained,
    columns = selection$columns, model = model, seed = seed,
    report = list(warmup_seconds = res$warmup_seconds,
                  sampling_seconds = res$sampling_seconds),
    warmup = warmup, samples = samples, thin = 1L, chains = chains,
    algorithm = "walnuts", sampler_backend = "walnuts", chain_id = chain_id,
    max_depth = 10L, max_error = max_error, metric = "diag_e",
    inv_metric = split_inv_metric(res$inv_metric, "diag_e", chains,
                                  model$n_unconstrained),
    step_size = res$sampler[samples, , "stepsize__"])
  if (!is.null(selection$schema)) fit$variable_schema <- selection$schema
  fit
}
