#' @keywords internal
#' @noRd
sample_cstan <- function(model_code, data = list(), chains = 4, parallel_chains = NULL,
                         iter_warmup = 1000, iter_sampling = 1000, seed = NULL,
                         init = NULL, adapt_delta = 0.8, max_treedepth = 10,
                         thin = 1, save_warmup = FALSE, refresh = 100,
                         init_radius = 2, pathfinder_init = NULL,
                         threads_per_chain = 1, include_paths = NULL,
                         metric = c("diag_e", "dense_e", "unit_e"),
                         inv_metric = NULL, step_size = NULL,
                         adapt_engaged = NULL, adapt_metric = TRUE,
                         show_messages = TRUE, ...) {
  # Pass each argument on by name, so that it is evaluated here, lazily.
  args <- setdiff(names(formals()), "...")
  eval(as.call(c(sample_cstan_impl, stats::setNames(lapply(args, as.name), args),
                 quote(...))))
}

# sample_cstan() with the same arguments and defaults, plus `mir_cache`: an
# environment from cstan_model() that holds the model's compiled MIR in
# `mir`. The first run compiles into it and later runs reuse it, so the
# model compiles once and its #include files are read once. A test checks
# that the two signatures agree.
sample_cstan_impl <- function(model_code, data = list(), chains = 4,
                              parallel_chains = NULL,
                              iter_warmup = 1000, iter_sampling = 1000,
                              seed = NULL, init = NULL, adapt_delta = 0.8,
                              max_treedepth = 10, thin = 1, save_warmup = FALSE,
                              refresh = 100, init_radius = 2,
                              pathfinder_init = NULL, threads_per_chain = 1,
                              include_paths = NULL,
                              metric = c("diag_e", "dense_e", "unit_e"),
                              inv_metric = NULL, step_size = NULL,
                              adapt_engaged = NULL, adapt_metric = TRUE,
                              show_messages = TRUE, ..., mir_cache = NULL) {
  if (length(list(...))) stop("unsupported sample_cstan arguments: ",
                             paste(names(list(...)), collapse = ", "), call. = FALSE)
  for (name in c("chains", "threads_per_chain", "iter_sampling", "max_treedepth", "thin"))
    check_integer(get(name), name, min = 1L)
  if (!is.null(parallel_chains))
    check_integer(parallel_chains, "parallel_chains", min = 1L)
  check_integer(iter_warmup, "iter_warmup", min = 0L)
  check_integer(refresh, "refresh", min = 0L)
  check_flag(save_warmup, "save_warmup")
  check_number(adapt_delta, "adapt_delta", min = 0, max = 1, strict = TRUE,
               msg = "adapt_delta must be between 0 and 1")
  check_number(init_radius, "init_radius", min = 0,
               msg = "init_radius must be finite and nonnegative")
  if (!is.null(init) && !is.null(pathfinder_init))
    stop("init and pathfinder_init cannot be combined", call. = FALSE)
  # A number is a radius, as in cmdstanr.
  if (is.numeric(init) && length(init) == 1L && !is.object(init)) {
    init_radius <- init
    init <- NULL
    if (!is.finite(init_radius) || init_radius < 0)
      stop("init must be finite and nonnegative when it is a number",
           call. = FALSE)
  }
  draws_init <- inherits(init, c("draws", "stanli_cstanfit"))
  if (!is.null(init) && !draws_init && (is.object(init) ||
      (!is.list(init) && !is.function(init))))
    stop("init must be a constrained list, a function, a number, a draws ",
         "object or an MCMC fit", call. = FALSE)
  metric <- match.arg(metric)
  seed <- resolve_run_seed(seed)
  if (is.null(mir_cache)) {
    model <- stanli_model(code = model_code, data = data, seed = seed,
                          threads_per_chain = threads_per_chain,
                          include_paths = include_paths)
  } else {
    if (is.null(mir_cache$mir))
      mir_cache$mir <- compile_stan_mir(model_code, include_paths,
                                        model_only = TRUE)
    model <- stanli_model(mir = mir_cache$mir, data = data, seed = seed,
                          threads_per_chain = threads_per_chain)
    model$model_code <- model_code
  }
  unconstrained <- NULL
  if (draws_init) init <- draws_inits(model, init, chains, seed)
  if (!is.null(init)) {
    unconstrained <- resolve_constrained_inits(
      model, init, chains = chains, seed = seed, init_radius = init_radius,
      retry = FALSE, allow_empty_unnamed = FALSE,
      per_chain_msg = "init must supply one named list per chain",
      list_msg = "init must supply a named list of parameters")
  }
  resolved_parallel <- if (is.null(parallel_chains)) {
    default_parallel_chains(chains)
  } else {
    min(chains, parallel_chains)
  }
  as_cstanfit(sample_model(model, chains = chains, parallel_chains = resolved_parallel,
    warmup = iter_warmup, samples = iter_sampling, seed = seed, init = unconstrained,
    delta = adapt_delta, max_depth = max_treedepth, thin = thin, save_warmup = save_warmup,
    refresh = refresh, init_radius = init_radius, pathfinder_init = pathfinder_init,
    metric = metric,
    inv_metric = inv_metric, step_size = step_size,
    adapt_engaged = adapt_engaged, adapt_metric = adapt_metric,
    show_messages = show_messages))
}

# One constrained start per chain from draws, as cmdstanr 1.0 takes them:
# recycled when there are fewer draws than chains, otherwise a sample
# without replacement. A parameter whose columns are all there is given;
# the rest start at random.
draws_inits <- function(model, init, chains, seed) {
  if (!requireNamespace("posterior", quietly = TRUE))
    stop("draws as init need the posterior package", call. = FALSE)
  if (inherits(init, "stanli_cstanfit")) init <- init$draws()
  draws <- as.data.frame(posterior::as_draws_df(init))
  if (!nrow(draws)) stop("init has no draws", call. = FALSE)
  rows <- if (nrow(draws) < chains) rep_len(seq_len(nrow(draws)), chains) else
    preserve_random_seed({
      set.seed(seed)
      sample.int(nrow(draws), chains)
    })
  variables <- runtime_variables(model$ptr, parameters = TRUE)
  columns <- lapply(names(variables), function(name)
    variable_columns(variables[name]))
  names(columns) <- names(variables)
  # A zero-size parameter has no columns. It is left out, except as a part
  # of a tuple, which is given only when every part is.
  bases <- variable_base(names(variables))
  given <- vapply(seq_along(columns), function(k)
    (length(columns[[k]]) > 0L || bases[k] != names(variables)[k]) &&
      all(columns[[k]] %in% names(draws)), logical(1))
  for (base in unique(bases)) given[bases == base] <- all(given[bases == base])
  used <- unlist(columns[given], use.names = FALSE)
  bad <- vapply(used, function(col) any(!is.finite(draws[[col]][rows])),
                logical(1))
  if (any(bad)) {
    names <- unique(column_base(used[bad]))
    stop(if (length(names) > 1) "Variables: " else "Variable: ",
         paste(names, collapse = ", "), " contains NA or Inf values!",
         call. = FALSE)
  }
  given_vars <- variables[given]
  lapply(rows, function(row) {
    values <- if (length(used))
      vapply(used, function(col) draws[[col]][row], numeric(1),
             USE.NAMES = FALSE)
    else numeric(0)
    unflatten_variables(values, given_vars, fold_tuples = TRUE,
                        tuple_natural = TRUE)
  })
}
