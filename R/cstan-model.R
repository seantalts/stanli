#' Native CmdStanR-style model interface
#'
#' Retain Stan source in a native model object. Its `$sample()` method accepts
#' CmdStanR-style sampling arguments (`data`, `chains`, `parallel_chains`,
#' `iter_warmup`, `iter_sampling`, `seed`, `init`, `adapt_delta`,
#' `max_treedepth`, `thin`, `save_warmup`, `refresh`, `init_radius`,
#' `pathfinder_init`, `threads_per_chain`, `include_paths`, `metric`,
#' `inv_metric`, `step_size`, `adapt_engaged`, `adapt_metric`, `show_messages`)
#' and returns a native [as_cstanfit()] object. Model preparation happens when
#' sampling, using the supplied data and seed, including RNG calls in
#' transformed data.
#'
#' @param model_code A single string of Stan program source.
#' @param include_paths Directories searched for Stan `#include` files; see
#'   [stanli_model()]. Resolved when the model object is created; files are read
#'   when `$sample()` prepares the model.
#' @return A `stanli_cstanmodel` with `$sample(...)`, `$code()`, and
#'   `$model_name()` methods. `$sample()` accepts `threads_per_chain` for native
#'   within-chain parallelism and `parallel_chains` for concurrent chains.
#' @details Neither cmdstanr, rstan, CmdStan, nor a C++ toolchain is needed.
#'   This object provides the sampling subset of the CmdStanR model interface,
#'   with its own class; it does not provide compilation methods, compiler
#'   options, or CSV output. Unsupported sampling arguments produce an error
#'   before model preparation.
#'
#'   In `$sample()`, `init` accepts a constrained parameter list (including
#'   partial lists), one list per chain, a function returning a list (optionally
#'   accepting `chain_id`), a numeric radius (`0` starts at the unconstrained
#'   origin), a `posterior` draws object, a `stanli_cstanfit`, or `NULL` for
#'   random initialization. Existing Stanli models and unconstrained initial
#'   values can be used through [sample_model()] followed by [as_cstanfit()].
#' @examples
#' model <- cstan_model("parameters { real a; } model { a ~ normal(0, 1); }")
#' model$code()
#' if (stanli_available()) model$sample(chains = 1, iter_warmup = 20,
#'                                    iter_sampling = 20, seed = 1, refresh = 0)
#' @md
#' @export
cstan_model <- function(model_code, include_paths = NULL) {
  if (!is.character(model_code) || length(model_code) != 1L ||
      is.na(model_code) || !nzchar(trimws(model_code)))
    stop("model_code must be a single nonempty string of Stan source", call. = FALSE)
  paths <- resolve_include_paths(model_code, include_paths)
  if (!length(paths)) paths <- NULL
  # The compiled MIR, kept for later $sample() calls on the same paths.
  cache <- new.env(parent = emptyenv())
  structure(list(
    code = function() model_code,
    model_name = function() "stanli_model",
    sample = function(..., include_paths = paths)
      sample_cstan_impl(model_code = model_code, ...,
                        include_paths = include_paths,
                        mir_cache = if (identical(include_paths, paths)) cache)
  ), class = "stanli_cstanmodel")
}

#' @export
print.stanli_cstanmodel <- function(x, ...) {
  cat("<stanli CmdStanR-style model:", x$model_name(), ">\n")
  invisible(x)
}
