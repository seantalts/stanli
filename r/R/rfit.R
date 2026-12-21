# A native, RStan-shaped view of a fit. It owns its class and methods; it does
# not register RStan's S4 classes or require that package to be installed.

#' @keywords internal
#' @noRd
as_rfit <- function(x) {
  if (inherits(x, "stanli_rfit")) return(x)
  if (!inherits(x, "stanli_fit")) stop("x must be a stanli_fit", call. = FALSE)
  validate_stanli_fit(x, "warmup")
  n <- length(post_warmup_rows(x))
  x$rfit_permutation <- fit_permutations(x$seed, dim(x$draws)[2L], n)
  class(x) <- c("stanli_rfit", class(x))
  x
}

rfit_array <- function(object, inc_warmup = FALSE) {
  if (!inherits(object, "stanli_fit"))
    stop("object must be a stanli_fit", call. = FALSE)
  rows <- post_warmup_rows(object, inc_warmup)
  d <- dim(object$draws)
  arr <- array(c(object$draws, object$sampler[, , "lp__", drop = FALSE]),
               dim = c(d[1:2], d[3] + 1L),
               dimnames = list(iterations = NULL,
                               chains = paste0("chain:", fit_chain_ids(object, d[2])),
                               parameters = c(object$columns, "lp__")))
  arr[rows, , , drop = FALSE]
}

rfit_variables <- function(variables, columns, pars, include = TRUE,
                           schema = NULL) {
  of <- column_base(fit_column_variables(variables, columns,
                                         rebuild = FALSE,
                                         schema = schema)$col_vars)
  if (is.null(pars)) return(unique(of))
  if (!is.character(pars) || anyNA(pars) || anyDuplicated(pars))
    stop("pars must contain unique parameter names", call. = FALSE)
  selected <- select_draw_variables(columns, pars)
  if (include) pars else {
    # Preserve intact containers, returning indexed elements for partial exclusions.
    remaining <- setdiff(seq_along(columns), selected)
    bases <- unique(of[remaining])
    unlist(lapply(bases, function(base) {
      full <- select_draw_variables(columns, base)
      if (all(full %in% remaining)) base else columns[intersect(full, remaining)]
    }), use.names = FALSE)
  }
}

#' @keywords internal
#' @noRd
extract <- function(object, pars = NULL, permuted = TRUE, inc_warmup = FALSE,
                    include = TRUE, ...) {
  if (length(list(...))) stop("unsupported extract arguments", call. = FALSE)
  for (flag in c("permuted", "inc_warmup", "include")) check_flag(get(flag), flag)
  if (permuted && !inherits(object, "stanli_rfit")) object <- as_rfit(object)
  arr <- rfit_array(object, inc_warmup = !permuted && inc_warmup)
  columns <- dimnames(arr)[[3L]]
  schema <- append_schema_variable(fit_variable_schema(object), "lp__", integer(0))
  variables <- schema$variables
  pars <- rfit_variables(variables, columns, pars, include, schema = schema)
  if (!permuted)
    return(arr[, , select_draw_variables(columns, pars), drop = FALSE])
  layout <- variable_layout(variables)
  n <- dim(arr)[1L]
  permutation <- object$rfit_permutation
  # Permutations of another draw count would drop or repeat draws; those of
  # the fit's seed are the ones as_rfit() gives it.
  if (length(permutation) != dim(arr)[2L] ||
      !all(vapply(permutation, function(p) identical(sort(p), seq_len(n)),
                  logical(1))))
    permutation <- fit_permutations(object$seed, dim(arr)[2L], n)
  chain_rows <- unlist(lapply(seq_len(dim(arr)[2L]), function(chain)
    permutation[[chain]] + (chain - 1L) * n), use.names = FALSE)
  flat <- matrix(arr, nrow = n * dim(arr)[2L])
  bases <- column_base(names(variables))
  out <- lapply(pars, function(par) {
    if (!par %in% names(variables) && par %in% bases) {
      slots <- names(variables)[bases == par]
      return(nest_tuple_slots(lapply(stats::setNames(nm = slots), function(slot) {
        index <- match(schema$columns[schema$col_vars == slot], columns)
        array(flat[chain_rows, index], dim = c(length(chain_rows), variables[[slot]]))
      })))
    }
    index <- select_draw_variables(columns, par)
    shape <- if (par %in% names(layout$dimensions)) layout$dimensions[[par]] else integer(0)
    value <- array(flat[chain_rows, index, drop = FALSE], dim = c(length(chain_rows), shape))
    dimnames(value) <- c(list(iterations = NULL), rep(list(NULL), length(shape)))
    value
  })
  names(out) <- pars
  out
}

#' Summary method for internal `stanli_rfit` objects
#' @param object A `stanli_rfit`.
#' @param pars Parameter names or indexed element names.
#' @param probs Quantile probabilities.
#' @param ... Reserved; unsupported arguments produce an error.
#' @return A list with `summary` and `c_summary`.
#' @keywords internal
#' @export
summary.stanli_rfit <- function(object, pars = NULL,
                                probs = c(0.025, 0.25, 0.5, 0.75, 0.975), ...) {
  if (length(list(...))) stop("unsupported summary arguments", call. = FALSE)
  if (!requireNamespace("posterior", quietly = TRUE))
    stop("summary needs the posterior package", call. = FALSE)
  if (!is.numeric(probs) || anyNA(probs) || any(probs < 0 | probs > 1))
    stop("probs must be probabilities between 0 and 1", call. = FALSE)
  arr <- extract(object, pars = pars, permuted = FALSE)
  # RStan prints matrix/array elements in row-major order in summaries,
  # while extraction retains Stan's column-major serialization order.
  columns <- dimnames(arr)[[3L]]
  schema <- append_schema_variable(fit_variable_schema(object), "lp__", integer(0))
  variables <- schema$variables
  layout <- variable_layout(variables)
  of <- fit_column_variables(variables, columns, rebuild = FALSE,
                             schema = schema)$col_vars
  indices <- unlist(lapply(unique(of), function(par) {
    # `of` names runtime variables, which for tuple slots (`g.1:1`) are not
    # prefixes of their column names (`g[1:1]`), so match on `of` itself.
    selected <- which(of == par)
    shape <- layout$dimensions[[par]]
    if (length(shape) > 1L) {
      names <- schema$columns[schema$col_vars == par]
      printed <- as.vector(aperm(array(names, shape), rev(seq_along(shape))))
      selected <- selected[order(match(columns[selected], printed))]
    }
    selected
  }), use.names = FALSE)
  arr <- arr[, , indices, drop = FALSE]
  labels <- names(stats::quantile(0, probs = probs))
  single <- function(x) c(mean = mean(x), sd = stats::sd(x), stats::quantile(x, probs))
  result <- matrix(NA_real_, nrow = dim(arr)[3L], ncol = 5L + length(probs),
                   dimnames = list(dimnames(arr)[[3L]],
                     c("mean", "se_mean", "sd", labels, "n_eff", "Rhat")))
  chain_result <- array(NA_real_, dim = c(dim(arr)[3L], 2L + length(probs), dim(arr)[2L]),
                        dimnames = list(dimnames(arr)[[3L]], c("mean", "sd", labels),
                                        dimnames(arr)[[2L]]))
  for (j in seq_len(dim(arr)[3L])) {
    draws <- matrix(arr[, , j], nrow = dim(arr)[1L])
    ess <- posterior::ess_basic(draws)
    sd <- stats::sd(as.numeric(draws))
    result[j, ] <- c(mean(draws), sd / sqrt(ess), sd,
                     stats::quantile(draws, probs), ess, posterior::rhat_basic(draws))
    for (chain in seq_len(dim(arr)[2L])) chain_result[j, , chain] <- single(draws[, chain])
  }
  list(summary = result, c_summary = chain_result)
}

#' @keywords internal
#' @noRd
get_sampler_params <- function(object, inc_warmup = TRUE) {
  check_flag(inc_warmup, "inc_warmup")
  require_nuts_fit(object, "get_sampler_params()")
  rows <- post_warmup_rows(object, inc_warmup)
  pars <- nuts_diagnostics
  lapply(seq_len(dim(object$sampler)[2L]), function(chain) {
    matrix(object$sampler[rows, chain, pars, drop = FALSE], nrow = length(rows),
           dimnames = list(NULL, pars))
  })
}

#' @keywords internal
#' @noRd
get_elapsed_time <- function(object) {
  out <- cbind(warmup = object$report$warmup_seconds,
               sample = object$report$sampling_seconds)
  rownames(out) <- paste0("chain:", fit_chain_ids(object, nrow(out)))
  out
}
