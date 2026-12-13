# The draws interface brms and the rest of the Stan R stack consume.

#' Convert a fit to a draws array
#'
#' Returns an object the posterior package understands: a
#' `draws_array` with dimensions (iteration, chain, variable). Without
#' posterior installed this is still a plain array with the same
#' dimensions and dimnames, which is what most consumers actually read.
#' For generic dispatch over arbitrary draw formats when `posterior` is
#' attached, call `posterior::as_draws_array()` (or `posterior::as_draws*()`).
#'
#' @param x A `stanli_fit`.
#' @param include_sampler Append the seven sampler columns (`lp__`,
#'   `accept_stat__`, ...), which is what a CSV reader would see.
#' @param inc_warmup Include saved warmup draws. Defaults to `FALSE`.
#' @return A `draws_array`, or a plain array when posterior is absent.
#' @export
as_draws_array <- function(x, include_sampler = FALSE, inc_warmup = FALSE) {
  arr <- fit_draws_raw_array(x, include_sampler = include_sampler,
                             inc_warmup = inc_warmup)
  if (requireNamespace("posterior", quietly = TRUE)) {
    return(posterior::as_draws_array(arr))
  }
  arr
}

fit_draws_raw_array <- function(x, include_sampler = FALSE, inc_warmup = FALSE) {
  rows <- post_warmup_rows(x, inc_warmup)
  slice <- length(rows) != dim(x$draws)[1L]
  arr <- if (slice) x$draws[rows, , , drop = FALSE] else x$draws
  if (include_sampler) {
    sarr <- if (slice) x$sampler[rows, , , drop = FALSE] else x$sampler
    arr <- c(sarr, arr)
    dim(arr) <- c(dim(sarr)[1L], dim(sarr)[2L],
                  dim(sarr)[3L] + dim(x$draws)[3L])
    dimnames(arr) <- list(NULL, NULL,
                          c(dimnames(x$sampler)[[3L]], x$columns))
  }
  # Naming the dim attribute DROPS dimnames, so the variable names have
  # to be put back afterwards -- otherwise every consumer sees an
  # unlabelled array and the columns become positional.
  vars <- dimnames(arr)[[3]]
  names(dim(arr)) <- c("iteration", "chain", "variable")
  dimnames(arr) <- list(iteration = NULL, chain = NULL, variable = vars)
  arr
}

fit_chain_ids <- function(x, chains = x$chains) {
  first <- if (is.null(x$chain_id)) 1L else x$chain_id
  first + (seq_len(chains) - 1L)
}

fit_permutations <- function(seed, chains, n) {
  seed <- suppressWarnings(as.integer(seed))
  if (length(seed) != 1L || is.na(seed)) seed <- 0L
  preserve_random_seed({
    set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion",
             sample.kind = "Rejection")
    replicate(chains, sample.int(n), simplify = FALSE)
  })
}
