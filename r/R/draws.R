# The draws interface brms and the rest of the Stan R stack consume.

#' Convert a fit to a draws array
#'
#' Returns an object the posterior package understands: a
#' `draws_array` with dimensions (iteration, chain, variable). Without
#' posterior installed this is still a plain array with the same
#' dimensions and dimnames, which is what most consumers actually read.
#'
#' @param x A `stanli_fit`.
#' @param include_sampler Append the seven sampler columns (`lp__`,
#'   `accept_stat__`, ...), which is what a CSV reader would see.
#' @param inc_warmup Include saved warmup draws. Defaults to `FALSE`.
#' @return A `draws_array`, or a plain array when posterior is absent.
#' @examples
#' if (stanli_available()) {
#'   m <- stanli_model(code = "parameters { real mu; } model { mu ~ normal(0, 1); }")
#'   fit <- sample_model(m, chains = 1, warmup = 150, samples = 200,
#'                       refresh = 0)
#'   draws <- as_draws_array(fit)
#'   dim(draws)
#' }
#' @export
as_draws_array <- function(x, include_sampler = FALSE, inc_warmup = FALSE) {
  arr <- x$draws
  if (include_sampler) {
    arr <- array(c(x$sampler, x$draws),
                 dim = c(dim(x$draws)[1], dim(x$draws)[2],
                         dim(x$sampler)[3] + dim(x$draws)[3]))
    dimnames(arr) <- list(NULL, NULL,
                          c(dimnames(x$sampler)[[3]], x$columns))
  }
  rows <- post_warmup_rows(x, inc_warmup)
  if (length(rows) != dim(arr)[1L])
    arr <- arr[rows, , , drop = FALSE]
  # Naming the dim attribute DROPS dimnames, so the variable names have
  # to be put back afterwards -- otherwise every consumer sees an
  # unlabelled array and the columns become positional.
  vars <- dimnames(arr)[[3]]
  names(dim(arr)) <- c("iteration", "chain", "variable")
  dimnames(arr) <- list(iteration = NULL, chain = NULL, variable = vars)
  if (requireNamespace("posterior", quietly = TRUE)) {
    return(posterior::as_draws_array(arr))
  }
  arr
}

fit_chain_ids <- function(x, chains = x$chains) {
  first <- if (is.null(x$chain_id)) 1L else x$chain_id
  first + seq_len(chains) - 1L
}

fit_permutations <- function(seed, chains, n) {
  seed <- suppressWarnings(as.integer(seed))
  if (length(seed) != 1L || is.na(seed)) seed <- 0L
  had <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = globalenv())
  on.exit(if (had) assign(".Random.seed", old, envir = globalenv()) else
    if (exists(".Random.seed", envir = globalenv(), inherits = FALSE))
      rm(".Random.seed", envir = globalenv()), add = TRUE)
  set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion",
           sample.kind = "Rejection")
  replicate(chains, sample.int(n), simplify = FALSE)
}
