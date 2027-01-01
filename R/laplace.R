# EXPERIMENTAL. Laplace whitening: a model over coordinates z with
# q = q_hat + P' L^-T z, where q is the original unconstrained vector. The
# runtime adds the constant log|det dq/dz| to the log density.
# whiten() applies a given factor; laplace_whiten() finds q_hat and the factor
# for a model with random effects, with the runtime's builder
# (stanli_laplace_whiten). Neither needs the Matrix package: laplace_whiten()
# hands the builder's CSC arrays straight to the runtime and uses Matrix only
# to return report$L as a sparse matrix when it is installed.

has_matrix <- function() requireNamespace("Matrix", quietly = TRUE)

require_matrix <- function() {
  if (!has_matrix())
    stop("this needs the Matrix package: install.packages(\"Matrix\")",
         call. = FALSE)
}

apply_whitening <- function(ptr, w) {
  low <- w$lowrank
  .Call("stanli_r_model_whiten", ptr, w$q_hat, w$perm, w$col_ptr, w$row_idx,
        w$values, low$c, low$b, low$w)
}

# Whiten model by w, the 0-based arrays that apply_whitening() takes, and keep
# w so that a rebuild with a new seed applies it again.
attach_whitening <- function(model, w) {
  model$ptr <- apply_whitening(model$ptr, w)
  model$whitening <- w
  model
}

# A lower triangular L as 0-based CSC arrays: a Matrix, or list(p, i, x).
csc_arrays <- function(L, n) {
  if (inherits(L, "Matrix")) {
    require_matrix()
    if (!identical(dim(L), c(n, n)))
      stop("L is ", nrow(L), " by ", ncol(L), ", expected ", n, " by ", n,
           call. = FALSE)
    L <- methods::as(methods::as(methods::as(L, "CsparseMatrix"),
                                 "generalMatrix"), "dMatrix")
    L <- Matrix::drop0(L)
    return(list(p = L@p, i = L@i, x = L@x))
  }
  if (!is.list(L) || !all(c("p", "i", "x") %in% names(L)))
    stop("L must be a Matrix or a list with CSC arrays p, i and x (0-based)",
         call. = FALSE)
  list(p = L$p, i = L$i, x = as.double(L$x))
}

lowrank_arrays <- function(lowrank, n) {
  if (is.null(lowrank)) return(NULL)
  ok <- is.list(lowrank) && all(c("c", "b", "w") %in% names(lowrank))
  if (ok) {
    b <- as.matrix(lowrank$b)
    w <- as.matrix(lowrank$w)
    ok <- length(lowrank$c) == n && nrow(b) == n && identical(dim(b), dim(w)) &&
      ncol(b) >= 1L
  }
  if (!ok)
    stop("lowrank must be list(c, b, w) with c of length ", n,
         " and b and w n by k matrices", call. = FALSE)
  list(c = as.double(lowrank$c), b = as.double(t(b)), w = as.double(t(w)))
}

# Each experimental feature says so once per session, through message() so
# suppressMessages() silences it.
experimental_state <- new.env(parent = emptyenv())

experimental_notice <- function(feature, advice) {
  if (isTRUE(experimental_state[[feature]])) return(invisible())
  assign(feature, TRUE, envir = experimental_state)
  message(feature, " is experimental. ", advice)
}

laplace_whitening_notice <- function() {
  experimental_notice("Laplace whitening", paste(
    "A whitened fit can be wrong without any sampler warning, so compare it",
    "against one fit with the default sampler. See docs/laplace-whitening.md."))
}

#' @keywords internal
#' @noRd
whiten <- function(model, q_hat, perm, L, lowrank = NULL) {
  laplace_whitening_notice()
  if (!inherits(model, "stanli_model"))
    stop("model must be a stanli_model", call. = FALSE)
  if (!is.null(model$whitening))
    stop("this model is already whitened; whiten the original model",
         call. = FALSE)
  n <- model$n_unconstrained
  if (!is.numeric(q_hat) || length(q_hat) != n)
    stop("q_hat must be a numeric vector of length ", n, call. = FALSE)
  if (!is.numeric(perm) || length(perm) != n || !setequal(perm, seq_len(n)))
    stop("perm must be a permutation of 1:", n, call. = FALSE)
  arrays <- csc_arrays(L, n)
  attach_whitening(model, list(
    q_hat = as.double(q_hat), perm = as.double(perm) - 1,
    col_ptr = as.double(arrays$p), row_idx = as.double(arrays$i),
    values = as.double(arrays$x), lowrank = lowrank_arrays(lowrank, n)))
}

#' @keywords internal
#' @noRd
parameter_annotations <- function(model) {
  if (!inherits(model, "stanli_model"))
    stop("model must be a stanli_model", call. = FALSE)
  a <- .Call("stanli_r_parameter_annotations", model$ptr)
  keep <- lengths(a$annotations) > 0L
  stats::setNames(a$annotations[keep], a$name[keep])
}

# ---- builder ----------------------------------------------------------------

lw_latent_index <- function(model, latent) {
  .Call("stanli_r_resolve_latent_indices", model$ptr, latent)
}

lw_check_seed <- function(seed) {
  if (is.null(seed)) return(as.double(resolve_run_seed(NULL)))
  check_integer(seed, "seed", min = 0, max = 4294967295,
                msg = "seed must be a single finite integer in [0, 4294967295]")
}

# num_draws 0 lets the runtime choose the count, so that R and Python share
# one policy.
lw_pathfinder_mean <- function(model, seed) {
  q_start <- .Call("stanli_r_pathfinder_mean", model$ptr, seed, 0L, 1L)
  algorithm_interrupt(q_start, "Pathfinder")
  q_start
}

# The factor for report$L: a Matrix when the package is installed, otherwise
# the 0-based CSC arrays, which whiten() also takes.
lw_report_factor <- function(r, n, matrix = has_matrix()) {
  if (matrix)
    return(Matrix::sparseMatrix(i = r$row_idx + 1, p = r$col_ptr, x = r$values,
                                dims = c(n, n)))
  list(p = as.integer(r$col_ptr), i = as.integer(r$row_idx), x = r$values,
       dims = c(n, n))
}

#' @keywords internal
#' @noRd
laplace_whiten <- function(model, latent = NULL, init = NULL, seed = NULL,
                           max_outer = 60L, inner_iter = 2000L,
                           pattern_tolerance = 1e-6, threshold = 1e-6,
                           repair = c("abs", "abs_dense", "clip"), clip = NULL,
                           hessian = c("coloured", "dense"),
                           pattern = c("probe", "dense")) {
  laplace_whitening_notice()
  if (!inherits(model, "stanli_model"))
    stop("model must be a stanli_model", call. = FALSE)
  repair <- match.arg(repair)
  hessian <- match.arg(hessian)
  pattern <- match.arg(pattern)
  if (is.null(clip)) clip <- -1
  t0 <- proc.time()[["elapsed"]]
  seed <- lw_check_seed(seed)
  # The run seed can change the parameter sizes (transformed data RNG), so
  # find the latent block in the rebuilt model.
  model <- with_run_seed(model, seed)
  iu <- lw_latent_index(model, latent)
  n <- model$n_unconstrained
  pathfinder_seconds <- 0
  if (is.null(init)) {
    t <- proc.time()[["elapsed"]]
    q_start <- lw_pathfinder_mean(model, seed)
    pathfinder_seconds <- proc.time()[["elapsed"]] - t
  } else {
    if (!is.numeric(init) || length(init) != n)
      stop("init must be a numeric vector of length ", n, call. = FALSE)
    q_start <- as.double(init)
  }
  options <- list(
    seed = seed,
    max_outer = as.integer(max_outer),
    inner_iter = as.integer(inner_iter),
    pattern_tolerance = as.double(pattern_tolerance),
    threshold = as.double(threshold),
    repair = match(repair, c("abs", "abs_dense", "clip")) - 1L,
    clip = as.double(clip),
    dense_pattern = pattern == "dense",
    dense_hessian = hessian == "dense")
  r <- .Call("stanli_r_laplace_whiten", model$ptr, q_start, iu - 1, options)
  algorithm_interrupt(r, "laplace_whiten")
  for (w in r$warnings) warning(w, call. = FALSE)
  # The builder's arrays are already in the form the runtime takes: 0-based
  # CSC with each column's diagonal first, and row-major low-rank factors.
  whitened <- attach_whitening(model, list(
    q_hat = r$q_hat, perm = r$perm, col_ptr = r$col_ptr, row_idx = r$row_idx,
    values = r$values,
    lowrank = if (r$rank > 0L) list(c = r$c, b = r$b, w = r$w)))
  gradients <- list(pattern_hessian = r$pattern_gradients,
                    marginal_mode = r$marginal_gradients,
                    final_hessian = r$final_gradients)
  gradients$total <- sum(unlist(gradients))
  outer <- if (length(r$theta_hat))
    list(iterations = r$outer_iterations, evaluations = r$outer_evaluations,
         message = r$outer_message) else list()
  spectrum <- r$has_spectrum
  list(model = whitened,
       report = list(n = n, n_latent = length(iu), n_theta = n - length(iu),
                     latent_index = iu, q_hat = r$q_hat,
                     theta_hat = r$theta_hat, theta_start = r$theta_start,
                     n_clipped = r$n_clipped,
                     min_eigenvalue = if (spectrum) r$min_eigenvalue,
                     max_eigenvalue = if (spectrum) r$max_eigenvalue,
                     nnz_L = length(r$values), ordering = "amd",
                     perm = r$perm + 1, L = lw_report_factor(r, n),
                     gradients = gradients,
                     pathfinder_seconds = pathfinder_seconds,
                     wall_seconds = proc.time()[["elapsed"]] - t0,
                     outer = outer, rank = r$rank, n_colours = r$n_colours,
                     hessian = hessian, repair = repair, seed = seed))
}
