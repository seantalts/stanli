rfit_fixture <- function() {
  set.seed(2026)
  columns <- c("mu", "theta[1]", "theta[2]", "A[1,1]", "A[2,1]", "A[1,2]", "A[2,2]")
  draws <- array(rnorm(100*4*7),c(100,4,7),dimnames=list(NULL,NULL,columns))
  sampler <- array(rnorm(100*4*7),c(100,4,7),dimnames=list(NULL,NULL,
    c("lp__","accept_stat__","stepsize__","treedepth__","n_leapfrog__","divergent__","energy__")))
  structure(list(draws=draws,sampler=sampler,columns=columns,model=NULL,
    unconstrained=array(0,c(100,4,7)),warmup=20L,samples=80L,thin=1L,chains=4L,
    save_warmup=TRUE,warmup_draws=20L,seed=1L,delta=0.8,max_depth=10L,
    report=list(warmup_seconds=1:4,sampling_seconds=5:8)),class="stanli_fit")
}

test_that("native extraction preserves shapes, warmup and joint draws", {
  raw <- rfit_fixture()
  fit <- stanli:::as_rfit(raw)
  expect_false(inherits(fit,"stanfit"))
  expect_identical(stanli:::as_rfit(fit),fit)
  expect_identical(unname(stanli:::extract(fit,permuted=FALSE)[,,"mu"]),unname(raw$draws[21:100,,"mu"]))
  expect_equal(dim(stanli:::extract(fit,permuted=FALSE,inc_warmup=TRUE)),c(100,4,8))
  p <- stanli:::extract(fit)
  expect_equal(dim(p$mu),320)
  expect_equal(dim(p$theta),c(320,2))
  expect_equal(dim(p$A),c(320,2,2))
  expect_identical(stanli:::extract(fit,inc_warmup=TRUE),p)
  expect_identical(stanli:::extract(fit),p)
  expect_identical(as.numeric(stanli:::extract(fit,pars="theta[2]")[[1]]),as.numeric(p$theta[,2]))
  expect_false("theta" %in% names(stanli:::extract(fit,pars="theta",include=FALSE)))
  # A common permutation must select the same complete rows across variables.
  original <- cbind(as.numeric(raw$draws[21:100,,"mu"]),as.numeric(raw$draws[21:100,,"theta[1]"]))
  expect_identical(p$theta[,1],original[match(as.numeric(p$mu),original[,1]),2])
  expect_error(stanli:::extract(fit,pars="missing"),"unknown variable")
  expect_error(stanli:::extract(fit,permuted=NA),"permuted")
})

test_that("native metadata, summaries and serialization need no live model", {
  fit <- stanli:::as_rfit(rfit_fixture())
  expect_equal(stanli:::get_elapsed_time(fit),matrix(1:8,4,dimnames=list(paste0("chain:",1:4),c("warmup","sample"))))
  sp <- stanli:::get_sampler_params(fit,inc_warmup=FALSE)
  expect_equal(length(sp),4)
  expect_equal(dim(sp[[1]]),c(80,6))
  expect_identical(sp[[2]][,"energy__"],fit$sampler[21:100,2,"energy__"])
  skip_if_not_installed("posterior")
  s <- summary(fit,pars="mu",probs=c(.1,.9))
  expect_equal(dim(s$summary),c(1,7))
  expect_equal(dim(s$c_summary),c(1,4,4))
  expect_equal(s$summary[1,"mean"],mean(fit$draws[21:100,,"mu"]))
  restored <- unserialize(serialize(fit,NULL))
  expect_identical(stanli:::extract(restored),stanli:::extract(fit))
  expect_identical(summary(restored),summary(fit))
  expect_identical(stanli:::get_sampler_params(restored),stanli:::get_sampler_params(fit))
})

test_that("native extraction and moment summaries agree with RStan", {
  skip_if_not_installed("rstan")
  skip_if_not_installed("posterior")
  raw <- rfit_fixture()
  set.seed(31)
  native <- stanli:::as_rfit(raw)
  set.seed(31)
  oracle <- as_stanfit(raw,model=NULL)
  expect_equal(stanli:::extract(native),rstan::extract(oracle),tolerance=0)
  expect_equal(stanli:::extract(native,pars=c("A","mu"),permuted=FALSE,inc_warmup=TRUE),
               rstan::extract(oracle,pars=c("A","mu"),permuted=FALSE,inc_warmup=TRUE),tolerance=0)
  expect_equal(stanli:::get_sampler_params(native),rstan::get_sampler_params(oracle),tolerance=0)
  expect_equal(stanli:::get_elapsed_time(native),rstan::get_elapsed_time(oracle),tolerance=0)
  a <- summary(native,probs=c(.1,.9))
  b <- rstan::summary(oracle,probs=c(.1,.9))
  # ESS/MCSE deliberately use posterior's current algorithm, not RStan's
  # legacy estimator. Compare the moments, quantiles, ordering, and R-hat.
  shared <- setdiff(colnames(a$summary),c("n_eff","se_mean"))
  expect_equal(a$summary[,shared],b$summary[,shared],tolerance=1e-10)
  expect_true(all(is.finite(a$summary[,"n_eff"]) & a$summary[,"n_eff"] > 0))
  expect_equal(unname(a$c_summary),unname(b$c_summary),tolerance=1e-10)
})

test_that("native fit methods never load RStan or require a model runtime", {
  skip_if_not_installed("callr")
  skip_if_no_subprocess()
  skip_if_not_installed("posterior")
  result <- callr::r(function(raw) {
    stopifnot(!"rstan" %in% loadedNamespaces())
    Sys.setenv(STANLI_RUNTIME = tempfile("missing-runtime"))
    fit <- stanli:::as_rfit(raw)
    before <- summary(fit)
    fit <- unserialize(serialize(fit,NULL))
    stopifnot(identical(summary(fit),before))
    stopifnot(!"rstan" %in% loadedNamespaces())
    c(length(stanli:::extract(fit)), length(stanli:::get_sampler_params(fit)))
  }, args=list(raw=rfit_fixture()), libpath=.libPaths())
  expect_identical(result,c(4L,4L))
})

test_that("native views retain the existing Stanli ecosystem methods", {
  skip_without_runtime()
  skip_if_not_installed("posterior")
  raw <- sample_model(log_lik_model(), chains=2, samples=40, warmup=40,
                      save_warmup=TRUE, refresh=0)
  native <- stanli:::as_rfit(raw)
  expect_identical(posterior::as_draws_array(native),posterior::as_draws_array(raw))
  expect_identical(stanli:::log_lik.stanli_fit(native),stanli:::log_lik.stanli_fit(raw))
  if (requireNamespace("bayesplot",quietly=TRUE)) {
    expect_equal(bayesplot::rhat(native),bayesplot::rhat(raw))
    expect_equal(bayesplot::neff_ratio(native),bayesplot::neff_ratio(raw))
  }
})

test_that("native conversion refuses inconsistent saved-fit metadata", {
  raw <- rfit_fixture()
  raw$warmup_draws <- NULL
  expect_error(stanli:::as_rfit(raw),"lacks warmup metadata")
  raw$warmup_draws <- 101
  expect_error(stanli:::as_rfit(raw),"do not agree")
  raw$warmup_draws <- 20
  raw$columns <- rev(raw$columns)
  expect_error(stanli:::as_rfit(raw),"do not agree")
})

test_that("chains are labelled with the fit's chain ids", {
  raw <- rfit_fixture()
  raw$chain_id <- 5L
  fit <- stanli:::as_rfit(raw)
  expect_identical(dimnames(stanli:::extract(fit, permuted = FALSE))$chains,
                   paste0("chain:", 5:8))
  expect_identical(rownames(stanli:::get_elapsed_time(fit)), paste0("chain:", 5:8))
  expect_identical(rownames(stanli:::get_elapsed_time(stanli:::as_rfit(rfit_fixture()))),
                   paste0("chain:", 1:4))
})

test_that("conversion and extraction leave the caller's random stream alone", {
  raw <- rfit_fixture()
  set.seed(314)
  before <- random_state()
  fit <- stanli:::as_rfit(raw)
  stanli:::extract(fit)
  summary(fit)
  expect_identical(random_state(), before)
  without_random_state({
    fit <- stanli:::as_rfit(raw)
    stanli:::extract(fit)
    expect_null(random_state())
  })
})

test_that("permuted extraction does not depend on the session's random state", {
  raw <- rfit_fixture()
  set.seed(1)
  first <- stanli:::extract(stanli:::as_rfit(raw))
  set.seed(2)
  runif(5)
  kinds <- RNGkind()
  on.exit(suppressWarnings(RNGkind(kinds[1], kinds[2], kinds[3])), add = TRUE)
  suppressWarnings(RNGkind(sample.kind = "Rounding"))
  second <- stanli:::extract(stanli:::as_rfit(raw))
  expect_identical(first, second)
  other <- raw
  other$seed <- 2L
  expect_false(identical(stanli:::extract(stanli:::as_rfit(other))$mu, first$mu))
})

test_that("permutations are fixed by the fit's seed", {
  raw <- rfit_fixture()
  permutation <- stanli:::as_rfit(raw)$rfit_permutation
  expect_length(permutation, 4L)
  expect_true(all(vapply(permutation, function(p) identical(sort(p), 1:80),
                         logical(1))))
  expect_length(unique(permutation), 4L)
  expect_identical(stanli:::as_rfit(raw)$rfit_permutation, permutation)
})

test_that("summary handles arrays of tuples and prints them row-major", {
  skip_without_runtime()
  skip_if_not_installed("posterior")
  model <- stanli_model(code = "
    parameters { real mu; }
    model { mu ~ normal(0, 1); }
    generated quantities {
      array[2] tuple(real, real) g;
      for (i in 1:2) g[i] = (10 * i + 0.5, 10 * i + 0.25);
      array[2, 2] tuple(real, matrix[2, 2]) h;
      for (i in 1:2) for (j in 1:2)
        h[i, j] = (10 * i + j, [[1, 2], [3, 4]] * (10 * i + j));
      tuple(real, array[2] tuple(int, vector[2])) w =
        (1, {(2, [3, 4]'), (5, [6, 7]')});
    }")
  fit <- sample_model(model, chains = 2, warmup = 20, samples = 3, seed = 1,
                      refresh = 0)
  native <- stanli:::as_rfit(fit)
  # Each tuple element in array order; the matrix inside each h element is
  # printed row-major, as RStan prints a matrix.
  h_names <- unlist(lapply(list(c(1, 1), c(2, 1), c(1, 2), c(2, 2)), function(ij) {
    at <- paste(ij, collapse = ",")
    c(sprintf("h[%s:1]", at),
      sprintf("h[%s:2,%s]", at, c("1,1", "1,2", "2,1", "2,2")))
  }))
  h_means <- unlist(lapply(list(c(1, 1), c(2, 1), c(1, 2), c(2, 2)), function(ij) {
    k <- 10 * ij[1] + ij[2]
    c(k, k * c(1, 2, 3, 4))
  }))
  g_names <- c("g[1:1]", "g[1:2]", "g[2:1]", "g[2:2]")
  w_names <- c("w:1", "w:2[1:1]", "w:2[1:2,1]", "w:2[1:2,2]", "w:2[2:1]",
               "w:2[2:2,1]", "w:2[2:2,2]")
  s <- summary(native)$summary
  expect_identical(rownames(s), c("mu", g_names, h_names, w_names, "lp__"))
  expect_equal(unname(s[g_names, "mean"]), c(10.5, 10.25, 20.5, 20.25))
  expect_equal(unname(s[h_names, "mean"]), h_means)
  expect_equal(unname(s[w_names, "mean"]), c(1, 2, 3, 4, 5, 6, 7))
  g <- summary(native, pars = "g")
  expect_identical(rownames(g$summary), g_names)
  expect_identical(dimnames(g$c_summary)[[1L]], g_names)
  expect_identical(rownames(summary(native, pars = "h")$summary), h_names)
  expect_identical(rownames(summary(native, pars = "w")$summary), w_names)
  expect_identical(rownames(summary(native, pars = "h[1,1:2,1,1]")$summary),
                   "h[1,1:2,1,1]")
  skip_if_not_installed("rstan")
  oracle <- rstan::summary(as_stanfit(fit))$summary
  expect_identical(rownames(s), rownames(oracle))
  expect_equal(s[, c("mean", "sd")], oracle[, c("mean", "sd")])
})

test_that("stanli:::extract() maps missing tuple-slot coordinates to NA instead of recycling", {
  vars <- list("tp:1" = integer(0), "tp:2" = 2L)
  all_cols <- stanli:::variable_columns(vars)
  kept <- c("tp:1", "tp:2[1]")
  draws <- array(c(10, 11, 20, 21), dim = c(2L, 1L, 2L),
                 dimnames = list(NULL, NULL, kept))
  sampler <- array(c(0, 0), dim = c(2L, 1L, 1L),
                   dimnames = list(NULL, NULL, "lp__"))
  fit <- structure(list(
    draws = draws, sampler = sampler, columns = kept,
    model = list(variables = vars, columns = all_cols,
                 variable_schema = stanli:::build_variable_schema(vars)),
    chains = 1L, warmup = 0L, samples = 2L, thin = 1L, save_warmup = FALSE,
    warmup_draws = 0L, seed = 1L, delta = 0.8, max_depth = 10L),
    class = "stanli_fit")
  ext <- stanli:::extract(fit, pars = "tp")
  expect_identical(dim(ext$tp[["2"]]), c(2L, 2L))
  expect_equal(sort(unname(ext$tp[["2"]][, 1L])), c(20, 21))
  expect_true(all(is.na(ext$tp[["2"]][, 2L])))
})
