test_that("optional generics dispatch with either namespace load order", {
  skip_if_not_installed("callr")
  skip_if_no_subprocess()
  for (package in c("bayesplot", "loo", "tidybayes", "bridgesampling",
                     "shinystan")) {
    skip_if_not_installed(package)
    for (first in c(TRUE, FALSE)) {
      result <- callr::r(function(package, first) {
        if (first) loadNamespace(package)
        loadNamespace("stanli")
        deferred <- first || !package %in% loadedNamespaces()
        loadNamespace(package)
        generics <- switch(package,
          bayesplot = c("nuts_params", "log_posterior", "rhat", "neff_ratio"),
          loo = c("loo", "loo_compare"), tidybayes = "tidy_draws",
          bridgesampling = "bridge_sampler", shinystan = "launch_shinystan")
        c(deferred, vapply(generics, function(generic) {
          identical(getS3method(generic, "stanli_fit", envir = asNamespace(package)),
                    get(paste0(generic, ".stanli_fit"), asNamespace("stanli")))
        }, logical(1)))
      }, list(package, first), libpath = .libPaths())
      expect_true(all(result))
    }
  }
})

test_that("posterior S3 generics dispatch with either namespace load order", {
  skip_if_not_installed("callr")
  skip_if_not_installed("posterior")
  skip_if_no_subprocess()
  generics <- c("as_draws", "as_draws_array", "as_draws_df",
                "as_draws_matrix", "as_draws_list", "as_draws_rvars")
  for (first in c(TRUE, FALSE)) {
    result <- callr::r(function(first, generics) {
      if (first) loadNamespace("posterior")
      loadNamespace("stanli")
      deferred <- first || !"posterior" %in% loadedNamespaces()
      loadNamespace("posterior")
      c(deferred, vapply(generics, function(generic) {
        identical(getS3method(generic, "stanli_fit",
                              envir = asNamespace("posterior")),
                  get(paste0(generic, ".stanli_fit"), asNamespace("stanli")))
      }, logical(1)))
    }, list(first, generics), libpath = .libPaths())
    expect_true(all(result))
  }
})

test_that("rstantools::log_lik dispatches with either namespace load order", {
  skip_if_not_installed("callr")
  skip_if_not_installed("rstantools")
  skip_if_no_subprocess()
  for (first in c(TRUE, FALSE)) {
    result <- callr::r(function(first) {
      if (first) loadNamespace("rstantools")
      loadNamespace("stanli")
      deferred <- first || !"rstantools" %in% loadedNamespaces()
      loadNamespace("rstantools")
      c(deferred, identical(getS3method("log_lik", "stanli_fit",
                                        envir = asNamespace("rstantools")),
                            get("log_lik.stanli_fit", asNamespace("stanli"))))
    }, list(first), libpath = .libPaths())
    expect_true(all(result))
  }
})
