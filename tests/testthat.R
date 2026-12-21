library(testthat)
library(stanli)
if (!identical(Sys.getenv("NOT_CRAN"), "true") &&
    requireNamespace("RcppParallel", quietly = TRUE)) {
  RcppParallel::setThreadOptions(numThreads = 2L)
}
test_check("stanli")
