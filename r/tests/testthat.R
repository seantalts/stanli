library(testthat)
library(stanli)
if (!identical(Sys.getenv("NOT_CRAN"), "true") &&
    requireNamespace("RcppParallel", quietly = TRUE)) {
  RcppParallel::setThreadOptions(numThreads = 2L)
}
filter <- Sys.getenv("STANLI_TEST_INVERT_FILTER", "")
if (nzchar(filter)) {
  test_check("stanli", filter = filter, invert = TRUE)
} else {
  test_check("stanli")
}
