test_that("stanli_runtime_path honors STANLI_RUNTIME and returns empty when unset", {
  skip_if_runtime_bundled()
  old <- Sys.getenv("STANLI_RUNTIME", unset = NA)
  on.exit({
    if (is.na(old)) Sys.unsetenv("STANLI_RUNTIME")
    else Sys.setenv(STANLI_RUNTIME = old)
  }, add = TRUE)
  Sys.unsetenv("STANLI_RUNTIME")
  expect_identical(stanli:::stanli_runtime_path(), "")
  Sys.setenv(STANLI_RUNTIME = "/tmp/custom-libstanli.so")
  expect_identical(stanli:::stanli_runtime_path(), "/tmp/custom-libstanli.so")
})

test_that("stanli_available is FALSE when no runtime is configured", {
  skip_if_runtime_bundled()
  skip_if(stanli:::builtin_runtime(), "this build has a built-in runtime")
  old <- Sys.getenv("STANLI_RUNTIME", unset = NA)
  on.exit({
    if (is.na(old)) Sys.unsetenv("STANLI_RUNTIME")
    else Sys.setenv(STANLI_RUNTIME = old)
  }, add = TRUE)
  Sys.unsetenv("STANLI_RUNTIME")
  expect_false(stanli_available())
})
