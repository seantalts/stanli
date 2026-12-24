test_that("stanli_install refuses 'latest' and retired 'dev'", {
  skip_if_runtime_bundled()
  expect_error(stanli_install("latest"), "pairs with")
  expect_error(stanli_install("dev"), "r-universe\\.dev")
})

test_that("stanli_runtime_path points at the pinned release directory", {
  skip_if_runtime_bundled()
  root <- tempfile("stanli-cache-")
  dir.create(root)
  old <- Sys.getenv(c("R_USER_CACHE_DIR", "STANLI_RUNTIME"), unset = NA)
  on.exit({
    for (name in names(old)) {
      if (is.na(old[[name]])) Sys.unsetenv(name)
      else do.call(Sys.setenv, as.list(old[name]))
    }
    unlink(root, recursive = TRUE)
  }, add = TRUE)
  Sys.setenv(R_USER_CACHE_DIR = root)
  Sys.unsetenv("STANLI_RUNTIME")
  pinned <- file.path(stanli:::runtime_cache_dir(), stanli:::runtime_filename())
  expect_identical(stanli:::stanli_runtime_path(), pinned)
})

test_that("stanli_install download failures report URL and STANLI_RUNTIME hint", {
  skip_if_runtime_bundled()
  root <- tempfile("stanli-cache-")
  dir.create(root)
  old <- Sys.getenv(c("R_USER_CACHE_DIR", "STANLI_RUNTIME"), unset = NA)
  on.exit({
    for (name in names(old)) {
      if (is.na(old[[name]])) Sys.unsetenv(name)
      else do.call(Sys.setenv, as.list(old[name]))
    }
    unlink(root, recursive = TRUE)
  }, add = TRUE)
  Sys.setenv(R_USER_CACHE_DIR = root)
  Sys.unsetenv("STANLI_RUNTIME")
  local_mocked_bindings(
    download_runtime = function(...) stop("Could not resolve host"),
    .package = "stanli")
  expect_error(
    stanli_install("v9.9.9", quiet = TRUE),
    "releases/download/v9\\.9\\.9/.*Could not resolve host.*STANLI_RUNTIME")
})
