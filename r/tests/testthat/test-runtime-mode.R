test_that("stanli_runtime_info names the runtime in use", {
  info <- stanli_runtime_info()
  expect_named(info, c("available", "mode", "path", "build_id", "thread_safe",
                       "builtin_available", "note"))
  expect_type(info$available, "logical")
  expect_true(info$mode %in% c("builtin", "external", "none"))
  expect_type(info$builtin_available, "logical")
  if (identical(info$mode, "none")) {
    expect_false(info$available)
    expect_false(info$builtin_available)
    expect_false(stanli_available())
    expect_identical(info$thread_safe, NA)
    return()
  }
  expect_true(info$available)
  expect_true(stanli_available())
  expect_type(info$thread_safe, "logical")
  expect_match(info$build_id, "^abi[0-9]+-")
  expect_identical(info$build_id, stanli:::stanli_build_id())
  expect_identical(info$thread_safe, stanli:::stanli_thread_safe())
  if (identical(info$mode, "external")) {
    expect_true(file.exists(info$path))
  } else {
    expect_true(info$builtin_available)
    expect_identical(info$path, NA_character_)
  }
})

# The CRAN package's own check runs with no runtime file anywhere, and every
# test that needs a runtime then runs on the built-in one.
test_that("a build with a built-in runtime uses it when no file is found", {
  skip_if_not(isTRUE(stanli:::builtin_runtime()), "no built-in runtime")
  skip_if(file.exists(stanli:::stanli_runtime_path()), "a runtime file is installed")
  expect_identical(stanli_runtime_info()$mode, "builtin")
})

test_that("the runtime hint shows once, only at an interactive prompt", {
  state <- stanli:::native_state
  old <- state$hinted
  on.exit(state$hinted <- old, add = TRUE)
  state$hinted <- NULL
  hint <- function(interactive = TRUE, mode = "builtin")
    stanli:::runtime_hint(interactive = interactive, mode = mode)
  expect_false(hint(interactive = FALSE))
  expect_false(hint(mode = "external"))
  old_options <- options(stanli.quiet_runtime_hint = TRUE)
  expect_false(hint())
  options(old_options)
  expect_message(expect_true(hint()), "stanli_install\\(\\)",
                 class = "packageStartupMessage")
  expect_false(hint())
})

# A runtime file that does not load falls back to the built-in runtime with a
# warning, and is an error when there is no built-in runtime.
test_that("a runtime file that does not load is reported", {
  skip_if_not_installed("callr")
  skip_if_no_subprocess()
  bad <- tempfile(fileext = ".so")
  writeLines("not a library", bad)
  on.exit(unlink(bad), add = TRUE)
  result <- callr::r(function() {
    out <- list(warning = NA_character_, error = NA_character_)
    withCallingHandlers(
      tryCatch(stanli:::stanli_build_id(),
               error = function(e) out$error <<- conditionMessage(e)),
      warning = function(w) {
        out$warning <<- conditionMessage(w)
        invokeRestart("muffleWarning")
      })
    c(out, stanli::stanli_runtime_info()[c("mode", "note")])
  }, libpath = .libPaths(), env = c(STANLI_RUNTIME = bad))
  if (isTRUE(stanli:::builtin_runtime())) {
    expect_identical(result$mode, "builtin")
    expect_match(result$warning, "built-in runtime instead", fixed = TRUE)
    expect_match(result$note, bad, fixed = TRUE)
    expect_identical(result$error, NA_character_)
  } else {
    expect_identical(result$mode, "none")
    expect_match(result$error, "could not load the stanli runtime", fixed = TRUE)
  }
})

test_that("a missing STANLI_RUNTIME file is noted, not fatal, with a built-in runtime", {
  skip_if_not(isTRUE(stanli:::builtin_runtime()), "no built-in runtime")
  skip_if_not_installed("callr")
  skip_if_no_subprocess()
  result <- callr::r(function() stanli::stanli_runtime_info()[c("mode", "note")],
                     libpath = .libPaths(),
                     env = c(STANLI_RUNTIME = tempfile("missing-runtime")))
  expect_identical(result$mode, "builtin")
  expect_match(result$note, "does not exist", fixed = TRUE)
})

test_that("runtime_file_in_use() reflects the active runtime mode", {
  info <- stanli_runtime_info()
  if (identical(info$mode, "builtin")) {
    expect_identical(stanli:::runtime_file_in_use(), NA_character_)
    expect_false(stanli:::external_runtime_loaded())
  } else if (identical(info$mode, "external")) {
    expect_identical(stanli:::runtime_file_in_use(), info$path)
    expect_identical(info$path, normalizePath(info$path))
    expect_true(stanli:::external_runtime_loaded())
  } else {
    expect_identical(info$mode, "none")
    expect_identical(stanli:::runtime_file_in_use(), stanli:::stanli_runtime_path())
    expect_false(stanli:::external_runtime_loaded())
  }
})

# The bridge, not the R namespace, remembers which file it loaded, so loading
# the namespace again keeps the path.
test_that("the runtime path survives loading the namespace again", {
  skip_if_not_installed("callr")
  skip_if_no_subprocess()
  result <- callr::r(function() {
    before <- stanli::stanli_runtime_info()[c("mode", "path")]
    unloadNamespace("stanli")
    after <- stanli::stanli_runtime_info()[c("mode", "path")]
    list(before = before, after = after)
  }, libpath = .libPaths())
  expect_identical(result$after, result$before)
})
