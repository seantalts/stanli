test_that("STANLI_REQUIRE_RUNTIME=1 turns a missing runtime into a failure", {
  old <- Sys.getenv("STANLI_REQUIRE_RUNTIME", unset = NA)
  on.exit(if (is.na(old)) Sys.unsetenv("STANLI_REQUIRE_RUNTIME")
          else Sys.setenv(STANLI_REQUIRE_RUNTIME = old))
  Sys.unsetenv("STANLI_REQUIRE_RUNTIME")
  expect_condition(skip_without_runtime(available = FALSE), class = "skip")
  Sys.setenv(STANLI_REQUIRE_RUNTIME = "1")
  expect_error(skip_without_runtime(available = FALSE),
               "STANLI_REQUIRE_RUNTIME")
  expect_no_condition(skip_without_runtime(available = TRUE))
})

test_that("a runtime bundled into the package skips the user-cache tests", {
  expect_condition(skip_if_runtime_bundled(bundled = TRUE), class = "skip")
  expect_no_condition(skip_if_runtime_bundled(bundled = FALSE))
  local_mocked_bindings(runtime_filename = function() "no-such-runtime",
                        .package = "stanli")
  expect_no_condition(skip_if_runtime_bundled())
})

test_that("STANLI_REQUIRE_JS=1 turns a missing JS compiler into a failure", {
  old <- Sys.getenv("STANLI_REQUIRE_JS", unset = NA)
  on.exit(if (is.na(old)) Sys.unsetenv("STANLI_REQUIRE_JS")
          else Sys.setenv(STANLI_REQUIRE_JS = old))
  Sys.unsetenv("STANLI_REQUIRE_JS")
  expect_condition(skip_without_js_compiler(engines = character(), js_path = ""),
                   class = "skip")
  expect_condition(skip_without_js_compiler(engines = "V8", js_path = ""),
                   class = "skip")
  Sys.setenv(STANLI_REQUIRE_JS = "1")
  expect_error(skip_without_js_compiler(engines = character(), js_path = ""),
               "STANLI_REQUIRE_JS")
  expect_error(skip_without_js_compiler(engines = "V8", js_path = ""),
               "STANLI_REQUIRE_JS")
})
