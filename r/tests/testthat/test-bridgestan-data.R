bridgestan_code <- "
  data { int<lower=0> N; vector[N] y; }
  parameters { real mu; }
  model { mu ~ normal(0, 5); y ~ normal(mu, 1); }"

parse_bridgestan_data <- function(text) {
  jsonlite::fromJSON(text, simplifyVector = FALSE)
}

test_that("stanli_build_id names the loaded runtime", {
  skip_without_runtime()
  id <- stanli:::stanli_build_id()
  expect_type(id, "character")
  expect_length(id, 1L)
  expect_true(nzchar(id))
})

test_that("bridgestan_data adds the model to the data object", {
  skip_without_runtime()
  data <- list(N = 3L, y = c(0.5, -1, 2))
  model <- stanli_model(code = bridgestan_code, data = data)
  # Non-TD-RNG in-memory models do not retain data_json.
  expect_null(model$source$data_json)
  expect_error(bridgestan_data(model), "pass data =")
  parsed <- parse_bridgestan_data(bridgestan_data(model, data = data))
  expect_identical(names(parsed)[1L], "__stanli")
  expect_identical(parsed$`__stanli`$build_id, stanli:::stanli_build_id())
  expect_identical(parsed$`__stanli`$name, "stanli_model")
  expect_identical(parsed$N, 3L)
  expect_equal(unlist(parsed$y), c(0.5, -1, 2))
  mir <- parsed$`__stanli`$mir
  expect_type(mir, "character")
  expect_gt(nchar(mir), 100L)
  rebuilt <- stanli_model(mir = mir, data = data)
  expect_identical(log_prob_grad(rebuilt, 0.3), log_prob_grad(model, 0.3))
})

test_that("bridgestan_data handles a model with no data", {
  skip_without_runtime()
  model <- stanli_model(code = "parameters { real x; } model { x ~ normal(0, 1); }")
  parsed <- parse_bridgestan_data(bridgestan_data(model, data = list()))
  expect_named(parsed, "__stanli")
  expect_identical(parsed$`__stanli`$build_id, stanli:::stanli_build_id())
})

test_that("bridgestan_data passes a MIR model through unchanged and retains TD-RNG data", {
  skip_without_runtime()
  td_code <- "
    transformed data { real c = normal_rng(0, 1); }
    parameters { real x; }
    model { x ~ normal(c, 1); }"
  td_model <- stanli_model(code = td_code, data = list(), seed = 1L)
  expect_identical(td_model$source$data_json, "{}")
  parsed_td <- parse_bridgestan_data(bridgestan_data(td_model))
  expect_identical(parsed_td$`__stanli`$mir, td_model$source$code)

  model <- stanli_model(code = bridgestan_code,
                        data = list(N = 2L, y = c(1, 2)))
  parsed <- parse_bridgestan_data(
    bridgestan_data(model, data = list(N = 2L, y = c(1, 2))))
  expect_identical(parsed$`__stanli`$mir, model$source$code)
  fit <- sample_model(model, chains = 1, warmup = 10, samples = 10, refresh = 0)
  expect_null(fit$model$source)
  expect_null(fit$model$cache)
})

test_that("bridgestan_data replaces a manifest already in the data", {
  skip_without_runtime()
  raw_data <- list(N = 1L, y = 0.5)
  prior_payload <- bridgestan_data(
    stanli_model(code = bridgestan_code, data = raw_data),
    data = raw_data)
  model <- stanli_model(code = bridgestan_code, data = prior_payload)
  text <- bridgestan_data(model, data = prior_payload)
  expect_length(gregexpr("\"__stanli\"", text, fixed = TRUE)[[1L]], 1L)
  parsed <- parse_bridgestan_data(text)
  expect_identical(parsed$`__stanli`$build_id, stanli:::stanli_build_id())
})

test_that("bridgestan_data keeps non-finite data tokens", {
  skip_without_runtime()
  code <- "data { real a; real b; } parameters { real x; }
           model { x ~ normal(0, 1); }"
  raw <- "{\"a\": NaN, \"b\": -Infinity}"
  model <- stanli_model(code = code, data = raw)
  text <- bridgestan_data(model, data = raw)
  expect_match(text, "\"a\": ?NaN")
  expect_match(text, "\"b\": ?-Infinity")
  expect_match(text, "^\\{\"__stanli\"")
})

test_that("bridgestan_data keeps the content of a data file", {
  skip_without_runtime()
  path <- tempfile(fileext = ".json")
  writeLines(c("{", "  \"N\": 1,", "  \"y\": [0.25]", "}"), path)
  on.exit(unlink(path), add = TRUE)
  model <- stanli_model(code = bridgestan_code, data = path)
  parsed <- parse_bridgestan_data(bridgestan_data(model))
  expect_identical(parsed$N, 1L)
  expect_equal(unlist(parsed$y), 0.25)
  expect_error(bridgestan_data(list()), "stanli_model")
})

test_that("retained data files reject edits or removal on reread", {
  skip_without_runtime()
  path <- tempfile(fileext = ".json")
  writeLines("{\"N\": 1, \"y\": [0.25]}", path)
  on.exit(unlink(path), add = TRUE)
  model <- stanli_model(code = bridgestan_code, data = path)
  expect_type(model$source$data_file_md5, "character")
  expect_true(nzchar(model$source$data_file_md5))
  expect_identical(parse_bridgestan_data(bridgestan_data(model))$N, 1L)

  writeLines("{\"N\": 2, \"y\": [1.0, 2.0]}", path)
  expect_error(bridgestan_data(model), "data file changed")
  expect_error(stanli:::with_run_seed(model, model$seed, threads_per_chain = 2L),
               "data file changed")
  # Explicit data = overrides the stale file digest cleanly.
  expect_identical(parse_bridgestan_data(bridgestan_data(model, data = path))$N, 2L)

  unlink(path)
  expect_error(bridgestan_data(model), "no longer exists")
})

test_that("bridgestan_data preserves whitening on whitened models", {
  skip_without_runtime()
  code <- "
    data { int<lower=0> N; vector[N] y; }
    parameters { real mu; real<lower=0> sigma; }
    model { mu ~ normal(0, 5); sigma ~ exponential(1); y ~ normal(mu, sigma); }"
  data <- list(N = 3L, y = c(0.5, -1, 2))
  model <- stanli_model(code = code, data = data)

  # Unwhitened model has no whiten member.
  plain_parsed <- parse_bridgestan_data(bridgestan_data(model, data = data))
  expect_null(plain_parsed$`__stanli`$whiten)

  # Plain Cholesky whitening (k = 0): L is 2x2 lower triangular in 0-based CSC.
  q_hat <- c(0.4, -0.25)
  perm <- c(2L, 1L)
  L <- list(p = c(0L, 2L, 3L), i = c(0L, 1L, 1L), x = c(1.3, -0.4, 0.9))
  w0 <- suppressMessages(stanli:::whiten(model, q_hat, perm, L))
  text0 <- bridgestan_data(w0, data = data)
  parsed0 <- parse_bridgestan_data(text0)
  wh0 <- parsed0$`__stanli`$whiten
  expect_type(wh0, "list")
  expect_null(wh0$k)
  expect_identical(
    readBin(jsonlite::base64_dec(wh0$q_hat), "double", n = 2L, size = 8L,
            endian = "little"),
    q_hat
  )
  expect_identical(
    readBin(jsonlite::base64_dec(wh0$values), "double", n = 3L, size = 8L,
            endian = "little"),
    L$x
  )

  decode_f64 <- function(b64, n) {
    readBin(jsonlite::base64_dec(b64), "double", n = n, size = 8L,
            endian = "little")
  }
  decode_i64_small <- function(b64, n) {
    raw_bytes <- jsonlite::base64_dec(b64)
    expect_length(raw_bytes, 8L * n)
    vapply(seq_len(n), function(k) {
      lo <- readBin(raw_bytes[((k - 1L) * 8L + 1L):((k - 1L) * 8L + 4L)],
                    "integer", n = 1L, size = 4L, endian = "little")
      hi <- readBin(raw_bytes[((k - 1L) * 8L + 5L):(k * 8L)],
                    "integer", n = 1L, size = 4L, endian = "little")
      expect_identical(hi, 0L)
      lo
    }, integer(1L))
  }

  expect_identical(decode_i64_small(wh0$perm, 2L), perm - 1L)
  expect_identical(decode_i64_small(wh0$col_ptr, 3L), L$p)
  expect_identical(decode_i64_small(wh0$row_idx, 3L), L$i)

  rebuilt0_base <- stanli_model(
    mir = parsed0$`__stanli`$mir,
    data = list(N = parsed0$N, y = unlist(parsed0$y))
  )
  rebuilt0 <- suppressMessages(stanli:::whiten(
    rebuilt0_base,
    decode_f64(wh0$q_hat, 2L),
    decode_i64_small(wh0$perm, 2L) + 1L,
    list(p = decode_i64_small(wh0$col_ptr, 3L),
         i = decode_i64_small(wh0$row_idx, 3L),
         x = decode_f64(wh0$values, 3L))
  ))
  z <- c(0.3, -0.7)
  expect_identical(log_prob_grad(rebuilt0, z), log_prob_grad(w0, z))

  # Low-rank whitening (k = 1).
  low <- list(c = c(1.1, 0.85), b = matrix(c(0.2, -0.3), nrow = 2L, ncol = 1L),
              w = matrix(c(0.4, 0.15), nrow = 2L, ncol = 1L))
  w1 <- suppressMessages(stanli:::whiten(model, q_hat, perm, L, lowrank = low))
  text1 <- bridgestan_data(w1, data = data)
  parsed1 <- parse_bridgestan_data(text1)
  wh1 <- parsed1$`__stanli`$whiten
  expect_type(wh1, "list")
  expect_identical(wh1$k, 1L)
  expect_identical(decode_f64(wh1$c, 2L), low$c)
  expect_identical(decode_f64(wh1$b, 2L), as.double(t(low$b)))
  expect_identical(decode_f64(wh1$w, 2L), as.double(t(low$w)))

  rebuilt1 <- suppressMessages(stanli:::whiten(
    rebuilt0_base,
    decode_f64(wh1$q_hat, 2L),
    decode_i64_small(wh1$perm, 2L) + 1L,
    list(p = decode_i64_small(wh1$col_ptr, 3L),
         i = decode_i64_small(wh1$row_idx, 3L),
         x = decode_f64(wh1$values, 3L)),
    lowrank = list(
      c = decode_f64(wh1$c, 2L),
      b = matrix(decode_f64(wh1$b, 2L), nrow = 2L, ncol = 1L, byrow = TRUE),
      w = matrix(decode_f64(wh1$w, 2L), nrow = 2L, ncol = 1L, byrow = TRUE)
    )
  ))
  expect_identical(log_prob_grad(rebuilt1, z), log_prob_grad(w1, z))
})
