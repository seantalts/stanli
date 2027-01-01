test_that("check_flag, check_integer, and check_number reject edge cases", {
  check_flag <- stanli:::check_flag
  check_integer <- stanli:::check_integer
  check_number <- stanli:::check_number

  expect_identical(check_flag(TRUE, "flag"), TRUE)
  expect_identical(check_flag(FALSE, "flag"), FALSE)
  for (bad in list(NA, logical(0), c(TRUE, FALSE), 1L, 0, "TRUE", NULL)) {
    expect_error(check_flag(bad, "flag"), "flag must be TRUE or FALSE",
                 fixed = TRUE)
  }

  expect_identical(check_integer(0, "n", min = 0L), 0L)
  expect_identical(check_integer(.Machine$integer.max, "n", min = 0L),
                   .Machine$integer.max)
  expect_identical(check_integer(-5, "n"), -5L)
  expect_identical(check_integer(4294967295, "seed", min = 0, max = 4294967295),
                   4294967295)
  for (bad in list(NULL, integer(0), c(1L, 2L), "1", TRUE, FALSE, NA,
                   NA_integer_, NA_real_, NaN, Inf, -Inf, 1.5, -0.5,
                   .Machine$integer.max + 1, -(.Machine$integer.max + 1))) {
    expect_error(check_integer(bad, "n"), "n must be an integer", fixed = TRUE)
  }
  expect_error(check_integer(0, "n", min = 1L), "n must be an integer >= 1",
               fixed = TRUE)
  expect_error(check_integer(-1, "n", min = 0L), "n must be an integer >= 0",
               fixed = TRUE)
  expect_error(check_integer(4294967296, "seed", min = 0, max = 4294967295,
                             msg = "seed out of range"),
               "seed out of range", fixed = TRUE)

  expect_identical(check_number(0, "x", min = 0), 0)
  expect_identical(check_number(2.5, "x", min = 0, strict = TRUE), 2.5)
  expect_identical(check_number(Inf, "x", finite = FALSE), Inf)
  for (bad in list(NULL, numeric(0), c(1, 2), "1", TRUE, FALSE, NA, NA_real_,
                   NaN, Inf, -Inf)) {
    expect_error(check_number(bad, "x"), "x must be a number", fixed = TRUE)
  }
  expect_error(check_number(0, "x", min = 0, strict = TRUE),
               "x must be a single positive number", fixed = TRUE)
  expect_error(check_number(-0.1, "x", min = 0),
               "x must be a single nonnegative number", fixed = TRUE)
  expect_error(check_number(1, "p", min = 0, max = 1, strict = TRUE,
                            msg = "p must be in (0, 1)"),
               "p must be in (0, 1)", fixed = TRUE)
})

test_that("sample_model rejects character matrix and non-numeric init cleanly", {
  skip_without_runtime()
  m <- stanli_model(code = "parameters { real mu; } model { mu ~ std_normal(); }",
                    seed = 1L)
  char_mat <- matrix("0", nrow = 2L, ncol = 1L)
  expect_no_warning(
    expect_error(
      sample_model(m, chains = 2L, warmup = 5L, samples = 5L, refresh = 0L,
                   init = char_mat),
      "init must be a length-1 vector or a 2 x 1 matrix", fixed = TRUE
    )
  )
  expect_no_warning(
    expect_error(
      sample_model(m, chains = 2L, warmup = 5L, samples = 5L, refresh = 0L,
                   init = "0"),
      "init must be a length-1 vector or a 2 x 1 matrix", fixed = TRUE
    )
  )
  expect_no_warning(
    expect_error(
      sample_model(m, chains = 2L, warmup = 5L, samples = 5L, refresh = 0L,
                   init = TRUE),
      "init must be a length-1 vector or a 2 x 1 matrix", fixed = TRUE
    )
  )
})

test_that("sample_cstan handles seeds near .Machine$integer.max with constrained init", {
  skip_without_runtime()
  code <- "parameters { real a; real b; } model { a ~ std_normal(); b ~ std_normal(); }"
  for (s in c(.Machine$integer.max - 1L, .Machine$integer.max)) {
    expect_no_warning(
      fit <- stanli:::sample_cstan(
        code, chains = 2L, parallel_chains = 1L,
        iter_warmup = 10L, iter_sampling = 5L, refresh = 0L,
        seed = s, init = list(a = 0.25, extra_ignored = 99)
      )
    )
    expect_equal(fit$num_chains(), 2L)
    expect_equal(dim(fit$draws(format = "draws_array"))[1L], 5L)
  }
})

test_that("sample_cstan rejects malformed init lists and non-list callbacks", {
  skip_without_runtime()
  code <- "parameters { real a; } model { a ~ std_normal(); }"
  expect_error(
    stanli:::sample_cstan(code, chains = 1L, iter_warmup = 5L, iter_sampling = 5L,
                 refresh = 0L, seed = 1L, init = function() 1),
    "named list of parameters", fixed = TRUE
  )
  expect_error(
    stanli:::sample_cstan(code, chains = 1L, iter_warmup = 5L, iter_sampling = 5L,
                 refresh = 0L, seed = 1L, init = list(a = 0, a = 1)),
    "init must supply a named list of parameters", fixed = TRUE
  )
  expect_error(
    stanli:::sample_cstan(code, chains = 1L, iter_warmup = 5L, iter_sampling = 5L,
                 refresh = 0L, seed = 1L, init = list()),
    "init must supply one named list per chain", fixed = TRUE
  )
  # An empty unnamed list names no parameters for its chain.
  for (bad in list(list(list()), function() list())) {
    expect_error(
      stanli:::sample_cstan(code, chains = 1L, iter_warmup = 5L, iter_sampling = 5L,
                   refresh = 0L, seed = 1L, init = bad),
      "init must supply a named list of parameters", fixed = TRUE
    )
  }
})

test_that("init_draw_seed keeps seeds exact and distinct up to integer.max", {
  draw <- stanli:::init_draw_seed
  top <- .Machine$integer.max
  expect_identical(draw(top - 1L, 1L), top)
  expect_identical(draw(top, 1L), 0L)
  expect_identical(draw(0L, 1L), 1L)
  expect_false(identical(draw(0L, 1L), draw(top, 1L)))
  seeds <- c(0L, 1L, top - 2L, top - 1L, top)
  for (chain in 1:4)
    expect_false(anyDuplicated(vapply(seeds, draw, integer(1), chain = chain)) > 0)
})

test_that("chain ids near integer.max do not overflow", {
  top <- .Machine$integer.max
  expect_identical(stanli:::fit_chain_ids(list(chain_id = top - 1L), 2L),
                   c(top - 1L, top))
  skip_without_runtime()
  model <- stanli_model(code = "parameters { real mu; } model { mu ~ std_normal(); }",
                        seed = 1L)
  seen <- integer(0)
  expect_no_warning(
    stanli:::rstan_init(model, function(chain_id) {
      seen <<- c(seen, chain_id)
      list(mu = 0)
    }, chains = 2L, chain_id = top - 1L))
  expect_identical(seen, c(top - 1L, top))
  expect_no_warning(
    fit <- sample_walnuts(model, chains = 2L, seed = 1L, warmup = 10L,
                          samples = 5L, refresh = 0L, chain_id = top - 1L))
  expect_identical(stanli:::fit_chain_ids(fit), c(top - 1L, top))
})

test_that("rstan-style counts and unconstrained inits keep their public wording", {
  for (case in list(list(iter = 0, msg = "iter must be a single integer of at least 1"),
                    list(warmup = -1, msg = "warmup must be a single integer of at least 0"),
                    list(thin = 0, msg = "thin must be a single integer of at least 1"),
                    list(cores = 0, msg = "cores must be a single integer of at least 1"))) {
    msg <- case$msg
    case$msg <- NULL
    expect_error(do.call(stanli:::stanmodel_sampling, c(list(NULL), case)),
                 msg, fixed = TRUE)
  }
  skip_without_runtime()
  m <- stanli_model(code = "parameters { real mu; } model { mu ~ std_normal(); }",
                    seed = 1L)
  expect_error(variational_model(m, init = c(0, 0)),
               "init must be a length-1 vector or a 1 x 1 matrix on the unconstrained scale",
               fixed = TRUE)
})

test_that("fit_permutations preserves .Random.seed", {
  set.seed(12345L)
  before <- .Random.seed
  p1 <- stanli:::fit_permutations(7L, 2L, 10L)
  expect_identical(.Random.seed, before)
  p2 <- stanli:::fit_permutations(7L, 2L, 10L)
  expect_identical(p1, p2)
})
