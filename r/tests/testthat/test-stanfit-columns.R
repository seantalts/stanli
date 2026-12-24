test_that("fit_column_variables maps whole, filtered, tuple and empty column sets", {
  map <- stanli:::fit_column_variables
  variables <- list(alpha = integer(0), beta = 3L, Sigma = c(2L, 2L),
                    gq = 2L)
  all_cols <- stanli:::variable_columns(variables)

  whole <- map(variables, all_cols)
  expect_identical(whole$variables, variables)
  expect_identical(whole$col_vars, stanli:::column_variables(variables))

  # Whole variables dropped: the kept ones stay with the model's shapes.
  kept <- c("alpha", "Sigma[1,1]", "Sigma[2,1]", "Sigma[1,2]", "Sigma[2,2]")
  filtered <- map(variables, kept)
  expect_identical(filtered$variables, variables[c("alpha", "Sigma")])
  expect_identical(filtered$col_vars, c("alpha", rep("Sigma", 4L)))

  # Element subsets keep the model's own variable names (NA for unknown cols).
  direct <- map(variables, c("beta[3]", "alpha", "lp__"))
  expect_identical(direct$col_vars, c("beta", "alpha", NA))
  expect_identical(direct$variables, variables[c("beta", "alpha")])

  empty <- map(variables, character(0))
  expect_identical(empty$variables, variables[character(0)])
  expect_identical(empty$col_vars, character(0))
  none <- map(list(), character(0))
  expect_length(none$variables, 0L)
  expect_identical(none$col_vars, character(0))

  # Tuple slots keep their runtime names.
  tuples <- list(g.1 = 2L, "g.2:1" = integer(0))
  tuple_cols <- stanli:::variable_columns(tuples)
  expect_identical(map(tuples, tuple_cols)$col_vars,
                   c("g.1", "g.1", "g.2:1"))
  expect_identical(map(tuples, tuple_cols[2:3])$col_vars,
                   c("g.1", "g.2:1"))
})

test_that("objects without variable or schema metadata error explicitly", {
  bare <- list(columns = c("alpha", "beta[1]", "beta[2]"))
  expect_error(stanli:::model_variable_schema(bare), "variable schema metadata")
  expect_error(stanli:::model_variables(bare), "variable metadata")
})

test_that("legacy deserialized fits with variables (no variable_schema) work", {
  vars <- list(alpha = integer(0), beta = 2L, "tp:1" = integer(0), "tp:2" = 2L)
  cols <- stanli:::variable_columns(vars)
  draws <- array(seq_len(4 * 1 * length(cols)), c(4L, 1L, length(cols)),
                 dimnames = list(NULL, NULL, cols))
  sampler <- array(0, c(4L, 1L, 7L), dimnames = list(NULL, NULL,
    c("lp__", "accept_stat__", "stepsize__", "treedepth__", "n_leapfrog__",
      "divergent__", "energy__")))
  legacy_fit <- structure(list(
    draws = draws, sampler = sampler, columns = cols,
    model = list(variables = vars, columns = cols, model_name = "legacy"),
    chains = 1L, warmup = 0L, samples = 4L, thin = 1L, save_warmup = FALSE,
    warmup_draws = 0L, seed = 1L, delta = 0.8, max_depth = 10L),
    class = "stanli_fit")
  meta <- stanli:::cstan_metadata(legacy_fit)
  expect_identical(meta$stan_variables, c("lp__", "alpha", "beta", "tp"))
  schema <- stanli:::fit_variable_schema(legacy_fit)
  expect_identical(schema$variables, vars)
  expect_identical(schema$col_vars, stanli:::column_variables(vars))
})
