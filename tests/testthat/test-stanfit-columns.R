test_that("Stan column names recover scalar and rectangular dimensions", {
  parse <- stanli:::stanfit_column_layout
  expected_names <- c("s", "v", "M", "av", "am")
  expected_dims <- list(s = integer(0), v = 12L, M = c(2L, 3L),
                        av = c(2L, 3L), am = c(2L, 2L, 3L))
  columns <- c("s", paste0("v[", 1:12, "]"),
    "M[1,1]", "M[2,1]", "M[1,2]", "M[2,2]", "M[1,3]", "M[2,3]",
    "av[1,1]", "av[2,1]", "av[1,2]", "av[2,2]", "av[1,3]", "av[2,3]",
    "am[1,1,1]", "am[2,1,1]", "am[1,2,1]", "am[2,2,1]",
    "am[1,1,2]", "am[2,1,2]", "am[1,2,2]", "am[2,2,2]",
    "am[1,1,3]", "am[2,1,3]", "am[1,2,3]", "am[2,2,3]")
  expect_identical(parse(columns), list(parameters = expected_names,
                                        dimensions = expected_dims))
  expect_identical(parse(c("one[1]", "lp__"))$dimensions,
                   list(one = 1L, lp__ = integer(0)))
  expect_length(parse(character())$parameters, 0L)
  expect_length(parse(character())$dimensions, 0L)
})

test_that("ambiguous, incomplete, and misordered columns are rejected", {
  parse <- stanli:::stanfit_column_layout
  expect_error(parse(c("x", "x")), "unique")
  expect_error(parse(c("x", NA_character_)), "nonmissing")
  expect_error(parse(c("x", "x[1]")), "mixed scalar")
  expect_error(parse(c("x[1]", "y", "x[2]")), "contiguous")
  expect_error(parse(c("x[1]", "x[3]")), "incomplete rectangular")
  expect_error(parse(c("x[1]", "x[1,2]")), "index dimensions")
  expect_error(parse(c("x[2]", "x[1]")), "Stan column order")
  expect_error(parse(c("x[1,1]", "x[1,2]", "x[2,1]", "x[2,2]")),
               "Stan column order")
  for (bad in c("x[0]", "x[-1]", "x[1.2]", "x[]", "x[1,]", "x.1"))
    expect_error(parse(bad), "invalid Stan column")
  expect_error(parse("x[99999999999999]"), "index dimensions")
})

test_that("fit_column_variables maps whole, filtered, partial and empty column sets", {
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

  # Part of a variable: the layout comes from the column names.
  partial <- c("alpha", "beta[1]", "beta[2]")
  rebuilt <- map(variables, partial)
  expect_identical(rebuilt$variables, list(alpha = integer(0), beta = 2L))
  expect_identical(rebuilt$col_vars, c("alpha", "beta", "beta"))
  # Without rebuild, each column names the model's own variable.
  direct <- map(variables, c("beta[3]", "alpha", "lp__"), rebuild = FALSE)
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
  expect_identical(map(tuples, tuple_cols[2:3], rebuild = FALSE)$col_vars,
                   c("g.1", "g.2:1"))
})

test_that("cstanfit metadata follows the stored columns of a partial fit", {
  draws <- array(seq_len(4 * 1 * 3), c(4L, 1L, 3L),
                 dimnames = list(NULL, NULL, c("alpha", "beta[1]", "beta[2]")))
  sampler <- array(0, c(4L, 1L, 7L), dimnames = list(NULL, NULL,
    c("lp__", "accept_stat__", "stepsize__", "treedepth__", "n_leapfrog__",
      "divergent__", "energy__")))
  fit <- structure(list(
    draws = draws, sampler = sampler, columns = dimnames(draws)[[3L]],
    model = list(variables = list(alpha = integer(0), beta = 3L),
                 columns = c("alpha", "beta[1]", "beta[2]", "beta[3]"),
                 model_name = "partial"),
    chains = 1L, warmup = 0L, samples = 4L, thin = 1L, save_warmup = FALSE,
    seed = 1L, delta = 0.8, max_depth = 10L), class = "stanli_fit")
  meta <- stanli:::cstan_metadata(fit)
  expect_identical(meta$stan_variables, c("lp__", "alpha", "beta"))
  expect_identical(meta$stan_variable_sizes,
                   list(lp__ = 1L, alpha = 1L, beta = 2L))
  # A fit without its model reads the layout from the columns alone.
  fit$model <- NULL
  meta <- stanli:::cstan_metadata(fit)
  expect_identical(meta$stan_variable_sizes,
                   list(lp__ = 1L, alpha = 1L, beta = 2L))
})

test_that("stanfit_column_layout and fit_column_variables handle tuple columns", {
  parse <- stanli:::stanfit_column_layout
  map <- stanli:::fit_column_variables
  layout <- parse(c("tp:1", "tp:2[1]", "tp:2[2]", "g[1:1,1]", "g[1:1,2]", "g[2:1]"))
  expect_identical(layout$parameters, c("tp:1", "tp:2", "g.1:1", "g.2:1"))
  expect_identical(layout$dimensions,
                   list("tp:1" = integer(0), "tp:2" = 2L,
                        "g.1:1" = 2L, "g.2:1" = integer(0)))
  # Partial tuple columns rebuild cleanly without crashing.
  tuples <- list("tp:1" = integer(0), "tp:2" = 2L,
                 "g.1:1" = 2L, "g.2:1" = integer(0))
  partial <- c("tp:1", "tp:2[1]", "g[1:1,1]", "g[2:1]")
  rebuilt <- map(tuples, partial, rebuild = TRUE)
  expect_identical(rebuilt$variables,
                   list("tp:1" = integer(0), "tp:2" = 1L,
                        "g.1:1" = 1L, "g.2:1" = integer(0)))
  expect_identical(rebuilt$col_vars, c("tp:1", "tp:2", "g.1:1", "g.2:1"))
  # Invalid tuple syntax is still rejected.
  for (bad in c("x:0", "x:", "x[1:]", "x[1:0]"))
    expect_error(parse(bad), "invalid Stan column")
})

test_that("legacy deserialized fits without cached variable_schema work", {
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
  ext <- stanli:::extract(legacy_fit, pars = c("alpha", "tp"))
  expect_identical(names(ext), c("alpha", "tp"))
  expect_identical(names(ext$tp), c("1", "2"))
  expect_identical(dim(ext$tp[["2"]]), c(4L, 2L))
  # Legacy model without variables or schema falls back to columns.
  legacy_fit$model <- NULL
  schema <- stanli:::fit_variable_schema(legacy_fit)
  expect_identical(schema$variables, vars)
  expect_identical(schema$col_vars, stanli:::column_variables(vars))
})
