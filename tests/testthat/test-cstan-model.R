test_that("sample_cstan and its cached twin share one signature", {
  impl <- as.list(formals(stanli:::sample_cstan_impl))
  expect_identical(as.list(formals(stanli:::sample_cstan)), impl[names(impl) != "mir_cache"])
  expect_null(impl$mir_cache)
})

test_that("sample_cstan passes every argument on, including through wrappers", {
  testthat::local_mocked_bindings(sample_cstan_impl=function(...) list(...), .package="stanli")
  got <- stanli:::sample_cstan("code", chains = 3, refresh = 0)
  expect_identical(names(got), setdiff(names(formals(stanli:::sample_cstan)), "..."))
  expect_identical(got[c("model_code", "chains", "parallel_chains", "refresh", "seed")],
                   list(model_code = "code", chains = 3, parallel_chains = NULL,
                        refresh = 0, seed = NULL))
  expect_null(got$mir_cache)
  # Arguments that arrive through another function's dots are evaluated
  # where they were written.
  wrapper <- function(...) stanli:::sample_cstan("code", ...)
  outer <- function(n) wrapper(chains = n, cpp_options = list())
  got <- outer(5)
  expect_identical(got$chains, 5)
  expect_identical(got$cpp_options, list())
})

test_that("the model delegates sampling options without introducing new defaults", {
  testthat::local_mocked_bindings(sample_cstan_impl=function(...) list(...), .package="stanli")
  code <- "parameters { real a; } model { a ~ normal(0,1); }"
  model <- cstan_model(code)
  expect_s3_class(model,"stanli_cstanmodel")
  expect_identical(model$code(),code)
  expect_identical(model$model_name(),"stanli_model")
  expect_output(print(model),"stanli_model")
  first <- model$sample()
  expect_identical(first[c("model_code", "include_paths")],
                   list(model_code=code, include_paths=NULL))
  expect_true(is.environment(first$mir_cache))
  expect_identical(model$sample()$mir_cache, first$mir_cache)
  args <- list(data=list(y=1),chains=4,parallel_chains=2,iter_warmup=30,
    iter_sampling=31,init=list(a=.2),adapt_delta=.9,max_treedepth=8,
    seed=42,thin=3,refresh=0,save_warmup=TRUE,threads_per_chain=1)
  through_model <- do.call(model$sample,args)
  expect_identical(through_model[names(args)], args)
  # Other include paths than the model's do not use its cache.
  other <- model$sample(include_paths = tempdir())
  expect_identical(other$include_paths, tempdir())
  expect_null(other$mir_cache)
  path <- tempfile()
  on.exit(unlink(path), add=TRUE)
  saveRDS(model,path)
  expect_identical(readRDS(path)$code(),code)
  expect_identical(readRDS(path)$sample()$model_code,code)
})

test_that("invalid model and sampler options fail before preparation", {
  testthat::local_mocked_bindings(stanli_model=function(...) stop("unexpected preparation"),
                                 compile_stan_mir=function(...) stop("unexpected preparation"),
                                 .package="stanli")
  for (code in list(NULL,NA_character_,character(),c("a","b"),1,"", "  "))
    expect_error(cstan_model(code),"model_code must")
  model <- cstan_model("invalid")
  for (threads in list(0,NA_real_,1.5,"1"))
    expect_error(model$sample(threads_per_chain=threads),"threads_per_chain")
  expect_error(model$sample(threads_per_chain=2),"unexpected preparation")
  expect_error(model$sample(cpp_options=list()),"unsupported.*cpp_options")
  expect_error(model$sample(iter_sampling=0),"iter_sampling must")
  expect_error(model$sample(save_warmup=NULL),"save_warmup")
  expect_error(model$sample(init="inits.json"),"constrained list, a function")
})

test_that("model sampling exactly preserves draws, diagnostics, RNG and starts", {
  skip_without_runtime()
  code <- "transformed data { real shift = normal_rng(0,1); }
           parameters { real a; real<lower=0> sigma; }
           model { a ~ normal(shift,1); sigma ~ exponential(1); }"
  model <- cstan_model(code)
  init <- list(a=.2,sigma=.8)
  args <- list(chains=2,parallel_chains=2,iter_warmup=30,iter_sampling=31,
    adapt_delta=.9,max_treedepth=8,seed=11,thin=3,save_warmup=TRUE,refresh=0)
  reference <- do.call(stanli:::sample_cstan,c(list(model_code=code,init=init),args))
  for (start in list(init,list(init,init),function(chain_id) init)) {
    fit <- do.call(model$sample,c(args,list(init=start)))
    expect_identical(fit$stanli_fit()$draws,reference$stanli_fit()$draws)
    expect_identical(fit$stanli_fit()$sampler,reference$stanli_fit()$sampler)
    expect_identical(fit$metadata()$model_name,model$model_name())
  }
  args$save_warmup <- FALSE
  unsaved <- do.call(model$sample,c(args,list(init=init)))
  expect_identical(unsaved$draws(),reference$draws())
  expect_equal(unsaved$stanli_fit()$warmup_draws,0)
  set.seed(27)
  first <- model$sample(chains=1,iter_warmup=20,iter_sampling=20,refresh=0)
  set.seed(27)
  second <- stanli:::sample_cstan(code,chains=1,iter_warmup=20,iter_sampling=20,refresh=0)
  expect_identical(first$draws(),second$draws())
  expect_identical(first$sampler_diagnostics(),second$sampler_diagnostics())
})

test_that("cstan_model caches MIR across repeated sample calls", {
  skip_without_runtime()
  root <- tempfile("cstan-includes")
  dir.create(file.path(root, "functions"), recursive = TRUE)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)
  writeLines("real twice(real x) { return 2 * x; }",
             file.path(root, "functions", "twice.stan"))
  code <- "
functions {
#include functions/twice.stan
}
parameters { real mu; }
model { mu ~ normal(twice(1.5), 1); }
"
  compiles <- 0L
  real_compile <- stanli:::compile_stan_mir
  testthat::local_mocked_bindings(
    compile_stan_mir = function(...) {
      compiles <<- compiles + 1L
      real_compile(...)
    },
    .package = "stanli"
  )

  model <- cstan_model(code, include_paths = root)
  fit1 <- model$sample(chains = 1, iter_warmup = 20, iter_sampling = 20,
                       seed = 7, refresh = 0)
  expect_identical(compiles, 1L)

  # Deleting the #include file does not break subsequent $sample() calls.
  unlink(file.path(root, "functions", "twice.stan"))
  fit2 <- model$sample(chains = 1, iter_warmup = 20, iter_sampling = 20,
                       seed = 7, refresh = 0)
  expect_identical(compiles, 1L)
  expect_identical(fit2$draws(), fit1$draws())

  # Compiler warnings are emitted once on first $sample(), not repeated.
  warn_code <- "parameters { real mu; } model { real half = 1 / 2; mu ~ normal(half, 1); }"
  wm <- cstan_model(warn_code)
  expect_warning(
    wm$sample(chains = 1, iter_warmup = 20, iter_sampling = 20, seed = 1, refresh = 0),
    "integer division"
  )
  expect_no_warning(
    wm$sample(chains = 1, iter_warmup = 20, iter_sampling = 20, seed = 2, refresh = 0)
  )

  # Failed data validation after compilation preserves cached MIR on retry.
  dir2 <- tempfile("cstan-retry-")
  dir.create(file.path(dir2, "functions"), recursive = TRUE)
  on.exit(unlink(dir2, recursive = TRUE), add = TRUE)
  writeLines("real shift_x(real x) { return x + 2.0; }",
             file.path(dir2, "functions", "shift.stan"))
  data_code <- paste(
    "functions { #include functions/shift.stan }",
    "data { real mu; }",
    "parameters { real x; }",
    "model { x ~ normal(shift_x(mu), 1); }",
    sep = "\n"
  )
  dm <- cstan_model(data_code, include_paths = dir2)
  expect_error(dm$sample(data = list(), chains = 1, iter_warmup = 10,
                         iter_sampling = 10, seed = 1, refresh = 0))
  unlink(file.path(dir2, "functions", "shift.stan"))
  fit_retry <- dm$sample(data = list(mu = 1.0), chains = 1, iter_warmup = 10,
                         iter_sampling = 10, seed = 1, refresh = 0)
  expect_identical(dim(fit_retry$draws())[1L], 10L)

  # Nested stanli:::sample_cstan() inside an init callback uses its own include_paths.
  dir_a <- tempfile("cstan-inc-a-")
  dir_b <- tempfile("cstan-inc-b-")
  dir.create(file.path(dir_a, "functions"), recursive = TRUE)
  dir.create(file.path(dir_b, "functions"), recursive = TRUE)
  on.exit(unlink(c(dir_a, dir_b), recursive = TRUE), add = TRUE)
  writeLines("real val() { return 0.0; }", file.path(dir_a, "functions", "v.stan"))
  writeLines("real val() { return 100.0; }", file.path(dir_b, "functions", "v.stan"))
  nested_code <- paste(
    "functions { #include functions/v.stan }",
    "parameters { real x; }",
    "model { x ~ normal(val(), 0.01); }",
    sep = "\n"
  )
  outer_m <- cstan_model(nested_code, include_paths = dir_a)
  inner_mean <- NULL
  outer_fit <- outer_m$sample(
    chains = 1, iter_warmup = 20, iter_sampling = 20, seed = 1, refresh = 0,
    init = function() {
      inner_fit <- stanli:::sample_cstan(nested_code, include_paths = dir_b,
                                chains = 1, iter_warmup = 20, iter_sampling = 20,
                                seed = 2, refresh = 0)
      inner_mean <<- mean(inner_fit$draws()[, , "x"])
      list(x = 0.0)
    }
  )
  expect_gt(inner_mean, 90.0)
  expect_lt(abs(mean(outer_fit$draws()[, , "x"])), 5.0)

  # A warning handler building another model during compilation cannot poison the cache.
  warn_outer <- "parameters { real outer_x; } model { real half = 1 / 2; outer_x ~ normal(half, 1); }"
  inner_code <- "parameters { real inner_y; } model { inner_y ~ normal(0, 1); }"
  wm_reent <- cstan_model(warn_outer)
  handler_ran <- FALSE
  withCallingHandlers(
    wm_reent$sample(chains = 1, iter_warmup = 10, iter_sampling = 10, seed = 1, refresh = 0),
    warning = function(w) {
      if (!handler_ran) {
        handler_ran <<- TRUE
        stanli_model(code = inner_code)
      }
      invokeRestart("muffleWarning")
    }
  )
  expect_true(handler_ran)
  fit_cached <- wm_reent$sample(chains = 1, iter_warmup = 10, iter_sampling = 10,
                                seed = 2, refresh = 0)
  expect_true("outer_x" %in% dimnames(fit_cached$draws())$variable)
  expect_false("inner_y" %in% dimnames(fit_cached$draws())$variable)
})
