test_that("omitted seed draws distinct seeds and respects set.seed() in R", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real mu; real<lower=0> sigma; }
    model { mu ~ normal(0, 1); sigma ~ exponential(1); }")

  # (a) Consecutive omitted-seed calls produce different seeds and draws
  f1 <- sample_model(m, chains = 1, warmup = 30, samples = 20, refresh = 0)
  f2 <- sample_model(m, chains = 1, warmup = 30, samples = 20, refresh = 0)
  expect_false(identical(f1$seed, f2$seed))
  expect_false(identical(f1$draws, f2$draws))

  # (b) set.seed() makes omitted-seed sample_model reproducible
  set.seed(123)
  s1 <- sample_model(m, chains = 1, warmup = 30, samples = 20, refresh = 0)
  set.seed(123)
  s2 <- sample_model(m, chains = 1, warmup = 30, samples = 20, refresh = 0)
  expect_identical(s1$seed, s2$seed)
  expect_identical(s1$draws, s2$draws)

  # optimize_model records resolved seed and respects set.seed()
  set.seed(456)
  o1 <- optimize_model(m)
  set.seed(456)
  o2 <- optimize_model(m)
  expect_true(is.integer(o1$seed) && length(o1$seed) == 1L && o1$seed >= 1L)
  expect_identical(o1$seed, o2$seed)
  expect_identical(o1$unconstrained, o2$unconstrained)
  o3 <- optimize_model(m)
  expect_false(identical(o1$seed, o3$seed))

  # variational_model respects set.seed()
  set.seed(789)
  v1 <- variational_model(m, draws = 30, refresh = 0)
  set.seed(789)
  v2 <- variational_model(m, draws = 30, refresh = 0)
  expect_identical(v1$seed, v2$seed)
  expect_identical(v1$draws, v2$draws)
  v3 <- variational_model(m, draws = 30, refresh = 0)
  expect_false(identical(v1$seed, v3$seed))

  # pathfinder_model respects set.seed()
  set.seed(321)
  p1 <- pathfinder_model(m, draws = 30, refresh = 0)
  set.seed(321)
  p2 <- pathfinder_model(m, draws = 30, refresh = 0)
  expect_identical(p1$seed, p2$seed)
  expect_identical(p1$draws, p2$draws)
  p3 <- pathfinder_model(m, draws = 30, refresh = 0)
  expect_false(identical(p1$seed, p3$seed))

  # laplace_model respects set.seed()
  set.seed(654)
  l1 <- laplace_model(m, draws = 30, refresh = 0)
  set.seed(654)
  l2 <- laplace_model(m, draws = 30, refresh = 0)
  expect_identical(l1$seed, l2$seed)
  expect_identical(l1$draws, l2$draws)
  l3 <- laplace_model(m, draws = 30, refresh = 0)
  expect_false(identical(l1$seed, l3$seed))

  # sample_walnuts respects set.seed()
  set.seed(987)
  w1 <- sample_walnuts(m, chains = 1, warmup = 30, samples = 20, refresh = 0)
  set.seed(987)
  w2 <- sample_walnuts(m, chains = 1, warmup = 30, samples = 20, refresh = 0)
  expect_identical(w1$seed, w2$seed)
  expect_identical(w1$draws, w2$draws)
  w3 <- sample_walnuts(m, chains = 1, warmup = 30, samples = 20, refresh = 0)
  expect_false(identical(w1$seed, w3$seed))
})

test_that("stanli_model(seed = NULL) touches .Random.seed only when transformed data uses RNG", {
  skip_without_runtime()
  det_code <- "
    parameters { real x; }
    model { x ~ std_normal(); }"
  rng_code <- "
    transformed data { real shift = normal_rng(0, 1); }
    parameters { real x; }
    model { x ~ normal(shift, 1); }"

  # Deterministic model: .Random.seed is completely untouched
  set.seed(42)
  before <- random_state()
  m_det <- stanli_model(code = det_code)
  expect_identical(random_state(), before)

  without_random_state({
    stanli_model(code = det_code)
    expect_null(random_state())
  })

  # Model with transformed data RNG: draws from R RNG and respects set.seed()
  set.seed(101)
  m_rng1 <- stanli_model(code = rng_code)
  set.seed(101)
  m_rng2 <- stanli_model(code = rng_code)
  expect_identical(m_rng1$seed, m_rng2$seed)
  expect_identical(log_prob_grad(m_rng1, 0.5), log_prob_grad(m_rng2, 0.5))
  m_rng3 <- stanli_model(code = rng_code)
  expect_false(identical(m_rng1$seed, m_rng3$seed))
  expect_false(identical(log_prob_grad(m_rng1, 0.5)$lp,
                         log_prob_grad(m_rng3, 0.5)$lp))

  # Transformed data with both print() and RNG prints only once on seed = NULL
  rng_print_code <- "
    transformed data {
      real shift = normal_rng(0, 1);
      print(\"td_shift=\", shift);
    }
    parameters { real x; }
    model { x ~ normal(shift, 1); }"
  printed <- capture.output(m_rp <- stanli_model(code = rng_print_code))
  expect_length(printed, 1L)
  expect_match(printed, "^td_shift=")
})

test_that("explicit seed leaves .Random.seed untouched across native functions", {
  skip_without_runtime()
  m <- stanli_model(code = "
    parameters { real x; }
    model { x ~ std_normal(); }", seed = 7)

  set.seed(99)
  before <- random_state()
  stanli_model(code = "
    transformed data { real shift = normal_rng(0, 1); }
    parameters { real x; }
    model { x ~ normal(shift, 1); }", seed = 7)
  expect_identical(random_state(), before)
  sample_model(m, chains = 1, seed = 7, warmup = 20, samples = 10, refresh = 0)
  expect_identical(random_state(), before)
  opt <- optimize_model(m, seed = 7)
  expect_identical(opt$seed, 7)
  expect_identical(random_state(), before)
  variational_model(m, seed = 7, draws = 20, refresh = 0)
  expect_identical(random_state(), before)
  pathfinder_model(m, seed = 7, draws = 20, refresh = 0)
  expect_identical(random_state(), before)
  laplace_model(m, seed = 7, draws = 20, refresh = 0)
  expect_identical(random_state(), before)
  sample_walnuts(m, chains = 1, seed = 7, warmup = 20, samples = 10, refresh = 0)
  expect_identical(random_state(), before)

  without_random_state({
    sample_model(m, chains = 1, seed = 7, warmup = 20, samples = 10, refresh = 0)
    optimize_model(m, seed = 7)
    expect_null(random_state())
  })
})

test_that("sample_model on a transformed-data RNG model built with seed = NULL respects set.seed()", {
  skip_without_runtime()
  td_code <- "
    transformed data {
      real z = normal_rng(0, 1);
    }
    parameters { real x; }
    model { x ~ normal(z, 1); }
  "
  set.seed(12345)
  m1 <- stanli_model(code = td_code)
  f1 <- sample_model(m1, chains = 1, warmup = 10, samples = 10, show_messages = FALSE)
  set.seed(12345)
  m2 <- stanli_model(code = td_code)
  f2 <- sample_model(m2, chains = 1, warmup = 10, samples = 10, show_messages = FALSE)
  expect_identical(f1$seed, f2$seed)
  expect_identical(f1$draws, f2$draws)
})

test_that("sample_more keeps the original fit seed when seed was defaulted", {
  skip_without_runtime()
  m <- stanli_model(code = "parameters { real x; } model { x ~ std_normal(); }")
  f1 <- sample_model(m, chains = 1, warmup = 10, samples = 10, show_messages = FALSE)
  f2 <- sample_more(f1, samples = 5, show_messages = FALSE)
  expect_identical(f2$seed, f1$seed)
})

test_that("laplace_whiten default seed = NULL respects set.seed() and records seed", {
  skip_without_runtime()
  m <- stanli_model(code = "parameters { real mu; real x; } model { mu ~ std_normal(); x ~ normal(mu, 1); }")
  set.seed(777)
  w1 <- stanli:::laplace_whiten(m, latent = "x")
  set.seed(777)
  w2 <- stanli:::laplace_whiten(m, latent = "x")
  expect_identical(w1$report$seed, w2$report$seed)
  expect_true(is.integer(w1$report$seed) || is.numeric(w1$report$seed))
})
