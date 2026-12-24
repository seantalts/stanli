# Regenerates tests/brms: make_stancode and make_standata output, written
# out unchanged. Needs brms >= 2.23, mgcv, mice (the nhanes data) and
# splines2 (the cox baseline hazard).
#
#   Rscript tools/gen_brms_models.R [outdir]

suppressMessages({library(brms); library(mgcv)})
args <- commandArgs(trailingOnly = TRUE)
OUT <- if (length(args)) args[1] else "tests/brms"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

## ---- shared declaration-aware Stan JSON writer ------------------------
.stan_data_json <- "tools/stan_data_json.R"
if (!file.exists(.stan_data_json)) {
  .script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
  .stan_data_json <- file.path(dirname(.script), "stan_data_json.R")
}
source(.stan_data_json)

case <- function(slug, ...) {
  args <- list(...)
  r <- tryCatch({
    code <- do.call(make_stancode, args)
    sd   <- do.call(make_standata, args)
    writeLines(as.character(code), file.path(OUT, paste0(slug, ".stan")))
    write_json(sd, as.character(code), file.path(OUT, paste0(slug, ".json")))
    "ok"
  }, error = function(e) paste("R_FAIL:", conditionMessage(e)))
  cat(sprintf("%-26s %s\n", slug, r))
}

## ---------------- data ----------------
set.seed(1005)
dat_gp <- mgcv::gamSim(eg = 1, n = 30, scale = 2, verbose = FALSE)
data("nhanes", package = "mice")
set.seed(7)
N <- 40
sim <- data.frame(
  x = rnorm(N), z = rnorm(N), g = factor(rep(1:5, each = 8)),
  tt = rep(1:8, 5),
  y = rnorm(N), ypos = rexp(N) + 0.1, cnt = rpois(N, 3),
  bin = rbinom(N, 1, 0.5), tr = rep(10L, N),
  ang = runif(N, -pi, pi), prop = runif(N, 0.05, 0.95),
  cens = sample(c(0L, 1L), N, TRUE),
  wts = runif(N, 0.5, 1.5), se1 = runif(N, 0.1, 0.5),
  mono = factor(sample(1:4, N, TRUE), ordered = TRUE),
  xme = rnorm(N), xsd = runif(N, 0.1, 0.3),
  cat3 = factor(sample(1:3, N, TRUE))
)
sim$succ <- rbinom(N, sim$tr, 0.4)
sim$ymi <- sim$y; sim$ymi[c(3, 9, 17)] <- NA

## ================= issue #319 =================
case("brms_pois_re",      count ~ zAge + zBase * Trt + (1 | patient),
     data = epilepsy, family = poisson())
case("brms_pois_re2",     count ~ zAge + zBase * Trt + (1 | patient) + (1 | obs),
     data = epilepsy, family = poisson())
case("brms_negbin_re",    count ~ zAge + zBase * Trt + (1 | patient),
     data = epilepsy, family = negbinomial())
case("brms_pois_fixed",   count ~ zAge + zBase * Trt,
     data = epilepsy, family = poisson())
case("brms_negbin_fixed", count ~ zAge + zBase * Trt,
     data = epilepsy, family = negbinomial())
case("brms_gauss_re",     count ~ zAge + zBase * Trt + (1 | patient),
     data = epilepsy, family = gaussian())

## ================= issue #320 =================
case("brms_gp_matern32", y ~ gp(x1, x2, cov = "matern32"), data = dat_gp)
case("brms_gp_expquad",  y ~ gp(x1, x2, cov = "exp_quad"), data = dat_gp)
case("brms_sratio_cs",   rating ~ period + carry + cs(treat), data = inhaler,
     family = sratio("logit"), prior = prior(normal(0, 5), class = b))
case("brms_sratio_plain", rating ~ period + carry + treat, data = inhaler,
     family = sratio("logit"), prior = prior(normal(0, 5), class = b))
case("brms_pois_trunc_ub", count | trunc(ub = 104) ~ zBase * Trt,
     data = epilepsy, family = poisson())
case("brms_pois_trunc_both", count | trunc(lb = 0, ub = 104) ~ zBase * Trt,
     data = epilepsy, family = poisson())
case("brms_mi_nhanes",
     bf(bmi | mi() ~ age * mi(chl)) + bf(chl | mi() ~ age) + set_rescor(FALSE),
     data = nhanes)

## ================= wider sweep =================
case("brms_gaussian",    y ~ x + z, data = sim, family = gaussian())
case("brms_student",     y ~ x + z, data = sim, family = student())
case("brms_skewnormal",  y ~ x, data = sim, family = skew_normal())
case("brms_exgaussian",  ypos ~ x, data = sim, family = exgaussian())
case("brms_asymlaplace", y ~ x, data = sim, family = asym_laplace())
case("brms_lognormal",   ypos ~ x, data = sim, family = lognormal())
case("brms_gamma",       ypos ~ x, data = sim, family = Gamma("log"))
case("brms_weibull",     ypos ~ x, data = sim, family = weibull())
case("brms_beta",        prop ~ x, data = sim, family = Beta())
case("brms_vonmises",    ang ~ x, data = sim, family = von_mises())
case("brms_bernoulli",   bin ~ x + z, data = sim, family = bernoulli())
case("brms_binomial",    succ | trials(tr) ~ x, data = sim, family = binomial())
case("brms_poisson",     cnt ~ x + z, data = sim, family = poisson())
case("brms_negbinomial", cnt ~ x + z, data = sim, family = negbinomial())
case("brms_zi_poisson",  cnt ~ x, data = sim, family = zero_inflated_poisson())
case("brms_zi_negbin",   cnt ~ x, data = sim, family = zero_inflated_negbinomial())
case("brms_zi_binomial", succ | trials(tr) ~ x, data = sim,
     family = zero_inflated_binomial())
case("brms_hurdle_pois", cnt ~ x, data = sim, family = hurdle_poisson())
case("brms_hurdle_gamma", ypos ~ x, data = sim, family = hurdle_gamma())
case("brms_hurdle_lognormal", ypos ~ x, data = sim, family = hurdle_lognormal())
case("brms_cumulative",  rating ~ period + carry, data = inhaler,
     family = cumulative())
case("brms_sratio",      rating ~ period, data = inhaler, family = sratio())
case("brms_cratio",      rating ~ period, data = inhaler, family = cratio())
case("brms_acat",        rating ~ period, data = inhaler, family = acat())
case("brms_cumulative_cs", rating ~ period + cs(carry), data = inhaler,
     family = cumulative())
case("brms_cratio_cs",   rating ~ period + cs(carry), data = inhaler,
     family = cratio())
case("brms_acat_cs",     rating ~ period + cs(carry), data = inhaler,
     family = acat())
case("brms_categorical", cat3 ~ x, data = sim, family = categorical())
case("brms_re_slope",    y ~ x + (1 + x | g), data = sim)
case("brms_mono",        y ~ mo(mono), data = sim)
case("brms_me",          y ~ me(xme, xsd), data = sim)
case("brms_mi",          bf(ymi | mi() ~ x) + bf(x ~ z) + set_rescor(FALSE),
     data = sim)
case("brms_spline_s",    y ~ s(x), data = sim)
case("brms_spline_t2",   y ~ t2(x, z), data = sim)
case("brms_gp",          y ~ gp(x), data = sim)
case("brms_ar",          y ~ x + ar(tt, g), data = sim)
case("brms_ma",          y ~ x + ma(tt, g), data = sim)
case("brms_arma",        y ~ x + arma(tt, g), data = sim)
case("brms_mv_rescor",   bf(mvbind(y, ypos) ~ x) + set_rescor(TRUE), data = sim)
case("brms_mv_norescor", bf(mvbind(y, ypos) ~ x) + set_rescor(FALSE), data = sim)
case("brms_nonlinear",
     bf(ypos ~ a * exp(b * x), a + b ~ 1, nl = TRUE), data = sim,
     prior = c(prior(normal(1, 2), nlpar = "a"),
               prior(normal(0, 1), nlpar = "b")))
case("brms_mixture",     y ~ x, data = sim, family = mixture(gaussian, gaussian))
case("brms_dist_sigma",  bf(y ~ x, sigma ~ z), data = sim)
case("brms_trunc",       ypos | trunc(lb = 0, ub = 20) ~ x, data = sim)
case("brms_cens",        ypos | cens(cens) ~ x, data = sim)
case("brms_weights",     y | weights(wts) ~ x, data = sim)
case("brms_se",          y | se(se1) ~ x, data = sim)
case("brms_re_pois",     cnt ~ x + (1 | g), data = sim, family = poisson())
case("brms_re_bern",     bin ~ x + (1 | g), data = sim, family = bernoulli())
case("brms_re_negbin",   cnt ~ x + (1 | g), data = sim, family = negbinomial())
case("brms_re_gauss",    y ~ x + (1 | g), data = sim, family = gaussian())

## ---------------- second sweep data ----------------
set.seed(2026)
N <- 40
sim <- data.frame(
  x = rnorm(N), z = rnorm(N),
  g = factor(rep(1:5, each = 8)),
  g2 = factor(rep(1:4, 10)),
  tt = rep(1:8, 5),
  y = rnorm(N), ypos = rexp(N) + 0.1, cnt = rpois(N, 3),
  bin = rbinom(N, 1, 0.5), tr = rep(10L, N),
  prop = runif(N, 0.05, 0.95),
  wts = runif(N, 0.5, 1.5),
  mono = factor(sample(1:4, N, TRUE), ordered = TRUE),
  xme = rnorm(N), xsd = runif(N, 0.1, 0.3),
  xme2 = rnorm(N), xsd2 = runif(N, 0.1, 0.3),
  cat3 = factor(sample(1:3, N, TRUE)),
  expo = runif(N, 1, 5)
)
sim$succ <- rbinom(N, sim$tr, 0.4)
sim$gby <- factor(rep(c("a", "b", "a", "b", "a"), each = 8))  # constant in g
# zero-one inflated beta / zero-inflated beta
sim$p01 <- sim$prop; sim$p01[c(2, 5)] <- 0; sim$p01[c(7, 11)] <- 1
sim$pzi <- sim$prop; sim$pzi[c(3, 8, 14)] <- 0
# wiener
sim$rt <- runif(N, 0.4, 1.5)
sim$dec <- rbinom(N, 1, 0.5)
# hurdle_cumulative: integers 0..3, 0 is the hurdle
sim$hz <- sample(0:3, N, TRUE)
# ordinal for the link sweep
sim$ord <- sample(1:4, N, TRUE)
# interval censoring
sim$icens <- rep(c(0L, 0L, 2L, 0L), 10)         # 2 == "interval"
sim$y2 <- sim$ypos + 0.5
# multivariate subsetting
sim$sub1 <- rep(c(TRUE, TRUE, TRUE, FALSE), 10)
sim$sub2 <- rep(c(TRUE, FALSE, TRUE, TRUE), 10)
sim$idx <- seq_len(N)
sim$yposmi <- sim$ypos; sim$yposmi[c(4, 12, 25)] <- NA
# multimembership
sim$mg1 <- factor(rep(1:5, each = 8))
sim$mg2 <- factor(rep(1:5, times = 8))
sim$mw1 <- rep(0.6, N); sim$mw2 <- rep(0.4, N)
sim$mc1 <- rnorm(N); sim$mc2 <- rnorm(N)
# simplex / count matrix responses
S <- matrix(runif(N * 3, 0.2, 1), N, 3)
S <- S / rowSums(S)
colnames(S) <- c("s1", "s2", "s3")
sim$Ysim <- S
Ycnt <- t(apply(S, 1, function(p) rmultinom(1, 10, p)))
colnames(Ycnt) <- c("c1", "c2", "c3")
storage.mode(Ycnt) <- "integer"
sim$Ycnt <- Ycnt

small <- sim[1:20, ]

# spatial structures over the 5 levels of g
Wg <- matrix(0L, 5, 5)
for (i in 1:4) { Wg[i, i + 1] <- 1L; Wg[i + 1, i] <- 1L }
dimnames(Wg) <- list(levels(sim$g), levels(sim$g))
# sar needs an N x N neighbourhood
Wn <- matrix(0, N, N)
for (i in 1:(N - 1)) { Wn[i, i + 1] <- 1; Wn[i + 1, i] <- 1 }
Wn <- Wn / pmax(rowSums(Wn), 1)
# fcor needs a known N x N covariance
Vfc <- outer(seq_len(N), seq_len(N), function(a, b) 0.5^abs(a - b))
dimnames(Vfc) <- list(seq_len(N), seq_len(N))

## ---- custom families (brms_customfamilies vignette) ----
beta_binomial2 <- custom_family(
  "beta_binomial2", dpars = c("mu", "phi"),
  links = c("logit", "log"), lb = c(NA, 0),
  type = "int", vars = "vint1[n]"
)
bb2_funs <- "
  real beta_binomial2_lpmf(int y, real mu, real phi, int T) {
    return beta_binomial_lpmf(y | T, mu * phi, (1 - mu) * phi);
  }
"
bb2_sv <- stanvar(scode = bb2_funs, block = "functions")

vreal_fam <- custom_family(
  "gauss_off", dpars = c("mu", "sigma"), links = c("identity", "log"),
  lb = c(NA, 0), type = "real", vars = "vreal1[n]"
)
vreal_funs <- "
  real gauss_off_lpdf(real y, real mu, real sigma, real off) {
    return normal_lpdf(y | mu + off, sigma);
  }
"
vreal_sv <- stanvar(scode = vreal_funs, block = "functions")

## ================= families =================
case("brms_dirichlet",     Ysim ~ x, data = sim, family = dirichlet())
case("brms_logistic_normal", Ysim ~ x, data = sim, family = logistic_normal())
case("brms_multinomial",   Ycnt | trials(tr) ~ x, data = sim,
     family = multinomial())
case("brms_beta_binomial", succ | trials(tr) ~ x, data = sim,
     family = beta_binomial())
case("brms_zoi_beta",      p01 ~ x, data = sim,
     family = zero_one_inflated_beta())
case("brms_zi_beta",       pzi ~ x, data = sim, family = zero_inflated_beta())
case("brms_zi_asymlaplace", y ~ x, data = sim,
     family = brmsfamily("zero_inflated_asym_laplace"))
case("brms_shifted_lognormal", ypos ~ x, data = sim,
     family = shifted_lognormal())
case("brms_wiener",        rt | dec(dec) ~ x, data = sim, family = wiener())
case("brms_cox",           ypos ~ x, data = sim, family = cox())
case("brms_cox_cens",      ypos | cens(bin) ~ x, data = sim, family = cox())
case("brms_discrete_weibull", cnt ~ x, data = sim, family = brmsfamily("discrete_weibull"))
case("brms_com_poisson",   cnt ~ x, data = small, family = brmsfamily("com_poisson"))
case("brms_frechet",       ypos ~ x, data = sim, family = frechet())
case("brms_gev",           y ~ x, data = sim, family = gen_extreme_value())
case("brms_invgaussian",   ypos ~ x, data = sim, family = inverse.gaussian())
case("brms_hurdle_cumulative", hz ~ x, data = sim, family = hurdle_cumulative())
case("brms_hurdle_negbin", cnt ~ x, data = sim, family = hurdle_negbinomial())
case("brms_cumulative_probit", ord ~ x, data = sim, family = cumulative("probit"))
case("brms_cumulative_cloglog", ord ~ x, data = sim,
     family = cumulative("cloglog"))
case("brms_cumulative_cauchit", ord ~ x, data = sim,
     family = cumulative("cauchit"))
case("brms_categorical_re", cat3 ~ x + (1 | g), data = sim,
     family = categorical())

## ================= grouping / effect structures =================
case("brms_mm",            y ~ x + (1 | mm(mg1, mg2)), data = sim)
case("brms_mm_weights",    y ~ x + (1 | mm(mg1, mg2, weights = cbind(mw1, mw2))),
     data = sim)
case("brms_mmc",           y ~ x + (1 + mmc(mc1, mc2) | mm(mg1, mg2)), data = sim)
case("brms_gr_by",         y ~ x + (1 | gr(g, by = gby)), data = sim)
case("brms_gr_student",    y ~ x + (1 | gr(g, dist = "student")), data = sim)
case("brms_mv_shared_re",
     bf(y ~ x + (1 | p | g)) + bf(ypos ~ z + (1 | p | g)) + set_rescor(FALSE),
     data = sim)
case("brms_dist_sigma_re", bf(y ~ x, sigma ~ (1 | g)), data = sim)

## ================= spatial / autocorrelation =================
case("brms_car",           y ~ x + car(Wg, gr = g), data = sim,
     data2 = list(Wg = Wg))
case("brms_car_esicar",    y ~ x + car(Wg, gr = g, type = "esicar"), data = sim,
     data2 = list(Wg = Wg))
case("brms_car_icar",      y ~ x + car(Wg, gr = g, type = "icar"), data = sim,
     data2 = list(Wg = Wg))
case("brms_sar",           y ~ x + sar(Wn), data = sim, data2 = list(Wn = Wn))
case("brms_sar_error",     y ~ x + sar(Wn, type = "error"), data = sim,
     data2 = list(Wn = Wn))
case("brms_fcor",          y ~ x + fcor(Vfc), data = sim,
     data2 = list(Vfc = Vfc))
case("brms_unstr",         y ~ x + unstr(tt, g), data = sim)
case("brms_ar_cov",        y ~ x + ar(tt, g, cov = TRUE), data = sim)
case("brms_cosy",          y ~ x + cosy(tt, g), data = sim)

## ================= addition terms =================
case("brms_cens_interval", ypos | cens(icens, y2) ~ x, data = sim)
case("brms_weights_trunc", ypos | weights(wts) + trunc(lb = 0, ub = 20) ~ x,
     data = sim)
case("brms_rate",          cnt | rate(expo) ~ x, data = sim, family = poisson())
case("brms_mv_subset",
     bf(y | subset(sub1) ~ x) + bf(ypos | subset(sub2) ~ z) +
       set_rescor(FALSE), data = sim)
case("brms_index_mi",
     bf(yposmi | mi() + index(idx) ~ x) + bf(y ~ mi(yposmi, idx = idx)) +
       set_rescor(FALSE), data = sim)
case("brms_mi_trunc_lb",   bf(yposmi | mi() + trunc(lb = 0) ~ x) + bf(x ~ z) +
       set_rescor(FALSE), data = sim)
case("brms_mi_lognormal",  bf(yposmi | mi() ~ x, family = lognormal()) +
       bf(x ~ z) + set_rescor(FALSE), data = sim)

## ================= custom families / stanvars =================
case("brms_custom_vint",   succ | vint(tr) ~ x, data = sim,
     family = beta_binomial2, stanvars = bb2_sv)
case("brms_custom_vreal",  y | vreal(expo) ~ x, data = sim,
     family = vreal_fam, stanvars = vreal_sv)

## ================= nonlinear =================
case("brms_nl_noloop",
     bf(ypos ~ exp(a) - b, a + b ~ 1 + x, nl = TRUE, loop = FALSE), data = sim,
     prior = c(prior(normal(0, 1), nlpar = "a"),
               prior(normal(0, 1), nlpar = "b")))
case("brms_nlf",
     bf(ypos ~ a1 - a2^x, nlf(a1 ~ exp(l1)), a2 + l1 ~ 1, nl = TRUE),
     data = sim,
     prior = c(prior(normal(0, 1), nlpar = "a2"),
               prior(normal(0, 1), nlpar = "l1")))

## ================= smooths / GP =================
case("brms_s_cc",          y ~ s(x, bs = "cc"), data = sim)
case("brms_s_by",          y ~ s(x, by = g), data = sim)
case("brms_t2_by",         y ~ t2(x, z, by = gby), data = sim)
case("brms_gp_by_gr",      y ~ gp(x, by = g, gr = TRUE), data = sim)
case("brms_gp_approx",     y ~ gp(x, k = 5), data = sim)
case("brms_gp_by_approx",  y ~ gp(x, by = gby, k = 5), data = sim)

## ================= priors / measurement error / misc =================
case("brms_mo_simo_prior", y ~ mo(mono), data = sim,
     prior = prior(dirichlet(c(1, 1, 1)), class = "simo", coef = "momono1"))
case("brms_me2",           y ~ me(xme, xsd) + me(xme2, xsd2), data = sim)
case("brms_me2_nomecor",   bf(y ~ me(xme, xsd) + me(xme2, xsd2)) +
       set_mecor(FALSE), data = sim)
case("brms_mixture_theta", bf(y ~ x, theta1 ~ x), data = sim,
     family = mixture(gaussian, gaussian))
case("brms_threading",     y ~ x + z, data = sim, threads = threading(2))
