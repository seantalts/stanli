# Regenerates the three brms programs that tools/gen_realistic_brms_corpus.py
# adds to the models in tests/brms. Needs brms 2.23.0 (the version that wrote
# tests/brms). The data frames only fix the types and the number of levels;
# the generator script writes the real data.
#
#   Rscript tools/realistic_brms_stan/gen.R [outdir] [standata-shapes.txt]
suppressMessages(library(brms))
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args) >= 1) args[1] else "tools/realistic_brms_stan"
shapes <- if (length(args) >= 2) args[2] else NULL
set.seed(1)
n <- 60
d <- data.frame(
  y = rnorm(n), x = rnorm(n), z = rnorm(n), b = rbinom(n, 1, 0.4),
  c3 = factor(sample(c("a", "b", "c"), n, TRUE)),
  g = factor(rep(1:6, each = 10)), days = rep(0:9, 6),
  r2 = rbinom(n, 1, 0.5),
  gender = factor(sample(c("F", "M"), n, TRUE)),
  btype = factor(rep(c("curse", "scold", "shout"), length.out = n)),
  situ = factor(rep(c("other", "self"), length.out = n)),
  mode = factor(rep(c("want", "do"), each = 2, length.out = n)),
  item = factor(rep(1:12, length.out = n)))
# brms centres its default priors on the response (student_t(3, median, mad)),
# so the dummy responses carry the mean and sd of the data that the generator
# writes: log radon (mean 0.88, sd 1.08, from radon_all in posteriordb) and sleepstudy Reaction (298.5, 56.3).
d_ml <- d; d_ml$y <- 0.88 + 1.08 * as.vector(scale(d$y))
d_ss <- d; d_ss$y <- 298.5 + 56.3 * as.vector(scale(d$y))
cases <- list(
  # radon-like multilevel Gaussian with reduce_sum
  ml_threading = list(formula = y ~ b + x + c3 + (1 | g), data = d_ml,
                      family = gaussian(), threads = threading(2)),
  # VerbAgg-like: categorical covariates and one grouping factor
  vb_item_bern = list(formula = r2 ~ gender + btype + situ + mode + (1 | item),
                      data = d, family = bernoulli()),
  # sleepstudy-like: continuous covariates, random intercept and slope
  ss_slope_gauss = list(formula = y ~ days + z + (1 + days | g), data = d_ss,
                        family = gaussian()))
con <- if (!is.null(shapes)) file(shapes, "w") else NULL
for (nm in names(cases)) {
  code <- do.call(make_stancode, cases[[nm]])
  writeLines(as.character(code), file.path(out, paste0(nm, ".stan")))
  if (!is.null(con)) {
    sd <- do.call(make_standata, cases[[nm]])
    for (k in names(sd)) {
      v <- sd[[k]]
      writeLines(sprintf("%s %s %s", nm, k,
        if (!is.null(dim(v))) paste(dim(v), collapse = "x") else length(v)), con)
    }
  }
}
if (!is.null(con)) close(con)
