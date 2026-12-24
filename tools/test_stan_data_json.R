#!/usr/bin/env Rscript
# These shapes cannot be recovered from length(x) alone.
source("tools/stan_data_json.R")
code <- "data {
  int<lower=0> N;
  real<lower=0,upper=1> p;
  array[1] int<lower=0> y;
  vector[1] v;
  matrix[1,2] M;
  array[2,1] real z;
}"
stopifnot(identical(decl_ndim(code), list(N = 0, p = 0, y = 1, v = 1,
                                        M = 2, z = 2)))
out <- tempfile()
write_json(list(N = 1L, p = 0.5, y = 3L, v = 7,
                M = matrix(c(2, 4), 1), z = matrix(c(5, 6), 2)), code, out)
stopifnot(identical(readLines(out),
  '{"N":1,"p":5e-01,"y":[3],"v":[7],"M":[[2,4]],"z":[[5],[6]]}'))
stopifnot(identical(emit(matrix(1:6, nrow = 2), 2), '[[1,3,5],[2,4,6]]'),
          identical(emit(array(1:8, dim = c(2, 1, 2, 2)), 4),
                    '[[[[1,5],[3,7]]],[[[2,6],[4,8]]]]'),
          identical(num(NA_real_), "NaN"), identical(num(Inf), "Infinity"))
code2 <- "data {
  int<lower=1> F;
  vector[F == 3 ? 4 : 3] w;
  array[2] vector[2] a;
}"
stopifnot(identical(decl_ndim(code2), list(F = 0, w = 1, a = 2)))
write_json(list(F = 3L, w = c(1, 2, 3, 4), a = list(c(1, 2), c(3, 4)),
                extra = list(1)), code2, out)
stopifnot(identical(readLines(out), '{"F":3,"w":[1,2,3,4],"a":[[1,2],[3,4]]}'))
unlink(out)

# sha256_file, make_checked_reader, and inline_stan_includes
tmp <- tempfile("stan_helpers_")
dir.create(file.path(tmp, "include"), recursive = TRUE)
writeLines(c("functions {", "  #include /include/a.stan", "}"),
           file.path(tmp, "main.stan"))
writeLines(c("real f() { return 1; }", "  #include include/b.stan"),
           file.path(tmp, "include", "a.stan"))
writeLines(c("real g() { return 2; }"), file.path(tmp, "include", "b.stan"))
writeLines(c("#include /include/d.stan"), file.path(tmp, "include", "c.stan"))
writeLines(c("#include /include/c.stan"), file.path(tmp, "include", "d.stan"))
writeLines(c("data {", "  // #include /include/missing.stan",
             "  #include /include/b.stan", "}"),
           file.path(tmp, "flat.stan"))

expect_err <- function(expr, pattern) {
  msg <- tryCatch({ expr; NULL }, error = conditionMessage)
  if (is.null(msg)) stop("expected error matching: ", pattern)
  if (!grepl(pattern, msg)) {
    stop("error mismatch; expected '", pattern, "', got: ", msg)
  }
}

hashes <- c(
  "main.stan" = sha256_file(file.path(tmp, "main.stan")),
  "include/a.stan" = sha256_file(file.path(tmp, "include", "a.stan")),
  "include/b.stan" = sha256_file(file.path(tmp, "include", "b.stan")),
  "flat.stan" = sha256_file(file.path(tmp, "flat.stan"))
)
stopifnot(all(grepl("^[0-9a-f]{64}$", hashes)))

# stderr warnings (e.g., locale warnings from perl/shasum) must not pollute digest
bad_locale_hash <- local({
  old_lc <- Sys.getenv("LC_ALL", unset = NA_character_)
  on.exit({
    if (is.na(old_lc)) Sys.unsetenv("LC_ALL") else Sys.setenv(LC_ALL = old_lc)
  }, add = TRUE)
  Sys.setenv(LC_ALL = "C_INVALID_LOCALE_TEST")
  sha256_file(file.path(tmp, "main.stan"))
})
stopifnot(identical(bad_locale_hash, unname(hashes[["main.stan"]])))

reader <- make_checked_reader(tmp, hashes, "testpkg 1.0")
bad_hashes <- hashes
bad_hashes[["include/b.stan"]] <- strrep("0", 64)
bad_reader <- make_checked_reader(tmp, bad_hashes, "testpkg 1.0")
expect_err(bad_reader("include/b.stan"), "does not match expected hash")
expect_err(reader("include/missing.stan"), "has no inst/stan/include/missing.stan")
expect_err(reader("include/c.stan"), "no recorded hash")

flat <- inline_stan_includes(reader, "flat.stan", recursive = FALSE)
stopifnot(identical(flat, c(
  "data {",
  "  // #include /include/missing.stan",
  "real g() { return 2; }",
  "}"
)))
expect_err(inline_stan_includes(reader, "main.stan", recursive = FALSE),
           "has nested includes")

rec <- inline_stan_includes(reader, "main.stan", recursive = TRUE)
stopifnot(identical(rec, c(
  "functions {",
  "real f() { return 1; }",
  "real g() { return 2; }",
  "}"
)))

plain_reader <- function(rel) readLines(file.path(tmp, rel), warn = FALSE)
expect_err(inline_stan_includes(plain_reader, "include/c.stan", recursive = TRUE),
           "cyclic #include")
unlink(tmp, recursive = TRUE)

# Representative tests/brms/*.stan files
brms_expected <- list(
  "tests/brms/brms_re_bern.stan" = list(
    N = 0, Y = 1, K = 0, X = 2, Kc = 0,
    N_1 = 0, M_1 = 0, J_1 = 1, Z_1_1 = 1, prior_only = 0),
  "tests/brms/brms_mono.stan" = list(
    N = 0, Y = 1, Ksp = 0, Imo = 0, Jmo = 1,
    Xmo_1 = 1, con_simo_1 = 1, prior_only = 0),
  "tests/brms/brms_t2_by.stan" = list(
    N = 0, Y = 1, Ks = 0, Xs = 2, nb_1 = 0, knots_1 = 1,
    Zs_1_1 = 2, Zs_1_2 = 2, Zs_1_3 = 2,
    nb_2 = 0, knots_2 = 1, Zs_2_1 = 2, Zs_2_2 = 2, Zs_2_3 = 2,
    prior_only = 0),
  "tests/brms/brms_gp_by_approx.stan" = list(
    N = 0, Y = 1, Kgp_1 = 0, Dgp_1 = 0, NBgp_1 = 0, Ngp_1 = 1,
    Igp_1_1 = 1, Cgp_1_1 = 1, Igp_1_2 = 1, Cgp_1_2 = 1,
    Nsubgp_1 = 1, Jgp_1_1 = 1, Jgp_1_2 = 1,
    Xgp_1_1 = 2, slambda_1_1 = 2, Xgp_1_2 = 2, slambda_1_2 = 2,
    prior_only = 0)
)
for (path in names(brms_expected)) {
  code <- paste(readLines(path, warn = FALSE), collapse = "\n")
  got <- decl_ndim(code)
  exp <- brms_expected[[path]]
  if (!identical(got, exp)) {
    stop("decl_ndim mismatch for ", path, "\n  got: ",
         paste(names(got), got, sep = "=", collapse = ", "),
         "\n  exp: ", paste(names(exp), exp, sep = "=", collapse = ", "))
  }
}

cat("Stan JSON: constrained scalars, length-one vectors, arrays, matrices, lists, conditional sizes, non-finite values, sha256/checked-reader/includes, and brms decl_ndim pass.\n")
