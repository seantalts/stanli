# These need a runtime. Point STANLI_RUNTIME at a build (with stanli-compile
# beside it if that build does not embed the compiler) to run them; they skip
# otherwise, so R CMD check passes on a machine with neither.
# STANLI_REQUIRE_RUNTIME=1 makes a missing runtime a failure, for CI jobs
# where one was installed on purpose.
skip_without_runtime <- function(available = stanli_available()) {
  if (available) return(invisible())
  if (identical(Sys.getenv("STANLI_REQUIRE_RUNTIME"), "1"))
    stop("STANLI_REQUIRE_RUNTIME=1 but no stanli runtime is installed")
  skip("no stanli runtime installed")
}

# A build that ships its runtime in inst/runtime/ always loads that one, so
# tests that install into or read from the user cache do not apply to it.
skip_if_runtime_bundled <- function(
    bundled = nzchar(system.file("runtime", stanli:::runtime_filename(),
                                 package = "stanli"))) {
  skip_if(bundled, "this build bundles its runtime, so the user cache is unused")
}

# STANLI_REQUIRE_NUTPIER=1 does the same for nutpieR.
skip_without_nutpie <- function(
    installed = requireNamespace("nutpieR", quietly = TRUE)) {
  if (!installed) {
    if (identical(Sys.getenv("STANLI_REQUIRE_NUTPIER"), "1"))
      stop("STANLI_REQUIRE_NUTPIER=1 but nutpieR cannot be loaded")
    skip("nutpieR cannot be loaded")
  }
  skip_without_runtime()
  if (identical(stanli_runtime_info()$mode, "builtin")) {
    if (identical(Sys.getenv("STANLI_REQUIRE_NUTPIER"), "1"))
      stop("STANLI_REQUIRE_NUTPIER=1 but this session uses the built-in ",
           "runtime, which nutpieR cannot load")
    skip("nutpieR needs a runtime library file, not the built-in runtime")
  }
}

subprocess_available <- function(os = R.version$os, bin = R.home("bin")) {
  !grepl("emscripten", os, fixed = TRUE) && dir.exists(bin)
}

skip_if_no_subprocess <- function(...) {
  if (!subprocess_available(...)) skip("cannot start a subprocess here")
}

skip_without_threads <- function() {
  if (!stanli_thread_safe()) skip("runtime built without threads")
}

es_model <- function() {
  code <- "
    data { int<lower=0> J; array[J] real y; array[J] real<lower=0> sigma; }
    parameters { real mu; real<lower=0> tau; vector[J] theta_tilde; }
    transformed parameters { vector[J] theta = mu + tau * theta_tilde; }
    model {
      mu ~ normal(0, 5); tau ~ cauchy(0, 5);
      theta_tilde ~ std_normal(); y ~ normal(theta, sigma);
    }"
  stanli_model(code = code, data = list(
    J = 8L, y = c(28, 8, -3, 7, -1, 1, 18, 12),
    sigma = c(15, 10, 16, 11, 9, 11, 10, 18)))
}

progress_model <- function() {
  stanli_model(code = "
    parameters { real x; }
    model { x ~ normal(0, 1); }")
}


log_lik_model <- function(prior_sd = 1) {
  stanli_model(code = "
    data { int N; vector[N] y; real prior_sd; }
    parameters { real mu; }
    model { mu ~ normal(0, prior_sd); y ~ normal(mu, 1); }
    generated quantities {
      vector[N] log_lik;
      vector[N] alternate;
      vector[N] y_rep;
      real log_likelihood = 42;
      real scalar_ll = normal_lpdf(y[1] | mu, 1);
      for (n in 1:N) {
        log_lik[n] = normal_lpdf(y[n] | mu, 1);
        alternate[n] = log_lik[n];
        y_rep[n] = normal_rng(mu, 1);
      }
    }", data = list(N = 12L, y = seq(-1, 1, length.out = 12),
                     prior_sd = prior_sd))
}

# log|det dq/dz| of a model's whitening arrays, worked out here rather than
# read from the runtime: q = q_hat + P' L^-T C^-T z, with C = diag(c) plus a
# strictly lower part, so it is -(sum(log|diag(L)|) + sum(log|c|)). Each
# column of L starts with its diagonal entry.
whitening_log_det <- function(w) {
  n <- length(w$q_hat)
  diagonal <- w$values[w$col_ptr[seq_len(n)] + 1]
  -(sum(log(abs(diagonal))) +
      if (is.null(w$lowrank)) 0 else sum(log(abs(w$lowrank$c))))
}
