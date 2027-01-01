// Rectangular 24x36 2D spectral Gaussian process Poisson regression via
// fft2 / inv_fft2 with non-centered white noise and reverse-mode AD.
data {
  int<lower=1> R;
  int<lower=1> C;
  array[R, C] int<lower=0> y;
  matrix[R, C] log_offset;
  matrix[R, C] x1;
  matrix[R, C] x2;
  matrix[R, C] omega2;
}
parameters {
  real intercept;
  real b1;
  real b2;
  real<lower=0.1, upper=3.0> alpha;
  real<lower=0.2, upper=3.0> rho;
  matrix[R, C] z;
}
model {
  intercept ~ normal(0, 1);
  b1 ~ normal(0, 1);
  b2 ~ normal(0, 1);
  alpha ~ normal(0.5, 0.5);
  rho ~ gamma(3, 3);
  to_vector(z) ~ std_normal();

  matrix[R, C] psd = square(alpha) * exp(-0.5 * square(rho) * omega2) + 1e-4;
  complex_matrix[R, C] spec = fft2(to_complex(z, 0.0))
                              .* to_complex(sqrt(psd), 0.0);
  matrix[R, C] field = get_real(inv_fft2(spec));
  matrix[R, C] eta = intercept + b1 * x1 + b2 * x2 + field + log_offset;
  for (r in 1:R) {
    y[r] ~ poisson_log(eta[r]);
  }
}
