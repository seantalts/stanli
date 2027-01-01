// Stationary 1D circulant Gaussian process regression evaluated via
// parameter-dependent complex fft and inv_fft with reverse-mode AD.
data {
  int<lower=2> T;
  int<lower=1> P;
  matrix[T, P] X;
  vector[T] y;
  vector[T] dist;
}
parameters {
  real alpha;
  vector[P] beta;
  real<lower=0> gp_alpha;
  real<lower=0> gp_rho;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 2);
  beta ~ normal(0, 1);
  gp_alpha ~ normal(0, 1.5);
  gp_rho ~ inv_gamma(4, 2);
  sigma ~ exponential(1);

  vector[T] k = square(gp_alpha) * exp(-2.0 * square(sin(pi() * dist / T) / gp_rho));
  k[1] += square(sigma) + 1e-4;
  vector[T] psd = get_real(fft(to_complex(k, 0.0)));
  vector[T] r = y - alpha - X * beta;
  complex_vector[T] r_hat = fft(to_complex(r, 0.0));
  complex_vector[T] r_white = inv_fft(r_hat ./ to_complex(sqrt(psd), 0.0));
  real quad = dot_self(get_real(r_white));
  target += -0.5 * (sum(log(psd)) + T * quad);
}
