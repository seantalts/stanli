// Source: spinkney/helpful_stan_functions (examples/copula/stan/gumbel_copula_example.stan
//   + functions/copula/gumbel_copula.stanfunctions)
// URL: https://github.com/spinkney/helpful_stan_functions
// License: BSD-3-Clause (Copyright (c) 2021, Sean Pinkney; gumbel_copula_lpdf by Ben Goodrich)
// #include inlined verbatim; updated call site to gumbel_copula_lpdf(u | v, theta).
functions {
  /** @addtogroup gumbel Gumbel Copula Functions
*
* @include \copula\gumbel_copula.stanfunctions
* 
 * \ingroup copula
 *  @{ */

/** 
  * Gumbel Copula Log Density
  *
  * Archimedean family of Gumbel with parametric generator
  *  \f[
         \exp(-t^{1/\theta}), t \in [0, \infty] 
     \f]
  * with \f$\theta \in [1, \infty)\f$. The range of admissible Kendall’s tau, 
  * as well as that of the upper taildependence coefficient, is \f$[0,1)\f$. 
  * Note that this copula does not allow for lower tail dependence.
  *
  * https://cran.r-project.org/web/packages/copula/copula.pdf
  * "copula" R package in the copFamilies documentation accessed Feb. 5, 2021
  *
  * Copyright Ben Goodrich
  * https://groups.google.com/g/stan-users/c/hnUtkMYlLhQ/m/UZURBv2_AAAJ
  * Accessed Feb. 5, 2021 
  *
  * @param u Real number on (0,1], not checked but function will return NaN
  * @param v Real number on (0,1], not checked but function will return NaN
  * @param theta Real number >= 1, will throw otherwise
  * @param log density
  */
real gumbel_copula_lpdf(real u, real v, real theta) {
  real neg_log_u = -log(u);
  real log_neg_log_u = log(neg_log_u);
  real neg_log_v = -log(v);
  real log_neg_log_v = log(neg_log_v);
  real log_temp = log_sum_exp(theta * log_neg_log_u, theta * log_neg_log_v);
  real theta_m1 = theta - 1;
  
  if (theta < 1) 
    reject("theta must be >= 1");
  
  if (is_inf(theta)) {
    if (u == v) 
      return 0;
    else 
      return negative_infinity();
  }
  
  return theta_m1 * log_neg_log_u + theta_m1 * log_neg_log_v + neg_log_u + neg_log_v
         - exp(log_temp / theta)
         + log_sum_exp(2 * theta_m1 / -theta * log_temp,
                       log(theta_m1) + (1 - 2 * theta) / theta * log_temp);
}

/** @} */
}
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  array[2] real mu;
  array[2] real<lower=0> sigma;
  real<lower=0, upper=1> tau;
}
transformed parameters {
  real<lower=1> theta = 1 / (1 - tau);
}
model {
  target += lognormal_lpdf(x | mu[1], sigma[1]);
  target += lognormal_lpdf(y | mu[2], sigma[2]);
  
  for (n in 1:N)
    target += gumbel_copula_lpdf(lognormal_cdf(x[n] | mu[1], sigma[1]) |
                                 lognormal_cdf(y[n] | mu[2], sigma[2]), theta);
}
