// Free-knot B-spline regression calling recursive Cox-de Boor basis
// evaluation in transformed parameters so knot positions are active parameters.
functions {
  vector build_b_spline(vector t, vector ext_knots, int ind, int order) {
    int n = num_elements(t);
    vector[n] b_spline;
    vector[n] w1 = rep_vector(0.0, n);
    vector[n] w2 = rep_vector(0.0, n);
    if (order == 1) {
      for (i in 1:n) {
        b_spline[i] = (ext_knots[ind] <= t[i]) && (t[i] < ext_knots[ind + 1]);
      }
    } else {
      if (ext_knots[ind] != ext_knots[ind + order - 1]) {
        w1 = (t - ext_knots[ind]) / (ext_knots[ind + order - 1] - ext_knots[ind]);
      }
      if (ext_knots[ind + 1] != ext_knots[ind + order]) {
        w2 = 1.0
             - (t - ext_knots[ind + 1])
               / (ext_knots[ind + order] - ext_knots[ind + 1]);
      }
      b_spline = w1 .* build_b_spline(t, ext_knots, ind, order - 1)
                 + w2 .* build_b_spline(t, ext_knots, ind + 1, order - 1);
    }
    return b_spline;
  }
}
data {
  int<lower=1> N;
  int<lower=1> K_int;
  int<lower=1> spline_degree;
  vector[N] X;
  vector[N] Y;
  real x_min;
  real x_max;
}
transformed data {
  int num_knots = K_int + 2;
  int num_basis = num_knots + spline_degree - 1;
  real span = x_max - x_min;
}
parameters {
  simplex[K_int + 1] knot_gaps;
  vector[num_basis] a;
  real<lower=0> sigma;
}
transformed parameters {
  vector[num_knots] knots;
  knots[1] = x_min;
  for (k in 1:K_int) {
    knots[k + 1] = knots[k] + span * knot_gaps[k];
  }
  knots[num_knots] = x_max;

  vector[2 * spline_degree + num_knots] ext_knots = append_row(
      append_row(rep_vector(x_min, spline_degree), knots),
      rep_vector(x_max, spline_degree));
  matrix[N, num_basis] B;
  for (ind in 1:num_basis) {
    B[:, ind] = build_b_spline(X, ext_knots, ind, spline_degree + 1);
  }
  B[N, num_basis] = 1.0;

  vector[N] Y_hat = B * a;
}
model {
  knot_gaps ~ dirichlet(rep_vector(10.0, K_int + 1));
  a ~ normal(0, 2);
  sigma ~ exponential(1);
  Y ~ normal(Y_hat, sigma);
}
