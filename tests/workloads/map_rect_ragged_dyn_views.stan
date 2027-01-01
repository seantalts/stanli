// Variable-output map_rect shards (including empty shards), direct col()/row()
// slicing on dynamic views, tuple .2 component consumption, and Poisson-binomial
// endpoint observations (y == 0 and y == n).
functions {
  vector ragged_shard(vector phi, vector theta, array[] real xr,
                      array[] int xi) {
    int out_len = xi[1];
    vector[out_len] r;
    for (j in 1:out_len) {
      r[j] = phi[1] + theta[1] * xr[j];
    }
    return r;
  }

  tuple(real, vector) score_pair(vector x, real scale) {
    real lp = -0.5 * dot_self(x) / square(scale);
    vector[num_elements(x)] g = x / scale;
    return (lp, g);
  }
}
data {
  int<lower=1> S;
  int<lower=1> M_max;
  array[S, M_max] real x_r;
  array[S, 1] int x_i;
  int<lower=2> R;
  int<lower=2> C;
  matrix[R, C] M_dyn;
  int<lower=1> K_col;
  int<lower=1> N_pb;
  int<lower=1> J_pb;
  array[N_pb] int<lower=0, upper=J_pb> y_pb;
  matrix[N_pb, J_pb] X_pb;
}
transformed data {
  int sum_out = 0;
  for (s in 1:S) {
    sum_out += x_i[s, 1];
  }
}
parameters {
  real mu;
  array[S] vector[1] theta;
  real<lower=0.2, upper=3.0> scale_t;
  vector[C] b_row;
  vector[R] b_col;
  real a_pb;
  real<lower=-2.0, upper=2.0> b_pb;
}
model {
  mu ~ normal(0, 1);
  scale_t ~ lognormal(0, 0.4);
  b_row ~ std_normal();
  b_col ~ std_normal();
  a_pb ~ normal(0, 1);
  b_pb ~ normal(0, 1);
  for (s in 1:S) {
    theta[s] ~ std_normal();
  }

  // Variable-output map_rect including zero-length shards.
  vector[sum_out] packed = map_rect(ragged_shard, [mu]', theta, x_r, x_i);
  int pos = 1;
  for (s in 1:S) {
    int L = x_i[s, 1];
    if (L > 0) {
      target += -0.5 * dot_self(segment(packed, pos, L));
      pos += L;
    }
  }

  // Direct col() and row() slicing on a dynamic-slice matrix.
  matrix[R, K_col] sub = M_dyn[1:R, 1:K_col];
  for (j in 1:K_col) {
    target += -0.25 * dot_self(col(sub, j) - b_col);
  }
  for (i in 1:R) {
    target += -0.25 * dot_self(row(M_dyn, i)' - b_row);
  }

  // Tuple UDF consuming BOTH .1 and .2 components.
  tuple(real, vector[C]) sp = score_pair(b_row, scale_t);
  target += sp.1 - 0.1 * dot_self(sp.2);

  // Poisson-binomial including y == 0 and y == J_pb endpoint observations.
  for (n in 1:N_pb) {
    vector[J_pb] p = inv_logit(a_pb + b_pb * X_pb[n]');
    target += poisson_binomial_lpmf(y_pb[n] | p);
  }
}
