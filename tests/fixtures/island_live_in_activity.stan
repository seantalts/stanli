// Statement and ternary islands whose live-ins mix data and parameters.
// test_island.cpp checks that lowering marks a live-in active only when a
// parameter reaches it, and that the gradient is the same, bit for bit, as
// with every live-in active.
data {
  int<lower=1> N;
  vector[N] y;
  vector[N] z;
  vector[N] w;
  vector[N] u;
  vector[N] v;
  real ymin;
}
parameters {
  real ls;
  real k;
  real mu;
}
model {
  real sigma = exp(ls);
  real inv_k = inv(k);
  // A guard over data minus data, divided by a parameter. The data
  // expression stays inside the island, ahead of the reject.
  if (k < 0 && max(y - ymin) / sigma > -inv_k) {
    reject("guard: found k, sigma = ", k, sigma);
  }
  if (abs(k) > 1e-15) {
    target += -(1 + inv_k) * sum(log1p((y - ymin) * (k / sigma)))
              - N * log(sigma);
  } else {
    target += -sum(y - ymin) / sigma - N * log(sigma);
  }
  // A ternary whose arms mix data and a parameter; its value is a live-in
  // of the next island.
  real t = mu > 0 ? dot_product(z, y) : mu * z[1];
  if (t > sigma) {
    target += -0.5 * square(t - mu);
  } else {
    target += normal_lpdf(z | mu, sigma);
  }
  // A local that holds data at the first island and a parameter after it.
  real acc = ymin;
  for (n in 1 : 2) {
    if (mu > y[n]) {
      acc = acc * z[n];
    } else {
      acc = acc + mu;
    }
    target += -0.5 * square(acc);
  }
  // More live-ins than an op has inputs, so lowering packs the leading ones,
  // data and parameters together.
  if (sum(w * mu) < sigma) {
    target += sum(y * mu) + sum(z * k) + sum(w * sigma) + sum(u * mu)
              + sum(v * k) + mu * k * sigma;
  }
}
