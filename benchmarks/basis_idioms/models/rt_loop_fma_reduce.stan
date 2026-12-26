data {
  int<lower=1> N;
  int<lower=1, upper=N> lo;
  int<lower=lo, upper=N> hi;
  vector[N] w;
}
parameters {
  vector[N] a;
  vector[N] b;
}
model {
  real acc = 0.0;
  for (i in lo : hi) {
    acc += w[i] * a[i] + a[i] * b[i];
  }
  target += acc - 0.5 * (dot_self(a) + dot_self(b));
}
