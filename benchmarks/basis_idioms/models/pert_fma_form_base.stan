data {
  int<lower=1> N;
  int<lower=1, upper=N> lo;
  int<lower=lo, upper=N> hi;
  vector[N] c;
}
parameters {
  vector[N] a;
  vector[N] b;
}
model {
  real acc = 0.0;
  for (i in lo : hi) {
    acc += a[i] + b[i] * c[i];
  }
  target += acc - 0.5 * (dot_self(a) + dot_self(b));
}
