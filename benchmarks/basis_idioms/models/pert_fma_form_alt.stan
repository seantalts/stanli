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
    acc += fma(b[i], c[i], a[i]);
  }
  target += acc - 0.5 * (dot_self(a) + dot_self(b));
}
