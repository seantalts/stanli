data {
  int<lower=1> N;
  int<lower=1, upper=N> lo;
  int<lower=lo, upper=N> hi;
}
parameters {
  vector[N] x;
}
model {
  real s = 0.0;
  for (i in lo : hi) {
    s += exp(0.1 * x[i]);
  }
  target += -log(s);
  x ~ std_normal();
}
