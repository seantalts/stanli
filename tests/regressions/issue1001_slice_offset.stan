data {
  int<lower=1> n;
  array[n] int<lower=0, upper=1> obs;
}
parameters {
  vector[8] z;
}
model {
  vector[4] mu = z[1:4];
  int idx = 0;
  for (i in 1:n) {
    if (obs[i] == 1) idx += 1;
  }
  target += sum(mu[2:] + z[idx + 1:idx + n]);
}
