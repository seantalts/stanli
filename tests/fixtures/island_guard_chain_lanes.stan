// A guard chain (lower_stmt.cpp, guard-chain merge) followed by a loop of
// densities that the partition fuses into lanes. test_island.cpp checks that
// the merge leaves every op outside the islands as it was and keeps the
// gradient bit for bit.
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  if (b > 100) {
    reject("b out of range; found b = ", b);
  }
  if (a < -10 || a > 10) {
    reject("a out of range; found a = ", a);
  }
  if (a > 0) {
    if (a > 9.5) {
      reject("a too close to the edge; found a = ", a);
    }
    target += log1p(a / b);
  } else {
    target += -a / b;
  }
  for (n in 1:N) {
    target += normal_lpdf(y[n] | a, b);
  }
}
