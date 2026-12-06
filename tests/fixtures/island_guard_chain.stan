// Argument checks before a branchy density. The two guards and the final
// `if` compile to one island (lower_stmt.cpp, guard-chain merge), because
// the final `if` also rejects in one arm: every statement then gets the
// same program passes alone and merged. test_island.cpp compares the merged
// island with the separate ones and with the var replay, bit for bit.
data {
  int<lower=1> N;
  vector[N] y;
  // Scales the result, so a test can seed it with 0.0 or -0.0.
  real c;
}
parameters {
  real a;
  real b;
}
model {
  // log1p throws for b > 10, before the reject.
  if (b <= 0 || log1p(9 - b) < -3) {
    reject("b out of range; found b = ", b);
  }
  if (a < -10 || a > 10) {
    reject("a out of range; found a = ", a);
  }
  if (a > 0) {
    if (a > 9.5) {
      reject("a too close to the edge; found a = ", a);
    }
    target += c * (sum(log1p(y * (a / b))) - N * log(b));
  } else {
    target += c * (-sum(y) / b * a);
  }
}
