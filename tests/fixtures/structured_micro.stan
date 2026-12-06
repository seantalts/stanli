// Scalar arithmetic in a retained loop: the frozen stream runs these calls
// as micro-ops (test_structured_loop's micro_* cases). `m` and `s` are loop
// invariant, and so is `w`, whose inputs are values of the loop rather than
// imports; `c` is a parameter that log1p rejects below -1. Only an ADD
// reads `q + r`, so that sum keeps its primal in a reused workspace cell.
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
  real a;
  real c;
}
model {
  // A value carried between trips keeps the loop out of OP_REGION_MAP, which
  // would add the target terms in another order.
  real carry = 0;
  for (n in 1:N) {
    real m = mu + a;
    real s = sigma * 1.5;
    real w = m * m - s;
    real z = (y[n] - w) / s;
    real q = square(z) - a * z;
    real r = sqrt(q * q + 1);
    real u = -r;
    if (z > 0) {
      target += log1p(u + 2 * r) - z * z;
    } else {
      target += -erfc(u / 3) + q;
    }
    target += log1p(c * r) * 0.01;
    real v = (q + r) + z;
    target += 0.001 * v;
    carry = 0.5 * carry + z;
  }
  target += 0.01 * carry;
}
