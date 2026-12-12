// CmdStan skips a `jacobian +=` statement without evaluating it when the
// Jacobian is off, so this model rejects every point with it and none
// without it, where sigma's optimum is (3 - 1) / 2 = 1.
functions {
  real boom(real y) {
    if (y > 0) reject("the Jacobian term was evaluated");
    return y;
  }
}
parameters {
  real<lower=0> sigma;
}
transformed parameters {
  jacobian += boom(sigma);
}
model {
  sigma ~ gamma(3, 2);
}
