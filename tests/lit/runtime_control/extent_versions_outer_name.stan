// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// A local whose extent is a run-time conditional of two literals lowers once
// per extent, inside an If on it. The name that holds the extent is declared
// in an outer scope and read after the sized local's block closes, and the
// solver's times put both extents in play. The parts sum to k exactly for
// either extent, so the right-hand side stays continuous. Each check rejects
// when the value is wrong.
functions {
  vector rhs(real t, vector y, real k) {
    int n = t > 0.5 ? 2 : 1;
    real total = 0;
    {
      array[n] real scratch = rep_array(k / n, n);
      if (size(scratch) != n)
        reject("scratch has ", size(scratch), " elements, n is ", n);
      for (i in 1:n) total += scratch[i];
    }
    if (n != (t > 0.5 ? 2 : 1)) reject("n is ", n, " at t = ", t);
    if (total != k) reject("total is ", total, " with n = ", n);
    return -total * y;
  }
}
parameters {
  real<lower=0.5, upper=2> k;
}
transformed parameters {
  array[2] vector[1] y = ode_rk45(rhs, [1.0]', 0, {0.25, 1.0}, k);
}
model {
  k ~ normal(1, 0.5);
  y[2] ~ normal(0.5, 1);
}
generated quantities {
  array[2] vector[1] z = ode_rk45(rhs, [1.0]', 0, {0.25, 1.0}, k);
}
