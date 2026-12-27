functions {
  vector exp_root(vector x, vector theta, array[] real x_r, array[] int x_i) {
    vector[1] f;
    f[1] = exp(x[1]) - exp(theta[1]);
    return f;
  }
}
data {
  real y;
}
transformed data {
  array[0] real x_r;
  array[0] int x_i;
}
parameters {
  real a;
}
model {
  vector[1] root = algebra_solver_newton(exp_root, [0.0]', [a]', x_r, x_i);
  y ~ normal(root[1], 1.0);
  a ~ std_normal();
}
