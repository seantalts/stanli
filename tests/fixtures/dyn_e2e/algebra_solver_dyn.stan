functions {
  vector sys(vector y, vector theta, data array[] real x_r, data array[] int x_i) {
    int k = x_i[1];
    vector[k] r;
    for (i in 1:k) r[i] = y[i] * y[i] - (theta[i] + x_r[1]);
    return r;
  }
}
data { int K; vector[K] y_guess; array[1] real x_r; array[1] int x_i; }
parameters { vector[K] theta; }
model {
  vector[K] sol = algebra_solver_newton(sys, y_guess, theta, x_r, x_i);
  target += sum(sol) - 0.5 * dot_self(theta);
}
