// Without the Jacobian, the optimum is the mode of the Dirichlet density:
// (alpha - 1) / (sum(alpha) - 3) = (1, 2, 3) / 6.
parameters {
  simplex[3] theta;
}
model {
  theta ~ dirichlet([2, 3, 4]');
}
