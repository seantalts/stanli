data {
  int<lower=2> K;
  array[K] int<lower=0> counts;
}
parameters {
  simplex[K] p;
}
model {
  counts ~ multinomial(p);
  p ~ dirichlet(rep_vector(1.5, K));
}
