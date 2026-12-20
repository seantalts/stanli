// y-side of a GLM as a parameter: call normal_id_glm_lupdf directly so the
// test exercises a parameter outcome under shipping O1 without relying on
// partial evaluation rewriting theta ~ normal(x * b, 1).
data {
  int N;
  int K;
  matrix[N, K] x;
}
parameters {
  vector[N] theta;
  vector[K] b;
}
model {
  target += normal_id_glm_lupdf(theta | x, 0, b, 1);
}
