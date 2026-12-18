parameters {
  matrix[5, 2] m;
}
model {
  to_vector(m) ~ normal(0, 1);
}
generated quantities {
  // min scans the materialized transpose in column-major order, keeping
  // the first minimum; a NaN element gives NaN.
  real transpose_min = min(m');
}
