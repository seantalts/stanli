// tests/test_points_flag.py: one --points run must print, for every point,
// what --point prints alone. Point 0 (x = 0.1), 3 and 4 are rejected,
// point 1 (x = -0.04) has lp = log(0) = -inf, and point 2 (x = 0) is
// finite. The draw checks that each point restarts the RNG stream, and
// the print in transformed data runs once, before any point.
transformed data {
  print("transformed data runs once");
}
parameters {
  real x;
}
model {
  if (x > 0.05) reject("x is above 0.05; found x = ", x);
  target += log(x + 0.04);
}
generated quantities {
  real y = normal_rng(x, 1);
}
