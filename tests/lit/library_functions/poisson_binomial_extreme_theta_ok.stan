// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
transformed data {
  vector[2] t_tiny = [1e-20, 1e-20]';
  vector[2] t_hi = [1.0 - 1e-12, 1.0 - 1e-12]';
  vector[2] t_lo_bdy = [1e-3, 1e-3]';
  vector[2] t_hi_bdy = [0.999, 0.999]';
  vector[3] t_mid_lo = [0.005, 0.005, 0.005]';
  vector[10] t_1e4 = rep_vector(1e-4, 10);
  vector[20] t_999 = rep_vector(0.999, 20);
  array[2] int y02 = {0, 2};
  array[2] int y01 = {0, 1};
  array[2] int y56 = {5, 6};
  array[2] int y05 = {0, 5};
  array[2] int y1019 = {10, 19};

  // Very small theta must fall back to log-space DP (1.0 - theta rounds to 1).
  if (abs(poisson_binomial_lpmf(2 | t_tiny) - (-92.10340371976183)) > 1e-12)
    reject("tiny lpmf scalar");
  if (abs(poisson_binomial_lpmf(y02 | t_tiny) - (-92.10340371976183)) > 1e-12)
    reject("tiny lpmf array");
  if (abs(poisson_binomial_lcdf(0 | t_tiny) - (-2e-20)) > 1e-32)
    reject("tiny lcdf scalar");
  if (abs(poisson_binomial_lcdf(y01 | t_tiny) - (-2e-20)) > 1e-32)
    reject("tiny lcdf array");
  if (abs(poisson_binomial_lccdf(0 | t_tiny) - (-45.35855467932097)) > 1e-11)
    reject("tiny lccdf scalar");
  if (abs(poisson_binomial_lccdf(y01 | t_tiny) - (-137.4619583990828)) > 1e-11)
    reject("tiny lccdf array");

  // Very large theta near 1 must also fall back to log-space DP.
  if (abs(poisson_binomial_lpmf(0 | t_hi) - (-55.26208647578672)) > 1e-11)
    reject("hi lpmf scalar");
  if (abs(poisson_binomial_lpmf(y02 | t_hi) - (-55.26208647578871)) > 1e-11)
    reject("hi lpmf array");
  if (abs(poisson_binomial_lcdf(0 | t_hi) - (-55.26208647578672)) > 1e-11)
    reject("hi lcdf scalar");
  if (abs(poisson_binomial_lccdf(1 | t_hi) - (-1.999955756560759e-12)) > 1e-24)
    reject("hi lccdf scalar");
  if (abs(poisson_binomial_lccdf(y01 | t_hi) - (-1.99995575656176e-12)) > 1e-24)
    reject("hi lccdf array");

  // Mean-based tail split: right tail in log-space (1e-4, mu = 0.001) and
  // left tail in linear-space (0.999, mu = 19.98).
  if (abs(poisson_binomial_lccdf(5 | t_1e4) - (-49.91527757205867)) > 1e-11)
    reject("1e-4 lccdf scalar");
  if (abs(poisson_binomial_lccdf(y56 | t_1e4) - (-109.6004309442303)) > 1e-11)
    reject("1e-4 lccdf array");
  if (abs(poisson_binomial_lcdf(5 | t_1e4) - (-2.0992800944944e-22)) > 1e-33)
    reject("1e-4 lcdf scalar");
  if (abs(poisson_binomial_lcdf(y05 | t_1e4) - (-0.001000050003333583)) > 1e-14)
    reject("1e-4 lcdf array");
  if (abs(poisson_binomial_lccdf(10 | t_999) - (-1.830833113232824e-25)) >
      1e-36)
    reject("0.999 lccdf scalar");
  if (abs(poisson_binomial_lccdf(y1019 | t_999) - (-0.02001000667167067)) >
      1e-14)
    reject("0.999 lccdf array");
  if (abs(poisson_binomial_lcdf(10 | t_999) - (-56.95985620846139)) > 1e-11)
    reject("0.999 lcdf scalar");
  if (abs(poisson_binomial_lcdf(y1019 | t_999) - (-60.88136732547399)) > 1e-11)
    reject("0.999 lcdf array");

  // Linear-safe boundaries (1e-3 and 0.999) and upper-tail CCDF (cdf > 0.5).
  if (abs(poisson_binomial_lpmf(2 | t_lo_bdy) - (-13.81551055796427)) > 1e-12)
    reject("lo bdy lpmf scalar");
  if (abs(poisson_binomial_lccdf(0 | t_lo_bdy) - (-6.215108223463874)) > 1e-12)
    reject("lo bdy lccdf scalar");
  if (abs(poisson_binomial_lccdf(y01 | t_lo_bdy) - (-20.03061878142815)) > 1e-12)
    reject("lo bdy lccdf array");
  if (abs(poisson_binomial_lpmf(0 | t_hi_bdy) - (-13.81551055796427)) > 1e-12)
    reject("hi bdy lpmf scalar");
  if (abs(poisson_binomial_lccdf(1 | t_hi_bdy) - (-0.002001000667167067)) > 1e-14)
    reject("hi bdy lccdf scalar");
  if (abs(poisson_binomial_lccdf(y01 | t_mid_lo) - (-13.70607059022264)) > 1e-12)
    reject("mid lo lccdf array");
}
parameters {
  real u;
}
model {
  // Autodiff paths at exact extreme values (lit evaluates at u = 0.1).
  real d = u - 0.1;
  vector[2] pt_tiny = [1e-20 + d, 1e-20]';
  vector[2] pt_hi = [(1.0 - 1e-12) + d, 1.0 - 1e-12]';
  vector[2] pt_lo_bdy = [1e-3 + d, 1e-3]';
  vector[2] pt_hi_bdy = [0.999 + d, 0.999]';
  vector[3] pt_mid_lo = [0.005 + d, 0.005, 0.005]';
  vector[10] pt_1e4 = rep_vector(1e-4 + d, 10);
  vector[20] pt_999 = rep_vector(0.999 + d, 20);
  array[2] int py02 = {0, 2};
  array[2] int py01 = {0, 1};
  array[2] int py56 = {5, 6};
  array[2] int py05 = {0, 5};
  array[2] int py1019 = {10, 19};
  target += poisson_binomial_lpmf(2 | pt_tiny);
  target += poisson_binomial_lpmf(py02 | pt_tiny);
  target += poisson_binomial_lcdf(0 | pt_tiny);
  target += poisson_binomial_lcdf(py01 | pt_tiny);
  target += poisson_binomial_lccdf(0 | pt_tiny);
  target += poisson_binomial_lccdf(py01 | pt_tiny);
  target += poisson_binomial_lpmf(0 | pt_hi);
  target += poisson_binomial_lpmf(py02 | pt_hi);
  target += poisson_binomial_lcdf(0 | pt_hi);
  target += poisson_binomial_lccdf(1 | pt_hi);
  target += poisson_binomial_lccdf(py01 | pt_hi);
  target += poisson_binomial_lccdf(5 | pt_1e4);
  target += poisson_binomial_lccdf(py56 | pt_1e4);
  target += poisson_binomial_lcdf(5 | pt_1e4);
  target += poisson_binomial_lcdf(py05 | pt_1e4);
  target += poisson_binomial_lccdf(10 | pt_999);
  target += poisson_binomial_lccdf(py1019 | pt_999);
  target += poisson_binomial_lcdf(10 | pt_999);
  target += poisson_binomial_lcdf(py1019 | pt_999);
  target += poisson_binomial_lpmf(2 | pt_lo_bdy);
  target += poisson_binomial_lccdf(0 | pt_lo_bdy);
  target += poisson_binomial_lccdf(py01 | pt_lo_bdy);
  target += poisson_binomial_lpmf(0 | pt_hi_bdy);
  target += poisson_binomial_lccdf(1 | pt_hi_bdy);
  target += poisson_binomial_lccdf(py01 | pt_mid_lo);
}
