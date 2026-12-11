// lognormal_lccdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  // Straight-line log(Phi(z)) with a single erfc and a single log:
  // asymptotic series for z < -25, log(0.5*erfc(-z/sqrt(2))) for -25 <= z <= 0,
  // and log1p(-0.5*erfc(z/sqrt(2))) for z > 0.
  real log_Phi_std(real z) {
    real inv_sqrt2 = 0.707106781186547524400844362104849039;
    real is_lo = z < -25.0 ? 1.0 : 0.0;
    real is_hi = z > 0.0 ? 1.0 : 0.0;
    real za = is_lo != 0.0 ? z : -25.0;
    real inv_z = inv(za);
    real inv_z2 = square(inv_z);
    real s = 1.0 + inv_z2 * (-1.0 + inv_z2 * (3.0 + inv_z2 * (-15.0 + inv_z2 * (105.0
             + inv_z2 * (-945.0 + inv_z2 * (10395.0 - 135135.0 * inv_z2))))));
    real asymp_arg = -s * inv_z;
    real zc = is_lo != 0.0 ? -25.0 : z;
    real neg_zc = -zc;
    real z_abs = is_hi != 0.0 ? zc : neg_zc;
    real e = 0.5 * erfc(z_abs * inv_sqrt2);
    real e_mid = is_hi != 0.0 ? 1.0 : e;
    real log_arg = is_lo != 0.0 ? asymp_arg : e_mid;
    real log_v = log(log_arg);
    real asymp = -0.5 * square(za) - 0.91893853320467274178032973640561764 + log_v;
    real hi = log1p(-e);
    real lo_or_mid = is_lo != 0.0 ? asymp : log_v;
    return is_hi != 0.0 ? hi : lo_or_mid;
  }
  void lognormal_lccdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("lognormal_lccdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("lognormal_lccdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void lognormal_lccdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("lognormal_lccdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("lognormal_lccdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void lognormal_lccdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("lognormal_lccdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("lognormal_lccdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real lognormal_lccdf_support(real y, real mu, real sigma) {
    if (is_inf(y)) return negative_infinity();
    return 0.0;
  }
  real lognormal_lccdf_t1(real y, real mu, real sigma) {
    real ys = y == 0.0 ? 1.0 : y;
    real lp = log_Phi_std((mu - log(ys)) / sigma);
    return y == 0.0 ? 0.0 : lp;
  }
}
