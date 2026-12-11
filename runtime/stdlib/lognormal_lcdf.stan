// lognormal_lcdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  // Straight-line log(Phi(z)) with a single erfc and a single log:
  // asymptotic series for z < -25, log(0.5*erfc(-z/sqrt(2))) for -25 <= z <= 0,
  // and log1p(-0.5*erfc(z/sqrt(2))) for z > 0.
  real log_Phi_std(real z) {
    real inv_sqrt2 = 0.707106781186547524400844362104849039;
    real is_lo = z < -25.0 ? 1.0 : 0.0;
    real is_le0 = z <= 0.0 ? 1.0 : 0.0;
    real za = is_lo != 0.0 ? z : -25.0;
    real inv_z = inv(za);
    real inv_z2 = square(inv_z);
    real s = 1.0 + inv_z2 * (-1.0 + inv_z2 * (3.0 + inv_z2 * (-15.0 + inv_z2 * (105.0
             + inv_z2 * (-945.0 + inv_z2 * (10395.0 - 135135.0 * inv_z2))))));
    real asymp_arg = -s * inv_z;
    real zc = is_lo != 0.0 ? -25.0 : z;
    real neg_zc = -zc;
    real z_abs = is_le0 != 0.0 ? neg_zc : zc;
    real e = 0.5 * erfc(z_abs * inv_sqrt2);
    real e_mid = is_le0 != 0.0 ? e : 1.0;
    real log_arg = is_lo != 0.0 ? asymp_arg : e_mid;
    real log_v = log(log_arg);
    real asymp = -0.5 * square(za) - 0.91893853320467274178032973640561764 + log_v;
    real hi = log1p(-e);
    real lo_or_mid = is_lo != 0.0 ? asymp : log_v;
    return is_le0 != 0.0 ? lo_or_mid : hi;
  }
  void lognormal_lcdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("lognormal_lcdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("lognormal_lcdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void lognormal_lcdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("lognormal_lcdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("lognormal_lcdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void lognormal_lcdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("lognormal_lcdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("lognormal_lcdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real lognormal_lcdf_support(real y, real mu, real sigma) {
    if (y == 0.0) return negative_infinity();
    return 0.0;
  }
  real lognormal_lcdf_t1(real y, real mu, real sigma) {
    real y_inf = abs(y) == positive_infinity() ? 1.0 : 0.0;
    real ys = y_inf != 0.0 ? 1.0 : y;
    real lp = log_Phi_std((log(ys) - mu) / sigma);
    return y_inf != 0.0 ? 0.0 : lp;
  }
}
