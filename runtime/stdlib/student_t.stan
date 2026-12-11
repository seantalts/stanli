// student_t_lpdf(y | nu, mu, sigma), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS). Scalar (N == 1) calls inline into StanLIR;
// vector (N > 1) calls stay on the hand-fused kernel.
functions {
  void student_t_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("student_t_lpdf: Random variable[", idx, "] is ", y,
               ", but must be not nan!");
      reject("student_t_lpdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void student_t_check2(real nu, int idx) {
    if (!(nu > 0) || is_inf(nu)) {
      if (idx > 0)
        reject("student_t_lpdf: Degrees of freedom parameter[", idx, "] is ", nu,
               ", but must be positive finite!");
      reject("student_t_lpdf: Degrees of freedom parameter is ", nu, ", but must be positive finite!");
    }
  }
  void student_t_check3(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("student_t_lpdf: Location parameter[", idx, "] is ", mu,
               ", but must be finite!");
      reject("student_t_lpdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void student_t_check4(real sigma, int idx) {
    if (!(sigma > 0) || is_inf(sigma)) {
      if (idx > 0)
        reject("student_t_lpdf: Scale parameter[", idx, "] is ", sigma,
               ", but must be positive finite!");
      reject("student_t_lpdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real student_t_t1(real y, real nu, real mu, real sigma) {
    // Scale z by sqrt(nu) before squaring so subnormal nu cannot overflow
    // the division pullback before the square pullback multiplies by 0.
    real z = (y - mu) / sigma;
    real u = z / sqrt(nu);
    return -(0.5 * nu + 0.5) * log1p(square(u));
  }
  real student_t_t2() {
    return -0.572364942924700087071713675676529355824;  // -log(sqrt(pi))
  }
  real student_t_t3(real nu) {
    real half_nu = 0.5 * nu;
    return lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * log(nu);
  }
  real student_t_t4(real sigma) {
    return -log(sigma);
  }
}
