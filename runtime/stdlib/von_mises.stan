// von_mises_lpdf(y | mu, kappa), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void von_mises_check1(real y, int idx) {
    if (is_inf(y) || is_nan(y)) {
      if (idx > 0)
        reject("von_mises_lpdf: Random variable[", idx, "] is ", y,
               ", but must be finite!");
      reject("von_mises_lpdf: Random variable is ", y,
             ", but must be finite!");
    }
  }
  void von_mises_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("von_mises_lpdf: Location parameter[", idx, "] is ", mu,
               ", but must be finite!");
      reject("von_mises_lpdf: Location parameter is ", mu,
             ", but must be finite!");
    }
  }
  void von_mises_check3(real kappa, int idx) {
    if (!(kappa >= 0)) {
      if (idx > 0)
        reject("von_mises_lpdf: Scale parameter[", idx, "] is ", kappa,
               ", but must be nonnegative!");
      reject("von_mises_lpdf: Scale parameter is ", kappa,
             ", but must be nonnegative!");
    }
  }
  void von_mises_check4(real kappa, int idx) {
    if (is_inf(kappa) || is_nan(kappa)) {
      if (idx > 0)
        reject("von_mises_lpdf: Scale parameter[", idx, "] is ", kappa,
               ", but must be finite!");
      reject("von_mises_lpdf: Scale parameter is ", kappa,
             ", but must be finite!");
    }
  }
  real von_mises_t1(real y, real mu, real kappa) {
    return kappa * cos(mu - y);
  }
  real von_mises_t2() {
    return -1.837877066409345483560659472811235279723;  // -log(2 * pi)
  }
  real von_mises_t3(real kappa) {
    return -log_modified_bessel_first_kind(0, kappa);
  }
}
