// Out-of-line wrappers for cold Boost Math-backed scalar functions so headers
// such as optable.hpp and adjoint_rules.hpp (and heavy unity bundles such as
// unity_mir.cpp and unity_registries.cpp) do not pull Boost Math's special
// function header graphs into dozens of translation units.
#include <stanli/optable.hpp>

#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/choose.hpp>
#include <stan/math/prim/fun/inv_erfc.hpp>
#include <stan/math/prim/fun/lambert_w.hpp>
#include <stan/math/prim/fun/log_modified_bessel_first_kind.hpp>

namespace stanli {

double cold_inv_erfc(double x) { return stan::math::inv_erfc(x); }
double cold_lambert_w0(double x) { return stan::math::lambert_w0(x); }
double cold_lambert_wm1(double x) { return stan::math::lambert_wm1(x); }
double cold_log_modified_bessel_first_kind(double v, double z) {
  return stan::math::log_modified_bessel_first_kind(v, z);
}
int cold_choose(int n, int k) { return stan::math::choose(n, k); }
double cold_binomial_coefficient_log(double n, double k) {
  return stan::math::binomial_coefficient_log(n, k);
}

}  // namespace stanli
