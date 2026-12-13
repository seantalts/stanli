// Shard A of Stan standard-library elementary CDF/LCDF/LCCDF kernels.
#include "densities_impl.hpp"
#include "stdlib_density.hpp"

namespace stanli {
namespace stdlib {

#include "../stdlib/gen/exponential_cdf.inc"
#include "../stdlib/gen/exponential_lccdf.inc"
#include "../stdlib/gen/exponential_lcdf.inc"
#include "../stdlib/gen/logistic_cdf.inc"
#include "../stdlib/gen/logistic_lccdf.inc"
#include "../stdlib/gen/logistic_lcdf.inc"
#include "../stdlib/gen/lognormal_cdf.inc"
#include "../stdlib/gen/lognormal_lccdf.inc"
#include "../stdlib/gen/lognormal_lcdf.inc"
#include "../stdlib/gen/exp_mod_normal_cdf.inc"
#include "../stdlib/gen/exp_mod_normal_lccdf.inc"
#include "../stdlib/gen/exp_mod_normal_lcdf.inc"
#include "../stdlib/gen/normal_cdf.inc"
#include "../stdlib/gen/normal_lccdf.inc"
#include "../stdlib/gen/normal_lcdf.inc"
#include "../stdlib/gen/pareto_type_2_cdf.inc"
#include "../stdlib/gen/pareto_type_2_lccdf.inc"
#include "../stdlib/gen/pareto_type_2_lcdf.inc"
#include "../stdlib/gen/std_normal_cdf.inc"
#include "../stdlib/gen/std_normal_lccdf.inc"
#include "../stdlib/gen/std_normal_lcdf.inc"
#include "../stdlib/gen/weibull_cdf.inc"
#include "../stdlib/gen/weibull_lccdf.inc"
#include "../stdlib/gen/weibull_lcdf.inc"

#define STANLI_CHECK_STDLIB_CDF(code, fn, n) \
  static_assert(fn##_family::kArgs == n);
STANLI_STDLIB_CDF_LIST_A(STANLI_CHECK_STDLIB_CDF)
#undef STANLI_CHECK_STDLIB_CDF

}  // namespace stdlib

void register_stdlib_cdf_a_kernels() {
#define STANLI_REGISTER_STDLIB_CDF(code, fn, n)                                \
  register_kernel(                                                             \
      code,                                                                    \
      with_cached_micro(Kernel{stdlib::density_fwd<stdlib::fn##_family>,       \
                               dens::density_bwd<n>, dens::density_scratch<n>, \
                               nullptr, backward_reads_none},                  \
                        dens::density_micro<n>));
  STANLI_STDLIB_CDF_LIST_A(STANLI_REGISTER_STDLIB_CDF)
#undef STANLI_REGISTER_STDLIB_CDF
}

void stdlib_std_normal_lcdf(const double* x, int64_t n, double* val,
                            double* deriv) {
  using F = stdlib::std_normal_lcdf_family;
  const unsigned v = F::variant(1u << F::kArgs, 0u);
  for (int64_t k = 0; k < n; ++k) {
    if (!deriv) {
      val[k] = F::element<false>(v, x + k, nullptr, nullptr, 1u);
      continue;
    }
    deriv[k] = 0.0;
    val[k] = F::element<true>(v, x + k, nullptr, deriv + k, 1u);
  }
}

}  // namespace stanli
