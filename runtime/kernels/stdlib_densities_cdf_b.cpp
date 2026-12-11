// Shard B of Stan standard-library elementary CDF/LCDF/LCCDF kernels.
#include "densities_impl.hpp"
#include "stdlib_density.hpp"

namespace stanli {
namespace stdlib {

#include "../stdlib/gen/cauchy_cdf.inc"
#include "../stdlib/gen/cauchy_lccdf.inc"
#include "../stdlib/gen/cauchy_lcdf.inc"
#include "../stdlib/gen/double_exponential_cdf.inc"
#include "../stdlib/gen/double_exponential_lccdf.inc"
#include "../stdlib/gen/double_exponential_lcdf.inc"
#include "../stdlib/gen/frechet_cdf.inc"
#include "../stdlib/gen/frechet_lccdf.inc"
#include "../stdlib/gen/frechet_lcdf.inc"
#include "../stdlib/gen/gumbel_cdf.inc"
#include "../stdlib/gen/gumbel_lccdf.inc"
#include "../stdlib/gen/gumbel_lcdf.inc"
#include "../stdlib/gen/loglogistic_cdf.inc"
#include "../stdlib/gen/pareto_cdf.inc"
#include "../stdlib/gen/pareto_lccdf.inc"
#include "../stdlib/gen/pareto_lcdf.inc"
#include "../stdlib/gen/rayleigh_cdf.inc"
#include "../stdlib/gen/rayleigh_lccdf.inc"
#include "../stdlib/gen/rayleigh_lcdf.inc"
#include "../stdlib/gen/skew_double_exponential_cdf.inc"
#include "../stdlib/gen/skew_double_exponential_lccdf.inc"
#include "../stdlib/gen/skew_double_exponential_lcdf.inc"
#include "../stdlib/gen/uniform_cdf.inc"
#include "../stdlib/gen/uniform_lccdf.inc"
#include "../stdlib/gen/uniform_lcdf.inc"

#define STANLI_CHECK_STDLIB_CDF(code, fn, n)                          \
  static_assert(stdlib_args(#fn) && stdlib_args(#fn)->count() == n && \
                fn##_family::kArgs == n);
STANLI_STDLIB_CDF_LIST_B(STANLI_CHECK_STDLIB_CDF)
#undef STANLI_CHECK_STDLIB_CDF

}  // namespace stdlib

void register_stdlib_cdf_b_kernels() {
#define STANLI_REGISTER_STDLIB_CDF(code, fn, n)                                \
  register_kernel(                                                             \
      code,                                                                    \
      with_cached_micro(Kernel{stdlib::density_fwd<stdlib::fn##_family>,       \
                               dens::density_bwd<n>, dens::density_scratch<n>, \
                               nullptr, backward_reads_none},                  \
                        dens::density_micro<n>));
  STANLI_STDLIB_CDF_LIST_B(STANLI_REGISTER_STDLIB_CDF)
#undef STANLI_REGISTER_STDLIB_CDF
}

}  // namespace stanli
