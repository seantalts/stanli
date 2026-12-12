// The densities of the Stan standard library (runtime/stdlib): shard A of the
// continuous LPDFs plus the top-level registrar calling the other four shards.
#include "densities_impl.hpp"
#include "stdlib_density.hpp"

namespace stanli {
namespace stdlib {

#include "../stdlib/gen/cauchy.inc"
#include "../stdlib/gen/chi_square.inc"
#include "../stdlib/gen/double_exponential.inc"
#include "../stdlib/gen/exponential.inc"
#include "../stdlib/gen/frechet.inc"
#include "../stdlib/gen/inv_chi_square.inc"
#include "../stdlib/gen/inv_gamma.inc"
#include "../stdlib/gen/logistic.inc"
#include "../stdlib/gen/lognormal.inc"
#include "../stdlib/gen/normal.inc"
#include "../stdlib/gen/pareto_type_2.inc"
#include "../stdlib/gen/scaled_inv_chi_square.inc"
#include "../stdlib/gen/skew_double_exponential.inc"
#include "../stdlib/gen/std_normal.inc"
#include "../stdlib/gen/uniform.inc"
#include "../stdlib/gen/weibull.inc"

#define STANLI_CHECK_STDLIB(code, fn, n, tier)                        \
  static_assert(stdlib_args(#fn) && stdlib_args(#fn)->count() == n && \
                fn##_family::kArgs == n);
STANLI_STDLIB_DENSITY_LIST_A(STANLI_CHECK_STDLIB)
#undef STANLI_CHECK_STDLIB

}  // namespace stdlib

void register_stdlib_density_b_kernels();
void register_stdlib_lpmf_kernels();
void register_stdlib_cdf_a_kernels();
void register_stdlib_cdf_b_kernels();

void register_stdlib_density_kernels() {
#define STANLI_REGISTER_STDLIB(code, fn, n, tier)                              \
  register_kernel(                                                             \
      code,                                                                    \
      with_cached_micro(Kernel{stdlib::density_fwd<stdlib::fn##_family>,       \
                               dens::density_bwd<n>, dens::density_scratch<n>, \
                               nullptr, backward_reads_none},                  \
                        dens::density_micro<n>));
  STANLI_STDLIB_DENSITY_LIST_A(STANLI_REGISTER_STDLIB)
#undef STANLI_REGISTER_STDLIB
  register_stdlib_density_b_kernels();
  register_stdlib_lpmf_kernels();
  register_stdlib_cdf_a_kernels();
  register_stdlib_cdf_b_kernels();
}

}  // namespace stanli
