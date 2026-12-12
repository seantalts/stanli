// Shard B of Stan standard-library continuous LPDF kernels.
#include "densities_impl.hpp"
#include "stdlib_density.hpp"

namespace stanli {
namespace stdlib {

#include "../stdlib/gen/beta.inc"
#include "../stdlib/gen/beta_proportion.inc"
#include "../stdlib/gen/exp_mod_normal.inc"
#include "../stdlib/gen/gamma.inc"
#include "../stdlib/gen/gumbel.inc"
#include "../stdlib/gen/loglogistic.inc"
#include "../stdlib/gen/pareto.inc"
#include "../stdlib/gen/rayleigh.inc"
#include "../stdlib/gen/skew_normal.inc"
#include "../stdlib/gen/student_t.inc"

#define STANLI_CHECK_STDLIB(code, fn, n, tier)                        \
  static_assert(stdlib_args(#fn) && stdlib_args(#fn)->count() == n && \
                fn##_family::kArgs == n);
STANLI_STDLIB_DENSITY_LIST_B(STANLI_CHECK_STDLIB)
#undef STANLI_CHECK_STDLIB

}  // namespace stdlib

void register_stdlib_density_b_kernels() {
#define STANLI_REGISTER_STDLIB(code, fn, n, tier)                              \
  register_kernel(                                                             \
      code,                                                                    \
      with_cached_micro(Kernel{stdlib::density_fwd<stdlib::fn##_family>,       \
                               dens::density_bwd<n>, dens::density_scratch<n>, \
                               nullptr, backward_reads_none},                  \
                        dens::density_micro<n>));
  STANLI_STDLIB_DENSITY_LIST_B(STANLI_REGISTER_STDLIB)
#undef STANLI_REGISTER_STDLIB
}

}  // namespace stanli
