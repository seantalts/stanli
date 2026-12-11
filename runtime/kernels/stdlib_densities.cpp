// The densities of the Stan standard library (runtime/stdlib): their
// emitted terms (runtime/stdlib/gen) and their registration, which replaces
// the densities_*.cpp instantiation of Stan Math for these families.
#include "densities_impl.hpp"
#include "stdlib_density.hpp"

namespace stanli {
namespace stdlib {

#include "../stdlib/gen/beta_proportion.inc"
#include "../stdlib/gen/chi_square.inc"
#include "../stdlib/gen/double_exponential.inc"
#include "../stdlib/gen/exp_mod_normal.inc"
#include "../stdlib/gen/exponential.inc"
#include "../stdlib/gen/frechet.inc"
#include "../stdlib/gen/gumbel.inc"
#include "../stdlib/gen/inv_chi_square.inc"
#include "../stdlib/gen/inv_gamma.inc"
#include "../stdlib/gen/logistic.inc"
#include "../stdlib/gen/loglogistic.inc"
#include "../stdlib/gen/pareto.inc"
#include "../stdlib/gen/pareto_type_2.inc"
#include "../stdlib/gen/rayleigh.inc"
#include "../stdlib/gen/scaled_inv_chi_square.inc"
#include "../stdlib/gen/skew_double_exponential.inc"
#include "../stdlib/gen/skew_normal.inc"
#include "../stdlib/gen/uniform.inc"
#include "../stdlib/gen/weibull.inc"

// Each family of the list has its row of the table, with its arity.
#define STANLI_CHECK_STDLIB(code, fn, n, tier)                        \
  static_assert(stdlib_args(#fn) && stdlib_args(#fn)->count() == n && \
                fn##_family::kArgs == n);
STANLI_STDLIB_DENSITY_LIST(STANLI_CHECK_STDLIB)
#undef STANLI_CHECK_STDLIB
#define STANLI_CHECK_STDLIB_INLINE(code, fn, n) \
  static_assert(stdlib_args(#fn) && stdlib_args(#fn)->count() == n);
STANLI_STDLIB_INLINE_ONLY_LIST(STANLI_CHECK_STDLIB_INLINE)
#undef STANLI_CHECK_STDLIB_INLINE

}  // namespace stdlib

void register_stdlib_density_kernels() {
#define STANLI_REGISTER_STDLIB(code, fn, n, tier)                              \
  register_kernel(                                                             \
      code,                                                                    \
      with_cached_micro(Kernel{stdlib::density_fwd<stdlib::fn##_family>,       \
                               dens::density_bwd<n>, dens::density_scratch<n>, \
                               nullptr, backward_reads_none},                  \
                        dens::density_micro<n>));
  STANLI_STDLIB_DENSITY_LIST(STANLI_REGISTER_STDLIB)
#undef STANLI_REGISTER_STDLIB
}

}  // namespace stanli
