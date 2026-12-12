// Stan standard-library discrete LPMF kernels.
#include "densities_impl.hpp"
#include "stdlib_density.hpp"

namespace stanli {
namespace stdlib {

#include "../stdlib/gen/bernoulli.inc"
#include "../stdlib/gen/bernoulli_logit.inc"
#include "../stdlib/gen/beta_binomial.inc"
#include "../stdlib/gen/beta_neg_binomial.inc"
#include "../stdlib/gen/binomial.inc"
#include "../stdlib/gen/binomial_logit.inc"
#include "../stdlib/gen/neg_binomial.inc"
#include "../stdlib/gen/neg_binomial_2.inc"
#include "../stdlib/gen/neg_binomial_2_log.inc"
#include "../stdlib/gen/poisson.inc"
#include "../stdlib/gen/poisson_log.inc"
#include "../stdlib/gen/yule_simon.inc"

#define STANLI_CHECK_STDLIB_LPMF(code, fn, n_int, n_real, tier)    \
  static_assert(stdlib_args(#fn) &&                                \
                stdlib_args(#fn)->count() == (n_int) + (n_real) && \
                fn##_family::kArgs == (n_int) + (n_real) &&        \
                fn##_family::kIntArgs == (n_int));
STANLI_STDLIB_LPMF_LIST(STANLI_CHECK_STDLIB_LPMF)
#undef STANLI_CHECK_STDLIB_LPMF

}  // namespace stdlib

void register_stdlib_lpmf_kernels() {
#define STANLI_REGISTER_STDLIB_LPMF(code, fn, n_int, n_real, tier)             \
  register_kernel(                                                             \
      code, with_cached_micro(Kernel{stdlib::density_fwd<stdlib::fn##_family>, \
                                     dens::density_bwd<n_real>,                \
                                     dens::density_scratch<n_real>, nullptr,   \
                                     backward_reads_none},                     \
                              dens::density_micro<n_real>));
  STANLI_STDLIB_LPMF_LIST(STANLI_REGISTER_STDLIB_LPMF)
#undef STANLI_REGISTER_STDLIB_LPMF
}

}  // namespace stanli
