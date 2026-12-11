// The densities of the Stan standard library (runtime/stdlib): their
// emitted terms (runtime/stdlib/gen) and their registration, which replaces
// the densities_*.cpp instantiation of Stan Math for these families.
#include "densities_impl.hpp"
#include "stdlib_density.hpp"

namespace stanli {
namespace stdlib {

#include "../stdlib/gen/beta_binomial.inc"
#include "../stdlib/gen/beta_neg_binomial.inc"
#include "../stdlib/gen/beta_proportion.inc"
#include "../stdlib/gen/cauchy_cdf.inc"
#include "../stdlib/gen/cauchy_lccdf.inc"
#include "../stdlib/gen/cauchy_lcdf.inc"
#include "../stdlib/gen/chi_square.inc"
#include "../stdlib/gen/double_exponential.inc"
#include "../stdlib/gen/double_exponential_cdf.inc"
#include "../stdlib/gen/double_exponential_lccdf.inc"
#include "../stdlib/gen/double_exponential_lcdf.inc"
#include "../stdlib/gen/exp_mod_normal.inc"
#include "../stdlib/gen/exponential.inc"
#include "../stdlib/gen/exponential_cdf.inc"
#include "../stdlib/gen/exponential_lccdf.inc"
#include "../stdlib/gen/exponential_lcdf.inc"
#include "../stdlib/gen/frechet.inc"
#include "../stdlib/gen/frechet_cdf.inc"
#include "../stdlib/gen/frechet_lccdf.inc"
#include "../stdlib/gen/frechet_lcdf.inc"
#include "../stdlib/gen/gumbel.inc"
#include "../stdlib/gen/gumbel_cdf.inc"
#include "../stdlib/gen/gumbel_lccdf.inc"
#include "../stdlib/gen/gumbel_lcdf.inc"
#include "../stdlib/gen/inv_chi_square.inc"
#include "../stdlib/gen/inv_gamma.inc"
#include "../stdlib/gen/logistic.inc"
#include "../stdlib/gen/logistic_cdf.inc"
#include "../stdlib/gen/logistic_lccdf.inc"
#include "../stdlib/gen/logistic_lcdf.inc"
#include "../stdlib/gen/loglogistic.inc"
#include "../stdlib/gen/loglogistic_cdf.inc"
#include "../stdlib/gen/lognormal_cdf.inc"
#include "../stdlib/gen/lognormal_lccdf.inc"
#include "../stdlib/gen/lognormal_lcdf.inc"
#include "../stdlib/gen/neg_binomial.inc"
#include "../stdlib/gen/neg_binomial_2.inc"
#include "../stdlib/gen/neg_binomial_2_log.inc"
#include "../stdlib/gen/normal_cdf.inc"
#include "../stdlib/gen/pareto.inc"
#include "../stdlib/gen/pareto_cdf.inc"
#include "../stdlib/gen/pareto_lccdf.inc"
#include "../stdlib/gen/pareto_lcdf.inc"
#include "../stdlib/gen/pareto_type_2.inc"
#include "../stdlib/gen/pareto_type_2_cdf.inc"
#include "../stdlib/gen/pareto_type_2_lccdf.inc"
#include "../stdlib/gen/pareto_type_2_lcdf.inc"
#include "../stdlib/gen/poisson.inc"
#include "../stdlib/gen/poisson_log.inc"
#include "../stdlib/gen/rayleigh.inc"
#include "../stdlib/gen/rayleigh_cdf.inc"
#include "../stdlib/gen/rayleigh_lccdf.inc"
#include "../stdlib/gen/rayleigh_lcdf.inc"
#include "../stdlib/gen/scaled_inv_chi_square.inc"
#include "../stdlib/gen/skew_double_exponential.inc"
#include "../stdlib/gen/skew_double_exponential_cdf.inc"
#include "../stdlib/gen/skew_double_exponential_lccdf.inc"
#include "../stdlib/gen/skew_double_exponential_lcdf.inc"
#include "../stdlib/gen/skew_normal.inc"
#include "../stdlib/gen/std_normal_cdf.inc"
#include "../stdlib/gen/uniform.inc"
#include "../stdlib/gen/uniform_cdf.inc"
#include "../stdlib/gen/uniform_lccdf.inc"
#include "../stdlib/gen/uniform_lcdf.inc"
#include "../stdlib/gen/weibull.inc"
#include "../stdlib/gen/weibull_cdf.inc"
#include "../stdlib/gen/weibull_lccdf.inc"
#include "../stdlib/gen/weibull_lcdf.inc"
#include "../stdlib/gen/yule_simon.inc"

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
#define STANLI_CHECK_STDLIB_LPMF(code, fn, n_int, n_real, tier)    \
  static_assert(stdlib_args(#fn) &&                                \
                stdlib_args(#fn)->count() == (n_int) + (n_real) && \
                fn##_family::kArgs == (n_int) + (n_real) &&        \
                fn##_family::kIntArgs == (n_int));
STANLI_STDLIB_LPMF_LIST(STANLI_CHECK_STDLIB_LPMF)
#undef STANLI_CHECK_STDLIB_LPMF
#define STANLI_CHECK_STDLIB_LPMF_INLINE(code, fn, n_int, n_real) \
  static_assert(stdlib_args(#fn) &&                              \
                stdlib_args(#fn)->count() == (n_int) + (n_real));
STANLI_STDLIB_LPMF_INLINE_ONLY_LIST(STANLI_CHECK_STDLIB_LPMF_INLINE)
#undef STANLI_CHECK_STDLIB_LPMF_INLINE
#define STANLI_CHECK_STDLIB_CDF(code, fn, n)                          \
  static_assert(stdlib_args(#fn) && stdlib_args(#fn)->count() == n && \
                fn##_family::kArgs == n);
STANLI_STDLIB_CDF_LIST(STANLI_CHECK_STDLIB_CDF)
#undef STANLI_CHECK_STDLIB_CDF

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
#define STANLI_REGISTER_STDLIB_LPMF(code, fn, n_int, n_real, tier)             \
  register_kernel(                                                             \
      code, with_cached_micro(Kernel{stdlib::density_fwd<stdlib::fn##_family>, \
                                     dens::density_bwd<n_real>,                \
                                     dens::density_scratch<n_real>, nullptr,   \
                                     backward_reads_none},                     \
                              dens::density_micro<n_real>));
  STANLI_STDLIB_LPMF_LIST(STANLI_REGISTER_STDLIB_LPMF)
#undef STANLI_REGISTER_STDLIB_LPMF
#define STANLI_REGISTER_STDLIB_CDF(code, fn, n)                                \
  register_kernel(                                                             \
      code,                                                                    \
      with_cached_micro(Kernel{stdlib::density_fwd<stdlib::fn##_family>,       \
                               dens::density_bwd<n>, dens::density_scratch<n>, \
                               nullptr, backward_reads_none},                  \
                        dens::density_micro<n>));
  STANLI_STDLIB_CDF_LIST(STANLI_REGISTER_STDLIB_CDF)
#undef STANLI_REGISTER_STDLIB_CDF
}

}  // namespace stanli
