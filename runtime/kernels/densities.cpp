// Registration for the density kernels. The forwards themselves live in
// densities_*.cpp, one shard per group, because a single translation
// unit holding all of them peaked at 7.6 GB and serialized the build.
#include "densities_impl.hpp"

namespace stanli {
using namespace dens;

void register_fused_glm_gather_kernel();
void register_stdlib_density_kernels();

void register_density_kernels() {
  register_fused_glm_gather_kernel();
#define STANLI_REGISTER_DENSITY(code, fn, n, tier)                             \
  register_kernel(code, with_cached_micro(Kernel{fn##_fwd_gen, density_bwd<n>, \
                                                 density_scratch<n>, nullptr,  \
                                                 backward_reads_none},         \
                                          density_micro<n>));
  STANLI_GRID_DENSITY_LIST(STANLI_REGISTER_DENSITY)
  register_stdlib_density_kernels();
#undef STANLI_REGISTER_DENSITY
  // Discrete densities: the outcome sits in idata, so the real-argument
  // count is what the shared backward contracts.
#define STANLI_REGISTER_INT_DENSITY(code, fn, nreal, tier)                    \
  register_kernel(                                                            \
      code, with_cached_micro(                                                \
                Kernel{fn##_fwd_gen, density_bwd<nreal>,                      \
                       density_scratch<nreal>, nullptr, backward_reads_none}, \
                density_micro<nreal>));
  STANLI_INT_DENSITY_LIST(STANLI_REGISTER_INT_DENSITY)
#undef STANLI_REGISTER_INT_DENSITY
  // Hand-written kernels for opcodes the generated lists do not cover.
  register_kernel(OP_POISSON_LOG_LPMF,
                  with_cached_micro(
                      Kernel{poisson_log_fwd, density_bwd<1>,
                             density_scratch<1>, nullptr, backward_reads_none},
                      density_micro<1>));
  register_kernel(OP_BERNOULLI_LOGIT_LPMF,
                  with_cached_micro(
                      Kernel{bernoulli_logit_fwd, density_bwd<1>,
                             density_scratch<1>, nullptr, backward_reads_none},
                      density_micro<1>));
  register_kernel(OP_BERNOULLI_LPMF,
                  with_cached_micro(
                      Kernel{bernoulli_fwd, density_bwd<1>, density_scratch<1>,
                             nullptr, backward_reads_none},
                      density_micro<1>));
  register_kernel(
      OP_POISSON_LPMF,
      with_cached_micro(Kernel{poisson_fwd, density_bwd<1>, density_scratch<1>,
                               nullptr, backward_reads_none},
                        density_micro<1>));
  register_kernel(OP_NEG_BINOMIAL_2_LPMF,
                  with_cached_micro(
                      Kernel{neg_binomial_2_fwd, density_bwd<2>,
                             density_scratch<2>, nullptr, backward_reads_none},
                      density_micro<2>));
  register_kernel(
      OP_BINOMIAL_LPMF,
      with_cached_micro(Kernel{binomial_fwd, density_bwd<1>, density_scratch<1>,
                               nullptr, backward_reads_none},
                        density_micro<1>));
  register_kernel(OP_BINOMIAL_LOGIT_LPMF,
                  with_cached_micro(
                      Kernel{binomial_logit_fwd, density_bwd<1>,
                             density_scratch<1>, nullptr, backward_reads_none},
                      density_micro<1>));
  register_kernel(OP_BERNOULLI_LOGIT_GLM_LPMF,
                  Kernel{bernoulli_logit_glm_fwd, bernoulli_logit_glm_bwd,
                         density_scratch<3>, nullptr, backward_reads_none});
  register_kernel(OP_POISSON_LOG_GLM_LPMF,
                  Kernel{poisson_log_glm_fwd, poisson_log_glm_bwd,
                         density_scratch<3>, nullptr, backward_reads_none});
  register_kernel(OP_NEG_BINOMIAL_2_LOG_GLM_LPMF,
                  Kernel{neg_binomial_2_log_glm_fwd, neg_binomial_2_log_glm_bwd,
                         density_scratch<4>, nullptr, backward_reads_none});
  register_kernel(OP_BETA_BINOMIAL_LPMF,
                  with_cached_micro(
                      Kernel{beta_binomial_fwd, density_bwd<2>,
                             density_scratch<2>, nullptr, backward_reads_none},
                      density_micro<2>));
#define STANLI_REGISTER_CDF(code, fn, n)                                       \
  register_kernel(code, with_cached_micro(Kernel{fn##_fwd_gen, density_bwd<n>, \
                                                 density_scratch<n>, nullptr,  \
                                                 backward_reads_none},         \
                                          density_micro<n>));
  STANLI_SCALAR_CDF_LIST(STANLI_REGISTER_CDF)
  STANLI_INT_CDF_LIST(STANLI_REGISTER_CDF)
  // Field 3 is the real-argument count for the two-group cdfs as well,
  // so the same expansion gives them the right backward.
  STANLI_TWO_INT_CDF_LIST(STANLI_REGISTER_CDF)
#undef STANLI_REGISTER_CDF
}

}  // namespace stanli
