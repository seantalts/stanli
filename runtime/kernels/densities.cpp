// Registration for the density kernels. The forwards themselves live in
// densities_*.cpp, one shard per group, because a single translation
// unit holding all of them peaked at 7.6 GB and serialized the build.
#include "densities_impl.hpp"

namespace stanli {
using namespace dens;

void register_fused_glm_gather_kernel();

void register_density_kernels() {
  register_fused_glm_gather_kernel();
  // Hand-written pure-double GLM kernels reusing density_bwd<N> so StanLIR AD
  // recognizes their saved-partials pullback by function pointer.
  Kernel bern_glm{bernoulli_logit_glm_fwd, density_bwd<3>, density_scratch<3>,
                  nullptr, backward_reads_none};
  bern_glm.derivative_mechanism = "closed form";
  register_kernel(OP_BERNOULLI_LOGIT_GLM_LPMF, bern_glm);
  Kernel pois_glm{poisson_log_glm_fwd, density_bwd<3>, density_scratch<3>,
                  nullptr, backward_reads_none};
  pois_glm.derivative_mechanism = "closed form";
  register_kernel(OP_POISSON_LOG_GLM_LPMF, pois_glm);
  Kernel nb2_glm{neg_binomial_2_log_glm_fwd, density_bwd<4>, density_scratch<4>,
                 nullptr, backward_reads_none};
  nb2_glm.derivative_mechanism = "closed form";
  register_kernel(OP_NEG_BINOMIAL_2_LOG_GLM_LPMF, nb2_glm);
  // normal_id_glm's scratch leaves out the partials of a data y or X, so it
  // has its own scratch size and backward.
  Kernel normal_glm{normal_id_glm_fwd, normal_id_glm_bwd, normal_id_glm_scratch,
                    nullptr, backward_reads_none};
  normal_glm.derivative_mechanism = "closed form";
  register_kernel(OP_NORMAL_ID_GLM_LPDF, normal_glm);
#define STANLI_REGISTER_CDF(code, fn, n)                                      \
  register_kernel(                                                            \
      code, Kernel{fn##_fwd_gen, density_bwd<n>, density_scratch<n>, nullptr, \
                   backward_reads_none});
  STANLI_GRID_CDF_LIST(STANLI_REGISTER_CDF)
  STANLI_INT_CDF_LIST(STANLI_REGISTER_CDF)
  // Field 3 is the real-argument count for the two-group cdfs as well,
  // so the same expansion gives them the right backward.
  STANLI_TWO_INT_CDF_LIST(STANLI_REGISTER_CDF)
#undef STANLI_REGISTER_CDF
}

}  // namespace stanli
