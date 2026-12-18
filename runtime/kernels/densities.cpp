// Registration for the density kernels. The forwards themselves live in
// densities_*.cpp, one shard per group, because a single translation
// unit holding all of them peaked at 7.6 GB and serialized the build.
#include "densities_impl.hpp"

namespace stanli {
using namespace dens;

void register_fused_glm_gather_kernel();

namespace {

// The densities, CDFs and LPMFs of runtime/stdlib have no kernel:
// pass_inline_stdlib_densities replaces every call of one with the StanLIR
// of its Stan function, and the MIR interpreter runs that function. Until
// the pass runs, a call of one is a kernel call with a density's backward
// and scratch, so that the passes before it see the same differentiable
// call as for any density. Running one means that the pass missed it.
[[noreturn]] void stdlib_density_not_inlined(KernelCtx&) {
  throw std::logic_error(
      "a stdlib density call reached its kernel; pass_inline_stdlib_densities "
      "inlines every such call");
}

void register_stdlib_density_kernels() {
#define STANLI_REGISTER_STDLIB(code, fn, n)                          \
  register_kernel(code,                                              \
                  Kernel{stdlib_density_not_inlined, density_bwd<n>, \
                         density_scratch<n>, nullptr, backward_reads_none});
#define STANLI_REGISTER_STDLIB_LPDF(code, fn, n, tier) \
  STANLI_REGISTER_STDLIB(code, fn, n)
#define STANLI_REGISTER_STDLIB_LPMF(code, fn, n_int, n, tier) \
  STANLI_REGISTER_STDLIB(code, fn, n)
  STANLI_STDLIB_DENSITY_LIST(STANLI_REGISTER_STDLIB_LPDF)
  STANLI_STDLIB_LPMF_LIST(STANLI_REGISTER_STDLIB_LPMF)
  STANLI_STDLIB_CDF_LIST(STANLI_REGISTER_STDLIB)
#undef STANLI_REGISTER_STDLIB_LPMF
#undef STANLI_REGISTER_STDLIB_LPDF
#undef STANLI_REGISTER_STDLIB
}

}  // namespace

void register_density_kernels() {
  register_fused_glm_gather_kernel();
  register_stdlib_density_kernels();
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
  Kernel binom_glm{binomial_logit_glm_fwd, density_bwd<3>, density_scratch<3>,
                   nullptr, backward_reads_none};
  binom_glm.derivative_mechanism = "closed form";
  register_kernel(OP_BINOMIAL_LOGIT_GLM_LPMF, binom_glm);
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
