// Registration for the density kernels. The forwards themselves live in
// densities_*.cpp, one shard per group, because a single translation
// unit holding all of them peaked at 7.6 GB and serialized the build.
#include "densities_impl.hpp"

namespace stanli {
namespace dens {

STANLI_NOINLINE void density_bwd_n(KernelCtx& ctx, int n_args) {
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active;
  if (mode.elementwise) {
    const int64_t N = ctx.out.len;
    const double* connected = ctx.scratch + static_cast<int64_t>(n_args) * N;
    for (int k = 0; k < n_args; ++k) {
      if (((mask >> k) & 1u) == 0 || ctx.in_adj[k].data == nullptr) continue;
      const double* col = ctx.scratch + static_cast<int64_t>(k) * N;
      if (ctx.in_adj[k].len == 1 && N > 1) {
        double acc = 0;
        add_masked_rev_dot(acc, N, ctx.out_adj_vec.data, col, connected);
        ctx.in_adj[k].data[0] += acc;
      } else {
        accumulate_partials(ctx.in_adj[k].data, ctx.out_adj_vec.data, col,
                            connected, N);
      }
    }
    return;
  }
  int64_t n_partials = 0;
  for (int k = 0; k < n_args; ++k) n_partials += ctx.in[k].len;
  if (ctx.scratch[n_partials] == 0.0) return;
  int64_t off = 0;
  for (int k = 0; k < n_args; ++k) {
    if (((mask >> k) & 1u) != 0 && ctx.in_adj[k].data != nullptr) {
      if (ctx.in[k].len == 1) {
        accumulate_partial(ctx.in_adj[k].data, ctx.out_adj, ctx.scratch[off]);
      } else {
        double* dst = ctx.in_adj[k].data;
        const double* src = ctx.scratch + off;
        const double oa = ctx.out_adj;
        for (int64_t i = 0; i < ctx.in[k].len; ++i) dst[i] += oa * src[i];
      }
    }
    off += ctx.in[k].len;
  }
}

}  // namespace dens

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
