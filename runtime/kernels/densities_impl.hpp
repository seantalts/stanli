// Shared backward, scratch, and micro-op machinery for the density and CDF
// kernel shards.
//
// Elementary continuous densities and CDFs live in runtime/stdlib/
// (stdlib_densities*.cpp). The remaining Stan Math-backed special-function
// and discrete CDFs live in densities_cdf_a.cpp (2 instantiations per CDF:
// all-scalar fast path and all-vector broadcast path).
//
// The generated forwards are `<fn>_fwd_gen` in namespace stanli::dens,
// which is a named namespace rather than an anonymous one because
// densities.cpp registers symbols the shards define.
#ifndef STANLI_KERNELS_DENSITIES_IMPL_HPP
#define STANLI_KERNELS_DENSITIES_IMPL_HPP

// Deliberately depend on the kernel-facing layouts and Eigen rather than on
// the program/runner headers, <stanli/recorder.hpp>, or <stan/math/prim.hpp>:
// otherwise any edit to those reinstantiates every consumer, and this header
// would drag the full Stan Math aggregate into non-Stan-Math TUs such as
// densities.cpp and stanlir_ad.cpp. (stdlib_densities*.cpp currently still
// reach <stan/math.hpp> transitively via stdlib_density.hpp ->
// adjoint_rules.hpp.)
#include <stan/math/prim/fun/Eigen.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>

#include <cstdint>
#include <vector>

namespace stanli {
namespace dens {

#if defined(_MSC_VER) && !defined(__clang__)
#define STANLI_NOINLINE __declspec(noinline)
#else
#define STANLI_NOINLINE __attribute__((noinline))
#endif

// One adjoint update for a scalar call. Not inlined, so that every caller
// multiplies in the same operand order: on x86-64 and arm64 a NaN meeting a
// NaN keeps the payload of the first operand (6d9af6ecf).
STANLI_NOINLINE inline void accumulate_partial(double* adj, double out_adj,
                                               double partial) {
  *adj += out_adj * partial;
}

// accumulate_partial over the connected elements of a column. A result that
// is not NaN does not depend on the operand order, so it is computed in
// place; a NaN result is computed again by accumulate_partial itself, so
// its payload is the one a scalar call gives.
inline void accumulate_partials(double* adj, const double* out_adj,
                                const double* partial, const double* connected,
                                int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    if (connected[i] == 0.0) continue;
    const double r = adj[i] + out_adj[i] * partial[i];
    if (r == r)
      adj[i] = r;
    else
      accumulate_partial(adj + i, out_adj[i], partial[i]);
  }
}

// Partials for argument k live at scratch[sum of lens of args < k]. A scalar
// argument paired with vector ones holds the already-summed partial.
// Elementwise variant: column k is scratch[k * N .. k * N + N), each element
// scaled by its own adjoint; a broadcast (len-1) argument sums its column.
// A short column is added descending, as the executor's reverse sweep over
// the scalar ops that the fused op replaces adds it; a long one pairwise.
template <int NArgs>
void density_bwd(KernelCtx& ctx) {
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active;
  if (mode.elementwise) {
    const int64_t N = ctx.out.len;
    const double* connected = ctx.scratch + static_cast<int64_t>(NArgs) * N;
    for (int k = 0; k < NArgs; ++k) {
      if (((mask >> k) & 1u) == 0 || ctx.in_adj[k].data == nullptr) continue;
      const double* col = ctx.scratch + static_cast<int64_t>(k) * N;
      if (ctx.in_adj[k].len == 1 && N > 1) {
        double acc = 0;
        add_sum(acc, N, [&](int64_t j) {
          const int64_t n = N - 1 - j;
          return connected[n] != 0.0 ? ctx.out_adj_vec.data[n] * col[n] : 0.0;
        });
        ctx.in_adj[k].data[0] += acc;
      } else {
        accumulate_partials(ctx.in_adj[k].data, ctx.out_adj_vec.data, col,
                            connected, N);
      }
    }
    return;
  }
  int64_t n_partials = 0;
  for (int k = 0; k < NArgs; ++k) n_partials += ctx.in[k].len;
  if (ctx.scratch[n_partials] == 0.0) return;
  int64_t off = 0;
  for (int k = 0; k < NArgs; ++k) {
    if (((mask >> k) & 1u) != 0 && ctx.in_adj[k].data != nullptr) {
      if (ctx.in[k].len == 1)
        accumulate_partial(ctx.in_adj[k].data, ctx.out_adj, ctx.scratch[off]);
      else
        Eigen::Map<Eigen::ArrayXd>(ctx.in_adj[k].data, ctx.in[k].len) +=
            ctx.out_adj *
            Eigen::Map<const Eigen::ArrayXd>(ctx.scratch + off, ctx.in[k].len);
    }
    off += ctx.in[k].len;
  }
}

template <int NArgs>
bool density_micro(const KernelCtx& ctx, std::vector<BwdMicro>& out) {
  const DensityMode mode = density_mode(ctx);
  if (mode.elementwise || ctx.out.len != 1) return false;
  const unsigned mask = mode.active;
  int64_t n_partials = 0;
  for (int k = 0; k < NArgs; ++k) n_partials += ctx.in[k].len;
  for (int k = 0; k < NArgs; ++k)
    if (((mask >> k) & 1u) != 0 && ctx.in_adj[k].data != nullptr &&
        ctx.in[k].len != 1)
      return false;
  const double* connected = ctx.scratch + n_partials;
  int64_t off = 0;
  for (int k = 0; k < NArgs; ++k) {
    if (((mask >> k) & 1u) != 0 && ctx.in_adj[k].data != nullptr)
      out.push_back(bwd_micro(kMicroScaled, ctx.in_adj[k].data,
                              ctx.out_adj_vec.data, ctx.scratch + off,
                              connected));
    off += ctx.in[k].len;
  }
  return true;
}

// Elementwise ops need one partial per argument per element, even for
// broadcast scalars (each element scales by its own adjoint).
template <int NArgs>
int64_t density_scratch(const Op& op, const Slot* slots) {
  if (density_mode(op).elementwise) return (NArgs + 1) * slots[op.out].len;
  return sum_in_lens(op, slots) + 1;
}

// Declarations of everything the shards define, so registration in
// densities.cpp can name them without seeing their bodies.
#define STANLI_DECLARE_FWD(code, fn, ...) void fn##_fwd_gen(KernelCtx&);
STANLI_GRID_CDF_LIST(STANLI_DECLARE_FWD)
STANLI_INT_CDF_LIST(STANLI_DECLARE_FWD)
STANLI_TWO_INT_CDF_LIST(STANLI_DECLARE_FWD)
#undef STANLI_DECLARE_FWD

// Pure-double GLM forwards (runtime/kernels/glm_kernels.cpp).
void bernoulli_logit_glm_fwd(KernelCtx&);
void poisson_log_glm_fwd(KernelCtx&);
void neg_binomial_2_log_glm_fwd(KernelCtx&);
}  // namespace dens
}  // namespace stanli

#endif
