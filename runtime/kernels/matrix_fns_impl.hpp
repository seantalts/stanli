// Shared by the matrix kernel pieces (matrix_fns.cpp, matrix_product.cpp,
// matrix_factor.cpp, matrix_spectral.cpp, matrix_gp.cpp, matrix_mvn.cpp,
// matrix_ordered.cpp, matrix_wiener.cpp and matrix_tail_cdf.cpp): pure-double
// Eigen aliases, recorded-tail pullback helpers, and the per-piece
// registration entry points. The kernels were one translation unit; they are
// split so that no piece needs more than about 3 GB to compile under GCC
// -g -O2. Everything here except the registration entry points has internal
// linkage.
#ifndef STANLI_KERNELS_MATRIX_FNS_IMPL_HPP
#define STANLI_KERNELS_MATRIX_FNS_IMPL_HPP

#include <stanli/dense_blas.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/sparse_data_product.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stdlib_mir.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stanli/adjoint_rules.hpp>

#include <stanli/adjoint_rules.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace stanli {
void register_solve_kernels();
void register_matrix_product_kernels();
void register_matrix_factor_kernels();
void register_matrix_spectral_kernels();
void register_matrix_lyapunov_kernels();
void register_complex_fft_solve_kernels();
void register_complex_decomp_kernels();
void register_matrix_gp_kernels();
void register_matrix_mvn_kernels();
void register_matrix_ordered_kernels();
void register_matrix_wiener_kernels();
void register_matrix_tail_cdf_kernels();
// Shared Murray (2016) lower-triangular Cholesky reverse pass (with cold
// non-finite / bad-diagonal fallback to blocked Cholesky). Adds to `dst_adj`.
void chol_bwd_lower(const double* L, const double* G, int64_t n,
                    double* dst_adj, ScratchArena* arena);

namespace {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using MapM = Eigen::Map<MatD>;
using CMapM = Eigen::Map<const MatD>;
using CMapV = Eigen::Map<const VecD>;

template <bool Overwrite, bool Unit>
inline void tail_density_apply(double* __restrict d, const double* __restrict s,
                               int64_t n, double w) noexcept {
  auto step = [&](int64_t i) {
    const double t = Unit ? s[i] : w * s[i];
    if constexpr (Overwrite)
      d[i] = t;
    else
      d[i] += t;
  };
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    step(i);
    step(i + 1);
    step(i + 2);
    step(i + 3);
  }
  for (; i < n; ++i) step(i);
}

// Mirror of tail_sink's layout: one partial per element of the first
// NArgs inputs, in slot order.
template <int NArgs>
void tail_density_bwd(KernelCtx& ctx) {
  const double* s = ctx.scratch;
  const double w = ctx.out_adj;
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  const bool unit = (w == 1.0);
  auto run = [&](auto ow_c, auto unit_c) {
    for (int k = 0; k < NArgs; ++k) {
      const int64_t n = ctx.in[k].len;
      if (double* d = ctx.in_adj[k].data)
        tail_density_apply<ow_c.value, unit_c.value>(d, s, n, w);
      s += n;
    }
  };
  if (ow) {
    if (unit)
      run(std::true_type{}, std::true_type{});
    else
      run(std::true_type{}, std::false_type{});
  } else {
    if (unit)
      run(std::false_type{}, std::true_type{});
    else
      run(std::false_type{}, std::false_type{});
  }
}

template <int NArgs>
int64_t tail_density_scratch(const KernelShape& shape) {
  int64_t t = 0;
  for (int k = 0; k < NArgs && k < shape.n_in; ++k) {
    t += shape.in_len[k];
  }
  return t;
}

// Pure-double scratch sink for tail density forward/backward kernels.
// Layout matches tail_density_bwd<NArgs>: one partial per element of the
// first NArgs inputs in slot order, followed by a single connected flag.
struct TailSink {
  double* buf[3] = {nullptr, nullptr, nullptr};
  int64_t len[3] = {0, 0, 0};
  double* connected = nullptr;
  double value = 0.0;
  bool deposited = false;
};

template <int NArgs>
TailSink tail_sink(KernelCtx& ctx) {
  TailSink s;
  int64_t offset = 0;
  for (int k = 0; k < NArgs; ++k) {
    s.buf[k] = ctx.scratch + offset;
    s.len[k] = ctx.in[k].len;
    offset += s.len[k];
  }
  s.connected = ctx.scratch + offset;
  return s;
}
template <int NArgs>
void recorded_tail_bwd(KernelCtx& ctx) {
  int64_t offset = 0;
  for (int k = 0; k < NArgs; ++k) offset += ctx.in[k].len;
  if (ctx.scratch[offset] != 0.0) {
    tail_density_bwd<NArgs>(ctx);
  } else if ((ctx.unit_seed & kCtxAdjOverwrite) != 0) {
    for (int k = 0; k < NArgs; ++k)
      if (ctx.in_adj[k].data)
        std::fill_n(ctx.in_adj[k].data, ctx.in[k].len, 0.0);
  }
}
template <int NArgs>
int64_t recorded_tail_scratch(const KernelShape& shape) {
  return tail_density_scratch<NArgs>(shape) + 1;
}

}  // namespace
}  // namespace stanli

#endif  // STANLI_KERNELS_MATRIX_FNS_IMPL_HPP
