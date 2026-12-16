// Shared by the matrix kernel pieces (matrix_fns.cpp, matrix_product.cpp,
// matrix_factor.cpp, matrix_spectral.cpp, matrix_gp.cpp, matrix_mvn.cpp,
// matrix_normal_glm.cpp, matrix_ordered.cpp, matrix_wiener.cpp and
// matrix_tail_cdf.cpp): the Eigen aliases, the var-tape binding and scatter
// helpers of the tail densities, and the per-piece registration entry points.
// The kernels were one translation unit; they are split so that no piece
// needs more than about 3 GB to compile under GCC -g -O2.
//
// Everything here has internal linkage. Each piece is compiled twice on
// x86-64 when STANLI_AVX2_KERNELS is on (CMakeLists.txt), once per Eigen
// namespace, and a shared helper with external linkage would mangle the same
// in both copies and let the linker keep one of them. The registration entry
// points of the pieces are the exception, in STANLI_KERNEL_ISA
// (kernel_isa.hpp), which names a different namespace for each copy.
#ifndef STANLI_KERNELS_MATRIX_FNS_IMPL_HPP
#define STANLI_KERNELS_MATRIX_FNS_IMPL_HPP

#include "kernel_isa.hpp"

#include <stanli/stanlir_model_runner.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/recorder.hpp>
#include <stanli/legacy.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/sparse_data_product.hpp>
#include <stanli/stdlib_mir.hpp>

#include <stan/math.hpp>
#include <stanli/adjoint_rules.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace stanli {
void register_solve_kernels();
namespace STANLI_KERNEL_ISA {
void register_matrix_product_kernels();
void register_matrix_factor_kernels();
void register_matrix_spectral_kernels();
void register_matrix_gp_kernels();
void register_matrix_mvn_kernels();
void register_matrix_normal_glm_kernels();
void register_matrix_ordered_kernels();
void register_matrix_wiener_kernels();
void register_matrix_tail_cdf_kernels();
}  // namespace STANLI_KERNEL_ISA

namespace {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using MapM = Eigen::Map<MatD>;
using CMapM = Eigen::Map<const MatD>;
template <int R, int C>
using FixM = Eigen::Matrix<double, R, C>;
template <int R, int C>
using FixMap = Eigen::Map<FixM<R, C>>;
template <int R, int C>
using FixCMap = Eigen::Map<const FixM<R, C>>;
template <int V>
using IntC = std::integral_constant<int, V>;

template <typename F>
void with_small_nm(int64_t n, int64_t m, F&& f) {
  if (fixed_small_matrices()) {
    if (n == 2 && m == 1) return f(IntC<2>{}, IntC<1>{});
    if (n == 2 && m == 2) return f(IntC<2>{}, IntC<2>{});
  }
  f(IntC<-1>{}, IntC<-1>{});
}
using CMapV = Eigen::Map<const VecD>;
using VarV = Eigen::Matrix<stan::math::var, -1, 1>;
using VarM = Eigen::Matrix<stan::math::var, -1, -1>;

// Bind a slot as a var matrix or vector, and scatter the adjoints back
// afterwards. Shared by the multivariate densities below and by the tail
// densities further down.
[[maybe_unused]] VarM tail_m(const KernelCtx& ctx, int k, int64_t rows,
                             int64_t cols) {
  assert(rows >= 0 && cols >= 0 && ctx.in[k].len >= rows * cols);
  VarM M(rows, cols);
  for (int64_t j = 0; j < cols; ++j)
    for (int64_t i = 0; i < rows; ++i) M(i, j) = ctx.in[k].data[j * rows + i];
  return M;
}
[[maybe_unused]] VarV tail_v(const KernelCtx& ctx, int k, int64_t n) {
  assert(n >= 0 && ctx.in[k].len >= n);
  VarV v(n);
  for (int64_t i = 0; i < n; ++i) v(i) = ctx.in[k].data[i];
  return v;
}
// A length-1 slot enters stan-math as a scalar rather than a
// one-element vector: the sequence views broadcast a scalar but require
// vectors to match sizes. Getting it wrong is not a size error -- it is
// every observation evaluated with element 0's parameters, which is what
// the sweep caught in the old scalar-only wiener tail.
using TailArg = std::variant<stan::math::var, VarV>;
[[maybe_unused]] TailArg tail_arg(const KernelCtx& ctx, int k) {
  if (ctx.in[k].len == 1) return stan::math::var(ctx.in[k].data[0]);
  return tail_v(ctx, k, ctx.in[k].len);
}
[[maybe_unused]] void tail_scatter(KernelCtx& ctx, int k, const VarM& M) {
  if (!ctx.in_adj[k].data) return;
  const int64_t rows = M.rows(), cols = M.cols();
  for (int64_t j = 0; j < cols; ++j)
    for (int64_t i = 0; i < rows; ++i)
      ctx.in_adj[k].data[j * rows + i] += M(i, j).adj();
}
[[maybe_unused]] void tail_scatter(KernelCtx& ctx, int k, const VarV& v) {
  if (!ctx.in_adj[k].data) return;
  for (int64_t i = 0; i < v.size(); ++i) ctx.in_adj[k].data[i] += v(i).adj();
}
[[maybe_unused]] void tail_scatter(KernelCtx& ctx, int k,
                                   const stan::math::var& x) {
  if (ctx.in_adj[k].data) ctx.in_adj[k].data[0] += x.adj();
}
[[maybe_unused]] void tail_scatter(KernelCtx& ctx, int k,
                                   const std::vector<VarV>& xs) {
  if (!ctx.in_adj[k].data) return;
  int64_t at = 0;
  for (const auto& x : xs)
    for (int64_t i = 0; i < x.size(); ++i)
      ctx.in_adj[k].data[at++] += x(i).adj();
}

// Complete a compact density and return all argument adjoints in slot order.
template <bool Grad, typename... Args>
[[gnu::always_inline]] inline double finish_tail_density(
    KernelCtx& ctx, const stan::math::var& density, const Args&... args) {
  const double value = density.val();
  if constexpr (Grad) {
    stan::math::var seeded = density * ctx.out_adj;
    stan::math::grad(seeded.vi_);
    int slot = 0;
    (tail_scatter(ctx, slot++, args), ...);
  }
  return value;
}

[[maybe_unused]] double* tail_stash(double* s, const VarM& M) {
  for (int64_t i = 0; i < M.size(); ++i) *s++ = M.data()[i].adj();
  return s;
}
[[maybe_unused]] double* tail_stash(double* s, const VarV& v) {
  for (int64_t i = 0; i < v.size(); ++i) *s++ = v(i).adj();
  return s;
}
[[maybe_unused]] double* tail_stash(double* s, const stan::math::var& x) {
  *s++ = x.adj();
  return s;
}
[[maybe_unused]] double* tail_stash(double* s, const std::vector<VarV>& xs) {
  for (const auto& x : xs) s = tail_stash(s, x);
  return s;
}

// ---- one tape per gradient under a unit seed ------------------------------
// The densities that reduce through var arithmetic evaluate on a nested var
// tape in the forward, drop it, and build it again in the backward to grad
// `density * out_adj` (finish_tail_density). When preparation proved that
// the output's adjoint is the sweep's seed (KernelSite::unit_seed), the forward
// also grads its own tape with a seed of 1 and keeps every argument's adjoint.
// The backward adds those adjoints only when out_adj is exactly 1, and
// otherwise replays as before. With out_adj == 1 the replay runs the same
// tape from the same seed, so it computes the same adjoints, and the
// backward adds them in tail_scatter's order: argument by argument, element
// by element, zeros included. The result is the same bits.
//
// The forward grads only when Executor::gradient() runs it
// (EvalState::unit_reverse_follows), so forward() alone, a values-only
// forward and forward() followed by reverse(seed) cost what they did.
//
// Scratch: [ready, adjoints of in[0], ..., adjoints of in[NArgs - 1]]. A
// forward clears `ready` before it evaluates, so a forward that throws or
// does not grad leaves nothing for a backward to use. An op without
// the mark gets no scratch, does no extra work, and replays as before; that
// covers every call that does not carry the mark, such as a call in a nested
// program.
template <int NArgs>
int64_t unit_seed_scratch(const KernelShape& shape) {
  if (!shape.unit_seed || shape.n_in < NArgs) return 0;
  int64_t t = 1;
  for (int k = 0; k < NArgs; ++k) {
    t += shape.in_len[k];
  }
  return t;
}
inline void unit_seed_clear(KernelCtx& ctx) {
  if (ctx.unit_seed & kCtxUnitSeed) ctx.scratch[0] = 0.0;
}
[[maybe_unused]] int64_t tail_count(const VarM& M) { return M.size(); }
[[maybe_unused]] int64_t tail_count(const VarV& v) { return v.size(); }
[[maybe_unused]] int64_t tail_count(const stan::math::var&) { return 1; }
[[maybe_unused]] int64_t tail_count(const std::vector<VarV>& xs) {
  int64_t n = 0;
  for (const auto& x : xs) n += x.size();
  return n;
}
// Grads the forward tape with a seed of 1 and stashes the adjoints of the
// arguments, which are in[0], in[1], ... in that order. Each argument must
// cover its slot exactly, as tail_scatter assumes; otherwise nothing is kept
// and the backward replays.
template <typename... Args>
void unit_seed_stash(KernelCtx& ctx, const stan::math::var& density,
                     const Args&... args) {
  // Only a forward that a unit-seed reverse sweep follows (the executor's
  // gradient()) uses the adjoints; any other forward would waste the grad.
  if (!(ctx.unit_seed & kCtxUnitSeed) || !ctx.eval_state ||
      !ctx.eval_state->unit_reverse_follows || ctx.eval_state->values_only ||
      ctx.eval_state->no_reverse)
    return;
  int k = 0;
  bool covers = true;
  ((covers = covers && tail_count(args) == ctx.in[k++].len), ...);
  if (!covers) return;
  stan::math::grad(density.vi_);
  double* s = ctx.scratch + 1;
  ((s = tail_stash(s, args)), ...);
  ctx.scratch[0] = 1.0;
}
// The backward's fast path: true when it added the stashed adjoints.
template <int NArgs>
bool unit_seed_bwd(KernelCtx& ctx) {
  if (!(ctx.unit_seed & kCtxUnitSeed) || ctx.scratch[0] != 1.0 ||
      ctx.out_adj != 1.0)
    return false;
  const double* s = ctx.scratch + 1;
  for (int k = 0; k < NArgs; ++k) {
    if (double* adj = ctx.in_adj[k].data)
      for (int64_t i = 0; i < ctx.in[k].len; ++i) adj[i] += s[i];
    s += ctx.in[k].len;
  }
  return true;
}

// finish_tail_density split across the sweeps: one tape per gradient, gradded
// in the FORWARD with a seed of 1, contracted in the backward. That is only
// bitwise for a density whose reverse sweep multiplies the output adjoint in
// once per operand -- the partials_propagator family. Densities that reduce
// through var arithmetic (wiener, the tail cdfs) round the two orders
// differently and stay on the two-tape form above, except for a seed of
// exactly 1, which needs no scaling (unit_seed_stash).
template <typename... Args>
[[gnu::always_inline]] inline double tail_density_fwd(
    KernelCtx& ctx, const stan::math::var& density, const Args&... args) {
  const double value = density.val();
  if (!values_only(ctx)) {
    stan::math::grad(density.vi_);
    double* s = ctx.scratch;
    ((s = tail_stash(s, args)), ...);
  }
  return value;
}

// Mirror of tail_density_fwd's layout: one partial per element of the first
// NArgs inputs, in slot order.
template <int NArgs>
void tail_density_bwd(KernelCtx& ctx) {
  const double* s = ctx.scratch;
  const double w = ctx.out_adj;
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  for (int k = 0; k < NArgs; ++k) {
    if (ctx.in_adj[k].data) {
      if (ow)
        Eigen::Map<Eigen::ArrayXd>(ctx.in_adj[k].data, ctx.in[k].len) =
            w * Eigen::Map<const Eigen::ArrayXd>(s, ctx.in[k].len);
      else
        Eigen::Map<Eigen::ArrayXd>(ctx.in_adj[k].data, ctx.in[k].len) +=
            w * Eigen::Map<const Eigen::ArrayXd>(s, ctx.in[k].len);
    }
    s += ctx.in[k].len;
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

template <int NArgs>
sink recorded_tail_sink(KernelCtx& ctx) {
  sink s;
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

// The vectors of a kernel argument, one per `width` values, and the call of
// f with all of them (an array) or with the first. The ordered densities
// read their cutpoints this way.
template <typename Scalar, typename Input>
std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, 1>> mvt_vectors(
    const Input& input, int64_t width, int64_t count) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  std::vector<Vector> result((size_t)count, Vector(width));
  for (int64_t k = 0; k < count; ++k)
    for (int64_t i = 0; i < width; ++i)
      result[(size_t)k](i) = input.data[k * width + i];
  return result;
}

template <typename Vectors, typename F>
decltype(auto) with_mvt_argument(Vectors& values, bool array, F&& f) {
  return array ? std::forward<F>(f)(values) : std::forward<F>(f)(values[0]);
}

}  // namespace
}  // namespace stanli

#endif  // STANLI_KERNELS_MATRIX_FNS_IMPL_HPP
