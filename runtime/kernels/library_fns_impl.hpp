// Shared by the Stan Math library kernel pieces (library_fns.cpp,
// library_special.cpp, library_matrix_exp.cpp, library_qr.cpp,
// library_spectral.cpp, library_ginv.cpp): the Eigen aliases, the load/store
// helpers, library_fwd/library_bwd, which run an Op's Stan Math call on doubles
// forward and on a nested var tape backward, and packed_fwd/packed_bwd for
// the functions that return a tuple. The kernels were one translation unit;
// they are split so that no piece needs more than about 3 GB to compile under
// GCC -g -O2 (the CRAN flags). Everything here has internal linkage.
#ifndef STANLI_KERNELS_LIBRARY_FNS_IMPL_HPP
#define STANLI_KERNELS_LIBRARY_FNS_IMPL_HPP

#include <stanli/builtin_registry.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/legacy.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/elt_multiply.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/rev/meta.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>

namespace stanli {
void register_kernel(uint16_t opcode, Kernel k);
void register_library_special_kernels();
void register_library_matrix_exp_kernels();
void register_library_qr_kernels();
void register_library_spectral_kernels();
void register_library_ginv_kernels();

namespace {

using stan::math::var;

template <typename S>
using Vec = Eigen::Matrix<S, -1, 1>;
template <typename S>
using Mat = Eigen::Matrix<S, -1, -1>;
template <typename S>
using MapMat = Eigen::Map<Mat<S>>;
using CMapVec = Eigen::Map<const Vec<double>>;
using MapVec = Eigen::Map<Vec<double>>;
using CMapMat = Eigen::Map<const Mat<double>>;

template <typename S>
std::vector<Vec<S>> load_inputs(const KernelCtx& ctx) {
  std::vector<Vec<S>> xs(ctx.n_in);
  for (int k = 0; k < ctx.n_in; ++k) {
    xs[k].resize(ctx.in[k].len);
    for (int64_t i = 0; i < ctx.in[k].len; ++i) xs[k](i) = ctx.in[k].data[i];
  }
  return xs;
}

template <typename R>
void store_output(KernelCtx& ctx, const R& result) {
  if constexpr (std::is_arithmetic_v<R> || std::is_same_v<R, var>) {
    ctx.out.data[0] = stan::math::value_of(result);
  } else {
    const Eigen::MatrixXd v = stan::math::value_of(result);
    for (Eigen::Index c = 0, k = 0; c < v.cols(); ++c)
      for (Eigen::Index r = 0; r < v.rows(); ++r, ++k)
        ctx.out.data[k] = v(r, c);
  }
}

template <typename Op>
void library_fwd(KernelCtx& ctx) {
  auto xs = load_inputs<double>(ctx);
  store_output(ctx, Op::template call<double>(ctx, xs));
}

template <typename Op>
void library_bwd(KernelCtx& ctx) {
  nary_bwd(ctx, [&ctx](auto& xs) { return Op::template call<var>(ctx, xs); });
}

template <typename Op>
void register_library(uint16_t opcode) {
  register_kernel(opcode, Kernel{library_fwd<Op>, library_bwd<Op>, nullptr});
}

template <typename S>
MapMat<S> matrix_at(std::vector<Vec<S>>& xs, size_t k, int64_t rows,
                    int64_t cols) {
  return MapMat<S>(xs[k].data(), rows, cols);
}

// A function returning a tuple of matrices and vectors writes each result
// column-major after the one before it. Forward and backward call Stan
// Math's tuple-returning function, so the results share one factorization
// and its reverse pass, as they do in CmdStan.
template <typename Tuple, typename F>
void for_each_part(Tuple&& parts, F&& f) {
  int64_t offset = 0;
  std::apply(
      [&](auto&&... part) { ((f(part, offset), offset += part.size()), ...); },
      std::forward<Tuple>(parts));
}

template <typename Op>
void packed_fwd(KernelCtx& ctx) {
  const auto store = [&ctx](const auto& parts) {
    for_each_part(parts, [&ctx](const auto& part, int64_t offset) {
      const Eigen::MatrixXd v = stan::math::value_of(part);
      std::copy(v.data(), v.data() + v.size(), ctx.out.data + offset);
    });
  };
  auto xs = load_inputs<double>(ctx);
  store(Op::template call<double>(ctx, xs));
}

template <typename Op>
void packed_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  stan::math::nested_rev_autodiff nested;
  auto xs = load_inputs<var>(ctx);
  const auto parts = Op::template call<var>(ctx, xs);
  var j = 0;
  for_each_part(parts, [&](const auto& part, int64_t offset) {
    const Eigen::Map<const Eigen::MatrixXd> seed(ctx.out_adj_vec.data + offset,
                                                 part.rows(), part.cols());
    j += stan::math::sum(stan::math::elt_multiply(part, seed));
  });
  stan::math::grad(j.vi_);
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.in_adj[0].data[i] += xs[0](i).adj();
}

template <typename Op>
void register_packed(uint16_t opcode) {
  register_kernel(opcode, Kernel{packed_fwd<Op>, packed_bwd<Op>, nullptr});
}

}  // namespace
}  // namespace stanli

#endif  // STANLI_KERNELS_LIBRARY_FNS_IMPL_HPP
