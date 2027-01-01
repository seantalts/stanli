// Shared by the library kernels whose backward runs in double, with no
// autodiff tape: library_ginv.cpp, library_matrix_exp.cpp, library_qr.cpp,
// library_spectral.cpp and library_special.cpp. Each forward is Stan Math's
// prim function on doubles. Each backward is the pullback that Stan Math's
// reverse mode applies, written out in double. This header holds the Eigen
// maps over the inputs, the seeds and the input adjoints. It includes no
// reverse-mode header, so these translation units compile without Stan
// Math's var types.
#ifndef STANLI_KERNELS_LIBRARY_DOUBLE_HPP
#define STANLI_KERNELS_LIBRARY_DOUBLE_HPP

#include <stanli/optable.hpp>

#include <stan/math/prim/fun/Eigen.hpp>

#include <algorithm>
#include <cstdint>

namespace stanli {
void register_library_special_kernels();
void register_library_matrix_exp_kernels();
void register_library_qr_kernels();
void register_library_spectral_kernels();
void register_library_ginv_kernels();

namespace libdbl {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using CMat = Eigen::Map<const MatD>;
using AdjMat = Eigen::Map<MatD>;

// Input k as a rows x cols column-major matrix.
inline CMat in_mat(const KernelCtx& ctx, int k, int64_t rows, int64_t cols) {
  return CMat(ctx.in[k].data, rows, cols);
}
// The seed of the matrix output that starts at `offset` in the output.
inline CMat seed_mat(const KernelCtx& ctx, int64_t offset, int64_t rows,
                     int64_t cols) {
  return CMat(ctx.out_adj_vec.data + offset, rows, cols);
}
// The forward output that starts at `offset`.
inline CMat out_mat(const KernelCtx& ctx, int64_t offset, int64_t rows,
                    int64_t cols) {
  return CMat(ctx.out.data + offset, rows, cols);
}
// The adjoint of input k. Only valid when ctx.in_adj[k].data is set.
inline AdjMat adj_mat(KernelCtx& ctx, int k, int64_t rows, int64_t cols) {
  return AdjMat(ctx.in_adj[k].data, rows, cols);
}
// Write a matrix result column-major at `offset` in the output.
template <typename M>
void store_out(KernelCtx& ctx, int64_t offset, const M& m) {
  const MatD v = m;
  std::copy(v.data(), v.data() + v.size(), ctx.out.data + offset);
}

}  // namespace libdbl
}  // namespace stanli

#endif  // STANLI_KERNELS_LIBRARY_DOUBLE_HPP
