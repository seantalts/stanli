// Products X * beta and X * B whose left operand X is a data matrix with
// many zeros. A pass (stanlir_sparse_mv.cpp) compresses such an X while the
// program is prepared and attaches it to the OP_MATVEC or OP_GEMM site as
// its udata. The kernels (sparse_data_product.cpp) then visit only the
// nonzeros of X, in both the forward and the pullback.
//
// The compressed form is only a shortcut. The site keeps X as its first
// operand, so a kernel can always run the dense product instead, and it
// does so whenever skipping zeros could change the result: IEEE-754 gives
// 0 * inf = NaN and 0 * NaN = NaN, so a non-finite entry of beta, of B or
// of the output adjoint makes the kernel take the dense path. The pass never
// compresses an X that holds a non-finite value. Sums in a different order
// can overflow where the dense ones do not, or the other way around, so the
// kernels run only on operands that keep every order finite
// (kSparseMaxEntry, kSparseMaxOperand). The kernel also takes the dense path
// when a zero sum meets a -0.0 adjoint, and when the runner has bound data
// other than the module's own to an X that the pass read from the module's
// data.
#ifndef STANLI_SPARSE_DATA_PRODUCT_HPP
#define STANLI_SPARSE_DATA_PRODUCT_HPP

#include <cstdint>
#include <memory>
#include <vector>

namespace stanli {

struct KernelCtx;

// The largest magnitude of an entry of a compressed X, and of a beta, B,
// output adjoint or starting adjoint that the sparse kernels accept. A sum
// has at most 2^31 terms (rows * cols fits an int32), so with these bounds
// every partial sum, in any order, stays below about 2.2e299 and the sparse
// and dense kernels both give finite results.
constexpr double kSparseMaxEntry = 1e140;
constexpr double kSparseMaxOperand = 1e150;

// X in compressed sparse column form: the nonzeros of column j are at
// positions [col_start[j], col_start[j + 1]) of `row` and `value`, in
// ascending row order. When `indicator` is set, every nonzero is exactly
// 1.0 and `value` is empty.
struct SparseDataMatrix {
  int64_t rows = 0;
  int64_t cols = 0;
  bool indicator = false;
  // X was read from the module's data (an Arg), not from its constant pool.
  // The kernels use the compressed form only while that data is bound
  // (EvalState::data_rebound).
  bool from_data = false;
  std::vector<int32_t> col_start;
  std::vector<int32_t> row;
  std::vector<double> value;
  int64_t nnz() const { return (int64_t)row.size(); }
};

// When a sparse product pays for an X of this shape and nonzero count.
// sparse_product_limits gives the measured limits for a product's shape.
struct SparseProductLimits {
  // Smallest X (rows * cols) worth compressing.
  int64_t min_elems = 1024;
  // Largest nonzero fraction, for a general X and for a 0/1 X.
  double max_density = 0.15;
  double max_indicator_density = 0.2;
};

// The limits for X (rows x cols) times a matrix of `cb` columns (1 for a
// vector), from tools/bench_sparse_product.cpp on Apple M-series. A sparse
// product of a vector costs about 0.6 to 1 ns per nonzero, forward plus
// pullback; the dense one about 0.15 ns per entry, and about 0.05 ns where
// it calls BLAS (the shapes of dense_blas.cpp's thresholds). With 4 or more
// columns the sparse product reads each nonzero once for 4 or 8 of them,
// but a dense product that calls BLAS for a matrix is faster still. Each
// limit keeps a margin of at least 1.2x over the measured breakeven.
SparseProductLimits sparse_product_limits(int64_t rows, int64_t cols,
                                          int64_t cb);

// X (column-major, rows x cols) compressed, or null when X holds a
// non-finite value or one above kSparseMaxEntry in magnitude, is too small or
// too dense for `limits`, or has more entries than an int32 index can name.
std::shared_ptr<SparseDataMatrix> compress_sparse_data_matrix(
    const double* x, int64_t rows, int64_t cols,
    const SparseProductLimits& limits = {});

// The kernels' sparse paths for OP_MATVEC and OP_GEMM, given the site's
// SparseDataMatrix as ctx.udata. Each returns false when the dense kernel
// must run instead. A pullback that returns false has written nothing; a
// forward may have written its output, which the dense kernel overwrites.
bool sparse_matvec_forward(KernelCtx& ctx);
bool sparse_matvec_backward(KernelCtx& ctx);
bool sparse_gemm_forward(KernelCtx& ctx);
bool sparse_gemm_backward(KernelCtx& ctx);

}  // namespace stanli

#endif  // STANLI_SPARSE_DATA_PRODUCT_HPP
