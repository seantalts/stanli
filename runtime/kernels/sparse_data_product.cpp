// The sparse paths of OP_MATVEC and OP_GEMM (sparse_data_product.hpp).
//
// The forward adds the terms of each output element in ascending order of
// the column of X, starting from +0.0. The pullback of a matrix-vector
// product splits each column's sum over four partial sums, so its adds do
// not wait on each other. Neither order is the dense kernel's in general,
// so on finite inputs the results can differ from it by a few ULP.
//
// A different order can also overflow where the other does not: with
// M = DBL_MAX, M + M - M - M is +inf in one order and 0 in another, in
// either direction between the two kernels. So the sparse kernels run only
// on operands that no order can overflow. The pass compresses only an X
// whose entries are at most kSparseMaxEntry in magnitude, and the kernels
// leave to the dense kernel any beta, B, output adjoint or starting adjoint
// above kSparseMaxOperand, along with every NaN and infinity. A sum then has
// at most rows * cols <= 2^31 terms of at most 1e290 each, and every partial
// sum in any order stays below about 2.2e299, far from DBL_MAX.

// The sign of a zero sum is the other place where the order shows. It
// changes the adjoint only when that adjoint is -0.0, since -0.0 + +0.0 is
// +0.0 and every other adjoint is unchanged by adding a zero of either
// sign. The pullback leaves that case to the dense kernel.
#include <stanli/kernel_types.hpp>
#include <stanli/sparse_data_product.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace stanli {

namespace {

// Whether every element of x[0, n) is at most kSparseMaxOperand in
// magnitude. The comparison is false for a NaN and for an infinity too.
// Written without an early exit so that the compiler vectorizes it.
bool all_bounded(const double* x, int64_t n) {
  uint32_t bad = 0;
  for (int64_t i = 0; i < n; ++i)
    bad |= !(std::fabs(x[i]) <= kSparseMaxOperand);
  return bad == 0;
}

// Whether a[0, na) and b[0, nb) share any element. The sparse kernels write
// their result while they still read their input, so they leave a call
// whose result shares storage with its input to the dense kernel.
bool overlap(const double* a, int64_t na, const double* b, int64_t nb) {
  if (a == nullptr || b == nullptr || na <= 0 || nb <= 0) return false;
  const auto a0 = reinterpret_cast<std::uintptr_t>(a);
  const auto b0 = reinterpret_cast<std::uintptr_t>(b);
  return a0 < b0 + (std::uintptr_t)nb * sizeof(double) &&
         b0 < a0 + (std::uintptr_t)na * sizeof(double);
}

// The site's compressed X, or null when the dense kernel must run. An X that
// was read from the module's data is stale once the runner binds other data
// (InterpRunner::set_data), which the caller may also change in place.
const SparseDataMatrix* sparse_of(const KernelCtx& ctx, int64_t rows,
                                  int64_t cols) {
  const auto* s = static_cast<const SparseDataMatrix*>(ctx.udata);
  if (s == nullptr || ctx.dyn_lengths != 0 || s->rows != rows ||
      s->cols != cols)
    return nullptr;
  if (s->from_data && ctx.eval_state != nullptr && ctx.eval_state->data_rebound)
    return nullptr;
  return s;
}

// out[:, c] = X * b[:, c] for the W columns c of b and out (column-major,
// leading dimensions cols and rows). Each nonzero of X is read once for all
// W columns.
template <int W, bool kIndicator>
void times_block(const SparseDataMatrix& s, const double* b, double* out) {
  const int32_t* start = s.col_start.data();
  const int32_t* row = s.row.data();
  const double* value = s.value.data();
  for (int c = 0; c < W; ++c)
    std::fill(out + c * s.rows, out + (c + 1) * s.rows, 0.0);
  for (int64_t j = 0; j < s.cols; ++j) {
    double bj[W];
    for (int c = 0; c < W; ++c) bj[c] = b[c * s.cols + j];
    for (int32_t k = start[j]; k < start[j + 1]; ++k) {
      double* o = out + row[k];
      if (kIndicator) {
        for (int c = 0; c < W; ++c) o[c * s.rows] += bj[c];
      } else {
        const double v = value[k];
        for (int c = 0; c < W; ++c) o[c * s.rows] += v * bj[c];
      }
    }
  }
}

// sum[:, c] = X' * d[:, c] for the W columns c of d and sum. With W == 1,
// four partial sums keep the adds of one column from waiting on each other.
template <int W, bool kIndicator>
void transpose_times_block(const SparseDataMatrix& s, const double* d,
                           double* sum) {
  const int32_t* start = s.col_start.data();
  const int32_t* row = s.row.data();
  const double* value = s.value.data();
  constexpr int kLanes = W == 1 ? 4 : 1;
  for (int64_t j = 0; j < s.cols; ++j) {
    double acc[kLanes][W] = {};
    int32_t k = start[j];
    const int32_t end = start[j + 1];
    // Written as a difference: k + kLanes could overflow near INT32_MAX.
    for (; end - k >= kLanes; k += kLanes)
      for (int l = 0; l < kLanes; ++l) {
        const double* dr = d + row[k + l];
        const double v = kIndicator ? 1.0 : value[k + l];
        for (int c = 0; c < W; ++c)
          acc[l][c] += kIndicator ? dr[c * s.rows] : v * dr[c * s.rows];
      }
    for (; k < end; ++k) {
      const double* dr = d + row[k];
      const double v = kIndicator ? 1.0 : value[k];
      for (int c = 0; c < W; ++c)
        acc[0][c] += kIndicator ? dr[c * s.rows] : v * dr[c * s.rows];
    }
    for (int c = 0; c < W; ++c) {
      double total = acc[0][c];
      if constexpr (kLanes == 4)
        total = (acc[0][c] + acc[1][c]) + (acc[2][c] + acc[3][c]);
      sum[c * s.cols + j] = total;
    }
  }
}

// The W-column blocks of an n-column product, widest first.
template <template <int, bool> class Block>
void by_blocks(const SparseDataMatrix& s, int64_t n, const double* in,
               int64_t in_ld, double* out, int64_t out_ld) {
  int64_t c = 0;
  auto run = [&](auto width) {
    constexpr int W = decltype(width)::value;
    for (; c + W <= n; c += W) {
      if (s.indicator)
        Block<W, true>::run(s, in + c * in_ld, out + c * out_ld);
      else
        Block<W, false>::run(s, in + c * in_ld, out + c * out_ld);
    }
  };
  run(std::integral_constant<int, 8>{});
  run(std::integral_constant<int, 4>{});
  run(std::integral_constant<int, 2>{});
  run(std::integral_constant<int, 1>{});
}

template <int W, bool kIndicator>
struct Times {
  static void run(const SparseDataMatrix& s, const double* b, double* out) {
    times_block<W, kIndicator>(s, b, out);
  }
};
template <int W, bool kIndicator>
struct TransposeTimes {
  static void run(const SparseDataMatrix& s, const double* d, double* sum) {
    transpose_times_block<W, kIndicator>(s, d, sum);
  }
};

// The forward of X times nb columns (OP_MATVEC: nb == 1).
bool sparse_forward(KernelCtx& ctx, int64_t nb) {
  const SparseDataMatrix* s = sparse_of(ctx, ctx.idata[0], ctx.idata[1]);
  if (s == nullptr) return false;
  const double* b = ctx.in[1].data;
  double* out = ctx.out.data;
  if (overlap(out, s->rows * nb, b, s->cols * nb) ||
      !all_bounded(b, s->cols * nb))
    return false;
  by_blocks<Times>(*s, nb, b, s->cols, out, s->rows);
  return true;
}

// The pullback of X times nb columns into the adjoint of B.
bool sparse_backward(KernelCtx& ctx, int64_t nb) {
  const SparseDataMatrix* s = sparse_of(ctx, ctx.idata[0], ctx.idata[1]);
  if (s == nullptr || ctx.in_adj[0].data != nullptr) return false;
  const double* d = ctx.out_adj_vec.data;
  double* adj = ctx.in_adj[1].data;
  if (adj == nullptr) return true;
  if (overlap(adj, s->cols * nb, d, s->rows * nb) ||
      !all_bounded(d, s->rows * nb))
    return false;
  const int64_t n = s->cols * nb;
  ScratchMark scratch(ctx_scratch(ctx));
  double* sum = scratch.alloc<double>((size_t)n);
  by_blocks<TransposeTimes>(*s, nb, d, s->rows, sum, s->cols);
  // Left to the dense kernel, with adj unchanged: a starting adjoint above
  // kSparseMaxOperand, to which adding the sum could overflow in one order
  // and not the other, and a zero sum meeting a -0.0 adjoint, whose sign
  // then depends on the order.
  uint32_t dense = 0;
  for (int64_t i = 0; i < n; ++i)
    dense |= !(std::fabs(adj[i]) <= kSparseMaxOperand) |
             (sum[i] == 0.0 && adj[i] == 0.0 && std::signbit(adj[i]));
  if (dense != 0) return false;
  for (int64_t i = 0; i < n; ++i) adj[i] += sum[i];
  return true;
}

}  // namespace

// OP_MATVEC: idata = {rows, cols}, in = {X, beta}.
bool sparse_matvec_forward(KernelCtx& ctx) { return sparse_forward(ctx, 1); }
bool sparse_matvec_backward(KernelCtx& ctx) { return sparse_backward(ctx, 1); }

// OP_GEMM: idata = {rows of X, cols of X, cols of B}, in = {X, B}.
bool sparse_gemm_forward(KernelCtx& ctx) {
  return sparse_forward(ctx, ctx.idata[2]);
}
bool sparse_gemm_backward(KernelCtx& ctx) {
  return sparse_backward(ctx, ctx.idata[2]);
}

}  // namespace stanli
