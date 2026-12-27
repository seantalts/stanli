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
  if (s == nullptr || s->rows != rows || s->cols != cols) return nullptr;
  if (s->from_data && ctx.eval_state != nullptr && ctx.eval_state->data_rebound)
    return nullptr;
  return s;
}

// out[:, c] = X * b[:, c] for the W columns c of b and out (column-major,
// leading dimensions b_ld and out_ld). Each nonzero of X is read once for all
// W columns. For W > 1, accumulates into a contiguous row-major tile out_rm
// (rows x W) so every nonzero updates adjacent doubles instead of striding
// across W cache lines, then transposes out_rm into column-major out.
template <int W, bool kIndicator>
void times_block(const SparseDataMatrix& s, const double* b, int64_t b_ld,
                 double* out, int64_t out_ld, double* __restrict out_rm) {
  const int32_t* __restrict start = s.col_start.data();
  const int32_t* __restrict row = s.row.data();
  const double* __restrict value = s.value.data();
  if constexpr (W == 1) {
    std::fill(out, out + s.rows, 0.0);
    for (int64_t j = 0; j < s.cols; ++j) {
      const double bj = b[j];
      for (int32_t k = start[j]; k < start[j + 1]; ++k) {
        if constexpr (kIndicator)
          out[row[k]] += bj;
        else
          out[row[k]] += value[k] * bj;
      }
    }
    return;
  }
  std::fill_n(out_rm, s.rows * W, 0.0);
  for (int64_t j = 0; j < s.cols; ++j) {
    double bj[W];
    for (int c = 0; c < W; ++c) bj[c] = b[c * b_ld + j];
    const int32_t end = start[j + 1];
    for (int32_t k = start[j]; k < end; ++k) {
      double* __restrict o = out_rm + static_cast<int64_t>(row[k]) * W;
      if constexpr (kIndicator) {
        for (int c = 0; c < W; ++c) o[c] += bj[c];
      } else {
        const double v = value[k];
        for (int c = 0; c < W; ++c) o[c] += v * bj[c];
      }
    }
  }
  for (int c = 0; c < W; ++c) {
    double* __restrict oc = out + c * out_ld;
    for (int64_t r = 0; r < s.rows; ++r) oc[r] = out_rm[r * W + c];
  }
}

// sum[:, c] = X' * d[:, c] for the W columns c of d and sum. With W == 1,
// four partial sums keep the adds of one column from waiting on each other.
// For W > 1, packs d into a contiguous row-major tile d_rm (rows x W), uses
// two partial sums per lane for ILP with contiguous SIMD loads, and writes
// into a contiguous row-major tile sum_rm (cols x W) before scattering/adding
// into column-major `out`. When `accumulate` is true, adds into `out`;
// otherwise overwrites `out`.
template <int W, bool kIndicator>
void transpose_times_block(const SparseDataMatrix& s, const double* d,
                           int64_t d_ld, double* out, int64_t out_ld,
                           double* __restrict work, bool accumulate) {
  const int32_t* __restrict start = s.col_start.data();
  const int32_t* __restrict row = s.row.data();
  const double* __restrict value = s.value.data();
  if constexpr (W == 1) {
    constexpr int kLanes = 4;
    for (int64_t j = 0; j < s.cols; ++j) {
      double acc[kLanes] = {};
      int32_t k = start[j];
      const int32_t end = start[j + 1];
      // Written as a difference: k + kLanes could overflow near INT32_MAX.
      for (; end - k >= kLanes; k += kLanes)
        for (int l = 0; l < kLanes; ++l) {
          const double dr = d[row[k + l]];
          acc[l] += kIndicator ? dr : value[k + l] * dr;
        }
      for (; k < end; ++k) {
        const double dr = d[row[k]];
        acc[0] += kIndicator ? dr : value[k] * dr;
      }
      const double total = (acc[0] + acc[1]) + (acc[2] + acc[3]);
      if (accumulate)
        out[j] += total;
      else
        out[j] = total;
    }
    return;
  }
  double* __restrict d_rm = work;
  double* __restrict sum_rm = work + s.rows * W;
  for (int c = 0; c < W; ++c) {
    const double* __restrict dc = d + c * d_ld;
    for (int64_t r = 0; r < s.rows; ++r) d_rm[r * W + c] = dc[r];
  }
  constexpr int kLanes = 2;
  for (int64_t j = 0; j < s.cols; ++j) {
    double acc0[W] = {};
    double acc1[W] = {};
    int32_t k = start[j];
    const int32_t end = start[j + 1];
    // Written as a difference: k + kLanes could overflow near INT32_MAX.
    for (; end - k >= kLanes; k += kLanes) {
      const double* __restrict dr0 = d_rm + static_cast<int64_t>(row[k]) * W;
      const double* __restrict dr1 =
          d_rm + static_cast<int64_t>(row[k + 1]) * W;
      if constexpr (kIndicator) {
        for (int c = 0; c < W; ++c) {
          acc0[c] += dr0[c];
          acc1[c] += dr1[c];
        }
      } else {
        const double v0 = value[k];
        const double v1 = value[k + 1];
        for (int c = 0; c < W; ++c) {
          acc0[c] += v0 * dr0[c];
          acc1[c] += v1 * dr1[c];
        }
      }
    }
    for (; k < end; ++k) {
      const double* __restrict dr = d_rm + static_cast<int64_t>(row[k]) * W;
      if constexpr (kIndicator) {
        for (int c = 0; c < W; ++c) acc0[c] += dr[c];
      } else {
        const double v = value[k];
        for (int c = 0; c < W; ++c) acc0[c] += v * dr[c];
      }
    }
    double* __restrict sj = sum_rm + j * W;
    for (int c = 0; c < W; ++c) sj[c] = acc0[c] + acc1[c];
  }
  if (accumulate) {
    for (int c = 0; c < W; ++c) {
      double* __restrict oc = out + c * out_ld;
      for (int64_t j = 0; j < s.cols; ++j) oc[j] += sum_rm[j * W + c];
    }
  } else {
    for (int c = 0; c < W; ++c) {
      double* __restrict oc = out + c * out_ld;
      for (int64_t j = 0; j < s.cols; ++j) oc[j] = sum_rm[j * W + c];
    }
  }
}

// The W-column blocks of an n-column product, widest first. Keeps W=10 for
// single-pass 10-column matrices, W=4 for SIMD-width tiles, W=2 to preserve
// the 2-lane pullback reduction order for 2-column blocks, and W=1 for
// matvec/tails (eliminating only the redundant W=8 template instantiation).
template <template <int, bool> class Block>
void by_blocks(const SparseDataMatrix& s, int64_t n, const double* in,
               int64_t in_ld, double* out, int64_t out_ld, double* work,
               bool accumulate = false) {
  int64_t c = 0;
  auto run = [&](auto width) {
    constexpr int W = decltype(width)::value;
    for (; c + W <= n; c += W) {
      if (s.indicator)
        Block<W, true>::run(s, in + c * in_ld, in_ld, out + c * out_ld, out_ld,
                            work, accumulate);
      else
        Block<W, false>::run(s, in + c * in_ld, in_ld, out + c * out_ld, out_ld,
                             work, accumulate);
    }
  };
  run(std::integral_constant<int, 10>{});
  run(std::integral_constant<int, 4>{});
  run(std::integral_constant<int, 2>{});
  run(std::integral_constant<int, 1>{});
}

template <int W, bool kIndicator>
struct Times {
  static void run(const SparseDataMatrix& s, const double* b, int64_t b_ld,
                  double* out, int64_t out_ld, double* work, bool) {
    times_block<W, kIndicator>(s, b, b_ld, out, out_ld, work);
  }
};
template <int W, bool kIndicator>
struct TransposeTimes {
  static void run(const SparseDataMatrix& s, const double* d, int64_t d_ld,
                  double* out, int64_t out_ld, double* work, bool accumulate) {
    transpose_times_block<W, kIndicator>(s, d, d_ld, out, out_ld, work,
                                         accumulate);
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
  if (nb == 1) {
    by_blocks<Times>(*s, 1, b, s->cols, out, s->rows, nullptr);
    return true;
  }
  ScratchMark scratch(ctx_scratch(ctx));
  const int64_t tile_w = std::min<int64_t>(nb, 10);
  double* work = scratch.alloc<double>(static_cast<size_t>(s->rows * tile_w));
  by_blocks<Times>(*s, nb, b, s->cols, out, s->rows, work);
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
  const int64_t tile_w = std::min<int64_t>(nb, 10);
  double* work = nb == 1 ? nullptr
                         : scratch.alloc<double>(static_cast<size_t>(
                               (s->rows + s->cols) * tile_w));
  // Fast path: when no starting adjoint is above kSparseMaxOperand or -0.0,
  // neither overflow nor signed-zero ambiguity can occur, so we accumulate
  // directly from the contiguous row-major tile without allocating `sum`.
  uint32_t adj_bad = 0;
  for (int64_t i = 0; i < n; ++i)
    adj_bad |= !(std::fabs(adj[i]) <= kSparseMaxOperand) |
               (adj[i] == 0.0 && std::signbit(adj[i]));
  if (adj_bad == 0) {
    by_blocks<TransposeTimes>(*s, nb, d, s->rows, adj, s->cols, work,
                              /*accumulate=*/true);
    return true;
  }
  double* sum = scratch.alloc<double>((size_t)n);
  by_blocks<TransposeTimes>(*s, nb, d, s->rows, sum, s->cols, work,
                            /*accumulate=*/false);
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
