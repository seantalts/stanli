// Runtime kernels for the row-panel tiling pass (stanlir_row_panel.cpp).
// Compiled via unity_stanlir_run.cpp so unity_stanlir_passes.cpp avoids
// Eigen and Stan Math headers.

#include <stanli/dense_blas.hpp>
#include <stanli/row_panel.hpp>

#include <stan/math/prim/err/check_bounded.hpp>
#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace stanli {
namespace ir {

// Zero-copy strided GEMM: Out(rows, cb) = X[r0:r0+rows, :](ld=N) * B(ca, cb)
void rp_gemm_fwd(KernelCtx& ctx) {
  const auto* d = static_cast<const RowPanelGemmDesc*>(ctx.udata);
  const int64_t p = static_cast<int64_t>(ctx.in[2].data[0]);
  const int64_t r0 = d->base_row + p * d->B_n;
  const int64_t rows = d->rows;
  const double* Xp = ctx.in[0].data + r0;
  const double* B = ctx.in[1].data;
  double* Out = ctx.out.data;
  if (dense_blas::use_gemm(rows, d->cb, d->ca) &&
      dense_blas::gemm(false, false, rows, d->cb, d->ca, 1.0, Xp, d->N, B,
                       d->ca, 0.0, Out, rows)) {
    return;
  }
  Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Xm(
      Xp, rows, d->ca, Eigen::OuterStride<>(d->N));
  Eigen::Map<const Eigen::MatrixXd> Bm(B, d->ca, d->cb);
  Eigen::Map<Eigen::MatrixXd>(Out, rows, d->cb).noalias() = Xm * Bm;
}

void rp_gemm_bwd(KernelCtx& ctx) {
  const auto* d = static_cast<const RowPanelGemmDesc*>(ctx.udata);
  const int64_t p = static_cast<int64_t>(ctx.in[2].data[0]);
  const int64_t r0 = d->base_row + p * d->B_n;
  const int64_t rows = d->rows;
  const double* Xp = ctx.in[0].data + r0;
  const double* B = ctx.in[1].data;
  const double* dO = ctx.out_adj_vec.data;
  if (ctx.in_adj[0].data) {
    double* dXp = ctx.in_adj[0].data + r0;
    if (!(dense_blas::use_gemm(rows, d->ca, d->cb) &&
          dense_blas::gemm(false, true, rows, d->ca, d->cb, 1.0, dO, rows, B,
                           d->ca, 1.0, dXp, d->N))) {
      Eigen::Map<const Eigen::MatrixXd> dOm(dO, rows, d->cb);
      Eigen::Map<const Eigen::MatrixXd> Bm(B, d->ca, d->cb);
      Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>(
          dXp, rows, d->ca, Eigen::OuterStride<>(d->N))
          .noalias() += dOm * Bm.transpose();
    }
  }
  if (ctx.in_adj[1].data) {
    double* dB = ctx.in_adj[1].data;
    if (!(dense_blas::use_gemm(d->ca, d->cb, rows) &&
          dense_blas::gemm(true, false, d->ca, d->cb, rows, 1.0, Xp, d->N, dO,
                           rows, 1.0, dB, d->ca))) {
      Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Xm(
          Xp, rows, d->ca, Eigen::OuterStride<>(d->N));
      Eigen::Map<const Eigen::MatrixXd> dOm(dO, rows, d->cb);
      Eigen::Map<Eigen::MatrixXd>(dB, d->ca, d->cb).noalias() +=
          Xm.transpose() * dOm;
    }
  }
}

// Zero-copy strided MATVEC: Out(rows) = X[r0:r0+rows, :](ld=N) * beta(ca)
void rp_matvec_fwd(KernelCtx& ctx) {
  const auto* d = static_cast<const RowPanelGemmDesc*>(ctx.udata);
  const int64_t p = static_cast<int64_t>(ctx.in[2].data[0]);
  const int64_t r0 = d->base_row + p * d->B_n;
  const int64_t rows = d->rows;
  const double* Xp = ctx.in[0].data + r0;
  const double* beta = ctx.in[1].data;
  double* Out = ctx.out.data;
  if (dense_blas::use_gemv(rows, d->ca) &&
      dense_blas::gemv(false, rows, d->ca, 1.0, Xp, d->N, beta, 0.0, Out)) {
    return;
  }
  Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Xm(
      Xp, rows, d->ca, Eigen::OuterStride<>(d->N));
  Eigen::Map<const Eigen::VectorXd> bm(beta, d->ca);
  Eigen::Map<Eigen::VectorXd>(Out, rows).noalias() = Xm * bm;
}

void rp_matvec_bwd(KernelCtx& ctx) {
  const auto* d = static_cast<const RowPanelGemmDesc*>(ctx.udata);
  const int64_t p = static_cast<int64_t>(ctx.in[2].data[0]);
  const int64_t r0 = d->base_row + p * d->B_n;
  const int64_t rows = d->rows;
  const double* Xp = ctx.in[0].data + r0;
  const double* beta = ctx.in[1].data;
  const double* dO = ctx.out_adj_vec.data;
  if (ctx.in_adj[0].data) {
    double* dXp = ctx.in_adj[0].data + r0;
    const int64_t ca = d->ca;
    const int64_t ld = d->N;
    for (int64_t j = 0; j < ca; ++j) {
      const double bj = beta[j];
      double* __restrict col = dXp + j * ld;
      for (int64_t r = 0; r < rows; ++r) col[r] += dO[r] * bj;
    }
  }
  if (ctx.in_adj[1].data) {
    double* dB = ctx.in_adj[1].data;
    if (!(dense_blas::use_gemv(rows, d->ca) &&
          dense_blas::gemv(true, rows, d->ca, 1.0, Xp, d->N, dO, 1.0, dB))) {
      Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Xm(
          Xp, rows, d->ca, Eigen::OuterStride<>(d->N));
      Eigen::Map<const Eigen::VectorXd> dOm(dO, rows);
      Eigen::Map<Eigen::VectorXd>(dB, d->ca).noalias() += Xm.transpose() * dOm;
    }
  }
}

// Column-major row slice: Out(rows, cols) = X[r0:r0+rows, :]
void rp_slice_fwd(KernelCtx& ctx) {
  const auto* d = static_cast<const RowPanelSliceDesc*>(ctx.udata);
  const int64_t p = static_cast<int64_t>(ctx.in[1].data[0]);
  const int64_t r0 = d->base_row + p * d->B_n;
  const int64_t rows = d->rows;
  const double* X = ctx.in[0].data;
  double* Out = ctx.out.data;
  for (int64_t c = 0; c < d->cols; ++c) {
    std::memcpy(Out + c * rows, X + r0 + c * d->N,
                static_cast<size_t>(rows) * sizeof(double));
  }
}

void rp_slice_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const auto* d = static_cast<const RowPanelSliceDesc*>(ctx.udata);
  const int64_t p = static_cast<int64_t>(ctx.in[1].data[0]);
  const int64_t r0 = d->base_row + p * d->B_n;
  const int64_t rows = d->rows;
  double* dX = ctx.in_adj[0].data;
  const double* dO = ctx.out_adj_vec.data;
  for (int64_t c = 0; c < d->cols; ++c) {
    double* dst = dX + r0 + c * d->N;
    const double* src = dO + c * rows;
    for (int64_t r = 0; r < rows; ++r) dst[r] += src[r];
  }
}

// Direct column-major categorical_logit row-panel kernel matching
// runtime/kernels/message.cpp (`categorical_row_value` /
// `categorical_row_adjoint`) bit-for-bit without any row-major transpose copy.
// in[0] = y (rows), in[1] = V (rows x K, column-major).
// out = scalar sum of row log-pmfs accumulated in ascending row order.
void rp_cat_logit_fwd(KernelCtx& ctx) {
  static constexpr const char* kFn = "categorical_logit_lpmf";
  const auto* d = static_cast<const RowPanelCatLogitDesc*>(ctx.udata);
  const int64_t rows = d->rows;
  const int64_t K = d->K;
  const double* y = ctx.in[0].data;
  const double* V = ctx.in[1].data;
  const bool vo = values_only(ctx);
  double stack_buf[32];
  std::vector<double> heap_buf;
  double* buf_ptr = stack_buf;
  if (K > 32) {
    heap_buf.resize(static_cast<size_t>(K));
    buf_ptr = heap_buf.data();
  }
  Eigen::Map<Eigen::VectorXd> row_buf(buf_ptr, static_cast<Eigen::Index>(K));
  double total = 0.0;
  for (int64_t r = 0; r < rows; ++r) {
    const int outcome = static_cast<int>(y[r]);
    for (int64_t k = 0; k < K; ++k) row_buf[k] = V[r + k * rows];
    stan::math::check_bounded(kFn, "categorical outcome out of support",
                              outcome, 1, K);
    stan::math::check_finite(kFn, "log odds parameter", row_buf);
    const double normalizer = stan::math::log_sum_exp(row_buf);
    if (!vo) ctx.scratch[r] = normalizer;
    const double term = row_buf.coeff(outcome - 1) - normalizer;
    total = (r == 0) ? term : total + term;
  }
  ctx.out.data[0] = total;
}

void rp_cat_logit_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[1].data) return;
  const auto* d = static_cast<const RowPanelCatLogitDesc*>(ctx.udata);
  const int64_t rows = d->rows;
  const int64_t K = d->K;
  const double* y = ctx.in[0].data;
  const double* V = ctx.in[1].data;
  double* dV = ctx.in_adj[1].data;
  const double out_adj = ctx.out_adj;
  for (int64_t r = 0; r < rows; ++r) {
    const int outcome = static_cast<int>(y[r]);
    const double normalizer = ctx.scratch[r];
    dV[r + static_cast<int64_t>(outcome - 1) * rows] += out_adj;
    double normalizer_adj = 0.0;
    normalizer_adj -= out_adj;
    for (int64_t k = 0; k < K; ++k) {
      dV[r + k * rows] +=
          normalizer_adj * std::exp(V[r + k * rows] - normalizer);
    }
  }
}

BackwardPrimalReads rp_cat_logit_reads(uint8_t, uint8_t, int) {
  // Forward reads y (0) and V (1); backward reads y (0) and V (1) plus scratch.
  return BackwardPrimalReads{0x3, 0x0};
}

}  // namespace ir
}  // namespace stanli
