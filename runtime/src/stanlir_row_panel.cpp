// General row-panel tiling pass (`kForRowPanel` +
// `pass_detail_row_panel_tile`).
//
// Pattern-matches row-independent forward DAGs rooted at OP_GEMM / OP_MATVEC
// feeding a row-wise TargetAdd sink (e.g. categorical_logit, stdlib densities,
// dot_self, or a row-wise For(1..N) observation loop), and rewrites them into
// a forward `For(0, n_full - 1)` loop marked `kForRowPanel` (plus a static tail
// panel if N % B_n != 0).
//
// Every sunk O(N) / O(N * K) intermediate shrinks to O(B_n) / O(B_n * K) to
// stay resident in L1/L2 cache, while boundary OP_GEMM / OP_MATVEC kernels
// read column-major X[r0:r1, :] zero-copy with leading dimension ldX = N.
// Reverse AD fuses forward + immediate backward per panel (`plan_fused_loops`),
// reducing peak intermediate and tape memory to O(1) w.r.t. N while preserving
// exact ascending row order for domain/reject checks and TargetAdd.
//
// Compiled via unity_stanlir_passes.cpp.

#include <stanli/dense_blas.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_ops.hpp>
#include <stanli/stdlib_mir.hpp>
#include "stanlir_passes_internal.hpp"

#include <stan/math/prim/err/check_bounded.hpp>
#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stanli {
namespace ir {

namespace {
namespace rp_detail {

// Shape metadata stored in KernelSite::udata for row-panel kernels.
struct RowPanelGemmDesc {
  int64_t N = 0;         // total rows of full X (leading dim of column-major X)
  int64_t ca = 0;        // cols of X / rows of B
  int64_t cb = 0;        // cols of B (1 for MATVEC)
  int64_t B_n = 0;       // panel row stride
  int64_t rows = 0;      // rows in this panel (B_n for loop, tail for tail)
  int64_t base_row = 0;  // 0 for full loop, n_full * B_n for tail
};

struct RowPanelSliceDesc {
  int64_t N = 0;
  int64_t cols = 0;
  int64_t B_n = 0;
  int64_t rows = 0;
  int64_t base_row = 0;
};

struct RowPanelCatLogitDesc {
  int64_t rows = 0;
  int64_t K = 0;  // number of categories (columns of column-major V)
};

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

// Returns the number of rows and columns of a rank-1 or rank-2 F64 value, or
// false if not a matrix/vector.
bool get_rc(const Module& m, ValueId v, int64_t* rows, int64_t* cols) {
  const Type& t = m.type(v);
  if (t.elem != Elem::F64) return false;
  if (t.rank == 1 && t.dims[0] > 0) {
    *rows = t.dims[0];
    *cols = 1;
    return true;
  }
  if (t.rank == 2 && t.dims[0] > 0 && t.dims[1] > 0) {
    *rows = t.dims[0];
    *cols = t.dims[1];
    return true;
  }
  return false;
}

bool is_row_major_transpose_gather(const Module& m, const FnInfo& I, OpId oi,
                                   int64_t N, int64_t K) {
  const Op op = m.op(oi);
  if (op.kind != OpKind::Gather || op.n_in != 2 || op.n_out != 1) return false;
  if ((op.law & kGatherRun) != 0) return false;
  const ValueId idx = m.in(op, 1);
  const Type& it = m.type(idx);
  if (it.size() != N * K) return false;
  const OpId id = I.def(idx);
  if (!id.valid()) return false;
  const Op iop = m.op(id);
  if (iop.kind != OpKind::Const) return false;
  if (static_cast<size_t>(iop.aux) + static_cast<size_t>(N * K) > m.pool.size())
    return false;
  for (int64_t r = 0; r < N; ++r) {
    for (int64_t k = 0; k < K; ++k) {
      const double want = static_cast<double>(r + k * N);
      if (m.pool[iop.aux + static_cast<size_t>(r * K + k)] != want)
        return false;
    }
  }
  return true;
}

bool is_pure_panel_elemwise(const Op& op) {
  if (op.n_regions != 0 || op.n_out != 1 || (op.flags & kMayThrow) != 0)
    return false;
  switch (op.kind) {
    case OpKind::Unary:
    case OpKind::Binary:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Reshape:
    case OpKind::Broadcast:
      return true;
    default:
      return false;
  }
}

bool is_elemwise_panel_kernel(const Module& m, const Op& op) {
  if (op.kind != OpKind::CallKernel || op.n_out != 1 ||
      static_cast<KernelCall>(op.sub) != KernelCall::Forward ||
      op.n_regions != 0 || (op.flags & kEffect) != 0)
    return false;
  const KernelSite& s = m.sites[op.aux];
  if (s.stateful || s.make_state || s.udata != nullptr || !s.idata.empty())
    return false;
  if (op.n_in == 1) {
    if (s.opcode == OP_TANHV || s.opcode == OP_INV_LOGIT ||
        s.opcode == OP_NEG || s.opcode == OP_LOGV || s.opcode == OP_EXPV ||
        s.opcode == OP_LOG1M || s.opcode == OP_LOG1P_EXP ||
        s.opcode == OP_SQRT || s.opcode == OP_SQUARE || s.opcode == OP_ABS ||
        is_table_unary(s.opcode)) {
      return true;
    }
    return false;
  }
  if (op.n_in == 2) {
    return s.opcode == OP_ADD || s.opcode == OP_SUB || s.opcode == OP_MUL ||
           s.opcode == OP_DIV;
  }
  return false;
}

// Matches a literal `For(lo, hi)` consumer loop whose body extracts y[r],
// gathers row v[r, :] = Gather(v, {0, N, ..., (K-1)*N} + r), runs
// OP_CATEGORICAL(kCategoricalScalarOutcome | kCategoricalLogit), and adds the
// result directly to target (as in nn_rbm1bJ10 / nn_rbm1bJ100).
bool match_cat_logit_for_consumer(const Module& m, const FnInfo& I, OpId f_oi,
                                  ValueId v_src, int64_t N, int64_t K,
                                  ValueId* y_out) {
  const Op fop = m.op(f_oi);
  if (fop.kind != OpKind::For || (fop.law & kForReverse) || fop.n_out != 0 ||
      fop.n_in != 2 || fop.n_regions != 1)
    return false;
  int64_t lo = 0, hi = -1;
  if (!pass_detail::for_bounds(m, I, fop, &lo, &hi) || hi - lo + 1 != N)
    return false;
  const RegionId br = fop.region_id(0);
  const Region& body = m.region(br);
  if (body.args.size() != 1 || body.ops.size() < 3) return false;
  const ValueId iv = body.args[0];

  OpId cat_oi{}, gather_oi{}, tadd_oi{};
  for (OpId boi : body.ops) {
    const Op bop = m.op(boi);
    if (bop.kind == OpKind::Yield) continue;
    if (bop.kind == OpKind::TargetAdd) {
      if (tadd_oi.valid()) return false;
      tadd_oi = boi;
      continue;
    }
    if (bop.kind == OpKind::CallKernel) {
      if (cat_oi.valid() ||
          static_cast<KernelCall>(bop.sub) != KernelCall::Forward ||
          bop.n_in != 2 || bop.n_out != 1)
        return false;
      const KernelSite& cs = m.sites[bop.aux];
      constexpr uint8_t kNeed = kCategoricalScalarOutcome | kCategoricalLogit;
      if (cs.opcode != OP_CATEGORICAL || (cs.variant & kNeed) != kNeed ||
          (cs.variant & kCategoricalRows) != 0 || cs.stateful || cs.make_state)
        return false;
      cat_oi = boi;
      continue;
    }
    if (bop.kind == OpKind::Gather) {
      if (gather_oi.valid() || bop.n_in != 2 || bop.n_out != 1 ||
          m.in(bop, 0) != v_src || m.type(m.out(bop, 0)).size() != K)
        return false;
      gather_oi = boi;
      continue;
    }
    if (bop.kind == OpKind::Extract || bop.kind == OpKind::Binary ||
        bop.kind == OpKind::Cast || bop.kind == OpKind::Const) {
      continue;
    }
    return false;
  }
  if (!cat_oi.valid() || !gather_oi.valid() || !tadd_oi.valid()) return false;
  const Op cop = m.op(cat_oi);
  if (m.in(m.op(tadd_oi), 0) != m.out(cop, 0)) return false;
  if (m.in(cop, 1) != m.out(m.op(gather_oi), 0)) return false;

  // Verify `r = iv - lo` (or `iv` when lo == 0).
  auto is_row_idx = [&](ValueId id) -> bool {
    if (lo == 0 && id == iv) return true;
    const OpId d = I.def(id);
    if (!d.valid()) return false;
    const Op dop = m.op(d);
    double c = 0.0;
    return dop.kind == OpKind::Binary && (BinaryOp)dop.sub == BinaryOp::ISub &&
           m.in(dop, 0) == iv &&
           pass_detail::const_scalar(m, I, m.in(dop, 1), &c) &&
           c == static_cast<double>(lo);
  };

  // Verify Gather index = {0, N, ..., (K-1)*N} + r.
  const OpId gidx_def = I.def(m.in(m.op(gather_oi), 1));
  if (!gidx_def.valid()) return false;
  const Op gidx_op = m.op(gidx_def);
  if (gidx_op.kind != OpKind::Binary || (BinaryOp)gidx_op.sub != BinaryOp::IAdd)
    return false;
  ValueId col_off{}, r_val{};
  if (is_row_idx(m.in(gidx_op, 1))) {
    col_off = m.in(gidx_op, 0);
    r_val = m.in(gidx_op, 1);
  } else if (is_row_idx(m.in(gidx_op, 0))) {
    col_off = m.in(gidx_op, 1);
    r_val = m.in(gidx_op, 0);
  } else {
    return false;
  }
  const OpId off_def = I.def(col_off);
  if (!off_def.valid() || m.op(off_def).kind != OpKind::Const) return false;
  const Op off_op = m.op(off_def);
  if (m.type(col_off).size() != K ||
      static_cast<size_t>(off_op.aux) + static_cast<size_t>(K) > m.pool.size())
    return false;
  for (int64_t k = 0; k < K; ++k) {
    if (m.pool[off_op.aux + static_cast<size_t>(k)] !=
        static_cast<double>(k * N))
      return false;
  }

  // Unwrap optional Casts on outcome operand 0 -> Extract(y, r).
  ValueId y_cur = m.in(cop, 0);
  for (int step = 0; step < 4; ++step) {
    const OpId d = I.def(y_cur);
    if (!d.valid()) return false;
    const Op dop = m.op(d);
    if (dop.kind == OpKind::Cast && dop.n_in == 1) {
      y_cur = m.in(dop, 0);
      continue;
    }
    if (dop.kind == OpKind::Extract && dop.n_in == 2 && m.in(dop, 1) == r_val &&
        m.type(m.in(dop, 0)).size() == N) {
      *y_out = m.in(dop, 0);
      return true;
    }
    return false;
  }
  return false;
}

bool is_scalar_target_density(const Module& m, const Op& op) {
  if (op.kind != OpKind::CallKernel || op.n_out != 1 ||
      static_cast<KernelCall>(op.sub) != KernelCall::Forward)
    return false;
  const KernelSite& s = m.sites[op.aux];
  if (s.stateful || s.make_state || s.udata != nullptr || !s.idata.empty())
    return false;
  if (m.type(m.out(op, 0)).size() != 1) return false;
  // Require an explicit allowlist of unbounded-support additive log-densities
  // AND verify no whole-call support guard (`sd->support`) or multiplicative
  // reduction (`sd->multiplicative`) is present. Densities with support guards
  // (e.g. uniform_lpdf) short-circuit every element's pullback when any single
  // element is outside support, which panel splitting would break.
  switch (s.opcode) {
    case OP_NORMAL_LPDF:
    case OP_STD_NORMAL_LPDF:
    case OP_STUDENT_T_LPDF:
    case OP_CAUCHY_LPDF:
    case OP_DOUBLE_EXP_LPDF:
    case OP_LOGISTIC_LPDF:
    case OP_BERNOULLI_LOGIT_LPMF:
    case OP_POISSON_LOG_LPMF:
    case OP_NEG_BINOMIAL_2_LOG_LPMF:
      break;
    default:
      return false;
  }
  const StdlibDensity* sd = stdlib_density(s.opcode);
  return sd != nullptr && !sd->multiplicative && !sd->support.has_value();
}

bool is_nonthrowing_panel_kernel(const KernelSite& s) {
  if (s.stateful || s.make_state || s.udata != nullptr) return false;
  switch (s.opcode) {
    case OP_GEMM:
    case OP_MATVEC:
    case OP_DOT:
    case OP_TANHV:
    case OP_INV_LOGIT:
    case OP_NEG:
    case OP_EXPV:
    case OP_SQUARE:
    case OP_ABS:
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_DIV:
      return true;
    default:
      return false;
  }
}

bool op_may_throw_panel(const Module& m, const Op& op) {
  // CallKernel sites default to may_throw = true (stanlir.hpp:384) and
  // Builder::call_kernel mirrors that into kMayThrow even for statically shaped
  // pure BLAS/elementwise ops (OP_GEMM, OP_MATVEC, OP_TANHV). Keep throwing
  // checks strict for densities, OP_CATEGORICAL, partial math ops, and any
  // unknown kernel.
  if (op.kind == OpKind::CallKernel) {
    const KernelSite& s = m.sites[op.aux];
    if (is_nonthrowing_panel_kernel(s)) return false;
    return s.may_throw || (op.flags & kMayThrow) != 0;
  }
  if ((op.flags & kMayThrow) != 0 || op.kind == OpKind::CheckIndex ||
      op.kind == OpKind::Reject || op.kind == OpKind::FatalError)
    return true;
  if (op.kind == OpKind::For || op.kind == OpKind::If ||
      op.kind == OpKind::While) {
    for (int k = 0; k < op.n_regions; ++k) {
      for (OpId boi : m.region(op.region_id(k)).ops) {
        if (op_may_throw_panel(m, m.op(boi))) return true;
      }
    }
  }
  return false;
}

bool op_has_observable_effect_panel(const Module& m, const Op& op) {
  if (op.kind == OpKind::Print || op.kind == OpKind::Rng ||
      op.kind == OpKind::TargetAdd)
    return true;
  if (op_may_throw_panel(m, op)) return true;
  if (op.kind == OpKind::CallKernel && m.sites[op.aux].stateful) return true;
  if (op.kind == OpKind::For || op.kind == OpKind::If ||
      op.kind == OpKind::While) {
    for (int k = 0; k < op.n_regions; ++k) {
      for (OpId boi : m.region(op.region_id(k)).ops) {
        if (op_has_observable_effect_panel(m, m.op(boi))) return true;
      }
    }
  }
  return false;
}

// A candidate tiled DAG anchored at an OP_GEMM or OP_MATVEC.
struct PanelPlan {
  int64_t N = 0;
  int64_t B_n = 0;
  OpId anchor{};
  OpId sink{};  // TargetAdd op where the tiled loop is placed
  // Ordered list of top-level ops sunk into the panel (excluding `sink`).
  std::vector<OpId> sunk_ops;
  std::unordered_set<uint32_t> sunk_op_set;
  // Sunk value -> (rows=N, cols).
  std::unordered_map<uint32_t, int64_t> sunk_cols;
  // If non-empty, this Gather op is skipped and its OP_CATEGORICAL consumer
  // reads the column-major source directly through rp_cat_logit_fwd/bwd.
  std::unordered_map<uint32_t, ValueId> cat_transpose_src;
  std::unordered_set<uint32_t> cat_ops;
  // Literal For(lo, hi) categorical_logit consumer loops lowered directly to
  // rp_cat_logit_fwd/bwd inside the panel.
  struct ForCatConsumer {
    OpId for_oi{};
    ValueId v_src{};
    ValueId y_val{};
    int64_t K = 0;
  };
  std::vector<ForCatConsumer> for_cat_consumers;
};

int64_t choose_panel_size(int64_t row_bytes, int64_t anchor_cb) {
  // Target L1/L2-resident panel working set (multiple of 8 in [64, 256]).
  // Use the upper bound of 256 rows for wide matrix-matrix products (cb >= 32)
  // so BLAS M-blocking stays efficient with fewer strided TLB hops.
  constexpr int64_t kTargetBytes = 128 * 1024;
  constexpr int64_t kMinPanel = 64;
  constexpr int64_t kMaxPanel = 256;
  const int64_t safe_rb = std::max<int64_t>(row_bytes, 8);
  int64_t raw = kTargetBytes / safe_rb;
  raw = (raw / 8) * 8;
  int64_t bn = std::clamp(raw, kMinPanel, kMaxPanel);
  if (anchor_cb >= 32) bn = kMaxPanel;
  return bn;
}

// Checks whether a value produced by a sunk op is also used as a function
// result (transformed parameters / write_array / GQ).
bool is_fn_result(const Function& fn, ValueId v) {
  for (ValueId r : fn.results)
    if (r == v) return true;
  return false;
}

bool build_plan(const Module& m, uint32_t fn_idx, const FnInfo& I,
                OpId anchor_oi, PanelPlan* out) {
  const Function& fn = m.functions[fn_idx];
  if (I.op_region[anchor_oi.v] != fn.body) return false;
  const Op aop = m.op(anchor_oi);
  if (aop.kind != OpKind::CallKernel ||
      static_cast<KernelCall>(aop.sub) != KernelCall::Forward ||
      aop.n_in != 2 || aop.n_out != 1)
    return false;
  const KernelSite& as = m.sites[aop.aux];
  if (as.stateful || as.make_state || as.udata != nullptr) return false;
  const bool is_gemm = as.opcode == OP_GEMM;
  const bool is_matvec = as.opcode == OP_MATVEC;
  if (!is_gemm && !is_matvec) return false;
  if (is_gemm && (as.variant & kGemmLeftLowerTri) != 0) return false;

  int64_t N = 0, ca = 0, cb = 1;
  if (is_gemm) {
    if (as.idata.size() < 3) return false;
    N = as.idata[0];
    ca = as.idata[1];
    cb = as.idata[2];
    if (N <= 0 || ca <= 0 || cb <= 0) return false;
    if (m.type(m.in(aop, 0)).size() != N * ca ||
        m.type(m.in(aop, 1)).size() != ca * cb ||
        m.type(m.out(aop, 0)).size() != N * cb)
      return false;
  } else {
    if (as.idata.size() < 2) return false;
    N = as.idata[0];
    ca = as.idata[1];
    cb = 1;
    if (N <= 0 || ca <= 0) return false;
    if (m.type(m.in(aop, 0)).size() != N * ca ||
        m.type(m.in(aop, 1)).size() != ca || m.type(m.out(aop, 0)).size() != N)
      return false;
  }
  if (N < 128) return false;  // < 2 * kMinPanel (64)

  const ValueId a_out = m.out(aop, 0);
  if (is_fn_result(fn, a_out)) return false;

  PanelPlan plan;
  plan.N = N;
  plan.anchor = anchor_oi;
  plan.sunk_ops.push_back(anchor_oi);
  plan.sunk_op_set.insert(anchor_oi.v);
  plan.sunk_cols[a_out.v] = cb;

  std::vector<ValueId> work{a_out};
  int64_t total_cols = cb;

  // Map scalar value (from OP_CATEGORICAL / density / dot_self) to op.
  std::unordered_set<uint32_t> scalar_sunk_vals;
  // Record (mul_op, other_operand) for post-traversal invariance checking.
  std::vector<std::pair<OpId, ValueId>> scalar_muls;
  OpId target_add_sink{};

  while (!work.empty()) {
    const ValueId v = work.back();
    work.pop_back();
    if (is_fn_result(fn, v)) return false;
    const auto users = I.users[v.v];
    if (users.empty()) return false;

    for (const auto& [uoi, arg_idx] : users) {
      if (I.op_region[uoi.v] != fn.body) {
        // Allow literal For(lo, hi) categorical_logit(v[n]') consumer whose
        // Gather(v, ...) sits inside the For's body region.
        const OpId owner = I.region_owner[I.op_region[uoi.v].v];
        if (!scalar_sunk_vals.count(v.v) && owner.valid() &&
            I.op_region[owner.v] == fn.body &&
            m.op(owner).kind == OpKind::For && !target_add_sink.valid() &&
            plan.sunk_cols.at(v.v) >= 2) {
          ValueId y_val{};
          if (match_cat_logit_for_consumer(m, I, owner, v, N,
                                           plan.sunk_cols.at(v.v), &y_val) &&
              !plan.sunk_cols.count(y_val.v)) {
            plan.for_cat_consumers.push_back(
                {owner, v, y_val, plan.sunk_cols.at(v.v)});
            target_add_sink = owner;
            continue;
          }
        }
        return false;
      }
      if (plan.sunk_op_set.count(uoi.v)) continue;
      const Op uop = m.op(uoi);

      // Direct TargetAdd sink of a scalar density/dot_self value.
      if (uop.kind == OpKind::TargetAdd && scalar_sunk_vals.count(v.v)) {
        if (target_add_sink.valid() && target_add_sink != uoi) return false;
        target_add_sink = uoi;
        continue;
      }

      // If `v` is a scalar produced by a sunk reduction/density/dot_self, allow
      // only homomorphic scalar scaling (e.g. -0.5 * dot_self(...)) before
      // TargetAdd. Additive offsets (Add/Sub) must stay outside the panel loop
      // so they are applied once overall rather than once per panel.
      if (scalar_sunk_vals.count(v.v)) {
        if (uop.kind == OpKind::Binary && (BinaryOp)uop.sub == BinaryOp::Mul &&
            uop.n_out == 1 && m.type(m.out(uop, 0)).size() == 1) {
          const ValueId other = m.in(uop, arg_idx == 0 ? 1 : 0);
          if (m.type(other).size() != 1 || plan.sunk_cols.count(other.v) ||
              scalar_sunk_vals.count(other.v))
            return false;
          const ValueId uo = m.out(uop, 0);
          if (is_fn_result(fn, uo)) return false;
          plan.sunk_ops.push_back(uoi);
          plan.sunk_op_set.insert(uoi.v);
          scalar_sunk_vals.insert(uo.v);
          scalar_muls.emplace_back(uoi, other);
          work.push_back(uo);
          continue;
        }
        return false;
      }

      const int64_t v_cols = plan.sunk_cols.at(v.v);

      // 1. Elementwise op preserving row count N.
      if (is_pure_panel_elemwise(uop)) {
        const ValueId uo = m.out(uop, 0);
        const Type& ut = m.type(uo);
        int64_t u_cols = 0;
        if (ut.elem == Elem::F64 && ut.rank == 1 && ut.dims[0] == N) {
          u_cols = 1;
        } else if (ut.elem == Elem::F64 && ut.rank == 2 && ut.dims[0] == N &&
                   ut.dims[1] > 0) {
          u_cols = ut.dims[1];
        } else if (ut.elem == Elem::F64 && ut.rank == 1 &&
                   ut.dims[0] == N * v_cols) {
          u_cols = v_cols;
        } else {
          return false;
        }
        // Check all inputs are either scalar, sunk N-row with matching shape,
        // or external N-row with matching shape (to be sliced).
        for (int k = 0; k < uop.n_in; ++k) {
          const ValueId ik = m.in(uop, k);
          const int64_t sz = m.type(ik).size();
          if (sz == 1) continue;
          if (sz != N * u_cols) return false;
        }
        plan.sunk_ops.push_back(uoi);
        plan.sunk_op_set.insert(uoi.v);
        plan.sunk_cols[uo.v] = u_cols;
        total_cols += u_cols;
        work.push_back(uo);
        continue;
      }

      // 1b. Vectorized elementwise CallKernel (OP_TANHV, OP_INV_LOGIT,
      //     OP_ADD/SUB/MUL/DIV/NEG, table unary kernels).
      if (is_elemwise_panel_kernel(m, uop)) {
        const ValueId uo = m.out(uop, 0);
        const Type& ut = m.type(uo);
        int64_t u_cols = 0;
        if (ut.elem == Elem::F64 && ut.rank == 1 && ut.dims[0] % N == 0 &&
            ut.dims[0] > 0)
          u_cols = ut.dims[0] / N;
        else if (ut.elem == Elem::F64 && ut.rank == 2 && ut.dims[0] == N &&
                 ut.dims[1] > 0)
          u_cols = ut.dims[1];
        else
          return false;
        for (int k = 0; k < uop.n_in; ++k) {
          const int64_t sz = m.type(m.in(uop, k)).size();
          if (sz != 1 && sz != N * u_cols) return false;
        }
        plan.sunk_ops.push_back(uoi);
        plan.sunk_op_set.insert(uoi.v);
        plan.sunk_cols[uo.v] = u_cols;
        total_cols += u_cols;
        work.push_back(uo);
        continue;
      }

      // 2. Column-major Concat (append_col) of N-row inputs.
      if (uop.kind == OpKind::Concat && uop.n_out == 1 && uop.n_in >= 2) {
        const ValueId uo = m.out(uop, 0);
        const Type& ut = m.type(uo);
        if (ut.elem != Elem::F64 || ut.size() % N != 0 || ut.size() <= 0)
          return false;
        int64_t sum_c = 0;
        for (int k = 0; k < uop.n_in; ++k) {
          const Type& it = m.type(m.in(uop, k));
          if (it.elem != Elem::F64 || it.size() <= 0 || it.size() % N != 0)
            return false;
          if (it.rank == 2 && it.dims[0] != N) return false;
          sum_c += it.size() / N;
        }
        if (sum_c != ut.size() / N) return false;
        if (ut.rank == 2 && ut.dims[0] != N) return false;
        plan.sunk_ops.push_back(uoi);
        plan.sunk_op_set.insert(uoi.v);
        plan.sunk_cols[uo.v] = sum_c;
        total_cols += sum_c;
        work.push_back(uo);
        continue;
      }

      // 3. Downstream OP_GEMM / OP_MATVEC with left operand == sunk N x K1.
      if (uop.kind == OpKind::CallKernel &&
          static_cast<KernelCall>(uop.sub) == KernelCall::Forward &&
          uop.n_in == 2 && uop.n_out == 1 && arg_idx == 0) {
        const KernelSite& us = m.sites[uop.aux];
        if (!us.stateful && !us.make_state && us.udata == nullptr &&
            ((us.opcode == OP_GEMM && (us.variant & kGemmLeftLowerTri) == 0 &&
              us.idata.size() >= 3 && us.idata[0] == N) ||
             (us.opcode == OP_MATVEC && us.idata.size() >= 2 &&
              us.idata[0] == N))) {
          const ValueId rhs = m.in(uop, 1);
          if (plan.sunk_cols.count(rhs.v)) return false;
          const int64_t uc = us.opcode == OP_GEMM ? us.idata[2] : 1;
          const int64_t ca_u = us.idata[1];
          const ValueId uo = m.out(uop, 0);
          if (ca_u != v_cols || uc <= 0 || m.type(uo).size() != N * uc)
            return false;
          plan.sunk_ops.push_back(uoi);
          plan.sunk_op_set.insert(uoi.v);
          plan.sunk_cols[uo.v] = uc;
          total_cols += uc;
          work.push_back(uo);
          continue;
        }
      }

      // 4. Row-major transpose Gather(v, idx) feeding
      //    OP_CATEGORICAL(kCategoricalRows, y, v_rows) -> TargetAdd.
      if (uop.kind == OpKind::Gather && arg_idx == 0 && v_cols >= 2 &&
          is_row_major_transpose_gather(m, I, uoi, N, v_cols)) {
        const ValueId g_out = m.out(uop, 0);
        if (I.users[g_out.v].size() != 1) return false;
        const auto [cat_oi, cat_arg] = I.users[g_out.v][0];
        if (cat_arg != 1 || I.op_region[cat_oi.v] != fn.body) return false;
        const Op cop = m.op(cat_oi);
        if (cop.kind != OpKind::CallKernel ||
            static_cast<KernelCall>(cop.sub) != KernelCall::Forward ||
            cop.n_in != 2 || cop.n_out != 1)
          return false;
        const KernelSite& cs = m.sites[cop.aux];
        constexpr uint8_t kNeed =
            kCategoricalScalarOutcome | kCategoricalLogit | kCategoricalRows;
        if (cs.opcode != OP_CATEGORICAL || (cs.variant & kNeed) != kNeed ||
            cs.stateful || cs.make_state)
          return false;
        const ValueId y_val = m.in(cop, 0);
        if (m.type(y_val).size() != N || plan.sunk_cols.count(y_val.v))
          return false;
        const ValueId c_out = m.out(cop, 0);
        if (m.type(c_out).size() != 1) return false;
        plan.sunk_ops.push_back(uoi);
        plan.sunk_op_set.insert(uoi.v);
        plan.cat_transpose_src[g_out.v] = v;
        plan.sunk_ops.push_back(cat_oi);
        plan.sunk_op_set.insert(cat_oi.v);
        plan.cat_ops.insert(cat_oi.v);
        scalar_sunk_vals.insert(c_out.v);
        work.push_back(c_out);
        continue;
      }

      // 5. Direct OP_DOT(v, v) (dot_self) feeding scalar -> TargetAdd.
      if (uop.kind == OpKind::CallKernel &&
          static_cast<KernelCall>(uop.sub) == KernelCall::Forward &&
          uop.n_in == 2 && uop.n_out == 1 && m.in(uop, 0) == v &&
          m.in(uop, 1) == v) {
        const KernelSite& us = m.sites[uop.aux];
        if (us.opcode == OP_DOT && !us.stateful && !us.make_state &&
            us.udata == nullptr && m.type(m.out(uop, 0)).size() == 1) {
          const ValueId uo = m.out(uop, 0);
          plan.sunk_ops.push_back(uoi);
          plan.sunk_op_set.insert(uoi.v);
          scalar_sunk_vals.insert(uo.v);
          work.push_back(uo);
          continue;
        }
      }

      // 6. Direct row-wise stdlib density CallKernel feeding TargetAdd.
      if (is_scalar_target_density(m, uop) && v_cols == 1) {
        bool args_ok = true;
        for (int k = 0; k < uop.n_in; ++k) {
          const ValueId ik = m.in(uop, k);
          const int64_t sz = m.type(ik).size();
          if (sz != 1 && sz != N) {
            args_ok = false;
            break;
          }
        }
        if (!args_ok) return false;
        const ValueId uo = m.out(uop, 0);
        plan.sunk_ops.push_back(uoi);
        plan.sunk_op_set.insert(uoi.v);
        scalar_sunk_vals.insert(uo.v);
        work.push_back(uo);
        continue;
      }

      // 4b. Literal For(1..N) categorical_logit(v[n]') consumer loop.
      if (uop.kind == OpKind::For && !target_add_sink.valid() && v_cols >= 2) {
        ValueId y_val{};
        if (match_cat_logit_for_consumer(m, I, uoi, v, N, v_cols, &y_val) &&
            !plan.sunk_cols.count(y_val.v)) {
          plan.for_cat_consumers.push_back({uoi, v, y_val, v_cols});
          target_add_sink = uoi;
          continue;
        }
      }

      return false;
    }
  }

  if (!target_add_sink.valid()) return false;
  plan.sink = target_add_sink;

  // Ensure every non-sink op in `sunk_ops` is ordered BEFORE `sink` in fn.body.
  const auto& top_ops = m.region(fn.body).ops;
  std::unordered_map<uint32_t, size_t> pos;
  pos.reserve(top_ops.size());
  for (size_t i = 0; i < top_ops.size(); ++i) pos[top_ops[i].v] = i;
  const size_t sink_pos = pos.at(plan.sink.v);
  for (OpId oi : plan.sunk_ops) {
    if (pos.at(oi.v) >= sink_pos) return false;
  }
  // Sort sunk_ops into original topological order inside fn.body.
  std::sort(plan.sunk_ops.begin(), plan.sunk_ops.end(),
            [&](OpId a, OpId b) { return pos.at(a.v) < pos.at(b.v); });

  // Validate scalar multiplier invariance AFTER the DAG traversal completes so
  // that every sunk value and reduction is known. Reject if any multiplier
  // operand depends on a sunk value (e.g. dot_self(-v) * dot_self(exp(v))).
  for (const auto& [mul_oi, other] : scalar_muls) {
    (void)mul_oi;
    if (plan.sunk_cols.count(other.v) || scalar_sunk_vals.count(other.v))
      return false;
    std::vector<ValueId> bwork{other};
    std::unordered_set<uint32_t> seen;
    while (!bwork.empty()) {
      const ValueId cur = bwork.back();
      bwork.pop_back();
      if (!seen.insert(cur.v).second) continue;
      if (plan.sunk_cols.count(cur.v) || scalar_sunk_vals.count(cur.v))
        return false;
      const OpId cd = I.def(cur);
      if (!cd.valid()) continue;
      if (plan.sunk_op_set.count(cd.v) || cd == plan.sink) return false;
      const Op cop = m.op(cd);
      if (cop.n_regions > 0) return false;
      for (int k = 0; k < cop.n_in; ++k) bwork.push_back(m.in(cop, k));
    }
  }

  // Effect-order safety:
  // 1. Preserve exception ordering between sunk operations (and any throwing
  //    For consumer sink): refuse tiling if 2+ distinct operations may throw,
  //    because interleaving panels would change which operation throws first.
  // 2. Never sink a throwing op past an intervening Print, Reject, FatalError,
  //    Rng, TargetAdd, stateful kernel, or throwing op.
  int throwing_count = plan.for_cat_consumers.empty() ? 0 : 1;
  for (OpId oi : plan.sunk_ops) {
    if (!op_may_throw_panel(m, m.op(oi))) continue;
    ++throwing_count;
    if (throwing_count > 1) return false;
    const size_t spos = pos.at(oi.v);
    for (size_t j = spos + 1; j < sink_pos; ++j) {
      const OpId mid = top_ops[j];
      if (plan.sunk_op_set.count(mid.v)) continue;
      if (op_has_observable_effect_panel(m, m.op(mid))) return false;
    }
  }

  const int64_t row_bytes = total_cols * static_cast<int64_t>(sizeof(double));
  // Only tile when the materialized row intermediates create real cache
  // pressure. Single-column matvec pipelines (cb == 1) stay cache-friendly up
  // to large N and pay extra panel-slicing, duplicate tail density, and
  // dispatch overhead if split (and block sparse-data-product compression on
  // models like prophet: N=1169, cb=1, total_cols=4 -> 36.5 KB); require
  // >= 64 KB for cb == 1 and >= 16 KB for multi-column GEMM pipelines
  // (cb >= 2).
  const int64_t min_bytes = (cb == 1) ? (64 * 1024) : (16 * 1024);
  if (N * row_bytes < min_bytes) return false;
  plan.B_n = choose_panel_size(row_bytes, cb);
  if (N < 2 * plan.B_n) return false;

  // Verify no external op outside sunk_ops reads any sunk value.
  for (const auto& [vv, _] : plan.sunk_cols) {
    for (const auto& [uoi, _a] : I.users[vv]) {
      if (plan.sunk_op_set.count(uoi.v) || uoi == plan.sink) continue;
      if (!plan.for_cat_consumers.empty()) {
        const OpId owner = I.region_owner[I.op_region[uoi.v].v];
        if (owner == plan.sink && m.op(uoi).kind == OpKind::Gather) continue;
      }
      return false;
    }
  }
  for (uint32_t vv : scalar_sunk_vals) {
    for (const auto& [uoi, _a] : I.users[vv]) {
      if (!plan.sunk_op_set.count(uoi.v) && uoi != plan.sink) return false;
    }
  }

  *out = std::move(plan);
  return true;
}

Type panel_type(const Type& orig, int64_t N, int64_t rows) {
  Type t = orig;
  if (t.rank == 1 && t.dims[0] == N) {
    t.dims[0] = rows;
  } else if (t.rank == 2 && t.dims[0] == N) {
    t.dims[0] = rows;
  } else if (t.rank == 1 && t.dims[0] % N == 0) {
    const int64_t cols = t.dims[0] / N;
    t.dims[0] = rows * cols;
  }
  return t;
}

// Emits one panel instance (either the full loop body with `p_val` = iv and
// `rows` = B_n, `base_row` = 0, or the static tail panel with `p_val` = 0,
// `rows` = tail, `base_row` = n_full * B_n).
void emit_panel_ops(Module& m, const FnInfo& I, const PanelPlan& plan,
                    int64_t rows, int64_t base_row, ValueId p_val,
                    std::vector<OpId>& out_ops) {
  std::unordered_map<uint32_t, ValueId> vmap;
  std::unordered_map<uint32_t, ValueId> sliced_ext;

  // Slice an external N-row value (memoized per panel).
  auto slice_ext = [&](ValueId orig) -> ValueId {
    if (auto it = sliced_ext.find(orig.v); it != sliced_ext.end())
      return it->second;
    int64_t r = 0, c = 0;
    const Type& ot = m.type(orig);
    if (ot.rank == 1 && ot.dims[0] == plan.N) {
      r = plan.N;
      c = 1;
    } else if (ot.rank == 2 && ot.dims[0] == plan.N) {
      r = plan.N;
      c = ot.dims[1];
    } else {
      r = plan.N;
      c = ot.size() / plan.N;
    }
    (void)r;
    const bool act = I.act(orig);
    auto desc = std::make_shared<RowPanelSliceDesc>(
        RowPanelSliceDesc{plan.N, c, plan.B_n, rows, base_row});
    KernelSite s;
    s.opcode = 0;
    s.n_in = 2;
    s.forward = &rp_slice_fwd;
    s.backward = act ? &rp_slice_bwd : nullptr;
    s.primal_read_mask = 0x2;  // reads panel index p
    s.adjoint_mask = act ? 0x1 : 0x0;
    s.may_throw = false;
    s.noexcept_call = false;
    s.udata = std::move(desc);
    s.in_len[0] = ot.size();
    s.in_len[1] = 1;
    s.out_len = rows * c;
    const uint32_t sid = static_cast<uint32_t>(m.sites.size());
    m.sites.push_back(std::move(s));

    const Type pt = panel_type(ot, plan.N, rows);
    const ValueId pv = pass_detail::add_value(m, pt);
    out_ops.push_back(pass_detail::add_op(m, OpKind::CallKernel,
                                          (uint16_t)KernelCall::Forward,
                                          {orig, p_val}, {pv}, sid));
    sliced_ext[orig.v] = pv;
    return pv;
  };

  auto resolve_in = [&](ValueId orig) -> ValueId {
    if (auto it = vmap.find(orig.v); it != vmap.end()) return it->second;
    if (m.type(orig).size() == 1) return orig;
    if (m.type(orig).size() > 0 && m.type(orig).size() % plan.N == 0 &&
        (m.type(orig).rank == 1 || m.type(orig).dims[0] == plan.N))
      return slice_ext(orig);
    return orig;
  };

  for (OpId oi : plan.sunk_ops) {
    const Op op = m.op(oi);

    // Anchor OP_GEMM / OP_MATVEC -> zero-copy strided panel kernel.
    if (oi == plan.anchor) {
      const KernelSite as = m.sites[op.aux];
      const bool is_gemm = as.opcode == OP_GEMM;
      const ValueId X = m.in(op, 0);
      const ValueId B = m.in(op, 1);
      const int64_t N = as.idata[0];
      const int64_t ca = as.idata[1];
      const int64_t cb = is_gemm ? as.idata[2] : 1;
      const bool act_x = I.act(X);
      const bool act_b = I.act(B);
      auto desc = std::make_shared<RowPanelGemmDesc>(
          RowPanelGemmDesc{N, ca, cb, plan.B_n, rows, base_row});
      KernelSite s;
      s.opcode = as.opcode;
      s.variant = 0;
      s.n_in = 3;
      s.forward = is_gemm ? &rp_gemm_fwd : &rp_matvec_fwd;
      s.backward = is_gemm ? &rp_gemm_bwd : &rp_matvec_bwd;
      s.primal_read_mask =
          static_cast<uint8_t>((act_b ? 0x1 : 0x0) | (act_x ? 0x2 : 0x0) | 0x4);
      s.adjoint_mask =
          static_cast<uint8_t>((act_x ? 0x1 : 0x0) | (act_b ? 0x2 : 0x0));
      s.may_throw = false;
      s.noexcept_call = false;
      s.udata = std::move(desc);
      s.in_len[0] = N * ca;
      s.in_len[1] = ca * cb;
      s.in_len[2] = 1;
      s.out_len = rows * cb;
      const uint32_t sid = static_cast<uint32_t>(m.sites.size());
      m.sites.push_back(std::move(s));

      const ValueId o_orig = m.out(op, 0);
      const ValueId o_new =
          pass_detail::add_value(m, panel_type(m.type(o_orig), plan.N, rows));
      out_ops.push_back(pass_detail::add_op(m, OpKind::CallKernel,
                                            (uint16_t)KernelCall::Forward,
                                            {X, B, p_val}, {o_new}, sid));
      vmap[o_orig.v] = o_new;
      continue;
    }

    // Bypass row-major transpose Gather feeding OP_CATEGORICAL.
    if (op.kind == OpKind::Gather &&
        plan.cat_transpose_src.count(m.out(op, 0).v)) {
      continue;
    }

    // Direct column-major categorical_logit row-panel kernel.
    if (plan.cat_ops.count(oi.v)) {
      const ValueId y_orig = m.in(op, 0);
      const ValueId g_orig = m.in(op, 1);
      const ValueId v_src_orig = plan.cat_transpose_src.at(g_orig.v);
      const ValueId y_p = resolve_in(y_orig);
      const ValueId v_p = vmap.at(v_src_orig.v);
      const int64_t K = plan.sunk_cols.at(v_src_orig.v);
      const bool act_v = I.act(v_src_orig);

      auto desc =
          std::make_shared<RowPanelCatLogitDesc>(RowPanelCatLogitDesc{rows, K});
      KernelSite s;
      s.opcode = OP_CATEGORICAL;
      s.n_in = 2;
      s.forward = &rp_cat_logit_fwd;
      s.backward = act_v ? &rp_cat_logit_bwd : nullptr;
      s.primal_reads = &rp_cat_logit_reads;
      s.adjoint_mask = act_v ? 0x2 : 0x0;
      s.scratch_len = rows;
      s.may_throw = true;
      s.noexcept_call = false;
      s.udata = std::move(desc);
      s.in_len[0] = rows;
      s.in_len[1] = rows * K;
      s.out_len = 1;
      const uint32_t sid = static_cast<uint32_t>(m.sites.size());
      m.sites.push_back(std::move(s));

      const ValueId o_orig = m.out(op, 0);
      const ValueId o_new = pass_detail::add_value(m, m.type(o_orig));
      out_ops.push_back(pass_detail::add_op(m, OpKind::CallKernel,
                                            (uint16_t)KernelCall::Forward,
                                            {y_p, v_p}, {o_new}, sid));
      vmap[o_orig.v] = o_new;
      continue;
    }

    // Downstream OP_GEMM / OP_MATVEC, OP_DOT, or stdlib density CallKernel.
    if (op.kind == OpKind::CallKernel) {
      // Copy by value: resolve_in / slice_ext appends to m.sites and can
      // reallocate it, invalidating any reference into m.sites.
      const KernelSite orig_s = m.sites[op.aux];
      const bool is_downstream_matmul =
          orig_s.opcode == OP_GEMM || orig_s.opcode == OP_MATVEC;
      std::vector<ValueId> ins;
      std::array<int64_t, 6> lens{};
      for (int k = 0; k < op.n_in; ++k) {
        // For downstream OP_GEMM/OP_MATVEC, operand 1 is the contracted RHS
        // matrix/vector and is invariant across row panels; never slice it
        // even if its length happens to be divisible by N.
        const ValueId raw_in = m.in(op, k);
        const ValueId iv =
            (is_downstream_matmul && k == 1) ? raw_in : resolve_in(raw_in);
        ins.push_back(iv);
        if (k < 6) lens[(size_t)k] = m.type(iv).size();
      }
      const ValueId o_orig = m.out(op, 0);
      const Type ot = (m.type(o_orig).size() == 1)
                          ? m.type(o_orig)
                          : panel_type(m.type(o_orig), plan.N, rows);
      const ValueId o_new = pass_detail::add_value(m, ot);

      KernelSite ns;
      if (orig_s.opcode == OP_GEMM) {
        const int64_t ra = rows;
        const int64_t ca = orig_s.idata[1];
        const int64_t cb = orig_s.idata[2];
        ns = orig_s;
        ns.idata = {(int32_t)ra, (int32_t)ca, (int32_t)cb};
        ns.in_len[0] = ra * ca;
        ns.in_len[1] = ca * cb;
        ns.out_len = ra * cb;
      } else if (orig_s.opcode == OP_MATVEC) {
        const int64_t ra = rows;
        const int64_t ca = orig_s.idata[1];
        ns = orig_s;
        ns.idata = {(int32_t)ra, (int32_t)ca};
        ns.in_len[0] = ra * ca;
        ns.in_len[1] = ca;
        ns.out_len = ra;
      } else {
        // OP_DOT or stdlib density: re-bind cleanly for panel size.
        std::vector<int64_t> lv(lens.begin(), lens.begin() + op.n_in);
        if (!bind_kernel_site(orig_s.opcode, orig_s.variant, lv, ot.size(), {},
                              nullptr, &ns)) {
          ns = orig_s;
          ns.in_len = lens;
          ns.out_len = ot.size();
        }
        ns.unit_seed = orig_s.unit_seed;
        ns.adjoint_mask = orig_s.adjoint_mask;
        ns.may_throw = orig_s.may_throw;
        ns.noexcept_call = orig_s.noexcept_call;
        ns.primal_read_mask = orig_s.primal_read_mask;
      }
      const uint32_t sid = static_cast<uint32_t>(m.sites.size());
      m.sites.push_back(std::move(ns));
      out_ops.push_back(pass_detail::add_op(m, OpKind::CallKernel,
                                            (uint16_t)KernelCall::Forward, ins,
                                            {o_new}, sid, op.law, op.flags));
      vmap[o_orig.v] = o_new;
      continue;
    }

    // Elementwise / Concat / Reshape / Broadcast.
    std::vector<ValueId> ins;
    ins.reserve(op.n_in);
    for (int k = 0; k < op.n_in; ++k) ins.push_back(resolve_in(m.in(op, k)));
    const ValueId o_orig = m.out(op, 0);
    const Type ot = (m.type(o_orig).size() == 1)
                        ? m.type(o_orig)
                        : panel_type(m.type(o_orig), plan.N, rows);
    const ValueId o_new = pass_detail::add_value(m, ot);
    out_ops.push_back(pass_detail::add_op(m, op.kind, op.sub, ins, {o_new},
                                          op.aux, op.law, op.flags));
    vmap[o_orig.v] = o_new;
  }

  // Emit TargetAdd sink (or fused column-major For categorical_logit consumer)
  // inside the panel.
  if (!plan.for_cat_consumers.empty()) {
    for (const auto& fc : plan.for_cat_consumers) {
      const ValueId y_p = resolve_in(fc.y_val);
      const ValueId v_p = vmap.at(fc.v_src.v);
      const bool act_v = I.act(fc.v_src);
      auto desc = std::make_shared<RowPanelCatLogitDesc>(
          RowPanelCatLogitDesc{rows, fc.K});
      KernelSite s;
      s.opcode = OP_CATEGORICAL;
      s.n_in = 2;
      s.forward = &rp_cat_logit_fwd;
      s.backward = act_v ? &rp_cat_logit_bwd : nullptr;
      s.primal_reads = &rp_cat_logit_reads;
      s.adjoint_mask = act_v ? 0x2 : 0x0;
      s.scratch_len = rows;
      s.may_throw = true;
      s.noexcept_call = false;
      s.udata = std::move(desc);
      s.in_len[0] = rows;
      s.in_len[1] = rows * fc.K;
      s.out_len = 1;
      const uint32_t sid = static_cast<uint32_t>(m.sites.size());
      m.sites.push_back(std::move(s));
      const ValueId lp_p = pass_detail::add_value(m, Type::scalar(Elem::F64));
      out_ops.push_back(pass_detail::add_op(m, OpKind::CallKernel,
                                            (uint16_t)KernelCall::Forward,
                                            {y_p, v_p}, {lp_p}, sid));
      out_ops.push_back(
          pass_detail::add_op(m, OpKind::TargetAdd, 0, {lp_p}, {}));
    }
    return;
  }
  const Op sop = m.op(plan.sink);
  const ValueId sink_in = resolve_in(m.in(sop, 0));
  out_ops.push_back(pass_detail::add_op(m, OpKind::TargetAdd, sop.sub,
                                        {sink_in}, {}, sop.aux, sop.law,
                                        sop.flags));
}

bool apply_plan(Module& m, uint32_t fn_idx, const FnInfo& I,
                const PanelPlan& plan) {
  const Function& fn = m.functions[fn_idx];
  const int64_t n_full = plan.N / plan.B_n;
  const int64_t tail = plan.N % plan.B_n;
  if (n_full < 2) return false;

  // Build constants lo = 0, hi = n_full - 1 (I32).
  const double d_zero = 0.0;
  const double d_hi = static_cast<double>(n_full - 1);
  const auto [c_lo_op, c_lo] =
      pass_detail::new_const(m, Type::scalar(Elem::I32), &d_zero);
  const auto [c_hi_op, c_hi] =
      pass_detail::new_const(m, Type::scalar(Elem::I32), &d_hi);

  // Build full panel loop body region.
  const RegionId body_r{static_cast<uint32_t>(m.regions.size())};
  m.regions.emplace_back();
  const ValueId iv = pass_detail::add_value(m, Type::scalar(Elem::I32));
  m.region(body_r).args.push_back(iv);
  std::vector<OpId> body_ops;
  emit_panel_ops(m, I, plan, plan.B_n, /*base_row=*/0, iv, body_ops);
  body_ops.push_back(pass_detail::add_op(m, OpKind::Yield, 0, {}, {}));
  m.region(body_r).ops = std::move(body_ops);

  const OpId for_op = pass_detail::add_op(m, OpKind::For, 0, {c_lo, c_hi}, {},
                                          0, kForRowPanel, 0);
  m.set_op_region(for_op, body_r, 1);

  std::vector<OpId> replacement{c_lo_op, c_hi_op, for_op};

  // Optional static tail panel for [n_full * B_n, N).
  if (tail > 0) {
    emit_panel_ops(m, I, plan, tail, /*base_row=*/n_full * plan.B_n, c_lo,
                   replacement);
  }

  // Rewrite fn.body: remove sunk_ops and replace sink with `replacement`.
  std::vector<OpId> new_top;
  const auto& old_top = m.region(fn.body).ops;
  new_top.reserve(old_top.size() + replacement.size());
  for (OpId oi : old_top) {
    if (plan.sunk_op_set.count(oi.v)) continue;
    if (oi == plan.sink) {
      new_top.insert(new_top.end(), replacement.begin(), replacement.end());
      continue;
    }
    new_top.push_back(oi);
  }
  m.region(fn.body).ops = std::move(new_top);
  return true;
}

}  // namespace rp_detail
}  // namespace

int pass_detail_row_panel_tile(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return 0;
  if (m.functions[fn_idx].role != FunctionRole::LogProb) return 0;
  int tiled = 0;
  for (int round = 0; round < 16; ++round) {
    const pass_detail::FnInfo I =
        pass_detail::analyze(m, fn_idx, /*activity=*/true);
    const std::vector<OpId> top = m.region(m.functions[fn_idx].body).ops;
    bool did = false;
    for (OpId oi : top) {
      rp_detail::PanelPlan plan;
      if (rp_detail::build_plan(m, fn_idx, I, oi, &plan) &&
          rp_detail::apply_plan(m, fn_idx, I, plan)) {
        ++tiled;
        did = true;
        break;
      }
    }
    if (!did) break;
  }
  return tiled;
}

}  // namespace ir
}  // namespace stanli
