// log_sum_exp / log_mix.
//
// The forward computes the value and stashes every partial; the backward is
// a scale of what the forward left in scratch. A backward that reads only
// scratch cannot be broken by a destructive write to its input, which is
// what gives these ops the value-free trait in optable.hpp and lets the HMM
// forward algorithm -- fill `acc` element by element, read it whole --
// take the in-place path.
//
// The partial forms are stan-math's own reverse-mode chains, written out.
#include <stanli/adjoint_rules.hpp>
#include <stanli/block_math.hpp>
#include <stanli/jit_fused_kernels.hpp>
#include <stanli/optable.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/short_lse.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log_mix.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

// ---- log_sum_exp over a vector --------------------------------------------
int64_t lse_scratch(const KernelShape& shape) { return shape.in_len[0]; }

constexpr int kMixBlockChunk = 64;

[[gnu::noinline]] double lse_fwd_fallback(const double* data, int64_t len,
                                          double* partials) {
  const double value = ir::log_sum_exp_value(data, len);
  Eigen::Map<Eigen::ArrayXd>(partials, len) =
      (Eigen::Map<const Eigen::ArrayXd>(data, len) - value).exp();
  return value;
}

// Packet exp rounds up to a last bit away from the scalar-libm var reference.
double lse_fwd_partials(const double* data, int64_t len, double* partials) {
  if (len <= 0) return ir::log_sum_exp_value(data, len);
  double m = data[0];
  int64_t m_idx = 0;
  for (int64_t i = 1; i < len; ++i) {
    const double v = data[i];
    if (v > m) {
      m = v;
      m_idx = i;
    }
  }
  if (!std::isfinite(m)) [[unlikely]]
    return lse_fwd_fallback(data, len, partials);
  alignas(64) double x_buf[kMixBlockChunk];
  double s0 = 0.0;
  double s1 = 0.0;
  for (int64_t off = 0; off < len; off += kMixBlockChunk) {
    const int n =
        static_cast<int>(std::min<int64_t>(kMixBlockChunk, len - off));
    for (int j = 0; j < n; ++j) x_buf[j] = data[off + j] - m;
    block_math::block_exp(x_buf, partials + off, n);
    // Exclude the maximum element from the running sum so exp(0.0) == 1.0
    // cannot swallow small non-max terms before log1p(sum_nonmax).
    int j = 0;
    for (; j + 1 < n; j += 2) {
      const int64_t i0 = off + j;
      const int64_t i1 = i0 + 1;
      if (i0 != m_idx) s0 += partials[i0];
      if (i1 != m_idx) s1 += partials[i1];
    }
    if (j < n && (off + j) != m_idx) s0 += partials[off + j];
  }
  const double sum_nonmax = s0 + s1;
  const double s = 1.0 + sum_nonmax;
  const double value = m + std::log1p(sum_nonmax);
  if (!(sum_nonmax >= 0.0) || !std::isfinite(sum_nonmax) ||
      !std::isfinite(value)) [[unlikely]]
    return lse_fwd_fallback(data, len, partials);
  const double inv_s = 1.0 / s;
  for (int64_t i = 0; i < len; ++i) partials[i] *= inv_s;
  return value;
}

void lse_fwd(KernelCtx& ctx) {
  const CheckedRange r =
      ctx.n_in == 3
          ? checked_range(ctx.in[1].data[0], ctx.in[2].data[0], ctx.in[0].len)
          : CheckedRange{0, ctx.in[0].len};
  ctx.out.data[0] =
      lse_fwd_partials(ctx.in[0].data + r.begin, r.len, ctx.scratch);
}

void lse_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const CheckedRange r =
      ctx.n_in == 3
          ? checked_range(ctx.in[1].data[0], ctx.in[2].data[0], ctx.in[0].len)
          : CheckedRange{0, ctx.in[0].len};
  Eigen::Map<Eigen::ArrayXd>(ctx.in_adj[0].data + r.begin, r.len) +=
      ctx.out_adj * Eigen::Map<const Eigen::ArrayXd>(ctx.scratch, r.len);
}

// ---- a StanLIR reduction over rows ---------------------------------------
// variant = the ReduceOp; idata = {K, law, aux, row_stride, col_stride}:
// out.len rows of K elements, element k of row r at r * row_stride +
// k * col_stride, so the rows may be the rows of a row-major block
// (row_stride K, col_stride 1) or of a column-major one (1, rows), where
// each lane is one column. Each row takes the interpreter's reduce_value
// and reduce_pullback, so a row has the bits of the Reduce op that a loop
// trip ran on it. A strided row is copied to a buffer first.
struct RowsOf {
  ir::ReduceOp op;
  uint8_t law;
  uint32_t aux;
  int64_t K, rs, cs;
  explicit RowsOf(const KernelCtx& c)
      : op((ir::ReduceOp)c.variant),
        law((uint8_t)c.idata[1]),
        aux((uint32_t)c.idata[2]),
        K(c.idata[0]),
        rs(c.idata[3]),
        cs(c.idata[4]) {
    assert(c.n_idata == 5 && K > 0 && c.in[0].len == c.out.len * K);
  }
};

// Strided rows go through a row-major tile of kTileRows rows: one pass
// copies the tile in, then every row is reduced from contiguous memory, so
// no row is read back right after its own scattered stores (on x86 a
// packet load of freshly stored scalars stalls).
constexpr int64_t kTileRows = 64;

// Kernel::row_cost: one row per output, about 6 ns per element (an
// exponential for log_sum_exp, less for the others). Rows touch disjoint
// elements, so chunks of them give the same bits in any order.
RowCost reduce_rows_cost(const int* idata, int64_t, const int64_t* in_len,
                         int) {
  const int64_t K = std::max(1, idata[0]);
  return {in_len[0] / K, 6.0 * (double)K, 1};
}

// f(lo, hi) over the call's rows, in chunks when they are many.
template <typename F>
void over_rows(KernelCtx& ctx, F&& f) {
  // Without a team, or with little work, one pass (the common case, and
  // the same bits).
  if (ctx.eval_state == nullptr || ctx.eval_state->reduce == nullptr ||
      6.0 * (double)ctx.in[0].len < kRowDispatchMinNs) {
    f(0, ctx.out.len);
    return;
  }
  const RowPlan plan = row_plan(
      reduce_rows_cost(ctx.idata, ctx.n_idata, &ctx.in[0].len, ctx.n_in));
  if (!row_dispatches(ctx, plan)) {
    f(0, ctx.out.len);
    return;
  }
  auto chunk = [&](int64_t c) { f(plan.begin(c), plan.end(c)); };
  row_for(ctx, plan, chunk);
}

// A log_sum_exp of rows short enough for short_lse.hpp's tiles.
bool short_lse(const RowsOf& w) {
  return w.op == ir::ReduceOp::LogSumExp && w.K <= ir::kShortLogSumExp;
}

// tile[r * K + k] = element k of row r0 + r, for r in [0, n): a strided
// row tile made row-major.
void gather_tile(const RowsOf& w, const double* in, int64_t r0, int64_t n,
                 double* tile) {
  for (int64_t k = 0; k < w.K; ++k) {
    const double* col = in + r0 * w.rs + k * w.cs;
    for (int64_t r = 0; r < n; ++r) tile[r * w.K + k] = col[r * w.rs];
  }
}

// The inverse of gather_tile.
void scatter_tile(const RowsOf& w, const double* tile, int64_t r0, int64_t n,
                  double* in) {
  for (int64_t k = 0; k < w.K; ++k) {
    double* col = in + r0 * w.rs + k * w.cs;
    for (int64_t r = 0; r < n; ++r) col[r * w.rs] = tile[r * w.K + k];
  }
}

// Return `stack`, resizing and returning `heap` when K exceeds the stack tile.
double* tile_buf(double* stack, std::vector<double>& heap, int64_t K) {
  if (K <= ir::kShortLseMaxLen) return stack;
  heap.resize((size_t)(kTileRows * K));
  return heap.data();
}

// Rows [lo, hi), with every operand in a local: a lambda's captures would
// be loaded again after each store.
void rows_fwd(const RowsOf w, const double* in, double* out, int64_t lo,
              int64_t hi) {
  if (short_lse(w)) {
    if (w.cs == 1) {
      if (!jit_fused::short_lse_rows(in + lo * w.rs, w.rs, w.K, hi - lo,
                                     out + lo))
        ir::short_lse_rows(in + lo * w.rs, w.rs, w.K, hi - lo, out + lo);
      return;
    }
    alignas(64) double tile[kTileRows * ir::kShortLseMaxLen];
    for (int64_t r0 = lo; r0 < hi; r0 += kTileRows) {
      const int64_t n = std::min(kTileRows, hi - r0);
      gather_tile(w, in, r0, n, tile);
      if (!jit_fused::short_lse_rows(tile, w.K, w.K, n, out + r0))
        ir::short_lse_rows(tile, w.K, w.K, n, out + r0);
    }
    return;
  }
  if (w.cs == 1) {
    for (int64_t r = lo; r < hi; ++r)
      out[r] = ir::reduce_row_value(w.op, w.law, w.aux, in + r * w.rs, w.K);
    return;
  }
  alignas(64) double stack_tile[kTileRows * ir::kShortLseMaxLen];
  std::vector<double> heap_tile;
  double* tile = tile_buf(stack_tile, heap_tile, w.K);
  for (int64_t r0 = lo; r0 < hi; r0 += kTileRows) {
    const int64_t n = std::min(kTileRows, hi - r0);
    gather_tile(w, in, r0, n, tile);
    for (int64_t r = 0; r < n; ++r)
      out[r0 + r] =
          ir::reduce_row_value(w.op, w.law, w.aux, tile + r * w.K, w.K);
  }
}

void rows_bwd(const RowsOf w, const double* in, const double* out,
              const double* out_adj, double* in_adj, int64_t lo, int64_t hi) {
  if (w.op == ir::ReduceOp::Sum) {
    for (int64_t r = lo; r < hi; ++r) {
      const double scale = out_adj[r];
      double* row = in_adj + r * w.rs;
      for (int64_t k = 0; k < w.K; ++k) row[k * w.cs] += scale;
    }
    return;
  }
  if (short_lse(w)) {
    if (w.cs == 1) {
      if (!jit_fused::short_lse_rows_pullback(in + lo * w.rs, w.rs, w.K,
                                              hi - lo, out + lo, out_adj + lo,
                                              in_adj + lo * w.rs))
        ir::short_lse_rows_pullback(in + lo * w.rs, w.rs, w.K, hi - lo,
                                    out + lo, out_adj + lo, in_adj + lo * w.rs);
      return;
    }
    alignas(64) double xt[kTileRows * ir::kShortLseMaxLen],
        ct[kTileRows * ir::kShortLseMaxLen];
    for (int64_t r0 = lo; r0 < hi; r0 += kTileRows) {
      const int64_t n = std::min(kTileRows, hi - r0);
      gather_tile(w, in, r0, n, xt);
      gather_tile(w, in_adj, r0, n, ct);
      if (!jit_fused::short_lse_rows_pullback(xt, w.K, w.K, n, out + r0,
                                              out_adj + r0, ct))
        ir::short_lse_rows_pullback(xt, w.K, w.K, n, out + r0, out_adj + r0,
                                    ct);
      scatter_tile(w, ct, r0, n, in_adj);
    }
    return;
  }
  if (w.cs == 1) {
    for (int64_t r = lo; r < hi; ++r)
      ir::reduce_row_pullback(w.op, in + r * w.rs, w.K, out[r], out_adj[r],
                              in_adj + r * w.rs);
    return;
  }
  alignas(64) double stack_xt[kTileRows * ir::kShortLseMaxLen],
      stack_ct[kTileRows * ir::kShortLseMaxLen];
  std::vector<double> heap_xt, heap_ct;
  double* xt = tile_buf(stack_xt, heap_xt, w.K);
  double* ct = tile_buf(stack_ct, heap_ct, w.K);
  for (int64_t r0 = lo; r0 < hi; r0 += kTileRows) {
    const int64_t n = std::min(kTileRows, hi - r0);
    gather_tile(w, in, r0, n, xt);
    gather_tile(w, in_adj, r0, n, ct);
    for (int64_t r = 0; r < n; ++r)
      ir::reduce_row_pullback(w.op, xt + r * w.K, w.K, out[r0 + r],
                              out_adj[r0 + r], ct + r * w.K);
    scatter_tile(w, ct, r0, n, in_adj);
  }
}

void reduce_rows_fwd(KernelCtx& ctx) {
  const RowsOf w(ctx);
  over_rows(ctx, [&](int64_t lo, int64_t hi) {
    rows_fwd(w, ctx.in[0].data, ctx.out.data, lo, hi);
  });
}

void reduce_rows_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const RowsOf w(ctx);
  over_rows(ctx, [&](int64_t lo, int64_t hi) {
    rows_bwd(w, ctx.in[0].data, ctx.out.data, ctx.out_adj_vec.data,
             ctx.in_adj[0].data, lo, hi);
  });
}

// ---- log_sum_exp(a, b) / log_diff_exp(a, b) --------------------------------
// Shape dispatch matches the elementwise binaries: each argument is len 1
// (broadcast) or len N, out is len N. Delegates forward and pullback to
// ir::special_value / ir::special_pullback. Backward sweeps descending i so
// broadcast-scalar accumulation matches an unrolled loop's reverse sweep.
template <uint32_t SpecialId>
void special_binary_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.out.len;
  const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
  const double* a = ctx.in[0].data;
  const double* b = ctx.in[1].data;
  double* out = ctx.out.data;
  constexpr int64_t kMaxChunk = 1 << 20;
  if constexpr (SpecialId == STANLI_JIT_SPECIAL_LOG_SUM_EXP ||
                SpecialId == STANLI_JIT_SPECIAL_LOG_DIFF_EXP) {
    if (!s0 && !s1 && n >= 16 &&
        (n <= kMaxChunk ||
         ((a == out || !dense_blas::buffers_overlap(a, n, out, n)) &&
          (b == out || !dense_blas::buffers_overlap(b, n, out, n))))) {
      for (int64_t off = 0; off < n; off += kMaxChunk) {
        const int m = static_cast<int>(std::min(kMaxChunk, n - off));
        if constexpr (SpecialId == STANLI_JIT_SPECIAL_LOG_SUM_EXP)
          block_math::block_log_sum_exp(a + off, b + off, out + off, m);
        else
          block_math::block_log_diff_exp(a + off, b + off, out + off, m);
      }
      return;
    }
  }
  for (int64_t i = 0; i < n; ++i)
    out[i] = ir::special_value(SpecialId, a[s0 ? 0 : i], b[s1 ? 0 : i], 0.0);
}

template <uint32_t SpecialId>
void special_binary_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t n = ctx.out.len;
  const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
  const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t i = n; i-- > 0;) {
    double* p0 = ctx.in_adj[0].data
                     ? ctx.in_adj[0].data + (ctx.in_adj[0].len == 1 ? 0 : i)
                     : nullptr;
    double* p1 = ctx.in_adj[1].data
                     ? ctx.in_adj[1].data + (ctx.in_adj[1].len == 1 ? 0 : i)
                     : nullptr;
    double adj[3] = {0.0, 0.0, 0.0};
    ir::special_pullback(SpecialId, ctx.in[0].data[s0 ? 0 : i],
                         ctx.in[1].data[s1 ? 0 : i], 0.0, 0.0, dout[i], adj);
    if (p0) *p0 += adj[0];
    if (p1) *p1 += adj[1];
  }
}

// ---- StanLIR specials on containers -----------------------------------------
// OP_SPECIAL_ELEMENTWISE: idata[0] is a STANLI_JIT_SPECIAL_* id, the inputs
// (2, or 3 for log_mix) are each one element or n, and out[i] is the special
// of element i. The forward and the pullback are the interpreter's own
// (special_value, special_pullback) and the pullback runs in the
// interpreter's order, i ascending and each partial added straight to its
// cell, so the call has the bits of the StanLIR Binary or Ternary op it
// replaces, a broadcast operand included.
[[gnu::noinline]] void log_mix_fwd_fast(KernelCtx& ctx) {
  const int64_t n = ctx.out.len;
  const double* a_ptr = ctx.in[0].data;
  const double* b_ptr = ctx.in[1].data;
  const double* c_ptr = ctx.in[2].data;
  const bool a_scalar = ctx.in[0].len == 1;
  const bool b_scalar = ctx.in[1].len == 1;
  const bool c_scalar = ctx.in[2].len == 1;
  double* out = ctx.out.data;
  bool has_cached = false;
  uint64_t prev_theta_bits = 0;
  double log_t = 0.0;
  double log1m_t = 0.0;
  alignas(64) double hi_buf[kMixBlockChunk];
  alignas(64) double d_buf[kMixBlockChunk];
  alignas(64) double e_buf[kMixBlockChunk];
  alignas(64) double l_buf[kMixBlockChunk];
  for (int64_t off = 0; off < n; off += kMixBlockChunk) {
    const int cnt =
        static_cast<int>(std::min<int64_t>(kMixBlockChunk, n - off));
    bool special = false;
    for (int j = 0; j < cnt; ++j) {
      const int64_t ii = off + j;
      const double theta = a_scalar ? a_ptr[0] : a_ptr[ii];
      const double b = b_scalar ? b_ptr[0] : b_ptr[ii];
      const double c = c_scalar ? c_ptr[0] : c_ptr[ii];
      if (!(theta > 0.0 && theta < 1.0)) {
        hi_buf[j] = 0.0;
        d_buf[j] = 0.0;
        special = true;
        continue;
      }
      uint64_t theta_bits = 0;
      std::memcpy(&theta_bits, &theta, sizeof(theta_bits));
      if (!has_cached || theta_bits != prev_theta_bits) {
        has_cached = true;
        prev_theta_bits = theta_bits;
        log_t = std::log(theta);
        log1m_t = std::log1p(-theta);
      }
      const double u = log_t + b;
      const double v = log1m_t + c;
      const double hi = u > v ? u : v;
      const double d = -std::fabs(u - v);
      const bool ok = std::isfinite(hi) && std::isfinite(d);
      hi_buf[j] = hi;
      d_buf[j] = ok ? d : 0.0;
      special |= !ok;
    }
    block_math::block_exp(d_buf, e_buf, cnt);
    block_math::block_log1p_unchecked(e_buf, l_buf, cnt);
    for (int j = 0; j < cnt; ++j) out[off + j] = hi_buf[j] + l_buf[j];
    if (special) [[unlikely]] {
      for (int j = 0; j < cnt; ++j) {
        const int64_t ii = off + j;
        const double theta = a_scalar ? a_ptr[0] : a_ptr[ii];
        const double b = b_scalar ? b_ptr[0] : b_ptr[ii];
        const double c = c_scalar ? c_ptr[0] : c_ptr[ii];
        bool ok = theta > 0.0 && theta < 1.0 && std::isfinite(hi_buf[j]) &&
                  std::isfinite(b) && std::isfinite(c);
        if (ok) {
          const double d =
              -std::fabs((std::log(theta) + b) - (std::log1p(-theta) + c));
          ok = std::isfinite(d);
        }
        if (!ok) out[ii] = stan::math::log_mix(theta, b, c);
      }
    }
  }
}

[[gnu::noinline]] void log_mix_bwd_fast(KernelCtx& ctx) {
  const int64_t n = ctx.out.len;
  const double* out_adj = ctx.out_adj_vec.data;
  const double* a_ptr = ctx.in[0].data;
  const double* b_ptr = ctx.in[1].data;
  const double* c_ptr = ctx.in[2].data;
  const bool a_in_scalar = ctx.in[0].len == 1;
  const bool b_in_scalar = ctx.in[1].len == 1;
  const bool c_in_scalar = ctx.in[2].len == 1;
  double* a_adj = ctx.in_adj[0].data;
  double* b_adj = ctx.in_adj[1].data;
  double* c_adj = ctx.in_adj[2].data;
  const bool a_adj_scalar = ctx.in_adj[0].len == 1;
  const bool b_adj_scalar = ctx.in_adj[1].len == 1;
  const bool c_adj_scalar = ctx.in_adj[2].len == 1;
  alignas(64) double d_buf[kMixBlockChunk];
  alignas(64) double e_buf[kMixBlockChunk];
  alignas(64) uint8_t ok_buf[kMixBlockChunk];
  alignas(64) uint8_t gt_buf[kMixBlockChunk];
  for (int64_t off = 0; off < n; off += kMixBlockChunk) {
    const int cnt =
        static_cast<int>(std::min<int64_t>(kMixBlockChunk, n - off));
    bool special = false;
    for (int j = 0; j < cnt; ++j) {
      const int64_t ii = off + j;
      const double th = a_in_scalar ? a_ptr[0] : a_ptr[ii];
      const double b = b_in_scalar ? b_ptr[0] : b_ptr[ii];
      const double c = c_in_scalar ? c_ptr[0] : c_ptr[ii];
      const double d = -std::fabs(b - c);
      const bool ok = th > 0.0 && th < 1.0 && std::isfinite(b) &&
                      std::isfinite(c) && std::isfinite(d);
      ok_buf[j] = ok ? 1 : 0;
      d_buf[j] = ok ? d : 0.0;
      gt_buf[j] = b > c ? 1 : 0;
      special |= !ok;
    }
    block_math::block_exp(d_buf, e_buf, cnt);
    for (int j = 0; j < cnt; ++j) {
      const int64_t ii = off + j;
      const double th = a_in_scalar ? a_ptr[0] : a_ptr[ii];
      if (!special || ok_buf[j]) {
        double sink_a = 0.0, sink_b = 0.0, sink_c = 0.0;
        double& adj_a = a_adj ? a_adj[a_adj_scalar ? 0 : ii] : sink_a;
        double& adj_b = b_adj ? b_adj[b_adj_scalar ? 0 : ii] : sink_b;
        double& adj_c = c_adj ? c_adj[c_adj_scalar ? 0 : ii] : sink_c;
        log_mix_rule_with_exp(out_adj[ii], th, gt_buf[j] != 0, e_buf[j], adj_a,
                              adj_b, adj_c);
      } else {
        const double b = b_in_scalar ? b_ptr[0] : b_ptr[ii];
        const double c = c_in_scalar ? c_ptr[0] : c_ptr[ii];
        double adj[3] = {-0.0, -0.0, -0.0};
        ir::special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, th, b, c,
                             ctx.out.data[ii], out_adj[ii], adj);
        if (a_adj) a_adj[a_adj_scalar ? 0 : ii] += adj[0];
        if (b_adj) b_adj[b_adj_scalar ? 0 : ii] += adj[1];
        if (c_adj) c_adj[c_adj_scalar ? 0 : ii] += adj[2];
      }
    }
  }
}

void special_ew_fwd(KernelCtx& ctx) {
  const uint32_t id = (uint32_t)ctx.idata[0];
  const int64_t n = ctx.out.len;
  if (id == STANLI_JIT_SPECIAL_LOG_MIX && ctx.n_in == 3 && n > 0) {
    log_mix_fwd_fast(ctx);
    return;
  }
  const auto at = [&](int k, int64_t i) {
    return k < ctx.n_in ? ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i] : 0.0;
  };
  for (int64_t i = 0; i < n; ++i)
    ctx.out.data[i] = ir::special_value(id, at(0, i), at(1, i), at(2, i));
}

void special_ew_bwd(KernelCtx& ctx) {
  const uint32_t id = (uint32_t)ctx.idata[0];
  const int64_t n = ctx.out.len;
  if (id == STANLI_JIT_SPECIAL_LOG_MIX && ctx.n_in == 3 && n > 0) {
    const double* out_adj = ctx.out_adj_vec.data;
    auto overlaps = [](const double* p1, int64_t l1, const double* p2,
                       int64_t l2) {
      if (!p1 || !p2 || l1 <= 0 || l2 <= 0) return false;
      return p1 < p2 + l2 && p2 < p1 + l1;
    };
    if (!overlaps(ctx.in_adj[0].data, ctx.in_adj[0].len, out_adj, n) &&
        !overlaps(ctx.in_adj[1].data, ctx.in_adj[1].len, out_adj, n) &&
        !overlaps(ctx.in_adj[2].data, ctx.in_adj[2].len, out_adj, n)) {
      log_mix_bwd_fast(ctx);
      return;
    }
  }
  const auto at = [&](int k, int64_t i) {
    return k < ctx.n_in ? ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i] : 0.0;
  };
  // Two operands can share an adjoint cell (one value passed twice, or two
  // operands that CSE merged), so each partial is added to its cell on its
  // own rather than loaded, updated and stored back, which would keep only
  // the last operand's partial. The partials start from -0.0, which every
  // rule's single += or -= leaves exact, so a cell gets the bits that adding
  // in place gave it.
  double* cell[3] = {nullptr, nullptr, nullptr};
  for (int k = 0; k < ctx.n_in && k < 3; ++k) cell[k] = ctx.in_adj[k].data;
  for (int64_t i = 0; i < n; ++i) {
    double adj[3] = {-0.0, -0.0, -0.0};
    ir::special_pullback(id, at(0, i), at(1, i), at(2, i), ctx.out.data[i],
                         ctx.out_adj_vec.data[i], adj);
    for (int k = 0; k < 3; ++k)
      if (cell[k]) cell[k][ctx.in_adj[k].len == 1 ? 0 : i] += adj[k];
  }
}

BackwardPrimalReads reduce_rows_primal_reads(uint8_t variant, uint8_t in_active,
                                             int n_in) {
  (void)in_active;
  (void)n_in;
  if (variant == static_cast<uint8_t>(ir::ReduceOp::Sum))
    return BackwardPrimalReads{0, 0};
  return BackwardPrimalReads{};
}

BackwardPrimalReads special_binary_primal_reads(uint8_t variant,
                                                uint8_t in_active, int n_in) {
  (void)variant;
  if (n_in != 2) return BackwardPrimalReads{};
  return BackwardPrimalReads{static_cast<uint8_t>(in_active ? 3u : 0u), 0};
}

}  // namespace

void register_mixture_kernels() {
  register_kernel(OP_SPECIAL_ELEMENTWISE,
                  Kernel{special_ew_fwd, special_ew_bwd, nullptr});
  register_kernel(OP_LOG_SUM_EXP, Kernel{lse_fwd, lse_bwd, lse_scratch, nullptr,
                                         backward_reads_none});
  Kernel reduce_rows{reduce_rows_fwd, reduce_rows_bwd, nullptr, nullptr,
                     reduce_rows_primal_reads};
  reduce_rows.row_cost = reduce_rows_cost;
  register_kernel(OP_REDUCE_ROWS, reduce_rows);
  register_kernel(OP_LSE2,
                  Kernel{special_binary_fwd<STANLI_JIT_SPECIAL_LOG_SUM_EXP>,
                         special_binary_bwd<STANLI_JIT_SPECIAL_LOG_SUM_EXP>,
                         nullptr, nullptr, special_binary_primal_reads});
  register_kernel(OP_LOG_DIFF_EXP,
                  Kernel{special_binary_fwd<STANLI_JIT_SPECIAL_LOG_DIFF_EXP>,
                         special_binary_bwd<STANLI_JIT_SPECIAL_LOG_DIFF_EXP>,
                         nullptr, nullptr, special_binary_primal_reads});
}

}  // namespace stanli
