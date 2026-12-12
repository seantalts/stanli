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
#include <stanli/extrema_grouping.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/stanlir.hpp>

#include <stan/math.hpp>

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
int64_t lse_scratch(const Op& op, const Slot* slots) {
  return slots[op.in[0]].len;
}

// Packet exp rounds up to a last bit away from the scalar-libm var reference.
double lse_fwd_partials(const double* data, int64_t len, double* partials) {
  const double value = log_sum_exp_value(data, len);
  Eigen::Map<Eigen::ArrayXd>(partials, len) =
      (Eigen::Map<const Eigen::ArrayXd>(data, len) - value).exp();
  return value;
}

void lse_fwd(KernelCtx& ctx) {
  ctx.out.data[0] =
      lse_fwd_partials(ctx.in[0].data, ctx.in[0].len, ctx.scratch);
}

void lse_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.in[0].len;
  Eigen::Map<Eigen::ArrayXd>(ctx.in_adj[0].data, n) +=
      ctx.out_adj * Eigen::Map<const Eigen::ArrayXd>(ctx.scratch, n);
}

// ---- log_sum_exp over packed rows -----------------------------------------
// One flat row-major input, idata[0] = row width K, and one scalar output per
// row. Each row takes the exact scalar OP_LOG_SUM_EXP path above. Reduction is
// deliberately a separate op: this kernel maps rows and does not choose how
// the caller groups their target terms.
void lse_rows_fwd(KernelCtx& ctx) {
  assert(ctx.n_idata == 1);
  const int64_t K = ctx.idata[0];
  assert(K > 0 && ctx.in[0].len == ctx.out.len * K);
  for (int64_t r = 0; r < ctx.out.len; ++r) {
    const int64_t off = r * K;
    ctx.out.data[r] =
        lse_fwd_partials(ctx.in[0].data + off, K, ctx.scratch + off);
  }
}

void lse_rows_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  assert(ctx.n_idata == 1);
  const int64_t K = ctx.idata[0];
  assert(K > 0 && ctx.in[0].len == ctx.out.len * K);
  for (int64_t r = 0; r < ctx.out.len; ++r) {
    const int64_t off = r * K;
    const double scale = ctx.out_adj_vec.data[r];
    Eigen::Map<Eigen::ArrayXd>(ctx.in_adj[0].data + off, K) +=
        scale * Eigen::Map<const Eigen::ArrayXd>(ctx.scratch + off, K);
  }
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

// Rows [lo, hi), with every operand in a local: a lambda's captures would
// be loaded again after each store.
void rows_fwd(const RowsOf w, const double* in, double* out, int64_t lo,
              int64_t hi) {
  if (w.cs == 1) {
    for (int64_t r = lo; r < hi; ++r)
      out[r] = ir::reduce_row_value(w.op, w.law, w.aux, in + r * w.rs, w.K);
    return;
  }
  std::vector<double> tile((size_t)(kTileRows * w.K));
  for (int64_t r0 = lo; r0 < hi; r0 += kTileRows) {
    const int64_t n = std::min(kTileRows, hi - r0);
    for (int64_t k = 0; k < w.K; ++k) {
      const double* col = in + r0 * w.rs + k * w.cs;
      for (int64_t r = 0; r < n; ++r)
        tile[(size_t)(r * w.K + k)] = col[r * w.rs];
    }
    for (int64_t r = 0; r < n; ++r)
      out[r0 + r] =
          ir::reduce_row_value(w.op, w.law, w.aux, tile.data() + r * w.K, w.K);
  }
}

void rows_bwd(const RowsOf w, const double* in, const double* out,
              const double* out_adj, double* in_adj, int64_t lo, int64_t hi) {
  if (w.cs == 1) {
    for (int64_t r = lo; r < hi; ++r)
      ir::reduce_row_pullback(w.op, in + r * w.rs, w.K, out[r], out_adj[r],
                              in_adj + r * w.rs);
    return;
  }
  std::vector<double> xt((size_t)(kTileRows * w.K)), ct(xt.size());
  for (int64_t r0 = lo; r0 < hi; r0 += kTileRows) {
    const int64_t n = std::min(kTileRows, hi - r0);
    for (int64_t k = 0; k < w.K; ++k) {
      const int64_t at = r0 * w.rs + k * w.cs;
      for (int64_t r = 0; r < n; ++r) {
        xt[(size_t)(r * w.K + k)] = in[at + r * w.rs];
        ct[(size_t)(r * w.K + k)] = in_adj[at + r * w.rs];
      }
    }
    for (int64_t r = 0; r < n; ++r)
      ir::reduce_row_pullback(w.op, xt.data() + r * w.K, w.K, out[r0 + r],
                              out_adj[r0 + r], ct.data() + r * w.K);
    for (int64_t k = 0; k < w.K; ++k) {
      double* col = in_adj + r0 * w.rs + k * w.cs;
      for (int64_t r = 0; r < n; ++r) col[r * w.rs] = ct[(size_t)(r * w.K + k)];
    }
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

// ---- plain sum over packed rows -------------------------------------------
// The same packing, without the exponential: idata[0] = row width K, one
// output per row. Each row is summed as an in-order OP_SUM_VEC sums it, so a
// row is bit-identical to the OP_SUM_VEC a fused lane replaces.
void sum_rows_fwd(KernelCtx& ctx) {
  assert(ctx.n_idata == 1);
  const int64_t K = ctx.idata[0];
  assert(K > 0 && ctx.in[0].len == ctx.out.len * K);
  for (int64_t r = 0; r < ctx.out.len; ++r)
    ctx.out.data[r] =
        sum_grouped(ctx.in[0].data + r * K, K, SumGrouping::InOrder, 0);
}

void sum_rows_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  assert(ctx.n_idata == 1);
  const int64_t K = ctx.idata[0];
  assert(K > 0 && ctx.in[0].len == ctx.out.len * K);
  for (int64_t r = 0; r < ctx.out.len; ++r) {
    double* row = ctx.in_adj[0].data + r * K;
    const double scale = ctx.out_adj_vec.data[r];
    for (int64_t k = 0; k < K; ++k) row[k] += scale;
  }
}

// ---- log_sum_exp(a, b) / log_mix(theta, a, b) -----------------------------
// Shape dispatch matches the elementwise binaries: each argument is len 1
// (broadcast) or len N, out is len N, out[n] applies the scalar stan-math
// function to element n. N == 1 is exactly the old scalar kernel; the len-N
// form is the vectorized body of a per-observation mixture loop.
//
// Scratch is NArgs partials per element, [n * NArgs + k]. `f` writes that
// element's partials and returns its value.
template <int NArgs>
int64_t mix_scratch(const Op& op, const Slot* slots) {
  return NArgs * slots[op.out].len;
}

template <int NArgs, typename F>
void mix_fwd(KernelCtx& ctx, F&& f) {
  const int64_t n = ctx.out.len;
  for (int64_t i = 0; i < n; ++i) {
    double a[NArgs];
    for (int k = 0; k < NArgs; ++k)
      a[k] = ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i];
    ctx.out.data[i] = f(a, ctx.scratch + i * NArgs);
  }
}

template <int NArgs>
void mix_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.out.len;
  for (int k = 0; k < NArgs; ++k) {
    if (!ctx.in_adj[k].data) continue;
    if (ctx.in_adj[k].len == 1 && n > 1) {
      // Broadcast argument: every element contributes. Accumulate with i
      // descending -- the order N scalar ops would add to this adjoint in
      // the executor's reverse sweep -- so the fused op is bit-identical
      // to the loop it replaces.
      double acc = 0;
      for (int64_t i = n; i-- > 0;)
        acc += ctx.out_adj_vec.data[i] * ctx.scratch[i * NArgs + k];
      ctx.in_adj[k].data[0] += acc;
    } else {
      for (int64_t i = 0; i < n; ++i)
        ctx.in_adj[k].data[i] +=
            ctx.out_adj_vec.data[i] * ctx.scratch[i * NArgs + k];
    }
  }
}

template <int NArgs>
bool mix_micro(const KernelCtx& ctx, std::vector<BwdMicro>& out) {
  if (ctx.out.len != 1) return false;
  for (int k = 0; k < NArgs; ++k)
    if (ctx.in_adj[k].data && ctx.in_adj[k].len != 1) return false;
  for (int k = 0; k < NArgs; ++k)
    if (ctx.in_adj[k].data)
      out.push_back(bwd_micro(kMicroScaled, ctx.in_adj[k].data,
                              ctx.out_adj_vec.data, ctx.scratch + k));
  return true;
}

void lse2_fwd(KernelCtx& ctx) {
  mix_fwd<2>(ctx, [](const double* a, double* p) {
    p[0] = stan::math::inv_logit(a[0] - a[1]);
    p[1] = stan::math::inv_logit(a[1] - a[0]);
    return stan::math::log_sum_exp(a[0], a[1]);
  });
}

// log_diff_exp(a, b) = log(exp(a) - exp(b)). Truncation is what wants
// it: stanc3 lowers `y ~ foo(...) T[l, u]` into the density minus
// log_diff_exp(foo_lcdf(u|...), foo_lcdf(l|...)).
void log_diff_exp_fwd(KernelCtx& ctx) {
  mix_fwd<2>(ctx, [](const double* a, double* p) {
    p[0] = -1.0 / stan::math::expm1(a[1] - a[0]);
    p[1] = -1.0 / stan::math::expm1(a[0] - a[1]);
    return stan::math::log_diff_exp(a[0], a[1]);
  });
}

void log_mix_fwd(KernelCtx& ctx) {
  mix_fwd<3>(ctx, [](const double* a, double* p) {
    const double value = stan::math::log_mix(a[0], a[1], a[2]);
    double theta = a[0];
    double one_m_exp_lam2_m_lam1 = 0.0;
    double one_m_t_prod_exp_lam2_m_lam1 = 0.0;
    double one_d = 0.0;
    if (a[1] > a[2]) {
      stan::math::log_mix_partial_helper(theta, a[1], a[2],
                                         one_m_exp_lam2_m_lam1,
                                         one_m_t_prod_exp_lam2_m_lam1, one_d);
    } else {
      stan::math::log_mix_partial_helper(1.0 - theta, a[2], a[1],
                                         one_m_exp_lam2_m_lam1,
                                         one_m_t_prod_exp_lam2_m_lam1, one_d);
      one_m_exp_lam2_m_lam1 = -one_m_exp_lam2_m_lam1;
      theta = one_m_t_prod_exp_lam2_m_lam1;
      one_m_t_prod_exp_lam2_m_lam1 = 1.0 - a[0];
    }
    p[0] = one_m_exp_lam2_m_lam1 * one_d;
    p[1] = theta * one_d;
    p[2] = one_m_t_prod_exp_lam2_m_lam1 * one_d;
    return value;
  });
}

// ---- StanLIR specials on containers -----------------------------------------
// OP_SPECIAL_ELEMENTWISE: idata[0] is a STANLI_JIT_SPECIAL_* id, the inputs
// (2, or 3 for log_mix) are each one element or n, and out[i] is the special
// of element i. The forward and the pullback are the interpreter's own
// (special_value, special_pullback) and the pullback runs in the
// interpreter's order, i ascending and each partial added straight to its
// cell, so the call has the bits of the StanLIR Binary or Ternary op it
// replaces, a broadcast operand included.
void special_ew_fwd(KernelCtx& ctx) {
  const uint32_t id = (uint32_t)ctx.idata[0];
  const int64_t n = ctx.out.len;
  if (id == STANLI_JIT_SPECIAL_LOG_MIX && ctx.n_in == 3 && n > 0) {
    const double* a_ptr = ctx.in[0].data;
    const double* b_ptr = ctx.in[1].data;
    const double* c_ptr = ctx.in[2].data;
    const int64_t a_len = ctx.in[0].len;
    const int64_t b_len = ctx.in[1].len;
    const int64_t c_len = ctx.in[2].len;
    bool has_cached = false;
    uint64_t prev_theta_bits = 0;
    double log_t = 0.0;
    double log1m_t = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      const double theta = a_len == 1 ? a_ptr[0] : a_ptr[i];
      const double b = b_len == 1 ? b_ptr[0] : b_ptr[i];
      const double c = c_len == 1 ? c_ptr[0] : c_ptr[i];
      if (std::isnan(b) || std::isnan(c) || !(theta >= 0.0 && theta <= 1.0)) {
        ctx.out.data[i] = stan::math::log_mix(theta, b, c);
      } else {
        uint64_t theta_bits = 0;
        std::memcpy(&theta_bits, &theta, sizeof(theta_bits));
        if (!has_cached || theta_bits != prev_theta_bits) {
          has_cached = true;
          prev_theta_bits = theta_bits;
          log_t = std::log(theta);
          log1m_t = stan::math::log1m(theta);
        }
        ctx.out.data[i] = stan::math::log_sum_exp(log_t + b, log1m_t + c);
      }
    }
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
  if (id == STANLI_JIT_SPECIAL_LOG_MIX && ctx.n_in == 3 && ctx.in[0].len == 1 &&
      n > 0) {
    const double* out_adj = ctx.out_adj_vec.data;
    double* a_adj = ctx.in_adj[0].data;
    double* b_adj = ctx.in_adj[1].data;
    double* c_adj = ctx.in_adj[2].data;
    const int64_t b_adj_len = ctx.in_adj[1].len;
    const int64_t c_adj_len = ctx.in_adj[2].len;
    auto overlaps = [](const double* p1, int64_t l1, const double* p2,
                       int64_t l2) {
      if (!p1 || !p2 || l1 <= 0 || l2 <= 0) return false;
      return p1 < p2 + l2 && p2 < p1 + l1;
    };
    if (!overlaps(a_adj, 1, out_adj, n) &&
        !overlaps(b_adj, b_adj_len, out_adj, n) &&
        !overlaps(c_adj, c_adj_len, out_adj, n) &&
        !overlaps(a_adj, 1, b_adj, b_adj_len) &&
        !overlaps(a_adj, 1, c_adj, c_adj_len) &&
        !overlaps(b_adj, b_adj_len, c_adj, c_adj_len)) {
      const double theta = ctx.in[0].data[0];
      const double* b_ptr = ctx.in[1].data;
      const double* c_ptr = ctx.in[2].data;
      const int64_t b_len = ctx.in[1].len;
      const int64_t c_len = ctx.in[2].len;
      const bool b_scalar = ctx.in_adj[1].len == 1;
      const bool c_scalar = ctx.in_adj[2].len == 1;
      double acc_a = a_adj ? *a_adj : 0.0;
      double acc_b = (b_adj && b_scalar) ? *b_adj : 0.0;
      double acc_c = (c_adj && c_scalar) ? *c_adj : 0.0;
      for (int64_t i = 0; i < n; ++i) {
        const double b = b_len == 1 ? b_ptr[0] : b_ptr[i];
        const double c = c_len == 1 ? c_ptr[0] : c_ptr[i];
        double adj[3] = {acc_a, b_adj ? (b_scalar ? acc_b : b_adj[i]) : 0.0,
                         c_adj ? (c_scalar ? acc_c : c_adj[i]) : 0.0};
        ir::special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, theta, b, c,
                             ctx.out.data[i], ctx.out_adj_vec.data[i], adj);
        acc_a = adj[0];
        if (b_adj) {
          if (b_scalar)
            acc_b = adj[1];
          else
            b_adj[i] = adj[1];
        }
        if (c_adj) {
          if (c_scalar)
            acc_c = adj[2];
          else
            c_adj[i] = adj[2];
        }
      }
      if (a_adj) *a_adj = acc_a;
      if (b_adj && b_scalar) *b_adj = acc_b;
      if (c_adj && c_scalar) *c_adj = acc_c;
      return;
    }
  }
  const auto at = [&](int k, int64_t i) {
    return k < ctx.n_in ? ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i] : 0.0;
  };
  double* cell[3] = {nullptr, nullptr, nullptr};
  for (int k = 0; k < ctx.n_in && k < 3; ++k) cell[k] = ctx.in_adj[k].data;
  for (int64_t i = 0; i < n; ++i) {
    double* c[3];
    double adj[3];
    for (int k = 0; k < 3; ++k) {
      c[k] = cell[k] ? cell[k] + (ctx.in_adj[k].len == 1 ? 0 : i) : nullptr;
      adj[k] = c[k] ? *c[k] : 0.0;
    }
    ir::special_pullback(id, at(0, i), at(1, i), at(2, i), ctx.out.data[i],
                         ctx.out_adj_vec.data[i], adj);
    for (int k = 0; k < 3; ++k)
      if (c[k]) *c[k] = adj[k];
  }
}

}  // namespace

void register_mixture_kernels() {
  register_kernel(OP_SPECIAL_ELEMENTWISE,
                  Kernel{special_ew_fwd, special_ew_bwd, nullptr});
  register_kernel(OP_LOG_SUM_EXP, Kernel{lse_fwd, lse_bwd, lse_scratch});
  register_kernel(OP_LOG_SUM_EXP_ROWS,
                  Kernel{lse_rows_fwd, lse_rows_bwd, lse_scratch});
  register_kernel(OP_SUM_ROWS, Kernel{sum_rows_fwd, sum_rows_bwd, nullptr});
  Kernel reduce_rows{reduce_rows_fwd, reduce_rows_bwd, nullptr};
  reduce_rows.row_cost = reduce_rows_cost;
  register_kernel(OP_REDUCE_ROWS, reduce_rows);
  register_kernel(
      OP_LSE2, with_cached_micro(Kernel{lse2_fwd, mix_bwd<2>, mix_scratch<2>},
                                 mix_micro<2>));
  register_kernel(
      OP_LOG_DIFF_EXP,
      with_cached_micro(Kernel{log_diff_exp_fwd, mix_bwd<2>, mix_scratch<2>},
                        mix_micro<2>));
  register_kernel(OP_LOG_MIX, with_cached_micro(Kernel{log_mix_fwd, mix_bwd<3>,
                                                       mix_scratch<3>},
                                                mix_micro<3>));
}

}  // namespace stanli
