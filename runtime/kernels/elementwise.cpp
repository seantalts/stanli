// Native elementwise / structural ops with hand-written vjps.
#include "add_n_fold.hpp"
#include <stanli/extrema_grouping.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>

#include <stan/math/prim/fun/prod.hpp>
#include <stan/math/prim/fun/max.hpp>
#include <stan/math/prim/fun/min.hpp>
#include <stan/math/rev/core.hpp>

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

#if defined(__GNUC__) || defined(__clang__)
#define STANLI_ALIGN_FUNCTION_64 __attribute__((aligned(64)))
#else
#define STANLI_ALIGN_FUNCTION_64
#endif

// OP_ADD_N: scalar out = sum of scalar inputs.
void add_n_fwd(KernelCtx& ctx) { add_n_fold<>(ctx); }

void add_n_bwd(KernelCtx& ctx) {
  for (int i = 0; i < ctx.n_in; ++i)
    if (ctx.in_adj[i].data) ctx.in_adj[i].data[0] += ctx.out_adj;
}

// OP_MATVEC: out = X * beta, X data laid out COLUMN-major (Stan/Eigen
// convention), idata = {rows, cols}. X as a parameter is out of scope.
// With dynamic lengths the output may carry a live row count below the
// capacity in idata, with X's live entries packed at the front.
void matvec_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.dyn_lengths ? ctx.out.len : ctx.idata[0];
  const int64_t cols = live_product_cols(ctx, 2);
  Eigen::Map<const Eigen::MatrixXd> Xm(ctx.in[0].data, rows, cols);
  Eigen::Map<const Eigen::VectorXd> bm(ctx.in[1].data, cols);
  Eigen::Map<Eigen::VectorXd> outm(ctx.out.data, rows);
  outm.noalias() = Xm * bm;
}
void matvec_bwd(KernelCtx& ctx) {
  const int64_t rows = ctx.dyn_lengths ? ctx.out_adj_vec.len : ctx.idata[0];
  const int64_t cols = live_product_cols(ctx, 2);
  if (ctx.in_adj[1].data != nullptr) {
    Eigen::Map<const Eigen::MatrixXd> Xm(ctx.in[0].data, rows, cols);
    Eigen::Map<const Eigen::VectorXd> doutm(ctx.out_adj_vec.data, rows);
    Eigen::Map<Eigen::VectorXd> adjm(ctx.in_adj[1].data, cols);
    // CmdStan's Matrix<var> exposes a scalar adjoint expression to Eigen.
    // A plain double Map selects a different, packetized reduction; severe
    // cancellation can turn that reassociation into thousands of ULP.
    adjm +=
        Xm.transpose() * doutm.unaryExpr([](double value) { return value; });
  }
}

// OP_SUM_VEC: scalar out = sum(x), grouped by the variant (SumGrouping).
void sum_vec_fwd(KernelCtx& ctx) {
  ctx.out.data[0] =
      sum_grouped(ctx.in[0].data, ctx.in[0].len, (SumGrouping)ctx.variant,
                  ctx.n_idata > 0 ? ctx.idata[0] : 0);
}
void sum_vec_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data)
    for (int64_t i = 0; i < ctx.in[0].len; ++i)
      ctx.in_adj[0].data[i] += ctx.out_adj;
}

// OP_SEGMENT_SUM: out[r] = sum of in[idata[r] .. idata[r+1]), ascending from
// zero, so an empty segment is 0.0. idata holds out.len + 1 offsets.
void segment_sum_fwd(KernelCtx& ctx) {
  for (int64_t r = 0; r < ctx.out.len; ++r) {
    double acc = 0;
    for (int64_t k = ctx.idata[r]; k < ctx.idata[r + 1]; ++k)
      acc += ctx.in[0].data[k];
    ctx.out.data[r] = acc;
  }
}
void segment_sum_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const double* dout =
      ctx.out_adj_vec.data != nullptr ? ctx.out_adj_vec.data : &ctx.out_adj;
  for (int64_t r = 0; r < ctx.out.len; ++r)
    for (int64_t k = ctx.idata[r]; k < ctx.idata[r + 1]; ++k)
      ctx.in_adj[0].data[k] += dout[r];
}

// OP_SLIDING_SUM: out[t] = sum(x[start0 + t .. start0 + t + W - 1]) for
// t = 0..trip-1. idata = {start0, W, trip [, phase]}.
// Low 4 bits of variant carry SumGrouping; bit 7 (0x80) enables Fast-mode
// O(N) sliding window updates when W >= 8 and inputs are finite.
void sliding_sum_fwd(KernelCtx& ctx) {
  const int64_t start0 = ctx.idata[0];
  const int64_t W = ctx.idata[1];
  const int64_t trip = ctx.idata[2];
  const double* x = ctx.in[0].data + start0;
  double* out = ctx.out.data;
  const bool fast = (ctx.variant & 0x80u) != 0;
  if (fast && W >= 8 && trip >= 4) {
    bool all_fin = true;
    const int64_t span = trip + W - 1;
    for (int64_t i = 0; i < span; ++i) all_fin &= std::isfinite(x[i]);
    if (all_fin) {
      double acc = 0.0;
      for (int64_t j = 0; j < W; ++j) acc += x[j];
      out[0] = acc;
      for (int64_t t = 1; t < trip; ++t) {
        acc += x[t + W - 1] - x[t - 1];
        out[t] = acc;
      }
      return;
    }
  }
  const SumGrouping grouping = (SumGrouping)(ctx.variant & 0x0Fu);
  const int64_t phase = ctx.n_idata >= 4 ? ctx.idata[3] : 0;
  if (grouping == SumGrouping::InOrder && W <= kPlainSumMax) {
    for (int64_t t = 0; t < trip; ++t) {
      const double* p = x + t;
      double acc = 0.0;
      for (int64_t j = 0; j < W; ++j) acc += p[j];
      out[t] = acc;
    }
    return;
  }
  for (int64_t t = 0; t < trip; ++t)
    out[t] = sum_grouped(x + t, W, grouping, phase);
}

void sliding_sum_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t start0 = ctx.idata[0];
  const int64_t W = ctx.idata[1];
  const int64_t trip = ctx.idata[2];
  const double* dout =
      ctx.out_adj_vec.data != nullptr ? ctx.out_adj_vec.data : &ctx.out_adj;
  double* dx = ctx.in_adj[0].data + start0;
  const int64_t span = trip + W - 1;
  const bool fast = (ctx.variant & 0x80u) != 0;
  if (fast && W >= 8 && trip >= 4) {
    bool all_fin = true;
    for (int64_t t = 0; t < trip; ++t) all_fin &= std::isfinite(dout[t]);
    if (all_fin) {
      double win = 0.0;
      for (int64_t k = 0; k < span; ++k) {
        if (k < trip) win += dout[k];
        if (k >= W) win -= dout[k - W];
        dx[k] += win;
      }
      return;
    }
  }
  // Exact descending-trip accumulation order matching the rolled backward loop.
  for (int64_t k = 0; k < span; ++k) {
    const int64_t t_lo = k >= W ? k - W + 1 : 0;
    const int64_t t_hi = k < trip ? k : trip - 1;
    double s = dx[k];
    for (int64_t t = t_hi; t >= t_lo; --t) s += dout[t];
    dx[k] = s;
  }
}

// OP_PROD_VEC: product of a vector/row-vector.
// Bit 0 preserves the ascending scalar reduction selected by Eigen when the
// source expression contains a strided matrix row. Bit 1 marks an active
// expression: Matrix<var> has no double packet reducer, so its value follows
// the same ascending scalar order even for a contiguous named vector.
// Bit 2 carries a known nonzero phase for a contiguous direct view.
// Eigen's redux normally chooses its packet boundary from the input address.
// Values share one arena, so that would make the arithmetic grouping
// depend on every value laid out before this one.  The explicit same-type
// CwiseUnary expression has no DirectAccessBit but retains packet access:
// first_default_aligned is consequently lane zero, matching the Eigen value
// CmdStan passes to stan::math::prod without allocating a copy here.
void prod_vec_fwd(KernelCtx& ctx) {
  if (ctx.in[0].len == 0) {  // an empty runtime range
    ctx.out.data[0] = 1.0;
    return;
  }
  assert(ctx.variant <= 7);
  assert((ctx.variant & 6u) != 6u);
  if (ctx.variant & 4u) {
    assert(ctx.idata != nullptr && ctx.n_idata == 1);
    ctx.out.data[0] = prod_phased(ctx.in[0].data, ctx.in[0].len, ctx.idata[0]);
  } else if (ctx.variant & 3u) {
    double product = ctx.in[0].data[0];
    for (int64_t i = 1; i < ctx.in[0].len; ++i) product *= ctx.in[0].data[i];
    ctx.out.data[0] = product;
  } else {
    using Vec = Eigen::Matrix<double, Eigen::Dynamic, 1>;
    const Eigen::Map<const Vec> input(ctx.in[0].data, ctx.in[0].len);
    ctx.out.data[0] = stan::math::prod(
        input.unaryExpr(Eigen::internal::core_cast_op<double, double>()));
  }
}
void prod_vec_bwd_fallback(KernelCtx& ctx) {
  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<stan::math::var, Eigen::Dynamic, 1> input(ctx.in[0].len);
  for (int64_t i = 0; i < ctx.in[0].len; ++i) input(i) = ctx.in[0].data[i];
  stan::math::var product;
  if (ctx.variant & 1u) {
    // A strided row expression takes Eigen's ascending scalar reducer.
    product = input(0);
    for (int64_t i = 1; i < ctx.in[0].len; ++i) product *= input(i);
  } else {
    product = stan::math::prod(input);
  }
  stan::math::var seeded = product * ctx.out_adj;
  stan::math::grad(seeded.vi_);
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.in_adj[0].data[i] += input(i).adj();
}

// The products of prod_vec_bwd below without its checks, when no check can
// fail: every |x| lies in [2^-K, 2^K] with K = 900 / n and |dout| in
// [2^-64, 2^64], so each prefix, suffix and partial is a product of at most
// n factors and stays a finite normal far from either limit. The products
// are formed in the same order as below, so the adjoints are the same bits.
// NaN fails both comparisons. Returns whether it added the adjoints.
bool prod_vec_bwd_in_range(const double* x, int64_t n, double dout,
                           double* adj) {
  constexpr int64_t kMax = 128;
  if (n > kMax) return false;
  const double ad = std::fabs(dout);
  if (!(ad >= 0x1p-64 && ad <= 0x1p64)) return false;
  const double hi = std::ldexp(1.0, static_cast<int>(900 / n));
  const double lo = 1.0 / hi;
  bool ok = true;
  for (int64_t i = 0; i < n; ++i) {
    const double a = std::fabs(x[i]);
    ok &= (a >= lo) & (a <= hi);
  }
  if (!ok) return false;
  double pre[kMax];
  double p = 1.0;
  for (int64_t i = 0; i < n; ++i) {
    pre[i] = p;
    p *= x[i];
  }
  double s = dout;
  for (int64_t i = n; i-- > 0;) {
    pre[i] *= s;
    s *= x[i];
  }
  for (int64_t i = 0; i < n; ++i) adj[i] += pre[i];
  return true;
}

void prod_vec_bwd(KernelCtx& ctx) {
  double* adj = ctx.in_adj[0].data;
  if (!adj) return;
  const int64_t n = ctx.in[0].len;
  if (n <= 0) return;
  const double dout = ctx.out_adj;
  if (n == 1) {
    adj[0] += dout;
    return;
  }
  const double* x = ctx.in[0].data;
  if (prod_vec_bwd_in_range(x, n, dout, adj)) return;
  constexpr double kMinNormal = std::numeric_limits<double>::min();
  if (!std::isfinite(dout) || (dout != 0.0 && std::fabs(dout) < kMinNormal)) {
    prod_vec_bwd_fallback(ctx);
    return;
  }
  if (dout == 0.0) {
    double max_prod = 1.0;
    for (int64_t i = 0; i < n; ++i) {
      const double xi = x[i];
      if (!std::isfinite(xi)) {
        prod_vec_bwd_fallback(ctx);
        return;
      }
      const double ax = std::fabs(xi);
      if (ax > 1.0) {
        max_prod *= ax;
        if (!std::isfinite(max_prod)) {
          prod_vec_bwd_fallback(ctx);
          return;
        }
      }
    }
    return;
  }

  constexpr int64_t kStack = 256;
  double stack_buf[kStack];
  std::vector<double> heap_buf;
  double* buf = stack_buf;
  if (n > kStack) {
    heap_buf.resize((size_t)n);
    buf = heap_buf.data();
  }

  double p = 1.0;
  double post_zero_max = 1.0;
  bool prefix_zero = false;
  for (int64_t i = 0; i < n; ++i) {
    const double xi = x[i];
    if (!std::isfinite(xi)) {
      prod_vec_bwd_fallback(ctx);
      return;
    }
    buf[i] = p;
    if (xi == 0.0) {
      p = 0.0;
      prefix_zero = true;
    } else if (!prefix_zero) {
      p *= xi;
      if (!std::isfinite(p) || std::fabs(p) < kMinNormal) {
        prod_vec_bwd_fallback(ctx);
        return;
      }
    } else {
      const double ax = std::fabs(xi);
      if (ax > 1.0) {
        post_zero_max *= ax;
        if (!std::isfinite(post_zero_max)) {
          prod_vec_bwd_fallback(ctx);
          return;
        }
      }
    }
  }

  double s = dout;
  bool suffix_zero = false;
  for (int64_t i = n; i-- > 0;) {
    const double c = buf[i] * s;
    if (!std::isfinite(c) ||
        (buf[i] != 0.0 && !suffix_zero && std::fabs(c) < kMinNormal)) {
      prod_vec_bwd_fallback(ctx);
      return;
    }
    buf[i] = c;
    const double xi = x[i];
    if (xi == 0.0) {
      s = 0.0;
      suffix_zero = true;
    } else if (!suffix_zero) {
      s *= xi;
      if (!std::isfinite(s) || std::fabs(s) < kMinNormal) {
        prod_vec_bwd_fallback(ctx);
        return;
      }
    }
  }
  for (int64_t i = 0; i < n; ++i) adj[i] += buf[i];
}

// OP_EXTREMA_VEC: min/max of a direct named vector/row-vector. Bit 0 selects
// max and bit 1 marks an active expression.
// Stan Math defines extrema of an empty real
// Eigen container as +/- infinity.  For nonempty inputs, the same-type unary
// expression deliberately clears DirectAccessBit while retaining packet
// access, so Eigen begins its packet reduction at lane zero just as it does
// for CmdStan's aligned owning VectorXd.  A direct Map would instead make
// signed-zero/NaN tie grouping depend on this slot's arena address.
void extrema_vec_fwd(KernelCtx& ctx) {
  assert(ctx.variant <= 7);
  assert((ctx.variant & 6u) != 6u);
  const bool maximum = ctx.variant & 1u;
  if (ctx.in[0].len == 0) {
    ctx.out.data[0] = maximum ? -std::numeric_limits<double>::infinity()
                              : std::numeric_limits<double>::infinity();
    return;
  }
  if (ctx.variant & 4u) {
    assert(ctx.idata != nullptr && ctx.n_idata == 1);
    ctx.out.data[0] =
        extrema_phased(ctx.in[0].data, ctx.in[0].len, ctx.idata[0], maximum);
    return;
  }
  if (ctx.variant & 2u) {
    // Matrix<var> has no packet extrema reducer. Eigen retains coefficient
    // zero, then replaces it only on a strict comparison while scanning in
    // order. This distinction controls signed-zero bits, interior NaNs, and
    // which tied coefficient receives the adjoint.
    int64_t selected = 0;
    double value = ctx.in[0].data[0];
    for (int64_t i = 1; i < ctx.in[0].len; ++i) {
      const double candidate = ctx.in[0].data[i];
      if (maximum ? value < candidate : candidate < value) {
        value = candidate;
        selected = i;
      }
    }
    ctx.out.data[0] = value;
    if (ctx.scratch != nullptr) ctx.scratch[0] = static_cast<double>(selected);
    return;
  }
  using Vec = Eigen::Matrix<double, Eigen::Dynamic, 1>;
  const Eigen::Map<const Vec> input(ctx.in[0].data, ctx.in[0].len);
  const auto owning_grouping =
      input.unaryExpr(Eigen::internal::core_cast_op<double, double>());
  Eigen::Index selected = 0;
  // Keep Stan Math's exact value path. Eigen's index-returning overload can
  // select a different packet evaluator for NaNs and signed-zero ties, so it
  // is used only to remember the reverse destination.
  ctx.out.data[0] = maximum ? stan::math::max(owning_grouping)
                            : stan::math::min(owning_grouping);
  if (!maximum)
    (void)owning_grouping.minCoeff(&selected);
  else
    (void)owning_grouping.maxCoeff(&selected);
  if (ctx.scratch != nullptr) ctx.scratch[0] = static_cast<double>(selected);
}
void extrema_vec_bwd(KernelCtx& ctx) {
  // Phased variants exist only for forward-mode generated quantities and
  // share transient scratch whose contents need not survive the sweep.
  if (ctx.variant & 4u) return;
  if (!ctx.in_adj[0].data || ctx.in[0].len == 0) return;
  ctx.in_adj[0].data[static_cast<int64_t>(ctx.scratch[0])] += ctx.out_adj;
}

// One selected coefficient for reverse mode. Phased reductions are emitted
// only for the forward double path.
int64_t extrema_scratch(const Op& op, const Slot* slots) {
  (void)slots;
  if ((op.variant & 4u) != 0) return 0;
  return 1;
}

// OP_INDEX: scalar out = in[flat], idata = {flat}. Backward scatters.
void index_fwd(KernelCtx& ctx) {
  ctx.out.data[0] = ctx.in[0].data[ctx.idata[0]];
}
void index_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data) ctx.in_adj[0].data[ctx.idata[0]] += ctx.out_adj;
}
bool index_micro(const KernelCtx& ctx, std::vector<BwdMicro>& out) {
  if (ctx.out.len != 1) return false;
  if (ctx.in_adj[0].data)
    out.push_back(bwd_micro(kMicroAdd, ctx.in_adj[0].data + ctx.idata[0],
                            ctx.out_adj_vec.data));
  return true;
}

// OP_SET_INDEX: out = copy(in[0]) with out[flat] = in[1] (scalar).
void set_index_fwd(KernelCtx& ctx) {
  for (int64_t i = 0; i < ctx.out.len; ++i) ctx.out.data[i] = ctx.in[0].data[i];
  ctx.out.data[ctx.idata[0]] = ctx.in[1].data[0];
}
void set_index_bwd(KernelCtx& ctx) {
  const int64_t f = ctx.idata[0];
  if (ctx.in_adj[0].data)
    for (int64_t i = 0; i < ctx.out.len; ++i)
      if (i != f) ctx.in_adj[0].data[i] += ctx.out_adj_vec.data[i];
  if (ctx.in_adj[1].data) ctx.in_adj[1].data[0] += ctx.out_adj_vec.data[f];
}

// OP_SET_INDEX_INPLACE: same update, but out IS in[0] (one slot, so one
// arena buffer and one adjoint buffer). Sound only where the graph pass
// proved this write is the last use of that vector, so destroying the old
// element is unobservable.
void set_index_inplace_fwd(KernelCtx& ctx) {
  ctx.out.data[ctx.idata[0]] = ctx.in[1].data[0];
}
// in[0].adj and out.adj alias, so the elementwise `in.adj += out.adj` of
// the copying form is already done. Element f is the exception: it belongs
// to the written value, not to the overwritten vector, so hand it over and
// clear it.
void set_index_inplace_bwd(KernelCtx& ctx) {
  const int64_t f = ctx.idata[0];
  if (ctx.in_adj[1].data) ctx.in_adj[1].data[0] += ctx.out_adj_vec.data[f];
  ctx.out_adj_vec.data[f] = 0.0;
}

// OP_SLICE: out = in[start .. start+out.len), idata = {start}.
void slice_fwd(KernelCtx& ctx) {
  const int64_t start = ctx.idata[0];
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = ctx.in[0].data[start + i];
}
void slice_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t start = ctx.idata[0];
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.in_adj[0].data[start + i] += ctx.out_adj_vec.data[i];
}

// OP_DYNAMIC_SLICE: the 1-based integer in[1] selects one fixed-width block
// from in[0]. Generated quantities use this for an RNG-produced state index;
// idata[0] is the number of blocks and out.len is their common width.
int64_t dynamic_slice_start(const KernelCtx& ctx) {
  if (ctx.n_in != 2 || ctx.n_idata != 1 || ctx.in[1].len != 1 ||
      ctx.idata == nullptr || ctx.idata[0] <= 0 || ctx.out.len <= 0 ||
      ctx.in[0].len % ctx.idata[0] != 0 ||
      ctx.in[0].len / ctx.idata[0] != ctx.out.len)
    throw std::logic_error("malformed dynamic slice descriptor");
  const double raw = ctx.in[1].data[0];
  const int64_t count = ctx.idata[0];
  if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 1.0 ||
      raw > static_cast<double>(count))
    throw std::out_of_range("dynamic slice index out of range");
  return (static_cast<int64_t>(raw) - 1) * ctx.out.len;
}
void dynamic_slice_fwd(KernelCtx& ctx) {
  const int64_t start = dynamic_slice_start(ctx);
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = ctx.in[0].data[start + i];
}
void dynamic_slice_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t start = dynamic_slice_start(ctx);
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.in_adj[0].data[start + i] += ctx.out_adj_vec.data[i];
}

// OP_SLICE_STRIDED: out[i] = in[start + i*stride], idata = {start, stride}.
// Row extraction from column-major data matrices.
void slice_strided_fwd(KernelCtx& ctx) {
  const int64_t start = ctx.idata[0], stride = ctx.idata[1];
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = ctx.in[0].data[start + i * stride];
}
void slice_strided_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t start = ctx.idata[0], stride = ctx.idata[1];
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.in_adj[0].data[start + i * stride] += ctx.out_adj_vec.data[i];
}

// OP_GATHER:
//   variant 0/1/6: 1-input static gather: out[k] = in[0][idata[k]] (0-based;
//                  variant 1 has no adjacent duplicate indices; variant 6
//                  forces compensated scatter_add for high multiplicity).
//   variant 2:     trip-structured scalar spread: idata = {flat_idx, T, L,
//                  flags}, out.len == T * L, 0 <= flat_idx < in[0].len, where
//                  flags bit 0 = grouped (loop-local Extract) and bit 1 =
//                  pairwise (add_sum per trip for OP_ADD/OP_SUB/OP_MUL).
//   variant 3/4/5: 2-input tiled gather where in[1] is the scalar tile offset
//                  `off` into idata (variant 4 has no adjacent duplicates;
//                  variant 5 forces compensated scatter_add).
BackwardPrimalReads gather_primal_reads(uint8_t variant) {
  if (variant >= 3 && variant <= 5) return {0x2, 0};
  return {0, 0};
}
void gather_fwd(KernelCtx& ctx) {
  if (ctx.variant == 2) {
    const double v = ctx.in[0].data[ctx.idata[0]];
    std::fill_n(ctx.out.data, ctx.out.len, v);
    return;
  }
  const bool tiled = ctx.variant >= 3 && ctx.variant <= 5;
  const int* idata = ctx.idata + (tiled ? (int64_t)ctx.in[1].data[0] : 0);
  for (int64_t k = 0; k < ctx.out.len; ++k)
    ctx.out.data[k] = ctx.in[0].data[idata[k]];
}
// A source element that receives many adjoints, as theta does in
// log(theta[doc[n], k]) once the loop over n becomes one vector gather, needs
// a compensated sum.
STANLI_ALIGN_FUNCTION_64 void gather_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  double* in_adj = ctx.in_adj[0].data;
  const double* out_adj = ctx.out_adj_vec.data;
  if (ctx.variant == 2) {
    const int* idata = ctx.idata;
    const int idx = idata[0];
    const int64_t T = idata[1], L = idata[2];
    const int flags = idata[3];
    const bool grouped = (flags & 1) != 0;
    const bool pairwise = (flags & 2) != 0;
    double acc = in_adj[idx];
    for (int64_t t = T - 1; t >= 0; --t) {
      const double* row = out_adj + t * L;
      if (grouped) {
        // Loop-local Extract: each trip sums its L terms into the local
        // Extract adjoint (starting from 0.0), using add_sum when pairwise is
        // set (OP_ADD/OP_SUB/OP_MUL kernels) or sequential addition otherwise,
        // then adds the trip sum into in_adj[idx] in descending trip order.
        double trip = 0.0;
        if (pairwise)
          add_sum(trip, L, [row](int64_t j) { return row[j]; });
        else
          for (int64_t j = 0; j < L; ++j) trip += row[j];
        acc += trip;
      } else {
        // Loop-invariant scalar: each trip adds directly into in_adj[idx] in
        // descending trip order, using add_sum when pairwise is set or
        // sequential addition otherwise.
        if (pairwise)
          add_sum(acc, L, [row](int64_t j) { return row[j]; });
        else
          for (int64_t j = 0; j < L; ++j) acc += row[j];
      }
    }
    in_adj[idx] = acc;
    return;
  }
  const bool tiled = ctx.variant >= 3 && ctx.variant <= 5;
  const int* idata = ctx.idata + (tiled ? (int64_t)ctx.in[1].data[0] : 0);
  const int64_t n = ctx.out.len;
  if (ctx.variant == 6 || ctx.variant == 5 ||
      (ctx.variant <= 1 && n > kPlainSumMax * ctx.in[0].len)) {
    if (ctx.scratch != nullptr) {
      scatter_add_comp(
          in_adj, ctx.scratch, ctx.in[0].len, n,
          [idata](int64_t k) { return idata[k]; },
          [out_adj](int64_t k) { return out_adj[k]; });
      return;
    }
    scatter_add(
        in_adj, ctx.in[0].len, n, [idata](int64_t k) { return idata[k]; },
        [out_adj](int64_t k) { return out_adj[k]; });
    return;
  }
  if (ctx.variant == 1 || ctx.variant == 4) {
    for (int64_t k = 0; k < n; ++k) in_adj[idata[k]] += out_adj[k];
    return;
  }
  int64_t k = 0;
  while (k < n) {
    const int idx = idata[k];
    int64_t j = k + 1;
    if (j < n && idata[j] == idx) {
      if (j + 4 <= n && idata[j + 1] == idx && idata[j + 2] == idx &&
          idata[j + 3] == idx) {
        double s0 = out_adj[k], s1 = 0.0, s2 = 0.0, s3 = 0.0;
        do {
          s0 += out_adj[j];
          s1 += out_adj[j + 1];
          s2 += out_adj[j + 2];
          s3 += out_adj[j + 3];
          j += 4;
        } while (j + 4 <= n && idata[j] == idx && idata[j + 1] == idx &&
                 idata[j + 2] == idx && idata[j + 3] == idx);
        double sum = (s0 + s1) + (s2 + s3);
        if (!std::isfinite(s0) || !std::isfinite(s1) || !std::isfinite(s2) ||
            !std::isfinite(s3) || !std::isfinite(sum)) {
          // Strided 4-lane grouping can overflow cancelling runs (e.g.
          // [A, -A, -A, A, A, -A] at 1e308); replay sequentially.
          sum = out_adj[k];
          for (int64_t i = k + 1; i < j; ++i) sum += out_adj[i];
        }
        while (j < n && idata[j] == idx) sum += out_adj[j++];
        in_adj[idx] += sum;
      } else {
        double sum = out_adj[k] + out_adj[j++];
        while (j < n && idata[j] == idx) sum += out_adj[j++];
        in_adj[idx] += sum;
      }
    } else {
      in_adj[idx] += out_adj[k];
    }
    k = j;
  }
}

// OP_CONCAT2: out = [in[0]; in[1]] (contiguous; serves append_row of
// vectors and append_col of col-major matrices). Backward splits.
void concat2_fwd(KernelCtx& ctx) {
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.out.data[i] = ctx.in[0].data[i];
  for (int64_t i = 0; i < ctx.in[1].len; ++i)
    ctx.out.data[ctx.in[0].len + i] = ctx.in[1].data[i];
}
void concat2_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data)
    for (int64_t i = 0; i < ctx.in[0].len; ++i)
      ctx.in_adj[0].data[i] += ctx.out_adj_vec.data[i];
  if (ctx.in_adj[1].data)
    for (int64_t i = 0; i < ctx.in[1].len; ++i)
      ctx.in_adj[1].data[i] += ctx.out_adj_vec.data[ctx.in[0].len + i];
}

// OP_REP_MAT: idata = {R, C, mode}. mode 0: scalar fill; mode 1: vector
// replicated as C columns (out[j*R+i] = v[i]); mode 2: row_vector across R
// rows (out[j*R+i] = v[j]). AoS rep_matrix copies var handles, so each
// source vari accumulates its consumers' adjoints in flat col-major order;
// the backward loops preserve exactly that per-vari sequence.
void rep_mat_fwd(KernelCtx& ctx) {
  const int64_t R = ctx.idata[0], C = ctx.idata[1], mode = ctx.idata[2];
  const double* v = ctx.in[0].data;
  for (int64_t j = 0; j < C; ++j)
    for (int64_t i = 0; i < R; ++i)
      ctx.out.data[j * R + i] = mode == 0 ? v[0] : mode == 1 ? v[i] : v[j];
}
void rep_mat_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t R = ctx.idata[0], C = ctx.idata[1], mode = ctx.idata[2];
  const double* dout = ctx.out_adj_vec.data;
  double* dv = ctx.in_adj[0].data;
  for (int64_t j = 0; j < C; ++j)
    for (int64_t i = 0; i < R; ++i)
      dv[mode == 0 ? 0 : mode == 1 ? i : j] += dout[j * R + i];
}

// OP_SET_SLICE: out = copy(in[0]) with out[start..start+in[1].len) = in[1].
void set_slice_fwd(KernelCtx& ctx) {
  const int64_t start = ctx.idata[0];
  for (int64_t i = 0; i < ctx.out.len; ++i) ctx.out.data[i] = ctx.in[0].data[i];
  for (int64_t i = 0; i < ctx.in[1].len; ++i)
    ctx.out.data[start + i] = ctx.in[1].data[i];
}
void set_slice_bwd(KernelCtx& ctx) {
  const int64_t start = ctx.idata[0], len = ctx.in[1].len;
  if (ctx.in_adj[0].data)
    for (int64_t i = 0; i < ctx.out.len; ++i)
      if (i < start || i >= start + len)
        ctx.in_adj[0].data[i] += ctx.out_adj_vec.data[i];
  if (ctx.in_adj[1].data)
    for (int64_t i = 0; i < len; ++i)
      ctx.in_adj[1].data[i] += ctx.out_adj_vec.data[start + i];
}

// OP_SET_SLICE_INPLACE: out IS in[0]. Untouched adjoints already pass
// through because those two adjoint buffers alias. Overwritten cells belong
// to the RHS instead, so route them there and clear them from the base.
void set_slice_inplace_fwd(KernelCtx& ctx) {
  const int64_t start = ctx.idata[0];
  for (int64_t i = 0; i < ctx.in[1].len; ++i)
    ctx.out.data[start + i] = ctx.in[1].data[i];
}
void set_slice_inplace_bwd(KernelCtx& ctx) {
  const int64_t start = ctx.idata[0], len = ctx.in[1].len;
  if (ctx.in_adj[1].data)
    for (int64_t i = 0; i < len; ++i)
      ctx.in_adj[1].data[i] += ctx.out_adj_vec.data[start + i];
  for (int64_t i = 0; i < len; ++i) ctx.out_adj_vec.data[start + i] = 0.0;
}

// OP_SET_SLICE_STRIDED: out = copy(in[0]) with
// out[start + i*stride] = in[1][i], idata = {start, stride}. The write-side
// mirror of OP_SLICE_STRIDED: a loop filling a column-major matrix row by
// row advances its flat index by the row count.
void set_slice_strided_fwd(KernelCtx& ctx) {
  const int64_t start = ctx.idata[0], stride = ctx.idata[1];
  for (int64_t i = 0; i < ctx.out.len; ++i) ctx.out.data[i] = ctx.in[0].data[i];
  for (int64_t i = 0; i < ctx.in[1].len; ++i)
    ctx.out.data[start + i * stride] = ctx.in[1].data[i];
}
void set_slice_strided_bwd(KernelCtx& ctx) {
  const int64_t start = ctx.idata[0], stride = ctx.idata[1],
                len = ctx.in[1].len;
  if (ctx.in_adj[1].data)
    for (int64_t i = 0; i < len; ++i)
      ctx.in_adj[1].data[i] += ctx.out_adj_vec.data[start + i * stride];
  if (ctx.in_adj[0].data) {
    // Everything except the overwritten comb of positions passes through.
    // Walk the comb alongside the vector rather than add-then-subtract:
    // (x + a) - a is not x in floating point once x + a rounds.
    int64_t next = start, k = 0;
    for (int64_t i = 0; i < ctx.out.len; ++i) {
      if (i == next && k < len) {
        next += stride;
        ++k;
        continue;
      }
      ctx.in_adj[0].data[i] += ctx.out_adj_vec.data[i];
    }
  }
}

// OP_SET_SLICE_STRIDED_INPLACE: the comb-shaped counterpart above, with
// out and in[0] sharing both value and adjoint storage.
void set_slice_strided_inplace_fwd(KernelCtx& ctx) {
  const int64_t start = ctx.idata[0], stride = ctx.idata[1];
  for (int64_t i = 0; i < ctx.in[1].len; ++i)
    ctx.out.data[start + i * stride] = ctx.in[1].data[i];
}
void set_slice_strided_inplace_bwd(KernelCtx& ctx) {
  const int64_t start = ctx.idata[0], stride = ctx.idata[1],
                len = ctx.in[1].len;
  if (ctx.in_adj[1].data)
    for (int64_t i = 0; i < len; ++i)
      ctx.in_adj[1].data[i] += ctx.out_adj_vec.data[start + i * stride];
  for (int64_t i = 0; i < len; ++i)
    ctx.out_adj_vec.data[start + i * stride] = 0.0;
}

}  // namespace

// Stable identity for late binding; custom kernel registrations retain
// their own callback.
extern void (*const canonical_add_n_forward)(KernelCtx&) = add_n_fwd;

// Called from Executor's constructor path; a static registrar object in a
// static library dropped by the linker.
void register_elementwise_kernels() {
  register_kernel(OP_ADD_N, Kernel{add_n_fwd, add_n_bwd, nullptr});
  register_kernel(OP_MATVEC, Kernel{matvec_fwd, matvec_bwd, nullptr});
  register_kernel(OP_SUM_VEC, Kernel{sum_vec_fwd, sum_vec_bwd, nullptr});
  register_kernel(OP_SEGMENT_SUM,
                  Kernel{segment_sum_fwd, segment_sum_bwd, nullptr});
  register_kernel(OP_SLIDING_SUM,
                  Kernel{sliding_sum_fwd, sliding_sum_bwd, nullptr});
  register_kernel(OP_PROD_VEC, Kernel{prod_vec_fwd, prod_vec_bwd, nullptr,
                                      nullptr, backward_reads_in0_only});
  register_kernel(OP_EXTREMA_VEC,
                  Kernel{extrema_vec_fwd, extrema_vec_bwd, extrema_scratch});
  register_kernel(
      OP_INDEX,
      with_cached_micro(Kernel{index_fwd, index_bwd, nullptr}, index_micro));
  register_kernel(OP_SET_INDEX, Kernel{set_index_fwd, set_index_bwd, nullptr});
  register_kernel(OP_SET_INDEX_INPLACE, Kernel{set_index_inplace_fwd,
                                               set_index_inplace_bwd, nullptr});
  register_kernel(OP_SLICE, Kernel{slice_fwd, slice_bwd, nullptr});
  register_kernel(OP_DYNAMIC_SLICE,
                  Kernel{dynamic_slice_fwd, dynamic_slice_bwd, nullptr, nullptr,
                         backward_reads_in1_only});
  register_kernel(OP_SET_SLICE, Kernel{set_slice_fwd, set_slice_bwd, nullptr});
  register_kernel(OP_SET_SLICE_INPLACE, Kernel{set_slice_inplace_fwd,
                                               set_slice_inplace_bwd, nullptr});
  register_kernel(OP_SET_SLICE_STRIDED, Kernel{set_slice_strided_fwd,
                                               set_slice_strided_bwd, nullptr});
  register_kernel(OP_SET_SLICE_STRIDED_INPLACE,
                  Kernel{set_slice_strided_inplace_fwd,
                         set_slice_strided_inplace_bwd, nullptr});
  register_kernel(OP_SLICE_STRIDED,
                  Kernel{slice_strided_fwd, slice_strided_bwd, nullptr});
  register_kernel(OP_GATHER, Kernel{gather_fwd, gather_bwd, nullptr, nullptr,
                                    gather_primal_reads});
  register_kernel(OP_CONCAT2, Kernel{concat2_fwd, concat2_bwd, nullptr});
  register_kernel(OP_REP_MAT, Kernel{rep_mat_fwd, rep_mat_bwd, nullptr});
}

}  // namespace stanli
