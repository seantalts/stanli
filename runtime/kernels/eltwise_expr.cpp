// Elementwise expression ops for lowered MIR arithmetic. Kernels mirror the
// stan-math REV overloads' forward Eigen expressions and their backward
// accumulation shapes (see constrain.cpp for why: packet math vs libm).
// Shape dispatch is runtime: len==1 broadcasts.
#include <stanli/adjoint_rules.hpp>
#include <stanli/block_math.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/jit_tier1.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/pairwise_sum.hpp>
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

using Arr = Eigen::Array<double, -1, 1>;
using MapA = Eigen::Map<Arr>;
using CMapA = Eigen::Map<const Arr>;

inline CMapA in_a(const KernelCtx& ctx, int i) {
  return CMapA(ctx.in[i].data, ctx.in[i].len);
}
inline MapA out_a(KernelCtx& ctx) { return MapA(ctx.out.data, ctx.out.len); }
inline CMapA dout_a(const KernelCtx& ctx) {
  return CMapA(ctx.out_adj_vec.data, ctx.out_adj_vec.len);
}
inline MapA dx_a(KernelCtx& ctx, int i) {
  return MapA(ctx.in_adj[i].data, ctx.in_adj[i].len);
}
inline bool scal(const KernelCtx& ctx, int i) { return ctx.in[i].len == 1; }

// The backward of add, sub and mul runs once per scalar op, millions of
// times per gradient in some models. Each handles a scalar output itself and
// calls an out-of-line function for vectors, so that the scalar case needs
// no stack frame for the vector case's sums.
#if defined(_MSC_VER) && !defined(__clang__)
#define STANLI_VECTOR_CASE __declspec(noinline)
#else
#define STANLI_VECTOR_CASE __attribute__((noinline))
#endif

// ---- binaries --------------------------------------------------------------
void add_fwd(KernelCtx& ctx) {
  if (scal(ctx, 0) && scal(ctx, 1))
    ctx.out.data[0] = ctx.in[0].data[0] + ctx.in[1].data[0];
  else if (scal(ctx, 1))
    out_a(ctx) = in_a(ctx, 0) + ctx.in[1].data[0];
  else if (scal(ctx, 0))
    out_a(ctx) = ctx.in[0].data[0] + in_a(ctx, 1);
  else
    out_a(ctx) = in_a(ctx, 0) + in_a(ctx, 1);
}
// A broadcast scalar's adjoint adds the vector's adjoints with add_sum. When
// a pass merges a loop into this op the sum has thousands of terms, and a
// plain loop loses more accuracy than CmdStan's one call per element does.
STANLI_VECTOR_CASE void add_bwd_vector(KernelCtx& ctx);
void add_bwd(KernelCtx& ctx) {
  if (ctx.out.len != 1 || ctx.variant) return add_bwd_vector(ctx);
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  for (int k = 0; k < 2; ++k)
    if (ctx.in_adj[k].data) {
      if (ow)
        ctx.in_adj[k].data[0] = ctx.out_adj;
      else
        ctx.in_adj[k].data[0] += ctx.out_adj;
    }
}
void add_bwd_vector(KernelCtx& ctx) {
  if (ctx.variant) {
    const int original = ctx.variant == kAddTransposeRight ? 0 : 1;
    if (!ctx.in_adj[original].data) return;
    double* adj = ctx.in_adj[original].data;
    const int64_t n = ctx.idata[0];
    for (int64_t i = 0; i < ctx.out.len; ++i) {
      const int64_t transposed = (i % n) * n + i / n;
      const double seed = ctx.out_adj_vec.data[i];
      adj[original == 0 ? i : transposed] += seed;
      adj[original == 0 ? transposed : i] += seed;
    }
    return;
  }
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  for (int k = 0; k < 2; ++k) {
    if (!ctx.in_adj[k].data) continue;
    if (scal(ctx, k)) {
      if (ow) ctx.in_adj[k].data[0] = 0.0;
      const double* __restrict dout = ctx.out_adj_vec.data;
      add_sum(ctx.in_adj[k].data[0], ctx.out.len, dout);
    } else if (ow) {
      dx_a(ctx, k) = dout_a(ctx);
    } else {
      double* dst = ctx.in_adj[k].data;
      const double* src = ctx.out_adj_vec.data;
      const int64_t len = ctx.out.len;
      if (len > 32 && (dst + len <= src || src + len <= dst)) {
        dx_a(ctx, k) += dout_a(ctx);
      } else {
        int64_t i = 0;
        for (; i + 3 < len; i += 4) {
          const double s0 = src[i], s1 = src[i + 1], s2 = src[i + 2],
                       s3 = src[i + 3];
          dst[i] += s0;
          dst[i + 1] += s1;
          dst[i + 2] += s2;
          dst[i + 3] += s3;
        }
        for (; i < len; ++i) dst[i] += src[i];
      }
    }
  }
}

void sub_fwd(KernelCtx& ctx) {
  if (scal(ctx, 0) && scal(ctx, 1))
    ctx.out.data[0] = ctx.in[0].data[0] - ctx.in[1].data[0];
  else if (scal(ctx, 1))
    out_a(ctx) = in_a(ctx, 0) - ctx.in[1].data[0];
  else if (scal(ctx, 0))
    out_a(ctx) = ctx.in[0].data[0] - in_a(ctx, 1);
  else
    out_a(ctx) = in_a(ctx, 0) - in_a(ctx, 1);
}
STANLI_VECTOR_CASE void sub_bwd_vector(KernelCtx& ctx);
void sub_bwd(KernelCtx& ctx) {
  if (ctx.out.len != 1) return sub_bwd_vector(ctx);
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  if (ctx.in_adj[0].data) {
    if (ow)
      ctx.in_adj[0].data[0] = ctx.out_adj;
    else
      ctx.in_adj[0].data[0] += ctx.out_adj;
  }
  if (ctx.in_adj[1].data) {
    if (ow)
      ctx.in_adj[1].data[0] = -ctx.out_adj;
    else
      ctx.in_adj[1].data[0] -= ctx.out_adj;
  }
}
void sub_bwd_vector(KernelCtx& ctx) {
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  if (ctx.in_adj[0].data) {
    if (scal(ctx, 0)) {
      if (ow) ctx.in_adj[0].data[0] = 0.0;
      const double* __restrict dout = ctx.out_adj_vec.data;
      add_sum(ctx.in_adj[0].data[0], ctx.out.len, dout);
    } else if (ow) {
      dx_a(ctx, 0) = dout_a(ctx);
    } else {
      dx_a(ctx, 0) += dout_a(ctx);
    }
  }
  if (ctx.in_adj[1].data) {
    if (scal(ctx, 1)) {
      if (ow) ctx.in_adj[1].data[0] = 0.0;
      const double* __restrict dout = ctx.out_adj_vec.data;
      add_neg_sum(ctx.in_adj[1].data[0], ctx.out.len, dout);
    } else if (ow) {
      dx_a(ctx, 1) = -dout_a(ctx);
    } else {
      dx_a(ctx, 1) -= dout_a(ctx);
    }
  }
}

void mul_fwd(KernelCtx& ctx) {
  if (scal(ctx, 0) && scal(ctx, 1))
    ctx.out.data[0] = ctx.in[0].data[0] * ctx.in[1].data[0];
  else if (scal(ctx, 1))
    out_a(ctx) = in_a(ctx, 0) * ctx.in[1].data[0];
  else if (scal(ctx, 0))
    out_a(ctx) = ctx.in[0].data[0] * in_a(ctx, 1);
  else
    out_a(ctx) = in_a(ctx, 0) * in_a(ctx, 1);  // elt_multiply
}
STANLI_VECTOR_CASE void mul_bwd_vector(KernelCtx& ctx);
void mul_bwd(KernelCtx& ctx) {
  if (ctx.out.len != 1) return mul_bwd_vector(ctx);
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  if (ctx.in_adj[0].data) {
    if (ow)
      ctx.in_adj[0].data[0] = ctx.out_adj * ctx.in[1].data[0];
    else
      ctx.in_adj[0].data[0] += ctx.out_adj * ctx.in[1].data[0];
  }
  if (ctx.in_adj[1].data) {
    if (ow)
      ctx.in_adj[1].data[0] = ctx.out_adj * ctx.in[0].data[0];
    else
      ctx.in_adj[1].data[0] += ctx.out_adj * ctx.in[0].data[0];
  }
}
void mul_bwd_vector(KernelCtx& ctx) {
  const bool s0 = scal(ctx, 0), s1 = scal(ctx, 1);
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  if (ctx.in_adj[0].data) {
    if (s0) {
      if (ow) ctx.in_adj[0].data[0] = 0.0;
      const double* __restrict dout = ctx.out_adj_vec.data;
      const double* __restrict x1 = ctx.in[1].data;
      add_dot(ctx.in_adj[0].data[0], ctx.out.len, dout, x1);
    } else if (s1) {
      if (ow)
        dx_a(ctx, 0) = dout_a(ctx) * ctx.in[1].data[0];
      else
        dx_a(ctx, 0) += dout_a(ctx) * ctx.in[1].data[0];
    } else if (ow) {
      dx_a(ctx, 0) = dout_a(ctx) * in_a(ctx, 1);
    } else {
      dx_a(ctx, 0) += dout_a(ctx) * in_a(ctx, 1);
    }
  }
  if (ctx.in_adj[1].data) {
    if (s1) {
      if (ow) ctx.in_adj[1].data[0] = 0.0;
      const double* __restrict dout = ctx.out_adj_vec.data;
      const double* __restrict x0 = ctx.in[0].data;
      add_dot(ctx.in_adj[1].data[0], ctx.out.len, dout, x0);
    } else if (s0) {
      if (ow)
        dx_a(ctx, 1) = dout_a(ctx) * ctx.in[0].data[0];
      else
        dx_a(ctx, 1) += dout_a(ctx) * ctx.in[0].data[0];
    } else if (ow) {
      dx_a(ctx, 1) = dout_a(ctx) * in_a(ctx, 0);
    } else {
      dx_a(ctx, 1) += dout_a(ctx) * in_a(ctx, 0);
    }
  }
}

void div_fwd(KernelCtx& ctx) {
  if (scal(ctx, 0) && scal(ctx, 1))
    ctx.out.data[0] = ctx.in[0].data[0] / ctx.in[1].data[0];
  else if (scal(ctx, 1))
    out_a(ctx) = in_a(ctx, 0) / ctx.in[1].data[0];
  else if (scal(ctx, 0))
    out_a(ctx) = ctx.in[0].data[0] / in_a(ctx, 1);
  else
    out_a(ctx) = in_a(ctx, 0) / in_a(ctx, 1);  // elt_divide
}
static inline double div_bwd_db(double a, double b, double u) {
  constexpr double kMinNormal = std::numeric_limits<double>::min();
  const double b2 = b * b;
  const double ua = u * a;
  if (std::fabs(b2) >= kMinNormal && std::isfinite(b2) &&
      (a == 0.0 || u == 0.0 ||
       (std::fabs(ua) >= kMinNormal && std::isfinite(ua)))) {
    return -ua / b2;
  }
  if (std::isfinite(a) && std::isfinite(b) && std::isfinite(u) && a != 0.0 &&
      b != 0.0 && u != 0.0) {
    int ea = 0, eb = 0, eu = 0;
    const double ma = std::frexp(a, &ea);
    const double mb = std::frexp(b, &eb);
    const double mu = std::frexp(u, &eu);
    return std::ldexp(-(mu * ma) / (mb * mb), eu + ea - 2 * eb);
  }
  if (std::isinf(u) && std::isfinite(a) && std::isfinite(b) && a != 0.0 &&
      b != 0.0) {
    return -(u * std::copysign(1.0, a));
  }
  if ((a == 0.0 || u == 0.0) && std::isfinite(a) && std::isfinite(u) &&
      std::isfinite(b) && b != 0.0) {
    return -(u * a);
  }
  if (std::isinf(b) && std::isfinite(a) && std::isfinite(u)) {
    return -(std::copysign(1.0, u) * std::copysign(1.0, a)) /
           std::numeric_limits<double>::infinity();
  }
  return -(u * (a / b)) / b;
}

void div_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const bool s0 = scal(ctx, 0), s1 = scal(ctx, 1);
  const double* dout = ctx.out.len == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  if (!ctx.in_adj[1].data) {
    for (int64_t i = 0; i < ctx.out.len; ++i)
      ctx.in_adj[0].data[s0 ? 0 : i] += dout[i] / ctx.in[1].data[s1 ? 0 : i];
    return;
  }
  for (int64_t i = 0; i < ctx.out.len; ++i) {
    const int64_t ai = s0 ? 0 : i, bi = s1 ? 0 : i;
    const double a = ctx.in[0].data[ai];
    const double b = ctx.in[1].data[bi];
    const double u = dout[i];
    if (ctx.in_adj[0].data) ctx.in_adj[0].data[ai] += u / b;
    ctx.in_adj[1].data[bi] += div_bwd_db(a, b, u);
  }
}

// Route large vector-base pow calls through block_math; scalar-base and short
// calls remain scalar libm.
void pow_fwd(KernelCtx& ctx) {
  const bool s0 = scal(ctx, 0), s1 = scal(ctx, 1);
  const int64_t n = ctx.out.len;
  const double* a = ctx.in[0].data;
  const double* b = ctx.in[1].data;
  double* out = ctx.out.data;
  constexpr int64_t kMaxChunk = 1 << 20;
  if (!s0 && n >= 16 &&
      (n <= kMaxChunk ||
       ((a == out || !dense_blas::buffers_overlap(a, n, out, n)) &&
        (s1 || b == out || !dense_blas::buffers_overlap(b, n, out, n))))) {
    const double b0 = s1 ? b[0] : 0.0;
    for (int64_t off = 0; off < n; off += kMaxChunk) {
      const int m = static_cast<int>(std::min(kMaxChunk, n - off));
      if (s1)
        stanli::block_math::block_pow_scalar_exp(a + off, b0, out + off, m);
      else
        stanli::block_math::block_pow(a + off, b + off, out + off, m);
    }
    return;
  }
  for (int64_t i = 0; i < n; ++i)
    out[i] = std::pow(a[s0 ? 0 : i], b[s1 ? 0 : i]);
}
void pow_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const bool s0 = scal(ctx, 0), s1 = scal(ctx, 1);
  const double* dout = ctx.out.len == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t i = 0; i < ctx.out.len; ++i) {
    double sink0 = 0.0, sink1 = 0.0;
    double& adj_a = ctx.in_adj[0].data ? ctx.in_adj[0].data[s0 ? 0 : i] : sink0;
    double& adj_b = ctx.in_adj[1].data ? ctx.in_adj[1].data[s1 ? 0 : i] : sink1;
    pow_rule(ctx.variant, dout[i], ctx.in[0].data[s0 ? 0 : i],
             ctx.in[1].data[s1 ? 0 : i], ctx.out.data[i], adj_a, adj_b);
  }
}

static inline double pow_int_pos(double base, int e) {
  double res = 1.0;
  while (e > 0) {
    if (e & 1) res *= base;
    e >>= 1;
    if (e > 0) base *= base;
  }
  return res;
}

void pow_int_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.out.len;
  const double* a = ctx.in[0].data;
  double* out = ctx.out.data;
  const int* exps = ctx.idata;
  const bool scalar_e = (ctx.variant & 1) != 0;
  for (int64_t i = 0; i < n; ++i)
    out[i] = pow_int_pos(a[i], scalar_e ? exps[0] : exps[i]);
}
static inline double pow_int_scaled_deriv(double dout, double a, int e0) {
  const double p = pow_int_pos(a, e0 - 1);
  const double scaled = dout * static_cast<double>(e0);
  const double fast = scaled * p;
  constexpr double kMinNormal = std::numeric_limits<double>::min();
  if (__builtin_expect(std::isfinite(scaled) && std::isfinite(p) &&
                           std::fabs(p) >= kMinNormal,
                       1)) {
    return fast;
  }
  if (!std::isfinite(dout) || dout == 0.0) {
    return fast;
  }
  // Finite nonzero dout and finite nonzero a: separate mantissas and binary
  // exponents so no intermediate product can spuriously overflow or underflow.
  int ea = 0;
  int ed = 0;
  const double ma = std::frexp(a, &ea);
  const double md = std::frexp(dout, &ed);
  const double mp = pow_int_pos(ma, e0 - 1);
  const double m_res = (md * static_cast<double>(e0)) * mp;
  return std::ldexp(m_res, ed + (e0 - 1) * ea);
}

void pow_int_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.out.len;
  const double* a = ctx.in[0].data;
  const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  double* dx = ctx.in_adj[0].data;
  const int* exps = ctx.idata;
  const bool scalar_e = (ctx.variant & 1u) != 0;
  const uint8_t pow_law = static_cast<uint8_t>((ctx.variant >> 1) & 0x3u);
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  for (int64_t i = 0; i < n; ++i) {
    const int e0 = scalar_e ? exps[0] : exps[i];
    const double ai = a[i];
    const double di = dout[i];
    double deriv;
    if (ai == 0.0) {
      deriv = pow_zero_base_partial(pow_law, di, ai, static_cast<double>(e0));
    } else if (e0 == 0) {
      // Match pow_bwd / pow_rule: (dout * 1.0) * 0.0 / a preserves NaN when a
      // is NaN or dout is non-finite, and produces signed zero otherwise.
      deriv = (di * 0.0) / ai;
    } else if (!std::isfinite(ai)) {
      // Match pow_bwd / pow_rule: for e0 >= 1 and a = +-inf or NaN,
      // (dout * pow(a, e0)) * e0 / a is always NaN.
      deriv = std::numeric_limits<double>::quiet_NaN();
    } else if (e0 == 1) {
      deriv = di;
    } else if (e0 == 2) {
      const double two_a = 2.0 * ai;
      deriv = std::isfinite(two_a) ? (di * two_a) : ((di * 2.0) * ai);
    } else {
      deriv = pow_int_scaled_deriv(di, ai, e0);
    }
    if (ow)
      dx[i] = deriv;
    else
      dx[i] += deriv;
  }
}

void dot_fwd(KernelCtx& ctx) {
  if (ctx.n_in == 6) {
    const CheckedRange r0 =
        checked_range(ctx.in[2].data[0], ctx.in[3].data[0], ctx.in[0].len);
    const CheckedRange r1 =
        checked_range(ctx.in[4].data[0], ctx.in[5].data[0], ctx.in[1].len);
    if (ctx.variant == 1) {
      double sum = 0;
      for (int64_t i = 0; i < r0.len; ++i) {
        const double x = ctx.in[0].data[r0.begin + i];
        sum += x * x;
      }
      ctx.out.data[0] = sum;
      return;
    }
    ctx.out.data[0] =
        ir::dot_value(ctx.in[0].data + r0.begin, ctx.in[1].data + r1.begin,
                      r0.len, ctx.variant);
    return;
  }
  if (ctx.variant == 1) {
    double sum = 0;
    for (int64_t i = 0; i < ctx.in[0].len; ++i)
      sum += ctx.in[0].data[i] * ctx.in[0].data[i];
    ctx.out.data[0] = sum;
    return;
  }
  ctx.out.data[0] =
      ir::dot_value(ctx.in[0].data, ctx.in[1].data, ctx.in[0].len, ctx.variant);
}
void dot_bwd(KernelCtx& ctx) {
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  CheckedRange r0{0, ctx.in[0].len};
  CheckedRange r1{0, ctx.n_in > 1 ? ctx.in[1].len : 0};
  if (ctx.n_in == 6) {
    r0 = checked_range(ctx.in[2].data[0], ctx.in[3].data[0], ctx.in[0].len);
    r1 = checked_range(ctx.in[4].data[0], ctx.in[5].data[0], ctx.in[1].len);
  }
  const int64_t n = r0.len;
  const double* x0 = ctx.in[0].data + r0.begin;
  if (ctx.variant == 1) {
    if (ctx.in_adj[0].data) {
      MapA d0(ctx.in_adj[0].data + r0.begin, n);
      CMapA a0(x0, n);
      if (ow)
        d0 = (2.0 * ctx.out_adj) * a0;
      else
        d0 += (2.0 * ctx.out_adj) * a0;
    }
    return;
  }
  const double* x1 = ctx.in[1].data + r1.begin;
  if (ctx.in_adj[0].data) {
    MapA d0(ctx.in_adj[0].data + r0.begin, n);
    CMapA a1(x1, n);
    if (ow)
      d0 = ctx.out_adj * a1;
    else
      d0 += ctx.out_adj * a1;
  }
  if (ctx.in_adj[1].data) {
    MapA d1(ctx.in_adj[1].data + r1.begin, n);
    CMapA a0(x0, n);
    if (ow)
      d1 = ctx.out_adj * a0;
    else
      d1 += ctx.out_adj * a0;
  }
}

// ---- grouped dots: columns/rows_dot_product, columns/rows_dot_self --------
// idata = {groups, width, group_stride, cell_stride}; result cell g folds
// the width source cells at g*group_stride + k*cell_stride. The AoS
// reverse-mode overloads CmdStan's model block instantiates accumulate each
// group's value strictly in order (dot_product's arena .val().dot() and
// dot_self's explicit loop both reduce sequentially), so the forward is a
// scalar in-order loop rather than OP_DOT's packet redux; the prim double
// partial reduxes group differently by ulps at width >= the packet size,
// below reference-CSV precision. Self forms pass the one input twice and the
// backward accumulates both terms, the same convention OP_DOT's dot_self
// call relies on.
void group_dot_fwd(KernelCtx& ctx) {
  const int64_t groups = ctx.idata[0], width = ctx.idata[1];
  const int64_t gs = ctx.idata[2], cs = ctx.idata[3];
  const double* a = ctx.in[0].data;
  const double* b = ctx.in[1].data;
  double* out = ctx.out.data;
  for (int64_t g = 0; g < groups; ++g) {
    const double* ag = a + g * gs;
    const double* bg = b + g * gs;
    double sum = 0.0;
    if (cs == 1)
      for (int64_t k = 0; k < width; ++k) sum += ag[k] * bg[k];
    else
      for (int64_t k = 0; k < width; ++k) sum += ag[k * cs] * bg[k * cs];
    out[g] = sum;
  }
}
void group_dot_bwd(KernelCtx& ctx) {
  double* d0 = ctx.in_adj[0].data;
  double* d1 = ctx.in_adj[1].data;
  if (!d0 && !d1) return;
  const int64_t groups = ctx.idata[0], width = ctx.idata[1];
  const int64_t gs = ctx.idata[2], cs = ctx.idata[3];
  const double* a = ctx.in[0].data;
  const double* b = ctx.in[1].data;
  // A one-column or one-row input makes a one-cell container result, which
  // a register-machine call still marks vector_output; take whichever
  // adjoint form the caller populated.
  const double* dout =
      ctx.out_adj_vec.data != nullptr ? ctx.out_adj_vec.data : &ctx.out_adj;
  auto accum = [&](double* d, const double* x, int64_t g, double dg) {
    double* dg_ptr = d + g * gs;
    const double* xg = x + g * gs;
    if (cs == 1)
      for (int64_t k = 0; k < width; ++k) dg_ptr[k] += dg * xg[k];
    else
      for (int64_t k = 0; k < width; ++k) dg_ptr[k * cs] += dg * xg[k * cs];
  };
  for (int64_t g = 0; g < groups; ++g) {
    const double dg = dout[g];
    if (d0) accum(d0, b, g, dg);
    if (d1) accum(d1, a, g, dg);
  }
}

// ---- unaries ---------------------------------------------------------------
// AoS Matrix<var> unaries route through apply_scalar_unary: scalar libm per
// element, NOT Eigen packet math. Transcendental kernels therefore use
// scalar loops; sqrt (IEEE-exact) and neg/square (exact) may vectorize.
void negu_fwd(KernelCtx& ctx) { out_a(ctx) = -in_a(ctx, 0); }
void negu_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data) {
    const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
    if (ctx.out.len == 1) {
      if (ow)
        ctx.in_adj[0].data[0] = -ctx.out_adj;
      else
        ctx.in_adj[0].data[0] -= ctx.out_adj;
    } else if (ow) {
      dx_a(ctx, 0) = -dout_a(ctx);
    } else {
      dx_a(ctx, 0) -= dout_a(ctx);
    }
  }
}
constexpr int64_t kBlockUnaryMinLen = 16;

inline bool block_unary_safe(const double* in, const double* out, int64_t n) {
  constexpr int64_t kMaxChunk = 1 << 20;
  return n >= kBlockUnaryMinLen &&
         (n <= kMaxChunk || in == out ||
          !dense_blas::buffers_overlap(in, n, out, n));
}

template <typename Fn>
inline void run_block_unary(const double* in, double* out, int64_t n, Fn fn) {
  constexpr int64_t kMaxChunk = 1 << 20;
  for (int64_t off = 0; off < n; off += kMaxChunk)
    fn(in + off, out + off, static_cast<int>(std::min(kMaxChunk, n - off)));
}

// Keep scalar libm exp: even 1-ULP vector exp changes push kronecker_gp's
// near-degenerate eigenvectors_sym gradient past its reference gate.
void expv_fwd(KernelCtx& ctx) {
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = std::exp(ctx.in[0].data[i]);
}
void expv_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  CMapA out_v(ctx.out.data, ctx.out.len);
  if (ctx.out.len == 1) {
    if (ow)
      ctx.in_adj[0].data[0] = ctx.out_adj * ctx.out.data[0];
    else
      ctx.in_adj[0].data[0] += ctx.out_adj * ctx.out.data[0];
  } else if (ow) {
    dx_a(ctx, 0) = dout_a(ctx) * out_v;
  } else {
    dx_a(ctx, 0) += dout_a(ctx) * out_v;
  }
}
// AoS Matrix<var> tanh goes through apply_scalar_unary: per-element
// std::tanh forward, adjoint dout / cosh(x)^2 with cosh recomputed, exactly
// as the scalar rev overload's callback does.
void tanhv_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.out.len;
  const double* in = ctx.in[0].data;
  double* out = ctx.out.data;
  if (block_unary_safe(in, out, n)) {
    run_block_unary(in, out, n, stanli::block_math::block_tanh);
    return;
  }
  for (int64_t i = 0; i < n; ++i) out[i] = std::tanh(in[i]);
}
void tanhv_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.out.len;
  const double* in = ctx.in[0].data;
  const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  double* adj = ctx.in_adj[0].data;
  if (n >= 16 && !dense_blas::buffers_overlap(in, n, adj, n)) {
    constexpr int64_t kChunk = 1024;
    alignas(64) double slope[kChunk];
    for (int64_t off = 0; off < n; off += kChunk) {
      const int m = static_cast<int>(std::min<int64_t>(kChunk, n - off));
      stanli::block_math::block_tanh_slope(in + off, slope, m);
      for (int i = 0; i < m; ++i) adj[off + i] += dout[off + i] * slope[i];
    }
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    const double c = std::cosh(in[i]);
    adj[i] += dout[i] / (c * c);
  }
}

// rev cumulative_sum: sequential prefix sums forward; backward walks
// descending, accumulating a running suffix into the result adjoint itself
// (safe here: the output slot's adjoint is dead after this op). With idata
// [groups, width, 0], as OP_SOFTMAX's grouped layout, each of the groups
// rows of width elements, stored end to end, is its own cumulative sum.
int64_t cumsum_width(const KernelCtx& ctx) {
  return ctx.n_idata == 3 ? ctx.idata[1] : ctx.out.len;
}
void cumsum_fwd(KernelCtx& ctx) {
  const int64_t width = cumsum_width(ctx);
  for (int64_t row = 0; width > 0 && row < ctx.out.len; row += width) {
    double acc = 0.0;
    for (int64_t i = row; i < row + width; ++i) {
      acc += ctx.in[0].data[i];
      ctx.out.data[i] = acc;
    }
  }
}
void cumsum_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data || ctx.out.len == 0) return;
  if (ctx.out.len == 1) {
    ctx.in_adj[0].data[0] += ctx.out_adj;
    return;
  }
  // The adjoint of x[i] is the sum of the output adjoints from i to the end
  // of its row, added right to left. The output adjoints are an input of
  // the backward pass, so the running sum lives in a local.
  const double* radj = ctx.out_adj_vec.data;
  const int64_t width = cumsum_width(ctx);
  for (int64_t row = 0; width > 0 && row < ctx.out.len; row += width) {
    double acc = radj[row + width - 1];
    ctx.in_adj[0].data[row + width - 1] += acc;
    for (int64_t i = row + width - 2; i >= row; --i) {
      acc = radj[i] + acc;
      ctx.in_adj[0].data[i] += acc;
    }
  }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void sort_indices_by_value(int* idx, size_t n, const double* x,
                           bool ascending) {
  if (n <= 1) return;
  std::sort(idx, idx + n, [x, ascending](int i, int j) {
    return ascending ? x[i] < x[j] : x[i] > x[j];
  });
}

void sort_fwd_impl(KernelCtx& ctx, bool ascending) {
  const int64_t n = ctx.in[0].len;
  const double* x = ctx.in[0].data;
  stanli::checks::check_not_nan(
      "sort_asc", "container argument",
      Eigen::Map<const Eigen::Matrix<double, -1, 1>>(x, n));
  double* order = ctx.scratch;
  int stack[64];
  std::vector<int> heap;
  int* idx = stack;
  if (n > 64) {
    heap.resize(static_cast<size_t>(n));
    idx = heap.data();
  }
  for (int64_t k = 0; k < n; ++k) idx[k] = static_cast<int>(k);
  sort_indices_by_value(idx, static_cast<size_t>(n), x, ascending);
  for (int64_t k = 0; k < n; ++k) {
    order[k] = static_cast<double>(idx[k]);
    ctx.out.data[k] = x[idx[k]];
  }
}
void sort_asc_fwd(KernelCtx& ctx) { sort_fwd_impl(ctx, true); }
void sort_desc_fwd(KernelCtx& ctx) { sort_fwd_impl(ctx, false); }
void sort_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.out.len;
  const double* order = ctx.scratch;
  const double* radj = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t k = 0; k < n; ++k)
    ctx.in_adj[0].data[static_cast<int64_t>(order[k])] += radj[k];
}
int64_t sort_scratch(const KernelShape& shape) { return shape.in_len[0]; }

void ordering_fwd(KernelCtx& ctx) {
  const double* x = ctx.in[0].data;
  const std::vector<double> values(x, x + ctx.in[0].len);
  const int position =
      ctx.n_in > 1 ? static_cast<int>(std::llround(ctx.in[1].data[0])) : 0;
  const std::vector<int> result = evaluate_ordering(
      static_cast<BuiltinOrdering>(ctx.variant), values, position);
  for (size_t k = 0; k < result.size(); ++k)
    ctx.out.data[k] = static_cast<double>(result[k]);
}
void ordering_bwd(KernelCtx&) {}

}  // namespace

std::vector<int> evaluate_ordering(BuiltinOrdering kind,
                                   const std::vector<double>& values,
                                   int position) {
  switch (kind) {
    case BuiltinOrdering::SortAsc:
    case BuiltinOrdering::SortDesc: {
      std::vector<int> integers(values.size());
      for (size_t k = 0; k < values.size(); ++k)
        integers[k] = static_cast<int>(std::llround(values[k]));
      stanli::checks::check_not_nan("sort_asc", "container argument", integers);
      std::sort(integers.begin(), integers.end());
      if (kind == BuiltinOrdering::SortDesc)
        std::reverse(integers.begin(), integers.end());
      return integers;
    }
    case BuiltinOrdering::IndicesAsc:
    case BuiltinOrdering::IndicesDesc: {
      std::vector<int> idxs(values.size());
      for (size_t i = 0; i < values.size(); ++i) idxs[i] = static_cast<int>(i);
      sort_indices_by_value(idxs.data(), idxs.size(), values.data(),
                            kind == BuiltinOrdering::IndicesAsc);
      for (int& idx : idxs) ++idx;
      return idxs;
    }
    case BuiltinOrdering::Rank: {
      stanli::checks::check_range("rank", "v", values.size(), position);
      const double target = values[static_cast<size_t>(position - 1)];
      int count = 0;
      for (double v : values)
        if (v < target) ++count;
      return {count};
    }
    case BuiltinOrdering::None:
      break;
  }
  throw std::invalid_argument("descriptor is not an ordering function");
}

namespace {

// Eigen's packet log, a ulp off libm on some arguments. The matching packet
// exp is NOT taken: it puts kronecker_gp over its reference gate.
// out[0..n) = log of in[0..n), as Eigen's array log. in and out may alias.
static void packet_log(const double* in, double* out, int64_t n,
                       ScratchArena* arena) {
  if (n <= 0) return;
  if (in != out && dense_blas::buffers_overlap(in, n, out, n)) [[unlikely]] {
    ScratchMark mark(arena);
    double* tmp = mark.arena()->alloc<double>(static_cast<size_t>(n));
    std::copy_n(in, n, tmp);
    if (n >= kBlockUnaryMinLen) {
      run_block_unary(tmp, out, n, stanli::block_math::block_log);
      return;
    }
    Eigen::Map<Eigen::ArrayXd>(out, n) =
        Eigen::Map<const Eigen::ArrayXd>(tmp, n).log();
    return;
  }
  if (n >= kBlockUnaryMinLen) {
    run_block_unary(in, out, n, stanli::block_math::block_log);
    return;
  }
  Eigen::Map<Eigen::ArrayXd>(out, n) =
      Eigen::Map<const Eigen::ArrayXd>(in, n).log();
}

// Variant kPacketUnaryVariant: one packet run per Eigen object of idata[0]
// elements (packet_unary.hpp). Variant 0 keeps the whole input as one run.
void logv_fwd(KernelCtx& ctx) {
  if (ctx.variant == kPacketUnaryVariant) {
    ScratchArena* arena = ctx_scratch(ctx);
    const int64_t unit = ctx.n_idata > 0 ? ctx.idata[0] : ctx.out.len;
    for (int64_t at = 0; at < ctx.out.len; at += unit)
      packet_log(ctx.in[0].data + at, ctx.out.data + at,
                 std::min(unit, ctx.out.len - at), arena);
    return;
  }
  const int64_t n = ctx.out.len;
  const double* in = ctx.in[0].data;
  double* out = ctx.out.data;
  if (block_unary_safe(in, out, n)) {
    run_block_unary(in, out, n, stanli::block_math::block_log);
    return;
  }
  out_a(ctx) = in_a(ctx, 0).log();
}
void logv_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  if (ctx.out.len == 1) {
    if (ow)
      ctx.in_adj[0].data[0] = ctx.out_adj / ctx.in[0].data[0];
    else
      ctx.in_adj[0].data[0] += ctx.out_adj / ctx.in[0].data[0];
  } else if (ow) {
    dx_a(ctx, 0) = dout_a(ctx) / in_a(ctx, 0);
  } else {
    dx_a(ctx, 0) += dout_a(ctx) / in_a(ctx, 0);
  }
}
// The one unary here whose two stan-math overloads compute DIFFERENT
// expressions, so its two shapes cannot share a formula -- exactly the split
// clu_fwd makes, and for the same reason (see constrain.cpp's header):
//   scalar var  -> stan's `inv_logit(double)`, which branches on sign;
//   Matrix<var> -> `x.val().array().logistic()`, Eigen's logistic functor,
//                  `e/(1+e)` with an inf guard, no sign branch.
// They disagree by a ulp on about a third of positive arguments.
//
// The len > 1 branch used to hand `logistic()` a CONTIGUOUS temporary, on the
// belief that the Matrix<var> overload vectorized. It does not -- `.val()` is
// strided, so Eigen runs the functor's SCALAR body with libm exp. Contiguous
// doubles select Eigen's `pexp` instead, a ulp off libm on ~7% of arguments,
// and that was the entire divergence: forward only, with the backward's exact
// multiplies inheriting it. So the scalar functor is spelled out.
void invlogit_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.out.len;
  const double* x = ctx.in[0].data;
  double* out = ctx.out.data;
  if (n == 1 || (ctx.variant & kUnaryScalarExact)) {
    for (int64_t i = 0; i < n; ++i) {
      const double xi = x[i];
      if (xi < 0.0) {
        const double ex = std::exp(xi);
        out[i] = ex / (1.0 + ex);
      } else {
        out[i] = 1.0 / (1.0 + std::exp(-xi));
      }
    }
  } else {
    if (block_unary_safe(x, out, n)) {
      run_block_unary(x, out, n, stanli::block_math::block_inv_logit);
      return;
    }
    for (int64_t i = 0; i < n; ++i) {
      const double e = std::exp(x[i]);
      out[i] = std::isinf(e) ? 1.0 : e / (1.0 + e);
    }
  }
}
void invlogit_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  const double* x = ctx.in[0].data;
  const double* y = ctx.out.data;
  double* adj = ctx.in_adj[0].data;
  if (ctx.out.len == 1) {
    if (ow)
      adj[0] = ctx.out_adj * logistic_slope(x[0], y[0]);
    else
      adj[0] += ctx.out_adj * logistic_slope(x[0], y[0]);
    return;
  }
  const int64_t n = ctx.out.len;
  const double* dout = ctx.out_adj_vec.data;
  for (int64_t i = 0; i < n; ++i) {
    const double xi = x[i];
    const double s = xi < kLogisticSlopeFromTail ? y[i] * (1.0 - y[i])
                                                 : logistic_slope_from_tail(xi);
    const double d = dout[i] * s;
    if (ow)
      adj[i] = d;
    else
      adj[i] += d;
  }
}
void sqrtv_fwd(KernelCtx& ctx) { out_a(ctx) = in_a(ctx, 0).sqrt(); }
void sqrtv_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  CMapA out_v(ctx.out.data, ctx.out.len);
  // sqrt(0) contributes nothing rather than 1/(2*0) = inf. That is what
  // stan-math's rev overload does (rev/fun/sqrt.hpp guards on
  // `vi.val() != 0.0`), and matching it is what keeps a model whose input
  // underflows to exact zero differentiable: the inf would meet the zero
  // value on the way back through the op that produced it and become NaN.
  // accel_gp is the corpus case -- spd_cov_exp_quad's exp() underflows for
  // the largest Laplacian eigenvalue. select, not a mask multiply, because
  // multiplying an inf by zero is the NaN we are avoiding.
  if (ctx.out.len == 1) {
    if (ctx.out.data[0] != 0.0) {
      if (ow)
        ctx.in_adj[0].data[0] = ctx.out_adj / (2.0 * ctx.out.data[0]);
      else
        ctx.in_adj[0].data[0] += ctx.out_adj / (2.0 * ctx.out.data[0]);
    } else if (ow) {
      ctx.in_adj[0].data[0] = 0.0;
    }
  } else if (ow) {
    dx_a(ctx, 0) = (out_v != 0.0).select(dout_a(ctx) / (2.0 * out_v), 0.0);
  } else {
    dx_a(ctx, 0) += (out_v != 0.0).select(dout_a(ctx) / (2.0 * out_v), -0.0);
  }
}
void squarev_fwd(KernelCtx& ctx) { out_a(ctx) = in_a(ctx, 0).square(); }
void squarev_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  if (ctx.out.len == 1) {
    if (ow)
      ctx.in_adj[0].data[0] = ctx.out_adj * 2.0 * ctx.in[0].data[0];
    else
      ctx.in_adj[0].data[0] += ctx.out_adj * 2.0 * ctx.in[0].data[0];
  } else if (ow) {
    dx_a(ctx, 0) = dout_a(ctx) * 2.0 * in_a(ctx, 0);
  } else {
    dx_a(ctx, 0) += dout_a(ctx) * 2.0 * in_a(ctx, 0);
  }
}
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE void throw_log1m_domain_error(
    double x) {
  stanli::checks::throw_domain_error(
      "log1m", "x", x, "is ", ", but must be less than or equal to 1.000000");
}
void log1mv_fwd(KernelCtx& ctx) {
  const double* in = ctx.in[0].data;
  double* out = ctx.out.data;
  const int64_t n = ctx.out.len;
  if (block_unary_safe(in, out, n)) {
    for (int64_t i = 0; i < n; ++i) {
      if (STANLI_CHECKS_UNLIKELY(in[i] > 1.0)) throw_log1m_domain_error(in[i]);
    }
    run_block_unary(in, out, n, stanli::block_math::block_log1m_unchecked);
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    const double xi = in[i];
    if (STANLI_CHECKS_UNLIKELY(xi > 1.0)) throw_log1m_domain_error(xi);
    out[i] = std::log1p(-xi);
  }
}
void log1mv_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  if (ctx.out.len == 1)
    ctx.in_adj[0].data[0] += ctx.out_adj / (ctx.in[0].data[0] - 1.0);
  else
    dx_a(ctx, 0) += dout_a(ctx) / (in_a(ctx, 0) - 1.0);
}

// logit(x) = log(x/(1-x)); rev scalar: adj / (x*(1-x)) per element.
void logitv_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.out.len;
  const double* in = ctx.in[0].data;
  double* out = ctx.out.data;
  if (block_unary_safe(in, out, n)) {
    run_block_unary(in, out, n, stanli::block_math::block_logit);
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    const double u = in[i];
    out[i] = std::log(u / (1.0 - u));
  }
}
void logitv_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  for (int64_t i = 0; i < ctx.out.len; ++i) {
    const double x = ctx.in[0].data[i];
    const double d = ctx.out.len == 1 ? ctx.out_adj : ctx.out_adj_vec.data[i];
    if (ctx.variant & kUnaryScalarExact)
      ctx.in_adj[0].data[i] += d / (x - x * x);
    else
      ctx.in_adj[0].data[i] += d / (x * (1.0 - x));
  }
}

// mean = sum / n, the sum grouped like OP_SUM_VEC's (the variant).
void mean_fwd(KernelCtx& ctx) {
  const CheckedRange r =
      ctx.n_in == 3
          ? checked_range(ctx.in[1].data[0], ctx.in[2].data[0], ctx.in[0].len)
          : CheckedRange{0, ctx.in[0].len};
  const int64_t n = r.len;
  const Eigen::Map<const Eigen::ArrayXd> slice(ctx.in[0].data + r.begin, n);
  stanli::checks::check_nonzero_size("mean", "m", slice);
  ctx.out.data[0] =
      sum_grouped(ctx.in[0].data + r.begin, n, (SumGrouping)ctx.variant) /
      static_cast<double>(n);
}
void mean_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const CheckedRange r =
      ctx.n_in == 3
          ? checked_range(ctx.in[1].data[0], ctx.in[2].data[0], ctx.in[0].len)
          : CheckedRange{0, ctx.in[0].len};
  if (r.len <= 0) return;
  const double d = ctx.out_adj / static_cast<double>(r.len);
  for (int64_t i = r.begin; i < r.begin + r.len; ++i)
    ctx.in_adj[0].data[i] += d;
}

// Sample variance and standard deviation mirror the Stan Math rev overloads:
// both use an owning-style Eigen reduction, and sd uses the same small-spread
// derivative fallback instead of dividing by a nearly zero result.
template <bool StdDev>
void dispersion_fwd(KernelCtx& ctx) {
  const CheckedRange r =
      ctx.n_in == 3
          ? checked_range(ctx.in[1].data[0], ctx.in[2].data[0], ctx.in[0].len)
          : CheckedRange{0, ctx.in[0].len};
  const int64_t n = r.len;
  const Eigen::Map<const Eigen::ArrayXd> slice(ctx.in[0].data + r.begin, n);
  stanli::checks::check_nonzero_size(StdDev ? "sd" : "variance",
                                     StdDev                              ? "x"
                                     : ctx.variant & kVarianceOfVarArray ? "v"
                                                                         : "m",
                                     slice);
  if (n == 1) {
    ctx.out.data[0] = 0.0;
    ctx.scratch[0] = 0.0;
    return;
  }
  using Vec = Eigen::Matrix<double, Eigen::Dynamic, 1>;
  const Eigen::Map<const Vec> input(ctx.in[0].data + r.begin, n);
  // The AoS rev overload first materializes values into an owning vector,
  // then lets Eigen reduce both the mean and squared norm. Preserve those
  // packet groupings rather than folding the squared differences by hand.
  const Vec values = input;
  const double mean = values.mean();
  const Vec diff = values.array() - mean;
  const double sum_of_squares = diff.squaredNorm();
  const double size_m1 = static_cast<double>(n - 1);
  const double variance = sum_of_squares / size_m1;
  ctx.out.data[0] = StdDev ? std::sqrt(variance) : variance;
  if constexpr (StdDev) {
    if (sum_of_squares < 1e-20) {
      const double partial = 1.0 / std::sqrt(static_cast<double>(n));
      for (int64_t i = 0; i < n; ++i) ctx.scratch[i] = partial;
    } else {
      const double denominator = ctx.out.data[0] * size_m1;
      for (int64_t i = 0; i < n; ++i) ctx.scratch[i] = diff(i) / denominator;
    }
  } else {
    for (int64_t i = 0; i < n; ++i) ctx.scratch[i] = 2.0 * diff(i) / size_m1;
  }
}

void dispersion_bwd(KernelCtx& ctx) {
  // Stan Math returns a disconnected constant for a singleton, so even an
  // infinite upstream adjoint must not form inf * 0 and poison the input.
  if (!ctx.in_adj[0].data) return;
  const CheckedRange r =
      ctx.n_in == 3
          ? checked_range(ctx.in[1].data[0], ctx.in[2].data[0], ctx.in[0].len)
          : CheckedRange{0, ctx.in[0].len};
  if (r.len <= 1) return;
  for (int64_t i = 0; i < r.len; ++i)
    ctx.in_adj[0].data[r.begin + i] += ctx.out_adj * ctx.scratch[i];
}

int64_t dispersion_scratch(const KernelShape& shape) { return shape.in_len[0]; }

// Generated from STANLI_SCALAR_UNARY_LIST (optable.hpp): the value in the
// forward, the ordered delta and its pullback topology in the backward.
// Shape-preserving and elementwise, so a vectorized loop arrives here as one
// op. Skipping disconnected pullbacks is observably different from 0*dout for
// non-finite upstream adjoints.
void block_log1p_checked(const double* in, double* out, int nb) {
  for (int i = 0; i < nb; ++i) {
    if (STANLI_CHECKS_UNLIKELY(in[i] < -1.0)) {
      (void)stan::math::log1p(in[i]);
    }
  }
  stanli::block_math::block_log1p_unchecked(in, out, nb);
}

void block_log_inv_logit(const double* in, double* out, int nb) noexcept {
  alignas(64) double neg[64];
  alignas(64) double tmp[64];
  for (int off = 0; off < nb; off += 64) {
    const int m = (nb - off) < 64 ? (nb - off) : 64;
    for (int i = 0; i < m; ++i) neg[i] = -in[off + i];
    stanli::block_math::block_log1p_exp(neg, tmp, m);
    for (int i = 0; i < m; ++i) out[off + i] = -tmp[i];
  }
}

void block_log1m_inv_logit(const double* in, double* out, int nb) noexcept {
  stanli::block_math::block_log1p_exp(in, out, nb);
  for (int i = 0; i < nb; ++i) out[i] = -out[i];
}

void block_log1m_exp(const double* in, double* out, int nb) noexcept {
  alignas(64) double buf[64], hi[64], lo[64];
  uint8_t hi_idx[64], lo_idx[64];
  for (int off = 0; off < nb; off += 64) {
    const int m = (nb - off) < 64 ? (nb - off) : 64;
    const double* x = in + off;
    double* y = out + off;
    int mask = 0;  // bit 0: hi, bit 1: lo, bit 2: edge/other
    for (int i = 0; i < m; ++i) {
      const double v = x[i];
      mask |= (v > stan::math::LOG_HALF && v < 0.0)        ? 1
              : (v <= stan::math::LOG_HALF && v >= -700.0) ? 2
                                                           : 4;
    }
    if (mask == 2) {
      stanli::block_math::block_exp(x, buf, m);
      stanli::block_math::block_log1m_unchecked(buf, y, m);
    } else if (mask == 1) {
      stanli::block_math::block_expm1(x, buf, m);
      for (int i = 0; i < m; ++i) buf[i] = -buf[i];
      stanli::block_math::block_log(buf, y, m);
    } else {
      int n_hi = 0, n_lo = 0;
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        if (v > stan::math::LOG_HALF && v < 0.0) {
          hi[n_hi] = v;
          hi_idx[n_hi++] = static_cast<uint8_t>(i);
        } else if (v <= stan::math::LOG_HALF && v >= -700.0) {
          lo[n_lo] = v;
          lo_idx[n_lo++] = static_cast<uint8_t>(i);
        } else {
          y[i] = stan::math::log1m_exp(v);
        }
      }
      if (n_lo >= 4) {
        stanli::block_math::block_exp(lo, buf, n_lo);
        stanli::block_math::block_log1m_unchecked(buf, buf, n_lo);
        for (int i = 0; i < n_lo; ++i) y[lo_idx[i]] = buf[i];
      } else {
        for (int i = 0; i < n_lo; ++i)
          y[lo_idx[i]] = stan::math::log1m_exp(lo[i]);
      }
      if (n_hi >= 4) {
        stanli::block_math::block_expm1(hi, buf, n_hi);
        for (int i = 0; i < n_hi; ++i) buf[i] = -buf[i];
        stanli::block_math::block_log(buf, buf, n_hi);
        for (int i = 0; i < n_hi; ++i) y[hi_idx[i]] = buf[i];
      } else {
        for (int i = 0; i < n_hi; ++i)
          y[hi_idx[i]] = stan::math::log1m_exp(hi[i]);
      }
    }
  }
}

void block_log1m_exp_slope(const double* in, double* out, int nb) noexcept {
  alignas(64) double neg[64];
  for (int off = 0; off < nb; off += 64) {
    const int m = (nb - off) < 64 ? (nb - off) : 64;
    for (int i = 0; i < m; ++i) neg[i] = -in[off + i];
    stanli::block_math::block_expm1(neg, out + off, m);
  }
}

void block_log_inv_logit_slope(const double* in, double* out, int nb) noexcept {
  alignas(64) double neg[64];
  for (int off = 0; off < nb; off += 64) {
    const int m = (nb - off) < 64 ? (nb - off) : 64;
    for (int i = 0; i < m; ++i) neg[i] = -in[off + i];
    stanli::block_math::block_inv_logit(neg, out + off, m);
  }
}

using BlockUnaryFn = void (*)(const double*, double*, int);
template <uint16_t Code>
constexpr BlockUnaryFn block_unary_slope_fn() noexcept {
  if constexpr (Code == OP_LOG_INV_LOGIT) return block_log_inv_logit_slope;
  if constexpr (Code == OP_LOG1M_INV_LOGIT)
    return stanli::block_math::block_inv_logit;
  if constexpr (Code == OP_LOG1P_EXP)
    return stanli::block_math::block_inv_logit;
  if constexpr (Code == OP_LOG1M_EXP) return block_log1m_exp_slope;
  if constexpr (Code == OP_ERF) return stanli::block_math::block_erf_slope;
  if constexpr (Code == OP_ERFC) return stanli::block_math::block_erfc_slope;
  if constexpr (Code == OP_SIN) return stanli::block_math::block_cos;
  if constexpr (Code == OP_COS) return stanli::block_math::block_sin;
  if constexpr (Code == OP_SINH) return stanli::block_math::block_cosh;
  if constexpr (Code == OP_COSH) return stanli::block_math::block_sinh;
  return nullptr;
}

template <uint16_t Code>
constexpr BlockUnaryFn block_unary_fn() noexcept {
  if constexpr (Code == OP_EXPM1) return stanli::block_math::block_expm1;
  if constexpr (Code == OP_LOG1P) return block_log1p_checked;
  if constexpr (Code == OP_LOG1M_EXP) return block_log1m_exp;
  if constexpr (Code == OP_LOG1P_EXP)
    return stanli::block_math::block_log1p_exp;
  if constexpr (Code == OP_LOG_INV_LOGIT) return block_log_inv_logit;
  if constexpr (Code == OP_LOG1M_INV_LOGIT) return block_log1m_inv_logit;
  if constexpr (Code == OP_SIN) return stanli::block_math::block_sin;
  if constexpr (Code == OP_COS) return stanli::block_math::block_cos;
  if constexpr (Code == OP_TAN) return stanli::block_math::block_tan;
  if constexpr (Code == OP_ASIN) return stanli::block_math::block_asin;
  if constexpr (Code == OP_ACOS) return stanli::block_math::block_acos;
  if constexpr (Code == OP_ATAN) return stanli::block_math::block_atan;
  if constexpr (Code == OP_SINH) return stanli::block_math::block_sinh;
  if constexpr (Code == OP_COSH) return stanli::block_math::block_cosh;
  if constexpr (Code == OP_ERF) return stanli::block_math::block_erf;
  if constexpr (Code == OP_ERFC) return stanli::block_math::block_erfc;
  if constexpr (Code == OP_DIGAMMA) return stanli::block_math::block_digamma;
  return nullptr;
}

#define STANLI_DEFINE_UNARY(code, name, VAL, DELTA, TOPOLOGY)                 \
  void name##_ufwd(KernelCtx& ctx) {                                          \
    const int64_t n = ctx.out.len;                                            \
    const double* in = ctx.in[0].data;                                        \
    double* out = ctx.out.data;                                               \
    if constexpr (block_unary_fn<code>() != nullptr) {                        \
      if (block_unary_safe(in, out, n)) {                                     \
        run_block_unary(in, out, n, block_unary_fn<code>());                  \
        return;                                                               \
      }                                                                       \
    }                                                                         \
    for (int64_t i = 0; i < n; ++i) {                                         \
      const double x = in[i];                                                 \
      out[i] = (VAL);                                                         \
    }                                                                         \
  }                                                                           \
  void name##_ubwd(KernelCtx& ctx) {                                          \
    if (!ctx.in_adj[0].data) return;                                          \
    const int64_t n = ctx.out.len;                                            \
    const double* in = ctx.in[0].data;                                        \
    const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;        \
    double* adj = ctx.in_adj[0].data;                                         \
    if constexpr (block_unary_slope_fn<code>() != nullptr &&                  \
                  (TOPOLOGY) == UnaryTopology::Chained) {                     \
      if (n >= kBlockUnaryMinLen &&                                           \
          !dense_blas::buffers_overlap(in, n, adj, n)) {                      \
        constexpr int64_t kChunk = 256;                                       \
        alignas(64) double slope[kChunk];                                     \
        for (int64_t off = 0; off < n; off += kChunk) {                       \
          const int m = static_cast<int>(std::min<int64_t>(kChunk, n - off)); \
          block_unary_slope_fn<code>()(in + off, slope, m);                   \
          for (int i = 0; i < m; ++i) {                                       \
            const double seed = dout[off + i];                                \
            if constexpr (code == OP_COS)                                     \
              adj[off + i] += -(seed * slope[i]);                             \
            else if constexpr (code == OP_LOG1M_INV_LOGIT)                    \
              adj[off + i] += seed * -slope[i];                               \
            else if constexpr (code == OP_LOG1M_EXP)                          \
              adj[off + i] += -(seed / slope[i]);                             \
            else                                                              \
              adj[off + i] += seed * slope[i];                                \
          }                                                                   \
        }                                                                     \
        return;                                                               \
      }                                                                       \
    }                                                                         \
    for (int64_t i = 0; i < n; ++i) {                                         \
      const double x = in[i];                                                 \
      const double y = ctx.out.data[i];                                       \
      const double seed = dout[i];                                            \
      (void)x;                                                                \
      (void)y;                                                                \
      (void)seed;                                                             \
      if (unary_has_pullback(TOPOLOGY, x)) adj[i] += (DELTA);                 \
    }                                                                         \
  }
STANLI_SCALAR_UNARY_LIST(STANLI_DEFINE_UNARY)
#undef STANLI_DEFINE_UNARY

bool add_adj_overwrite(uint8_t variant, int k, int64_t orig_len,
                       int64_t out_len, const int64_t* in_len, int n_in,
                       int64_t* written_len) {
  if (variant != 0) return false;
  return adj_overwrite_binary_broadcast(variant, k, orig_len, out_len, in_len,
                                        n_in, written_len);
}

BackwardPrimalReads div_primal_reads(uint8_t variant, uint8_t in_active,
                                     int n_in) {
  (void)variant;
  if (n_in != 2) return BackwardPrimalReads{};
  if (in_active == 0) return BackwardPrimalReads{0, 0};
  return BackwardPrimalReads{static_cast<uint8_t>((in_active & 2u) ? 3u : 2u),
                             0};
}

BackwardPrimalReads dot_primal_reads(uint8_t variant, uint8_t in_active,
                                     int n_in) {
  if (variant == 1)
    return BackwardPrimalReads{static_cast<uint8_t>((in_active & 1u) ? 1u : 0u),
                               0};
  return backward_reads_bilinear(variant, in_active, n_in);
}

bool dot_adj_overwrite(uint8_t variant, int k, int64_t orig_len,
                       int64_t out_len, const int64_t* in_len, int n_in,
                       int64_t* written_len) {
  (void)out_len;
  // Ranged OP_DOT (n_in == 6) writes only the selected slice (or nothing for
  // an empty slice), so it must never claim full-vector kAdjOverwrite.
  if (n_in != 2 || k < 0 || k >= n_in || orig_len <= 0) return false;
  if (variant == 1) {
    if (k != 0) return false;
  } else {
    if (!in_len || in_len[0] != in_len[1]) return false;
  }
  if (written_len) *written_len = orig_len;
  return true;
}

}  // namespace

void register_eltwise_kernels() {
#define STANLI_REGISTER_UNARY(code, name, value, delta, topology) \
  register_kernel(code, Kernel{name##_ufwd, name##_ubwd, nullptr});
  STANLI_SCALAR_UNARY_LIST(STANLI_REGISTER_UNARY)
#undef STANLI_REGISTER_UNARY
  register_kernel(OP_ADD, Kernel{add_fwd, add_bwd, nullptr, nullptr,
                                 backward_reads_none, add_adj_overwrite});
  register_kernel(
      OP_SUB, Kernel{sub_fwd, sub_bwd, nullptr, nullptr, backward_reads_none,
                     adj_overwrite_binary_broadcast});
  register_kernel(
      OP_MUL, Kernel{mul_fwd, mul_bwd, nullptr, nullptr,
                     backward_reads_bilinear, adj_overwrite_binary_broadcast});
  register_kernel(OP_DIV,
                  Kernel{div_fwd, div_bwd, nullptr, nullptr, div_primal_reads});
  register_kernel(OP_POW, Kernel{pow_fwd, pow_bwd, nullptr});
  register_kernel(OP_POW_INT,
                  Kernel{pow_int_fwd, pow_int_bwd, nullptr, nullptr,
                         backward_reads_in0_only, adj_overwrite_unary});
  register_kernel(OP_DOT, Kernel{dot_fwd, dot_bwd, nullptr, nullptr,
                                 dot_primal_reads, dot_adj_overwrite});
  register_kernel(OP_GROUP_DOT, Kernel{group_dot_fwd, group_dot_bwd, nullptr,
                                       nullptr, backward_reads_bilinear});
  register_kernel(OP_NEG, Kernel{negu_fwd, negu_bwd, nullptr, nullptr,
                                 backward_reads_none, adj_overwrite_unary});
  register_kernel(OP_EXPV,
                  Kernel{expv_fwd, expv_bwd, nullptr, nullptr,
                         backward_reads_out0_only, adj_overwrite_unary});
  register_kernel(OP_TANHV, Kernel{tanhv_fwd, tanhv_bwd, nullptr, nullptr,
                                   backward_reads_in0_only});
  register_kernel(OP_CUMSUM, Kernel{cumsum_fwd, cumsum_bwd, nullptr, nullptr,
                                    backward_reads_none});
  register_kernel(OP_SORT_ASC, Kernel{sort_asc_fwd, sort_bwd, sort_scratch,
                                      nullptr, backward_reads_none});
  register_kernel(OP_SORT_DESC, Kernel{sort_desc_fwd, sort_bwd, sort_scratch,
                                       nullptr, backward_reads_none});
  register_kernel(OP_ORDERING, Kernel{ordering_fwd, ordering_bwd, nullptr,
                                      nullptr, backward_reads_none});
  register_kernel(OP_LOGV,
                  Kernel{logv_fwd, logv_bwd, nullptr, nullptr,
                         backward_reads_in0_only, adj_overwrite_unary});
  register_kernel(OP_INV_LOGIT, Kernel{invlogit_fwd, invlogit_bwd, nullptr,
                                       nullptr, nullptr, adj_overwrite_unary});
  register_kernel(OP_SQRT,
                  Kernel{sqrtv_fwd, sqrtv_bwd, nullptr, nullptr,
                         backward_reads_out0_only, adj_overwrite_unary});
  register_kernel(OP_SQUARE,
                  Kernel{squarev_fwd, squarev_bwd, nullptr, nullptr,
                         backward_reads_in0_only, adj_overwrite_unary});
  register_kernel(OP_LOG1M, Kernel{log1mv_fwd, log1mv_bwd, nullptr, nullptr,
                                   backward_reads_in0_only});
  register_kernel(OP_LOGIT, Kernel{logitv_fwd, logitv_bwd, nullptr, nullptr,
                                   backward_reads_in0_only});
  register_kernel(OP_MEAN, Kernel{mean_fwd, mean_bwd, nullptr, nullptr,
                                  backward_reads_none});
  register_kernel(
      OP_SD, Kernel{dispersion_fwd<true>, dispersion_bwd, dispersion_scratch,
                    nullptr, backward_reads_none});
  register_kernel(OP_VARIANCE,
                  Kernel{dispersion_fwd<false>, dispersion_bwd,
                         dispersion_scratch, nullptr, backward_reads_none});
}

namespace ir {

STANLI_ALIGN_FUNCTION_64 double dot_value(const double* __restrict a,
                                          const double* __restrict b, int64_t n,
                                          uint32_t variant) noexcept {
  if (n >= jit_tier1::kMinDotN) {
    if (const auto fp = jit_tier1::dispatch_op<jit_tier1::DotValueFn>(
            jit_tier1::Op::dot_value)) {
      return call_jit(fp, a, b, n);
    }
  }
  if (variant == kDotEigen)
    return Eigen::Map<const Eigen::VectorXd>(a, n).dot(
        Eigen::Map<const Eigen::VectorXd>(b, n));
  return (CMapA(a, n) * CMapA(b, n)).sum();
}

}  // namespace ir

}  // namespace stanli
