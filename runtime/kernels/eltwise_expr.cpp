// Elementwise expression ops for lowered MIR arithmetic. Kernels mirror the
// stan-math REV overloads' forward Eigen expressions and their backward
// accumulation shapes (see constrain.cpp for why: packet math vs libm).
// Shape dispatch is runtime: len==1 broadcasts.
#include <stanli/builtin_registry.hpp>
#include <stanli/extrema_grouping.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/std_normal_lcdf.hpp>

#include <stan/math/prim.hpp>

#include <algorithm>
#include <cmath>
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
      if (ctx.out.len == 1) {
        ctx.in_adj[k].data[0] += ctx.out_adj;
      } else {
        const double* __restrict dout = ctx.out_adj_vec.data;
        add_sum(ctx.in_adj[k].data[0], ctx.out.len,
                [dout](int64_t i) { return dout[i]; });
      }
    } else if (ow) {
      dx_a(ctx, k) = dout_a(ctx);
    } else {
      dx_a(ctx, k) += dout_a(ctx);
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
      if (ctx.out.len == 1) {
        ctx.in_adj[0].data[0] += ctx.out_adj;
      } else {
        const double* __restrict dout = ctx.out_adj_vec.data;
        add_sum(ctx.in_adj[0].data[0], ctx.out.len,
                [dout](int64_t i) { return dout[i]; });
      }
    } else if (ow) {
      dx_a(ctx, 0) = dout_a(ctx);
    } else {
      dx_a(ctx, 0) += dout_a(ctx);
    }
  }
  if (ctx.in_adj[1].data) {
    if (scal(ctx, 1)) {
      if (ow) ctx.in_adj[1].data[0] = 0.0;
      if (ctx.out.len == 1) {
        ctx.in_adj[1].data[0] -= ctx.out_adj;
      } else {
        const double* __restrict dout = ctx.out_adj_vec.data;
        add_sum(ctx.in_adj[1].data[0], ctx.out.len,
                [dout](int64_t i) { return -dout[i]; });
      }
    } else if (ow) {
      dx_a(ctx, 1) = -dout_a(ctx);
    } else {
      dx_a(ctx, 1) -= dout_a(ctx);
    }
  }
}

// fma(a, b, c) elementwise with scalar broadcast on any argument, FUSED
// (std::fma, one rounding) -- the arithmetic stanc3's --O1 partial
// evaluator asks for and what CmdStan computes for an explicit fma().
void fma_fwd(KernelCtx& ctx) {
  const auto v = [&](int k, int64_t i) {
    return ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i];
  };
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = std::fma(v(0, i), v(1, i), v(2, i));
}
void fma_bwd(KernelCtx& ctx) {
  const auto v = [&](int k, int64_t i) {
    return ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i];
  };
  const auto adj = [&](int64_t i) {
    return ctx.out.len == 1 ? ctx.out_adj : ctx.out_adj_vec.data[i];
  };
  for (int k = 0; k < 3; ++k) {
    if (!ctx.in_adj[k].data) continue;
    const auto term = [&](int64_t i) {
      return k == 2 ? adj(i) : adj(i) * v(1 - k, i);
    };
    if (ctx.in[k].len == 1 && ctx.out.len > 1)
      add_sum(ctx.in_adj[k].data[0], ctx.out.len, term);
    else
      for (int64_t i = 0; i < ctx.out.len; ++i)
        ctx.in_adj[k].data[i] += term(i);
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
      add_sum(ctx.in_adj[0].data[0], ctx.out.len,
              [dout, x1](int64_t i) { return dout[i] * x1[i]; });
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
      add_sum(ctx.in_adj[1].data[0], ctx.out.len,
              [dout, x0](int64_t i) { return dout[i] * x0[i]; });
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
  if ((ctx.variant & kDivMatrixScalar) &&
      (ctx.variant & (kDivMatrixActive | kDivScalarActive))) {
    const double inv = 1.0 / ctx.in[1].data[0];
    for (int64_t i = 0; i < ctx.out.len; ++i)
      ctx.out.data[i] = inv * ctx.in[0].data[i];
    return;
  }
  if (scal(ctx, 0) && scal(ctx, 1))
    ctx.out.data[0] = ctx.in[0].data[0] / ctx.in[1].data[0];
  else if (scal(ctx, 1))
    out_a(ctx) = in_a(ctx, 0) / ctx.in[1].data[0];
  else if (scal(ctx, 0))
    out_a(ctx) = ctx.in[0].data[0] / in_a(ctx, 1);
  else
    out_a(ctx) = in_a(ctx, 0) / in_a(ctx, 1);  // elt_divide
}
void div_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const bool s0 = scal(ctx, 0), s1 = scal(ctx, 1);
  if (ctx.variant & kDivMatrixScalar) {
    const double inv = 1.0 / ctx.in[1].data[0];
    double scalar_partial = 0.0;
    for (int64_t i = 0; i < ctx.out.len; ++i) {
      const double seed =
          ctx.out.len == 1 ? ctx.out_adj : ctx.out_adj_vec.data[i];
      const double scaled_seed = inv * seed;
      if (ctx.in_adj[0].data) ctx.in_adj[0].data[i] += scaled_seed;
      if (ctx.in_adj[1].data) {
        if (ctx.variant & kDivMatrixActive)
          scalar_partial += scaled_seed * ctx.out.data[i];
        else
          scalar_partial += seed * ctx.out.data[i];
      }
    }
    if (ctx.in_adj[1].data)
      ctx.in_adj[1].data[0] -= (ctx.variant & kDivMatrixActive)
                                   ? scalar_partial
                                   : inv * scalar_partial;
    return;
  }
  if (ctx.out.len == 1) {
    const double b = ctx.in[1].data[0];
    if (ctx.in_adj[0].data) ctx.in_adj[0].data[0] += ctx.out_adj / b;
    if (ctx.in_adj[1].data) {
      const double a = ctx.in[0].data[0];
      const double b2 = b * b;
      ctx.in_adj[1].data[0] -= (std::isfinite(b2) && b2 != 0.0)
                                   ? ctx.out_adj * a / b2
                                   : (ctx.out_adj / b) * ctx.out.data[0];
    }
    return;
  }
  if (ctx.variant & kDivScalarLanes) {
    for (int64_t i = ctx.out.len; i-- > 0;) {
      const int64_t ai = s0 ? 0 : i, bi = s1 ? 0 : i;
      const double b = ctx.in[1].data[bi];
      const double seed = ctx.out_adj_vec.data[i];
      if (ctx.in_adj[0].data) ctx.in_adj[0].data[ai] += seed / b;
      if (ctx.in_adj[1].data) {
        const double a = ctx.in[0].data[ai];
        const double b2 = b * b;
        ctx.in_adj[1].data[bi] -= (std::isfinite(b2) && b2 != 0.0)
                                      ? seed * a / b2
                                      : (seed / b) * ctx.out.data[i];
      }
    }
    return;
  }
  if (!s0 && !s1) {
    if (!ctx.in_adj[1].data) {
      for (int64_t i = 0; i < ctx.out.len; ++i)
        ctx.in_adj[0].data[i] += ctx.out_adj_vec.data[i] / ctx.in[1].data[i];
      return;
    }
    for (int64_t i = 0; i < ctx.out.len; ++i) {
      double da, db;
      div_partials(ctx.out_adj_vec.data[i], ctx.in[1].data[i], ctx.out.data[i],
                   &da, &db);
      if (ctx.in_adj[0].data) ctx.in_adj[0].data[i] += da;
      ctx.in_adj[1].data[i] += db;
    }
    return;
  }
  CMapA out_v(ctx.out.data, ctx.out.len);
  if (ctx.in_adj[0].data) {
    if (s0) {
      for (int64_t i = 0; i < ctx.out.len; ++i)
        ctx.in_adj[0].data[0] += ctx.out_adj_vec.data[i] / ctx.in[1].data[i];
    } else {
      dx_a(ctx, 0) += dout_a(ctx) / ctx.in[1].data[0];
    }
  }
  if (ctx.in_adj[1].data) {
    if (s1) {
      for (int64_t i = 0; i < ctx.out.len; ++i)
        ctx.in_adj[1].data[0] +=
            -ctx.out_adj_vec.data[i] * ctx.out.data[i] / ctx.in[1].data[0];
    } else {
      dx_a(ctx, 1) += -dout_a(ctx) * out_v / in_a(ctx, 1);
    }
  }
}

// Scalar libm per element, like the transcendental unaries: stan-math's
// vectorized pow applies its scalar op elementwise, so packet math would
// break bitwise parity. Partials keep the scalar grouping (b*v/a and
// log(a)*v), which is what the ss case has always matched.
void pow_fwd(KernelCtx& ctx) {
  const bool s0 = scal(ctx, 0), s1 = scal(ctx, 1);
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] =
        std::pow(ctx.in[0].data[s0 ? 0 : i], ctx.in[1].data[s1 ? 0 : i]);
}
void pow_bwd(KernelCtx& ctx) {
  const bool s0 = scal(ctx, 0), s1 = scal(ctx, 1);
  if (ctx.out.len == 1) {
    const double a = ctx.in[0].data[0], b = ctx.in[1].data[0];
    const double v = ctx.out.data[0];
    if (a == 0.0) {
      if (ctx.in_adj[0].data)
        ctx.in_adj[0].data[0] +=
            pow_zero_base_partial(ctx.variant, ctx.out_adj, a, b);
      return;
    }
    const double scaled_value = ctx.out_adj * v;
    if (ctx.in_adj[0].data) ctx.in_adj[0].data[0] += scaled_value * b / a;
    if (ctx.in_adj[1].data) ctx.in_adj[1].data[0] += scaled_value * std::log(a);
    return;
  }
  for (int64_t i = 0; i < ctx.out.len; ++i) {
    const double a = ctx.in[0].data[s0 ? 0 : i];
    const double b = ctx.in[1].data[s1 ? 0 : i];
    const double v = ctx.out.data[i];
    const double dout = ctx.out_adj_vec.data[i];
    if (a == 0.0) {
      if (ctx.in_adj[0].data)
        ctx.in_adj[0].data[s0 ? 0 : i] +=
            pow_zero_base_partial(ctx.variant, dout, a, b);
      continue;
    }
    const double scaled_value = dout * v;
    if (ctx.in_adj[0].data)
      ctx.in_adj[0].data[s0 ? 0 : i] += scaled_value * b / a;
    if (ctx.in_adj[1].data)
      ctx.in_adj[1].data[s1 ? 0 : i] += scaled_value * std::log(a);
  }
}

void pow_int_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.out.len;
  const double* a = ctx.in[0].data;
  double* out = ctx.out.data;
  const int* exps = ctx.idata;
  if ((ctx.variant & 1) != 0) {
    const int e0 = exps[0];
    for (int64_t i = 0; i < n; ++i) {
      int e = e0;
      double base = a[i];
      double res = 1.0;
      while (e > 0) {
        if (e & 1) res *= base;
        e >>= 1;
        if (e > 0) base *= base;
      }
      out[i] = res;
    }
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    int e = exps[i];
    double base = a[i];
    double res = 1.0;
    while (e > 0) {
      if (e & 1) res *= base;
      e >>= 1;
      if (e > 0) base *= base;
    }
    out[i] = res;
  }
}
static inline double pow_int_scaled_deriv(double dout, double a, int e0) {
  int e = e0 - 1;
  double base = a;
  double p = 1.0;
  while (e > 0) {
    if (e & 1) p *= base;
    e >>= 1;
    if (e > 0) base *= base;
  }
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
  e = e0 - 1;
  base = ma;
  double mp = 1.0;
  while (e > 0) {
    if (e & 1) mp *= base;
    e >>= 1;
    if (e > 0) base *= base;
  }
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
  if (ctx.variant == 1) {
    if (ctx.in_adj[0].data) {
      if (ow)
        dx_a(ctx, 0) = (2.0 * ctx.out_adj) * in_a(ctx, 0);
      else
        dx_a(ctx, 0) += (2.0 * ctx.out_adj) * in_a(ctx, 0);
    }
    return;
  }
  if (ctx.in_adj[0].data) {
    if (ow)
      dx_a(ctx, 0) = ctx.out_adj * in_a(ctx, 1);
    else
      dx_a(ctx, 0) += ctx.out_adj * in_a(ctx, 1);
  }
  if (ctx.in_adj[1].data) {
    if (ow)
      dx_a(ctx, 1) = ctx.out_adj * in_a(ctx, 0);
    else
      dx_a(ctx, 1) += ctx.out_adj * in_a(ctx, 0);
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
// Variant kGroupDotAsDot reduces each contiguous group with OP_DOT's own
// expression, so a vectorized run of scalar dots keeps their values.
void group_dot_fwd(KernelCtx& ctx) {
  const int64_t groups = ctx.idata[0], width = ctx.idata[1];
  const int64_t gs = ctx.idata[2], cs = ctx.idata[3];
  const double* a = ctx.in[0].data;
  const double* b = ctx.in[1].data;
  if ((ctx.variant & kGroupDotAsDot) && cs == 1) {
    for (int64_t g = 0; g < groups; ++g)
      ctx.out.data[g] =
          (CMapA(a + g * gs, width) * CMapA(b + g * gs, width)).sum();
    return;
  }
  for (int64_t g = 0; g < groups; ++g) {
    double sum = 0.0;
    for (int64_t k = 0; k < width; ++k)
      sum += a[g * gs + k * cs] * b[g * gs + k * cs];
    ctx.out.data[g] = sum;
  }
}
void group_dot_bwd(KernelCtx& ctx) {
  const int64_t groups = ctx.idata[0], width = ctx.idata[1];
  const int64_t gs = ctx.idata[2], cs = ctx.idata[3];
  const double* a = ctx.in[0].data;
  const double* b = ctx.in[1].data;
  // A one-column or one-row input makes a one-cell container result, which
  // a register-machine call still marks vector_output; take whichever
  // adjoint form the caller populated.
  const double* dout =
      ctx.out_adj_vec.data != nullptr ? ctx.out_adj_vec.data : &ctx.out_adj;
  for (int64_t g = 0; g < groups; ++g)
    for (int64_t k = 0; k < width; ++k) {
      const int64_t at = g * gs + k * cs;
      if (ctx.in_adj[0].data) ctx.in_adj[0].data[at] += dout[g] * b[at];
      if (ctx.in_adj[1].data) ctx.in_adj[1].data[at] += dout[g] * a[at];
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
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = std::tanh(ctx.in[0].data[i]);
}
void tanhv_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const double* dout = ctx.out.len == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t i = 0; i < ctx.out.len; ++i) {
    const double c = std::cosh(ctx.in[0].data[i]);
    ctx.in_adj[0].data[i] += dout[i] / (c * c);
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
  double* radj = ctx.out_adj_vec.data;
  const int64_t width = cumsum_width(ctx);
  for (int64_t row = 0; width > 0 && row < ctx.out.len; row += width) {
    for (int64_t i = row + width - 1; i > row; --i) {
      ctx.in_adj[0].data[i] += radj[i];
      radj[i - 1] += radj[i];
    }
    ctx.in_adj[0].data[row] += radj[row];
  }
}

template <bool Ascending>
void sort_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.in[0].len;
  const double* x = ctx.in[0].data;
  stan::math::check_not_nan(
      "sort_asc", "container argument",
      Eigen::Map<const Eigen::Matrix<double, -1, 1>>(x, n));
  double* order = ctx.scratch;
  for (int64_t k = 0; k < n; ++k) order[k] = static_cast<double>(k);
  std::sort(order, order + n, [x](double i, double j) {
    const double a = x[static_cast<int64_t>(i)];
    const double b = x[static_cast<int64_t>(j)];
    return Ascending ? a < b : a > b;
  });
  for (int64_t k = 0; k < n; ++k)
    ctx.out.data[k] = x[static_cast<int64_t>(order[k])];
}
void sort_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.out.len;
  const double* order = ctx.scratch;
  const double* radj = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t k = 0; k < n; ++k)
    ctx.in_adj[0].data[static_cast<int64_t>(order[k])] += radj[k];
}
int64_t sort_scratch(const Op& op, const Slot* slots) {
  return slots[op.in[0]].len;
}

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

// Eigen's packet log, a ulp off libm on some arguments. The matching packet
// exp is NOT taken: it puts kronecker_gp over its reference gate.
// Variant kPacketUnaryVariant: one packet run per Eigen object of idata[0]
// elements (packet_unary.hpp). Variant 0 keeps the whole input as one run.
void logv_fwd(KernelCtx& ctx) {
  if (ctx.variant == kPacketUnaryVariant) {
    const int64_t unit = ctx.n_idata > 0 ? ctx.idata[0] : ctx.out.len;
    for (int64_t at = 0; at < ctx.out.len; at += unit)
      packet_log(ctx.in[0].data + at, ctx.out.data + at,
                 std::min(unit, ctx.out.len - at));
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
  if (n == 1 || (ctx.variant & kUnaryScalarExact)) {
    for (int64_t i = 0; i < n; ++i)
      ctx.out.data[i] = stan::math::inv_logit(ctx.in[0].data[i]);
  } else {
    const double* x = ctx.in[0].data;
    for (int64_t i = 0; i < n; ++i) {
      const double e = std::exp(x[i]);
      ctx.out.data[i] = std::isinf(e) ? 1.0 : e / (1.0 + e);
    }
  }
}
void invlogit_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  const double* x = ctx.in[0].data;
  const double* y = ctx.out.data;
  if (ctx.out.len == 1) {
    if (ow)
      ctx.in_adj[0].data[0] = ctx.out_adj * logistic_slope(x[0], y[0]);
    else
      ctx.in_adj[0].data[0] += ctx.out_adj * logistic_slope(x[0], y[0]);
    return;
  }
  // logistic_slope for every element: y * (1 - y) first, then the form from
  // the tail where x needs it. The indices of those are gathered without a
  // branch, so that a mix of the two mispredicts no branch.
  const int64_t n = ctx.out.len;
  thread_local std::vector<double> slope;
  thread_local std::vector<int64_t> tail;
  if (static_cast<int64_t>(slope.size()) < n) {
    slope.resize(static_cast<size_t>(n));
    tail.resize(static_cast<size_t>(n));
  }
  int64_t tails = 0;
  for (int64_t i = 0; i < n; ++i) {
    slope[i] = y[i] * (1.0 - y[i]);
    tail[tails] = i;
    tails += !(x[i] < kLogisticSlopeFromTail);
  }
  for (int64_t k = 0; k < tails; ++k)
    slope[tail[k]] = logistic_slope_from_tail(x[tail[k]]);
  if (ow) {
    for (int64_t i = 0; i < n; ++i)
      ctx.in_adj[0].data[i] = ctx.out_adj_vec.data[i] * slope[i];
  } else {
    for (int64_t i = 0; i < n; ++i)
      ctx.in_adj[0].data[i] += ctx.out_adj_vec.data[i] * slope[i];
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
void log1mv_fwd(KernelCtx& ctx) {
  if (ctx.out.len == 1) {
    ctx.out.data[0] = stan::math::log1m(ctx.in[0].data[0]);
  } else {
    out_a(ctx) = stan::math::log1m(in_a(ctx, 0).matrix().eval().array());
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
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = stan::math::logit(ctx.in[0].data[i]);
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

// mean = sum / n, the sum grouped like OP_SUM_VEC's (the variant), which is
// what Eigen's mean() computes for the container Stan Math was given.
void mean_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.in[0].len;
  stan::math::check_nonzero_size("mean", "m", in_a(ctx, 0));
  ctx.out.data[0] = sum_grouped(ctx.in[0].data, n, (SumGrouping)ctx.variant,
                                ctx.n_idata > 0 ? ctx.idata[0] : 0) /
                    static_cast<double>(n);
}
void mean_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const double d = ctx.out_adj / static_cast<double>(ctx.in[0].len);
  for (int64_t i = 0; i < ctx.in[0].len; ++i) ctx.in_adj[0].data[i] += d;
}

// Sample variance and standard deviation mirror the Stan Math rev overloads:
// both use an owning-style Eigen reduction, and sd uses the same small-spread
// derivative fallback instead of dividing by a nearly zero result.
template <bool StdDev>
void dispersion_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.in[0].len;
  stan::math::check_nonzero_size(StdDev ? "sd" : "variance",
                                 StdDev                              ? "x"
                                 : ctx.variant & kVarianceOfVarArray ? "v"
                                                                     : "m",
                                 in_a(ctx, 0));
  if (n == 1) {
    ctx.out.data[0] = 0.0;
    ctx.scratch[0] = 0.0;
    return;
  }
  using Vec = Eigen::Matrix<double, Eigen::Dynamic, 1>;
  const Eigen::Map<const Vec> input(ctx.in[0].data, n);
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
  if (!ctx.in_adj[0].data || ctx.in[0].len == 1) return;
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.in_adj[0].data[i] += ctx.out_adj * ctx.scratch[i];
}

int64_t dispersion_scratch(const Op& op, const Slot* slots) {
  return slots[op.in[0]].len;
}

// rep_vector(x, n): out[i] = x; scalar adjoint accumulates ascending.
void repv_fwd(KernelCtx& ctx) {
  for (int64_t i = 0; i < ctx.out.len; ++i) ctx.out.data[i] = ctx.in[0].data[0];
}
void repv_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.in_adj[0].data[0] += ctx.out_adj_vec.data[i];
}

int64_t repv_extent(const KernelCtx& ctx) {
  if (ctx.n_in != 2 || ctx.in[1].len != 1)
    throw std::logic_error("dynamic rep_vector extent is not scalar");
  const double raw = ctx.in[1].data[0];
  if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 0 ||
      raw > static_cast<double>(ctx.out.len))
    throw std::domain_error("dynamic rep_vector extent exceeds capacity");
  return static_cast<int64_t>(raw);
}
void repv_dynamic_fwd(KernelCtx& ctx) {
  const int64_t n = repv_extent(ctx);
  for (int64_t i = 0; i < n; ++i) ctx.out.data[i] = ctx.in[0].data[0];
  std::fill(ctx.out.data + n, ctx.out.data + ctx.out.len, 0.0);
}
void repv_dynamic_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = repv_extent(ctx);
  for (int64_t i = 0; i < n; ++i)
    ctx.in_adj[0].data[0] += ctx.out_adj_vec.data[i];
}

bool add_micro(const KernelCtx& ctx, std::vector<BwdMicro>& out) {
  if (ctx.variant != 0 || ctx.out.len != 1) return false;
  for (int k = 0; k < 2; ++k)
    if (ctx.in_adj[k].data && ctx.in[k].len != 1) return false;
  for (int k = 0; k < 2; ++k)
    if (ctx.in_adj[k].data)
      out.push_back(
          bwd_micro(kMicroAdd, ctx.in_adj[k].data, ctx.out_adj_vec.data));
  return true;
}

bool sub_micro(const KernelCtx& ctx, std::vector<BwdMicro>& out) {
  if (ctx.out.len != 1) return false;
  for (int k = 0; k < 2; ++k)
    if (ctx.in_adj[k].data && ctx.in[k].len != 1) return false;
  if (ctx.in_adj[0].data)
    out.push_back(
        bwd_micro(kMicroAdd, ctx.in_adj[0].data, ctx.out_adj_vec.data));
  if (ctx.in_adj[1].data)
    out.push_back(
        bwd_micro(kMicroSub, ctx.in_adj[1].data, ctx.out_adj_vec.data));
  return true;
}

bool neg_micro(const KernelCtx& ctx, std::vector<BwdMicro>& out) {
  if (ctx.out.len != 1) return false;
  if (ctx.in_adj[0].data)
    out.push_back(
        bwd_micro(kMicroSub, ctx.in_adj[0].data, ctx.out_adj_vec.data));
  return true;
}

bool mul_micro(const KernelCtx& ctx, std::vector<BwdMicro>& out) {
  if (ctx.out.len != 1 || ctx.in[0].len != 1 || ctx.in[1].len != 1)
    return false;
  if (ctx.in_adj[0].data)
    out.push_back(bwd_micro(kMicroScaled, ctx.in_adj[0].data,
                            ctx.out_adj_vec.data, ctx.in[1].data));
  if (ctx.in_adj[1].data)
    out.push_back(bwd_micro(kMicroScaled, ctx.in_adj[1].data,
                            ctx.out_adj_vec.data, ctx.in[0].data));
  return true;
}

double logv_delta(double seed, double x, double) { return seed / x; }
double invlogit_delta(double seed, double x, double y) {
  return seed * logistic_slope(x, y);
}
double square_delta(double seed, double x, double) { return seed * 2.0 * x; }
double log1m_delta(double seed, double x, double) { return seed / (x - 1.0); }

template <double (*Delta)(double, double, double)>
bool unary_fn_micro(const KernelCtx& ctx, std::vector<BwdMicro>& out) {
  if (ctx.out.len != 1) return false;
  if (ctx.in_adj[0].data)
    out.push_back(bwd_micro(kMicroFn, ctx.in_adj[0].data, ctx.out_adj_vec.data,
                            ctx.in[0].data, ctx.out.data, Delta));
  return true;
}

template <double (*Delta)(double, double, double), UnaryTopology Topology>
bool unary_list_micro(const KernelCtx& ctx, std::vector<BwdMicro>& out) {
  if (ctx.out.len != 1) return false;
  if (Topology == UnaryTopology::Disconnected || !ctx.in_adj[0].data)
    return true;
  out.push_back(
      bwd_micro(Topology == UnaryTopology::Nonzero ? kMicroFnNonzero : kMicroFn,
                ctx.in_adj[0].data, ctx.out_adj_vec.data, ctx.in[0].data,
                ctx.out.data, Delta));
  return true;
}

// Generated from STANLI_SCALAR_UNARY_LIST (optable.hpp): the value in the
// forward, the ordered delta and its pullback topology in the backward.
// Shape-preserving and elementwise, so a vectorized loop arrives here as one
// op. Skipping disconnected pullbacks is observably different from 0*dout for
// non-finite upstream adjoints.
#define STANLI_DEFINE_UNARY(code, name, VAL, DELTA, TOPOLOGY)                \
  void name##_ufwd(KernelCtx& ctx) {                                         \
    for (int64_t i = 0; i < ctx.out.len; ++i) {                              \
      const double x = ctx.in[0].data[i];                                    \
      ctx.out.data[i] = (VAL);                                               \
    }                                                                        \
  }                                                                          \
  double name##_uval(double x) { return (VAL); }                             \
  double name##_udelta(double seed, double x, double y) {                    \
    (void)x;                                                                 \
    (void)y;                                                                 \
    return (DELTA);                                                          \
  }                                                                          \
  void name##_ubwd(KernelCtx& ctx) {                                         \
    if (!ctx.in_adj[0].data) return;                                         \
    const double* dout =                                                     \
        ctx.out.len == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;              \
    for (int64_t i = 0; i < ctx.out.len; ++i) {                              \
      const double x = ctx.in[0].data[i];                                    \
      const double y = ctx.out.data[i];                                      \
      const double seed = dout[i];                                           \
      if (unary_has_pullback(TOPOLOGY, x)) ctx.in_adj[0].data[i] += (DELTA); \
    }                                                                        \
  }
STANLI_SCALAR_UNARY_LIST(STANLI_DEFINE_UNARY)
STANLI_INTERNAL_UNARY_LIST(STANLI_DEFINE_UNARY)
#undef STANLI_DEFINE_UNARY

// ---- forward micro-ops
// ------------------------------------------------------- Each describes the
// length-1 branch of its kernel's forward above: the same single IEEE
// operation, or the same scalar function that the kernel calls per element.
// Vector shapes and variants with other arithmetic refuse.
bool all_scalar(const KernelCtx& ctx, int n_in) {
  if (ctx.n_in != n_in || ctx.out.len != 1) return false;
  for (int k = 0; k < n_in; ++k)
    if (ctx.in[k].len != 1) return false;
  return true;
}

template <uint8_t Kind>
bool binary_fwd_micro(const KernelCtx& ctx, FwdMicro& m) {
  if (!all_scalar(ctx, 2)) return false;
  m.out = ctx.out.data;
  m.a = ctx.in[0].data;
  m.b = ctx.in[1].data;
  m.kind = Kind;
  m.aux = 0;
  return true;
}
bool add_fwd_micro(const KernelCtx& ctx, FwdMicro& m) {
  return ctx.variant == 0 && binary_fwd_micro<kFwdAdd>(ctx, m);
}
bool div_fwd_micro(const KernelCtx& ctx, FwdMicro& m) {
  return !(ctx.variant & kDivMatrixScalar) && binary_fwd_micro<kFwdDiv>(ctx, m);
}

template <uint8_t Kind>
bool unary_fwd_micro(const KernelCtx& ctx, FwdMicro& m) {
  if (!all_scalar(ctx, 1)) return false;
  m.out = ctx.out.data;
  m.a = ctx.in[0].data;
  m.b = nullptr;
  m.kind = Kind;
  m.aux = 0;
  return true;
}

template <double (*Fn)(double)>
bool fn1_fwd_micro(const KernelCtx& ctx, FwdMicro& m) {
  if (!all_scalar(ctx, 1)) return false;
  m.out = ctx.out.data;
  m.a = ctx.in[0].data;
  m.fn = Fn;
  m.kind = kFwdFn1;
  m.aux = 0;
  return true;
}
double expv_uval(double x) { return std::exp(x); }

}  // namespace

void register_eltwise_kernels() {
#define STANLI_REGISTER_UNARY(code, name, value, delta, topology)             \
  register_kernel(                                                            \
      code, with_fwd_micro(                                                   \
                with_cached_micro(Kernel{name##_ufwd, name##_ubwd, nullptr},  \
                                  unary_list_micro<name##_udelta, topology>), \
                fn1_fwd_micro<name##_uval>));
  STANLI_SCALAR_UNARY_LIST(STANLI_REGISTER_UNARY)
  STANLI_INTERNAL_UNARY_LIST(STANLI_REGISTER_UNARY)
#undef STANLI_REGISTER_UNARY
  register_kernel(
      OP_ADD,
      with_fwd_micro(with_cached_micro(Kernel{add_fwd, add_bwd, nullptr,
                                              nullptr, backward_reads_none},
                                       add_micro),
                     add_fwd_micro));
  register_kernel(
      OP_SUB,
      with_fwd_micro(with_cached_micro(Kernel{sub_fwd, sub_bwd, nullptr,
                                              nullptr, backward_reads_none},
                                       sub_micro),
                     binary_fwd_micro<kFwdSub>));
  register_kernel(
      OP_MUL, with_fwd_micro(with_cached_micro(
                                 Kernel{mul_fwd, mul_bwd, nullptr}, mul_micro),
                             binary_fwd_micro<kFwdMul>));
  register_kernel(OP_FMA, Kernel{fma_fwd, fma_bwd, nullptr});
  register_kernel(
      OP_DIV, with_fwd_micro(Kernel{div_fwd, div_bwd, nullptr}, div_fwd_micro));
  register_kernel(OP_POW, Kernel{pow_fwd, pow_bwd, nullptr});
  register_kernel(OP_POW_INT, Kernel{pow_int_fwd, pow_int_bwd, nullptr, nullptr,
                                     backward_reads_in0_only});
  register_kernel(OP_DOT, Kernel{dot_fwd, dot_bwd, nullptr});
  register_kernel(OP_GROUP_DOT, Kernel{group_dot_fwd, group_dot_bwd, nullptr});
  register_kernel(
      OP_NEG,
      with_fwd_micro(with_cached_micro(Kernel{negu_fwd, negu_bwd, nullptr,
                                              nullptr, backward_reads_none},
                                       neg_micro),
                     unary_fwd_micro<kFwdNeg>));
  register_kernel(OP_EXPV,
                  with_fwd_micro(Kernel{expv_fwd, expv_bwd, nullptr, nullptr,
                                        backward_reads_out0_only},
                                 fn1_fwd_micro<expv_uval>));
  register_kernel(OP_TANHV, Kernel{tanhv_fwd, tanhv_bwd, nullptr, nullptr,
                                   backward_reads_in0_only});
  register_kernel(OP_CUMSUM, Kernel{cumsum_fwd, cumsum_bwd, nullptr, nullptr,
                                    backward_reads_none});
  register_kernel(OP_SORT_ASC, Kernel{sort_fwd<true>, sort_bwd, sort_scratch,
                                      nullptr, backward_reads_none});
  register_kernel(OP_SORT_DESC, Kernel{sort_fwd<false>, sort_bwd, sort_scratch,
                                       nullptr, backward_reads_none});
  register_kernel(OP_ORDERING, Kernel{ordering_fwd, ordering_bwd, nullptr,
                                      nullptr, backward_reads_none});
  register_kernel(OP_LOGV,
                  with_cached_micro(Kernel{logv_fwd, logv_bwd, nullptr, nullptr,
                                           backward_reads_in0_only},
                                    unary_fn_micro<logv_delta>));
  register_kernel(OP_INV_LOGIT,
                  with_cached_micro(Kernel{invlogit_fwd, invlogit_bwd, nullptr},
                                    unary_fn_micro<invlogit_delta>));
  register_kernel(OP_SQRT,
                  with_fwd_micro(Kernel{sqrtv_fwd, sqrtv_bwd, nullptr, nullptr,
                                        backward_reads_out0_only},
                                 unary_fwd_micro<kFwdSqrt>));
  register_kernel(
      OP_SQUARE,
      with_fwd_micro(with_cached_micro(Kernel{squarev_fwd, squarev_bwd, nullptr,
                                              nullptr, backward_reads_in0_only},
                                       unary_fn_micro<square_delta>),
                     unary_fwd_micro<kFwdSquare>));
  register_kernel(OP_LOG1M,
                  with_cached_micro(Kernel{log1mv_fwd, log1mv_bwd, nullptr,
                                           nullptr, backward_reads_in0_only},
                                    unary_fn_micro<log1m_delta>));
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
  register_kernel(OP_REP_VEC, Kernel{repv_fwd, repv_bwd, nullptr, nullptr,
                                     backward_reads_none});
  register_kernel(OP_REP_VEC_DYNAMIC,
                  Kernel{repv_dynamic_fwd, repv_dynamic_bwd, nullptr, nullptr,
                         backward_reads_in1_only});
}

namespace ir {

double dot_value(const double* a, const double* b, int64_t n,
                 uint32_t variant) noexcept {
  if (variant == kDotEigen)
    return Eigen::Map<const Eigen::VectorXd>(a, n).dot(
        Eigen::Map<const Eigen::VectorXd>(b, n));
  return (CMapA(a, n) * CMapA(b, n)).sum();
}

}  // namespace ir

}  // namespace stanli
