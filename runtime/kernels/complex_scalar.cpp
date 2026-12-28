// Self-contained C++ scalar complex kernel (OP_COMPLEX_SCALAR).
//
// Front-door complex desugaring (mir_desugar_complex.cpp) lowers complex
// algebraic/structural ops to pure real MIR and routes the 20 scalar
// division/transcendental/argument ops here so both forward values and
// reverse-mode Cauchy-Riemann pullbacks obey IEEE-754 / C99 Annex G / Kahan
// scaling, signed-zero branch cuts, and cancellation-free formulas without
// adding any StanLIR IR opcodes or Stan Math headers.
#include <stanli/optable.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>

namespace stanli {
namespace complex_scalar_detail {

using C = std::complex<double>;

constexpr double kHalfPi = 1.57079632679489661923132169163975144;
constexpr double kLog2 = 0.693147180559945309417232121458176568;
constexpr double kLog10 = 2.30258509299404568401799145468436421;

// Overflow- and underflow-free complex division (exact frexp/ldexp scaling +
// C99 Annex G.5.1 non-finite handling).
C cdiv(C num, C den) {
  const double a = num.real(), b = num.imag();
  const double c = den.real(), d = den.imag();
  if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
      !std::isfinite(d) || (c == 0.0 && d == 0.0)) {
    if ((std::isinf(c) || std::isinf(d)) && std::isfinite(a) &&
        std::isfinite(b)) {
      const double cs = std::isinf(c) ? std::copysign(1.0, c) : 0.0;
      const double ds = std::isinf(d) ? std::copysign(1.0, d) : 0.0;
      return C(0.0 * (a * cs + b * ds), 0.0 * (b * cs - a * ds));
    }
    if ((std::isinf(a) || std::isinf(b)) && std::isfinite(c) &&
        std::isfinite(d)) {
      const double as = std::isinf(a) ? std::copysign(1.0, a) : 0.0;
      const double bs = std::isinf(b) ? std::copysign(1.0, b) : 0.0;
      const double inf = std::numeric_limits<double>::infinity();
      return C(inf * (as * c + bs * d), inf * (bs * c - as * d));
    }
    return num / den;
  }
  auto prod_term = [](double x, double y, double md, double ts, int ed) {
    if (x == 0.0 || y == 0.0) return (x * y) / std::copysign(1.0, md * ts);
    int ex, ey;
    const double mx = std::frexp(x, &ex), my = std::frexp(y, &ey);
    return std::ldexp((mx * my) / (md * ts), ex + ey - 2 * ed);
  };
  auto quot_term = [](double x, double ts, int ed) {
    if (x == 0.0) return x / ts;
    int ex;
    const double mx = std::frexp(x, &ex);
    return std::ldexp(mx / ts, ex - ed);
  };
  if (std::fabs(c) >= std::fabs(d)) {
    int ec;
    const double mc = std::frexp(c, &ec);
    const double ds = std::ldexp(d, -ec);
    const double r = ds / mc;
    const double ts = mc + ds * r;
    return C(quot_term(a, ts, ec) + prod_term(b, d, mc, ts, ec),
             quot_term(b, ts, ec) - prod_term(a, d, mc, ts, ec));
  }
  int ed;
  const double md = std::frexp(d, &ed);
  const double cs = std::ldexp(c, -ed);
  const double r = cs / md;
  const double ts = md + cs * r;
  return C(prod_term(a, c, md, ts, ed) + quot_term(b, ts, ed),
           prod_term(b, c, md, ts, ed) - quot_term(a, ts, ed));
}

// C99 Annex G.6.4.2 + even-exponent frexp/ldexp scaling (handles extremes,
// subnormals like sqrt(0.01 + denorm_min*i), signed zeros, and Inf/NaN).
C csqrt(C z) {
  const double x = z.real(), y = z.imag();
  const double inf = std::numeric_limits<double>::infinity();
  if (std::isinf(y)) return C(inf, std::copysign(inf, y));
  if (std::isinf(x)) {
    if (std::isnan(y))
      return C(x < 0.0 ? std::numeric_limits<double>::quiet_NaN() : inf, y);
    return x < 0.0 ? C(0.0, std::copysign(inf, y))
                   : C(inf, std::copysign(0.0, y));
  }
  if (std::isnan(x) || std::isnan(y))
    return C(std::numeric_limits<double>::quiet_NaN(),
             std::numeric_limits<double>::quiet_NaN());
  if (x == 0.0 && y == 0.0) return C(0.0, y);
  int ex = 0, ey = 0;
  if (x != 0.0) std::frexp(x, &ex);
  if (y != 0.0) std::frexp(y, &ey);
  const int e = (x == 0.0) ? ey : (y == 0.0 ? ex : std::max(ex, ey));
  const int k = e / 2;
  const double xs = std::ldexp(x, -2 * k);
  const double ys = std::ldexp(y, -2 * k);
  const double r = std::hypot(xs, ys);
  if (xs >= 0.0) {
    const double u = std::sqrt(0.5 * (r + xs));
    return C(std::ldexp(u, k), std::ldexp((ys / u) * 0.5, k));
  }
  const double v = std::copysign(std::sqrt(0.5 * (r - xs)), y);
  return C(std::ldexp(std::fabs(ys / v) * 0.5, k), std::ldexp(v, k));
}

// C99 Annex G.6.3.2 complex log: overflow-free and accurate near |z| == 1.
C clog(C z) {
  const double x = z.real(), y = z.imag();
  const double inf = std::numeric_limits<double>::infinity();
  if (std::isinf(x) || std::isinf(y)) return C(inf, std::atan2(y, x));
  const double ax = std::fabs(x), ay = std::fabs(y);
  const double hi = std::max(ax, ay), lo = std::min(ax, ay);
  double re;
  if (hi == 0.0) {
    re = std::log(0.0);
  } else if (hi > 0.5 && hi < 2.0) {
    re = 0.5 * std::log1p((hi - 1.0) * (hi + 1.0) + lo * lo);
  } else {
    const double q = lo / hi;
    re = std::log(hi) + 0.5 * std::log1p(q * q);
  }
  return C(re, std::atan2(y, x));
}

C cpow(C a, C b) {
  if (b.real() == 0.0 && b.imag() == 0.0) return C(1.0, 0.0);
  if (b.real() == 1.0 && b.imag() == 0.0) return a;
  if (a.real() == 0.0 && a.imag() == 0.0 && b.real() > 0.0 && b.imag() == 0.0)
    return C(0.0, 0.0);
  return std::exp(b * clog(a));
}

C ctan(C z) {
  const double sx = std::sin(z.real()), cx = std::cos(z.real());
  const double ty = std::tanh(z.imag());
  return cdiv(C(sx, cx * ty), C(cx, -(sx * ty)));
}

C ctanh(C z) {
  const double tx = std::tanh(z.real());
  const double sy = std::sin(z.imag()), cy = std::cos(z.imag());
  return cdiv(C(tx * cy, sy), C(cy, tx * sy));
}

// Kahan (1987) branch-cut-exact, cancellation-free inverse trig/hyperbolic:
C cacos(C z) {
  const double x = z.real(), y = z.imag();
  const double m = std::max(std::fabs(x), std::fabs(y));
  if (std::isfinite(m) && m > 1e150) {
    const C lg = clog(z);
    return C(std::atan2(std::fabs(y), x), -std::copysign(lg.real() + kLog2, y));
  }
  const C s1 = csqrt(C(1.0 + x, y));
  const C s2 = csqrt(C(1.0 - x, -y));
  return C(2.0 * std::atan2(s2.real(), s1.real()),
           std::asinh(s1.real() * s2.imag() - s1.imag() * s2.real()));
}

C casin(C z) {
  const double x = z.real(), y = z.imag();
  const double m = std::max(std::fabs(x), std::fabs(y));
  if (std::isfinite(m) && m > 1e150) {
    const C lg = clog(z);
    return C(std::atan2(x, std::fabs(y)), std::copysign(lg.real() + kLog2, y));
  }
  const C s1 = csqrt(C(1.0 + x, y));
  const C s2 = csqrt(C(1.0 - x, -y));
  return C(std::atan2(x, s1.real() * s2.real() - s1.imag() * s2.imag()),
           std::asinh(s2.real() * s1.imag() - s2.imag() * s1.real()));
}

C casinh(C z) {
  const C w = casin(C(-z.imag(), z.real()));
  return C(w.imag(), -w.real());
}

C cacosh(C z) {
  const double x = z.real(), y = z.imag();
  const double m = std::max(std::fabs(x), std::fabs(y));
  if (std::isfinite(m) && m > 1e150) {
    const C lg = clog(z);
    return C(lg.real() + kLog2, lg.imag());
  }
  const C s1 = csqrt(C(x + 1.0, y));
  const C s2 = csqrt(C(x - 1.0, y));
  return C(std::asinh(s1.real() * s2.real() + s1.imag() * s2.imag()),
           2.0 * std::atan2(s2.imag(), s1.real()));
}

C catanh(C z) {
  const double x = z.real(), y = z.imag();
  const double m = std::max(std::fabs(x), std::fabs(y));
  if (std::isfinite(m) && m > 1e150)
    return C(cdiv(C(1.0, 0.0), z).real(), std::copysign(kHalfPi, y));
  const double ax = std::fabs(x);
  const double dm = 1.0 - ax;
  const double denom = dm * dm + y * y;
  const double re =
      denom == 0.0 ? std::copysign(std::numeric_limits<double>::infinity(), x)
                   : std::copysign(0.25 * std::log1p(4.0 * ax / denom), x);
  return C(re, 0.5 * std::atan2(2.0 * y, (1.0 - ax) * (1.0 + ax) - y * y));
}

C catan(C z) {
  const C w = catanh(C(-z.imag(), z.real()));
  return C(w.imag(), -w.real());
}

C cproj(C z) {
  if (std::isinf(z.real()) || std::isinf(z.imag()))
    return C(std::numeric_limits<double>::infinity(),
             std::copysign(0.0, z.imag()));
  return z;
}

void accum_holomorphic(C df, C adj_out, KernelCtx& ctx, int re_idx,
                       int im_idx) {
  const C g = std::conj(df) * adj_out;
  if (ctx.in_adj[re_idx].data) ctx.in_adj[re_idx].data[0] += g.real();
  if (ctx.in_adj[im_idx].data) ctx.in_adj[im_idx].data[0] += g.imag();
}

void complex_scalar_fwd(KernelCtx& ctx) {
  const auto op = static_cast<ComplexScalarOp>(ctx.idata[0]);
  const C a(ctx.in[0].data[0], ctx.in[1].data[0]);
  C w(0.0, 0.0);
  switch (op) {
    case ComplexScalarOp::Exp:
      w = std::exp(a);
      break;
    case ComplexScalarOp::Log:
      w = clog(a);
      break;
    case ComplexScalarOp::Log10: {
      const C l = clog(a);
      w = C(l.real() / kLog10, l.imag() / kLog10);
      break;
    }
    case ComplexScalarOp::Sqrt:
      w = csqrt(a);
      break;
    case ComplexScalarOp::Sin:
      w = std::sin(a);
      break;
    case ComplexScalarOp::Cos:
      w = std::cos(a);
      break;
    case ComplexScalarOp::Tan:
      w = ctan(a);
      break;
    case ComplexScalarOp::Sinh:
      w = std::sinh(a);
      break;
    case ComplexScalarOp::Cosh:
      w = std::cosh(a);
      break;
    case ComplexScalarOp::Tanh:
      w = ctanh(a);
      break;
    case ComplexScalarOp::Asin:
      w = casin(a);
      break;
    case ComplexScalarOp::Acos:
      w = cacos(a);
      break;
    case ComplexScalarOp::Atan:
      w = catan(a);
      break;
    case ComplexScalarOp::Asinh:
      w = casinh(a);
      break;
    case ComplexScalarOp::Acosh:
      w = cacosh(a);
      break;
    case ComplexScalarOp::Atanh:
      w = catanh(a);
      break;
    case ComplexScalarOp::Proj:
      w = cproj(a);
      break;
    case ComplexScalarOp::Arg:
      w = C(std::atan2(a.imag(), a.real()), 0.0);
      break;
    case ComplexScalarOp::Div: {
      const C b(ctx.in[2].data[0], ctx.in[3].data[0]);
      w = cdiv(a, b);
      break;
    }
    case ComplexScalarOp::Pow: {
      const C b(ctx.in[2].data[0], ctx.in[3].data[0]);
      w = cpow(a, b);
      break;
    }
  }
  ctx.out.data[0] = w.real();
  ctx.out.data[1] = w.imag();
}

void complex_scalar_bwd(KernelCtx& ctx) {
  const auto op = static_cast<ComplexScalarOp>(ctx.idata[0]);
  const C a(ctx.in[0].data[0], ctx.in[1].data[0]);
  const C w(ctx.out.data[0], ctx.out.data[1]);
  const C adj(ctx.out_adj_vec.data[0], ctx.out_adj_vec.data[1]);
  const bool need_a = ctx.in_adj[0].data || ctx.in_adj[1].data;

  if (op == ComplexScalarOp::Div) {
    const C b(ctx.in[2].data[0], ctx.in[3].data[0]);
    if (need_a) accum_holomorphic(cdiv(C(1.0, 0.0), b), adj, ctx, 0, 1);
    if (ctx.in_adj[2].data || ctx.in_adj[3].data)
      accum_holomorphic(cdiv(-w, b), adj, ctx, 2, 3);
    return;
  }
  if (op == ComplexScalarOp::Pow) {
    const C b(ctx.in[2].data[0], ctx.in[3].data[0]);
    if (need_a) {
      const C da = (b.real() == 0.0 && b.imag() == 0.0)
                       ? C(0.0, 0.0)
                       : b * cpow(a, b - C(1.0, 0.0));
      accum_holomorphic(da, adj, ctx, 0, 1);
    }
    if (ctx.in_adj[2].data || ctx.in_adj[3].data)
      accum_holomorphic(w * clog(a), adj, ctx, 2, 3);
    return;
  }
  if (!need_a) return;
  if (op == ComplexScalarOp::Proj) {
    if (!std::isinf(a.real()) && !std::isinf(a.imag())) {
      if (ctx.in_adj[0].data) ctx.in_adj[0].data[0] += adj.real();
      if (ctx.in_adj[1].data) ctx.in_adj[1].data[0] += adj.imag();
    }
    return;
  }
  if (op == ComplexScalarOp::Arg) {
    accum_holomorphic(cdiv(C(1.0, 0.0), a), C(0.0, adj.real()), ctx, 0, 1);
    return;
  }

  C df(0.0, 0.0);
  switch (op) {
    case ComplexScalarOp::Exp:
      df = w;
      break;
    case ComplexScalarOp::Log:
      df = cdiv(C(1.0, 0.0), a);
      break;
    case ComplexScalarOp::Log10:
      df = cdiv(C(1.0 / kLog10, 0.0), a);
      break;
    case ComplexScalarOp::Sqrt:
      df = cdiv(C(0.5, 0.0), w);
      break;
    case ComplexScalarOp::Sin:
      df = std::cos(a);
      break;
    case ComplexScalarOp::Cos:
      df = -std::sin(a);
      break;
    case ComplexScalarOp::Tan: {
      if (std::fabs(a.imag()) < 300.0) {
        const C c = std::cos(a);
        df = cdiv(C(1.0, 0.0), c) * cdiv(C(1.0, 0.0), c);
      }
      break;
    }
    case ComplexScalarOp::Sinh:
      df = std::cosh(a);
      break;
    case ComplexScalarOp::Cosh:
      df = std::sinh(a);
      break;
    case ComplexScalarOp::Tanh: {
      if (std::fabs(a.real()) < 300.0) {
        const C c = std::cosh(a);
        df = cdiv(C(1.0, 0.0), c) * cdiv(C(1.0, 0.0), c);
      }
      break;
    }
    case ComplexScalarOp::Asin:
      df = cdiv(C(1.0, 0.0), csqrt(C(1.0 + a.real(), a.imag()))) *
           cdiv(C(1.0, 0.0), csqrt(C(1.0 - a.real(), -a.imag())));
      break;
    case ComplexScalarOp::Acos:
      df = -(cdiv(C(1.0, 0.0), csqrt(C(1.0 + a.real(), a.imag()))) *
             cdiv(C(1.0, 0.0), csqrt(C(1.0 - a.real(), -a.imag()))));
      break;
    case ComplexScalarOp::Atan:
      df = cdiv(C(1.0, 0.0), C(1.0 - a.imag(), a.real())) *
           cdiv(C(1.0, 0.0), C(1.0 + a.imag(), -a.real()));
      break;
    case ComplexScalarOp::Asinh:
      df = cdiv(C(1.0, 0.0), csqrt(C(a.real(), a.imag() + 1.0))) *
           cdiv(C(1.0, 0.0), csqrt(C(a.real(), a.imag() - 1.0)));
      break;
    case ComplexScalarOp::Acosh:
      df = cdiv(C(1.0, 0.0), csqrt(C(a.real() + 1.0, a.imag()))) *
           cdiv(C(1.0, 0.0), csqrt(C(a.real() - 1.0, a.imag())));
      break;
    case ComplexScalarOp::Atanh:
      df = cdiv(C(1.0, 0.0), C(1.0 - a.real(), -a.imag())) *
           cdiv(C(1.0, 0.0), C(1.0 + a.real(), a.imag()));
      break;
    default:
      break;
  }
  accum_holomorphic(df, adj, ctx, 0, 1);
}

}  // namespace complex_scalar_detail

void register_complex_scalar_kernel() {
  register_kernel(OP_COMPLEX_SCALAR,
                  Kernel{complex_scalar_detail::complex_scalar_fwd,
                         complex_scalar_detail::complex_scalar_bwd, nullptr});
}

}  // namespace stanli
