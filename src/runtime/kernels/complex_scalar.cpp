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

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kHalfPi = 1.57079632679489661923132169163975144;
constexpr double kQuarterPi = 0.785398163397448309615660845819875721;
constexpr double kThreeQuarterPi = 2.35619449019234492884698253745962716;
constexpr double kLog2 = 0.693147180559945309417232121458176568;
constexpr double kLog10 = 2.30258509299404568401799145468436421;

double max_finite_exp(double a, double b, int* out_exp) {
  int ea = 0, eb = 0;
  if (a != 0.0) std::frexp(a, &ea);
  if (b != 0.0) std::frexp(b, &eb);
  *out_exp = (a == 0.0) ? eb : (b == 0.0 ? ea : std::max(ea, eb));
  return std::max(std::fabs(a), std::fabs(b));
}

// Overflow- and underflow-free complex division (separate numerator/denominator
// frexp/ldexp scaling + exact mixed-scale term fallback + C99 Annex G.5.1).
C cdiv(C num, C den) {
  const double a = num.real(), b = num.imag();
  const double c = den.real(), d = den.imag();
  if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
      !std::isfinite(d) || (c == 0.0 && d == 0.0)) {
    if ((std::isinf(c) || std::isinf(d)) && std::isfinite(a) &&
        std::isfinite(b)) {
      int ea = 0;
      max_finite_exp(a, b, &ea);
      const double as = std::ldexp(a, -ea);
      const double bs = std::ldexp(b, -ea);
      const double cs = std::isinf(c) ? std::copysign(1.0, c) : 0.0;
      const double ds = std::isinf(d) ? std::copysign(1.0, d) : 0.0;
      return C(0.0 * (as * cs + bs * ds), 0.0 * (bs * cs - as * ds));
    }
    if ((std::isinf(a) || std::isinf(b)) && std::isfinite(c) &&
        std::isfinite(d)) {
      int eb = 0;
      max_finite_exp(c, d, &eb);
      const double cs = std::ldexp(c, -eb);
      const double ds = std::ldexp(d, -eb);
      const double as = std::isinf(a) ? std::copysign(1.0, a) : 0.0;
      const double bs = std::isinf(b) ? std::copysign(1.0, b) : 0.0;
      const double inf = std::numeric_limits<double>::infinity();
      return C(inf * (as * cs + bs * ds), inf * (bs * cs - as * ds));
    }
    return num / den;
  }
  if (a == 0.0 && b == 0.0) {
    int eb = 0;
    max_finite_exp(c, d, &eb);
    const double cs = std::ldexp(c, -eb);
    const double ds = std::ldexp(d, -eb);
    return C(a * cs + b * ds, b * cs - a * ds);
  }

  int ea = 0, eb = 0;
  max_finite_exp(a, b, &ea);
  max_finite_exp(c, d, &eb);
  const double as = std::ldexp(a, -ea), bs = std::ldexp(b, -ea);
  const double cs = std::ldexp(c, -eb), ds = std::ldexp(d, -eb);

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
    const double r = ds / cs;
    const double ts = cs + ds * r;
    const bool under = std::fabs(r) < 1e-250;
    const double re = (under && std::fabs(as) < 1e-200)
                          ? quot_term(a, ts, eb) + prod_term(b, d, cs, ts, eb)
                          : std::ldexp((as + bs * r) / ts, ea - eb);
    const double im = (under && std::fabs(bs) < 1e-200)
                          ? quot_term(b, ts, eb) - prod_term(a, d, cs, ts, eb)
                          : std::ldexp((bs - as * r) / ts, ea - eb);
    return C(re, im);
  }
  const double r = cs / ds;
  const double ts = ds + cs * r;
  const bool under = std::fabs(r) < 1e-250;
  const double re = (under && std::fabs(bs) < 1e-200)
                        ? prod_term(a, c, ds, ts, eb) + quot_term(b, ts, eb)
                        : std::ldexp((as * r + bs) / ts, ea - eb);
  const double im = (under && std::fabs(as) < 1e-200)
                        ? prod_term(b, c, ds, ts, eb) - quot_term(a, ts, eb)
                        : std::ldexp((bs * r - as) / ts, ea - eb);
  return C(re, im);
}

// C99 Annex G.6.4.2 + even-exponent frexp/ldexp scaling (handles extremes,
// mixed-scale sqrt(1e308 + 1e-100i), subnormals, signed zeros, and Inf/NaN).
C csqrt(C z) {
  const double x = z.real(), y = z.imag();
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  if (std::isinf(y)) return C(inf, std::copysign(inf, y));
  if (std::isinf(x)) {
    if (std::isnan(y)) return x < 0.0 ? C(qnan, inf) : C(inf, qnan);
    return x < 0.0 ? C(0.0, std::copysign(inf, y))
                   : C(inf, std::copysign(0.0, y));
  }
  if (std::isnan(x) || std::isnan(y)) return C(qnan, qnan);
  if (x == 0.0 && y == 0.0) return C(0.0, y);

  int ex = 0, ey = 0;
  if (x != 0.0) std::frexp(x, &ex);
  if (y != 0.0) std::frexp(y, &ey);
  // When |x| vastly dominates |y|, avoid underflowing y under x's scale.
  if (x != 0.0 && (y == 0.0 || ex - ey > 60)) {
    const int k = ex / 2;
    const double u = std::ldexp(std::sqrt(std::fabs(std::ldexp(x, -2 * k))), k);
    const double v = (y == 0.0) ? y : (y / u) * 0.5;
    if (x >= 0.0) return C(u, v);
    return C(std::fabs(v), std::copysign(u, y));
  }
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

// Compute 2^shift * exp(x) * scale without intermediate overflow or subnormal
// flush (Cody-Waite split of ln(2) preserves full 53-bit accuracy).
double exp_mul(double x, double scale, int shift = 0) {
  if (scale == 0.0 && std::isfinite(x)) return std::copysign(0.0, scale);
  if (!std::isfinite(x) || !std::isfinite(scale))
    return std::ldexp(std::exp(x) * scale, shift);
  if (x > 709.0 && x < 2200.0) {
    constexpr double kLn2Hi = 0.693147180369123816490e+00;
    constexpr double kLn2Lo = 1.90821492927058770002e-10;
    const double kf = std::floor(x / kLog2);
    const double r = (x - kf * kLn2Hi) - kf * kLn2Lo;
    int es = 0;
    const double ms = std::frexp(scale, &es);
    return std::ldexp(std::exp(r) * ms, static_cast<int>(kf) + es + shift);
  }
  return std::ldexp(std::exp(x), shift) * scale;
}

C cexp(C z) {
  const double x = z.real(), y = z.imag();
  if (x > 709.0 && std::isfinite(x) && std::isfinite(y))
    return C(exp_mul(x, std::cos(y)), exp_mul(x, std::sin(y)));
  return std::exp(z);
}

C csinh(C z) {
  const double x = z.real(), y = z.imag();
  if (std::fabs(x) > 709.0 && std::isfinite(x) && std::isfinite(y)) {
    const double ax = std::fabs(x);
    const double sgn = x < 0.0 ? -1.0 : 1.0;
    return C(exp_mul(ax, sgn * std::cos(y), -1), exp_mul(ax, std::sin(y), -1));
  }
  return std::sinh(z);
}

C ccosh(C z) {
  const double x = z.real(), y = z.imag();
  if (std::fabs(x) > 709.0 && std::isfinite(x) && std::isfinite(y)) {
    const double ax = std::fabs(x);
    const double sgn = x < 0.0 ? -1.0 : 1.0;
    return C(exp_mul(ax, std::cos(y), -1), exp_mul(ax, sgn * std::sin(y), -1));
  }
  return std::cosh(z);
}

C csin(C z) {
  const C w = csinh(C(-z.imag(), z.real()));
  return C(w.imag(), -w.real());
}

C ccos(C z) { return ccosh(C(-z.imag(), z.real())); }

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
  if (b.real() == 0.0 && b.imag() == 0.0 &&
      (a.real() != 0.0 || a.imag() != 0.0))
    return C(1.0, 0.0);
  if (b.real() == 1.0 && b.imag() == 0.0) return a;
  if (a.real() == 0.0 && a.imag() == 0.0 && b.real() > 0.0 && b.imag() == 0.0)
    return C(0.0, 0.0);
  return cexp(b * clog(a));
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

// Kahan (1987) + C99 Annex G.6.2 inverse trig/hyperbolic:
C cacos(C z) {
  const double x = z.real(), y = z.imag();
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  if (std::isinf(x) || std::isinf(y)) {
    if (std::isnan(y)) return C(qnan, inf);
    if (std::isnan(x)) return C(qnan, -std::copysign(inf, y));
    if (std::isinf(x) && std::isinf(y))
      return C(x < 0.0 ? kThreeQuarterPi : kQuarterPi, -std::copysign(inf, y));
    if (std::isinf(x)) return C(x < 0.0 ? kPi : 0.0, -std::copysign(inf, y));
    return C(kHalfPi, -std::copysign(inf, y));
  }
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
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  if (std::isinf(x) || std::isinf(y)) {
    if (std::isnan(y)) return C(qnan, inf);
    if (std::isnan(x)) return C(qnan, std::copysign(inf, y));
    if (std::isinf(x) && std::isinf(y))
      return C(std::copysign(kQuarterPi, x), std::copysign(inf, y));
    if (std::isinf(x))
      return C(std::copysign(kHalfPi, x), std::copysign(inf, y));
    return C(std::copysign(0.0, x), std::copysign(inf, y));
  }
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
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  if (std::isinf(x) || std::isinf(y)) {
    if (std::isnan(x) || std::isnan(y)) return C(inf, qnan);
    if (std::isinf(x) && std::isinf(y))
      return C(inf, std::copysign(x < 0.0 ? kThreeQuarterPi : kQuarterPi, y));
    if (std::isinf(x)) return C(inf, std::copysign(x < 0.0 ? kPi : 0.0, y));
    return C(inf, std::copysign(kHalfPi, y));
  }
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
  if (std::isinf(x) || std::isinf(y)) {
    if (std::isnan(y)) return C(std::copysign(0.0, x), y);
    if (std::isnan(x)) return C(0.0, std::copysign(kHalfPi, y));
    return C(std::copysign(0.0, x), std::copysign(kHalfPi, y));
  }
  const double m = std::max(std::fabs(x), std::fabs(y));
  if (std::isfinite(m) && m > 1e150)
    return C(cdiv(C(1.0, 0.0), z).real(), std::copysign(kHalfPi, y));
  const double ax = std::fabs(x);
  const double dm = 1.0 - ax;
  double re;
  if (std::max(std::fabs(dm), std::fabs(y)) < 1e-100) {
    const double h_minus = std::hypot(dm, y);
    re = h_minus == 0.0
             ? std::copysign(std::numeric_limits<double>::infinity(), x)
             : std::copysign(0.5 * (std::log(std::hypot(1.0 + ax, y)) -
                                    std::log(h_minus)),
                             x);
  } else {
    const double denom = dm * dm + y * y;
    re = denom == 0.0
             ? std::copysign(std::numeric_limits<double>::infinity(), x)
             : std::copysign(0.25 * std::log1p(4.0 * ax / denom), x);
  }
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

void add_adj(C g, KernelCtx& ctx, int re_idx, int im_idx) {
  if (ctx.in_adj[re_idx].data) ctx.in_adj[re_idx].data[0] += g.real();
  if (ctx.in_adj[im_idx].data) ctx.in_adj[im_idx].data[0] += g.imag();
}

void accum_holomorphic(C df, C adj_out, KernelCtx& ctx, int re_idx,
                       int im_idx) {
  add_adj(std::conj(df) * adj_out, ctx, re_idx, im_idx);
}

// Overflow- and underflow-free (p * q) / d for complex reverse-mode pullbacks.
C cmul_div_scaled(C p, C q, C d) {
  if (!std::isfinite(p.real()) || !std::isfinite(p.imag()) ||
      !std::isfinite(q.real()) || !std::isfinite(q.imag()) ||
      !std::isfinite(d.real()) || !std::isfinite(d.imag()) ||
      (p.real() == 0.0 && p.imag() == 0.0) ||
      (q.real() == 0.0 && q.imag() == 0.0) ||
      (d.real() == 0.0 && d.imag() == 0.0)) {
    return cdiv(p * q, d);
  }
  int ep = 0, eq = 0, ed = 0;
  max_finite_exp(p.real(), p.imag(), &ep);
  max_finite_exp(q.real(), q.imag(), &eq);
  max_finite_exp(d.real(), d.imag(), &ed);
  const C ps(std::ldexp(p.real(), -ep), std::ldexp(p.imag(), -ep));
  const C qs(std::ldexp(q.real(), -eq), std::ldexp(q.imag(), -eq));
  const C ds(std::ldexp(d.real(), -ed), std::ldexp(d.imag(), -ed));
  const C res = cdiv(ps * qs, ds);
  const int shift = ep + eq - ed;
  return C(std::ldexp(res.real(), shift), std::ldexp(res.imag(), shift));
}

// Seed-scaled pullback for sech^2(u) (shared by tanh(z) with u=z and tan(z)
// with u=-i*z): damps adj BEFORE phase multiplication so |adj| ~ 1.7e308 never
// overflows, and avoids any artificial cutoff past 300.
C sech2_pullback(C u, C adj) {
  const double ax = std::fabs(u.real());
  if (ax <= 20.0) {
    const C c = std::cosh(u);
    return cdiv(cdiv(adj, std::conj(c)), std::conj(c));
  }
  const double y = u.imag();
  const C phase(std::cos(y), u.real() > 0.0 ? std::sin(y) : -std::sin(y));
  if (ax <= 700.0) {
    const double e1 = std::exp(-ax);
    const C denom = C(1.0, 0.0) + (e1 * e1) * (phase * phase);
    const C t1 = cdiv(((2.0 * e1) * adj) * phase, denom);
    return cdiv(((2.0 * e1) * t1) * phase, denom);
  }
  const double eh = std::exp(-0.5 * ax);
  C g = (2.0 * eh) * adj;
  g = (eh * g) * phase;
  g = (2.0 * eh) * g;
  return (eh * g) * phase;
}

void complex_scalar_fwd(KernelCtx& ctx) {
  const auto op = static_cast<ComplexScalarOp>(ctx.idata[0]);
  const C a(ctx.in[0].data[0], ctx.in[1].data[0]);
  C w(0.0, 0.0);
  switch (op) {
    case ComplexScalarOp::Exp:
      w = cexp(a);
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
      w = csin(a);
      break;
    case ComplexScalarOp::Cos:
      w = ccos(a);
      break;
    case ComplexScalarOp::Tan:
      w = ctan(a);
      break;
    case ComplexScalarOp::Sinh:
      w = csinh(a);
      break;
    case ComplexScalarOp::Cosh:
      w = ccosh(a);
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
    const C ga = cdiv(adj, std::conj(b));
    if (need_a) add_adj(ga, ctx, 0, 1);
    if (ctx.in_adj[2].data || ctx.in_adj[3].data) {
      const C direct = -(ga * std::conj(w));
      const bool direct_ok = std::isfinite(direct.real()) &&
                             std::isfinite(direct.imag()) &&
                             ((direct.real() != 0.0 || direct.imag() != 0.0) ||
                              (adj.real() == 0.0 && adj.imag() == 0.0) ||
                              (w.real() == 0.0 && w.imag() == 0.0));
      add_adj(direct_ok ? direct
                        : -cmul_div_scaled(adj, std::conj(w), std::conj(b)),
              ctx, 2, 3);
    }
    return;
  }
  if (op == ComplexScalarOp::Pow) {
    const C b(ctx.in[2].data[0], ctx.in[3].data[0]);
    if (need_a) {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      const bool a_zero = (a.real() == 0.0 && a.imag() == 0.0);
      const C da = (b.real() == 0.0 && b.imag() == 0.0)
                       ? (a_zero ? C(qnan, qnan) : C(0.0, 0.0))
                   : (b.real() == 1.0 && b.imag() == 0.0)
                       ? C(1.0, 0.0)
                       : b * cpow(a, b - C(1.0, 0.0));
      accum_holomorphic(da, adj, ctx, 0, 1);
    }
    if (ctx.in_adj[2].data || ctx.in_adj[3].data) {
      const bool zero_pos_real = (a.real() == 0.0 && a.imag() == 0.0 &&
                                  b.real() > 0.0 && b.imag() == 0.0);
      const C db = zero_pos_real ? C(0.0, 0.0) : w * clog(a);
      accum_holomorphic(db, adj, ctx, 2, 3);
    }
    return;
  }
  if (!need_a) return;
  if (op == ComplexScalarOp::Proj) {
    if (!std::isinf(a.real()) && !std::isinf(a.imag())) add_adj(adj, ctx, 0, 1);
    return;
  }
  if (op == ComplexScalarOp::Arg) {
    add_adj(cdiv(C(0.0, adj.real()), std::conj(a)), ctx, 0, 1);
    return;
  }
  if (op == ComplexScalarOp::Log) {
    add_adj(cdiv(adj, std::conj(a)), ctx, 0, 1);
    return;
  }
  if (op == ComplexScalarOp::Log10) {
    const double am = std::max(std::fabs(adj.real()), std::fabs(adj.imag()));
    add_adj(am > 1e300 ? cdiv(adj / kLog10, std::conj(a))
                       : cdiv(adj, std::conj(a)) / kLog10,
            ctx, 0, 1);
    return;
  }
  if (op == ComplexScalarOp::Sqrt) {
    add_adj(cdiv(adj, 2.0 * std::conj(w)), ctx, 0, 1);
    return;
  }
  if (op == ComplexScalarOp::Tanh) {
    add_adj(sech2_pullback(a, adj), ctx, 0, 1);
    return;
  }
  if (op == ComplexScalarOp::Tan) {
    add_adj(sech2_pullback(C(a.imag(), -a.real()), adj), ctx, 0, 1);
    return;
  }

  C df(0.0, 0.0);
  switch (op) {
    case ComplexScalarOp::Exp:
      df = w;
      break;
    case ComplexScalarOp::Sin:
      df = ccos(a);
      break;
    case ComplexScalarOp::Cos:
      df = -csin(a);
      break;
    case ComplexScalarOp::Sinh:
      df = ccosh(a);
      break;
    case ComplexScalarOp::Cosh:
      df = csinh(a);
      break;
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
