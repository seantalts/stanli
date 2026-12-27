// Pure-double distribution functions (special-function and discrete
// CDF/LCDF/LCCDFs). Elementary continuous CDFs are Stan functions in
// runtime/stdlib, inlined as StanLIR.
//
// Most CDFs run directly in double using stan/math/prim/fun special functions
// (plus gamma_inc_double.hpp and inc_beta_grad.hpp), checking exact scalar vs
// vector diagnostics without "[1]" string rewriting, and handling empty inputs
// in Stan Math's exact check order without placeholder evaluations. The five
// tail CDFs folded in from matrix_tail_cdf (von_mises_{cdf,lcdf,lccdf} and
// neg_binomial_2_{lcdf,lccdf}) keep Stan Math prim headers solely for domain
// and boundary fallback validation.
#include "densities_impl.hpp"

#include <stanli/block_math_prim.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/gamma_inc_double.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/grad_F32.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/grad_reg_lower_inc_gamma.hpp>
#include <stan/math/prim/fun/hypergeometric_3F2.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/log_gamma_q_dgamma.hpp>
#include <stan/math/prim/fun/modified_bessel_first_kind.hpp>
#include <stan/math/prim/fun/owens_t.hpp>
#include <stan/math/prim/fun/pow.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/tgamma.hpp>
#include <stan/math/prim/prob/neg_binomial_2_lccdf.hpp>
#include <stan/math/prim/prob/neg_binomial_2_lcdf.hpp>
#include <stan/math/prim/prob/neg_binomial_lccdf.hpp>
#include <stan/math/prim/prob/normal_cdf.hpp>

#include "inc_beta_grad.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace stanli {
namespace dens {
namespace {

enum class CdfMode { kCdf, kLcdf, kLccdf };

constexpr double empty_val(CdfMode m) noexcept {
  return m == CdfMode::kCdf ? 1.0 : 0.0;
}

constexpr double zero_prob_val(CdfMode m) noexcept {
  return m == CdfMode::kCdf ? 0.0 : stan::math::NEGATIVE_INFTY;
}

constexpr double one_prob_val(CdfMode m) noexcept {
  return m == CdfMode::kCdf ? 1.0 : 0.0;
}

#if defined(__GNUC__) || defined(__clang__)
#define STANLI_CDF_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define STANLI_CDF_ALWAYS_INLINE __forceinline
#else
#define STANLI_CDF_ALWAYS_INLINE inline
#endif

inline void ensure_not_elementwise(const KernelCtx& ctx) {
  if (density_mode(ctx).elementwise)
    throw std::runtime_error("cdf: elementwise variant not implemented");
}

// Compute broadcast target length and validate consistency matching Stan Math.
// Passes scalar double / int when length == 1 && is_scalar so Stan Math omits
// "[1]" in diagnostics automatically.
struct RealSpan {
  const double* data = nullptr;
  int64_t len = 0;

  double at(int64_t i) const noexcept { return data[len == 1 ? 0 : i]; }
  bool is_scalar() const noexcept { return len == 1; }
};

struct IntSpan {
  const int* data = nullptr;
  int64_t len = 0;
  bool scalar = true;

  int at(int64_t i) const noexcept { return data[len == 1 ? 0 : i]; }
  bool is_scalar() const noexcept { return scalar && len == 1; }
};

inline RealSpan real_span(const KernelCtx& ctx, int k) noexcept {
  return {ctx.in[k].data, ctx.in[k].len};
}

inline IntSpan int_span_single(const KernelCtx& ctx) noexcept {
  return {ctx.idata, ctx.n_idata, ctx.n_idata == 1};
}

template <typename CheckFn>
STANLI_CDF_ALWAYS_INLINE void with_real_check(const RealSpan& s,
                                              CheckFn&& check) {
  if (s.is_scalar())
    check(s.data[0]);
  else
    check(Eigen::Map<const Eigen::VectorXd>(s.data, s.len));
}

STANLI_BLOCK_NOINLINE void chk_pos_finite_slow(const char* fn, const char* name,
                                               const RealSpan& s) {
  with_real_check(s, [&](const auto& v) {
    stanli::checks::check_positive_finite(fn, name, v);
  });
}

inline void chk_pos_finite(const char* fn, const char* name,
                           const RealSpan& s) {
  if (s.is_scalar() && s.data[0] > 0.0 && std::isfinite(s.data[0])) return;
  chk_pos_finite_slow(fn, name, s);
}

STANLI_BLOCK_NOINLINE void chk_nonneg_slow(const char* fn, const char* name,
                                           const RealSpan& s) {
  with_real_check(s, [&](const auto& v) {
    stanli::checks::check_nonnegative(fn, name, v);
  });
}

inline void chk_nonneg(const char* fn, const char* name, const RealSpan& s) {
  if (s.is_scalar() && s.data[0] >= 0.0) return;
  chk_nonneg_slow(fn, name, s);
}

STANLI_BLOCK_NOINLINE void chk_nonneg_int_slow(const char* fn, const char* name,
                                               const IntSpan& s) {
  if (s.is_scalar())
    stanli::checks::check_nonnegative(fn, name, s.data[0]);
  else
    stanli::checks::check_nonnegative(
        fn, name, Eigen::Map<const Eigen::VectorXi>(s.data, s.len));
}

inline void chk_nonneg_int(const char* fn, const char* name, const IntSpan& s) {
  if (s.is_scalar() && s.data[0] >= 0) return;
  chk_nonneg_int_slow(fn, name, s);
}

STANLI_BLOCK_NOINLINE void chk_pos_slow(const char* fn, const char* name,
                                        const RealSpan& s) {
  with_real_check(
      s, [&](const auto& v) { stanli::checks::check_positive(fn, name, v); });
}

inline void chk_pos(const char* fn, const char* name, const RealSpan& s) {
  if (s.is_scalar() && s.data[0] > 0.0) return;
  chk_pos_slow(fn, name, s);
}

STANLI_BLOCK_NOINLINE void chk_less_slow(const char* fn, const char* name,
                                         const RealSpan& s, double hi) {
  with_real_check(
      s, [&](const auto& v) { stanli::checks::check_less(fn, name, v, hi); });
}

inline void chk_less(const char* fn, const char* name, const RealSpan& s,
                     double hi) {
  if (s.is_scalar() && s.data[0] < hi) return;
  chk_less_slow(fn, name, s, hi);
}

STANLI_BLOCK_NOINLINE void chk_bounded_slow(const char* fn, const char* name,
                                            const RealSpan& s, double lo,
                                            double hi) {
  with_real_check(s, [&](const auto& v) {
    stanli::checks::check_bounded(fn, name, v, lo, hi);
  });
}

inline void chk_bounded(const char* fn, const char* name, const RealSpan& s,
                        double lo, double hi) {
  if (s.is_scalar() && s.data[0] >= lo && s.data[0] <= hi) return;
  chk_bounded_slow(fn, name, s, lo, hi);
}

STANLI_BLOCK_NOINLINE void chk_finite_slow(const char* fn, const char* name,
                                           const RealSpan& s) {
  with_real_check(
      s, [&](const auto& v) { stanli::checks::check_finite(fn, name, v); });
}

inline void chk_finite(const char* fn, const char* name, const RealSpan& s) {
  if (s.is_scalar() && std::isfinite(s.data[0])) return;
  chk_finite_slow(fn, name, s);
}

STANLI_BLOCK_NOINLINE void chk_not_nan_slow(const char* fn, const char* name,
                                            const RealSpan& s) {
  with_real_check(
      s, [&](const auto& v) { stanli::checks::check_not_nan(fn, name, v); });
}

inline void chk_not_nan(const char* fn, const char* name, const RealSpan& s) {
  if (s.is_scalar() && !std::isnan(s.data[0])) return;
  chk_not_nan_slow(fn, name, s);
}

STANLI_BLOCK_NOINLINE void chk_not_nan_int_slow(const char* fn,
                                                const char* name,
                                                const IntSpan& s) {
  if (s.is_scalar())
    stanli::checks::check_not_nan(fn, name, s.data[0]);
  else
    stanli::checks::check_not_nan(
        fn, name, Eigen::Map<const Eigen::VectorXi>(s.data, s.len));
}

inline void chk_not_nan_int(const char* fn, const char* name,
                            const IntSpan& s) {
  if (s.is_scalar()) return;
  chk_not_nan_int_slow(fn, name, s);
}

template <typename F>
STANLI_CDF_ALWAYS_INLINE decltype(auto) with_size_arg(const RealSpan& s,
                                                      F&& f) {
  if (s.is_scalar()) return f(s.data[0]);
  return f(Eigen::Map<const Eigen::VectorXd>(s.data, s.len));
}

template <typename F>
STANLI_CDF_ALWAYS_INLINE decltype(auto) with_size_arg(const IntSpan& s, F&& f) {
  if (s.is_scalar()) return f(s.data[0]);
  return f(Eigen::Map<const Eigen::VectorXi>(s.data, s.len));
}

template <typename A1, typename A2>
STANLI_BLOCK_NOINLINE void chk_sizes_slow(const char* fn, const char* n1,
                                          const A1& a1, const char* n2,
                                          const A2& a2) {
  with_size_arg(a1, [&](const auto& v1) {
    with_size_arg(a2, [&](const auto& v2) {
      stanli::checks::check_consistent_sizes(fn, n1, v1, n2, v2);
    });
  });
}

template <typename A1, typename A2>
inline void chk_sizes(const char* fn, const char* n1, const A1& a1,
                      const char* n2, const A2& a2) {
  if (a1.is_scalar() && a2.is_scalar()) return;
  chk_sizes_slow(fn, n1, a1, n2, a2);
}

template <typename A1, typename A2, typename A3>
STANLI_BLOCK_NOINLINE void chk_sizes_slow(const char* fn, const char* n1,
                                          const A1& a1, const char* n2,
                                          const A2& a2, const char* n3,
                                          const A3& a3) {
  with_size_arg(a1, [&](const auto& v1) {
    with_size_arg(a2, [&](const auto& v2) {
      with_size_arg(a3, [&](const auto& v3) {
        stanli::checks::check_consistent_sizes(fn, n1, v1, n2, v2, n3, v3);
      });
    });
  });
}

template <typename A1, typename A2, typename A3>
inline void chk_sizes(const char* fn, const char* n1, const A1& a1,
                      const char* n2, const A2& a2, const char* n3,
                      const A3& a3) {
  if (a1.is_scalar() && a2.is_scalar() && a3.is_scalar()) return;
  chk_sizes_slow(fn, n1, a1, n2, a2, n3, a3);
}

template <typename A1, typename A2, typename A3, typename A4>
STANLI_BLOCK_NOINLINE void chk_sizes_slow(const char* fn, const char* n1,
                                          const A1& a1, const char* n2,
                                          const A2& a2, const char* n3,
                                          const A3& a3, const char* n4,
                                          const A4& a4) {
  with_size_arg(a1, [&](const auto& v1) {
    with_size_arg(a2, [&](const auto& v2) {
      with_size_arg(a3, [&](const auto& v3) {
        with_size_arg(a4, [&](const auto& v4) {
          stanli::checks::check_consistent_sizes(fn, n1, v1, n2, v2, n3, v3, n4,
                                                 v4);
        });
      });
    });
  });
}

template <typename A1, typename A2, typename A3, typename A4>
inline void chk_sizes(const char* fn, const char* n1, const A1& a1,
                      const char* n2, const A2& a2, const char* n3,
                      const A3& a3, const char* n4, const A4& a4) {
  if (a1.is_scalar() && a2.is_scalar() && a3.is_scalar() && a4.is_scalar())
    return;
  chk_sizes_slow(fn, n1, a1, n2, a2, n3, a3, n4, a4);
}

bool any_empty(std::initializer_list<int64_t> lens) noexcept {
  for (int64_t n : lens)
    if (n == 0) return true;
  return false;
}

int64_t max_len(std::initializer_list<int64_t> lens) noexcept {
  int64_t m = 0;
  for (int64_t n : lens)
    if (n > m) m = n;
  return m;
}

// Direct scratch writer for pure-double CDF kernels: writes partials into
// ctx.scratch in operand slot order and sets *connected. Scalar operands
// accumulate in a local register with zero temporary allocation.
template <int NArgs>
struct CdfOut {
  KernelCtx& ctx;
  double* base[NArgs]{};
  int64_t len[NArgs]{};
  bool act[NArgs]{};
  double* connected = nullptr;
  double scalar_acc[NArgs]{};
  bool need_grad = false;

  inline explicit CdfOut(KernelCtx& c) : ctx(c) {
    const DensityMode mode = density_mode(c);
    need_grad = !values_only(c) && c.scratch != nullptr;
    int64_t off = 0;
    for (int k = 0; k < NArgs; ++k) {
      len[k] = c.in[k].len;
      base[k] = c.scratch ? (c.scratch + off) : nullptr;
      act[k] = need_grad && mode.is_active(k) && len[k] > 0;
      if (act[k] && len[k] > 1) std::fill_n(base[k], len[k], 0.0);
      off += len[k];
    }
    connected = c.scratch ? (c.scratch + off) : nullptr;
  }

  void add(int k, int64_t i, double g) noexcept {
    if (!act[k]) return;
    if (len[k] == 1)
      scalar_acc[k] += g;
    else
      base[k][i] += g;
  }

  void finish_empty(double val) noexcept {
    ctx.out.data[0] = val;
    if (connected) *connected = 0.0;
  }

  void finish_zero_grads(double val) noexcept {
    for (int k = 0; k < NArgs; ++k) {
      if (act[k]) {
        if (len[k] == 1)
          base[k][0] = 0.0;
        else
          std::fill_n(base[k], len[k], 0.0);
      }
    }
    ctx.out.data[0] = val;
    if (connected) *connected = 1.0;
  }

  inline void finish(double val, double scale_partials = 1.0,
                     bool apply_scale = false) noexcept {
    for (int k = 0; k < NArgs; ++k) {
      if (!act[k]) continue;
      if (len[k] == 1) {
        base[k][0] =
            apply_scale ? scalar_acc[k] * scale_partials : scalar_acc[k];
      } else if (apply_scale) {
        for (int64_t i = 0; i < len[k]; ++i) base[k][i] *= scale_partials;
      }
    }
    ctx.out.data[0] = val;
    if (connected) *connected = 1.0;
  }
};

// Shared helper for inc_beta gradient with Stan Math fallback when
// log_inc_beta_grad returns false or d_x is non-finite.
inline void inc_beta_log_partials(double a, double b, double x, bool comp,
                                  double I, double P, bool need_x, bool need_a,
                                  bool need_b, double& d_x, double& d_a,
                                  double& d_b) {
  const double sign = comp ? -1.0 : 1.0;
  auto density_over_P = [&] {
    return sign * stan::math::pow(1.0 - x, b - 1.0) *
           stan::math::pow(x, a - 1.0) * stan::math::inv(P) /
           stan::math::beta(a, b);
  };
  d_x = 0.0;
  d_a = 0.0;
  d_b = 0.0;
  if (P > 0.0 && log_inc_beta_grad(a, b, x, comp, I, d_x, d_a, d_b)) {
    if (need_x && !std::isfinite(d_x)) d_x = density_over_P();
    return;
  }
  const double betafunc = stan::math::beta(a, b);
  const double inv_P = stan::math::inv(P);
  if (need_x) d_x = density_over_P();
  if (need_a || need_b) {
    double g1 = 0.0, g2 = 0.0;
    stan::math::grad_reg_inc_beta(g1, g2, a, b, x, stan::math::digamma(a),
                                  stan::math::digamma(b),
                                  stan::math::digamma(a + b), betafunc);
    d_a = sign * g1 * inv_P;
    d_b = sign * g2 * inv_P;
  }
}

// ---------------------------------------------------------------------------
// bernoulli_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void bernoulli_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf
          ? "bernoulli_cdf"
          : (M == CdfMode::kLcdf ? "bernoulli_lcdf" : "bernoulli_lccdf");
  const IntSpan n = int_span_single(ctx);
  const RealSpan th = real_span(ctx, 0);
  chk_sizes(fn, "Random variable", n, "Probability parameter", th);
  chk_bounded(fn, "Probability parameter", th, 0.0, 1.0);
  CdfOut<1> out(ctx);
  if (any_empty({n.len, th.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  for (int64_t i = 0; i < n.len; ++i) {
    if (n.data[i] < 0) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? 0.0 : zero_prob_val(M));
      return;
    }
  }
  if constexpr (M == CdfMode::kLccdf) {
    for (int64_t i = 0; i < n.len; ++i) {
      if (n.data[i] >= 1) {
        out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
        return;
      }
    }
    const double mult = th.len == n.len ? 1.0 : static_cast<double>(n.len);
    double sum_log = 0.0;
    for (int64_t i = 0; i < th.len; ++i) {
      sum_log += std::log(th.data[i]);
      out.add(0, i, stan::math::inv(th.data[i]) * mult);
    }
    out.finish(sum_log * mult);
    return;
  }
  const int64_t N = max_len({n.len, th.len});
  double P = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    if (n.at(i) == 0) {
      const double t = th.at(i);
      const double lm = (t == 1.0) ? 0.0 : stan::math::log1m(t);
      P += lm;
      if constexpr (M == CdfMode::kLcdf) out.add(0, i, -std::exp(-lm));
    }
  }
  if constexpr (M == CdfMode::kCdf) {
    const double exp_P = std::exp(P);
    for (int64_t i = 0; i < N; ++i) {
      if (n.at(i) == 0) {
        const double t = th.at(i);
        const double lm = (t == 1.0) ? 0.0 : stan::math::log1m(t);
        out.add(0, i, -std::exp(P - lm));
      }
    }
    out.finish(exp_P);
  } else {
    out.finish(P);
  }
}

// ---------------------------------------------------------------------------
// beta_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void beta_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf ? "beta_cdf"
                         : (M == CdfMode::kLcdf ? "beta_lcdf" : "beta_lccdf");
  const RealSpan y = real_span(ctx, 0);
  const RealSpan a = real_span(ctx, 1);
  const RealSpan b = real_span(ctx, 2);
  chk_sizes(fn, "Random variable", y, "First shape parameter", a,
            "Second shape parameter", b);
  CdfOut<3> out(ctx);
  if (any_empty({y.len, a.len, b.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  chk_pos_finite(fn, "First shape parameter", a);
  chk_pos_finite(fn, "Second shape parameter", b);
  chk_bounded(fn, "Random variable", y, 0.0, 1.0);
  if constexpr (M == CdfMode::kCdf) {
    for (int64_t i = 0; i < y.len; ++i) {
      if (y.data[i] <= 0.0) {
        out.finish_zero_grads(0.0);
        return;
      }
    }
  }
  constexpr bool comp = (M == CdfMode::kLccdf);
  const int64_t N = max_len({y.len, a.len, b.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i);
    if constexpr (M == CdfMode::kCdf) {
      if (yd >= 1.0) continue;
    }
    const double ad = a.at(i), bd = b.at(i);
    const double I = stan::math::inc_beta(ad, bd, yd);
    const double Pn = comp ? 1.0 - I : I;
    if constexpr (M == CdfMode::kCdf)
      acc *= Pn;
    else
      acc += std::log(Pn);
    if (out.act[0] || out.act[1] || out.act[2]) {
      double dy = 0.0, da = 0.0, db = 0.0;
      inc_beta_log_partials(ad, bd, yd, comp, I, Pn, out.act[0], out.act[1],
                            out.act[2], dy, da, db);
      out.add(0, i, dy);
      out.add(1, i, da);
      out.add(2, i, db);
    }
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

// ---------------------------------------------------------------------------
// beta_proportion_{lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void beta_proportion_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kLcdf ? "beta_proportion_lcdf" : "beta_proportion_lccdf";
  const RealSpan y = real_span(ctx, 0);
  const RealSpan mu = real_span(ctx, 1);
  const RealSpan kap = real_span(ctx, 2);
  chk_sizes(fn, "Random variable", y, "Location parameter", mu,
            "Precision parameter", kap);
  CdfOut<3> out(ctx);
  if (any_empty({y.len, mu.len, kap.len})) {
    out.finish_empty(0.0);
    return;
  }
  chk_pos(fn, "Location parameter", mu);
  chk_less(fn, "Location parameter", mu, 1.0);
  chk_pos_finite(fn, "Precision parameter", kap);
  chk_bounded(fn, "Random variable", y, 0.0, 1.0);
  constexpr double sign = (M == CdfMode::kLccdf) ? -1.0 : 1.0;
  const int64_t N = max_len({y.len, mu.len, kap.len});
  double log_p = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i), md = mu.at(i), kd = kap.at(i);
    const double mk = md * kd, kmk = kd - mk;
    const double I = stan::math::inc_beta(mk, kmk, yd);
    const double Pn = (M == CdfMode::kLccdf) ? 1.0 - I : I;
    log_p += std::log(Pn);
    if (out.act[0] || out.act[1] || out.act[2]) {
      const double bf = stan::math::beta(mk, kmk);
      const double inv_Pn = stan::math::inv(Pn);
      if (out.act[0])
        out.add(0, i,
                sign * stan::math::pow(1.0 - yd, kmk - 1.0) *
                    stan::math::pow(yd, mk - 1.0) * inv_Pn / bf);
      if (out.act[1] || out.act[2]) {
        double g1 = 0.0, g2 = 0.0;
        stan::math::grad_reg_inc_beta(
            g1, g2, mk, kmk, yd, stan::math::digamma(mk),
            stan::math::digamma(kmk), stan::math::digamma(kd), bf);
        out.add(1, i, sign * kd * (g1 - g2) * inv_Pn);
        out.add(2, i, sign * (g1 * md + g2 * (1.0 - md)) * inv_Pn);
      }
    }
  }
  out.finish(log_p);
}

// ---------------------------------------------------------------------------
// beta_binomial_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void beta_binomial_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf ? "beta_binomial_cdf"
                         : (M == CdfMode::kLcdf ? "beta_binomial_lcdf"
                                                : "beta_binomial_lccdf");
  const IntGroups g = int_groups(ctx.idata, ctx.n_idata, 2);
  const IntSpan n{g.group[0].values, g.group[0].count, g.group[0].scalar};
  const IntSpan Ntrials{g.group[1].values, g.group[1].count, g.group[1].scalar};
  const RealSpan a = real_span(ctx, 0);
  const RealSpan b = real_span(ctx, 1);
  chk_sizes(fn, "Successes variable", n, "Population size parameter", Ntrials,
            "First prior sample size parameter", a,
            "Second prior sample size parameter", b);
  CdfOut<2> out(ctx);
  if (any_empty({n.len, Ntrials.len, a.len, b.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  chk_nonneg_int(fn, "Population size parameter", Ntrials);
  chk_pos_finite(fn, "First prior sample size parameter", a);
  chk_pos_finite(fn, "Second prior sample size parameter", b);
  for (int64_t i = 0; i < n.len; ++i) {
    if (n.data[i] < 0) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? 0.0 : zero_prob_val(M));
      return;
    }
  }
  const int64_t N = max_len({n.len, Ntrials.len, a.len, b.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    if (n.at(i) >= Ntrials.at(i)) {
      if constexpr (M == CdfMode::kLccdf) {
        out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
        return;
      }
      continue;
    }
    const double nd = n.at(i), Nd = Ntrials.at(i);
    const double ad = a.at(i), bd = b.at(i);
    const double Nm = Nd - nd;
    const double mu = ad + nd + 1.0;
    const double nu = bd + Nm - 1.0;
    const double F = stan::math::hypergeometric_3F2({1.0, mu, 1.0 - Nm},
                                                    {nd + 2.0, 1.0 - nu}, 1.0);
    double C = stan::math::lbeta(nu, mu) - stan::math::lbeta(ad, bd) -
               stan::math::lbeta(Nm, nd + 2.0);
    C = F * std::exp(C) / (Nd + 1.0);
    const double Pi = (M == CdfMode::kLccdf) ? C : (1.0 - C);
    if constexpr (M == CdfMode::kCdf)
      acc *= Pi;
    else
      acc += std::log(Pi);
    if (out.act[0] || out.act[1]) {
      const double dd =
          stan::math::digamma(ad + bd) - stan::math::digamma(mu + nu);
      double dF[6]{};
      stan::math::grad_F32(dF, 1.0, mu, 1.0 - Nm, nd + 2.0, 1.0 - nu, 1.0);
      const double da_term =
          stan::math::digamma(mu) - stan::math::digamma(ad) + dd + dF[1] / F;
      const double db_term =
          stan::math::digamma(nu) - stan::math::digamma(bd) + dd - dF[4] / F;
      if constexpr (M == CdfMode::kLccdf) {
        out.add(0, i, da_term);
        out.add(1, i, db_term);
      } else {
        out.add(0, i, -C * da_term / Pi);
        out.add(1, i, -C * db_term / Pi);
      }
    }
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

// ---------------------------------------------------------------------------
// beta_neg_binomial_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void beta_neg_binomial_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf ? "beta_neg_binomial_cdf"
                         : (M == CdfMode::kLcdf ? "beta_neg_binomial_lcdf"
                                                : "beta_neg_binomial_lccdf");
  const IntSpan n = int_span_single(ctx);
  const RealSpan r = real_span(ctx, 0);
  const RealSpan a = real_span(ctx, 1);
  const RealSpan b = real_span(ctx, 2);
  chk_sizes(fn, "Failures variable", n, "Number of successes parameter", r,
            "Prior success parameter", a, "Prior failure parameter", b);
  CdfOut<3> out(ctx);
  if (any_empty({n.len, r.len, a.len, b.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  chk_pos_finite(fn, "Number of successes parameter", r);
  chk_pos_finite(fn, "Prior success parameter", a);
  chk_pos_finite(fn, "Prior failure parameter", b);
  for (int64_t i = 0; i < n.len; ++i) {
    if (n.data[i] < 0) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? 0.0 : zero_prob_val(M));
      return;
    }
  }
  const int64_t N = max_len({n.len, r.len, a.len, b.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    if (n.at(i) == std::numeric_limits<int>::max()) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? stan::math::NEGATIVE_INFTY
                                                 : one_prob_val(M));
      return;
    }
    const double nd = n.at(i), rd = r.at(i), ad = a.at(i), bd = b.at(i);
    const double bpn = bd + nd, rpn = rd + nd, apr = ad + rd;
    const double F = stan::math::hypergeometric_3F2(
        {1.0, bpn + 1.0, rpn + 1.0}, {nd + 2.0, apr + bpn + 1.0}, 1.0);
    const double C = stan::math::lgamma(rpn + 1.0) +
                     stan::math::lbeta(apr, bpn + 1.0) -
                     stan::math::lgamma(rd) - stan::math::lbeta(ad, bd) -
                     stan::math::lgamma(nd + 2.0);
    const double ccdf = std::exp(C + std::log(F));
    if constexpr (M == CdfMode::kCdf)
      acc *= (1.0 - ccdf);
    else if constexpr (M == CdfMode::kLcdf)
      acc += stan::math::log1m(std::exp(C) * F);
    else
      acc += C + std::log(F);
    if (out.act[0] || out.act[1] || out.act[2]) {
      const double cr = (M == CdfMode::kLccdf) ? 1.0 : (-ccdf / (1.0 - ccdf));
      const double d_all = stan::math::digamma(apr + bpn + 1.0);
      double dF[6]{};
      stan::math::grad_F32<false, true, true, false, true, false>(
          dF, 1.0, bpn + 1.0, rpn + 1.0, nd + 2.0, apr + bpn + 1.0, 1.0, 1e-8,
          static_cast<int>(1e8));
      const double d_ra = stan::math::digamma(apr);
      const double d_ab = stan::math::digamma(ad + bd);
      out.add(0, i,
              (stan::math::digamma(rpn + 1.0) + (d_ra - d_all) +
               (dF[2] + dF[4]) / F - stan::math::digamma(rd)) *
                  cr);
      out.add(1, i,
              (d_ra - d_all + dF[4] / F - stan::math::digamma(ad) + d_ab) * cr);
      out.add(2, i,
              (stan::math::digamma(bpn + 1.0) - d_all + (dF[1] + dF[4]) / F -
               (stan::math::digamma(bd) - d_ab)) *
                  cr);
    }
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

// ---------------------------------------------------------------------------
// binomial_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void binomial_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf
          ? "binomial_cdf"
          : (M == CdfMode::kLcdf ? "binomial_lcdf" : "binomial_lccdf");
  const IntGroups g = int_groups(ctx.idata, ctx.n_idata, 2);
  const IntSpan n{g.group[0].values, g.group[0].count, g.group[0].scalar};
  const IntSpan Ntrials{g.group[1].values, g.group[1].count, g.group[1].scalar};
  const RealSpan th = real_span(ctx, 0);
  chk_sizes(fn, "Successes variable", n, "Population size parameter", Ntrials,
            "Probability parameter", th);
  chk_nonneg_int(fn, "Population size parameter", Ntrials);
  chk_bounded(fn, "Probability parameter", th, 0.0, 1.0);
  CdfOut<1> out(ctx);
  if (any_empty({n.len, Ntrials.len, th.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  for (int64_t i = 0; i < n.len; ++i) {
    if (n.data[i] < 0) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? 0.0 : zero_prob_val(M));
      return;
    }
  }
  const int64_t N = max_len({n.len, Ntrials.len, th.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double nd = n.at(i), Nd = Ntrials.at(i);
    if (nd >= Nd) {
      if constexpr (M == CdfMode::kLccdf) {
        out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
        return;
      }
      continue;
    }
    const double td = th.at(i);
    const double Pi = (M == CdfMode::kLccdf)
                          ? stan::math::inc_beta(nd + 1.0, Nd - nd, td)
                          : stan::math::inc_beta(Nd - nd, nd + 1.0, 1.0 - td);
    if constexpr (M == CdfMode::kCdf)
      acc *= Pi;
    else
      acc += std::log(Pi);
    if (out.act[0]) {
      const double denom = stan::math::beta(Nd - nd, nd + 1.0) * Pi;
      const double g = stan::math::pow(td, nd) *
                       stan::math::pow(1.0 - td, Nd - nd - 1.0) / denom;
      out.add(0, i, (M == CdfMode::kLccdf) ? g : -g);
    }
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

// ---------------------------------------------------------------------------
// Shared out-of-line Stan Math cold helpers for gamma/chi-square/poisson CDFs
// ---------------------------------------------------------------------------
STANLI_BLOCK_NOINLINE double gamma_p_cold(double a, double z) {
  return stan::math::gamma_p(a, z);
}

STANLI_BLOCK_NOINLINE double gamma_q_cold(double a, double z) {
  return stan::math::gamma_q(a, z);
}

STANLI_BLOCK_NOINLINE double grad_reg_inc_gamma_cold(double a, double z) {
  return stan::math::grad_reg_inc_gamma(a, z, stan::math::tgamma(a),
                                        stan::math::digamma(a));
}

STANLI_BLOCK_NOINLINE double grad_reg_lower_inc_gamma_cold(double a, double z) {
  return stan::math::grad_reg_lower_inc_gamma(a, z);
}

// ---------------------------------------------------------------------------
// chi_square_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void chi_square_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf
          ? "chi_square_cdf"
          : (M == CdfMode::kLcdf ? "chi_square_lcdf" : "chi_square_lccdf");
  const RealSpan y = real_span(ctx, 0);
  const RealSpan nu = real_span(ctx, 1);
  chk_sizes(fn, "Random variable", y, "Degrees of freedom parameter", nu);
  chk_not_nan(fn, "Random variable", y);
  chk_nonneg(fn, "Random variable", y);
  chk_pos_finite(fn, "Degrees of freedom parameter", nu);
  CdfOut<2> out(ctx);
  if (any_empty({y.len, nu.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  if constexpr (M != CdfMode::kLccdf) {
    for (int64_t i = 0; i < y.len; ++i) {
      if (y.data[i] == 0.0) {
        out.finish_zero_grads(zero_prob_val(M));
        return;
      }
    }
  }
  const int64_t N = max_len({y.len, nu.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i);
    if constexpr (M == CdfMode::kLccdf) {
      if (yd == 0.0) continue;
      if (yd == stan::math::INFTY) {
        out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
        return;
      }
    } else {
      if (yd == stan::math::INFTY) continue;
    }
    const double a = 0.5 * nu.at(i), z = 0.5 * yd;
    const double Pn =
        (M == CdfMode::kLccdf) ? gamma_q_cold(a, z) : gamma_p_cold(a, z);
    if constexpr (M == CdfMode::kCdf)
      acc *= Pn;
    else
      acc += std::log(Pn);
    constexpr double sign = (M == CdfMode::kLccdf) ? -1.0 : 1.0;
    if (out.act[0])
      out.add(0, i,
              sign * 0.5 * std::exp(-z) * stan::math::pow(z, a - 1.0) /
                  stan::math::tgamma(a) / Pn);
    if (out.act[1])
      out.add(1, i, -sign * 0.5 * grad_reg_inc_gamma_cold(a, z) / Pn);
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

// ---------------------------------------------------------------------------
// gamma_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------

STANLI_BLOCK_NOINLINE void gamma_log_pdf_grads(bool comp, double ad, double bd,
                                               double yd, double z,
                                               double log_prob, double& dy,
                                               double& db) {
  if (!comp) {
    const double d = std::exp(-z + (ad - 1.0) * (std::log(bd) + std::log(yd)) -
                              stan::math::lgamma(ad) - log_prob);
    dy = bd * d;
    db = yd * d;
    return;
  }
  const double ly = std::log(yd);
  const double log_pdf =
      ad * std::log(bd) - stan::math::lgamma(ad) + std::fma(ad, ly, -ly) - z;
  const double haz = std::exp(log_pdf - log_prob);
  dy = -haz;
  db = -(yd / bd) * haz;
}

STANLI_BLOCK_NOINLINE std::optional<std::pair<double, double>> eval_q_cf_double(
    double a, double z, bool need_a) {
  if (need_a) {
    const auto res = stan::math::log_gamma_q_dgamma(a, z);
    if (std::isfinite(res.first)) return res;
    return std::nullopt;
  }
  const double lq = stan::math::internal::log_q_gamma_cf(a, z);
  if (std::isfinite(lq)) return std::pair<double, double>{lq, 0.0};
  return std::nullopt;
}

STANLI_BLOCK_NOINLINE std::optional<std::pair<double, double>>
eval_q_log1m_double(double a, double z, bool need_a) {
  const double lq = stan::math::log1m(gamma_p_cold(a, z));
  if (!std::isfinite(lq)) return std::nullopt;
  const double da =
      need_a ? (-grad_reg_lower_inc_gamma_cold(a, z) / std::exp(lq)) : 0.0;
  return std::pair<double, double>{lq, da};
}

STANLI_BLOCK_NOINLINE void gamma_lcdf_cold_fallback(double ad, double bd,
                                                    double yd, double z,
                                                    bool need_yb, bool need_a,
                                                    double& lp, double& dy,
                                                    double& db, double& da) {
  const double Pn_fb = gamma_p_cold(ad, z);
  lp = std::log(Pn_fb);
  if (need_yb) gamma_log_pdf_grads(false, ad, bd, yd, z, lp, dy, db);
  if (need_a) da = grad_reg_lower_inc_gamma_cold(ad, z) / Pn_fb;
}

STANLI_BLOCK_NOINLINE bool gamma_lccdf_cold_fallback(double ad, double bd,
                                                     double yd, double z,
                                                     bool need_yb, bool need_a,
                                                     double& lq, double& dy,
                                                     double& db, double& da) {
  std::optional<std::pair<double, double>> res;
  if (z > ad + 1.0) {
    res = eval_q_cf_double(ad, z, need_a);
  } else {
    res = eval_q_log1m_double(ad, z, need_a);
    if (!res && z > 0.0) res = eval_q_cf_double(ad, z, need_a);
  }
  if (!res) return false;
  lq = res->first;
  if (need_yb) gamma_log_pdf_grads(true, ad, bd, yd, z, lq, dy, db);
  if (need_a) da = res->second;
  return true;
}

STANLI_BLOCK_NOINLINE void poisson_log_cdf_cold_fallback(bool comp, int n_int,
                                                         double l_val,
                                                         bool need_grad,
                                                         double& log_p,
                                                         double& g) {
  const double nd = static_cast<double>(n_int);
  log_p = std::log(comp ? gamma_p_cold(nd + 1.0, l_val)
                        : gamma_q_cold(nd + 1.0, l_val));
  if (need_grad) {
    const double mag = std::exp(nd * std::log(l_val) - l_val -
                                stan::math::lgamma(nd + 1.0) - log_p);
    g = comp ? mag : -mag;
  }
}

inline bool shape_grad_needs_stan_fallback(double a, double z) noexcept {
  if (z > 650.0) return true;
  if ((a < 0.8 && z > 15.0) || (a < 12.0 && z > 30.0)) return true;
  const double disc = -756.0 - z * z + 60.0 * z;
  return disc > 0.0 && a < std::sqrt(disc);
}

void gamma_cdf_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn = "gamma_cdf";
  const RealSpan y = real_span(ctx, 0);
  const RealSpan a = real_span(ctx, 1);
  const RealSpan b = real_span(ctx, 2);
  chk_sizes(fn, "Random variable", y, "Shape parameter", a,
            "Inverse scale parameter", b);
  chk_pos_finite(fn, "Shape parameter", a);
  chk_pos_finite(fn, "Inverse scale parameter", b);
  chk_nonneg(fn, "Random variable", y);
  CdfOut<3> out(ctx);
  if (any_empty({y.len, a.len, b.len})) {
    out.finish_empty(1.0);
    return;
  }
  for (int64_t i = 0; i < y.len; ++i) {
    if (y.data[i] == 0.0) {
      out.finish_zero_grads(0.0);
      return;
    }
  }
  const int64_t N = max_len({y.len, a.len, b.len});
  double P = 1.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i);
    if (yd == stan::math::INFTY) continue;
    const double ad = a.at(i), bd = b.at(i), z = bd * yd;
    const double Pn = gamma_p_cold(ad, z);
    P *= Pn;
    if (out.act[0] || out.act[2]) {
      const double tg = stan::math::tgamma(ad);
      const double ez = std::exp(-z);
      const double pz = stan::math::pow(z, ad - 1.0);
      if (out.act[0]) out.add(0, i, bd * ez * pz / tg / Pn);
      if (out.act[2]) out.add(2, i, yd * ez * pz / tg / Pn);
    }
    if (out.act[1]) out.add(1, i, -grad_reg_inc_gamma_cold(ad, z) / Pn);
  }
  out.finish(P, P, true);
}

void gamma_lcdf_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn = "gamma_lcdf";
  const RealSpan y = real_span(ctx, 0);
  const RealSpan a = real_span(ctx, 1);
  const RealSpan b = real_span(ctx, 2);
  chk_sizes(fn, "Random variable", y, "Shape parameter", a,
            "Inverse scale parameter", b);
  chk_pos_finite(fn, "Shape parameter", a);
  chk_pos_finite(fn, "Inverse scale parameter", b);
  chk_nonneg(fn, "Random variable", y);
  CdfOut<3> out(ctx);
  if (any_empty({y.len, a.len, b.len})) {
    out.finish_empty(0.0);
    return;
  }
  for (int64_t i = 0; i < y.len; ++i) {
    if (y.data[i] == 0.0) {
      out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
      return;
    }
  }
  const int64_t N = max_len({y.len, a.len, b.len});
  double P = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i);
    if (yd == stan::math::INFTY) {
      out.finish_zero_grads(0.0);
      return;
    }
    const double ad = a.at(i), bd = b.at(i), z = bd * yd;
    const bool need_a = out.act[1];
    double Pn = 0.0, dp_da = 0.0, prefix = 0.0, log_Pn = 0.0;
    if (!(need_a && shape_grad_needs_stan_fallback(ad, z)) &&
        gamma_inc::try_gamma_p_with_grad_a(ad, z, need_a, Pn, dp_da, prefix,
                                           &log_Pn)) {
      P += log_Pn;
      if (out.act[0] || out.act[2]) {
        const double inv_pn = 1.0 / Pn;
        const double dy = (prefix / yd) * inv_pn;
        const double db = (prefix / bd) * inv_pn;
        if (std::isfinite(dy) && std::isfinite(db)) {
          out.add(0, i, dy);
          out.add(2, i, db);
        } else {
          double dy_fb = 0.0, db_fb = 0.0;
          gamma_log_pdf_grads(false, ad, bd, yd, z, log_Pn, dy_fb, db_fb);
          out.add(0, i, dy_fb);
          out.add(2, i, db_fb);
        }
      }
      if (need_a) out.add(1, i, dp_da / Pn);
    } else {
      const bool need_yb = out.act[0] || out.act[2];
      double lp = 0.0, dy = 0.0, db = 0.0, da = 0.0;
      gamma_lcdf_cold_fallback(ad, bd, yd, z, need_yb, need_a, lp, dy, db, da);
      P += lp;
      if (need_yb) {
        out.add(0, i, dy);
        out.add(2, i, db);
      }
      if (need_a) out.add(1, i, da);
    }
  }
  out.finish(P);
}

void gamma_lccdf_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn = "gamma_lccdf";
  const RealSpan y = real_span(ctx, 0);
  const RealSpan a = real_span(ctx, 1);
  const RealSpan b = real_span(ctx, 2);
  chk_sizes(fn, "Random variable", y, "Shape parameter", a,
            "Inverse scale parameter", b);
  chk_pos_finite(fn, "Shape parameter", a);
  chk_pos_finite(fn, "Inverse scale parameter", b);
  chk_nonneg(fn, "Random variable", y);
  CdfOut<3> out(ctx);
  if (any_empty({y.len, a.len, b.len})) {
    out.finish_empty(0.0);
    return;
  }
  const int64_t N = max_len({y.len, a.len, b.len});
  double P = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i);
    if (yd == 0.0) continue;
    if (yd == stan::math::INFTY) {
      out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
      return;
    }
    const double ad = a.at(i), bd = b.at(i), z = bd * yd;
    if (z == stan::math::INFTY) {
      out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
      return;
    }
    const bool need_a = out.act[1];
    double log_q = 0.0, dlog_q_da = 0.0, q_inv_prefix = 0.0;
    const bool use_fast =
        !(need_a && (z > ad + 1.0 || shape_grad_needs_stan_fallback(ad, z))) &&
        gamma_inc::try_log_gamma_q_with_grad(ad, z, need_a, log_q, dlog_q_da,
                                             q_inv_prefix);
    if (use_fast) {
      P += log_q;
      if (out.act[0] || out.act[2]) {
        const double dy = q_inv_prefix / yd;
        const double db = q_inv_prefix / bd;
        if (std::isfinite(dy) && std::isfinite(db)) {
          out.add(0, i, -dy);
          out.add(2, i, -db);
        } else {
          double dy_fb = 0.0, db_fb = 0.0;
          gamma_log_pdf_grads(true, ad, bd, yd, z, log_q, dy_fb, db_fb);
          out.add(0, i, dy_fb);
          out.add(2, i, db_fb);
        }
      }
      if (need_a) out.add(1, i, dlog_q_da);
    } else {
      const bool need_yb = out.act[0] || out.act[2];
      double lq = 0.0, dy = 0.0, db = 0.0, da = 0.0;
      if (!gamma_lccdf_cold_fallback(ad, bd, yd, z, need_yb, need_a, lq, dy, db,
                                     da)) {
        out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
        return;
      }
      P += lq;
      if (need_yb) {
        out.add(0, i, dy);
        out.add(2, i, db);
      }
      if (need_a) out.add(1, i, da);
    }
  }
  out.finish(P);
}

// ---------------------------------------------------------------------------
// inv_chi_square_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void inv_chi_square_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf ? "inv_chi_square_cdf"
                         : (M == CdfMode::kLcdf ? "inv_chi_square_lcdf"
                                                : "inv_chi_square_lccdf");
  const RealSpan y = real_span(ctx, 0);
  const RealSpan nu = real_span(ctx, 1);
  chk_sizes(fn, "Random variable", y, "Degrees of freedom parameter", nu);
  chk_pos_finite(fn, "Degrees of freedom parameter", nu);
  chk_nonneg(fn, "Random variable", y);
  CdfOut<2> out(ctx);
  if (any_empty({y.len, nu.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  for (int64_t i = 0; i < y.len; ++i) {
    if (y.data[i] == 0.0) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? 0.0 : zero_prob_val(M));
      return;
    }
  }
  const int64_t N = max_len({y.len, nu.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i);
    if (yd == stan::math::INFTY) {
      if constexpr (M == CdfMode::kLccdf) {
        out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
        return;
      }
      continue;
    }
    const double yi = 1.0 / yd, a = 0.5 * nu.at(i), z = 0.5 * yi;
    const double Pn =
        (M == CdfMode::kLccdf) ? gamma_p_cold(a, z) : gamma_q_cold(a, z);
    if constexpr (M == CdfMode::kCdf)
      acc *= Pn;
    else
      acc += std::log(Pn);
    constexpr double sign = (M == CdfMode::kLccdf) ? -1.0 : 1.0;
    if (out.act[0])
      out.add(0, i,
              sign * 0.5 * yi * yi * std::exp(-z) *
                  stan::math::pow(z, a - 1.0) / stan::math::tgamma(a) / Pn);
    if (out.act[1])
      out.add(1, i, sign * 0.5 * grad_reg_inc_gamma_cold(a, z) / Pn);
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

// ---------------------------------------------------------------------------
// inv_gamma_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void inv_gamma_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf
          ? "inv_gamma_cdf"
          : (M == CdfMode::kLcdf ? "inv_gamma_lcdf" : "inv_gamma_lccdf");
  const RealSpan y = real_span(ctx, 0);
  const RealSpan a = real_span(ctx, 1);
  const RealSpan b = real_span(ctx, 2);
  chk_sizes(fn, "Random variable", y, "Shape parameter", a, "Scale parameter",
            b);
  chk_pos_finite(fn, "Shape parameter", a);
  chk_pos_finite(fn, "Scale parameter", b);
  chk_nonneg(fn, "Random variable", y);
  CdfOut<3> out(ctx);
  if (any_empty({y.len, a.len, b.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  for (int64_t i = 0; i < y.len; ++i) {
    if (y.data[i] == 0.0) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? 0.0 : zero_prob_val(M));
      return;
    }
  }
  const int64_t N = max_len({y.len, a.len, b.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i);
    if (yd == stan::math::INFTY) {
      if constexpr (M == CdfMode::kLccdf) {
        out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
        return;
      }
      continue;
    }
    const double yi = 1.0 / yd, ad = a.at(i), bd = b.at(i), z = bd * yi;
    const double Pn =
        (M == CdfMode::kLccdf) ? gamma_p_cold(ad, z) : gamma_q_cold(ad, z);
    if constexpr (M == CdfMode::kCdf)
      acc *= Pn;
    else
      acc += std::log(Pn);
    constexpr double sign = (M == CdfMode::kLccdf) ? -1.0 : 1.0;
    if (out.act[0] || out.act[2]) {
      const double tg = stan::math::tgamma(ad);
      const double ez = std::exp(-z);
      const double pz = stan::math::pow(z, ad - 1.0);
      if (out.act[0]) out.add(0, i, sign * bd * yi * yi * ez * pz / tg / Pn);
      if (out.act[2]) out.add(2, i, -sign * yi * ez * pz / tg / Pn);
    }
    if (out.act[1]) out.add(1, i, sign * grad_reg_inc_gamma_cold(ad, z) / Pn);
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

// ---------------------------------------------------------------------------
// neg_binomial_{cdf,lcdf,lccdf} and neg_binomial_2_cdf
// ---------------------------------------------------------------------------
template <CdfMode M>
void neg_binomial_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf
          ? "neg_binomial_cdf"
          : (M == CdfMode::kLcdf ? "neg_binomial_lcdf" : "neg_binomial_lccdf");
  const IntSpan n = int_span_single(ctx);
  const RealSpan a = real_span(ctx, 0);
  const RealSpan b = real_span(ctx, 1);
  chk_sizes(fn, "Failures variable", n, "Shape parameter", a,
            "Inverse scale parameter", b);
  chk_pos_finite(fn, "Shape parameter", a);
  chk_pos_finite(fn, "Inverse scale parameter", b);
  CdfOut<2> out(ctx);
  if (any_empty({n.len, a.len, b.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  for (int64_t i = 0; i < n.len; ++i) {
    if (n.data[i] < 0) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? 0.0 : zero_prob_val(M));
      return;
    }
  }
  constexpr bool comp = (M == CdfMode::kLccdf);
  const int64_t N = max_len({n.len, a.len, b.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    if (n.at(i) == std::numeric_limits<int>::max()) {
      out.finish_zero_grads(comp ? stan::math::NEGATIVE_INFTY
                                 : one_prob_val(M));
      return;
    }
    const double nd = n.at(i), ad = a.at(i), bd = b.at(i);
    const double inv_bp1 = stan::math::inv(bd + 1.0);
    const double pd = bd * inv_bp1;
    const double dd = inv_bp1 * inv_bp1;
    const double I = stan::math::inc_beta(ad, nd + 1.0, pd);
    const double Pn = comp ? 1.0 - I : I;
    if constexpr (M == CdfMode::kCdf)
      acc *= Pn;
    else
      acc += std::log(Pn);
    if (out.act[0] || out.act[1]) {
      double dp = 0.0, da = 0.0, db = 0.0;
      inc_beta_log_partials(ad, nd + 1.0, pd, comp, I, Pn, out.act[1],
                            out.act[0], false, dp, da, db);
      out.add(0, i, da);
      out.add(1, i, dd * dp);
    }
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

void neg_binomial_2_cdf_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn = "neg_binomial_2_cdf";
  const IntSpan n = int_span_single(ctx);
  const RealSpan mu = real_span(ctx, 0);
  const RealSpan phi = real_span(ctx, 1);
  chk_sizes(fn, "Random variable", n, "Location parameter", mu,
            "Precision Parameter", phi);
  chk_pos_finite(fn, "Location parameter", mu);
  chk_pos_finite(fn, "Precision parameter", phi);
  chk_not_nan_int(fn, "Random variable", n);
  CdfOut<2> out(ctx);
  if (any_empty({n.len, mu.len, phi.len})) {
    out.finish_empty(1.0);
    return;
  }
  for (int64_t i = 0; i < n.len; ++i) {
    if (n.data[i] < 0) {
      out.finish_zero_grads(0.0);
      return;
    }
  }
  const int64_t N = max_len({n.len, mu.len, phi.len});
  double P = 1.0;
  for (int64_t i = 0; i < N; ++i) {
    if (n.at(i) == std::numeric_limits<int>::max()) {
      out.finish_zero_grads(1.0);
      return;
    }
    const double np1 = n.at(i) + 1.0, md = mu.at(i), pd = phi.at(i);
    const double inv_mp = stan::math::inv(md + pd);
    const double p = pd * inv_mp, dd = inv_mp * inv_mp;
    const double Pi = stan::math::inc_beta(pd, np1, p);
    P *= Pi;
    if (out.act[0] || out.act[1]) {
      double dp = 0.0, dphi = 0.0, db = 0.0;
      inc_beta_log_partials(pd, np1, p, false, Pi, Pi, true, out.act[1], false,
                            dp, dphi, db);
      const double dp_ds = dp * dd;
      out.add(0, i, -dp_ds * pd);
      out.add(1, i, dphi + dp_ds * md);
    }
  }
  out.finish(P, P, true);
}

// ---------------------------------------------------------------------------
// poisson_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
void poisson_cdf_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn = "poisson_cdf";
  const IntSpan n = int_span_single(ctx);
  const RealSpan lam = real_span(ctx, 0);
  chk_sizes(fn, "Random variable", n, "Rate parameter", lam);
  chk_nonneg(fn, "Rate parameter", lam);
  CdfOut<1> out(ctx);
  if (any_empty({n.len, lam.len})) {
    out.finish_empty(1.0);
    return;
  }
  for (int64_t i = 0; i < n.len; ++i) {
    if (n.data[i] < 0) {
      out.finish_zero_grads(0.0);
      return;
    }
  }
  const int64_t N = max_len({n.len, lam.len});
  double P = 1.0;
  for (int64_t i = 0; i < N; ++i) {
    const double nd = n.at(i), ld = lam.at(i);
    const double Pn = gamma_q_cold(nd + 1.0, ld);
    P *= Pn;
    if (out.act[0]) {
      const double d = -std::exp(-ld) * stan::math::pow(ld, nd) /
                       stan::math::tgamma(nd + 1.0);
      out.add(0, i, (N == 1) ? d : (d / Pn));
    }
  }
  out.finish(P, P, N != 1);
}

template <bool Comp>
STANLI_BLOCK_NOINLINE void poisson_log_cdf_general_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn = Comp ? "poisson_lccdf" : "poisson_lcdf";
  const IntSpan n = int_span_single(ctx);
  const RealSpan lam = real_span(ctx, 0);
  chk_sizes(fn, "Random variable", n, "Rate parameter", lam);
  chk_nonneg(fn, "Rate parameter", lam);
  CdfOut<1> out(ctx);
  if (any_empty({n.len, lam.len})) {
    out.finish_empty(0.0);
    return;
  }
  for (int64_t i = 0; i < n.len; ++i) {
    if (n.data[i] < 0) {
      out.finish_zero_grads(Comp ? 0.0 : stan::math::NEGATIVE_INFTY);
      return;
    }
  }
  const int64_t N = max_len({n.len, lam.len});
  double P = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const int n_int = n.at(i);
    const double l_val = lam.at(i);
    double log_p = 0.0, g = 0.0;
    const bool ok = Comp ? gamma_inc::try_poisson_lccdf_term(
                               n_int, l_val, out.act[0], log_p, g)
                         : gamma_inc::try_poisson_lcdf_term(
                               n_int, l_val, out.act[0], log_p, g);
    if (!ok)
      poisson_log_cdf_cold_fallback(Comp, n_int, l_val, out.act[0], log_p, g);
    P += log_p;
    out.add(0, i, g);
  }
  out.finish(P);
}

// Cache the lgamma_int_table() pointer in a single atomic so the scalar
// poisson_lcdf fast path avoids a cross-symbol call and C++ guard check per
// observation while remaining thread-safe.
STANLI_BLOCK_NOINLINE const double* init_poisson_lgamma_tbl() noexcept {
  return block_math::lgamma_int_table();
}

inline const double* poisson_lgamma_tbl() noexcept {
  static std::atomic<const double*> tbl{nullptr};
  const double* p = tbl.load(std::memory_order_acquire);
  if (!p) [[unlikely]] {
    p = init_poisson_lgamma_tbl();
    tbl.store(p, std::memory_order_release);
  }
  return p;
}

template <bool Comp>
void poisson_log_cdf_impl(KernelCtx& ctx) {
  const DensityMode mode = density_mode(ctx);
  // Scalar fast path avoids saving callee-saved registers and building the
  // full CdfOut/try_poisson_lcdf_term frame on the common N == 1 cases:
  // negative n (e.g. lower truncation bound lb - 1 == -1) and the far-tail
  // regime where Q == 1.0 and log(Q) == 0.0 to double precision.
  if (ctx.n_idata == 1 && ctx.n_in == 1 && ctx.in[0].len == 1 &&
      !mode.elementwise) {
    const double lv = ctx.in[0].data[0];
    if (lv >= 0.0) {
      const int n_int = ctx.idata[0];
      if (n_int < 0) {
        if (ctx.scratch) {
          if (!values_only(ctx) && mode.is_active(0)) ctx.scratch[0] = 0.0;
          ctx.scratch[1] = 1.0;
        }
        ctx.out.data[0] = Comp ? 0.0 : stan::math::NEGATIVE_INFTY;
        return;
      }
      if constexpr (!Comp) {
        const bool act0 =
            !values_only(ctx) && ctx.scratch != nullptr && mode.is_active(0);
        double log_p = 0.0, g = 0.0;
        if (gamma_inc::try_poisson_lcdf_far_tail(n_int, lv, act0, log_p, g,
                                                 poisson_lgamma_tbl())) {
          if (ctx.scratch) {
            if (act0) ctx.scratch[0] = g;
            ctx.scratch[1] = 1.0;
          }
          ctx.out.data[0] = log_p;
          return;
        }
      }
    }
  }
  poisson_log_cdf_general_impl<Comp>(ctx);
}

// ---------------------------------------------------------------------------
// scaled_inv_chi_square_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void scaled_inv_chi_square_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf
          ? "scaled_inv_chi_square_cdf"
          : (M == CdfMode::kLcdf ? "scaled_inv_chi_square_lcdf"
                                 : "scaled_inv_chi_square_lccdf");
  const RealSpan y = real_span(ctx, 0);
  const RealSpan nu = real_span(ctx, 1);
  const RealSpan s = real_span(ctx, 2);
  chk_sizes(fn, "Random variable", y, "Degrees of freedom parameter", nu,
            "Scale parameter", s);
  chk_nonneg(fn, "Random variable", y);
  chk_pos_finite(fn, "Degrees of freedom parameter", nu);
  chk_pos_finite(fn, "Scale parameter", s);
  CdfOut<3> out(ctx);
  if (any_empty({y.len, nu.len, s.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  for (int64_t i = 0; i < y.len; ++i) {
    if (y.data[i] == 0.0) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? 0.0 : zero_prob_val(M));
      return;
    }
  }
  const int64_t N = max_len({y.len, nu.len, s.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i);
    if (yd == stan::math::INFTY) {
      if constexpr (M == CdfMode::kLccdf) {
        out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
        return;
      }
      continue;
    }
    const double yi = 1.0 / yd, hn = 0.5 * nu.at(i), sd = s.at(i);
    const double hs2x = 0.5 * sd * sd * yi;
    const double z = 2.0 * hn * hs2x;
    const double Pn =
        (M == CdfMode::kLccdf) ? gamma_p_cold(hn, z) : gamma_q_cold(hn, z);
    if constexpr (M == CdfMode::kCdf)
      acc *= Pn;
    else
      acc += std::log(Pn);
    constexpr double sign = (M == CdfMode::kLccdf) ? -1.0 : 1.0;
    const double gpd =
        std::exp(-z) * stan::math::pow(z, hn - 1.0) / stan::math::tgamma(hn);
    if (out.act[0]) out.add(0, i, sign * z * yi * gpd / Pn);
    if (out.act[1])
      out.add(1, i,
              sign * (0.5 * grad_reg_inc_gamma_cold(hn, z) - hs2x * gpd) / Pn);
    if (out.act[2]) out.add(2, i, -sign * 2.0 * hn * sd * yi * gpd / Pn);
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

// ---------------------------------------------------------------------------
// skew_normal_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void skew_normal_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf
          ? "skew_normal_cdf"
          : (M == CdfMode::kLcdf ? "skew_normal_lcdf" : "skew_normal_lccdf");
  const RealSpan y = real_span(ctx, 0);
  const RealSpan mu = real_span(ctx, 1);
  const RealSpan sig = real_span(ctx, 2);
  const RealSpan alp = real_span(ctx, 3);
  chk_sizes(fn, "Random variable", y, "Location parameter", mu,
            "Scale parameter", sig, "Shape parameter", alp);
  chk_not_nan(fn, "Random variable", y);
  chk_finite(fn, "Location parameter", mu);
  chk_pos(fn, "Scale parameter", sig);
  chk_finite(fn, "Shape parameter", alp);
  CdfOut<4> out(ctx);
  if (any_empty({y.len, mu.len, sig.len, alp.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  constexpr bool comp = (M == CdfMode::kLccdf);
  constexpr double sign = comp ? -1.0 : 1.0;
  const int64_t N = max_len({y.len, mu.len, sig.len, alp.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i), md = mu.at(i), sd = sig.at(i), ad = alp.at(i);
    const double diff = (yd - md) / sd;
    const double sc = diff / stan::math::SQRT_TWO;
    const double ems = stan::math::erfc(-sc);
    const double ot = stan::math::owens_t(diff, ad);
    const double pi_val =
        comp ? (1.0 - 0.5 * ems + 2.0 * ot) : (0.5 * ems - 2.0 * ot);
    if constexpr (M == CdfMode::kCdf)
      acc *= pi_val;
    else
      acc += std::log(pi_val);
    const bool cancel_single = (M == CdfMode::kCdf && N == 1);
    if (out.act[0] || out.act[1] || out.act[2]) {
      const double f_a = (M == CdfMode::kCdf)
                             ? stan::math::erfc(-ad * sc)
                             : (stan::math::erf(ad * sc) + 1.0);
      const double num = sign * f_a * stan::math::INV_SQRT_TWO_PI *
                         std::exp(-0.5 * diff * diff);
      // Divide by pi_val before sd so sd * pi_val cannot underflow to 0; for
      // single-element CDF the factor pi_val cancels with the returned P.
      const double rep = cancel_single ? (num / sd) : ((num / pi_val) / sd);
      out.add(0, i, rep);
      out.add(1, i, -rep);
      out.add(2, i, -rep * diff);
    }
    if (out.act[3]) {
      const double a2 = ad * ad;
      const double num = -sign * 2.0 *
                         std::exp(-0.5 * diff * diff * (1.0 + a2)) /
                         ((1.0 + a2) * stan::math::TWO_PI);
      out.add(3, i, cancel_single ? num : (num / pi_val));
    }
  }
  out.finish(acc, acc, M == CdfMode::kCdf && N != 1);
}

// ---------------------------------------------------------------------------
// student_t_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void student_t_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf
          ? "student_t_cdf"
          : (M == CdfMode::kLcdf ? "student_t_lcdf" : "student_t_lccdf");
  const RealSpan y = real_span(ctx, 0);
  const RealSpan nu = real_span(ctx, 1);
  const RealSpan mu = real_span(ctx, 2);
  const RealSpan sig = real_span(ctx, 3);
  chk_not_nan(fn, "Random variable", y);
  chk_pos_finite(fn, "Degrees of freedom parameter", nu);
  chk_finite(fn, "Location parameter", mu);
  chk_pos_finite(fn, "Scale parameter", sig);
  CdfOut<4> out(ctx);
  if (any_empty({y.len, nu.len, mu.len, sig.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  if constexpr (M != CdfMode::kLccdf) {
    for (int64_t i = 0; i < y.len; ++i) {
      if (y.data[i] == stan::math::NEGATIVE_INFTY) {
        out.finish_zero_grads(zero_prob_val(M));
        return;
      }
    }
  }
  constexpr bool comp = (M == CdfMode::kLccdf);
  constexpr double comp_sign = comp ? -1.0 : 1.0;
  const int64_t N = max_len({y.len, nu.len, mu.len, sig.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  const double d_half = out.act[1] ? stan::math::digamma(0.5) : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double yd = y.at(i);
    if constexpr (comp) {
      if (yd == stan::math::NEGATIVE_INFTY) continue;
      if (yd == stan::math::INFTY) {
        out.finish_zero_grads(stan::math::NEGATIVE_INFTY);
        return;
      }
    } else {
      if (yd == stan::math::INFTY) continue;
    }
    const double sig_inv = 1.0 / sig.at(i);
    const double t = (yd - mu.at(i)) * sig_inv;
    const double nd = nu.at(i);
    const double q = nd / (t * t);
    const double r = 1.0 / (1.0 + q);
    const double J = 2.0 * r * r * q / t;
    const double bnh = stan::math::beta(0.5, 0.5 * nd);
    double zj = t > 0.0 ? -0.5 : 0.5;
    if (q < 2.0) {
      const double z = stan::math::inc_beta(0.5 * nd, 0.5, 1.0 - r);
      const double Pn = comp ? (t > 0.0 ? 0.5 * z : 1.0 - 0.5 * z)
                             : (t > 0.0 ? 1.0 - 0.5 * z : 0.5 * z);
      const double dib = stan::math::pow(r, -0.5) *
                         stan::math::pow(1.0 - r, 0.5 * nd - 1.0) / bnh;
      if constexpr (M == CdfMode::kCdf)
        acc *= Pn;
      else
        acc += std::log(Pn);
      out.add(0, i, comp_sign * (-zj * dib * J * sig_inv / Pn));
      if (out.act[1]) {
        double g1 = 0.0, g2 = 0.0;
        stan::math::grad_reg_inc_beta(g1, g2, 0.5 * nd, 0.5, 1.0 - r,
                                      stan::math::digamma(0.5 * nd), d_half,
                                      stan::math::digamma(0.5 + 0.5 * nd), bnh);
        out.add(1, i,
                comp_sign * (zj * (dib * (r / t) * (r / t) + 0.5 * g1) / Pn));
      }
      out.add(2, i, comp_sign * (zj * dib * J * sig_inv / Pn));
      out.add(3, i, comp_sign * (zj * dib * J * sig_inv * t / Pn));
    } else {
      const double z = 1.0 - stan::math::inc_beta(0.5, 0.5 * nd, r);
      zj *= -1.0;
      const double Pn = comp ? (t > 0.0 ? 0.5 * z : 1.0 - 0.5 * z)
                             : (t > 0.0 ? 1.0 - 0.5 * z : 0.5 * z);
      const double dib = stan::math::pow(1.0 - r, 0.5 * nd - 1.0) *
                         stan::math::pow(r, -0.5) / bnh;
      if constexpr (M == CdfMode::kCdf)
        acc *= Pn;
      else
        acc += std::log(Pn);
      out.add(0, i, comp_sign * (zj * dib * J * sig_inv / Pn));
      if (out.act[1]) {
        double g1 = 0.0, g2 = 0.0;
        stan::math::grad_reg_inc_beta(g1, g2, 0.5, 0.5 * nd, r, d_half,
                                      stan::math::digamma(0.5 * nd),
                                      stan::math::digamma(0.5 + 0.5 * nd), bnh);
        out.add(1, i,
                comp_sign * (zj * (-dib * (r / t) * (r / t) + 0.5 * g2) / Pn));
      }
      out.add(2, i, comp_sign * (-zj * dib * J * sig_inv / Pn));
      out.add(3, i, comp_sign * (-zj * dib * J * sig_inv * t / Pn));
    }
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

// ---------------------------------------------------------------------------
// yule_simon_{cdf,lcdf,lccdf}
// ---------------------------------------------------------------------------
template <CdfMode M>
void yule_simon_impl(KernelCtx& ctx) {
  ensure_not_elementwise(ctx);
  static constexpr const char* fn =
      M == CdfMode::kCdf
          ? "yule_simon_cdf"
          : (M == CdfMode::kLcdf ? "yule_simon_lcdf" : "yule_simon_lccdf");
  const IntSpan n = int_span_single(ctx);
  const RealSpan a = real_span(ctx, 0);
  chk_sizes(fn, "Outcome variable", n, "Shape parameter", a);
  CdfOut<1> out(ctx);
  if (any_empty({n.len, a.len})) {
    out.finish_empty(empty_val(M));
    return;
  }
  chk_pos_finite(fn, "Shape parameter", a);
  for (int64_t i = 0; i < n.len; ++i) {
    if (n.data[i] < 1) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? 0.0 : zero_prob_val(M));
      return;
    }
    if (n.data[i] == std::numeric_limits<int>::max()) {
      out.finish_zero_grads(M == CdfMode::kLccdf ? stan::math::NEGATIVE_INFTY
                                                 : one_prob_val(M));
      return;
    }
  }
  const int64_t N = max_len({n.len, a.len});
  double acc = (M == CdfMode::kCdf) ? 1.0 : 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double np1 = n.at(i) + 1.0, ap1 = a.at(i) + 1.0;
    const double nap1 = n.at(i) + ap1;
    const double log_ccdf = stan::math::lgamma(ap1) + stan::math::lgamma(np1) -
                            stan::math::lgamma(nap1);
    if constexpr (M == CdfMode::kLccdf) {
      acc += log_ccdf;
      if (out.act[0])
        out.add(0, i, stan::math::digamma(ap1) - stan::math::digamma(nap1));
    } else {
      const double ccdf = std::exp(log_ccdf);
      if constexpr (M == CdfMode::kCdf)
        acc *= (1.0 - ccdf);
      else
        acc += stan::math::log1m_exp(log_ccdf);
      if (out.act[0])
        out.add(0, i,
                (stan::math::digamma(ap1) - stan::math::digamma(nap1)) *
                    (-ccdf / (1.0 - ccdf)));
    }
  }
  out.finish(acc, acc, M == CdfMode::kCdf);
}

}  // namespace

void bernoulli_cdf_fwd_gen(KernelCtx& c) { bernoulli_impl<CdfMode::kCdf>(c); }
void bernoulli_lcdf_fwd_gen(KernelCtx& c) { bernoulli_impl<CdfMode::kLcdf>(c); }
void bernoulli_lccdf_fwd_gen(KernelCtx& c) {
  bernoulli_impl<CdfMode::kLccdf>(c);
}

void beta_cdf_fwd_gen(KernelCtx& c) { beta_impl<CdfMode::kCdf>(c); }
void beta_lcdf_fwd_gen(KernelCtx& c) { beta_impl<CdfMode::kLcdf>(c); }
void beta_lccdf_fwd_gen(KernelCtx& c) { beta_impl<CdfMode::kLccdf>(c); }

void beta_proportion_lcdf_fwd_gen(KernelCtx& c) {
  beta_proportion_impl<CdfMode::kLcdf>(c);
}
void beta_proportion_lccdf_fwd_gen(KernelCtx& c) {
  beta_proportion_impl<CdfMode::kLccdf>(c);
}

void beta_binomial_cdf_fwd_gen(KernelCtx& c) {
  beta_binomial_impl<CdfMode::kCdf>(c);
}
void beta_binomial_lcdf_fwd_gen(KernelCtx& c) {
  beta_binomial_impl<CdfMode::kLcdf>(c);
}
void beta_binomial_lccdf_fwd_gen(KernelCtx& c) {
  beta_binomial_impl<CdfMode::kLccdf>(c);
}

void beta_neg_binomial_cdf_fwd_gen(KernelCtx& c) {
  beta_neg_binomial_impl<CdfMode::kCdf>(c);
}
void beta_neg_binomial_lcdf_fwd_gen(KernelCtx& c) {
  beta_neg_binomial_impl<CdfMode::kLcdf>(c);
}
void beta_neg_binomial_lccdf_fwd_gen(KernelCtx& c) {
  beta_neg_binomial_impl<CdfMode::kLccdf>(c);
}

void binomial_cdf_fwd_gen(KernelCtx& c) { binomial_impl<CdfMode::kCdf>(c); }
void binomial_lcdf_fwd_gen(KernelCtx& c) { binomial_impl<CdfMode::kLcdf>(c); }
void binomial_lccdf_fwd_gen(KernelCtx& c) { binomial_impl<CdfMode::kLccdf>(c); }

void chi_square_cdf_fwd_gen(KernelCtx& c) { chi_square_impl<CdfMode::kCdf>(c); }
void chi_square_lcdf_fwd_gen(KernelCtx& c) {
  chi_square_impl<CdfMode::kLcdf>(c);
}
void chi_square_lccdf_fwd_gen(KernelCtx& c) {
  chi_square_impl<CdfMode::kLccdf>(c);
}

void gamma_cdf_fwd_gen(KernelCtx& c) { gamma_cdf_impl(c); }
void gamma_lcdf_fwd_gen(KernelCtx& c) { gamma_lcdf_impl(c); }
void gamma_lccdf_fwd_gen(KernelCtx& c) { gamma_lccdf_impl(c); }

void inv_chi_square_cdf_fwd_gen(KernelCtx& c) {
  inv_chi_square_impl<CdfMode::kCdf>(c);
}
void inv_chi_square_lcdf_fwd_gen(KernelCtx& c) {
  inv_chi_square_impl<CdfMode::kLcdf>(c);
}
void inv_chi_square_lccdf_fwd_gen(KernelCtx& c) {
  inv_chi_square_impl<CdfMode::kLccdf>(c);
}

void inv_gamma_cdf_fwd_gen(KernelCtx& c) { inv_gamma_impl<CdfMode::kCdf>(c); }
void inv_gamma_lcdf_fwd_gen(KernelCtx& c) { inv_gamma_impl<CdfMode::kLcdf>(c); }
void inv_gamma_lccdf_fwd_gen(KernelCtx& c) {
  inv_gamma_impl<CdfMode::kLccdf>(c);
}

void neg_binomial_cdf_fwd_gen(KernelCtx& c) {
  neg_binomial_impl<CdfMode::kCdf>(c);
}
void neg_binomial_lcdf_fwd_gen(KernelCtx& c) {
  neg_binomial_impl<CdfMode::kLcdf>(c);
}
void neg_binomial_lccdf_fwd_gen(KernelCtx& c) {
  neg_binomial_impl<CdfMode::kLccdf>(c);
}
void neg_binomial_2_cdf_fwd_gen(KernelCtx& c) { neg_binomial_2_cdf_impl(c); }

void poisson_cdf_fwd_gen(KernelCtx& c) { poisson_cdf_impl(c); }
void poisson_lcdf_fwd_gen(KernelCtx& c) { poisson_log_cdf_impl<false>(c); }
void poisson_lccdf_fwd_gen(KernelCtx& c) { poisson_log_cdf_impl<true>(c); }

void scaled_inv_chi_square_cdf_fwd_gen(KernelCtx& c) {
  scaled_inv_chi_square_impl<CdfMode::kCdf>(c);
}
void scaled_inv_chi_square_lcdf_fwd_gen(KernelCtx& c) {
  scaled_inv_chi_square_impl<CdfMode::kLcdf>(c);
}
void scaled_inv_chi_square_lccdf_fwd_gen(KernelCtx& c) {
  scaled_inv_chi_square_impl<CdfMode::kLccdf>(c);
}

void skew_normal_cdf_fwd_gen(KernelCtx& c) {
  skew_normal_impl<CdfMode::kCdf>(c);
}
void skew_normal_lcdf_fwd_gen(KernelCtx& c) {
  skew_normal_impl<CdfMode::kLcdf>(c);
}
void skew_normal_lccdf_fwd_gen(KernelCtx& c) {
  skew_normal_impl<CdfMode::kLccdf>(c);
}

void student_t_cdf_fwd_gen(KernelCtx& c) { student_t_impl<CdfMode::kCdf>(c); }
void student_t_lcdf_fwd_gen(KernelCtx& c) { student_t_impl<CdfMode::kLcdf>(c); }
void student_t_lccdf_fwd_gen(KernelCtx& c) {
  student_t_impl<CdfMode::kLccdf>(c);
}

void yule_simon_cdf_fwd_gen(KernelCtx& c) { yule_simon_impl<CdfMode::kCdf>(c); }
void yule_simon_lcdf_fwd_gen(KernelCtx& c) {
  yule_simon_impl<CdfMode::kLcdf>(c);
}
void yule_simon_lccdf_fwd_gen(KernelCtx& c) {
  yule_simon_impl<CdfMode::kLccdf>(c);
}

// ---------------------------------------------------------------------------
// Tail CDFs folded in from matrix_tail_cdf: von_mises_{cdf,lcdf,lccdf} and
// neg_binomial_2_{lcdf,lccdf}.
// ---------------------------------------------------------------------------
namespace {

// Direct dispatch over scalar (len == 1) vs VectorXd Map avoids std::variant
// and std::visit jump-table bloat while keeping Stan Math's exact scalar
// broadcasting semantics.
template <typename Fn>
double tcdf_dispatch2(const KernelCtx& ctx, Fn&& fn) {
  auto vec = [&](int k) {
    return Eigen::Map<const Eigen::VectorXd>(ctx.in[k].data, ctx.in[k].len);
  };
  auto sc = [&](int k) { return ctx.in[k].data[0]; };
  const int mask = (ctx.in[0].len == 1 ? 0 : 1) | (ctx.in[1].len == 1 ? 0 : 2);
  switch (mask) {
    case 0:
      return fn(sc(0), sc(1));
    case 1:
      return fn(vec(0), sc(1));
    case 2:
      return fn(sc(0), vec(1));
    default:
      return fn(vec(0), vec(1));
  }
}

template <int NReal>
struct TcdfAdj {
  std::array<double*, NReal> data{};
  std::array<int64_t, NReal> len{};
};

template <int NReal>
TcdfAdj<NReal> tcdf_zero_adj(const KernelCtx& ctx, ScratchArena* arena) {
  TcdfAdj<NReal> adj;
  for (int k = 0; k < NReal; ++k) {
    adj.len[k] = ctx.in[k].len;
    adj.data[k] = arena->alloc_zero<double>(static_cast<size_t>(adj.len[k]));
  }
  return adj;
}

inline double& tcdf_at(double* adj, int64_t len, int64_t i) {
  return adj[len == 1 ? 0 : i];
}
inline double tcdf_val(const KernelCtx& ctx, int k, int64_t i) {
  return ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i];
}

template <int NArgs>
int64_t tcdf_scratch(const KernelShape& shape) {
  int64_t t = 0;
  for (int k = 0; k < NArgs && k < shape.n_in; ++k) t += shape.in_len[k];
  return t;
}

template <int NReal>
using TcdfReverseFn = TcdfAdj<NReal> (*)(const KernelCtx&, double,
                                         ScratchArena*);

template <int NReal>
void tcdf_stash(KernelCtx& ctx, TcdfReverseFn<NReal> reverse) {
  if (values_only(ctx)) return;
  ScratchMark scratch(ctx_scratch(ctx));
  const TcdfAdj<NReal> adj = reverse(ctx, 1.0, scratch.arena());
  double* s = ctx.scratch;
  for (int k = 0; k < NReal; ++k) {
    if (adj.len[k] > 0) std::copy_n(adj.data[k], adj.len[k], s);
    s += adj.len[k];
  }
}

template <int NReal>
STANLI_BLOCK_NOINLINE void tcdf_bwd_nonfinite(KernelCtx& ctx,
                                              TcdfReverseFn<NReal> reverse) {
  ScratchMark scratch(ctx_scratch(ctx));
  const TcdfAdj<NReal> adj = reverse(ctx, ctx.out_adj, scratch.arena());
  for (int k = 0; k < NReal; ++k)
    if (ctx.in_adj[k].data)
      for (int64_t i = 0; i < ctx.in[k].len; ++i)
        ctx.in_adj[k].data[i] += adj.data[k][i];
}

template <int NReal>
void tcdf_bwd(KernelCtx& ctx, TcdfReverseFn<NReal> reverse) {
  if (std::isfinite(ctx.out_adj)) [[likely]] {
    const double* s = ctx.scratch;
    const double w = ctx.out_adj;
    const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
    for (int k = 0; k < NReal; ++k) {
      const int64_t len = ctx.in[k].len;
      if (double* dst = ctx.in_adj[k].data) {
        if (ow) {
          for (int64_t i = 0; i < len; ++i) dst[i] = w * s[i];
        } else {
          for (int64_t i = 0; i < len; ++i) dst[i] += w * s[i];
        }
      }
      s += len;
    }
    return;
  }
  tcdf_bwd_nonfinite<NReal>(ctx, reverse);
}

// Single-pass forward-mode von_mises_{cdf,lcdf,lccdf}.
struct VmDual {
  double v = 0.0;
  double dx = 0.0;
  double dk = 0.0;
};

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
VmDual vm_series_dual(double x, double k) {
  const double pi = stan::math::pi();
  const int p = static_cast<int>(28 + 0.5 * k - 100 / (k + 5) + 1);
  const double s = std::sin(x), c = std::cos(x);
  const double ds = c, dc = -s;
  const double px = p * x;
  double sn = std::sin(px), dsn_x = std::cos(px) * p, dsn_k = 0.0;
  double cn = std::cos(px), dcn_x = -std::sin(px) * p, dcn_k = 0.0;
  double R = 0.0, dR_x = 0.0, dR_k = 0.0;
  double V = 0.0, dV_x = 0.0, dV_k = 0.0;
  for (int n = 1; n < p; ++n) {
    const double pm = p - n;
    const double sn_next = sn * c - cn * s;
    const double dsn_nx = dsn_x * c + sn * dc - (dcn_x * s + cn * ds);
    const double dsn_nk = dsn_k * c - dcn_k * s;
    const double cn_next = cn * c + sn * s;
    const double dcn_nx = dcn_x * c + cn * dc + (dsn_x * s + sn * ds);
    const double dcn_nk = dcn_k * c + dsn_k * s;
    sn = sn_next;
    dsn_x = dsn_nx;
    dsn_k = dsn_nk;
    cn = cn_next;
    dcn_x = dcn_nx;
    dcn_k = dcn_nk;
    const double inv_D = 1.0 / (2.0 * pm + k * R);
    const double R_new = k >= 1e-100 ? 1.0 / (2.0 * pm / k + R) : k * inv_D;
    dR_x = -(R_new * (R_new * dR_x));
    dR_k = inv_D * (2.0 * pm * inv_D) - R_new * (R_new * dR_k);
    R = R_new;
    const double a2 = sn / pm + V;
    const double da2_x = dsn_x / pm + dV_x;
    const double da2_k = dsn_k / pm + dV_k;
    dV_x = dR_x * a2 + R * da2_x;
    dV_k = dR_k * a2 + R * da2_k;
    V = R * a2;
  }
  return {0.5 + x / stan::math::TWO_PI + V / pi,
          1.0 / stan::math::TWO_PI + dV_x / pi, dV_k / pi};
}
#if defined(__clang__)
#pragma clang fp contract(on)
#endif

VmDual vm_normal_dual(double x, double k) {
  using stan::math::INV_SQRT_TWO;
  using stan::math::INV_SQRT_TWO_PI;
  const double c0 = std::sqrt(2.0 / stan::math::pi());
  const double E = std::exp(k);
  const double I0 = stan::math::modified_bessel_first_kind(0, k);
  const double I1 = stan::math::modified_bessel_first_kind(1, k);
  const double b = (c0 * E) / I0;
  const double db_dk = b - b * (I1 / I0);
  const double xh = 0.5 * x;
  const double sx = std::sin(xh);
  const double scaled_diff = (b * sx) * INV_SQRT_TWO;
  if (std::isnan(scaled_diff)) [[unlikely]]
    stanli::checks::check_not_nan("normal_cdf", "Random variable", scaled_diff);
  double cdf;
  if (scaled_diff < -37.5 * INV_SQRT_TWO)
    cdf = 0.0;
  else if (scaled_diff < -5.0 * INV_SQRT_TWO)
    cdf = 0.5 * std::erfc(-scaled_diff);
  else if (scaled_diff > 8.25 * INV_SQRT_TWO)
    cdf = 1.0;
  else
    cdf = 0.5 * (1.0 + std::erf(scaled_diff));
  const double dz =
      (scaled_diff < -37.5 * INV_SQRT_TWO)
          ? 0.0
          : INV_SQRT_TWO_PI * std::exp(-scaled_diff * scaled_diff);
  return {cdf, dz * b * 0.5 * std::cos(xh), dz * db_dk * sx};
}

VmDual vm_centered_dual(double x, double k) {
  if (k < 49.0) {
    const VmDual d = vm_series_dual(x, k);
    if (d.v < 0.0) return {0.0, 0.0, 0.0};
    if (d.v > 1.0) return {1.0, 0.0, 0.0};
    return d;
  }
  if (k < 50.0) {
    const VmDual s = vm_series_dual(x, 49.0);
    const VmDual n = vm_normal_dual(x, 50.0);
    const double w1 = 50.0 - k, w2 = k - 49.0;
    return {w1 * s.v + w2 * n.v, w1 * s.dx + w2 * n.dx, n.v - s.v};
  }
  return vm_normal_dual(x, k);
}

struct VmElementGrad {
  double value = 0.0;
  double dx = 0.0;
  double dmu = 0.0;
  double dk = 0.0;
};

VmElementGrad vm_element_dual(double x_n, double mu_n, double k_n) {
  using stan::math::TWO_PI;
  const double pi = stan::math::pi();
  double x2 = (x_n - mu_n) + pi;
  x2 = (x2 - std::floor(x2 / TWO_PI) * TWO_PI) - pi;
  double mu2 = mu_n + pi;
  mu2 = (mu2 - std::floor(mu2 / TWO_PI) * TWO_PI) - pi;
  const double cut = mu2 < 0.0 ? mu2 + pi : mu2 - pi;
  const double bound = mu2 < 0.0 ? -pi - mu2 : pi - mu2;
  const VmDual C = vm_centered_dual(x2, k_n);
  const VmDual F = vm_centered_dual(bound, k_n);
  const double v = (x_n <= cut ? C.v : C.v + 1.0) - F.v;
  if (v < 0.0) return {0.0, 0.0, 0.0, 0.0};
  return {v, C.dx, -C.dx + F.dx, C.dk - F.dk};
}

enum class VmKind { Cdf, Lcdf, Lccdf };

template <VmKind Kind>
TcdfAdj<3> vm_reverse(const KernelCtx& ctx, double seed, ScratchArena* arena) {
  const double pi = stan::math::pi();
  TcdfAdj<3> adj = tcdf_zero_adj<3>(ctx, arena);
  const int64_t lx = ctx.in[0].len, lm = ctx.in[1].len, lk = ctx.in[2].len;
  if (lx == 0 || lm == 0 || lk == 0) return adj;
  const int64_t N = std::max(lx, std::max(lm, lk));
  if (!std::isfinite(seed)) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    for (int64_t n = 0; n < N; ++n) {
      const double x_n = tcdf_val(ctx, 0, n);
      if (x_n == -pi || x_n == pi) continue;
      tcdf_at(adj.data[0], adj.len[0], n) = qnan;
      tcdf_at(adj.data[1], adj.len[1], n) = qnan;
      tcdf_at(adj.data[2], adj.len[2], n) = qnan;
    }
    return adj;
  }
  if constexpr (Kind == VmKind::Cdf) {
    VmElementGrad* el = arena->alloc<VmElementGrad>(static_cast<size_t>(N));
    double* prefix = arena->alloc<double>(static_cast<size_t>(N));
    double prod = 1.0;
    for (int64_t n = 0; n < N; ++n) {
      prefix[n] = prod;
      const double x_n = tcdf_val(ctx, 0, n);
      if (x_n == -pi) {
        el[n] = {0.0, 0.0, 0.0, 0.0};
        prod = 0.0;
      } else if (x_n == pi) {
        el[n] = {1.0, 0.0, 0.0, 0.0};
      } else {
        el[n] = vm_element_dual(x_n, tcdf_val(ctx, 1, n), tcdf_val(ctx, 2, n));
        prod *= el[n].value;
      }
    }
    double suffix = 1.0;
    for (int64_t n = N - 1; n >= 0; --n) {
      const double x_n = tcdf_val(ctx, 0, n);
      if (x_n != -pi && x_n != pi) {
        const double g = seed * prefix[n] * suffix;
        tcdf_at(adj.data[0], adj.len[0], n) += g * el[n].dx;
        tcdf_at(adj.data[1], adj.len[1], n) += g * el[n].dmu;
        tcdf_at(adj.data[2], adj.len[2], n) += g * el[n].dk;
      }
      suffix *= el[n].value;
    }
  } else {
    for (int64_t n = 0; n < N; ++n) {
      const double x_n = tcdf_val(ctx, 0, n);
      if (x_n == -pi || x_n == pi) continue;
      const VmElementGrad e =
          vm_element_dual(x_n, tcdf_val(ctx, 1, n), tcdf_val(ctx, 2, n));
      if (e.dx == 0.0 && e.dmu == 0.0 && e.dk == 0.0) continue;
      const double g =
          Kind == VmKind::Lcdf ? seed / e.value : seed / (e.value - 1.0);
      tcdf_at(adj.data[0], adj.len[0], n) += g * e.dx;
      tcdf_at(adj.data[1], adj.len[1], n) += g * e.dmu;
      tcdf_at(adj.data[2], adj.len[2], n) += g * e.dk;
    }
  }
  return adj;
}

// Single-pass forward for von_mises_{cdf,lcdf,lccdf}: shares checks and
// vm_element_dual with vm_reverse so no Stan Math von_mises_* template
// instantiations are emitted and forward+partials evaluate the series once.
template <VmKind Kind>
void vm_fwd(KernelCtx& ctx) {
  static constexpr const char* fn =
      Kind == VmKind::Cdf
          ? "von_mises_cdf"
          : (Kind == VmKind::Lcdf ? "von_mises_lcdf" : "von_mises_lccdf");
  const double pi = stan::math::pi();
  const RealSpan y = real_span(ctx, 0);
  const RealSpan mu = real_span(ctx, 1);
  const RealSpan k = real_span(ctx, 2);
  chk_sizes(fn, "Random variable", y, "Location parameter", mu,
            "Scale parameter", k);
  chk_bounded(fn, "Random variable", y, -pi, pi);
  chk_finite(fn, "Location parameter", mu);
  chk_pos(fn, "Scale parameter", k);
  const bool stash = !values_only(ctx) && ctx.scratch != nullptr;
  double* adj0 = stash ? ctx.scratch : nullptr;
  double* adj1 = stash ? ctx.scratch + y.len : nullptr;
  double* adj2 = stash ? ctx.scratch + y.len + mu.len : nullptr;
  if (stash) std::fill_n(ctx.scratch, y.len + mu.len + k.len, 0.0);
  if (any_empty({y.len, mu.len, k.len})) {
    ctx.out.data[0] = Kind == VmKind::Cdf ? 1.0 : 0.0;
    return;
  }
  const int64_t N = max_len({y.len, mu.len, k.len});
  if constexpr (Kind == VmKind::Cdf) {
    if (!stash) {
      double prod = 1.0;
      for (int64_t n = 0; n < N; ++n) {
        const double x_n = y.at(n);
        if (x_n == -pi) {
          prod *= 0.0;
        } else if (x_n != pi) {
          prod *= vm_element_dual(x_n, mu.at(n), k.at(n)).value;
        }
      }
      ctx.out.data[0] = prod;
      return;
    }
    ScratchMark scratch(ctx_scratch(ctx));
    VmElementGrad* el =
        scratch.arena()->alloc<VmElementGrad>(static_cast<size_t>(N));
    double* prefix = scratch.arena()->alloc<double>(static_cast<size_t>(N));
    double prod = 1.0;
    for (int64_t n = 0; n < N; ++n) {
      prefix[n] = prod;
      const double x_n = y.at(n);
      if (x_n == -pi) {
        el[n] = {0.0, 0.0, 0.0, 0.0};
        prod = 0.0;
      } else if (x_n == pi) {
        el[n] = {1.0, 0.0, 0.0, 0.0};
      } else {
        el[n] = vm_element_dual(x_n, mu.at(n), k.at(n));
        prod *= el[n].value;
      }
    }
    ctx.out.data[0] = prod;
    double suffix = 1.0;
    for (int64_t n = N - 1; n >= 0; --n) {
      const double x_n = y.at(n);
      if (x_n != -pi && x_n != pi) {
        const double g = prefix[n] * suffix;
        tcdf_at(adj0, y.len, n) += g * el[n].dx;
        tcdf_at(adj1, mu.len, n) += g * el[n].dmu;
        tcdf_at(adj2, k.len, n) += g * el[n].dk;
      }
      suffix *= el[n].value;
    }
  } else {
    double res = 0.0;
    for (int64_t n = 0; n < N; ++n) {
      const double x_n = y.at(n);
      if (x_n == -pi) {
        if constexpr (Kind == VmKind::Lcdf) res += stan::math::NEGATIVE_INFTY;
      } else if (x_n == pi) {
        if constexpr (Kind == VmKind::Lccdf) res += stan::math::NEGATIVE_INFTY;
      } else {
        const VmElementGrad e = vm_element_dual(x_n, mu.at(n), k.at(n));
        res += (Kind == VmKind::Lcdf) ? std::log(e.value)
                                      : stan::math::log1m(e.value);
        if (stash && (e.dx != 0.0 || e.dmu != 0.0 || e.dk != 0.0)) {
          const double g = (Kind == VmKind::Lcdf) ? (1.0 / e.value)
                                                  : (1.0 / (e.value - 1.0));
          tcdf_at(adj0, y.len, n) += g * e.dx;
          tcdf_at(adj1, mu.len, n) += g * e.dmu;
          tcdf_at(adj2, k.len, n) += g * e.dk;
        }
      }
    }
    ctx.out.data[0] = res;
  }
}

#define STANLI_VM_KERNEL(fn, kind)                     \
  void fn##_fwd(KernelCtx& ctx) { vm_fwd<kind>(ctx); } \
  void fn##_bwd(KernelCtx& ctx) { tcdf_bwd<3>(ctx, vm_reverse<kind>); }
STANLI_VM_KERNEL(von_mises_cdf, VmKind::Cdf)
STANLI_VM_KERNEL(von_mises_lcdf, VmKind::Lcdf)
STANLI_VM_KERNEL(von_mises_lccdf, VmKind::Lccdf)
#undef STANLI_VM_KERNEL

// Shared reverse fallback for neg_binomial_2_{lcdf,lccdf}, reusing
// inc_beta_log_partials instead of duplicating the inc_beta gradient stack.
template <bool Complement>
TcdfAdj<2> nb2_log_reverse(const KernelCtx& ctx, double seed,
                           ScratchArena* arena) {
  TcdfAdj<2> adj = tcdf_zero_adj<2>(ctx, arena);
  const int* n = ctx.idata;
  const int64_t size_n = ctx.n_idata, lm = ctx.in[0].len, lp = ctx.in[1].len;
  if (size_n == 0 || lm == 0 || lp == 0) return adj;
  bool negative = false;
  for (int64_t i = 0; i < size_n; ++i) negative = negative || n[i] < 0;
  if constexpr (!Complement) {
    if (negative) return adj;  // LOG_ZERO, a constant
  }
  const int64_t size_pair = std::max(lm, lp);
  const int64_t N = std::max(size_n, size_pair);
  double* partial_pair =
      arena->alloc_zero<double>(static_cast<size_t>(size_pair));
  double* partial_alpha = arena->alloc_zero<double>(static_cast<size_t>(lp));
  const auto n_val = [&](int64_t i) -> double {
    return n[size_n == 1 ? 0 : i];
  };
  for (int64_t i = 0; i < N && !negative; ++i) {
    const double n_dbl = n_val(i);
    if constexpr (Complement) {
      if (n_dbl == std::numeric_limits<int>::max()) break;
    }
    const double mu = tcdf_val(ctx, 0, i), phi = tcdf_val(ctx, 1, i);
    double p_dbl = 0.0, dd = 1.0;
    if constexpr (Complement) {
      const double beta_dbl = phi / mu;
      const double inv_bp1 = stan::math::inv(beta_dbl + 1.0);
      p_dbl = beta_dbl * inv_bp1;
      dd = stan::math::square(inv_bp1);
    } else {
      const double scale = std::max(phi, mu);
      const double phi_s = phi / scale, mu_s = mu / scale;
      p_dbl = phi_s / (phi_s + mu_s);
    }
    const double I = stan::math::inc_beta(phi, n_dbl + 1.0, p_dbl);
    const double P = Complement ? 1.0 - I : I;
    double dp = 0.0, da = 0.0, db = 0.0;
    inc_beta_log_partials(phi, n_dbl + 1.0, p_dbl, Complement, I, P, true, true,
                          false, dp, da, db);
    tcdf_at(partial_alpha, lp, i) += da;
    tcdf_at(partial_pair, size_pair, i) += dd * dp;
  }
  double* mu_adj = adj.data[0];
  double* phi_adj = adj.data[1];
  for (int64_t i = 0; i < lp; ++i) phi_adj[i] += seed * partial_alpha[i];
  for (int64_t i = size_pair - 1; i >= 0; --i) {
    const double mu = tcdf_val(ctx, 0, i), phi = tcdf_val(ctx, 1, i);
    const double g = seed * partial_pair[i];
    if constexpr (Complement) {
      const double g_over_mu = g / mu;
      tcdf_at(phi_adj, adj.len[1], i) += g_over_mu;
      tcdf_at(mu_adj, adj.len[0], i) -= g_over_mu * (phi / mu);
    } else {
      const double scale = std::max(phi, mu);
      const double phi_s = phi / scale, mu_s = mu / scale;
      const double sum_s = phi_s + mu_s;
      const double factor = (g / scale) / (sum_s * sum_s);
      tcdf_at(phi_adj, adj.len[1], i) += factor * mu_s;
      tcdf_at(mu_adj, adj.len[0], i) -= factor * phi_s;
    }
  }
  return adj;
}

template <bool Complement>
bool try_nb2_fast_fwd(KernelCtx& ctx) {
  const bool need_grad = !values_only(ctx);
  if (need_grad && ctx.scratch == nullptr) return false;
  const int* n = ctx.idata;
  const int64_t size_n = ctx.n_idata, lm = ctx.in[0].len, lp = ctx.in[1].len;
  if (size_n == 0 || lm == 0 || lp == 0) return false;
  const int64_t N = std::max(size_n, std::max(lm, lp));
  if ((size_n != 1 && size_n != N) || (lm != 1 && lm != N) ||
      (lp != 1 && lp != N))
    return false;
  for (int64_t i = 0; i < lm; ++i) {
    const double v = ctx.in[0].data[i];
    if (!(v > 0.0 && std::isfinite(v))) return false;
  }
  for (int64_t i = 0; i < lp; ++i) {
    const double v = ctx.in[1].data[i];
    if (!(v > 0.0 && std::isfinite(v))) return false;
  }
  for (int64_t i = 0; i < size_n; ++i) {
    if (n[i] < 0 || n[i] == std::numeric_limits<int>::max()) return false;
  }
  double* mu_adj = need_grad ? ctx.scratch : nullptr;
  double* phi_adj = need_grad ? ctx.scratch + lm : nullptr;
  if (need_grad) {
    std::fill_n(mu_adj, lm, 0.0);
    std::fill_n(phi_adj, lp, 0.0);
  }
  double log_p = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double mu = ctx.in[0].data[lm == 1 ? 0 : i];
    const double phi = ctx.in[1].data[lp == 1 ? 0 : i];
    const double b_dbl = static_cast<double>(n[size_n == 1 ? 0 : i]) + 1.0;
    double y_dbl = 0.0, scale = 0.0, phi_s = 0.0, mu_s = 0.0, sum_s = 0.0;
    double beta_dbl = 0.0, inv_beta_p1 = 0.0;
    if constexpr (Complement) {
      beta_dbl = phi / mu;
      inv_beta_p1 = 1.0 / (beta_dbl + 1.0);
      y_dbl = beta_dbl * inv_beta_p1;
    } else {
      scale = std::max(phi, mu);
      phi_s = phi / scale;
      mu_s = mu / scale;
      sum_s = phi_s + mu_s;
      y_dbl = phi_s / sum_s;
    }
    if (!(y_dbl > 0.0 && y_dbl < 1.0)) return false;
    const double I = stan::math::inc_beta(phi, b_dbl, y_dbl);
    const double P = Complement ? 1.0 - I : I;
    if (!(P > 0.0)) return false;
    if (need_grad) {
      double d_y = 0.0, d_a = 0.0, d_b = 0.0;
      if (!log_inc_beta_grad(phi, b_dbl, y_dbl, Complement, I, d_y, d_a, d_b) ||
          !std::isfinite(d_y)) {
        return false;
      }
      if constexpr (Complement) {
        const double g_over_mu = (inv_beta_p1 * inv_beta_p1 * d_y) / mu;
        mu_adj[lm == 1 ? 0 : i] -= g_over_mu * beta_dbl;
        phi_adj[lp == 1 ? 0 : i] += d_a + g_over_mu;
      } else {
        const double factor = (d_y / scale) / (sum_s * sum_s);
        mu_adj[lm == 1 ? 0 : i] -= factor * phi_s;
        phi_adj[lp == 1 ? 0 : i] += d_a + factor * mu_s;
      }
    }
    log_p += std::log(P);
  }
  ctx.out.data[0] = log_p;
  return true;
}

#define STANLI_NB2_KERNEL(fn, comp)                                         \
  void fn##_fwd(KernelCtx& ctx) {                                           \
    if (try_nb2_fast_fwd<comp>(ctx)) return;                                \
    Eigen::Map<const Eigen::VectorXi> y(                                    \
        ctx.idata, static_cast<Eigen::Index>(ctx.n_idata));                 \
    ctx.out.data[0] = tcdf_dispatch2(ctx, [&](const auto&... x) -> double { \
      return stan::math::fn(y, x...);                                       \
    });                                                                     \
    tcdf_stash<2>(ctx, nb2_log_reverse<comp>);                              \
  }                                                                         \
  void fn##_bwd(KernelCtx& ctx) { tcdf_bwd<2>(ctx, nb2_log_reverse<comp>); }
STANLI_NB2_KERNEL(neg_binomial_2_lcdf, false)
STANLI_NB2_KERNEL(neg_binomial_2_lccdf, true)
#undef STANLI_NB2_KERNEL

}  // namespace

}  // namespace dens

void register_matrix_tail_cdf_kernels() {
#define STANLI_REGISTER_TAIL_CDF(code, fn, nreal)              \
  register_kernel(code, Kernel{dens::fn##_fwd, dens::fn##_bwd, \
                               dens::tcdf_scratch<nreal>});
  STANLI_TAIL_CDF_LIST(STANLI_REGISTER_TAIL_CDF)
  STANLI_TAIL_INT_CDF_LIST(STANLI_REGISTER_TAIL_CDF)
#undef STANLI_REGISTER_TAIL_CDF
}

}  // namespace stanli
