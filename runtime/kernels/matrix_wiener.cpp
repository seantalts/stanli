// The wiener densities and CDFs in double, split from matrix_fns.cpp.
//
// OP_WIENER_LPDF is the classic four-parameter density, wiener_lpdf(y |
// alpha, tau, beta, delta). It runs in double (wiener_math.hpp) wherever its
// value and partials are finite. Elsewhere (Stan Math throws, an argument is
// empty, or the arguments sit on the edge of the domain) the value and the
// messages come from Stan Math's prim function on doubles, and the partials
// from wiener4_tape_reverse: the reverse sweep of Stan Math's taped loop
// written out in double, so its infinities and NaNs are the tape's.
//
// OP_WIENER_PACKED_LPDF holds the five- and seven-parameter densities and the
// CDFs, lane by lane in double.
#include <stanli/density_registry.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>

// Some Stan Math headers below call these without including them.
#include <stan/math/prim/prob/std_normal_lcdf.hpp>

#include <stan/math/prim/fun/ceil.hpp>
#include <stan/math/prim/fun/floor.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/sin.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/functor/operands_and_partials.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <stan/math/prim/prob/wiener_lpdf.hpp>
#include "wiener_math.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace stanli {
void register_matrix_wiener_kernels();

namespace {

unsigned wiener_activity(const KernelCtx& ctx) {
  return density_mode(ctx).active & 0x1fu;
}
int64_t wiener_extent(const KernelCtx& ctx) {
  int64_t n = 1;
  for (int k = 0; k < 5; ++k)
    if (ctx.in[k].len != 1) n = ctx.in[k].len;
  return n;
}
enum class WienerPass { Value, Partials, Seeded };
void wiener_check_beside_empty(const KernelCtx& ctx) {
  bool empty = false;
  for (int k = 0; k < 5; ++k) {
    if (ctx.in[k].len > 1) return;
    empty = empty || ctx.in[k].len == 0;
  }
  if (!empty) return;
  constexpr const char* fn = "wiener_lpdf";
  const auto value = [&](int k, auto check) {
    if (ctx.in[k].len == 1) check(ctx.in[k].data[0]);
  };
  namespace sm = stan::math;
  value(0, [](double y) { sm::check_positive(fn, "Random variable", y); });
  value(1, [](double a) {
    sm::check_positive_finite(fn, "Boundary separation", a);
  });
  value(2,
        [](double t) { sm::check_positive_finite(fn, "Nondecision time", t); });
  value(3, [](double w) { sm::check_bounded(fn, "A-priori bias", w, 0, 1); });
  value(4, [](double v) { sm::check_finite(fn, "Drift rate", v); });
}

// Stan Math's value of the classic density on doubles, with its checks and
// messages. With every argument of length 1 the density is called on
// scalars, as CmdStan does, so its messages carry no index. Otherwise a
// length-1 argument is spread to the common length: Stan Math broadcasts
// scalars, not one-element vectors.
double wiener_prim_value(const KernelCtx& ctx) {
  const int64_t n = wiener_extent(ctx);
  if (n == 1)
    return stan::math::wiener_lpdf<false>(ctx.in[0].data[0], ctx.in[1].data[0],
                                          ctx.in[2].data[0], ctx.in[3].data[0],
                                          ctx.in[4].data[0]);
  Eigen::VectorXd v[5];
  for (int k = 0; k < 5; ++k) {
    if (ctx.in[k].len == 1)
      v[k] = Eigen::VectorXd::Constant(n, ctx.in[k].data[0]);
    else
      v[k] = Eigen::Map<const Eigen::VectorXd>(ctx.in[k].data, ctx.in[k].len);
  }
  return stan::math::wiener_lpdf<false>(v[0], v[1], v[2], v[3], v[4]);
}

// One observation's part of the reverse sweep of Stan Math's wiener_lpdf on
// var (stan/math/prim/prob/wiener_lpdf.hpp), for checked arguments. `seed`
// is the adjoint of the density, and adj[k] accumulates the adjoint of
// argument k. Each operation in the loop body is one node on the tape; this
// visits them in reverse, applies each node's partial as Stan Math's reverse
// mode does, and adds to each input in the sweep's order. That includes the
// nodes behind the term counts (kl and ks), whose adjoint is zero: their
// products with an infinite partial are NaN on the tape as well.
void wiener4_tape_reverse(double y, double alpha, double tau, double beta,
                          double delta, double seed, double* adj[5]) {
  using stan::math::LOG_PI;
  using stan::math::LOG_SQRT_PI;
  using stan::math::LOG_TEN;
  using stan::math::LOG_TWO;
  using stan::math::pi;
  using stan::math::SQRT_PI;
  using stan::math::SQRT_TWO_PI;
  static constexpr double WIENER_ERR = 0.000001;
  static constexpr double PI_TIMES_WIENER_ERR = pi() * WIENER_ERR;
  static constexpr double LOG_PI_LOG_WIENER_ERR = LOG_PI - 6 * LOG_TEN;
  static constexpr double TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR =
      2.0 * SQRT_TWO_PI * WIENER_ERR;
  static constexpr double SQUARE_PI_OVER_TWO = (pi() * pi()) / 2;

  // The forward values, node by node.
  const double one_minus_beta = 1.0 - beta;
  const double alpha2 = alpha * alpha;
  const double y_minus_tau = y - tau;
  const double x = y_minus_tau / alpha2;
  const double sqrt_x = std::sqrt(x);
  const double log_x = std::log(x);
  const double one_over_pi = 1.0 / pi();
  const double one_over_pi_times_sqrt_x = sqrt_x * one_over_pi;
  // kl = sqrt(c2) / sqrt_x with c2 = -2 sqrt(pi) (LOG_PI_LOG_WIENER_ERR +
  // log_x), when PI_TIMES_WIENER_ERR * x < 1.
  const bool kl_series = PI_TIMES_WIENER_ERR * x < 1;
  double kl = one_over_pi_times_sqrt_x, c2 = 0, c3 = 0;
  if (kl_series) {
    c2 = (-2.0 * SQRT_PI) * (LOG_PI_LOG_WIENER_ERR + log_x);
    c3 = std::sqrt(c2);
    const double k = c3 / sqrt_x;
    kl = (k > one_over_pi_times_sqrt_x) ? k : one_over_pi_times_sqrt_x;
  }
  // ks = 2 + sqrt_x * sqrt(-2 log(e0)) with e0 = C sqrt_x, when e0 < 1.
  const double e0 = TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR * sqrt_x;
  const bool ks_series = e0 < 1;
  double ks = 2.0, e1 = 0, e2 = 0, e3 = 0;
  if (ks_series) {
    e1 = std::log(e0);
    e2 = e1 * -2;
    e3 = std::sqrt(e2);
    const double k = 2.0 + sqrt_x * e3;
    const double sqrt_x_plus_one = sqrt_x + 1.0;
    ks = (k > sqrt_x_plus_one) ? k : sqrt_x_plus_one;
  }

  // The density: lp += delta alpha (1 - beta) - delta^2 x alpha2 / 2
  //                     - log(alpha2) + tmp.
  const double p1 = delta * alpha;
  const double sq_delta = delta * delta;
  const double q1 = sq_delta * x;
  double alpha2_adj = -seed / alpha2;     // log(alpha2)
  const double q2_adj = -seed / 2.0;      // q2 / 2.0
  const double q1_adj = alpha2 * q2_adj;  // q2 = q1 * alpha2
  alpha2_adj += q1 * q2_adj;
  double x_adj = sq_delta * q1_adj;             // q1 = sq_delta * x
  *adj[4] += q1_adj * x * 2.0 * delta;          // sq_delta = square(delta)
  const double p1_adj = one_minus_beta * seed;  // p2 = p1 * (1 - beta)
  double omb_adj = p1 * seed;
  *adj[4] += alpha * p1_adj;  // p1 = delta * alpha
  *adj[1] += delta * p1_adj;

  // The series, then tmp from its sum; the adjoint of tmp is the seed.
  double log_x_adj = 0;
  if (ks < kl) {
    // Small t: S = sum_k z_k exp(-z_k^2 0.5 / x), z_k = (1 - beta) + 2k,
    // and tmp = (log(S) - C) - 1.5 log_x.
    const double K = std::ceil(ks);
    const double tmp_expr1 = (K - 1.0) / 2.0;
    const double tmp_expr2 = std::ceil(tmp_expr1);
    const double k_start = -std::floor(tmp_expr1);
    int64_t n_terms = 0;
    double k_last = k_start;
    double sum = 0;
    for (double k = k_start; k <= tmp_expr2; k++) {
      k_last = k;
      ++n_terms;
      const double z = one_minus_beta + 2.0 * k;
      sum += z * std::exp(-(z * z) * 0.5 / x);
    }
    log_x_adj += -seed * 1.5;
    const double sum_adj = seed / sum;
    double k = k_last;
    for (int64_t j = n_terms; j-- > 0; --k) {
      const double z = one_minus_beta + 2.0 * k;
      const double h = -(z * z) * 0.5;
      const double ex = std::exp(h / x);
      const double z_adj = ex * sum_adj;
      const double ex_adj = z * sum_adj;
      const double hq_adj = ex_adj * ex;
      const double h_adj = hq_adj / x;
      x_adj -= hq_adj * h / (x * x);
      const double sq_adj = -(h_adj * 0.5);
      omb_adj += sq_adj * 2.0 * z;
      omb_adj += z_adj;
    }
  } else {
    // Large t: S = sum_k k exp(-k^2 (pi^2 / 2) x) sin(k pi (1 - beta)), and
    // tmp = log(S) + C.
    const double K = std::ceil(kl);
    double sum = 0;
    for (double k = 1; k <= K; ++k)
      sum += k * std::exp(-(k * k) * (SQUARE_PI_OVER_TWO * x)) *
             std::sin(k * pi() * one_minus_beta);
    const double sum_adj = seed / sum;
    for (double k = K; k >= 1; --k) {
      const double ex = std::exp(-(k * k) * (SQUARE_PI_OVER_TWO * x));
      const double kx = k * ex;
      const double kp = k * pi();
      const double kpo = kp * one_minus_beta;
      const double sn = std::sin(kpo);
      const double kx_adj = sn * sum_adj;
      const double sn_adj = kx * sum_adj;
      const double kpo_adj = sn_adj * std::cos(kpo);
      omb_adj += kp * kpo_adj;
      const double ex_adj = k * kx_adj;
      const double ee_adj = ex_adj * ex;
      const double px_adj = -(k * k) * ee_adj;
      x_adj += px_adj * SQUARE_PI_OVER_TWO;
    }
  }

  // The term-count nodes, whose adjoint is zero.
  double sqrt_x_adj = 0;
  const double zero = 0.0;
  if (ks_series) {
    sqrt_x_adj += zero;       // sqrt_x + 1.0
    sqrt_x_adj += e3 * zero;  // sqrt_x * e3
    const double e3_adj = sqrt_x * zero;
    double e2_adj = 0;
    if (e3 != 0.0) e2_adj += e3_adj / (2.0 * e3);  // sqrt(e2)
    const double e1_adj = e2_adj * -2;             // -2 * e1
    const double e0_adj = e1_adj / e0;             // log(e0)
    sqrt_x_adj += e0_adj * TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR;
  }
  if (kl_series) {
    const double c3_adj = zero / sqrt_x;  // c3 / sqrt_x
    sqrt_x_adj -= zero * c3 / (sqrt_x * sqrt_x);
    double c2_adj = 0;
    if (c3 != 0.0) c2_adj += c3_adj / (2.0 * c3);  // sqrt(c2)
    log_x_adj += c2_adj * (-2.0 * SQRT_PI);        // C * (C' + log_x)
  }
  x_adj += zero * PI_TIMES_WIENER_ERR;  // PI_TIMES_... * x
  sqrt_x_adj += zero * one_over_pi;     // 1/pi * sqrt_x

  x_adj += log_x_adj / x;                                   // log(x)
  if (sqrt_x != 0.0) x_adj += sqrt_x_adj / (2.0 * sqrt_x);  // sqrt(x)
  const double y_minus_tau_adj = x_adj / alpha2;  // x = (y - tau) / alpha2
  alpha2_adj -= x_adj * y_minus_tau / (alpha2 * alpha2);
  *adj[0] += y_minus_tau_adj;
  *adj[2] -= y_minus_tau_adj;
  *adj[1] += alpha2_adj * 2.0 * alpha;  // square(alpha)
  *adj[3] -= omb_adj;                   // 1.0 - beta
}

// The fallback of wiener_run: Stan Math's value and messages from its prim
// function, and the tape's partials from wiener4_tape_reverse.
double wiener_run_fallback(KernelCtx& ctx, unsigned active, WienerPass pass) {
  const double value = wiener_prim_value(ctx);
  if (pass == WienerPass::Value) return value;
  const int64_t n = wiener_extent(ctx);
  int64_t total = 0;
  for (int k = 0; k < 5; ++k) total += ctx.in[k].len;
  // One accumulator per element of each argument, argument-major. A
  // length-1 argument is one shared var on the tape, so one accumulator.
  ScratchMark scratch(ctx_scratch(ctx));
  double* sums =
      scratch.arena()->alloc_zero<double>(static_cast<size_t>(total));
  double* base[5];
  for (int k = 0, off = 0; k < 5; off += (int)ctx.in[k].len, ++k)
    base[k] = sums + off;
  // The density was checked above, so with n > 0 every argument has length
  // 1 or n. lp sums the observations in order; the sweep visits them last
  // to first.
  const double seed = pass == WienerPass::Seeded ? ctx.out_adj : 1.0;
  for (int64_t i = n - 1; i >= 0 && n > 0; --i) {
    double arg[5];
    double* acc[5];
    for (int k = 0; k < 5; ++k) {
      const int64_t j = ctx.in[k].len == 1 ? 0 : i;
      arg[k] = ctx.in[k].data[j];
      acc[k] = base[k] + j;
    }
    wiener4_tape_reverse(arg[0], arg[1], arg[2], arg[3], arg[4], seed, acc);
  }
  double* stash = ctx.scratch;
  for (int k = 0; k < 5; ++k) {
    const int64_t len = ctx.in[k].len;
    const bool is_act = (active & (1u << k)) != 0;
    if (pass == WienerPass::Partials) {
      for (int64_t i = 0; i < len; ++i) stash[i] = is_act ? base[k][i] : 0.0;
      stash += len;
    } else if (is_act && ctx.in_adj[k].data) {
      for (int64_t i = 0; i < len; ++i) ctx.in_adj[k].data[i] += base[k][i];
    }
  }
  return value;
}

// The classic density and its partials in double (wiener_math.hpp), without
// a tape. False when Stan Math would throw, when an argument is empty or on
// the edge of its domain (beta = 0 or 1, y = inf), when the seed or the
// value or a partial is not finite: wiener_run_fallback then gives Stan
// Math's own message, value or NaN.
bool wiener_run_double(KernelCtx& ctx, unsigned active, WienerPass pass,
                       double* value) {
  // A non-finite seed: the tape's products (0 * inf) decide which entries
  // are NaN.
  if (pass == WienerPass::Seeded && !std::isfinite(ctx.out_adj)) return false;
  const int64_t n = wiener_extent(ctx);
  for (int k = 0; k < 5; ++k)
    if (ctx.in[k].len != 1 && ctx.in[k].len != n) return false;
  if (n == 0) return false;
  const auto at = [&](int k, int64_t i) {
    return ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i];
  };
  for (int64_t i = 0; i < n; ++i) {
    const double y = at(0, i), a = at(1, i), t = at(2, i), b = at(3, i),
                 d = at(4, i);
    if (!(y > t && t > 0 && std::isfinite(y) && a > 0 && std::isfinite(a) &&
          b > 0 && b < 1 && std::isfinite(d)))
      return false;
  }
  double lp = 0.0;
  if (pass == WienerPass::Value) {
    for (int64_t i = 0; i < n; ++i)
      lp += wiener::wiener4_lpdf<false>(at(0, i), at(1, i), at(2, i), at(3, i),
                                        at(4, i), nullptr);
    if (!std::isfinite(lp)) return false;
    *value = lp;
    return true;
  }
  // Per-element partials, argument-major; a length-1 argument gets the sum
  // over elements, as its one shared var would.
  int64_t total = 0;
  for (int k = 0; k < 5; ++k) total += ctx.in[k].len;
  // The partials pass stashes them in scratch for wiener_bwd; the seeded
  // pass must leave that stash alone.
  ScratchMark scratch(ctx_scratch(ctx));
  double* sums =
      pass == WienerPass::Seeded
          ? scratch.arena()->alloc<double>(static_cast<size_t>(total))
          : ctx.scratch;
  std::fill_n(sums, total, 0.0);
  double* base[5];
  for (int k = 0, off = 0; k < 5; off += (int)ctx.in[k].len, ++k)
    base[k] = sums + off;
  for (int64_t i = 0; i < n; ++i) {
    double g[5];
    lp += wiener::wiener4_lpdf<true>(at(0, i), at(1, i), at(2, i), at(3, i),
                                     at(4, i), g);
    for (int k = 0; k < 5; ++k) base[k][ctx.in[k].len == 1 ? 0 : i] += g[k];
  }
  bool finite = std::isfinite(lp);
  for (int64_t j = 0; finite && j < total; ++j) finite = std::isfinite(sums[j]);
  if (!finite) return false;
  for (int k = 0; k < 5; ++k) {
    const bool is_act = (active & (1u << k)) != 0;
    const int64_t len = ctx.in[k].len;
    if (pass == WienerPass::Partials) {
      if (!is_act) std::fill_n(base[k], len, 0.0);
    } else if (is_act && ctx.in_adj[k].data) {
      for (int64_t i = 0; i < len; ++i)
        ctx.in_adj[k].data[i] += ctx.out_adj * base[k][i];
    }
  }
  *value = lp;
  return true;
}
double wiener_run(KernelCtx& ctx, unsigned active, WienerPass pass) {
  double value;
  if (wiener_run_double(ctx, active, pass, &value)) return value;
  wiener_check_beside_empty(ctx);
  return wiener_run_fallback(ctx, active, pass);
}

void wiener_fwd(KernelCtx& ctx) {
  // Under propto with every argument data, Stan Math keeps no term.
  const DensityMode mode = density_mode(ctx);
  if (mode.propto && mode.active == 0) {
    wiener_run(ctx, 0, WienerPass::Value);
    ctx.out.data[0] = 0;
    return;
  }
  ctx.out.data[0] = values_only(ctx) ? wiener_run(ctx, 0, WienerPass::Value)
                                     : wiener_run(ctx, wiener_activity(ctx),
                                                  WienerPass::Partials);
  // Stan Math's propto density of constants is zero. Evaluate it anyway so
  // invalid arguments still reject.
  if (mode.propto && (mode.active & 0x1fu) == 0) ctx.out.data[0] = 0.0;
}
void wiener_bwd(KernelCtx& ctx) {
  unsigned active = wiener_activity(ctx);
  for (int k = 0; k < 5; ++k)
    if (ctx.in_adj[k].data) active |= 1u << k;
  bool reusable = std::isfinite(ctx.out_adj) && active == wiener_activity(ctx);
  int64_t total = 0;
  for (int k = 0; k < 5; ++k) total += ctx.in[k].len;
  for (int64_t i = 0; reusable && i < total; ++i)
    reusable = std::isfinite(ctx.scratch[i]);
  if (!reusable) {
    wiener_run(ctx, active, WienerPass::Seeded);
    return;
  }
  const double* stash = ctx.scratch;
  for (int k = 0; k < 5; ++k) {
    if (ctx.in_adj[k].data)
      for (int64_t i = 0; i < ctx.in[k].len; ++i)
        ctx.in_adj[k].data[i] += ctx.out_adj * stash[i];
    stash += ctx.in[k].len;
  }
}
int64_t wiener_scratch(const KernelShape& shape) {
  int64_t total = 0;
  for (int k = 0; k < 5; ++k) total += shape.in_len[k];
  return total;
}

// wiener(y | a, t0, w, v, sv[, sw, st0], precision): the five- and
// seven-parameter densities, and the four- and seven-parameter unnormalized
// log cdf and ccdf. Input 0 holds the real arguments argument-major,
// one entry per lane; input 1 is the derivative precision. idata: argument
// count, lane count, active-argument mask, propto, WienerKind. Scratch keeps
// the partials.
//
// Every function runs lane by lane in double (wiener_math.hpp), with Stan
// Math's arithmetic: no tape and no integral for the partial of an inactive
// argument. Invalid arguments get Stan Math's message from
// wiener_packed_checks.

// Stan Math's argument checks for one packed call, in its order and with
// its messages, without instantiating the function itself (each
// seven-parameter function costs GCC several seconds). T is double for one
// lane, where Stan Math names a scalar argument without an index, and
// Eigen::VectorXd for more; x holds y, a, t0, w, v[, sv][, sw, st0].
template <typename T>
void wiener_packed_checks(WienerKind kind, int nargs, const T* x) {
  namespace sm = stan::math;
  const bool full = nargs == 8;
  const bool has_sv = nargs >= 6;
  const char* fn = full ? (kind == WienerKind::Lpdf   ? "wiener_lpdf"
                           : kind == WienerKind::Lcdf ? "wiener_lcdf_unnorm"
                                                      : "wiener_lccdf_unnorm")
                   : has_sv                   ? "wiener5_lpdf"
                   : kind == WienerKind::Lcdf ? "wiener4_lcdf"
                                              : "wiener4_lccdf";
  const auto val = [](const T& v) {
    return sm::to_ref(sm::as_value_column_array_or_scalar(v));
  };
  sm::check_positive_finite(fn, "Random variable", val(x[0]));
  sm::check_positive_finite(fn, "Boundary separation", val(x[1]));
  sm::check_finite(fn, "Drift rate", val(x[4]));
  sm::check_less(fn, "A-priori bias", val(x[3]), 1);
  sm::check_greater(fn, "A-priori bias", val(x[3]), 0);
  sm::check_nonnegative(fn, "Nondecision time", val(x[2]));
  sm::check_finite(fn, "Nondecision time", val(x[2]));
  if (has_sv) {
    sm::check_nonnegative(fn, "Inter-trial variability in drift rate",
                          val(x[5]));
    sm::check_finite(fn, "Inter-trial variability in drift rate", val(x[5]));
  }
  if (full) {
    sm::check_bounded(fn, "Inter-trial variability in A-priori bias", val(x[6]),
                      0, 1);
    sm::check_nonnegative(fn, "Inter-trial variability in Nondecision time",
                          val(x[7]));
    sm::check_finite(fn, "Inter-trial variability in Nondecision time",
                     val(x[7]));
  }
  const stan::scalar_seq_view<T> y(x[0]), t0(x[2]), w(x[3]);
  const size_t n = stan::math::size(x[0]);
  for (size_t i = 0; i < n; ++i) {
    if (y[i] <= t0[i]) {
      std::stringstream msg;
      msg << ", but must be greater than nondecision time = " << t0[i];
      std::string msg_str(msg.str());
      sm::throw_domain_error(fn, "Random variable", y[i], " = ",
                             msg_str.c_str());
    }
  }
  if (!full) return;
  const stan::scalar_seq_view<T> sw(x[6]);
  for (size_t i = 0; i < n; ++i) {
    if (w[i] - .5 * sw[i] <= 0) {
      std::stringstream msg;
      msg << ", but must be smaller than 2*(A-priori bias) = " << 2.0 * w[i];
      std::string msg_str(msg.str());
      sm::throw_domain_error(fn, "Inter-trial variability in A-priori bias",
                             sw[i], " = ", msg_str.c_str());
    }
    if (w[i] + .5 * sw[i] >= 1) {
      std::stringstream msg;
      msg << ", but must be smaller than 2*(1-A-priori bias) = "
          << 2.0 * (1.0 - w[i]);
      std::string msg_str(msg.str());
      sm::throw_domain_error(fn, "Inter-trial variability in A-priori bias",
                             sw[i], " = ", msg_str.c_str());
    }
  }
}
void wiener_packed_throw(const KernelCtx& ctx) {
  const int nargs = ctx.idata[0];
  const int64_t lanes = ctx.idata[1];
  const WienerKind kind = static_cast<WienerKind>(ctx.idata[4]);
  const double* in = ctx.in[0].data;
  if (lanes == 1) {
    double x[8];
    for (int k = 0; k < nargs; ++k) x[k] = in[k];
    wiener_packed_checks(kind, nargs, x);
    return;
  }
  Eigen::VectorXd x[8];
  for (int k = 0; k < nargs; ++k)
    x[k] = Eigen::Map<const Eigen::VectorXd>(in + k * lanes, lanes);
  wiener_packed_checks(kind, nargs, x);
}

// The value of the packed call; with `partials` set, the partial of every
// entry of input 0, zero where the argument is inactive. As in Stan Math, a
// seven-parameter lane with sw = st0 = 0 (lpdf) or sv = sw = st0 = 0 (lcdf,
// lccdf) takes the five- or four-parameter function, and those lanes sum
// apart from the others.
double wiener_packed_eval(const KernelCtx& ctx, double* partials) {
  using namespace wiener;
  const int nargs = ctx.idata[0];
  const int64_t lanes = ctx.idata[1];
  const unsigned active = (unsigned)ctx.idata[2];
  const WienerKind kind = static_cast<WienerKind>(ctx.idata[4]);
  const double* in = ctx.in[0].data;
  const double precision = ctx.in[1].data[0];
  if (lanes < 1) return 0.0;
  double arg[8];
  const auto load = [&](int64_t i) {
    for (int k = 0; k < nargs; ++k) arg[k] = in[k * lanes + i];
  };
  for (int64_t i = 0; i < lanes; ++i) {
    load(i);
    const bool valid = nargs == 8 ? wiener7_arguments_valid(arg)
                                  : wiener5_arguments_valid(arg, nargs == 6);
    if (!valid) {
      // Throws Stan Math's message. The predicates are at least as strict
      // as Stan Math's checks, so on return the lanes go on as Stan Math
      // would.
      wiener_packed_throw(ctx);
      break;
    }
  }
  double reduced = 0.0, rest = 0.0;
  for (int64_t i = 0; i < lanes; ++i) {
    load(i);
    double g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double* gp = partials ? g : nullptr;
    if (nargs == 8) {
      const bool lpdf = kind == WienerKind::Lpdf;
      if (arg[kSw] == 0 && arg[kSt0] == 0 && (lpdf || arg[kSv] == 0)) {
        reduced += lpdf ? wiener5_lpdf_lane(arg, precision, active, gp)
                   : kind == WienerKind::Lcdf
                       ? wiener4_cdf_lane<false>(arg, precision, active, gp)
                       : wiener4_cdf_lane<true>(arg, precision, active, gp);
      } else {
        rest += lpdf ? wiener7_lpdf_lane(arg, precision, active, gp)
                : kind == WienerKind::Lcdf
                    ? wiener7_cdf_lane<false>(arg, precision, active, gp)
                    : wiener7_cdf_lane<true>(arg, precision, active, gp);
      }
    } else {
      rest += nargs == 6 ? wiener5_lpdf_lane(arg, precision, active, gp)
              : kind == WienerKind::Lcdf
                  ? wiener4_cdf_lane<false>(arg, precision, active, gp)
                  : wiener4_cdf_lane<true>(arg, precision, active, gp);
    }
    if (partials)
      for (int k = 0; k < nargs; ++k) partials[k * lanes + i] = g[k];
  }
  return nargs == 8 ? reduced + rest : rest;
}
void wiener_packed_fwd(KernelCtx& ctx) {
  const int64_t lanes = ctx.idata[1];
  const unsigned active = (unsigned)ctx.idata[2];
  const bool propto = ctx.idata[3] != 0;
  double* partials = values_only(ctx) ? nullptr : ctx.scratch;
  if (partials) std::fill_n(partials, ctx.idata[0] * lanes, 0.0);
  // With propto and no active argument the density is dropped, but it is
  // still evaluated so that Stan's argument checks run.
  const bool drop = propto && active == 0;
  if (drop) partials = nullptr;
  const double value = wiener_packed_eval(ctx, partials);
  ctx.out.data[0] = drop ? 0.0 : value;
}
void wiener_packed_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.in_adj[0].data[i] += ctx.out_adj * ctx.scratch[i];
}
int64_t wiener_packed_scratch(const KernelShape& shape) {
  return shape.in_len[0];
}

}  // namespace

void register_matrix_wiener_kernels() {
  register_kernel(OP_WIENER_LPDF,
                  Kernel{wiener_fwd, wiener_bwd, wiener_scratch});
  register_kernel(
      OP_WIENER_PACKED_LPDF,
      Kernel{wiener_packed_fwd, wiener_packed_bwd, wiener_packed_scratch});
}

}  // namespace stanli
