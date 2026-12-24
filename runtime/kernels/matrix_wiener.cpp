// The wiener densities and CDFs in double, split from matrix_fns.cpp.
//
// OP_WIENER_LPDF is the classic four-parameter density, wiener_lpdf(y |
// alpha, tau, beta, delta). It runs analytically in double (wiener_math.hpp).
// When Stan Math would throw, an argument is empty, or the arguments sit on
// the edge of the domain, the value and error messages come from Stan Math's
// prim function and any partials come from wiener4_lpdf<true>.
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

// Fallback of wiener_run when wiener_run_double declines (domain error, empty
// input, boundary beta = 0/1 or y = inf, or non-finite value/partial/seed).
// Stan Math's prim overload supplies the exact value and error messages;
// analytic partials come directly from wiener::wiener4_lpdf<true> without any
// hand-transcribed var-tape replay.
double wiener_run_fallback(KernelCtx& ctx, unsigned active, WienerPass pass) {
  const double value = wiener_prim_value(ctx);
  if (pass == WienerPass::Value) return value;
  const int64_t n = wiener_extent(ctx);
  int64_t total = 0;
  for (int k = 0; k < 5; ++k) total += ctx.in[k].len;
  ScratchMark scratch(ctx_scratch(ctx));
  double* sums =
      scratch.arena()->alloc_zero<double>(static_cast<size_t>(total));
  double* base[5];
  for (int k = 0, off = 0; k < 5; off += (int)ctx.in[k].len, ++k)
    base[k] = sums + off;
  const double seed = pass == WienerPass::Seeded ? ctx.out_adj : 1.0;
  for (int64_t i = 0; i < n; ++i) {
    double arg[5];
    for (int k = 0; k < 5; ++k)
      arg[k] = ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i];
    double g[5] = {};
    wiener::wiener4_lpdf<true>(arg[0], arg[1], arg[2], arg[3], arg[4], g);
    // wiener_math.hpp poisons all 5 partials when the series is zero or
    // subnormal, but d/d(delta) does not depend on the series.
    if (std::isnan(g[4]) && std::isfinite(arg[0]) && std::isfinite(arg[1]) &&
        std::isfinite(arg[2]) && std::isfinite(arg[3]) && std::isfinite(arg[4]))
      g[4] = arg[1] * (1.0 - arg[3]) - arg[4] * (arg[0] - arg[2]);
    // At beta = 1 the log-density diverges as log(1 - beta), so d/d(beta) is
    // -inf (matching Stan Math's var tape) rather than NaN.
    if (std::isnan(g[3]) && arg[3] == 1.0 && std::isfinite(arg[0]) &&
        std::isfinite(arg[1]) && std::isfinite(arg[2]) && std::isfinite(arg[4]))
      g[3] = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < 5; ++k)
      base[k][ctx.in[k].len == 1 ? 0 : i] += seed * g[k];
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
// the edge of its domain (beta = 0 or 1, y = inf), or when the seed, value,
// or a partial is not finite.
bool wiener_run_double(KernelCtx& ctx, unsigned active, WienerPass pass,
                       double* value) {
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
