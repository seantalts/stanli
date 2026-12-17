// wiener densities and CDFs on the nested tape, split from matrix_fns.cpp;
// see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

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
#include <stan/math/prim/prob/wiener4_lccdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener4_lcdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener5_lpdf.hpp>
#include <stan/math/prim/prob/wiener_full_lccdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener_full_lcdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener_full_lpdf.hpp>
#include <stan/math/prim/prob/wiener_lpdf.hpp>
#include <stan/math/rev/fun/ceil.hpp>
#include <stan/math/rev/fun/floor.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/sin.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#include <stan/math/rev/fun/square.hpp>
#include <stan/math/rev/functor/operands_and_partials.hpp>
#include <stan/math/rev/functor/partials_propagator.hpp>
#include "wiener_math.hpp"

namespace stanli {
namespace {

using WienerVar = stan::arena_t<VarV>;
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
// Every argument is a var, active or not: one instantiation for scalars and
// one for vectors instead of one per activity mask. Inactive partials are
// computed and dropped. With every argument of length 1 the density is called
// on scalars, as CmdStan does, so its error messages carry no index.
// Otherwise a length-1 argument is spread to the common length as one shared
// var: stan-math broadcasts scalars, not one-element vectors.
template <bool Scalar>
double wiener_run_as(KernelCtx& ctx, unsigned active, WienerPass pass) {
  stan::math::nested_rev_autodiff nested;
  using stan::math::var;
  using Arg = std::conditional_t<Scalar, var, WienerVar>;
  const int64_t n = wiener_extent(ctx);
  auto load = [&](int k) -> Arg {
    const double* d = ctx.in[k].data;
    if constexpr (Scalar) {
      return var(d[0]);
    } else {
      const bool spread = ctx.in[k].len == 1;
      const int64_t len = spread ? n : ctx.in[k].len;
      WienerVar v(len);
      if (spread)
        v.setConstant(var(d[0]));
      else
        for (int64_t i = 0; i < len; ++i) v(i) = d[i];
      return v;
    }
  };
  Arg args[5] = {load(0), load(1), load(2), load(3), load(4)};
  var out = stan::math::wiener_lpdf<false>(args[0], args[1], args[2], args[3],
                                           args[4]);
  const double value = out.val();
  if (pass == WienerPass::Value) return value;
  if (pass == WienerPass::Seeded) {
    var seeded = out * ctx.out_adj;
    stan::math::grad(seeded.vi_);
  } else {
    stan::math::grad(out.vi_);
  }
  auto adj = [&](int k, int64_t i) -> double {
    if constexpr (Scalar) {
      (void)i;
      return args[k].adj();
    } else {
      if (args[k].size() == 0) return 0.0;
      return args[k](ctx.in[k].len == 1 ? 0 : i).adj();
    }
  };
  double* stash = ctx.scratch;
  for (int k = 0; k < 5; ++k) {
    const int64_t len = ctx.in[k].len;
    const bool is_act = (active & (1u << k)) != 0;
    if (pass == WienerPass::Partials) {
      for (int64_t i = 0; i < len; ++i) stash[i] = is_act ? adj(k, i) : 0.0;
      stash += len;
    } else if (is_act && ctx.in_adj[k].data) {
      for (int64_t i = 0; i < len; ++i) ctx.in_adj[k].data[i] += adj(k, i);
    }
  }
  return value;
}
// The classic density and its partials in double (wiener_math.hpp), without
// a tape. False when Stan Math would throw, when an argument is empty or on
// the edge of its domain (beta = 0 or 1, y = inf), when the seed or the
// value or a partial is not finite: wiener_run_as then gives Stan Math's own
// message, value or NaN.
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
  std::vector<double> seeded;
  if (pass == WienerPass::Seeded) seeded.resize(total);
  double* sums = pass == WienerPass::Seeded ? seeded.data() : ctx.scratch;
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
  return wiener_extent(ctx) == 1 ? wiener_run_as<true>(ctx, active, pass)
                                 : wiener_run_as<false>(ctx, active, pass);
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
// Every argument is a vector of var, whatever the lane count and the
// activity mask, so each function has one instantiation on the tape. One
// vectorized call keeps Stan Math's argument checks in its order over all
// lanes, and its indexed error messages. A one-lane call that throws is
// checked again with double arguments (wiener_packed_eval), for the scalar
// message.
template <typename A>
auto wiener_packed_call(WienerKind kind, int nargs, const A& y, const A* p,
                        double precision) {
  namespace sm = stan::math;
  if (kind == WienerKind::Lcdf)
    return nargs == 5
               ? sm::wiener_lcdf_unnorm<false>(y, p[0], p[1], p[2], p[3],
                                               precision)
               : sm::wiener_lcdf_unnorm<false>(y, p[0], p[1], p[2], p[3], p[4],
                                               p[5], p[6], precision);
  if (kind == WienerKind::Lccdf)
    return nargs == 5
               ? sm::wiener_lccdf_unnorm<false>(y, p[0], p[1], p[2], p[3],
                                                precision)
               : sm::wiener_lccdf_unnorm<false>(y, p[0], p[1], p[2], p[3], p[4],
                                                p[5], p[6], precision);
  if (nargs == 6)
    return sm::wiener_lpdf<false>(y, p[0], p[1], p[2], p[3], p[4], precision);
  return sm::wiener_lpdf<false>(y, p[0], p[1], p[2], p[3], p[4], p[5], p[6],
                                precision);
}
// Writes the value and, when `partials` is set, the partial of every packed
// entry (zero for an inactive y, whose var is only there to share the
// instantiation).
double wiener_packed_eval_vector(const KernelCtx& ctx, double* partials) {
  using stan::math::var;
  const int nargs = ctx.idata[0];
  const int64_t lanes = ctx.idata[1];
  const bool y_active = (ctx.idata[2] & 1) != 0;
  const WienerKind kind = static_cast<WienerKind>(ctx.idata[4]);
  const double* in = ctx.in[0].data;
  stan::math::nested_rev_autodiff nested;
  auto load = [&](int k) {
    VarV v(lanes);
    for (int64_t i = 0; i < lanes; ++i) v(i) = in[k * lanes + i];
    return v;
  };
  VarV y = load(0);
  VarV p[7];
  for (int k = 1; k < nargs; ++k) p[k - 1] = load(k);
  var out = wiener_packed_call(kind, nargs, y, p, ctx.in[1].data[0]);
  if (!partials) return out.val();
  stan::math::grad(out.vi_);
  for (int64_t i = 0; i < lanes; ++i) {
    if (y_active) partials[i] = y(i).adj();
    for (int k = 1; k < nargs; ++k) partials[k * lanes + i] = p[k - 1](i).adj();
  }
  return out.val();
}
// Stan Math names a vector argument's element in its messages ("Boundary
// separation[1] is ...") and a scalar argument without an index. When a
// one-lane call throws, its arguments go through the same function as
// doubles, which throws the message that a scalar call would give. A
// second instantiation on the tape for one lane would cost GCC about 10 s
// to compile.
double wiener_packed_eval(const KernelCtx& ctx, double* partials) {
  try {
    return wiener_packed_eval_vector(ctx, partials);
  } catch (const std::exception&) {
    if (ctx.idata[1] != 1) throw;
    const double* in = ctx.in[0].data;
    double p[7];
    for (int k = 1; k < ctx.idata[0]; ++k) p[k - 1] = in[k];
    (void)wiener_packed_call(static_cast<WienerKind>(ctx.idata[4]),
                             ctx.idata[0], in[0], p, ctx.in[1].data[0]);
    throw;
  }
}
// The seven-parameter density in double, lane by lane (wiener_math.hpp):
// no tape, the fixed hcubature, and no integral for the partial of an
// inactive argument. A lane with sw = st0 = 0 takes the five-parameter
// density, as in Stan Math, and sums apart from the others in the same order.
// False, with nothing written, when Stan Math would throw: then
// wiener_packed_eval throws its message.
bool wiener7_packed_double(const KernelCtx& ctx, double* partials,
                           double* value) {
  using wiener::kSt0;
  using wiener::kSw;
  const int64_t lanes = ctx.idata[1];
  const unsigned active = (unsigned)ctx.idata[2];
  const double* in = ctx.in[0].data;
  const double precision = ctx.in[1].data[0];
  if (lanes < 1) return false;
  double arg[8];
  const auto load = [&](int64_t i) {
    for (int k = 0; k < 8; ++k) arg[k] = in[k * lanes + i];
  };
  for (int64_t i = 0; i < lanes; ++i) {
    load(i);
    if (!wiener::wiener7_arguments_valid(arg)) return false;
  }
  double five = 0.0, seven = 0.0;
  for (int64_t i = 0; i < lanes; ++i) {
    load(i);
    double g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (arg[kSw] == 0 && arg[kSt0] == 0) {
      if (!partials) {
        five += stan::math::wiener_lpdf<false>(arg[0], arg[1], arg[2], arg[3],
                                               arg[4], arg[5], precision);
        continue;
      }
      using stan::math::var;
      stan::math::nested_rev_autodiff nested;
      var v[6];
      for (int k = 0; k < 6; ++k) v[k] = arg[k];
      var out = stan::math::wiener_lpdf<false>(v[0], v[1], v[2], v[3], v[4],
                                               v[5], precision);
      stan::math::grad(out.vi_);
      for (int k = 0; k < 6; ++k) g[k] = (active >> k) & 1u ? v[k].adj() : 0.0;
      five += out.val();
    } else {
      seven += wiener::wiener7_lpdf_lane(arg, precision, active,
                                         partials ? g : nullptr);
    }
    if (partials)
      for (int k = 0; k < 8; ++k) partials[k * lanes + i] = g[k];
  }
  *value = five + seven;
  return true;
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
  double value;
  const bool seven = ctx.idata[0] == 8 &&
                     static_cast<WienerKind>(ctx.idata[4]) == WienerKind::Lpdf;
  if (!seven || !wiener7_packed_double(ctx, partials, &value))
    value = wiener_packed_eval(ctx, partials);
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
