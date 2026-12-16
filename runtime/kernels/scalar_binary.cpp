// Two-argument scalar math through stan-math's own var overloads, from
// STANLI_SCALAR_BINARY_LIST (optable.hpp). One nested tape per backward
// call; the forward is the prim double call, which is the identical
// computation the var overload's value constructor runs. fmax and fmin are
// the exception on the backward side: they return one of their operands,
// so their backward routes the adjoint directly (extremum_bwd below).
//
// Elementwise with scalar broadcast, like the arithmetic binaries in
// eltwise_expr.cpp. Lanes are created ascending, so the reverse sweep
// fires their callbacks descending -- the order the per-element varis of
// stan-math's apply_scalar_binary fire in CmdStan's generated C++, which
// is what makes a broadcast scalar's adjoint accumulate in the same
// order there and here.
#include <stanli/adjoint_rules.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/optable.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/as_value_array_or_scalar.hpp>
#include <stan/math/prim/fun/atan2.hpp>
#include <stan/math/prim/fun/bessel_first_kind.hpp>
#include <stan/math/prim/fun/bessel_second_kind.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/binary_log_loss.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/ceil.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/divide.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/falling_factorial.hpp>
#include <stan/math/prim/fun/fdim.hpp>
#include <stan/math/prim/fun/floor.hpp>
#include <stan/math/prim/fun/fmax.hpp>
#include <stan/math/prim/fun/fmin.hpp>
#include <stan/math/prim/fun/fmod.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/hypergeometric_1F0.hpp>
#include <stan/math/prim/fun/hypot.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/ldexp.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/lmgamma.hpp>
#include <stan/math/prim/fun/lmultiply.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/log_falling_factorial.hpp>
#include <stan/math/prim/fun/log_inv_logit_diff.hpp>
#include <stan/math/prim/fun/log_rising_factorial.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/modified_bessel_first_kind.hpp>
#include <stan/math/prim/fun/modified_bessel_second_kind.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/owens_t.hpp>
#include <stan/math/prim/fun/pow.hpp>
#include <stan/math/prim/fun/rising_factorial.hpp>
#include <stan/math/prim/fun/sin.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/to_int.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/abs.hpp>
#include <stan/math/rev/fun/atan2.hpp>
#include <stan/math/rev/fun/bessel_first_kind.hpp>
#include <stan/math/rev/fun/bessel_second_kind.hpp>
#include <stan/math/rev/fun/beta.hpp>
#include <stan/math/rev/fun/binary_log_loss.hpp>
#include <stan/math/rev/fun/ceil.hpp>
#include <stan/math/rev/fun/divide.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/rev/fun/fabs.hpp>
#include <stan/math/rev/fun/falling_factorial.hpp>
#include <stan/math/rev/fun/fdim.hpp>
#include <stan/math/rev/fun/floor.hpp>
#include <stan/math/rev/fun/fmax.hpp>
#include <stan/math/rev/fun/fmin.hpp>
#include <stan/math/rev/fun/fmod.hpp>
#include <stan/math/rev/fun/gamma_p.hpp>
#include <stan/math/rev/fun/gamma_q.hpp>
#include <stan/math/rev/fun/hypergeometric_1F0.hpp>
#include <stan/math/rev/fun/hypot.hpp>
#include <stan/math/rev/fun/inv.hpp>
#include <stan/math/rev/fun/is_inf.hpp>
#include <stan/math/rev/fun/lbeta.hpp>
#include <stan/math/rev/fun/ldexp.hpp>
#include <stan/math/rev/fun/lgamma.hpp>
#include <stan/math/rev/fun/lmgamma.hpp>
#include <stan/math/rev/fun/lmultiply.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/log1p.hpp>
#include <stan/math/rev/fun/log1p_exp.hpp>
#include <stan/math/rev/fun/log_falling_factorial.hpp>
#include <stan/math/rev/fun/log_inv_logit_diff.hpp>
#include <stan/math/rev/fun/log_rising_factorial.hpp>
#include <stan/math/rev/fun/log_sum_exp.hpp>
#include <stan/math/rev/fun/modified_bessel_first_kind.hpp>
#include <stan/math/rev/fun/modified_bessel_second_kind.hpp>
#include <stan/math/rev/fun/multiply_log.hpp>
#include <stan/math/rev/fun/owens_t.hpp>
#include <stan/math/rev/fun/pow.hpp>
#include <stan/math/rev/fun/rising_factorial.hpp>
#include <stan/math/rev/fun/sin.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#include <stan/math/rev/fun/square.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/functor/partials_propagator.hpp>
#include <stan/math/rev/meta.hpp>

#include <cmath>
#include <type_traits>
#include <vector>

namespace stanli {
namespace {

using stan::math::var;
using VecVar = std::vector<var>;

template <typename F>
void binary_fwd(KernelCtx& ctx, F&& f) {
  const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = f(ctx.in[0].data[s0 ? 0 : i], ctx.in[1].data[s1 ? 0 : i]);
}

// A data argument binds as double, not a promoted var: stan-math's mixed
// overloads are what CmdStan's generated code calls when one side is
// data, and for the selection functions the distinction is observable --
// fmax's var,double overload gives ties to the var, its var,var overload
// gives them to b. Whether a side is data comes from the adjoint slot:
// no in_adj means nothing upstream ever propagates to it.
template <bool A0, bool A1, typename F>
void binary_bwd_typed(KernelCtx& ctx, F&& f) {
  using T0 = std::conditional_t<A0, var, double>;
  using T1 = std::conditional_t<A1, var, double>;
  const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
  const int64_t n = ctx.out.len;
  stan::math::nested_rev_autodiff nested;
  // A broadcast scalar is ONE var shared across lanes, so per-lane
  // partials accumulate into a single adjoint, exactly as stan-math's
  // scalar-vs-vector overloads accumulate theirs.
  // These handle/value buffers live exactly as long as the nested tape. Arena
  // allocation keeps the same construction and reverse order without three
  // small heap allocations for every scalar CALL.
  std::vector<T0, stan::math::arena_allocator<T0>> a;
  std::vector<T1, stan::math::arena_allocator<T1>> b;
  std::vector<var, stan::math::arena_allocator<var>> y;
  a.reserve(s0 ? 1 : n);
  b.reserve(s1 ? 1 : n);
  y.reserve(n);
  if (s0) a.emplace_back(ctx.in[0].data[0]);
  if (s1) b.emplace_back(ctx.in[1].data[0]);
  for (int64_t i = 0; i < n; ++i) {
    if (!s0) a.emplace_back(ctx.in[0].data[i]);
    if (!s1) b.emplace_back(ctx.in[1].data[i]);
    y.push_back(f(a[s0 ? 0 : i], b[s1 ? 0 : i]));
  }
  // Seed the existing tape directly, without building sum(y[i] * dout[i]).
  // That graph's reverse sweep deposits dout[i] in descending lane order
  // before any function callbacks run. Preserve both the order (selection
  // functions can return the same broadcast var in several lanes) and +=
  // semantics (including signed zero), then run Stan's own reverse sweep.
  const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t i = n; i-- > 0;) y[i].adj() += dout[i];
  stan::math::grad();
  if constexpr (A0) {
    for (size_t i = 0; i < a.size(); ++i) ctx.in_adj[0].data[i] += a[i].adj();
  }
  if constexpr (A1) {
    for (size_t i = 0; i < b.size(); ++i) ctx.in_adj[1].data[i] += b[i].adj();
  }
}

template <typename F>
void binary_bwd(KernelCtx& ctx, F&& f) {
  const bool a0 = ctx.in_adj[0].data != nullptr;
  const bool a1 = ctx.in_adj[1].data != nullptr;
  if (a0 && a1) {
    binary_bwd_typed<true, true>(ctx, f);
  } else if (a0) {
    binary_bwd_typed<true, false>(ctx, f);
  } else if (a1) {
    binary_bwd_typed<false, true>(ctx, f);
  }
}

// fmax/fmin without a tape. stan-math's overloads return one of the operand
// vars (or a fresh constant), so the nested tape above only moves each
// lane's seed onto the operand that won, as extremum_route decides. This
// reproduces that tape's arithmetic exactly:
//  - each operand's adjoint starts from a fresh vari's +0.0 and is added to
//    the slot once, so a losing lane still adds +0.0 and a -0.0 seed
//    becomes +0.0;
//  - a broadcast operand sums its winning lanes in descending order, the
//    order in which binary_bwd_typed seeds them;
//  - a lane with two NaN operands assigns NaN to each active operand after
//    all seeds land, which leaves that operand's adjoint NaN;
//  - all of a's adjoints are added before b's, which matters when both
//    input slots share one adjoint.
// The kernel needs no scratch: every decision reads only the inputs.
template <bool Maximum>
void extremum_side(const KernelCtx& ctx, int side, bool a_active,
                   bool b_active) {
  const ExtremumRoute own = side == 0 ? ExtremumRoute::kA : ExtremumRoute::kB;
  const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
  const int64_t n = ctx.out.len;
  const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  const double* x = ctx.in[0].data;
  const double* y = ctx.in[1].data;
  double* adj = ctx.in_adj[side].data;
  const auto route = [&](int64_t i) {
    return extremum_route(Maximum, a_active, b_active, x[s0 ? 0 : i],
                          y[s1 ? 0 : i]);
  };
  if (ctx.in[side].len == 1) {
    double sum = 0.0;
    bool poisoned = false;
    for (int64_t i = n; i-- > 0;) {
      const ExtremumRoute r = route(i);
      if (r == own)
        sum += dout[i];
      else if (r == ExtremumRoute::kBothNaN)
        poisoned = true;
    }
    adj[0] += poisoned ? stan::math::NOT_A_NUMBER : sum;
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    const ExtremumRoute r = route(i);
    double lane = 0.0;
    if (r == own)
      lane += dout[i];
    else if (r == ExtremumRoute::kBothNaN)
      lane = stan::math::NOT_A_NUMBER;
    adj[i] += lane;
  }
}

template <bool Maximum>
void extremum_bwd(KernelCtx& ctx) {
  const bool a0 = ctx.in_adj[0].data != nullptr;
  const bool a1 = ctx.in_adj[1].data != nullptr;
  if (a0) extremum_side<Maximum>(ctx, 0, a0, a1);
  if (a1) extremum_side<Maximum>(ctx, 1, a0, a1);
}

// The selection functions take the direct backward; the discarded branch
// keeps their nested-tape instantiation out of the binary. A model's
// log_inv_logit_diff runs runtime/stdlib's @vjp function. The opcode is
// left for two cases: a call whose sizes Stan Math's check rejects, and a
// call in a solver callback, which calls Stan Math's function because the
// solver's AD cannot run a pullback (stdlib_reaches_vjp). The callback's
// gradient comes from the generic nested-tape backward below.
template <uint16_t Code, typename F>
void binary_bwd_for(KernelCtx& ctx, F&& f) {
  if constexpr (Code == OP_FMAX)
    extremum_bwd<true>(ctx);
  else if constexpr (Code == OP_FMIN)
    extremum_bwd<false>(ctx);
  else if constexpr (Code == OP_LOG_MODIFIED_BESSEL_1) {
    if (!ctx.in_adj[0].data && ctx.in_adj[1].data) {
      const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
      const int64_t n = ctx.out.len;
      bool all_zero_order = true;
      for (int64_t i = 0; i < (s0 ? 1 : n); ++i) {
        if (ctx.in[0].data[i] != 0.0) {
          all_zero_order = false;
          break;
        }
      }
      if (all_zero_order) {
        const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
        if (s1) {
          const double deriv = log_bessel_i0_deriv(ctx.in[1].data[0]);
          double acc = 0.0;
          for (int64_t i = n; i-- > 0;) acc += dout[i];
          if (acc != 0.0) ctx.in_adj[1].data[0] += acc * deriv;
        } else {
          for (int64_t i = n; i-- > 0;) {
            const double d = dout[i];
            if (d != 0.0)
              ctx.in_adj[1].data[i] +=
                  d * log_bessel_i0_deriv(ctx.in[1].data[i]);
          }
        }
        return;
      }
    }
    binary_bwd(ctx, f);
  } else
    binary_bwd(ctx, f);
}

constexpr bool direct_binary_backward(uint16_t code) {
  return code == OP_FMAX || code == OP_FMIN || code == OP_LOG_INV_LOGIT_DIFF;
}

#define STANLI_DEFINE_BINARY(code, name, fn)                                  \
  void name##_2fwd(KernelCtx& ctx) {                                          \
    binary_fwd(ctx, [](double x, double z) { return stan::math::fn(x, z); }); \
  }                                                                           \
  void name##_2bwd(KernelCtx& ctx) {                                          \
    /* Generic on purpose: each side is var or double per the dispatch     */ \
    /* above, so stan-math picks the same overload CmdStan's C++ would.    */ \
    binary_bwd_for<code>(ctx, [](const auto& x, const auto& z) -> var {       \
      return stan::math::fn(x, z);                                            \
    });                                                                       \
  }
STANLI_SCALAR_BINARY_LIST(STANLI_DEFINE_BINARY)
#undef STANLI_DEFINE_BINARY

// An int argument arrives in an ordinary double slot, holding the exact
// integer it was declared with. Rounding rather than truncating keeps a
// value that took a detour through arithmetic (a loop bound, a size)
// landing on the integer it names.
int as_int(double v) { return static_cast<int>(std::llround(v)); }

void binary_integer_fwd(KernelCtx& ctx, uint16_t opcode) {
  const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = static_cast<double>(evaluate_integer_binary_builtin(
        opcode, as_int(ctx.in[0].data[s0 ? 0 : i]),
        as_int(ctx.in[1].data[s1 ? 0 : i])));
}

void binary_integer_bwd(KernelCtx&) {}

void to_int_fwd(KernelCtx& ctx) {
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = stan::math::to_int(ctx.in[0].data[i]);
}

#define STANLI_DEFINE_BINARY_INTEGER(code, name, fn) \
  void name##_2ifwd(KernelCtx& ctx) { binary_integer_fwd(ctx, code); }
STANLI_SCALAR_BINARY_INTEGER_LIST(STANLI_DEFINE_BINARY_INTEGER)
#undef STANLI_DEFINE_BINARY_INTEGER

// Which lane of the int argument pairs with output lane i.
//
// Flat order agrees between the two sides everywhere but one place: an
// int array's last two extents are row-major, a matrix's are
// column-major. stan-math's apply_scalar_binary walks the matrix a row at
// a time against the array's outer index, so `ldexp(m, n)` on a 2x2
// matrix and an array[2, 2] int pairs n[i][j] with m(i, j) -- the
// off-diagonals would swap under a flat pairing. The lowering passes rows
// and cols in idata for exactly that combination; everywhere else the
// orders coincide and there is nothing to undo.
struct IntLane {
  bool broadcast = false;
  int64_t rows = 0, cols = 0;  // 0 when the flat orders already agree

  static IntLane of(const KernelCtx& ctx, const Desc& ints) {
    IntLane lane;
    lane.broadcast = ints.len == 1;
    if (ctx.n_idata == 2) {
      lane.rows = ctx.idata[0];
      lane.cols = ctx.idata[1];
    }
    return lane;
  }
  int64_t operator()(int64_t i) const {
    if (broadcast) return 0;
    if (rows == 0) return i;
    const int64_t elem = rows * cols, block = i / elem, off = i % elem;
    return block * elem + (off % rows) * cols + off / rows;
  }
};

// The int side never carries an adjoint -- Stan integers are data -- so
// unlike binary_bwd there is nothing to dispatch on: one nested tape, one
// var per real lane. Lanes are created ascending for the same reason the
// var,var kernel does it.
template <bool IntFirst, typename F>
void binary_int_bwd(KernelCtx& ctx, F&& f) {
  const Desc& re = ctx.in[IntFirst ? 1 : 0];
  const Desc& iv = ctx.in[IntFirst ? 0 : 1];
  double* re_adj = ctx.in_adj[IntFirst ? 1 : 0].data;
  if (!re_adj) return;
  const IntLane lane = IntLane::of(ctx, iv);
  const bool rs = re.len == 1;
  const int64_t n = ctx.out.len;
  stan::math::nested_rev_autodiff nested;
  VecVar a, y;
  a.reserve(rs ? 1 : n);
  y.reserve(n);
  if (rs) a.emplace_back(re.data[0]);
  for (int64_t i = 0; i < n; ++i) {
    if (!rs) a.emplace_back(re.data[i]);
    y.push_back(f(a[rs ? 0 : i], as_int(iv.data[lane(i)])));
  }
  var seeded = 0.0;
  const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t i = 0; i < n; ++i) seeded += y[i] * dout[i];
  stan::math::grad(seeded.vi_);
  for (size_t i = 0; i < a.size(); ++i) re_adj[i] += a[i].adj();
}

template <bool IntFirst, typename F>
void binary_int_fwd(KernelCtx& ctx, F&& f) {
  const Desc& re = ctx.in[IntFirst ? 1 : 0];
  const Desc& iv = ctx.in[IntFirst ? 0 : 1];
  const IntLane lane = IntLane::of(ctx, iv);
  const bool rs = re.len == 1;
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = f(re.data[rs ? 0 : i], as_int(iv.data[lane(i)]));
}

// Both macros hand their lambda (real, int) and put the two back in the
// function's own order, so the kernel templates stay ignorant of it.
#define STANLI_DEFINE_BINARY_INT_FIRST(code, name, fn)                  \
  void name##_2fwd(KernelCtx& ctx) {                                    \
    binary_int_fwd<true>(                                               \
        ctx, [](double x, int k) { return stan::math::fn(k, x); });     \
  }                                                                     \
  void name##_2bwd(KernelCtx& ctx) {                                    \
    binary_int_bwd<true>(                                               \
        ctx, [](const var& x, int k) { return stan::math::fn(k, x); }); \
  }
STANLI_SCALAR_BINARY_INT_FIRST_LIST(STANLI_DEFINE_BINARY_INT_FIRST)
#undef STANLI_DEFINE_BINARY_INT_FIRST

#define STANLI_DEFINE_BINARY_INT_SECOND(code, name, fn)                 \
  void name##_2fwd(KernelCtx& ctx) {                                    \
    binary_int_fwd<false>(                                              \
        ctx, [](double x, int k) { return stan::math::fn(x, k); });     \
  }                                                                     \
  void name##_2bwd(KernelCtx& ctx) {                                    \
    binary_int_bwd<false>(                                              \
        ctx, [](const var& x, int k) { return stan::math::fn(x, k); }); \
  }
STANLI_SCALAR_BINARY_INT_SECOND_LIST(STANLI_DEFINE_BINARY_INT_SECOND)
#undef STANLI_DEFINE_BINARY_INT_SECOND

}  // namespace

void register_scalar_binary_kernels() {
#define STANLI_REGISTER_BINARY(code, name, fn)                        \
  {                                                                   \
    Kernel k{name##_2fwd, name##_2bwd, nullptr};                      \
    k.derivative_mechanism =                                          \
        direct_binary_backward(code) ? "closed form" : "nested_tape"; \
    register_kernel(code, k);                                         \
  }
  STANLI_SCALAR_BINARY_LIST(STANLI_REGISTER_BINARY)
  STANLI_SCALAR_BINARY_INT_FIRST_LIST(STANLI_REGISTER_BINARY)
  STANLI_SCALAR_BINARY_INT_SECOND_LIST(STANLI_REGISTER_BINARY)
#undef STANLI_REGISTER_BINARY
#define STANLI_REGISTER_INTEGER_BINARY(code, name, fn) \
  register_kernel(code, Kernel{name##_2ifwd, binary_integer_bwd, nullptr});
  STANLI_SCALAR_BINARY_INTEGER_LIST(STANLI_REGISTER_INTEGER_BINARY)
#undef STANLI_REGISTER_INTEGER_BINARY
  register_kernel(OP_TO_INT, Kernel{to_int_fwd, binary_integer_bwd, nullptr});
}

}  // namespace stanli
