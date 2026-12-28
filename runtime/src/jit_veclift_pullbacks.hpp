// Shared scalar (Type::F64) and SIMD (Type::F64V) AD pullback emitters for
// the veclift JIT backends (jit_veclift_ops.cpp, jit_veclift_vec.cpp,
// jit_veclift_block.cpp). Each formula matches runtime/include/stanli/
// stanlir_semantics.hpp and optable.hpp operation for operation.
#ifndef STANLI_JIT_VECLIFT_PULLBACKS_HPP
#define STANLI_JIT_VECLIFT_PULLBACKS_HPP

#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>

#include <veclift/ir.hpp>

#include <cstdint>
#include <functional>
#include <limits>
#include <type_traits>

namespace stanli {
namespace ir {
namespace cppjit {

namespace mj = ::veclift;

// Type-polymorphic select matching `cond ? a : b` on F64 or F64V.
inline mj::Value pb_select(mj::Builder& b, mj::Type type, mj::Value cond,
                           mj::Value a, mj::Value z) {
  return type == mj::Type::F64V ? b.vselect(cond, a, z) : b.select(cond, a, z);
}

// Exact IEEE fmax/fmin value (NaN + signed zero) on F64 or F64V.
template <typename ConstFn>
inline mj::Value emit_extremum_value(mj::Builder& b, mj::Type type,
                                     ConstFn&& cnst, bool is_max, mj::Value x,
                                     mj::Value z) {
  const mj::Type it = type == mj::Type::F64V ? mj::Type::I64V : mj::Type::I64;
  const mj::Value z_nan = b.cmp(mj::Cond::Ne, z, z);
  const mj::Value cmp = b.cmp(is_max ? mj::Cond::Gt : mj::Cond::Lt, x, z);
  const mj::Value zero = cnst(0.0);
  const mj::Value bz =
      b.band(b.cmp(mj::Cond::Eq, x, zero), b.cmp(mj::Cond::Eq, z, zero));
  const mj::Value xb = b.bitcast(x, it), zb = b.bitcast(z, it);
  const mj::Value zp = b.bitcast(is_max ? b.band(xb, zb) : b.bor(xb, zb), type);
  return pb_select(b, type, z_nan, x,
                   pb_select(b, type, bz, zp, pb_select(b, type, cmp, x, z)));
}

// Exact fmax/fmin adjoint update (matching extremum_rule + law == 1).
template <typename ConstFn, typename AccAFn, typename AccBFn, typename SetAFn,
          typename SetBFn>
inline void emit_extremum_pullback(mj::Builder& b, mj::Type type,
                                   ConstFn&& cnst, bool is_max, uint8_t law,
                                   mj::Value x, mj::Value y, mj::Value t,
                                   bool write_a, bool write_b, AccAFn&& acc_a,
                                   AccBFn&& acc_b, SetAFn&& set_a,
                                   SetBFn&& set_b) {
  const bool aa = law == 0 || (law & 1u), bb = law == 0 || (law & 2u);
  const bool ge = law == 1;
  const mj::Value xn = b.cmp(mj::Cond::Ne, x, x),
                  yn = b.cmp(mj::Cond::Ne, y, y);
  const mj::Value bn = b.band(xn, yn);
  const mj::Value beats = b.cmp(is_max ? (ge ? mj::Cond::Ge : mj::Cond::Gt)
                                       : (ge ? mj::Cond::Le : mj::Cond::Lt),
                                x, y);
  const mj::Value aw = b.bor(yn, b.band(b.cmp(mj::Cond::Eq, x, x), beats));
  const mj::Value nan_v = cnst(std::numeric_limits<double>::quiet_NaN());
  if (write_a && aa) {
    const mj::Value c = acc_a();
    const mj::Value r =
        pb_select(b, type, aw, b.add(c, t), ge ? b.add(c, cnst(0.0)) : c);
    set_a(pb_select(b, type, bn, nan_v, r));
  }
  if (write_b && bb) {
    const mj::Value c = acc_b();
    set_b(
        pb_select(b, type, bn, nan_v, pb_select(b, type, aw, c, b.add(c, t))));
  }
}

void h_pow_pb1(double* ca, double* cb, double a, double b, double y, double t,
               int32_t law, int32_t ow) noexcept;

// Shared hot/cold pow_rule emitter (matching h_adj_bin_of<Pow> / pow_rule).
template <typename BlockFn, typename ColdBlockFn, typename CfFn,
          typename IntoAFn, typename IntoBFn, typename LogFn,
          typename ColdCallFn>
inline void emit_pow_pullback(mj::Builder& b, BlockFn&& mk_block,
                              ColdBlockFn&& mk_cold, CfFn&& cnst, mj::Value a,
                              mj::Value bx, mj::Value yk, mj::Value t,
                              bool act_a, bool act_b, IntoAFn&& into_a,
                              IntoBFn&& into_b, LogFn&& log_fn,
                              ColdCallFn&& cold_call) {
  const mj::Value z = cnst(0.0);
  const mj::Value dmin = cnst(std::numeric_limits<double>::min());
  const mj::Value m = b.mul(t, yk);
  const mj::Value tiny = b.bor(
      b.cmp(mj::Cond::Lt, b.abs(yk), dmin),
      b.band(b.cmp(mj::Cond::Ne, t, z), b.cmp(mj::Cond::Lt, b.abs(m), dmin)));
  const mj::Value sub =
      b.band(b.band(tiny, b.cmp(mj::Cond::Gt, a, z)),
             b.band(b.cmp(mj::Cond::Lt, a, cnst(1.0)),
                    b.cmp(mj::Cond::Lt, b.abs(bx),
                          cnst(std::numeric_limits<double>::infinity()))));
  const mj::Block hot = mk_block(), cold = mk_cold(), next = mk_block();
  b.br_cond(b.bor(b.cmp(mj::Cond::Eq, a, z), sub), cold, {}, hot, {});
  b.set_block(hot);
  if (act_a) into_a(b.div(b.mul(m, bx), a));
  if (act_b) into_b(b.mul(m, log_fn(a)));
  b.br(next);
  b.set_block(cold);
  cold_call();
  b.br(next);
  b.set_block(next);
}

// div_partials (kDivSafeGrouping) and div_partials_replay (optable.hpp).
// Note: b2 = b * b is never negative for non-NaN b, so (b2 > 0) & (b2 < inf)
// is equivalent to std::isfinite(b2) & (b2 != 0.0) (and avoids fabs(b2)).
template <typename ConstFn, typename AFn, typename YFn>
inline void emit_div_partials(mj::Builder& b, mj::Type type, ConstFn&& cnst,
                              mj::Value t, AFn&& a_fn, mj::Value z, YFn&& y_fn,
                              uint8_t law, mj::Value* pa_out,
                              mj::Value* pb_out) {
  constexpr double kPbInf = std::numeric_limits<double>::infinity();
  const mj::Value pa = b.div(t, z);
  if (pa_out) *pa_out = pa;
  if (!pb_out) return;
  if (law == kDivSafeGrouping) {
    // div_partials: db = -out * (out == 0 ? u : u / b).
    const mj::Value y = y_fn();
    const mj::Value sel =
        pb_select(b, type, b.cmp(mj::Cond::Eq, y, cnst(0.0)), t, pa);
    *pb_out = b.mul(b.neg(y), sel);
  } else {
    // div_partials_replay: (b2 > 0 && b2 < inf) ? -(t a) / b2 : -(t/b)(a/b).
    const mj::Value a = a_fn();
    const mj::Value b2 = b.mul(z, z);
    const mj::Value squared = b.div(b.neg(b.mul(t, a)), b2);
    const mj::Value split = b.mul(b.neg(pa), b.div(a, z));
    const mj::Value ok = b.band(b.cmp(mj::Cond::Gt, b2, cnst(0.0)),
                                b.cmp(mj::Cond::Lt, b2, cnst(kPbInf)));
    *pb_out = pb_select(b, type, ok, squared, split);
  }
}

// Emits the partial contributions (pa, pb) for binary_pullback_of<bo>
// (Add, Sub, Mul, Div, MultiplyLog). Sets *sub_b = (bo == BinaryOp::Sub) so
// callers preserve IEEE signed-zero semantics (acc - pb vs acc + pb).
// Only computes pa/pb when the corresponding output pointer is non-null.
template <typename ConstFn, typename AFn, typename ZFn, typename YFn,
          typename UnaryCallFn>
inline bool emit_binary_partials(mj::Builder& b, mj::Type type, ConstFn&& cnst,
                                 BinaryOp bo, uint8_t law, mj::Value t,
                                 AFn&& a_fn, ZFn&& z_fn, YFn&& y_fn,
                                 UnaryCallFn&& log_fn, mj::Value* pa_out,
                                 mj::Value* pb_out, bool* sub_b) {
  if (sub_b) *sub_b = (bo == BinaryOp::Sub);
  switch (bo) {
    case BinaryOp::Add:
    case BinaryOp::Sub:
      if (pa_out) *pa_out = t;
      if (pb_out) *pb_out = t;
      return true;
    case BinaryOp::Mul:
      if (pa_out) *pa_out = b.mul(t, z_fn());
      if (pb_out) *pb_out = b.mul(t, a_fn());
      return true;
    case BinaryOp::Div:
      emit_div_partials(b, type, cnst, t, a_fn, z_fn(), y_fn, law, pa_out,
                        pb_out);
      return true;
    case BinaryOp::MultiplyLog: {
      const mj::Value z = z_fn();
      if (pa_out) {
        if constexpr (std::is_same_v<std::decay_t<UnaryCallFn>,
                                     std::nullptr_t>) {
          return false;
        } else {
          *pa_out = b.mul(t, log_fn(z));
        }
      }
      if (pb_out) *pb_out = b.div(b.mul(t, a_fn()), z);
      return true;
    }
    default:
      return false;
  }
}

inline bool has_inline_unary_pullback(UnaryOp u) {
  return u == UnaryOp::Neg || u == UnaryOp::Exp || u == UnaryOp::Log ||
         u == UnaryOp::Log1m || u == UnaryOp::Square || u == UnaryOp::Sqrt ||
         u == UnaryOp::Atan || u == UnaryOp::Asin || u == UnaryOp::Acos ||
         u == UnaryOp::Inv || u == UnaryOp::Fabs || u == UnaryOp::Log1p ||
         u == UnaryOp::Tan || u == UnaryOp::Logit || u == UnaryOp::Erfc;
}

// Type-polymorphic ops adapter feeding optable.hpp's shared *_pullback_ops
// helpers on F64 or F64V without duplicating formulas.
template <typename ConstFn>
struct MjPbOps {
  mj::Builder& b;
  mj::Type type;
  ConstFn& cnst;
  mj::Value constant(double c) const { return cnst(c); }
  mj::Value add(mj::Value a, mj::Value z) const { return b.add(a, z); }
  mj::Value sub(mj::Value a, mj::Value z) const { return b.sub(a, z); }
  mj::Value mul(mj::Value a, mj::Value z) const { return b.mul(a, z); }
  mj::Value div(mj::Value a, mj::Value z) const { return b.div(a, z); }
  mj::Value neg(mj::Value a) const { return b.neg(a); }
  mj::Value select_pos_finite(mj::Value v, mj::Value yes, mj::Value no) const {
    constexpr double kPbInf = std::numeric_limits<double>::infinity();
    const mj::Value ok = b.band(b.cmp(mj::Cond::Gt, v, cnst(0.0)),
                                b.cmp(mj::Cond::Lt, v, cnst(kPbInf)));
    return pb_select(b, type, ok, yes, no);
  }
  mj::Value select_lt_zero(mj::Value v, mj::Value yes, mj::Value no) const {
    return pb_select(b, type, b.cmp(mj::Cond::Lt, v, cnst(0.0)), yes, no);
  }
  mj::Value select_gt_zero(mj::Value v, mj::Value yes, mj::Value no) const {
    return pb_select(b, type, b.cmp(mj::Cond::Gt, v, cnst(0.0)), yes, no);
  }
  mj::Value select_isnan(mj::Value v, mj::Value yes, mj::Value no) const {
    return pb_select(b, type, b.cmp(mj::Cond::Ne, v, v), yes, no);
  }
};

// Emits `acc` updated by unary_pullback_of<u>(x, y, s, acc) on F64 or F64V.
// Returns an invalid mj::Value (without emitting IR) when the rule is not
// handled inline or needs an exp callback that was not supplied.
template <typename ConstFn, typename AccFn, typename XFn, typename YFn,
          typename UnaryCallFn>
inline mj::Value emit_unary_pullback_into(mj::Builder& b, mj::Type type,
                                          ConstFn&& cnst, UnaryOp u,
                                          mj::Value s, AccFn&& acc, XFn&& x,
                                          YFn&& y, UnaryCallFn&& exp_fn) {
  constexpr double kPbInf = std::numeric_limits<double>::infinity();
  MjPbOps<ConstFn> o{b, type, cnst};
  switch (u) {
    case UnaryOp::Neg:
      return b.sub(acc(), s);
    case UnaryOp::Exp:
      return b.add(acc(), b.mul(s, y()));
    case UnaryOp::Log:
      return b.add(acc(), b.div(s, x()));
    case UnaryOp::Log1m:
      return b.add(acc(), b.div(s, b.sub(x(), cnst(1.0))));
    case UnaryOp::Square:
      return b.add(acc(), b.mul(b.mul(s, cnst(2.0)), x()));
    case UnaryOp::Sqrt: {
      // acc += s / (2 y) unless y == 0 (then acc keeps its value).
      const mj::Value a = acc(), ry = y();
      const mj::Value t = b.add(a, b.div(s, b.mul(cnst(2.0), ry)));
      return pb_select(b, type, b.cmp(mj::Cond::Eq, ry, cnst(0.0)), a, t);
    }
    case UnaryOp::Atan: {
      // The OP_ATAN row: s / (1 + x x) while x x is finite, else s / x / x.
      const mj::Value a = acc(), rx = x();
      const mj::Value xx = b.mul(rx, rx);
      const mj::Value fin = b.cmp(mj::Cond::Lt, b.abs(xx), cnst(kPbInf));
      const mj::Value t =
          pb_select(b, type, fin, b.div(s, b.add(cnst(1.0), xx)),
                    b.div(b.div(s, rx), rx));
      return b.add(a, t);
    }
    case UnaryOp::Asin:
    case UnaryOp::Acos: {
      // OP_ASIN / OP_ACOS rows: ±(s / sqrt((1 - x) * (1 + x))).
      const mj::Value rx = x();
      const mj::Value d =
          b.div(s, b.sqrt(b.mul(b.sub(cnst(1.0), rx), b.add(cnst(1.0), rx))));
      return b.add(acc(), u == UnaryOp::Asin ? d : b.neg(d));
    }
    case UnaryOp::Inv:
      return b.add(acc(), inv_pullback_ops(o, x(), s));
    case UnaryOp::Fabs:
      return fabs_pullback_ops(o, acc(), x(), s);
    case UnaryOp::Log1p:
      return b.add(acc(), log1p_pullback_ops(o, x(), s));
    case UnaryOp::Tan:
      return b.add(acc(), tan_pullback_ops(o, y(), s));
    case UnaryOp::Logit:
      return b.add(acc(), logit_pullback_ops(o, x(), s));
    case UnaryOp::Erfc: {
      if constexpr (std::is_same_v<std::decay_t<UnaryCallFn>, std::nullptr_t>) {
        return mj::Value{};
      } else {
        // The OP_ERFC row: s * erfc_slope(x) (optable.hpp), operation for
        // operation. The slope is -2/sqrt(pi) * exp(-x x); for |x| > 2 the
        // rounding error e of x x is put back as exp(-x x) * (1 - e). It is
        // -0.0 where exp(-x x) underflows.
        const mj::Value a = acc(), rx = x();
        const mj::Value xx = b.mul(rx, rx);
        const mj::Value ex = exp_fn(b.neg(xx));
        const mj::Value k = cnst(-kTwoOverSqrtPi);
        const mj::Value c = b.mul(cnst(134217729.0), rx);
        const mj::Value xh = b.sub(c, b.sub(c, rx));
        const mj::Value xl = b.sub(rx, xh);
        const mj::Value e = b.add(
            b.add(b.sub(b.mul(xh, xh), xx), b.mul(b.mul(cnst(2.0), xh), xl)),
            b.mul(xl, xl));
        const mj::Value far = b.mul(k, b.mul(ex, b.sub(cnst(1.0), e)));
        const mj::Value near = b.mul(k, ex);
        mj::Value slope = pb_select(
            b, type, b.cmp(mj::Cond::Le, b.abs(rx), cnst(2.0)), near, far);
        slope = pb_select(b, type, b.cmp(mj::Cond::Eq, ex, cnst(0.0)),
                          cnst(-0.0), slope);
        return b.add(a, b.mul(s, slope));
      }
    }
    default:
      return mj::Value{};
  }
}

}  // namespace cppjit
}  // namespace ir
}  // namespace stanli

#endif
