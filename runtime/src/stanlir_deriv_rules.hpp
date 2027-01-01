// Single source of truth for local IR derivative emission shared by reverse AD
// (stanlir_ad.cpp) and forward-mode tangent cloning (stanlir_tangent.cpp).
// Formulas and constants match runtime/include/stanli/stanlir_semantics.hpp and
// runtime/include/stanli/block_math_special.hpp.
#ifndef STANLI_STANLIR_DERIV_RULES_HPP
#define STANLI_STANLIR_DERIV_RULES_HPP

#include <stanli/block_math_formulas.hpp>
#include <stanli/block_math_special.hpp>
#include <stanli/stanlir_builder.hpp>

#include <utility>

namespace stanli {
namespace ir {

// Result of emit_unary_ir_deriv.
enum class UnaryDerivStatus : uint8_t {
  Ok,          // valid derivative ValueId returned
  Zero,        // piecewise-constant / integer op (derivative is 0; returns {})
  Unsupported  // op lacks an inline IR derivative (e.g. Digamma, Table)
};

// Emits the local IR derivative `f'(x) * d` for `y = op(x)` using `b`.
// Shared by reverse AD (value-rule path, where `d` is the adjoint seed) and
// forward tangent cloning (where `d` is `dx` and `forward_tangent = true`).
inline ValueId emit_unary_ir_deriv(Builder& b, UnaryOp op, ValueId x, ValueId y,
                                   ValueId d,
                                   UnaryDerivStatus* status = nullptr,
                                   bool forward_tangent = false) {
  auto ok = [&](ValueId v) {
    if (status) *status = UnaryDerivStatus::Ok;
    return v;
  };
  switch (op) {
    case UnaryOp::Neg:
      return ok(b.unary(UnaryOp::Neg, d));
    case UnaryOp::Exp:
      return ok(b.binary(BinaryOp::Mul, d, y));
    case UnaryOp::Log:
      return ok(b.binary(BinaryOp::Div, d, x));
    case UnaryOp::Log1p:
      return ok(b.binary(BinaryOp::Div, d,
                         b.binary(BinaryOp::Add, b.constant(1.0), x)));
    case UnaryOp::Expm1:
      return ok(b.binary(BinaryOp::Mul, b.unary(UnaryOp::Exp, x), d));
    case UnaryOp::Sin:
      return ok(b.binary(BinaryOp::Mul, b.unary(UnaryOp::Cos, x), d));
    case UnaryOp::Cos:
      return ok(b.binary(BinaryOp::Mul,
                         b.unary(UnaryOp::Neg, b.unary(UnaryOp::Sin, x)), d));
    case UnaryOp::Tan: {
      const ValueId sec2 =
          b.binary(BinaryOp::Add, b.constant(1.0), b.unary(UnaryOp::Square, y));
      return ok(b.binary(BinaryOp::Mul, sec2, d));
    }
    case UnaryOp::Sqrt: {
      // Match stanlir_semantics.hpp: suppress the derivative when y == 0.
      const ValueId nz = b.cmp(CmpOp::Ne, y, b.constant(0.0));
      const ValueId safe_y = b.select(nz, y, b.constant(1.0));
      return ok(
          b.select(nz,
                   b.binary(BinaryOp::Div, d,
                            b.binary(BinaryOp::Mul, b.constant(2.0), safe_y)),
                   b.constant(0.0)));
    }
    case UnaryOp::Square:
      return ok(forward_tangent
                    ? b.binary(BinaryOp::Mul,
                               b.binary(BinaryOp::Mul, b.constant(2.0), x), d)
                    : b.binary(BinaryOp::Mul,
                               b.binary(BinaryOp::Mul, d, b.constant(2.0)), x));
    case UnaryOp::Fabs: {
      const ValueId pos = b.cmp(CmpOp::Gt, x, b.constant(0.0));
      const ValueId neg = b.cmp(CmpOp::Lt, x, b.constant(0.0));
      const ValueId sgn =
          b.select(pos, b.constant(1.0),
                   b.select(neg, b.constant(-1.0), b.constant(0.0)));
      return ok(b.binary(BinaryOp::Mul, sgn, d));
    }
    case UnaryOp::Tanh: {
      const ValueId c = b.unary(UnaryOp::Cosh, x);
      return ok(b.binary(BinaryOp::Div, d, b.unary(UnaryOp::Square, c)));
    }
    case UnaryOp::Sinh:
      return ok(b.binary(BinaryOp::Mul, b.unary(UnaryOp::Cosh, x), d));
    case UnaryOp::Cosh:
      return ok(b.binary(BinaryOp::Mul, b.unary(UnaryOp::Sinh, x), d));
    case UnaryOp::Atan:
      return ok(b.binary(BinaryOp::Div, d,
                         b.binary(BinaryOp::Add, b.constant(1.0),
                                  b.unary(UnaryOp::Square, x))));
    case UnaryOp::Asin:
      return ok(b.binary(
          BinaryOp::Div, d,
          b.unary(UnaryOp::Sqrt, b.binary(BinaryOp::Sub, b.constant(1.0),
                                          b.unary(UnaryOp::Square, x)))));
    case UnaryOp::Acos:
      return ok(b.binary(
          BinaryOp::Div, b.unary(UnaryOp::Neg, d),
          b.unary(UnaryOp::Sqrt, b.binary(BinaryOp::Sub, b.constant(1.0),
                                          b.unary(UnaryOp::Square, x)))));
    case UnaryOp::Lgamma:
      return ok(b.binary(BinaryOp::Mul, b.unary(UnaryOp::Digamma, x), d));
    case UnaryOp::Erf: {
      const ValueId e = b.unary(
          UnaryOp::Exp, b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, x)));
      return ok(b.binary(
          BinaryOp::Mul,
          b.binary(BinaryOp::Mul, b.constant(block_math::kTwoOverSqrtPi), e),
          d));
    }
    case UnaryOp::Erfc: {
      const ValueId e = b.unary(
          UnaryOp::Exp, b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, x)));
      return ok(b.binary(
          BinaryOp::Mul,
          b.binary(BinaryOp::Mul, b.constant(-block_math::kTwoOverSqrtPi), e),
          d));
    }
    case UnaryOp::Inv: {
      const ValueId neg_d = b.unary(UnaryOp::Neg, d);
      return ok(b.binary(BinaryOp::Div, neg_d, b.unary(UnaryOp::Square, x)));
    }
    case UnaryOp::InvLogit: {
      const ValueId p = y;
      const ValueId q = b.unary(UnaryOp::InvLogit, b.unary(UnaryOp::Neg, x));
      return ok(b.binary(BinaryOp::Mul, b.binary(BinaryOp::Mul, p, q), d));
    }
    case UnaryOp::Logit: {
      const ValueId denom = b.binary(
          BinaryOp::Mul, x, b.binary(BinaryOp::Sub, b.constant(1.0), x));
      return ok(b.binary(BinaryOp::Div, d, denom));
    }
    case UnaryOp::Log1m:
      return ok(b.binary(BinaryOp::Div, b.unary(UnaryOp::Neg, d),
                         b.binary(BinaryOp::Sub, b.constant(1.0), x)));
    case UnaryOp::Log1pExp:
      return ok(b.binary(BinaryOp::Mul, b.unary(UnaryOp::InvLogit, x), d));
    case UnaryOp::Phi: {
      const ValueId e =
          b.unary(UnaryOp::Exp, b.binary(BinaryOp::Mul, b.constant(-0.5),
                                         b.unary(UnaryOp::Square, x)));
      return ok(b.binary(
          BinaryOp::Mul,
          b.binary(BinaryOp::Mul, b.constant(block_math::kPhiInvSqrtTwoPi), e),
          d));
    }
    case UnaryOp::InvPhi: {
      // Split exp(0.5 * y^2) = e_half * e_half with e_half = exp(0.25 * y^2)
      // (<= 1.3e161 across all finite IEEE-754 probabilities) so neither the
      // reciprocal density overflows for tiny p (e.g. p = 1e-310, d = 1e-310)
      // nor d = 0 produces 0 * Inf = NaN.
      const ValueId e_half =
          b.unary(UnaryOp::Exp, b.binary(BinaryOp::Mul, b.constant(0.25),
                                         b.unary(UnaryOp::Square, y)));
      const ValueId scale =
          b.binary(BinaryOp::Mul, b.constant(block_math::kSqrtTwoPi), e_half);
      return ok(
          b.binary(BinaryOp::Mul, b.binary(BinaryOp::Mul, d, scale), e_half));
    }
    case UnaryOp::Floor:
    case UnaryOp::Ceil:
    case UnaryOp::Trunc:
    case UnaryOp::Round:
    case UnaryOp::INeg:
    case UnaryOp::Not:
    case UnaryOp::IAbs:
      if (status) *status = UnaryDerivStatus::Zero;
      return ValueId{};
    case UnaryOp::Digamma:
    case UnaryOp::Table:
    case UnaryOp::Count_:
      break;
  }
  if (status) *status = UnaryDerivStatus::Unsupported;
  return ValueId{};
}

// Emits signed partial contributions `{da * dLbeta/da, db * dLbeta/db}` for
// `lbeta(a, bb)`.
inline std::pair<ValueId, ValueId> emit_lbeta_ir_partials(
    Builder& b, ValueId a, ValueId bb, bool need_a, bool need_b, ValueId da,
    ValueId db) {
  if (!need_a && !need_b) return {};
  const ValueId dab = b.unary(UnaryOp::Digamma, b.binary(BinaryOp::Add, a, bb));
  ValueId ta, tb;
  if (need_a)
    ta = b.binary(BinaryOp::Mul, da,
                  b.binary(BinaryOp::Sub, b.unary(UnaryOp::Digamma, a), dab));
  if (need_b)
    tb = b.binary(BinaryOp::Mul, db,
                  b.binary(BinaryOp::Sub, b.unary(UnaryOp::Digamma, bb), dab));
  return {ta, tb};
}

// Emits forward-tangent partial contributions `{da / bb, (y / bb) * db}` for
// `y = a / bb` (caller combines via `sub_opt(ta, tb)`). Forming `y / bb` before
// multiplying by `db` avoids intermediate `db / bb` overflow and `0 * Inf =
// NaN` when `a == 0` and `bb` is subnormal.
inline std::pair<ValueId, ValueId> emit_div_tangent_partials(
    Builder& b, ValueId bb, ValueId y, ValueId da, ValueId db) {
  const ValueId ta = da.valid() ? b.binary(BinaryOp::Div, da, bb) : ValueId{};
  const ValueId tb =
      db.valid() ? b.binary(BinaryOp::Mul, b.binary(BinaryOp::Div, y, bb), db)
                 : ValueId{};
  return {ta, tb};
}

// Emits signed reverse-AD partial contributions `{da / bb, (-y) * (db / bb)}`
// for `y = a / bb`. When `da == db && need_a && need_b`, shares a single
// `q = da / bb` (or `da * recip`). When `zero_safe` is true, guards
// `(-y) * q` against `(-0) * inf = NaN` when `y == 0`.
inline std::pair<ValueId, ValueId> emit_div_ir_partials(
    Builder& b, ValueId bb, ValueId y, bool need_a, bool need_b, ValueId da,
    ValueId db, ValueId recip = ValueId{}, bool zero_safe = false) {
  auto div_by_b = [&](ValueId num) {
    return recip.valid() ? b.binary(BinaryOp::Mul, num, recip)
                         : b.binary(BinaryOp::Div, num, bb);
  };
  auto safe_q = [&](ValueId num, ValueId q) {
    if (!zero_safe) return q;
    return b.select(b.cmp(CmpOp::Eq, y, b.constant(0.0)), num, q);
  };
  if (need_a && need_b && da == db) {
    const ValueId q = div_by_b(da);
    return {q,
            b.binary(BinaryOp::Mul, b.unary(UnaryOp::Neg, y), safe_q(da, q))};
  }
  ValueId ta, tb;
  if (need_a) ta = div_by_b(da);
  if (need_b) {
    const ValueId qb = div_by_b(db);
    tb = b.binary(BinaryOp::Mul, b.unary(UnaryOp::Neg, y), safe_q(db, qb));
  }
  return {ta, tb};
}

struct TernaryPartials {
  ValueId ta, tb, tc;
};

// Emits signed partial contributions for `Fma(a, bb, c)` honoring
// `kFmaNegProduct` and `kFmaNegAddend` in `aux`.
inline TernaryPartials emit_fma_ir_partials(Builder& b, uint32_t aux, ValueId a,
                                            ValueId bb, bool need_a,
                                            bool need_b, bool need_c,
                                            ValueId da, ValueId db,
                                            ValueId dc) {
  const bool np = (aux & kFmaNegProduct) != 0;
  const bool na = (aux & kFmaNegAddend) != 0;
  TernaryPartials out;
  if (need_a) {
    const ValueId p = b.binary(BinaryOp::Mul, da, bb);
    out.ta = np ? b.unary(UnaryOp::Neg, p) : p;
  }
  if (need_b) {
    const ValueId p = b.binary(BinaryOp::Mul, db, a);
    out.tb = np ? b.unary(UnaryOp::Neg, p) : p;
  }
  if (need_c) out.tc = na ? b.unary(UnaryOp::Neg, dc) : dc;
  return out;
}

}  // namespace ir
}  // namespace stanli

#endif
