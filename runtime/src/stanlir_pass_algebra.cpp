// StanLIR passes: algebraic identities, folding of values that depend only
// on constants and data, loop-invariant code motion, CSE, store forwarding
// and the passes that run after reverse-mode AD. The rules that every pass
// follows are at the top of stanlir_passes.cpp.
#include <stanli/optable.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stanlir_verify.hpp>
#include "stanlir_passes_internal.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

using namespace pass_detail;

namespace {
using std::vector;

// ---------------------------------------------------------------------------
// Algebraic identities

// Evaluates scalar Cmp(sub, x, c) when x is known to lie in `s` (or |x| in
// [min_abs, max_abs] when `abs_wrapped` is true). Returns 0, 1, or -1 if
// undetermined.
int eval_summary_cmp(CmpOp sub, const ValueFacts& s, bool abs_wrapped, double c,
                     bool flipped) {
  if (std::isnan(c)) return sub == CmpOp::Ne ? 1 : 0;
  if (!s.not_nan) return -1;
  if (flipped) {
    switch (sub) {
      case CmpOp::Lt:
        sub = CmpOp::Gt;
        break;
      case CmpOp::Le:
        sub = CmpOp::Ge;
        break;
      case CmpOp::Gt:
        sub = CmpOp::Lt;
        break;
      case CmpOp::Ge:
        sub = CmpOp::Le;
        break;
      case CmpOp::Eq:
      case CmpOp::Ne:
      case CmpOp::Count_:
        break;
    }
  }
  const double lo = abs_wrapped ? s.min_abs : s.lo;
  const double hi = abs_wrapped ? s.max_abs : s.hi;
  switch (sub) {
    case CmpOp::Lt:
      if (lo >= c) return 0;
      if (hi < c) return 1;
      return -1;
    case CmpOp::Le:
      if (lo > c) return 0;
      if (hi <= c) return 1;
      return -1;
    case CmpOp::Gt:
      if (hi <= c) return 0;
      if (lo > c) return 1;
      return -1;
    case CmpOp::Ge:
      if (hi < c) return 0;
      if (lo >= c) return 1;
      return -1;
    case CmpOp::Eq:
      if (c < lo || c > hi) return 0;
      if (lo == hi && lo == c) return 1;
      return -1;
    case CmpOp::Ne:
      if (c < lo || c > hi) return 1;
      if (lo == hi && lo == c) return 0;
      return -1;
    case CmpOp::Count_:
      return -1;
  }
  return -1;
}
}  // namespace
namespace pass_detail {
int algebraic_identities(Module& m, uint32_t fn_idx, AnalysisCache& C,
                         const PassOptions& opt, PassStats* st) {
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  const FnInfo& I = C.info(true);
  auto extract_summary = [&](ValueId v,
                             bool* abs_wrapped) -> const ValueFacts* {
    *abs_wrapped = false;
    const OpId d = I.def(v);
    if (!d.valid()) return nullptr;
    Op op = m.op(d);
    if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Fabs &&
        op.n_in == 1) {
      *abs_wrapped = true;
      const OpId inner = I.def(m.in(op, 0));
      if (!inner.valid()) return nullptr;
      op = m.op(inner);
    }
    if (op.kind != OpKind::Extract || op.n_in < 2) return nullptr;
    return value_facts(m, I, m.in(op, 0), data, data_size);
  };
  Remap rm;
  vector<std::pair<OpId, OpId>> const_replace;          // (op, new const op)
  vector<std::tuple<OpId, OpId, OpId>> two_op_replace;  // (op, op1, op2)
  int n = 0;
  // `out` takes the value of `x`: same shape, and an adjoint grouping the
  // mode allows (a single-use x receives exactly what out would have).
  auto forward_to = [&](ValueId out, ValueId x) {
    if (!same_shape(m.type(out), m.type(x))) return false;
    if (!may_regroup(I, x) && I.n_uses(x) != 1) return false;
    rm.set(out, x);
    ++n;
    return true;
  };
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.n_out != 1) continue;
    const ValueId y = m.out(op, 0);
    switch (op.kind) {
      case OpKind::Binary: {
        const ValueId a = m.in(op, 0), b = m.in(op, 1);
        switch ((BinaryOp)op.sub) {
          case BinaryOp::Add:
            if (const_all(m, I, b, 0.0) && forward_to(y, a)) break;
            if (const_all(m, I, a, 0.0)) forward_to(y, b);
            break;
          case BinaryOp::Sub:
            if (const_all(m, I, b, 0.0)) forward_to(y, a);
            break;
          case BinaryOp::Mul:
            if (const_all(m, I, b, 1.0) && forward_to(y, a)) break;
            if (const_all(m, I, a, 1.0)) forward_to(y, b);
            break;
          case BinaryOp::Div:
            if (const_all(m, I, b, 1.0)) forward_to(y, a);
            break;
          case BinaryOp::Pow:
            // pow's pullback t * y * b / x is not exactly t.
            if (const_all(m, I, b, 1.0) && may_regroup(I, a)) forward_to(y, a);
            break;
          case BinaryOp::Fmax:
          case BinaryOp::Fmin: {
            // fmax(x, c) and fmin(x, c) against a scalar constant c that is
            // neither 0 nor NaN are Select(Cmp(x, c), x, c): a NaN x gives c,
            // and no signed zero can tie, so the value is binary_value's.
            // The comparison is strict where extremum_rule hands a tie to c
            // (law 0, or x the second operand of a law-1 op) and not where
            // it hands it to x, so the adjoint routes as the op's rule did.
            // Every engine runs the Select inline, where it called the
            // runtime for the op and for its pullback.
            if (len(m, y) != 1 || len(m, a) != 1 || len(m, b) != 1 ||
                m.type(y).elem != Elem::F64 || (op.flags & kEffect))
              break;
            const bool is_max = (BinaryOp)op.sub == BinaryOp::Fmax;
            for (int side = 0; side < 2; ++side) {
              const ValueId c = side == 0 ? b : a, x = side == 0 ? a : b;
              double cv = 0.0;
              if (!const_scalar(m, I, c, &cv) || std::isnan(cv) || cv == 0.0)
                continue;
              if (m.type(x).elem != Elem::F64) break;
              const bool tie_to_x = side == 0 ? op.law == 1 : op.law != 1;
              const CmpOp cmp = is_max ? (tie_to_x ? CmpOp::Ge : CmpOp::Gt)
                                       : (tie_to_x ? CmpOp::Le : CmpOp::Lt);
              Type b1 = Type::scalar();
              b1.elem = Elem::I1;
              const ValueId wins = add_value(m, b1);
              const OpId op1 =
                  add_op(m, OpKind::Cmp, (uint16_t)cmp, {x, c}, {wins});
              const OpId op2 = add_op(m, OpKind::Select, 0, {wins, x, c}, {y});
              two_op_replace.push_back({oi, op1, op2});
              ++n;
              break;
            }
            break;
          }
          case BinaryOp::IAdd:
            if (const_all(m, I, b, 0.0) && forward_to(y, a)) break;
            if (const_all(m, I, a, 0.0)) forward_to(y, b);
            break;
          case BinaryOp::ISub:
            if (const_all(m, I, b, 0.0)) forward_to(y, a);
            break;
          case BinaryOp::IMul:
            if (const_all(m, I, b, 1.0) && forward_to(y, a)) break;
            if (const_all(m, I, a, 1.0) && forward_to(y, b)) break;
            if (const_all(m, I, a, 0.0) || const_all(m, I, b, 0.0)) {
              const vector<double> zeros((size_t)len(m, y), 0.0);
              const_replace.push_back({oi, const_op_for(m, y, zeros.data())});
              ++n;
            }
            break;
          case BinaryOp::And:
          case BinaryOp::Or: {
            const bool is_and = (BinaryOp)op.sub == BinaryOp::And;
            if (m.type(a).elem != Elem::I1 || m.type(b).elem != Elem::I1) break;
            const auto is_canonical_i1_val = [&](ValueId v) -> bool {
              v = rm.get(v);
              const OpId vd = I.def(v);
              if (!vd.valid()) return false;
              const Op vop = m.op(vd);
              if (vop.kind == OpKind::Cmp) return true;
              if (vop.kind == OpKind::Unary && (UnaryOp)vop.sub == UnaryOp::Not)
                return true;
              if (vop.kind == OpKind::Binary &&
                  ((BinaryOp)vop.sub == BinaryOp::And ||
                   (BinaryOp)vop.sub == BinaryOp::Or))
                return true;
              double cv = 0.0;
              return const_scalar(m, I, v, &cv) && !std::signbit(cv) &&
                     (cv == 0.0 || cv == 1.0);
            };
            for (int side = 0; side < 2; ++side) {
              const ValueId c = side == 0 ? b : a, x = side == 0 ? a : b;
              const double* p = const_data(m, I, c);
              if (!p || len(m, c) != 1) continue;
              const bool truth = p[0] != 0.0;
              if (truth == is_and) {
                if (is_canonical_i1_val(x) && forward_to(y, x)) break;
              } else {
                const vector<double> fill((size_t)len(m, y),
                                          is_and ? 0.0 : 1.0);
                const_replace.push_back({oi, const_op_for(m, y, fill.data())});
                ++n;
                break;
              }
            }
            break;
          }
          default:
            break;
        }
        break;
      }
      case OpKind::Unary: {
        const UnaryOp u = (UnaryOp)op.sub;
        if (u != UnaryOp::Neg && u != UnaryOp::Not && u != UnaryOp::INeg) break;
        const OpId d = I.def(m.in(op, 0));
        if (!d.valid()) break;
        const Op inner = m.op(d);
        if (inner.kind != OpKind::Unary || inner.sub != op.sub) break;
        const ValueId x = m.in(inner, 0);
        if (u == UnaryOp::Not) {
          if (m.type(x).elem != Elem::I1) break;
          const ValueId xr = rm.get(x);
          const OpId xd = I.def(xr);
          if (!xd.valid()) break;
          const Op xop = m.op(xd);
          double cv = 0.0;
          const bool canon =
              xop.kind == OpKind::Cmp ||
              (xop.kind == OpKind::Unary && (UnaryOp)xop.sub == UnaryOp::Not) ||
              (xop.kind == OpKind::Binary &&
               ((BinaryOp)xop.sub == BinaryOp::And ||
                (BinaryOp)xop.sub == BinaryOp::Or)) ||
              (const_scalar(m, I, xr, &cv) && !std::signbit(cv) &&
               (cv == 0.0 || cv == 1.0));
          if (!canon) break;
        }
        forward_to(y, x);
        break;
      }
      case OpKind::Select: {
        const ValueId c = m.in(op, 0), a = m.in(op, 1), b = m.in(op, 2);
        double cv;
        if (const_scalar(m, I, c, &cv)) {
          forward_to(y, cv != 0.0 ? a : b);
        } else if (a == b) {
          forward_to(y, a);
        } else if (len(m, c) == 1 && m.type(c).elem == Elem::I1) {
          ValueId nc = c, na = a, nb = b;
          bool changed = false;
          const OpId cd = I.def(nc);
          if (cd.valid()) {
            const Op cop = m.op(cd);
            if (cop.kind == OpKind::Unary && (UnaryOp)cop.sub == UnaryOp::Not &&
                cop.n_in == 1 && len(m, m.in(cop, 0)) == 1 &&
                m.type(m.in(cop, 0)).elem == Elem::I1) {
              nc = m.in(cop, 0);
              std::swap(na, nb);
              changed = true;
            }
          }
          // Select(c, Select(c, a1, _), b) -> Select(c, a1, b)
          const OpId ad = I.def(na);
          if (ad.valid()) {
            const Op aop = m.op(ad);
            if (aop.kind == OpKind::Select && aop.n_in == 3 &&
                m.in(aop, 0) == nc &&
                m.type(m.in(aop, 1)).elem == m.type(na).elem &&
                len(m, m.in(aop, 1)) == len(m, na)) {
              na = m.in(aop, 1);
              changed = true;
            }
          }
          // Select(c, a, Select(c, _, b2)) -> Select(c, a, b2)
          const OpId bd = I.def(nb);
          if (bd.valid()) {
            const Op bop = m.op(bd);
            if (bop.kind == OpKind::Select && bop.n_in == 3 &&
                m.in(bop, 0) == nc &&
                m.type(m.in(bop, 2)).elem == m.type(nb).elem &&
                len(m, m.in(bop, 2)) == len(m, nb)) {
              nb = m.in(bop, 2);
              changed = true;
            }
          }
          if (changed) {
            if (na == nb) {
              forward_to(y, na);
            } else {
              const_replace.push_back(
                  {oi, add_op(m, OpKind::Select, 0, {nc, na, nb}, {y})});
              ++n;
            }
          }
        }
        break;
      }
      case OpKind::Reshape:
        forward_to(y, m.in(op, 0));
        break;
      case OpKind::Cmp: {
        // Ne(Cast<ToI32>(b), 0) is b for an I1 b; Eq(Cast<ToI32>(b), 0) is
        // Not(b); Ne(Select(c1, 1, Cast<ToI32>(c2)), 0) is Or(c1, c2); and
        // Ne(Select(c1, Cast<ToI32>(c2), 0), 0) is And(c1, c2).
        auto unwrap_i1_cast = [&](ValueId v) -> ValueId {
          const OpId d = I.def(v);
          if (!d.valid()) return ValueId{};
          const Op cast = m.op(d);
          if (cast.kind != OpKind::Cast || (CastOp)cast.sub != CastOp::ToI32)
            return ValueId{};
          const ValueId b = m.in(cast, 0);
          return m.type(b).elem == Elem::I1 ? b : ValueId{};
        };
        bool folded = false;
        if ((CmpOp)op.sub == CmpOp::Ne || (CmpOp)op.sub == CmpOp::Eq) {
          const bool is_ne = (CmpOp)op.sub == CmpOp::Ne;
          for (int side = 0; side < 2; ++side) {
            const ValueId c = m.in(op, side), z = m.in(op, 1 - side);
            if (!const_all(m, I, z, 0.0)) continue;
            const ValueId b = unwrap_i1_cast(c);
            if (b.valid()) {
              if (is_ne) {
                if (forward_to(y, b)) {
                  folded = true;
                  break;
                }
              } else if (len(m, y) == 1 && len(m, b) == 1) {
                const_replace.push_back(
                    {oi, add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Not, {b},
                                {y})});
                ++n;
                folded = true;
                break;
              }
            }
            if (len(m, y) != 1) continue;
            const OpId sd = I.def(c);
            if (!sd.valid()) continue;
            const Op sel = m.op(sd);
            if (sel.kind != OpKind::Select || sel.n_in != 3) continue;
            const ValueId c1 = m.in(sel, 0), sa = m.in(sel, 1),
                          sb = m.in(sel, 2);
            if (m.type(c1).elem != Elem::I1 || len(m, c1) != 1) continue;
            // Select(c1, 1, Cast<ToI32>(c2)) != 0  -->  Or(c1, c2)
            // Select(c1, 1, Cast<ToI32>(c2)) == 0  -->  Not(Or(c1, c2))
            if (const_all(m, I, sa, 1.0)) {
              const ValueId c2 = unwrap_i1_cast(sb);
              if (c2.valid() && len(m, c2) == 1) {
                if (is_ne) {
                  const_replace.push_back(
                      {oi, add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Or,
                                  {c1, c2}, {y})});
                } else {
                  const ValueId tmp = add_value(m, m.type(y));
                  const OpId op1 =
                      add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Or,
                             {c1, c2}, {tmp});
                  const OpId op2 = add_op(m, OpKind::Unary,
                                          (uint16_t)UnaryOp::Not, {tmp}, {y});
                  two_op_replace.push_back({oi, op1, op2});
                }
                ++n;
                folded = true;
                break;
              }
            }
            // Select(c1, Cast<ToI32>(c2), 0) != 0  -->  And(c1, c2)
            // Select(c1, Cast<ToI32>(c2), 0) == 0  -->  Not(And(c1, c2))
            if (const_all(m, I, sb, 0.0)) {
              const ValueId c2 = unwrap_i1_cast(sa);
              if (c2.valid() && len(m, c2) == 1) {
                if (is_ne) {
                  const_replace.push_back(
                      {oi, add_op(m, OpKind::Binary, (uint16_t)BinaryOp::And,
                                  {c1, c2}, {y})});
                } else {
                  const ValueId tmp = add_value(m, m.type(y));
                  const OpId op1 =
                      add_op(m, OpKind::Binary, (uint16_t)BinaryOp::And,
                             {c1, c2}, {tmp});
                  const OpId op2 = add_op(m, OpKind::Unary,
                                          (uint16_t)UnaryOp::Not, {tmp}, {y});
                  two_op_replace.push_back({oi, op1, op2});
                }
                ++n;
                folded = true;
                break;
              }
            }
          }
        }
        if (folded || len(m, y) != 1 || op.n_in != 2) break;
        // Cmp(op, Select(sc, k1, k2), k3) (and symmetric) -> Const / sc /
        // Not(sc) when sc is scalar I1 and k1, k2, k3 are scalar constants.
        {
          auto eval_cmp = [](CmpOp cop, double x, double z) -> bool {
            switch (cop) {
              case CmpOp::Lt:
                return x < z;
              case CmpOp::Le:
                return x <= z;
              case CmpOp::Gt:
                return x > z;
              case CmpOp::Ge:
                return x >= z;
              case CmpOp::Eq:
                return x == z;
              case CmpOp::Ne:
                return x != z;
              default:
                return false;
            }
          };
          for (int side = 0; side < 2; ++side) {
            const ValueId lhs = m.in(op, side), rhs = m.in(op, 1 - side);
            double k3 = 0.0;
            if (!const_scalar(m, I, rhs, &k3)) continue;
            const OpId sd = I.def(lhs);
            if (!sd.valid()) continue;
            const Op sel = m.op(sd);
            if (sel.kind != OpKind::Select || sel.n_in != 3) continue;
            const ValueId sc = m.in(sel, 0);
            if (m.type(sc).elem != Elem::I1 || len(m, sc) != 1) continue;
            double k1 = 0.0, k2 = 0.0;
            if (!const_scalar(m, I, m.in(sel, 1), &k1) ||
                !const_scalar(m, I, m.in(sel, 2), &k2))
              continue;
            const bool r1 = eval_cmp((CmpOp)op.sub, side == 0 ? k1 : k3,
                                     side == 0 ? k3 : k1);
            const bool r2 = eval_cmp((CmpOp)op.sub, side == 0 ? k2 : k3,
                                     side == 0 ? k3 : k2);
            const auto is_canonical_i1 = [&](ValueId v) -> bool {
              v = rm.get(v);
              const OpId vd = I.def(v);
              if (!vd.valid()) return false;
              const Op vop = m.op(vd);
              if (vop.kind == OpKind::Cmp) return true;
              if (vop.kind == OpKind::Unary && (UnaryOp)vop.sub == UnaryOp::Not)
                return true;
              if (vop.kind == OpKind::Binary &&
                  ((BinaryOp)vop.sub == BinaryOp::And ||
                   (BinaryOp)vop.sub == BinaryOp::Or))
                return true;
              double cv = 0.0;
              return const_scalar(m, I, v, &cv) && !std::signbit(cv) &&
                     (cv == 0.0 || cv == 1.0);
            };
            if (r1 == r2) {
              const double val = r1 ? 1.0 : 0.0;
              const_replace.push_back({oi, const_op_for(m, y, &val)});
              ++n;
            } else if (r1 && !r2) {
              if (!is_canonical_i1(sc)) continue;
              forward_to(y, sc);
            } else {
              const_replace.push_back(
                  {oi, add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Not, {sc},
                              {y})});
              ++n;
            }
            folded = true;
            break;
          }
          if (folded) break;
        }
        const ValueId a = m.in(op, 0), b = m.in(op, 1);
        // Scalar comparisons against an Extract from known constant/data:
        // folds domain/support checks (is_nan, is_inf, y < 0) on observed data.
        if (a == b &&
            ((CmpOp)op.sub == CmpOp::Ne || (CmpOp)op.sub == CmpOp::Eq)) {
          bool abs_w = false;
          if (const ValueFacts* s = extract_summary(a, &abs_w);
              s && s->not_nan) {
            const double val = (CmpOp)op.sub == CmpOp::Ne ? 0.0 : 1.0;
            const_replace.push_back({oi, const_op_for(m, y, &val)});
            ++n;
            break;
          }
        }
        for (int side = 0; side < 2; ++side) {
          const ValueId lhs = m.in(op, side), rhs = m.in(op, 1 - side);
          double cv = 0.0;
          if (!const_scalar(m, I, rhs, &cv)) continue;
          bool abs_w = false;
          const ValueFacts* s = extract_summary(lhs, &abs_w);
          if (!s) continue;
          const int r =
              eval_summary_cmp((CmpOp)op.sub, *s, abs_w, cv, side == 1);
          if (r >= 0) {
            const double val = r ? 1.0 : 0.0;
            const_replace.push_back({oi, const_op_for(m, y, &val)});
            ++n;
            break;
          }
        }
        break;
      }
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::Ternary:
      case OpKind::Cast:
      case OpKind::Extract:
      case OpKind::Insert:
      case OpKind::Gather:
      case OpKind::ScatterAdd:
      case OpKind::Broadcast:
      case OpKind::Concat:
      case OpKind::Reduce:
      case OpKind::CallKernel:
      case OpKind::For:
      case OpKind::While:
      case OpKind::If:
      case OpKind::Yield:
      case OpKind::TargetAdd:
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::Rng:
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadF64:
      case OpKind::TapeReadBit:
      case OpKind::TapeReadTrip:
      case OpKind::AdjAccum:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
      case OpKind::Copy:
      case OpKind::CheckIndex:
      case OpKind::DotRun:
      case OpKind::CustomVjp:
      case OpKind::Count_:
        break;
    }
  }
  if (!const_replace.empty() || !two_op_replace.empty()) {
    std::unordered_map<uint32_t, OpId> by_op;
    for (const auto& [old_op, new_op] : const_replace) by_op[old_op.v] = new_op;
    std::unordered_map<uint32_t, std::pair<OpId, OpId>> by_two;
    for (const auto& [old_op, op1, op2] : two_op_replace)
      by_two[old_op.v] = {op1, op2};
    vector<RegionId> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](RegionId r) { regions.push_back(r); });
    for (RegionId r : regions) {
      auto& ops = m.region(r).ops;
      if (by_two.empty()) {
        for (OpId& oi : ops) {
          const auto it = by_op.find(oi.v);
          if (it != by_op.end()) oi = it->second;
        }
      } else {
        vector<OpId> next;
        next.reserve(ops.size() + by_two.size());
        for (OpId oi : ops) {
          if (const auto it2 = by_two.find(oi.v); it2 != by_two.end()) {
            next.push_back(it2->second.first);
            next.push_back(it2->second.second);
          } else if (const auto it = by_op.find(oi.v); it != by_op.end()) {
            next.push_back(it->second);
          } else {
            next.push_back(oi);
          }
        }
        ops = std::move(next);
      }
    }
  }
  apply_remap(m, fn_idx, rm);
  if (st) st->algebraic_rewrites += n;
  return n;
}
}  // namespace pass_detail
namespace {
// A constant vector whose elements are all equal, read by an elementwise
// op that broadcasts a scalar, becomes a scalar constant there.
int scalarize_uniform_constants(Module& m, uint32_t fn_idx, AnalysisCache& C) {
  const FnInfo& I = C.info(false);
  std::unordered_map<uint32_t, ValueId> scalar_of;
  vector<std::pair<OpId, OpId>> inserts;  // (before op, const op)
  int n = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    int count = 0;
    switch (op.kind) {
      case OpKind::Binary:
        if ((BinaryOp)op.sub == BinaryOp::TripCount) continue;
        count = 2;
        break;
      case OpKind::Ternary:
      case OpKind::Cmp:
        count = op.kind == OpKind::Cmp ? 2 : 3;
        break;
      case OpKind::Select:
        count = 3;
        break;
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::Unary:
      case OpKind::Cast:
      case OpKind::Extract:
      case OpKind::Insert:
      case OpKind::Gather:
      case OpKind::ScatterAdd:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Concat:
      case OpKind::Reduce:
      case OpKind::CallKernel:
      case OpKind::For:
      case OpKind::While:
      case OpKind::If:
      case OpKind::Yield:
      case OpKind::TargetAdd:
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::Rng:
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadF64:
      case OpKind::TapeReadBit:
      case OpKind::TapeReadTrip:
      case OpKind::AdjAccum:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
      case OpKind::Copy:
      case OpKind::CheckIndex:
      case OpKind::DotRun:
      case OpKind::CustomVjp:
      case OpKind::Count_:
        continue;
    }
    for (int k = 0; k < count; ++k) {
      const ValueId v = m.in(op, k);
      const int64_t nv = len(m, v);
      if (nv < 2) continue;
      const double* p = const_data(m, I, v);
      if (!p) continue;
      uint64_t b0;
      std::memcpy(&b0, p, sizeof b0);
      bool uniform = true;
      for (int64_t j = 1; uniform && j < nv; ++j) {
        uint64_t bj;
        std::memcpy(&bj, p + j, sizeof bj);
        uniform = bj == b0;
      }
      if (!uniform) continue;
      auto it = scalar_of.find(v.v);
      ValueId s;
      if (it == scalar_of.end()) {
        Type t = Type::scalar(m.type(v).elem);
        const double x = p[0];
        const auto made = new_const(m, t, &x);
        s = made.second;
        scalar_of.emplace(v.v, s);
        inserts.push_back({I.def(v), made.first});
      } else {
        s = it->second;
      }
      m.operands[op.first_in + (uint32_t)k] = s;
      ++n;
    }
  }
  if (!inserts.empty()) {
    std::unordered_map<uint32_t, OpId> after;
    for (const auto& [before_op, new_op] : inserts) after[before_op.v] = new_op;
    vector<RegionId> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](RegionId r) { regions.push_back(r); });
    for (RegionId r : regions) {
      vector<OpId> ops;
      for (OpId oi : m.region(r).ops) {
        ops.push_back(oi);
        const auto it = after.find(oi.v);
        if (it != after.end()) ops.push_back(it->second);
      }
      m.region(r).ops = std::move(ops);
    }
  }
  return n;
}
}  // namespace
namespace pass_detail {
// ---------------------------------------------------------------------------
// Folding values that depend only on constants and data

// Runs ops of `m` with the interpreter, in a function of their own that is
// added for the evaluator's lifetime. Values persist between runs, so an op
// may read what an earlier run computed. The module's layout is restored
// afterwards; nothing may be appended to the pool meanwhile.

// `ops`: every op that run() may be given. `evals`, when given, counts
// the ops that run() evaluates.
FoldEvaluator::FoldEvaluator(Module& m, const double* data,
                             const vector<OpId>& ops, int64_t* evals)
    : m_(m), evals_(evals), sites_(m) {
  saved_storage_ = m.storage_of;
  saved_offset_ = m.val_offset;
  saved_n_ = m.n_vals;
  fn_ = (uint32_t)m.functions.size();
  region_ = RegionId{(uint32_t)m.regions.size()};
  m.regions.emplace_back();
  Function f;
  f.role = FunctionRole::LogProb;
  f.body = region_;
  m.functions.push_back(f);
  layout(ops);
  vals_.assign((size_t)m.n_vals, 0.0);
  frame_.vals = vals_.data();
  frame_.n_vals = (int64_t)vals_.size();
  sites_.bind(m, frame_, eval_);
  frame_.print_sink = &sink_;
  if (data) frame_.data = data;
  eval_.data_rebound =
      frame_.data != (m.data_pool.empty() ? nullptr : m.data_pool.data());
  // The values of Consts, and of Args when the module's own data is
  // bound, are there before any op runs, as InterpRunner's prefill made
  // them: a caller may run an op without running its Const operand.
  const bool own_data = frame_.data && frame_.data == m.data_pool.data();
  for (uint32_t oi = 0; oi < (uint32_t)m.num_ops(); ++oi) {
    const Op op = m.op(OpId{oi});
    const bool arg = op.kind == OpKind::Arg && own_data;
    if ((op.kind != OpKind::Const && !arg) || op.n_out != 1) continue;
    const ValueId y = m.out(op, 0);
    const int64_t n = m.types[y.v].size();
    if (!used_[y.v] || n == 0) continue;
    const double* src = arg ? frame_.data : m.pool.data();
    const size_t end = (size_t)op.aux + (size_t)n;
    if (end > (arg ? m.data_pool.size() : m.pool.size())) continue;
    std::memcpy(vals_.data() + m.val_offset[y.v], src + op.aux,
                (size_t)n * sizeof(double));
  }
}
FoldEvaluator::~FoldEvaluator() {
  m_.functions.pop_back();
  m_.regions.pop_back();
  m_.storage_of = std::move(saved_storage_);
  m_.val_offset = std::move(saved_offset_);
  m_.n_vals = saved_n_;
}
// The gradient path (values_only off), whose bits the Fwd computes.
bool FoldEvaluator::run(const vector<OpId>& ops) {
  if (evals_) *evals_ += (int64_t)ops.size();
  // As InterpRunner::forward prepares a gradient's forward pass.
  frame_.tape.reset();
  frame_.lp = 0.0;
  frame_.exception = nullptr;
  if (contains_non_core(ops)) return run_high_ops(ops);
  frame_.mode = 0;
  frame_.reverse_ready = false;
  eval_.values_only = false;
  eval_.no_reverse = false;
  eval_.unit_reverse_follows = true;
  eval_.wa_rng = nullptr;
  m_.region(region_).ops = ops;
  if (interpret(m_, fn_, frame_) == 0) return true;
  frame_.exception = nullptr;
  return false;
}
// Runs op `oi` on the values that earlier runs left; false when it
// throws.
bool FoldEvaluator::run_one(OpId oi) {
  if (evals_) ++*evals_;
  return run_leaf(oi);
}
// Runs op `oi` as run_one does, a loop or an If op by op, each op run
// taking one from *budget (and crediting *evals_ for control ops and loop
// trips so cumulative pass budgets account for them); false when an op
// throws or *budget runs out.
bool FoldEvaluator::run_counted(OpId oi, int64_t* budget) {
  if (--*budget < 0) return false;
  const Op o = m_.op(oi);
  if (!is_control(o.kind)) return run_one(oi);
  if (evals_) ++*evals_;
  // Runs region r with its arguments set to `in`; `in` becomes the values
  // that its Yield passes on.
  const auto region = [&](RegionId r, vector<vector<double>>& in) {
    for (size_t k = 0; k < in.size(); ++k)
      set(m_.region(r).args[k], in[k].data());
    for (OpId x : m_.region(r).ops)
      if (m_.op(x).kind != OpKind::Yield && !run_counted(x, budget))
        return false;
    const Op y = *yield_of(m_, m_.region(r));
    in.clear();
    for (int j = 0; j < y.n_in; ++j) in.push_back(copy(m_.in(y, j)));
    return true;
  };
  vector<vector<double>> cur;
  const int first = o.kind == OpKind::For ? 2 : o.kind == OpKind::If ? 1 : 0;
  for (int j = first; j < o.n_in; ++j) cur.push_back(copy(m_.in(o, j)));
  if (o.kind == OpKind::If) {
    cur.clear();
    if (!region(o.region_id(*value(m_.in(o, 0)) != 0.0 ? 0 : 1), cur))
      return false;
  } else if (o.kind == OpKind::For) {
    const double lo = *value(m_.in(o, 0)), hi = *value(m_.in(o, 1));
    for (double t = lo; t <= hi; t += 1.0) {
      if (--*budget < 0) return false;
      if (evals_) ++*evals_;
      cur.insert(cur.begin(), vector<double>{t});
      if (!region(o.region_id(0), cur)) return false;
    }
  } else {
    for (;;) {
      if (!region(o.region_id(0), cur)) return false;
      const bool go = cur[0][0] != 0.0;
      cur.erase(cur.begin());
      if (!go) break;
      if (--*budget < 0) return false;
      if (evals_) ++*evals_;
      if (!region(o.region_id(1), cur)) return false;
    }
  }
  for (int j = 0; j < o.n_out; ++j) set(m_.out(o, j), cur[(size_t)j].data());
  return true;
}
// Overwrites the value of `v`.
void FoldEvaluator::set(ValueId v, const double* x) {
  std::copy(x, x + m_.types[v.v].size(), const_cast<double*>(value(v)));
}
const double* FoldEvaluator::value(ValueId v) const {
  if (!used_[v.v])
    throw std::logic_error("StanLIR: fold value outside the evaluated ops");
  return frame_.vals + m_.val_offset[v.v];
}
vector<double> FoldEvaluator::copy(ValueId v) const {
  return vector<double>(value(v), value(v) + m_.types[v.v].size());
}

bool FoldEvaluator::contains_non_core_op(OpId oi) const {
  const Op o = m_.op(oi);
  if (!op_legal_in(o.kind, kStageCore)) return true;
  for (int r = 0; r < o.n_regions; ++r)
    if (contains_non_core(m_.region(o, r).ops)) return true;
  return false;
}
bool FoldEvaluator::contains_non_core(const vector<OpId>& ops) const {
  for (OpId oi : ops)
    if (contains_non_core_op(oi)) return true;
  return false;
}
bool FoldEvaluator::run_leaf(OpId oi) {
  const Op o = m_.op(oi);
  IrFrame& f = frame_;
  if (o.kind == OpKind::Copy) {
    const ValueId x = m_.in(o, 0), y = m_.out(o, 0);
    const int64_t n = m_.types[y.v].size();
    if (m_.types[x.v].size() != n) return false;
    double* dst = f.vals + m_.val_offset[y.v];
    const double* src = f.vals + m_.val_offset[x.v];
    if (dst != src) std::memcpy(dst, src, (size_t)n * sizeof(double));
    return true;
  }
  if (o.kind == OpKind::Reduce) {
    const ValueId x = m_.in(o, 0), y = m_.out(o, 0);
    const double* xv = f.vals + m_.val_offset[x.v];
    const int64_t n = m_.types[x.v].size();
    try {
      f.vals[m_.val_offset[y.v]] =
          reduce_row_value((ReduceOp)o.sub, o.law, o.aux, xv, n);
      return true;
    } catch (...) {
      return false;
    }
  }
  if (interpret_op(m_, fn_, f, oi) == 0) return true;
  f.exception = nullptr;
  return false;
}
void FoldEvaluator::copy_val(ValueId dst, ValueId src) {
  IrFrame& f = frame_;
  const int64_t n = m_.types[dst.v].size();
  double* d = f.vals + m_.val_offset[dst.v];
  const double* s = f.vals + m_.val_offset[src.v];
  if (d != s) std::memcpy(d, s, (size_t)n * sizeof(double));
}
bool FoldEvaluator::run_high_region(RegionId r, OpId& yield_id) {
  yield_id = OpId{};
  for (OpId oi : m_.region(r).ops) {
    const Op o = m_.op(oi);
    if (o.kind == OpKind::Yield) {
      yield_id = oi;
      return true;
    }
    if (!run_high_op(oi)) return false;
  }
  return true;
}
bool FoldEvaluator::run_high_op(OpId oi) {
  const Op o = m_.op(oi);
  if (!is_control(o.kind)) return run_leaf(oi);
  if (!contains_non_core_op(oi)) return run_leaf(oi);
  IrFrame& f = frame_;
  if (o.kind == OpKind::If) {
    const bool take_then = f.vals[m_.val_offset[m_.in(o, 0).v]] != 0.0;
    OpId yid;
    if (!run_high_region(o.region_id(take_then ? 0 : 1), yid)) return false;
    if (o.n_out > 0) {
      if (!yid.valid()) return false;
      const Op y = m_.op(yid);
      for (int k = 0; k < o.n_out; ++k) copy_val(m_.out(o, k), m_.in(y, k));
    }
    return true;
  }
  if (o.kind == OpKind::For) {
    const int64_t lo = (int64_t)f.vals[m_.val_offset[m_.in(o, 0).v]];
    const int64_t hi = (int64_t)f.vals[m_.val_offset[m_.in(o, 1).v]];
    const int64_t trip = std::max<int64_t>(0, hi - lo + 1);
    const Region& body = m_.region(o, 0);
    const size_t n_carried = body.args.size() - 1;
    for (size_t k = 0; k < n_carried; ++k)
      copy_val(body.args[1 + k], m_.in(o, (int)(2 + k)));
    vector<vector<double>> scratch(n_carried);
    for (int64_t t = 0; t < trip; ++t) {
      f.vals[m_.val_offset[body.args[0].v]] = (double)(lo + t);
      OpId yid;
      if (!run_high_region(o.region_id(0), yid)) return false;
      if (n_carried > 0) {
        if (!yid.valid()) return false;
        const Op y = m_.op(yid);
        for (size_t k = 0; k < n_carried; ++k) {
          const ValueId src = m_.in(y, (int)k);
          const double* p = f.vals + m_.val_offset[src.v];
          scratch[k].assign(p, p + m_.types[src.v].size());
        }
        for (size_t k = 0; k < n_carried; ++k)
          set(body.args[1 + k], scratch[k].data());
      }
    }
    for (size_t k = 0; k < n_carried; ++k)
      copy_val(m_.out(o, (int)k), body.args[1 + k]);
    return true;
  }
  // While
  const Region& before = m_.region(o, 0);
  const Region& after = m_.region(o, 1);
  for (int k = 0; k < o.n_in; ++k)
    copy_val(before.args[(size_t)k], m_.in(o, k));
  vector<vector<double>> scratch;
  for (;;) {
    OpId yb_id;
    if (!run_high_region(o.region_id(0), yb_id) || !yb_id.valid()) return false;
    const Op yb = m_.op(yb_id);
    const bool go = f.vals[m_.val_offset[m_.in(yb, 0).v]] != 0.0;
    if (!go) {
      for (int j = 0; j < o.n_out; ++j)
        copy_val(m_.out(o, j), m_.in(yb, 1 + j));
      return true;
    }
    scratch.resize(after.args.size());
    for (size_t j = 0; j < after.args.size(); ++j) {
      const ValueId src = m_.in(yb, (int)(1 + j));
      const double* p = f.vals + m_.val_offset[src.v];
      scratch[j].assign(p, p + m_.types[src.v].size());
    }
    for (size_t j = 0; j < after.args.size(); ++j)
      set(after.args[j], scratch[j].data());
    OpId ya_id;
    if (!run_high_region(o.region_id(1), ya_id) || !ya_id.valid()) return false;
    const Op ya = m_.op(ya_id);
    scratch.resize(before.args.size());
    for (size_t k = 0; k < before.args.size(); ++k) {
      const ValueId src = m_.in(ya, (int)k);
      const double* p = f.vals + m_.val_offset[src.v];
      scratch[k].assign(p, p + m_.types[src.v].size());
    }
    for (size_t k = 0; k < before.args.size(); ++k)
      set(before.args[k], scratch[k].data());
  }
}
bool FoldEvaluator::run_high_ops(const vector<OpId>& ops) {
  for (OpId oi : ops)
    if (!run_high_op(oi)) return false;
  return true;
}

// Storage of its own for each value that `ops` (and the regions in them)
// read or define, as layout_values gives every value; the others are
// never run and share offset 0. A module's other values may be many and
// large, and a frame for all of them would cost far more than the
// folding.
void FoldEvaluator::layout(const vector<OpId>& ops) {
  const size_t nv = m_.types.size();
  vector<uint8_t>& used = used_;
  used.assign(nv, 0);
  std::function<void(OpId)> mark = [&](OpId oi) {
    const Op op = m_.op(oi);
    for (int k = 0; k < op.n_in; ++k) used[m_.in(op, k).v] = 1;
    for (int k = 0; k < op.n_out; ++k) used[m_.out(op, k).v] = 1;
    for (int r = 0; r < op.n_regions; ++r) {
      const Region& region = m_.region(op, r);
      for (ValueId a : region.args) used[a.v] = 1;
      for (OpId child : region.ops) mark(child);
    }
  };
  for (OpId oi : ops) mark(oi);
  m_.storage_of.resize(nv);
  for (size_t v = 0; v < nv; ++v) m_.storage_of[v] = (uint32_t)v;
  // Containers start on a 16-byte boundary, as in layout_values.
  constexpr int64_t kAlign = 2;
  m_.val_offset.assign(nv, 0);
  int64_t n = 0;
  for (size_t v = 0; v < nv; ++v) {
    if (!used[v]) continue;
    const int64_t size = m_.types[v].size();
    if (size >= kAlign) n = (n + kAlign - 1) / kAlign * kAlign;
    m_.val_offset[v] = n;
    n += size;
  }
  m_.n_vals = n;
}

int fold_constants(Module& m, uint32_t fn_idx, AnalysisCache& C,
                   const PassOptions& opt, PassStats* st) {
  const FnInfo& I = C.info(false);
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }
  // 1: constants only; 2: also data.
  vector<uint8_t> kind(m.types.size(), 0);
  vector<OpId> sources;     // Const and Arg ops to run first
  vector<OpId> candidates;  // outermost foldable ops, pre-order
  std::unordered_map<uint32_t, uint8_t> cand_kind;

  auto foldable_op = [&](const Op& op) {
    if (op.kind == OpKind::CheckIndex) return true;
    if (op.kind == OpKind::For && (op.law & kForReverse)) return false;
    if (is_control(op.kind)) return pure_subtree(m, op, true);
    return pure_kind(m, op);
  };
  std::function<void(RegionId)> visit = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Const) {
        kind[m.out(op, 0).v] = 1;
        sources.push_back(oi);
        continue;
      }
      if (op.kind == OpKind::Arg) {
        const ValueId y = m.out(op, 0);
        if (data && (int64_t)op.aux + len(m, y) <= data_size) {
          kind[y.v] = 2;
          sources.push_back(oi);
        }
        continue;
      }
      uint8_t k = 0;
      if (op.kind != OpKind::Yield && foldable_op(op)) {
        k = 1;
        const auto read = [&](ValueId v) {
          k = kind[v.v] == 0 ? 0 : std::max(k, kind[v.v]);
          return k != 0;
        };
        if (is_control(op.kind)) {
          for (ValueId v : all_reads(m, op))
            if (!read(v)) break;
        } else {
          for (int j = 0; j < op.n_in; ++j)
            if (!read(m.in(op, j))) break;
        }
      }
      if (k) {
        for (int j = 0; j < op.n_out; ++j) kind[m.out(op, j).v] = k;
        candidates.push_back(oi);
        cand_kind[oi.v] = k;
        continue;
      }
      for (int j = 0; j < op.n_regions; ++j) visit(op.region_id(j));
    }
  };
  visit(m.functions[fn_idx].body);
  if (candidates.empty()) return 0;

  // ok: the candidates that folded, by op.
  vector<uint8_t> ok(m.num_ops(), 0);
  size_t n_ok = 0;
  vector<vector<double>> values(candidates.size());
  {
    vector<OpId> all = sources;
    all.insert(all.end(), candidates.begin(), candidates.end());
    FoldEvaluator ev(m, data, all);
    if (ev.run(all)) {
      for (OpId oi : candidates) ok[oi.v] = 1;
      n_ok = candidates.size();
    } else {
      // Some op throws on these values: run them one at a time, skipping
      // those that read a value that could not be computed.
      ev.run(sources);
      std::unordered_set<uint32_t> failed;
      for (OpId oi : candidates) {
        const Op op = m.op(oi);
        bool deps = true;
        for (ValueId v : all_reads(m, op))
          if (failed.count(v.v)) deps = false;
        if (deps && ev.run({oi})) {
          ok[oi.v] = 1;
          ++n_ok;
          continue;
        }
        for (int j = 0; j < op.n_out; ++j) failed.insert(m.out(op, j).v);
      }
    }
    for (size_t c = 0; c < candidates.size(); ++c) {
      const OpId oi = candidates[c];
      if (!ok[oi.v]) continue;
      const Op op = m.op(oi);
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m.out(op, j);
        const double* p = ev.value(y);
        values[c].insert(values[c].end(), p, p + len(m, y));
      }
    }
  }
  if (n_ok == 0) return 0;

  // A folded value needs a constant when an op that stays reads it.
  vector<uint8_t> needed(m.types.size(), 0);
  std::function<void(RegionId)> mark = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      if (ok[oi.v]) continue;
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) needed[m.in(op, k).v] = 1;
      for (int j = 0; j < op.n_regions; ++j) mark(op.region_id(j));
    }
  };
  mark(m.functions[fn_idx].body);
  for (ValueId r : m.functions[fn_idx].results) needed[r.v] = 1;

  std::unordered_map<uint32_t, vector<OpId>> replace;
  int folded = 0;
  for (size_t c = 0; c < candidates.size(); ++c) {
    const OpId oi = candidates[c];
    if (!ok[oi.v]) continue;
    vector<OpId> consts;
    size_t at = 0;
    const Op op = m.op(oi);
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m.out(op, j);
      const size_t n = (size_t)len(m, y);
      if (needed[y.v])
        consts.push_back(const_op_for(m, y, values[c].data() + at));
      at += n;
    }
    if (!consts.empty()) {
      ++folded;
      if (st) {
        if (cand_kind[oi.v] == 2)
          ++st->data_folded;
        else
          ++st->const_folded;
      }
    } else if (st) {
      ++st->ops_removed;
    }
    replace[oi.v] = std::move(consts);
  }
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    for (OpId oi : m.region(r).ops) {
      const auto it = replace.find(oi.v);
      if (it == replace.end()) {
        ops.push_back(oi);
      } else {
        ops.insert(ops.end(), it->second.begin(), it->second.end());
      }
    }
    m.region(r).ops = std::move(ops);
  }
  return folded + (int)n_ok;
}
}  // namespace pass_detail
namespace {
// ---------------------------------------------------------------------------
// Loop-invariant code motion

class Licm {
 public:
  Licm(Module& m, uint32_t fn_idx, AnalysisCache& C)
      : m_(m),
        post_ad_(m.functions[fn_idx].role == FunctionRole::FwdBwd),
        I_(C.info(!post_ad_)),
        fn_(fn_idx) {
    if (post_ad_) {
      aliased_ = aliased_storage_values(m_);
      cell_ref_.assign(m_.types.size(), 0);
      for (OpId oi : I_.ops) {
        const Op op = m_.op(oi);
        for (int k = 0; k < op.n_in; ++k)
          if (is_cell_operand(op, k)) cell_ref_[m_.in(op, k).v] = 1;
      }
    }
  }

  int run() {
    region(m_.functions[fn_].body, false);
    return hoisted_;
  }

 private:
  // `in_loop`: region r is inside a loop.
  void region(RegionId r, bool in_loop) {
    const vector<OpId> ops = m_.region(r).ops;
    vector<OpId> out;
    for (OpId oi : ops) {
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_regions; ++k)
        region(op.region_id(k), in_loop || is_loop(op.kind));
      const bool target_loop =
          post_ad_ ? (op.kind == OpKind::For)
                   : (is_loop(op.kind) &&
                      !(op.kind == OpKind::For && (op.law & kForReverse)));
      if (target_loop) {
        const vector<OpId> up = hoist(oi);
        out.insert(out.end(), up.begin(), up.end());
      }
      out.push_back(oi);
    }
    m_.region(r).ops = std::move(out);
  }

  // Hoists what it can out of loop `li`; returns the hoisted ops in order.
  vector<OpId> hoist(OpId li) {
    const Op loop = m_.op(li);
    std::unordered_set<uint32_t> inside;
    for (int k = 0; k < loop.n_regions; ++k)
      walk_regions(m_, loop.region_id(k), [&](RegionId r) {
        for (ValueId a : m_.region(r).args) inside.insert(a.v);
        for (OpId oi : m_.region(r).ops) {
          const Op x = m_.op(oi);
          for (int j = 0; j < x.n_out; ++j) inside.insert(m_.out(x, j).v);
        }
      });
    // An active value leaves any For loop known to run at least once
    // (non-Callback), stamped with kRequiresCompensatedAdjoint so ReverseAd
    // always accumulates its loop adjoints compensated (regardless of trip
    // count; While loops are not folded). Post-AD on FwdBwd has already
    // materialized all pullbacks, so pure non-throwing Bwd ops may hoist freely
    // out of reverse For loops without stamping kRequiresCompensatedAdjoint.
    bool runs_once = false;
    if (!post_ad_ && loop.kind == OpKind::For) {
      int64_t lo, hi;
      runs_once = for_bounds(m_, I_, loop, &lo, &hi) && lo <= hi;
    }
    const auto may_leave = [&](ValueId v) {
      if (post_ad_) return true;
      return !I_.act(v) ||
             (runs_once && m_.functions[fn_].role != FunctionRole::Callback);
    };
    vector<OpId> up;
    for (int k = 0; k < loop.n_regions; ++k) {
      const RegionId r = loop.region_id(k);
      // A While's before region runs at least once; its after region and
      // a For body with unknown or empty bounds may not run.
      const bool first_runs =
          !post_ad_ && (loop.kind == OpKind::While ? k == 0 : runs_once);
      bool barrier = !first_runs;
      bool reject_barrier = !first_runs;
      vector<OpId> keep;
      for (OpId oi : m_.region(r).ops) {
        const Op op = m_.op(oi);
        bool leaves = op.kind != OpKind::Yield;
        for (int j = 0; leaves && j < op.n_out; ++j)
          leaves = may_leave(m_.out(op, j));
        if (leaves && can_hoist(li, oi, op, inside, barrier, reject_barrier)) {
          if (!post_ad_) {
            for (int j = 0; j < op.n_out; ++j) {
              if (I_.act(m_.out(op, j))) {
                m_.or_op_flags(oi, kRequiresCompensatedAdjoint);
                break;
              }
            }
          }
          up.push_back(oi);
          for (int j = 0; j < op.n_out; ++j) inside.erase(m_.out(op, j).v);
          ++hoisted_;
          continue;
        }
        if (op.kind == OpKind::If) lift_consts(oi, inside, up);
        keep.push_back(oi);
        if (op_is_pinned(op) || is_control(op.kind) || op.kind == OpKind::Rng ||
            op.kind == OpKind::CheckIndex || stateful_kernel(m_, op))
          barrier = true;
        if (!reject_barrier && blocks_reject_hoist(li, op))
          reject_barrier = true;
      }
      m_.region(r).ops = std::move(keep);
    }
    return up;
  }

  // Moves the Consts in the branches of If `if_oi` (and of the Ifs nested
  // in them) to `up`. A Const reads nothing, has no effect and cannot
  // throw, so it may run before the loop whether or not the branch runs.
  // The interpreter and the JIT copy a long constant from the pool each
  // time its op runs; in a branch inside a loop, that copy would repeat
  // on every trip. Loops nested in the branches have already lifted their
  // own Consts into the branch.
  void lift_consts(OpId if_oi, std::unordered_set<uint32_t>& inside,
                   vector<OpId>& up) {
    const Op op = m_.op(if_oi);
    for (int k = 0; k < op.n_regions; ++k) {
      const RegionId r = op.region_id(k);
      vector<OpId> keep;
      for (OpId oi : m_.region(r).ops) {
        const Op x = m_.op(oi);
        if (x.kind == OpKind::Const && !op_is_pinned(x)) {
          up.push_back(oi);
          for (int j = 0; j < x.n_out; ++j) inside.erase(m_.out(x, j).v);
          ++hoisted_;
          continue;
        }
        if (x.kind == OpKind::If) lift_consts(oi, inside, up);
        keep.push_back(oi);
      }
      m_.region(r).ops = std::move(keep);
    }
  }

  // An active value (one that depends on a parameter) may leave the loop.
  // Its value keeps its bits: the op reads the same operands. Its adjoint
  // changes grouping: the reverse loop adds each trip's adjoint to the
  // hoisted value's cell, and the op's pullback then multiplies that sum by
  // its partial once, where the loop multiplied each trip's adjoint by the
  // partial and added the products to the operand's adjoint. In real
  // arithmetic the two are equal; in floating point the hoisted form rounds
  // n products fewer, and the sum over the trips is compensated (the fold
  // association, stanlir_ad.cpp: `runs` holds only for a loop of at least
  // kFoldMinTerms trips), so it is as close to the true value or closer
  // (the default tier, TESTING.md). It leaves only a region that runs at
  // least once: out of a loop that runs zero times, its pullback would
  // multiply a zero adjoint by its partial, which is NaN when the partial
  // is infinite (log at 0), where the loop leaves the gradient alone. Fast
  // keeps its regrouping rules.
  // An If(c) with 0 outputs, one empty arm, and the other arm containing only
  // Reject plus pure non-throwing message/arg ops: may hoist out of a loop
  // that runs at least once when no prior Print/FatalError/Rng/CheckIndex/
  // stateful kernel precedes it (!reject_barrier) and every operand it reads
  // is loop-invariant.
  bool blocks_reject_hoist(OpId li, const Op& op) const {
    if (op.kind == OpKind::Print || op.kind == OpKind::FatalError ||
        op.kind == OpKind::Rng || op.kind == OpKind::CheckIndex ||
        stateful_kernel(m_, op))
      return true;
    // Do not hoist a later invariant Reject ahead of a non-Reject op that may
    // throw (e.g. checked Log1m/Lbeta, throwing Extract/IDiv/CallKernel),
    // since that can change which exception the caller observes.
    if (op.kind != OpKind::Reject && !is_control(op.kind) &&
        op_may_throw_at(li, op))
      return true;
    for (int k = 0; k < op.n_regions; ++k) {
      for (OpId child : m_.region(op, k).ops) {
        if (blocks_reject_hoist(li, m_.op(child))) return true;
      }
    }
    return false;
  }

  bool invariant_reject_if(OpId li, OpId if_oi, const Op& op) const {
    if (op.kind != OpKind::If || op.n_out != 0 || op.n_regions != 2)
      return false;
    auto is_empty = [&](int arm) {
      const Region& r = m_.region(op, arm);
      return r.ops.size() == 1 && m_.op(r.ops[0]).kind == OpKind::Yield;
    };
    auto is_reject_only = [&](int arm) {
      const Region& r = m_.region(op, arm);
      bool has_reject = false;
      for (OpId oi : r.ops) {
        const Op x = m_.op(oi);
        if (x.kind == OpKind::Yield) continue;
        if (x.kind == OpKind::Reject) {
          has_reject = true;
          continue;
        }
        if (!pure_kind(m_, x) || op_is_pinned(x) ||
            op_may_throw_at(li, x, oi, if_oi))
          return false;
      }
      return has_reject;
    };
    return (is_empty(1) && is_reject_only(0)) ||
           (is_empty(0) && is_reject_only(1));
  }

  // Whether op may throw once hoisted to the front of loop li. An op inside
  // a control op hoisted whole (op_oi in hoist_root) keeps the guards that
  // hoist_root holds itself.
  bool op_may_throw_at(OpId li, const Op& op, OpId op_oi = {},
                       OpId hoist_root = {}) const {
    if (op_oi.valid() && hoist_root.valid())
      return pass_detail::op_may_throw_at(m_, I_, op, op_oi, hoist_root, li);
    return pass_detail::op_may_throw_at(m_, I_, op, li);
  }

  bool subtree_may_throw_at(OpId li, OpId hoist_root, const Op& op) const {
    for (int k = 0; k < op.n_regions; ++k) {
      for (OpId oi : m_.region(op, k).ops) {
        const Op x = m_.op(oi);
        if (x.kind == OpKind::Yield) continue;
        if (op_may_throw_at(li, x, oi, hoist_root)) return true;
        if (x.n_regions > 0 && subtree_may_throw_at(li, hoist_root, x))
          return true;
      }
    }
    return false;
  }

  bool can_hoist(OpId li, OpId oi, const Op& op,
                 const std::unordered_set<uint32_t>& inside, bool barrier,
                 bool reject_barrier) const {
    bool throws = op_may_throw_at(li, op);
    bool is_reject_guard = false;
    if (op.kind == OpKind::CheckIndex) {
      if (post_ad_) return false;
      throws = true;
    } else if (is_control(op.kind)) {
      if (post_ad_) return false;
      if (op.kind == OpKind::For && (op.law & (kForReverse | kLoopPushTrip)))
        return false;
      if (op.kind == OpKind::While && (op.law & kLoopPushTrip)) return false;
      if (op.kind == OpKind::If && (op.law & kIfPushBit)) return false;
      if (invariant_reject_if(li, oi, op)) {
        is_reject_guard = true;
      } else if (!pure_subtree(m_, op, true)) {
        return false;
      } else if (subtree_may_throw_at(li, oi, op)) {
        if (reject_barrier) return false;
        throws = true;
      }
    } else if (!pure_kind(m_, op)) {
      return false;
    }
    if (is_reject_guard ? reject_barrier : (throws && barrier)) return false;
    if (post_ad_) {
      for (int j = 0; j < op.n_out; ++j)
        if (aliased_[m_.out(op, j).v] || cell_ref_[m_.out(op, j).v])
          return false;
      for (int k = 0; k < op.n_in; ++k)
        if (aliased_[m_.in(op, k).v]) return false;
    }
    // A static read of an active container (an Extract at constant
    // indices) is a load: moving it saves nothing, and the vectorizer reads
    // such Extracts in the loop as elements at known indices, for a lane
    // Gather or an interleaved chain. As in Cse (PR #755), it stays next
    // to its reader.
    if (!post_ad_ && op.kind == OpKind::Extract && op.n_out == 1 &&
        I_.act(m_.out(op, 0))) {
      bool static_read = true;
      for (int k = 1; static_read && k < op.n_in; ++k)
        static_read = const_data(m_, I_, m_.in(op, k)) != nullptr;
      if (static_read) return false;
    }
    for (ValueId v : all_reads(m_, op))
      if (inside.count(v.v)) return false;
    return true;
  }

  Module& m_;
  bool post_ad_;
  const FnInfo& I_;
  uint32_t fn_;
  vector<uint8_t> aliased_;
  vector<uint8_t> cell_ref_;
  int hoisted_ = 0;
};
}  // namespace
namespace pass_detail {
int run_licm(Module& m, uint32_t fn_idx, AnalysisCache& C) {
  return Licm(m, fn_idx, C).run();
}
}  // namespace pass_detail
namespace {
// ---------------------------------------------------------------------------
// CSE

struct KeyHash {
  size_t operator()(const vector<uint64_t>& k) const {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t w : k) {
      h ^= w;
      h *= 1099511628211ull;
      h ^= h >> 29;
    }
    return (size_t)h;
  }
};

void push_type(vector<uint64_t>& key, const Type& t,
               bool include_static_var = true) {
  const uint64_t flags = include_static_var ? (t.flags & kStaticVar) : 0u;
  key.push_back((uint64_t)t.elem | (uint64_t)t.rank << 8 |
                (uint64_t)t.layout << 16 | flags << 24 |
                (uint64_t)t.size_class << 32);
  for (int k = 0; k < t.rank; ++k) key.push_back((uint64_t)t.dims[(size_t)k]);
}

bool commutative(const Op& op) {
  if (op.kind == OpKind::Cmp)
    return (CmpOp)op.sub == CmpOp::Eq || (CmpOp)op.sub == CmpOp::Ne;
  if (op.kind != OpKind::Binary) return false;
  switch ((BinaryOp)op.sub) {
    case BinaryOp::Add:
    case BinaryOp::Mul:
    case BinaryOp::IAdd:
    case BinaryOp::IMul:
    case BinaryOp::And:
    case BinaryOp::Or:
      return true;
    default:
      // fmax and fmin route a tie by operand order; hypot and
      // log_sum_exp are not promised to be symmetric in every bit.
      return false;
  }
}

// Default mode keeps the order in which CmdStan accumulates adjoints, with
// one exception that the term phases make. A value whose
// every use is a TargetAdd, or a scalar Add whose own output is such a
// value, has a whole-number adjoint: each TargetAdd adds 1 to it and an Add
// passes it on. Two such values that compute the same thing from the same
// inputs merge into one value whose adjoint is the sum of the two whole
// numbers, which is exact, so the merged pullback runs once with seed k
// where the copies ran k times with seed 1. The ops that only such a value
// reads (in its region) merge with it when they match too: they then pass
// on the same seed k. An op that something else also reads never merges,
// so no other adjoint is summed before its pullback. The copies' adjoints
// still reach the shared inputs in a different order. The term list then
// names the survivor k times, and pass_split_target_sums replaces those
// TargetAdds with one TargetAdd of the survivor times k.
//
// The term phases walk the function again after the walk that merges
// values, with the same analysis. Phase::Terms merges only values that
// TargetAdds read directly, which keeps a term that an Add of two terms
// reads whole for the Add to merge as one; Phase::AllTerms then merges the
// remaining whole values. A merge only adds uses to the value that it
// keeps, which uses_ counts, and the walks skip the ops that they drop, so
// what the analysis says about the rest still holds.
class Cse {
 public:
  enum class Phase { Values, Terms, AllTerms };
  Cse(Module& m, uint32_t fn_idx, const PassOptions& opt)
      : m_(m),
        post_ad_(m.functions[fn_idx].role == FunctionRole::FwdBwd),
        I_(analyze(m, fn_idx, !post_ad_)),
        regroup_from_(opt.cse_regroup_from),
        fn_(fn_idx),
        drop_(m.num_ops(), 0) {
    if (post_ad_) {
      aliased_ = aliased_storage_values(m_);
      cell_ref_.assign(m_.types.size(), 0);
      for (OpId oi : I_.ops) {
        const Op op = m_.op(oi);
        for (int k = 0; k < op.n_in; ++k)
          if (is_cell_operand(op, k)) cell_ref_[m_.in(op, k).v] = 1;
      }
    }
  }

  int run() {
    const RegionId body = m_.functions[fn_].body;
    scope(body);
    if (!post_ad_ && whole_values()) {
      // The term phases rewrite operands in place and record their merges
      // in rm_ and drop_: keep what the value walk left, to run them again
      // when a merge would leave a mixed sum (block_mixed).
      vector<ValueId> operands;
      for (OpId oi : I_.ops) {
        const Op op = m_.op(oi);
        for (int k = 0; k < op.n_in; ++k) operands.push_back(m_.in(op, k));
      }
      const Remap rm = rm_;
      const vector<uint8_t> drop = drop_;
      const int removed = removed_;
      for (int round = 0;; ++round) {
        phase_ = Phase::Terms;
        scope(body);
        phase_ = Phase::AllTerms;
        scope(body);
        const bool more = round < kMixedRounds && block_mixed(drop);
        if (!more && round < kMixedRounds) break;
        size_t at = 0;
        for (OpId oi : I_.ops) {
          const Op op = m_.op(oi);
          for (int k = 0; k < op.n_in; ++k)
            m_.operands[op.first_in + (uint32_t)k] = operands[at++];
        }
        rm_ = rm;
        drop_ = drop;
        removed_ = removed;
        tree_.clear();
        kept_.clear();
        trees_.clear();
        // Blocking did not settle: keep CmdStan's order everywhere.
        if (!more) break;
      }
    }
    drop_ops(m_, fn_, drop_);
    apply_remap(m_, fn_, rm_);
    return removed_;
  }

 private:
  // The keys that a scope added, as the table holds them (a node's key does
  // not move when the table grows).
  using Added = vector<const vector<uint64_t>*>;

  void scope(RegionId r) {
    Added added;
    ops(r, added);
    for (const vector<uint64_t>* k : added) table_.erase(table_.find(*k));
  }

  void ops(RegionId r, Added& added) {
    for (OpId oi : m_.region(r).ops) {
      if (drop_[oi.v]) continue;
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        if (is_cell_operand(op, k)) continue;
        ValueId& v = m_.operands[op.first_in + (uint32_t)k];
        v = rm_.get(v);
      }
      // Every region sees the scope around the op. A While's after region
      // does not see its before region: build_reverse_ad passes values
      // between the two only through the before region's Yield.
      if (op.n_regions > 0) {
        for (int k = 0; k < op.n_regions; ++k) scope(op.region_id(k));
        continue;
      }
      if (phase_ != Phase::Values) {
        term(oi, added);
        continue;
      }
      vector<uint64_t>& key = value_key_;
      key.clear();
      bool guarded = false;
      if (!make_key(oi, op, key, false, &guarded)) continue;
      const auto found = table_.find(key);
      if (found == table_.end()) {
        added.push_back(&table_.emplace(key, oi).first->first);
        continue;
      }
      if (post_ad_) {
        bool cell_pinned = false;
        for (int j = 0; j < op.n_out; ++j)
          if (cell_ref_[m_.out(op, j).v]) cell_pinned = true;
        if (cell_pinned) continue;
      }
      if (guarded && !adjoint_free_merge(found->second, oi)) continue;
      if (op.flags & kRequiresCompensatedAdjoint)
        m_.or_op_flags(found->second, kRequiresCompensatedAdjoint);
      const Op keep = m_.op(found->second);
      for (int j = 0; j < op.n_out; ++j) {
        rm_.set(m_.out(op, j), m_.out(keep, j));
        if (!sink_.empty()) sink_[m_.out(keep, j).v] |= sink_[m_.out(op, j).v];
      }
      drop_[oi.v] = 1;
      ++removed_;
    }
  }

  // Whether an active op `y` may merge into the identical op `keep` before
  // it without changing how any adjoint is summed (outside Fast). That
  // holds when the adjoint of at most one of the two can be nonzero (it
  // reaches no TargetAdd and no result of the function, as an unused copy
  // that lowering left does), and when no op between the two, in their
  // region, adds to an adjoint: the merged pullback runs at keep's place
  // where y's ran at its own, and only ops in between could see the
  // difference.
  bool adjoint_free_merge(OpId keep, OpId y) {
    const RegionId r = I_.op_region[keep.v];
    if (r != I_.op_region[y.v] || I_.op_pos[y.v] <= I_.op_pos[keep.v] ||
        I_.op_pos[y.v] - I_.op_pos[keep.v] > kAdjointFreeSpan)
      return false;
    if (sink_.empty()) find_sinks();
    auto reaches = [&](OpId oi) {
      const Op op = m_.op(oi);
      if (op.n_regions || op.kind == OpKind::TargetAdd) return true;
      for (int j = 0; j < op.n_out; ++j)
        if (sink_[m_.out(op, j).v]) return true;
      return false;
    };
    if (reaches(keep) && reaches(y)) return false;
    const vector<OpId>& ops = m_.region(r).ops;
    for (uint32_t p = I_.op_pos[keep.v] + 1; p < I_.op_pos[y.v]; ++p)
      if (!drop_[ops[p].v] && reaches(ops[p])) return false;
    return true;
  }

  // sink_: the values from which a derivative can flow to a TargetAdd or a
  // result of the function.
  void find_sinks() {
    const size_t nv = m_.types.size();
    vector<vector<uint32_t>> bwd(nv);
    derivative_edges(m_, I_,
                     [&](ValueId a, ValueId b) { bwd[b.v].push_back(a.v); });
    sink_.assign(nv, 0);
    vector<uint32_t> stack;
    auto mark = [&](ValueId v) {
      if (f64(m_, v) && !sink_[v.v]) {
        sink_[v.v] = 1;
        stack.push_back(v.v);
      }
    };
    for (OpId oi : I_.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::TargetAdd)
        for (int k = 0; k < op.n_in; ++k) mark(m_.in(op, k));
    }
    for (ValueId v : m_.functions[fn_].results) mark(v);
    while (!stack.empty()) {
      const uint32_t v = stack.back();
      stack.pop_back();
      for (uint32_t w : bwd[v]) mark(ValueId{w});
    }
  }

  // Whether `v` is active and read by one op only, in its own region.
  bool single(ValueId v) const {
    if (!I_.act(v) || I_.n_uses(v) != 1 || I_.users[v.v].size() != 1)
      return false;
    return I_.op_region[I_.users[v.v][0].first.v] == I_.region_of(v);
  }

  // Whether each value is whole (the comment above the class), whether
  // only TargetAdds read it, and whether a chain of single reads leads
  // from it to a whole value, which a tree needs. A reader follows its
  // value in the pre-order, so a walk backwards settles a value's reader
  // before the value. Returns whether two values are whole.
  bool whole_values() {
    flags_.assign(m_.types.size(), 0);
    int found = 0;
    for (size_t p = I_.ops.size(); p-- > 0;) {
      const Op op = m_.op(I_.ops[p]);
      if (op.n_out != 1) continue;
      const ValueId y = m_.out(op, 0);
      if (!I_.act(y) || !f64(m_, y) || I_.n_uses(y) == 0 ||
          I_.n_uses(y) != I_.users[y.v].size())
        continue;
      bool whole = true, top = true;
      for (const auto& use : I_.users[y.v]) {
        const Op u = m_.op(use.first);
        if (u.kind == OpKind::TargetAdd && u.n_in == 1) continue;
        top = false;
        whole = whole && u.kind == OpKind::Binary &&
                (BinaryOp)u.sub == BinaryOp::Add && u.law == 0 && u.n_in == 2 &&
                u.n_out == 1 && len(m_, y) == 1 && len(m_, m_.out(u, 0)) == 1 &&
                (flags_[m_.out(u, 0).v] & kWhole);
      }
      bool reach = whole;
      if (!reach && single(y)) {
        const Op u = m_.op(I_.users[y.v][0].first);
        reach = u.n_out == 1 && (flags_[m_.out(u, 0).v] & kReach);
      }
      flags_[y.v] = (uint8_t)((whole ? kWhole : 0) | (whole && top ? kTop : 0) |
                              (reach ? kReach : 0));
      found += whole;
    }
    return found >= 2;
  }

  // The element of its first operand whose adjoint a reader adds to: the
  // constant index of an Extract, or -1 for all of them.
  int64_t element(OpId oi) const {
    const Op op = m_.op(oi);
    if (op.kind != OpKind::Extract || op.n_in < 2) return -1;
    return const_flat_index(m_, I_, op, 1, op.n_in - 1, m_.type(m_.in(op, 0)));
  }

  // Whether the Extract `oi`, whose index is affine in a loop index, reads
  // flat element `e` on no trip. With e = -1: whether `oi` is such an
  // Extract.
  bool misses(OpId oi, int64_t e) const {
    const Op op = m_.op(oi);
    Affine a;
    if (op.kind != OpKind::Extract || op.n_in < 2 ||
        !flat_index_affine(m_, I_, op, 1, op.n_in - 1, m_.type(m_.in(op, 0)),
                           &a) ||
        a.iv == kNone || a.coef == 0)
      return false;
    if (e < 0) return true;  // affine: misses() can answer for an element
    if (e < a.lo() || e > a.hi()) return true;
    return (e - a.off) % a.coef != 0;
  }

  // Whether block_mixed blocked element `e` of `x` (-1: any element).
  bool blocked(ValueId x, int64_t e) const {
    if (blocked_.count({x.v, -1})) return true;
    return e >= 0 ? blocked_.count({x.v, e}) != 0
                  : blocked_some_.count(x.v) != 0;
  }

  // Whether the op's output is the root of a tree that a merge kept, or a
  // single read on the way to one: its pullback then runs once for the
  // copies, with their summed seed.
  bool merged_member(OpId oi, std::unordered_map<uint32_t, bool>& memo) {
    const auto it = memo.find(oi.v);
    if (it != memo.end()) return it->second;
    const Op op = m_.op(oi);
    bool r = false;
    if (op.n_out == 1) {
      const ValueId y = m_.out(op, 0);
      r = kept_.count(y.v) != 0;
      if (!r && single(y)) r = merged_member(I_.users[y.v][0].first, memo);
    }
    memo[oi.v] = r;
    return r;
  }

  // The term phases change the order in which an input of a merged tree
  // sums its adjoint: each group of copies adds its contribution once, as
  // a lump, where CmdStan adds each copy's contribution in turn. When every
  // contribution belongs to such a group, the input sums a few lumps,
  // which rounds fewer times than CmdStan's sum. When the input also takes
  // many contributions that do not merge (a loop, or copies that differ),
  // those still add one at a time, but starting from the lumps rather
  // than from where CmdStan's sum was, so their rounding errors no longer
  // cancel as CmdStan's did: an ill-conditioned sum can then land farther
  // from the true value than the default tier allows. Blocks each active
  // input that a merge reached and that takes more than kMixedSequential
  // contributions that do not merge, or one from another region, unless
  // merged copies make up most of its contributions: its sum is then
  // mostly lumps, and shorter than CmdStan's. Returns
  // whether it blocked a value that it had not blocked before. `before`:
  // drop_ as the value walk left it.
  bool block_mixed(const vector<uint8_t>& before) {
    std::unordered_map<uint32_t, bool> memo;
    auto merged = [&](OpId oi) {
      return (drop_[oi.v] && !before[oi.v]) || merged_member(oi, memo);
    };
    // The contributions to each input, tallied once per input and region
    // of the merged op that reads it: by constant element, for reads of
    // any element, and the reads by a loop of elements affine in its index.
    struct Tally {
      int64_t sequential = 0, lumped = 0;
      void add(const Tally& t) {
        sequential += t.sequential;
        lumped += t.lumped;
      }
    };
    struct Reads {
      Tally all, any;
      std::unordered_map<int64_t, Tally> at;
      vector<std::pair<OpId, Tally>> affine;
    };
    std::map<std::pair<uint32_t, uint32_t>, Reads> reads;
    auto reads_of = [&](ValueId x, RegionId r) -> const Reads& {
      const auto [it, fresh] = reads.try_emplace({x.v, r.v});
      Reads& R = it->second;
      if (!fresh) return R;
      OpId last{};
      for (const auto& use : I_.users[x.v]) {
        if (use.first == last) continue;
        last = use.first;
        Tally t;
        if (merged(use.first))
          t.lumped = 1;
        else
          t.sequential = I_.op_region[use.first.v] == r ? 1 : kMixedLoop;
        R.all.add(t);
        const int64_t f = use.second == 0 ? element(use.first) : -1;
        if (f >= 0)
          R.at[f].add(t);
        else if (use.second == 0 && misses(use.first, -1))
          R.affine.emplace_back(use.first, t);
        else
          R.any.add(t);
      }
      return R;
    };
    bool grew = false;
    std::set<std::pair<uint32_t, int64_t>> seen;
    for (OpId oi : I_.ops) {
      if (!merged(oi)) continue;
      const Op op = m_.op(oi);
      const RegionId r = I_.op_region[oi.v];
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId x = m_.in(op, k);
        const int64_t e = k == 0 ? element(oi) : -1;
        if (!I_.act(x) || blocked(x, e) || !seen.insert({x.v, e}).second)
          continue;
        const Reads& R = reads_of(x, r);
        Tally t = R.all;
        if (e >= 0) {
          // Reads of other elements add nothing to element e's adjoint.
          t = R.any;
          if (const auto it = R.at.find(e); it != R.at.end()) t.add(it->second);
          for (const auto& [use, u] : R.affine)
            if (!misses(use, e)) t.add(u);
        }
        if (t.sequential > kMixedSequential && t.sequential >= t.lumped) {
          blocked_.insert({x.v, e});
          if (e >= 0) blocked_some_.insert(x.v);
          grew = true;
        }
      }
    }
    return grew;
  }

  // Whether `v`, an input of an op in region `r`, belongs to that op's
  // tree: a single read (single()) in `r`, which no merge has given more
  // reads, defined by an op that has a tree key.
  bool in_tree(ValueId v, RegionId r) const {
    return I_.region_of(v) == r && tree_.count(v.v) && !kept_.count(v.v) &&
           single(v);
  }

  void term(OpId oi, Added& added) {
    const Op op = m_.op(oi);
    if (op.n_out != 1 || op.kind == OpKind::CheckIndex) return;
    const ValueId y = m_.out(op, 0);
    if (!(flags_[y.v] & kReach)) return;
    // A tree that reads a blocked value keeps no key, so neither it nor a
    // tree above it merges.
    for (int k = 0; k < op.n_in; ++k)
      if (blocked(m_.in(op, k), k == 0 ? element(oi) : -1)) return;
    key_.clear();
    if (!make_key(oi, op, key_, true)) return;
    auto id = trees_.find(key_);
    if (id == trees_.end())
      id = trees_.emplace(key_, (uint64_t)trees_.size() + 1).first;
    tree_[y.v] = id->second;
    if (!(flags_[y.v] & kWhole) ||
        (phase_ == Phase::Terms && !(flags_[y.v] & kTop)))
      return;
    const vector<uint64_t> at = {~0ull, id->second};
    const auto found = table_.find(at);
    if (found == table_.end()) {
      added.push_back(&table_.emplace(at, oi).first->first);
      return;
    }
    const ValueId keep = m_.out(m_.op(found->second), 0);
    rm_.set(y, keep);
    kept_.insert(keep.v);
    drop_tree(oi);
  }

  void drop_tree(OpId oi) {
    drop_[oi.v] = 1;
    ++removed_;
    const Op op = m_.op(oi);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId v = m_.in(op, k);
      if (in_tree(v, I_.op_region[oi.v])) drop_tree(I_.def(v));
    }
  }

  // With `tree`, an active output may merge, and an input in the op's tree
  // (in_tree) stands for its tree's key rather than its own value.
  // `guarded`: set when an output is active and the mode does not let it
  // regroup, so that the merge needs adjoint_free_merge.
  bool make_key(OpId oi, const Op& op, vector<uint64_t>& key, bool tree = false,
                bool* guarded = nullptr) const {
    if (op.kind == OpKind::CheckIndex) {
      if (post_ad_) return false;
      key = {(uint64_t)op.kind, op.sub, op.aux, m_.in(op, 0).v};
      return true;
    }
    if (!pure_kind(m_, op) || op.n_out < 1) return false;
    if (post_ad_) {
      for (int j = 0; j < op.n_out; ++j)
        if (aliased_[m_.out(op, j).v]) return false;
      for (int k = 0; k < op.n_in; ++k)
        if (aliased_[m_.in(op, k).v]) return false;
    } else {
      bool all_const_idx = op.kind == OpKind::Extract;
      for (int k = 1; all_const_idx && k < op.n_in; ++k)
        all_const_idx = const_data(m_, I_, m_.in(op, k)) != nullptr;
      for (int j = 0; j < op.n_out && !tree; ++j) {
        const ValueId y = m_.out(op, j);
        // PR #755: a static read of an active value stays next to its reader.
        if (all_const_idx && I_.act(y)) return false;
        if (!may_regroup(I_, y) && oi.v < regroup_from_) {
          if (!guarded) return false;
          *guarded = true;
        }
      }
    }
    key.push_back(
        (uint64_t)op.kind | (uint64_t)op.sub << 16 | (uint64_t)op.law << 32 |
        (uint64_t)(op.flags & ~(kMayThrow | kRequiresCompensatedAdjoint))
            << 40);
    key.push_back((uint64_t)op.n_in | (uint64_t)op.n_out << 16);
    switch (op.kind) {
      case OpKind::Const: {
        const ValueId y = m_.out(op, 0);
        for (int64_t k = 0; k < len(m_, y); ++k)
          key.push_back(bits_of(m_.pool[op.aux + (size_t)k]));
        break;
      }
      case OpKind::CallKernel: {
        const KernelSite& s = m_.sites[op.aux];
        if (s.rematerializable) return false;
        key.push_back((uint64_t)s.opcode | (uint64_t)s.variant << 16 |
                      (uint64_t)s.unit_seed << 24 | (uint64_t)s.n_in << 32 |
                      (uint64_t)s.may_throw << 40 |
                      (uint64_t)s.primal_read_mask << 48 |
                      (uint64_t)s.adjoint_mask << 56);
        key.push_back((uint64_t)s.noexcept_call);
        key.push_back((uint64_t)(uintptr_t)s.forward);
        key.push_back((uint64_t)(uintptr_t)s.backward);
        key.push_back((uint64_t)(uintptr_t)s.primal_reads);
        key.push_back((uint64_t)(uintptr_t)s.adj_overwrite);
        key.push_back((uint64_t)(uintptr_t)s.udata.get());
        key.push_back((uint64_t)s.scratch_len);
        key.push_back((uint64_t)s.dyn_lengths |
                      (uint64_t)(uint8_t)s.dyn_extent_in << 8);
        key.push_back((uint64_t)s.dyn_capacity);
        key.push_back((uint64_t)s.out_len);
        for (int64_t x : s.in_len) key.push_back((uint64_t)x);
        key.push_back(s.idata.size());
        for (int32_t x : s.idata) key.push_back((uint64_t)(uint32_t)x);
        break;
      }
      case OpKind::Arg:
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast:
      case OpKind::Extract:
      case OpKind::Insert:
      case OpKind::Gather:
      case OpKind::ScatterAdd:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Concat:
      case OpKind::Reduce:
      case OpKind::For:
      case OpKind::While:
      case OpKind::If:
      case OpKind::Yield:
      case OpKind::TargetAdd:
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::Rng:
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadF64:
      case OpKind::TapeReadBit:
      case OpKind::TapeReadTrip:
      case OpKind::AdjAccum:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
      case OpKind::Copy:
      case OpKind::CheckIndex:
      case OpKind::DotRun:
      // Never reached: not pure, so no two of them merge.
      case OpKind::CustomVjp:
      case OpKind::Count_:
        key.push_back(op.aux);
        break;
    }
    vector<uint64_t> ins((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId v = m_.in(op, k);
      const bool sub = tree && in_tree(v, I_.op_region[oi.v]);
      ins[(size_t)k] = sub ? 1ull << 63 | tree_.at(v.v) : v.v;
    }
    if (commutative(op) && ins.size() == 2 && ins[0] > ins[1])
      std::swap(ins[0], ins[1]);
    for (uint64_t v : ins) key.push_back(v);
    for (int j = 0; j < op.n_out; ++j)
      push_type(key, m_.type(m_.out(op, j)), !post_ad_);
    return true;
  }

  Module& m_;
  bool post_ad_;
  FnInfo I_;
  uint32_t regroup_from_;
  uint32_t fn_;
  vector<uint8_t> aliased_;
  vector<uint8_t> cell_ref_;
  Phase phase_ = Phase::Values;
  Remap rm_;
  vector<uint8_t> drop_;
  std::unordered_map<vector<uint64_t>, OpId, KeyHash> table_;
  int removed_ = 0;
  // The term phases: whole_values' flags, each value's tree key, and the
  // values that merges gave more reads.
  enum : uint8_t { kWhole = 1, kTop = 2, kReach = 4 };
  vector<uint8_t> flags_;
  std::unordered_map<uint32_t, uint64_t> tree_;
  std::unordered_set<uint32_t> kept_;
  std::unordered_map<vector<uint64_t>, uint64_t, KeyHash> trees_;
  vector<uint64_t> key_;
  // ops' key of the op at hand, reused so that a lookup allocates nothing.
  vector<uint64_t> value_key_;
  // block_mixed: the inputs (and elements) whose trees do not merge, the
  // values with a blocked element, and the bounds.
  static constexpr int kMixedSequential = 4;
  // What a read in another region, such as a loop body, counts for in
  // block_mixed: its trips may add any number of contributions.
  static constexpr int kMixedLoop = 1 << 20;
  static constexpr int kMixedRounds = 4;
  std::set<std::pair<uint32_t, int64_t>> blocked_;
  std::unordered_set<uint32_t> blocked_some_;
  // adjoint_free_merge: find_sinks' flags, and the most ops between.
  vector<uint8_t> sink_;
  static constexpr uint32_t kAdjointFreeSpan = 32;
};

// ---------------------------------------------------------------------------
// Store forwarding

// How the elements that two single-element accesses select compare.
enum class IndexRel { Same, Disjoint, Unknown };

IndexRel compare_index(const Module& m, const FnInfo& I, const Op& a, int fa,
                       const Op& b, int fb, int count, const Type& t) {
  bool same_ids = true;
  for (int k = 0; k < count; ++k)
    same_ids = same_ids && m.in(a, fa + k) == m.in(b, fb + k);
  if (same_ids) return IndexRel::Same;
  Affine x, y;
  if (!flat_index_affine(m, I, a, fa, count, t, &x) ||
      !flat_index_affine(m, I, b, fb, count, t, &y))
    return IndexRel::Unknown;
  if (x.iv != y.iv) return IndexRel::Unknown;
  if (x.coef == y.coef && x.off == y.off) return IndexRel::Same;
  if (x.coef == y.coef) return IndexRel::Disjoint;
  return IndexRel::Unknown;
}

// Whether Extract `e` of the element that single-element Insert `w` stores
// may read the stored value v itself in every mode: v has no other reader,
// and the Insert's result x' no other reader that sees that element, only
// Inserts that overwrite it. The element's adjoint in x' is then the
// Extract's adjoint alone, 0 + a, which the Insert's pullback adds to v's
// zero adjoint; reading v directly, the Extract's readers add the same
// terms to v's adjoint, in the same order, as they added them to the
// Extract's.
bool exact_forward(const Module& m, const FnInfo& I, OpId w, OpId e) {
  const Op ins = m.op(w);
  const ValueId v = m.in(ins, ins.n_in - 1), x = m.out(ins, 0);
  // A function result counts as a use but has no user.
  if (I.n_uses(v) != 1 || I.n_uses(x) != I.users[x.v].size()) return false;
  const int count = ins.n_in - 2;
  const Type& t = m.type(x);
  bool read = false;
  for (const auto& u : I.users[x.v]) {
    const Op r = m.op(u.first);
    if (u.first == e) {
      read = true;
      continue;
    }
    if (u.second != 0 || !single_element_insert(m, r) || r.n_in != ins.n_in ||
        compare_index(m, I, ins, 1, r, 1, count, t) != IndexRel::Same)
      return false;
  }
  return read;
}

int forward_stores(Module& m, uint32_t fn_idx, PassStats* st) {
  const FnInfo I = analyze(m, fn_idx);
  Remap rm;
  int n = 0;
  for (OpId oi : I.ops) {
    const Op e = m.op(oi);
    if (e.kind != OpKind::Extract || e.n_out != 1) continue;
    const ValueId y = m.out(e, 0);
    const int count = e.n_in - 1;
    const Type& t = m.type(m.in(e, 0));
    ValueId src = m.in(e, 0);
    bool done = false;
    for (int guard = 0; guard < 1 << 16 && !done; ++guard) {
      const OpId d = I.def(src);
      if (!d.valid()) break;
      const Op w = m.op(d);
      if (single_element_insert(m, w) && w.n_in - 2 == count &&
          same_shape(m.type(m.in(w, 0)), t)) {
        const IndexRel rel = compare_index(m, I, w, 1, e, 1, count, t);
        if (rel == IndexRel::Same) {
          const ValueId v = m.in(w, w.n_in - 1);
          if (len(m, v) == 1 && m.type(v).elem == m.type(y).elem &&
              ((may_regroup(I, v) && may_regroup(I, y)) ||
               (src == m.in(e, 0) && exact_forward(m, I, d, oi)))) {
            rm.set(y, v);
            ++n;
          }
          done = true;
        } else if (rel == IndexRel::Disjoint) {
          src = m.in(w, 0);
        } else {
          break;
        }
        continue;
      }
      if (w.kind == OpKind::Broadcast && w.n_in == 1) {
        const ValueId s = m.in(w, 0);
        if (len(m, s) == 1 && m.type(s).elem == m.type(y).elem &&
            may_regroup(I, s)) {
          rm.set(y, s);
          ++n;
        }
        done = true;
        continue;
      }
      if (w.kind == OpKind::Const) {
        const int64_t k = const_flat_index(m, I, e, 1, count, t);
        if (k < 0) break;
        // The Extract itself becomes the constant: it keeps its value id.
        Op c = e;
        const double x = m.pool[w.aux + (size_t)k];
        c.kind = OpKind::Const;
        c.sub = 0;
        c.law = 0;
        c.flags = 0;
        c.n_in = 0;
        c.aux = (uint32_t)m.pool.size();
        m.pool.push_back(x);
        m.replace_op(oi, c);
        ++n;
        done = true;
        continue;
      }
      if (w.kind == OpKind::Concat) {
        const int64_t k = const_flat_index(m, I, e, 1, count, t);
        if (k < 0) break;
        int64_t off = 0;
        for (int p = 0; p < w.n_in; ++p) {
          const ValueId part = m.in(w, p);
          const int64_t lp = len(m, part);
          if (k < off + lp) {
            if (lp == 1 && m.type(part).elem == m.type(y).elem &&
                may_regroup(I, part)) {
              rm.set(y, part);
              ++n;
            }
            break;
          }
          off += lp;
        }
        done = true;
        continue;
      }
      break;
    }
    if (!done && src != m.in(e, 0) && may_regroup(I, y) &&
        may_regroup(I, src)) {
      m.operands[e.first_in] = src;
      ++n;
    }
  }
  apply_remap(m, fn_idx, rm);
  if (st) st->stores_forwarded += n;
  return n;
}

// Insert(Insert(base, i, v1), i, v2), where nothing else reads the inner
// version, becomes Insert(base, i, v2). The inner Insert goes even when its
// index may be out of range, provided nothing with an effect runs between
// the two: the outer one then throws the same error.
int elide_overwritten_stores(Module& m, uint32_t fn_idx, PassStats* st) {
  const FnInfo I = analyze(m, fn_idx, false);
  vector<uint8_t> drop(m.num_ops(), 0);
  int n = 0;
  for (OpId oi : I.ops) {
    const Op w2 = m.op(oi);
    if (!single_element_insert(m, w2)) continue;
    const ValueId mid = m.in(w2, 0);
    const OpId d = I.def(mid);
    if (!d.valid() || drop[d.v] || I.n_uses(mid) != 1) continue;
    const Op w1 = m.op(d);
    if (!single_element_insert(m, w1) || w1.n_in != w2.n_in) continue;
    const Type& t = m.type(mid);
    if (compare_index(m, I, w1, 1, w2, 1, w2.n_in - 2, t) != IndexRel::Same)
      continue;
    if (I.op_region[d.v] != I.op_region[oi.v]) continue;
    if (w1.flags & kMayThrow) {
      const vector<OpId>& ops = m.region(I.op_region[oi.v]).ops;
      bool quiet = true;
      for (uint32_t p = I.op_pos[d.v] + 1; quiet && p < I.op_pos[oi.v]; ++p) {
        const Op x = m.op(ops[p]);
        quiet = !op_is_pinned(x) && !is_control(x.kind) &&
                x.kind != OpKind::CallKernel;
      }
      if (!quiet) continue;
    }
    m.operands[w2.first_in] = m.in(w1, 0);
    drop[d.v] = 1;
    ++n;
  }
  drop_ops(m, fn_idx, drop);
  if (st) st->dead_stores_elided += n;
  return n;
}

// A chain of single-use Inserts with constant indices that writes every
// element of its container becomes one Concat of the values that remain.
int concat_full_extent_stores(Module& m, uint32_t fn_idx, PassStats* st) {
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, std::pair<OpId, OpId>>
      replace;  // tail op -> (concat op, reshape op or invalid)
  vector<uint8_t> in_chain(m.num_ops(), 0);
  int n = 0;
  for (size_t p = I.ops.size(); p-- > 0;) {
    const OpId tail = I.ops[p];
    const Op top = m.op(tail);
    if (in_chain[tail.v] || !single_element_insert(m, top)) continue;
    const ValueId out = m.out(top, 0);
    const Type t = m.type(out);
    const int64_t size = t.size();
    if (size < 2 || size > 4096) continue;
    vector<ValueId> at((size_t)size);
    vector<uint8_t> set((size_t)size, 0);
    int64_t covered = 0;
    vector<OpId> chain;
    OpId cur = tail;
    bool ok = true;
    while (true) {
      const Op w = m.op(cur);
      if (!single_element_insert(m, w) || (w.flags & kMayThrow) ||
          I.op_region[cur.v] != I.op_region[tail.v] ||
          !same_shape(m.type(m.in(w, 0)), t)) {
        ok = false;
        break;
      }
      const int64_t k = const_flat_index(m, I, w, 1, w.n_in - 2, t);
      const ValueId v = m.in(w, w.n_in - 1);
      if (k < 0 || len(m, v) != 1 || m.type(v).elem != t.elem) {
        ok = false;
        break;
      }
      chain.push_back(cur);
      if (!set[(size_t)k]) {
        set[(size_t)k] = 1;
        at[(size_t)k] = v;
        ++covered;
      }
      if (covered == size) break;
      const ValueId base = m.in(w, 0);
      const OpId d = I.def(base);
      if (!d.valid() || I.n_uses(base) != 1) {
        ok = false;
        break;
      }
      cur = d;
    }
    if (!ok || covered != size || chain.size() < 2) continue;
    {
      std::unordered_set<uint32_t> seen;
      bool distinct = true;
      for (ValueId v : at)
        if (I.act(v) && !seen.insert(v.v).second) distinct = false;
      if (!distinct) continue;
    }
    for (OpId c : chain) in_chain[c.v] = 1;
    OpId concat, reshape;
    if (t.rank == 1) {
      concat = add_op(m, OpKind::Concat, 0, at, {out});
    } else {
      Type vt = Type::vec((int32_t)size, t.elem);
      vt.flags = (uint8_t)(t.flags & kStaticVar);
      const ValueId flat = add_value(m, vt);
      concat = add_op(m, OpKind::Concat, 0, at, {flat});
      reshape = add_op(m, OpKind::Reshape, 0, {flat}, {out});
    }
    replace[tail.v] = {concat, reshape};
    n += (int)chain.size() - 1;
  }
  if (replace.empty()) return 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    for (OpId oi : m.region(r).ops) {
      const auto it = replace.find(oi.v);
      if (it == replace.end()) {
        ops.push_back(oi);
        continue;
      }
      ops.push_back(it->second.first);
      if (it->second.second.valid()) ops.push_back(it->second.second);
    }
    m.region(r).ops = std::move(ops);
  }
  if (st) st->dead_stores_elided += n;
  return n;
}
}  // namespace
namespace pass_detail {
// ---------------------------------------------------------------------------
// Kernel sites

// A copy of `old` rebound to `opcode`/`variant` with these lengths, keeping
// the contract flags of the old site. False when no kernel is registered.
bool rebind(const KernelSite& old, uint16_t opcode, uint8_t variant,
            const vector<int64_t>& in_len, int64_t out_len, KernelSite* out) {
  KernelSite s;
  if (!bind_kernel_site(opcode, variant, in_len, out_len, old.idata, old.udata,
                        &s))
    return false;
  s.unit_seed = old.unit_seed;
  s.may_throw = old.may_throw;
  s.primal_read_mask = old.primal_read_mask;
  s.adjoint_mask = old.adjoint_mask;
  s.dyn_lengths = old.dyn_lengths;
  s.dyn_extent_in = old.dyn_extent_in;
  s.dyn_capacity = old.dyn_capacity;
  s.rematerializable = old.rematerializable;
  *out = std::move(s);
  return true;
}
}  // namespace pass_detail

void pass_const_fold_and_licm(Module& m, uint32_t fn_idx,
                              const PassOptions& opt, PassStats* stats) {
  // One set of analyses serves each pass until one changes the IR.
  AnalysisCache C(m, fn_idx);
  for (int round = 0; round < 4; ++round) {
    int changed = 0;
    changed += C.changed(prove_no_throw(m, fn_idx, C, stats));
    if (opt.const_fold) {
      changed += C.changed(algebraic_identities(m, fn_idx, C, opt, stats));
      changed += C.changed(fold_constants(m, fn_idx, C, opt, stats));
      changed += C.changed(scalarize_uniform_constants(m, fn_idx, C));
      const int dead = dead_code(m, fn_idx, C);
      if (stats) stats->ops_removed += dead;
    }
    if (opt.licm) {
      const int up = C.changed(Licm(m, fn_idx, C).run());
      if (stats) stats->licm_hoisted += up;
      changed += up;
    }
    if (!changed) break;
  }
}
namespace {
// Post-AD-safe constant folding on FunctionRole::FwdBwd.
// Only folds pure, non-control, non-kernel leaf ops whose inputs and outputs
// are unaliased, not referenced as adjoint cell operands, and carry no adjoint
// cell. Leaves all existing 0-input Const/Arg ops in fn.body untouched so
// Cranelift fixed_values stays intact, and hoists newly folded Const ops
// (reusing the folded op's ValueId) to fn.body entry.
int fold_constants_post_ad(Module& m, uint32_t fn_idx) {
  const Function& fn = m.functions[fn_idx];
  const RegionId fn_body = fn.body;
  const double* data = m.data_pool.empty() ? nullptr : m.data_pool.data();
  const int64_t data_size = (int64_t)m.data_pool.size();

  const vector<uint8_t> aliased = aliased_storage_values(m);
  vector<uint8_t> cell_ref(m.types.size(), 0);
  walk_region(m, fn_body, [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k)
      if (is_cell_operand(op, k)) cell_ref[m.in(op, k).v] = 1;
  });

  // 1: constants only; 2: also data.
  vector<uint8_t> kind(m.types.size(), 0);
  vector<OpId> sources;
  vector<OpId> candidates;

  std::function<void(RegionId)> visit = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Const && op.n_out == 1) {
        const ValueId y = m.out(op, 0);
        if (!aliased[y.v] && !cell_ref[y.v]) {
          kind[y.v] = 1;
          sources.push_back(oi);
        }
        continue;
      }
      if (op.kind == OpKind::Arg && op.n_out == 1) {
        const ValueId y = m.out(op, 0);
        if (data && (int64_t)op.aux + len(m, y) <= data_size && !aliased[y.v] &&
            !cell_ref[y.v]) {
          kind[y.v] = 2;
          sources.push_back(oi);
        }
        continue;
      }
      if (op.n_regions > 0) {
        for (int j = 0; j < op.n_regions; ++j) visit(op.region_id(j));
        continue;
      }
      if (op.kind == OpKind::Yield || op.kind == OpKind::CallKernel ||
          op.n_out == 0 || !pure_kind(m, op) ||
          (op.flags & (kEffect | kKeepUnread | kCompensated)) != 0)
        continue;
      uint8_t k = 1;
      for (int j = 0; j < op.n_in; ++j) {
        const ValueId v = m.in(op, j);
        if (aliased[v.v] || cell_ref[v.v] || kind[v.v] == 0) {
          k = 0;
          break;
        }
        k = std::max(k, kind[v.v]);
      }
      if (!k) continue;
      bool out_ok = true;
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m.out(op, j);
        if (aliased[y.v] || cell_ref[y.v] ||
            (y.v < fn.val_to_adj_cell.size() &&
             fn.val_to_adj_cell[y.v] != kNone) ||
            m.type(y).size_class != SizeClass::Static || len(m, y) <= 0) {
          out_ok = false;
          break;
        }
      }
      if (!out_ok) continue;
      for (int j = 0; j < op.n_out; ++j) kind[m.out(op, j).v] = k;
      candidates.push_back(oi);
    }
  };
  visit(fn_body);
  if (candidates.empty()) return 0;

  std::unordered_set<uint32_t> ok;
  vector<vector<double>> values(candidates.size());
  {
    vector<OpId> all = sources;
    all.insert(all.end(), candidates.begin(), candidates.end());
    FoldEvaluator ev(m, data, all);
    if (ev.run(all)) {
      for (OpId oi : candidates) ok.insert(oi.v);
    } else {
      ev.run(sources);
      std::unordered_set<uint32_t> failed;
      for (OpId oi : candidates) {
        const Op op = m.op(oi);
        bool deps = true;
        for (int j = 0; j < op.n_in; ++j)
          if (failed.count(m.in(op, j).v)) deps = false;
        if (deps && ev.run({oi})) {
          ok.insert(oi.v);
          continue;
        }
        for (int j = 0; j < op.n_out; ++j) failed.insert(m.out(op, j).v);
      }
    }
    for (size_t c = 0; c < candidates.size(); ++c) {
      const OpId oi = candidates[c];
      if (!ok.count(oi.v)) continue;
      const Op op = m.op(oi);
      bool valid = true;
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m.out(op, j);
        const int64_t n = len(m, y);
        const double* p = ev.value(y);
        if (!valid_const_elements(m.type(y).elem, p, n)) {
          valid = false;
          break;
        }
        values[c].insert(values[c].end(), p, p + n);
      }
      if (!valid) {
        ok.erase(oi.v);
        values[c].clear();
      }
    }
  }
  if (ok.empty()) return 0;

  // Keep a folded value as a Const when any surviving op or result reads it.
  std::unordered_set<uint32_t> needed;
  std::function<void(RegionId)> mark = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      if (ok.count(oi.v)) continue;
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) needed.insert(m.in(op, k).v);
      for (int j = 0; j < op.n_regions; ++j) mark(op.region_id(j));
    }
  };
  mark(fn_body);
  for (ValueId r : m.functions[fn_idx].results) needed.insert(r.v);

  vector<OpId> entry_consts;
  for (size_t c = 0; c < candidates.size(); ++c) {
    const OpId oi = candidates[c];
    if (!ok.count(oi.v)) continue;
    const Op op = m.op(oi);
    size_t at = 0;
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m.out(op, j);
      const size_t n = (size_t)len(m, y);
      if (needed.count(y.v))
        entry_consts.push_back(const_op_for(m, y, values[c].data() + at));
      at += n;
    }
  }

  vector<RegionId> regions;
  walk_regions(m, fn_body, [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId>& ops = m.region(r).ops;
    ops.erase(std::remove_if(ops.begin(), ops.end(),
                             [&](OpId oi) { return ok.count(oi.v) != 0; }),
              ops.end());
  }
  if (!entry_consts.empty()) {
    vector<OpId>& eops = m.region(fn_body).ops;
    eops.insert(eops.begin(), entry_consts.begin(), entry_consts.end());
  }
  return (int)ok.size();
}
}  // namespace

void run_post_ad_passes(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size() ||
      m.functions[fn_idx].role != FunctionRole::FwdBwd)
    return;
  PassOptions opt;
  {
    Cse cse(m, fn_idx, opt);
    cse.run();
  }
  int hoisted = 0;
  {
    AnalysisCache C(m, fn_idx);
    hoisted = Licm(m, fn_idx, C).run();
  }
  if (hoisted > 0) {
    Cse cse(m, fn_idx, opt);
    cse.run();
  }
  fold_constants_post_ad(m, fn_idx);
  dead_code(m, fn_idx);
  pass_remat_tape(m, fn_idx);
  assert_function_valid(m, FuncId{fn_idx}, IrStage::PostAD, "post_ad_passes");
}

void pass_cse(Module& m, uint32_t fn_idx, const PassOptions& opt,
              PassStats* stats) {
  const int n = Cse(m, fn_idx, opt).run();
  if (stats) stats->cse_eliminated += n;
}

void pass_eigen_share(Module& m, uint32_t fn_idx, PassStats* stats) {
  auto eligible = [&](const Op& op, int64_t* n) {
    if (op.kind != OpKind::CallKernel || op.n_in != 1 || op.n_out != 1 ||
        (KernelCall)op.sub != KernelCall::Forward)
      return false;
    const KernelSite& s = m.sites[op.aux];
    if ((s.opcode != OP_EIGENVALUES_SYM && s.opcode != OP_EIGENVECTORS_SYM) ||
        s.variant != 0 || s.idata.size() != 1 || s.udata != nullptr ||
        s.dyn_lengths != 0 || s.dyn_extent_in >= 0)
      return false;
    *n = s.idata[0];
    if (*n < 2) return false;
    const int64_t want = s.opcode == OP_EIGENVALUES_SYM ? *n : *n * *n;
    return len(m, m.in(op, 0)) == *n * *n && len(m, m.out(op, 0)) == want;
  };
  std::map<std::pair<uint32_t, int64_t>, OpId> owners;
  int shared = 0;
  std::function<void(RegionId)> scope;
  std::function<void(RegionId, vector<std::pair<uint32_t, int64_t>>&)> ops;
  ops = [&](RegionId r, vector<std::pair<uint32_t, int64_t>>& added) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) scope(op.region_id(k));
      int64_t n;
      if (!eligible(op, &n)) continue;
      const auto key = std::make_pair(m.in(op, 0).v, n);
      const auto found = owners.find(key);
      if (found == owners.end()) {
        owners.emplace(key, oi);
        added.push_back(key);
        continue;
      }
      const OpId owner = found->second;
      const Op owner_op = m.op(owner);
      const uint16_t opcode = m.sites[op.aux].opcode;
      const uint16_t owner_opcode = m.sites[owner_op.aux].opcode;
      if (owner_opcode == opcode) continue;
      // The reader's kernel: inputs {A, vectors, values}.
      const bool owner_values = owner_opcode == OP_EIGENVALUES_SYM;
      KernelSite rs;
      if (!rebind(m.sites[op.aux], opcode, kEigFromPair, {n * n, n * n, n},
                  len(m, m.out(op, 0)), &rs))
        continue;
      rs.adjoint_mask = (uint8_t)(rs.adjoint_mask & 1u);
      if (owner_op.n_out == 1) {
        Type ht = owner_values ? Type::mat((int32_t)n, (int32_t)n)
                               : Type::vec((int32_t)n);
        ht.flags = 0;
        const ValueId hidden = add_value(m, ht);
        set_outs(m, owner, {m.out(owner_op, 0), hidden});
      }
      const Op ow = m.op(owner);
      const ValueId vectors = owner_values ? m.out(ow, 1) : m.out(ow, 0);
      const ValueId values = owner_values ? m.out(ow, 0) : m.out(ow, 1);
      const uint32_t site = (uint32_t)m.sites.size();
      m.sites.push_back(std::move(rs));
      set_ins(m, oi, {m.in(op, 0), vectors, values});
      m.set_op_aux(oi, site);
      ++shared;
    }
  };
  scope = [&](RegionId r) {
    vector<std::pair<uint32_t, int64_t>> added;
    ops(r, added);
    for (const auto& k : added) owners.erase(k);
  };
  scope(m.functions[fn_idx].body);
  if (stats) stats->eigen_shared += shared;
}

void pass_forward_stores_and_inplace(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt, PassStats* stats) {
  if (opt.store_forward) {
    for (int round = 0; round < 4; ++round) {
      int changed = forward_stores(m, fn_idx, stats);
      changed += elide_overwritten_stores(m, fn_idx, stats);
      changed += concat_full_extent_stores(m, fn_idx, stats);
      if (!changed) break;
      dead_code(m, fn_idx);
    }
  }
  if (opt.inplace_coalesce && stats) {
    // An Insert whose base nothing else reads, and which is not a
    // parameter, constant or data: coalesce_versions lets the two share
    // storage, so the Insert writes one element instead of copying.
    const FnInfo I = analyze(m, fn_idx);
    for (OpId oi : I.ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::Insert) continue;
      const ValueId base = m.in(op, 0);
      const OpId d = I.def(base);
      if (I.n_uses(base) != 1 || I.is_param[base.v]) continue;
      if (d.valid()) {
        const OpKind dk = m.op(d).kind;
        if (dk == OpKind::Const || dk == OpKind::Arg) continue;
      }
      ++stats->inplace_coalesced;
    }
  }
}

}  // namespace ir
}  // namespace stanli
