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
    sub = sub == CmpOp::Lt   ? CmpOp::Gt
          : sub == CmpOp::Le ? CmpOp::Ge
          : sub == CmpOp::Gt ? CmpOp::Lt
          : sub == CmpOp::Ge ? CmpOp::Le
                             : sub;
  }
  const double lo = abs_wrapped ? s.min_abs : s.lo;
  const double hi = abs_wrapped ? s.max_abs : s.hi;
  const auto range_res = [](bool t, bool f) { return t ? 1 : (f ? 0 : -1); };
  switch (sub) {
    case CmpOp::Lt:
      return range_res(hi < c, lo >= c);
    case CmpOp::Le:
      return range_res(hi <= c, lo > c);
    case CmpOp::Gt:
      return range_res(lo > c, hi <= c);
    case CmpOp::Ge:
      return range_res(lo >= c, hi < c);
    case CmpOp::Eq:
      return range_res(lo == hi && lo == c, c < lo || c > hi);
    case CmpOp::Ne:
      return range_res(c < lo || c > hi, lo == hi && lo == c);
    case CmpOp::Count_:
      return -1;
  }
  return -1;
}
}  // namespace
namespace pass_detail {
namespace {
#if defined(__GNUC__) || defined(__clang__)
#define STANLI_ALG_NOINLINE __attribute__((noinline))
#else
#define STANLI_ALG_NOINLINE
#endif

// Inserts each (anchor, new_op) immediately after `anchor` in its region.
STANLI_ALG_NOINLINE void splice_anchored_ops(
    Module& m, const vector<RegionId>& regions, size_t n_orig_ops,
    const vector<std::pair<OpId, OpId>>& inserts) {
  vector<uint32_t> counts(n_orig_ops, 0), off(n_orig_ops + 1, 0);
  for (const auto& kv : inserts)
    if (kv.first.v < n_orig_ops) ++counts[kv.first.v];
  for (size_t i = 0; i < n_orig_ops; ++i) off[i + 1] = off[i] + counts[i];
  vector<uint32_t> cur = off;
  vector<OpId> flat(off[n_orig_ops]);
  for (const auto& kv : inserts)
    if (kv.first.v < n_orig_ops) flat[cur[kv.first.v]++] = kv.second;
  for (RegionId r : regions) {
    const auto& old_ops = m.region(r).ops;
    size_t extra = 0;
    for (OpId oi : old_ops)
      if (oi.v < n_orig_ops) extra += counts[oi.v];
    if (!extra) continue;
    vector<OpId> ops;
    ops.reserve(old_ops.size() + extra);
    for (OpId oi : old_ops) {
      ops.push_back(oi);
      if (oi.v < n_orig_ops)
        ops.insert(ops.end(), flat.begin() + off[oi.v],
                   flat.begin() + off[oi.v + 1]);
    }
    m.region(r).ops = std::move(ops);
  }
}

bool is_canonical_i1(const Module& m, const FnInfo& I, const Remap& rm,
                     ValueId v) {
  v = rm.get(v);
  const OpId vd = I.def(v);
  if (!vd.valid()) return false;
  const Op vop = m.op(vd);
  if (vop.kind == OpKind::Cmp) return true;
  if (vop.kind == OpKind::Unary && (UnaryOp)vop.sub == UnaryOp::Not)
    return true;
  if (vop.kind == OpKind::Binary &&
      ((BinaryOp)vop.sub == BinaryOp::And || (BinaryOp)vop.sub == BinaryOp::Or))
    return true;
  double cv = 0.0;
  return const_scalar(m, I, v, &cv) && !std::signbit(cv) &&
         (cv == 0.0 || cv == 1.0);
}

int elemwise_scalarize_arity(const Op& op) {
  if (op.kind == OpKind::Binary)
    return (BinaryOp)op.sub == BinaryOp::TripCount ? 0 : 2;
  if (op.kind == OpKind::Cmp) return 2;
  if (op.kind == OpKind::Ternary || op.kind == OpKind::Select) return 3;
  return 0;
}

bool is_elemwise_recipe(const Module& m, const Op& op) {
  return pure_kind(m, op) &&
         (op.kind == OpKind::Unary || op.kind == OpKind::Cast ||
          elemwise_scalarize_arity(op) > 0);
}

Type scalar_with_flags(Elem elem, uint8_t flags = 0) {
  Type t = Type::scalar(elem);
  t.flags = flags;
  return t;
}

bool is_pure_single_out(const Op& op) {
  return op.n_out == 1 && op.n_regions == 0 &&
         (op.flags & (kEffect | kKeepUnread | kCompensated)) == 0;
}

bool is_uniform_const_bits(const double* p, int64_t n) {
  const uint64_t b0 = bits_of(p[0]);
  for (int64_t j = 1; j < n; ++j)
    if (bits_of(p[j]) != b0) return false;
  return true;
}

bool eval_cmp_const(CmpOp cop, double x, double z) {
  return cop == CmpOp::Lt   ? x < z
         : cop == CmpOp::Le ? x <= z
         : cop == CmpOp::Gt ? x > z
         : cop == CmpOp::Ge ? x >= z
         : cop == CmpOp::Eq ? x == z
                            : cop == CmpOp::Ne && x != z;
}
bool is_scalar_i1(const Module& m, ValueId v) {
  return !value_is_dyn(m, v) && len(m, v) == 1 && m.type(v).elem == Elem::I1;
}
bool has_marked_in(const Module& m, const Op& op, const vector<uint8_t>& mark) {
  for (int k = 0; k < op.n_in; ++k)
    if (mark[m.in(op, k).v]) return true;
  return false;
}
void mark_cell_refs(const Module& m, const Op& op, vector<uint8_t>& cell_ref) {
  for (int k = 0; k < op.n_in; ++k)
    if (is_cell_operand(op, k)) cell_ref[m.in(op, k).v] = 1;
}
bool has_marked_out(const Module& m, const Op& op,
                    const vector<uint8_t>& mark) {
  for (int j = 0; j < op.n_out; ++j)
    if (mark[m.out(op, j).v]) return true;
  return false;
}
}  // namespace

template <typename EmitFn>
void replace_ops_in_regions(Module& m, uint32_t fn_idx, EmitFn&& emit_for) {
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> next;
    auto& ops = m.region(r).ops;
    next.reserve(ops.size());
    for (OpId oi : ops) emit_for(oi, next);
    ops = std::move(next);
  }
}

template <typename T>
void put_at(vector<T>& vec, uint32_t idx, T val) {
  if (idx >= vec.size()) vec.resize(idx + 1);
  vec[idx] = std::move(val);
}

void apply_pair_replacements(Module& m, uint32_t fn_idx,
                             const vector<std::pair<OpId, OpId>>& repl) {
  replace_ops_in_regions(m, fn_idx, [&](OpId oi, vector<OpId>& next) {
    if (oi.v >= repl.size() || !repl[oi.v].first.valid()) {
      next.push_back(oi);
    } else {
      next.push_back(repl[oi.v].first);
      if (repl[oi.v].second.valid()) next.push_back(repl[oi.v].second);
    }
  });
}

void init_post_ad_cells(const Module& m, const FnInfo& I,
                        vector<uint8_t>& aliased, vector<uint8_t>& cell_ref) {
  aliased = aliased_storage_values(m);
  cell_ref.assign(m.types.size(), 0);
  for (OpId oi : I.ops) mark_cell_refs(m, m.op(oi), cell_ref);
}

bool is_static_active_extract(const Module& m, const FnInfo& I, const Op& op) {
  if (op.kind != OpKind::Extract || op.n_out != 1 || !I.act(m.out(op, 0)))
    return false;
  for (int k = 1; k < op.n_in; ++k)
    if (!const_data(m, I, m.in(op, k))) return false;
  return true;
}
int algebraic_identities(Module& m, uint32_t fn_idx, AnalysisCache& C,
                         const PassOptions& opt, PassStats* st) {
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  const FnInfo& I = C.info(true);
  const auto def_op_of = [&](ValueId v, Op* out) {
    const OpId d = I.def(v);
    if (!d.valid()) return false;
    *out = m.op(d);
    return true;
  };
  auto extract_summary = [&](ValueId v,
                             bool* abs_wrapped) -> const ValueFacts* {
    *abs_wrapped = false;
    Op op;
    if (!def_op_of(v, &op)) return nullptr;
    if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Fabs &&
        op.n_in == 1) {
      *abs_wrapped = true;
      if (!def_op_of(m.in(op, 0), &op)) return nullptr;
    }
    if (op.kind != OpKind::Extract || op.n_in < 2) return nullptr;
    return value_facts(m, I, m.in(op, 0), data, data_size);
  };
  Remap rm;
  vector<std::pair<OpId, OpId>> repl;  // indexed by old OpId.v -> (op1, op2?)
  int n = 0;
  const auto emit_rep = [&](OpId old_op, OpId op1, OpId op2 = {}) {
    put_at(repl, old_op.v, std::make_pair(op1, op2));
    ++n;
  };
  const auto emit_const = [&](OpId old_op, ValueId y, double val) {
    const vector<double> fill((size_t)len(m, y), val);
    emit_rep(old_op, const_op_for(m, y, fill.data()));
  };
  const auto emit_not = [&](OpId old_op, ValueId x, ValueId y) {
    emit_rep(old_op,
             add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Not, {x}, {y}));
  };
  // `out` takes the value of `x`, which has the same shape. An active x then
  // sums out's adjoint contributions with its own, in another order.
  auto forward_to = [&](ValueId out, ValueId x) {
    if (!same_shape(m.type(out), m.type(x))) return false;
    rm.set(out, x);
    ++n;
    return true;
  };
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.n_out != 1 || op_has_dyn(m, op)) continue;
    const ValueId y = m.out(op, 0);
    switch (op.kind) {
      case OpKind::Binary: {
        const ValueId a = m.in(op, 0), b = m.in(op, 1);
        switch ((BinaryOp)op.sub) {
          case BinaryOp::Add:
          case BinaryOp::IAdd:
            if (const_all(m, I, b, 0.0) && forward_to(y, a)) break;
            if (const_all(m, I, a, 0.0)) forward_to(y, b);
            break;
          case BinaryOp::Sub:
          case BinaryOp::ISub:
            if (const_all(m, I, b, 0.0)) forward_to(y, a);
            break;
          case BinaryOp::Mul:
          case BinaryOp::IMul:
            if (const_all(m, I, b, 1.0) && forward_to(y, a)) break;
            if (const_all(m, I, a, 1.0) && forward_to(y, b)) break;
            if ((BinaryOp)op.sub == BinaryOp::IMul &&
                (const_all(m, I, a, 0.0) || const_all(m, I, b, 0.0)))
              emit_const(oi, y, 0.0);
            break;
          case BinaryOp::Div:
            if (const_all(m, I, b, 1.0)) forward_to(y, a);
            break;
          case BinaryOp::Pow:
            // pow(x, 1) is x for every x, NaN and the infinities included,
            // and for scalar/matrix non-var exponents its derivative is
            // exactly 1 (pow's pullback t * y * b / x rounds, and gives NaN at
            // x = 0). Under kPowZeroBaseGuarded (var or Eigen-leaf exponent),
            // Stan Math yields partial 0 at x = 0, so folding would change
            // the derivative there.
            if (op.law != kPowZeroBaseGuarded && const_all(m, I, b, 1.0))
              forward_to(y, a);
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
              const ValueId wins = add_value(m, Type::scalar(Elem::I1));
              const OpId op1 =
                  add_op(m, OpKind::Cmp, (uint16_t)cmp, {x, c}, {wins});
              const OpId op2 = add_op(m, OpKind::Select, 0, {wins, x, c}, {y});
              emit_rep(oi, op1, op2);
              break;
            }
            break;
          }
          case BinaryOp::And:
          case BinaryOp::Or: {
            const bool is_and = (BinaryOp)op.sub == BinaryOp::And;
            if (m.type(a).elem != Elem::I1 || m.type(b).elem != Elem::I1) break;
            for (int side = 0; side < 2; ++side) {
              const ValueId c = side == 0 ? b : a, x = side == 0 ? a : b;
              const double* p = const_data(m, I, c);
              if (!p || len(m, c) != 1) continue;
              if ((p[0] != 0.0) == is_and) {
                if (is_canonical_i1(m, I, rm, x) && forward_to(y, x)) break;
              } else {
                emit_const(oi, y, is_and ? 0.0 : 1.0);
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
        Op inner;
        if (!def_op_of(m.in(op, 0), &inner)) break;
        if (u == UnaryOp::Exp && op.n_in == 1 && !(op.flags & kEffect) &&
            m.type(y).elem == Elem::F64 && !(inner.flags & kEffect) &&
            inner.kind == OpKind::Unary && inner.n_in == 1 &&
            (UnaryOp)inner.sub == UnaryOp::Table &&
            inner.aux == OP_LOG_INV_LOGIT) {
          const ValueId x = m.in(inner, 0);
          if (m.type(x).elem == Elem::F64 && same_shape(m.type(y), m.type(x))) {
            // exp(log_inv_logit(x)) -> inv_logit(x): matches across all
            // finite tails (including underflow/saturation), +/-inf, NaN.
            emit_rep(oi, add_op(m, OpKind::Unary, (uint16_t)UnaryOp::InvLogit,
                                {x}, {y}));
          }
          break;
        }
        if ((u != UnaryOp::Neg && u != UnaryOp::Not && u != UnaryOp::INeg) ||
            inner.kind != OpKind::Unary || inner.sub != op.sub)
          break;
        const ValueId x = m.in(inner, 0);
        if (u == UnaryOp::Not &&
            (m.type(x).elem != Elem::I1 || !is_canonical_i1(m, I, rm, x)))
          break;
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
        } else if (is_scalar_i1(m, c)) {
          ValueId nc = c, arms[2] = {a, b};
          bool changed = false;
          Op cop;
          if (def_op_of(nc, &cop) && cop.kind == OpKind::Unary &&
              (UnaryOp)cop.sub == UnaryOp::Not && cop.n_in == 1 &&
              is_scalar_i1(m, m.in(cop, 0))) {
            nc = m.in(cop, 0);
            std::swap(arms[0], arms[1]);
            changed = true;
          }
          // Select(c, Select(c, a1, _), b) -> Select(c, a1, b) (and rhs).
          for (int s = 0; s < 2; ++s) {
            Op sop;
            if (def_op_of(arms[s], &sop) && sop.kind == OpKind::Select &&
                sop.n_in == 3 && m.in(sop, 0) == nc &&
                m.type(m.in(sop, s + 1)).elem == m.type(arms[s]).elem &&
                len(m, m.in(sop, s + 1)) == len(m, arms[s])) {
              arms[s] = m.in(sop, s + 1);
              changed = true;
            }
          }
          if (changed) {
            if (arms[0] == arms[1])
              forward_to(y, arms[0]);
            else
              emit_rep(oi, add_op(m, OpKind::Select, 0, {nc, arms[0], arms[1]},
                                  {y}));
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
          Op cast;
          if (!def_op_of(v, &cast) || cast.kind != OpKind::Cast ||
              (CastOp)cast.sub != CastOp::ToI32)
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
                emit_not(oi, b, y);
                folded = true;
                break;
              }
            }
            if (len(m, y) != 1) continue;
            Op sel;
            if (!def_op_of(c, &sel) || sel.kind != OpKind::Select ||
                sel.n_in != 3)
              continue;
            const ValueId c1 = m.in(sel, 0), sa = m.in(sel, 1),
                          sb = m.in(sel, 2);
            if (!is_scalar_i1(m, c1)) continue;
            // Select(c1, 1, Cast<ToI32>(c2)) !=/== 0 -> Or / Not(Or)
            // Select(c1, Cast<ToI32>(c2), 0) !=/== 0 -> And / Not(And)
            const bool is_or = const_all(m, I, sa, 1.0);
            const bool is_and = !is_or && const_all(m, I, sb, 0.0);
            if (!is_or && !is_and) continue;
            const ValueId c2 = unwrap_i1_cast(is_or ? sb : sa);
            if (!c2.valid() || len(m, c2) != 1) continue;
            const uint16_t bool_op =
                (uint16_t)(is_or ? BinaryOp::Or : BinaryOp::And);
            if (is_ne) {
              emit_rep(oi, add_op(m, OpKind::Binary, bool_op, {c1, c2}, {y}));
            } else {
              const ValueId tmp = add_value(m, m.type(y));
              const OpId op1 =
                  add_op(m, OpKind::Binary, bool_op, {c1, c2}, {tmp});
              const OpId op2 =
                  add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Not, {tmp}, {y});
              emit_rep(oi, op1, op2);
            }
            folded = true;
            break;
          }
        }
        if (folded || len(m, y) != 1 || op.n_in != 2) break;
        // Cmp(op, Select(sc, k1, k2), k3) (and symmetric) -> Const / sc /
        // Not(sc) when sc is scalar I1 and k1, k2, k3 are scalar constants.
        for (int side = 0; side < 2; ++side) {
          const ValueId lhs = m.in(op, side), rhs = m.in(op, 1 - side);
          double k3 = 0.0, k1 = 0.0, k2 = 0.0;
          Op sel;
          if (!const_scalar(m, I, rhs, &k3) || !def_op_of(lhs, &sel) ||
              sel.kind != OpKind::Select || sel.n_in != 3)
            continue;
          const ValueId sc = m.in(sel, 0);
          if (!is_scalar_i1(m, sc) || !const_scalar(m, I, m.in(sel, 1), &k1) ||
              !const_scalar(m, I, m.in(sel, 2), &k2))
            continue;
          const bool r1 = eval_cmp_const((CmpOp)op.sub, side == 0 ? k1 : k3,
                                         side == 0 ? k3 : k1);
          const bool r2 = eval_cmp_const((CmpOp)op.sub, side == 0 ? k2 : k3,
                                         side == 0 ? k3 : k2);
          if (r1 == r2) {
            emit_const(oi, y, r1 ? 1.0 : 0.0);
          } else if (r1) {
            if (!is_canonical_i1(m, I, rm, sc)) continue;
            forward_to(y, sc);
          } else {
            emit_not(oi, sc, y);
          }
          folded = true;
          break;
        }
        if (folded) break;
        const ValueId a = m.in(op, 0), b = m.in(op, 1);
        // Scalar comparisons against an Extract from known constant/data:
        // folds domain/support checks (is_nan, is_inf, y < 0) on observed data.
        if (a == b &&
            ((CmpOp)op.sub == CmpOp::Ne || (CmpOp)op.sub == CmpOp::Eq)) {
          bool abs_w = false;
          if (const ValueFacts* s = extract_summary(a, &abs_w);
              s && s->not_nan) {
            emit_const(oi, y, (CmpOp)op.sub == CmpOp::Ne ? 0.0 : 1.0);
            break;
          }
        }
        for (int side = 0; side < 2; ++side) {
          const ValueId lhs = m.in(op, side), rhs = m.in(op, 1 - side);
          double cv = 0.0;
          bool abs_w = false;
          const ValueFacts* s = const_scalar(m, I, rhs, &cv)
                                    ? extract_summary(lhs, &abs_w)
                                    : nullptr;
          const int r =
              s ? eval_summary_cmp((CmpOp)op.sub, *s, abs_w, cv, side == 1)
                : -1;
          if (r >= 0) {
            emit_const(oi, y, r ? 1.0 : 0.0);
            break;
          }
        }
        break;
      }
      default:
        break;
    }
  }
  if (!repl.empty()) apply_pair_replacements(m, fn_idx, repl);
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
  vector<ValueId> scalar_of(m.types.size());
  vector<std::pair<OpId, OpId>> inserts;  // (before op, const op)
  int n = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op_has_dyn(m, op)) continue;
    const int count = elemwise_scalarize_arity(op);
    if (!count) continue;
    for (int k = 0; k < count; ++k) {
      const ValueId v = m.in(op, k);
      const int64_t nv = len(m, v);
      if (nv < 2) continue;
      const double* p = const_data(m, I, v);
      if (!p || !is_uniform_const_bits(p, nv)) continue;
      ValueId s;
      if (v.v >= scalar_of.size() || !scalar_of[v.v].valid()) {
        const double x = p[0];
        const auto made = new_const(m, Type::scalar(m.type(v).elem), &x);
        s = made.second;
        put_at(scalar_of, v.v, s);
        inserts.push_back({I.def(v), made.first});
      } else {
        s = scalar_of[v.v];
      }
      m.operands[op.first_in + (uint32_t)k] = s;
      ++n;
    }
  }
  if (!inserts.empty()) splice_anchored_ops(m, I.regions, m.num_ops(), inserts);
  return n;
}

// A runtime vector whose elements are provably identical (Broadcast of a
// scalar, Copy/Reshape thereof, or a pure elementwise op whose operands are all
// scalar or uniform vectors) can be evaluated once as a scalar at its
// definition site. Scalar Extract and elementwise Binary/Ternary/Cmp/Select
// consumers then read that scalar directly, leaving CheckIndex bounds checks
// intact and letting DCE drop the redundant N-element vector chain.
int scalarize_uniform_vectors(Module& m, uint32_t fn_idx, AnalysisCache& C) {
  const FunctionRole role = m.functions[fn_idx].role;
  if (role == FunctionRole::FwdBwd) return 0;
  const FnInfo& I = C.info(true);
  const size_t n_orig_vals = m.types.size();
  const size_t n_orig_ops = m.num_ops();

  struct UniformInfo {
    ValueId scalar{};  // existing or materialized scalar representative
    OpId origin_op{};  // original vector defining op (valid in I.op_region)
    OpId scalar_op{};  // newly created scalar op (if materialized by us)
    uint8_t kind = 0;  // 0 = none, 1 = scalar ready, 2 = deferred recipe
  };
  vector<UniformInfo> info(n_orig_vals);

  auto is_uniform_or_scalar = [&](ValueId v) -> bool {
    if (value_is_dyn(m, v)) return false;
    const int64_t nv = len(m, v);
    return nv == 1 || (nv >= 2 && v.v < info.size() && info[v.v].kind != 0);
  };

  bool any_uniform = false;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (!is_pure_single_out(op) || op_has_dyn(m, op)) continue;
    const ValueId y = m.out(op, 0);
    if (len(m, y) < 2 || y.v >= info.size()) continue;
    if ((op.kind == OpKind::Broadcast || op.kind == OpKind::Copy ||
         op.kind == OpKind::Reshape) &&
        op.n_in == 1) {
      const ValueId x = m.in(op, 0);
      if (m.type(x).elem != m.type(y).elem) continue;
      if (len(m, x) == 1)
        info[y.v] = {x, I.def(x), I.def(x), 1};
      else if (op.kind != OpKind::Broadcast && x.v < info.size() &&
               info[x.v].kind != 0)
        info[y.v] = info[x.v];
      any_uniform = any_uniform || info[y.v].kind != 0;
      continue;
    }
    if (is_elemwise_recipe(m, op) && op.n_in >= 1) {
      bool all_ok = true;
      for (int k = 0; all_ok && k < op.n_in; ++k)
        all_ok = is_uniform_or_scalar(m.in(op, k));
      if (all_ok) {
        info[y.v] = {{}, oi, {}, 2};
        any_uniform = true;
      }
    }
  }
  if (!any_uniform) return 0;

  const RegionId fn_body = m.functions[fn_idx].body;
  auto crosses_loop = [&](OpId use_oi, OpId def_origin_oi) -> bool {
    const RegionId def_r =
        def_origin_oi.valid() ? I.op_region[def_origin_oi.v] : fn_body;
    RegionId cur = I.op_region[use_oi.v];
    while (cur.valid() && cur != def_r) {
      const OpId owner = I.region_owner[cur.v];
      if (!owner.valid()) break;
      const OpKind ok = m.op(owner).kind;
      if (ok == OpKind::For || ok == OpKind::While) return true;
      cur = I.op_region[owner.v];
    }
    return false;
  };

  vector<std::pair<OpId, OpId>> inserts;  // (after original def_oi, new op)
  // Memoize materialized scalar ops by original defining op so Copy/Reshape
  // aliases sharing the same deferred recipe reuse one scalar op and never
  // overwrite `after[before_op.v]`.
  vector<std::pair<ValueId, OpId>> op_scalar(n_orig_ops);
  auto materialize = [&](auto&& self, ValueId v) -> ValueId {
    if (v.v >= info.size() || info[v.v].kind == 0) return {};
    if (info[v.v].kind == 1) return info[v.v].scalar;
    const OpId def_oi = info[v.v].origin_op;
    if (def_oi.v < op_scalar.size() && op_scalar[def_oi.v].first.valid()) {
      const auto [cached_v, cached_op] = op_scalar[def_oi.v];
      info[v.v] = {cached_v, def_oi, cached_op, 1};
      return cached_v;
    }
    // Copy op and operand IDs before add_value / add_op can reallocate.
    const Op op = m.op(def_oi);
    const vector<ValueId> orig_ins(m.operands.begin() + op.first_in,
                                   m.operands.begin() + op.first_in + op.n_in);
    vector<ValueId> s_ins;
    s_ins.reserve(orig_ins.size());
    for (ValueId ik : orig_ins)
      s_ins.push_back(len(m, ik) == 1 ? ik : self(self, ik));
    const ValueId s_v = add_value(m, Type::scalar(m.type(v).elem));
    const uint8_t s_flags = (uint8_t)(op.flags & ~kAdjOverwrite);
    const OpId s_op =
        add_op(m, op.kind, op.sub, s_ins, {s_v}, op.aux, op.law, s_flags);
    inserts.push_back({def_oi, s_op});
    op_scalar[def_oi.v] = {s_v, s_op};
    info[v.v] = {s_v, def_oi, s_op, 1};
    return s_v;
  };

  Remap rm;
  int n = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (!is_pure_single_out(op)) continue;

    // 1. Scalar Extract(uniform_vec, idx...) -> scalar representative.
    //    CheckIndex is a separate op and stays untouched.
    //    For active deferred recipes, allow only loop-crossing Extracts
    //    (matching Licm's For-loop active hoisting contract, stamped with
    //    kRequiresCompensatedAdjoint); non-loop active recipe Extracts stay
    //    un-regrouped to avoid turning finite pullbacks into inf.
    if (op.kind == OpKind::Extract && op.n_in >= 2) {
      const ValueId out_v = m.out(op, 0);
      const ValueId src_v = m.in(op, 0);
      if (len(m, out_v) != 1 || len(m, src_v) < 2 || src_v.v >= info.size() ||
          info[src_v.v].kind == 0 || m.type(out_v).elem != m.type(src_v).elem)
        continue;
      const bool active = I.act(src_v);
      const bool xloop = crosses_loop(oi, info[src_v.v].origin_op);
      const bool is_recipe = info[src_v.v].kind == 2;
      if (xloop && active && role == FunctionRole::Callback) continue;
      if (active && is_recipe && !xloop) continue;
      const ValueId s_v = materialize(materialize, src_v);
      if (!s_v.valid()) continue;
      if (xloop && active && info[src_v.v].scalar_op.valid())
        m.or_op_flags(info[src_v.v].scalar_op, kRequiresCompensatedAdjoint);
      rm.set(out_v, s_v);
      ++n;
      continue;
    }

    // 2. Elementwise Binary/Ternary/Cmp/Select operand scalarization.
    //    Restrict to inactive operands so active lane adjoints are never summed
    //    before multiplying by a scalar pullback (which could turn a finite
    //    gradient like 1e308 * exp(-700) + 1e308 * exp(-700) into inf).
    const int count = elemwise_scalarize_arity(op);
    if (!count) continue;
    const uint32_t first_in = op.first_in;
    for (int k = 0; k < count; ++k) {
      const ValueId v = m.operands[first_in + (uint32_t)k];
      if (value_is_dyn(m, v) || len(m, v) < 2 || v.v >= info.size() ||
          info[v.v].kind == 0 || I.act(v))
        continue;
      const ValueId s_v = materialize(materialize, v);
      if (!s_v.valid()) continue;
      m.operands[first_in + (uint32_t)k] = s_v;
      ++n;
    }
  }

  if (!inserts.empty()) splice_anchored_ops(m, I.regions, n_orig_ops, inserts);
  if (n > 0) apply_remap(m, fn_idx, rm);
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
                             const vector<OpId>& ops, int64_t* evals,
                             const vector<ValueId>* extra_vals)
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
  layout(ops, extra_vals);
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
  prefilled_.assign(m.types.size(), 0);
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
    prefilled_[y.v] = 1;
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
  const auto step_budget = [&] {
    if (--*budget < 0) return false;
    if (evals_) ++*evals_;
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
    const bool rev = (o.law & kForReverse) != 0;
    for (double t = rev ? hi : lo; rev ? (t >= lo) : (t <= hi);
         t += rev ? -1.0 : 1.0) {
      if (!step_budget()) return false;
      cur.insert(cur.begin(), vector<double>{t});
      if (!region(o.region_id(0), cur)) return false;
    }
  } else {
    for (;;) {
      if (!region(o.region_id(0), cur)) return false;
      const bool go = cur[0][0] != 0.0;
      cur.erase(cur.begin());
      if (!go) break;
      if (!step_budget() || !region(o.region_id(1), cur)) return false;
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
  return std::any_of(ops.begin(), ops.end(),
                     [&](OpId oi) { return contains_non_core_op(oi); });
}
bool FoldEvaluator::run_leaf(OpId oi) {
  const Op o = m_.op(oi);
  IrFrame& f = frame_;
  if (o.kind == OpKind::Copy) {
    const ValueId x = m_.in(o, 0), y = m_.out(o, 0);
    if (m_.types[x.v].size() != m_.types[y.v].size()) return false;
    copy_val(y, x);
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
  if (!is_control(o.kind) || !contains_non_core_op(oi)) return run_leaf(oi);
  IrFrame& f = frame_;
  const auto val_at = [&](ValueId v) -> double& {
    return f.vals[m_.val_offset[v.v]];
  };
  if (o.kind == OpKind::If) {
    const bool take_then = val_at(m_.in(o, 0)) != 0.0;
    OpId yid;
    if (!run_high_region(o.region_id(take_then ? 0 : 1), yid)) return false;
    if (o.n_out > 0) {
      if (!yid.valid()) return false;
      const Op y = m_.op(yid);
      for (int k = 0; k < o.n_out; ++k) copy_val(m_.out(o, k), m_.in(y, k));
    }
    return true;
  }
  auto pass_yield_args = [&](const Op& y, int first, const vector<ValueId>& dst,
                             vector<vector<double>>& scratch) {
    scratch.resize(dst.size());
    for (size_t k = 0; k < dst.size(); ++k) {
      const ValueId src = m_.in(y, first + (int)k);
      const double* p = f.vals + m_.val_offset[src.v];
      scratch[k].assign(p, p + m_.types[src.v].size());
    }
    for (size_t k = 0; k < dst.size(); ++k) set(dst[k], scratch[k].data());
  };
  vector<vector<double>> scratch;
  if (o.kind == OpKind::For) {
    const int64_t lo = (int64_t)val_at(m_.in(o, 0));
    const int64_t hi = (int64_t)val_at(m_.in(o, 1));
    const int64_t trip = std::max<int64_t>(0, hi - lo + 1);
    const bool rev = (o.law & kForReverse) != 0;
    const Region& body = m_.region(o, 0);
    const vector<ValueId> carried(body.args.begin() + 1, body.args.end());
    for (size_t k = 0; k < carried.size(); ++k)
      copy_val(carried[k], m_.in(o, (int)(2 + k)));
    for (int64_t t = 0; t < trip; ++t) {
      val_at(body.args[0]) = (double)(rev ? hi - t : lo + t);
      OpId yid;
      if (!run_high_region(o.region_id(0), yid)) return false;
      if (!carried.empty()) {
        if (!yid.valid()) return false;
        pass_yield_args(m_.op(yid), 0, carried, scratch);
      }
    }
    for (size_t k = 0; k < carried.size(); ++k)
      copy_val(m_.out(o, (int)k), carried[k]);
    return true;
  }
  // While
  const Region& before = m_.region(o, 0);
  const Region& after = m_.region(o, 1);
  for (int k = 0; k < o.n_in; ++k)
    copy_val(before.args[(size_t)k], m_.in(o, k));
  for (;;) {
    OpId yb_id;
    if (!run_high_region(o.region_id(0), yb_id) || !yb_id.valid()) return false;
    const Op yb = m_.op(yb_id);
    if (val_at(m_.in(yb, 0)) == 0.0) {
      for (int j = 0; j < o.n_out; ++j)
        copy_val(m_.out(o, j), m_.in(yb, 1 + j));
      return true;
    }
    pass_yield_args(yb, 1, after.args, scratch);
    OpId ya_id;
    if (!run_high_region(o.region_id(1), ya_id) || !ya_id.valid()) return false;
    pass_yield_args(m_.op(ya_id), 0, before.args, scratch);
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
void FoldEvaluator::layout(const vector<OpId>& ops,
                           const vector<ValueId>* extra_vals) {
  const size_t nv = m_.types.size();
  vector<uint8_t>& used = used_;
  used.assign(nv, 0);
  auto mark = [&](auto&& self, OpId oi) -> void {
    const Op op = m_.op(oi);
    for (int k = 0; k < op.n_in; ++k) used[m_.in(op, k).v] = 1;
    for (int k = 0; k < op.n_out; ++k) used[m_.out(op, k).v] = 1;
    for (int r = 0; r < op.n_regions; ++r) {
      const Region& region = m_.region(op, r);
      for (ValueId a : region.args) used[a.v] = 1;
      for (OpId child : region.ops) self(self, child);
    }
  };
  for (OpId oi : ops) mark(mark, oi);
  if (extra_vals) {
    for (ValueId v : *extra_vals)
      if (v.valid() && v.v < nv) used[v.v] = 1;
  }
  m_.storage_of.resize(nv);
  for (size_t v = 0; v < nv; ++v) m_.storage_of[v] = (uint32_t)v;
  // Containers start on a 16-byte boundary, as in layout_values.
  constexpr int64_t kAlign = 2;
  m_.val_offset.assign(nv, 0);
  int64_t n = 0;
  for (size_t v = 0; v < nv; ++v) {
    if (!used[v] || m_.types[v].is_dyn()) continue;
    const int64_t size = m_.types[v].size();
    if (size >= kAlign) n = (n + kAlign - 1) / kAlign * kAlign;
    m_.val_offset[v] = n;
    n += size;
  }
  m_.n_vals = n;
}

int fold_constants_impl(Module& m, uint32_t fn_idx, const PassOptions& opt,
                        PassStats* st, bool post_ad) {
  const RegionId fn_body = m.functions[fn_idx].body;
  const double* data = post_ad ? nullptr : opt.data_ptr;
  int64_t data_size = post_ad ? 0 : opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }

  // Post-AD folding skips aliased values, cell operands, and adjoint-cell
  // outputs, and hoists new Const ops to fn.body entry while leaving existing
  // 0-input Const/Arg ops untouched so Cranelift fixed_values stays intact.
  vector<uint8_t> aliased;
  vector<uint8_t> cell_ref;
  if (post_ad) {
    aliased = aliased_storage_values(m);
    cell_ref.assign(m.types.size(), 0);
    walk_region(m, fn_body, [&](OpId oi, RegionId) {
      mark_cell_refs(m, m.op(oi), cell_ref);
    });
  }
  auto is_blocked = [&](ValueId v) {
    return post_ad && (aliased[v.v] || cell_ref[v.v]);
  };

  // 1: constants only; 2: also data.
  vector<uint8_t> kind(m.types.size(), 0);
  vector<OpId> sources;     // Const and Arg ops to run first
  vector<OpId> candidates;  // outermost foldable ops, pre-order
  vector<uint8_t> cand_kind;

  const vector<uint8_t> reg_dyn = compute_region_has_dyn(m, fn_body);
  auto foldable_op = [&](const Op& op) {
    if (op.kind == OpKind::Yield || op_has_dyn(m, op)) return false;
    if (post_ad) {
      return op.kind != OpKind::CallKernel && op.n_out > 0 &&
             pure_kind(m, op) &&
             (op.flags & (kEffect | kKeepUnread | kCompensated)) == 0;
    }
    if (op.kind == OpKind::CheckIndex) return true;
    if (op.kind == OpKind::For && (op.law & kForReverse)) return false;
    if (is_control(op.kind))
      return !op_tree_has_dyn(m, op, reg_dyn) && pure_subtree(m, op, true);
    return pure_kind(m, op);
  };
  auto for_each_read = [&](const Op& op, auto&& fn) {
    if (!post_ad && is_control(op.kind)) {
      for (ValueId v : all_reads(m, op))
        if (!fn(v)) break;
    } else {
      for (int j = 0; j < op.n_in; ++j)
        if (!fn(m.in(op, j))) break;
    }
  };
  auto visit = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Const || op.kind == OpKind::Arg) {
        if (op.n_out != 1 || op_has_dyn(m, op)) continue;
        const ValueId y = m.out(op, 0);
        const bool is_arg = op.kind == OpKind::Arg;
        if (!is_blocked(y) &&
            (!is_arg || (data && (int64_t)op.aux + len(m, y) <= data_size))) {
          kind[y.v] = is_arg ? 2 : 1;
          sources.push_back(oi);
        }
        continue;
      }
      if (post_ad && op.n_regions > 0) {
        for (int j = 0; j < op.n_regions; ++j) self(self, op.region_id(j));
        continue;
      }
      uint8_t k = 0;
      if (foldable_op(op)) {
        k = 1;
        for_each_read(op, [&](ValueId v) {
          k = (is_blocked(v) || kind[v.v] == 0) ? 0 : std::max(k, kind[v.v]);
          return k != 0;
        });
      }
      if (k && post_ad) {
        const auto& val_to_cell = m.functions[fn_idx].val_to_adj_cell;
        for (int j = 0; j < op.n_out; ++j) {
          const ValueId y = m.out(op, j);
          if (is_blocked(y) ||
              (y.v < val_to_cell.size() && val_to_cell[y.v] != kNone) ||
              len(m, y) <= 0) {
            k = 0;
            break;
          }
        }
      }
      if (k) {
        for (int j = 0; j < op.n_out; ++j) kind[m.out(op, j).v] = k;
        candidates.push_back(oi);
        cand_kind.push_back(k);
        continue;
      }
      for (int j = 0; j < op.n_regions; ++j) self(self, op.region_id(j));
    }
  };
  visit(visit, fn_body);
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
      vector<uint8_t> failed(m.types.size(), 0);
      for (OpId oi : candidates) {
        const Op op = m.op(oi);
        bool deps = true;
        for_each_read(op, [&](ValueId v) {
          return (deps = deps && !(v.v < failed.size() && failed[v.v]));
        });
        if (deps && ev.run({oi})) {
          ok[oi.v] = 1;
          ++n_ok;
        } else {
          for (int j = 0; j < op.n_out; ++j)
            put_at(failed, m.out(op, j).v, (uint8_t)1);
        }
      }
    }
    for (size_t c = 0; c < candidates.size(); ++c) {
      const OpId oi = candidates[c];
      if (!ok[oi.v]) continue;
      const Op op = m.op(oi);
      bool valid = true;
      for (int j = 0; valid && j < op.n_out; ++j) {
        const ValueId y = m.out(op, j);
        const int64_t n = len(m, y);
        const double* p = ev.value(y);
        valid = valid_const_elements(m.type(y).elem, p, n);
        if (valid) values[c].insert(values[c].end(), p, p + n);
      }
      if (!valid) {
        ok[oi.v] = 0;
        --n_ok;
        values[c].clear();
      }
    }
  }
  if (n_ok == 0) return 0;

  // A folded value needs a constant when an op that stays or a result reads it.
  vector<uint8_t> needed(m.types.size(), 0);
  auto mark = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.region(r).ops) {
      if (ok[oi.v]) continue;
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) needed[m.in(op, k).v] = 1;
      for (int j = 0; j < op.n_regions; ++j) self(self, op.region_id(j));
    }
  };
  mark(mark, fn_body);
  // Re-index m.functions[fn_idx] because FoldEvaluator may reallocate it.
  for (ValueId r : m.functions[fn_idx].results) needed[r.v] = 1;

  auto emit_needed = [&](size_t c, vector<OpId>& dst) {
    const Op op = m.op(candidates[c]);
    size_t at = 0;
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m.out(op, j);
      const size_t n = (size_t)len(m, y);
      if (needed[y.v]) dst.push_back(const_op_for(m, y, values[c].data() + at));
      at += n;
    }
  };
  if (post_ad) {
    vector<OpId> entry_consts;
    for (size_t c = 0; c < candidates.size(); ++c)
      if (ok[candidates[c].v]) emit_needed(c, entry_consts);
    replace_ops_in_regions(m, fn_idx, [&](OpId oi, vector<OpId>& ops) {
      if (!ok[oi.v]) ops.push_back(oi);
    });
    if (!entry_consts.empty()) {
      vector<OpId>& eops = m.region(fn_body).ops;
      eops.insert(eops.begin(), entry_consts.begin(), entry_consts.end());
    }
    return (int)n_ok;
  }

  const size_t n_ops_before = m.num_ops();
  vector<uint8_t> has_replace(n_ops_before, 0);
  vector<vector<OpId>> replace(n_ops_before);
  int folded = 0;
  for (size_t c = 0; c < candidates.size(); ++c) {
    const OpId oi = candidates[c];
    if (!ok[oi.v]) continue;
    vector<OpId> consts;
    emit_needed(c, consts);
    if (consts.empty()) {
      if (st) ++st->ops_removed;
    } else {
      ++folded;
      if (st) ++(cand_kind[c] == 2 ? st->data_folded : st->const_folded);
    }
    put_at(has_replace, oi.v, (uint8_t)1);
    put_at(replace, oi.v, std::move(consts));
  }
  replace_ops_in_regions(m, fn_idx, [&](OpId oi, vector<OpId>& ops) {
    if (oi.v >= has_replace.size() || !has_replace[oi.v])
      ops.push_back(oi);
    else
      ops.insert(ops.end(), replace[oi.v].begin(), replace[oi.v].end());
  });
  return folded + (int)n_ok;
}

int fold_constants(Module& m, uint32_t fn_idx, AnalysisCache& /*C*/,
                   const PassOptions& opt, PassStats* st) {
  return fold_constants_impl(m, fn_idx, opt, st, /*post_ad=*/false);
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
    if (post_ad_) init_post_ad_cells(m_, I_, aliased_, cell_ref_);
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
    for (uint32_t k : inside_keys_) inside_[k] = 0;
    inside_keys_.clear();
    auto mark_inside = [&](uint32_t v) {
      if (v >= inside_.size()) inside_.resize(v + 1, 0);
      if (!inside_[v]) {
        inside_[v] = 1;
        inside_keys_.push_back(v);
      }
    };
    for (int k = 0; k < loop.n_regions; ++k)
      walk_regions(m_, loop.region_id(k), [&](RegionId r) {
        for (ValueId a : m_.region(r).args) mark_inside(a.v);
        for (OpId oi : m_.region(r).ops) {
          const Op x = m_.op(oi);
          for (int j = 0; j < x.n_out; ++j) mark_inside(m_.out(x, j).v);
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
        if (leaves && can_hoist(li, oi, op, barrier, reject_barrier)) {
          if (!post_ad_) {
            for (int j = 0; j < op.n_out; ++j) {
              if (I_.act(m_.out(op, j))) {
                m_.or_op_flags(oi, kRequiresCompensatedAdjoint);
                break;
              }
            }
          }
          up.push_back(oi);
          clear_outs_inside(op);
          ++hoisted_;
          continue;
        }
        if (op.kind == OpKind::If) lift_consts(oi, up);
        keep.push_back(oi);
        if (op_is_pinned(op) || is_control(op.kind) || is_common_barrier(op))
          barrier = true;
        if (!reject_barrier && blocks_reject_hoist(li, op))
          reject_barrier = true;
      }
      m_.region(r).ops = std::move(keep);
    }
    return up;
  }

  void clear_outs_inside(const Op& op) {
    for (int j = 0; j < op.n_out; ++j) {
      const uint32_t v = m_.out(op, j).v;
      if (v < inside_.size()) inside_[v] = 0;
    }
  }

  // Moves the Consts in the branches of If `if_oi` (and of the Ifs nested
  // in them) to `up`. A Const reads nothing, has no effect and cannot
  // throw, so it may run before the loop whether or not the branch runs.
  // The interpreter and the JIT copy a long constant from the pool each
  // time its op runs; in a branch inside a loop, that copy would repeat
  // on every trip. Loops nested in the branches have already lifted their
  // own Consts into the branch.
  void lift_consts(OpId if_oi, vector<OpId>& up) {
    const Op op = m_.op(if_oi);
    for (int k = 0; k < op.n_regions; ++k) {
      const RegionId r = op.region_id(k);
      vector<OpId> keep;
      for (OpId oi : m_.region(r).ops) {
        const Op x = m_.op(oi);
        if (x.kind == OpKind::Const && !op_is_pinned(x)) {
          up.push_back(oi);
          clear_outs_inside(x);
          ++hoisted_;
          continue;
        }
        if (x.kind == OpKind::If) lift_consts(oi, up);
        keep.push_back(oi);
      }
      m_.region(r).ops = std::move(keep);
    }
  }

  bool is_common_barrier(const Op& op) const {
    return op.kind == OpKind::Rng || op.kind == OpKind::CheckIndex ||
           stateful_kernel(m_, op);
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
        is_common_barrier(op))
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
    auto is_empty_region = [&](RegionId r_id) {
      const Region& r = m_.region(r_id);
      return r.ops.size() == 1 && m_.op(r.ops[0]).kind == OpKind::Yield;
    };
    auto is_reject_pair = [&](auto&& reg_fn, const Op& x, int depth) -> bool {
      const bool e0 = is_empty_region(x.region_id(0));
      const bool e1 = is_empty_region(x.region_id(1));
      const bool r0 = !e0 && reg_fn(reg_fn, x.region_id(0), depth);
      const bool r1 = !e1 && reg_fn(reg_fn, x.region_id(1), depth);
      return (e0 && r1) || (e1 && r0) || (r0 && r1);
    };
    auto is_reject_only_region = [&](auto&& self, RegionId r_id,
                                     int depth) -> bool {
      if (depth > 8) return false;
      bool has_reject = false;
      for (OpId oi : m_.region(r_id).ops) {
        const Op x = m_.op(oi);
        if (x.kind == OpKind::Yield) continue;
        if (x.kind == OpKind::Reject) {
          has_reject = true;
          continue;
        }
        if (x.kind == OpKind::If && x.n_out == 0 && x.n_regions == 2 &&
            !(x.law & kIfPushBit)) {
          if (!is_reject_pair(self, x, depth + 1)) return false;
          has_reject = true;
          continue;
        }
        if (!pure_kind(m_, x) || op_is_pinned(x) ||
            op_may_throw_at(li, x, oi, if_oi))
          return false;
      }
      return has_reject;
    };
    return is_reject_pair(is_reject_only_region, op, 0);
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

  bool can_hoist(OpId li, OpId oi, const Op& op, bool barrier,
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
      if (has_marked_out(m_, op, aliased_) ||
          has_marked_out(m_, op, cell_ref_) || has_marked_in(m_, op, aliased_))
        return false;
    }
    // A static read of an active container (an Extract at constant
    // indices) is a load: moving it saves nothing, and the vectorizer reads
    // such Extracts in the loop as elements at known indices, for a lane
    // Gather or an interleaved chain. It stays next to its reader (Cse
    // merges it only within its region).
    if (!post_ad_ && is_static_active_extract(m_, I_, op)) return false;
    for (ValueId v : all_reads(m_, op))
      if (v.v < inside_.size() && inside_[v.v]) return false;
    return true;
  }

  Module& m_;
  bool post_ad_;
  const FnInfo& I_;
  uint32_t fn_;
  vector<uint8_t> aliased_;
  vector<uint8_t> cell_ref_;
  vector<uint8_t> inside_;
  vector<uint32_t> inside_keys_;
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
  key.push_back((uint64_t)t.elem | (uint64_t)t.rank << 8 | flags << 16);
  for (int k = 0; k < t.rank; ++k) key.push_back((uint64_t)t.dims[(size_t)k]);
}

bool commutative(const Op& op) {
  if (op.kind == OpKind::Cmp)
    return (CmpOp)op.sub == CmpOp::Eq || (CmpOp)op.sub == CmpOp::Ne;
  if (op.kind != OpKind::Binary) return false;
  const BinaryOp b = (BinaryOp)op.sub;
  // fmax and fmin route a tie by operand order; hypot and log_sum_exp are
  // not promised to be symmetric in every bit.
  return b == BinaryOp::Add || b == BinaryOp::Mul || b == BinaryOp::IAdd ||
         b == BinaryOp::IMul || b == BinaryOp::And || b == BinaryOp::Or;
}

// Merges identical pure values, active ones included: the merged value's
// pullback then runs once with the sum of the copies' adjoints, which
// reassociates their sum (the default tier allows it). Copies of a target
// term merge into one value that TargetAdd reads k times, and
// pass_split_target_sums replaces those TargetAdds with one TargetAdd of
// the value times k.
class Cse {
 public:
  Cse(Module& m, uint32_t fn_idx)
      : m_(m),
        post_ad_(m.functions[fn_idx].role == FunctionRole::FwdBwd),
        I_(analyze(m, fn_idx, !post_ad_)),
        fn_(fn_idx),
        drop_(m.num_ops(), 0) {
    if (post_ad_) init_post_ad_cells(m_, I_, aliased_, cell_ref_);
  }

  int run() {
    scope(m_.functions[fn_].body);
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
      vector<uint64_t>& key = key_;
      key.clear();
      if (!make_key(op, r, key)) continue;
      const auto found = table_.find(key);
      if (found == table_.end()) {
        added.push_back(&table_.emplace(key, oi).first->first);
        continue;
      }
      if (post_ad_ && has_marked_out(m_, op, cell_ref_)) continue;
      if (op.flags & kRequiresCompensatedAdjoint)
        m_.or_op_flags(found->second, kRequiresCompensatedAdjoint);
      const Op keep = m_.op(found->second);
      for (int j = 0; j < op.n_out; ++j)
        rm_.set(m_.out(op, j), m_.out(keep, j));
      drop_[oi.v] = 1;
      ++removed_;
    }
  }

  // The key of a pure op in region `r`: two ops with one key compute the
  // same value.
  bool make_key(const Op& op, RegionId r, vector<uint64_t>& key) const {
    if (op.kind == OpKind::CheckIndex) {
      if (post_ad_) return false;
      key = {(uint64_t)op.kind, op.sub, op.aux, m_.in(op, 0).v};
      return true;
    }
    if (op_has_dyn(m_, op) && op.kind != OpKind::DynDim) return false;
    if (!pure_kind(m_, op) || op.n_out < 1) return false;
    if (post_ad_) {
      if (has_marked_out(m_, op, aliased_) || has_marked_in(m_, op, aliased_))
        return false;
    } else if (is_static_active_extract(m_, I_, op)) {
      // A static read of an active container (an Extract at constant
      // indices) merges only within its own region: as in Licm, it stays
      // next to its reader, where the vectorizer reads it in a loop as an
      // element at a known index.
      key.push_back(~(uint64_t)r.v);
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
        key.insert(key.end(),
                   {(uint64_t)s.opcode | (uint64_t)s.variant << 16 |
                        (uint64_t)s.unit_seed << 24 | (uint64_t)s.n_in << 32 |
                        (uint64_t)s.may_throw << 40 |
                        (uint64_t)s.primal_read_mask << 48 |
                        (uint64_t)s.adjoint_mask << 56,
                    (uint64_t)s.noexcept_call, (uint64_t)(uintptr_t)s.forward,
                    (uint64_t)(uintptr_t)s.backward,
                    (uint64_t)(uintptr_t)s.primal_reads,
                    (uint64_t)(uintptr_t)s.adj_overwrite,
                    (uint64_t)(uintptr_t)s.udata.get(), (uint64_t)s.scratch_len,
                    (uint64_t)s.out_len});
        for (int64_t x : s.in_len) key.push_back((uint64_t)x);
        key.push_back(s.idata.size());
        for (int32_t x : s.idata) key.push_back((uint64_t)(uint32_t)x);
        break;
      }
      default:
        key.push_back(op.aux);
        break;
    }
    vector<uint64_t> ins((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) ins[(size_t)k] = m_.in(op, k).v;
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
  uint32_t fn_;
  vector<uint8_t> aliased_;
  vector<uint8_t> cell_ref_;
  Remap rm_;
  vector<uint8_t> drop_;
  std::unordered_map<vector<uint64_t>, OpId, KeyHash> table_;
  int removed_ = 0;
  // The key of the op at hand, reused so that a lookup allocates nothing.
  vector<uint64_t> key_;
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

int forward_stores(Module& m, uint32_t fn_idx, AnalysisCache& C,
                   PassStats* st) {
  const FnInfo& I = C.info(/*activity=*/true);
  Remap rm;
  int n = 0;
  for (OpId oi : I.ops) {
    const Op e = m.op(oi);
    if (e.kind != OpKind::Extract || e.n_out != 1 || op_has_dyn(m, e)) continue;
    const ValueId y = m.out(e, 0);
    const int count = e.n_in - 1;
    const Type& t = m.type(m.in(e, 0));
    ValueId src = m.in(e, 0);
    bool done = false;
    auto forward_scalar = [&](ValueId dst, ValueId src) {
      if (!value_is_dyn(m, src) && len(m, src) == 1 &&
          m.type(src).elem == m.type(dst).elem) {
        rm.set(dst, src);
        ++n;
      }
      done = true;
    };
    for (int guard = 0; guard < 1 << 16 && !done; ++guard) {
      const OpId d = I.def(src);
      if (!d.valid()) break;
      const Op w = m.op(d);
      if (single_element_insert(m, w) && w.n_in - 2 == count &&
          same_shape(m.type(m.in(w, 0)), t)) {
        const IndexRel rel = compare_index(m, I, w, 1, e, 1, count, t);
        if (rel == IndexRel::Same)
          forward_scalar(y, m.in(w, w.n_in - 1));
        else if (rel == IndexRel::Disjoint)
          src = m.in(w, 0);
        else
          break;
        continue;
      }
      if (w.kind == OpKind::Broadcast && w.n_in == 1) {
        forward_scalar(y, m.in(w, 0));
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
        c.law = c.flags = 0;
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
        done = true;
        for (int p = 0; p < w.n_in; ++p) {
          const ValueId part = m.in(w, p);
          const int64_t lp = len(m, part);
          if (k < off + lp) {
            if (lp == 1) forward_scalar(y, part);
            break;
          }
          off += lp;
        }
        continue;
      }
      break;
    }
    if (!done && src != m.in(e, 0)) {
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
int elide_overwritten_stores(Module& m, uint32_t fn_idx, AnalysisCache& C,
                             PassStats* st) {
  const FnInfo& I = C.info(/*activity=*/false);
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
int concat_full_extent_stores(Module& m, uint32_t fn_idx, AnalysisCache& C,
                              PassStats* st) {
  const FnInfo& I = C.info(/*activity=*/true);
  vector<std::pair<OpId, OpId>>
      replace;  // tail op -> (concat op, reshape op or invalid)
  bool any_replace = false;
  vector<uint8_t> in_chain(m.num_ops(), 0);
  vector<uint8_t> seen(m.types.size(), 0);
  vector<uint32_t> seen_keys;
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
    bool ok = false;
    while (true) {
      const Op w = m.op(cur);
      if (op_has_dyn(m, w) || !single_element_insert(m, w) ||
          (w.flags & kMayThrow) || I.op_region[cur.v] != I.op_region[tail.v] ||
          !same_shape(m.type(m.in(w, 0)), t))
        break;
      const int64_t k = const_flat_index(m, I, w, 1, w.n_in - 2, t);
      const ValueId v = m.in(w, w.n_in - 1);
      if (k < 0 || len(m, v) != 1 || m.type(v).elem != t.elem) break;
      chain.push_back(cur);
      if (!set[(size_t)k]) {
        set[(size_t)k] = 1;
        at[(size_t)k] = v;
        ++covered;
      }
      if (covered == size) {
        ok = true;
        break;
      }
      const ValueId base = m.in(w, 0);
      const OpId d = I.def(base);
      if (!d.valid() || I.n_uses(base) != 1) break;
      cur = d;
    }
    if (!ok || chain.size() < 2) continue;
    for (uint32_t k : seen_keys) seen[k] = 0;
    seen_keys.clear();
    bool distinct = true;
    for (ValueId v : at) {
      if (!I.act(v)) continue;
      if (v.v >= seen.size()) seen.resize(v.v + 1, 0);
      if (seen[v.v]) {
        distinct = false;
        break;
      }
      seen[v.v] = 1;
      seen_keys.push_back(v.v);
    }
    if (!distinct) continue;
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
    put_at(replace, tail.v, std::make_pair(concat, reshape));
    any_replace = true;
    n += (int)chain.size() - 1;
  }
  if (!any_replace) return 0;
  apply_pair_replacements(m, fn_idx, replace);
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
  s.rematerializable = old.rematerializable;
  *out = std::move(s);
  return true;
}
}  // namespace pass_detail

namespace pass_detail {
// Folds DynDim(v, axis) to its known dimension SSA value (propagating through
// shape-preserving DynStore/DynScatter/Copy/For/If/While chains to the defining
// DynAlloc/DynView/DynMaterialize) and collapses redundant full-length 1D
// DynView(DynView(base, lo, len, ...), 0, len) -> DynView(base, lo, len).
int fold_dyn_dims_and_views(Module& m, uint32_t fn_idx, AnalysisCache& C) {
  const FnInfo& I = C.info(false);
  if (I.ops.empty()) return 0;
  bool any_dyn_op = false;
  for (OpId oi : I.ops) {
    const OpKind k = m.op(oi).kind;
    if (k == OpKind::DynDim || k == OpKind::DynView) {
      any_dyn_op = true;
      break;
    }
  }
  if (!any_dyn_op) return 0;

  const size_t nv = m.types.size();
  vector<ValueId> anchor(nv);
  for (size_t v = 0; v < nv; ++v) anchor[v] = ValueId{(uint32_t)v};
  auto region_inside = [&](RegionId r, RegionId anc) {
    while (r.valid()) {
      if (r == anc) return true;
      r = I.region_parent[r.v];
    }
    return false;
  };
  auto dominates_val = [&](ValueId a, ValueId v) -> bool {
    if (a == v) return true;
    const RegionId ra = I.def_region[a.v], rv = I.def_region[v.v];
    if (!ra.valid() || !rv.valid() || !region_inside(rv, ra)) return false;
    if (ra == rv) {
      if (I.is_arg[a.v]) return !I.is_arg[v.v];
      if (I.is_arg[v.v]) return false;
      return I.def_op[a.v].valid() && I.def_op[v.v].valid() &&
             I.op_pos[I.def_op[a.v].v] < I.op_pos[I.def_op[v.v].v];
    }
    RegionId cur = rv;
    OpId enclosing;
    while (cur.valid() && cur != ra) {
      enclosing = I.region_owner[cur.v];
      if (!enclosing.valid()) return false;
      cur = I.op_region[enclosing.v];
    }
    if (cur != ra || !enclosing.valid()) return false;
    if (I.is_arg[a.v]) return true;
    return I.def_op[a.v].valid() &&
           I.op_pos[I.def_op[a.v].v] < I.op_pos[enclosing.v];
  };
  auto dominates_op = [&](ValueId a, OpId at) -> bool {
    const RegionId ra = I.def_region[a.v], ro = I.op_region[at.v];
    if (!ra.valid() || !ro.valid() || !region_inside(ro, ra)) return false;
    if (ra == ro) {
      if (I.is_arg[a.v]) return true;
      return I.def_op[a.v].valid() &&
             I.op_pos[I.def_op[a.v].v] < I.op_pos[at.v];
    }
    RegionId cur = ro;
    OpId enclosing;
    while (cur.valid() && cur != ra) {
      enclosing = I.region_owner[cur.v];
      if (!enclosing.valid()) return false;
      cur = I.op_region[enclosing.v];
    }
    if (cur != ra || !enclosing.valid()) return false;
    if (I.is_arg[a.v]) return true;
    return I.def_op[a.v].valid() &&
           I.op_pos[I.def_op[a.v].v] < I.op_pos[enclosing.v];
  };
  auto same_dyn = [&](ValueId a, ValueId b) {
    const Type &ta = m.type(a), &tb = m.type(b);
    return ta.is_dyn() && tb.is_dyn() && ta.rank == tb.rank &&
           ta.elem == tb.elem && ta.has(kMatrixLeaf) == tb.has(kMatrixLeaf);
  };
  auto set_anchor = [&](ValueId v, ValueId cand) -> bool {
    if (!cand.valid() || cand == anchor[v.v]) return false;
    if (!same_dyn(cand, v) || !dominates_val(cand, v)) return false;
    anchor[v.v] = cand;
    return true;
  };
  for (bool changed = true; changed;) {
    changed = false;
    for (OpId oi : I.ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::DynStore || op.kind == OpKind::DynScatterAdd ||
          op.kind == OpKind::DynScatterAssign || op.kind == OpKind::Copy) {
        if (op.n_in >= 1 && op.n_out == 1) {
          const ValueId x = m.in(op, 0), y = m.out(op, 0);
          if (m.type(x).is_dyn() && m.type(y).is_dyn())
            changed |= set_anchor(y, anchor[x.v]);
        }
      } else if (op.kind == OpKind::For && !(op.law & kForReverse) &&
                 op.n_regions == 1) {
        const Region& body = m.region(op, 0);
        const std::optional<Op> yld = yield_of(m, body);
        if (!yld) continue;
        for (int k = 0; k < op.n_out && (size_t)(k + 1) < body.args.size() &&
                        2 + k < op.n_in && k < yld->n_in;
             ++k) {
          const ValueId init = m.in(op, 2 + k);
          const ValueId arg = body.args[(size_t)k + 1];
          const ValueId out = m.out(op, k);
          const ValueId yv = m.in(*yld, k);
          if (!m.type(init).is_dyn() || !same_dyn(init, arg) ||
              !same_dyn(init, out) || !same_dyn(init, yv))
            continue;
          const ValueId ia = anchor[init.v], aa = anchor[arg.v],
                        ya = anchor[yv.v];
          if (ya == arg || ya == aa || ya == ia) {
            changed |= set_anchor(arg, ia);
            changed |= set_anchor(out, ia);
          }
        }
      } else if (op.kind == OpKind::If && op.n_regions == 2) {
        const std::optional<Op> yt = yield_of(m, m.region(op, 0));
        const std::optional<Op> ye = yield_of(m, m.region(op, 1));
        if (!yt || !ye) continue;
        for (int k = 0; k < op.n_out && k < yt->n_in && k < ye->n_in; ++k) {
          const ValueId out = m.out(op, k);
          if (!m.type(out).is_dyn()) continue;
          const ValueId ta = anchor[m.in(*yt, k).v];
          const ValueId ea = anchor[m.in(*ye, k).v];
          if (ta == ea) changed |= set_anchor(out, ta);
        }
      } else if (op.kind == OpKind::While && op.n_regions == 2) {
        const Region& before = m.region(op, 0);
        const Region& after = m.region(op, 1);
        const std::optional<Op> yb = yield_of(m, before);
        const std::optional<Op> ya = yield_of(m, after);
        if (!yb || !ya) continue;
        for (int k = 0; k < op.n_in && (size_t)k < before.args.size() &&
                        1 + k < yb->n_in && k < ya->n_in;
             ++k) {
          const ValueId init = m.in(op, k);
          const ValueId barg = before.args[(size_t)k];
          if (!m.type(init).is_dyn() || !same_dyn(init, barg)) continue;
          const ValueId ia = anchor[init.v], ba = anchor[barg.v],
                        yba = anchor[m.in(*yb, 1 + k).v];
          if (yba != barg && yba != ba && yba != ia) continue;
          if ((size_t)k < after.args.size()) {
            const ValueId aarg = after.args[(size_t)k];
            const ValueId aa = anchor[aarg.v], yaa = anchor[m.in(*ya, k).v];
            if (yaa == aarg || yaa == aa || yaa == barg || yaa == ba ||
                yaa == ia) {
              changed |= set_anchor(barg, ia);
              changed |= set_anchor(aarg, ia);
              if (k < op.n_out) changed |= set_anchor(m.out(op, k), ia);
            }
          }
        }
      }
    }
  }

  Remap rm;
  vector<uint8_t> drop(m.num_ops(), 0);
  vector<std::pair<OpId, OpId>> repl;
  vector<int> remaining_uses(nv, 0);
  for (size_t v = 0; v < nv; ++v)
    remaining_uses[v] = static_cast<int>(I.users[v].size());
  for (ValueId r : m.functions[fn_idx].results)
    if (r.v < nv) ++remaining_uses[r.v];
  struct ViewRoot {
    ValueId base{};
    ValueId lo{};
    ValueId len{};
    uint8_t may_throw = 0;
  };
  vector<ViewRoot> view_root(nv);
  struct DropCand {
    OpId inner_op{};
    OpId outer_op{};
    ValueId inner_val{};
    bool dims_subsumed = false;
  };
  vector<DropCand> drop_cands;
  vector<OpId> subsumer(m.num_ops());
  int n = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::DynDim && op.n_in == 1 && op.n_out == 1) {
      const ValueId base = m.in(op, 0);
      const ValueId y = m.out(op, 0);
      if (!m.type(base).is_dyn()) {
        if (op.aux < m.type(base).rank) {
          const double d = static_cast<double>(m.type(base).dims[op.aux]);
          put_at(repl, oi.v, std::make_pair(const_op_for(m, y, &d), OpId{}));
          --remaining_uses[base.v];
          ++n;
        }
        continue;
      }
      const ValueId anc = anchor[base.v];
      const OpId dop_id = I.def(anc);
      if (!dop_id.valid()) continue;
      const Op dop = m.op(dop_id);
      ValueId dim_v{};
      if (dop.kind == OpKind::DynAlloc && op.aux < dop.law &&
          (int)op.aux < dop.n_in) {
        dim_v = m.in(dop, (int)op.aux);
      } else if (dop.kind == OpKind::DynView) {
        if (dop.n_in == 3 && op.aux == 0)
          dim_v = m.in(dop, 2);
        else if (dop.n_in >= 5 && 3 + (int)op.aux < dop.n_in)
          dim_v = m.in(dop, 3 + (int)op.aux);
      } else if (dop.kind == OpKind::DynMaterialize && dop.n_in == 1) {
        const Type& st = m.type(m.in(dop, 0));
        if (!st.is_dyn() && op.aux < st.rank) {
          const double d = static_cast<double>(st.dims[op.aux]);
          put_at(repl, oi.v, std::make_pair(const_op_for(m, y, &d), OpId{}));
          --remaining_uses[base.v];
          ++n;
        }
        continue;
      }
      if (dim_v.valid() && same_shape(m.type(y), m.type(dim_v)) &&
          dominates_op(dim_v, oi)) {
        rm.set(y, dim_v);
        drop[oi.v] = 1;
        --remaining_uses[base.v];
        ++n;
      }
      continue;
    }
    if (op.kind == OpKind::DynView && op.n_in == 3 && op.n_out == 1) {
      // Collapse full-range 1D DynView(DynView(base, lo1, len1, ...), 0, len2)
      // transitively when len2 == len1 into DynView(base, lo1, len1).
      const ValueId inner = m.in(op, 0);
      const ValueId lo2 = m.in(op, 1), len2 = m.in(op, 2);
      if (!const_all(m, I, lo2, 0.0)) continue;
      const OpId id = I.def(inner);
      if (!id.valid()) continue;
      const Op iop = m.op(id);
      if (iop.kind != OpKind::DynView || iop.n_in < 3 || iop.n_out != 1)
        continue;
      ValueId rbase = m.in(iop, 0), rlo = m.in(iop, 1), rlen = m.in(iop, 2);
      uint8_t r_may_throw = static_cast<uint8_t>(iop.flags & kMayThrow);
      if (inner.v < view_root.size() && view_root[inner.v].base.valid()) {
        rbase = view_root[inner.v].base;
        rlo = view_root[inner.v].lo;
        rlen = view_root[inner.v].len;
        r_may_throw = view_root[inner.v].may_throw;
      }
      bool same_len = (len2 == rlen);
      if (!same_len) {
        double c1 = 0.0, c2 = 0.0;
        same_len = const_scalar(m, I, rlen, &c1) &&
                   const_scalar(m, I, len2, &c2) && c1 == c2;
      }
      if (!same_len || m.type(rbase).elem != m.type(m.out(op, 0)).elem ||
          !dominates_op(rbase, oi) || !dominates_op(rlo, oi) ||
          !dominates_op(rlen, oi))
        continue;
      const uint8_t nv_flags = static_cast<uint8_t>(op.flags | r_may_throw);
      const OpId nv_op = add_op(m, OpKind::DynView, 0, {rbase, rlo, rlen},
                                {m.out(op, 0)}, op.aux, op.law, nv_flags);
      put_at(repl, oi.v, std::make_pair(nv_op, OpId{}));
      const ValueId y = m.out(op, 0);
      view_root[y.v] = {rbase, rlo, rlen,
                        static_cast<uint8_t>(nv_flags & kMayThrow)};
      --remaining_uses[inner.v];
      ++remaining_uses[rbase.v];
      ++remaining_uses[rlo.v];
      ++remaining_uses[rlen.v];
      bool dims_subsumed = (iop.n_in == 3);
      if (!dims_subsumed && iop.n_in == 5) {
        const ValueId len1 = m.in(iop, 2);
        const ValueId d0 = m.in(iop, 3), d1 = m.in(iop, 4);
        dims_subsumed = (d0 == len1 && const_all(m, I, d1, 1.0)) ||
                        (d1 == len1 && const_all(m, I, d0, 1.0));
      }
      drop_cands.push_back({id, oi, inner, dims_subsumed});
      ++n;
    }
  }
  auto op_may_throw_or_effect = [&](OpId k) -> bool {
    const Op& kop = m.op(k);
    if (kop.n_regions > 0) return true;
    if ((kop.flags & (kMayThrow | kEffect)) != 0) return true;
    return kop.kind == OpKind::Reject || kop.kind == OpKind::FatalError ||
           kop.kind == OpKind::Print || kop.kind == OpKind::Rng ||
           kop.kind == OpKind::TargetAdd;
  };
  // Process inner-view drops in reverse order so chained views (a -> b -> c)
  // resolve to the final kept subsuming DynView in the same region without
  // crossing any throwing or effectful op.
  for (size_t idx = drop_cands.size(); idx-- > 0;) {
    const DropCand& dc = drop_cands[idx];
    if (drop[dc.inner_op.v] || remaining_uses[dc.inner_val.v] != 0) continue;
    const Op iop = m.op(dc.inner_op);
    if ((iop.flags & (kMayThrow | kEffect)) == 0) {
      drop[dc.inner_op.v] = 1;
      continue;
    }
    if (!dc.dims_subsumed) continue;
    OpId sub = dc.outer_op;
    while (sub.valid() && drop[sub.v]) sub = subsumer[sub.v];
    if (!sub.valid()) continue;
    const RegionId r = I.op_region[dc.inner_op.v];
    if (r != I.op_region[sub.v]) continue;
    const uint32_t p0 = I.op_pos[dc.inner_op.v];
    const uint32_t p1 = I.op_pos[sub.v];
    if (p0 >= p1) continue;
    const auto& rops = m.region(r).ops;
    bool safe = true;
    for (uint32_t p = p0 + 1; p < p1; ++p) {
      const OpId mid = rops[p];
      if (mid.v < drop.size() && drop[mid.v]) continue;
      if (op_may_throw_or_effect(mid)) {
        safe = false;
        break;
      }
    }
    if (safe) {
      drop[dc.inner_op.v] = 1;
      subsumer[dc.inner_op.v] = sub;
    }
  }
  if (!n) return 0;
  for (RegionId r : collect_regions(m, fn_idx)) {
    vector<OpId> out;
    out.reserve(m.region(r).ops.size());
    for (OpId oi : m.region(r).ops) {
      if (oi.v < drop.size() && drop[oi.v]) continue;
      if (oi.v < repl.size() && repl[oi.v].first.valid()) {
        out.push_back(repl[oi.v].first);
        continue;
      }
      out.push_back(oi);
    }
    m.region(r).ops = std::move(out);
  }
  if (!rm.empty()) apply_remap(m, fn_idx, rm);
  return n;
}

int const_fold_and_licm(Module& m, uint32_t fn_idx, AnalysisCache& C,
                        const PassOptions& opt, PassStats* stats) {
  int total = 0;
  for (int round = 0; round < 4; ++round) {
    int changed = 0;
    if (opt.const_fold)
      changed += C.changed(fold_dyn_dims_and_views(m, fn_idx, C));
    changed += C.changed(prove_no_throw(m, fn_idx, C, stats));
    if (opt.const_fold) {
      changed += C.changed(algebraic_identities(m, fn_idx, C, opt, stats));
      changed += C.changed(fold_constants(m, fn_idx, C, opt, stats));
      changed += C.changed(scalarize_uniform_constants(m, fn_idx, C));
      changed += C.changed(scalarize_uniform_vectors(m, fn_idx, C));
      const int dead = dead_code(m, fn_idx, C);
      if (stats) stats->ops_removed += dead;
      changed += dead;
    }
    if (opt.licm) {
      const int up = C.changed(Licm(m, fn_idx, C).run());
      if (stats) stats->licm_hoisted += up;
      changed += up;
    }
    total += changed;
    if (!changed) break;
  }
  return total;
}
}  // namespace pass_detail

void pass_const_fold_and_licm(Module& m, uint32_t fn_idx,
                              const PassOptions& opt, PassStats* stats) {
  // One set of analyses serves each pass until one changes the IR.
  AnalysisCache C(m, fn_idx);
  pass_detail::const_fold_and_licm(m, fn_idx, C, opt, stats);
}

void run_post_ad_passes(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size() ||
      m.functions[fn_idx].role != FunctionRole::FwdBwd)
    return;
  {
    Cse cse(m, fn_idx);
    cse.run();
  }
  int hoisted = 0;
  {
    AnalysisCache C(m, fn_idx);
    hoisted = Licm(m, fn_idx, C).run();
  }
  if (hoisted > 0) {
    Cse cse(m, fn_idx);
    cse.run();
  }
  fold_constants_impl(m, fn_idx, PassOptions{}, nullptr, /*post_ad=*/true);
  dead_code(m, fn_idx);
  assert_function_valid(m, FuncId{fn_idx}, IrStage::PostAD, "post_ad_passes");
}

void pass_cse(Module& m, uint32_t fn_idx, const PassOptions&,
              PassStats* stats) {
  const int n = Cse(m, fn_idx).run();
  if (stats) stats->cse_eliminated += n;
}

void pass_eigen_share(Module& m, uint32_t fn_idx, PassStats* stats) {
  auto eligible = [&](const Op& op, int64_t* n) {
    if (op_has_dyn(m, op) || op.kind != OpKind::CallKernel || op.n_in != 1 ||
        op.n_out != 1 || (KernelCall)op.sub != KernelCall::Forward)
      return false;
    const KernelSite& s = m.sites[op.aux];
    if ((s.opcode != OP_EIGENVALUES_SYM && s.opcode != OP_EIGENVECTORS_SYM) ||
        s.variant != 0 || s.idata.size() != 1 || s.udata != nullptr)
      return false;
    *n = s.idata[0];
    if (*n < 2) return false;
    const int64_t want = s.opcode == OP_EIGENVALUES_SYM ? *n : *n * *n;
    return len(m, m.in(op, 0)) == *n * *n && len(m, m.out(op, 0)) == want;
  };
  vector<std::pair<std::pair<uint32_t, int64_t>, OpId>> owners;
  int shared = 0;
  auto visit_scope = [&](auto&& self, RegionId r) -> void {
    const size_t saved_owners = owners.size();
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      int64_t n;
      if (!eligible(op, &n)) continue;
      const auto key = std::make_pair(m.in(op, 0).v, n);
      const auto found =
          std::find_if(owners.begin(), owners.end(),
                       [&](const auto& e) { return e.first == key; });
      if (found == owners.end()) {
        owners.push_back({key, oi});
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
    owners.resize(saved_owners);
  };
  visit_scope(visit_scope, m.functions[fn_idx].body);
  if (stats) stats->eigen_shared += shared;
}

namespace {
STANLI_ALG_NOINLINE bool const_table_in_bounds(
    const Module& m, const FnInfo& I, ValueId tbl, int64_t src_len,
    vector<std::pair<uint32_t, int64_t>>& ok_cache,
    vector<std::pair<uint32_t, int64_t>>& bad_cache) {
  const auto key = std::make_pair(tbl.v, src_len);
  if (std::find(ok_cache.begin(), ok_cache.end(), key) != ok_cache.end())
    return true;
  if (std::find(bad_cache.begin(), bad_cache.end(), key) != bad_cache.end())
    return false;
  const int64_t n_tbl = len(m, tbl);
  const double* p = const_data(m, I, tbl);
  bool ok = p && n_tbl > 0 && n_tbl <= (1 << 20) && src_len > 0;
  for (int64_t j = 0; ok && j < n_tbl; ++j) {
    const double v = p[j];
    ok = std::isfinite(v) && v == std::trunc(v) && v >= 0.0 &&
         v < (double)src_len;
  }
  (ok ? ok_cache : bad_cache).push_back(key);
  return ok;
}

STANLI_ALG_NOINLINE ValueId
emit_anchored_op(Module& m, OpId anchor, vector<std::pair<OpId, OpId>>& inserts,
                 OpKind kind, uint16_t sub, std::initializer_list<ValueId> ins,
                 Type out_t, uint32_t aux, uint8_t law, uint8_t flags) {
  const ValueId v = add_value(m, out_t);
  inserts.push_back({anchor, add_op(m, kind, sub, ins, {v}, aux, law, flags)});
  return v;
}

STANLI_ALG_NOINLINE ValueId emit_anchored_i32_const(
    Module& m, OpId anchor, vector<std::pair<OpId, OpId>>& inserts, int64_t k) {
  const double kv = (double)k;
  const auto [cop, cv] = new_const(m, scalar_with_flags(Elem::I32, kData), &kv);
  inserts.push_back({anchor, cop});
  return cv;
}

// Pushes 1D constant-index Extracts through pure elementwise Binary ops and
// safe Gather ops when every use of the producer is a same-region in-bounds
// scalar Extract. Eliminates dead vector temporaries and their vector adjoint
// buffers without changing evaluation order, bounds checks, or rounding.
STANLI_ALG_NOINLINE int scalarize_extracted_ops(Module& m, uint32_t fn_idx,
                                                AnalysisCache& C,
                                                PassStats* st) {
  const FnInfo& I = C.info(/*activity=*/false);
  const size_t n_orig_ops = m.num_ops();
  vector<std::pair<uint32_t, int64_t>> ok_cache, bad_cache;
  Remap rm;
  vector<std::pair<OpId, OpId>> inserts;
  vector<int64_t> uniq_k;
  vector<std::pair<OpId, int64_t>> use_slots;
  vector<ValueId> scalars;
  int n = 0;

  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (!is_pure_single_out(op)) continue;
    // Restrict Binary scalarization to linear add/sub ops whose pullback
    // never computes 0 * inf = NaN from discarded lanes.
    const BinaryOp bop = (BinaryOp)op.sub;
    const bool is_binary = op.kind == OpKind::Binary && op.n_in == 2 &&
                           (bop == BinaryOp::Add || bop == BinaryOp::Sub ||
                            bop == BinaryOp::IAdd || bop == BinaryOp::ISub) &&
                           !(op.flags & kMayThrow);
    const bool is_gather = op.kind == OpKind::Gather && op.n_in == 2 &&
                           (op.law == 0 || op.law == kGatherRun);
    if (!is_binary && !is_gather) continue;

    if (op_has_dyn(m, op)) continue;
    const ValueId y = m.out(op, 0);
    const Type yt = m.type(y);
    if (yt.is_dyn()) continue;
    const int64_t len_y = yt.size();
    if (yt.rank != 1 || len_y < 2) continue;

    const auto uses = I.users[y.v];
    if (uses.empty() || uses.size() != I.n_uses(y)) continue;

    const RegionId op_reg = I.op_region[oi.v];
    uniq_k.clear();
    use_slots.clear();
    bool all_ok = true;
    for (const auto& [u_oi, u_arg] : uses) {
      const Op uop = m.op(u_oi);
      if (op_has_dyn(m, uop)) {
        all_ok = false;
        break;
      }
      const ValueId uout = uop.n_out == 1 ? m.out(uop, 0) : ValueId{};
      const int64_t k = (uop.kind == OpKind::Extract && uop.n_in == 2)
                            ? const_flat_index(m, I, uop, 1, 1, yt)
                            : -1;
      if (u_arg != 0 || u_oi.v >= I.op_region.size() ||
          I.op_region[u_oi.v] != op_reg || !is_pure_single_out(uop) ||
          !uout.valid() || len(m, uout) != 1 || m.type(uout).elem != yt.elem ||
          k < 0 || k >= len_y) {
        all_ok = false;
        break;
      }
      const auto it = std::find(uniq_k.begin(), uniq_k.end(), k);
      if (it == uniq_k.end()) uniq_k.push_back(k);
      use_slots.push_back({u_oi, k});
    }
    if (!all_ok || (uniq_k.size() > 4 && (int64_t)uniq_k.size() * 2 > len_y))
      continue;
    // Emit in ascending lane order so reverse AD accumulates in descending
    // lane order (matching AdjAccum::Scatter with kDescending for Gather).
    if (uniq_k.size() > 1) std::sort(uniq_k.begin(), uniq_k.end());
    for (auto& [u_oi, slot] : use_slots)
      slot =
          std::lower_bound(uniq_k.begin(), uniq_k.end(), slot) - uniq_k.begin();

    const Type skt = scalar_with_flags(yt.elem, yt.flags);
    scalars.clear();

    if (is_binary) {
      const ValueId a = m.in(op, 0), b = m.in(op, 1);
      const Type at = m.type(a), bt = m.type(b);
      const int64_t la = at.size(), lb = bt.size();
      if (at.elem != yt.elem || bt.elem != yt.elem ||
          !((la == len_y && at.rank == 1) || la == 1) ||
          !((lb == len_y && bt.rank == 1) || lb == 1))
        continue;
      // Do not split multi-lane broadcasts across scalar ops (preserves exact
      // adjoint accumulation order for active scalar broadcasts).
      if ((la == 1 || lb == 1) && uniq_k.size() > 1) continue;
      const auto lane_of = [&](ValueId v, const Type& vt, int64_t lv,
                               ValueId kv) {
        return lv == 1 ? v
                       : emit_anchored_op(
                             m, oi, inserts, OpKind::Extract, 0, {v, kv},
                             scalar_with_flags(vt.elem, vt.flags), 0, 0, 0);
      };
      for (int64_t k : uniq_k) {
        const ValueId kv = emit_anchored_i32_const(m, oi, inserts, k);
        const ValueId ea = lane_of(a, at, la, kv), eb = lane_of(b, bt, lb, kv);
        scalars.push_back(emit_anchored_op(m, oi, inserts, OpKind::Binary,
                                           op.sub, {ea, eb}, skt, op.aux,
                                           op.law, op.flags));
      }
    } else {
      const ValueId src = m.in(op, 0), idx = m.in(op, 1);
      const Type srct = m.type(src), idxt = m.type(idx);
      const int64_t src_len = srct.size();
      if (srct.elem != yt.elem || srct.rank != 1 || idxt.elem != Elem::I32)
        continue;
      const Type ikt = scalar_with_flags(Elem::I32, idxt.flags);
      if (op.law == kGatherRun) {
        if ((op.flags & kMayThrow) || idxt.size() != 1) continue;
      } else {
        if (idxt.rank != 1 || idxt.size() != len_y) continue;
        if (op.flags & kMayThrow) {
          bool ok =
              const_table_in_bounds(m, I, idx, src_len, ok_cache, bad_cache);
          if (!ok) {
            const OpId d = I.def(idx);
            const Op dop = d.valid() ? m.op(d) : Op{};
            ok = d.valid() && dop.kind == OpKind::Gather &&
                 dop.law == kGatherRun && dop.n_in == 2 && dop.n_out == 1 &&
                 !(dop.flags & (kEffect | kMayThrow)) &&
                 const_table_in_bounds(m, I, m.in(dop, 0), src_len, ok_cache,
                                       bad_cache);
          }
          if (!ok) continue;
        }
        m.clear_op_flags(oi, kMayThrow);
      }
      for (int64_t k : uniq_k) {
        ValueId ik = idx;
        if (op.law != kGatherRun || k != 0) {
          const ValueId kv = emit_anchored_i32_const(m, oi, inserts, k);
          ik = emit_anchored_op(
              m, oi, inserts,
              op.law == kGatherRun ? OpKind::Binary : OpKind::Extract,
              op.law == kGatherRun ? (uint16_t)BinaryOp::IAdd : 0, {idx, kv},
              ikt, 0, 0, 0);
        }
        scalars.push_back(emit_anchored_op(m, oi, inserts, OpKind::Extract, 0,
                                           {src, ik}, skt, 0, 0, 0));
      }
    }

    for (const auto& [u_oi, slot] : use_slots) {
      m.clear_op_flags(u_oi, kMayThrow);
      rm.set(m.out(m.op(u_oi), 0), scalars[slot]);
      ++n;
    }
  }

  if (!inserts.empty()) splice_anchored_ops(m, I.regions, n_orig_ops, inserts);
  if (n > 0) {
    apply_remap(m, fn_idx, rm);
    if (st) st->stores_forwarded += n;
  }
  return n;
}
#undef STANLI_ALG_NOINLINE
}  // namespace

namespace {

uint64_t dbl_bits(double x) {
  uint64_t b = 0;
  std::memcpy(&b, &x, sizeof(b));
  return b;
}

bool is_expensive_memo_unary(UnaryOp u) {
  switch (u) {
    case UnaryOp::Lgamma:
    case UnaryOp::Digamma:
    case UnaryOp::Log:
    case UnaryOp::Log1p:
    case UnaryOp::Log1m:
    case UnaryOp::Exp:
    case UnaryOp::Expm1:
    case UnaryOp::Erf:
    case UnaryOp::Erfc:
    case UnaryOp::InvLogit:
    case UnaryOp::Log1pExp:
    case UnaryOp::Tanh:
    case UnaryOp::Sin:
    case UnaryOp::Cos:
    case UnaryOp::Tan:
    case UnaryOp::Atan:
      return true;
    default:
      return false;
  }
}

bool is_expensive_memo_binary(BinaryOp b) {
  switch (b) {
    case BinaryOp::Lbeta:
    case BinaryOp::Pow:
    case BinaryOp::Atan2:
    case BinaryOp::Hypot:
      return true;
    default:
      return false;
  }
}

bool is_affine_like_binary(BinaryOp b) {
  return b == BinaryOp::Add || b == BinaryOp::Sub || b == BinaryOp::Mul ||
         b == BinaryOp::Div;
}

// Evaluate a pure scalar expression on a single trip of a static For loop.
// Returns false if any operand depends on a runtime/active value or throws.
bool eval_trip_const(const Module& m, const FnInfo& I, RegionId body_r,
                     ValueId iv, ValueId v, int64_t trip, int depth,
                     double* out) {
  if (depth > 12) return false;
  if (v == iv) {
    *out = static_cast<double>(trip);
    return true;
  }
  if (const double* p = const_data(m, I, v)) {
    if (m.type(v).size() != 1) return false;
    *out = *p;
    return true;
  }
  const OpId d = I.def(v);
  if (!d.valid() || I.op_region[d.v] != body_r) return false;
  const Op op = m.op(d);
  if (op.n_regions != 0 || op.n_out != 1 || (op.flags & kMayThrow) != 0)
    return false;
  if (op.kind == OpKind::Extract && op.n_in == 2) {
    const ValueId base = m.in(op, 0);
    const double* bp = const_data(m, I, base);
    if (!bp) return false;
    double ix = 0.0;
    if (!eval_trip_const(m, I, body_r, iv, m.in(op, 1), trip, depth + 1, &ix))
      return false;
    if (!(ix >= 0.0 && ix < static_cast<double>(m.type(base).size())) ||
        ix != std::trunc(ix))
      return false;
    *out = bp[static_cast<size_t>(static_cast<int64_t>(ix))];
    return true;
  }
  if (op.kind == OpKind::Cast && op.n_in == 1) {
    const CastOp co = (CastOp)op.sub;
    if (co != CastOp::ToF64 && co != CastOp::ToI32) return false;
    double x = 0.0;
    if (!eval_trip_const(m, I, body_r, iv, m.in(op, 0), trip, depth + 1, &x))
      return false;
    if (co == CastOp::ToI32) {
      if (!(x >= static_cast<double>(INT_MIN) &&
            x <= static_cast<double>(INT_MAX)) ||
          x != std::trunc(x))
        return false;
      if (x == 0.0) x = 0.0;
    }
    *out = x;
    return true;
  }
  if (op.kind == OpKind::Unary && op.n_in == 1) {
    double x = 0.0;
    if (!eval_trip_const(m, I, body_r, iv, m.in(op, 0), trip, depth + 1, &x))
      return false;
    switch ((UnaryOp)op.sub) {
      case UnaryOp::Neg:
        *out = -x;
        return true;
      case UnaryOp::Fabs:
        *out = std::fabs(x);
        return true;
      case UnaryOp::Square:
        *out = x * x;
        return true;
      case UnaryOp::Floor:
        *out = std::floor(x);
        return true;
      case UnaryOp::Ceil:
        *out = std::ceil(x);
        return true;
      case UnaryOp::Trunc:
        *out = std::trunc(x);
        return true;
      case UnaryOp::Round:
        *out = std::round(x);
        return true;
      default:
        return false;
    }
  }
  if (op.kind == OpKind::Cmp && op.n_in == 2) {
    double a = 0.0, b = 0.0;
    if (!eval_trip_const(m, I, body_r, iv, m.in(op, 0), trip, depth + 1, &a) ||
        !eval_trip_const(m, I, body_r, iv, m.in(op, 1), trip, depth + 1, &b))
      return false;
    bool r = false;
    switch ((CmpOp)op.sub) {
      case CmpOp::Lt:
        r = a < b;
        break;
      case CmpOp::Le:
        r = a <= b;
        break;
      case CmpOp::Gt:
        r = a > b;
        break;
      case CmpOp::Ge:
        r = a >= b;
        break;
      case CmpOp::Eq:
        r = a == b;
        break;
      case CmpOp::Ne:
        r = a != b;
        break;
      default:
        return false;
    }
    *out = r ? 1.0 : 0.0;
    return true;
  }
  if (op.kind == OpKind::Select && op.n_in == 3) {
    double c = 0.0;
    if (!eval_trip_const(m, I, body_r, iv, m.in(op, 0), trip, depth + 1, &c) ||
        std::isnan(c))
      return false;
    const ValueId pick = (c != 0.0) ? m.in(op, 1) : m.in(op, 2);
    return eval_trip_const(m, I, body_r, iv, pick, trip, depth + 1, out);
  }
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    double a = 0.0, b = 0.0;
    if (!eval_trip_const(m, I, body_r, iv, m.in(op, 0), trip, depth + 1, &a) ||
        !eval_trip_const(m, I, body_r, iv, m.in(op, 1), trip, depth + 1, &b))
      return false;
    auto i32_checked = [&](double r) -> bool {
      if (!(r >= static_cast<double>(INT_MIN) &&
            r <= static_cast<double>(INT_MAX)) ||
          r != std::trunc(r))
        return false;
      *out = (r == 0.0) ? 0.0 : r;
      return true;
    };
    switch ((BinaryOp)op.sub) {
      case BinaryOp::Add:
        *out = a + b;
        return true;
      case BinaryOp::Sub:
        *out = a - b;
        return true;
      case BinaryOp::Mul:
        *out = a * b;
        return true;
      case BinaryOp::IAdd:
        return i32_checked(a + b);
      case BinaryOp::ISub:
        return i32_checked(a - b);
      case BinaryOp::IMul:
        return i32_checked(a * b);
      case BinaryOp::Div:
        *out = a / b;
        return true;
      case BinaryOp::Fmin:
        *out = std::fmin(a, b);
        return true;
      case BinaryOp::Fmax:
        *out = std::fmax(a, b);
        return true;
      default:
        return false;
    }
  }
  return false;
}

bool collect_distinct_trip_values(const Module& m, const FnInfo& I,
                                  RegionId body_r, ValueId iv, int64_t lo,
                                  int64_t hi, ValueId expr,
                                  std::vector<double>* out_vals,
                                  std::vector<double>* out_ranks) {
  const int64_t n = hi - lo + 1;
  constexpr int64_t kMaxTrips = 1 << 20;  // cap rank vector allocation (8 MiB)
  if (n < 32 || n > kMaxTrips) return false;
  constexpr int64_t kMaxDistinct = 1024;
  std::unordered_map<uint64_t, int32_t> seen;
  out_vals->clear();
  out_ranks->clear();
  // Probe first trip before reserving the full rank vector.
  double v0 = 0.0;
  if (!eval_trip_const(m, I, body_r, iv, expr, lo, 0, &v0)) return false;
  out_ranks->reserve(static_cast<size_t>(n));
  for (int64_t t = lo; t <= hi; ++t) {
    double v = 0.0;
    if (!eval_trip_const(m, I, body_r, iv, expr, t, 0, &v)) return false;
    const uint64_t key = dbl_bits(v);
    auto it = seen.find(key);
    int32_t r = 0;
    if (it == seen.end()) {
      if (static_cast<int64_t>(out_vals->size()) >= kMaxDistinct) return false;
      if (static_cast<int64_t>(out_vals->size() + 1) * 2 > n) return false;
      r = static_cast<int32_t>(out_vals->size());
      seen.emplace(key, r);
      out_vals->push_back(v);
    } else {
      r = it->second;
    }
    out_ranks->push_back(static_cast<double>(r));
  }
  return !out_vals->empty() && static_cast<int64_t>(out_vals->size()) * 2 <= n;
}

bool is_loop_invariant_scalar(const Module& m, const FnInfo& I, RegionId body_r,
                              ValueId v) {
  if (m.type(v).elem != Elem::F64 || m.type(v).size() != 1) return false;
  const RegionId vr = I.region_of(v);
  if (!vr.valid()) return true;  // arg/param/global
  return !I.within(vr, body_r);
}

bool body_has_prior_effect(const Module& m, const Op& op) {
  return (op.flags & kMayThrow) != 0 || op.kind == OpKind::Reject ||
         op.kind == OpKind::FatalError || op.kind == OpKind::CheckIndex ||
         op.kind == OpKind::Print || op.kind == OpKind::Rng ||
         op.kind == OpKind::If || op.kind == OpKind::While ||
         op.kind == OpKind::For;
}

}  // namespace

namespace pass_detail {

// General distinct-value memoization for static For(lo, hi) loops:
// When an expensive pure Unary or Binary op (e.g. Lbeta, Lgamma, Digamma, Log,
// Exp, Pow, Atan2) inside an unconditional loop body depends on a per-trip
// constant-data expression taking M distinct values (M * 2 <= N, M <= 1024)
// and otherwise only loop-invariant scalars, hoist the op out of the loop as
// a length-M vector op (computed once in forward AND differentiated only M
// times in reverse AD via Scatter into d_tbl[0..M-1]) and replace the in-loop
// op with `Extract(tbl, Extract(rank, iv - lo))`.
int memo_distinct_loop_ops(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return 0;
  if (m.functions[fn_idx].role != FunctionRole::LogProb) return 0;
  const FnInfo I = analyze(m, fn_idx);
  const size_t n_orig_ops = m.num_ops();
  std::vector<std::vector<OpId>> before(n_orig_ops);
  std::vector<ValueId> repl(m.types.size(), ValueId{});
  std::vector<OpId> erase_ops;
  int rewritten = 0;

  for (OpId foi : I.ops) {
    const Op fop = m.op(foi);
    if (fop.kind != OpKind::For || (fop.law & kForReverse) != 0 ||
        fop.n_regions != 1)
      continue;
    if (op_tree_has_dyn(m, fop, I.region_has_dyn)) continue;
    int64_t lo = 0, hi = -1;
    if (!for_bounds(m, I, fop, &lo, &hi)) continue;
    if (hi < lo || hi - lo >= static_cast<int64_t>(INT32_MAX)) continue;
    const int64_t n_trips = hi - lo + 1;
    if (n_trips < 32) continue;
    const RegionId body_r = fop.region_id(0);
    if (m.region(body_r).args.empty()) continue;
    const ValueId iv = m.region(body_r).args[0];

    // Emit index (iv - lo) once if any rewrite fires in this loop.
    ValueId trip_idx{};
    auto ensure_trip_idx = [&](std::vector<OpId>& body_prefix) -> ValueId {
      if (trip_idx.valid()) return trip_idx;
      if (lo == 0) {
        trip_idx = iv;
        return trip_idx;
      }
      const double d_lo = static_cast<double>(lo);
      const auto clo = new_const(m, Type::scalar(Elem::I32), &d_lo);
      before[foi.v].push_back(clo.first);
      trip_idx = add_value(m, Type::scalar(Elem::I32));
      body_prefix.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                                   {iv, clo.second}, {trip_idx}));
      return trip_idx;
    };

    std::map<std::vector<uint64_t>, ValueId> rank_cache;
    std::vector<OpId> body_prefix;
    std::vector<OpId> new_body_ops;
    bool body_changed = false;
    const std::vector<OpId> orig_body = m.region(body_r).ops;
    // Skip any loop whose body contains throwing, rejecting, printing, RNG,
    // or nested control-flow ops: a post-op Reject on an earlier trip prevents
    // later trips from running, so hoisting later-trip values outside the loop
    // could evaluate out-of-domain pullbacks (0 * inf = NaN).
    bool body_has_effect = false;
    for (OpId oi : orig_body) {
      if (body_has_prior_effect(m, m.op(oi))) {
        body_has_effect = true;
        break;
      }
    }
    if (body_has_effect) continue;

    for (OpId oi : orig_body) {
      const Op op = m.op(oi);
      if (op.n_regions != 0 || op.n_out != 1 || (op.flags & kMayThrow) != 0) {
        new_body_ops.push_back(oi);
        continue;
      }
      const ValueId out = m.out(op, 0);
      if (m.type(out).elem != Elem::F64 || m.type(out).size() != 1) {
        new_body_ops.push_back(oi);
        continue;
      }

      // Match:
      //  (a) Binary(bop, a, b) where one side is inv scalar, other is
      //  const_trip (b) Unary(u, x) where x is const_trip (c) Unary(u,
      //  Binary(ab, a, b)) where ab in {+,-,*,/}, one side inv
      //      scalar, other side const_trip
      bool matched = false;
      bool has_pre_bin = false;
      BinaryOp pre_bin = BinaryOp::Add;
      uint32_t pre_aux = 0;
      uint8_t pre_law = 0;
      uint8_t pre_flags = 0;
      bool pre_inv_left = false;
      ValueId pre_inv{};
      bool is_bin = false;
      bool bin_inv_left = false;
      ValueId bin_inv{};
      ValueId data_expr{};

      if (op.kind == OpKind::Binary && op.n_in == 2 &&
          is_expensive_memo_binary((BinaryOp)op.sub)) {
        const ValueId a = m.in(op, 0), bv = m.in(op, 1);
        const bool ia = is_loop_invariant_scalar(m, I, body_r, a);
        const bool ib = is_loop_invariant_scalar(m, I, body_r, bv);
        if (ia && !ib && !const_data(m, I, a)) {
          is_bin = matched = true;
          bin_inv_left = true;
          bin_inv = a;
          data_expr = bv;
        } else if (ib && !ia && !const_data(m, I, bv)) {
          is_bin = matched = true;
          bin_inv_left = false;
          bin_inv = bv;
          data_expr = a;
        }
      } else if (op.kind == OpKind::Unary && op.n_in == 1 &&
                 is_expensive_memo_unary((UnaryOp)op.sub)) {
        const ValueId x = m.in(op, 0);
        const OpId xd = I.def(x);
        if (xd.valid() && I.op_region[xd.v] == body_r) {
          const Op xop = m.op(xd);
          if (xop.kind == OpKind::Binary && xop.n_in == 2 && xop.n_out == 1 &&
              (xop.flags & kMayThrow) == 0 &&
              is_affine_like_binary((BinaryOp)xop.sub)) {
            const ValueId xa = m.in(xop, 0), xb = m.in(xop, 1);
            const bool ia = is_loop_invariant_scalar(m, I, body_r, xa);
            const bool ib = is_loop_invariant_scalar(m, I, body_r, xb);
            if (ia && !ib && !const_data(m, I, xa)) {
              matched = has_pre_bin = true;
              pre_bin = (BinaryOp)xop.sub;
              pre_aux = xop.aux;
              pre_law = xop.law;
              pre_flags = xop.flags;
              pre_inv_left = true;
              pre_inv = xa;
              data_expr = xb;
            } else if (ib && !ia && !const_data(m, I, xb)) {
              matched = has_pre_bin = true;
              pre_bin = (BinaryOp)xop.sub;
              pre_aux = xop.aux;
              pre_law = xop.law;
              pre_flags = xop.flags;
              pre_inv_left = false;
              pre_inv = xb;
              data_expr = xa;
            }
          }
        }
        // Only memoize Unary ops when paired with a non-constant loop-invariant
        // scalar (has_pre_bin); all-constant Unary(data) is already flat-folded
        // by loop_data_tables without indirection overhead.
      }

      if (!matched) {
        new_body_ops.push_back(oi);
        continue;
      }

      std::vector<double> d_vals, d_ranks;
      if (!collect_distinct_trip_values(m, I, body_r, iv, lo, hi, data_expr,
                                        &d_vals, &d_ranks)) {
        new_body_ops.push_back(oi);
        continue;
      }

      // Sort distinct values (when all are finite) so downstream unit-step
      // recurrences (e.g. lgamma/digamma) see consecutive runs in order.
      bool lgamma_sorted_rec = false;
      if (!is_bin && (UnaryOp)op.sub == UnaryOp::Lgamma && d_vals.size() > 1) {
        bool all_fin = true;
        for (double v : d_vals)
          if (!std::isfinite(v)) {
            all_fin = false;
            break;
          }
        if (all_fin) {
          std::vector<size_t> order(d_vals.size());
          for (size_t i = 0; i < order.size(); ++i) order[i] = i;
          std::sort(order.begin(), order.end(),
                    [&](size_t a, size_t b) { return d_vals[a] < d_vals[b]; });
          std::vector<double> sorted_vals(d_vals.size());
          std::vector<double> inv_perm(d_vals.size());
          for (size_t i = 0; i < order.size(); ++i) {
            sorted_vals[i] = d_vals[order[i]];
            inv_perm[order[i]] = static_cast<double>(i);
          }
          d_vals.swap(sorted_vals);
          for (double& r : d_ranks) r = inv_perm[static_cast<size_t>(r)];
          lgamma_sorted_rec = d_vals.size() >= 4;
        }
      }

      const int64_t M = static_cast<int64_t>(d_vals.size());
      const Type vt =
          (M == 1) ? Type::scalar(Elem::F64) : Type::vec((int32_t)M);
      const auto d_const = new_const(m, vt, d_vals.data());
      before[foi.v].push_back(d_const.first);

      // Only stamp kRequiresCompensatedAdjoint when the original scalar loop
      // op would have folded compensated (n_trips >= kFoldMinTerms, or inside
      // an enclosing region that may itself be a loop). Avoids forcing TwoSum
      // indexed scatters on short top-level loops (e.g. N < 256).
      const bool need_comp =
          folds_compensated(m.functions[fn_idx].role, n_trips, /*size=*/1,
                            /*in_loop=*/true) ||
          (I.op_region[foi.v] != m.functions[fn_idx].body);
      const uint8_t comp_bit = need_comp ? kRequiresCompensatedAdjoint : 0;
      const uint8_t hoist_flags = static_cast<uint8_t>(op.flags | comp_bit);
      ValueId tbl{};
      if (is_bin) {
        tbl = add_value(m, vt);
        const ValueId i0 = bin_inv_left ? bin_inv : d_const.second;
        const ValueId i1 = bin_inv_left ? d_const.second : bin_inv;
        const OpId top =
            add_op(m, OpKind::Binary, op.sub, {i0, i1}, {tbl}, op.aux, op.law);
        m.set_op_flags(top, hoist_flags);
        before[foi.v].push_back(top);
      } else {
        ValueId ux = d_const.second;
        if (has_pre_bin) {
          ux = add_value(m, vt);
          const ValueId i0 = pre_inv_left ? pre_inv : d_const.second;
          const ValueId i1 = pre_inv_left ? d_const.second : pre_inv;
          const OpId pop = add_op(m, OpKind::Binary, (uint16_t)pre_bin,
                                  {i0, i1}, {ux}, pre_aux, pre_law);
          m.set_op_flags(pop, static_cast<uint8_t>(pre_flags | comp_bit));
          before[foi.v].push_back(pop);
        }
        tbl = add_value(m, vt);
        const uint32_t u_aux = lgamma_sorted_rec ? kLgammaSortedRec : op.aux;
        const OpId top =
            add_op(m, OpKind::Unary, op.sub, {ux}, {tbl}, u_aux, op.law);
        m.set_op_flags(top, hoist_flags);
        before[foi.v].push_back(top);
      }

      if (M == 1) {
        repl[out.v] = tbl;
      } else {
        std::vector<uint64_t> rkey(d_ranks.size());
        for (size_t k = 0; k < d_ranks.size(); ++k)
          rkey[k] = static_cast<uint64_t>(static_cast<int64_t>(d_ranks[k]));
        ValueId rank_v{};
        auto rit = rank_cache.find(rkey);
        if (rit != rank_cache.end()) {
          rank_v = rit->second;
        } else {
          const auto rc = new_const(m, Type::vec((int32_t)n_trips, Elem::I32),
                                    d_ranks.data());
          before[foi.v].push_back(rc.first);
          rank_v = rc.second;
          rank_cache.emplace(std::move(rkey), rank_v);
        }
        const ValueId ti = ensure_trip_idx(body_prefix);
        const ValueId ri = add_value(m, Type::scalar(Elem::I32));
        new_body_ops.push_back(
            add_op(m, OpKind::Extract, 0, {rank_v, ti}, {ri}));
        const ValueId ev = add_value(m, Type::scalar(Elem::F64));
        new_body_ops.push_back(add_op(m, OpKind::Extract, 0, {tbl, ri}, {ev}));
        repl[out.v] = ev;
      }
      erase_ops.push_back(oi);
      body_changed = true;
      ++rewritten;
    }

    if (body_changed) {
      std::vector<OpId> merged;
      merged.reserve(body_prefix.size() + new_body_ops.size());
      merged.insert(merged.end(), body_prefix.begin(), body_prefix.end());
      merged.insert(merged.end(), new_body_ops.begin(), new_body_ops.end());
      m.region(body_r).ops = std::move(merged);
    }
  }

  if (rewritten == 0) return 0;

  // Apply replacements across all ops in the function.
  for (OpId oi : I.ops) {
    Op op = m.op(oi);
    bool ch = false;
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId iv = m.in(op, k);
      if (iv.v < repl.size() && repl[iv.v].valid()) {
        m.operands[op.first_in + (uint32_t)k] = repl[iv.v];
        ch = true;
      }
    }
    (void)ch;
  }

  // Also apply replacements inside newly emitted body_prefix/new_body_ops
  // (none of them reference replaced ops, only pre-existing rank_v/tbl/ti).
  // Splice hoisted ops immediately before each For op.
  const Function& fn = m.functions[fn_idx];
  std::function<void(RegionId)> splice_region = [&](RegionId r) {
    const auto& old_ops = m.region(r).ops;
    std::vector<OpId> out_ops;
    out_ops.reserve(old_ops.size());
    for (OpId oi : old_ops) {
      if (oi.v < before.size() && !before[oi.v].empty()) {
        out_ops.insert(out_ops.end(), before[oi.v].begin(), before[oi.v].end());
      }
      out_ops.push_back(oi);
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) splice_region(op.region_id(k));
    }
    m.region(r).ops = std::move(out_ops);
  };
  splice_region(fn.body);
  return rewritten;
}

}  // namespace pass_detail

namespace pass_detail {
int forward_stores_and_inplace(Module& m, uint32_t fn_idx, AnalysisCache& C,
                               const PassOptions& opt, PassStats* stats) {
  int total = 0;
  if (opt.store_forward) {
    for (int round = 0; round < 4; ++round) {
      int changed = C.changed(forward_stores(m, fn_idx, C, stats));
      changed += C.changed(elide_overwritten_stores(m, fn_idx, C, stats));
      changed += C.changed(concat_full_extent_stores(m, fn_idx, C, stats));
      changed += C.changed(scalarize_extracted_ops(m, fn_idx, C, stats));
      total += changed;
      if (!changed) break;
      dead_code(m, fn_idx, C);
    }
  }
  return total;
}
}  // namespace pass_detail

void pass_forward_stores_and_inplace(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt, PassStats* stats) {
  AnalysisCache C(m, fn_idx);
  pass_detail::forward_stores_and_inplace(m, fn_idx, C, opt, stats);
}

}  // namespace ir
}  // namespace stanli
