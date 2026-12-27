// Scalar replacement of small carried containers (pass_sroa_small_vectors,
// stanli/stanlir_passes.hpp).
//
// A sequential trial loop of a learning model carries a short vector from
// trip to trip: hBayesDM's `vector[4] ev`, read as ev[choice[t]], updated as
// ev[choice[t]] += ..., and passed to categorical_logit(beta * ev). As a
// container it costs, on every trip, a dynamic read and an in-place write
// whose old element the reverse sweep saves, a vector product, and a kernel
// call that saves its whole argument on the tape. This pass gives each of
// the K elements its own scalar SSA value instead, carried by the loop as K
// scalars, so that the reverse AD differentiates scalar ops only.
//
// The web. Starting from a carried slot of a For loop whose type is a real
// vector of static length K <= kSroaMaxLen, the pass collects every value of
// the loop body that holds a version of that container or a value computed
// from it elementwise: the body argument, the result of a single-element
// Insert into a member, the result of an If that yields a member, and the
// result of an elementwise Unary, Binary, Ternary, Select or Copy with a
// member operand. A value that an If yields into a member's position joins
// the web too when it is such an op (an Insert into the constant initial
// values, say). Each member becomes K scalars:
//
//   Insert(x, i, v)   x_k' = Select(i == k, v, x_k), or x_c' = v when i is a
//                     constant c;
//   Extract(x, i)     a chain of Selects over x_0 .. x_{K-1}, or x_c;
//   elementwise op    the same op on each element (a scalar operand is
//                     broadcast);
//   If result         K results, which each branch yields;
//   carried slot      K carried scalars, which the loop starts from the
//                     elements of its initial value and ends with.
//
// A single-outcome categorical_logit_lpmf (OP_CATEGORICAL) of a member
// becomes its value written out: the selected element minus the
// log_sum_exp Reduce of the K elements (the short form, which
// kShortLogSumExp covers). A cold If runs the kernel instead when an
// element is not finite or the outcome is outside 1..K; the kernel then
// raises Stan Math's error, word for word. Any other reader of a member
// (a Reduce, a kernel call, a print, a reader after the loop) gets a Concat
// of the K scalars, which computes what it computed before.
//
// The pass leaves the loop alone when a member escapes the forms above: a
// member that a nested loop carries, that is inserted whole into another
// container, or that the loop yields into another slot. It leaves it alone
// as well when scalars would not be cheaper: when the loop never reads the
// whole vector, or reads and writes its elements only at constant indexes.
//
// Indexes. An Extract or Insert checks its index, and Stan reports an index
// outside 1..K with the same out_of_range error. A Select chain cannot
// fail, so where the pass cannot prove the index in range it keeps the
// check: an Extract (kMayThrow, unread) of a constant vector of length K at
// the same index, at the same place, which raises the same error for the
// same index. The proof follows affine index arithmetic (affine_of) and an
// integer read from data, whose range the bound data gives.
//
// Numbers. The scalar ops compute the same values as the container ops,
// element for element, and their adjoints add the same terms. The inlined
// categorical_logit differs from the kernel's Eigen log_sum_exp in the last
// bits, as any reassociation may (the default tier).
#include <stanli/density_registry.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_passes.hpp>
#include "stanlir_passes_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

namespace {

using pass_detail::add_op;
using pass_detail::add_value;
using pass_detail::Affine;
using pass_detail::affine_of;
using pass_detail::analyze;
using pass_detail::const_scalar;
using pass_detail::FnInfo;
using pass_detail::ins_of;
using pass_detail::len;
using pass_detail::new_const;
using pass_detail::outs_of;
using pass_detail::Remap;
using pass_detail::set_ins;
using pass_detail::set_outs;
using pass_detail::value_facts;
using std::vector;

// The longest container that the pass replaces: a dynamic index costs a
// chain of K - 1 Selects, and kShortLogSumExp (8) is the longest log_sum_exp
// whose short form the inlined categorical_logit takes. The hBayesDM
// models of the corpus carry 2 to 4 elements.
constexpr int64_t kSroaMaxLen = kShortLogSumExp;

bool sroa_type(const Type& t) {
  return t.elem == Elem::F64 && t.rank == 1 && t.size() >= 1 &&
         t.size() <= kSroaMaxLen;
}

bool elementwise_kind(OpKind k) {
  return k == OpKind::Unary || k == OpKind::Binary || k == OpKind::Ternary ||
         k == OpKind::Select;
}

// The single-outcome categorical_logit_lpmf call whose logits are operand 1
// and whose value the inlined form gives: a propto call keeps its value
// only when the logits are autodiff values.
bool inline_categorical(const Module& m, const Op& op) {
  if (op.kind != OpKind::CallKernel ||
      (KernelCall)op.sub != KernelCall::Forward || op.n_in != 2 ||
      op.n_out != 1 || op.n_regions != 0 || (op.flags & kEffect))
    return false;
  const KernelSite& s = m.site(op.site_id());
  const uint8_t v = s.variant;
  if (s.opcode != OP_CATEGORICAL || !(v & kCategoricalLogit) ||
      !(v & kCategoricalScalarOutcome) || (v & kCategoricalRows))
    return false;
  if ((v & kCategoricalPropto) && !(v & kCategoricalArgAutodiff)) return false;
  const Type& y = m.type(m.in(op, 0));
  return y.elem == Elem::F64 && y.size() == 1 &&
         m.type(m.out(op, 0)).size() == 1;
}

bool index_bounds(const Module& m, const FnInfo& I, ValueId v, int64_t* lo,
                  int64_t* hi, int depth = 0);

// The range of the elements of a constant or of the bound data x, when they
// are all finite and within 1e9 of zero.
const ValueFacts* table_facts(const Module& m, const FnInfo& I, ValueId x) {
  const ValueFacts* f = value_facts(m, I, x);
  if (!f || !f->finite() || !(f->lo <= f->hi) || std::fabs(f->lo) > 1e9 ||
      std::fabs(f->hi) > 1e9)
    return nullptr;
  return f;
}

// [lo, hi] of the real value v: an element of a constant or of the bound
// data, or an integer that index_bounds bounds.
bool real_bounds(const Module& m, const FnInfo& I, ValueId v, double* lo,
                 double* hi, int depth) {
  if (depth > 8 || len(m, v) != 1) return false;
  const OpId d = I.def(v);
  if (d.valid()) {
    const Op op = m.op(d);
    if (op.kind == OpKind::Copy)
      return real_bounds(m, I, m.in(op, 0), lo, hi, depth + 1);
    if ((op.kind == OpKind::Extract || op.kind == OpKind::Gather) &&
        m.type(m.in(op, 0)).elem == Elem::F64) {
      const ValueFacts* f = table_facts(m, I, m.in(op, 0));
      if (!f) return false;
      *lo = f->lo;
      *hi = f->hi;
      return true;
    }
  }
  int64_t ilo = 0, ihi = 0;
  if (!index_bounds(m, I, v, &ilo, &ihi, depth + 1)) return false;
  *lo = (double)ilo;
  *hi = (double)ihi;
  return true;
}

// [lo, hi] of the integer index v: affine index arithmetic, or an integer
// that the program reads from a constant or the bound data, plus constants.
// A real value has bounds here only when it holds an integer (a ToF64 of
// one); a ToI32 of a real x truncates toward zero, to between trunc(lo) and
// trunc(hi) for x in [lo, hi], since trunc does not decrease.
bool index_bounds(const Module& m, const FnInfo& I, ValueId v, int64_t* lo,
                  int64_t* hi, int depth) {
  if (depth > 8 || len(m, v) != 1) return false;
  Affine a;
  if (m.type(v).elem == Elem::I32 && affine_of(m, I, v, &a)) {
    *lo = a.lo();
    *hi = a.hi();
    return true;
  }
  const OpId d = I.def(v);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  switch (op.kind) {
    case OpKind::Copy:
      return index_bounds(m, I, m.in(op, 0), lo, hi, depth + 1);
    case OpKind::CheckIndex:
      *lo = 1;
      *hi = (int64_t)op.aux;
      return op.aux >= 1;
    case OpKind::Cast: {
      const ValueId x = m.in(op, 0);
      if ((CastOp)op.sub == CastOp::ToF64)
        return m.type(x).elem == Elem::I32 &&
               index_bounds(m, I, x, lo, hi, depth + 1);
      if ((CastOp)op.sub != CastOp::ToI32) return false;
      if (m.type(x).elem == Elem::I32)
        return index_bounds(m, I, x, lo, hi, depth + 1);
      double xlo = 0.0, xhi = 0.0;
      if (!real_bounds(m, I, x, &xlo, &xhi, depth + 1) ||
          std::fabs(xlo) > 1e9 || std::fabs(xhi) > 1e9)
        return false;
      *lo = (int64_t)std::trunc(xlo);
      *hi = (int64_t)std::trunc(xhi);
      return true;
    }
    case OpKind::Binary: {
      const BinaryOp b = (BinaryOp)op.sub;
      double c = 0.0;
      if ((b != BinaryOp::IAdd && b != BinaryOp::ISub) ||
          !const_scalar(m, I, m.in(op, 1), &c) || c != std::trunc(c) ||
          std::fabs(c) > 1e9 ||
          !index_bounds(m, I, m.in(op, 0), lo, hi, depth + 1))
        return false;
      const int64_t k = b == BinaryOp::IAdd ? (int64_t)c : -(int64_t)c;
      *lo += k;
      *hi += k;
      return true;
    }
    case OpKind::Extract:
    case OpKind::Gather: {
      // Any element of an integer constant or of the bound integer data.
      if (m.type(m.in(op, 0)).elem != Elem::I32) return false;
      const ValueFacts* f = table_facts(m, I, m.in(op, 0));
      if (!f) return false;
      *lo = (int64_t)std::ceil(f->lo);
      *hi = (int64_t)std::floor(f->hi);
      return true;
    }
    default:
      return false;
  }
}

// The index i as x + off, with x an integer value: i itself, or i = x - c
// and i = x + c for a constant c. Two indexes of one data read then compare
// against the same constants, and CSE merges their tests.
struct IndexForm {
  ValueId x;
  int64_t off = 0;
};

IndexForm index_form(const Module& m, const FnInfo& I, ValueId i) {
  IndexForm f{i, 0};
  const OpId d = I.def(i);
  if (!d.valid()) return f;
  const Op op = m.op(d);
  double c = 0.0;
  if (op.kind == OpKind::Binary &&
      ((BinaryOp)op.sub == BinaryOp::ISub ||
       (BinaryOp)op.sub == BinaryOp::IAdd) &&
      const_scalar(m, I, m.in(op, 1), &c) && c == std::trunc(c) &&
      std::fabs(c) <= 1e9 && m.type(m.in(op, 0)).elem == Elem::I32) {
    f.x = m.in(op, 0);
    f.off = (BinaryOp)op.sub == BinaryOp::ISub ? -(int64_t)c : (int64_t)c;
  }
  return f;
}

// Whether a read or write at index i keeps the web a web. A constant index
// does. So does an index that the program reads (a trial's choice), but not
// one that steps with a loop's induction variable: a loop that sweeps the
// elements writes K - 1 Selects for each of them, where the vector it was
// costs one access, and unrolling such a loop is what makes its indexes
// constant.
bool web_index(const Module& m, const FnInfo& I, ValueId i) {
  if (len(m, i) != 1) return false;
  Affine a;
  return !(m.type(i).elem == Elem::I32 && affine_of(m, I, i, &a) &&
           a.iv != kNone);
}

// One carried slot of one For loop, and the web of values that replace it.
struct Web {
  OpId loop;
  int slot = 0;
  int64_t n = 0;  // K
  std::vector<uint8_t> member;
  int dynamic = 0;  // Extracts and Inserts at an index that is no constant
  int whole = 0;    // ops in the loop that read every element
  int concats = 0;  // ops in the loop that would require materializing a Concat
};

// Whether v is defined by an op that can join the web from its definition:
// a single-element Insert, an elementwise op or a Copy of length K, or an
// If result. `inside(r)` says whether region r belongs to the loop body.
template <class Inside>
bool joins_from_def(const Module& m, const FnInfo& I, ValueId v, int64_t n,
                    const Inside& inside) {
  const OpId d = I.def(v);
  if (!d.valid() || !inside(I.op_region[d.v])) return false;
  const Op op = m.op(d);
  if (!sroa_type(m.type(v)) || m.type(v).size() != n) return false;
  switch (op.kind) {
    case OpKind::Insert:
      return op.n_in == 3 && !(op.law & (kInsertRun | kInsertSaveOld)) &&
             len(m, m.in(op, 1)) == 1 && len(m, m.in(op, 2)) == 1 &&
             m.type(m.in(op, 0)).size() == n;
    case OpKind::Copy:
      return op.n_in == 1;
    case OpKind::If:
      return true;
    default:
      if (!elementwise_kind(op.kind) || op.n_out != 1) return false;
      for (int k = 0; k < op.n_in; ++k) {
        const int64_t l = len(m, m.in(op, k));
        if (l != 1 && l != n) return false;
      }
      return true;
  }
}

// Helper: true when op is Gather(member, const_i32_vec) with all indices
// statically in [0, n) and matching output length.
std::optional<vector<int64_t>> const_gather_picks(const Module& m,
                                                  const FnInfo& I, const Op& op,
                                                  int64_t n) {
  if (op.kind != OpKind::Gather || (op.law & kGatherRun) || op.sub != 0 ||
      op.n_in != 2 || op.n_out != 1)
    return std::nullopt;
  const ValueId idx = m.in(op, 1);
  const OpId id_op = I.def(idx);
  if (!id_op.valid() || m.op(id_op).kind != OpKind::Const ||
      m.type(idx).elem != Elem::I32)
    return std::nullopt;
  const Op cop = m.op(id_op);
  const int64_t gn = len(m, idx);
  if (gn <= 0 || len(m, m.out(op, 0)) != gn) return std::nullopt;
  vector<int64_t> picks;
  picks.reserve((size_t)gn);
  for (int64_t j = 0; j < gn; ++j) {
    const double dv = m.pool[cop.aux + (size_t)j];
    if (!std::isfinite(dv) || dv != std::trunc(dv) || dv < 0.0 ||
        dv >= (double)n)
      return std::nullopt;
    picks.push_back((int64_t)dv);
  }
  return picks;
}

// The web of slot `slot` of For loop `li`, or nothing when a member escapes.
std::optional<Web> find_web(const Module& m, const FnInfo& I, OpId li,
                            int slot) {
  const Op loop = m.op(li);
  const RegionId body = loop.region_id(0);
  const Region& br = m.region(body);
  const ValueId arg = br.args[(size_t)slot + 1];
  const Type& t = m.type(arg);
  if (!sroa_type(t)) return std::nullopt;
  Web w;
  w.loop = li;
  w.slot = slot;
  w.n = t.size();
  const auto inside = [&](RegionId r) { return I.within(r, body); };
  // A use in a region of the loop body that the rewrite walks: one nested
  // only in For, While and If ops (not in a CustomVjp's pullback).
  const auto walked = [&](RegionId r) {
    if (!inside(r) || I.in_pullback[r.v]) return false;
    for (; r != body; r = I.region_parent[r.v]) {
      const OpId owner = I.region_owner[r.v];
      if (!owner.valid() || !pass_detail::is_control(m.op(owner).kind))
        return false;
    }
    return true;
  };
  vector<ValueId> work;
  const auto add = [&](ValueId v) {
    if (v.v >= w.member.size()) w.member.resize(v.v + 1, 0);
    if (!w.member[v.v]) {
      w.member[v.v] = 1;
      work.push_back(v);
    }
  };
  const auto count_index = [&](ValueId i) {
    double c = 0.0;
    if (!const_scalar(m, I, i, &c)) ++w.dynamic;
  };
  add(arg);
  while (!work.empty()) {
    const ValueId v = work.back();
    work.pop_back();
    if (m.type(v).size() != w.n) return std::nullopt;
    for (const auto& [ui, k] : I.users[v.v]) {
      const Op u = m.op(ui);
      const RegionId ur = I.op_region[ui.v];
      if (!walked(ur)) return std::nullopt;
      switch (u.kind) {
        case OpKind::Insert:
          if (k != 0 || (u.law & (kInsertSaveOld | kInsertRun)) ||
              !joins_from_def(m, I, m.out(u, 0), w.n, inside) ||
              !web_index(m, I, m.in(u, 1)))
            return std::nullopt;
          count_index(m.in(u, 1));
          add(m.out(u, 0));
          break;
        case OpKind::Extract:
          // A single element; an Extract of several is a reader below.
          if (k == 0 && u.n_in == 2 && len(m, m.out(u, 0)) == 1 &&
              len(m, m.in(u, 1)) == 1) {
            if (!web_index(m, I, m.in(u, 1))) return std::nullopt;
            count_index(m.in(u, 1));
          }
          break;
        case OpKind::Copy:
          add(m.out(u, 0));
          break;
        case OpKind::Yield: {
          const OpId owner = I.region_owner[ur.v];
          if (ur == body) {
            if (k != slot) return std::nullopt;
            break;
          }
          if (!owner.valid() || m.op(owner).kind != OpKind::If)
            return std::nullopt;
          const Op iff = m.op(owner);
          add(m.out(iff, k));
          // The value that each other branch yields in this position joins
          // when its definition can; otherwise its elements are read.
          for (int b = 0; b < iff.n_regions; ++b) {
            const Region& rb = m.region(iff, b);
            const ValueId other = m.in(m.op(rb.ops.back()), k);
            if ((other.v >= w.member.size() || !w.member[other.v]) &&
                joins_from_def(m, I, other, w.n, inside))
              add(other);
          }
          break;
        }
        case OpKind::For:
        case OpKind::While:
        case OpKind::If:
          return std::nullopt;
        case OpKind::Gather:
          if (k == 0) {
            if (const auto picks = const_gather_picks(m, I, u, w.n)) {
              // Length-1 scalar Gather extracts one element directly with no
              // Concat; multi-element Gather materializes a Concat.
              if (!(picks->size() == 1 && m.type(m.out(u, 0)).rank == 0))
                ++w.concats;
              ++w.whole;
              break;
            }
          }
          if (u.n_regions != 0) return std::nullopt;
          ++w.whole;
          ++w.concats;
          break;
        case OpKind::CallKernel:
          if (k == 1 && inline_categorical(m, u)) {
            ++w.whole;
            break;
          }
          if (u.n_regions != 0) return std::nullopt;
          ++w.whole;
          ++w.concats;
          break;
        default:
          if (elementwise_kind(u.kind) &&
              joins_from_def(m, I, m.out(u, 0), w.n, inside) &&
              len(m, m.out(u, 0)) == w.n) {
            ++w.whole;
            add(m.out(u, 0));
            break;
          }
          if (u.n_regions != 0) return std::nullopt;
          // Any other reader gets a Concat of the elements.
          ++w.whole;
          ++w.concats;
          break;
      }
    }
  }
  // Scalars pay where the loop reads the whole vector (elementwise ops or
  // categorical_logit) and either indexes dynamically or needs zero in-loop
  // Concat materializations (constant-index element accesses, elementwise ops,
  // and length-1 constant-index Gathers). Loops with whole == 0 (pure element
  // reads/writes, e.g. phit_W[edge] or scalar-in-vector state) or constant-
  // index loops that still need Concat for CallKernel/multi-element Gather
  // stay as vectors to avoid Select/Concat churn.
  if (w.whole == 0) return std::nullopt;
  if (w.dynamic > 0 || w.concats == 0) return w;
  return std::nullopt;
}

#if defined(__GNUC__) || defined(__clang__)
#define STANLI_SROA_COLD __attribute__((noinline, cold))
#else
#define STANLI_SROA_COLD
#endif

// Compact op-emission wrapper shared by all SROA rewrites.
struct Emit {
  Module& m;
  vector<OpId>* out;

  ValueId op(OpKind k, uint16_t sub, const vector<ValueId>& ins, Type t,
             uint32_t aux = 0, uint8_t law = 0, uint8_t flags = 0) {
    const ValueId y = add_value(m, t);
    out->push_back(add_op(m, k, sub, ins, {y}, aux, law, flags));
    return y;
  }
  ValueId into(OpKind k, uint16_t sub, const vector<ValueId>& ins, ValueId dst,
               uint32_t aux = 0, uint8_t law = 0, uint8_t flags = 0) {
    out->push_back(add_op(m, k, sub, ins, {dst}, aux, law, flags));
    return dst;
  }
  ValueId cst(Elem e, double x) {
    const auto [oi, y] = new_const(m, Type::scalar(e), &x);
    out->push_back(oi);
    return y;
  }
  ValueId i32(int64_t x) { return cst(Elem::I32, (double)x); }
  ValueId f64(double x) { return cst(Elem::F64, x); }
  ValueId i1(bool x) { return cst(Elem::I1, x ? 1.0 : 0.0); }
  ValueId bin(BinaryOp b, ValueId a, ValueId c, Type t) {
    return op(OpKind::Binary, (uint16_t)b, {a, c}, t);
  }
  ValueId un(UnaryOp u, ValueId a, Type t) {
    return op(OpKind::Unary, (uint16_t)u, {a}, t);
  }
  ValueId cmp(CmpOp c, ValueId a, ValueId b) {
    return op(OpKind::Cmp, (uint16_t)c, {a, b}, Type::scalar(Elem::I1));
  }
  ValueId sel(ValueId cond, ValueId a, ValueId b, Type t) {
    return op(OpKind::Select, 0, {cond, a, b}, t);
  }
};

Type scalar_type(const Module& m, ValueId v) {
  Type t = Type::scalar(m.type(v).elem);
  t.flags = m.type(v).flags & kStaticVar;
  return t;
}

bool is_f64_vec(const Type& t) {
  return t.elem == Elem::F64 && t.rank == 1 && t.size() >= 1;
}

bool is_f64_scalar(const Type& t) {
  return t.elem == Elem::F64 && t.rank == 0 && t.size() == 1;
}

bool is_i32_int(double x) {
  return std::isfinite(x) && x == std::trunc(x) &&
         x >= (double)std::numeric_limits<int32_t>::min() &&
         x <= (double)std::numeric_limits<int32_t>::max();
}

bool is_plain_for(const Op& op) {
  return op.kind == OpKind::For && op.n_regions == 1 &&
         !(op.law & (kForReverse | kForBlock | kForChunkReduce));
}

bool is_lse_reduce(const Module& m, const Op& op) {
  return (op.kind == OpKind::Reduce &&
          (ReduceOp)op.sub == ReduceOp::LogSumExp && op.n_in == 1 &&
          op.n_out == 1) ||
         (op.kind == OpKind::CallKernel &&
          (KernelCall)op.sub == KernelCall::Forward && op.n_in == 1 &&
          op.n_out == 1 && op.n_regions == 0 && !(op.flags & kEffect) &&
          m.site(op.site_id()).opcode == OP_LOG_SUM_EXP);
}

bool is_plain_sum_reduce(const Op& op) {
  return op.kind == OpKind::Reduce && (ReduceOp)op.sub == ReduceOp::Sum &&
         op.law == 0 && op.n_in == 1 && op.n_out == 1 && op.n_regions == 0;
}

bool is_short_cumsum_call(const Module& m, const Op& op) {
  return op.kind == OpKind::CallKernel &&
         (KernelCall)op.sub == KernelCall::Forward && op.n_in == 1 &&
         op.n_out == 1 && op.n_regions == 0 &&
         !(op.flags & (kEffect | kKeepUnread)) &&
         m.site(op.site_id()).opcode == OP_CUMSUM &&
         m.site(op.site_id()).idata.size() != 3;
}

// Removes `slot` from a For loop's carried operands, results, and body args.
void erase_loop_slot(Module& m, OpId li, int slot) {
  vector<ValueId> ins = ins_of(m, m.op(li));
  ins.erase(ins.begin() + 2 + slot);
  set_ins(m, li, ins);
  vector<ValueId> outs = outs_of(m, m.op(li));
  outs.erase(outs.begin() + slot);
  set_outs(m, li, outs);
  vector<ValueId>& args = m.region(m.op(li).region_id(0)).args;
  args.erase(args.begin() + 1 + slot);
}

// Keeps the error of an index outside [0, n): an unread, checked Extract of a
// shared constant zero vector of length n at the same index.
void emit_guard_index(Module& m, const FnInfo& I, vector<OpId>& out,
                      vector<std::pair<int64_t, ValueId>>& guards,
                      vector<OpId>& guard_ops, int64_t n, ValueId idx) {
  int64_t lo = 0, hi = 0;
  if (index_bounds(m, I, idx, &lo, &hi) && lo >= 0 && hi < n) return;
  ValueId gv{};
  for (const auto& kv : guards) {
    if (kv.first == n) {
      gv = kv.second;
      break;
    }
  }
  if (!gv.valid()) {
    const vector<double> zeros((size_t)n, 0.0);
    const auto [ci, g] = new_const(m, Type::vec((int32_t)n), zeros.data());
    guard_ops.push_back(ci);
    guards.push_back({n, g});
    gv = g;
  }
  Emit E{m, &out};
  E.op(OpKind::Extract, 0, {gv, idx}, Type::scalar(), 0, 0,
       kMayThrow | kKeepUnread);
}

ValueId emit_index_is(Emit& E, const IndexForm& f, int64_t k) {
  const Elem e = E.m.type(f.x).elem;
  const ValueId c =
      e == Elem::I32 ? E.i32(k - f.off) : E.f64((double)(k - f.off));
  return E.cmp(CmpOp::Eq, f.x, c);
}

// Element f of scalars x[0..K-1]: x[K-1] unless f is one of 0..K-2. When `dst`
// is valid, writes the final Select directly into `dst` with propagated var
// flags.
ValueId emit_select_elem(Emit& E, const vector<ValueId>& x, const IndexForm& f,
                         ValueId dst = {}) {
  ValueId r = x.back();
  const Type dst_t = dst.valid() ? E.m.type(dst) : Type{};
  bool any_var = E.m.type(r).has(kStaticVar);
  for (int64_t k = (int64_t)x.size() - 2; k >= 0; --k) {
    const ValueId xk = x[(size_t)k];
    const ValueId eq = emit_index_is(E, f, k);
    any_var = any_var || E.m.type(xk).has(kStaticVar);
    if (!dst.valid()) {
      r = E.sel(eq, xk, r, scalar_type(E.m, xk));
      continue;
    }
    Type yt = Type::scalar(Elem::F64);
    yt.flags = any_var ? (dst_t.flags & kStaticVar) : 0;
    r = (k == 0) ? E.into(OpKind::Select, 0, {eq, xk, r}, dst)
                 : E.sel(eq, xk, r, yt);
  }
  return r;
}

// Left-to-right Add chain starting from +0.0 (bitwise identical to sum_grouped
// Plain, including signed-zero semantics).
void emit_sum_chain(Emit& E, const vector<ValueId>& xs, Type dst_t,
                    ValueId dst) {
  ValueId acc = E.f64(0.0);
  bool any_var = false;
  for (size_t k = 0; k < xs.size(); ++k) {
    any_var = any_var || E.m.type(xs[k]).has(kStaticVar);
    Type yt = Type::scalar(Elem::F64);
    yt.flags = any_var ? (dst_t.flags & kStaticVar) : 0;
    acc = (k + 1 == xs.size()) ? E.into(OpKind::Binary, (uint16_t)BinaryOp::Add,
                                        {acc, xs[k]}, dst)
                               : E.bin(BinaryOp::Add, acc, xs[k], yt);
  }
}

vector<ValueId> emit_scalar_elemwise(Emit& E, const Op& op,
                                     const vector<vector<ValueId>>& opnds,
                                     int64_t n, Type st) {
  vector<ValueId> e;
  e.reserve((size_t)n);
  for (int64_t k = 0; k < n; ++k) {
    vector<ValueId> ins;
    ins.reserve((size_t)op.n_in);
    for (int j = 0; j < op.n_in; ++j)
      ins.push_back(opnds[(size_t)j][(size_t)k]);
    e.push_back(E.op(op.kind, op.sub, ins, st, op.aux, op.law, op.flags));
  }
  return e;
}

vector<ValueId> emit_const_extracts(Emit& E, ValueId v, int64_t n) {
  vector<ValueId> e;
  e.reserve((size_t)n);
  const Type st = scalar_type(E.m, v);
  for (int64_t k = 0; k < n; ++k)
    e.push_back(E.op(OpKind::Extract, 0, {v, E.i32(k)}, st));
  return e;
}

// Inline scalar log_sum_exp(elems[0..K-1]) matching short_lse_row order with
// exact non-finite / all-(-Inf) safety. When `known_finite` is true, skips
// non-finite guards and emits branchless K==2.
STANLI_SROA_COLD ValueId emit_inline_short_lse(Module& m, vector<OpId>& out,
                                               const vector<ValueId>& elems,
                                               Type out_type,
                                               bool known_finite = false) {
  const int64_t K = (int64_t)elems.size();
  if (K == 1) return elems[0];
  Emit E{m, &out};
  Type st = Type::scalar(Elem::F64);
  st.flags = out_type.flags & kStaticVar;
  if (known_finite && K == 2) {
    const ValueId gt = E.cmp(CmpOp::Gt, elems[1], elems[0]);
    const ValueId mx = E.sel(gt, elems[1], elems[0], st);
    const ValueId mn = E.sel(gt, elems[0], elems[1], st);
    const ValueId lp =
        E.un(UnaryOp::Log1p,
             E.un(UnaryOp::Exp, E.bin(BinaryOp::Sub, mn, mx, st), st), st);
    return E.bin(BinaryOp::Add, mx, lp, st);
  }
  ValueId mx = elems[0];
  for (int64_t k = 1; k < K; ++k)
    mx =
        E.sel(E.cmp(CmpOp::Gt, elems[(size_t)k], mx), elems[(size_t)k], mx, st);
  ValueId zero{}, use_main{}, m_safe = mx;
  if (!known_finite) {
    zero = E.f64(0.0);
    const ValueId m_fin =
        E.cmp(CmpOp::Eq, E.bin(BinaryOp::Sub, mx, mx, Type::scalar()), zero);
    ValueId any_nan = E.i1(false);
    for (int64_t k = 0; k < K; ++k)
      any_nan = E.bin(BinaryOp::Or, any_nan,
                      E.cmp(CmpOp::Ne, elems[(size_t)k], elems[(size_t)k]),
                      Type::scalar(Elem::I1));
    use_main = E.bin(BinaryOp::Or, m_fin, any_nan, Type::scalar(Elem::I1));
    m_safe = E.sel(m_fin, mx, zero, st);
  }
  ValueId val_fin;
  if (K == 2) {
    val_fin = E.bin(BinaryOp::LogSumExp, E.sel(use_main, elems[0], zero, st),
                    E.sel(use_main, elems[1], zero, st), st);
  } else {
    ValueId sum;
    for (int64_t k = 0; k < K; ++k) {
      const ValueId d_raw = E.bin(BinaryOp::Sub, elems[(size_t)k], m_safe, st);
      const ValueId d = known_finite ? d_raw : E.sel(use_main, d_raw, zero, st);
      const ValueId e = E.un(UnaryOp::Exp, d, st);
      sum = k == 0 ? e : E.bin(BinaryOp::Add, sum, e, st);
    }
    val_fin = E.bin(BinaryOp::Add, m_safe, E.un(UnaryOp::Log, sum, st), st);
  }
  if (known_finite) return val_fin;
  const ValueId inf_sel =
      E.sel(E.cmp(CmpOp::Gt, mx, zero),
            E.f64(std::numeric_limits<double>::infinity()),
            E.f64(-std::numeric_limits<double>::infinity()), Type::scalar());
  return E.sel(use_main, val_fin, inf_sel, st);
}

class Rewrite {
 public:
  Rewrite(Module& m, const FnInfo& I, const Web& w, Remap& rm,
          vector<std::pair<int64_t, ValueId>>& guards)
      : m_(m), I_(I), w_(w), rm_(rm), guards_(guards), E_{m, nullptr} {}

  void run() {
    const OpId li = w_.loop;
    const Op loop = m_.op(li);
    const RegionId parent = I_.op_region[li.v];
    const RegionId body = loop.region_id(0);
    const int slot = w_.slot;
    const ValueId arg = m_.region(body).args[(size_t)slot + 1];
    const ValueId init = m_.in(loop, 2 + slot);
    const ValueId out = m_.out(loop, slot);

    vector<OpId> before;
    E_.out = &before;
    const vector<ValueId> init_k = elems(init);
    vector<ValueId> arg_k, out_k;
    for (int64_t k = 0; k < w_.n; ++k) {
      arg_k.push_back(add_value(m_, scalar_type(m_, arg)));
      out_k.push_back(add_value(m_, scalar_type(m_, out)));
    }
    set_sc(arg.v, arg_k);
    rewrite_region(body);

    vector<ValueId> ins = ins_of(m_, m_.op(li));
    ins.erase(ins.begin() + 2 + slot);
    ins.insert(ins.end(), init_k.begin(), init_k.end());
    set_ins(m_, li, ins);
    vector<ValueId> outs = outs_of(m_, m_.op(li));
    outs.erase(outs.begin() + slot);
    outs.insert(outs.end(), out_k.begin(), out_k.end());
    set_outs(m_, li, outs);
    vector<ValueId>& args = m_.region(body).args;
    args.erase(args.begin() + 1 + slot);
    args.insert(args.end(), arg_k.begin(), arg_k.end());

    vector<OpId> after;
    if (I_.n_uses(out) > 0) {
      E_.out = &after;
      rm_.set(out, concat(out_k, m_.type(out)));
    }
    vector<OpId>& pops = m_.region(parent).ops;
    const auto pos = std::find(pops.begin(), pops.end(), li) - pops.begin();
    pops.insert(pops.begin() + pos + 1, after.begin(), after.end());
    pops.insert(pops.begin() + pos, before.begin(), before.end());
  }

 private:
  void set_sc(uint32_t v, vector<ValueId> e) {
    if (v >= sc_.size()) sc_.resize(v + 1);
    sc_[v] = std::move(e);
  }
  ValueId concat(const vector<ValueId>& parts, Type t) {
    return E_.op(OpKind::Concat, 0, parts, t);
  }
  void guard_index(ValueId i) {
    emit_guard_index(m_, I_, *E_.out, guards_, guard_ops_, w_.n, i);
  }
  bool member(ValueId v) const {
    return v.v < w_.member.size() && w_.member[v.v] != 0;
  }

  // The K scalars of v: a member's own, a Concat's parts, a constant's
  // elements, or else K Extracts of constant index.
  vector<ValueId> elems(ValueId v) {
    v = rm_.get(v);
    if (v.v < sc_.size() && !sc_[v.v].empty()) return sc_[v.v];
    const int64_t n = len(m_, v);
    const OpId d = I_.def(v);
    if (d.valid() && d.v < I_.op_region.size()) {
      const Op op = m_.op(d);
      if (op.kind == OpKind::Concat && op.n_in == n) {
        bool scalars = true;
        for (int k = 0; k < op.n_in; ++k)
          scalars = scalars && len(m_, m_.in(op, k)) == 1;
        if (scalars) return ins_of(m_, op);
      }
      if (op.kind == OpKind::Const) {
        vector<ValueId> e;
        const Type st = scalar_type(m_, v);
        for (int64_t k = 0; k < n; ++k) {
          const double x = m_.pool[op.aux + (size_t)k];
          const auto [ci, y] = new_const(m_, st, &x);
          E_.out->push_back(ci);
          e.push_back(y);
        }
        return e;
      }
    }
    return emit_const_extracts(E_, v, n);
  }

  void rewrite_region(RegionId r) {
    const vector<OpId> old = m_.region(r).ops;
    vector<OpId> out;
    vector<OpId>* saved = E_.out;
    E_.out = &out;
    for (OpId oi : old) rewrite_op(oi, r);
    E_.out = saved;
    m_.region(r).ops = std::move(out);
  }

  void rewrite_op(OpId oi, RegionId r) {
    const Op op = m_.op(oi);
    switch (op.kind) {
      case OpKind::Insert:
        if (member(m_.out(op, 0))) {
          const ValueId i = m_.in(op, 1), v = m_.in(op, 2);
          vector<ValueId> x = elems(m_.in(op, 0));
          double c = 0.0;
          guard_index(i);
          if (const_scalar(m_, I_, i, &c)) {
            const int64_t k = (int64_t)c;
            if (k >= 0 && k < w_.n) x[(size_t)k] = v;
          } else {
            const IndexForm f = index_form(m_, I_, i);
            for (int64_t k = 0; k < w_.n; ++k)
              x[(size_t)k] = E_.sel(emit_index_is(E_, f, k), v, x[(size_t)k],
                                    scalar_type(m_, x[(size_t)k]));
          }
          set_sc(m_.out(op, 0).v, std::move(x));
          return;
        }
        break;
      case OpKind::Extract:
        if (member(m_.in(op, 0)) && op.n_in == 2 &&
            len(m_, m_.out(op, 0)) == 1 && len(m_, m_.in(op, 1)) == 1) {
          const ValueId i = m_.in(op, 1);
          const vector<ValueId> x = elems(m_.in(op, 0));
          guard_index(i);
          double c = 0.0;
          const ValueId y =
              (const_scalar(m_, I_, i, &c) && c >= 0 && c < (double)w_.n)
                  ? x[(size_t)c]
                  : emit_select_elem(E_, x, index_form(m_, I_, i));
          rm_.set(m_.out(op, 0), y);
          return;
        }
        break;
      case OpKind::Copy:
        if (member(m_.out(op, 0))) {
          set_sc(m_.out(op, 0).v, elems(m_.in(op, 0)));
          return;
        }
        break;
      case OpKind::If:
        rewrite_if(oi);
        return;
      case OpKind::For:
      case OpKind::While:
        for (int k = 0; k < op.n_regions; ++k) rewrite_region(op.region_id(k));
        E_.out->push_back(oi);
        return;
      case OpKind::Yield:
        rewrite_yield(oi, r);
        return;
      case OpKind::Gather:
        if (member(m_.in(op, 0))) {
          if (const auto picks = const_gather_picks(m_, I_, op, w_.n)) {
            const vector<ValueId> x = elems(m_.in(op, 0));
            const ValueId out_v = m_.out(op, 0);
            if (picks->size() == 1 && m_.type(out_v).rank == 0) {
              rm_.set(out_v, x[(size_t)(*picks)[0]]);
              return;
            }
            vector<ValueId> parts;
            parts.reserve(picks->size());
            for (int64_t p : *picks) parts.push_back(x[(size_t)p]);
            rm_.set(out_v, concat(parts, m_.type(out_v)));
            return;
          }
        }
        break;
      case OpKind::CallKernel:
        if (member(m_.in(op, 1)) && inline_categorical(m_, op)) {
          rm_.set(m_.out(op, 0), categorical(oi));
          return;
        }
        break;
      default:
        if (elementwise_kind(op.kind) && op.n_out == 1 &&
            member(m_.out(op, 0))) {
          const ValueId y = m_.out(op, 0);
          vector<vector<ValueId>> opnd;
          for (int j = 0; j < op.n_in; ++j) {
            const ValueId v = m_.in(op, j);
            opnd.push_back(member(v) ||
                                   (len(m_, v) == w_.n && m_.type(v).rank > 0)
                               ? elems(v)
                               : vector<ValueId>((size_t)w_.n, v));
          }
          set_sc(y.v,
                 emit_scalar_elemwise(E_, op, opnd, w_.n, scalar_type(m_, y)));
          return;
        }
        break;
    }
    vector<ValueId> ins = ins_of(m_, op);
    bool changed = false;
    for (ValueId& v : ins)
      if (member(v)) {
        v = concat(elems(v), m_.type(v));
        changed = true;
      }
    if (changed) set_ins(m_, oi, ins);
    E_.out->push_back(oi);
  }

  void rewrite_if(OpId oi) {
    const Op op = m_.op(oi);
    vector<int> pos;
    for (int k = 0; k < op.n_out; ++k)
      if (member(m_.out(op, k))) pos.push_back(k);
    vector<ValueId> outs = outs_of(m_, op);
    vector<ValueId> added;
    for (int k : pos) {
      vector<ValueId> e;
      for (int64_t j = 0; j < w_.n; ++j)
        e.push_back(add_value(m_, scalar_type(m_, m_.out(op, k))));
      set_sc(m_.out(op, k).v, e);
      added.insert(added.end(), e.begin(), e.end());
    }
    if (oi.v >= if_pos_.size()) if_pos_.resize(oi.v + 1);
    if_pos_[oi.v] = pos;
    for (int b = 0; b < op.n_regions; ++b) rewrite_region(op.region_id(b));
    for (auto it = pos.rbegin(); it != pos.rend(); ++it)
      outs.erase(outs.begin() + *it);
    outs.insert(outs.end(), added.begin(), added.end());
    if (!pos.empty()) set_outs(m_, oi, outs);
    E_.out->push_back(oi);
  }

  void rewrite_yield(OpId oi, RegionId r) {
    const Op op = m_.op(oi);
    vector<int> pos;
    const OpId owner = I_.region_owner[r.v];
    if (owner == w_.loop)
      pos.push_back(w_.slot);
    else if (owner.v < if_pos_.size() && !if_pos_[owner.v].empty())
      pos = if_pos_[owner.v];
    vector<ValueId> ins = ins_of(m_, op);
    vector<ValueId> added;
    for (int k : pos) {
      const vector<ValueId> e = elems(ins[(size_t)k]);
      added.insert(added.end(), e.begin(), e.end());
    }
    for (auto it = pos.rbegin(); it != pos.rend(); ++it)
      ins.erase(ins.begin() + *it);
    ins.insert(ins.end(), added.begin(), added.end());
    for (ValueId& v : ins)
      if (member(v)) v = concat(elems(v), m_.type(v));
    if (!pos.empty() || ins != ins_of(m_, op)) set_ins(m_, oi, ins);
    E_.out->push_back(oi);
  }

  // categorical_logit_lpmf(y | x) of a member x: x[y] - log_sum_exp(x), after
  // a cold If that runs the kernel when the kernel would reject.
  ValueId categorical(OpId oi) {
    const Op op = m_.op(oi);
    const ValueId y = m_.in(op, 0), xv = m_.in(op, 1);
    const vector<ValueId> x = elems(xv);
    const int64_t n = w_.n;
    ValueId nonfinite_sum;
    for (int64_t k = 0; k < n; ++k) {
      const ValueId d =
          E_.bin(BinaryOp::Sub, x[(size_t)k], x[(size_t)k], Type::scalar());
      nonfinite_sum =
          k == 0 ? d : E_.bin(BinaryOp::Add, nonfinite_sum, d, Type::scalar());
    }
    ValueId bad = E_.cmp(CmpOp::Ne, nonfinite_sum, E_.f64(0.0));
    ValueId yi = y;
    if (const OpId d = I_.def(y); d.valid()) {
      const Op c = m_.op(d);
      if (c.kind == OpKind::Cast && (CastOp)c.sub == CastOp::ToF64 &&
          m_.type(m_.in(c, 0)).elem == Elem::I32)
        yi = m_.in(c, 0);
    }
    int64_t lo = 0, hi = 0;
    if (!(index_bounds(m_, I_, y, &lo, &hi) && lo >= 1 && hi <= n)) {
      bad = E_.bin(BinaryOp::Or, bad, E_.cmp(CmpOp::Lt, y, E_.f64(1.0)),
                   Type::scalar(Elem::I1));
      bad = E_.bin(BinaryOp::Or, bad, E_.cmp(CmpOp::Gt, y, E_.f64((double)n)),
                   Type::scalar(Elem::I1));
    }
    uint32_t cold_sid =
        op.aux < cold_sites_.size() ? cold_sites_[op.aux] : UINT32_MAX;
    if (cold_sid == UINT32_MAX) {
      KernelSite s = m_.site(op.site_id());
      s.backward = nullptr;
      s.adjoint_mask = 0;
      m_.sites.push_back(std::move(s));
      cold_sid = (uint32_t)m_.sites.size() - 1;
      if (op.aux >= cold_sites_.size())
        cold_sites_.resize(op.aux + 1, UINT32_MAX);
      cold_sites_[op.aux] = cold_sid;
    }
    const RegionId rt{(uint32_t)m_.regions.size()};
    m_.regions.emplace_back();
    m_.regions.emplace_back();
    const RegionId re{rt.v + 1};
    {
      vector<OpId> cold;
      vector<OpId>* saved = E_.out;
      E_.out = &cold;
      const ValueId c = concat(x, m_.type(xv));
      E_.op(OpKind::CallKernel, op.sub, {y, c}, m_.type(m_.out(op, 0)),
            cold_sid, op.law, op.flags | kMayThrow);
      cold.push_back(add_op(m_, OpKind::Yield, 0, {}, {}));
      E_.out = saved;
      m_.region(rt).ops = std::move(cold);
      m_.region(re).ops = {add_op(m_, OpKind::Yield, 0, {}, {})};
    }
    const OpId guard = add_op(m_, OpKind::If, 0, {bad}, {});
    m_.set_op_region(guard, rt, 2);
    E_.out->push_back(guard);
    const ValueId sel = emit_select_elem(E_, x, IndexForm{yi, -1});
    const Type out_t = scalar_type(m_, m_.out(op, 0));
    const ValueId lse =
        emit_inline_short_lse(m_, *E_.out, x, out_t, /*known_finite=*/true);
    return E_.bin(BinaryOp::Sub, sel, lse, out_t);
  }

 public:
  vector<OpId> guard_ops_;

 private:
  Module& m_;
  const FnInfo& I_;
  const Web& w_;
  Remap& rm_;
  vector<std::pair<int64_t, ValueId>>& guards_;
  Emit E_;
  vector<vector<ValueId>> sc_;
  vector<vector<int>> if_pos_;
  vector<uint32_t> cold_sites_;
};

bool matches_inner_iv(const Module& m, const FnInfo& I, ValueId idx,
                      ValueId k_iv, int64_t base_lo) {
  if (base_lo == 0 && idx == k_iv) return true;
  if (base_lo != 1) return false;
  const OpId d = I.def(idx);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  double c = 0.0;
  return op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::ISub &&
         m.in(op, 0) == k_iv && const_scalar(m, I, m.in(op, 1), &c) && c == 1.0;
}

bool local_inner_body_ok(const Module& m, RegionId r, int depth = 0) {
  if (depth > 8) return false;
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (pass_detail::is_loop(op.kind) || op.kind == OpKind::Print ||
        op.kind == OpKind::Rng || op.kind == OpKind::FatalError ||
        op.kind == OpKind::CallKernel || op.kind == OpKind::TargetAdd)
      return false;
    if (op.kind == OpKind::If) {
      for (int k = 0; k < op.n_regions; ++k)
        if (!local_inner_body_ok(m, op.region_id(k), depth + 1)) return false;
      continue;
    }
    for (int k = 0; k < op.n_out; ++k)
      if (m.type(m.out(op, k)).size() != 1 && op.kind != OpKind::Insert)
        return false;
  }
  return true;
}

struct LocalShortLseMatch {
  OpId outer;
  OpId inner;
  int64_t lo = 0;
  int64_t hi = 0;
  int64_t K = 0;
  vector<std::pair<OpId, int>> drop_chain;
  vector<uint32_t> web;
};

// Follows an unused carried slot upward through plain enclosing For loops to
// a dead result so HMM-style forward loops can drop the overwritten buffer.
vector<std::pair<OpId, int>> find_dead_drop_chain(const Module& m,
                                                  const FnInfo& I,
                                                  OpId cur_loop, int cur_slot) {
  vector<std::pair<OpId, int>> chain;
  for (int depth = 0; depth < 16; ++depth) {
    chain.push_back({cur_loop, cur_slot});
    const ValueId out = m.out(m.op(cur_loop), cur_slot);
    if (I.n_uses(out) == 0) return chain;
    if (I.users[out.v].size() != 1) return {};
    const auto [ui, uk] = I.users[out.v][0];
    const RegionId ur = I.op_region[ui.v];
    if (m.op(ui).kind != OpKind::Yield || !ur.valid() || I.in_pullback[ur.v])
      return {};
    const OpId enc_oi = I.region_owner[ur.v];
    if (!enc_oi.valid() || enc_oi == cur_loop) return {};
    const Op enc = m.op(enc_oi);
    const Region& ebr = m.region(ur);
    if (!is_plain_for(enc) || ebr.ops.empty() || ebr.ops.back() != ui ||
        ebr.args.size() != (size_t)enc.n_out + 1 || enc.n_in != enc.n_out + 2 ||
        uk < 0 || uk >= enc.n_out || I.op_region[cur_loop.v] != ur)
      return {};
    const ValueId enc_arg = ebr.args[(size_t)uk + 1];
    if (I.users[enc_arg.v].size() != 1) return {};
    const auto [ai, ak] = I.users[enc_arg.v][0];
    if (ai != cur_loop || ak != 2 + cur_slot) return {};
    cur_loop = enc_oi;
    cur_slot = uk;
  }
  return {};
}

std::optional<LocalShortLseMatch> find_local_short_lse(const Module& m,
                                                       const FnInfo& I,
                                                       int64_t min_k) {
  vector<uint8_t> seen_mark(m.types.size(), 0);
  vector<uint32_t> seen_list;
  vector<uint8_t> web_set(m.types.size(), 0);
  vector<uint32_t> web_touched;
  auto clear_marks = [](vector<uint8_t>& marks, vector<uint32_t>& touched) {
    for (uint32_t id : touched) marks[id] = 0;
    touched.clear();
  };
  for (OpId outer_oi : I.ops) {
    const Op outer = m.op(outer_oi);
    if (!is_plain_for(outer) || I.in_pullback[I.op_region[outer_oi.v].v])
      continue;
    const RegionId outer_body = outer.region_id(0);
    const Region& obr = m.region(outer_body);
    if (obr.ops.empty() || m.op(obr.ops.back()).kind != OpKind::Yield) continue;
    for (OpId inner_oi : obr.ops) {
      const Op inner = m.op(inner_oi);
      if (inner.kind != OpKind::For || inner.n_regions != 1 ||
          inner.n_out != 1 || inner.n_in != 3 || inner.law != 0)
        continue;
      double dlo = 0.0, dhi = 0.0;
      if (!const_scalar(m, I, m.in(inner, 0), &dlo) ||
          !const_scalar(m, I, m.in(inner, 1), &dhi) || dlo != std::trunc(dlo) ||
          dhi != std::trunc(dhi))
        continue;
      const int64_t lo = (int64_t)dlo, hi = (int64_t)dhi, K = hi - lo + 1;
      constexpr int64_t kMaxLen = 64, kMaxUnrollOps = 1024;
      const Type& vt = m.type(m.out(inner, 0));
      if ((lo != 0 && lo != 1) || K < min_k || K > kMaxLen || !is_f64_vec(vt) ||
          vt.size() != K)
        continue;
      const RegionId inner_body = inner.region_id(0);
      const Region& ibr = m.region(inner_body);
      if (ibr.args.size() != 2 || ibr.ops.size() < 2 || ibr.ops.size() > 64 ||
          (K > kShortLogSumExp && K * (int64_t)ibr.ops.size() > kMaxUnrollOps))
        continue;
      // For K > kShortLogSumExp, skip LDA-style loops with dynamic outer-
      // dependent gathers feeding Log (vectorized gather+reduce wins there).
      if (K > kShortLogSumExp) {
        const ValueId outer_iv = obr.args.empty() ? ValueId{} : obr.args[0];
        bool skip = false;
        for (OpId boi : ibr.ops) {
          const Op bop = m.op(boi);
          if (bop.kind != OpKind::Unary || (UnaryOp)bop.sub != UnaryOp::Log ||
              bop.n_in != 1)
            continue;
          const OpId ed = I.def(m.in(bop, 0));
          if (!ed.valid() || m.op(ed).kind != OpKind::Extract ||
              m.op(ed).n_in != 2)
            continue;
          const ValueId idx = m.in(m.op(ed), 1);
          const RegionId ir = I.def_region[idx.v];
          if (idx != outer_iv &&
              (!ir.valid() || (ir != outer_body && ir != inner_body)))
            continue;
          clear_marks(seen_mark, seen_list);
          vector<ValueId> work{idx};
          while (!work.empty() && !skip) {
            const ValueId cur = work.back();
            work.pop_back();
            if (seen_mark[cur.v]) continue;
            seen_mark[cur.v] = 1;
            seen_list.push_back(cur.v);
            if (cur == outer_iv) {
              skip = true;
              break;
            }
            const OpId cd = I.def(cur);
            if (!cd.valid()) continue;
            const RegionId cdr = I.op_region[cd.v];
            if (cdr != outer_body && cdr != inner_body) continue;
            const Op cop = m.op(cd);
            for (int j = 0; j < cop.n_in; ++j) work.push_back(m.in(cop, j));
          }
          if (skip) break;
        }
        if (skip) continue;
      }
      const Op yop = m.op(ibr.ops.back());
      if (yop.kind != OpKind::Yield || yop.n_in != 1) continue;
      const ValueId k_iv = ibr.args[0], cur_vec = ibr.args[1];
      const OpId res_def = I.def(m.in(yop, 0));
      if (!res_def.valid() || I.op_region[res_def.v] != inner_body) continue;
      const Op ins_op = m.op(res_def);
      if (ins_op.kind != OpKind::Insert || ins_op.n_in != 3 ||
          (ins_op.law & (kInsertRun | kInsertSaveOld)) ||
          m.in(ins_op, 0) != cur_vec ||
          !matches_inner_iv(m, I, m.in(ins_op, 1), k_iv, lo) ||
          len(m, m.in(ins_op, 2)) != 1 || I.users[cur_vec.v].size() != 1 ||
          !local_inner_body_ok(m, inner_body))
        continue;

      vector<std::pair<OpId, int>> drop_chain;
      int drop_slot = -1;
      const ValueId init_v = m.in(inner, 2);
      if (outer.n_in == outer.n_out + 2 &&
          obr.args.size() == (size_t)outer.n_out + 1) {
        for (int s = 0; s < outer.n_out; ++s) {
          if (obr.args[(size_t)s + 1] == init_v &&
              I.users[init_v.v].size() == 1) {
            auto cand = find_dead_drop_chain(m, I, outer_oi, s);
            if (!cand.empty()) {
              drop_slot = s;
              drop_chain = std::move(cand);
              break;
            }
          }
        }
      }

      clear_marks(web_set, web_touched);
      vector<uint32_t> web_ord;
      const ValueId inner_out = m.out(inner, 0);
      vector<ValueId> work{inner_out};
      web_set[inner_out.v] = 1;
      web_touched.push_back(inner_out.v);
      bool ok = true;
      int lse_users = 0;
      auto push_web = [&](ValueId ov) {
        if (!web_set[ov.v]) {
          web_set[ov.v] = 1;
          web_touched.push_back(ov.v);
          web_ord.push_back(ov.v);
          work.push_back(ov);
        }
      };
      while (!work.empty() && ok) {
        const ValueId v = work.back();
        work.pop_back();
        for (const auto& [ui, k] : I.users[v.v]) {
          if (I.op_region[ui.v] != outer_body) {
            ok = false;
            break;
          }
          const Op u = m.op(ui);
          if (is_lse_reduce(m, u)) {
            ++lse_users;
            continue;
          }
          if (u.kind == OpKind::Yield && drop_slot >= 0 && k == drop_slot)
            continue;
          if (u.kind == OpKind::Copy && u.n_in == 1 && u.n_out == 1 &&
              len(m, m.out(u, 0)) == K) {
            push_web(m.out(u, 0));
            continue;
          }
          if (elementwise_kind(u.kind) && u.n_out == 1 &&
              len(m, m.out(u, 0)) == K) {
            for (int j = 0; j < u.n_in && ok; ++j) {
              const int64_t l = len(m, m.in(u, j));
              if (l != 1 && l != K) ok = false;
              if (l == K && !web_set[m.in(u, j).v] &&
                  I.def_region[m.in(u, j).v] == outer_body)
                ok = false;
            }
            if (!ok) break;
            push_web(m.out(u, 0));
            continue;
          }
          ok = false;
          break;
        }
      }
      if (!ok || lse_users == 0) continue;
      if (drop_slot >= 0) {
        const ValueId yv = m.in(m.op(obr.ops.back()), drop_slot);
        if (!web_set[yv.v] && yv != init_v) {
          drop_slot = -1;
          drop_chain.clear();
        }
      }
      return LocalShortLseMatch{
          outer_oi,          inner_oi, lo, hi, K, std::move(drop_chain),
          std::move(web_ord)};
    }
  }
  return std::nullopt;
}

int hoist_simplex_log_extracts(Module& m, uint32_t fn_idx,
                               const vector<uint8_t>& rewritten_outers) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
  const FnInfo I_act = analyze(m, fn_idx, /*activity=*/true);
  Remap log_rm;
  int hoisted_loops = 0;
  for (OpId li : I.ops) {
    if (li.v >= rewritten_outers.size() || !rewritten_outers[li.v]) continue;
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For || loop.n_regions != 1 ||
        (loop.law & kForReverse) || loop.n_out != 0)
      continue;
    const RegionId body = loop.region_id(0);
    const RegionId parent = I.op_region[li.v];
    // Hoist loop-invariant constant-index Extracts before LICM so dependent
    // ops hoist too and reverse AD uses scalar shadow cells (AdjAccum::Whole).
    vector<OpId> hoisted, kept;
    for (OpId boi : m.region(body).ops) {
      const Op bop = m.op(boi);
      double c = 0.0;
      if (bop.kind == OpKind::Extract && bop.n_in == 2 && bop.n_out == 1 &&
          !(bop.flags & kMayThrow) && len(m, m.out(bop, 0)) == 1 &&
          len(m, m.in(bop, 1)) == 1 && const_scalar(m, I, m.in(bop, 1), &c) &&
          c == std::trunc(c) && c >= 0 && c < (double)len(m, m.in(bop, 0)) &&
          I.def_region[m.in(bop, 0).v].valid() &&
          !I.within(I.def_region[m.in(bop, 0).v], body)) {
        const ValueId idx = m.in(bop, 1);
        if (!I.def_region[idx.v].valid() ||
            I.within(I.def_region[idx.v], body)) {
          const auto [ci, cv] = new_const(m, m.type(idx), &c);
          hoisted.push_back(ci);
          set_ins(m, boi, {m.in(bop, 0), cv});
        }
        hoisted.push_back(boi);
      } else {
        kept.push_back(boi);
      }
    }
    if (!hoisted.empty()) {
      m.region(body).ops = std::move(kept);
      vector<OpId>& pops = m.region(parent).ops;
      pops.insert(std::find(pops.begin(), pops.end(), li), hoisted.begin(),
                  hoisted.end());
    }
    // Hoist Unary(Log, Extract(simplex_base, idx)) via a pure-data used-mask
    // pre-loop (or direct Log when static coverage proves every lane visited).
    int64_t llo = 0, lhi = -1;
    const int64_t trips =
        pass_detail::for_bounds(m, I, loop, &llo, &lhi) && lhi >= llo
            ? (lhi - llo + 1)
            : -1;
    // Copy ops by value: m.regions.emplace_back() below can reallocate.
    const vector<OpId> bops = m.region(body).ops;
    bool straight = trips > 0 && !m.region(body).args.empty();
    for (OpId boi : bops) {
      const OpKind k = m.op(boi).kind;
      if (pass_detail::is_loop(k) || k == OpKind::If || k == OpKind::Reject ||
          k == OpKind::FatalError || k == OpKind::Print || k == OpKind::Rng) {
        straight = false;
        break;
      }
    }
    if (!straight) continue;
    const ValueId body_iv = m.region(body).args[0];

    auto is_simplex = [&](ValueId base) {
      const OpId d = I.def(base);
      return d.valid() && m.op(d).kind == OpKind::CallKernel &&
             (KernelCall)m.op(d).sub == KernelCall::Forward &&
             m.site(m.op(d).site_id()).opcode == OP_CONSTRAIN_SIMPLEX;
    };
    auto is_const_i32_vec = [&](ValueId cvec) {
      const OpId d = I.def(cvec);
      if (!d.valid() || m.op(d).kind != OpKind::Const) return false;
      const Op dop = m.op(d);
      for (int64_t i = 0, n = len(m, cvec); i < n; ++i)
        if (!is_i32_int(m.pool[dop.aux + (size_t)i])) return false;
      return true;
    };
    auto slice_ok = [&](ValueId root, vector<uint8_t>& need,
                        vector<uint32_t>& need_list) {
      vector<ValueId> work{root};
      while (!work.empty()) {
        const ValueId v = work.back();
        work.pop_back();
        if (v == body_iv) continue;
        const RegionId dr = I.def_region[v.v];
        if (!dr.valid() || !I.within(dr, body)) {
          if (I_act.act(v)) return false;
          continue;
        }
        if (dr != body || I_act.act(v)) return false;
        const OpId doi = I.def(v);
        if (!doi.valid()) return false;
        if (need[doi.v]) continue;
        need[doi.v] = 1;
        need_list.push_back(doi.v);
        const Op dop = m.op(doi);
        if (dop.n_out != 1 || dop.n_regions != 0) return false;
        if (dop.kind != OpKind::CheckIndex &&
            (dop.flags & (kEffect | kMayThrow))) {
          const OpId ex = (dop.kind == OpKind::Cast &&
                           (CastOp)dop.sub == CastOp::ToI32 && dop.n_in == 1)
                              ? I.def(m.in(dop, 0))
                              : OpId{};
          if (!ex.valid() || m.op(ex).kind != OpKind::Extract ||
              !is_const_i32_vec(m.in(m.op(ex), 0)))
            return false;
        }
        switch (dop.kind) {
          case OpKind::Const:
          case OpKind::Binary:
          case OpKind::Unary:
          case OpKind::Cmp:
          case OpKind::Select:
          case OpKind::Cast:
          case OpKind::Extract:
          case OpKind::CheckIndex:
            break;
          default:
            return false;
        }
        for (int k = 0; k < dop.n_in; ++k) work.push_back(m.in(dop, k));
      }
      return true;
    };
    auto eval_const_idx = [&](auto&& self, ValueId v, int64_t t,
                              int64_t* out) -> bool {
      if (v == body_iv) {
        *out = t;
        return true;
      }
      double cs = 0.0;
      if (const_scalar(m, I, v, &cs)) {
        if (!is_i32_int(cs)) return false;
        *out = (int64_t)cs;
        return true;
      }
      const OpId doi = I.def(v);
      if (!doi.valid() || I.def_region[v.v] != body) return false;
      const Op dop = m.op(doi);
      if (dop.kind == OpKind::CheckIndex && dop.n_in == 1) {
        int64_t x = 0;
        if (!self(self, m.in(dop, 0), t, &x) ||
            (dop.aux > 0 && (x < 1 || x > (int64_t)dop.aux)))
          return false;
        *out = x;
        return true;
      }
      if (dop.kind == OpKind::Cast && (CastOp)dop.sub == CastOp::ToI32 &&
          dop.n_in == 1)
        return self(self, m.in(dop, 0), t, out);
      if (dop.kind == OpKind::Extract && dop.n_in == 2) {
        const ValueId arr = m.in(dop, 0);
        const OpId ad = I.def(arr);
        int64_t ai = 0;
        if (!ad.valid() || m.op(ad).kind != OpKind::Const ||
            !self(self, m.in(dop, 1), t, &ai) || ai < 0 || ai >= len(m, arr))
          return false;
        const double x = m.pool[m.op(ad).aux + (size_t)ai];
        if (!is_i32_int(x)) return false;
        *out = (int64_t)x;
        return true;
      }
      if (dop.kind == OpKind::Binary && dop.n_in == 2) {
        int64_t a = 0, b = 0;
        if (!self(self, m.in(dop, 0), t, &a) ||
            !self(self, m.in(dop, 1), t, &b))
          return false;
        switch ((BinaryOp)dop.sub) {
          case BinaryOp::IAdd:
            *out = a + b;
            return true;
          case BinaryOp::ISub:
            *out = a - b;
            return true;
          case BinaryOp::IMul:
            *out = a * b;
            return true;
          default:
            return false;
        }
      }
      return false;
    };

    vector<std::pair<OpId, size_t>> body_ext(m.types.size());
    for (size_t bi = 0; bi < bops.size(); ++bi) {
      const Op bop = m.op(bops[bi]);
      if (bop.kind == OpKind::Extract && bop.n_in == 2 && bop.n_out == 1)
        body_ext[m.out(bop, 0).v] = {bops[bi], bi};
    }
    struct HoistSite {
      size_t log_bi, ext_bi;
      OpId ext_oi;
      ValueId base, idx, log_out, ext_out;
      uint32_t ext_aux;
      uint8_t ext_law, ext_flags;
    };
    vector<HoistSite> sites;
    vector<ValueId> base_order;
    vector<size_t> base_slot(m.types.size(), ~size_t{0});
    vector<uint8_t> slice_ops(m.num_ops(), 0), local_need(m.num_ops(), 0);
    vector<uint32_t> local_need_list;
    for (size_t bi = 0; bi < bops.size(); ++bi) {
      const Op bop = m.op(bops[bi]);
      if (bop.kind != OpKind::Unary || (UnaryOp)bop.sub != UnaryOp::Log ||
          bop.n_in != 1 || bop.n_out != 1 || (bop.flags & kMayThrow) ||
          len(m, m.out(bop, 0)) != 1)
        continue;
      const ValueId ev = m.in(bop, 0);
      if (ev.v >= body_ext.size() || !body_ext[ev.v].first.valid()) continue;
      const auto [ext_oi, ext_bi] = body_ext[ev.v];
      const Op eop = m.op(ext_oi);
      const ValueId base = m.in(eop, 0), idx = m.in(eop, 1);
      const int64_t blen = len(m, base);
      if (blen <= 1 || !is_simplex(base) || trips < blen * 2 ||
          !I.def_region[base.v].valid() ||
          I.within(I.def_region[base.v], body) ||
          !I.def_region[idx.v].valid() || !I.within(I.def_region[idx.v], body))
        continue;
      for (uint32_t nid : local_need_list) local_need[nid] = 0;
      local_need_list.clear();
      if (!slice_ok(idx, local_need, local_need_list)) continue;
      for (uint32_t nid : local_need_list) slice_ops[nid] = 1;
      if (base_slot[base.v] == ~size_t{0}) {
        base_slot[base.v] = base_order.size();
        base_order.push_back(base);
      }
      sites.push_back({bi, ext_bi, ext_oi, base, idx, m.out(bop, 0), ev,
                       eop.aux, eop.law, eop.flags});
    }
    if (sites.empty()) continue;

    vector<uint8_t> base_full(base_order.size(), 0);
    vector<int> base_scan_slot(base_order.size(), -1);
    vector<ValueId> scan_bases;
    if (trips <= 200000) {
      for (size_t s = 0; s < base_order.size(); ++s) {
        const int64_t blen = len(m, base_order[s]);
        vector<uint8_t> cov((size_t)blen, 0);
        int64_t n_cov = 0;
        bool ok = true;
        for (const HoistSite& hs : sites) {
          if (hs.base != base_order[s]) continue;
          for (int64_t t = llo; t <= lhi && ok; ++t) {
            int64_t idx_val = 0;
            if (!eval_const_idx(eval_const_idx, hs.idx, t, &idx_val) ||
                idx_val < 0 || idx_val >= blen) {
              ok = false;
            } else if (!cov[(size_t)idx_val]) {
              cov[(size_t)idx_val] = 1;
              ++n_cov;
            }
          }
          if (!ok) break;
        }
        if (ok && n_cov == blen) base_full[s] = 1;
      }
    }
    for (size_t s = 0; s < base_order.size(); ++s) {
      if (!base_full[s]) {
        base_scan_slot[s] = (int)scan_bases.size();
        scan_bases.push_back(base_order[s]);
      }
    }

    vector<OpId> pre_ops;
    Emit PE{m, &pre_ops};
    vector<ValueId> lbase_of(m.types.size());
    vector<ValueId> used_outs;
    if (!scan_bases.empty()) {
      vector<ValueId> used_inits, used_args;
      const ValueId c_false = PE.i1(false), c_true = PE.i1(true),
                    i_zero = PE.i32(0), f_one = PE.f64(1.0);
      for (ValueId base : scan_bases) {
        const Type u_type = Type::vec(len(m, base), Elem::I1);
        used_inits.push_back(PE.op(OpKind::Broadcast, 0, {c_false}, u_type));
        used_args.push_back(add_value(m, u_type));
        used_outs.push_back(add_value(m, u_type));
      }
      const RegionId scan_reg{(uint32_t)m.regions.size()};
      m.regions.emplace_back();
      const ValueId scan_iv = add_value(m, m.type(body_iv));
      m.region(scan_reg).args.push_back(scan_iv);
      m.region(scan_reg).args.insert(m.region(scan_reg).args.end(),
                                     used_args.begin(), used_args.end());
      pass_detail::DenseValueMap vmap;
      vmap[body_iv.v] = scan_iv;
      vector<OpId> scan_ops;
      Emit SE{m, &scan_ops};
      for (OpId boi : bops) {
        if (!slice_ops[boi.v]) continue;
        const Op bop = m.op(boi);
        if (bop.kind == OpKind::CheckIndex) {
          vmap[m.out(bop, 0).v] = vmap.get_or(m.in(bop, 0).v, m.in(bop, 0));
          continue;
        }
        scan_ops.push_back(pass_detail::clone_op(m, boi, vmap));
      }
      vector<ValueId> used_cur = used_args;
      for (const HoistSite& s : sites) {
        const int slot = base_scan_slot[base_slot[s.base.v]];
        if (slot < 0) continue;
        const ValueId idx_v = vmap.get_or(s.idx.v, s.idx);
        const ValueId inb =
            SE.bin(BinaryOp::And, SE.cmp(CmpOp::Ge, idx_v, i_zero),
                   SE.cmp(CmpOp::Lt, idx_v, SE.i32(len(m, s.base))),
                   Type::scalar(Elem::I1));
        const ValueId idx_safe = SE.sel(inb, idx_v, i_zero, m.type(idx_v));
        const ValueId old_u =
            SE.op(OpKind::Extract, 0, {used_cur[(size_t)slot], idx_safe},
                  Type::scalar(Elem::I1));
        const ValueId new_u =
            SE.sel(inb, c_true, old_u, Type::scalar(Elem::I1));
        used_cur[(size_t)slot] =
            SE.op(OpKind::Insert, 0, {used_cur[(size_t)slot], idx_safe, new_u},
                  m.type(used_cur[(size_t)slot]));
      }
      scan_ops.push_back(add_op(m, OpKind::Yield, 0, used_cur, {}));
      m.region(scan_reg).ops = std::move(scan_ops);
      vector<ValueId> scan_ins{m.in(loop, 0), m.in(loop, 1)};
      scan_ins.insert(scan_ins.end(), used_inits.begin(), used_inits.end());
      const OpId scan_for = add_op(m, OpKind::For, 0, scan_ins, used_outs);
      m.set_op_region(scan_for, scan_reg, 1);
      pre_ops.push_back(scan_for);
      for (size_t s = 0; s < base_order.size(); ++s) {
        const ValueId base = base_order[s];
        const ValueId log_in =
            base_full[s] ? base
                         : PE.sel(used_outs[(size_t)base_scan_slot[s]], base,
                                  f_one, m.type(base));
        lbase_of[base.v] = PE.un(UnaryOp::Log, log_in, m.type(base));
      }
    } else {
      for (ValueId base : base_order)
        lbase_of[base.v] = PE.un(UnaryOp::Log, base, m.type(base));
    }

    vector<size_t> site_at_log_bi(bops.size(), ~size_t{0});
    for (size_t si = 0; si < sites.size(); ++si)
      site_at_log_bi[sites[si].log_bi] = si;
    vector<uint8_t> dead_ext(m.num_ops(), 0);
    bool any_dead_ext = false;
    vector<OpId> kept2;
    kept2.reserve(bops.size());
    Emit BE{m, &kept2};
    for (size_t bi = 0; bi < bops.size(); ++bi) {
      const size_t si = site_at_log_bi[bi];
      if (si == ~size_t{0}) {
        kept2.push_back(bops[bi]);
        continue;
      }
      const HoistSite& s = sites[si];
      const ValueId lv =
          BE.op(OpKind::Extract, 0, {lbase_of[s.base.v], s.idx},
                m.type(s.log_out), s.ext_aux, s.ext_law, s.ext_flags);
      log_rm.set(s.log_out, lv);
      bool can_drop = I.n_uses(s.ext_out) == 1 && s.ext_bi < s.log_bi;
      if (can_drop && (s.ext_flags & (kEffect | kMayThrow))) {
        for (size_t j = s.ext_bi + 1; j < s.log_bi; ++j)
          if (m.op(bops[j]).flags & (kEffect | kMayThrow)) {
            can_drop = false;
            break;
          }
      }
      if (can_drop) {
        dead_ext[s.ext_oi.v] = 1;
        any_dead_ext = true;
      }
    }
    if (any_dead_ext) {
      vector<OpId> filtered;
      filtered.reserve(kept2.size());
      for (OpId boi : kept2)
        if (boi.v >= dead_ext.size() || !dead_ext[boi.v])
          filtered.push_back(boi);
      kept2 = std::move(filtered);
    }
    m.region(body).ops = std::move(kept2);
    vector<OpId>& pops = m.region(parent).ops;
    pops.insert(std::find(pops.begin(), pops.end(), li), pre_ops.begin(),
                pre_ops.end());
    ++hoisted_loops;
  }
  pass_detail::apply_remap(m, fn_idx, log_rm);
  return hoisted_loops;
}

int lower_local_short_lse_loops(Module& m, uint32_t fn_idx,
                                const PassOptions& opt, int64_t min_k = 1) {
  int done = 0;
  vector<uint8_t> rewritten_outers(m.num_ops(), 0);
  for (int round = 0; round < 32; ++round) {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    const auto match = find_local_short_lse(m, I, min_k);
    if (!match) break;
    const LocalShortLseMatch& hit = *match;
    const RegionId outer_body = m.op(hit.outer).region_id(0);
    const Region ibr = m.region(m.op(hit.inner).region_id(0));
    const ValueId k_iv = ibr.args[0];
    const OpId ins_oi = I.def(m.in(m.op(ibr.ops.back()), 0));
    const ValueId elem_val = m.in(m.op(ins_oi), 2);
    const ValueId inner_out = m.out(m.op(hit.inner), 0);

    vector<vector<ValueId>> sc(m.types.size());
    vector<uint8_t> web_set(m.types.size(), 0);
    for (uint32_t wv : hit.web) web_set[wv] = 1;
    web_set[inner_out.v] = 1;
    auto is_web = [&](ValueId v) {
      return v.v < web_set.size() && web_set[v.v] != 0;
    };
    auto set_sc = [&](uint32_t v, vector<ValueId> e) {
      if (v >= sc.size()) sc.resize(v + 1);
      sc[v] = std::move(e);
    };
    Remap rm;
    const vector<OpId> old_ops = m.region(outer_body).ops;
    vector<OpId> new_ops;
    Emit E{m, &new_ops};
    for (OpId oi : old_ops) {
      if (oi == hit.inner) {
        vector<ValueId> elems((size_t)hit.K);
        for (int64_t t = hit.lo; t <= hit.hi; ++t) {
          const ValueId k_const = E.cst(m.type(k_iv).elem, (double)t);
          pass_detail::DenseValueMap vmap;
          vmap[k_iv.v] = k_const;
          for (size_t j = 0; j + 1 < ibr.ops.size(); ++j)
            if (ibr.ops[j] != ins_oi)
              new_ops.push_back(pass_detail::clone_op(m, ibr.ops[j], vmap));
          elems[(size_t)(t - hit.lo)] = vmap.get_or(elem_val.v, elem_val);
        }
        set_sc(inner_out.v, std::move(elems));
        continue;
      }
      const Op op = m.op(oi);
      if (op.kind == OpKind::Copy && op.n_out == 1 && is_web(m.out(op, 0))) {
        const ValueId v = m.in(op, 0);
        set_sc(m.out(op, 0).v, (v.v < sc.size() && !sc[v.v].empty())
                                   ? sc[v.v]
                                   : emit_const_extracts(E, v, hit.K));
        continue;
      }
      if (elementwise_kind(op.kind) && op.n_out == 1 && is_web(m.out(op, 0))) {
        const ValueId y = m.out(op, 0);
        vector<vector<ValueId>> opnd;
        for (int j = 0; j < op.n_in; ++j) {
          const ValueId v = m.in(op, j);
          if (v.v < sc.size() && !sc[v.v].empty())
            opnd.push_back(sc[v.v]);
          else if (len(m, v) == 1)
            opnd.push_back(vector<ValueId>((size_t)hit.K, v));
          else
            opnd.push_back(emit_const_extracts(E, v, hit.K));
        }
        set_sc(y.v,
               emit_scalar_elemwise(E, op, opnd, hit.K, scalar_type(m, y)));
        continue;
      }
      if (is_lse_reduce(m, op) && is_web(m.in(op, 0))) {
        rm.set(m.out(op, 0),
               emit_inline_short_lse(m, new_ops, sc[m.in(op, 0).v],
                                     m.type(m.out(op, 0))));
        continue;
      }
      if (op.kind == OpKind::Yield && !hit.drop_chain.empty()) {
        vector<ValueId> ins = ins_of(m, op);
        ins.erase(ins.begin() + hit.drop_chain[0].second);
        set_ins(m, oi, ins);
      }
      new_ops.push_back(oi);
    }
    m.region(outer_body).ops = std::move(new_ops);
    for (size_t di = 0; di < hit.drop_chain.size(); ++di) {
      const auto [l_oi, slot] = hit.drop_chain[di];
      if (di > 0) {
        const OpId y_oi = m.region(m.op(l_oi).region_id(0)).ops.back();
        vector<ValueId> yins = ins_of(m, m.op(y_oi));
        yins.erase(yins.begin() + slot);
        set_ins(m, y_oi, yins);
      }
      erase_loop_slot(m, l_oi, slot);
    }
    pass_detail::apply_remap(m, fn_idx, rm);
    if (hit.outer.v >= rewritten_outers.size())
      rewritten_outers.resize(hit.outer.v + 1, 0);
    rewritten_outers[hit.outer.v] = 1;
    ++done;
  }
  if (done > 0) {
    hoist_simplex_log_extracts(m, fn_idx, rewritten_outers);
    pass_const_fold_and_licm(m, fn_idx, opt);
    if (opt.cse) pass_cse(m, fn_idx, opt);
    pass_dce_and_cleanup(m, fn_idx);
    pass_detail::mark_block_loops(m, fn_idx);
  }
  return done;
}

// Drop unread scalar Extract(Insert(base, idx, val), idx) in the same
// non-pullback region: Insert already checked the identical index and length.
STANLI_SROA_COLD int drop_dead_extract_after_insert(Module& m,
                                                    uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
  int done = 0;
  for (RegionId r : I.regions) {
    if (I.in_pullback[r.v]) continue;
    const vector<OpId> old = m.region(r).ops;
    vector<OpId> kept;
    kept.reserve(old.size());
    bool changed = false;
    for (OpId oi : old) {
      const Op op = m.op(oi);
      bool drop = false;
      if (op.kind == OpKind::Extract && op.n_in == 2 && op.n_out == 1 &&
          op.n_regions == 0 && !(op.flags & (kEffect | kKeepUnread)) &&
          I.n_uses(m.out(op, 0)) == 0 && len(m, m.out(op, 0)) == 1 &&
          len(m, m.in(op, 1)) == 1) {
        const OpId di = I.def(m.in(op, 0));
        if (di.valid() && I.op_region[di.v] == r) {
          const Op dop = m.op(di);
          drop = dop.kind == OpKind::Insert && dop.n_in == 3 &&
                 !(dop.law & (kInsertRun | kInsertSaveOld)) &&
                 m.in(dop, 1) == m.in(op, 1) &&
                 len(m, m.in(dop, 0)) == len(m, m.in(op, 0));
        }
      }
      if (drop) {
        changed = true;
        ++done;
      } else {
        kept.push_back(oi);
      }
    }
    if (changed) m.region(r).ops = std::move(kept);
  }
  return done;
}

// Eliminate For-carried rank-1 F64 slots that are purely write-only (never
// read inside or after the loop), keeping bounds guards for unproven Inserts.
STANLI_SROA_COLD int drop_write_only_carried_slots(
    Module& m, uint32_t fn_idx, vector<std::pair<int64_t, ValueId>>& guards,
    vector<OpId>& guard_ops) {
  int done = 0;
  vector<uint8_t> member, drop_op;
  vector<uint32_t> member_touched, drop_touched;
  auto mark = [](vector<uint8_t>& v, vector<uint32_t>& t, uint32_t id) {
    if (id >= v.size()) v.resize(id + 1, 0);
    if (!v[id]) {
      v[id] = 1;
      t.push_back(id);
    }
  };
  auto clear = [](vector<uint8_t>& v, vector<uint32_t>& t) {
    for (uint32_t id : t) v[id] = 0;
    t.clear();
  };
  for (int round = 0; round < 32; ++round) {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    bool changed = false;
    for (OpId li : I.ops) {
      const Op loop = m.op(li);
      if (!is_plain_for(loop) || I.in_pullback[I.op_region[li.v].v]) continue;
      const RegionId body = loop.region_id(0);
      const Region& br = m.region(body);
      if (br.args.size() != (size_t)loop.n_out + 1 ||
          loop.n_in != loop.n_out + 2 || br.ops.empty() ||
          m.op(br.ops.back()).kind != OpKind::Yield)
        continue;
      auto inside = [&](RegionId r) { return I.within(r, body); };
      auto walked = [&](RegionId r) {
        if (!inside(r) || I.in_pullback[r.v]) return false;
        for (; r != body; r = I.region_parent[r.v]) {
          const OpId o = I.region_owner[r.v];
          if (!o.valid() || m.op(o).kind != OpKind::If) return false;
        }
        return true;
      };
      for (int slot = 0; slot < loop.n_out; ++slot) {
        const ValueId arg = br.args[(size_t)slot + 1];
        const Type& t = m.type(arg);
        if (!is_f64_vec(t) || I.n_uses(m.out(loop, slot)) != 0) continue;
        const int64_t n = t.size();
        clear(member, member_touched);
        vector<ValueId> work;
        vector<OpId> dead_ops;
        vector<std::pair<OpId, int>> dead_if_slots;
        auto add = [&](ValueId v) {
          if (v.v < member.size() && member[v.v]) return true;
          if (!is_f64_vec(m.type(v)) || m.type(v).size() != n) return false;
          mark(member, member_touched, v.v);
          work.push_back(v);
          return true;
        };
        auto insert_ok = [&](const Op& op) {
          return op.kind == OpKind::Insert && op.n_in == 3 &&
                 !(op.law & (kInsertSaveOld | kInsertRun)) &&
                 len(m, m.in(op, 1)) == 1 && len(m, m.in(op, 2)) == 1 &&
                 m.type(m.in(op, 0)).size() == n;
        };
        auto copy_ok = [&](const Op& op) {
          return op.kind == OpKind::Copy && op.n_in == 1 && op.n_out == 1 &&
                 !(op.flags & (kEffect | kMayThrow));
        };
        bool ok = add(arg);
        int n_inserts = 0;
        while (ok && !work.empty()) {
          const ValueId v = work.back();
          work.pop_back();
          for (const auto& [ui, k] : I.users[v.v]) {
            const Op u = m.op(ui);
            const RegionId ur = I.op_region[ui.v];
            if (!walked(ur)) {
              ok = false;
              break;
            }
            if (insert_ok(u) && k == 0 && add(m.out(u, 0))) {
              dead_ops.push_back(ui);
              ++n_inserts;
            } else if (copy_ok(u) && k == 0 && add(m.out(u, 0))) {
              dead_ops.push_back(ui);
            } else if (u.kind == OpKind::Yield && ur == body && k == slot) {
            } else if (u.kind == OpKind::Yield && ur != body) {
              const OpId owner = I.region_owner[ur.v];
              if (!owner.valid() || m.op(owner).kind != OpKind::If ||
                  !add(m.out(m.op(owner), k))) {
                ok = false;
                break;
              }
              dead_if_slots.push_back({owner, k});
              const Op iff = m.op(owner);
              for (int b = 0; b < iff.n_regions && ok; ++b) {
                const ValueId other =
                    m.in(m.op(m.region(iff, b).ops.back()), k);
                if (other.v < member.size() && member[other.v]) continue;
                const RegionId dr = I.def_region[other.v];
                if (!dr.valid() || !inside(dr)) continue;
                const OpId d = I.def(other);
                if (!d.valid() || !inside(I.op_region[d.v]) ||
                    (!insert_ok(m.op(d)) && !copy_ok(m.op(d))) || !add(other))
                  ok = false;
              }
            } else {
              ok = false;
              break;
            }
          }
        }
        if (!ok || n_inserts == 0) continue;

        clear(drop_op, drop_touched);
        for (OpId oi : dead_ops) mark(drop_op, drop_touched, oi.v);
        for (uint32_t vid : member_touched) {
          const OpId d = I.def(ValueId{vid});
          if (!d.valid() || !inside(I.op_region[d.v])) continue;
          const Op dop = m.op(d);
          if (dop.kind == OpKind::Insert || dop.kind == OpKind::Copy)
            mark(drop_op, drop_touched, d.v);
        }

        // Erase dead If result slots highest-to-lowest per If (without pulling
        // in std::sort instantiations).
        vector<std::pair<OpId, int>> uniq;
        for (const auto& p : dead_if_slots)
          if (std::find(uniq.begin(), uniq.end(), p) == uniq.end())
            uniq.push_back(p);
        vector<uint8_t> done_if(uniq.size(), 0);
        for (size_t i = 0; i < uniq.size(); ++i) {
          if (done_if[i]) continue;
          const OpId if_oi = uniq[i].first;
          const Op iff = m.op(if_oi);
          vector<int> slots;
          for (size_t j = i; j < uniq.size(); ++j)
            if (uniq[j].first == if_oi) {
              done_if[j] = 1;
              slots.push_back(uniq[j].second);
            }
          while (!slots.empty()) {
            size_t best = 0;
            for (size_t j = 1; j < slots.size(); ++j)
              if (slots[j] > slots[best]) best = j;
            const int k = slots[best];
            slots[best] = slots.back();
            slots.pop_back();
            for (int b = 0; b < iff.n_regions; ++b) {
              const OpId y_oi = m.region(iff, b).ops.back();
              vector<ValueId> yins = ins_of(m, m.op(y_oi));
              yins.erase(yins.begin() + k);
              set_ins(m, y_oi, yins);
            }
            vector<ValueId> outs = outs_of(m, m.op(if_oi));
            outs.erase(outs.begin() + k);
            set_outs(m, if_oi, outs);
          }
        }

        for (RegionId r : I.regions) {
          if (!inside(r)) continue;
          const vector<OpId> old = m.region(r).ops;
          vector<OpId> kept;
          kept.reserve(old.size());
          bool rchanged = false;
          for (OpId oi : old) {
            if (oi.v < drop_op.size() && drop_op[oi.v]) {
              const Op dop = m.op(oi);
              if (dop.kind == OpKind::Insert && (dop.flags & kMayThrow))
                emit_guard_index(m, I, kept, guards, guard_ops, n,
                                 m.in(dop, 1));
              rchanged = true;
            } else {
              kept.push_back(oi);
            }
          }
          if (rchanged) m.region(r).ops = std::move(kept);
        }
        const OpId fy = m.region(body).ops.back();
        vector<ValueId> fy_ins = ins_of(m, m.op(fy));
        fy_ins.erase(fy_ins.begin() + slot);
        set_ins(m, fy, fy_ins);
        erase_loop_slot(m, li, slot);
        changed = true;
        ++done;
        break;
      }
      if (changed) break;
    }
    if (!changed) break;
  }
  return done;
}

// Extracts scalar lane k from v, expanding pure single-use elementwise Binary
// ops and constant-offset IAdd Gathers in hit_r so short-vector ops scalarize.
STANLI_SROA_COLD ValueId emit_scalar_lane(Module& m, const FnInfo& I,
                                          RegionId hit_r,
                                          const vector<OpId>& old,
                                          size_t cs_pos,
                                          vector<OpId>& clear_throw, Emit& E,
                                          ValueId v, int64_t k, int depth) {
  const int64_t M = len(m, v);
  if (M == 1 && m.type(v).rank == 0) return v;
  const OpId d = I.def(v);
  if (depth < 4 && d.valid() && I.op_region[d.v] == hit_r &&
      I.users[v.v].size() == 1) {
    const Op op = m.op(d);
    if (op.kind == OpKind::Binary && op.n_in == 2 && op.n_out == 1 &&
        op.n_regions == 0 && !(op.flags & (kEffect | kMayThrow)) &&
        m.type(m.in(op, 0)).elem == Elem::F64 &&
        m.type(m.in(op, 1)).elem == Elem::F64 &&
        (len(m, m.in(op, 0)) == 1 || len(m, m.in(op, 0)) == M) &&
        (len(m, m.in(op, 1)) == 1 || len(m, m.in(op, 1)) == M)) {
      const ValueId lhs = m.in(op, 0), rhs = m.in(op, 1);
      const ValueId a =
          emit_scalar_lane(m, I, hit_r, old, cs_pos, clear_throw, E, lhs,
                           len(m, lhs) == 1 ? 0 : k, depth + 1);
      const ValueId b =
          emit_scalar_lane(m, I, hit_r, old, cs_pos, clear_throw, E, rhs,
                           len(m, rhs) == 1 ? 0 : k, depth + 1);
      return E.op(OpKind::Binary, op.sub, {a, b}, scalar_type(m, m.out(op, 0)),
                  op.aux, op.law, op.flags);
    }
    if (op.kind == OpKind::Gather && !(op.law & kGatherRun) && op.sub == 0 &&
        op.n_in == 2 && op.n_out == 1 && op.n_regions == 0 &&
        !(op.flags & kEffect) && m.type(m.in(op, 0)).elem == Elem::F64 &&
        m.type(m.in(op, 1)).elem == Elem::I32 && len(m, m.in(op, 1)) == M) {
      const OpId id = I.def(m.in(op, 1));
      if (id.valid() && m.op(id).kind == OpKind::Binary &&
          (BinaryOp)m.op(id).sub == BinaryOp::IAdd &&
          !(m.op(id).flags & (kEffect | kMayThrow)) && m.op(id).n_in == 2) {
        const Op iop = m.op(id);
        for (int side = 0; side < 2; ++side) {
          const ValueId cv = m.in(iop, side), sv = m.in(iop, 1 - side);
          const OpId cd = I.def(cv);
          if (!cd.valid() || m.op(cd).kind != OpKind::Const ||
              len(m, cv) != M || m.type(cv).elem != Elem::I32 ||
              len(m, sv) != 1 || m.type(sv).elem != Elem::I32)
            continue;
          bool all_ok = true;
          for (int64_t j = 0; j < M; ++j) {
            const double oj = m.pool[m.op(cd).aux + (size_t)j];
            if (!std::isfinite(oj) || oj != std::trunc(oj) ||
                std::fabs(oj) > 1e9) {
              all_ok = false;
              break;
            }
          }
          if (!all_ok) continue;
          bool can_move = !(op.flags & kMayThrow);
          if (!can_move) {
            const auto cs_it =
                old.begin() + static_cast<std::ptrdiff_t>(cs_pos);
            auto it = std::find(old.begin(), cs_it, d);
            if (it != cs_it) {
              can_move = true;
              for (++it; it != cs_it; ++it) {
                const Op mid = m.op(*it);
                if ((mid.flags & (kEffect | kMayThrow)) || mid.n_regions != 0) {
                  can_move = false;
                  break;
                }
              }
            }
          }
          if (!can_move) continue;
          const ValueId idx_k = E.bin(
              BinaryOp::IAdd, E.i32((int64_t)m.pool[m.op(cd).aux + (size_t)k]),
              sv, Type::scalar(Elem::I32));
          if ((op.flags & kMayThrow) && k + 1 == M) clear_throw.push_back(d);
          return E.op(OpKind::Extract, 0, {m.in(op, 0), idx_k},
                      scalar_type(m, m.in(op, 0)), 0, 0, op.flags & kMayThrow);
        }
      }
    }
  }
  return E.op(OpKind::Extract, 0, {v, E.i32(k)}, scalar_type(m, v));
}

// Unified short-vector (K <= kShortLogSumExp) Concat scalarization:
//  - Plain Sum(Concat(scalars)) (law == 0) inlines to a left-to-right Add
//    chain starting from +0.0 (bitwise identical to sum_grouped Plain).
//  - Concat mixing scalars and single-use 1D OP_CUMSUM parts (all consumers
//    in the same non-pullback region being scalar Extract, LogSumExp, or
//    law == 0 Sum) replaces the entire cluster with scalars and lets DCE/block
//    planning clean up.
STANLI_SROA_COLD int scalarize_short_concats(
    Module& m, uint32_t fn_idx, vector<std::pair<int64_t, ValueId>>& guards,
    vector<OpId>& guard_ops, bool* touched_cumsum) {
  int done = 0;
  // Pass 1: inline law == 0 Sum over short Concat of F64 scalars.
  {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    for (RegionId r : I.regions) {
      if (I.in_pullback[r.v]) continue;
      const vector<OpId> old = m.region(r).ops;
      vector<OpId> out;
      out.reserve(old.size());
      Emit E{m, &out};
      bool changed = false;
      for (OpId oi : old) {
        const Op op = m.op(oi);
        const OpId ci =
            (is_plain_sum_reduce(op) && is_f64_scalar(m.type(m.out(op, 0))))
                ? I.def(m.in(op, 0))
                : OpId{};
        if (ci.valid() && ci.v < m.num_ops()) {
          const Op cop = m.op(ci);
          if (cop.kind == OpKind::Concat && cop.n_out == 1 && cop.n_in >= 1 &&
              cop.n_in <= kShortLogSumExp) {
            const vector<ValueId> xs = ins_of(m, cop);
            bool all_sc = true;
            for (ValueId xv : xs) all_sc = all_sc && is_f64_scalar(m.type(xv));
            if (all_sc) {
              emit_sum_chain(E, xs, m.type(m.out(op, 0)), m.out(op, 0));
              changed = true;
              ++done;
              continue;
            }
          }
        }
        out.push_back(oi);
      }
      if (changed) m.region(r).ops = std::move(out);
    }
  }
  // Pass 2: short 1D OP_CUMSUM + Concat -> scalars (one Concat per round).
  for (int round = 0; round < 16; ++round) {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    RegionId hit_r{};
    OpId hit_ci{};
    int64_t hit_K = 0;
    for (RegionId r : I.regions) {
      if (I.in_pullback[r.v]) continue;
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind != OpKind::Concat || op.n_out != 1 || op.n_in < 1 ||
            op.n_regions != 0 || (op.flags & (kEffect | kKeepUnread)))
          continue;
        const ValueId dst = m.out(op, 0);
        const Type& dst_t = m.type(dst);
        if (!is_f64_vec(dst_t) || dst_t.size() > kShortLogSumExp ||
            I.users[dst.v].empty())
          continue;
        int64_t total = 0;
        bool ok = true, has_cs = false;
        for (int k = 0; k < op.n_in && ok; ++k) {
          const ValueId pv = m.in(op, k);
          const Type& pt = m.type(pv);
          if (is_f64_scalar(pt)) {
            ++total;
            continue;
          }
          const OpId di = I.def(pv);
          if (!di.valid() || di.v >= m.num_ops() || I.op_region[di.v] != r ||
              !is_short_cumsum_call(m, m.op(di)) || !is_f64_vec(pt) ||
              pt.size() > kShortLogSumExp || I.users[pv.v].size() != 1 ||
              I.users[pv.v][0].first != oi ||
              !is_f64_vec(m.type(m.in(m.op(di), 0))) ||
              m.type(m.in(m.op(di), 0)).size() != pt.size()) {
            ok = false;
            break;
          }
          total += pt.size();
          has_cs = true;
        }
        if (!ok || !has_cs || total != dst_t.size()) continue;
        for (const auto& [ui, uk] : I.users[dst.v]) {
          const Op u = m.op(ui);
          if (uk != 0 || I.op_region[ui.v] != r ||
              (u.flags & (kEffect | kKeepUnread))) {
            ok = false;
            break;
          }
          const bool ok_ext = u.kind == OpKind::Extract && u.n_in == 2 &&
                              u.n_out == 1 && u.n_regions == 0 &&
                              len(m, m.out(u, 0)) == 1 &&
                              len(m, m.in(u, 1)) == 1 &&
                              m.type(m.out(u, 0)).elem == Elem::F64 &&
                              (m.type(m.in(u, 1)).elem == Elem::I32 ||
                               m.type(m.in(u, 1)).elem == Elem::F64);
          const bool ok_red = (is_lse_reduce(m, u) || is_plain_sum_reduce(u)) &&
                              is_f64_scalar(m.type(m.out(u, 0)));
          if (!ok_ext && !ok_red) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        hit_r = r;
        hit_ci = oi;
        hit_K = total;
        break;
      }
      if (hit_ci.valid()) break;
    }
    if (!hit_ci.valid()) break;

    const Op cop = m.op(hit_ci);
    const ValueId cat_v = m.out(cop, 0);
    const vector<ValueId> parts = ins_of(m, cop);
    vector<OpId> part_cs(parts.size());
    for (size_t k = 0; k < parts.size(); ++k)
      if (m.type(parts[k]).rank == 1) part_cs[k] = I.def(parts[k]);
    const vector<OpId> old = m.region(hit_r).ops;
    vector<OpId> out;
    out.reserve(old.size() + 32);
    Emit E{m, &out};
    vector<ValueId> elems;
    vector<std::pair<OpId, vector<ValueId>>> cs_map;
    Remap rm;
    for (size_t pos = 0; pos < old.size(); ++pos) {
      const OpId oi = old[pos];
      if (std::find(part_cs.begin(), part_cs.end(), oi) != part_cs.end()) {
        const Op op = m.op(oi);
        const Type cs_t = m.type(m.out(op, 0));
        ValueId acc = E.f64(0.0);
        bool any_var = false;
        vector<ValueId> ce;
        vector<OpId> clear_throw;
        for (int64_t k = 0; k < cs_t.size(); ++k) {
          const ValueId ek = emit_scalar_lane(
              m, I, hit_r, old, pos, clear_throw, E, m.in(op, 0), k, 0);
          any_var = any_var || m.type(ek).has(kStaticVar);
          Type yt = Type::scalar(Elem::F64);
          yt.flags = any_var ? (cs_t.flags & kStaticVar) : 0;
          acc = E.bin(BinaryOp::Add, acc, ek, yt);
          ce.push_back(acc);
        }
        for (OpId gd : clear_throw) m.clear_op_flags(gd, kMayThrow);
        cs_map.push_back({oi, std::move(ce)});
        continue;
      }
      if (oi == hit_ci) {
        for (size_t k = 0; k < parts.size(); ++k) {
          if (!part_cs[k].valid()) {
            elems.push_back(parts[k]);
            continue;
          }
          for (const auto& [coi, ce] : cs_map)
            if (coi == part_cs[k]) {
              elems.insert(elems.end(), ce.begin(), ce.end());
              break;
            }
        }
        continue;
      }
      const Op u = m.op(oi);
      if (u.n_in >= 1 && m.in(u, 0) == cat_v && u.n_out == 1) {
        const ValueId dst = m.out(u, 0);
        const Type dst_t = m.type(dst);
        if (u.kind == OpKind::Extract) {
          const ValueId idx = m.in(u, 1);
          double c = 0.0;
          if (const_scalar(m, I, idx, &c) && c == std::trunc(c) && c >= 0.0 &&
              c < (double)hit_K) {
            rm.set(dst, elems[(size_t)c]);
          } else {
            if (u.flags & kMayThrow)
              emit_guard_index(m, I, out, guards, guard_ops, hit_K, idx);
            if (hit_K == 1)
              rm.set(dst, elems[0]);
            else
              emit_select_elem(E, elems, index_form(m, I, idx), dst);
          }
          continue;
        }
        if (is_lse_reduce(m, u)) {
          rm.set(dst, emit_inline_short_lse(m, out, elems, dst_t));
          continue;
        }
        emit_sum_chain(E, elems, dst_t, dst);
        continue;
      }
      out.push_back(oi);
    }
    m.region(hit_r).ops = std::move(out);
    pass_detail::apply_remap(m, fn_idx, rm);
    *touched_cumsum = true;
    ++done;
  }
  return done;
}
#undef STANLI_SROA_COLD

}  // namespace

int pass_detail_lower_local_short_lse_loops(Module& m, uint32_t fn_idx,
                                            const PassOptions& opt,
                                            int64_t min_k) {
  return lower_local_short_lse_loops(m, fn_idx, opt, min_k);
}

int pass_sroa_small_vectors(Module& m, uint32_t fn_idx,
                            const PassOptions& opt) {
  if (is_post_ad_role(m.functions.at(fn_idx).role)) return 0;
  int done = 0;
  vector<std::pair<int64_t, ValueId>> guards;
  vector<OpId> guard_ops;
  for (int round = 0; round < 64; ++round) {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    std::optional<Web> web;
    for (OpId li : I.ops) {
      const Op op = m.op(li);
      if (!is_plain_for(op) || I.in_pullback[I.op_region[li.v].v]) continue;
      const Region& body = m.region(op, 0);
      if (body.args.size() != (size_t)op.n_out + 1 || op.n_in != op.n_out + 2 ||
          body.ops.empty() || m.op(body.ops.back()).kind != OpKind::Yield)
        continue;
      for (int s = 0; s < op.n_out && !web; ++s) web = find_web(m, I, li, s);
      if (web) break;
    }
    if (!web) break;
    Remap rm;
    Rewrite rw(m, I, *web, rm, guards);
    rw.run();
    guard_ops.insert(guard_ops.end(), rw.guard_ops_.begin(),
                     rw.guard_ops_.end());
    pass_detail::apply_remap(m, fn_idx, rm);
    ++done;
  }
  if (done > 0) {
    vector<OpId>& top = m.region(m.functions[fn_idx].body).ops;
    top.insert(top.begin(), guard_ops.begin(), guard_ops.end());
    if (opt.cse) pass_cse(m, fn_idx, opt);
    pass_dce_and_cleanup(m, fn_idx);
  }
  done += lower_local_short_lse_loops(m, fn_idx, opt);
  int extra = drop_dead_extract_after_insert(m, fn_idx);
  vector<OpId> post_guard_ops;
  extra += drop_write_only_carried_slots(m, fn_idx, guards, post_guard_ops);
  bool touched_cumsum = false;
  extra += scalarize_short_concats(m, fn_idx, guards, post_guard_ops,
                                   &touched_cumsum);
  if (!post_guard_ops.empty()) {
    vector<OpId>& top = m.region(m.functions[fn_idx].body).ops;
    top.insert(top.begin(), post_guard_ops.begin(), post_guard_ops.end());
  }
  if (extra > 0) pass_dce_and_cleanup(m, fn_idx);
  if (touched_cumsum) pass_detail::mark_block_loops(m, fn_idx);
  return done;
}

}  // namespace ir
}  // namespace stanli
