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

ValueId emit_inline_short_lse(Module& m, vector<OpId>& out,
                              const vector<ValueId>& elems, Type out_type,
                              bool known_finite = false);

class Rewrite {
 public:
  Rewrite(Module& m, const FnInfo& I, const Web& w, Remap& rm,
          vector<std::pair<int64_t, ValueId>>& guards)
      : m_(m), I_(I), w_(w), rm_(rm), guards_(guards) {}

  void run() {
    const OpId li = w_.loop;
    const Op loop = m_.op(li);
    const RegionId parent = I_.op_region[li.v];
    const RegionId body = loop.region_id(0);
    const int slot = w_.slot;
    const ValueId arg = m_.region(body).args[(size_t)slot + 1];
    const ValueId init = m_.in(loop, 2 + slot);
    const ValueId out = m_.out(loop, slot);

    // The elements of the initial value, before the loop.
    vector<OpId> before;
    cur_ = &before;
    const vector<ValueId> init_k = elems(init);
    // K carried scalars.
    vector<ValueId> arg_k, out_k;
    for (int64_t k = 0; k < w_.n; ++k) {
      arg_k.push_back(add_value(m_, scalar_like(arg)));
      out_k.push_back(add_value(m_, scalar_like(out)));
    }
    if (arg.v >= sc_.size()) sc_.resize(arg.v + 1);
    sc_[arg.v] = arg_k;

    rewrite_region(body);

    // The loop's operands, arguments and results without the slot, and the
    // K scalars after the others.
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

    // A reader of the final value gets the Concat of the final scalars.
    vector<OpId> after;
    if (I_.n_uses(out) > 0) {
      cur_ = &after;
      rm_.set(out, concat(out_k, m_.type(out)));
    }
    vector<OpId>& pops = m_.region(parent).ops;
    auto at = std::find(pops.begin(), pops.end(), li);
    const auto pos = at - pops.begin();
    pops.insert(pops.begin() + pos + 1, after.begin(), after.end());
    pops.insert(pops.begin() + pos, before.begin(), before.end());
  }

 private:
  Type scalar_like(ValueId v) const {
    Type t = Type::scalar(m_.type(v).elem);
    t.flags = m_.type(v).flags & kStaticVar;
    return t;
  }

  OpId put(OpId oi) {
    cur_->push_back(oi);
    return oi;
  }

  ValueId emit(OpKind kind, uint16_t sub, const vector<ValueId>& ins, Type t,
               uint32_t aux = 0, uint8_t law = 0, uint8_t flags = 0) {
    const ValueId y = add_value(m_, t);
    put(add_op(m_, kind, sub, ins, {y}, aux, law, flags));
    return y;
  }

  ValueId const_i32(int64_t x) {
    const double d = (double)x;
    const auto [oi, y] = new_const(m_, Type::scalar(Elem::I32), &d);
    put(oi);
    return y;
  }
  ValueId const_f64(double x) {
    const auto [oi, y] = new_const(m_, Type::scalar(), &x);
    put(oi);
    return y;
  }

  ValueId concat(const vector<ValueId>& parts, Type t) {
    return emit(OpKind::Concat, 0, parts, t);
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
        for (int64_t k = 0; k < n; ++k) {
          const double x = m_.pool[op.aux + (size_t)k];
          const auto [ci, y] = new_const(m_, scalar_like(v), &x);
          put(ci);
          e.push_back(y);
        }
        return e;
      }
    }
    vector<ValueId> e;
    for (int64_t k = 0; k < n; ++k)
      e.push_back(emit(OpKind::Extract, 0, {v, const_i32(k)}, scalar_like(v)));
    return e;
  }

  // Keeps the error of an index outside [0, K): an unread, checked Extract
  // of a constant vector of length K at the same index.
  void guard_index(ValueId i) {
    int64_t lo = 0, hi = 0;
    if (index_bounds(m_, I_, i, &lo, &hi) && lo >= 0 && hi < w_.n) return;
    ValueId gv{};
    for (const auto& kv : guards_) {
      if (kv.first == w_.n) {
        gv = kv.second;
        break;
      }
    }
    if (!gv.valid()) {
      const vector<double> zeros((size_t)w_.n, 0.0);
      const auto [ci, g] =
          new_const(m_, Type::vec((int32_t)w_.n), zeros.data());
      guard_ops_.push_back(ci);
      guards_.push_back({w_.n, g});
      gv = g;
    }
    emit(OpKind::Extract, 0, {gv, i}, Type::scalar(), 0, 0,
         kMayThrow | kKeepUnread);
  }

  // The test i == k, as x == k - off on i's integer form.
  ValueId index_is(const IndexForm& f, int64_t k) {
    const Elem e = m_.type(f.x).elem;
    const ValueId c =
        e == Elem::I32 ? const_i32(k - f.off) : const_f64((double)(k - f.off));
    return emit(OpKind::Cmp, (uint16_t)CmpOp::Eq, {f.x, c},
                Type::scalar(Elem::I1));
  }

  // Element i of the K scalars x: x[K-1] unless i is one of 0 .. K-2.
  ValueId select_elem(const vector<ValueId>& x, const IndexForm& f) {
    ValueId r = x.back();
    for (int64_t k = (int64_t)x.size() - 2; k >= 0; --k)
      r = emit(OpKind::Select, 0, {index_is(f, k), x[(size_t)k], r},
               scalar_like(x[(size_t)k]));
    return r;
  }

  bool member(ValueId v) const {
    return v.v < w_.member.size() && w_.member[v.v] != 0;
  }

  void rewrite_region(RegionId r) {
    const vector<OpId> old = m_.region(r).ops;
    vector<OpId> out;
    vector<OpId>* saved = cur_;
    cur_ = &out;
    for (OpId oi : old) rewrite_op(oi, r);
    cur_ = saved;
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
          if (const_scalar(m_, I_, i, &c)) {
            const int64_t k = (int64_t)c;
            guard_index(i);
            if (k >= 0 && k < w_.n) x[(size_t)k] = v;
          } else {
            guard_index(i);
            const IndexForm f = index_form(m_, I_, i);
            for (int64_t k = 0; k < w_.n; ++k)
              x[(size_t)k] =
                  emit(OpKind::Select, 0, {index_is(f, k), v, x[(size_t)k]},
                       scalar_like(x[(size_t)k]));
          }
          const uint32_t ov = m_.out(op, 0).v;
          if (ov >= sc_.size()) sc_.resize(ov + 1);
          sc_[ov] = x;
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
          ValueId y;
          if (const_scalar(m_, I_, i, &c) && c >= 0 && c < (double)w_.n)
            y = x[(size_t)c];
          else
            y = select_elem(x, index_form(m_, I_, i));
          rm_.set(m_.out(op, 0), y);
          return;
        }
        break;
      case OpKind::Copy:
        if (member(m_.out(op, 0))) {
          const uint32_t ov = m_.out(op, 0).v;
          if (ov >= sc_.size()) sc_.resize(ov + 1);
          sc_[ov] = elems(m_.in(op, 0));
          return;
        }
        break;
      case OpKind::If:
        rewrite_if(oi);
        return;
      case OpKind::For:
      case OpKind::While:
        for (int k = 0; k < op.n_regions; ++k) rewrite_region(op.region_id(k));
        put(oi);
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
          // Each operand's elements once; a scalar operand is broadcast.
          vector<vector<ValueId>> opnd;
          for (int j = 0; j < op.n_in; ++j) {
            const ValueId v = m_.in(op, j);
            opnd.push_back(member(v) ||
                                   (len(m_, v) == w_.n && m_.type(v).rank > 0)
                               ? elems(v)
                               : vector<ValueId>((size_t)w_.n, v));
          }
          vector<ValueId> e;
          for (int64_t k = 0; k < w_.n; ++k) {
            vector<ValueId> ins;
            for (int j = 0; j < op.n_in; ++j)
              ins.push_back(opnd[(size_t)j][(size_t)k]);
            e.push_back(emit(op.kind, op.sub, ins, scalar_like(y), op.aux,
                             op.law, op.flags));
          }
          if (y.v >= sc_.size()) sc_.resize(y.v + 1);
          sc_[y.v] = e;
          return;
        }
        break;
    }
    // Any other reader of a member reads the Concat of its elements.
    vector<ValueId> ins = ins_of(m_, op);
    bool changed = false;
    for (ValueId& v : ins)
      if (member(v)) {
        v = concat(elems(v), m_.type(v));
        changed = true;
      }
    if (changed) set_ins(m_, oi, ins);
    put(oi);
  }

  // An If: its branches, then K results in place of each member result.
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
        e.push_back(add_value(m_, scalar_like(m_.out(op, k))));
      const uint32_t ov = m_.out(op, k).v;
      if (ov >= sc_.size()) sc_.resize(ov + 1);
      sc_[ov] = e;
      added.insert(added.end(), e.begin(), e.end());
    }
    if (oi.v >= if_pos_.size()) if_pos_.resize(oi.v + 1);
    if_pos_[oi.v] = pos;
    for (int b = 0; b < op.n_regions; ++b) rewrite_region(op.region_id(b));
    for (auto it = pos.rbegin(); it != pos.rend(); ++it)
      outs.erase(outs.begin() + *it);
    outs.insert(outs.end(), added.begin(), added.end());
    if (!pos.empty()) set_outs(m_, oi, outs);
    put(oi);
  }

  // The Yield of the loop body or of an If branch with member positions:
  // the scalars of each such position after the other values.
  void rewrite_yield(OpId oi, RegionId r) {
    const Op op = m_.op(oi);
    vector<int> pos;
    const OpId owner = I_.region_owner[r.v];
    if (owner == w_.loop) {
      pos.push_back(w_.slot);
    } else if (owner.v < if_pos_.size() && !if_pos_[owner.v].empty()) {
      pos = if_pos_[owner.v];
    }
    vector<ValueId> ins = ins_of(m_, op);
    vector<ValueId> added;
    for (int k : pos) {
      const vector<ValueId> e = elems(ins[(size_t)k]);
      added.insert(added.end(), e.begin(), e.end());
    }
    for (auto it = pos.rbegin(); it != pos.rend(); ++it)
      ins.erase(ins.begin() + *it);
    ins.insert(ins.end(), added.begin(), added.end());
    // A non-member value in a member position, and any other member that
    // the Yield passes on, read their elements above.
    for (ValueId& v : ins)
      if (member(v)) v = concat(elems(v), m_.type(v));
    if (!pos.empty() || ins != ins_of(m_, op)) set_ins(m_, oi, ins);
    put(oi);
  }

  // categorical_logit_lpmf(y | x) of a member x: x[y] - log_sum_exp(x),
  // after a cold If that runs the kernel when the kernel would reject.
  ValueId categorical(OpId oi) {
    const Op op = m_.op(oi);
    const ValueId y = m_.in(op, 0), xv = m_.in(op, 1);
    const vector<ValueId> x = elems(xv);
    const int64_t n = w_.n;
    // Stan Math's check_finite: x - x is 0 for a finite element and NaN for
    // any other, and the sum of those is NaN when one is.
    ValueId nonfinite_sum;
    for (int64_t k = 0; k < n; ++k) {
      const ValueId d = emit(OpKind::Binary, (uint16_t)BinaryOp::Sub,
                             {x[(size_t)k], x[(size_t)k]}, Type::scalar());
      nonfinite_sum = k == 0 ? d
                             : emit(OpKind::Binary, (uint16_t)BinaryOp::Add,
                                    {nonfinite_sum, d}, Type::scalar());
    }
    ValueId bad = emit(OpKind::Cmp, (uint16_t)CmpOp::Ne,
                       {nonfinite_sum, const_f64(0.0)}, Type::scalar(Elem::I1));
    // The outcome: an integer value read as a real, in 1..K.
    ValueId yi = y;
    if (const OpId d = I_.def(y); d.valid()) {
      const Op c = m_.op(d);
      if (c.kind == OpKind::Cast && (CastOp)c.sub == CastOp::ToF64 &&
          m_.type(m_.in(c, 0)).elem == Elem::I32)
        yi = m_.in(c, 0);
    }
    int64_t lo = 0, hi = 0;
    if (!(index_bounds(m_, I_, y, &lo, &hi) && lo >= 1 && hi <= n)) {
      const ValueId below = emit(OpKind::Cmp, (uint16_t)CmpOp::Lt,
                                 {y, const_f64(1.0)}, Type::scalar(Elem::I1));
      const ValueId above =
          emit(OpKind::Cmp, (uint16_t)CmpOp::Gt, {y, const_f64((double)n)},
               Type::scalar(Elem::I1));
      bad = emit(OpKind::Binary, (uint16_t)BinaryOp::Or, {bad, below},
                 Type::scalar(Elem::I1));
      bad = emit(OpKind::Binary, (uint16_t)BinaryOp::Or, {bad, above},
                 Type::scalar(Elem::I1));
    }
    // The cold branch: the kernel on the Concat of the elements, which
    // throws. Its value is not read, and its site has no pullback: an
    // unread call of a kernel with one is a sink of the activity analysis,
    // whose reverse would run on every trip (compute_activity).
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
      vector<OpId>* saved = cur_;
      cur_ = &cold;
      const ValueId c = concat(x, m_.type(xv));
      const ValueId lp = add_value(m_, m_.type(m_.out(op, 0)));
      put(add_op(m_, OpKind::CallKernel, op.sub, {y, c}, {lp}, cold_sid, op.law,
                 op.flags | kMayThrow));
      put(add_op(m_, OpKind::Yield, 0, {}, {}));
      cur_ = saved;
      m_.region(rt).ops = std::move(cold);
      m_.region(re).ops = {add_op(m_, OpKind::Yield, 0, {}, {})};
    }
    const OpId guard = add_op(m_, OpKind::If, 0, {bad}, {});
    m_.set_op_region(guard, rt, 2);
    put(guard);
    // The value. A propto call keeps every term: the logits are autodiff.
    // Element y - 1: the same tests as an index read as y - 1 makes.
    const ValueId sel = select_elem(x, IndexForm{yi, -1});
    // The cold guard above already threw if any x[k] is non-finite, so emit
    // the scalar log_sum_exp inline without redundant non-finite checks.
    const Type out_t = scalar_like(m_.out(op, 0));
    const ValueId lse =
        emit_inline_short_lse(m_, *cur_, x, out_t, /*known_finite=*/true);
    return emit(OpKind::Binary, (uint16_t)BinaryOp::Sub, {sel, lse}, out_t);
  }

 public:
  // The constant vectors that guard_index made, which the caller puts at
  // the start of the function.
  vector<OpId> guard_ops_;

 private:
  Module& m_;
  const FnInfo& I_;
  const Web& w_;
  Remap& rm_;
  vector<std::pair<int64_t, ValueId>>& guards_;
  vector<OpId>* cur_ = nullptr;
  vector<vector<ValueId>> sc_;
  vector<vector<int>> if_pos_;
  // By site: the copy without a pullback that the cold branch calls.
  vector<uint32_t> cold_sites_;
};

// Returns true when `op` is a single-argument log_sum_exp reduction.
bool is_lse_reduce(const Module& m, const Op& op) {
  if (op.kind == OpKind::Reduce && (ReduceOp)op.sub == ReduceOp::LogSumExp &&
      op.n_in == 1 && op.n_out == 1)
    return true;
  if (op.kind == OpKind::CallKernel &&
      (KernelCall)op.sub == KernelCall::Forward && op.n_in == 1 &&
      op.n_out == 1 && op.n_regions == 0 && !(op.flags & kEffect) &&
      m.site(op.site_id()).opcode == OP_LOG_SUM_EXP)
    return true;
  return false;
}

#if defined(__GNUC__) || defined(__clang__)
#define STANLI_SROA_COLD __attribute__((noinline, cold))
#else
#define STANLI_SROA_COLD
#endif

// Inline scalar log_sum_exp(elems[0..K-1]) matching short_lse_row order with
// exact non-finite / all-(-Inf) safety: when m is +/-Inf with no NaN, routes
// 0 adjoint through Select to a constant +/-Inf so neither forward nor reverse
// ever produces NaN from (-Inf) - (-Inf) or 1/0. When any element is NaN
// (including elem[0], which poisons mx), keeps the differentiable main path
// active (with finite m_safe = 0 when mx is non-finite) so NaN propagates to
// every element's gradient, matching short_lse and stan::math::log_sum_exp.
STANLI_SROA_COLD ValueId emit_inline_short_lse(Module& m, vector<OpId>& out,
                                               const vector<ValueId>& elems,
                                               Type out_type,
                                               bool known_finite) {
  const int64_t K = (int64_t)elems.size();
  auto emit = [&](OpKind kind, uint16_t sub, const vector<ValueId>& ins, Type t,
                  uint32_t aux = 0, uint8_t law = 0, uint8_t flags = 0) {
    const ValueId y = add_value(m, t);
    out.push_back(add_op(m, kind, sub, ins, {y}, aux, law, flags));
    return y;
  };
  auto cf64 = [&](double x) {
    const auto [oi, y] = new_const(m, Type::scalar(), &x);
    out.push_back(oi);
    return y;
  };
  auto cbool = [&](bool x) {
    const double d = x ? 1.0 : 0.0;
    const auto [oi, y] = new_const(m, Type::scalar(Elem::I1), &d);
    out.push_back(oi);
    return y;
  };
  if (K == 1) return elems[0];
  Type st = Type::scalar(Elem::F64);
  st.flags = out_type.flags & kStaticVar;
  if (known_finite && K == 2) {
    // Branchless exact 2-way log_sum_exp (avoids BinaryOp::LogSumExp's
    // unpredictable branches on x86-64 while keeping full cancellation safety).
    const ValueId gt = emit(OpKind::Cmp, (uint16_t)CmpOp::Gt,
                            {elems[1], elems[0]}, Type::scalar(Elem::I1));
    const ValueId mx = emit(OpKind::Select, 0, {gt, elems[1], elems[0]}, st);
    const ValueId mn = emit(OpKind::Select, 0, {gt, elems[0], elems[1]}, st);
    const ValueId d =
        emit(OpKind::Binary, (uint16_t)BinaryOp::Sub, {mn, mx}, st);
    const ValueId e = emit(OpKind::Unary, (uint16_t)UnaryOp::Exp, {d}, st);
    const ValueId lp = emit(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {e}, st);
    return emit(OpKind::Binary, (uint16_t)BinaryOp::Add, {mx, lp}, st);
  }
  ValueId mx = elems[0];
  for (int64_t k = 1; k < K; ++k) {
    const ValueId gt = emit(OpKind::Cmp, (uint16_t)CmpOp::Gt,
                            {elems[(size_t)k], mx}, Type::scalar(Elem::I1));
    mx = emit(OpKind::Select, 0, {gt, elems[(size_t)k], mx}, st);
  }
  ValueId zero{};
  ValueId use_main{};
  ValueId m_safe = mx;
  if (!known_finite) {
    zero = cf64(0.0);
    const ValueId m_diff =
        emit(OpKind::Binary, (uint16_t)BinaryOp::Sub, {mx, mx}, Type::scalar());
    const ValueId m_fin = emit(OpKind::Cmp, (uint16_t)CmpOp::Eq, {m_diff, zero},
                               Type::scalar(Elem::I1));
    ValueId any_nan = cbool(false);
    for (int64_t k = 0; k < K; ++k) {
      const ValueId is_n =
          emit(OpKind::Cmp, (uint16_t)CmpOp::Ne,
               {elems[(size_t)k], elems[(size_t)k]}, Type::scalar(Elem::I1));
      any_nan = emit(OpKind::Binary, (uint16_t)BinaryOp::Or, {any_nan, is_n},
                     Type::scalar(Elem::I1));
    }
    use_main = emit(OpKind::Binary, (uint16_t)BinaryOp::Or, {m_fin, any_nan},
                    Type::scalar(Elem::I1));
    m_safe = emit(OpKind::Select, 0, {m_fin, mx, zero}, st);
  }
  ValueId val_fin;
  if (K == 2) {
    // Route through BinaryOp::LogSumExp (stan::math::log_sum_exp + lse2_rule)
    // for exact 2-way accuracy without cancellation from 1 - e/(1+e). Guard
    // operands with use_main so all-(-Inf) / +/-Inf (no NaN) lanes stay
    // NaN-free while any NaN propagates through both forward and reverse.
    const ValueId a_safe =
        emit(OpKind::Select, 0, {use_main, elems[0], zero}, st);
    const ValueId b_safe =
        emit(OpKind::Select, 0, {use_main, elems[1], zero}, st);
    val_fin = emit(OpKind::Binary, (uint16_t)BinaryOp::LogSumExp,
                   {a_safe, b_safe}, st);
  } else {
    ValueId sum;
    for (int64_t k = 0; k < K; ++k) {
      const ValueId d_raw = emit(OpKind::Binary, (uint16_t)BinaryOp::Sub,
                                 {elems[(size_t)k], m_safe}, st);
      const ValueId d =
          known_finite ? d_raw
                       : emit(OpKind::Select, 0, {use_main, d_raw, zero}, st);
      const ValueId e = emit(OpKind::Unary, (uint16_t)UnaryOp::Exp, {d}, st);
      sum = k == 0
                ? e
                : emit(OpKind::Binary, (uint16_t)BinaryOp::Add, {sum, e}, st);
    }
    const ValueId l = emit(OpKind::Unary, (uint16_t)UnaryOp::Log, {sum}, st);
    val_fin = emit(OpKind::Binary, (uint16_t)BinaryOp::Add, {m_safe, l}, st);
  }
  if (known_finite) return val_fin;
  const ValueId pos_inf = cf64(std::numeric_limits<double>::infinity());
  const ValueId neg_inf = cf64(-std::numeric_limits<double>::infinity());
  const ValueId m_pos = emit(OpKind::Cmp, (uint16_t)CmpOp::Gt, {mx, zero},
                             Type::scalar(Elem::I1));
  const ValueId inf_sel =
      emit(OpKind::Select, 0, {m_pos, pos_inf, neg_inf}, Type::scalar());
  return emit(OpKind::Select, 0, {use_main, val_fin, inf_sel}, st);
}

// Checks whether `idx` equals `k_iv` (0-based) or `k_iv - 1` (1-based).
bool matches_inner_iv(const Module& m, const FnInfo& I, ValueId idx,
                      ValueId k_iv, int64_t base_lo) {
  if (base_lo == 0 && idx == k_iv) return true;
  if (base_lo == 1) {
    const OpId d = I.def(idx);
    if (!d.valid()) return false;
    const Op op = m.op(d);
    double c = 0.0;
    if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::ISub &&
        m.in(op, 0) == k_iv && const_scalar(m, I, m.in(op, 1), &c) && c == 1.0)
      return true;
  }
  return false;
}

// Whether an inner For body has only ops that can safely unroll and run inside
// a forward kForBlock loop (no nested loops, no stateful kernels, no
// Print/Rng).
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
  // Dead carried slots (innermost outer loop first) that only forward the
  // overwritten accumulator through enclosing For loops to a dead result.
  std::vector<std::pair<OpId, int>> drop_chain;
  std::vector<uint32_t> web;
  int lse_users = 0;
};

std::vector<std::pair<OpId, int>> find_dead_drop_chain(const Module& m,
                                                       const FnInfo& I,
                                                       OpId outer_oi,
                                                       int outer_slot) {
  std::vector<std::pair<OpId, int>> chain;
  OpId cur_loop = outer_oi;
  int cur_slot = outer_slot;
  for (int depth = 0; depth < 16; ++depth) {
    chain.push_back({cur_loop, cur_slot});
    const Op loop = m.op(cur_loop);
    const ValueId out = m.out(loop, cur_slot);
    if (I.n_uses(out) == 0) return chain;
    if (I.users[out.v].size() != 1) return {};
    const auto [ui, uk] = I.users[out.v][0];
    const Op uop = m.op(ui);
    if (uop.kind != OpKind::Yield) return {};
    const RegionId ur = I.op_region[ui.v];
    if (!ur.valid() || I.in_pullback[ur.v]) return {};
    const OpId enc_oi = I.region_owner[ur.v];
    if (!enc_oi.valid() || enc_oi == cur_loop) return {};
    const Op enc = m.op(enc_oi);
    if (enc.kind != OpKind::For || enc.n_regions != 1 ||
        (enc.law & (kForReverse | kForBlock | kForChunkReduce)))
      return {};
    const Region& ebr = m.region(ur);
    if (ebr.ops.empty() || ebr.ops.back() != ui ||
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
  for (OpId outer_oi : I.ops) {
    const Op outer = m.op(outer_oi);
    if (outer.kind != OpKind::For || outer.n_regions != 1 ||
        (outer.law & (kForReverse | kForBlock | kForChunkReduce)) ||
        I.in_pullback[I.op_region[outer_oi.v].v])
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
          !const_scalar(m, I, m.in(inner, 1), &dhi))
        continue;
      if (dlo != std::trunc(dlo) || dhi != std::trunc(dhi)) continue;
      const int64_t lo = (int64_t)dlo, hi = (int64_t)dhi;
      const int64_t K = hi - lo + 1;
      constexpr int64_t kLocalLseInlineMaxLen = 64;
      constexpr int64_t kLocalLseMaxUnrollOps = 1024;
      if ((lo != 0 && lo != 1) || K < min_k || K > kLocalLseInlineMaxLen)
        continue;
      const ValueId inner_out = m.out(inner, 0);
      const Type& vt = m.type(inner_out);
      if (vt.elem != Elem::F64 || vt.rank != 1 || vt.size() != K) continue;
      const RegionId inner_body = inner.region_id(0);
      const Region& ibr = m.region(inner_body);
      if (ibr.args.size() != 2 || ibr.ops.size() < 2 || ibr.ops.size() > 64)
        continue;
      if (K > kShortLogSumExp &&
          K * static_cast<int64_t>(ibr.ops.size()) > kLocalLseMaxUnrollOps)
        continue;
      // For K > kShortLogSumExp (9..64), avoid unrolling LDA-style loops whose
      // inner body performs dynamic outer-loop-dependent index gathers into
      // Log: vectorize_for_interp's OP_GATHER + OP_REDUCE_ROWS runs faster
      // than unrolling K dynamic gathers inside kForBlock, whereas mixture
      // loops with loop-invariant parameters (normal_mixture_k K=9..64) hoist
      // all per-component ops and gain ~3x.
      if (K > kShortLogSumExp) {
        const ValueId outer_iv = obr.args.empty() ? ValueId{} : obr.args[0];
        bool has_dyn_outer_log_gather = false;
        for (OpId boi : ibr.ops) {
          const Op bop = m.op(boi);
          if (bop.kind == OpKind::Unary && (UnaryOp)bop.sub == UnaryOp::Log &&
              bop.n_in == 1) {
            const OpId ed = I.def(m.in(bop, 0));
            if (ed.valid() && m.op(ed).kind == OpKind::Extract &&
                m.op(ed).n_in == 2) {
              const ValueId idx = m.in(m.op(ed), 1);
              const RegionId ir = I.def_region[idx.v];
              if (idx == outer_iv ||
                  (ir.valid() && (ir == outer_body || ir == inner_body))) {
                // Distinguish dynamic outer-indexed gather (e.g.
                // theta[doc[n], k]) from loop-invariant k-only indexing
                // (e.g. theta[k]).
                bool uses_outer_var = false;
                vector<ValueId> work{idx};
                for (uint32_t sv : seen_list) seen_mark[sv] = 0;
                seen_list.clear();
                while (!work.empty() && !uses_outer_var) {
                  const ValueId cur = work.back();
                  work.pop_back();
                  if (seen_mark[cur.v]) continue;
                  seen_mark[cur.v] = 1;
                  seen_list.push_back(cur.v);
                  if (cur == outer_iv) {
                    uses_outer_var = true;
                    break;
                  }
                  const OpId cd = I.def(cur);
                  if (!cd.valid()) continue;
                  const RegionId cdr = I.op_region[cd.v];
                  if (cdr != outer_body && cdr != inner_body) continue;
                  const Op cop = m.op(cd);
                  for (int j = 0; j < cop.n_in; ++j)
                    work.push_back(m.in(cop, j));
                }
                if (uses_outer_var) {
                  has_dyn_outer_log_gather = true;
                  break;
                }
              }
            }
          }
        }
        if (has_dyn_outer_log_gather) continue;
      }
      const Op yop = m.op(ibr.ops.back());
      if (yop.kind != OpKind::Yield || yop.n_in != 1) continue;
      const ValueId k_iv = ibr.args[0], cur_vec = ibr.args[1];
      const ValueId res_vec = m.in(yop, 0);
      const OpId res_def = I.def(res_vec);
      if (!res_def.valid() || I.op_region[res_def.v] != inner_body) continue;
      const Op ins_op = m.op(res_def);
      if (ins_op.kind != OpKind::Insert || ins_op.n_in != 3 ||
          (ins_op.law & (kInsertRun | kInsertSaveOld)) ||
          m.in(ins_op, 0) != cur_vec ||
          !matches_inner_iv(m, I, m.in(ins_op, 1), k_iv, lo) ||
          len(m, m.in(ins_op, 2)) != 1)
        continue;
      // cur_vec must only be used as operand 0 of that single Insert.
      if (I.users[cur_vec.v].size() != 1) continue;
      if (!local_inner_body_ok(m, inner_body)) continue;

      // Check whether inner.init is a dead carried slot of outer (possibly
      // forwarded unused through enclosing For loops, as in HMM forward loops)
      // that can be dropped completely.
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

      // Collect elementwise descendants of inner_out inside outer_body;
      // every leaf consumer must be either a LogSumExp reduction or the
      // outer Yield of drop_slot.
      for (uint32_t wv : web_touched) web_set[wv] = 0;
      web_touched.clear();
      vector<uint32_t> web_ord;
      vector<ValueId> work{inner_out};
      web_set[inner_out.v] = 1;
      web_touched.push_back(inner_out.v);
      bool ok = true;
      int lse_users = 0;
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
          if (u.kind == OpKind::Yield && drop_slot >= 0 && k == drop_slot) {
            continue;
          }
          if (u.kind == OpKind::Copy && u.n_in == 1 && u.n_out == 1 &&
              len(m, m.out(u, 0)) == K) {
            const ValueId ov = m.out(u, 0);
            if (!web_set[ov.v]) {
              web_set[ov.v] = 1;
              web_touched.push_back(ov.v);
              web_ord.push_back(ov.v);
              work.push_back(ov);
            }
            continue;
          }
          if (elementwise_kind(u.kind) && u.n_out == 1 &&
              len(m, m.out(u, 0)) == K) {
            bool all_ok = true;
            for (int j = 0; j < u.n_in; ++j) {
              const int64_t l = len(m, m.in(u, j));
              if (l != 1 && l != K) all_ok = false;
              if (l == K && !web_set[m.in(u, j).v]) {
                // Allow invariant/outer length-K vectors (like log(theta))
                // to be extracted at constant indices 0..K-1.
                const RegionId dr = I.def_region[m.in(u, j).v];
                if (dr.valid() && dr == outer_body) all_ok = false;
              }
            }
            if (!all_ok) {
              ok = false;
              break;
            }
            const ValueId ov = m.out(u, 0);
            if (!web_set[ov.v]) {
              web_set[ov.v] = 1;
              web_touched.push_back(ov.v);
              web_ord.push_back(ov.v);
              work.push_back(ov);
            }
            continue;
          }
          ok = false;
          break;
        }
      }
      if (!ok || lse_users == 0) continue;
      // If drop_slot is set, make sure outer's yield actually yields a web
      // member or init_v at drop_slot.
      if (drop_slot >= 0) {
        const Op oy = m.op(obr.ops.back());
        const ValueId yv = m.in(oy, drop_slot);
        if (!web_set[yv.v] && yv != init_v) {
          drop_slot = -1;
          drop_chain.clear();
        }
      }
      LocalShortLseMatch hit;
      hit.outer = outer_oi;
      hit.inner = inner_oi;
      hit.lo = lo;
      hit.hi = hi;
      hit.K = K;
      hit.drop_chain = std::move(drop_chain);
      hit.web = std::move(web_ord);
      hit.lse_users = lse_users;
      return hit;
    }
  }
  return std::nullopt;
}

int lower_local_short_lse_loops(Module& m, uint32_t fn_idx,
                                const PassOptions& opt, int64_t min_k = 1) {
  int done = 0;
  vector<uint8_t> rewritten_outers(m.num_ops(), 0);
  auto mark_rewritten = [&](uint32_t oi) {
    if (oi >= rewritten_outers.size()) rewritten_outers.resize(oi + 1, 0);
    rewritten_outers[oi] = 1;
  };
  for (int round = 0; round < 32; ++round) {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    const auto match = find_local_short_lse(m, I, min_k);
    if (!match) break;
    const LocalShortLseMatch& hit = *match;
    const Op outer = m.op(hit.outer);
    const Op inner = m.op(hit.inner);
    const RegionId outer_body = outer.region_id(0);
    const RegionId inner_body = inner.region_id(0);
    const Region ibr = m.region(inner_body);
    const ValueId k_iv = ibr.args[0];
    const Op yop = m.op(ibr.ops.back());
    const Op ins_op = m.op(I.def(m.in(yop, 0)));
    const OpId ins_oi = I.def(m.in(yop, 0));
    const ValueId elem_val = m.in(ins_op, 2);
    const ValueId inner_out = m.out(inner, 0);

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

    auto extract_elems = [&](vector<OpId>& out, ValueId v) -> vector<ValueId> {
      if (v.v < sc.size() && !sc[v.v].empty()) return sc[v.v];
      vector<ValueId> e;
      Type st = Type::scalar(m.type(v).elem);
      st.flags = m.type(v).flags & kStaticVar;
      for (int64_t k = 0; k < hit.K; ++k) {
        const double dk = (double)k;
        const auto [ci, cv] = new_const(m, Type::scalar(Elem::I32), &dk);
        out.push_back(ci);
        const ValueId ev = add_value(m, st);
        out.push_back(add_op(m, OpKind::Extract, 0, {v, cv}, {ev}));
        e.push_back(ev);
      }
      return e;
    };

    const vector<OpId> old_ops = m.region(outer_body).ops;
    vector<OpId> new_ops;
    for (OpId oi : old_ops) {
      if (oi == hit.inner) {
        // Unroll inner loop body for k = lo..hi directly into outer_body.
        vector<ValueId> elems((size_t)hit.K);
        for (int64_t t = hit.lo; t <= hit.hi; ++t) {
          const double dt = (double)t;
          const auto [ci, k_const] = new_const(m, m.type(k_iv), &dt);
          new_ops.push_back(ci);
          pass_detail::DenseValueMap vmap;
          vmap[k_iv.v] = k_const;
          for (size_t j = 0; j + 1 < ibr.ops.size(); ++j) {
            const OpId boi = ibr.ops[j];
            if (boi == ins_oi) continue;
            new_ops.push_back(pass_detail::clone_op(m, boi, vmap));
          }
          elems[(size_t)(t - hit.lo)] = vmap.get_or(elem_val.v, elem_val);
        }
        set_sc(inner_out.v, std::move(elems));
        continue;
      }
      const Op op = m.op(oi);
      if (op.kind == OpKind::Copy && op.n_out == 1 && is_web(m.out(op, 0))) {
        set_sc(m.out(op, 0).v, extract_elems(new_ops, m.in(op, 0)));
        continue;
      }
      if (elementwise_kind(op.kind) && op.n_out == 1 && is_web(m.out(op, 0))) {
        const ValueId y = m.out(op, 0);
        Type st = Type::scalar(m.type(y).elem);
        st.flags = m.type(y).flags & kStaticVar;
        vector<vector<ValueId>> opnd;
        for (int j = 0; j < op.n_in; ++j) {
          const ValueId v = m.in(op, j);
          // Check scalarization map before len == 1 so K == 1 webs resolve
          // to their scalarized element instead of the removed inner output.
          if (v.v < sc.size() && !sc[v.v].empty())
            opnd.push_back(sc[v.v]);
          else if (len(m, v) == 1)
            opnd.push_back(vector<ValueId>((size_t)hit.K, v));
          else
            opnd.push_back(extract_elems(new_ops, v));
        }
        vector<ValueId> e;
        for (int64_t k = 0; k < hit.K; ++k) {
          vector<ValueId> ins;
          for (int j = 0; j < op.n_in; ++j)
            ins.push_back(opnd[(size_t)j][(size_t)k]);
          const ValueId yk = add_value(m, st);
          new_ops.push_back(
              add_op(m, op.kind, op.sub, ins, {yk}, op.aux, op.law, op.flags));
          e.push_back(yk);
        }
        set_sc(y.v, std::move(e));
        continue;
      }
      if (is_lse_reduce(m, op) && is_web(m.in(op, 0))) {
        const ValueId lse_val = emit_inline_short_lse(
            m, new_ops, sc[m.in(op, 0).v], m.type(m.out(op, 0)));
        rm.set(m.out(op, 0), lse_val);
        continue;
      }
      if (op.kind == OpKind::Yield && !hit.drop_chain.empty()) {
        vector<ValueId> ins = ins_of(m, op);
        ins.erase(ins.begin() + hit.drop_chain[0].second);
        set_ins(m, oi, ins);
        new_ops.push_back(oi);
        continue;
      }
      new_ops.push_back(oi);
    }
    m.region(outer_body).ops = std::move(new_ops);
    for (size_t di = 0; di < hit.drop_chain.size(); ++di) {
      const auto [l_oi, slot] = hit.drop_chain[di];
      const RegionId lbody = m.op(l_oi).region_id(0);
      if (di > 0) {
        const OpId y_oi = m.region(lbody).ops.back();
        vector<ValueId> yins = ins_of(m, m.op(y_oi));
        yins.erase(yins.begin() + slot);
        set_ins(m, y_oi, yins);
      }
      vector<ValueId> ins = ins_of(m, m.op(l_oi));
      ins.erase(ins.begin() + 2 + slot);
      set_ins(m, l_oi, ins);
      vector<ValueId> outs = outs_of(m, m.op(l_oi));
      outs.erase(outs.begin() + slot);
      set_outs(m, l_oi, outs);
      vector<ValueId>& args = m.region(lbody).args;
      args.erase(args.begin() + 1 + slot);
    }
    pass_detail::apply_remap(m, fn_idx, rm);
    mark_rewritten(hit.outer.v);
    ++done;
  }
  if (done > 0) {
    // Hoist loop-invariant constant-index Extracts (e.g. log(theta)[k],
    // mu[k], sigma[k]) out of rewritten outer For loops BEFORE LICM so LICM
    // can also hoist dependent ops/checks (log(sigma[k]), Reject ifs) and
    // reverse AD gives each element a scalar shadow cell (AdjAccum::Whole)
    // instead of a compensated AdjAccum::Index scatter, unlocking
    // kForBlock + kForChunkReduce.
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    const FnInfo I_act = analyze(m, fn_idx, /*activity=*/true);
    Remap log_rm;
    for (OpId li : I.ops) {
      if (li.v >= rewritten_outers.size() || !rewritten_outers[li.v]) continue;
      const Op loop = m.op(li);
      if (loop.kind != OpKind::For || loop.n_regions != 1 ||
          (loop.law & kForReverse) || loop.n_out != 0)
        continue;
      const RegionId body = loop.region_id(0);
      const RegionId parent = I.op_region[li.v];
      vector<OpId> hoisted;
      vector<OpId> kept;
      for (OpId boi : m.region(body).ops) {
        const Op bop = m.op(boi);
        double c = 0.0;
        if (bop.kind == OpKind::Extract && bop.n_in == 2 && bop.n_out == 1 &&
            !(bop.flags & kMayThrow) &&
            len(m, bop.n_out ? m.out(bop, 0) : ValueId{}) == 1 &&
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
        const auto it = std::find(pops.begin(), pops.end(), li);
        pops.insert(it, hoisted.begin(), hoisted.end());
      }
      // Hoist Unary(Log, Extract(base, idx)) out of rewritten loops when base
      // is a loop-invariant simplex-constrained vector whose length is much
      // smaller than the loop's trip count (e.g. ldaK5's log(theta[doc[n], k])
      // and log(phi[k, w[n]])). To avoid differentiating unvisited entries
      // (which could turn an unused 0.0 simplex entry into 0/0 = NaN in OP_LOGV
      // backward), a pure-data pre-loop records `used[j] = 1` for every index
      // actually accessed by the hoisted Extracts and feeds
      // `Select(used, base, 1.0)` into `Unary(Log, ...)`. Unvisited entries
      // therefore evaluate log(1.0) = 0 with exact 0.0 adjoint.
      int64_t llo = 0, lhi = -1;
      const int64_t trips =
          pass_detail::for_bounds(m, I, loop, &llo, &lhi) && lhi >= llo
              ? (lhi - llo + 1)
              : -1;
      // Copy ops by value: building the used-mask pre-loop calls
      // m.regions.emplace_back(), which can reallocate m.regions and dangle a
      // reference to m.region(body).ops.
      const vector<OpId> bops = m.region(body).ops;
      bool body_straight_line = trips > 0 && !m.region(body).args.empty();
      for (OpId boi : bops) {
        const Op bop = m.op(boi);
        if (pass_detail::is_loop(bop.kind) || bop.kind == OpKind::If ||
            bop.kind == OpKind::Reject || bop.kind == OpKind::FatalError ||
            bop.kind == OpKind::Print || bop.kind == OpKind::Rng) {
          body_straight_line = false;
          break;
        }
      }
      if (!body_straight_line) continue;
      const ValueId body_iv = m.region(body).args[0];

      const auto is_simplex_def = [&](ValueId base) {
        const OpId d = I.def(base);
        if (!d.valid()) return false;
        const Op dop = m.op(d);
        return dop.kind == OpKind::CallKernel &&
               (KernelCall)dop.sub == KernelCall::Forward &&
               m.site(dop.site_id()).opcode == OP_CONSTRAIN_SIMPLEX;
      };
      // Returns true if `cvec` is a Const vector whose elements are all finite
      // integers representable in int32_t (making Cast(ToI32, Extract(cvec, i))
      // guaranteed non-throwing).
      const auto is_const_i32_vec = [&](ValueId cvec) -> bool {
        const OpId d = I.def(cvec);
        if (!d.valid()) return false;
        const Op dop = m.op(d);
        if (dop.kind != OpKind::Const) return false;
        const int64_t n = len(m, cvec);
        for (int64_t i = 0; i < n; ++i) {
          const double x = m.pool[dop.aux + (size_t)i];
          if (!std::isfinite(x) || x != std::trunc(x) || x < (double)INT_MIN ||
              x > (double)INT_MAX)
            return false;
        }
        return true;
      };
      // Checks whether `v`'s backward slice inside `body` is pure non-active
      // data depending only on `body_iv` and loop-invariant values (allowing
      // CheckIndex to be unwrapped and Cast(ToI32) of proven int32 Const vec
      // extracts in the non-throwing used-mask pre-loop).
      const auto slice_ok = [&](ValueId root, vector<uint8_t>& need,
                                vector<uint32_t>& need_list) -> bool {
        if (root == body_iv) return true;
        if (!I.def_region[root.v].valid() ||
            !I.within(I.def_region[root.v], body))
          return !I_act.act(root);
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
            const bool safe_cast =
                dop.kind == OpKind::Cast && (CastOp)dop.sub == CastOp::ToI32 &&
                dop.n_in == 1 && I.def(m.in(dop, 0)).valid() &&
                m.op(I.def(m.in(dop, 0))).kind == OpKind::Extract &&
                is_const_i32_vec(m.in(m.op(I.def(m.in(dop, 0))), 0));
            if (!safe_cast) return false;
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
      // Statically evaluates a pure index expression `root` for trip `t` when
      // all leaves are `body_iv` or OpKind::Const values. Returns false if any
      // op is unsupported, non-constant, out-of-bounds, or throws.
      std::function<bool(ValueId, int64_t, int64_t*)> eval_const_idx;
      eval_const_idx = [&](ValueId v, int64_t t, int64_t* out) -> bool {
        if (v == body_iv) {
          *out = t;
          return true;
        }
        double cs = 0.0;
        if (const_scalar(m, I, v, &cs)) {
          if (!std::isfinite(cs) || cs != std::trunc(cs) ||
              cs < (double)INT_MIN || cs > (double)INT_MAX)
            return false;
          *out = (int64_t)cs;
          return true;
        }
        const OpId doi = I.def(v);
        if (!doi.valid() || I.def_region[v.v] != body) return false;
        const Op dop = m.op(doi);
        if (dop.kind == OpKind::CheckIndex && dop.n_in == 1) {
          int64_t x = 0;
          if (!eval_const_idx(m.in(dop, 0), t, &x)) return false;
          const int64_t lo_b = 1;
          const int64_t hi_b = (int64_t)dop.aux;
          if (hi_b > 0 && (x < lo_b || x > hi_b)) return false;
          *out = x;
          return true;
        }
        if (dop.kind == OpKind::Cast && (CastOp)dop.sub == CastOp::ToI32 &&
            dop.n_in == 1)
          return eval_const_idx(m.in(dop, 0), t, out);
        if (dop.kind == OpKind::Extract && dop.n_in == 2) {
          const ValueId arr = m.in(dop, 0);
          const OpId ad = I.def(arr);
          if (!ad.valid() || m.op(ad).kind != OpKind::Const) return false;
          int64_t ai = 0;
          if (!eval_const_idx(m.in(dop, 1), t, &ai)) return false;
          if (ai < 0 || ai >= len(m, arr)) return false;
          const double x = m.pool[m.op(ad).aux + (size_t)ai];
          if (!std::isfinite(x) || x != std::trunc(x) || x < (double)INT_MIN ||
              x > (double)INT_MAX)
            return false;
          *out = (int64_t)x;
          return true;
        }
        if (dop.kind == OpKind::Binary && dop.n_in == 2) {
          int64_t a = 0, b = 0;
          if (!eval_const_idx(m.in(dop, 0), t, &a) ||
              !eval_const_idx(m.in(dop, 1), t, &b))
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
        size_t log_bi;
        size_t ext_bi;
        OpId ext_oi;
        ValueId base;
        ValueId idx;
        ValueId log_out;
        ValueId ext_out;
        uint32_t ext_aux;
        uint8_t ext_law;
        uint8_t ext_flags;
      };
      vector<HoistSite> sites;
      vector<ValueId> base_order;
      vector<size_t> base_slot(m.types.size(), ~size_t{0});
      vector<uint8_t> slice_ops(m.num_ops(), 0);
      vector<uint8_t> local_need(m.num_ops(), 0);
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
        const ValueId base = m.in(eop, 0);
        const ValueId idx = m.in(eop, 1);
        const int64_t blen = len(m, base);
        if (blen <= 1 || !is_simplex_def(base) || trips < blen * 2 ||
            !I.def_region[base.v].valid() ||
            I.within(I.def_region[base.v], body))
          continue;
        // Skip loop-invariant indices (LICM already hoists Extract + Log as
        // scalar ops with zero vector overhead and never touches other lanes).
        if (!I.def_region[idx.v].valid() ||
            !I.within(I.def_region[idx.v], body))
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

      // Check static full coverage per base: if every element 0..blen-1 is
      // proven to be accessed at least once (and no trip throws in
      // eval_const_idx), emit Unary(Log, base) directly with zero runtime
      // overhead. Otherwise, build ONE shared pure-data pre-loop marking
      // used[slot][idx] = 1 for every accessed index and guard Log with
      // Select(used, base, 1.0).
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
            for (int64_t t = llo; t <= lhi; ++t) {
              int64_t idx_val = 0;
              if (!eval_const_idx(hs.idx, t, &idx_val) || idx_val < 0 ||
                  idx_val >= blen) {
                ok = false;
                break;
              }
              if (!cov[(size_t)idx_val]) {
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
      vector<ValueId> lbase_of(m.types.size());
      if (!scan_bases.empty()) {
        vector<ValueId> used_inits;
        vector<ValueId> used_args;
        used_inits.reserve(scan_bases.size());
        used_args.reserve(scan_bases.size());
        const double d_false = 0.0, d_true = 1.0, d_zero = 0.0, d_one = 1.0;
        const auto [c0_oi, c_false] =
            new_const(m, Type::scalar(Elem::I1), &d_false);
        const auto [c1_oi, c_true] =
            new_const(m, Type::scalar(Elem::I1), &d_true);
        const auto [iz_oi, i_zero] =
            new_const(m, Type::scalar(Elem::I32), &d_zero);
        const auto [f1_oi, f_one] =
            new_const(m, Type::scalar(Elem::F64), &d_one);
        pre_ops.push_back(c0_oi);
        pre_ops.push_back(c1_oi);
        pre_ops.push_back(iz_oi);
        pre_ops.push_back(f1_oi);
        for (ValueId base : scan_bases) {
          const Type u_type = Type::vec(len(m, base), Elem::I1);
          const ValueId u_init = add_value(m, u_type);
          pre_ops.push_back(
              add_op(m, OpKind::Broadcast, 0, {c_false}, {u_init}));
          used_inits.push_back(u_init);
          used_args.push_back(add_value(m, u_type));
        }
        const RegionId scan_reg{(uint32_t)m.regions.size()};
        m.regions.emplace_back();
        const ValueId scan_iv = add_value(m, m.type(body_iv));
        m.region(scan_reg).args.push_back(scan_iv);
        for (ValueId ua : used_args) m.region(scan_reg).args.push_back(ua);

        pass_detail::DenseValueMap vmap;
        vmap[body_iv.v] = scan_iv;
        vector<OpId> scan_ops;
        for (OpId boi : bops) {
          if (!slice_ops[boi.v]) continue;
          const Op bop = m.op(boi);
          if (bop.kind == OpKind::CheckIndex) {
            const ValueId src = m.in(bop, 0);
            vmap[m.out(bop, 0).v] = vmap.get_or(src.v, src);
            continue;
          }
          scan_ops.push_back(pass_detail::clone_op(m, boi, vmap));
        }
        vector<ValueId> used_cur = used_args;
        for (const HoistSite& s : sites) {
          const int slot = base_scan_slot[base_slot[s.base.v]];
          if (slot < 0) continue;
          const ValueId idx_v = vmap.get_or(s.idx.v, s.idx);
          const int64_t blen = len(m, s.base);
          const double dblen = (double)blen;
          const auto [bl_oi, i_blen] =
              new_const(m, Type::scalar(Elem::I32), &dblen);
          scan_ops.push_back(bl_oi);
          const ValueId ge0 = add_value(m, Type::scalar(Elem::I1));
          scan_ops.push_back(add_op(m, OpKind::Cmp, (uint16_t)CmpOp::Ge,
                                    {idx_v, i_zero}, {ge0}));
          const ValueId ltN = add_value(m, Type::scalar(Elem::I1));
          scan_ops.push_back(add_op(m, OpKind::Cmp, (uint16_t)CmpOp::Lt,
                                    {idx_v, i_blen}, {ltN}));
          const ValueId inb = add_value(m, Type::scalar(Elem::I1));
          scan_ops.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::And,
                                    {ge0, ltN}, {inb}));
          const ValueId idx_safe = add_value(m, m.type(idx_v));
          scan_ops.push_back(
              add_op(m, OpKind::Select, 0, {inb, idx_v, i_zero}, {idx_safe}));
          const ValueId old_u = add_value(m, Type::scalar(Elem::I1));
          scan_ops.push_back(add_op(m, OpKind::Extract, 0,
                                    {used_cur[(size_t)slot], idx_safe},
                                    {old_u}));
          const ValueId new_u = add_value(m, Type::scalar(Elem::I1));
          scan_ops.push_back(
              add_op(m, OpKind::Select, 0, {inb, c_true, old_u}, {new_u}));
          const ValueId next_vec = add_value(m, m.type(used_cur[(size_t)slot]));
          scan_ops.push_back(add_op(m, OpKind::Insert, 0,
                                    {used_cur[(size_t)slot], idx_safe, new_u},
                                    {next_vec}));
          used_cur[(size_t)slot] = next_vec;
        }
        scan_ops.push_back(add_op(m, OpKind::Yield, 0, used_cur, {}));
        m.region(scan_reg).ops = std::move(scan_ops);

        vector<ValueId> scan_ins{m.in(loop, 0), m.in(loop, 1)};
        scan_ins.insert(scan_ins.end(), used_inits.begin(), used_inits.end());
        vector<ValueId> used_outs;
        used_outs.reserve(scan_bases.size());
        for (ValueId base : scan_bases)
          used_outs.push_back(add_value(m, Type::vec(len(m, base), Elem::I1)));
        const OpId scan_for =
            add_op(m, OpKind::For, 0, scan_ins, used_outs, 0, 0, 0);
        m.set_op_region(scan_for, scan_reg, 1);
        pre_ops.push_back(scan_for);

        for (size_t s = 0; s < base_order.size(); ++s) {
          const ValueId base = base_order[s];
          ValueId log_in = base;
          if (!base_full[s]) {
            const ValueId safe_base = add_value(m, m.type(base));
            pre_ops.push_back(
                add_op(m, OpKind::Select, 0,
                       {used_outs[(size_t)base_scan_slot[s]], base, f_one},
                       {safe_base}));
            log_in = safe_base;
          }
          const ValueId lbase = add_value(m, m.type(base));
          pre_ops.push_back(add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Log,
                                   {log_in}, {lbase}));
          lbase_of[base.v] = lbase;
        }
      } else {
        for (ValueId base : base_order) {
          const ValueId lbase = add_value(m, m.type(base));
          pre_ops.push_back(add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Log,
                                   {base}, {lbase}));
          lbase_of[base.v] = lbase;
        }
      }

      vector<size_t> site_at_log_bi(bops.size(), ~size_t{0});
      for (size_t si = 0; si < sites.size(); ++si)
        site_at_log_bi[sites[si].log_bi] = si;
      vector<uint8_t> dead_ext(m.num_ops(), 0);
      bool any_dead_ext = false;
      vector<OpId> kept2;
      kept2.reserve(bops.size());
      for (size_t bi = 0; bi < bops.size(); ++bi) {
        const size_t si = site_at_log_bi[bi];
        if (si != ~size_t{0}) {
          const HoistSite& s = sites[si];
          const ValueId lbase = lbase_of[s.base.v];
          const ValueId lv = add_value(m, m.type(s.log_out));
          kept2.push_back(add_op(m, OpKind::Extract, 0, {lbase, s.idx}, {lv},
                                 s.ext_aux, s.ext_law, s.ext_flags));
          log_rm.set(s.log_out, lv);
          // Safe to drop the original Extract when Log was its sole user and
          // no intervening op between eop and bop has effects or may throw.
          bool can_drop = I.n_uses(s.ext_out) == 1 && s.ext_bi < s.log_bi;
          if (can_drop && (s.ext_flags & (kEffect | kMayThrow))) {
            for (size_t j = s.ext_bi + 1; j < s.log_bi; ++j) {
              if (m.op(bops[j]).flags & (kEffect | kMayThrow)) {
                can_drop = false;
                break;
              }
            }
          }
          if (can_drop) {
            dead_ext[s.ext_oi.v] = 1;
            any_dead_ext = true;
          }
          continue;
        }
        kept2.push_back(bops[bi]);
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
      const auto it = std::find(pops.begin(), pops.end(), li);
      pops.insert(it, pre_ops.begin(), pre_ops.end());
    }
    pass_detail::apply_remap(m, fn_idx, log_rm);
    pass_const_fold_and_licm(m, fn_idx, opt);
    if (opt.cse) pass_cse(m, fn_idx, opt);
    pass_dce_and_cleanup(m, fn_idx);
    pass_detail::mark_block_loops(m, fn_idx);
  }
  return done;
}

// Inline ReduceOp::Sum (law == 0) over a Concat of 1..kShortLogSumExp F64
// scalars into a left-to-right Add chain starting from +0.0 (bitwise identical
// to sum_grouped(..., Plain), including signed-zero semantics).
STANLI_SROA_COLD int inline_short_concat_sums(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
  int done = 0;
  for (RegionId r : I.regions) {
    if (I.in_pullback[r.v]) continue;
    const vector<OpId> old = m.region(r).ops;
    bool changed = false;
    vector<OpId> out;
    out.reserve(old.size());
    for (OpId oi : old) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::Reduce || (ReduceOp)op.sub != ReduceOp::Sum ||
          op.law != 0 || op.n_in != 1 || op.n_out != 1 || op.n_regions != 0) {
        out.push_back(oi);
        continue;
      }
      const ValueId dst = m.out(op, 0);
      const Type dst_t = m.type(dst);
      if (dst_t.elem != Elem::F64 || dst_t.rank != 0) {
        out.push_back(oi);
        continue;
      }
      const OpId ci = I.def(m.in(op, 0));
      if (!ci.valid() || ci.v >= m.num_ops()) {
        out.push_back(oi);
        continue;
      }
      const Op cop = m.op(ci);
      if (cop.kind != OpKind::Concat || cop.n_out != 1 || cop.n_in < 1 ||
          cop.n_in > kShortLogSumExp) {
        out.push_back(oi);
        continue;
      }
      const vector<ValueId> xs = ins_of(m, cop);
      bool all_scalar_f64 = true;
      for (ValueId xv : xs) {
        const Type& xt = m.type(xv);
        if (xt.elem != Elem::F64 || xt.rank != 0 || xt.size() != 1) {
          all_scalar_f64 = false;
          break;
        }
      }
      if (!all_scalar_f64) {
        out.push_back(oi);
        continue;
      }
      const double zero_d = 0.0;
      const auto [zi, z] = new_const(m, Type::scalar(), &zero_d);
      out.push_back(zi);
      ValueId acc = z;
      bool any_var = false;
      for (size_t k = 0; k < xs.size(); ++k) {
        any_var = any_var || m.type(xs[k]).has(kStaticVar);
        const bool last = k + 1 == xs.size();
        Type yt = Type::scalar(Elem::F64);
        yt.flags = any_var ? (dst_t.flags & kStaticVar) : 0;
        const ValueId y = last ? dst : add_value(m, yt);
        out.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Add,
                             {acc, xs[k]}, {y}));
        acc = y;
      }
      changed = true;
      ++done;
    }
    if (changed) m.region(r).ops = std::move(out);
  }
  return done;
}

// Drop dead scalar Extract(Insert(base, idx, val), idx) ops in the same
// non-pullback region: the preceding Insert already bounds-checked the exact
// same index ValueId against the exact same container length, so the unread
// Extract cannot throw a new error.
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
      if (op.kind == OpKind::Extract && op.n_in == 2 && op.n_out == 1 &&
          op.n_regions == 0 && !(op.flags & (kEffect | kKeepUnread)) &&
          I.n_uses(m.out(op, 0)) == 0 && len(m, m.out(op, 0)) == 1 &&
          len(m, m.in(op, 1)) == 1) {
        const OpId di = I.def(m.in(op, 0));
        if (di.valid() && I.op_region[di.v] == r) {
          const Op dop = m.op(di);
          if (dop.kind == OpKind::Insert && dop.n_in == 3 &&
              !(dop.law & (kInsertRun | kInsertSaveOld)) &&
              m.in(dop, 1) == m.in(op, 1) &&
              len(m, m.in(dop, 0)) == len(m, m.in(op, 0))) {
            changed = true;
            ++done;
            continue;
          }
        }
      }
      kept.push_back(oi);
    }
    if (changed) m.region(r).ops = std::move(kept);
  }
  return done;
}

// Eliminate For-carried rank-1 F64 slots that are purely write-only (never
// read inside or after the loop, only updated via single-element Insert, Copy,
// and nested If yields). Bounds checks are preserved for any Insert whose
// index is not statically proven inside [0, n).
STANLI_SROA_COLD int drop_write_only_carried_slots(
    Module& m, uint32_t fn_idx, vector<std::pair<int64_t, ValueId>>& guards,
    vector<OpId>& wo_guard_ops) {
  int done = 0;
  vector<uint8_t> member;
  vector<uint32_t> member_touched;
  vector<uint8_t> drop_op;
  vector<uint32_t> drop_touched;
  for (int round = 0; round < 32; ++round) {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    bool changed = false;
    for (OpId li : I.ops) {
      const Op loop = m.op(li);
      if (loop.kind != OpKind::For || loop.n_regions != 1 ||
          (loop.law & (kForReverse | kForBlock | kForChunkReduce)) ||
          I.in_pullback[I.op_region[li.v].v])
        continue;
      const RegionId body = loop.region_id(0);
      const Region& br = m.region(body);
      if (br.args.size() != (size_t)loop.n_out + 1 ||
          loop.n_in != loop.n_out + 2 || br.ops.empty() ||
          m.op(br.ops.back()).kind != OpKind::Yield)
        continue;
      const auto inside = [&](RegionId r) { return I.within(r, body); };
      const auto walked = [&](RegionId r) {
        if (!inside(r) || I.in_pullback[r.v]) return false;
        for (; r != body; r = I.region_parent[r.v]) {
          const OpId owner = I.region_owner[r.v];
          if (!owner.valid() || m.op(owner).kind != OpKind::If) return false;
        }
        return true;
      };
      for (int slot = 0; slot < loop.n_out; ++slot) {
        const ValueId arg = br.args[(size_t)slot + 1];
        const ValueId out = m.out(loop, slot);
        const Type& t = m.type(arg);
        if (t.elem != Elem::F64 || t.rank != 1 || t.size() < 1 ||
            I.n_uses(out) != 0)
          continue;
        const int64_t n = t.size();
        for (uint32_t vid : member_touched) member[vid] = 0;
        member_touched.clear();
        if (member.size() < m.types.size()) member.resize(m.types.size(), 0);
        vector<ValueId> work;
        vector<OpId> dead_inserts;
        vector<OpId> dead_copies;
        vector<std::pair<OpId, int>> dead_if_slots;
        const auto add = [&](ValueId v) -> bool {
          if (v.v >= member.size()) member.resize(v.v + 1, 0);
          if (member[v.v]) return true;
          if (m.type(v).elem != Elem::F64 || m.type(v).rank != 1 ||
              m.type(v).size() != n)
            return false;
          member[v.v] = 1;
          member_touched.push_back(v.v);
          work.push_back(v);
          return true;
        };
        const auto can_join_def = [&](ValueId v) -> bool {
          const OpId d = I.def(v);
          if (!d.valid() || !inside(I.op_region[d.v])) return false;
          const Op op = m.op(d);
          if (op.kind == OpKind::Insert)
            return op.n_in == 3 && !(op.law & (kInsertRun | kInsertSaveOld)) &&
                   len(m, m.in(op, 1)) == 1 && len(m, m.in(op, 2)) == 1 &&
                   m.type(m.in(op, 0)).size() == n;
          if (op.kind == OpKind::Copy)
            return op.n_in == 1 && op.n_out == 1 &&
                   !(op.flags & (kEffect | kMayThrow));
          return false;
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
            if (u.kind == OpKind::Insert) {
              if (k != 0 || (u.law & (kInsertSaveOld | kInsertRun)) ||
                  u.n_in != 3 || len(m, m.in(u, 1)) != 1 ||
                  len(m, m.in(u, 2)) != 1 || m.type(m.in(u, 0)).size() != n ||
                  !add(m.out(u, 0))) {
                ok = false;
                break;
              }
              dead_inserts.push_back(ui);
              ++n_inserts;
            } else if (u.kind == OpKind::Copy) {
              if (k != 0 || u.n_in != 1 || u.n_out != 1 ||
                  (u.flags & (kEffect | kMayThrow)) || !add(m.out(u, 0))) {
                ok = false;
                break;
              }
              dead_copies.push_back(ui);
            } else if (u.kind == OpKind::Yield) {
              if (ur == body) {
                if (k != slot) {
                  ok = false;
                  break;
                }
              } else {
                const OpId owner = I.region_owner[ur.v];
                if (!owner.valid() || m.op(owner).kind != OpKind::If) {
                  ok = false;
                  break;
                }
                const Op iff = m.op(owner);
                dead_if_slots.push_back({owner, k});
                if (!add(m.out(iff, k))) {
                  ok = false;
                  break;
                }
                for (int b = 0; b < iff.n_regions; ++b) {
                  const Region& rb = m.region(iff, b);
                  const ValueId other = m.in(m.op(rb.ops.back()), k);
                  if (other.v < member.size() && member[other.v]) continue;
                  // Allow loop-invariant values (e.g. initial constant) yielded
                  // on a branch without pulling them into the web.
                  const RegionId dr = I.def_region[other.v];
                  if (!dr.valid() || !inside(dr)) continue;
                  if (can_join_def(other) && add(other)) continue;
                  ok = false;
                  break;
                }
                if (!ok) break;
              }
            } else {
              ok = false;
              break;
            }
          }
        }
        if (!ok || n_inserts == 0) continue;

        for (uint32_t oid : drop_touched) drop_op[oid] = 0;
        drop_touched.clear();
        if (drop_op.size() < m.num_ops()) drop_op.resize(m.num_ops(), 0);
        auto mark_drop = [&](OpId oi) {
          if (oi.v >= drop_op.size()) drop_op.resize(oi.v + 1, 0);
          if (!drop_op[oi.v]) {
            drop_op[oi.v] = 1;
            drop_touched.push_back(oi.v);
          }
        };
        for (OpId oi : dead_inserts) mark_drop(oi);
        for (OpId oi : dead_copies) mark_drop(oi);
        for (uint32_t vid : member_touched) {
          const OpId d = I.def(ValueId{vid});
          if (!d.valid() || !inside(I.op_region[d.v])) continue;
          const Op dop = m.op(d);
          if (dop.kind == OpKind::Insert || dop.kind == OpKind::Copy)
            mark_drop(d);
        }

        // Deduplicate and group dead (If, slot) pairs descending per If
        // without pulling in extra std::sort/__introsort instantiations.
        vector<std::pair<OpId, int>> uniq_if_slots;
        for (const auto& p : dead_if_slots) {
          if (std::find(uniq_if_slots.begin(), uniq_if_slots.end(), p) ==
              uniq_if_slots.end())
            uniq_if_slots.push_back(p);
        }

        ValueId guard_vec{};
        const auto get_guard_vec = [&]() {
          if (guard_vec.valid()) return guard_vec;
          for (const auto& kv : guards) {
            if (kv.first == n) {
              guard_vec = kv.second;
              return guard_vec;
            }
          }
          const vector<double> zeros((size_t)n, 0.0);
          const auto [ci, g] =
              new_const(m, Type::vec((int32_t)n), zeros.data());
          wo_guard_ops.push_back(ci);
          guards.push_back({n, g});
          guard_vec = g;
          return guard_vec;
        };

        vector<uint8_t> if_done(uniq_if_slots.size(), 0);
        for (size_t i = 0; i < uniq_if_slots.size(); ++i) {
          if (if_done[i]) continue;
          const OpId if_oi = uniq_if_slots[i].first;
          const Op iff = m.op(if_oi);
          vector<int> slots;
          for (size_t j = i; j < uniq_if_slots.size(); ++j) {
            if (uniq_if_slots[j].first == if_oi) {
              if_done[j] = 1;
              slots.push_back(uniq_if_slots[j].second);
            }
          }
          // Erase strictly from highest slot index to lowest.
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
              if (dop.kind == OpKind::Insert && (dop.flags & kMayThrow)) {
                const ValueId idx = m.in(dop, 1);
                int64_t lo = 0, hi = 0;
                if (!(index_bounds(m, I, idx, &lo, &hi) && lo >= 0 && hi < n)) {
                  const ValueId gv = get_guard_vec();
                  const ValueId dummy = add_value(m, Type::scalar());
                  kept.push_back(add_op(m, OpKind::Extract, 0, {gv, idx},
                                        {dummy}, 0, 0,
                                        kMayThrow | kKeepUnread));
                }
              }
              rchanged = true;
              continue;
            }
            kept.push_back(oi);
          }
          if (rchanged) m.region(r).ops = std::move(kept);
        }

        const OpId fy = m.region(body).ops.back();
        vector<ValueId> fy_ins = ins_of(m, m.op(fy));
        fy_ins.erase(fy_ins.begin() + slot);
        set_ins(m, fy, fy_ins);
        vector<ValueId> l_ins = ins_of(m, m.op(li));
        l_ins.erase(l_ins.begin() + 2 + slot);
        set_ins(m, li, l_ins);
        vector<ValueId> l_outs = outs_of(m, m.op(li));
        l_outs.erase(l_outs.begin() + slot);
        set_outs(m, li, l_outs);
        vector<ValueId>& l_args = m.region(body).args;
        l_args.erase(l_args.begin() + 1 + slot);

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

// Recursively extracts scalar lane k from v, expanding pure single-use
// elementwise Binary ops and constant-offset Gathers in hit_r so short-vector
// loops become pure scalar (unlocking kForBlock).
STANLI_SROA_COLD ValueId emit_scalar_lane(
    Module& m, const FnInfo& I, RegionId hit_r, const vector<OpId>& old,
    size_t cs_pos, vector<OpId>& clear_throw, vector<OpId>& out, ValueId v,
    int64_t k, int depth) {
  const auto emit_c_i32 = [&](int64_t val) {
    const double d = (double)val;
    const auto [ci, cv] = new_const(m, Type::scalar(Elem::I32), &d);
    out.push_back(ci);
    return cv;
  };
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
      const ValueId lhs = m.in(op, 0);
      const ValueId rhs = m.in(op, 1);
      const ValueId a =
          emit_scalar_lane(m, I, hit_r, old, cs_pos, clear_throw, out, lhs,
                           len(m, lhs) == 1 ? 0 : k, depth + 1);
      const ValueId b =
          emit_scalar_lane(m, I, hit_r, old, cs_pos, clear_throw, out, rhs,
                           len(m, rhs) == 1 ? 0 : k, depth + 1);
      Type st = Type::scalar(Elem::F64);
      st.flags = m.type(m.out(op, 0)).flags & kStaticVar;
      const ValueId y = add_value(m, st);
      out.push_back(add_op(m, OpKind::Binary, op.sub, {a, b}, {y}, op.aux,
                           op.law, op.flags));
      return y;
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
          const ValueId cv = m.in(iop, side);
          const ValueId sv = m.in(iop, 1 - side);
          const OpId cd = I.def(cv);
          if (cd.valid() && m.op(cd).kind == OpKind::Const && len(m, cv) == M &&
              m.type(cv).elem == Elem::I32 && len(m, sv) == 1 &&
              m.type(sv).elem == Elem::I32) {
            bool all_ok = true;
            for (int64_t j = 0; j < M; ++j) {
              const double oj = m.pool[m.op(cd).aux + (size_t)j];
              if (!std::isfinite(oj) || oj != std::trunc(oj) ||
                  std::fabs(oj) > 1e9) {
                all_ok = false;
                break;
              }
            }
            if (all_ok) {
              bool can_move = !(op.flags & kMayThrow);
              if (!can_move) {
                const auto cs_it =
                    old.begin() + static_cast<std::ptrdiff_t>(cs_pos);
                auto it = std::find(old.begin(), cs_it, d);
                if (it != cs_it) {
                  can_move = true;
                  for (++it; it != cs_it; ++it) {
                    const Op mid = m.op(*it);
                    if ((mid.flags & (kEffect | kMayThrow)) ||
                        mid.n_regions != 0) {
                      can_move = false;
                      break;
                    }
                  }
                }
              }
              if (can_move) {
                const double off = m.pool[m.op(cd).aux + (size_t)k];
                const ValueId off_v = emit_c_i32((int64_t)off);
                const ValueId idx_k = add_value(m, Type::scalar(Elem::I32));
                out.push_back(add_op(m, OpKind::Binary,
                                     (uint16_t)BinaryOp::IAdd, {off_v, sv},
                                     {idx_k}));
                Type st = Type::scalar(Elem::F64);
                st.flags = m.type(m.in(op, 0)).flags & kStaticVar;
                const ValueId y = add_value(m, st);
                out.push_back(add_op(m, OpKind::Extract, 0,
                                     {m.in(op, 0), idx_k}, {y}, 0, 0,
                                     op.flags & kMayThrow));
                // Defer clearing kMayThrow until after all lanes are emitted
                // so sibling Gather checks still observe original flags.
                if ((op.flags & kMayThrow) && k + 1 == M)
                  clear_throw.push_back(d);
                return y;
              }
            }
          }
        }
      }
    }
  }
  const ValueId kv = emit_c_i32(k);
  Type st = Type::scalar(Elem::F64);
  st.flags = m.type(v).flags & kStaticVar;
  const ValueId ek = add_value(m, st);
  out.push_back(add_op(m, OpKind::Extract, 0, {v, kv}, {ek}));
  return ek;
}

// Inline short 1D OP_CUMSUM + Concat (total length 1..kShortLogSumExp) when
// every consumer of Concat is a scalar Extract, ReduceOp::LogSumExp (or
// OP_LOG_SUM_EXP), or law=0 ReduceOp::Sum in the same non-pullback region.
// Rewrites one Concat at a time to keep code size minimal and avoid
// vector-of-vector scratch structures.
STANLI_SROA_COLD int inline_short_concat_cumsum_lse(
    Module& m, uint32_t fn_idx, vector<std::pair<int64_t, ValueId>>& guards,
    vector<OpId>& guard_ops) {
  int done = 0;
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
        if (dst_t.elem != Elem::F64 || dst_t.rank != 1 || dst_t.size() < 1 ||
            dst_t.size() > kShortLogSumExp)
          continue;
        int64_t total = 0;
        bool parts_ok = true;
        bool has_cs = false;
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId pv = m.in(op, k);
          const Type& pt = m.type(pv);
          if (pt.elem == Elem::F64 && pt.rank == 0 && pt.size() == 1) {
            ++total;
            continue;
          }
          const OpId di = I.def(pv);
          if (!di.valid() || di.v >= m.num_ops() || I.op_region[di.v] != r) {
            parts_ok = false;
            break;
          }
          const Op dop = m.op(di);
          if (dop.kind != OpKind::CallKernel ||
              (KernelCall)dop.sub != KernelCall::Forward || dop.n_in != 1 ||
              dop.n_out != 1 || dop.n_regions != 0 ||
              (dop.flags & (kEffect | kKeepUnread)) ||
              m.site(dop.site_id()).opcode != OP_CUMSUM ||
              m.site(dop.site_id()).idata.size() == 3 || pt.elem != Elem::F64 ||
              pt.rank != 1 || pt.size() < 1 || pt.size() > kShortLogSumExp ||
              I.users[pv.v].size() != 1 || I.users[pv.v][0].first != oi ||
              m.type(m.in(dop, 0)).elem != Elem::F64 ||
              m.type(m.in(dop, 0)).rank != 1 ||
              m.type(m.in(dop, 0)).size() != pt.size()) {
            parts_ok = false;
            break;
          }
          total += pt.size();
          has_cs = true;
        }
        if (!has_cs || !parts_ok || total != dst_t.size() ||
            I.users[dst.v].empty())
          continue;
        bool users_ok = true;
        for (const auto& [ui, uk] : I.users[dst.v]) {
          if (uk != 0 || I.op_region[ui.v] != r) {
            users_ok = false;
            break;
          }
          const Op u = m.op(ui);
          if (u.flags & (kEffect | kKeepUnread)) {
            users_ok = false;
            break;
          }
          const bool ok_ext = u.kind == OpKind::Extract && u.n_in == 2 &&
                              u.n_out == 1 && u.n_regions == 0 &&
                              len(m, m.out(u, 0)) == 1 &&
                              len(m, m.in(u, 1)) == 1 &&
                              m.type(m.out(u, 0)).elem == Elem::F64 &&
                              (m.type(m.in(u, 1)).elem == Elem::I32 ||
                               m.type(m.in(u, 1)).elem == Elem::F64);
          const bool ok_lse = is_lse_reduce(m, u) &&
                              m.type(m.out(u, 0)).elem == Elem::F64 &&
                              m.type(m.out(u, 0)).rank == 0;
          const bool ok_sum = u.kind == OpKind::Reduce &&
                              (ReduceOp)u.sub == ReduceOp::Sum && u.law == 0 &&
                              u.n_in == 1 && u.n_out == 1 && u.n_regions == 0 &&
                              m.type(m.out(u, 0)).elem == Elem::F64 &&
                              m.type(m.out(u, 0)).rank == 0;
          if (!ok_ext && !ok_lse && !ok_sum) {
            users_ok = false;
            break;
          }
        }
        if (!users_ok) continue;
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
    vector<ValueId> elems;
    elems.reserve((size_t)hit_K);
    vector<std::pair<OpId, vector<ValueId>>> cs_map;
    Remap rm;

    auto emit_guard = [&](ValueId idx) {
      int64_t lo = 0, hi = 0;
      if (index_bounds(m, I, idx, &lo, &hi) && lo >= 0 && hi < hit_K) return;
      ValueId gv{};
      for (const auto& kv : guards)
        if (kv.first == hit_K) gv = kv.second;
      if (!gv.valid()) {
        const vector<double> zeros((size_t)hit_K, 0.0);
        const auto [zi, g] =
            new_const(m, Type::vec((int32_t)hit_K), zeros.data());
        guard_ops.push_back(zi);
        guards.push_back({hit_K, g});
        gv = g;
      }
      out.push_back(add_op(m, OpKind::Extract, 0, {gv, idx},
                           {add_value(m, Type::scalar())}, 0, 0,
                           kMayThrow | kKeepUnread));
    };

    for (size_t pos = 0; pos < old.size(); ++pos) {
      const OpId oi = old[pos];
      if (std::find(part_cs.begin(), part_cs.end(), oi) != part_cs.end()) {
        const Op op = m.op(oi);
        const ValueId src = m.in(op, 0);
        const Type cs_t = m.type(m.out(op, 0));
        const int64_t M = cs_t.size();
        const double zero_d = 0.0;
        const auto [zi, z] = new_const(m, Type::scalar(), &zero_d);
        out.push_back(zi);
        ValueId acc = z;
        bool any_var = false;
        vector<ValueId> ce;
        ce.reserve((size_t)M);
        vector<OpId> clear_throw;
        for (int64_t k = 0; k < M; ++k) {
          const ValueId ek = emit_scalar_lane(m, I, hit_r, old, pos,
                                              clear_throw, out, src, k, 0);
          any_var = any_var || m.type(ek).has(kStaticVar);
          Type yt = Type::scalar(Elem::F64);
          yt.flags = any_var ? (cs_t.flags & kStaticVar) : 0;
          const ValueId y = add_value(m, yt);
          out.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Add,
                               {acc, ek}, {y}));
          acc = y;
          ce.push_back(y);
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
          for (const auto& [coi, ce] : cs_map) {
            if (coi == part_cs[k]) {
              elems.insert(elems.end(), ce.begin(), ce.end());
              break;
            }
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
            continue;
          }
          if (u.flags & kMayThrow) emit_guard(idx);
          if (hit_K == 1) {
            rm.set(dst, elems[0]);
            continue;
          }
          const IndexForm f = index_form(m, I, idx);
          const Elem ie = m.type(f.x).elem;
          ValueId cur = elems[0];
          bool any_var = m.type(elems[0]).has(kStaticVar);
          for (int64_t k = 1; k < hit_K; ++k) {
            const double ck = (double)(k - f.off);
            const auto [ci_k, cv] = new_const(m, Type::scalar(ie), &ck);
            out.push_back(ci_k);
            const ValueId eq = add_value(m, Type::scalar(Elem::I1));
            out.push_back(
                add_op(m, OpKind::Cmp, (uint16_t)CmpOp::Eq, {f.x, cv}, {eq}));
            any_var = any_var || m.type(elems[(size_t)k]).has(kStaticVar);
            Type yt = Type::scalar(Elem::F64);
            yt.flags = any_var ? (dst_t.flags & kStaticVar) : 0;
            const ValueId y = (k + 1 == hit_K) ? dst : add_value(m, yt);
            out.push_back(
                add_op(m, OpKind::Select, 0, {eq, elems[(size_t)k], cur}, {y}));
            cur = y;
          }
          continue;
        }
        if (is_lse_reduce(m, u)) {
          rm.set(dst, emit_inline_short_lse(m, out, elems, dst_t,
                                            /*known_finite=*/false));
          continue;
        }
        const double zero_d = 0.0;
        const auto [zi, z] = new_const(m, Type::scalar(), &zero_d);
        out.push_back(zi);
        ValueId acc = z;
        bool any_var = false;
        for (size_t k = 0; k < elems.size(); ++k) {
          any_var = any_var || m.type(elems[k]).has(kStaticVar);
          Type yt = Type::scalar(Elem::F64);
          yt.flags = any_var ? (dst_t.flags & kStaticVar) : 0;
          const ValueId y = (k + 1 == elems.size()) ? dst : add_value(m, yt);
          out.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Add,
                               {acc, elems[k]}, {y}));
          acc = y;
        }
        continue;
      }
      out.push_back(oi);
    }
    m.region(hit_r).ops = std::move(out);
    pass_detail::apply_remap(m, fn_idx, rm);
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
  // One web at a time: each rewrite changes the loops that the next one
  // reads. A loop has a few carried slots, so this ends quickly.
  for (int round = 0; round < 64; ++round) {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    std::optional<Web> web;
    for (OpId li : I.ops) {
      const Op op = m.op(li);
      if (op.kind != OpKind::For || op.n_regions != 1 ||
          (op.law & (kForReverse | kForBlock | kForChunkReduce)) ||
          I.in_pullback[I.op_region[li.v].v])
        continue;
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
  vector<OpId> wo_guard_ops;
  extra += drop_write_only_carried_slots(m, fn_idx, guards, wo_guard_ops);
  extra += inline_short_concat_sums(m, fn_idx);
  const int cs_lse =
      inline_short_concat_cumsum_lse(m, fn_idx, guards, wo_guard_ops);
  extra += cs_lse;
  if (!wo_guard_ops.empty()) {
    vector<OpId>& top = m.region(m.functions[fn_idx].body).ops;
    top.insert(top.begin(), wo_guard_ops.begin(), wo_guard_ops.end());
  }
  if (extra > 0) pass_dce_and_cleanup(m, fn_idx);
  if (cs_lse > 0) pass_detail::mark_block_loops(m, fn_idx);
  return done;
}

}  // namespace ir
}  // namespace stanli
