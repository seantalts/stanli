// Compile-time optimization passes on StanLIR (stanli/stanlir_passes.hpp).
//
// The passes rewrite one function before build_reverse_ad. They share a few
// rules:
//
// Values. A rewritten op keeps the ValueIds and Types of its results; a
// value that a rewrite makes equal to another is renamed through a Remap,
// which every operand and result of the function then follows. So
// kStaticVar never changes on a surviving value. (Nothing after
// construction reads kStaticVar: the fmax tie law is stored in Op::law.)
//
// Effects. An op with kEffect or kMayThrow stays unless a proof removes it:
// a CheckIndex or index whose range is proved (prove_no_throw), an op that
// evaluated without an exception on the data it always reads (fold), a
// branch or loop trip that cannot run, or an Insert that an identical
// index overwrites before any other effect.
//
// Adjoints. Each use of a value adds its contribution to the value's
// adjoint cell, in reverse order. A rewrite that merges two
// parameter-dependent values, or hoists one out of a loop, sums those
// contributions in a different grouping. Default refuses
// such rewrites for parameter-dependent F64 values; Fast allows them.
// Default makes two exceptions: adjoints that are whole numbers (Cse), and
// the adjoint of a loop-invariant scalar that a vectorized loop reads on
// every trip, or of an element that it gathers on two trips
// (pass_vectorize_for_interp).
#include <stanli/debug_switch.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanli_jit.h>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_passes.hpp>
#include "stanlir_passes_internal.hpp"

#include <stanli/stanlir_verify.hpp>
#include <stanli/stanlir_stage.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <memory>
#include <string>
#include <unordered_map>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

using namespace pass_detail;

namespace {

using std::vector;

// ---------------------------------------------------------------------------
// Construction

void set_ins(Module& m, OpId oi, const vector<ValueId>& ins) {
  const Op op = m.op(oi);
  if (ins.size() <= op.n_in) {
    for (size_t k = 0; k < ins.size(); ++k)
      m.operands[op.first_in + (uint32_t)k] = ins[k];
    m.set_op_inputs(oi, op.first_in, (uint16_t)ins.size());
  } else {
    const uint32_t first = (uint32_t)m.operands.size();
    m.operands.insert(m.operands.end(), ins.begin(), ins.end());
    m.set_op_inputs(oi, first, (uint16_t)ins.size());
  }
}

void set_outs(Module& m, OpId oi, const vector<ValueId>& outs) {
  const Op op = m.op(oi);
  if (outs.size() <= op.n_out) {
    for (size_t k = 0; k < outs.size(); ++k)
      m.operands[op.first_out + (uint32_t)k] = outs[k];
    m.set_op_outputs(oi, op.first_out, (uint16_t)outs.size());
  } else {
    const uint32_t first = (uint32_t)m.operands.size();
    m.operands.insert(m.operands.end(), outs.begin(), outs.end());
    m.set_op_outputs(oi, first, (uint16_t)outs.size());
  }
}

// ---------------------------------------------------------------------------
// Renaming

}  // namespace
namespace pass_detail {
void apply_remap(Module& m, uint32_t fn_idx, const Remap& rm) {
  if (rm.empty()) return;
  walk_region(m, m.functions[fn_idx].body, [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k) {
      if (is_cell_operand(op, k)) continue;
      ValueId& v = m.operands[op.first_in + (uint32_t)k];
      v = rm.get(v);
    }
  });
  for (ValueId& r : m.functions[fn_idx].results) r = rm.get(r);
}
}  // namespace pass_detail
namespace {

// Values whose storage slot in Module::storage_of is shared with another value
// (e.g. an in-place Insert or coalesced container version). Post-AD passes
// never CSE or hoist ops touching aliased storage.
vector<uint8_t> aliased_storage_values(const Module& m) {
  const size_t nv = m.types.size();
  vector<uint8_t> aliased(nv, 0);
  if (m.storage_of.empty()) return aliased;
  const auto root = [&](uint32_t v) {
    while (v < m.storage_of.size() && m.storage_of[v] != v) v = m.storage_of[v];
    return v;
  };
  vector<uint32_t> count(nv, 0);
  for (uint32_t v = 0; v < (uint32_t)nv; ++v) ++count[root(v)];
  for (uint32_t v = 0; v < (uint32_t)nv; ++v)
    if (count[root(v)] > 1) aliased[v] = 1;
  return aliased;
}

// Removes the ops marked in `drop` from every region of the function.
}  // namespace
namespace pass_detail {
int drop_ops(Module& m, uint32_t fn_idx, const vector<uint8_t>& drop) {
  int n = 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId>& ops = m.region(r).ops;
    const size_t before = ops.size();
    ops.erase(std::remove_if(ops.begin(), ops.end(),
                             [&](OpId oi) {
                               return oi.v < drop.size() && drop[oi.v] != 0;
                             }),
              ops.end());
    n += (int)(before - ops.size());
  }
  return n;
}
}  // namespace pass_detail
namespace {

// ---------------------------------------------------------------------------
// Structure of one function

// The (op, operand) reads of each value, grouped by value: users[v] is a
// view of value v's reads, in pre-order.

void info_walk(const Module& m, FnInfo& in, RegionId r, RegionId parent,
               OpId owner, uint32_t depth, bool repeated, bool pullback) {
  in.in_fn[r.v] = 1;
  in.in_pullback[r.v] = pullback ? 1 : 0;
  in.region_parent[r.v] = parent;
  in.region_owner[r.v] = owner;
  in.region_depth[r.v] = depth;
  in.region_repeated[r.v] = repeated ? 1 : 0;
  in.regions.push_back(r);
  for (ValueId a : m.region(r).args) {
    in.def_region[a.v] = r;
    in.is_arg[a.v] = 1;
  }
  const vector<OpId>& ops = m.region(r).ops;
  for (uint32_t pos = 0; pos < ops.size(); ++pos) {
    const OpId oi = ops[pos];
    const Op op = m.op(oi);
    in.ops.push_back(oi);
    in.op_region[oi.v] = r;
    in.op_pos[oi.v] = pos;
    for (int k = 0; k < op.n_in; ++k) ++in.uses[m.in(op, k).v];
    for (int k = 0; k < op.n_out; ++k) {
      const ValueId y = m.out(op, k);
      in.def_op[y.v] = oi;
      in.def_region[y.v] = r;
    }
    for (int k = 0; k < op.n_regions; ++k)
      info_walk(m, in, op.region_id(k), r, oi, depth + 1,
                repeated || is_loop(op.kind),
                pullback || op.kind == OpKind::CustomVjp);
  }
}

// The edges of derivative_edges, flooded from the active parameters.
void info_activity(const Module& m, uint32_t fn_idx, FnInfo& in) {
  const size_t nv = m.types.size();
  // The edges grouped by source value (a counting sort; two walks).
  vector<uint32_t> start(nv + 1, 0);
  derivative_edges(m, in, [&](ValueId a, ValueId) { ++start[a.v + 1]; });
  for (size_t v = 0; v < nv; ++v) start[v + 1] += start[v];
  vector<uint32_t> to(start[nv]);
  {
    vector<uint32_t> at(start.begin(), start.end() - 1);
    derivative_edges(m, in, [&](ValueId a, ValueId b) { to[at[a.v]++] = b.v; });
  }
  const Function& fn = m.functions[fn_idx];
  vector<uint32_t> stack;
  for (size_t k = 0; k < fn.params.size(); ++k) {
    const bool on = fn.param_active.empty() || fn.param_active.at(k) != 0;
    const ValueId p = fn.params[k];
    if (on && f64(m, p) && !in.active[p.v]) {
      in.active[p.v] = 1;
      stack.push_back(p.v);
    }
  }
  while (!stack.empty()) {
    const uint32_t v = stack.back();
    stack.pop_back();
    for (uint32_t e = start[v]; e < start[v + 1]; ++e)
      if (const uint32_t w = to[e]; !in.active[w]) {
        in.active[w] = 1;
        stack.push_back(w);
      }
  }
}

// `activity`: whether to compute which values derivatives reach (act).
}  // namespace
namespace pass_detail {
FnInfo analyze(const Module& m, uint32_t fn_idx, bool activity) {
  FnInfo in;
  const size_t nv = m.types.size(), nr = m.regions.size(), no = m.num_ops();
  in.def_op.assign(nv, OpId{});
  in.def_region.assign(nv, RegionId{});
  in.is_arg.assign(nv, 0);
  in.is_param.assign(nv, 0);
  in.active.assign(nv, 0);
  in.uses.assign(nv, 0);

  in.region_parent.assign(nr, RegionId{});
  in.region_owner.assign(nr, OpId{});
  in.region_depth.assign(nr, 0);
  in.region_repeated.assign(nr, 0);
  in.in_fn.assign(nr, 0);
  in.in_pullback.assign(nr, 0);
  in.op_region.assign(no, RegionId{});
  in.op_pos.assign(no, 0);
  const Function& fn = m.functions[fn_idx];
  for (ValueId p : fn.params) {
    in.def_region[p.v] = fn.body;
    in.is_param[p.v] = 1;
    in.is_arg[p.v] = 1;
  }
  for (ValueId r : fn.results) ++in.uses[r.v];
  info_walk(m, in, fn.body, RegionId{}, OpId{}, 0, false, false);
  // users: a counting sort of the operand reads by value, in pre-order.
  in.users.start.assign(nv + 1, 0);
  for (OpId oi : in.ops) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k) ++in.users.start[m.in(op, k).v + 1];
  }
  for (size_t v = 0; v < nv; ++v) in.users.start[v + 1] += in.users.start[v];
  in.users.list.resize(in.users.start[nv]);
  {
    vector<uint32_t> at(in.users.start.begin(), in.users.start.end() - 1);
    for (OpId oi : in.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k)
        in.users.list[at[m.in(op, k).v]++] = {oi, k};
    }
  }
  if (activity) info_activity(m, fn_idx, in);
  in.has_activity = activity;
  return in;
}

namespace {
template <typename T>
bool same_ids(const vector<T>& a, const vector<T>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                    [](T x, T y) { return x.v == y.v; });
}
// Whether a and b describe the function alike (activity only when both
// have it).
bool same_info(const FnInfo& a, const FnInfo& b) {
  if (a.has_activity != b.has_activity) return false;
  return same_ids(a.def_op, b.def_op) && same_ids(a.def_region, b.def_region) &&
         a.is_arg == b.is_arg && a.is_param == b.is_param && a.uses == b.uses &&
         a.users.start == b.users.start &&
         std::equal(a.users.list.begin(), a.users.list.end(),
                    b.users.list.begin(), b.users.list.end(),
                    [](const UserLists::Use& x, const UserLists::Use& y) {
                      return x.first == y.first && x.second == y.second;
                    }) &&
         same_ids(a.region_parent, b.region_parent) &&
         same_ids(a.region_owner, b.region_owner) &&
         a.region_depth == b.region_depth &&
         a.region_repeated == b.region_repeated && a.in_fn == b.in_fn &&
         a.in_pullback == b.in_pullback && same_ids(a.op_region, b.op_region) &&
         a.op_pos == b.op_pos && same_ids(a.regions, b.regions) &&
         same_ids(a.ops, b.ops) &&
         (!a.has_activity || !b.has_activity || a.active == b.active);
}
}  // namespace

const FnInfo& AnalysisCache::info(bool activity) {
  if (info_ && !(at_ == stamp())) info_.reset();
  if (!info_) {
    info_ = analyze(m_, fn_, activity);
    at_ = stamp();
    ++builds_;
    return *info_;
  }
  if (verify_ir_enabled() &&
      !same_info(*info_, analyze(m_, fn_, info_->has_activity)))
    throw std::logic_error(
        "StanLIR: a pass changed the IR without reporting it to the "
        "AnalysisCache");
  if (activity && !info_->has_activity) {
    info_activity(m_, fn_, *info_);
    info_->has_activity = true;
  }
  // Facts about constants are cached per pass, which may read other data.
  info_->facts.clear();
  info_->guard_kind.clear();
  info_->prev_guard.clear();
  info_->guard_region_len.clear();
  return *info_;
}
}  // namespace pass_detail
namespace {

// Whether a pass may change how the adjoint of `v` is accumulated.
// Only inactive values may be regrouped freely; active values make only
// the exact merges of whole-number adjoints (Cse's term phases).
bool may_regroup(const FnInfo& I, ValueId v) { return !I.act(v); }

// ---------------------------------------------------------------------------
// Constants and integer ranges

const double* const_data(const Module& m, const FnInfo& I, ValueId v) {
  for (int depth = 0; depth < 16; ++depth) {
    const OpId d = I.def(v);
    if (!d.valid()) return nullptr;
    const Op op = m.op(d);
    if (op.kind == OpKind::Const) return m.pool.data() + op.aux;
    if (op.kind == OpKind::CheckIndex && op.n_in == 1) {
      v = m.in(op, 0);
      continue;
    }
    return nullptr;
  }
  return nullptr;
}

}  // namespace
namespace pass_detail {
bool const_scalar(const Module& m, const FnInfo& I, ValueId v, double* x) {
  const double* p = const_data(m, I, v);
  if (!p || len(m, v) != 1) return false;
  *x = p[0];
  return true;
}
}  // namespace pass_detail
namespace {

// Every element of a constant `v` equals x (as numbers).
bool const_all(const Module& m, const FnInfo& I, ValueId v, double x) {
  const double* p = const_data(m, I, v);
  if (!p) return false;
  const int64_t n = len(m, v);
  if (n < 1) return false;
  for (int64_t k = 0; k < n; ++k)
    if (!(p[k] == x)) return false;
  return true;
}

}  // namespace
namespace pass_detail {
bool for_bounds(const Module& m, const FnInfo& I, const Op& op, int64_t* lo,
                int64_t* hi) {
  double a, b;
  if (op.kind != OpKind::For || (op.law & kForReverse) ||
      !const_scalar(m, I, m.in(op, 0), &a) ||
      !const_scalar(m, I, m.in(op, 1), &b))
    return false;
  const auto x = narrow<int32_t>(a), y = narrow<int32_t>(b);
  if (!x || !y) return false;
  *lo = *x;
  *hi = *y;
  return true;
}
}  // namespace pass_detail
namespace {}  // namespace
namespace pass_detail {
bool affine_of(const Module& m, const FnInfo& I, ValueId v, Affine* out,
               int depth) {
  if (depth > 32 || m.type(v).elem != Elem::I32 || len(m, v) != 1) return false;
  double x;
  if (const_scalar(m, I, v, &x)) {
    const auto k = narrow<int32_t>(x);
    if (!k) return false;
    *out = Affine{kNone, 0, *k, 0, 0};
    return true;
  }
  const OpId d = I.def(v);
  if (!d.valid()) {
    const RegionId r = I.region_of(v);
    if (!r.valid() || !I.is_arg[v.v] || I.is_param[v.v]) return false;
    const OpId owner = I.region_owner[r.v];
    if (!owner.valid()) return false;
    const Op fo = m.op(owner);
    int64_t lo, hi;
    if (fo.kind != OpKind::For || m.region(r).args.empty() ||
        m.region(r).args[0] != v || !for_bounds(m, I, fo, &lo, &hi) || lo > hi)
      return false;
    *out = Affine{v.v, 1, 0, lo, hi};
    return true;
  }
  const Op op = m.op(d);
  if ((op.kind == OpKind::Copy || op.kind == OpKind::CheckIndex) &&
      op.n_in == 1)
    return affine_of(m, I, m.in(op, 0), out, depth + 1);
  if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::INeg) {
    Affine a;
    if (!affine_of(m, I, m.in(op, 0), &a, depth + 1)) return false;
    a.coef = -a.coef;
    a.off = -a.off;
    *out = a;
    return a.sane();
  }
  if (op.kind != OpKind::Binary || op.n_in != 2) return false;
  const BinaryOp bop = (BinaryOp)op.sub;
  if (bop != BinaryOp::IAdd && bop != BinaryOp::ISub && bop != BinaryOp::IMul)
    return false;
  Affine a, b;
  if (!affine_of(m, I, m.in(op, 0), &a, depth + 1) ||
      !affine_of(m, I, m.in(op, 1), &b, depth + 1))
    return false;
  if (a.iv != kNone && b.iv != kNone && a.iv != b.iv) return false;
  Affine r = a.iv != kNone ? a : b;
  if (bop == BinaryOp::IMul) {
    if (a.iv != kNone && b.iv != kNone) return false;
    const int64_t k = a.iv == kNone ? a.off : b.off;
    const Affine& x = a.iv == kNone ? b : a;
    r.coef = x.coef * k;
    r.off = x.off * k;
  } else {
    const int64_t s = bop == BinaryOp::IAdd ? 1 : -1;
    r.coef = a.coef + s * b.coef;
    r.off = a.off + s * b.off;
  }
  if (r.coef == 0) r.iv = kNone;
  if (!r.sane()) return false;
  *out = r;
  return true;
}
}  // namespace pass_detail
namespace {

// The flat element that the index operands [first, first + count) of `op`
// select in a container of type `t`, as an affine form (the interpreter's
// flat_index). False when it cannot be expressed or a per-axis index could
// leave its axis.
bool flat_index_affine(const Module& m, const FnInfo& I, const Op& op,
                       int first, int count, const Type& t, Affine* out) {
  if (count == 1 && t.rank != 1 && len(m, m.in(op, first)) == 1) {
    Affine a;
    if (!affine_of(m, I, m.in(op, first), &a)) return false;
    *out = a;
    return true;
  }
  if (count != t.rank || count < 1) return false;
  Affine acc;
  int64_t stride = 1;
  for (int j = 0; j < count; ++j) {
    const int d = t.layout == 0 ? j : count - 1 - j;
    Affine a;
    if (!affine_of(m, I, m.in(op, first + d), &a)) return false;
    if (a.lo() < 0 || a.hi() >= t.dims[(size_t)d]) return false;
    if (a.iv != kNone && acc.iv != kNone && a.iv != acc.iv) return false;
    if (a.iv != kNone) {
      acc.iv = a.iv;
      acc.ivlo = a.ivlo;
      acc.ivhi = a.ivhi;
    }
    acc.coef += a.coef * stride;
    acc.off += a.off * stride;
    stride *= t.dims[(size_t)d];
  }
  *out = acc;
  return acc.sane();
}

// Whether every index of a single-element Extract or Insert is in range.
bool element_index_in_range(const Module& m, const FnInfo& I, const Op& op,
                            int first, int count, const Type& t) {
  Affine a;
  if (!flat_index_affine(m, I, op, first, count, t, &a)) return false;
  return a.lo() >= 0 && a.hi() < t.size();
}

// The flat constant element, or -1.
}  // namespace
namespace pass_detail {
int64_t const_flat_index(const Module& m, const FnInfo& I, const Op& op,
                         int first, int count, const Type& t) {
  Affine a;
  if (!flat_index_affine(m, I, op, first, count, t, &a) || a.iv != kNone)
    return -1;
  if (a.off < 0 || a.off >= t.size()) return -1;
  return a.off;
}
}  // namespace pass_detail
namespace {

// ---------------------------------------------------------------------------
// Op classes

}  // namespace
namespace pass_detail {
bool stateful_kernel(const Module& m, const Op& op) {
  if (op.kind != OpKind::CallKernel) return false;
  const KernelSite& s = m.sites[op.aux];
  return s.stateful || s.make_state != nullptr;
}

// An op whose results depend only on its operands and which changes
// nothing else (it may still throw).
bool pure_kind(const Module& m, const Op& op) {
  if (op.flags & kEffect) return false;
  if (op.kind == OpKind::Insert && (op.law & kInsertSaveOld)) return false;
  if (op_has_trait(op.kind, kTraitPure)) return true;
  if (op.kind == OpKind::CallKernel) {
    const KernelSite& s = m.sites[op.aux];
    return (KernelCall)op.sub == KernelCall::Forward && s.forward != nullptr &&
           !stateful_kernel(m, op);
  }
  return false;
}
}  // namespace pass_detail
namespace {

// A control op whose regions hold only pure ops (and Yields), none of
// which may throw unless `allow_throw`.
bool pure_subtree(const Module& m, const Op& op, bool allow_throw) {
  for (int k = 0; k < op.n_regions; ++k)
    for (OpId oi : m.region(op, k).ops) {
      const Op x = m.op(oi);
      if (x.kind == OpKind::Yield) continue;
      if (!allow_throw && (x.flags & (kMayThrow | kKeepUnread))) return false;
      if (is_control(x.kind)) {
        if (x.kind == OpKind::For && (x.law & (kForReverse | kLoopPushTrip)))
          return false;
        if (x.kind == OpKind::While && (x.law & kLoopPushTrip)) return false;
        if (x.kind == OpKind::If && (x.law & kIfPushBit)) return false;
        if (!pure_subtree(m, x, allow_throw)) return false;
        continue;
      }
      if (!pure_kind(m, x)) return false;
    }
  return true;
}

// The values that the regions of a control op read from outside it.
void outer_operands(const Module& m, const Op& op, vector<ValueId>* out) {
  std::unordered_set<uint32_t> inside;
  vector<ValueId> reads;
  for (int k = 0; k < op.n_regions; ++k)
    walk_regions(m, op.region_id(k), [&](RegionId r) {
      for (ValueId a : m.region(r).args) inside.insert(a.v);
      for (OpId oi : m.region(r).ops) {
        const Op x = m.op(oi);
        for (int j = 0; j < x.n_out; ++j) inside.insert(m.out(x, j).v);
        for (int j = 0; j < x.n_in; ++j) reads.push_back(m.in(x, j));
      }
    });
  for (ValueId v : reads)
    if (!inside.count(v.v)) out->push_back(v);
}

// Every value that an op reads: its operands and, for a control op, what
// its regions read from outside it.
}  // namespace
namespace pass_detail {
vector<ValueId> all_reads(const Module& m, const Op& op) {
  vector<ValueId> r = ins_of(m, op);
  if (is_control(op.kind)) outer_operands(m, op, &r);
  return r;
}
}  // namespace pass_detail
namespace {

// ---------------------------------------------------------------------------
// Proofs that an op cannot throw

// A Gather or ScatterAdd whose constant indices are all in range.
bool gather_indices_in_range(const Module& m, const FnInfo& I, const Op& op) {
  const ValueId idx = m.in(op, 1);
  const int64_t size =
      op.kind == OpKind::Gather ? len(m, m.in(op, 0)) : len(m, m.out(op, 0));
  const double* p = const_data(m, I, idx);
  if (!p) return false;
  bool ok = true;
  for (int64_t k = 0, n = len(m, idx); ok && k < n; ++k)
    ok = p[k] == std::trunc(p[k]) && p[k] >= 0 && p[k] < size;
  if (op.kind == OpKind::Gather && (op.law & kGatherRun))
    ok = ok && p[0] + (double)len(m, m.out(op, 0)) <= (double)size;
  if (op.kind == OpKind::ScatterAdd) {
    const int64_t lv = len(m, m.in(op, 2));
    ok = ok && (lv == 1 || lv >= len(m, idx));
  }
  return ok;
}

// Proves the exact Stan Math no-throw bound predicate on scalar/elementwise
// values:
//   is_lower && !strict : !(v <  bound)  (i.e. v >= bound or v is NaN)
//   is_lower &&  strict : !(v <= bound)  (i.e. v >  bound or v is NaN)
//  !is_lower && !strict : !(v >  bound)  (i.e. v <= bound or v is NaN)
//  !is_lower &&  strict : !(v >= bound)  (i.e. v <  bound or v is NaN)
// Stan Math's log1p(x) throws only on x < -1 and log1m(x) throws only on x > 1
// (both return NaN without throwing on NaN, matching std::log1p(NaN) and
// block_log1m_unchecked(NaN)).
// Constants (const_data) explicitly reject NaN so NaN literals never clear
// domain checks, and BinaryOp::Div requires a strictly-signed denominator
// (strict=true) to exclude both +0.0 and -0.0.
// Facts that the ops computing v prove, whatever guards surround v. A
// caller asks for the columns it needs (`want`), and each column follows
// the ops that its rules name, to its own depth:
//   kNotInf  every non-NaN element of v is finite, so 0 * v cannot be NaN
//            (6 ops deep);
//   kMaxAbs  a bound on |v| whenever v is finite, so that scaling a finite
//            v cannot overflow (8 ops deep; +Inf when unbounded).
enum DeriveColumn : uint8_t { kNotInf = 1, kMaxAbs = 2 };
struct DerivedFacts {
  bool not_inf = false;
  double max_abs = INFINITY;
};

DerivedFacts derive_facts(const Module& m, const FnInfo& I, ValueId v,
                          uint8_t want, int depth = 0);

DerivedFacts derive_facts_unmasked(const Module& m, const FnInfo& I, ValueId v,
                                   uint8_t want, int depth) {
  constexpr double kInf = INFINITY;
  DerivedFacts r;
  if (const double* p = const_data(m, I, v)) {
    const int64_t n = len(m, v);
    r.not_inf = true;
    for (int64_t k = 0; r.not_inf && k < n; ++k)
      r.not_inf = std::isfinite(p[k]);
    if (n == 1) r.max_abs = std::isfinite(p[0]) ? std::fabs(p[0]) : kInf;
    return r;
  }
  const OpId d = I.def(v);
  if (!d.valid()) return r;
  const Op op = m.op(d);
  const auto in = [&](int k, uint8_t w) {
    return derive_facts(m, I, m.in(op, k), w, depth + 1);
  };
  // A bound on f(a) from the bound b on |a|.
  const auto from_max = [&](double (*f)(double)) {
    if (want & kMaxAbs) r.max_abs = f(in(0, kMaxAbs).max_abs);
    return r;
  };
  if (op.kind == OpKind::Unary && op.n_in == 1) {
    switch ((UnaryOp)op.sub) {
      case UnaryOp::InvLogit:
      case UnaryOp::Tanh:
      case UnaryOp::Erf:
      case UnaryOp::Sin:
      case UnaryOp::Cos:
        r.not_inf = true;
        r.max_abs = 1.0;
        return r;
      case UnaryOp::Erfc:
        r.not_inf = true;
        r.max_abs = 4.0;
        return r;
      case UnaryOp::Atan:
      case UnaryOp::Asin:
      case UnaryOp::Acos:
        r.max_abs = 4.0;
        return r;
      case UnaryOp::Log:
      case UnaryOp::Log1p:
      case UnaryOp::Log1m:
      case UnaryOp::Logit:
        r.max_abs = 750.0;
        return r;
      case UnaryOp::Table:
        r.not_inf = op.aux == OP_PHI_APPROX || op.aux == OP_PHI;
        return r;
      case UnaryOp::Neg:
      case UnaryOp::Fabs:
        return in(0, want);
      case UnaryOp::Sqrt:
        return from_max(
            [](double b) { return std::isfinite(b) ? std::sqrt(b) : 1.4e154; });
      case UnaryOp::Floor:
      case UnaryOp::Ceil:
      case UnaryOp::Trunc:
      case UnaryOp::Round:
        return from_max(
            [](double b) { return std::isfinite(b) ? b + 1.0 : INFINITY; });
      case UnaryOp::Lgamma:
        // For finite lgamma(x) with |x| <= b <= 1e80, |lgamma(x)| <=
        // b * ln(max(b, 1)) + 1000 <= b * 200 + 1000 (handles both x > 0 and
        // non-integer negative IEEE-754 doubles via reflection formula).
        return from_max([](double b) {
          return (std::isfinite(b) && b <= 1e80) ? (b * 200.0 + 1000.0)
                                                 : INFINITY;
        });
      default:
        return r;
    }
  }
  if (op.kind == OpKind::CallKernel && op.aux < m.sites.size()) {
    switch (m.sites[op.aux].opcode) {
      case OP_INV_LOGIT:
      case OP_TANHV:
      case OP_PHI_APPROX:
      case OP_PHI:
        r.not_inf = true;
        return r;
      default:
        return r;
    }
  }
  if ((op.kind == OpKind::Extract && op.n_in >= 2) ||
      (op.kind == OpKind::Gather && op.n_in >= 2) ||
      (op.kind == OpKind::Broadcast && op.n_in == 1) ||
      (op.kind == OpKind::Copy && op.n_in == 1)) {
    if (want & kNotInf) r.not_inf = in(0, kNotInf).not_inf;
    return r;
  }
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    if (!(want & kMaxAbs)) return r;
    const BinaryOp bop = (BinaryOp)op.sub;
    if (bop == BinaryOp::Add || bop == BinaryOp::Sub || bop == BinaryOp::Mul) {
      const double a = in(0, kMaxAbs).max_abs, b = in(1, kMaxAbs).max_abs;
      if (std::isfinite(a) && std::isfinite(b))
        r.max_abs = bop == BinaryOp::Mul ? a * b : a + b;
    } else if (bop == BinaryOp::Div) {
      double denom = 0.0;
      if (const_scalar(m, I, m.in(op, 1), &denom) && std::isfinite(denom) &&
          denom != 0.0) {
        const double a = in(0, kMaxAbs).max_abs;
        if (std::isfinite(a)) r.max_abs = a / std::fabs(denom);
      }
    }
    return r;
  }
  if (op.kind == OpKind::Select && op.n_in == 3) {
    const DerivedFacts a = in(1, want), b = in(2, want);
    r.not_inf = a.not_inf && b.not_inf;
    if (std::isfinite(a.max_abs) && std::isfinite(b.max_abs))
      r.max_abs = std::max(a.max_abs, b.max_abs);
    return r;
  }
  return r;
}

DerivedFacts derive_facts(const Module& m, const FnInfo& I, ValueId v,
                          uint8_t want, int depth) {
  if (depth > 6) want &= (uint8_t)~kNotInf;
  if (depth > 8) want &= (uint8_t)~kMaxAbs;
  DerivedFacts r;
  if (!want) return r;
  const DerivedFacts f = derive_facts_unmasked(m, I, v, want, depth);
  if (want & kNotInf) r.not_inf = f.not_inf;
  if (want & kMaxAbs) r.max_abs = f.max_abs;
  return r;
}

bool value_never_inf(const Module& m, const FnInfo& I, ValueId v) {
  return derive_facts(m, I, v, kNotInf).not_inf;
}

bool prove_bound_at(const Module& m, const FnInfo& I, OpId at_oi, ValueId x,
                    bool is_lower, double bound, bool strict = false,
                    int depth = 0, OpId hoist_root = {}, OpId hoist_to = {});

// Returns known element data for a Const or a data Arg backed by m.data_pool.
const double* const_or_data_ptr(const Module& m, const FnInfo& I, ValueId v,
                                const double* data = nullptr,
                                int64_t data_size = 0) {
  if (const double* p = const_data(m, I, v)) return p;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }
  if (!data) return nullptr;
  const OpId d = I.def(v);
  if (!d.valid()) return nullptr;
  const Op op = m.op(d);
  if (op.kind == OpKind::Arg && (int64_t)op.aux + len(m, v) <= data_size)
    return data + op.aux;
  return nullptr;
}

// The facts of a constant, or of data that `data` (by default
// m.data_pool) holds; null when v is neither.
const ValueFacts* value_facts(const Module& m, const FnInfo& I, ValueId v,
                              const double* data = nullptr,
                              int64_t data_size = 0) {
  auto it = I.facts.find(v.v);
  if (it == I.facts.end()) {
    ValueFacts f;
    const double* p = const_or_data_ptr(m, I, v, data, data_size);
    const int64_t n = len(m, v);
    if (p && n > 0) {
      f.known = f.not_nan = f.not_inf = true;
      for (int64_t k = 0; k < n; ++k) f.add(p[k]);
    }
    it = I.facts.emplace(v.v, f).first;
  }
  return it->second.known ? &it->second : nullptr;
}

bool const_min_max(const Module& m, const FnInfo& I, ValueId v, double* lo_out,
                   double* hi_out, bool* all_finite_out, bool* no_nan_out) {
  for (int hop = 0; hop < 4; ++hop) {
    const OpId d = I.def(v);
    if (!d.valid()) break;
    const Op op = m.op(d);
    if ((op.kind == OpKind::Broadcast || op.kind == OpKind::Reshape ||
         op.kind == OpKind::Copy) &&
        op.n_in >= 1) {
      v = m.in(op, 0);
      continue;
    }
    break;
  }
  const ValueFacts* f = value_facts(m, I, v);
  if (!f) return false;
  if (lo_out) *lo_out = f->lo;
  if (hi_out) *hi_out = f->hi;
  if (all_finite_out) *all_finite_out = f->finite();
  if (no_nan_out) *no_nan_out = f->not_nan;
  return true;
}

// Helpers that unify scalar Binary/Unary ops with their vectorized CallKernel
// counterparts (OP_ADD, OP_SUB, OP_MUL, OP_NEG) so bound/prop/leaf analyses
// work identically on scalar and vectorized StanLIR IR.
bool is_kernel_fwd(const Module& m, const Op& op, ValueId v,
                   uint16_t* opc_out) {
  if (op.kind != OpKind::CallKernel ||
      (KernelCall)op.sub != KernelCall::Forward || op.aux >= m.sites.size() ||
      op.n_out < 1 || m.out(op, 0) != v)
    return false;
  if (opc_out) *opc_out = m.sites[op.aux].opcode;
  return true;
}

bool match_neg_op(const Module& m, const Op& op, ValueId v, ValueId* a_out) {
  if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Neg &&
      op.n_in == 1) {
    *a_out = m.in(op, 0);
    return true;
  }
  uint16_t opc = 0;
  if (is_kernel_fwd(m, op, v, &opc) && opc == OP_NEG && op.n_in == 1) {
    *a_out = m.in(op, 0);
    return true;
  }
  return false;
}

bool match_add_op(const Module& m, const Op& op, ValueId v, ValueId* a_out,
                  ValueId* b_out) {
  if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add &&
      op.n_in == 2) {
    *a_out = m.in(op, 0);
    *b_out = m.in(op, 1);
    return true;
  }
  uint16_t opc = 0;
  if (is_kernel_fwd(m, op, v, &opc) && opc == OP_ADD && op.n_in == 2) {
    *a_out = m.in(op, 0);
    *b_out = m.in(op, 1);
    return true;
  }
  return false;
}

bool match_sub_op(const Module& m, const Op& op, ValueId v, ValueId* a_out,
                  ValueId* b_out) {
  if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Sub &&
      op.n_in == 2) {
    *a_out = m.in(op, 0);
    *b_out = m.in(op, 1);
    return true;
  }
  uint16_t opc = 0;
  if (is_kernel_fwd(m, op, v, &opc) && opc == OP_SUB && op.n_in == 2) {
    *a_out = m.in(op, 0);
    *b_out = m.in(op, 1);
    return true;
  }
  return false;
}

bool match_mul_op(const Module& m, const Op& op, ValueId v, ValueId* a_out,
                  ValueId* b_out) {
  if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Mul &&
      op.n_in == 2) {
    *a_out = m.in(op, 0);
    *b_out = m.in(op, 1);
    return true;
  }
  uint16_t opc = 0;
  if (is_kernel_fwd(m, op, v, &opc) && opc == OP_MUL && op.n_in == 2) {
    *a_out = m.in(op, 0);
    *b_out = m.in(op, 1);
    return true;
  }
  return false;
}

// Matches `1.0 - p` (either Sub/OP_SUB(1.0, p) or Add/OP_ADD(1.0, Neg(p))).
ValueId match_one_minus(const Module& m, const FnInfo& I, ValueId v) {
  const OpId d = I.def(v);
  if (!d.valid()) return ValueId{};
  const Op op = m.op(d);
  auto is_one = [&](ValueId c) {
    double lo = 0.0, hi = 0.0;
    bool fin = false, nn = false;
    return const_min_max(m, I, c, &lo, &hi, &fin, &nn) && fin && lo == 1.0 &&
           hi == 1.0;
  };
  ValueId a{}, b{};
  if (match_sub_op(m, op, v, &a, &b) && is_one(a)) return b;
  if (match_add_op(m, op, v, &a, &b)) {
    for (int side = 0; side < 2; ++side) {
      if (!is_one(side == 0 ? a : b)) continue;
      const ValueId other = side == 0 ? b : a;
      const OpId od = I.def(other);
      if (!od.valid()) continue;
      ValueId inner{};
      if (match_neg_op(m, m.op(od), other, &inner)) return inner;
    }
  }
  return ValueId{};
}

// Matches `v = p * c` (or `c * p`) where `c` is a finite constant in [0, 1].
bool match_mul_unit_const(const Module& m, const FnInfo& I, ValueId v,
                          ValueId* var_out) {
  const OpId d = I.def(v);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  ValueId a{}, b{};
  if (!match_mul_op(m, op, v, &a, &b)) return false;
  ValueId ops[2] = {a, b};
  for (int side = 0; side < 2; ++side) {
    double lo = 0.0, hi = 0.0;
    bool all_fin = false, no_nan = false;
    if (const_min_max(m, I, ops[side], &lo, &hi, &all_fin, &no_nan) &&
        all_fin && lo >= 0.0 && hi <= 1.0) {
      *var_out = ops[1 - side];
      return true;
    }
  }
  return false;
}

bool loop_idx_in_range(const Module& m, const FnInfo& I, ValueId idx,
                       int64_t lo1, int64_t hi1);

bool checked_idx_in_range(const Module& m, const FnInfo& I, ValueId idx,
                          int64_t lo, int64_t hi, int depth = 0) {
  if (depth > 8 || lo > hi) return false;
  if (loop_idx_in_range(m, I, idx, lo, hi)) return true;
  const OpId id = I.def(idx);
  if (!id.valid()) return false;
  const Op op = m.op(id);
  if (op.kind == OpKind::Copy && op.n_in == 1)
    return checked_idx_in_range(m, I, m.in(op, 0), lo, hi, depth + 1);
  if (op.kind == OpKind::CheckIndex && op.n_in == 1) {
    const int64_t extent = (int64_t)op.aux;
    return extent >= 1 && lo <= 1 && extent <= hi;
  }
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const auto bop = (BinaryOp)op.sub;
    auto int_const = [&](ValueId v, int64_t* out) -> bool {
      double c = 0.0;
      if (!const_scalar(m, I, v, &c) || !std::isfinite(c) ||
          c != std::trunc(c) || std::abs(c) > 1e12)
        return false;
      *out = (int64_t)c;
      return true;
    };
    int64_t k = 0;
    if (bop == BinaryOp::ISub && int_const(m.in(op, 1), &k))
      return checked_idx_in_range(m, I, m.in(op, 0), lo + k, hi + k, depth + 1);
    if (bop == BinaryOp::IAdd) {
      if (int_const(m.in(op, 1), &k))
        return checked_idx_in_range(m, I, m.in(op, 0), lo - k, hi - k,
                                    depth + 1);
      if (int_const(m.in(op, 0), &k))
        return checked_idx_in_range(m, I, m.in(op, 1), lo - k, hi - k,
                                    depth + 1);
    }
  }
  return false;
}

bool extract_idx_in_bounds(const Module& m, const FnInfo& I, const Op& op) {
  if (op.n_in < 2) return false;
  const Type& t = m.type(m.in(op, 0));
  const int64_t lv = t.size();
  if (lv <= 0) return false;
  const int count = op.n_in - 1;
  if (count == 1) {
    if (t.rank != 1 && len(m, m.in(op, 1)) != 1) return false;
    return checked_idx_in_range(m, I, m.in(op, 1), 0, lv - 1);
  }
  if (count != t.rank) return false;
  for (int d = 0; d < count; ++d) {
    const int64_t dim = t.dims[(size_t)d];
    if (dim <= 0 || !checked_idx_in_range(m, I, m.in(op, 1 + d), 0, dim - 1))
      return false;
  }
  return true;
}

bool value_satisfies_bound(const Module& m, const FnInfo& I, OpId at_oi,
                           ValueId v, bool is_lower, double bound,
                           bool strict = false, int depth = 0,
                           OpId hoist_root = {}, OpId hoist_to = {}) {
  if (depth > 8) return false;
  auto rec = [&](ValueId val, bool lo_flag, double bnd, bool str) {
    return prove_bound_at(m, I, at_oi, val, lo_flag, bnd, str, depth + 1,
                          hoist_root, hoist_to);
  };
  {
    double lo = 0.0, hi = 0.0;
    bool all_fin = false, no_nan = false;
    if (const_min_max(m, I, v, &lo, &hi, &all_fin, &no_nan)) {
      if (!no_nan) return false;
      return is_lower ? (strict ? (lo > bound) : (lo >= bound))
                      : (strict ? (hi < bound) : (hi <= bound));
    }
  }
  const OpId d = I.def(v);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  if (op.kind == OpKind::Unary && op.n_in == 1) {
    const ValueId a = m.in(op, 0);
    switch ((UnaryOp)op.sub) {
      case UnaryOp::Exp:
        // exp(-1000) underflows to +0.0, so exp(a) is >= 0.0 (not strictly >0).
        if (is_lower && (strict ? bound < 0.0 : bound <= 0.0)) return true;
        if (!is_lower && (strict ? bound > 1.0 : bound >= 1.0))
          return rec(a, false, 0.0, false);
        return false;
      case UnaryOp::Square:
      case UnaryOp::Fabs:
      case UnaryOp::Log1pExp:
        return is_lower && (strict ? bound < 0.0 : bound <= 0.0);
      case UnaryOp::Sqrt:
        // For non-NaN a > 0, IEEE-754 sqrt(a) >= sqrt(2^-1074) = 2^-537 > 0.
        if (!is_lower) return false;
        if (!strict) return bound <= 0.0;
        return bound < 0.0 ||
               (bound == 0.0 && rec(a, true, 0.0, /*strict=*/true));
      case UnaryOp::InvLogit:
        return (is_lower && (strict ? bound < 0.0 : bound <= 0.0)) ||
               (!is_lower && (strict ? bound > 1.0 : bound >= 1.0));
      case UnaryOp::Erf:
      case UnaryOp::Tanh:
      case UnaryOp::Sin:
      case UnaryOp::Cos:
        return (is_lower && (strict ? bound < -1.0 : bound <= -1.0)) ||
               (!is_lower && (strict ? bound > 1.0 : bound >= 1.0));
      case UnaryOp::Expm1:
        return is_lower && (strict ? bound < -1.0 : bound <= -1.0);
      case UnaryOp::Erfc:
        return (is_lower && (strict ? bound < 0.0 : bound <= 0.0)) ||
               (!is_lower && (strict ? bound > 2.0 : bound >= 2.0));
      case UnaryOp::Cosh:
        return is_lower && (strict ? bound < 1.0 : bound <= 1.0);
      case UnaryOp::Neg:
        return rec(a, !is_lower, -bound, strict);
      case UnaryOp::Table:
        if (op.aux == OP_PHI_APPROX || op.aux == OP_PHI) {
          return (is_lower && (strict ? bound < 0.0 : bound <= 0.0)) ||
                 (!is_lower && (strict ? bound > 1.0 : bound >= 1.0));
        }
        return false;
      default:
        return false;
    }
  }
  {
    ValueId a{}, b{};
    if (match_neg_op(m, op, v, &a)) return rec(a, !is_lower, -bound, strict);
    if (match_add_op(m, op, v, &a, &b)) {
      // Do not propagate strict=true for nonzero bound (e.g. 1e308 + 2 rounds
      // back to 1e308). For bound == 0.0, a > 0 && b >= 0 => a + b >= a > 0.0.
      if ((!strict || bound == 0.0) &&
          ((rec(a, is_lower, bound, strict) && rec(b, is_lower, 0.0, false)) ||
           (rec(a, is_lower, 0.0, false) && rec(b, is_lower, bound, strict))))
        return true;
      // Convex combination p * c1 + (1 - p) * c2 with p in [0, 1] and
      // c1, c2 finite constants in [0, 1] stays in [0, 1] in IEEE-754.
      if ((is_lower && (strict ? bound < 0.0 : bound <= 0.0)) ||
          (!is_lower && (strict ? bound > 1.0 : bound >= 1.0))) {
        ValueId va{}, vb{};
        if (match_mul_unit_const(m, I, a, &va) &&
            match_mul_unit_const(m, I, b, &vb)) {
          ValueId p{};
          if (match_one_minus(m, I, vb) == va)
            p = va;
          else if (match_one_minus(m, I, va) == vb)
            p = vb;
          if (p.valid() && rec(p, true, 0.0, false) &&
              rec(p, false, 1.0, false))
            return true;
        }
      }
      return false;
    }
    if (match_sub_op(m, op, v, &a, &b)) {
      // Do not propagate strict=true for nonzero bound (e.g. 1e308 - (-2)
      // rounds back to 1e308). For bound == 0.0, x > y => fl(x - y) > 0.0.
      if (strict && bound != 0.0) return false;
      double lo = 0.0, hi = 0.0;
      bool all_fin = false, no_nan = false;
      if (const_min_max(m, I, a, &lo, &hi, &all_fin, &no_nan) && all_fin) {
        if (is_lower) {
          const double target = lo - bound;
          if (std::isfinite(target) && (lo - target >= bound))
            return rec(b, /*is_lower=*/false, target, strict);
        } else {
          const double target = hi - bound;
          if (std::isfinite(target) && (hi - target <= bound))
            return rec(b, /*is_lower=*/true, target, strict);
        }
      }
      if (const_min_max(m, I, b, &lo, &hi, &all_fin, &no_nan) && all_fin &&
          bound == 0.0) {
        if (is_lower) return rec(a, true, hi, strict);
        return rec(a, false, lo, strict);
      }
      return false;
    }
    if (match_mul_op(m, op, v, &a, &b)) {
      // Never strict > 0.0 due to underflow/zero.
      if (is_lower && (strict ? bound < 0.0 : bound <= 0.0) &&
          value_never_inf(m, I, a) && value_never_inf(m, I, b)) {
        if ((rec(a, true, 0.0, false) && rec(b, true, 0.0, false)) ||
            (rec(a, false, 0.0, false) && rec(b, false, 0.0, false)))
          return true;
      }
      if (!is_lower && (strict ? bound > 1.0 : bound >= 1.0)) {
        // Product of two values in [0, 1] is <= 1.0.
        if (rec(a, true, 0.0, false) && rec(a, false, 1.0, false) &&
            rec(b, true, 0.0, false) && rec(b, false, 1.0, false))
          return true;
      }
      return false;
    }
  }
  if (op.kind == OpKind::Ternary && (TernaryOp)op.sub == TernaryOp::Fma &&
      op.n_in == 3 && (op.aux & (kFmaNegProduct | kFmaNegAddend)) == 0) {
    // a * b + c with a, b same sign (so a * b >= 0), no 0 * Inf = NaN, and
    // c >= bound (or >).
    const ValueId a = m.in(op, 0), b = m.in(op, 1), c = m.in(op, 2);
    if (is_lower && value_never_inf(m, I, a) && value_never_inf(m, I, b)) {
      const bool ab_nonneg =
          (rec(a, true, 0.0, false) && rec(b, true, 0.0, false)) ||
          (rec(a, false, 0.0, false) && rec(b, false, 0.0, false));
      if (ab_nonneg && rec(c, true, bound, strict)) return true;
    }
    return false;
  }
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const ValueId a = m.in(op, 0), b = m.in(op, 1);
    if ((BinaryOp)op.sub == BinaryOp::Div) {
      // Denominator MUST be strictly > 0 or strictly < 0 to exclude -0.0
      // (e.g. square(x) / sqrt(-0.0) == -Inf!).
      if (is_lower && (strict ? bound < 0.0 : bound <= 0.0)) {
        return (rec(a, true, 0.0, false) &&
                rec(b, true, 0.0, /*strict=*/true)) ||
               (rec(a, false, 0.0, false) &&
                rec(b, false, 0.0, /*strict=*/true));
      }
    }
    return false;
  }
  if (op.kind == OpKind::Select && op.n_in == 3) {
    return rec(m.in(op, 1), is_lower, bound, strict) &&
           rec(m.in(op, 2), is_lower, bound, strict);
  }
  if (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToF64 &&
      op.n_in == 1) {
    return rec(m.in(op, 0), is_lower, bound, strict);
  }
  if ((op.kind == OpKind::Extract && op.n_in >= 2 &&
       extract_idx_in_bounds(m, I, op)) ||
      (op.kind == OpKind::Gather && op.n_in >= 2) ||
      ((op.kind == OpKind::Reshape || op.kind == OpKind::Broadcast ||
        op.kind == OpKind::Copy) &&
       op.n_in >= 1)) {
    return rec(m.in(op, 0), is_lower, bound, strict);
  }
  if (op.kind == OpKind::Insert && op.n_in >= 3) {
    return rec(m.in(op, 0), is_lower, bound, strict) &&
           rec(m.in(op, op.n_in - 1), is_lower, bound, strict);
  }
  if (op.kind == OpKind::CallKernel &&
      (KernelCall)op.sub == KernelCall::Forward && op.aux < m.sites.size() &&
      op.n_out >= 1 && m.out(op, 0) == v) {
    switch (m.sites[op.aux].opcode) {
      case OP_GATHER:
        return op.n_in >= 1 && rec(m.in(op, 0), is_lower, bound, strict);
      case OP_INV_LOGIT:
      case OP_PHI:
      case OP_PHI_APPROX:
      case OP_CONSTRAIN_SIMPLEX:
      case OP_CONSTRAIN_STOCHASTIC_COLUMN:
      case OP_CONSTRAIN_STOCHASTIC_ROW:
        return (is_lower && (strict ? bound < 0.0 : bound <= 0.0)) ||
               (!is_lower && (strict ? bound > 1.0 : bound >= 1.0));
      case OP_EXPV:
      case OP_SQUARE:
      case OP_SQRT:
      case OP_CONSTRAIN_POS_ORDERED:
        return is_lower && (strict ? bound < 0.0 : bound <= 0.0);
      case OP_TANHV:
      case OP_CONSTRAIN_CHOL_CORR:
        return (is_lower && (strict ? bound < -1.0 : bound <= -1.0)) ||
               (!is_lower && (strict ? bound > 1.0 : bound >= 1.0));
      case OP_CONSTRAIN_LOWER:
        // exp(x) + lb: exp(-1000) == 0.0, so non-strict >= lb only.
        if (is_lower && op.n_in >= 2) {
          double lo = 0.0, hi = 0.0;
          bool all_fin = false, no_nan = false;
          if (const_min_max(m, I, m.in(op, 1), &lo, &hi, &all_fin, &no_nan) &&
              all_fin)
            return strict ? bound < lo : bound <= lo;
        }
        return false;
      case OP_CONSTRAIN_UPPER:
        if (!is_lower && op.n_in >= 2) {
          double lo = 0.0, hi = 0.0;
          bool all_fin = false, no_nan = false;
          if (const_min_max(m, I, m.in(op, 1), &lo, &hi, &all_fin, &no_nan) &&
              all_fin)
            return strict ? bound > hi : bound >= hi;
        }
        return false;
      case OP_CONSTRAIN_LU:
        if (op.n_in >= 3) {
          double lo = 0.0, hi = 0.0;
          bool all_fin = false, no_nan = false;
          if (is_lower &&
              const_min_max(m, I, m.in(op, 1), &lo, &hi, &all_fin, &no_nan) &&
              all_fin)
            return strict ? bound < lo : bound <= lo;
          if (!is_lower &&
              const_min_max(m, I, m.in(op, 2), &lo, &hi, &all_fin, &no_nan) &&
              all_fin)
            return strict ? bound > hi : bound >= hi;
        }
        return false;
      default:
        return false;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Guard proof goals: bounds (on every non-NaN element), NotNan, Finite,
// and split-goal second halves (Neq, NotInf).

enum class ValProp : uint8_t { NotNan = 0, Finite = 1 };

bool prove_prop_at(const Module& m, const FnInfo& I, OpId at_oi, ValueId x,
                   ValProp prop, int depth = 0);

// A Goal is one fact about x: a bound on every non-NaN element
// (prove_bound_at), not NaN, finite (prove_prop_at), or one of the two
// second-half facts (x != bound, x is not Inf) used when two guards combine.
struct Goal {
  enum Kind : uint8_t { Bound, NotNan, Finite, Neq, NotInf };
  Kind kind = NotNan;
  bool is_lower = false;
  double bound = 0.0;
  bool strict = false;

  static Goal of(ValProp p) {
    Goal g;
    g.kind = p == ValProp::Finite ? Finite : NotNan;
    return g;
  }
  static Goal make_bound(bool is_lower, double bound, bool strict = false) {
    Goal g;
    g.kind = Bound;
    g.is_lower = is_lower;
    g.bound = bound;
    g.strict = strict;
    return g;
  }
  static Goal not_nan() { return Goal{NotNan}; }
  static Goal not_inf() { return Goal{NotInf}; }
  static Goal neq(double val) {
    Goal g;
    g.kind = Neq;
    g.bound = val;
    return g;
  }
  ValProp prop() const {
    return kind == Finite ? ValProp::Finite : ValProp::NotNan;
  }
  // Whether the goal is the meet of two weaker facts: a strict bound of the
  // bound and x != bound, finite of not NaN and not Inf.
  bool splits() const { return kind == Finite || (kind == Bound && strict); }
  // The first of the two: the bound without strictness, or not NaN.
  Goal half() const {
    Goal h = *this;
    if (kind == Finite) h.kind = NotNan;
    h.strict = false;
    return h;
  }
  // The second of the two: x != bound, or x is not Inf.
  Goal other_half() const { return kind == Bound ? neq(bound) : not_inf(); }
};

// Matches `fabs(x) == +Inf` (in either operand order).
bool match_is_inf_cmp(const Module& m, const FnInfo& I, const Op& op,
                      ValueId* x_out) {
  if (op.kind != OpKind::Cmp || (CmpOp)op.sub != CmpOp::Eq || op.n_in != 2)
    return false;
  for (int side = 0; side < 2; ++side) {
    const double* cp = const_data(m, I, m.in(op, 1 - side));
    if (!cp || len(m, m.in(op, 1 - side)) != 1 || !std::isinf(*cp) ||
        !(*cp > 0.0))
      continue;
    const OpId fd = I.def(m.in(op, side));
    if (!fd.valid()) continue;
    const Op fop = m.op(fd);
    if (fop.kind == OpKind::Unary && (UnaryOp)fop.sub == UnaryOp::Fabs &&
        fop.n_in == 1) {
      if (x_out) *x_out = m.in(fop, 0);
      return true;
    }
  }
  return false;
}

bool cond_implies_goal(const Module& m, const FnInfo& I, ValueId cond,
                       bool want_true, ValueId x, const Goal& g,
                       int depth = 0) {
  if (depth > 8) return false;
  if (len(m, cond) != 1 || len(m, x) != 1) return false;
  if (g.kind == Goal::Neq && std::isnan(g.bound)) return false;
  const OpId d = I.def(cond);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  if (op.kind == OpKind::Copy && op.n_in == 1)
    return cond_implies_goal(m, I, m.in(op, 0), want_true, x, g, depth + 1);
  if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Not &&
      op.n_in == 1)
    return cond_implies_goal(m, I, m.in(op, 0), !want_true, x, g, depth + 1);

  auto check_conj = [&](ValueId c1, ValueId c2, bool c_want) -> bool {
    if (cond_implies_goal(m, I, c1, c_want, x, g, depth + 1) ||
        cond_implies_goal(m, I, c2, c_want, x, g, depth + 1))
      return true;
    if (g.splits()) {
      const Goal half = g.half();
      const Goal other = g.other_half();
      if ((cond_implies_goal(m, I, c1, c_want, x, half, depth + 1) &&
           cond_implies_goal(m, I, c2, c_want, x, other, depth + 1)) ||
          (cond_implies_goal(m, I, c2, c_want, x, half, depth + 1) &&
           cond_implies_goal(m, I, c1, c_want, x, other, depth + 1)))
        return true;
    }
    if (g.kind == Goal::Finite) {
      // Finite lower & upper bounds + !isnan(x) -> finite(x).
      const Goal lo = Goal::make_bound(true, -1e300);
      const Goal hi = Goal::make_bound(false, 1e300);
      if ((cond_implies_goal(m, I, c1, c_want, x, lo, depth + 1) ||
           cond_implies_goal(m, I, c2, c_want, x, lo, depth + 1)) &&
          (cond_implies_goal(m, I, c1, c_want, x, hi, depth + 1) ||
           cond_implies_goal(m, I, c2, c_want, x, hi, depth + 1)) &&
          (cond_implies_goal(m, I, c1, c_want, x, Goal::not_nan(), depth + 1) ||
           cond_implies_goal(m, I, c2, c_want, x, Goal::not_nan(), depth + 1)))
        return true;
    }
    return false;
  };

  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const auto bop = (BinaryOp)op.sub;
    if (bop == BinaryOp::Or && !want_true)
      return check_conj(m.in(op, 0), m.in(op, 1), false);
    if (bop == BinaryOp::And && want_true)
      return check_conj(m.in(op, 0), m.in(op, 1), true);
  }
  if (op.kind == OpKind::Cmp && op.n_in == 2) {
    const ValueId lhs = m.in(op, 0), rhs = m.in(op, 1);
    CmpOp cmp = (CmpOp)op.sub;
    // Unwrap short-circuit Select + Eq/Ne(0) patterns from stdlib checks.
    if (cmp == CmpOp::Eq || cmp == CmpOp::Ne) {
      const bool is_ne = cmp == CmpOp::Ne;
      const bool eff_true = is_ne ? want_true : !want_true;
      auto strip_copy = [&](ValueId w) -> ValueId {
        for (int k = 0; k < 4; ++k) {
          if (len(m, w) != 1) return ValueId{};
          const OpId wd = I.def(w);
          if (!wd.valid()) break;
          const Op wop = m.op(wd);
          if (wop.kind != OpKind::Copy || wop.n_in != 1) break;
          w = m.in(wop, 0);
        }
        return len(m, w) == 1 ? w : ValueId{};
      };
      auto unwrap_i1 = [&](ValueId w) -> ValueId {
        const ValueId s = strip_copy(w);
        if (!s.valid()) return ValueId{};
        const OpId wd = I.def(s);
        if (!wd.valid()) return ValueId{};
        const Op wop = m.op(wd);
        if (wop.kind == OpKind::Cast && (CastOp)wop.sub == CastOp::ToI32 &&
            wop.n_in == 1 && len(m, m.in(wop, 0)) == 1 &&
            m.type(m.in(wop, 0)).elem == Elem::I1)
          return m.in(wop, 0);
        return ValueId{};
      };
      for (int side = 0; side < 2; ++side) {
        const ValueId val = strip_copy(side == 0 ? lhs : rhs);
        const ValueId zero = side == 0 ? rhs : lhs;
        if (!val.valid() || len(m, zero) != 1 || !const_all(m, I, zero, 0.0))
          continue;
        if (const ValueId b = unwrap_i1(val); b.valid()) {
          if (cond_implies_goal(m, I, b, eff_true, x, g, depth + 1))
            return true;
          continue;
        }
        const OpId vd = I.def(val);
        if (!vd.valid()) continue;
        const Op vop = m.op(vd);
        if (vop.kind == OpKind::Select && vop.n_in == 3) {
          const ValueId sc = m.in(vop, 0), st = m.in(vop, 1), sf = m.in(vop, 2);
          if (len(m, sc) != 1 || len(m, st) != 1 || len(m, sf) != 1) continue;
          // Short-circuit And: Select(c1, Cast<ToI32>(c2), 0)
          if (eff_true && const_all(m, I, sf, 0.0)) {
            if (const ValueId c2 = unwrap_i1(st); c2.valid()) {
              if (check_conj(sc, c2, true)) return true;
            }
          }
          // Short-circuit Or: Select(c1, 1, Cast<ToI32>(c2))
          if (!eff_true && const_all(m, I, st, 1.0)) {
            if (const ValueId c2 = unwrap_i1(sf); c2.valid()) {
              if (check_conj(sc, c2, false)) return true;
            }
          }
        }
      }
    }
    switch (g.kind) {
      case Goal::Bound: {
        const double* cp = nullptr;
        if (lhs == x && len(m, rhs) == 1) {
          cp = const_data(m, I, rhs);
        } else if (rhs == x && len(m, lhs) == 1) {
          cp = const_data(m, I, lhs);
          switch (cmp) {
            case CmpOp::Lt:
              cmp = CmpOp::Gt;
              break;
            case CmpOp::Le:
              cmp = CmpOp::Ge;
              break;
            case CmpOp::Gt:
              cmp = CmpOp::Lt;
              break;
            case CmpOp::Ge:
              cmp = CmpOp::Le;
              break;
            default:
              break;
          }
        }
        if (!cp || std::isnan(*cp)) return false;
        const double c = *cp;
        if (g.is_lower) {
          if (g.strict) {
            if (want_true)
              return (cmp == CmpOp::Gt && c >= g.bound) ||
                     ((cmp == CmpOp::Ge || cmp == CmpOp::Eq) && c > g.bound);
            return (cmp == CmpOp::Le && c >= g.bound) ||
                   (cmp == CmpOp::Lt && c > g.bound);
          }
          if (want_true)
            return (cmp == CmpOp::Ge || cmp == CmpOp::Gt || cmp == CmpOp::Eq) &&
                   c >= g.bound;
          return (cmp == CmpOp::Lt || cmp == CmpOp::Le) && c >= g.bound;
        } else {
          if (g.strict) {
            if (want_true)
              return (cmp == CmpOp::Lt && c <= g.bound) ||
                     ((cmp == CmpOp::Le || cmp == CmpOp::Eq) && c < g.bound);
            return (cmp == CmpOp::Ge && c <= g.bound) ||
                   (cmp == CmpOp::Gt && c < g.bound);
          }
          if (want_true)
            return (cmp == CmpOp::Le || cmp == CmpOp::Lt || cmp == CmpOp::Eq) &&
                   c <= g.bound;
          return (cmp == CmpOp::Gt || cmp == CmpOp::Ge) && c <= g.bound;
        }
      }
      case Goal::Neq: {
        const bool matches_op =
            (!want_true && cmp == CmpOp::Eq) || (want_true && cmp == CmpOp::Ne);
        if (matches_op) {
          for (int side = 0; side < 2; ++side) {
            if (m.in(op, side) != x) continue;
            const double* cp = const_data(m, I, m.in(op, 1 - side));
            if (cp && len(m, m.in(op, 1 - side)) == 1 && *cp == g.bound)
              return true;
          }
        }
        return false;
      }
      case Goal::NotInf: {
        ValueId ix{};
        return !want_true && match_is_inf_cmp(m, I, op, &ix) && ix == x;
      }
      case Goal::NotNan: {
        if (lhs == x && rhs == x) {
          if (cmp == CmpOp::Ne && !want_true) return true;
          if (cmp == CmpOp::Eq && want_true) return true;
        }
        // Any true ordered comparison `x <cmp> c` (with non-NaN c) implies
        // !isnan(x).
        if (want_true &&
            (cmp == CmpOp::Lt || cmp == CmpOp::Le || cmp == CmpOp::Gt ||
             cmp == CmpOp::Ge || cmp == CmpOp::Eq)) {
          const double* cp = nullptr;
          if (lhs == x && len(m, rhs) == 1)
            cp = const_data(m, I, rhs);
          else if (rhs == x && len(m, lhs) == 1)
            cp = const_data(m, I, lhs);
          if (cp && !std::isnan(*cp)) return true;
        }
        return false;
      }
      case Goal::Finite:
        return false;
    }
  }
  return false;
}

bool region_always_rejects(const Module& m, RegionId r) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Reject || op.kind == OpKind::FatalError) return true;
  }
  return false;
}

bool loop_idx_in_range(const Module& m, const FnInfo& I, ValueId idx,
                       int64_t lo1, int64_t hi1) {
  Affine a;
  if (affine_of(m, I, idx, &a) && a.lo() >= lo1 && a.hi() <= hi1) return true;
  const OpId id = I.def(idx);
  if (!id.valid()) return false;
  const Op iop = m.op(id);
  if (iop.kind != OpKind::Extract || iop.n_in < 2) return false;
  const double* p = const_data(m, I, m.in(iop, 0));
  if (!p) return false;
  const int64_t n = len(m, m.in(iop, 0));
  if (n <= 0) return false;
  for (int64_t k = 0; k < n; ++k) {
    if (std::isnan(p[k]) || p[k] != std::trunc(p[k]) || p[k] < (double)lo1 ||
        p[k] > (double)hi1)
      return false;
  }
  return true;
}

bool for_extracts_imply_goal(const Module& m, const FnInfo& I, const Region& r1,
                             ValueId vec, ValueId iv1, ValueId cond,
                             bool want_true, const Goal& g) {
  for (OpId oi : r1.ops) {
    const Op eop = m.op(oi);
    if (eop.kind == OpKind::Extract && eop.n_in == 2 && eop.n_out == 1 &&
        m.in(eop, 0) == vec && m.in(eop, 1) == iv1 &&
        cond_implies_goal(m, I, cond, want_true, m.out(eop, 0), g))
      return true;
  }
  return false;
}

bool for_or_guard_implies_goal(const Module& m, const FnInfo& I, ValueId cond,
                               ValueId x, const Goal& g) {
  const OpId fd = I.def(cond);
  if (!fd.valid()) return false;
  const Op fop = m.op(fd);
  if (fop.kind != OpKind::For || fop.n_out != 1 || fop.n_in != 3 ||
      fop.n_regions != 1)
    return false;
  int64_t lo1 = 0, hi1 = -1;
  if (!for_bounds(m, I, fop, &lo1, &hi1) || lo1 > hi1) return false;
  if (!const_all(m, I, m.in(fop, 2), 0.0)) return false;
  const Region& r1 = m.region(fop.region_id(0));
  if (r1.args.size() != 2 || r1.ops.empty()) return false;
  const ValueId iv1 = r1.args[0], acc = r1.args[1];
  const Op yop = m.op(r1.ops.back());
  if (yop.kind != OpKind::Yield || yop.n_in != 1) return false;
  const OpId ord = I.def(m.in(yop, 0));
  if (!ord.valid()) return false;
  const Op orop = m.op(ord);
  if (orop.kind != OpKind::Binary || (BinaryOp)orop.sub != BinaryOp::Or ||
      orop.n_in != 2)
    return false;
  ValueId bad_i{};
  if (m.in(orop, 0) == acc)
    bad_i = m.in(orop, 1);
  else if (m.in(orop, 1) == acc)
    bad_i = m.in(orop, 0);
  else
    return false;

  // Scalar value checked directly inside Loop 1 (ran at least 1 trip since
  // lo1 <= hi1).
  if (cond_implies_goal(m, I, bad_i, false, x, g)) return true;

  // Whole-vector check: For(0..len(x)-1) checking Extract(x, iv1).
  const int64_t lx = len(m, x);
  if (lx >= 1 && lo1 == 0 && hi1 == lx - 1 &&
      for_extracts_imply_goal(m, I, r1, x, iv1, bad_i, false, g))
    return true;

  // Element Extract(vec, idx) where idx is proven to be an integer in
  // [lo1, hi1] and Loop 1 checked Extract(vec, iv1).
  const OpId xd = I.def(x);
  if (!xd.valid()) return false;
  const Op xop = m.op(xd);
  if (xop.kind != OpKind::Extract || xop.n_in != 2) return false;
  const ValueId vec = m.in(xop, 0), idx = m.in(xop, 1);
  if (!loop_idx_in_range(m, I, idx, lo1, hi1)) return false;
  return for_extracts_imply_goal(m, I, r1, vec, iv1, bad_i, false, g);
}

bool for_reject_guard_implies_goal(const Module& m, const FnInfo& I,
                                   const Op& fop, ValueId x, const Goal& g) {
  if (fop.kind != OpKind::For || fop.n_out != 0 || fop.n_regions != 1)
    return false;
  int64_t lo1 = 0, hi1 = -1;
  if (!for_bounds(m, I, fop, &lo1, &hi1) || lo1 > hi1) return false;
  const Region& r1 = m.region(fop.region_id(0));
  if (r1.args.size() != 1 || r1.ops.empty()) return false;
  const ValueId iv1 = r1.args[0];

  // Collect top-level rejecting If guards in the check loop body.
  // Because StanLIR For loops have no break/continue, every top-level If runs
  // for every iv1 in [lo1, hi1] unless an earlier guard already rejected.
  const int64_t lx = len(m, x);
  const bool whole_vec = lx >= 1 && lo1 == 0 && hi1 == lx - 1;
  bool checked_extract = false;
  ValueId vec{};
  bool idx_ok = false;
  auto init_extract = [&]() {
    if (checked_extract) return;
    checked_extract = true;
    const OpId xd = I.def(x);
    if (!xd.valid()) return;
    const Op xop = m.op(xd);
    if (xop.kind != OpKind::Extract || xop.n_in != 2) return;
    vec = m.in(xop, 0);
    idx_ok = loop_idx_in_range(m, I, m.in(xop, 1), lo1, hi1);
  };

  for (OpId oi : r1.ops) {
    const Op if_op = m.op(oi);
    if (if_op.kind != OpKind::If || if_op.n_in != 1 || if_op.n_regions != 2)
      continue;
    const ValueId cond = m.in(if_op, 0);
    bool want_true = false;
    if (region_always_rejects(m, if_op.region_id(0)))
      want_true = false;
    else if (region_always_rejects(m, if_op.region_id(1)))
      want_true = true;
    else
      continue;
    if (cond_implies_goal(m, I, cond, want_true, x, g)) return true;
    if (whole_vec &&
        for_extracts_imply_goal(m, I, r1, x, iv1, cond, want_true, g))
      return true;
    init_extract();
    if (!idx_ok) continue;
    if (for_extracts_imply_goal(m, I, r1, vec, iv1, cond, want_true, g))
      return true;
  }
  return false;
}

// Returns true only if a Forward CallKernel density site is statically
// non-empty and guaranteed to execute its Stan Math domain checks rather than
// early-returning on zero-size or propto-with-no-active-args.
bool density_kernel_always_checks(const Module& m, const Op& g) {
  if (g.kind != OpKind::CallKernel ||
      (KernelCall)g.sub != KernelCall::Forward || g.aux >= m.sites.size())
    return false;
  const KernelSite& site = m.sites[g.aux];
  if (site.dyn_lengths != 0 || site.dyn_extent_in >= 0 || site.out_len <= 0 ||
      g.n_out < 1 || len(m, m.out(g, 0)) <= 0)
    return false;
  for (int k = 0; k < site.n_in; ++k) {
    if (k >= (int)site.in_len.size() || site.in_len[(size_t)k] <= 0)
      return false;
  }
  for (int k = 0; k < g.n_in; ++k) {
    if (len(m, m.in(g, k)) <= 0) return false;
  }
  const DensityMode dm = DensityMode::of(site.variant);
  if (dm.propto && dm.active == 0) return false;
  return true;
}

// Checks whether a dominating Forward CallKernel density op `g` already
// validated `goal` on `x` (either directly as an operand, or via
// Extract/Gather of that operand).
bool call_kernel_implies_goal(const Module& m, const FnInfo& I, const Op& g,
                              ValueId x, const Goal& goal) {
  if (!density_kernel_always_checks(m, g)) return false;
  if (goal.kind == Goal::Bound && !goal.is_lower) return false;
  enum : uint8_t {
    kNone = 0,
    kNN = 1 << 0,      // check_not_nan
    kFin = 1 << 1,     // check_finite (implies kNN)
    kNonNeg = 1 << 2,  // x >= 0 (non-NaN)
    kPos = 1 << 3,     // x > 0 (implies kNonNeg)
  };
  struct DensityChecks {
    uint16_t opcode;
    uint8_t arg[4];
  };
  static constexpr DensityChecks kTable[] = {
      // normal_lpdf: check_not_nan(y), check_finite(mu), check_positive(sigma)
      // (accepts sigma = +Inf -> NOT kFin!).
      {OP_NORMAL_LPDF, {kNN, kFin, kNN | kPos, kNone}},
      {OP_STD_NORMAL_LPDF, {kNN, kNone, kNone, kNone}},
      {OP_CAUCHY_LPDF, {kNN, kFin, kFin | kPos, kNone}},
      {OP_LOGNORMAL_LPDF, {kNN | kNonNeg, kFin, kFin | kPos, kNone}},
      {OP_STUDENT_T_LPDF, {kNN, kFin | kPos, kFin, kFin | kPos}},
      {OP_EXPONENTIAL_LPDF, {kNN | kNonNeg, kFin | kPos, kNone, kNone}},
      {OP_UNIFORM_LPDF, {kNN, kFin, kFin, kNone}},
      // gamma_lpdf runs check_positive_finite on y, alpha, beta.
      {OP_GAMMA_LPDF, {kFin | kPos, kFin | kPos, kFin | kPos, kNone}},
      // inv_gamma_lpdf only runs check_not_nan on y (returns -inf for y <= 0);
      // alpha and beta are check_positive_finite.
      {OP_INV_GAMMA_LPDF, {kNN, kFin | kPos, kFin | kPos, kNone}},
      {OP_BETA_LPDF, {kNN, kFin | kPos, kFin | kPos, kNone}},
  };
  const uint16_t opc = m.sites[g.aux].opcode;
  const DensityChecks* entry = nullptr;
  for (const auto& row : kTable) {
    if (row.opcode == opc) {
      entry = &row;
      break;
    }
  }
  if (!entry) return false;
  uint8_t need = kNone;
  switch (goal.kind) {
    case Goal::NotNan:
      need = kNN | kFin;
      break;
    case Goal::Finite:
      need = kFin;
      break;
    case Goal::Bound: {
      if (goal.bound <= 0.0) need |= kPos;
      if (goal.strict ? goal.bound < 0.0 : goal.bound <= 0.0) need |= kNonNeg;
      if (need == kNone) return false;
      break;
    }
    case Goal::Neq:
    case Goal::NotInf:
      return false;
  }
  ValueId x_src{};
  if (const OpId xd = I.def(x); xd.valid()) {
    const Op xop = m.op(xd);
    if ((xop.kind == OpKind::Extract || xop.kind == OpKind::Gather) &&
        xop.n_in >= 2)
      x_src = m.in(xop, 0);
  }
  const DensityMode dm = DensityMode::of(m.sites[g.aux].variant);
  const int64_t out_len = len(m, m.out(g, 0));
  const int n = std::min<int>(g.n_in, 4);
  for (int k = 0; k < n; ++k) {
    if ((entry->arg[k] & need) == 0) continue;
    const ValueId a = m.in(g, k);
    if (dm.elementwise) {
      const int64_t alen = len(m, a);
      if (alen != 1 && alen != out_len) continue;
    }
    if (a == x || (x_src.valid() && a == x_src)) return true;
  }
  return false;
}

bool value_satisfies_prop(const Module& m, const FnInfo& I, OpId at_oi,
                          ValueId v, ValProp prop, int depth) {
  if (depth > 8) return false;
  const Type& tv = m.type(v);
  if (tv.elem == Elem::I32 || tv.elem == Elem::I1) return true;
  {
    double lo = 0.0, hi = 0.0;
    bool all_fin = false, no_nan = false;
    if (const_min_max(m, I, v, &lo, &hi, &all_fin, &no_nan))
      return prop == ValProp::Finite ? all_fin : no_nan;
  }
  const OpId d = I.def(v);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  if (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToF64 &&
      op.n_in == 1) {
    const Elem src = m.type(m.in(op, 0)).elem;
    if (src == Elem::I32 || src == Elem::I1) return true;
  }
  if ((op.kind == OpKind::Extract && op.n_in >= 2 &&
       extract_idx_in_bounds(m, I, op)) ||
      (op.kind == OpKind::Gather && op.n_in >= 2) ||
      ((op.kind == OpKind::Reshape || op.kind == OpKind::Broadcast ||
        op.kind == OpKind::Copy) &&
       op.n_in >= 1))
    return prove_prop_at(m, I, at_oi, m.in(op, 0), prop, depth + 1);
  if (op.kind == OpKind::Insert && op.n_in >= 3)
    return prove_prop_at(m, I, at_oi, m.in(op, 0), prop, depth + 1) &&
           prove_prop_at(m, I, at_oi, m.in(op, op.n_in - 1), prop, depth + 1);
  if (op.kind == OpKind::Select && op.n_in == 3)
    return prove_prop_at(m, I, at_oi, m.in(op, 1), prop, depth + 1) &&
           prove_prop_at(m, I, at_oi, m.in(op, 2), prop, depth + 1);
  if (op.kind == OpKind::Unary && op.n_in == 1) {
    const ValueId a = m.in(op, 0);
    switch ((UnaryOp)op.sub) {
      case UnaryOp::InvLogit:
      case UnaryOp::Tanh:
      case UnaryOp::Erf:
      case UnaryOp::Erfc:
        return prove_prop_at(m, I, at_oi, a, ValProp::NotNan, depth + 1);
      case UnaryOp::Neg:
      case UnaryOp::Fabs:
      case UnaryOp::Log1pExp:
        return prove_prop_at(m, I, at_oi, a, prop, depth + 1);
      case UnaryOp::Exp:
      case UnaryOp::Square:
        return prop == ValProp::NotNan &&
               prove_prop_at(m, I, at_oi, a, ValProp::NotNan, depth + 1);
      case UnaryOp::Sqrt:
        return prove_prop_at(m, I, at_oi, a, prop, depth + 1) &&
               prove_bound_at(m, I, at_oi, a, true, 0.0, false, depth + 1);
      default:
        return false;
    }
  }
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const ValueId a = m.in(op, 0), b = m.in(op, 1);
    switch ((BinaryOp)op.sub) {
      case BinaryOp::Add:
      case BinaryOp::Sub:
        if (prop == ValProp::NotNan) {
          return (prove_prop_at(m, I, at_oi, a, ValProp::Finite, depth + 1) &&
                  prove_prop_at(m, I, at_oi, b, ValProp::NotNan, depth + 1)) ||
                 (prove_prop_at(m, I, at_oi, a, ValProp::NotNan, depth + 1) &&
                  prove_prop_at(m, I, at_oi, b, ValProp::Finite, depth + 1));
        }
        break;
      case BinaryOp::Mul:
        if (prop == ValProp::NotNan) {
          return prove_prop_at(m, I, at_oi, a, ValProp::Finite, depth + 1) &&
                 prove_prop_at(m, I, at_oi, b, ValProp::Finite, depth + 1);
        }
        break;
      default:
        break;
    }
  }
  if (op.kind == OpKind::CallKernel &&
      (KernelCall)op.sub == KernelCall::Forward && op.aux < m.sites.size() &&
      op.n_out >= 1 && m.out(op, 0) == v) {
    switch (m.sites[op.aux].opcode) {
      case OP_GATHER:
      case OP_NEG:
        return op.n_in >= 1 &&
               prove_prop_at(m, I, at_oi, m.in(op, 0), prop, depth + 1);
      case OP_ADD:
      case OP_SUB:
        if (prop == ValProp::NotNan && op.n_in == 2) {
          const ValueId a = m.in(op, 0), b = m.in(op, 1);
          return (prove_prop_at(m, I, at_oi, a, ValProp::Finite, depth + 1) &&
                  prove_prop_at(m, I, at_oi, b, ValProp::NotNan, depth + 1)) ||
                 (prove_prop_at(m, I, at_oi, a, ValProp::NotNan, depth + 1) &&
                  prove_prop_at(m, I, at_oi, b, ValProp::Finite, depth + 1));
        }
        break;
      case OP_MUL:
        if (prop == ValProp::NotNan && op.n_in == 2)
          return prove_prop_at(m, I, at_oi, m.in(op, 0), ValProp::Finite,
                               depth + 1) &&
                 prove_prop_at(m, I, at_oi, m.in(op, 1), ValProp::Finite,
                               depth + 1);
        break;
      case OP_ADD_N:
        if (prop == ValProp::NotNan && op.n_in >= 2) {
          bool ok = true;
          for (int k = 0; k < op.n_in && ok; ++k)
            ok = prove_prop_at(m, I, at_oi, m.in(op, k), ValProp::Finite,
                               depth + 1);
          if (ok) return true;
        }
        break;
      case OP_INV_LOGIT:
      case OP_TANHV:
      case OP_PHI:
      case OP_PHI_APPROX:
        return op.n_in >= 1 && prove_prop_at(m, I, at_oi, m.in(op, 0),
                                             ValProp::NotNan, depth + 1);
      case OP_EXPV:
      case OP_SQUARE:
      case OP_CONSTRAIN_POS_ORDERED:
        return prop == ValProp::NotNan && op.n_in >= 1 &&
               prove_prop_at(m, I, at_oi, m.in(op, 0), ValProp::NotNan,
                             depth + 1);
      case OP_CONSTRAIN_LOWER:
      case OP_CONSTRAIN_UPPER:
        return prop == ValProp::NotNan && op.n_in >= 2 &&
               prove_prop_at(m, I, at_oi, m.in(op, 0), ValProp::NotNan,
                             depth + 1) &&
               prove_prop_at(m, I, at_oi, m.in(op, 1), ValProp::Finite,
                             depth + 1);
      case OP_CONSTRAIN_LU:
        return op.n_in >= 3 &&
               prove_prop_at(m, I, at_oi, m.in(op, 0), ValProp::NotNan,
                             depth + 1) &&
               prove_prop_at(m, I, at_oi, m.in(op, 1), ValProp::Finite,
                             depth + 1) &&
               prove_prop_at(m, I, at_oi, m.in(op, 2), ValProp::Finite,
                             depth + 1);
      default:
        break;
    }
  }
  // A non-NaN value bounded both below and above by finite constants is finite.
  if (prop == ValProp::Finite &&
      prove_bound_at(m, I, at_oi, v, true, -1e300, false, depth + 1) &&
      prove_bound_at(m, I, at_oi, v, false, 1e300, false, depth + 1) &&
      prove_prop_at(m, I, at_oi, v, ValProp::NotNan, depth + 1))
    return true;
  return false;
}

// ---------------------------------------------------------------------------
// Facts at a program point.
//
bool goal_by_value(const Module& m, const FnInfo& I, OpId at, ValueId x,
                   const Goal& g, int depth, OpId hoist_root, OpId hoist_to) {
  if (g.kind == Goal::Bound)
    return value_satisfies_bound(m, I, at, x, g.is_lower, g.bound, g.strict,
                                 depth, hoist_root, hoist_to);
  return value_satisfies_prop(m, I, at, x, g.prop(), depth);
}

// Whether `cond` having the value want_true proves g.
bool goal_by_cond(const Module& m, const FnInfo& I, ValueId cond,
                  bool want_true, ValueId x, const Goal& g) {
  return cond_implies_goal(m, I, cond, want_true, x, g) ||
         (!want_true && for_or_guard_implies_goal(m, I, cond, x, g));
}

// Whether a For of rejecting checks, or a checking kernel call, proves g.
bool goal_by_op(const Module& m, const FnInfo& I, const Op& guard, ValueId x,
                const Goal& g) {
  return guard.kind == OpKind::For
             ? for_reject_guard_implies_goal(m, I, guard, x, g)
             : call_kernel_implies_goal(m, I, guard, x, g);
}

// The ops that prove_at reads as guards (FnInfo::guard_kind), and for each
// op the last guard at or before it in its region (FnInfo::prev_guard), so
// that the walk up from a point visits only guards: an If whose arm rejects
// costs a scan of the arm once, not once per query.
constexpr uint8_t kGuardArm0Rejects = 1, kGuardArm1Rejects = 2, kGuardOp = 4;

uint8_t guard_kind_of(const Module& m, const Op& op) {
  if (op.kind == OpKind::If && op.n_in == 1 && op.n_regions == 2)
    return (
        uint8_t)((region_always_rejects(m, op.region_id(0)) ? kGuardArm0Rejects
                                                            : 0) |
                 (region_always_rejects(m, op.region_id(1)) ? kGuardArm1Rejects
                                                            : 0));
  if ((op.kind == OpKind::For && op.n_out == 0 && op.n_regions == 1) ||
      op.kind == OpKind::CallKernel)
    return kGuardOp;
  return 0;
}

void guard_index(const Module& m, const FnInfo& I) {
  if (!I.prev_guard.empty() || I.ops.empty()) return;
  I.guard_kind.assign(m.num_ops(), 0);
  I.prev_guard.assign(m.num_ops(), -1);
  I.guard_region_len.assign(m.regions.size(), UINT32_MAX);
  for (RegionId r : I.regions) {
    int32_t last = -1;
    const auto& rops = m.region(r).ops;
    I.guard_region_len[r.v] = (uint32_t)rops.size();
    for (uint32_t p = 0; p < rops.size(); ++p) {
      const Op op = m.op(rops[p]);
      const uint8_t kind = guard_kind_of(m, op);
      I.guard_kind[rops[p].v] = kind;
      if (kind) last = (int32_t)p;
      I.prev_guard[rops[p].v] = last;
    }
  }
}

// With hoist_root and hoist_to, the walk up from `at` continues at hoist_to
// when it leaves hoist_root, as it will once hoist_root moves there. A region
// of more than 256 ops is searched only 64 ops back from `at`.
bool prove_at(const Module& m, const FnInfo& I, OpId at, ValueId x,
              const Goal& g, int depth, OpId hoist_root, OpId hoist_to) {
  if (depth > 8) return false;
  if (goal_by_value(m, I, at, x, g, depth, hoist_root, hoist_to)) return true;
  const bool splits = g.splits();
  const Goal half = g.half();
  bool have_half =
      splits && goal_by_value(m, I, at, x, half, depth, hoist_root, hoist_to);
  bool have_other = false;
  const auto by_cond = [&](ValueId cond, bool want_true) {
    if (goal_by_cond(m, I, cond, want_true, x, g)) return true;
    if (!splits) return false;
    if (!have_half && goal_by_cond(m, I, cond, want_true, x, half))
      have_half = true;
    if (!have_other && goal_by_cond(m, I, cond, want_true, x, g.other_half()))
      have_other = true;
    return have_half && have_other;
  };
  const auto by_op = [&](const Op& guard) {
    if (goal_by_op(m, I, guard, x, g)) return true;
    if (splits && !have_half && goal_by_op(m, I, guard, x, half)) {
      have_half = true;
      return have_other;
    }
    return false;
  };
  guard_index(m, I);
  RegionId cur_r = I.op_region[at.v];
  uint32_t cur_pos = I.op_pos[at.v];
  for (int guard = 0; cur_r.valid() && guard < 16; ++guard) {
    const auto& rops = m.region(cur_r).ops;
    const uint32_t end_p = std::min<uint32_t>(cur_pos, (uint32_t)rops.size());
    const uint32_t start_p =
        (rops.size() > 256 && end_p > 64) ? (end_p - 64) : 0u;
    bool indexed = cur_r.v < I.guard_region_len.size() &&
                   I.guard_region_len[cur_r.v] == rops.size();
    for (uint32_t p = end_p; p > start_p;) {
      uint8_t kind = 0;
      indexed = indexed && rops[p - 1].v < I.prev_guard.size();
      if (indexed) {
        const int32_t g = I.prev_guard[rops[p - 1].v];
        if (g < (int32_t)start_p) break;
        if (g >= (int32_t)p) {
          indexed = false;
          continue;
        }
        p = (uint32_t)g;
        kind = rops[p].v < I.guard_kind.size() ? I.guard_kind[rops[p].v] : 0;
        if (!kind) continue;
      } else {
        // A region that changed after guard_index: classify each op.
        kind = guard_kind_of(m, m.op(rops[--p]));
        if (!kind) continue;
      }
      const OpId g_oi = rops[p];
      const Op g_op = m.op(g_oi);
      if (kind & kGuardOp) {
        if (by_op(g_op)) return true;
        continue;
      }
      const ValueId cond = m.in(g_op, 0);
      if ((kind & kGuardArm0Rejects) && by_cond(cond, false)) return true;
      if ((kind & kGuardArm1Rejects) && by_cond(cond, true)) return true;
    }
    const OpId owner = I.region_owner[cur_r.v];
    if (!owner.valid()) break;
    const Op oop = m.op(owner);
    if (oop.kind == OpKind::If && oop.n_in == 1 && oop.n_regions == 2) {
      const ValueId cond = m.in(oop, 0);
      if (cur_r == oop.region_id(0) && by_cond(cond, true)) return true;
      if (cur_r == oop.region_id(1) && by_cond(cond, false)) return true;
    }
    if (hoist_root.valid() && hoist_to.valid() && owner == hoist_root) {
      cur_r = I.op_region[hoist_to.v];
      cur_pos = I.op_pos[hoist_to.v];
      hoist_root = {};
      continue;
    }
    cur_r = I.region_parent[cur_r.v];
    cur_pos = I.op_pos[owner.v];
  }
  return false;
}

bool prove_bound_at(const Module& m, const FnInfo& I, OpId at_oi, ValueId x,
                    bool is_lower, double bound, bool strict, int depth,
                    OpId hoist_root, OpId hoist_to) {
  Goal g;
  g.kind = Goal::Bound;
  g.is_lower = is_lower;
  g.bound = bound;
  g.strict = strict;
  return prove_at(m, I, at_oi, x, g, depth, hoist_root, hoist_to);
}

bool prove_prop_at(const Module& m, const FnInfo& I, OpId at_oi, ValueId x,
                   ValProp prop, int depth) {
  return prove_at(m, I, at_oi, x, Goal::of(prop), depth, {}, {});
}

// ---------------------------------------------------------------------------
// Throwability.
//
// Some ops check their arguments whenever they run, whatever their flags say
// (stanlir_semantics.hpp: Stan Math's lbeta, log1m and checked log1p). The
// domain of each is one table, domain_of. prove_no_throw clears
// kMayThrow on such an op when dominating guards prove its domain at the
// op's own position, so a cleared kMayThrow on these ops is a fact about
// that position only. A pass that moves one to a point that the guards do
// not dominate asks op_may_throw_at with the destination, which proves the
// domain again there.

// One bound that an op requires of an operand: operand >= bound (is_lower)
// or operand <= bound, for every non-NaN element.
struct DomainBound {
  int operand;
  bool is_lower;
  double bound;
};

// The domain of op as bounds (returned count, at most 2), whether or not the
// op checks it when it runs (checks_domain).
int domain_of(const Op& op, DomainBound out[2]) {
  if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Lbeta &&
      op.n_in == 2) {
    out[0] = {0, true, 0.0};
    out[1] = {1, true, 0.0};
    return 2;
  }
  if (op.kind == OpKind::Unary && op.n_in == 1) {
    switch ((UnaryOp)op.sub) {
      case UnaryOp::Log1m:
        out[0] = {0, false, 1.0};
        return 1;
      case UnaryOp::Log1p:
        out[0] = {0, true, -1.0};
        return 1;
      default:
        return 0;
    }
  }
  return 0;
}

// Whether op checks its domain when it runs. A Log1p checks only in its
// checked form, which prove_no_throw replaces by the unchecked one.
bool checks_domain(const Op& op) {
  DomainBound d[2];
  if (domain_of(op, d) == 0) return false;
  return !(op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log1p &&
           op.aux != kLog1pChecked);
}

// Whether the domain of op holds at `at`. With hoist_root and hoist_to, the
// walk from `at` continues at hoist_to when it leaves hoist_root, as it
// would once hoist_root moves there.
bool domain_proved_at(const Module& m, const FnInfo& I, const Op& op, OpId at,
                      OpId hoist_root = {}, OpId hoist_to = {}) {
  DomainBound d[2];
  const int n = domain_of(op, d);
  for (int k = 0; k < n; ++k)
    if (!prove_bound_at(m, I, at, m.in(op, d[k].operand), d[k].is_lower,
                        d[k].bound, /*strict=*/false, 0, hoist_root, hoist_to))
      return false;
  return n > 0;
}

}  // namespace
namespace pass_detail {
bool op_may_throw_at(const Module& m, const FnInfo& I, const Op& op, OpId at,
                     OpId hoist_root, OpId hoist_to) {
  if (op.flags & (kMayThrow | kKeepUnread)) return true;
  return checks_domain(op) &&
         !domain_proved_at(m, I, op, at, hoist_root, hoist_to);
}
bool op_can_ever_throw(const Op& op) {
  return (op.flags & (kMayThrow | kKeepUnread)) != 0 || checks_domain(op);
}
}  // namespace pass_detail
namespace {

int prove_no_throw(Module& m, uint32_t fn_idx, AnalysisCache& C,
                   PassStats* st) {
  const FnInfo& I = C.info(false);
  vector<uint8_t> drop(m.num_ops(), 0);
  vector<std::pair<OpId, OpId>> const_replace;
  Remap rm;
  int changed = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    DomainBound dom[2];
    if (domain_of(op, dom) > 0) {
      // The checked Log1p has an unchecked form; the other ops keep checking
      // and lose only kMayThrow, which then holds at this position only.
      const bool keep_unread = (op.flags & kKeepUnread) != 0;
      const bool to_unchecked = (UnaryOp)op.sub == UnaryOp::Log1p &&
                                op.kind == OpKind::Unary &&
                                op.aux == kLog1pChecked;
      if ((((op.flags & kMayThrow) && !keep_unread) || to_unchecked) &&
          domain_proved_at(m, I, op, oi)) {
        if (!keep_unread) m.clear_op_flags(oi, kMayThrow);
        if (to_unchecked) m.set_op_aux(oi, 0);
        ++changed;
      }
      continue;
    }
    switch (op.kind) {
      case OpKind::CheckIndex: {
        Affine a;
        if (affine_of(m, I, m.in(op, 0), &a) && a.lo() >= 1 &&
            a.hi() <= (int64_t)op.aux) {
          if (op.n_out == 1) rm.set(m.out(op, 0), m.in(op, 0));
          drop[oi.v] = 1;
          ++changed;
        }
        break;
      }
      case OpKind::Extract: {
        if (!(op.flags & kMayThrow)) break;
        const Type& t = m.type(m.in(op, 0));
        if (element_index_in_range(m, I, op, 1, op.n_in - 1, t)) {
          m.clear_op_flags(oi, kMayThrow);
          ++changed;
        }
        break;
      }
      case OpKind::Insert: {
        if (!(op.flags & kMayThrow)) break;
        const Type& t = m.type(m.in(op, 0));
        const int n_idx = op.n_in - 2;
        const ValueId v = m.in(op, op.n_in - 1);
        if (op.law & kInsertRun) {
          const double* p = const_data(m, I, m.in(op, 1));
          const int64_t lv = len(m, v);
          if (!p || lv < 1 || p[0] != std::trunc(p[0]) || p[0] < 0 ||
              p[0] + (double)lv > (double)t.size())
            break;
        } else if (n_idx == 1 && m.type(m.in(op, 1)).rank >= 1) {
          // Several elements: a constant index vector in range, and a value
          // of matching length.
          const double* p = const_data(m, I, m.in(op, 1));
          const int64_t n = len(m, m.in(op, 1));
          bool ok = p != nullptr && (len(m, v) == n || len(m, v) == 1);
          for (int64_t k = 0; ok && k < n; ++k)
            ok = p[k] == std::trunc(p[k]) && p[k] >= 0 && p[k] < t.size();
          if (!ok) break;
        } else if (len(m, v) < 1 ||
                   !element_index_in_range(m, I, op, 1, n_idx, t)) {
          break;
        }
        m.clear_op_flags(oi, kMayThrow);
        ++changed;
        break;
      }
      case OpKind::Gather:
      case OpKind::ScatterAdd: {
        if (!(op.flags & kMayThrow) || !gather_indices_in_range(m, I, op))
          break;
        m.clear_op_flags(oi, kMayThrow);
        ++changed;
        break;
      }
      case OpKind::Binary: {
        const BinaryOp b = (BinaryOp)op.sub;
        if (!(op.flags & kMayThrow) || (op.flags & kKeepUnread)) break;
        if (b != BinaryOp::IDiv && b != BinaryOp::IMod) break;
        const double* p = const_data(m, I, m.in(op, 1));
        if (!p) break;
        bool ok = true;
        for (int64_t k = 0, n = len(m, m.in(op, 1)); ok && k < n; ++k)
          ok = p[k] != 0.0 && p[k] == std::trunc(p[k]);
        if (!ok) break;
        m.clear_op_flags(oi, kMayThrow);
        ++changed;
        break;
      }
      case OpKind::Cast: {
        // ToI32 of an I1 (0 or 1) is never NaN or out of range.
        if (!(op.flags & kMayThrow) || (op.flags & kKeepUnread) ||
            (CastOp)op.sub != CastOp::ToI32 ||
            m.type(m.in(op, 0)).elem != Elem::I1)
          break;
        m.clear_op_flags(oi, kMayThrow);
        ++changed;
        break;
      }
      case OpKind::Unary:  // the domains of unary ops: domain_of above
        break;
      case OpKind::Cmp: {
        if (op.n_in != 2 || op.n_out != 1 || len(m, m.out(op, 0)) != 1) break;
        const ValueId y = m.out(op, 0);
        if (m.type(y).elem != Elem::I1) break;
        const ValueId lhs = m.in(op, 0), rhs = m.in(op, 1);
        CmpOp cmp = (CmpOp)op.sub;
        int folded = -1;  // 0 = false, 1 = true
        if (lhs == rhs && (cmp == CmpOp::Ne || cmp == CmpOp::Eq)) {
          if (prove_prop_at(m, I, oi, lhs, ValProp::NotNan))
            folded = (cmp == CmpOp::Eq) ? 1 : 0;
        } else {
          ValueId ix{};
          if (match_is_inf_cmp(m, I, op, &ix) &&
              prove_prop_at(m, I, oi, ix, ValProp::Finite)) {
            folded = 0;
          } else {
            ValueId x{};
            const double* cp = nullptr;
            if (len(m, rhs) == 1 && (cp = const_data(m, I, rhs)) != nullptr) {
              x = lhs;
            } else if (len(m, lhs) == 1 &&
                       (cp = const_data(m, I, lhs)) != nullptr) {
              x = rhs;
              switch (cmp) {
                case CmpOp::Lt:
                  cmp = CmpOp::Gt;
                  break;
                case CmpOp::Le:
                  cmp = CmpOp::Ge;
                  break;
                case CmpOp::Gt:
                  cmp = CmpOp::Lt;
                  break;
                case CmpOp::Ge:
                  cmp = CmpOp::Le;
                  break;
                default:
                  break;
              }
            }
            if (cp && !std::isnan(*cp) && x.valid() &&
                const_data(m, I, x) == nullptr) {
              const double c = *cp;
              if (cmp == CmpOp::Ge || cmp == CmpOp::Gt || cmp == CmpOp::Le ||
                  cmp == CmpOp::Lt) {
                const bool is_lower = (cmp == CmpOp::Ge || cmp == CmpOp::Gt);
                const bool strict = (cmp == CmpOp::Gt || cmp == CmpOp::Lt);
                if (prove_prop_at(m, I, oi, x, ValProp::NotNan) &&
                    prove_bound_at(m, I, oi, x, is_lower, c, strict)) {
                  folded = 1;
                } else if (prove_bound_at(m, I, oi, x, !is_lower, c, !strict)) {
                  // For ordered comparisons, NaN also evaluates to false, so
                  // proving the opposite bound for non-NaN x suffices for
                  // false.
                  folded = 0;
                }
              } else if (cmp == CmpOp::Eq) {
                if (prove_bound_at(m, I, oi, x, true, c, /*strict=*/true) ||
                    prove_bound_at(m, I, oi, x, false, c, /*strict=*/true))
                  folded = 0;
              }
            }
          }
        }
        if (folded >= 0) {
          const double val = folded ? 1.0 : 0.0;
          const_replace.push_back({oi, const_op_for(m, y, &val)});
          ++changed;
        }
        break;
      }
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::Ternary:
      case OpKind::Select:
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
      case OpKind::DotRun:
      case OpKind::CustomVjp:
      case OpKind::Count_:
        break;
    }
  }
  if (!const_replace.empty()) {
    std::unordered_map<uint32_t, OpId> rep;
    for (const auto& [old_op, new_op] : const_replace) rep[old_op.v] = new_op;
    vector<RegionId> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](RegionId r) { regions.push_back(r); });
    for (RegionId r : regions) {
      for (OpId& oi : m.region(r).ops) {
        const auto it = rep.find(oi.v);
        if (it != rep.end()) oi = it->second;
      }
    }
  }
  if (!rm.empty()) apply_remap(m, fn_idx, rm);
  const int dropped = drop_ops(m, fn_idx, drop);
  if (st) st->ops_removed += dropped;
  return changed;
}

// ---------------------------------------------------------------------------
// Leaf-guard hoisting for O(N) Loop-1 domain-check loops.
//
// When a Loop-1 check loop (For(lo..hi) with n_out == 0 containing only pure
// ops + rejecting If guards) checks conditions whose bounds are already proven
// for non-NaN values (e.g. binomial_lpmf checking 0 <= p[i] <= 1 where
// p = inv_logit(eta), or lognormal_lpdf checking y[i] >= 0 where y is from
// OP_CONSTRAIN_LOWER), the loop can only reject if some input leaf is NaN or
// non-finite. When the total leaf element count K << N (K * 4 <= N, K <= 64),
// wrap the loop in `if (any_bad_leaf) { <exact Loop 1> }` so the normal path
// executes in O(K) while NaN/Inf inputs still run the exact Loop 1 and throw
// the identical Stan error and index.

struct LeafGuard {
  ValueId val{};
  ValProp prop = ValProp::NotNan;
};

bool value_dominates_op(const Module& m, uint32_t fn_idx, const FnInfo& I,
                        ValueId v, OpId at_oi) {
  const RegionId target_r = I.op_region[at_oi.v];
  const OpId d = I.def(v);
  if (!d.valid()) {
    // Function parameter or region argument of target_r / ancestor region.
    for (ValueId p : m.functions[fn_idx].params)
      if (p == v) return true;
    RegionId r = target_r;
    for (int guard = 0; r.valid() && guard < 1 << 16; ++guard) {
      for (ValueId a : m.region(r).args)
        if (a == v) return true;
      r = I.region_parent[r.v];
    }
    return false;
  }
  const RegionId def_r = I.op_region[d.v];
  if (def_r == target_r) return I.op_pos[d.v] < I.op_pos[at_oi.v];
  RegionId r = I.region_parent[target_r.v];
  for (int guard = 0; r.valid() && guard < 1 << 16; ++guard) {
    if (r == def_r) return true;
    r = I.region_parent[r.v];
  }
  return false;
}

bool collect_required_check_props(const Module& m, const FnInfo& I, OpId at_oi,
                                  ValueId cond, bool want_false,
                                  vector<LeafGuard>* reqs, int depth = 0) {
  if (depth > 8) return false;
  if (const double* cp = const_data(m, I, cond)) {
    if (len(m, cond) == 1) {
      const bool val = *cp != 0.0;
      return want_false ? !val : val;
    }
  }
  const OpId d = I.def(cond);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Not &&
      op.n_in == 1)
    return collect_required_check_props(m, I, at_oi, m.in(op, 0), !want_false,
                                        reqs, depth + 1);
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const auto bop = (BinaryOp)op.sub;
    if (bop == BinaryOp::Or && want_false)
      return collect_required_check_props(m, I, at_oi, m.in(op, 0), true, reqs,
                                          depth + 1) &&
             collect_required_check_props(m, I, at_oi, m.in(op, 1), true, reqs,
                                          depth + 1);
    if (bop == BinaryOp::And && !want_false)
      return collect_required_check_props(m, I, at_oi, m.in(op, 0), false, reqs,
                                          depth + 1) &&
             collect_required_check_props(m, I, at_oi, m.in(op, 1), false, reqs,
                                          depth + 1);
    return false;
  }
  if (op.kind == OpKind::Cmp && op.n_in == 2) {
    const ValueId lhs = m.in(op, 0), rhs = m.in(op, 1);
    CmpOp cmp = (CmpOp)op.sub;
    if (lhs == rhs) {
      if (cmp == CmpOp::Ne && want_false) {
        reqs->push_back({lhs, ValProp::NotNan});
        return true;
      }
      if (cmp == CmpOp::Eq && !want_false) {
        reqs->push_back({lhs, ValProp::NotNan});
        return true;
      }
      return false;
    }
    ValueId ix{};
    if (want_false && match_is_inf_cmp(m, I, op, &ix)) {
      reqs->push_back({ix, ValProp::Finite});
      return true;
    }
    ValueId x{};
    const double* cp = nullptr;
    if (len(m, rhs) == 1 && (cp = const_data(m, I, rhs)) != nullptr) {
      x = lhs;
    } else if (len(m, lhs) == 1 && (cp = const_data(m, I, lhs)) != nullptr) {
      x = rhs;
      switch (cmp) {
        case CmpOp::Lt:
          cmp = CmpOp::Gt;
          break;
        case CmpOp::Le:
          cmp = CmpOp::Ge;
          break;
        case CmpOp::Gt:
          cmp = CmpOp::Lt;
          break;
        case CmpOp::Ge:
          cmp = CmpOp::Le;
          break;
        default:
          break;
      }
    }
    if (!cp || std::isnan(*cp) || !x.valid()) return false;
    const double c = *cp;
    if (cmp == CmpOp::Ge || cmp == CmpOp::Gt || cmp == CmpOp::Le ||
        cmp == CmpOp::Lt) {
      const bool is_lower = (cmp == CmpOp::Ge || cmp == CmpOp::Gt);
      const bool strict = (cmp == CmpOp::Gt || cmp == CmpOp::Lt);
      if (!want_false) {
        // Want `x <cmp> c` to be TRUE: need bound for non-NaN x + NotNan(x).
        if (!prove_bound_at(m, I, d, x, is_lower, c, strict)) return false;
        reqs->push_back({x, ValProp::NotNan});
        return true;
      } else {
        // Want `x <cmp> c` to be FALSE: opposite bound for non-NaN x suffices.
        return prove_bound_at(m, I, d, x, !is_lower, c, !strict);
      }
    }
  }
  return false;
}

void add_leaf_guard(vector<LeafGuard>* leaves, ValueId v, ValProp prop) {
  for (auto& lg : *leaves) {
    if (lg.val == v) {
      if (prop == ValProp::Finite) lg.prop = ValProp::Finite;
      return;
    }
  }
  leaves->push_back({v, prop});
}

bool expand_to_leaf_guards(const Module& m, uint32_t fn_idx, const FnInfo& I,
                           OpId loop_oi, ValueId v, ValProp prop,
                           vector<LeafGuard>* leaves, int depth = 0) {
  if (depth > 12) return false;
  if (!value_dominates_op(m, fn_idx, I, v, loop_oi)) return false;
  if (prove_prop_at(m, I, loop_oi, v, prop)) return true;

  // If `v` is bounded both below and above by finite constants for non-NaN
  // values, then NotNan(v) implies Finite(v).
  if (prop == ValProp::Finite &&
      prove_bound_at(m, I, loop_oi, v, true, -1e300, false) &&
      prove_bound_at(m, I, loop_oi, v, false, 1e300, false))
    prop = ValProp::NotNan;

  const OpId d = I.def(v);
  if (d.valid()) {
    const Op op = m.op(d);
    if ((op.kind == OpKind::Gather && op.n_in >= 2) ||
        (op.kind == OpKind::Extract && op.n_in >= 2) ||
        ((op.kind == OpKind::Reshape || op.kind == OpKind::Broadcast ||
          op.kind == OpKind::Copy) &&
         op.n_in >= 1)) {
      if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 0), prop,
                                leaves, depth + 1))
        return true;
    } else if (op.kind == OpKind::Insert && op.n_in >= 3) {
      vector<LeafGuard> tmp = *leaves;
      if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 0), prop, &tmp,
                                depth + 1) &&
          expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, op.n_in - 1),
                                prop, &tmp, depth + 1)) {
        *leaves = std::move(tmp);
        return true;
      }
    } else if (op.kind == OpKind::Select && op.n_in == 3) {
      vector<LeafGuard> tmp = *leaves;
      if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 1), prop, &tmp,
                                depth + 1) &&
          expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 2), prop, &tmp,
                                depth + 1)) {
        *leaves = std::move(tmp);
        return true;
      }
    } else if (op.kind == OpKind::Unary && op.n_in == 1) {
      const ValueId a = m.in(op, 0);
      switch ((UnaryOp)op.sub) {
        case UnaryOp::InvLogit:
        case UnaryOp::Tanh:
        case UnaryOp::Erf:
        case UnaryOp::Erfc:
          if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, a, ValProp::NotNan,
                                    leaves, depth + 1))
            return true;
          break;
        case UnaryOp::Neg:
        case UnaryOp::Fabs:
        case UnaryOp::Log1pExp:
          if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, a, prop, leaves,
                                    depth + 1))
            return true;
          break;
        case UnaryOp::Exp:
        case UnaryOp::Square:
          if (prop == ValProp::NotNan &&
              expand_to_leaf_guards(m, fn_idx, I, loop_oi, a, ValProp::NotNan,
                                    leaves, depth + 1))
            return true;
          break;
        default:
          break;
      }
    } else if (op.kind == OpKind::Binary && op.n_in == 2 &&
               prop == ValProp::NotNan) {
      const ValueId a = m.in(op, 0), b = m.in(op, 1);
      const auto bop = (BinaryOp)op.sub;
      if (bop == BinaryOp::Add || bop == BinaryOp::Sub) {
        // finite + not_nan is guaranteed not_nan (finite +/- Inf = +/-Inf).
        {
          vector<LeafGuard> tmp = *leaves;
          if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, a, ValProp::Finite,
                                    &tmp, depth + 1) &&
              expand_to_leaf_guards(m, fn_idx, I, loop_oi, b, ValProp::NotNan,
                                    &tmp, depth + 1)) {
            *leaves = std::move(tmp);
            return true;
          }
        }
        {
          vector<LeafGuard> tmp = *leaves;
          if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, a, ValProp::NotNan,
                                    &tmp, depth + 1) &&
              expand_to_leaf_guards(m, fn_idx, I, loop_oi, b, ValProp::Finite,
                                    &tmp, depth + 1)) {
            *leaves = std::move(tmp);
            return true;
          }
        }
      } else if (bop == BinaryOp::Mul) {
        vector<LeafGuard> tmp = *leaves;
        if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, a, ValProp::Finite,
                                  &tmp, depth + 1) &&
            expand_to_leaf_guards(m, fn_idx, I, loop_oi, b, ValProp::Finite,
                                  &tmp, depth + 1)) {
          *leaves = std::move(tmp);
          return true;
        }
      }
    } else if (op.kind == OpKind::CallKernel &&
               (KernelCall)op.sub == KernelCall::Forward &&
               op.aux < m.sites.size() && op.n_out >= 1 && m.out(op, 0) == v) {
      switch (m.sites[op.aux].opcode) {
        case OP_GATHER:
        case OP_NEG:
          if (op.n_in >= 1 &&
              expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 0), prop,
                                    leaves, depth + 1))
            return true;
          break;
        case OP_ADD:
        case OP_SUB:
          if (prop == ValProp::NotNan && op.n_in == 2) {
            const ValueId a = m.in(op, 0), b = m.in(op, 1);
            {
              vector<LeafGuard> tmp = *leaves;
              if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, a,
                                        ValProp::Finite, &tmp, depth + 1) &&
                  expand_to_leaf_guards(m, fn_idx, I, loop_oi, b,
                                        ValProp::NotNan, &tmp, depth + 1)) {
                *leaves = std::move(tmp);
                return true;
              }
            }
            {
              vector<LeafGuard> tmp = *leaves;
              if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, a,
                                        ValProp::NotNan, &tmp, depth + 1) &&
                  expand_to_leaf_guards(m, fn_idx, I, loop_oi, b,
                                        ValProp::Finite, &tmp, depth + 1)) {
                *leaves = std::move(tmp);
                return true;
              }
            }
          }
          break;
        case OP_MUL:
          if (prop == ValProp::NotNan && op.n_in == 2) {
            vector<LeafGuard> tmp = *leaves;
            if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 0),
                                      ValProp::Finite, &tmp, depth + 1) &&
                expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 1),
                                      ValProp::Finite, &tmp, depth + 1)) {
              *leaves = std::move(tmp);
              return true;
            }
          }
          break;
        case OP_ADD_N:
          if (prop == ValProp::NotNan && op.n_in >= 2) {
            vector<LeafGuard> tmp = *leaves;
            bool ok = true;
            for (int k = 0; k < op.n_in && ok; ++k)
              ok = expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, k),
                                         ValProp::Finite, &tmp, depth + 1);
            if (ok) {
              *leaves = std::move(tmp);
              return true;
            }
          }
          break;
        case OP_INV_LOGIT:
        case OP_TANHV:
        case OP_PHI:
        case OP_PHI_APPROX:
          if (op.n_in >= 1 &&
              expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 0),
                                    ValProp::NotNan, leaves, depth + 1))
            return true;
          break;
        case OP_EXPV:
        case OP_SQUARE:
        case OP_CONSTRAIN_POS_ORDERED:
          if (prop == ValProp::NotNan && op.n_in >= 1 &&
              expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 0),
                                    ValProp::NotNan, leaves, depth + 1))
            return true;
          break;
        case OP_CONSTRAIN_LOWER:
        case OP_CONSTRAIN_UPPER:
          if (prop == ValProp::NotNan && op.n_in >= 2) {
            vector<LeafGuard> tmp = *leaves;
            if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 0),
                                      ValProp::NotNan, &tmp, depth + 1) &&
                expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 1),
                                      ValProp::Finite, &tmp, depth + 1)) {
              *leaves = std::move(tmp);
              return true;
            }
          }
          break;
        case OP_CONSTRAIN_LU:
          if (op.n_in >= 3) {
            vector<LeafGuard> tmp = *leaves;
            if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 0),
                                      ValProp::NotNan, &tmp, depth + 1) &&
                expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 1),
                                      ValProp::Finite, &tmp, depth + 1) &&
                expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 2),
                                      ValProp::Finite, &tmp, depth + 1)) {
              *leaves = std::move(tmp);
              return true;
            }
          }
          break;
        default:
          break;
      }
    }
  }

  // Base case: stop at a small static F64 leaf value dominating the loop.
  const Type& tv = m.type(v);
  if (tv.size_class == SizeClass::Static && tv.elem == Elem::F64 &&
      tv.size() >= 1 && tv.size() <= 64) {
    add_leaf_guard(leaves, v, prop);
    return true;
  }
  return false;
}

int hoist_check_loops_to_leaf_guards(Module& m, uint32_t fn_idx,
                                     PassStats* st) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;

  const FnInfo I = analyze(m, fn_idx, false);
  std::unordered_set<uint32_t> drop_loops;
  std::unordered_map<uint32_t, vector<LeafGuard>> wrap_loops;

  for (OpId foi : I.ops) {
    const Op fop = m.op(foi);
    if (fop.kind != OpKind::For || fop.n_out != 0 || fop.n_regions != 1)
      continue;
    int64_t lo = 0, hi = -1;
    if (!for_bounds(m, I, fop, &lo, &hi) || lo > hi) continue;
    const int64_t N = hi - lo + 1;
    if (N < 16) continue;
    // Skip if already wrapped inside an If guard (idempotence).
    const OpId parent_op = I.region_owner[I.op_region[foi.v].v];
    if (parent_op.valid() && m.op(parent_op).kind == OpKind::If) continue;

    const Region& r1 = m.region(fop.region_id(0));
    if (r1.args.size() != 1 || r1.ops.empty()) continue;
    const ValueId iv = r1.args[0];

    bool ok = true;
    int n_guards = 0;
    vector<LeafGuard> raw_reqs;
    for (OpId oi : r1.ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Yield) continue;
      if (op.kind == OpKind::If && op.n_in == 1 && op.n_out == 0 &&
          op.n_regions == 2) {
        const bool t_rej = region_always_rejects(m, op.region_id(0));
        const bool e_rej = region_always_rejects(m, op.region_id(1));
        auto region_empty = [&](RegionId rr) {
          for (OpId xoi : m.region(rr).ops)
            if (m.op(xoi).kind != OpKind::Yield) return false;
          return true;
        };
        if (t_rej && region_empty(op.region_id(1))) {
          if (!collect_required_check_props(m, I, oi, m.in(op, 0),
                                            /*want_false=*/true, &raw_reqs)) {
            ok = false;
            break;
          }
          ++n_guards;
          continue;
        }
        if (e_rej && region_empty(op.region_id(0))) {
          if (!collect_required_check_props(m, I, oi, m.in(op, 0),
                                            /*want_false=*/false, &raw_reqs)) {
            ok = false;
            break;
          }
          ++n_guards;
          continue;
        }
        ok = false;
        break;
      }
      if (op.n_regions > 0 || op_is_pinned(op)) {
        ok = false;
        break;
      }
    }
    if (!ok || n_guards == 0) continue;

    // Unwrap Extract(vec, iv) -> vec and expand each requirement to leaves.
    vector<LeafGuard> leaves;
    for (const LeafGuard& req : raw_reqs) {
      ValueId target = req.val;
      const OpId td = I.def(target);
      if (td.valid()) {
        const Op top = m.op(td);
        if (top.kind == OpKind::Extract && top.n_in == 2 && m.in(top, 1) == iv)
          target = m.in(top, 0);
      }
      if (!expand_to_leaf_guards(m, fn_idx, I, foi, target, req.prop,
                                 &leaves)) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;

    int64_t K = 0;
    for (const LeafGuard& lg : leaves) K += len(m, lg.val);
    if (K == 0) {
      drop_loops.insert(foi.v);
    } else if (K <= 64 && K * 4 <= N) {
      wrap_loops.emplace(foi.v, std::move(leaves));
    }
  }

  if (drop_loops.empty() && wrap_loops.empty()) return 0;

  int changed = 0;
  Builder b(m);
  auto emit_scalar_bad = [&](Builder& bb, ValueId x, ValProp prop) -> ValueId {
    const ValueId is_nan = bb.cmp(CmpOp::Ne, x, x);
    if (prop == ValProp::NotNan) return is_nan;
    const ValueId ax = bb.unary(UnaryOp::Fabs, x);
    const ValueId inf = bb.constant(std::numeric_limits<double>::infinity());
    const ValueId is_inf = bb.cmp(CmpOp::Eq, ax, inf);
    return bb.binary(BinaryOp::Or, is_inf, is_nan);
  };
  auto emit_const_i1 = [&](Builder& bb, bool v) -> ValueId {
    const uint32_t at = (uint32_t)bb.module().pool.size();
    bb.module().pool.push_back(v ? 1.0 : 0.0);
    Type t = Type::scalar(Elem::I1);
    t.flags = kData;
    return bb.emit1(OpKind::Const, 0, {}, t, at);
  };

  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    bool touches = false;
    for (OpId oi : m.region(r).ops) {
      if (drop_loops.count(oi.v) || wrap_loops.count(oi.v)) {
        touches = true;
        break;
      }
    }
    if (!touches) continue;
    const vector<OpId> orig_ops = m.region(r).ops;
    m.region(r).ops.clear();
    b.set_region(r);
    for (OpId oi : orig_ops) {
      if (drop_loops.count(oi.v)) {
        ++changed;
        if (st) ++st->ops_removed;
        continue;
      }
      auto wit = wrap_loops.find(oi.v);
      if (wit == wrap_loops.end()) {
        m.region(r).ops.push_back(oi);
        continue;
      }
      ValueId any_bad{};
      auto or_bad = [&](ValueId c) {
        any_bad = any_bad.valid() ? b.binary(BinaryOp::Or, any_bad, c) : c;
      };
      for (const LeafGuard& lg : wit->second) {
        const int64_t L = len(m, lg.val);
        if (L == 1) {
          or_bad(emit_scalar_bad(b, lg.val, lg.prop));
        } else if (L <= 4) {
          for (int64_t k = 0; k < L; ++k) {
            Type et = Type::scalar(Elem::F64);
            et.flags = (uint8_t)(m.type(lg.val).flags & kStaticVar);
            const ValueId e =
                b.emit1(OpKind::Extract, 0,
                        {lg.val, b.constant_i32((int32_t)k)}, et, 0, 0, 0u);
            or_bad(emit_scalar_bad(b, e, lg.prop));
          }
        } else {
          vector<ValueId> outs = b.for_loop(
              b.constant_i32(0), b.constant_i32((int32_t)(L - 1)),
              {emit_const_i1(b, false)},
              [&](ValueId iv,
                  const vector<ValueId>& carried) -> vector<ValueId> {
                Type et = Type::scalar(Elem::F64);
                et.flags = (uint8_t)(m.type(lg.val).flags & kStaticVar);
                const ValueId e =
                    b.emit1(OpKind::Extract, 0, {lg.val, iv}, et, 0, 0, 0u);
                return {b.binary(BinaryOp::Or, carried[0],
                                 emit_scalar_bad(b, e, lg.prop))};
              });
          or_bad(outs[0]);
        }
      }
      b.if_else(
          any_bad,
          [&]() -> vector<ValueId> {
            m.region(b.current_region()).ops.push_back(oi);
            return {};
          },
          [&]() -> vector<ValueId> { return {}; });
      ++changed;
    }
  }
  return changed;
}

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

// ---------------------------------------------------------------------------
// Folding values that depend only on constants and data

// Runs ops of `m` with the interpreter, in a function of their own that is
// added for the evaluator's lifetime. Values persist between runs, so an op
// may read what an earlier run computed. The module's layout is restored
// afterwards; nothing may be appended to the pool meanwhile.
}  // namespace

namespace pass_detail {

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

}  // namespace pass_detail

namespace {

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

// ---------------------------------------------------------------------------
// Dead code, control folding and loop-carried values

bool dce_root(const Op& op) {
  if (op_is_pinned(op)) return true;
  if (op.kind == OpKind::Insert && (op.law & kInsertSaveOld)) return true;
  if (op.kind == OpKind::For && (op.law & kLoopPushTrip)) return true;
  if (op.kind == OpKind::While && (op.law & kLoopPushTrip)) return true;
  if (op.kind == OpKind::If && (op.law & kIfPushBit)) return true;
  if (op.kind == OpKind::CallKernel &&
      static_cast<KernelCall>(op.sub) != KernelCall::Forward)
    return true;
  return (op_traits(op.kind).traits & (kTraitSideEffect | kTraitMayThrow)) != 0;
}

// How liveness treats a live control op's results.
enum class ResultLiveness : uint8_t {
  // Every operand of its Yields is live. dead_code needs this: dropping
  // the ops that a live op's dead result yields would leave the Yield
  // reading values that no op defines.
  Whole,
  // A live If makes live only the Yield operands of its live results.
  // prune_carried takes this to find a loop's dead carried values when the
  // loop body updates them inside an If, and removes the If's dead results
  // before dead_code runs again.
  PerIfResult,
  // As PerIfResult, and a For or While makes live only the Yield operands
  // of the carried values that its live results or its body need. An
  // analysis only (mark_unread_ops): no pass drops ops by it.
  PerResult,
};

// Live values of the ops in `ops` (pre-order, with nested ops), given
// `live` on entry; marks live_op. `root` says which ops are live whatever
// reads them; `results` how a live control op's results make its Yield
// operands live.
void liveness(const Module& m, const vector<OpId>& ops,
              vector<uint8_t>& live_op, vector<uint8_t>& live_val,
              bool (*root)(const Op&) = dce_root,
              ResultLiveness results = ResultLiveness::Whole) {
  std::function<bool(const Op&)> nested_live = [&](const Op& op) {
    for (int k = 0; k < op.n_regions; ++k)
      for (OpId oi : m.region(op, k).ops)
        if (m.op(oi).kind != OpKind::Yield && live_op[oi.v]) return true;
    return false;
  };
  bool changed = true;
  const auto mark = [&](ValueId v) {
    if (live_val[v.v]) return;
    live_val[v.v] = 1;
    changed = true;
  };
  // The Yield operands of a live control op that results say are live.
  // False when the op takes the Whole form.
  const auto mark_per_result = [&](const Op& op) {
    if (results == ResultLiveness::Whole) return false;
    if (op.kind == OpKind::If) {
      for (int r = 0; r < op.n_regions; ++r) {
        const std::optional<Op> y = yield_of(m, m.region(op, r));
        for (int k = 0; y && k < y->n_in && k < op.n_out; ++k)
          if (live_val[m.out(op, k).v]) mark(m.in(*y, k));
      }
      return true;
    }
    if (results != ResultLiveness::PerResult ||
        (op.law & (kForReverse | kLoopPushTrip)))
      return false;
    if (op.kind == OpKind::For && op.n_regions == 1) {
      const Region& body = m.region(op, 0);
      const std::optional<Op> y = yield_of(m, body);
      const int n = op.n_out;
      if (!y || y->n_in != n || (int)body.args.size() != n + 1 ||
          op.n_in != n + 2)
        return false;
      mark(m.in(op, 0));
      mark(m.in(op, 1));
      for (int k = 0; k < n; ++k)
        if (live_val[m.out(op, k).v] || live_val[body.args[(size_t)k + 1].v]) {
          mark(m.in(*y, k));
          mark(m.in(op, 2 + k));
        }
      return true;
    }
    if (op.kind == OpKind::While && op.n_regions == 2) {
      const Region& before = m.region(op, 0);
      const Region& after = m.region(op, 1);
      const std::optional<Op> yb = yield_of(m, before);
      const std::optional<Op> ya = yield_of(m, after);
      const int nc = op.n_in, nf = op.n_out;
      if (!yb || !ya || (int)before.args.size() != nc || ya->n_in != nc ||
          (int)after.args.size() != nf || yb->n_in != nf + 1)
        return false;
      mark(m.in(*yb, 0));
      for (int j = 0; j < nf; ++j)
        if (live_val[m.out(op, j).v] || live_val[after.args[(size_t)j].v])
          mark(m.in(*yb, j + 1));
      for (int k = 0; k < nc; ++k)
        if (live_val[before.args[(size_t)k].v]) {
          mark(m.in(op, k));
          mark(m.in(*ya, k));
        }
      return true;
    }
    return false;
  };
  while (changed) {
    changed = false;
    for (size_t p = ops.size(); p-- > 0;) {
      const OpId oi = ops[p];
      const Op op = m.op(oi);
      if (op.kind == OpKind::Yield) continue;
      // A control op taken per result is visited again on each sweep:
      // another of its results may have become live.
      const bool per_result =
          results != ResultLiveness::Whole && is_control(op.kind);
      if (live_op[oi.v] && !per_result) continue;
      bool live = live_op[oi.v] || root(op);
      for (int k = 0; !live && k < op.n_out; ++k)
        live = live_val[m.out(op, k).v] != 0;
      if (!live && is_control(op.kind)) live = nested_live(op);
      if (!live) continue;
      if (per_result && mark_per_result(op)) {
        if (!live_op[oi.v]) {
          live_op[oi.v] = 1;
          changed = true;
          if (op.kind == OpKind::If)
            for (int k = 0; k < op.n_in; ++k) mark(m.in(op, k));
        }
        continue;
      }
      if (live_op[oi.v]) continue;
      live_op[oi.v] = 1;
      changed = true;
      for (int k = 0; k < op.n_in; ++k) live_val[m.in(op, k).v] = 1;
      for (int r = 0; r < op.n_regions; ++r) {
        const std::optional<Op> y = yield_of(m, m.region(op, r));
        for (int k = 0; y && k < y->n_in; ++k) live_val[m.in(*y, k).v] = 1;
      }
    }
  }
}

}  // namespace
namespace pass_detail {
int dead_code(Module& m, uint32_t fn_idx, AnalysisCache& C) {
  const FnInfo& I = C.info(false);
  vector<uint8_t> live_op(m.num_ops(), 0), live_val(m.types.size(), 0);
  for (ValueId r : m.functions[fn_idx].results) live_val[r.v] = 1;
  liveness(m, I.ops, live_op, live_val);
  vector<uint8_t> drop(m.num_ops(), 0);
  for (OpId oi : I.ops)
    if (m.op(oi).kind != OpKind::Yield && !live_op[oi.v]) drop[oi.v] = 1;
  return C.changed(drop_ops(m, fn_idx, drop));
}
int dead_code(Module& m, uint32_t fn_idx) {
  AnalysisCache C(m, fn_idx);
  return dead_code(m, fn_idx, C);
}
int copy_propagate(Module& m, uint32_t fn_idx, AnalysisCache& C) {
  const FnInfo& I = C.info(false);
  Remap rm;
  int n = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::Copy || op.n_in != 1 || op.n_out != 1) continue;
    if (!same_shape(m.type(m.in(op, 0)), m.type(m.out(op, 0)))) continue;
    rm.set(m.out(op, 0), rm.get(m.in(op, 0)));
    ++n;
  }
  apply_remap(m, fn_idx, rm);
  return C.changed(n);
}
int copy_propagate(Module& m, uint32_t fn_idx) {
  AnalysisCache C(m, fn_idx);
  return copy_propagate(m, fn_idx, C);
}
}  // namespace pass_detail
namespace {

// If with a constant condition; For with zero or one trip; While whose
// first condition is constant false.
int fold_control(Module& m, uint32_t fn_idx, AnalysisCache& C, PassStats* st) {
  const FnInfo& I = C.info(false);
  Remap rm;
  int n = 0;
  // Whether `v` is a constant scalar, looking through the renames made so
  // far.
  auto cval = [&](ValueId v, double* x) {
    return const_scalar(m, I, rm.get(v), x);
  };
  std::function<void(RegionId)> region = [&](RegionId r) {
    const vector<OpId> ops = m.region(r).ops;
    vector<OpId> out;
    auto clear_dead = [&](RegionId dead) {
      walk_regions(m, dead, [&](RegionId rr) { m.region(rr).ops.clear(); });
    };
    auto inline_region = [&](RegionId inner) {
      region(inner);
      const std::optional<Op> y = yield_of(m, m.region(inner));
      for (OpId oi : m.region(inner).ops)
        if (m.op(oi).kind != OpKind::Yield) out.push_back(oi);
      m.region(inner).ops.clear();
      return y;
    };
    for (OpId oi : ops) {
      const Op op = m.op(oi);
      double c;
      if (op.kind == OpKind::If && op.n_regions == 2 &&
          !(op.law & kIfPushBit) && cval(m.in(op, 0), &c)) {
        const int take = c != 0.0 ? 0 : 1;
        const std::optional<Op> y = inline_region(op.region_id(take));
        clear_dead(op.region_id(1 - take));
        for (int k = 0; y && k < op.n_out && k < y->n_in; ++k)
          rm.set(m.out(op, k), m.in(*y, k));
        ++n;
        if (st) ++st->branches_folded;
        continue;
      }
      double lo, hi;
      if (op.kind == OpKind::For && !(op.law & (kForReverse | kLoopPushTrip)) &&
          cval(m.in(op, 0), &lo) && cval(m.in(op, 1), &hi)) {
        const double trip = hi - lo + 1;
        const Region& body = m.region(op, 0);
        if (trip <= 0) {
          clear_dead(op.region_id(0));
          for (int k = 0; k < op.n_out; ++k)
            rm.set(m.out(op, k), m.in(op, 2 + k));
          ++n;
          if (st) ++st->branches_folded;
          continue;
        }
        if (trip == 1 && !body.args.empty()) {
          const ValueId iv = body.args[0];
          const double lov = lo;
          out.push_back(const_op_for(m, iv, &lov));
          for (int k = 0; k < op.n_out && (size_t)k + 1 < body.args.size(); ++k)
            rm.set(body.args[(size_t)k + 1], m.in(op, 2 + k));
          const std::optional<Op> y = inline_region(op.region_id(0));
          for (int k = 0; y && k < op.n_out && k < y->n_in; ++k)
            rm.set(m.out(op, k), m.in(*y, k));
          ++n;
          if (st) ++st->branches_folded;
          continue;
        }
      }
      if (op.kind == OpKind::While && op.n_regions == 2 &&
          !(op.law & kLoopPushTrip)) {
        const Region& before = m.region(op, 0);
        const std::optional<Op> yb = yield_of(m, before);
        double cond;
        if (yb && yb->n_in >= 1 && cval(m.in(*yb, 0), &cond) && cond == 0.0) {
          for (int k = 0; k < op.n_in && (size_t)k < before.args.size(); ++k)
            rm.set(before.args[(size_t)k], m.in(op, k));
          const std::optional<Op> y = inline_region(op.region_id(0));
          clear_dead(op.region_id(1));
          for (int j = 0; y && j < op.n_out && j + 1 < y->n_in; ++j)
            rm.set(m.out(op, j), m.in(*y, j + 1));
          ++n;
          if (st) ++st->branches_folded;
          continue;
        }
      }
      for (int k = 0; k < op.n_regions; ++k) region(op.region_id(k));
      out.push_back(oi);
    }
    m.region(r).ops = std::move(out);
  };
  region(m.functions[fn_idx].body);
  apply_remap(m, fn_idx, rm);
  return n;
}

// The ops of a region and its nested regions, pre-order.
vector<OpId> subtree_ops(const Module& m, RegionId r) {
  vector<OpId> ops;
  walk_region(m, r, [&](OpId oi, RegionId) { ops.push_back(oi); });
  return ops;
}

// Live values of region `r` (and nested regions) when `seeds` are live.
// One RegionLive serves many calls: it keeps its arrays (one entry per op
// and per value of the module) and zeroes only the entries that its last
// call set, so a pass that asks once per loop does not clear the whole
// module for each loop. A result holds until the next call.
class RegionLive {
 public:
  const vector<uint8_t>& operator()(const Module& m, RegionId r,
                                    const vector<ValueId>& seeds) {
    for (OpId oi : ops_) live_op_[oi.v] = 0;
    for (ValueId v : set_) live_val_[v.v] = 0;
    if (live_op_.size() < m.num_ops()) live_op_.resize(m.num_ops(), 0);
    if (live_val_.size() < m.types.size()) live_val_.resize(m.types.size(), 0);
    ops_ = subtree_ops(m, r);
    for (ValueId v : seeds) live_val_[v.v] = 1;
    liveness(m, ops_, live_op_, live_val_, dce_root,
             ResultLiveness::PerIfResult);
    // liveness sets live_val only for the inputs of these ops (a Yield's
    // among them), so these and the seeds are what the next call zeroes.
    set_ = seeds;
    for (OpId oi : ops_) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) set_.push_back(m.in(op, k));
    }
    return live_val_;
  }

 private:
  vector<uint8_t> live_op_, live_val_;
  vector<OpId> ops_;
  vector<ValueId> set_;
};

template <typename T>
vector<T> keep_mask(const vector<T>& v, const vector<uint8_t>& keep,
                    size_t first = 0) {
  vector<T> out(v.begin(), v.begin() + (std::ptrdiff_t)first);
  for (size_t k = first; k < v.size(); ++k)
    if (keep[k - first]) out.push_back(v[k]);
  return out;
}

// Drops the results of the Ifs in `ops` (a loop body's subtree) that `live`
// says nothing live reads. A dropped carried value may still be a Yield
// operand of such an If, at any depth; this removes those reads at once,
// so no If yields a region argument that the loop no longer has. Ops that
// read a dropped result are dead, and dead_code removes them next.
int drop_dead_if_results(Module& m, const vector<OpId>& ops,
                         const vector<uint8_t>& live) {
  int dropped = 0;
  for (OpId oi : ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::If || op.n_regions != 2 || op.n_out == 0) continue;
    const RegionId rt = op.region_id(0), re = op.region_id(1);
    if (m.region(rt).ops.empty() || m.region(re).ops.empty()) continue;
    const OpId yt = m.region(rt).ops.back(), ye = m.region(re).ops.back();
    const Op ytop = m.op(yt), yeop = m.op(ye);
    const size_t n = op.n_out;
    if (ytop.kind != OpKind::Yield || yeop.kind != OpKind::Yield ||
        ytop.n_in != n || yeop.n_in != n)
      continue;
    vector<uint8_t> need(n, 0);
    for (size_t k = 0; k < n; ++k) need[k] = live[m.out(op, (int)k).v];
    const int dead = (int)std::count(need.begin(), need.end(), 0);
    if (dead == 0) continue;
    set_outs(m, oi, keep_mask(outs_of(m, op), need));
    set_ins(m, yt, keep_mask(ins_of(m, ytop), need));
    set_ins(m, ye, keep_mask(ins_of(m, yeop), need));
    dropped += dead;
  }
  return dropped;
}

int prune_carried(Module& m, uint32_t fn_idx, AnalysisCache& C) {
  const FnInfo& I = C.info(false);
  int pruned = 0;
  RegionLive region_live, region_live_b;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && !(op.law & kForReverse)) {
      const RegionId rb = op.region_id(0);
      const OpId yi =
          m.region(rb).ops.empty() ? OpId{} : m.region(rb).ops.back();
      if (!yi.valid() || m.op(yi).kind != OpKind::Yield) continue;
      const size_t n = op.n_out;
      if (m.region(rb).args.size() != n + 1 || m.op(yi).n_in != n) continue;
      vector<uint8_t> need(n, 0);
      for (size_t k = 0; k < n; ++k) need[k] = I.n_uses(m.out(op, (int)k)) > 0;
      const vector<uint8_t>* live = nullptr;
      for (bool changed = true; changed;) {
        changed = false;
        vector<ValueId> seeds;
        const Op yop = m.op(yi);
        for (size_t k = 0; k < n; ++k)
          if (need[k]) seeds.push_back(m.in(yop, (int)k));
        live = &region_live(m, rb, seeds);
        for (size_t k = 0; k < n; ++k)
          if (!need[k] && (*live)[m.region(rb).args[k + 1].v]) {
            need[k] = 1;
            changed = true;
          }
      }
      const int dead = (int)std::count(need.begin(), need.end(), 0);
      if (dead == 0) continue;
      set_ins(m, oi, keep_mask(ins_of(m, op), need, 2));
      set_outs(m, oi, keep_mask(outs_of(m, op), need));
      m.region(rb).args = keep_mask(m.region(rb).args, need, 1);
      set_ins(m, yi, keep_mask(ins_of(m, m.op(yi)), need));
      pruned += dead + drop_dead_if_results(m, subtree_ops(m, rb), *live);
    } else if (op.kind == OpKind::While && op.n_regions == 2) {
      const RegionId rb = op.region_id(0), ra = op.region_id(1);
      if (m.region(rb).ops.empty() || m.region(ra).ops.empty()) continue;
      const OpId yb = m.region(rb).ops.back(), ya = m.region(ra).ops.back();
      const Op ybop = m.op(yb), yaop = m.op(ya);
      if (ybop.kind != OpKind::Yield || yaop.kind != OpKind::Yield) continue;
      const size_t nc = op.n_in, nf = op.n_out;
      if (m.region(rb).args.size() != nc || yaop.n_in != nc ||
          m.region(ra).args.size() != nf || ybop.n_in != nf + 1)
        continue;
      vector<uint8_t> need_c(nc, 0), need_f(nf, 0);
      for (size_t j = 0; j < nf; ++j)
        need_f[j] = I.n_uses(m.out(op, (int)j)) > 0;
      const vector<uint8_t>*lb_last = nullptr, *la_last = nullptr;
      for (bool changed = true; changed;) {
        changed = false;
        vector<ValueId> sb{m.in(ybop, 0)}, sa;
        for (size_t j = 0; j < nf; ++j)
          if (need_f[j]) sb.push_back(m.in(ybop, (int)j + 1));
        for (size_t k = 0; k < nc; ++k)
          if (need_c[k]) sa.push_back(m.in(yaop, (int)k));
        lb_last = &region_live_b(m, rb, sb);
        la_last = &region_live(m, ra, sa);
        const vector<uint8_t>& lb = *lb_last;
        const vector<uint8_t>& la = *la_last;
        for (size_t j = 0; j < nf; ++j)
          if (!need_f[j] && la[m.region(ra).args[j].v]) {
            need_f[j] = 1;
            changed = true;
          }
        for (size_t k = 0; k < nc; ++k)
          if (!need_c[k] && lb[m.region(rb).args[k].v]) {
            need_c[k] = 1;
            changed = true;
          }
      }
      const int dead = (int)std::count(need_c.begin(), need_c.end(), 0) +
                       (int)std::count(need_f.begin(), need_f.end(), 0);
      if (dead == 0) continue;
      set_ins(m, oi, keep_mask(ins_of(m, op), need_c));
      set_outs(m, oi, keep_mask(outs_of(m, op), need_f));
      m.region(rb).args = keep_mask(m.region(rb).args, need_c);
      m.region(ra).args = keep_mask(m.region(ra).args, need_f);
      set_ins(m, yb, keep_mask(ins_of(m, ybop), need_f, 1));
      set_ins(m, ya, keep_mask(ins_of(m, yaop), need_c));
      pruned += dead;
      pruned += drop_dead_if_results(m, subtree_ops(m, rb), *lb_last);
      pruned += drop_dead_if_results(m, subtree_ops(m, ra), *la_last);
    } else if (op.kind == OpKind::If && op.n_regions == 2 && op.n_out > 0) {
      const RegionId rt = op.region_id(0), re = op.region_id(1);
      if (m.region(rt).ops.empty() || m.region(re).ops.empty()) continue;
      const OpId yt = m.region(rt).ops.back(), ye = m.region(re).ops.back();
      const Op ytop = m.op(yt), yeop = m.op(ye);
      if (ytop.kind != OpKind::Yield || yeop.kind != OpKind::Yield) continue;
      const size_t n = op.n_out;
      if (ytop.n_in != n || yeop.n_in != n) continue;
      vector<uint8_t> need(n, 0);
      for (size_t k = 0; k < n; ++k) need[k] = I.n_uses(m.out(op, (int)k)) > 0;
      const int dead = (int)std::count(need.begin(), need.end(), 0);
      if (dead == 0) continue;
      set_outs(m, oi, keep_mask(outs_of(m, op), need));
      set_ins(m, yt, keep_mask(ins_of(m, ytop), need));
      set_ins(m, ye, keep_mask(ins_of(m, yeop), need));
      pruned += dead;
    }
  }
  return pruned;
}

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

bool single_element_insert(const Module& m, const Op& op) {
  if (op.kind != OpKind::Insert || op.n_in < 3 || op.n_out != 1 ||
      (op.law & kInsertRun))
    return false;
  return !(op.n_in == 3 && m.type(m.in(op, 1)).rank >= 1);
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

// ---------------------------------------------------------------------------
// Kernel sites

// A copy of `old` rebound to `opcode`/`variant` with these lengths, keeping
// the contract flags of the old site. False when no kernel is registered.
}  // namespace
namespace pass_detail {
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
namespace {

vector<int64_t> operand_lengths(const Module& m, const Op& op) {
  vector<int64_t> l;
  for (int k = 0; k < op.n_in; ++k) l.push_back(len(m, m.in(op, k)));
  return l;
}

}  // namespace

// ---------------------------------------------------------------------------
// Passes

void pass_split_target_sums(Module& m, uint32_t fn_idx, const PassOptions&,
                            PassStats* stats) {
  // Repeated terms of one region.
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    std::unordered_map<uint32_t, vector<size_t>> at;
    const vector<OpId>& ops = m.region(r).ops;
    for (size_t p = 0; p < ops.size(); ++p) {
      const Op op = m.op(ops[p]);
      if (op.kind == OpKind::TargetAdd && op.n_in == 1 && f64(m, m.in(op, 0)))
        at[m.in(op, 0).v].push_back(p);
    }
    std::unordered_map<size_t, vector<OpId>> replace;
    std::unordered_set<size_t> gone;
    for (const auto& e : at) {
      if (e.second.size() < 2) continue;
      const ValueId v{e.first};
      const double k = (double)e.second.size();
      const auto kc = new_const(m, Type::scalar(), &k);
      Type pt = m.type(v);
      pt.flags = (uint8_t)(pt.flags & kStaticVar);
      const ValueId prod = add_value(m, pt);
      const OpId mul = add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Mul,
                              {v, kc.second}, {prod});
      const OpId first = ops[e.second[0]];
      const OpId ta =
          add_op(m, OpKind::TargetAdd, 0, {prod}, {}, 0, 0, m.op(first).flags);
      replace[e.second[0]] = {kc.first, mul, ta};
      for (size_t q = 1; q < e.second.size(); ++q) gone.insert(e.second[q]);
      if (stats) stats->target_terms_scaled += (int)e.second.size() - 1;
    }
    if (replace.empty()) continue;
    vector<OpId> out;
    for (size_t p = 0; p < ops.size(); ++p) {
      if (gone.count(p)) continue;
      const auto it = replace.find(p);
      if (it == replace.end())
        out.push_back(ops[p]);
      else
        out.insert(out.end(), it->second.begin(), it->second.end());
    }
    m.region(r).ops = std::move(out);
  }
}

int pass_sum_density_runs(Module& m, uint32_t fn_idx, PassStats* stats) {
  const RegionId body = m.functions[fn_idx].body;
  const FnInfo I = analyze(m, fn_idx);
  // The density call that defines a TargetAdd's term, when the term is a
  // scalar that only that TargetAdd reads.
  const auto density_term = [&](const Op& ta, uint32_t* site) {
    if (ta.kind != OpKind::TargetAdd || ta.n_in != 1) return false;
    const ValueId x = m.in(ta, 0);
    if (len(m, x) != 1 || !f64(m, x) || I.n_uses(x) != 1) return false;
    const OpId d = I.def(x);
    if (!d.valid() || I.op_region[d.v] != body) return false;
    const Op call = m.op(d);
    if (call.kind != OpKind::CallKernel || call.n_out != 1) return false;
    if (!has_op_trait(m.sites[call.aux].opcode, op_trait::kMergeableAnyDensity))
      return false;
    *site = call.aux;
    return true;
  };
  const auto same_kernel = [&](uint32_t a, uint32_t b) {
    return m.sites[a].opcode == m.sites[b].opcode &&
           m.sites[a].variant == m.sites[b].variant;
  };
  const auto adds_to_target = [&](OpId oi) {
    bool found = false;
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_regions; ++k)
      walk_region(m, op.region_id(k), [&](OpId x, RegionId) {
        if (m.op(x).kind == OpKind::TargetAdd) found = true;
      });
    return found;
  };
  const vector<OpId> ops = m.region(body).ops;
  // The longest chain of body ops that leads to each op. The trips of a loop
  // that a vector call could stand for compute their terms the same way, so
  // the terms are equally deep; a term that a value carried from trip to
  // trip reaches is deeper on every trip.
  std::unordered_map<uint32_t, int64_t> depth;
  for (OpId oi : ops) {
    int64_t d = 0;
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k) {
      const auto it = depth.find(I.def(m.in(op, k)).v);
      if (it != depth.end()) d = std::max(d, it->second + 1);
    }
    depth[oi.v] = d;
  }
  // Runs of TargetAdds, by position in the body, and their terms.
  struct Run {
    vector<size_t> at;
    vector<ValueId> terms;
    uint32_t site = 0;
    int64_t depth = 0;
  };
  vector<Run> runs;
  Run cur;
  const auto close = [&] {
    if ((int64_t)cur.terms.size() > kPlainSumMax) runs.push_back(cur);
    cur = Run{};
  };
  for (size_t p = 0; p < ops.size(); ++p) {
    const Op op = m.op(ops[p]);
    if (op.kind == OpKind::TargetAdd) {
      uint32_t site = 0;
      if (!density_term(op, &site)) {
        close();
        continue;
      }
      const int64_t d = depth[I.def(m.in(op, 0)).v];
      if (!cur.terms.empty() &&
          (!same_kernel(cur.site, site) || cur.depth != d))
        close();
      cur.site = site;
      cur.depth = d;
      cur.at.push_back(p);
      cur.terms.push_back(m.in(op, 0));
    } else if (op.n_regions && adds_to_target(ops[p])) {
      close();
    }
  }
  close();
  if (runs.empty()) return 0;
  std::unordered_map<size_t, vector<OpId>> replace;
  std::unordered_set<size_t> gone;
  for (const Run& run : runs) {
    uint8_t flags = 0;
    for (ValueId t : run.terms)
      flags |= (uint8_t)(m.type(t).flags & kStaticVar);
    Type st = Type::scalar();
    st.flags = flags;
    vector<OpId> emitted;
    const double zero = 0.0;
    const auto zc = new_const(m, Type::scalar(), &zero);
    emitted.push_back(zc.first);
    const auto add = [&](ValueId a, ValueId b) {
      const ValueId out = add_value(m, st);
      emitted.push_back(
          add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Add, {a, b}, {out}));
      return out;
    };
    const auto term = [&](int64_t i) { return run.terms[(size_t)i]; };
    // pairwise_sum (pairwise_sum.hpp), op for op.
    std::function<ValueId(int64_t, int64_t)> pairwise = [&](int64_t b,
                                                            int64_t e) {
      const int64_t n = e - b;
      const auto blocks = [&](int nb) {
        vector<int64_t> start((size_t)nb + 1);
        start[0] = b;
        start[(size_t)nb] = e;
        for (int step = nb; step > 1; step /= 2)
          for (int j = 0; j < nb; j += step)
            start[(size_t)(j + step / 2)] =
                start[(size_t)j] +
                (start[(size_t)(j + step)] - start[(size_t)j]) / 2;
        const int64_t mm = n / nb;
        vector<ValueId> sum((size_t)nb, zc.second);
        for (int64_t t = 0; t < mm; ++t)
          for (int j = 0; j < nb; ++j)
            sum[(size_t)j] = add(sum[(size_t)j], term(start[(size_t)j] + t));
        for (int j = 0; j < nb; ++j)
          if (start[(size_t)j] + mm < start[(size_t)j + 1])
            sum[(size_t)j] = add(sum[(size_t)j], term(start[(size_t)j] + mm));
        for (int width = nb; width > 1; width /= 2)
          for (int j = 0; j < width / 2; ++j)
            sum[(size_t)j] =
                add(sum[(size_t)(2 * j)], sum[(size_t)(2 * j + 1)]);
        return sum[0];
      };
      if (n <= kPairwiseBlock) {
        ValueId acc = zc.second;
        for (int64_t i = b; i < e; ++i) acc = add(acc, term(i));
        return acc;
      }
      if (n <= 2 * kPairwiseBlock) return blocks(2);
      if (n <= 4 * kPairwiseBlock && n / 2 > kPairwiseBlock) return blocks(4);
      if (n <= 8 * kPairwiseBlock && n / 4 > kPairwiseBlock) return blocks(8);
      const int64_t mid = b + n / 2;
      const ValueId lo = pairwise(b, mid);
      const ValueId hi = pairwise(mid, e);
      return add(lo, hi);
    };
    const ValueId total = pairwise(0, (int64_t)run.terms.size());
    const OpId last = ops[run.at.back()];
    emitted.push_back(
        add_op(m, OpKind::TargetAdd, 0, {total}, {}, 0, 0, m.op(last).flags));
    for (size_t k = 0; k + 1 < run.at.size(); ++k) gone.insert(run.at[k]);
    replace[run.at.back()] = std::move(emitted);
    if (stats) stats->target_terms_summed += (int)run.terms.size();
  }
  vector<OpId> out;
  for (size_t p = 0; p < ops.size(); ++p) {
    if (gone.count(p)) continue;
    const auto it = replace.find(p);
    if (it == replace.end())
      out.push_back(ops[p]);
    else
      out.insert(out.end(), it->second.begin(), it->second.end());
  }
  m.region(body).ops = std::move(out);
  return (int)runs.size();
}

void pass_fuse_gp_diagonal_updates(Module& m, uint32_t fn_idx,
                                   PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
  vector<uint8_t> drop(m.num_ops(), 0);
  // op -> ops to emit in its place (the fused kernel, maybe a constant).
  std::unordered_map<uint32_t, vector<OpId>> replace;
  Remap rm;
  int fused = 0;
  // `j` is the jitter if it is a scalar F64 that the kernel at `ki` can
  // read: defined before it, or a constant that can be cloned before it.
  // Returns the value to pass (kNone: unusable) and appends a clone op.
  auto jitter_for = [&](ValueId j, OpId ki, vector<OpId>& pre) {
    if (len(m, j) != 1 || !f64(m, j)) return ValueId{};
    const OpId d = I.def(j);
    const RegionId kr = I.op_region[ki.v];
    if (!d.valid()) {
      // A parameter or a region argument of an enclosing region.
      const RegionId r = I.region_of(j);
      if (r.valid() && I.within(kr, r)) return j;
      return ValueId{};
    }
    const RegionId jr = I.op_region[d.v];
    if (jr == kr ? I.op_pos[d.v] < I.op_pos[ki.v]
                 : (I.within(kr, jr) && jr != kr))
      return j;
    const Op dop = m.op(d);
    if (dop.kind == OpKind::Const) {
      const auto c = new_const(m, m.type(j), m.pool.data() + dop.aux);
      pre.push_back(c.first);
      return c.second;
    }
    return ValueId{};
  };
  for (OpId ki : I.ops) {
    const Op kop = m.op(ki);
    if (kop.kind != OpKind::CallKernel || kop.n_out != 1 ||
        (KernelCall)kop.sub != KernelCall::Forward)
      continue;
    const KernelSite& site = m.sites[kop.aux];
    if (site.opcode != OP_GP_COV) continue;
    const GpCovMode mode = GpCovMode::of(site.variant);
    if (mode.cross || kop.n_in != gp_cov_jitter_input(mode.family) ||
        site.idata.size() != 2 || site.idata[0] <= 0)
      continue;
    const int64_t n = site.idata[0];
    const ValueId k0 = m.out(kop, 0);
    const Type kt = m.type(k0);
    if (kt.size() != n * n) continue;
    // The scalar s added to element (d, d) by Add(Extract(c, d), s): read
    // and add are checked; returns the add's other operand.
    auto diag_add = [&](const Op& add, ValueId read, ValueId* other) {
      if (add.kind != OpKind::Binary || (BinaryOp)add.sub != BinaryOp::Add ||
          add.n_in != 2)
        return false;
      if (m.in(add, 0) == read)
        *other = m.in(add, 1);
      else if (m.in(add, 1) == read)
        *other = m.in(add, 0);
      else
        return false;
      return len(m, m.out(add, 0)) == 1 && I.n_uses(read) == 1 &&
             I.n_uses(m.out(add, 0)) == 1;
    };
    // One jitter: the same value, or constants with the same bits.
    auto same_scalar = [&](ValueId a, ValueId b) {
      double x, y;
      return a == b ||
             (const_scalar(m, I, a, &x) && const_scalar(m, I, b, &y) &&
              bits_of(x) == bits_of(y) && m.type(a).elem == m.type(b).elem);
    };
    ValueId jitter{}, result{};
    vector<OpId> chain_ops;
    // Pattern 1: an unrolled chain in the kernel's region.
    {
      ValueId cur = k0;
      bool ok = true;
      vector<OpId> ops;
      for (int64_t d = 0; ok && d < n; ++d) {
        if (I.n_uses(cur) != 2) {
          ok = false;
          break;
        }
        OpId ri{}, wi{};
        for (const auto& u : I.users[cur.v]) {
          const Op x = m.op(u.first);
          if (x.kind == OpKind::Extract && u.second == 0)
            ri = u.first;
          else if (single_element_insert(m, x) && u.second == 0)
            wi = u.first;
        }
        if (!ri.valid() || !wi.valid() ||
            I.op_region[ri.v] != I.op_region[ki.v] ||
            I.op_region[wi.v] != I.op_region[ki.v]) {
          ok = false;
          break;
        }
        const Op rd = m.op(ri);
        const Op wr = m.op(wi);
        const int64_t want = d * (n + 1);
        if (const_flat_index(m, I, rd, 1, rd.n_in - 1, kt) != want ||
            const_flat_index(m, I, wr, 1, wr.n_in - 2, kt) != want) {
          ok = false;
          break;
        }
        const ValueId sum = m.in(wr, wr.n_in - 1);
        const OpId ai = I.def(sum);
        ValueId other;
        if (!ai.valid() || !diag_add(m.op(ai), m.out(rd, 0), &other) ||
            (jitter.valid() && !same_scalar(other, jitter))) {
          ok = false;
          break;
        }
        jitter = other;
        ops.push_back(ri);
        ops.push_back(ai);
        ops.push_back(wi);
        cur = m.out(wr, 0);
      }
      if (ok) {
        result = cur;
        chain_ops = std::move(ops);
      } else {
        jitter = ValueId{};
      }
    }
    // Pattern 2: for (i in lo:hi) K[i, i] = K[i, i] + s.
    OpId loop{};
    if (!result.valid() && I.n_uses(k0) == 1 && I.users[k0.v].size() == 1) {
      const auto u = I.users[k0.v][0];
      const Op f = m.op(u.first);
      int64_t lo, hi;
      if (f.kind == OpKind::For && f.n_out == 1 && u.second == 2 &&
          for_bounds(m, I, f, &lo, &hi) && hi - lo + 1 == n &&
          m.region(f, 0).args.size() == 2) {
        const Region& body = m.region(f, 0);
        const ValueId c = body.args[1];
        const std::optional<Op> y = yield_of(m, body);
        bool ok = y && y->n_in == 1;
        OpId ri{}, ai{}, wi{};
        for (OpId oi : body.ops) {
          if (!ok) break;
          const Op x = m.op(oi);
          switch (x.kind) {
            case OpKind::Yield:
              break;
            case OpKind::Extract:
              ok = !ri.valid() && m.in(x, 0) == c;
              ri = oi;
              break;
            case OpKind::Insert:
              ok = !wi.valid() && single_element_insert(m, x) &&
                   m.in(x, 0) == c && m.in(*y, 0) == m.out(x, 0);
              wi = oi;
              break;
            case OpKind::Binary:
              if ((BinaryOp)x.sub == BinaryOp::Add && f64(m, m.out(x, 0))) {
                ok = !ai.valid();
                ai = oi;
              } else {
                const BinaryOp b = (BinaryOp)x.sub;
                ok = b == BinaryOp::IAdd || b == BinaryOp::ISub ||
                     b == BinaryOp::IMul;
              }
              break;
            case OpKind::Const:
            case OpKind::Copy:
              break;
            case OpKind::Unary:
              ok = (UnaryOp)x.sub == UnaryOp::INeg;
              break;
            case OpKind::Arg:
            case OpKind::Ternary:
            case OpKind::Cmp:
            case OpKind::Select:
            case OpKind::Cast:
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
            case OpKind::CheckIndex:
            case OpKind::DotRun:
            case OpKind::CustomVjp:
            case OpKind::Count_:
              ok = false;
              break;
          }
        }
        ValueId other;
        ok = ok && ri.valid() && ai.valid() && wi.valid() && I.n_uses(c) == 2 &&
             I.n_uses(m.out(m.op(wi), 0)) == 1;
        if (ok) {
          const Op wr = m.op(wi);
          const Op aop = m.op(ai);
          ok = diag_add(aop, m.out(m.op(ri), 0), &other) &&
               m.in(wr, wr.n_in - 1) == m.out(aop, 0);
        }
        if (ok) {
          // Both accesses select element (i - lo, i - lo).
          const Op rd = m.op(ri);
          const Op wr = m.op(wi);
          Affine ar, aw;
          ok = flat_index_affine(m, I, rd, 1, rd.n_in - 1, kt, &ar) &&
               flat_index_affine(m, I, wr, 1, wr.n_in - 2, kt, &aw) &&
               ar.iv == body.args[0].v && aw.iv == ar.iv && ar.coef == n + 1 &&
               aw.coef == ar.coef && aw.off == ar.off &&
               ar.coef * lo + ar.off == 0;
        }
        // The jitter must not change between trips: defined outside.
        if (ok && I.within(I.region_of(other), f.region_id(0))) ok = false;
        if (ok) {
          jitter = other;
          result = m.out(f, 0);
          loop = u.first;
        }
      }
    }
    if (!result.valid()) continue;
    vector<OpId> pre;
    const ValueId j = jitter_for(jitter, ki, pre);
    if (!j.valid()) continue;
    vector<int64_t> in_len = operand_lengths(m, kop);
    in_len.push_back(1);
    KernelSite s;
    if (!rebind(site, OP_GP_COV, site.variant, in_len, kt.size(), &s)) continue;
    const int jin = kop.n_in;
    s.adjoint_mask = (uint8_t)(s.adjoint_mask | (1u << jin));
    const uint32_t new_site = (uint32_t)m.sites.size();
    m.sites.push_back(std::move(s));
    vector<ValueId> ins = ins_of(m, m.op(ki));
    ins.push_back(j);
    set_ins(m, ki, ins);
    m.set_op_aux(ki, new_site);
    rm.set(result, k0);
    for (OpId c : chain_ops) drop[c.v] = 1;
    if (loop.valid()) drop[loop.v] = 1;
    if (!pre.empty()) {
      pre.push_back(ki);
      replace[ki.v] = std::move(pre);
    }
    ++fused;
  }
  if (!fused) return;
  if (!replace.empty()) {
    vector<RegionId> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](RegionId r) { regions.push_back(r); });
    for (RegionId r : regions) {
      vector<OpId> ops;
      for (OpId oi : m.region(r).ops) {
        const auto it = replace.find(oi.v);
        if (it == replace.end())
          ops.push_back(oi);
        else
          ops.insert(ops.end(), it->second.begin(), it->second.end());
      }
      m.region(r).ops = std::move(ops);
    }
  }
  drop_ops(m, fn_idx, drop);
  apply_remap(m, fn_idx, rm);
  if (stats) stats->gp_diag_fused += fused;
}

namespace {

// Each trip's value of a data-only scalar op of a loop body, from the trip
// index `iv` (lo + t on trip t), constants, elements of constant and data
// containers at such indices, integer arithmetic, casts and comparisons.
// False when the op is not one of these or some trip's value is not
// defined (an index out of range, a cast that would throw).
bool trip_values(const Module& m, const FnInfo& I, const Op& op, ValueId iv,
                 int64_t lo, int64_t trip,
                 std::unordered_map<uint32_t, vector<double>>& known) {
  auto of = [&](ValueId v) -> const vector<double>* {
    const auto it = known.find(v.v);
    if (it != known.end()) return &it->second;
    vector<double> x((size_t)trip);
    double c;
    if (v == iv) {
      for (int64_t t = 0; t < trip; ++t) x[(size_t)t] = (double)(lo + t);
    } else if (const_scalar(m, I, v, &c)) {
      x.assign((size_t)trip, c);
    } else {
      return nullptr;
    }
    return &(known[v.v] = std::move(x));
  };
  auto table = [&](ValueId v) -> const double* {
    if (const double* p = const_data(m, I, v)) return p;
    const OpId d = I.def(v);
    if (!d.valid()) return nullptr;
    const Op dop = m.op(d);
    if (dop.kind != OpKind::Arg ||
        (int64_t)dop.aux + len(m, v) > (int64_t)m.data_pool.size())
      return nullptr;
    return m.data_pool.data() + dop.aux;
  };
  if (op.kind == OpKind::CheckIndex) {
    // Passes on every trip.
    const vector<double>* x = op.n_in == 1 ? of(m.in(op, 0)) : nullptr;
    return x && std::all_of(x->begin(), x->end(), [&](double i) {
             return i >= 1.0 && i <= (double)op.aux;
           });
  }
  // A constant container: a table that Extracts read.
  if (op.kind == OpKind::Const && op.n_out == 1 && len(m, m.out(op, 0)) != 1)
    return true;
  if (op.n_out != 1 || len(m, m.out(op, 0)) != 1 || (op.flags & kEffect))
    return false;
  vector<double> y((size_t)trip);
  switch (op.kind) {
    case OpKind::Const: {
      double c;
      if (!const_scalar(m, I, m.out(op, 0), &c)) return false;
      y.assign((size_t)trip, c);
      break;
    }
    case OpKind::Extract: {
      const ValueId x = m.in(op, 0);
      const double* p = table(x);
      const vector<double>* at = op.n_in == 2 ? of(m.in(op, 1)) : nullptr;
      if (!p || !at || m.type(x).rank > 1) return false;
      for (int64_t t = 0; t < trip; ++t) {
        const double j = (*at)[(size_t)t];
        if (!(j >= 0 && j < (double)len(m, x))) return false;
        y[(size_t)t] = p[(int64_t)j];
      }
      break;
    }
    case OpKind::Cast: {
      const vector<double>* a = of(m.in(op, 0));
      if (!a) return false;
      for (int64_t t = 0; t < trip; ++t) {
        const double v = (*a)[(size_t)t];
        switch ((CastOp)op.sub) {
          case CastOp::ToF64:
            y[(size_t)t] = v;
            break;
          case CastOp::ToI32:
            if (!(v >= (double)INT_MIN && v <= (double)INT_MAX)) return false;
            y[(size_t)t] = std::trunc(v);
            break;
          case CastOp::ToI1:
            y[(size_t)t] = v != 0 ? 1.0 : 0.0;
            break;
          default:
            return false;
        }
      }
      break;
    }
    case OpKind::Binary:
    case OpKind::Cmp: {
      const vector<double>* a = of(m.in(op, 0));
      const vector<double>* b = op.n_in == 2 ? of(m.in(op, 1)) : nullptr;
      if (!a || !b) return false;
      for (int64_t t = 0; t < trip; ++t) {
        const double u = (*a)[(size_t)t], w = (*b)[(size_t)t];
        double r;
        if (op.kind == OpKind::Cmp) {
          switch ((CmpOp)op.sub) {
            case CmpOp::Lt:
              r = u < w;
              break;
            case CmpOp::Le:
              r = u <= w;
              break;
            case CmpOp::Gt:
              r = u > w;
              break;
            case CmpOp::Ge:
              r = u >= w;
              break;
            case CmpOp::Eq:
              r = u == w;
              break;
            case CmpOp::Ne:
              r = u != w;
              break;
            default:
              return false;
          }
        } else {
          const int64_t i = (int64_t)u, j = (int64_t)w;
          int64_t z;
          switch ((BinaryOp)op.sub) {
            case BinaryOp::IAdd:
              z = i + j;
              break;
            case BinaryOp::ISub:
              z = i - j;
              break;
            case BinaryOp::IMul:
              z = i * j;
              break;
            default:
              return false;
          }
          if (!fits_i32(z)) return false;
          r = (double)z;
        }
        y[(size_t)t] = r;
      }
      break;
    }
    case OpKind::Arg:
    case OpKind::Unary:
    case OpKind::Ternary:
    case OpKind::Select:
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
      return false;
  }
  known[m.out(op, 0).v] = std::move(y);
  return true;
}

// A loop of at most this many trips may evaluate its data-only ops for
// every trip in pass_hoist_counted_terms.
constexpr int64_t kCountedTripsMax = int64_t{1} << 16;

// Default and Fast. A For loop with constant bounds and no carried values
// whose body computes data-only values (trip_values) and then adds one
// loop-invariant term to the target, alone or under an If on those values
// with an empty else branch, adds that term on the k trips where the
// condition holds, which the data decide. It becomes the term's ops, run
// once where the loop was, and one TargetAdd of k times the term: nothing
// when k is 0. The first trip that adds the term runs before anything
// else with an effect or that may throw (the data-only ops cannot fail on
// any trip), so the term's ops raise the error that the loop raised
// first. The term's adjoint is k, a whole number, as when the term
// phases of Cse merge k copies of a term, and pass_split_target_sums
// scales them. Returns the number of loops rewritten.
int hoist_counted_terms(Module& m, uint32_t fn_idx, PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, vector<OpId>> replace;
  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    int64_t lo, hi;
    if (loop.kind != OpKind::For || loop.n_out != 0 || loop.law != 0 ||
        !for_bounds(m, I, loop, &lo, &hi) || hi < lo ||
        hi - lo + 1 > kCountedTripsMax)
      continue;
    const int64_t trip = hi - lo + 1;
    const Region& body = m.region(loop, 0);
    if (body.args.size() != 1 || body.ops.empty()) continue;
    const ValueId iv = body.args[0];
    std::unordered_map<uint32_t, vector<double>> known;
    // Data-only ops first, then the term, alone or as the then branch of
    // an If on them whose else branch is empty.
    const vector<OpId>& bops = body.ops;
    size_t pos = 0;
    while (pos + 1 < bops.size() &&
           trip_values(m, I, m.op(bops[pos]), iv, lo, trip, known))
      ++pos;
    vector<double> taken((size_t)trip, 1.0);
    vector<OpId> tops(bops.begin() + (ptrdiff_t)pos, bops.end() - 1);
    const Op at = m.op(bops[pos]);
    if (pos + 2 == bops.size() && at.kind == OpKind::If && at.n_out == 0 &&
        at.n_regions == 2 && m.region(at, 1).ops.size() == 1) {
      const auto it = known.find(m.in(at, 0).v);
      if (it == known.end()) continue;
      taken = it->second;
      const vector<OpId>& then = m.region(at, 0).ops;
      if (then.empty() || m.op(then.back()).kind != OpKind::Yield ||
          m.op(then.back()).n_in != 0)
        continue;
      tops.assign(then.begin(), then.end() - 1);
    }
    if (m.op(bops.back()).kind != OpKind::Yield || m.op(bops.back()).n_in)
      continue;
    // The term's ops read only values from outside the loop and each
    // other, and end in its one TargetAdd.
    vector<OpId> moved;
    OpId target{};
    std::unordered_set<uint32_t> inside;
    bool ok = !tops.empty();
    for (OpId oi : tops) {
      const Op op = m.op(oi);
      if (target.valid() || op.n_regions) {
        ok = false;
        break;
      }
      for (int k = 0; ok && k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        const RegionId r = I.region_of(v);
        ok =
            inside.count(v.v) || (r.valid() && !I.within(r, loop.region_id(0)));
      }
      if (!ok) break;
      if (op.kind == OpKind::TargetAdd) {
        if (op.n_in != 1 || len(m, m.in(op, 0)) != 1) ok = false;
        target = oi;
        continue;
      }
      if (!pure_kind(m, op)) {
        ok = false;
        break;
      }
      for (int j = 0; j < op.n_out; ++j) inside.insert(m.out(op, j).v);
      moved.push_back(oi);
    }
    if (!ok || !target.valid()) continue;
    int64_t k = 0;
    for (double t : taken) k += t != 0;
    vector<OpId> ops;
    if (k > 0) {
      ops = moved;
      const Op top = m.op(target);
      const ValueId v = m.in(top, 0);
      if (k == 1) {
        ops.push_back(target);
      } else {
        const double kd = (double)k;
        const auto kc = new_const(m, Type::scalar(), &kd);
        Type pt = m.type(v);
        pt.flags = (uint8_t)(pt.flags & kStaticVar);
        const ValueId prod = add_value(m, pt);
        ops.push_back(kc.first);
        ops.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Mul,
                             {v, kc.second}, {prod}));
        ops.push_back(
            add_op(m, OpKind::TargetAdd, 0, {prod}, {}, 0, 0, top.flags));
      }
    }
    replace[li.v] = std::move(ops);
    if (stats) stats->target_terms_scaled += (int)std::max<int64_t>(k - 1, 0);
  }
  if (replace.empty()) return 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    for (OpId oi : m.region(r).ops) {
      const auto it = replace.find(oi.v);
      if (it == replace.end())
        ops.push_back(oi);
      else
        ops.insert(ops.end(), it->second.begin(), it->second.end());
    }
    m.region(r).ops = std::move(ops);
  }
  dead_code(m, fn_idx);
  return (int)replace.size();
}

}  // namespace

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

bool loop_body_safe_for_target_fold(const Module& m, RegionId r,
                                    bool top_level = true) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Yield) continue;
    if (op.kind == OpKind::TargetAdd) {
      if (!top_level) return false;
      continue;
    }
    if (op.kind == OpKind::While) return false;
    if (op.kind == OpKind::If) {
      if (op.law & kIfPushBit) return false;
      for (int k = 0; k < op.n_regions; ++k)
        if (!loop_body_safe_for_target_fold(m, op.region_id(k), false))
          return false;
      continue;
    }
    if (op.kind == OpKind::For) {
      if (op.law & (kForReverse | kLoopPushTrip)) return false;
      if (op.n_regions != 1 ||
          !loop_body_safe_for_target_fold(m, op.region_id(0), false))
        return false;
      continue;
    }
    if (!pure_kind(m, op) || (op.flags & kMayThrow) != 0) return false;
  }
  return true;
}

bool provably_finite(const Module& m, const FnInfo& I, ValueId v) {
  double c = 0.0;
  return const_scalar(m, I, v, &c) && std::isfinite(c);
}

// IEEE-754 exact overflow-immunity bound:
//   2^54 * 1e100 ~= 1.8e116 << 2^916 ~= 5.5e275 (= 0.5 * ULP(2^970 - ulp)).
// For ANY finite double v with |v| > 1.8e116, v +/- H == v BIT-FOR-BIT for any
// |H| <= 1e100 (zero perturbation -- impossible to cross the DBL_MAX overflow
// midpoint 2^970 or DBL_MAX). For ANY |v| <= 1.8e116, |v +/- H| <= 2e116 <<
// 2^970, so x + (v +/- H) is provably finite for every finite double x. Thus
// bounding every scaled/hoisted/peeled term to <= 1e100 guarantees ZERO
// finite-to-+/-Inf regressions on both residual reconstruction and target-order
// hoisting while preserving all real Stan density invariants (log/log1m/etc.).
static constexpr double kMaxSafeScaledAbs = 1e100;

bool provably_bounded_for_scale(const Module& m, const FnInfo& I, ValueId v,
                                double scale) {
  if (!std::isfinite(scale) || scale < 0.0) return false;
  if (scale == 0.0) return true;
  const double bound = derive_facts(m, I, v, kMaxAbs).max_abs;
  return std::isfinite(bound) && (bound * scale <= kMaxSafeScaledAbs);
}

}  // namespace

namespace pass_detail {

static double bounded_max_abs_rec(const Module& m, const FnInfo& I, ValueId v,
                                  int depth) {
  const double b = derive_facts(m, I, v, kMaxAbs).max_abs;
  if (std::isfinite(b)) return b;
  if (depth >= 8) return INFINITY;
  const OpId d_id = I.def(v);
  if (!d_id.valid()) return INFINITY;
  const Op op = m.op(d_id);
  if (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToF64 &&
      op.n_in == 1) {
    const Elem e = m.type(m.in(op, 0)).elem;
    if (e == Elem::I1) return 1.0;
    if (e == Elem::I32) return 2147483648.0;
  }
  if (op.kind == OpKind::Select && op.n_in == 3) {
    const double a = bounded_max_abs_rec(m, I, m.in(op, 1), depth + 1);
    const double c = bounded_max_abs_rec(m, I, m.in(op, 2), depth + 1);
    return (std::isfinite(a) && std::isfinite(c)) ? std::max(a, c) : INFINITY;
  }
  if (op.kind == OpKind::If && op.n_regions == 2) {
    int slot = -1;
    for (int j = 0; j < op.n_out; ++j)
      if (m.out(op, j) == v) slot = j;
    if (slot >= 0) {
      const auto y0 = yield_of(m, m.region(op.region_id(0)));
      const auto y1 = yield_of(m, m.region(op.region_id(1)));
      if (y0 && y1 && slot < y0->n_in && slot < y1->n_in) {
        const double a = bounded_max_abs_rec(m, I, m.in(*y0, slot), depth + 1);
        const double c = bounded_max_abs_rec(m, I, m.in(*y1, slot), depth + 1);
        return (std::isfinite(a) && std::isfinite(c)) ? std::max(a, c)
                                                      : INFINITY;
      }
    }
  }
  if (op.kind == OpKind::Unary && op.n_in == 1 &&
      ((UnaryOp)op.sub == UnaryOp::Neg || (UnaryOp)op.sub == UnaryOp::Fabs)) {
    return bounded_max_abs_rec(m, I, m.in(op, 0), depth + 1);
  }
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const auto bo = (BinaryOp)op.sub;
    if (bo == BinaryOp::Add || bo == BinaryOp::Sub) {
      const double a = bounded_max_abs_rec(m, I, m.in(op, 0), depth + 1);
      const double c = bounded_max_abs_rec(m, I, m.in(op, 1), depth + 1);
      return (std::isfinite(a) && std::isfinite(c)) ? (a + c) : INFINITY;
    }
    if (bo == BinaryOp::Mul) {
      const double a = bounded_max_abs_rec(m, I, m.in(op, 0), depth + 1);
      const double c = bounded_max_abs_rec(m, I, m.in(op, 1), depth + 1);
      return (std::isfinite(a) && std::isfinite(c)) ? (a * c) : INFINITY;
    }
    if (bo == BinaryOp::Fmin) {
      double hi = 0.0;
      if (const_scalar(m, I, m.in(op, 1), &hi) && std::isfinite(hi)) {
        const OpId a_id = I.def(m.in(op, 0));
        double lo = 0.0;
        if (a_id.valid() && m.op(a_id).kind == OpKind::Binary &&
            (BinaryOp)m.op(a_id).sub == BinaryOp::Fmax &&
            const_scalar(m, I, m.in(m.op(a_id), 1), &lo) && std::isfinite(lo))
          return std::max(std::abs(lo), std::abs(hi));
      }
    }
  }
  return INFINITY;
}

bool reduction_terms_reorder_safe(const Module& m, const FnInfo& I,
                                  const std::vector<ValueId>& terms,
                                  int64_t N) {
  if (N <= 1 || terms.empty()) return true;
  const double scale = (double)N * (double)terms.size();
  for (ValueId term : terms) {
    const double b = bounded_max_abs_rec(m, I, term, 0);
    if (!std::isfinite(b) || b * scale > kMaxSafeScaledAbs) return false;
  }
  return true;
}

int fold_loop_target_terms_once(Module& m, uint32_t fn_idx,
                                const PassOptions& /*opt*/, PassStats* stats,
                                const FnInfo& I, const StageMap& stage,
                                LoopDataSliceEvaluator& slice_ev) {
  static constexpr int64_t kMaxFoldTrips = int64_t{1} << 20;
  static constexpr size_t kMaxFlattenLeaves = 64;
  static constexpr size_t kMaxTreeVisits = 256;

  PrepEvalBudget& budget = slice_ev.budget();
  if (budget.eval_exhausted()) return 0;

  const RegionId fn_body = m.functions[fn_idx].body;

  enum class TreeNodeKind : uint8_t { Leaf, Add, Sub, Neg };
  struct TreeNode {
    TreeNodeKind kind = TreeNodeKind::Leaf;
    ValueId orig{};
    bool neg = false;
    int left = -1;
    int right = -1;
    bool folded = false;
  };
  struct HoistedTerm {
    bool is_const = false;
    ValueId inv{};
    double coeff = 0.0;
    uint8_t flags = kEffect;
    // True when this hoisted term is guaranteed to contribute with the same
    // sign of +/-Inf on trip 0 (Rules A/B/D, or the trip-0 branch of Rule C).
    // False for a Rule-C branch that only executes on a later trip (t > 0).
    bool active_on_trip0 = true;
    // When true, emit (+/-) BinaryOp::MultiplyLog(Const(coeff), inv) instead of
    // coeff * inv.
    bool is_lmultiply = false;
    bool neg_lmultiply = false;
  };
  struct TargetRewrite {
    OpId target_op{};
    uint8_t flags = kEffect;
    vector<TreeNode> tree;
  };
  struct LoopPlan {
    OpId loop_op{};
    RegionId body_r{};
    vector<HoistedTerm> hoisted;
    vector<TargetRewrite> target_rewrites;
    bool has_surviving_target = false;
    int folded_terms = 0;
  };

  using DataEvalSummary = LoopDataEvalSummary;

  vector<LoopPlan> plans;
  {
    for (OpId li : I.ops) {
      if (budget.eval_exhausted()) break;
      const Op loop = m.op(li);
      int64_t lo = 0, hi = -1;
      if (loop.kind != OpKind::For || loop.n_out != 0 ||
          (loop.law & (kForReverse | kLoopPushTrip)) != 0 ||
          loop.n_regions != 1 || !for_bounds(m, I, loop, &lo, &hi) || hi < lo)
        continue;
      const int64_t N = hi - lo + 1;
      if (N < 1 || N > kMaxFoldTrips) continue;
      const RegionId body_r = loop.region_id(0);
      const Region& body = m.region(body_r);
      if (body.args.size() != 1 || body.ops.empty()) continue;
      if (m.op(body.ops.back()).kind != OpKind::Yield ||
          m.op(body.ops.back()).n_in != 0)
        continue;
      if (!loop_body_safe_for_target_fold(m, body_r)) continue;

      int n_target_adds = 0;
      for (OpId oi : body.ops) {
        if (m.op(oi).kind == OpKind::TargetAdd) ++n_target_adds;
      }
      if (n_target_adds == 0) continue;

      const ValueId iv = body.args[0];
      const auto is_loop_inv = [&](ValueId v) -> bool {
        const RegionId r = I.region_of(v);
        return r.valid() && !I.within(r, body_r);
      };

      LoopPlan plan;
      plan.loop_op = li;
      plan.body_r = body_r;

      struct TargetEntry {
        OpId target_op{};
        uint8_t flags = kEffect;
        bool orig_unbounded = true;
        bool accepted = false;
        bool all_hoisted_finite = true;
        bool all_late_hoisted_finite = true;
        bool residual_unbounded = false;
        int local_folded = 0;
        vector<HoistedTerm> local_hoisted;
        vector<TreeNode> tree;
      };
      vector<TargetEntry> entries;

      const auto hoisted_term_finite = [&](const HoistedTerm& ht) -> bool {
        if (ht.is_const) return true;
        if (ht.is_lmultiply) {
          return prove_prop_at(m, I, li, ht.inv, ValProp::Finite) &&
                 prove_bound_at(m, I, li, ht.inv, /*is_lower=*/true, 0.0,
                                /*strict=*/ht.coeff != 0.0);
        }
        return provably_finite(m, I, ht.inv);
      };

      for (OpId oi : body.ops) {
        const Op op = m.op(oi);
        if (op.kind != OpKind::TargetAdd) continue;
        TargetEntry te;
        te.target_op = oi;
        te.flags = op.flags;
        if (op.n_in != 1) {
          entries.push_back(std::move(te));
          continue;
        }
        const ValueId root = m.in(op, 0);
        if (len(m, root) != 1 || !f64(m, root)) {
          entries.push_back(std::move(te));
          continue;
        }
        te.orig_unbounded = !provably_bounded_for_scale(m, I, root, (double)N);
        if (budget.eval_exhausted()) {
          entries.push_back(std::move(te));
          continue;
        }

        // Iteratively expand unconditional Add/Sub/Neg tree inside body_r;
        // stop at loop-invariant subexpressions and shared definitions
        // (matching pass_split_target_sums) with hard visit and leaf caps to
        // prevent deep unary chains or exponential SSA DAG blowup. Preserves
        // exact AST structure so un-folded residual terms are never regrouped.
        vector<TreeNode> tree;
        tree.push_back({TreeNodeKind::Leaf, root, false, -1, -1, false});
        vector<int> stack = {0};
        vector<int> leaf_indices;
        size_t leaf_count = 1;
        size_t visits = 0;
        bool expand_aborted = false;

        while (!stack.empty()) {
          const int idx = stack.back();
          stack.pop_back();
          if (++visits > kMaxTreeVisits) {
            expand_aborted = true;
            break;
          }
          const ValueId v = tree[(size_t)idx].orig;
          const bool neg = tree[(size_t)idx].neg;
          const bool is_root = (idx == 0);
          bool expanded = false;
          if (!is_loop_inv(v) && (is_root || I.n_uses(v) == 1)) {
            const OpId def_id = I.def(v);
            if (def_id.valid()) {
              const Op def = m.op(def_id);
              if (def.law == 0 && len(m, v) == 1 && f64(m, v)) {
                if (def.kind == OpKind::Binary && def.n_in == 2 &&
                    len(m, m.in(def, 0)) == 1 && len(m, m.in(def, 1)) == 1 &&
                    f64(m, m.in(def, 0)) && f64(m, m.in(def, 1)) &&
                    ((BinaryOp)def.sub == BinaryOp::Add ||
                     (BinaryOp)def.sub == BinaryOp::Sub)) {
                  if (leaf_count >= kMaxFlattenLeaves) {
                    expand_aborted = true;
                    break;
                  }
                  const bool is_sub = ((BinaryOp)def.sub == BinaryOp::Sub);
                  const int l_idx = (int)tree.size();
                  tree.push_back(
                      {TreeNodeKind::Leaf, m.in(def, 0), neg, -1, -1, false});
                  const int r_idx = (int)tree.size();
                  tree.push_back({TreeNodeKind::Leaf, m.in(def, 1),
                                  is_sub ? !neg : neg, -1, -1, false});
                  tree[(size_t)idx].kind =
                      is_sub ? TreeNodeKind::Sub : TreeNodeKind::Add;
                  tree[(size_t)idx].left = l_idx;
                  tree[(size_t)idx].right = r_idx;
                  ++leaf_count;
                  stack.push_back(r_idx);
                  stack.push_back(l_idx);
                  expanded = true;
                } else if (def.kind == OpKind::Unary &&
                           (UnaryOp)def.sub == UnaryOp::Neg && def.n_in == 1 &&
                           len(m, m.in(def, 0)) == 1 && f64(m, m.in(def, 0))) {
                  const int c_idx = (int)tree.size();
                  tree.push_back(
                      {TreeNodeKind::Leaf, m.in(def, 0), !neg, -1, -1, false});
                  tree[(size_t)idx].kind = TreeNodeKind::Neg;
                  tree[(size_t)idx].left = c_idx;
                  stack.push_back(c_idx);
                  expanded = true;
                }
              }
            }
          }
          if (!expanded) leaf_indices.push_back(idx);
        }
        if (expand_aborted) {
          entries.push_back(std::move(te));
          continue;
        }

        vector<HoistedTerm> local_hoisted;
        int local_folded = 0;

        for (int leaf_idx : leaf_indices) {
          TreeNode& leaf = tree[(size_t)leaf_idx];
          const ValueId t = leaf.orig;
          const bool neg = leaf.neg;

          // Rule A: +/- inv (loop-invariant) -> individual N * (+/- inv)
          // TargetAdd (never pre-combined in plain binary64 so a small
          // invariant such as +1 cannot round away against a large canceling
          // invariant such as 2^60 * cos(y)). Require
          // provably_bounded_for_scale in BOTH Default and Fast.
          if (is_loop_inv(t)) {
            if (provably_bounded_for_scale(
                    m, I, t, (double)N * (double)kMaxFlattenLeaves)) {
              double c = 0.0;
              if (const_scalar(m, I, t, &c)) {
                const double prod = (neg ? -(double)N : (double)N) * c;
                if (!(prod == 0.0 && !std::signbit(prod))) {
                  local_hoisted.push_back({true, {}, prod, op.flags, true});
                }
              } else {
                const double scale = neg ? -(double)N : (double)N;
                local_hoisted.push_back({false, t, scale, op.flags, true});
              }
              leaf.folded = true;
              ++local_folded;
              continue;
            }
          }

          const OpId def_id = I.def(t);
          if (def_id.valid()) {
            const Op def = m.op(def_id);

            // Rule B: +/- d(iv) * inv or +/- inv * d(iv) (direct Mul only;
            // never expands (y - mu)^2). Require finite data, finite sum and
            // sum_abs, and:
            //   - all_zero: inv provably finite (preserves 0 * Inf/NaN = NaN)
            //   - same_sign: (!any_zero || inv finite) and inv bounded for
            //     scaling by sum(|d[i]|) in both Default and Fast
            //   - mixed_sign (Fast only): inv provably finite and bounded for
            //     scaling by sum(|d[i]|) so no per-trip product or partial sum
            //     can overflow to +/-Inf.
            if (def.kind == OpKind::Binary &&
                (BinaryOp)def.sub == BinaryOp::Mul && def.law == 0 &&
                def.n_in == 2 && len(m, m.in(def, 0)) == 1 &&
                len(m, m.in(def, 1)) == 1 && f64(m, m.in(def, 0)) &&
                f64(m, m.in(def, 1))) {
              const ValueId a = m.in(def, 0), b = m.in(def, 1);
              const bool a_inv = is_loop_inv(a), b_inv = is_loop_inv(b);
              if (a_inv != b_inv) {
                const ValueId d_val = a_inv ? b : a;
                const ValueId inv = a_inv ? a : b;
                const DataEvalSummary ds =
                    slice_ev.eval_scalar_summary(d_val, body_r, iv, lo, N);
                const bool inv_finite = provably_finite(m, I, inv);
                const bool same_sign = !(ds.any_pos && ds.any_neg);
                const bool sign_safe =
                    inv_finite ? same_sign : (!ds.any_zero && same_sign);
                const bool bound_safe =
                    (ds.all_zero && inv_finite) ||
                    (std::isfinite(ds.sum_abs) &&
                     ds.sum_abs <= kMaxSafeScaledAbs &&
                     provably_bounded_for_scale(m, I, inv, ds.sum_abs));
                if (ds.ok && ds.all_finite && std::isfinite(ds.sum) &&
                    sign_safe && bound_safe) {
                  if (ds.all_zero) {
                    // Only reached when inv_finite is true: 0 * finite == 0.
                    leaf.folded = true;
                    ++local_folded;
                    continue;
                  }
                  if (ds.sum != 0.0 || ds.comp != 0.0) {
                    double hi_c = ds.sum;
                    double lo_c = std::isfinite(ds.comp) ? ds.comp : 0.0;
                    bool ok_split = true;
                    // If inv may be +/-Inf and hi_c/lo_c have opposite signs,
                    // shift hi_c by 1 ULP toward 0 so both non-zero parts share
                    // the same sign and cannot form (+Inf) + (-Inf) = NaN.
                    if (lo_c != 0.0 && !inv_finite && hi_c != 0.0 &&
                        std::signbit(lo_c) != std::signbit(hi_c)) {
                      const double hi2 = std::nextafter(hi_c, 0.0);
                      const double lo2 = (hi_c - hi2) + lo_c;
                      if (std::isfinite(hi2) && std::isfinite(lo2) &&
                          hi2 != 0.0 &&
                          std::signbit(hi2) == std::signbit(hi_c) &&
                          (lo2 == 0.0 ||
                           std::signbit(lo2) == std::signbit(hi_c))) {
                        hi_c = hi2;
                        lo_c = lo2;
                      } else {
                        ok_split = false;
                      }
                    }
                    if (ok_split) {
                      if (hi_c != 0.0) {
                        const double coeff = neg ? -hi_c : hi_c;
                        local_hoisted.push_back(
                            {false, inv, coeff, op.flags, true});
                      }
                      if (lo_c != 0.0) {
                        const double coeff = neg ? -lo_c : lo_c;
                        local_hoisted.push_back(
                            {false, inv, coeff, op.flags, true});
                      }
                      leaf.folded = true;
                      ++local_folded;
                      continue;
                    }
                  }
                }
              }
            }

            // Rule B2: +/- lmultiply(d(iv), inv) where d(iv) is pure
            // Stage::Data with finite same-sign values and inv is
            // loop-invariant. For any finite positive inv, |log(inv)| <= 750.0,
            // so |sum_d * log(inv)| <= sum(|d[i]|) * 750.0 <=
            // kMaxSafeScaledAbs. Preserves exact scalar std::log(inv) (0 ULP),
            // reverse-mode gradients (sum_d / inv), and all edge cases
            // (inv == 0, +inf, < 0, NaN, all-zero d, mixed zero/nonzero d).
            if (def.kind == OpKind::Binary &&
                (BinaryOp)def.sub == BinaryOp::MultiplyLog && def.law == 0 &&
                def.n_in == 2 && len(m, m.in(def, 0)) == 1 &&
                len(m, m.in(def, 1)) == 1 && f64(m, m.in(def, 0)) &&
                f64(m, m.in(def, 1))) {
              const ValueId a = m.in(def, 0), b = m.in(def, 1);
              if (!is_loop_inv(a) && is_loop_inv(b)) {
                const DataEvalSummary ds =
                    slice_ev.eval_scalar_summary(a, body_r, iv, lo, N);
                const bool same_sign = !(ds.any_pos && ds.any_neg);
                const bool bound_safe =
                    std::isfinite(ds.sum_abs) &&
                    ds.sum_abs <= (kMaxSafeScaledAbs / 750.0);
                if (ds.ok && ds.all_finite && std::isfinite(ds.sum) &&
                    same_sign && bound_safe) {
                  if (ds.all_zero) {
                    local_hoisted.push_back(
                        {false, b, 0.0, op.flags, true, true, neg});
                    leaf.folded = true;
                    ++local_folded;
                    continue;
                  }
                  if (ds.sum != 0.0 || ds.comp != 0.0) {
                    double hi_c = ds.sum;
                    double lo_c = std::isfinite(ds.comp) ? ds.comp : 0.0;
                    bool ok_split = true;
                    const bool inv_pos_finite =
                        prove_prop_at(m, I, li, b, ValProp::Finite) &&
                        prove_bound_at(m, I, li, b, /*is_lower=*/true, 0.0,
                                       /*strict=*/true);
                    if (lo_c != 0.0 && hi_c != 0.0 &&
                        std::signbit(lo_c) != std::signbit(hi_c)) {
                      const double hi2 = std::nextafter(hi_c, 0.0);
                      const double lo2 = (hi_c - hi2) + lo_c;
                      if (std::isfinite(hi2) && std::isfinite(lo2) &&
                          hi2 != 0.0 &&
                          std::signbit(hi2) == std::signbit(hi_c) &&
                          (lo2 == 0.0 ||
                           std::signbit(lo2) == std::signbit(hi_c))) {
                        hi_c = hi2;
                        lo_c = lo2;
                      } else {
                        ok_split = false;
                      }
                    }
                    if (ok_split) {
                      // If any d[i] == 0 and inv is not proven strictly
                      // positive & finite, keep one lmultiply(0.0, inv) to
                      // preserve 0 * log(+inf) = NaN and 0 / 0 = NaN gradient.
                      // Only terms active on trip 0 (ds.first_true for nonzero
                      // terms, !ds.first_true for the zero witness) bypass the
                      // late-nonfinite ordering guard.
                      if (ds.any_zero && !inv_pos_finite) {
                        local_hoisted.push_back({false, b, 0.0, op.flags,
                                                 !ds.first_true, true, neg});
                      }
                      if (hi_c != 0.0) {
                        local_hoisted.push_back({false, b, hi_c, op.flags,
                                                 ds.first_true, true, neg});
                      }
                      if (lo_c != 0.0) {
                        local_hoisted.push_back({false, b, lo_c, op.flags,
                                                 ds.first_true, true, neg});
                      }
                      leaf.folded = true;
                      ++local_folded;
                      continue;
                    }
                  }
                }
              }
            }

            // Rule C: Select(cond(iv), inv_t, inv_f) where cond is pure
            // Stage::Data and both arms are loop-invariant. Require each
            // emitted arm to be provably bounded for scaling by its trip count
            // in BOTH Default and Fast modes so neither arm scaling nor target
            // addition order can introduce Inf/NaN.
            if (def.kind == OpKind::Select && def.n_in == 3 &&
                len(m, m.in(def, 0)) == 1 && len(m, m.in(def, 1)) == 1 &&
                len(m, m.in(def, 2)) == 1 && f64(m, m.in(def, 1)) &&
                f64(m, m.in(def, 2)) && is_loop_inv(m.in(def, 1)) &&
                is_loop_inv(m.in(def, 2))) {
              const ValueId cond = m.in(def, 0);
              const ValueId inv_t = m.in(def, 1);
              const ValueId inv_f = m.in(def, 2);
              const DataEvalSummary cs =
                  slice_ev.eval_scalar_summary(cond, body_r, iv, lo, N);
              if (cs.ok) {
                const int64_t k_t = cs.true_count;
                const int64_t k_f = N - k_t;
                const bool c_safe =
                    (k_t == 0 ||
                     provably_bounded_for_scale(m, I, inv_t, (double)k_t)) &&
                    (k_f == 0 ||
                     provably_bounded_for_scale(m, I, inv_f, (double)k_f));
                if (c_safe) {
                  if (k_t > 0) {
                    const double scale = neg ? -(double)k_t : (double)k_t;
                    local_hoisted.push_back(
                        {false, inv_t, scale, op.flags, cs.first_true});
                  }
                  if (k_f > 0) {
                    const double scale = neg ? -(double)k_f : (double)k_f;
                    local_hoisted.push_back(
                        {false, inv_f, scale, op.flags, !cs.first_true});
                  }
                  leaf.folded = true;
                  ++local_folded;
                  continue;
                }
              }
            }
          }

          // Rule D: pure Stage::Data leaf +/- d(iv).
          if (stage.of(t).kind != Stage::Gradient) {
            const DataEvalSummary ds =
                slice_ev.eval_scalar_summary(t, body_r, iv, lo, N);
            const bool same_sign = !(ds.any_pos && ds.any_neg);
            const bool bound_safe =
                std::isfinite(ds.sum_abs) && ds.sum_abs <= kMaxSafeScaledAbs;
            if (ds.ok && ds.all_finite && std::isfinite(ds.sum) && same_sign &&
                bound_safe) {
              if (!ds.all_zero) {
                const double val = neg ? -ds.sum : ds.sum;
                local_hoisted.push_back({true, {}, val, op.flags, true});
                if (ds.comp != 0.0 && std::isfinite(ds.comp)) {
                  const double cval = neg ? -ds.comp : ds.comp;
                  local_hoisted.push_back({true, {}, cval, op.flags, true});
                }
              }
              leaf.folded = true;
              ++local_folded;
              continue;
            }
          }
        }

        if (local_folded > 0) {
          // If reconstructing the residual creates a brand-new Add/Sub op
          // (peeling a term from inside a nested Add/Sub such as
          // `(x + (y - d[i] * (-log(p)))) - x`), a potentially-infinite peeled
          // term (`-Inf` at `p = 0`) could unmask an overflowing residual
          // (`x + y = +Inf`), turning `-Inf` into `NaN`. Require every hoisted
          // term to be provably finite whenever residual reconstruction builds
          // a new Add/Sub op.
          bool creates_new_addsub = false;
          {
            const size_t nn = tree.size();
            vector<uint8_t> has_res(nn, 0);
            vector<uint8_t> modified(nn, 0);
            for (int idx = (int)nn - 1; idx >= 0; --idx) {
              const TreeNode& nd = tree[(size_t)idx];
              if (nd.kind == TreeNodeKind::Leaf) {
                has_res[(size_t)idx] = nd.folded ? 0 : 1;
                modified[(size_t)idx] = nd.folded ? 1 : 0;
              } else if (nd.kind == TreeNodeKind::Neg) {
                has_res[(size_t)idx] = has_res[(size_t)nd.left];
                modified[(size_t)idx] = modified[(size_t)nd.left];
              } else {
                const bool hl = has_res[(size_t)nd.left] != 0;
                const bool hr = has_res[(size_t)nd.right] != 0;
                const bool ml = modified[(size_t)nd.left] != 0;
                const bool mr = modified[(size_t)nd.right] != 0;
                has_res[(size_t)idx] = (hl || hr) ? 1 : 0;
                modified[(size_t)idx] = (ml || mr) ? 1 : 0;
                if (hl && hr && (ml || mr)) creates_new_addsub = true;
              }
            }
          }
          bool all_hoisted_finite = true;
          bool all_late_hoisted_finite = true;
          for (const HoistedTerm& ht : local_hoisted) {
            if (!hoisted_term_finite(ht)) {
              all_hoisted_finite = false;
              if (!ht.active_on_trip0) all_late_hoisted_finite = false;
            }
          }
          if (!creates_new_addsub || all_hoisted_finite) {
            bool res_unbounded = false;
            for (const TreeNode& nd : tree) {
              if (nd.kind == TreeNodeKind::Leaf && !nd.folded &&
                  !provably_bounded_for_scale(m, I, nd.orig, (double)N)) {
                res_unbounded = true;
                break;
              }
            }
            te.accepted = true;
            te.all_hoisted_finite = all_hoisted_finite;
            te.all_late_hoisted_finite = all_late_hoisted_finite;
            te.residual_unbounded = res_unbounded;
            te.local_folded = local_folded;
            te.local_hoisted = std::move(local_hoisted);
            te.tree = std::move(tree);
          }
        }
        entries.push_back(std::move(te));
      }

      // Cross-statement overflow/Inf ordering guard:
      // 1) A hoisted term that is not provably finite cannot be moved ahead of
      //    an earlier surviving unbounded TargetAdd (whose accumulation with
      //    target could overflow to +Inf before trip 0 reaches this TargetAdd,
      //    turning (+Inf) + (-Inf) = NaN into -Inf).
      // 2) A Rule-C branch that only executes on a later trip
      // (!active_on_trip0)
      //    and is not provably finite cannot be hoisted ahead of ANY surviving
      //    unbounded TargetAdd in the loop (since trip 0's unbounded residual
      //    could overflow target before the later trip adds +/-Inf).
      bool changed = true;
      while (changed) {
        changed = false;
        bool any_unbounded = false;
        for (const TargetEntry& te : entries) {
          if (te.accepted ? te.residual_unbounded : te.orig_unbounded) {
            any_unbounded = true;
            break;
          }
        }
        bool prior_unbounded = false;
        for (TargetEntry& te : entries) {
          if (te.accepted && ((prior_unbounded && !te.all_hoisted_finite) ||
                              (any_unbounded && !te.all_late_hoisted_finite))) {
            te.accepted = false;
            changed = true;
          }
          if (te.accepted ? te.residual_unbounded : te.orig_unbounded)
            prior_unbounded = true;
        }
        // Prevent opposite-sign B2 MultiplyLog pullbacks on the same active
        // invariant `inv` from overflowing to (+Inf) + (-Inf) = NaN when `inv`
        // is near DBL_MIN (where trip-by-trip cancellation stayed finite).
        std::unordered_map<uint32_t, uint8_t> active_lmult_signs;
        for (const TargetEntry& te : entries) {
          if (!te.accepted) continue;
          for (const HoistedTerm& ht : te.local_hoisted) {
            if (!ht.is_lmultiply || ht.coeff == 0.0 || !I.act(ht.inv)) continue;
            const bool pos = (ht.coeff > 0.0) != ht.neg_lmultiply;
            active_lmult_signs[ht.inv.v] |= pos ? 1u : 2u;
          }
        }
        for (TargetEntry& te : entries) {
          if (!te.accepted) continue;
          bool bad = false;
          for (const HoistedTerm& ht : te.local_hoisted) {
            if (ht.is_lmultiply && ht.coeff != 0.0 && I.act(ht.inv) &&
                active_lmult_signs[ht.inv.v] == 3u) {
              bad = true;
              break;
            }
          }
          if (bad) {
            te.accepted = false;
            changed = true;
          }
        }
      }

      for (TargetEntry& te : entries) {
        if (!te.accepted) {
          plan.has_surviving_target = true;
          continue;
        }
        for (const TreeNode& nd : te.tree) {
          if (nd.kind == TreeNodeKind::Leaf && !nd.folded) {
            plan.has_surviving_target = true;
            break;
          }
        }
        plan.folded_terms += te.local_folded;
        plan.hoisted.insert(plan.hoisted.end(), te.local_hoisted.begin(),
                            te.local_hoisted.end());
        plan.target_rewrites.push_back(
            {te.target_op, te.flags, std::move(te.tree)});
      }

      if (plan.folded_terms > 0) plans.push_back(std::move(plan));
    }
  }

  if (plans.empty()) return 0;
  slice_ev.reset();

  auto scalar_f64 = [](bool is_var) {
    Type t = Type::scalar(Elem::F64);
    t.flags = is_var ? kStaticVar : kData;
    return t;
  };
  auto is_var = [&](ValueId v) { return (m.type(v).flags & kStaticVar) != 0; };

  std::unordered_map<uint32_t, vector<OpId>> pre_loop_ops;
  std::unordered_map<uint32_t, vector<OpId>> replace_target;
  int total_folded = 0;

  bool needs_fn_comp = false;
  for (const LoopPlan& plan : plans) {
    if (plan.has_surviving_target || plan.hoisted.size() >= 2) {
      needs_fn_comp = true;
      break;
    }
  }
  const uint8_t fn_comp_flag = needs_fn_comp ? kCompensated : 0;

  for (const LoopPlan& plan : plans) {
    total_folded += plan.folded_terms;
    // When any loop in this function is partially folded or splits a
    // TargetAdd into >= 2 hoisted TargetAdds, mark ALL TargetAdds in the
    // function (pre-loop, hoisted, surviving loop, and post-loop) with
    // kCompensated so lp + lp_comp accumulates every target increment
    // symmetrically via compensated summation.
    vector<OpId> pre;
    for (const HoistedTerm& ht : plan.hoisted) {
      const uint8_t hflags = ht.flags | fn_comp_flag;
      if (ht.is_const) {
        const ValueId cv = add_value(m, scalar_f64(false));
        pre.push_back(const_op_for(m, cv, &ht.coeff));
        pre.push_back(add_op(m, OpKind::TargetAdd, 0, {cv}, {}, 0, 0, hflags));
        continue;
      }
      if (ht.is_lmultiply) {
        const ValueId cv = add_value(m, scalar_f64(false));
        pre.push_back(const_op_for(m, cv, &ht.coeff));
        const ValueId ml = add_value(m, scalar_f64(is_var(ht.inv)));
        pre.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::MultiplyLog,
                             {cv, ht.inv}, {ml}));
        ValueId term = ml;
        if (ht.neg_lmultiply) {
          const ValueId nv = add_value(m, scalar_f64(is_var(term)));
          pre.push_back(
              add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Neg, {term}, {nv}));
          term = nv;
        }
        pre.push_back(
            add_op(m, OpKind::TargetAdd, 0, {term}, {}, 0, 0, hflags));
        continue;
      }
      ValueId term = ht.inv;
      if (ht.coeff == -1.0) {
        const ValueId nv = add_value(m, scalar_f64(is_var(term)));
        pre.push_back(
            add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Neg, {term}, {nv}));
        term = nv;
      } else if (ht.coeff != 1.0) {
        const ValueId cv = add_value(m, scalar_f64(false));
        pre.push_back(const_op_for(m, cv, &ht.coeff));
        const ValueId pv = add_value(m, scalar_f64(is_var(term)));
        pre.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Mul,
                             {cv, term}, {pv}));
        term = pv;
      }
      pre.push_back(add_op(m, OpKind::TargetAdd, 0, {term}, {}, 0, 0, hflags));
    }
    pre_loop_ops.emplace(plan.loop_op.v, std::move(pre));

    for (const TargetRewrite& tr : plan.target_rewrites) {
      vector<OpId> seq;
      // Reconstruct the residual bottom-up (children always have higher
      // indices than their parent), preserving the exact original AST grouping
      // and reusing original SSA values for every untouched subtree.
      const size_t n_nodes = tr.tree.size();
      vector<ValueId> rebuilt(n_nodes);
      vector<uint8_t> has_val(n_nodes, 0);
      for (int idx = (int)n_nodes - 1; idx >= 0; --idx) {
        const TreeNode& node = tr.tree[(size_t)idx];
        if (node.kind == TreeNodeKind::Leaf) {
          if (!node.folded) {
            has_val[(size_t)idx] = 1;
            rebuilt[(size_t)idx] = node.orig;
          }
        } else if (node.kind == TreeNodeKind::Neg) {
          const int c = node.left;
          if (!has_val[(size_t)c]) continue;
          has_val[(size_t)idx] = 1;
          if (rebuilt[(size_t)c] == tr.tree[(size_t)c].orig) {
            rebuilt[(size_t)idx] = node.orig;
          } else {
            const ValueId nv =
                add_value(m, scalar_f64(is_var(rebuilt[(size_t)c])));
            seq.push_back(add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Neg,
                                 {rebuilt[(size_t)c]}, {nv}));
            rebuilt[(size_t)idx] = nv;
          }
        } else {
          const int l = node.left, r = node.right;
          const bool hl = has_val[(size_t)l] != 0;
          const bool hr = has_val[(size_t)r] != 0;
          if (!hl && !hr) continue;
          has_val[(size_t)idx] = 1;
          if (node.kind == TreeNodeKind::Add) {
            if (!hl) {
              rebuilt[(size_t)idx] = rebuilt[(size_t)r];
            } else if (!hr) {
              rebuilt[(size_t)idx] = rebuilt[(size_t)l];
            } else if (rebuilt[(size_t)l] == tr.tree[(size_t)l].orig &&
                       rebuilt[(size_t)r] == tr.tree[(size_t)r].orig) {
              rebuilt[(size_t)idx] = node.orig;
            } else {
              const ValueId lv = rebuilt[(size_t)l];
              const ValueId rv = rebuilt[(size_t)r];
              const ValueId nv =
                  add_value(m, scalar_f64(is_var(lv) || is_var(rv)));
              seq.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Add,
                                   {lv, rv}, {nv}));
              rebuilt[(size_t)idx] = nv;
            }
          } else {  // TreeNodeKind::Sub
            if (!hr) {
              rebuilt[(size_t)idx] = rebuilt[(size_t)l];
            } else if (!hl) {
              const ValueId rv = rebuilt[(size_t)r];
              const ValueId nv = add_value(m, scalar_f64(is_var(rv)));
              seq.push_back(
                  add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Neg, {rv}, {nv}));
              rebuilt[(size_t)idx] = nv;
            } else if (rebuilt[(size_t)l] == tr.tree[(size_t)l].orig &&
                       rebuilt[(size_t)r] == tr.tree[(size_t)r].orig) {
              rebuilt[(size_t)idx] = node.orig;
            } else {
              const ValueId lv = rebuilt[(size_t)l];
              const ValueId rv = rebuilt[(size_t)r];
              const ValueId nv =
                  add_value(m, scalar_f64(is_var(lv) || is_var(rv)));
              seq.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Sub,
                                   {lv, rv}, {nv}));
              rebuilt[(size_t)idx] = nv;
            }
          }
        }
      }
      if (has_val[0]) {
        seq.push_back(add_op(m, OpKind::TargetAdd, 0, {rebuilt[0]}, {}, 0, 0,
                             tr.flags | fn_comp_flag));
      }
      replace_target.emplace(tr.target_op.v, std::move(seq));
    }
  }

  vector<RegionId> regions;
  walk_regions(m, fn_body, [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    ops.reserve(m.region(r).ops.size());
    for (OpId oi : m.region(r).ops) {
      auto pit = pre_loop_ops.find(oi.v);
      if (pit != pre_loop_ops.end()) {
        ops.insert(ops.end(), pit->second.begin(), pit->second.end());
      }
      auto rit = replace_target.find(oi.v);
      if (rit != replace_target.end()) {
        ops.insert(ops.end(), rit->second.begin(), rit->second.end());
      } else {
        if (fn_comp_flag && m.op(oi).kind == OpKind::TargetAdd) {
          m.or_op_flags(oi, fn_comp_flag);
        }
        ops.push_back(oi);
      }
    }
    m.region(r).ops = std::move(ops);
  }

  if (stats) stats->target_terms_scaled += total_folded;
  return total_folded;
}

// Emits one Knuth TwoSum accumulation step: adds `term` into `(sum, comp)`,
// guarding non-finite `s` with Select(|s| < +inf, e, 0.0) so +/-inf and NaN
// propagate without turning `comp` into NaN and preserving exact 1.0 adjoint
// flow wrt `term`.
std::pair<ValueId, ValueId> emit_twosum_step(Builder& b, ValueId sum,
                                             ValueId comp, ValueId term) {
  const ValueId s = b.binary(BinaryOp::Add, sum, term);
  const ValueId v = b.binary(BinaryOp::Sub, s, sum);
  const ValueId e =
      b.binary(BinaryOp::Add,
               b.binary(BinaryOp::Sub, sum, b.binary(BinaryOp::Sub, s, v)),
               b.binary(BinaryOp::Sub, term, v));
  const ValueId fin =
      b.cmp(CmpOp::Lt, b.unary(UnaryOp::Fabs, s),
            b.constant(std::numeric_limits<double>::infinity()));
  const ValueId e_safe = b.select(fin, e, b.constant(0.0));
  const ValueId new_comp = b.binary(BinaryOp::Add, comp, e_safe);
  return {s, new_comp};
}

// Matches a 2-carried Knuth TwoSum scalar reduction For loop emitted by
// `emit_speculative_checked_block_loop` (or partitioned from one):
//   body.args = (iv, sum, comp), Yield(s, new_comp)
// where `s = sum + term`, `new_comp = comp + Select(|s| < +inf, e, 0.0)`,
// and neither `sum` nor `comp` has any other uses in the loop.
bool match_twosum_carried_loop(const Module& m, const FnInfo& I, const Op& loop,
                               RegionId body_r, ValueId* sum_arg,
                               ValueId* comp_arg, ValueId* term_out,
                               ValueId* y_sum_out, ValueId* y_comp_out) {
  if (loop.n_out != 2) return false;
  const Region& body = m.region(body_r);
  if (body.args.size() != 3 || body.ops.empty()) return false;
  const Op y_op = m.op(body.ops.back());
  if (y_op.kind != OpKind::Yield || y_op.n_in != 2) return false;

  const ValueId sum_v = body.args[1];
  const ValueId comp_v = body.args[2];
  if (len(m, sum_v) != 1 || !f64(m, sum_v) || len(m, comp_v) != 1 ||
      !f64(m, comp_v))
    return false;
  if (I.n_uses(comp_v) != 1 || I.n_uses(sum_v) != 3) return false;

  const ValueId y_sum = m.in(y_op, 0);
  const ValueId y_comp = m.in(y_op, 1);
  const OpId s_oi = I.def(y_sum);
  const OpId c_oi = I.def(y_comp);
  if (!s_oi.valid() || !c_oi.valid() || I.region_of(y_sum) != body_r ||
      I.region_of(y_comp) != body_r)
    return false;

  const Op s_op = m.op(s_oi);
  if (s_op.kind != OpKind::Binary || (BinaryOp)s_op.sub != BinaryOp::Add ||
      s_op.n_in != 2 || s_op.law != 0)
    return false;
  ValueId term{};
  if (m.in(s_op, 0) == sum_v)
    term = m.in(s_op, 1);
  else if (m.in(s_op, 1) == sum_v)
    term = m.in(s_op, 0);
  else
    return false;
  if (len(m, term) != 1 || !f64(m, term)) return false;

  const Op c_op = m.op(c_oi);
  if (c_op.kind != OpKind::Binary || (BinaryOp)c_op.sub != BinaryOp::Add ||
      c_op.n_in != 2 || c_op.law != 0)
    return false;
  ValueId e_safe{};
  if (m.in(c_op, 0) == comp_v)
    e_safe = m.in(c_op, 1);
  else if (m.in(c_op, 1) == comp_v)
    e_safe = m.in(c_op, 0);
  else
    return false;

  const OpId es_oi = I.def(e_safe);
  if (!es_oi.valid() || I.region_of(e_safe) != body_r) return false;
  const Op es_op = m.op(es_oi);
  if (es_op.kind != OpKind::Select || es_op.n_in != 3) return false;
  double zero_c = 1.0;
  if (!const_scalar(m, I, m.in(es_op, 2), &zero_c) || zero_c != 0.0)
    return false;

  // Verify `fin = Cmp(Lt, Unary(Fabs, y_sum), +inf)`.
  const OpId fin_oi = I.def(m.in(es_op, 0));
  if (!fin_oi.valid()) return false;
  const Op fin_op = m.op(fin_oi);
  if (fin_op.kind != OpKind::Cmp || (CmpOp)fin_op.sub != CmpOp::Lt ||
      fin_op.n_in != 2)
    return false;
  double inf_c = 0.0;
  if (!const_scalar(m, I, m.in(fin_op, 1), &inf_c) || !std::isinf(inf_c) ||
      inf_c < 0.0)
    return false;
  const OpId abs_oi = I.def(m.in(fin_op, 0));
  if (!abs_oi.valid()) return false;
  const Op abs_op = m.op(abs_oi);
  if (abs_op.kind != OpKind::Unary || (UnaryOp)abs_op.sub != UnaryOp::Fabs ||
      abs_op.n_in != 1 || m.in(abs_op, 0) != y_sum)
    return false;

  // Verify `e = (sum - (s - v)) + (term - v)` with `v = s - sum`.
  const OpId e_oi = I.def(m.in(es_op, 1));
  if (!e_oi.valid() || I.region_of(m.in(es_op, 1)) != body_r) return false;
  const Op e_op = m.op(e_oi);
  if (e_op.kind != OpKind::Binary || (BinaryOp)e_op.sub != BinaryOp::Add ||
      e_op.n_in != 2)
    return false;
  auto check_e_order = [&](ValueId lhs, ValueId rhs) -> bool {
    const OpId l_oi = I.def(lhs);
    const OpId r_oi = I.def(rhs);
    if (!l_oi.valid() || !r_oi.valid()) return false;
    const Op l_op = m.op(l_oi);
    const Op r_op = m.op(r_oi);
    if (l_op.kind != OpKind::Binary || (BinaryOp)l_op.sub != BinaryOp::Sub ||
        l_op.n_in != 2 || m.in(l_op, 0) != sum_v)
      return false;
    if (r_op.kind != OpKind::Binary || (BinaryOp)r_op.sub != BinaryOp::Sub ||
        r_op.n_in != 2 || m.in(r_op, 0) != term)
      return false;
    const ValueId v = m.in(r_op, 1);
    const OpId v_oi = I.def(v);
    if (!v_oi.valid()) return false;
    const Op v_op = m.op(v_oi);
    if (v_op.kind != OpKind::Binary || (BinaryOp)v_op.sub != BinaryOp::Sub ||
        v_op.n_in != 2 || m.in(v_op, 0) != y_sum || m.in(v_op, 1) != sum_v)
      return false;
    const OpId sv_oi = I.def(m.in(l_op, 1));
    if (!sv_oi.valid()) return false;
    const Op sv_op = m.op(sv_oi);
    return sv_op.kind == OpKind::Binary &&
           (BinaryOp)sv_op.sub == BinaryOp::Sub && sv_op.n_in == 2 &&
           m.in(sv_op, 0) == y_sum && m.in(sv_op, 1) == v;
  };
  if (!check_e_order(m.in(e_op, 0), m.in(e_op, 1)) &&
      !check_e_order(m.in(e_op, 1), m.in(e_op, 0)))
    return false;

  if (sum_arg) *sum_arg = sum_v;
  if (comp_arg) *comp_arg = comp_v;
  if (term_out) *term_out = term;
  if (y_sum_out) *y_sum_out = y_sum;
  if (y_comp_out) *y_comp_out = y_comp;
  return true;
}
// Collapses pure scalar-carried additive For(lo, hi, {init}) or 2-carried
// Knuth TwoSum For(lo, hi, {init_sum, init_comp}) loops whose per-trip
// increment `term` is loop-invariant (e.g. after data-partitioning a
// value-returning `bernoulli_lpmf(y | p_scalar)` into y==1 / y==0 loops) into
// O(1) `init + N * term` (or TwoSum of `(init_sum, init_comp)` + `N * term`).
int fold_carried_add_invariant_loops(Module& m, uint32_t fn_idx,
                                     PassStats* stats, const FnInfo& I,
                                     LoopDataSliceEvaluator* slice_ev) {
  const RegionId fn_body = m.functions[fn_idx].body;

  struct CarriedPlan {
    OpId loop_oi{};
    RegionId parent_r{};
    bool is_twosum = false;
    ValueId init_sum{};
    ValueId init_comp{};
    ValueId term{};
    ValueId orig_out_sum{};
    ValueId orig_out_comp{};
    int64_t N = 0;
  };
  vector<CarriedPlan> plans;
  std::unordered_set<uint32_t> touched_parents;

  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    int64_t lo = 0, hi = -1;
    if (loop.kind != OpKind::For || (loop.n_out != 1 && loop.n_out != 2) ||
        (loop.law & (kForReverse | kLoopPushTrip)) != 0 ||
        loop.n_regions != 1 || !for_bounds(m, I, loop, &lo, &hi) || hi < lo)
      continue;
    const int64_t N = hi - lo + 1;
    // Strictly require N > 0 (and >= 2 to fold a real loop) so `0 * inf`
    // can never be introduced.
    if (N < 2) continue;
    const RegionId body_r = loop.region_id(0);
    const Region& body = m.region(body_r);
    if (body.ops.empty()) continue;

    bool is_twosum = false;
    ValueId term{};
    if (loop.n_out == 1) {
      if (body.args.size() != 2) continue;
      const Op y_op = m.op(body.ops.back());
      if (y_op.kind != OpKind::Yield || y_op.n_in != 1) continue;
      const ValueId acc = body.args[1];
      if (len(m, acc) != 1 || !f64(m, acc) || I.n_uses(acc) != 1) continue;
      const ValueId y_val = m.in(y_op, 0);
      const OpId add_oi = I.def(y_val);
      if (!add_oi.valid() || I.region_of(y_val) != body_r) continue;
      const Op add_op = m.op(add_oi);
      if (add_op.kind != OpKind::Binary ||
          (BinaryOp)add_op.sub != BinaryOp::Add || add_op.n_in != 2 ||
          add_op.law != 0)
        continue;
      if (m.in(add_op, 0) == acc)
        term = m.in(add_op, 1);
      else if (m.in(add_op, 1) == acc)
        term = m.in(add_op, 0);
      else
        continue;
    } else {
      if (!match_twosum_carried_loop(m, I, loop, body_r, nullptr, nullptr,
                                     &term, nullptr, nullptr))
        continue;
      is_twosum = true;
    }

    if (len(m, term) != 1 || !f64(m, term)) continue;
    const RegionId tr = I.region_of(term);
    if (!tr.valid() || I.within(tr, body_r)) continue;
    if (!loop_body_safe_for_target_fold(m, body_r)) continue;
    bool has_ta = false;
    for (OpId oi : body.ops) {
      if (m.op(oi).kind == OpKind::TargetAdd) {
        has_ta = true;
        break;
      }
    }
    if (has_ta) continue;
    if (!provably_bounded_for_scale(m, I, term, (double)N)) continue;
    const RegionId parent_r =
        li.v < I.op_region.size() ? I.op_region[li.v] : RegionId{};
    if (!parent_r.valid()) continue;
    CarriedPlan plan;
    plan.loop_oi = li;
    plan.parent_r = parent_r;
    plan.is_twosum = is_twosum;
    plan.init_sum = m.in(loop, 2);
    plan.term = term;
    plan.orig_out_sum = m.out(loop, 0);
    if (is_twosum) {
      plan.init_comp = m.in(loop, 3);
      plan.orig_out_comp = m.out(loop, 1);
    }
    plan.N = N;
    plans.push_back(plan);
    touched_parents.insert(parent_r.v);
  }
  if (plans.empty()) return 0;
  if (slice_ev) slice_ev->reset();

  std::unordered_map<uint32_t, const CarriedPlan*> by_loop;
  for (const auto& p : plans) by_loop[p.loop_oi.v] = &p;

  Builder b(m);
  for (uint32_t pr_v : touched_parents) {
    const RegionId pr{pr_v};
    const vector<OpId> orig_ops = m.region(pr).ops;
    m.region(pr).ops.clear();
    b.set_region(pr);
    for (OpId oi : orig_ops) {
      auto it = by_loop.find(oi.v);
      if (it == by_loop.end()) {
        m.region(pr).ops.push_back(oi);
        continue;
      }
      const CarriedPlan& p = *it->second;
      const ValueId scaled =
          b.binary(BinaryOp::Mul, b.constant((double)p.N), p.term);
      double init_c = 0.0;
      const bool init_sum_pos_zero = const_scalar(m, I, p.init_sum, &init_c) &&
                                     init_c == 0.0 && !std::signbit(init_c);
      if (p.is_twosum) {
        double comp_c = 0.0;
        const bool init_comp_pos_zero =
            const_scalar(m, I, p.init_comp, &comp_c) && comp_c == 0.0 &&
            !std::signbit(comp_c);
        if (init_sum_pos_zero && init_comp_pos_zero) {
          b.emit(OpKind::Copy, 0, {scaled}, {p.orig_out_sum});
          b.emit(OpKind::Copy, 0, {b.constant(0.0)}, {p.orig_out_comp});
        } else {
          const auto [ns, nc] =
              emit_twosum_step(b, p.init_sum, p.init_comp, scaled);
          b.emit(OpKind::Copy, 0, {ns}, {p.orig_out_sum});
          b.emit(OpKind::Copy, 0, {nc}, {p.orig_out_comp});
        }
      } else {
        ValueId res = scaled;
        if (!init_sum_pos_zero) {
          res = b.binary(BinaryOp::Add, p.init_sum, scaled);
        }
        b.emit(OpKind::Copy, 0, {res}, {p.orig_out_sum});
      }
    }
  }
  if (stats) stats->target_terms_scaled += (int)plans.size();
  (void)fn_body;
  return (int)plans.size();
}

// Collapses pure boolean Or-reduction loops:
//   For(lo, hi, {init}) { (iv, acc) -> Yield(Or(acc, expr(iv))) }
// when `expr(iv)` is a disjunction of conjunctions whose conjuncts are each
// either loop-invariant or pure Stage::Data:
//   OR_{iv} (INV && DATA(iv)) == INV && (OR_{iv} DATA(iv)).
// Evaluates the data-only conjunction across iv = lo..hi at prep time and
// replaces the O(N) loop with an O(1) boolean expression.
int fold_bool_or_reduction_loops(Module& m, const PassOptions& /*opt*/,
                                 PassStats* stats, const FnInfo& I,
                                 const StageMap& stage,
                                 LoopDataSliceEvaluator& slice_ev) {
  static constexpr int64_t kMaxFoldTrips = int64_t{1} << 20;
  static constexpr size_t kMaxTerms = 32;

  PrepEvalBudget& budget = slice_ev.budget();
  if (budget.eval_exhausted()) return 0;

  struct OrPlan {
    OpId loop_oi{};
    RegionId parent_r{};
    ValueId init{};
    ValueId orig_out{};
    bool always_true = false;
    vector<vector<ValueId>> disjuncts;
  };
  vector<OrPlan> plans;
  std::unordered_set<uint32_t> touched_parents;

  {
    for (OpId li : I.ops) {
      if (budget.eval_exhausted()) break;
      const Op loop = m.op(li);
      int64_t lo = 0, hi = -1;
      if (loop.kind != OpKind::For || loop.n_out != 1 || loop.n_in != 3 ||
          loop.n_regions != 1 ||
          (loop.law & (kForReverse | kLoopPushTrip)) != 0 ||
          !for_bounds(m, I, loop, &lo, &hi) || hi < lo)
        continue;
      const int64_t N = hi - lo + 1;
      if (N < 1 || N > kMaxFoldTrips) continue;
      const ValueId out = m.out(loop, 0);
      const ValueId init = m.in(loop, 2);
      if (len(m, out) != 1 || m.type(out).elem != Elem::I1 ||
          len(m, init) != 1 || m.type(init).elem != Elem::I1)
        continue;
      const RegionId parent_r = I.op_region[li.v];
      if (!parent_r.valid()) continue;
      const RegionId body_r = loop.region_id(0);
      const Region& body = m.region(body_r);
      if (body.args.size() != 2 || body.ops.empty()) continue;
      const Op y_op = m.op(body.ops.back());
      if (y_op.kind != OpKind::Yield || y_op.n_in != 1) continue;

      const ValueId iv = body.args[0];
      const ValueId acc = body.args[1];
      if (len(m, acc) != 1 || m.type(acc).elem != Elem::I1 ||
          I.n_uses(acc) != 1)
        continue;

      bool body_pure = true;
      for (size_t k = 0; k + 1 < body.ops.size(); ++k) {
        const Op op = m.op(body.ops[k]);
        if (op.n_regions != 0 || !pure_kind(m, op) || op_is_pinned(op) ||
            (op.flags & kMayThrow) != 0) {
          body_pure = false;
          break;
        }
      }
      if (!body_pure) continue;

      const ValueId y_val = m.in(y_op, 0);
      const OpId y_def = I.def(y_val);
      if (!y_def.valid() || I.region_of(y_val) != body_r) continue;
      const Op or_op = m.op(y_def);
      if (or_op.kind != OpKind::Binary || (BinaryOp)or_op.sub != BinaryOp::Or ||
          or_op.n_in != 2)
        continue;
      ValueId term{};
      if (m.in(or_op, 0) == acc)
        term = m.in(or_op, 1);
      else if (m.in(or_op, 1) == acc)
        term = m.in(or_op, 0);
      else
        continue;

      const auto is_loop_inv = [&](ValueId v) -> bool {
        const RegionId r = I.region_of(v);
        return r.valid() && !I.within(r, body_r);
      };

      // Flatten `term` over BinaryOp::Or inside body_r.
      vector<ValueId> disjuncts;
      vector<ValueId> stack = {term};
      bool ok = true;
      while (!stack.empty()) {
        const ValueId v = stack.back();
        stack.pop_back();
        if (disjuncts.size() + stack.size() > kMaxTerms) {
          ok = false;
          break;
        }
        const OpId d = I.def(v);
        if (d.valid() && I.region_of(v) == body_r) {
          const Op dop = m.op(d);
          if (dop.kind == OpKind::Binary && (BinaryOp)dop.sub == BinaryOp::Or &&
              dop.n_in == 2) {
            stack.push_back(m.in(dop, 1));
            stack.push_back(m.in(dop, 0));
            continue;
          }
        }
        disjuncts.push_back(v);
      }
      if (!ok || disjuncts.empty()) continue;

      OrPlan plan;
      plan.loop_oi = li;
      plan.parent_r = parent_r;
      plan.init = init;
      plan.orig_out = out;

      for (ValueId disj : disjuncts) {
        // Flatten each disjunct over BinaryOp::And inside body_r.
        vector<ValueId> inv_cs;
        vector<ValueId> data_cs;
        vector<ValueId> cstack = {disj};
        while (!cstack.empty()) {
          const ValueId v = cstack.back();
          cstack.pop_back();
          if (inv_cs.size() + data_cs.size() + cstack.size() > kMaxTerms) {
            ok = false;
            break;
          }
          const OpId d = I.def(v);
          if (d.valid() && I.region_of(v) == body_r) {
            const Op dop = m.op(d);
            if (dop.kind == OpKind::Binary &&
                (BinaryOp)dop.sub == BinaryOp::And && dop.n_in == 2) {
              cstack.push_back(m.in(dop, 1));
              cstack.push_back(m.in(dop, 0));
              continue;
            }
          }
          if (len(m, v) != 1 || m.type(v).elem != Elem::I1) {
            ok = false;
            break;
          }
          if (is_loop_inv(v)) {
            inv_cs.push_back(v);
          } else if (stage.of(v).kind != Stage::Gradient) {
            data_cs.push_back(v);
          } else {
            ok = false;
            break;
          }
        }
        if (!ok) break;
        if (!data_cs.empty()) {
          bool any_true = false;
          if (!slice_ev.eval_any_conjunction(data_cs, body_r, iv, lo, N,
                                             &any_true)) {
            ok = false;
            break;
          }
          if (!any_true) continue;
        }
        if (inv_cs.empty()) {
          plan.always_true = true;
          break;
        }
        plan.disjuncts.push_back(std::move(inv_cs));
      }
      if (!ok) continue;
      plans.push_back(std::move(plan));
      touched_parents.insert(parent_r.v);
    }
  }

  if (plans.empty()) return 0;
  slice_ev.reset();

  std::unordered_map<uint32_t, const OrPlan*> by_loop;
  for (const auto& p : plans) by_loop[p.loop_oi.v] = &p;

  Builder b(m);
  auto const_i1 = [&](bool v) -> ValueId {
    const uint32_t at = (uint32_t)m.pool.size();
    m.pool.push_back(v ? 1.0 : 0.0);
    Type t = Type::scalar(Elem::I1);
    t.flags = kData;
    return b.emit1(OpKind::Const, 0, {}, t, at);
  };

  auto is_canonical_i1 = [&](ValueId v) -> bool {
    const OpId vd = I.def(v);
    if (!vd.valid()) return false;
    const Op vop = m.op(vd);
    if (vop.kind == OpKind::Cmp) return true;
    if (vop.kind == OpKind::Unary && (UnaryOp)vop.sub == UnaryOp::Not)
      return true;
    if (vop.kind == OpKind::Binary && ((BinaryOp)vop.sub == BinaryOp::And ||
                                       (BinaryOp)vop.sub == BinaryOp::Or))
      return true;
    double cv = 0.0;
    return const_scalar(m, I, v, &cv) && !std::signbit(cv) &&
           (cv == 0.0 || cv == 1.0);
  };

  for (uint32_t pr_v : touched_parents) {
    const RegionId pr{pr_v};
    const vector<OpId> orig_ops = m.region(pr).ops;
    m.region(pr).ops.clear();
    b.set_region(pr);
    for (OpId oi : orig_ops) {
      auto it = by_loop.find(oi.v);
      if (it == by_loop.end()) {
        m.region(pr).ops.push_back(oi);
        continue;
      }
      const OrPlan& p = *it->second;
      if (p.always_true) {
        b.emit(OpKind::Copy, 0, {const_i1(true)}, {p.orig_out});
        continue;
      }
      double ic = 1.0;
      const bool init_false = const_scalar(m, I, p.init, &ic) && ic == 0.0;
      ValueId res{};
      if (!init_false) res = p.init;
      for (const auto& inv_cs : p.disjuncts) {
        ValueId conj = inv_cs[0];
        for (size_t k = 1; k < inv_cs.size(); ++k)
          conj = b.binary(BinaryOp::And, conj, inv_cs[k]);
        res = res.valid() ? b.binary(BinaryOp::Or, res, conj) : conj;
      }
      if (!res.valid()) {
        res = init_false ? const_i1(false) : p.init;
      }
      if (!is_canonical_i1(res)) {
        res = b.binary(BinaryOp::Or, const_i1(false), res);
      }
      b.emit(OpKind::Copy, 0, {res}, {p.orig_out});
    }
  }
  if (stats) stats->target_terms_scaled += (int)plans.size();
  return (int)plans.size();
}

}  // namespace pass_detail

int pass_fold_loop_target_terms(Module& m, uint32_t fn_idx,
                                const PassOptions& opt, PassStats* stats,
                                int64_t* total_eval_ops) {
  PrepEvalBudget budget;
  if (total_eval_ops) budget.eval_ops = *total_eval_ops;
  StagedLoopEvalOptions sopt;
  sopt.fold_target_terms = true;
  sopt.fold_carried_add_inv = true;
  sopt.fold_bool_or = true;
  const StagedLoopEvalResult res =
      run_staged_loop_partial_eval(m, fn_idx, opt, sopt, &budget, stats);
  if (total_eval_ops) *total_eval_ops = budget.eval_ops;
  return res.target_fold_rewrites;
}

int pass_guard_inv_target_loops(Module& m, uint32_t fn_idx, PassStats* stats) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;
  static constexpr int64_t kMaxFoldTrips = int64_t{1} << 20;

  const FnInfo I = analyze(m, fn_idx);
  const RegionId fn_body = m.functions[fn_idx].body;

  // Map region -> owning If condition (to avoid re-guarding an already-guarded
  // loop).
  std::unordered_map<uint32_t, ValueId> else_arm_cond;
  walk_regions(m, fn_body, [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::If && op.n_in == 1 && op.n_regions == 2)
        else_arm_cond[op.region_id(1).v] = m.in(op, 0);
    }
  });

  // Map region -> enclosing loop op so we preserve kCompensated on the fast
  // path whenever mark_target_folds would have compensated the original loop
  // (total terms across this loop and enclosing loops >= kFoldMinTerms or
  // dynamic).
  std::vector<OpId> loop_of(m.regions.size(), OpId{});
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (is_loop(op.kind)) {
      for (int k = 0; k < op.n_regions; ++k) loop_of[op.region_id(k).v] = oi;
    }
  }

  struct GuardPlan {
    OpId loop_oi{};
    RegionId parent_r{};
    ValueId lo_val{};
    ValueId hi_val{};
    int64_t N = 0;
    uint8_t ta_flags = kEffect;
    uint8_t fast_ta_flags = kEffect;
    ValueId term{};
    vector<OpId> inv_ops;
  };
  vector<GuardPlan> plans;
  std::unordered_set<uint32_t> touched_parents;

  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    int64_t lo = 0, hi = -1;
    if (loop.kind != OpKind::For || loop.n_out != 0 || loop.n_in != 2 ||
        loop.n_regions != 1 ||
        (loop.law & (kForReverse | kLoopPushTrip)) != 0 ||
        !for_bounds(m, I, loop, &lo, &hi))
      continue;
    const int64_t N = hi - lo + 1;
    if (N < 2 || N > kMaxFoldTrips) continue;
    const RegionId parent_r = I.op_region[li.v];
    if (!parent_r.valid()) continue;
    const RegionId body_r = loop.region_id(0);
    const Region& body = m.region(body_r);
    if (body.args.size() != 1 || body.ops.empty()) continue;
    if (m.op(body.ops.back()).kind != OpKind::Yield ||
        m.op(body.ops.back()).n_in != 0)
      continue;

    const ValueId iv = body.args[0];
    std::unordered_set<uint32_t> uses_iv;
    uses_iv.insert(iv.v);

    int n_ta = 0;
    OpId ta_oi{};
    vector<OpId> inv_ops;
    bool ok = true;
    for (size_t k = 0; k + 1 < body.ops.size(); ++k) {
      const OpId oi = body.ops[k];
      const Op op = m.op(oi);
      if (op.kind == OpKind::TargetAdd) {
        if (++n_ta > 1 || op.n_in != 1 || len(m, m.in(op, 0)) != 1 ||
            !f64(m, m.in(op, 0)) || uses_iv.count(m.in(op, 0).v)) {
          ok = false;
          break;
        }
        ta_oi = oi;
        continue;
      }
      if (op.n_regions != 0 || !pure_kind(m, op) || op_is_pinned(op) ||
          (op.flags & kMayThrow) != 0) {
        ok = false;
        break;
      }
      for (int j = 0; j < op.n_in; ++j) {
        if (uses_iv.count(m.in(op, j).v)) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      inv_ops.push_back(oi);
    }
    if (!ok || n_ta != 1) continue;

    const Op ta_op = m.op(ta_oi);
    const ValueId term = m.in(ta_op, 0);
    // Skip if already the cold else-arm fallback of `If (|term| <= bound)`.
    if (auto it = else_arm_cond.find(parent_r.v); it != else_arm_cond.end()) {
      const OpId cd = I.def(it->second);
      if (cd.valid()) {
        const Op cop = m.op(cd);
        if (cop.kind == OpKind::Cmp && (CmpOp)cop.sub == CmpOp::Le &&
            cop.n_in == 2) {
          const OpId fd = I.def(m.in(cop, 0));
          if (fd.valid() && m.op(fd).kind == OpKind::Unary &&
              (UnaryOp)m.op(fd).sub == UnaryOp::Fabs && m.op(fd).n_in == 1 &&
              m.in(m.op(fd), 0) == term)
            continue;
        }
      }
    }
    int64_t total_terms = N;
    for (RegionId r = parent_r; r.valid() && total_terms >= 0;
         r = I.region_parent[r.v]) {
      const OpId enc = loop_of[r.v];
      if (!enc.valid()) continue;
      int64_t elo = 0, ehi = -1;
      if (m.op(enc).kind == OpKind::For &&
          for_bounds(m, I, m.op(enc), &elo, &ehi) && ehi >= elo) {
        const int64_t t = ehi - elo + 1;
        total_terms = (t > INT32_MAX / std::max<int64_t>(1, total_terms))
                          ? INT32_MAX
                          : total_terms * t;
      } else {
        total_terms = -1;
      }
    }
    GuardPlan plan;
    plan.loop_oi = li;
    plan.parent_r = parent_r;
    plan.lo_val = m.in(loop, 0);
    plan.hi_val = m.in(loop, 1);
    plan.N = N;
    plan.ta_flags = ta_op.flags;
    plan.fast_ta_flags =
        (uint8_t)(ta_op.flags |
                  ((total_terms < 0 || total_terms >= kFoldMinTerms)
                       ? kCompensated
                       : 0));
    plan.term = term;
    plan.inv_ops = std::move(inv_ops);
    plans.push_back(std::move(plan));
    touched_parents.insert(parent_r.v);
  }

  if (plans.empty()) return 0;

  std::unordered_map<uint32_t, const GuardPlan*> by_loop;
  for (const auto& p : plans) by_loop[p.loop_oi.v] = &p;

  Builder b(m);
  for (uint32_t pr_v : touched_parents) {
    const RegionId pr{pr_v};
    const vector<OpId> orig_ops = m.region(pr).ops;
    m.region(pr).ops.clear();
    b.set_region(pr);
    for (OpId oi : orig_ops) {
      auto it = by_loop.find(oi.v);
      if (it == by_loop.end()) {
        m.region(pr).ops.push_back(oi);
        continue;
      }
      const GuardPlan& p = *it->second;
      for (OpId inv_oi : p.inv_ops) m.region(pr).ops.push_back(inv_oi);
      const double safe_bound = kMaxSafeScaledAbs / (double)p.N;
      const ValueId abs_t = b.unary(UnaryOp::Fabs, p.term);
      const ValueId is_safe = b.cmp(CmpOp::Le, abs_t, b.constant(safe_bound));
      b.if_else(
          is_safe,
          [&]() -> std::vector<ValueId> {
            const ValueId scaled =
                b.binary(BinaryOp::Mul, b.constant((double)p.N), p.term);
            b.emit(OpKind::TargetAdd, 0, {scaled}, {}, 0, 0, p.fast_ta_flags);
            return {};
          },
          [&]() -> std::vector<ValueId> {
            b.for_loop(p.lo_val, p.hi_val, {},
                       [&](ValueId, const std::vector<ValueId>&) {
                         b.emit(OpKind::TargetAdd, 0, {p.term}, {}, 0, 0,
                                p.ta_flags);
                         return std::vector<ValueId>{};
                       });
            return {};
          });
    }
  }
  if (stats) stats->target_terms_scaled += (int)plans.size();
  return (int)plans.size();
}

int64_t compact_pool(Module& m) {
  vector<uint8_t> reached(m.num_ops(), 0);
  for (const Function& f : m.functions)
    if (f.body.valid())
      walk_regions(m, f.body, [&](RegionId r) {
        for (OpId oi : m.region(r).ops) reached[oi.v] = 1;
      });
  vector<double> pool;
  std::map<std::pair<uint32_t, int64_t>, uint32_t> moved;
  int64_t dead_len = 0;
  for (size_t oi = 0; oi < m.num_ops(); ++oi) {
    const Op op = m.op(OpId{(uint32_t)oi});
    if (op.kind != OpKind::Const || op.n_out != 1) continue;
    const int64_t n = m.type(m.out(op)).size();
    if (!reached[oi]) {
      dead_len = std::max(dead_len, n);
      continue;
    }
    if ((int64_t)op.aux + n > (int64_t)m.pool.size()) return 0;
    const auto key = std::make_pair(op.aux, n);
    if (moved.count(key)) continue;
    moved[key] = (uint32_t)pool.size();
    pool.insert(pool.end(), m.pool.begin() + op.aux,
                m.pool.begin() + op.aux + n);
  }
  const int64_t zeros_at = (int64_t)pool.size();
  if ((int64_t)m.pool.size() <= zeros_at + dead_len) return 0;
  pool.resize((size_t)(zeros_at + dead_len), 0.0);
  for (size_t oi = 0; oi < m.num_ops(); ++oi) {
    const OpId id{(uint32_t)oi};
    const Op op = m.op(id);
    if (op.kind != OpKind::Const || op.n_out != 1) continue;
    m.set_op_aux(id, reached[oi] ? moved.at({op.aux, m.type(m.out(op)).size()})
                                 : (uint32_t)zeros_at);
  }
  const int64_t removed = (int64_t)m.pool.size() - (int64_t)pool.size();
  m.pool = std::move(pool);
  m.pool.shrink_to_fit();
  return removed;
}

namespace {

// A map from a value to the value that stands for it in a scope, which reads
// through to the map of the enclosing scope. pass_remat_tape gives each
// nested loop its own map; a copy of the enclosing map per loop would cost
// time in the size of the enclosing scope for every loop.
class ScopedVMap {
 public:
  explicit ScopedVMap(const ScopedVMap* parent = nullptr) : parent_(parent) {}
  const ValueId* find(uint32_t k) const {
    const auto it = local_.find(k);
    if (it != local_.end()) return &it->second;
    if (erased_.count(k)) return nullptr;
    return parent_ ? parent_->find(k) : nullptr;
  }
  bool count(uint32_t k) const { return find(k) != nullptr; }
  ValueId at(uint32_t k) const {
    const ValueId* v = find(k);
    if (!v) throw std::out_of_range("ScopedVMap::at");
    return *v;
  }
  ValueId& operator[](uint32_t k) {
    erased_.erase(k);
    return local_[k];
  }
  void erase(uint32_t k) {
    local_.erase(k);
    if (parent_ && parent_->count(k)) erased_.insert(k);
  }
  // Restores the entries of the enclosing scopes that erase() hid.
  void unhide() { erased_.clear(); }

 private:
  const ScopedVMap* parent_;
  std::unordered_map<uint32_t, ValueId> local_;
  std::unordered_set<uint32_t> erased_;
};

}  // namespace

int pass_remat_tape(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size() ||
      m.functions[fn_idx].role != FunctionRole::FwdBwd)
    return 0;

  const RegionId fn_body = m.functions[fn_idx].body;
  const vector<uint8_t> aliased = aliased_storage_values(m);

  // Collect definition sites and value use counts across fn_idx.
  vector<OpId> def_op(m.types.size());
  vector<RegionId> def_region(m.types.size());
  vector<uint32_t> def_pos(m.types.size(), 0);
  vector<uint8_t> is_arg(m.types.size(), 0);
  vector<uint32_t> uses(m.types.size(), 0);
  for (ValueId p : m.functions[fn_idx].params) {
    def_region[p.v] = fn_body;
    is_arg[p.v] = 1;
  }
  for (ValueId res : m.functions[fn_idx].results) ++uses[res.v];
  std::function<void(RegionId)> scan = [&](RegionId r) {
    for (ValueId a : m.region(r).args) {
      def_region[a.v] = r;
      is_arg[a.v] = 1;
    }
    const auto& ops = m.region(r).ops;
    for (uint32_t pos = 0; pos < ops.size(); ++pos) {
      const OpId oi = ops[pos];
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) ++uses[m.in(op, k).v];
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId y = m.out(op, k);
        def_op[y.v] = oi;
        def_region[y.v] = r;
        def_pos[y.v] = pos;
      }
      for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
    }
  };
  scan(fn_body);

  auto region_pushes_f64 = [&](RegionId root) {
    bool found = false;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        if (found) return;
        const Op op = m.op(oi);
        if (op.kind == OpKind::TapePushF64 ||
            (op.kind == OpKind::Insert && (op.law & kInsertSaveOld))) {
          found = true;
          return;
        }
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(root);
    return found;
  };
  // A forward For that runs its own reverse, trip by trip, so its body
  // pushes nothing for a later reverse loop. (A loop that does push may
  // still hold adjoint ops, such as a reduction loop's cells.)
  auto is_fused_for = [&](OpId oi) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::For || (op.law & kForReverse)) return false;
    for (OpId sub : m.region(op.region_id(0)).ops)
      if (m.op(sub).kind == OpKind::TapePushF64) return false;
    bool has_adj = false;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId sub : m.region(r).ops) {
        if (has_adj) return;
        const Op sop = m.op(sub);
        if (sop.kind == OpKind::AdjZero || sop.kind == OpKind::AdjRead ||
            sop.kind == OpKind::AdjAccum ||
            (sop.kind == OpKind::CallKernel &&
             is_backward_kernel_call(sop.sub))) {
          has_adj = true;
          return;
        }
        for (int k = 0; k < sop.n_regions; ++k) walk(sop.region_id(k));
      }
    };
    walk(op.region_id(0));
    return has_adj;
  };

  auto remat_alu_op = [&](const Op& op, const ScopedVMap& outer) {
    if (op.n_out != 1 || op.n_regions != 0 || (op.flags & kEffect))
      return false;
    const ValueId y = m.out(op, 0);
    if (y.v < aliased.size() && aliased[y.v]) return false;
    switch (op.kind) {
      case OpKind::Const:
        return true;
      case OpKind::Unary:
        switch ((UnaryOp)op.sub) {
          case UnaryOp::Neg:
          case UnaryOp::Fabs:
          case UnaryOp::Square:
          case UnaryOp::Not:
            return !(op.flags & kMayThrow);
          default:
            return false;
        }
      case OpKind::Binary:
        switch ((BinaryOp)op.sub) {
          case BinaryOp::Add:
          case BinaryOp::Sub:
          case BinaryOp::Mul:
          case BinaryOp::IAdd:
          case BinaryOp::ISub:
          case BinaryOp::IMul:
          case BinaryOp::Fmax:
          case BinaryOp::Fmin:
            return !(op.flags & kMayThrow);
          default:
            return false;
        }
      case OpKind::Ternary:
        return op.sub == (uint16_t)TernaryOp::Fma && !(op.flags & kMayThrow);
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Concat:
        return !(op.flags & kMayThrow);
      case OpKind::Cast:
        return (op.sub == (uint16_t)CastOp::ToF64 ||
                op.sub == (uint16_t)CastOp::ToI1) &&
               !(op.flags & kMayThrow);
      case OpKind::Extract:
      case OpKind::Gather: {
        if (op.n_in < 2) return false;
        const ValueId base = m.in(op, 0);
        if (base.v < aliased.size() && aliased[base.v]) return false;
        if (!outer.count(base.v) || base.v >= def_op.size() ||
            !def_op[base.v].valid())
          return false;
        const OpKind bk = m.op(def_op[base.v]).kind;
        return bk == OpKind::Const || bk == OpKind::Arg;
      }
      case OpKind::Arg:
      case OpKind::Copy:
      case OpKind::Insert:
      case OpKind::ScatterAdd:
      case OpKind::Reduce:
      case OpKind::DotRun:
      case OpKind::CallKernel:
      case OpKind::Rng:
      case OpKind::TargetAdd:
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::For:
      case OpKind::While:
      case OpKind::If:
      case OpKind::Yield:
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapeReadF64:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadTrip:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapeReadBit:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
      case OpKind::AdjAccum:
      case OpKind::CheckIndex:
      case OpKind::CustomVjp:
      case OpKind::Count_:
        return false;
    }
    return false;
  };

  auto remap_region = [&](RegionId root, const Remap& rm) {
    if (rm.empty()) return;
    walk_region(m, root, [&](OpId oi, RegionId) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        if (is_cell_operand(op, k)) continue;
        ValueId& v = m.operands[op.first_in + (uint32_t)k];
        v = rm.get(v);
      }
    });
  };

  int total_dropped = 0;

  using VMap = ScopedVMap;

  auto optimize_pair = [&](RegionId fwd_body, RegionId rev_body,
                           const VMap& outer_map) -> VMap {
    VMap child_map(&outer_map);
    const auto& fops = m.region(fwd_body).ops;
    const auto& rops = m.region(rev_body).ops;
    if (fops.size() < 2 || rops.size() < 2) return child_map;
    if (m.op(fops.back()).kind != OpKind::Yield) return child_map;
    const OpId push_id = fops[fops.size() - 2];
    const OpId pop_id = rops[0];
    const Op push_op = m.op(push_id);
    const Op pop_op = m.op(pop_id);
    if (push_op.kind != OpKind::TapePushF64 ||
        pop_op.kind != OpKind::TapePopF64)
      return child_map;
    // Reject any direct extra TapePushF64 in fwd_body.
    for (size_t i = 0; i + 2 < fops.size(); ++i)
      if (m.op(fops[i]).kind == OpKind::TapePushF64) return child_map;
    // Reject a save_old_ rebuild pop (1 output fed into immediately following
    // Insert as its value operand).
    if (pop_op.n_out == 1 && rops.size() >= 2) {
      const Op next = m.op(rops[1]);
      if (next.kind == OpKind::Insert && next.n_in >= 3 &&
          m.in(next, next.n_in - 1) == m.out(pop_op, 0))
        return child_map;
    }
    if (push_op.n_in == 0 || push_op.n_in != pop_op.n_out) return child_map;
    const int n = push_op.n_in;
    vector<ValueId> fvals(n), pvals(n);
    for (int j = 0; j < n; ++j) {
      fvals[j] = m.in(push_op, j);
      pvals[j] = m.out(pop_op, j);
      const Type& ft = m.type(fvals[j]);
      const Type& pt = m.type(pvals[j]);
      if (ft.elem != pt.elem || ft.size() != pt.size()) return child_map;
    }

    // Step 4b: dead-tape pruning (0-use TapePopF64 outputs after CSE/DCE).
    vector<uint8_t> drop(n, 0);
    for (int j = 0; j < n; ++j) {
      if (pvals[j].v < uses.size() && uses[pvals[j].v] == 0) drop[j] = 1;
    }

    // Build availability map for reverse body: outer values + kept slots.
    VMap avail(&outer_map);
    for (int j = 0; j < n; ++j) {
      if (!drop[j]) avail[fvals[j].v] = pvals[j];
    }

    // Step 4c: cost-based ALU rematerialization in topological def order.
    vector<int> order;
    for (int j = 0; j < n; ++j)
      if (!drop[j]) order.push_back(j);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const uint32_t pa = fvals[a].v < def_pos.size() ? def_pos[fvals[a].v] : 0;
      const uint32_t pb = fvals[b].v < def_pos.size() ? def_pos[fvals[b].v] : 0;
      return pa < pb || (pa == pb && a < b);
    });

    Remap rm;
    vector<OpId> cloned_ops;
    constexpr size_t kMaxRematClosure = 4;

    for (int j : order) {
      const ValueId fv = fvals[j];
      const ValueId pv = pvals[j];
      // Case 1: fv is already available in outer scope (e.g. hoisted by LICM)
      // or duplicated by an earlier slot!
      if (!(fv.v < aliased.size() && aliased[fv.v]) && outer_map.count(fv.v)) {
        rm.set(pv, outer_map.at(fv.v));
        drop[j] = 1;
        avail[fv.v] = outer_map.at(fv.v);
        continue;
      }
      const ValueId* prev = avail.find(fv.v);
      if (prev && *prev != pv) {
        rm.set(pv, *prev);
        drop[j] = 1;
        continue;
      }

      // Temporarily remove fv -> pv so collect() must build fv from other
      // already-available operands without self-reference.
      avail.erase(fv.v);

      const int64_t saved_words = m.type(fv).size();
      vector<OpId> closure;
      std::unordered_set<uint32_t> visited;
      std::function<bool(ValueId)> collect = [&](ValueId v) -> bool {
        if (avail.count(v.v) || visited.count(v.v)) return true;
        if (v.v >= def_op.size() || !def_op[v.v].valid() ||
            def_region[v.v] != fwd_body || is_arg[v.v])
          return false;
        if (closure.size() >= kMaxRematClosure) return false;
        const OpId doi = def_op[v.v];
        const Op dop = m.op(doi);
        if (!remat_alu_op(dop, outer_map)) return false;
        if (m.type(v).size() > saved_words) return false;
        for (int k = 0; k < dop.n_in; ++k) {
          const ValueId inp = m.in(dop, k);
          if (inp.v < aliased.size() && aliased[inp.v]) return false;
          if (!collect(inp)) return false;
        }
        if (closure.size() >= kMaxRematClosure) return false;
        visited.insert(v.v);
        closure.push_back(doi);
        return true;
      };

      if (saved_words > 0 && collect(fv) && !closure.empty()) {
        for (OpId doi : closure) {
          const Op dop = m.op(doi);
          const ValueId orig_out = m.out(dop, 0);
          if (avail.count(orig_out.v)) continue;
          Type t = m.type(orig_out);
          t.flags = 0;
          const ValueId ny{(uint32_t)m.types.size()};
          m.types.push_back(t);
          Op clone = dop;
          clone.first_in = (uint32_t)m.operands.size();
          for (int k = 0; k < dop.n_in; ++k)
            m.operands.push_back(avail.at(m.in(dop, k).v));
          clone.first_out = (uint32_t)m.operands.size();
          m.operands.push_back(ny);
          const OpId new_id = m.add_op(clone);
          cloned_ops.push_back(new_id);
          avail[orig_out.v] = ny;
        }
        const ValueId remat_v = avail.at(fv.v);
        rm.set(pv, remat_v);
        drop[j] = 1;
      } else {
        avail[fv.v] = pv;
      }
    }

    int dropped_here = 0;
    vector<ValueId> kept_in, kept_out;
    for (int j = 0; j < n; ++j) {
      if (drop[j]) {
        ++dropped_here;
      } else {
        kept_in.push_back(fvals[j]);
        kept_out.push_back(pvals[j]);
      }
    }
    if (dropped_here > 0) {
      total_dropped += dropped_here;
      if (kept_in.empty()) {
        auto& fvec = m.region(fwd_body).ops;
        fvec.erase(fvec.begin() + (ptrdiff_t)(fvec.size() - 2));
        auto& rvec = m.region(rev_body).ops;
        rvec.erase(rvec.begin());
        if (!cloned_ops.empty())
          rvec.insert(rvec.begin(), cloned_ops.begin(), cloned_ops.end());
      } else {
        Op new_push = m.op(push_id);
        new_push.first_in = (uint32_t)m.operands.size();
        new_push.n_in = (uint16_t)kept_in.size();
        m.operands.insert(m.operands.end(), kept_in.begin(), kept_in.end());
        m.replace_op(push_id, new_push);

        Op new_pop = m.op(pop_id);
        new_pop.first_out = (uint32_t)m.operands.size();
        new_pop.n_out = (uint16_t)kept_out.size();
        m.operands.insert(m.operands.end(), kept_out.begin(), kept_out.end());
        m.replace_op(pop_id, new_pop);

        if (!cloned_ops.empty()) {
          auto& rvec = m.region(rev_body).ops;
          rvec.insert(rvec.begin() + 1, cloned_ops.begin(), cloned_ops.end());
        }
      }
      remap_region(rev_body, rm);
    }

    // Export all values that now live in rev_body's scope to nested pairs:
    // the outer map and avail's own entries, whatever avail erased.
    avail.unhide();
    return avail;
  };

  std::function<void(RegionId, RegionId, const VMap&)> pair_regions =
      [&](RegionId fwd_r, RegionId rev_r, const VMap& outer_map) {
        const vector<OpId> fops = m.region(fwd_r).ops;
        const vector<OpId> rops = m.region(rev_r).ops;
        const bool same = (fwd_r == rev_r);

        // If fwd_r has a While loop, skip pairing loops at this level (While
        // emits a reverse For(kForReverse) that could shift pairing indices).
        bool has_while = false;
        for (OpId oi : fops)
          if (m.op(oi).kind == OpKind::While) has_while = true;

        VMap prefix(&outer_map);
        if (same) {
          for (ValueId a : m.region(fwd_r).args)
            if (!(a.v < aliased.size() && aliased[a.v])) prefix[a.v] = a;
        }

        // First recurse into any fused For loops in fwd_r (when same).
        if (same) {
          VMap cur(&prefix);
          for (OpId oi : fops) {
            const Op op = m.op(oi);
            if (is_fused_for(oi)) {
              const RegionId fb = op.region_id(0);
              pair_regions(fb, fb, cur);
            }
            for (int k = 0; k < op.n_out; ++k) {
              const ValueId y = m.out(op, k);
              if (!(y.v < aliased.size() && aliased[y.v])) cur[y.v] = y;
            }
          }
        }

        if (has_while) return;

        auto region_pops_f64 = [&](RegionId root) {
          bool found = false;
          std::function<void(RegionId)> walk = [&](RegionId r) {
            for (OpId oi : m.region(r).ops) {
              if (found) return;
              const Op op = m.op(oi);
              if (op.kind == OpKind::TapePopF64) {
                found = true;
                return;
              }
              for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
            }
          };
          walk(root);
          return found;
        };

        // Each loop's map is the prefix and, when `same`, the outputs of the
        // ops before it. One map grows to each loop in turn: nothing below
        // changes the outputs of the ops of fwd_r.
        vector<std::pair<OpId, size_t>> fwd_loops;
        for (size_t pos = 0; pos < fops.size(); ++pos) {
          const OpId oi = fops[pos];
          const Op op = m.op(oi);
          if (op.kind == OpKind::For && !(op.law & kForReverse) &&
              !is_fused_for(oi) && region_pushes_f64(op.region_id(0)))
            fwd_loops.push_back({oi, pos});
        }
        VMap cur(&prefix);
        size_t cur_pos = 0;
        const auto advance_to = [&](size_t pos) {
          for (; same && cur_pos < pos; ++cur_pos) {
            const Op op = m.op(fops[cur_pos]);
            for (int k = 0; k < op.n_out; ++k) {
              const ValueId y = m.out(op, k);
              if (!(y.v < aliased.size() && aliased[y.v])) cur[y.v] = y;
            }
          }
        };
        vector<OpId> rev_loops;
        for (OpId oi : rops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::For && (op.law & kForReverse) &&
              region_pops_f64(op.region_id(0))) {
            rev_loops.push_back(oi);
          }
        }
        if (fwd_loops.size() == rev_loops.size()) {
          for (size_t i = 0; i < fwd_loops.size(); ++i) {
            const OpId foi = fwd_loops[i].first;
            const OpId roi = rev_loops[rev_loops.size() - 1 - i];
            const RegionId fb = m.op(foi).region_id(0);
            const RegionId rb = m.op(roi).region_id(0);
            advance_to(fwd_loops[i].second);
            const VMap child_map = optimize_pair(fb, rb, cur);
            pair_regions(fb, rb, child_map);
          }
        }

        // Pair If branches inside paired non-fused loops (fwd_r != rev_r):
        // forward Ifs with tape pushes in either branch match reverse Ifs with
        // tape pops in exact reverse order.
        if (!same) {
          vector<OpId> fwd_ifs, rev_ifs;
          for (OpId oi : fops) {
            const Op op = m.op(oi);
            if (op.kind == OpKind::If && (region_pushes_f64(op.region_id(0)) ||
                                          region_pushes_f64(op.region_id(1))))
              fwd_ifs.push_back(oi);
          }
          for (OpId oi : rops) {
            const Op op = m.op(oi);
            if (op.kind == OpKind::If && (region_pops_f64(op.region_id(0)) ||
                                          region_pops_f64(op.region_id(1))))
              rev_ifs.push_back(oi);
          }
          if (fwd_ifs.size() == rev_ifs.size()) {
            for (size_t i = 0; i < fwd_ifs.size(); ++i) {
              const Op fop = m.op(fwd_ifs[i]);
              const Op rop = m.op(rev_ifs[rev_ifs.size() - 1 - i]);
              for (int br = 0; br < 2; ++br) {
                const RegionId fb = fop.region_id(br);
                const RegionId rb = rop.region_id(br);
                const VMap br_map = optimize_pair(fb, rb, outer_map);
                pair_regions(fb, rb, br_map);
              }
            }
          }
        }
      };

  VMap init_map;
  for (ValueId p : m.functions[fn_idx].params) init_map[p.v] = p;
  pair_regions(fn_body, fn_body, init_map);

  if (total_dropped > 0) {
    Function& fn = m.functions[fn_idx];
    if (fn.val_to_adj_cell.size() < m.types.size())
      fn.val_to_adj_cell.resize(m.types.size(), kNone);
    if (!m.storage_of.empty()) {
      for (size_t v = m.storage_of.size(); v < m.types.size(); ++v)
        m.storage_of.push_back((uint32_t)v);
    }
    dead_code(m, fn_idx);
    assert_function_valid(m, FuncId{fn_idx}, IrStage::PostAD, "remat_tape");
  }
  return total_dropped;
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

namespace {

// A Unary op on at least this many elements runs as its vector kernel.
constexpr int64_t kUnaryKernelMinLen = 16;
// A loop of up to this many trips may evaluate its index values for every
// trip while it is vectorized.
constexpr int64_t kKnownLanesMax = int64_t{1} << 16;

// The vector kernel that computes a Unary op with the op's own bits, value
// and pullback (unary_value and unary_pullback in stanlir_interp.cpp), and
// the primal values that its backward reads (KernelSite::primal_read_mask:
// bit 0 the input, bit 6 the output). The kernels of Exp and Tanh call the
// same libm function for each element in both directions, Sqrt and Square
// are exact, and OP_LOG1M calls stan::math::log1m for each element, which
// throws as the Unary op does. OP_LOGV is Eigen's packet log, a last bit
// off libm on about 8% of arguments, where libm is nearly always the closer
// of the two. Default and Fast take it all the same: libm's log made ldaK2
// and ldaK5 13 to 15% slower and moved no stored true value closer.
// OP_INV_LOGIT and OP_LOGIT take their kUnaryScalarExact variants, which
// compute the Unary op's value and pullback. A table row (UnaryOp::Table,
// the opcode in aux) takes its own kernel, which the same
// STANLI_SCALAR_UNARY_LIST row generates.
struct UnaryKernel {
  uint16_t opcode;
  uint8_t reads;
  bool may_throw;
  uint8_t variant = 0;
};

bool unary_kernel(const Op& op, UnaryKernel* k) {
  constexpr uint8_t kIn = 0x01, kOut = 0x40;
  if ((UnaryOp)op.sub == UnaryOp::Table) {
    if (!is_table_unary(op.aux)) return false;
    *k = {(uint16_t)op.aux, kIn | kOut, false};
    return true;
  }
  if (op.aux != 0) return false;
  switch ((UnaryOp)op.sub) {
    case UnaryOp::Exp:
      *k = {OP_EXPV, kOut, false};
      return true;
    case UnaryOp::Tanh:
      *k = {OP_TANHV, kIn, false};
      return true;
    case UnaryOp::Sqrt:
      *k = {OP_SQRT, kOut, false};
      return true;
    case UnaryOp::Square:
      *k = {OP_SQUARE, kIn, false};
      return true;
    case UnaryOp::Log1m:
      *k = {OP_LOG1M, kIn, true};
      return true;
    case UnaryOp::InvLogit:
      *k = {OP_INV_LOGIT, kIn | kOut, false, kUnaryScalarExact};
      return true;
    case UnaryOp::Logit:
      *k = {OP_LOGIT, kIn, false, kUnaryScalarExact};
      return true;
    case UnaryOp::Log:
      *k = {OP_LOGV, kIn, false};
      return true;
    default:
      return false;
  }
}

// The STANLI_JIT_SPECIAL_* id of a Binary or Ternary special, or -1.
int special_id(const Op& op) {
  if (op.kind == OpKind::Ternary)
    return (TernaryOp)op.sub == TernaryOp::LogMix ? STANLI_JIT_SPECIAL_LOG_MIX
                                                  : -1;
  if (op.kind != OpKind::Binary) return -1;
  switch ((BinaryOp)op.sub) {
    case BinaryOp::LogSumExp:
      return STANLI_JIT_SPECIAL_LOG_SUM_EXP;
    case BinaryOp::LogDiffExp:
      return STANLI_JIT_SPECIAL_LOG_DIFF_EXP;
    case BinaryOp::MultiplyLog:
      return STANLI_JIT_SPECIAL_MULTIPLY_LOG;
    default:
      return -1;
  }
}

// Rewrites each Unary op on kUnaryKernelMinLen or more real elements that
// unary_kernel maps into a call of the vector kernel, and each such Binary or
// Ternary special (special_id) into one OP_SPECIAL_ELEMENTWISE call, which
// keeps the op's operands and results. A Callback function keeps its ops:
// the exact callback runner takes no kernel calls (exact_direct_callback).
int vectorize_unary(Module& m, uint32_t fn_idx) {
  if (m.functions[fn_idx].role == FunctionRole::Callback) return 0;
  vector<OpId> ops;
  walk_region(m, m.functions[fn_idx].body,
              [&](OpId oi, RegionId) { ops.push_back(oi); });
  int n = 0;
  for (OpId oi : ops) {
    const Op op = m.op(oi);
    if (op.n_out != 1) continue;
    const ValueId y = m.out(op, 0);
    if (!f64(m, y) || len(m, y) < kUnaryKernelMinLen) continue;
    KernelSite s;
    const int id = special_id(op);
    if (op.kind == OpKind::Unary && op.n_in == 1) {
      const ValueId x = m.in(op, 0);
      UnaryKernel k;
      if (!f64(m, x) || len(m, x) != len(m, y) || !unary_kernel(op, &k))
        continue;
      if (!bind_kernel_site(k.opcode, k.variant, {len(m, x)}, len(m, y), {},
                            nullptr, &s))
        continue;
      s.may_throw = k.may_throw || (op.flags & kMayThrow);
      s.primal_read_mask = k.reads;
      s.adjoint_mask = 0x01;
    } else if (id >= 0 && op.n_in == (op.kind == OpKind::Ternary ? 3 : 2)) {
      vector<int64_t> lens;
      bool ok = true;
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId x = m.in(op, k);
        ok = ok && f64(m, x) && (len(m, x) == 1 || len(m, x) == len(m, y));
        // The kernel would add both partials of a value that two operands
        // share to one cell in its own order; the op adds them otherwise.
        for (int j = 0; j < k; ++j) ok = ok && m.in(op, j) != x;
        lens.push_back(len(m, x));
      }
      if (!ok || !bind_kernel_site(OP_SPECIAL_ELEMENTWISE, 0, lens, len(m, y),
                                   {id}, nullptr, &s))
        continue;
      s.may_throw = (op.flags & kMayThrow) != 0;
      s.primal_read_mask = (uint8_t)(((1u << op.n_in) - 1u) | 0x40u);
      s.adjoint_mask = (uint8_t)((1u << op.n_in) - 1u);
    } else {
      continue;
    }
    m.sites.push_back(std::move(s));
    Op w = op;
    w.kind = OpKind::CallKernel;
    w.sub = (uint16_t)KernelCall::Forward;
    w.aux = (uint32_t)m.sites.size() - 1;
    w.law = 0;
    if (m.sites.back().may_throw) w.flags |= kMayThrow;
    m.replace_op(oi, w);
    ++n;
  }
  return n;
}

// Whether density `opcode` accepts every finite value of its argument `k`:
// that argument's only check is Stan Math's check_not_nan or check_finite
// (the random variable and the location of normal_lpdf, cauchy_lpdf and
// student_t_lpdf; density_fused.cpp). Whether such a call throws then does
// not depend on the finite values that it reads there.
bool accepts_any_finite(uint16_t opcode, int k) {
  switch (opcode) {
    case OP_NORMAL_LPDF:
    case OP_CAUCHY_LPDF:
      return k == 0 || k == 1;
    case OP_STUDENT_T_LPDF:
      return k == 0 || k == 2;
    case OP_BERNOULLI_LOGIT_LPMF:
    case OP_POISSON_LOG_LPMF:
      return k == 0;
    default:
      return false;
  }
}

// The elements of `v` when they are constants or the module's data.
const double* data_values(const Module& m, const FnInfo& I, ValueId v) {
  if (const double* p = const_data(m, I, v)) return p;
  const OpId d = I.def(v);
  if (!d.valid()) return nullptr;
  const Op dop = m.op(d);
  if (dop.kind != OpKind::Arg ||
      (int64_t)dop.aux + len(m, v) > (int64_t)m.data_pool.size())
    return nullptr;
  return m.data_pool.data() + dop.aux;
}

bool all_finite(const double* p, int64_t n) {
  for (int64_t k = 0; k < n; ++k)
    if (!std::isfinite(p[k])) return false;
  return true;
}

// A carried container that a loop body writes with C interleaved Inserts
// (vectorize_loops), and the C chains of ops that compute what they store:
// groups[g].ops[j] is chain j's op at position g, operands before readers.
struct ChainGroup {
  vector<OpId> ops;
};
struct Interleave {
  int slot = -1;
  int64_t c = 0;
  vector<ChainGroup> groups;
  ValueId root;  // chain 0's stored value
};

// Whether carried slot `slot` of the For loop whose body is `body` (region
// `body_r`, index `iv` from `lo`, `trip` trips) is written as an
// interleaved store: a chain of C >= 2 single-element Inserts from the
// carried argument to the Yield, the j-th in body order at flat element
// C * (iv - lo) + j of a container of C * trip elements, each of a value
// that one of C isomorphic chains of ops computes. Chains match position
// by position: the same kind, sub, law, flags and kernel, each op read
// only by its chain, and at each operand either one value that every
// chain reads or values that match in turn. An Extract's index operands
// may differ; vectorize_loops needs them known on every trip. Adds the
// chains' ops and the Inserts to `chain_ops`.
bool interleave_chains(const Module& m, const FnInfo& I, const Region& body,
                       RegionId body_r, OpId yield_op, int slot, ValueId iv,
                       int64_t lo, int64_t trip, Interleave* out,
                       std::unordered_set<uint32_t>* chain_ops) {
  const ValueId arg = body.args[(size_t)slot + 1];
  ValueId cur = m.in(m.op(yield_op), slot);
  vector<OpId> inserts;
  for (;;) {
    const OpId d = I.def(cur);
    if (!d.valid() || I.op_region[d.v] != body_r) break;
    const Op dop = m.op(d);
    if (dop.kind != OpKind::Insert) break;
    if (!inserts.empty() && I.n_uses(cur) != 1) return false;
    inserts.push_back(d);
    cur = m.in(dop, 0);
  }
  if (cur != arg || inserts.size() < 2) return false;
  std::reverse(inserts.begin(), inserts.end());
  const int64_t c = (int64_t)inserts.size();
  const Type& t = m.type(arg);
  if (t.size() != c * trip) return false;
  vector<ValueId> roots;
  for (size_t j = 0; j < inserts.size(); ++j) {
    const Op op = m.op(inserts[j]);
    Affine a;
    if (!single_element_insert(m, op) ||
        !flat_index_affine(m, I, op, 1, op.n_in - 2, t, &a) || a.iv != iv.v ||
        a.coef != c || a.off != (int64_t)j - c * lo)
      return false;
    const ValueId v = m.in(op, op.n_in - 1);
    if (len(m, v) != 1 || m.type(v).elem != t.elem) return false;
    roots.push_back(v);
  }
  std::unordered_set<uint32_t> seen;
  vector<ChainGroup> groups;
  std::function<bool(const vector<ValueId>&)> match =
      [&](const vector<ValueId>& vs) {
        vector<OpId> ops;
        for (ValueId v : vs) {
          const OpId d = I.def(v);
          if (!d.valid() || I.op_region[d.v] != body_r || I.n_uses(v) != 1)
            return false;
          const Op dop = m.op(d);
          if (dop.n_out != 1 || dop.n_regions || !seen.insert(d.v).second)
            return false;
          ops.push_back(d);
        }
        const Op o0 = m.op(ops[0]);
        switch (o0.kind) {
          case OpKind::Extract:
          case OpKind::Binary:
          case OpKind::Unary:
          case OpKind::Ternary:
          case OpKind::Cmp:
          case OpKind::Select:
          case OpKind::Cast:
          case OpKind::CallKernel:
            break;
          case OpKind::Const:
          case OpKind::Arg:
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
          case OpKind::CustomVjp:
          case OpKind::Count_:
            return false;
        }
        for (OpId oi : ops) {
          const Op o = m.op(oi);
          if (o.kind != o0.kind || o.sub != o0.sub || o.law != o0.law ||
              o.flags != o0.flags || o.n_in != o0.n_in ||
              !same_shape(m.type(m.out(o, 0)), m.type(m.out(o0, 0))))
            return false;
          if (o.kind == OpKind::CallKernel) {
            const KernelSite& a = m.sites[o.aux];
            const KernelSite& b = m.sites[o0.aux];
            if (a.opcode != b.opcode || a.variant != b.variant ||
                a.idata != b.idata || a.udata != b.udata ||
                a.may_throw != b.may_throw || a.adjoint_mask != b.adjoint_mask)
              return false;
          } else if (o.aux != o0.aux) {
            return false;
          }
        }
        for (int k = 0; k < o0.n_in; ++k) {
          vector<ValueId> us;
          for (OpId oi : ops) us.push_back(m.in(m.op(oi), k));
          if (std::all_of(us.begin(), us.end(),
                          [&](ValueId u) { return u == us[0]; }))
            continue;
          if (o0.kind == OpKind::Extract && k >= 1) continue;
          if (!match(us)) return false;
        }
        groups.push_back({std::move(ops)});
        return true;
      };
  if (!match(roots)) return false;
  out->c = c;
  out->root = roots[0];
  out->groups = std::move(groups);
  chain_ops->insert(seen.begin(), seen.end());
  for (OpId ins : inserts) chain_ops->insert(ins.v);
  return true;
}

// pass_vectorize_for_interp, in `mode`. Beyond the elementwise ops whose
// operands are lanes (element i - lo of a loop-invariant container, or an
// earlier lane) or inactive loop-invariant scalars, a body may hold:
//
// - Index values known for every trip: the loop index, constants, elements
//   of constant containers, and integer arithmetic and casts of these. A
//   CheckIndex of a known value that passes on every trip goes away; one
//   that fails on some trip keeps the loop. A known value read by a lane op
//   becomes a constant.
// - An Extract of a loop-invariant container at a known index that is in
//   range on every trip: a Gather of the trips' indices, which cannot throw.
// - A call of a real-argument density (op_trait::kMergeableDensity) on lanes
//   and loop-invariant scalars: one call of its elementwise form
//   (DensityMode::elementwise), whose element i is trip i's value and
//   partials bit for bit. A TargetAdd of the lanes adds them in trip order.
// - Active loop-invariant scalars. An elementwise op reads such a scalar
//   through a Gather of it per trip, whose pullback adds the trips'
//   contributions in the loop's descending order (Default mode).
// - A real add, subtract or multiply of more than kPairwiseBlock lanes
//   becomes a call of the OP_ADD, OP_SUB or OP_MUL kernel, as lowering
//   writes such an op of whole containers. A loop-invariant scalar operand
//   then needs no Gather: its adjoint is the pairwise sum of the lanes'
//   contributions (pairwise_sum.hpp).
// - An Extract of a loop-invariant container at an index that is the same
//   on every trip reads that element once, before the loop; the ops that
//   use it take it as a loop-invariant scalar.
// - A density call whose lanes only its TargetAdd reads becomes the
//   density's vector call, which adds the terms in its own order, as
//   pass_reroll_densities' call does. Its error names the element that
//   failed, as the vector call's errors do.
//
// In a function that takes kernel calls, a trip may also compute vectors
// of a fixed width w >= 2, its row of trip * w elements in trip-major order
// (a row lane):
//
// - an elementwise op whose operands are row lanes, lanes, loop-invariant
//   scalars or loop-invariant vectors of w elements (a lane repeats w
//   times, an invariant vector once per trip, each through a Gather);
// - a Concat of such pieces, as one Gather of their concatenation;
// - a run of w elements that the trip reads at stride w from a
//   loop-invariant container of static length (an array of vectors read
//   row by row), as one run Gather of the trips' rows, or as the container
//   itself when the trips read all of it and nothing else can have added
//   to its adjoint before (see the Gather case below);
// - a call that has a rows form (rows_site): cumsum and softmax of a row
//   lane, as one grouped call, and a categorical density of a lane outcome
//   and a row lane that only the TargetAdd reads, as one call of its rows
//   form that returns each row's term, which the TargetAdd adds in trip
//   order as the loop did (when that TargetAdd is the loop's only one);
// - single-element Inserts at known positions that fill a loop-invariant
//   vector (an unrolled inner loop), as the row of the stored lanes;
// - a Reduce of a row lane (any ReduceOp, law and aux), as one call of
//   OP_REDUCE_ROWS, which reduces each row with the interpreter's
//   reduce_value.
//
// Every op of a vectorized body that may throw, except the last one in
// body order, must throw on every trip or on none: a density call whose
// lanes are finite data at arguments that it accepts whatever their finite
// value (accepts_any_finite), the other operands loop-invariant. The first
// error that a failing call raises then stays the same.
}  // namespace
namespace pass_detail {
// Whether the block engines run a log density's loop faster than its
// whole-container form: the loop carries nothing and stores nothing, so its
// lanes leave only through TargetAdd; it calls no kernel, so the vector form
// would gain no density, rows or reduce call; and every trip runs in 64-lane
// blocks (plan_block_loop) with no value or pullback called once per lane
// (block_lane_call, block_pullback_lane_call).
// Such a loop stays a loop and AD fuses its forward and backward trips, where
// the vector form writes and reads a container per op in each sweep. A
// hand-written Student-t loop of 5000 trips: 78 -> 26 us (JIT), 80 -> 42 us
// (interpreter); at 16 to 1024 trips the loop wins too. A body with pow takes
// a scalar pullback call per lane and loses to the vector form (25% at 40
// trips), as does one with a density call (2.6x for a two-normal mixture).
// Two later refusals leave a kept loop running one trip at a time, which
// the interpreter does far slower than the vector form, so the rule checks
// for them here, before AD has marked what is active, by taking every real
// value as active. AD tapes a loop instead of fusing it when the loop reads
// an active value defined in an If arm (plan_fused_loops), so every real
// value that the body reads from outside must be defined in the function's
// top region (the loop itself may sit in an If arm, such as the one that
// unswitching makes for an argument check). The block planner refuses two
// indexed adjoint writes into one container at different offsets, so no real
// container may be read at two different indices. Kept loops of these shapes,
// 5000 trips, interpreter: a real value defined in an If arm, 54 -> 246 us;
// mu[g[n]] - mu[h[n]], 81 -> 392 us (the JIT gained 9% and 24% on them).
bool loop_runs_better_in_blocks(const Module& m, uint32_t fn_idx, OpId li) {
  const Function& fn = m.functions[fn_idx];
  const Op loop = m.op(li);
  if (fn.role != FunctionRole::LogProb || loop.n_out != 0 ||
      loop.n_regions != 1 || (loop.law & kForReverse) ||
      m.region(loop, 0).args.size() != 1)
    return false;
  bool ok = true, target = false;
  walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    target = target || op.kind == OpKind::TargetAdd;
    if (op.kind == OpKind::Insert || op.kind == OpKind::CallKernel ||
        block_lane_call(op) || block_pullback_lane_call(op))
      ok = false;
  });
  if (!ok || !target) return false;
  std::unordered_set<uint32_t> body_vals;
  for (ValueId a : m.region(loop, 0).args) body_vals.insert(a.v);
  walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_out; ++k) body_vals.insert(m.out(op, k).v);
    for (int k = 0; k < op.n_regions; ++k)
      for (ValueId a : m.region(op, k).args) body_vals.insert(a.v);
  });
  // The real values that the body reads from outside, and the index at
  // which it reads each real container.
  std::unordered_set<uint32_t> outer;
  std::unordered_map<uint32_t, uint32_t> index_of;
  walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId v = m.in(op, k);
      if (f64(m, v) && !body_vals.count(v.v)) outer.insert(v.v);
    }
    if (op.kind == OpKind::Extract && op.n_in == 2 && f64(m, m.in(op, 0)) &&
        !body_vals.count(m.in(op, 0).v)) {
      const auto ins = index_of.emplace(m.in(op, 0).v, m.in(op, 1).v);
      if (!ins.second && ins.first->second != m.in(op, 1).v) ok = false;
    }
  });
  if (!ok) return false;
  if (!outer.empty()) {
    const Region& top = m.region(fn.body);
    for (ValueId p : fn.params) outer.erase(p.v);
    for (ValueId a : top.args) outer.erase(a.v);
    for (OpId oi : top.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_out && !outer.empty(); ++k)
        outer.erase(m.out(op, k).v);
      if (outer.empty()) break;
    }
    if (!outer.empty()) return false;
  }
  return plan_block_loop(m, fn, loop.first_region);
}

int vectorize_loops(Module& m, uint32_t fn_idx, PassStats* stats,
                    bool block_loops) {
  const bool kernels = m.functions[fn_idx].role != FunctionRole::Callback;
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, vector<OpId>> replace;
  Remap rm;
  int n_loops = 0;
  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    int64_t lo, hi;
    if (loop.kind != OpKind::For || !for_bounds(m, I, loop, &lo, &hi) ||
        hi < lo)
      continue;
    const int64_t trip = hi - lo + 1;
    if (trip < 2 || trip > INT_MAX) continue;
    // A loop that stays leaves nothing of the attempt in the module, whose
    // pool would otherwise keep the attempt's constants.
    const size_t n_types = m.types.size(), n_ops = m.num_ops(),
                 n_operands = m.operands.size(), n_pool = m.pool.size(),
                 n_sites = m.sites.size(), n_regions = m.regions.size();
    const auto keep_loop = [&] {
      m.types.resize(n_types);
      m.truncate_ops(n_ops);
      m.operands.resize(n_operands);
      m.pool.resize(n_pool);
      m.sites.resize(n_sites);
      m.regions.resize(n_regions);
    };
    const vector<OpId> body_ops = m.region(loop, 0).ops;
    const vector<ValueId> body_args = m.region(loop, 0).args;
    const std::optional<Op> y0 = yield_of(m, m.region(loop, 0));
    if (!y0 || body_args.size() != (size_t)loop.n_out + 1 ||
        y0->n_in != loop.n_out)
      continue;
    const OpId yield_op = body_ops.back();
    const ValueId iv = body_args[0];
    int body_target_adds = 0;
    for (OpId oi : body_ops)
      body_target_adds += m.op(oi).kind == OpKind::TargetAdd;
    // Lane values must not escape except through Inserts and the
    // TargetAdd; the index must feed indices only.
    bool escapes = false;
    for (OpId oi : body_ops) {
      if (escapes) break;
      const Op op = m.op(oi);
      for (int j = 0; !escapes && j < op.n_out; ++j)
        for (const auto& u : I.users[m.out(op, j).v])
          if (I.op_region[u.first.v] != loop.region_id(0)) escapes = true;
    }
    for (const auto& u : I.users[iv.v])
      if (I.op_region[u.first.v] != loop.region_id(0)) escapes = true;
    if (escapes || (block_loops && loop_runs_better_in_blocks(m, fn_idx, li)))
      continue;
    auto outside = [&](ValueId v) {
      const RegionId r = I.region_of(v);
      return r.valid() && !I.within(r, loop.region_id(0));
    };
    // Element i - lo of whole-container access, as a flat affine index.
    auto lane_index = [&](const Op& op, int first, int count, const Type& t) {
      Affine a;
      return t.size() == trip &&
             flat_index_affine(m, I, op, first, count, t, &a) && a.iv == iv.v &&
             a.coef == 1 && a.off == -lo;
    };
    // Index values known for every trip, as the interpreter holds them.
    std::unordered_map<uint32_t, vector<double>> known;
    const bool can_know = trip <= kKnownLanesMax;
    // The trips' values of v, or null when they are not known.
    auto known_of = [&](ValueId v) -> const vector<double>* {
      if (!can_know) return nullptr;
      const auto it = known.find(v.v);
      if (it != known.end()) return &it->second;
      vector<double> lanes;
      double x;
      if (v == iv) {
        for (int64_t k = 0; k < trip; ++k) lanes.push_back((double)(lo + k));
      } else if (outside(v) && const_scalar(m, I, v, &x)) {
        lanes.assign((size_t)trip, x);
      } else {
        return nullptr;
      }
      return &(known[v.v] = std::move(lanes));
    };
    // Each trip's value of a pure op of known operands, as the interpreter
    // computes it; false when some trip would throw or the op is not one of
    // these.
    auto evaluate = [&](const Op& op) {
      if (!can_know || op.n_out != 1 || len(m, m.out(op, 0)) != 1) return false;
      const ValueId out0 = m.out(op, 0);
      vector<double> lanes((size_t)trip);
      double x;
      switch (op.kind) {
        case OpKind::Const:
          if (!const_scalar(m, I, out0, &x)) return false;
          lanes.assign((size_t)trip, x);
          break;
        case OpKind::Cast: {
          const vector<double>* a = known_of(m.in(op, 0));
          if (!a) return false;
          for (int64_t k = 0; k < trip; ++k) {
            const double v = (*a)[(size_t)k];
            switch ((CastOp)op.sub) {
              case CastOp::ToF64:
                lanes[(size_t)k] = v;
                break;
              case CastOp::ToI32:
                if (!(v >= (double)INT_MIN && v <= (double)INT_MAX))
                  return false;
                lanes[(size_t)k] = std::trunc(v);
                break;
              default:
                return false;
            }
          }
          break;
        }
        case OpKind::Binary: {
          const BinaryOp b = (BinaryOp)op.sub;
          if (b != BinaryOp::IAdd && b != BinaryOp::ISub && b != BinaryOp::IMul)
            return false;
          const vector<double>* a = known_of(m.in(op, 0));
          const vector<double>* c = known_of(m.in(op, 1));
          if (!a || !c) return false;
          for (int64_t k = 0; k < trip; ++k) {
            const int64_t u = (int64_t)(*a)[(size_t)k];
            const int64_t w = (int64_t)(*c)[(size_t)k];
            const int64_t r = b == BinaryOp::IAdd   ? u + w
                              : b == BinaryOp::ISub ? u - w
                                                    : u * w;
            if (!fits_i32(r)) return false;
            lanes[(size_t)k] = (double)r;
          }
          break;
        }
        case OpKind::Extract: {
          // An element of a constant container.
          const ValueId c = m.in(op, 0);
          const double* p = const_data(m, I, c);
          const vector<double>* at =
              op.n_in == 2 ? known_of(m.in(op, 1)) : nullptr;
          if (!p || !at || m.type(c).rank > 1) return false;
          for (int64_t k = 0; k < trip; ++k) {
            const double j = (*at)[(size_t)k];
            if (!(j >= 0 && j < (double)len(m, c))) return false;
            lanes[(size_t)k] = p[(int64_t)j];
          }
          break;
        }
        case OpKind::Cmp: {
          const vector<double>* a = known_of(m.in(op, 0));
          const vector<double>* c = known_of(m.in(op, 1));
          if (!a || !c) return false;
          for (int64_t k = 0; k < trip; ++k) {
            const double u = (*a)[(size_t)k], w = (*c)[(size_t)k];
            bool r = false;
            switch ((CmpOp)op.sub) {
              case CmpOp::Lt:
                r = u < w;
                break;
              case CmpOp::Le:
                r = u <= w;
                break;
              case CmpOp::Gt:
                r = u > w;
                break;
              case CmpOp::Ge:
                r = u >= w;
                break;
              case CmpOp::Eq:
                r = u == w;
                break;
              case CmpOp::Ne:
                r = u != w;
                break;
              default:
                return false;
            }
            lanes[(size_t)k] = r ? 1.0 : 0.0;
          }
          break;
        }
        case OpKind::Arg:
        case OpKind::Unary:
        case OpKind::Ternary:
        case OpKind::Select:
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
          return false;
      }
      known[out0.v] = std::move(lanes);
      return true;
    };
    // Vectorize the body over `tile_len` lanes: either the whole loop
    // (dyn_base invalid, static_off == 0, tile_len == trip), a dynamic tile
    // inside a strip-mined For loop (dyn_base = tile_iv * tile_len covering
    // dyn_total = q * tile_len trips), or the static tail (dyn_base invalid,
    // static_off = q * tile_len, tile_len = r).
    auto emit_range =
        [&](int64_t tile_len, int64_t static_off, int64_t dyn_total,
            ValueId dyn_base, vector<OpId>& emitted, vector<OpId>& pre_ops,
            vector<ValueId>& slot_value, vector<Interleave>& interleaves,
            std::unordered_map<uint32_t, std::pair<ValueId, bool>>& uniform)
        -> bool {
      const bool tiled = dyn_base.valid();
      const bool full = !tiled && static_off == 0 && tile_len == trip;
      vector<OpId>& hoisted = tiled ? pre_ops : emitted;
      // The lane type: a carried container's shape, or a vector.
      Type lane = Type::vec((int32_t)tile_len);
      if (full) {
        for (int k = 0; k < loop.n_out; ++k)
          if (len(m, body_args[(size_t)k + 1]) == trip)
            lane = m.type(body_args[(size_t)k + 1]);
      }
      lane.flags = 0;
      auto lane_type = [&](Elem e, uint8_t flags) {
        Type t = lane;
        t.elem = e;
        t.flags = flags;
        return t;
      };
      std::unordered_map<uint32_t, ValueId> vec;  // lane scalar -> container
      std::unordered_map<uint32_t, ValueId> materialized;
      // Gather indices, by the index value that the trips' Extracts read.
      std::unordered_map<uint32_t, ValueId> gather_index;
      // Sliding-window kGatherRun slices waiting for OP_SUM_VEC / Reduce(Sum).
      struct SlidingGather {
        ValueId base;
        int64_t start0;
        int64_t width;
      };
      std::unordered_map<uint32_t, SlidingGather> sliding_gathers;
      int target_adds = 0, interleave_throwing = 0;
      // The ops of the body that may throw, in body order, and whether each
      // throws on every trip or on none (its lanes are finite data that it
      // accepts whatever their values).
      vector<uint8_t> throwers;
      // Lanes whose elements are all finite constants or finite data.
      std::unordered_set<uint32_t> finite_lanes;
      bool ok = true;
      // An active loop-invariant scalar that an elementwise op reads, as one
      // Gather of it per trip (Default mode). Gather's pullback adds its
      // lanes in descending order, as the loop's backward added its trips,
      // where a broadcast operand's pullback would add them ascending: a long
      // sum that cancels can round differently in the two orders.
      std::unordered_map<uint32_t, ValueId> spread;
      ValueId zero_index;
      auto spread_value = [&](ValueId w) {
        return std::any_of(spread.begin(), spread.end(),
                           [&](const auto& kv) { return kv.second.v == w.v; });
      };
      // The elementwise density calls emitted for the body, by their lanes:
      // the call's place in `emitted`, the scalar call's site and result, and
      // the operands' lengths.
      struct Density {
        size_t at;
        uint32_t site;
        ValueId out;
        vector<int64_t> lens;
      };
      std::unordered_map<uint32_t, Density> densities;
      auto operand = [&](ValueId v, ValueId* out, bool lane_op) {
        const auto it = vec.find(v.v);
        if (it != vec.end()) {
          *out = it->second;
          return true;
        }
        bool invariant = outside(v) && len(m, v) == 1;
        bool active = invariant && I.act(v);
        const auto ut = uniform.find(v.v);
        if (ut != uniform.end()) {
          v = ut->second.first;
          invariant = true;
          active = ut->second.second;
        }
        if (invariant && active && lane_op) {
          ValueId& g = spread[v.v];
          if (!g.valid()) {
            if (!zero_index.valid()) {
              const vector<double> zeros((size_t)tile_len, 0.0);
              const auto c = new_const(
                  m, Type::vec((int32_t)tile_len, Elem::I32), zeros.data());
              hoisted.push_back(c.first);
              zero_index = c.second;
            }
            Type gt = Type::vec((int32_t)tile_len, m.type(v).elem);
            gt.flags = (uint8_t)(m.type(v).flags & kStaticVar);
            g = add_value(m, gt);
            emitted.push_back(
                add_op(m, OpKind::Gather, 0, {v, zero_index}, {g}));
            if (!same_shape(gt, lane)) {
              const ValueId w = add_value(m, lane_type(gt.elem, gt.flags));
              emitted.push_back(add_op(m, OpKind::Reshape, 0, {g}, {w}));
              g = w;
            }
          }
          *out = g;
          return true;
        }
        if (invariant) {
          *out = v;  // a loop-invariant scalar broadcasts
          return true;
        }
        const vector<double>* kt = known_of(v);
        if (!kt || len(m, v) != 1) return false;
        const auto mt = materialized.find(v.v);
        if (mt != materialized.end()) {
          *out = mt->second;
          return true;
        }
        const vector<double>& lanes = *kt;
        const int64_t span_len = tiled ? dyn_total : tile_len;
        const double* span_ptr = lanes.data() + static_off;
        const bool is_uniform =
            std::all_of(span_ptr, span_ptr + span_len,
                        [&](double x) { return x == span_ptr[0]; });
        const Elem e = m.type(v).elem;
        if (is_uniform) {
          const auto c = new_const(m, Type::scalar(e), span_ptr);
          hoisted.push_back(c.first);
          *out = materialized[v.v] = c.second;
          return true;
        }
        if (tiled) {
          const auto all_c =
              new_const(m, Type::vec((int32_t)dyn_total, e), span_ptr);
          pre_ops.push_back(all_c.first);
          const ValueId g = add_value(m, lane_type(e, 0));
          emitted.push_back(add_op(m, OpKind::Gather, 0,
                                   {all_c.second, dyn_base}, {g}, 0,
                                   kGatherRun));
          if (all_finite(span_ptr, dyn_total)) finite_lanes.insert(g.v);
          *out = materialized[v.v] = g;
          return true;
        }
        const auto c = new_const(m, lane_type(e, 0), span_ptr);
        emitted.push_back(c.first);
        if (all_finite(span_ptr, tile_len)) finite_lanes.insert(c.second.v);
        *out = materialized[v.v] = c.second;
        return true;
      };
      // Row lanes (see above), by the per-trip vector.
      std::unordered_map<uint32_t, ValueId> rows;
      std::map<std::pair<uint32_t, int64_t>, ValueId> spread_rows;
      auto row_type = [&](const Type& like, int64_t w) {
        Type t = Type::vec((int32_t)(tile_len * w), like.elem);
        t.flags = (uint8_t)(like.flags & kStaticVar);
        return t;
      };
      auto emit_const = [&](const vector<double>& x, Elem e) {
        const auto c = new_const(m, Type::vec((int32_t)x.size(), e), x.data());
        hoisted.push_back(c.first);
        return c.second;
      };
      RowEmitter re{
          m, tile_len,
          [&](OpKind kind, uint16_t sub, const vector<ValueId>& ins, Type t,
              uint32_t aux, uint8_t law, uint8_t flags) {
            const ValueId y = add_value(m, t);
            emitted.push_back(add_op(m, kind, sub, ins, {y}, aux, law, flags));
            return y;
          },
          [&](const vector<int32_t>& idx) {
            return emit_const(vector<double>(idx.begin(), idx.end()),
                              Elem::I32);
          }};
      // Rows that an unrolled inner loop filled, column-major: the lanes of
      // its elements end to end, so element k of row r is at k * tile_len + r.
      // OP_REDUCE_ROWS reads them in place; any other reader takes them
      // trip-major through one Gather (trip_major).
      std::unordered_map<uint32_t, ValueId> column_rows;
      auto trip_major = [&](ValueId v) {
        const auto rt = rows.find(v.v);
        if (rt != rows.end()) return rt;
        const auto ct = column_rows.find(v.v);
        if (ct == column_rows.end()) return rt;
        const int64_t w = len(m, ct->second) / tile_len;
        return rows
            .emplace(v.v,
                     re.concat_rows(ct->second, vector<int64_t>((size_t)w, 1)))
            .first;
      };
      // v read as w elements per trip: a row lane, a lane repeated w times, a
      // loop-invariant vector of w elements once per trip, or a scalar, which
      // the op broadcasts unless it needs the `whole` rows.
      auto row_operand = [&](ValueId v, int64_t w, ValueId* out,
                             bool whole = false) {
        const auto rt = trip_major(v);
        if (rt != rows.end()) {
          *out = rt->second;
          return len(m, *out) == tile_len * w;
        }
        ValueId x = v;
        if (len(m, v) == 1) {
          if (!operand(v, &x, true)) return false;
          if (len(m, x) == 1 && !whole) {
            *out = x;
            return true;
          }
        } else if (len(m, v) != w || !outside(v)) {
          return false;
        }
        ValueId& g = spread_rows[{x.v, w}];
        if (!g.valid()) g = re.spread(x, w, len(m, v) == 1);
        *out = g;
        return true;
      };
      // A row that the trip builds element by element: Inserts at known
      // positions into a loop-invariant init, by the value of each version,
      // with the lane (or loop-invariant scalar) stored at each position.
      struct PartialRow {
        vector<ValueId> elem;
      };
      std::unordered_map<uint32_t, PartialRow> partial;
      // 1 when op computes a row lane or a rows call, 0 when it would but
      // cannot, -1 when it is not such an op.
      auto row_op = [&](const Op& op) -> int {
        if (!kernels || op.n_out != 1) return -1;
        const ValueId out0 = m.out(op, 0);
        const Type ot = m.type(out0);  // a copy: add_value grows m.types
        if (op.kind == OpKind::Insert) {
          // A row element by element (an unrolled inner loop): once every
          // position holds a lane or a loop-invariant scalar, the trips' rows
          // are one Gather of the elements' lanes in trip-major order.
          const ValueId x = m.in(op, 0);
          const auto pt = partial.find(x.v);
          const int64_t w = len(m, x);
          if (pt == partial.end() &&
              !(outside(x) && w >= 2 && f64(m, x) && ot.rank == 1))
            return -1;
          if (!single_element_insert(m, op) || op.n_in != 3 ||
              m.type(m.in(op, 2)).elem != Elem::F64)
            return 0;
          const vector<double>* at = known_of(m.in(op, 1));
          if (!at || !std::all_of(at->begin(), at->end(), [&](double j) {
                return j == (*at)[0] && j >= 0 && j < (double)w;
              }))
            return 0;
          ValueId v;
          if (!operand(m.in(op, 2), &v, true)) return 0;
          PartialRow row = pt == partial.end()
                               ? PartialRow{vector<ValueId>((size_t)w)}
                               : pt->second;
          row.elem[(size_t)(*at)[0]] = v;
          partial[out0.v] = row;
          if (!std::all_of(row.elem.begin(), row.elem.end(),
                           [](ValueId e) { return e.valid(); }))
            return 1;
          vector<ValueId> pieces;
          for (ValueId e : row.elem) {
            if (len(m, e) == 1) {
              Type bt = Type::vec((int32_t)tile_len, Elem::F64);
              bt.flags = (uint8_t)(m.type(e).flags & kStaticVar);
              const ValueId b = add_value(m, bt);
              emitted.push_back(add_op(m, OpKind::Broadcast, 0, {e}, {b}));
              e = b;
            } else if (len(m, e) != tile_len) {
              return 0;
            }
            pieces.push_back(e);
          }
          const ValueId all = add_value(m, row_type(ot, w));
          emitted.push_back(add_op(m, OpKind::Concat, 0, pieces, {all}));
          column_rows[out0.v] = all;
          return 1;
        }
        if (op.kind == OpKind::Reduce && op.n_in == 1 && len(m, out0) == 1 &&
            op.sub < (uint16_t)ReduceOp::Count_) {
          // A reduction of each trip's row: one OP_REDUCE_ROWS call, whose
          // row r is reduce_value of trip r's row, as the trip computed it.
          const int64_t w = len(m, m.in(op, 0));
          const auto ct = column_rows.find(m.in(op, 0).v);
          const bool cols = ct != column_rows.end();
          const auto rt = cols ? rows.end() : rows.find(m.in(op, 0).v);
          if (!cols && rt == rows.end()) return -1;
          const ValueId x = cols ? ct->second : rt->second;
          KernelSite rs;
          if (!bind_kernel_site(
                  OP_REDUCE_ROWS, (uint8_t)op.sub, {tile_len * w}, tile_len,
                  {(int32_t)w, (int32_t)op.law, (int32_t)op.aux,
                   cols ? 1 : (int32_t)w, cols ? (int32_t)tile_len : 1},
                  nullptr, &rs))
            return 0;
          rs.may_throw = false;
          rs.adjoint_mask = 0x1;
          m.sites.push_back(std::move(rs));
          const ValueId r = add_value(
              m, lane_type(Elem::F64, (uint8_t)(ot.flags & kStaticVar)));
          emitted.push_back(add_op(m, OpKind::CallKernel,
                                   (uint16_t)KernelCall::Forward, {x}, {r},
                                   (uint32_t)m.sites.size() - 1, 0, 0));
          vec[out0.v] = r;
          return 1;
        }
        if (op.kind == OpKind::Gather && (op.law & kGatherRun) &&
            op.n_in == 2 && !tiled) {
          // Trip k's w elements of a loop-invariant container at stride w
          // (an array of vectors read row by row): the trips' rows lie end
          // to end in it, so they are one contiguous run, which the bounds
          // below keep inside the container.
          const ValueId base = m.in(op, 0);
          const int64_t w = len(m, out0);
          Affine a;
          if (!outside(base) || !f64(m, base) || w < 2 || ot.rank != 1 ||
              !affine_of(m, I, m.in(op, 1), &a) || a.iv != iv.v || a.coef != w)
            return -1;
          // The run's start is an I32 constant and its row lane an I32-sized
          // vector: a container of static length that fits in an int32_t
          // bounds both once the run is inside it.
          if (m.type(base).size_class != SizeClass::Static ||
              len(m, base) > INT32_MAX)
            return 0;
          const int64_t start = w * (lo + static_off) + a.off;
          if (start < 0 || start + tile_len * w > len(m, base)) return 0;
          const Type rt = row_type(ot, w);
          // The container itself, when the trips read all of it, gives the
          // rows' pullbacks its adjoint to add into in place of a fresh one.
          // That has the same bits only while nothing else has added to it
          // yet: the container is data, or a function argument that only
          // this Gather reads (a value that an op defines may share its
          // adjoint cell with another value, stanlir_ad.cpp). Otherwise the
          // Gather keeps the rows' adjoints apart, and its pullback adds
          // each to the container's as the trips' Gathers did.
          const OpId bd = I.def(base);
          const bool own_adjoint =
              !I.act(base) || (I.n_uses(base) == 1 &&
                               (!bd.valid() || m.op(bd).kind == OpKind::Arg));
          if (own_adjoint && start == 0 && len(m, base) == tile_len * w &&
              same_shape(m.type(base), rt)) {
            rows[out0.v] = base;
            return 1;
          }
          const double start_d = (double)start;
          const auto sc = new_const(m, Type::scalar(Elem::I32), &start_d);
          emitted.push_back(sc.first);
          const ValueId g = add_value(m, rt);
          emitted.push_back(add_op(m, OpKind::Gather, 0, {base, sc.second}, {g},
                                   0, kGatherRun));
          rows[out0.v] = g;
          return 1;
        }
        KernelSite rs;
        if (op.kind == OpKind::CallKernel &&
            (KernelCall)op.sub == KernelCall::Forward &&
            !(op.flags & kEffect) &&
            rows_site(m.sites[op.aux], tile_len, &rs, true)) {
          const int64_t w = rs.in_len[(size_t)rs.n_in - 1] / tile_len;
          ValueId z, y;
          if (!row_operand(m.in(op, op.n_in - 1), w, &z) ||
              len(m, z) != tile_len * w)
            return 0;
          vector<ValueId> ins{z};
          // A density's rows form returns each row's term, a lane that the
          // TargetAdd adds in trip order as the loop did. A sum of the
          // terms would add them before the target does, which rounds and
          // overflows differently: with a target of 1e308, terms -1e308 and
          // -1e308 sum to -inf, but the loop's target stays finite. That
          // order holds only while the TargetAdd is the loop's only one: the
          // vectorized body adds each TargetAdd's lane whole, so a trip's
          // term would come before the earlier trips' terms of the other
          // TargetAdds (terms -1e308 and then 1e308 on each of two trips
          // keep the loop's target finite, but give -inf as two lanes).
          const bool density = rs.opcode == OP_CATEGORICAL;
          if (density) {
            // The outcomes, one per trip; the term goes only to the TargetAdd.
            if (body_target_adds != 1 || I.n_uses(out0) != 1 ||
                !operand(m.in(op, 0), &y, false))
              return 0;
            const Type yt = Type::vec((int32_t)tile_len, m.type(y).elem);
            if (!same_shape(m.type(y), yt)) {
              const ValueId w1 = add_value(m, yt);
              emitted.push_back(add_op(
                  m, len(m, y) == 1 ? OpKind::Broadcast : OpKind::Reshape, 0,
                  {y}, {w1}));
              y = w1;
            }
            ins.insert(ins.begin(), y);
            if (rs.may_throw) throwers.push_back(0);
          }
          (density ? vec : rows)[out0.v] = re.call(
              op, std::move(rs), ins,
              density ? lane_type(Elem::F64, (uint8_t)(ot.flags & kStaticVar))
                      : row_type(m.type(z), w));
          return 1;
        }
        const int64_t w = ot.rank == 1 && ot.size_class == SizeClass::Static &&
                                  ot.elem == Elem::F64 && ot.size() >= 2
                              ? ot.size()
                              : 0;
        if (!w) return -1;
        switch (op.kind) {
          case OpKind::Binary:
          case OpKind::Unary:
          case OpKind::Ternary:
          case OpKind::Cmp:
          case OpKind::Select:
          case OpKind::Cast: {
            if (op_is_pinned(op)) return 0;
            vector<ValueId> ins;
            for (int k = 0; k < op.n_in; ++k) {
              ValueId x;
              if (!row_operand(m.in(op, k), w, &x)) return 0;
              ins.push_back(x);
            }
            rows[out0.v] = re.elementwise(op, ins, row_type(ot, w));
            return 1;
          }
          case OpKind::Concat: {
            vector<ValueId> pieces;
            vector<int64_t> widths;
            for (int k = 0; k < op.n_in; ++k) {
              const ValueId u = m.in(op, k);
              ValueId x;
              if (!row_operand(u, len(m, u), &x, true) ||
                  m.type(x).elem != Elem::F64)
                return 0;
              pieces.push_back(x);
              widths.push_back(len(m, u));
            }
            rows[out0.v] = re.concat(pieces, widths, row_type(ot, w));
            return 1;
          }
          case OpKind::Const:
          case OpKind::Arg:
          case OpKind::Extract:
          case OpKind::Insert:
          case OpKind::Gather:
          case OpKind::ScatterAdd:
          case OpKind::Broadcast:
          case OpKind::Reshape:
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
            return -1;
        }
        return -1;
      };
      // Interleaved stores: a carried container of C * trip elements that
      // each trip writes with C single-element Inserts, at flat elements
      // C * (i - lo) + j for its j-th Insert in body order, of values that C
      // isomorphic chains of ops compute (interleave_chains). Each chain
      // position becomes one op over C * trip lanes in trip-major order,
      // which is the order in which the loop ran them: the elements keep
      // their bits, a failing call raises the loop's first error, and a
      // Gather's pullback adds in the loop's descending order.
      std::unordered_set<uint32_t> chain_ops;
      if (kernels && full)
        for (int k = 0; k < loop.n_out; ++k) {
          Interleave il;
          if (interleave_chains(m, I, m.region(loop, 0), loop.region_id(0),
                                yield_op, k, iv, lo, trip, &il, &chain_ops)) {
            il.slot = k;
            interleaves.push_back(std::move(il));
          }
        }
      for (OpId oi : body_ops) {
        if (!ok) break;
        if (chain_ops.count(oi.v)) continue;
        const Op op = m.op(oi);
        if (const int r = row_op(op); r >= 0) {
          ok = r == 1;
          continue;
        }
        switch (op.kind) {
          case OpKind::Yield:
            break;
          case OpKind::Const:
            // Index arithmetic, or a constant that a lane op broadcasts.
            evaluate(op);
            break;
          case OpKind::CheckIndex: {
            const vector<double>* at =
                op.n_in == 1 ? known_of(m.in(op, 0)) : nullptr;
            ok = at && std::all_of(at->begin(), at->end(), [&](double raw) {
                   return raw >= 1.0 && raw <= (double)op.aux;
                 });
            if (ok && op.n_out == 1) known[m.out(op, 0).v] = *at;
            break;
          }
          case OpKind::Binary:
          case OpKind::Unary:
          case OpKind::Ternary:
          case OpKind::Cmp:
          case OpKind::Select:
          case OpKind::Cast: {
            const ValueId out0 = m.out(op, 0);
            if (evaluate(op)) break;  // index arithmetic, known on every trip
            Affine a;
            if (m.type(out0).elem == Elem::I32 && affine_of(m, I, out0, &a))
              break;  // index arithmetic
            if (op_is_pinned(op) || len(m, out0) != 1 ||
                (op.kind == OpKind::Binary &&
                 (BinaryOp)op.sub == BinaryOp::TripCount) ||
                (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToI32)) {
              ok = false;
              break;
            }
            // A real add, subtract or multiply of more than kPairwiseBlock
            // lanes takes the elementwise kernel, as the lowering gives such
            // an op of whole containers (elementwise_binary): each lane gets
            // the bits of the native op, and a loop-invariant scalar operand
            // gets its adjoint as pairwise_sum adds the lanes, which bounds
            // the error of that sum by a multiple of log2(trip) rather than
            // trip.
            if (op.kind == OpKind::Binary && kernels &&
                tile_len > kPairwiseBlock && f64(m, out0) &&
                ((BinaryOp)op.sub == BinaryOp::Add ||
                 (BinaryOp)op.sub == BinaryOp::Sub ||
                 (BinaryOp)op.sub == BinaryOp::Mul)) {
              ValueId x, y;
              KernelSite s;
              if (operand(m.in(op, 0), &x, false) &&
                  operand(m.in(op, 1), &y, false) && f64(m, x) && f64(m, y) &&
                  (len(m, x) == tile_len || len(m, x) == 1) &&
                  (len(m, y) == tile_len || len(m, y) == 1) &&
                  (len(m, x) != 1 || len(m, y) != 1) &&
                  bind_kernel_site((BinaryOp)op.sub == BinaryOp::Add   ? OP_ADD
                                   : (BinaryOp)op.sub == BinaryOp::Sub ? OP_SUB
                                                                       : OP_MUL,
                                   0, {len(m, x), len(m, y)}, tile_len, {},
                                   nullptr, &s)) {
                s.adjoint_mask = 0x3;
                s.may_throw = false;
                m.sites.push_back(std::move(s));
                const ValueId w = add_value(
                    m, lane_type(Elem::F64,
                                 (uint8_t)(m.type(out0).flags & kStaticVar)));
                emitted.push_back(
                    add_op(m, OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                           {x, y}, {w}, (uint32_t)m.sites.size() - 1, 0, 0));
                vec[out0.v] = w;
                break;
              }
            }
            vector<ValueId> ins;
            bool any_lane = false;
            for (int k = 0; ok && k < op.n_in; ++k) {
              ValueId v;
              if (!operand(m.in(op, k), &v, true)) {
                ok = false;
                break;
              }
              // A spread scalar is not a lane: an op of loop-invariant
              // scalars alone would compute the same value on every lane.
              any_lane = any_lane || (len(m, v) != 1 && !spread_value(v));
              ins.push_back(v);
            }
            if (!ok || !any_lane) {
              ok = false;
              break;
            }
            const ValueId w = add_value(
                m, lane_type(m.type(out0).elem,
                             (uint8_t)(m.type(out0).flags & kStaticVar)));
            emitted.push_back(
                add_op(m, op.kind, op.sub, ins, {w}, op.aux, op.law, op.flags));
            vec[out0.v] = w;
            break;
          }
          case OpKind::Extract: {
            const ValueId x = m.in(op, 0), out0 = m.out(op, 0);
            if (outside(x) && lane_index(op, 1, op.n_in - 1, m.type(x))) {
              evaluate(op);  // an element of constant data may be an index
              const double* p = I.act(x) ? nullptr : data_values(m, I, x);
              const bool finite = p && all_finite(p, len(m, x));
              if (full) {
                if (same_shape(m.type(x), lane) || m.type(x).rank <= 1) {
                  vec[out0.v] = x;
                } else {
                  const ValueId w = add_value(
                      m, lane_type(m.type(x).elem,
                                   (uint8_t)(m.type(x).flags & kStaticVar)));
                  emitted.push_back(add_op(m, OpKind::Reshape, 0, {x}, {w}));
                  vec[out0.v] = w;
                }
              } else {
                ValueId run_start = dyn_base;
                if (!tiled) {
                  const double off_d = (double)static_off;
                  const auto sc = new_const(m, Type::scalar(Elem::I32), &off_d);
                  emitted.push_back(sc.first);
                  run_start = sc.second;
                }
                Type gt = Type::vec((int32_t)tile_len, m.type(x).elem);
                gt.flags = (uint8_t)(m.type(x).flags & kStaticVar);
                const ValueId g = add_value(m, gt);
                emitted.push_back(add_op(m, OpKind::Gather, 0, {x, run_start},
                                         {g}, 0, kGatherRun));
                vec[out0.v] = g;
              }
              if (finite) finite_lanes.insert(vec[out0.v].v);
              break;
            }
            // Affine contiguous run slice: flat index = iv + off with
            // 0 <= lo + off and hi + off < x.size() (supports partial slices
            // like s[12:192] and rank > 1 contiguous column slices without
            // allocating an index table).
            Affine a;
            if (outside(x) && len(m, out0) == 1 &&
                m.type(x).size_class == SizeClass::Static &&
                flat_index_affine(m, I, op, 1, op.n_in - 1, m.type(x), &a) &&
                a.iv == iv.v && a.coef == 1 && lo + a.off >= 0 &&
                hi + a.off < len(m, x)) {
              evaluate(op);  // an element of constant data may be an index
              const int64_t start0 = lo + a.off;
              ValueId run_start;
              if (tiled) {
                run_start = dyn_base;
                if (start0 != 0) {
                  const double start_d = (double)start0;
                  const auto sc =
                      new_const(m, Type::scalar(Elem::I32), &start_d);
                  pre_ops.push_back(sc.first);
                  run_start = add_value(m, Type::scalar(Elem::I32));
                  emitted.push_back(add_op(m, OpKind::Binary,
                                           (uint16_t)BinaryOp::IAdd,
                                           {dyn_base, sc.second}, {run_start}));
                }
              } else {
                const double start_d = (double)(start0 + static_off);
                const auto sc = new_const(m, Type::scalar(Elem::I32), &start_d);
                emitted.push_back(sc.first);
                run_start = sc.second;
              }
              Type gt = Type::vec((int32_t)tile_len, m.type(x).elem);
              gt.flags = (uint8_t)(m.type(x).flags & kStaticVar);
              const ValueId g = add_value(m, gt);
              emitted.push_back(add_op(m, OpKind::Gather, 0, {x, run_start},
                                       {g}, 0, kGatherRun));
              if (same_shape(gt, lane)) {
                vec[out0.v] = g;
              } else {
                const ValueId w = add_value(m, lane_type(gt.elem, gt.flags));
                emitted.push_back(add_op(m, OpKind::Reshape, 0, {g}, {w}));
                vec[out0.v] = w;
              }
              const double* p = I.act(x) ? nullptr : data_values(m, I, x);
              if (p && all_finite(p + start0, trip))
                finite_lanes.insert(vec[out0.v].v);
              break;
            }
            if (evaluate(op)) break;  // an element of a constant
            // An element at a known index of a loop-invariant container.
            const vector<double>* at =
                op.n_in == 2 ? known_of(m.in(op, 1)) : nullptr;
            const int64_t size = len(m, x);
            if (!at || !outside(x) || m.type(x).rank > 1 || len(m, out0) != 1 ||
                !std::all_of(at->begin(), at->end(), [&](double j) {
                  return j >= 0 && j < (double)size;
                })) {
              ok = false;
              break;
            }
            // One index on every trip: that element, read once. Each op that
            // reads it then takes it as a loop-invariant scalar.
            if (std::all_of(at->begin(), at->end(),
                            [&](double j) { return j == (*at)[0]; })) {
              if (!uniform.count(out0.v)) {
                const int32_t j = (int32_t)(*at)[0];
                const double jd = (double)j;
                const auto c = new_const(m, Type::scalar(Elem::I32), &jd);
                hoisted.push_back(c.first);
                Type st = Type::scalar(m.type(x).elem);
                st.flags = (uint8_t)(m.type(x).flags & kStaticVar);
                const ValueId s = add_value(m, st);
                hoisted.push_back(
                    add_op(m, OpKind::Extract, 0, {x, c.second}, {s}));
                uniform[out0.v] = {s, I.act(x)};
              }
              break;
            }
            ValueId& idx = gather_index[m.in(op, 1).v];
            if (!idx.valid()) {
              if (tiled) {
                const auto all_c = new_const(
                    m, Type::vec((int32_t)dyn_total, Elem::I32), at->data());
                pre_ops.push_back(all_c.first);
                idx = add_value(m, Type::vec((int32_t)tile_len, Elem::I32));
                emitted.push_back(add_op(m, OpKind::Gather, 0,
                                         {all_c.second, dyn_base}, {idx}, 0,
                                         kGatherRun));
              } else {
                const auto c =
                    new_const(m, Type::vec((int32_t)tile_len, Elem::I32),
                              at->data() + static_off);
                emitted.push_back(c.first);
                idx = c.second;
              }
            }
            Type gt = Type::vec((int32_t)tile_len, m.type(x).elem);
            gt.flags = (uint8_t)(m.type(x).flags & kStaticVar);
            const ValueId g = add_value(m, gt);
            emitted.push_back(add_op(m, OpKind::Gather, 0, {x, idx}, {g}));
            if (same_shape(gt, lane)) {
              vec[out0.v] = g;
            } else {
              const ValueId w = add_value(m, lane_type(gt.elem, gt.flags));
              emitted.push_back(add_op(m, OpKind::Reshape, 0, {g}, {w}));
              vec[out0.v] = w;
            }
            break;
          }
          case OpKind::Gather: {
            // Sliding-window contiguous slice: Gather(kGatherRun, base,
            // affine(iv, coef=1, off=c), W) feeding OP_SUM_VEC or Reduce(Sum).
            const ValueId out0 = op.n_out == 1 ? m.out(op, 0) : ValueId{};
            if (tiled || !kernels || !(op.law & kGatherRun) || op.n_in != 2 ||
                op.n_out != 1) {
              ok = false;
              break;
            }
            const ValueId base = m.in(op, 0), start_v = m.in(op, 1);
            const int64_t width = len(m, out0);
            Affine a;
            if (!outside(base) || !f64(m, base) ||
                m.type(base).size_class != SizeClass::Static || width < 2 ||
                !affine_of(m, I, start_v, &a) || a.iv != iv.v || a.coef != 1) {
              ok = false;
              break;
            }
            const int64_t start0 = lo + a.off;
            if (start0 < 0 || start0 + trip - 1 + width > len(m, base)) {
              ok = false;
              break;
            }
            sliding_gathers[out0.v] = SlidingGather{base, start0, width};
            break;
          }
          case OpKind::Reduce: {
            const ValueId out0 = op.n_out == 1 ? m.out(op, 0) : ValueId{};
            if (!kernels || (ReduceOp)op.sub != ReduceOp::Sum || op.n_in != 1 ||
                op.n_out != 1 || len(m, out0) != 1 || !f64(m, out0)) {
              ok = false;
              break;
            }
            const auto sg = sliding_gathers.find(m.in(op, 0).v);
            if (sg == sliding_gathers.end()) {
              ok = false;
              break;
            }
            uint8_t variant = (uint8_t)(op.law & 0x0Fu);
            vector<int32_t> idata = {(int32_t)sg->second.start0,
                                     (int32_t)sg->second.width, (int32_t)trip};
            if ((SumGrouping)(op.law & 0x0Fu) == SumGrouping::Phased)
              idata.push_back((int32_t)op.aux);
            KernelSite s;
            if (!bind_kernel_site(OP_SLIDING_SUM, variant,
                                  {len(m, sg->second.base)}, trip,
                                  std::move(idata), nullptr, &s)) {
              ok = false;
              break;
            }
            s.may_throw = false;
            s.adjoint_mask = 0x1;
            m.sites.push_back(std::move(s));
            const uint8_t sv =
                (uint8_t)((m.type(out0).flags | m.type(sg->second.base).flags) &
                          kStaticVar);
            const ValueId w = add_value(m, lane_type(Elem::F64, sv));
            emitted.push_back(add_op(
                m, OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                {sg->second.base}, {w}, (uint32_t)m.sites.size() - 1, 0, 0));
            vec[out0.v] = w;
            const double* p = I.act(sg->second.base)
                                  ? nullptr
                                  : data_values(m, I, sg->second.base);
            if (p &&
                all_finite(p + sg->second.start0, trip + sg->second.width - 1))
              finite_lanes.insert(w.v);
            break;
          }
          case OpKind::CallKernel: {
            const ValueId out0 = op.n_out == 1 ? m.out(op, 0) : ValueId{};
            const KernelSite* site =
                op.aux < m.sites.size() ? &m.sites[op.aux] : nullptr;
            if (!kernels || !site || op.n_out != 1 ||
                (KernelCall)op.sub != KernelCall::Forward || site->stateful ||
                site->dyn_lengths || (op.flags & kEffect) ||
                len(m, out0) != 1 || !f64(m, out0)) {
              ok = false;
              break;
            }
            // Sliding-window OP_SUM_VEC over a kGatherRun slice.
            if (site->opcode == OP_SUM_VEC && op.n_in == 1) {
              const auto sg = sliding_gathers.find(m.in(op, 0).v);
              if (sg == sliding_gathers.end()) {
                ok = false;
                break;
              }
              uint8_t variant = (uint8_t)(site->variant & 0x0Fu);
              vector<int32_t> idata = {(int32_t)sg->second.start0,
                                       (int32_t)sg->second.width,
                                       (int32_t)trip};
              if (!site->idata.empty()) idata.push_back(site->idata[0]);
              KernelSite s;
              if (!bind_kernel_site(OP_SLIDING_SUM, variant,
                                    {len(m, sg->second.base)}, trip,
                                    std::move(idata), nullptr, &s)) {
                ok = false;
                break;
              }
              s.may_throw = false;
              s.adjoint_mask = site->adjoint_mask;
              m.sites.push_back(std::move(s));
              const uint8_t sv = (uint8_t)((m.type(out0).flags |
                                            m.type(sg->second.base).flags) &
                                           kStaticVar);
              const ValueId w = add_value(m, lane_type(Elem::F64, sv));
              emitted.push_back(add_op(
                  m, OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                  {sg->second.base}, {w}, (uint32_t)m.sites.size() - 1, 0, 0));
              vec[out0.v] = w;
              const double* p = I.act(sg->second.base)
                                    ? nullptr
                                    : data_values(m, I, sg->second.base);
              if (p && all_finite(p + sg->second.start0,
                                  trip + sg->second.width - 1))
                finite_lanes.insert(w.v);
              break;
            }
            // A real-argument or constant-outcome integer density, as its
            // elementwise form.
            const bool is_idata_dens =
                has_op_trait(site->opcode, op_trait::kMergeableIdataDensity);
            if (!has_op_trait(site->opcode, op_trait::kMergeableAnyDensity) ||
                (!is_idata_dens && !site->idata.empty()) ||
                (is_idata_dens && site->udata != nullptr) ||
                (site->variant & DensityMode::kElementwiseBit)) {
              ok = false;
              break;
            }
            const size_t header = (size_t)outcome_idata_header(site->opcode);
            const bool grouped = site->opcode == OP_BINOMIAL_LPMF ||
                                 site->opcode == OP_BINOMIAL_LOGIT_LPMF ||
                                 site->opcode == OP_BETA_BINOMIAL_LPMF;
            vector<int32_t> idata;
            if (is_idata_dens) {
              if (grouped) {
                if (site->idata.size() != 5 || site->idata[0] != 1 ||
                    site->idata[2] != 1 || (site->idata[4] >> 2) != 0) {
                  ok = false;
                  break;
                }
                idata.reserve((size_t)(2 * tile_len + 3));
                idata.push_back((int32_t)tile_len);
                idata.insert(idata.end(), (size_t)tile_len, site->idata[1]);
                idata.push_back((int32_t)tile_len);
                idata.insert(idata.end(), (size_t)tile_len, site->idata[3]);
                idata.push_back(0);
              } else {
                if (site->idata.size() != 1 + header) {
                  ok = false;
                  break;
                }
                idata.assign((size_t)tile_len, site->idata[0]);
                idata.insert(idata.end(), site->idata.begin() + 1,
                             site->idata.end());
              }
            }
            vector<ValueId> ins;
            vector<int64_t> lens;
            bool any_lane = false;
            for (int k = 0; ok && k < op.n_in; ++k) {
              const ValueId u = m.in(op, k);
              ValueId v;
              if (header > 0 && k > 0 && outside(u) && f64(m, u) &&
                  len(m, u) >= 1) {
                // Shared cutpoints vector of an ordered density.
                v = u;
              } else if (!f64(m, u) || !operand(u, &v, false)) {
                ok = false;
                break;
              } else {
                any_lane = any_lane || len(m, v) != 1;
              }
              ins.push_back(v);
              lens.push_back(len(m, v));
            }
            KernelSite s;
            bool bound = false;
            if (ok && any_lane) {
              const uint8_t ev =
                  (uint8_t)(site->variant | DensityMode::kElementwiseBit);
              if (is_idata_dens) {
                bound = bind_kernel_site(site->opcode, ev, lens, tile_len,
                                         std::move(idata), nullptr, &s);
                if (bound) s.adjoint_mask = site->adjoint_mask;
              } else {
                bound = rebind(*site, site->opcode, ev, lens, tile_len, &s);
              }
            }
            if (!bound) {
              ok = false;
              break;
            }
            if (op.flags & kMayThrow) {
              bool uniform_throw = true;
              for (size_t k = 0; k < ins.size(); ++k)
                uniform_throw = uniform_throw &&
                                (len(m, ins[k]) == 1 ||
                                 (finite_lanes.count(ins[k].v) &&
                                  accepts_any_finite(site->opcode, (int)k)));
              throwers.push_back(uniform_throw ? 1 : 0);
            }
            s.unit_seed = false;
            m.sites.push_back(std::move(s));
            const ValueId w = add_value(
                m, lane_type(Elem::F64,
                             (uint8_t)(m.type(out0).flags & kStaticVar)));
            emitted.push_back(add_op(m, OpKind::CallKernel, op.sub, ins, {w},
                                     (uint32_t)m.sites.size() - 1, op.law,
                                     op.flags));
            vec[out0.v] = w;
            densities[w.v] = {emitted.size() - 1, op.aux, out0, lens};
            break;
          }
          case OpKind::Insert: {
            if (!full) {
              ok = false;
              break;
            }
            int slot = -1;
            for (int k = 0; k < loop.n_out; ++k)
              if (m.in(op, 0) == body_args[(size_t)k + 1]) slot = k;
            if (slot < 0 || !single_element_insert(m, op) ||
                !lane_index(op, 1, op.n_in - 2, m.type(m.in(op, 0))) ||
                m.in(m.op(yield_op), slot) != m.out(op, 0) ||
                slot_value[(size_t)slot].valid()) {
              ok = false;
              break;
            }
            const ValueId v = m.in(op, op.n_in - 1);
            const auto it = vec.find(v.v);
            if (it == vec.end() || m.type(v).elem != m.type(m.in(op, 0)).elem) {
              ok = false;
              break;
            }
            slot_value[(size_t)slot] = it->second;
            break;
          }
          case OpKind::TargetAdd: {
            const auto it = vec.find(m.in(op, 0).v);
            if (it == vec.end()) {
              ok = false;
              break;
            }
            ++target_adds;
            // A density term that only this TargetAdd reads
            // becomes the density's vector call, which adds the trips' terms
            // in its own order, as pass_reroll_densities' call does for the
            // trips of an unrolled loop.
            const auto dt = densities.find(it->second.v);
            if (dt != densities.end() && I.n_uses(dt->second.out) == 1) {
              const Density& d = dt->second;
              const Op dop = m.op(emitted[d.at]);
              const KernelSite elem_site = m.sites[dop.aux];
              const KernelSite orig_site = m.sites[d.site];
              KernelSite s;
              if (rebind(elem_site, elem_site.opcode, orig_site.variant, d.lens,
                         1, &s)) {
                s.unit_seed = orig_site.unit_seed;
                m.sites.push_back(std::move(s));
                const ValueId lp = add_value(m, m.type(d.out));
                vector<ValueId> ins;
                for (int k = 0; k < dop.n_in; ++k) ins.push_back(m.in(dop, k));
                emitted[d.at] =
                    add_op(m, OpKind::CallKernel, dop.sub, ins, {lp},
                           (uint32_t)m.sites.size() - 1, dop.law, dop.flags);
                emitted.push_back(
                    add_op(m, OpKind::TargetAdd, 0, {lp}, {}, 0, 0, op.flags));
                break;
              }
            }
            emitted.push_back(add_op(m, OpKind::TargetAdd, 0, {it->second}, {},
                                     0, 0, op.flags));
            break;
          }
          case OpKind::Arg:
          case OpKind::ScatterAdd:
          case OpKind::Broadcast:
          case OpKind::Reshape:
          case OpKind::Concat:
          case OpKind::For:
          case OpKind::While:
          case OpKind::If:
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
          case OpKind::DotRun:
          case OpKind::CustomVjp:
          case OpKind::Count_:
            ok = false;
            break;
        }
      }
      for (const Interleave& il : interleaves) {
        if (!ok) break;
        const int64_t n = il.c * trip;
        auto ltype = [&](Elem e, uint8_t flags) {
          Type t = Type::vec((int32_t)n, e);
          t.flags = (uint8_t)(flags & kStaticVar);
          return t;
        };
        auto index_const = [&](const vector<double>& x) {
          const auto c =
              new_const(m, Type::vec((int32_t)n, Elem::I32), x.data());
          emitted.push_back(c.first);
          return c.second;
        };
        std::unordered_map<uint32_t, ValueId> lv, wide;
        // A value that every chain reads: a scalar, or one of trip lanes
        // repeated C times (an active scalar that an elementwise op reads, as
        // a Gather of it per lane in Default mode, as above).
        auto shared = [&](ValueId v, bool lane_op, ValueId* w) {
          ValueId u;
          if (!operand(v, &u, false)) return false;
          if (len(m, u) == 1) {
            const auto ut = uniform.find(v.v);
            const bool active =
                ut != uniform.end() ? ut->second.second : I.act(u);
            if (!active || !lane_op) {
              *w = u;
              return true;
            }
          } else if (len(m, u) != trip) {
            return false;
          }
          ValueId& g = wide[u.v];
          if (!g.valid()) g = re.spread(u, il.c, true);
          *w = g;
          return true;
        };
        for (const ChainGroup& g : il.groups) {
          if (!ok) break;
          const Op o0 = m.op(g.ops[0]);
          const ValueId out0 = m.out(o0, 0);
          if (o0.kind == OpKind::Extract) {
            // Elements of a loop-invariant container at indices known on
            // every trip: one Gather in trip-major order.
            const ValueId x = m.in(o0, 0);
            vector<double> idx((size_t)n);
            ok = o0.n_in == 2 && outside(x) && m.type(x).rank <= 1;
            for (size_t j = 0; ok && j < g.ops.size(); ++j) {
              const vector<double>* at = known_of(m.in(m.op(g.ops[j]), 1));
              ok = at != nullptr;
              for (int64_t k = 0; ok && k < trip; ++k) {
                const double e = (*at)[(size_t)k];
                ok = e >= 0 && e < (double)len(m, x);
                idx[(size_t)(k * il.c + (int64_t)j)] = e;
              }
            }
            if (!ok) {
              ok = false;
              break;
            }
            const ValueId w =
                add_value(m, ltype(m.type(x).elem, m.type(x).flags));
            emitted.push_back(
                add_op(m, OpKind::Gather, 0, {x, index_const(idx)}, {w}));
            lv[out0.v] = w;
            continue;
          }
          const bool call = o0.kind == OpKind::CallKernel;
          if (!call &&
              (op_is_pinned(o0) ||
               (o0.kind == OpKind::Binary &&
                (BinaryOp)o0.sub == BinaryOp::TripCount) ||
               (o0.kind == OpKind::Cast && (CastOp)o0.sub == CastOp::ToI32))) {
            ok = false;
            break;
          }
          const KernelSite* site = call ? &m.sites[o0.aux] : nullptr;
          if (call &&
              (!has_op_trait(site->opcode, op_trait::kMergeableDensity) ||
               !site->idata.empty() || site->stateful || site->dyn_lengths ||
               (site->variant & DensityMode::kElementwiseBit) ||
               (o0.flags & kEffect) || !f64(m, out0))) {
            ok = false;
            break;
          }
          vector<ValueId> ins;
          vector<int64_t> lens;
          bool any_lane = false;
          for (int k = 0; ok && k < o0.n_in; ++k) {
            const ValueId u = m.in(o0, k);
            bool same = true;
            for (OpId oi : g.ops) same = same && m.in(m.op(oi), k) == u;
            ValueId w;
            if (same) {
              ok = (!call || f64(m, u)) && shared(u, !call, &w);
            } else {
              const auto it = lv.find(u.v);
              ok = it != lv.end();
              if (ok) w = it->second;
            }
            if (!ok) break;
            any_lane = any_lane || len(m, w) != 1;
            ins.push_back(w);
            lens.push_back(len(m, w));
          }
          if (!ok || !any_lane) {
            ok = false;
            break;
          }
          const ValueId w =
              add_value(m, ltype(m.type(out0).elem, m.type(out0).flags));
          if (call) {
            KernelSite s;
            if (!rebind(*site, site->opcode,
                        (uint8_t)(site->variant | DensityMode::kElementwiseBit),
                        lens, n, &s) ||
                ((o0.flags & kMayThrow) && ++interleave_throwing > 1)) {
              ok = false;
              break;
            }
            s.unit_seed = false;
            m.sites.push_back(std::move(s));
            emitted.push_back(add_op(m, OpKind::CallKernel, o0.sub, ins, {w},
                                     (uint32_t)m.sites.size() - 1, o0.law,
                                     o0.flags));
          } else {
            emitted.push_back(
                add_op(m, o0.kind, o0.sub, ins, {w}, o0.aux, o0.law, o0.flags));
          }
          lv[out0.v] = w;
        }
        if (ok) slot_value[(size_t)il.slot] = lv.at(il.root.v);
      }
      // The vectorized body runs each op that may throw over every trip
      // before the next such op, where the loop ran them trip by trip. It
      // raises the loop's first error when every such op but the last in
      // body order throws on every trip or on none: the first of those that
      // throws then fails on the first trip in both, before any later op;
      // when none does, only the last op can fail, at the same first trip.
      // Interleaved chains run after the body's other ops: one op in all.
      if (interleave_throwing)
        ok = ok && throwers.size() + (size_t)interleave_throwing <= 1;
      for (size_t k = 0; ok && k + 1 < throwers.size(); ++k) ok = throwers[k];
      if (!ok) return false;
      // Every carried value is one container written whole; each carried
      // argument is read only by its Insert.
      for (int k = 0; ok && k < loop.n_out; ++k) {
        const ValueId a = body_args[(size_t)k + 1];
        int64_t width = 1;
        for (const Interleave& il : interleaves)
          if (il.slot == k) width = il.c;
        ok = slot_value[(size_t)k].valid() && I.n_uses(a) == 1 &&
             len(m, a) == width * trip;
      }
      return ok;
    };
    // Strip-mine large TargetAdd-only vectorized loops into tiles of
    // kStripMineTile lanes inside an outer For loop (plus static tails if
    // trip is not a multiple of kStripMineTile), keeping temporaries and
    // adjoints tile-sized so they fit in L2 cache and bound peak RSS.
    constexpr int64_t kStripMineTile = 4096;
    static_assert(kStripMineTile >= 2 * kFoldMinTerms);
    bool done = false;
    if (loop.n_out == 0 && trip >= 2 * kStripMineTile) {
      const int64_t tile_n = kStripMineTile;
      int64_t q = trip / tile_n;
      const int64_t r = trip % tile_n;
      // The static tails after the q full tiles, as (length, first trip).
      // The loop's TargetAdds fold compensated (mark_target_folds), and so
      // does each tile's of at least kFoldMinTerms terms. A remainder of
      // fewer would fold uncompensated, so it joins the last full tile, and
      // the two split as tile_n + r - kFoldMinTerms and kFoldMinTerms terms.
      // That split is only for a loop with one TargetAdd. A tile adds all
      // the terms of its first TargetAdd before any of the second, so a
      // split that moves trips into another tile changes which terms come
      // first. With a = -1e308 and b = 1e308 on trips 8191 and 8192, the
      // loop gives 0, but a tail that holds both trips adds both a terms
      // first and gives -inf. A loop with more TargetAdds keeps the tiles
      // that it had before the split: tiles of tile_n trips and a tail of
      // r, where a tail of one trip joins the last full tile.
      vector<std::pair<int64_t, int64_t>> tails;
      if (body_target_adds > 1) {
        if (r == 1) {
          --q;
          tails.push_back({tile_n + 1, q * tile_n});
        } else if (r > 0) {
          tails.push_back({r, q * tile_n});
        }
      } else if (r > 0 && r < kFoldMinTerms) {
        --q;
        const int64_t head = tile_n + r - kFoldMinTerms;
        tails.push_back({head, q * tile_n});
        tails.push_back({kFoldMinTerms, q * tile_n + head});
      } else if (r > 0) {
        tails.push_back({r, q * tile_n});
      }
      vector<OpId> pre_ops, loop_ops, tail_ops;
      vector<ValueId> dummy_slots;
      vector<Interleave> dummy_il;
      std::unordered_map<uint32_t, std::pair<ValueId, bool>> shared_uniform;
      const auto emit_tails = [&] {
        for (const auto& [n, off] : tails)
          if (!emit_range(n, off, 0, ValueId{}, tail_ops, pre_ops, dummy_slots,
                          dummy_il, shared_uniform))
            return false;
        return true;
      };
      bool sm_ok = false;
      if (q == 1) {
        // Avoid emitting a trivial 1-trip For(0..0) loop (whose dynamic
        // Gather(kGatherRun, all_idx, 0) slice would otherwise be orphaned at
        // top level after trivial loop unrolling). Emit the tile and the
        // tails as direct static ranges instead.
        sm_ok = emit_range(tile_n, 0, 0, ValueId{}, pre_ops, pre_ops,
                           dummy_slots, dummy_il, shared_uniform) &&
                emit_tails();
        if (sm_ok) {
          pre_ops.insert(pre_ops.end(), tail_ops.begin(), tail_ops.end());
          replace[li.v] = std::move(pre_ops);
          ++n_loops;
          done = true;
        } else {
          keep_loop();
        }
      } else {
        const ValueId tile_iv = add_value(m, Type::scalar(Elem::I32));
        const double step_d = (double)tile_n;
        const auto c_step = new_const(m, Type::scalar(Elem::I32), &step_d);
        pre_ops.push_back(c_step.first);
        const ValueId tile_base = add_value(m, Type::scalar(Elem::I32));
        loop_ops.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                                  {tile_iv, c_step.second}, {tile_base}));
        sm_ok = emit_range(tile_n, 0, q * tile_n, tile_base, loop_ops, pre_ops,
                           dummy_slots, dummy_il, shared_uniform) &&
                emit_tails();
        if (sm_ok) {
          loop_ops.push_back(add_op(m, OpKind::Yield, 0, {}, {}));
          const RegionId body_r{(uint32_t)m.regions.size()};
          m.regions.emplace_back();
          m.region(body_r).args = {tile_iv};
          m.region(body_r).ops = std::move(loop_ops);
          const double q_lo = 0.0, q_hi = (double)(q - 1);
          const auto c_lo = new_const(m, Type::scalar(Elem::I32), &q_lo);
          const auto c_hi = new_const(m, Type::scalar(Elem::I32), &q_hi);
          pre_ops.push_back(c_lo.first);
          pre_ops.push_back(c_hi.first);
          const OpId fl =
              add_op(m, OpKind::For, 0, {c_lo.second, c_hi.second}, {});
          m.set_op_region(fl, body_r, 1);
          pre_ops.push_back(fl);
          pre_ops.insert(pre_ops.end(), tail_ops.begin(), tail_ops.end());
          replace[li.v] = std::move(pre_ops);
          ++n_loops;
          done = true;
        } else {
          keep_loop();
        }
      }
    }
    if (!done) {
      vector<OpId> emitted;
      vector<ValueId> slot_value((size_t)loop.n_out);
      vector<Interleave> interleaves;
      std::unordered_map<uint32_t, std::pair<ValueId, bool>> uniform;
      if (!emit_range(trip, 0, 0, ValueId{}, emitted, emitted, slot_value,
                      interleaves, uniform)) {
        keep_loop();
        continue;
      }
      for (int k = 0; k < loop.n_out; ++k) {
        const ValueId out = m.out(loop, k);
        const ValueId v = slot_value[(size_t)k];
        if (same_shape(m.type(v), m.type(out))) {
          rm.set(out, v);
        } else {
          emitted.push_back(add_op(m, OpKind::Reshape, 0, {v}, {out}));
        }
      }
      replace[li.v] = std::move(emitted);
      ++n_loops;
    }
  }
  if (!n_loops) return 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    for (OpId oi : m.region(r).ops) {
      const auto it = replace.find(oi.v);
      if (it == replace.end())
        ops.push_back(oi);
      else
        ops.insert(ops.end(), it->second.begin(), it->second.end());
    }
    m.region(r).ops = std::move(ops);
  }
  apply_remap(m, fn_idx, rm);
  dead_code(m, fn_idx);
  if (stats) stats->loops_vectorized += n_loops;
  return n_loops;
}
}  // namespace pass_detail
namespace {

std::set<uint32_t> inner_unroll_owners(const Module& m, uint32_t fn_idx);
int unroll_inner_loops(Module& m, uint32_t fn_idx,
                       const std::set<uint32_t>& owners, PassStats* stats);

// A chain a_k = a_{k-1} + t_k (k = 1..n) in one region,
// where each t_k is a scalar call of one density kernel that only its add
// reads, each a_k (k < n) is read only by the next add, and n is more than
// kPlainSumMax, becomes a_n = a_0 + t, with t the density's vector call
// over the n lanes. It is pass_reroll_densities' rule for the TargetAdds
// of an unrolled loop, applied to a sum that an unrolled loop accumulates
// in a local or an element (lp[s] = lp[s] + poisson_lpmf(D[t] | ...), once
// store forwarding has left the adds). The vector call adds the terms in
// its own order, as the rerolled TargetAdds do. Each argument is the value
// that every lane reads, a constant vector, or the concatenation of the
// lanes' values, whose pullback hands each lane its adjoint. The calls
// move to the last add, so no op between the first call and the last add
// may throw or have an effect: the vector call then fails exactly when
// some lane would have. Returns the number of chains rewritten.
int reroll_add_chains(Module& m, uint32_t fn_idx) {
  constexpr size_t kMaxLanes = 0xFFFF;  // Op::n_in of the Concat
  const FnInfo I = analyze(m, fn_idx);
  // The density call whose result is the scalar `t`, read only by one add.
  auto term = [&](ValueId t) -> OpId {
    const OpId d = I.def(t);
    if (!d.valid() || I.n_uses(t) != 1 || I.users[t.v].size() != 1)
      return OpId{};
    const Op c = m.op(d);
    if (c.kind != OpKind::CallKernel ||
        (KernelCall)c.sub != KernelCall::Forward || c.n_out != 1 ||
        (c.flags & kEffect) || len(m, t) != 1 || !f64(m, t))
      return OpId{};
    const KernelSite& s = m.sites[c.aux];
    if (!has_op_trait(s.opcode, op_trait::kMergeableAnyDensity) ||
        s.opcode == OP_BINOMIAL_LPMF || s.opcode == OP_BINOMIAL_LOGIT_LPMF ||
        s.opcode == OP_BETA_BINOMIAL_LPMF || s.udata || s.stateful ||
        s.dyn_lengths != 0 || DensityMode::of(s.variant).elementwise)
      return OpId{};
    const bool outcomes =
        has_op_trait(s.opcode, op_trait::kMergeableIdataDensity);
    const size_t header = (size_t)outcome_idata_header(s.opcode);
    if (s.idata.size() != (outcomes ? 1 + header : 0)) return OpId{};
    // One term per lane: a scalar argument, except the cutpoints of an
    // ordered density, which every lane of a chain must share.
    for (int k = 0; k < c.n_in; ++k)
      if (len(m, m.in(c, k)) != 1 && (header == 0 || k == 0)) return OpId{};
    return d;
  };
  auto same_call = [&](OpId a, OpId b) {
    const Op x = m.op(a), y = m.op(b);
    const KernelSite &p = m.sites[x.aux], &q = m.sites[y.aux];
    if (p.opcode != q.opcode || p.variant != q.variant || x.n_in != y.n_in ||
        p.adjoint_mask != q.adjoint_mask || p.idata.size() != q.idata.size())
      return false;
    for (size_t k = 1; k < p.idata.size(); ++k)
      if (p.idata[k] != q.idata[k]) return false;
    for (int k = 0; k < x.n_in; ++k)
      if (len(m, m.in(x, k)) != 1 && m.in(x, k) != m.in(y, k)) return false;
    return true;
  };
  struct Chain {
    RegionId region{};
    ValueId head;
    vector<OpId> adds, calls;
  };
  vector<Chain> chains;
  for (RegionId r : I.regions) {
    std::unordered_map<uint32_t, size_t> tail;  // a_k -> its chain
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::Add ||
          op.n_in != 2 || op.n_out != 1 || op_is_pinned(op))
        continue;
      const ValueId y = m.out(op, 0), x = m.in(op, 0);
      const OpId call = term(m.in(op, 1));
      if (!call.valid() || I.op_region[call.v] != r || len(m, y) != 1 ||
          len(m, x) != 1 || !f64(m, x) || !f64(m, y))
        continue;
      const auto it = tail.find(x.v);
      size_t ch;
      if (it != tail.end() && I.n_uses(x) == 1 &&
          same_call(chains[it->second].calls[0], call) &&
          chains[it->second].calls.size() < kMaxLanes) {
        ch = it->second;
        tail.erase(it);
      } else {
        ch = chains.size();
        chains.push_back(Chain{r, x, {}, {}});
      }
      chains[ch].adds.push_back(oi);
      chains[ch].calls.push_back(call);
      tail[y.v] = ch;
    }
  }
  std::unordered_map<uint32_t, vector<OpId>> before;  // a_n -> new ops
  vector<uint8_t> drop(m.num_ops(), 0);
  int n_chains = 0;
  for (const Chain& c : chains) {
    const size_t n = c.calls.size();
    if ((int64_t)n <= kPlainSumMax) continue;
    // Nothing between the first call and the last add may throw or have
    // an effect, except the chain's own calls.
    std::unordered_set<uint32_t> own;
    for (OpId call : c.calls) own.insert(call.v);
    for (OpId add : c.adds) own.insert(add.v);
    const vector<OpId>& ops = m.region(c.region).ops;
    uint32_t from = I.op_pos[c.adds.back().v];
    for (OpId call : c.calls) from = std::min(from, I.op_pos[call.v]);
    bool quiet = true;
    for (uint32_t p = from; quiet && p < I.op_pos[c.adds.back().v]; ++p) {
      if (own.count(ops[p].v)) continue;
      const Op x = m.op(ops[p]);
      quiet = !op_is_pinned(x) && x.kind != OpKind::CheckIndex &&
              x.kind != OpKind::Rng && !stateful_kernel(m, x) &&
              (!is_control(x.kind) ||
               (x.kind == OpKind::If && pure_subtree(m, x, false)));
    }
    if (!quiet) continue;
    const Op first = m.op(c.calls[0]);
    const KernelSite site0 = m.sites[first.aux];
    // The vector call has n terms when its outcomes are in idata or some
    // argument varies across the lanes; such an argument must be an f64,
    // which the Concat or the constant vector holds.
    bool lanes = has_op_trait(site0.opcode, op_trait::kMergeableIdataDensity),
         fits = true;
    for (int k = 0; k < first.n_in; ++k)
      for (size_t l = 1; l < n; ++l)
        if (m.in(m.op(c.calls[l]), k) != m.in(first, k)) {
          lanes = true;
          for (OpId call : c.calls) fits = fits && f64(m, m.in(m.op(call), k));
          break;
        }
    if (!lanes || !fits) continue;
    vector<OpId> emitted;
    vector<ValueId> ins;
    vector<int64_t> lens;
    uint8_t flags = 0;
    // Build a vector (or shared scalar) for a column of `n` scalar lane values,
    // recursively vectorizing pure elementwise ops (Cmp, Select, Unary, Binary,
    // Ternary, Cast) instead of emitting a raw Concat of scalar ops.
    std::function<ValueId(const vector<ValueId>&, int)> vectorize_col =
        [&](const vector<ValueId>& col, int depth) -> ValueId {
      bool equal = true, consts = true;
      vector<double> xs(n);
      for (size_t l = 0; l < n; ++l) {
        equal = equal && col[l] == col[0];
        consts = consts && const_scalar(m, I, col[l], &xs[l]);
      }
      if (equal) return col[0];
      const Elem elem = m.type(col[0]).elem;
      if (consts) {
        const auto cv = new_const(m, Type::vec((int32_t)n, elem), xs.data());
        emitted.push_back(cv.first);
        return cv.second;
      }
      if (depth < 16) {
        const OpId d0 = I.def(col[0]);
        if (d0.valid()) {
          const Op op0 = m.op(d0);
          const bool vec_kind =
              op0.kind == OpKind::Select || op0.kind == OpKind::Cmp ||
              op0.kind == OpKind::Unary || op0.kind == OpKind::Binary ||
              op0.kind == OpKind::Ternary || op0.kind == OpKind::Cast;
          const bool safe_sub =
              !(op0.kind == OpKind::Binary &&
                ((BinaryOp)op0.sub == BinaryOp::IDiv ||
                 (BinaryOp)op0.sub == BinaryOp::IMod ||
                 (BinaryOp)op0.sub == BinaryOp::TripCount)) &&
              !(op0.kind == OpKind::Cast && (CastOp)op0.sub == CastOp::ToI32);
          bool same_op = vec_kind && safe_sub && op0.n_out == 1 &&
                         op0.n_regions == 0 && !op_is_pinned(op0) &&
                         len(m, col[0]) == 1;
          for (size_t l = 1; same_op && l < n; ++l) {
            const OpId dl = I.def(col[l]);
            if (!dl.valid()) {
              same_op = false;
              break;
            }
            const Op opl = m.op(dl);
            same_op = opl.kind == op0.kind && opl.sub == op0.sub &&
                      opl.aux == op0.aux && opl.law == op0.law &&
                      opl.flags == op0.flags && opl.n_in == op0.n_in &&
                      opl.n_out == 1 && m.type(col[l]).elem == elem &&
                      len(m, col[l]) == 1;
          }
          if (same_op) {
            const size_t mark = emitted.size();
            vector<ValueId> sub_ins;
            sub_ins.reserve((size_t)op0.n_in);
            bool ok_sub = true, any_vec = false;
            for (int j = 0; ok_sub && j < op0.n_in; ++j) {
              vector<ValueId> sub_col(n);
              for (size_t l = 0; l < n; ++l)
                sub_col[l] = m.in(m.op(I.def(col[l])), j);
              const ValueId sv = vectorize_col(sub_col, depth + 1);
              if (!sv.valid()) {
                ok_sub = false;
                break;
              }
              any_vec = any_vec || len(m, sv) != 1;
              sub_ins.push_back(sv);
            }
            if (ok_sub && any_vec) {
              const bool bcast_ok = op0.kind == OpKind::Binary ||
                                    op0.kind == OpKind::Cmp ||
                                    op0.kind == OpKind::Select;
              uint8_t sv_flags = 0;
              for (ValueId& v : sub_ins) {
                if (!bcast_ok && len(m, v) == 1) {
                  Type bt = Type::vec((int32_t)n, m.type(v).elem);
                  bt.flags = (uint8_t)(m.type(v).flags & kStaticVar);
                  const ValueId bv = add_value(m, bt);
                  emitted.push_back(add_op(m, OpKind::Broadcast, 0, {v}, {bv}));
                  v = bv;
                }
                sv_flags |= (uint8_t)(m.type(v).flags & kStaticVar);
              }
              Type rt = Type::vec((int32_t)n, elem);
              rt.flags = sv_flags;
              const ValueId rv = add_value(m, rt);
              emitted.push_back(add_op(m, op0.kind, op0.sub, sub_ins, {rv},
                                       op0.aux, op0.law, op0.flags));
              return rv;
            }
            if (ok_sub && !any_vec) return col[0];
            emitted.resize(mark);
          }
        }
      }
      if (elem != Elem::F64) return ValueId{};
      uint8_t sv = 0;
      for (ValueId x : col) sv |= (uint8_t)(m.type(x).flags & kStaticVar);
      Type t = Type::vec((int32_t)n);
      t.flags = sv;
      const ValueId v = add_value(m, t);
      emitted.push_back(add_op(m, OpKind::Concat, 0, col, {v}));
      return v;
    };
    for (int k = 0; k < first.n_in; ++k) {
      vector<ValueId> col(n);
      for (size_t l = 0; l < n; ++l) col[l] = m.in(m.op(c.calls[l]), k);
      const ValueId v = vectorize_col(col, 0);
      ins.push_back(v);
      lens.push_back(len(m, v));
      flags |= (uint8_t)(m.type(v).flags & kStaticVar);
    }
    vector<int32_t> idata;
    if (has_op_trait(site0.opcode, op_trait::kMergeableIdataDensity)) {
      for (OpId call : c.calls)
        idata.push_back(m.sites[m.op(call).aux].idata[0]);
      idata.insert(idata.end(), site0.idata.begin() + 1, site0.idata.end());
    }
    KernelSite s;
    if (!bind_kernel_site(site0.opcode, site0.variant, lens, 1,
                          std::move(idata), nullptr, &s))
      continue;
    s.adjoint_mask = site0.adjoint_mask;
    const bool throws = s.may_throw;
    m.sites.push_back(std::move(s));
    Type lt = Type::scalar();
    lt.flags = flags;
    const ValueId lp = add_value(m, lt);
    emitted.push_back(
        add_op(m, OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins, {lp},
               (uint32_t)m.sites.size() - 1, 0, throws ? kMayThrow : 0));
    const OpId last = c.adds.back();
    const Op last_op = m.op(last);
    m.operands[last_op.first_in] = c.head;
    m.operands[last_op.first_in + 1] = lp;
    for (OpId call : c.calls) drop[call.v] = 1;
    for (size_t k = 0; k + 1 < n; ++k) drop[c.adds[k].v] = 1;
    before[last.v] = std::move(emitted);
    ++n_chains;
  }
  if (!n_chains) return 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> out;
    for (OpId oi : m.region(r).ops) {
      if (oi.v < drop.size() && drop[oi.v]) continue;
      const auto it = before.find(oi.v);
      if (it != before.end())
        out.insert(out.end(), it->second.begin(), it->second.end());
      out.push_back(oi);
    }
    m.region(r).ops = std::move(out);
  }
  return n_chains;
}

// Both rewrites of pass_vectorize_for_interp, after reroll_add_chains:
// the loops first, so that the whole-container ops they make can take
// their vector kernels. A short inner loop is unrolled first, so that its
// outer loop can vectorize. The
// unrolling is tried on a copy of the module and kept only for the outer
// loops that then vectorize: an unrolled loop that stays a loop runs its
// copies one by one, which is slower than the loop it replaced.
// A Binary op of a scalar and a constant vector c of n
// elements, of which only d <= n / kDistinctDataShare differ, computes
// each distinct element once: the op on the scalar and the d distinct
// elements, then a Gather of its results back to c's order. Equal elements
// (equal bits) give equal results, so the values are the same. The
// adjoints that the scalar receives are the same products, but the Gather
// first adds those of equal elements, which reorders the scalar's sum. An
// op that can throw throws for the same elements. A loop that the
// vectorizer turned into such an op, for instance pow(p, k[i]) for small
// integer data k, costs n calls of pow before and d after. Only ops that
// call a libm function take this: an addition or a product of n elements
// costs less than the Gather.
constexpr int64_t kDistinctDataShare = 4;
constexpr int64_t kDistinctDataMinLen = 16;

bool costly_binary(BinaryOp op) {
  switch (op) {
    case BinaryOp::Pow:
    case BinaryOp::Atan2:
    case BinaryOp::Hypot:
    case BinaryOp::LogSumExp:
    case BinaryOp::LogDiffExp:
    case BinaryOp::MultiplyLog:
      return true;
    default:
      return false;
  }
}

int distinct_data_operands(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx);
  int done = 0;
  std::function<void(RegionId)> walk = [&](RegionId r) {
    vector<OpId> ops;
    ops.reserve(m.region(r).ops.size());
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      ops.push_back(oi);
      if (op.kind != OpKind::Binary || op.n_in != 2 || op.n_out != 1 ||
          !costly_binary((BinaryOp)op.sub))
        continue;
      const ValueId y = m.out(op, 0);
      const Type yt = m.type(y);
      if (yt.elem != Elem::F64 || yt.rank != 1 ||
          yt.size_class != SizeClass::Static)
        continue;
      const int64_t n = len(m, y);
      if (n < kDistinctDataMinLen) continue;
      int c_at = -1;
      for (int k = 0; k < 2; ++k) {
        const ValueId v = m.in(op, k);
        const OpId d = I.def(v);
        if (len(m, v) == n && d.valid() && m.op(d).kind == OpKind::Const &&
            m.type(v).elem == Elem::F64)
          c_at = k;
      }
      if (c_at < 0 || len(m, m.in(op, 1 - c_at)) != 1) continue;
      const ValueId c = m.in(op, c_at);
      const double* cv = &m.pool[m.op(I.def(c)).aux];
      std::unordered_map<uint64_t, int32_t> slot;
      vector<double> uniq;
      vector<double> idx((size_t)n);
      for (int64_t e = 0; e < n; ++e) {
        uint64_t bits;
        std::memcpy(&bits, &cv[e], sizeof bits);
        const auto [it, fresh] = slot.try_emplace(bits, (int32_t)uniq.size());
        if (fresh) uniq.push_back(cv[e]);
        idx[(size_t)e] = it->second;
      }
      const int64_t d = (int64_t)uniq.size();
      if (d * kDistinctDataShare > n) continue;
      Type ut = Type::vec((int32_t)d);
      ut.flags = m.type(c).flags;
      const ValueId u = add_value(m, ut);
      const OpId uc = const_op_for(m, u, uniq.data());
      Type st = Type::vec((int32_t)d);
      st.flags = yt.flags;
      const ValueId s = add_value(m, st);
      vector<ValueId> ins{m.in(op, 0), m.in(op, 1)};
      ins[(size_t)c_at] = u;
      const OpId small =
          add_op(m, OpKind::Binary, op.sub, ins, {s}, op.aux, op.law, op.flags);
      const auto ic =
          new_const(m, Type::vec((int32_t)n, Elem::I32), idx.data());
      // The op itself becomes the Gather, so that its output keeps its id.
      Op g = op;
      g.kind = OpKind::Gather;
      g.sub = 0;
      g.law = 0;
      g.flags = 0;
      g.aux = 0;
      m.replace_op(oi, g);
      set_ins(m, oi, {s, ic.second});
      ops.insert(ops.end() - 1, {uc, small, ic.first});
      ++done;
    }
    m.region(r).ops = std::move(ops);
  };
  walk(m.functions[fn_idx].body);
  return done;
}

// Marks kForBlock on each For loop whose trips the interpreter may run in
// blocks (exec_block_for): the loop carries no values, its body holds no
// loop, print or RNG draw, and every value that the body defines is a
// scalar. The trips then share nothing but the target and the adjoints of
// values from outside the loop.
int mark_block_loops(Module& m, uint32_t fn_idx) {
  if (m.functions[fn_idx].role != FunctionRole::LogProb) return 0;
  int n = 0;
  walk_region(m, m.functions[fn_idx].body, [&](OpId li, RegionId) {
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For) return;
    bool ok = !(loop.law & kForReverse) && loop.n_out == 0 &&
              loop.n_regions == 1 && m.region(loop, 0).args.size() == 1;
    if (ok) {
      walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
        const Op op = m.op(oi);
        if (is_loop(op.kind) || op.kind == OpKind::Print ||
            op.kind == OpKind::Rng || op.kind == OpKind::FatalError ||
            (op.kind == OpKind::CallKernel && stateful_kernel(m, op)))
          ok = false;
        for (int k = 0; k < op.n_out; ++k) ok = ok && len(m, m.out(op, k)) == 1;
      });
    }
    if (!ok) {
      if (loop.law & kForBlock)
        m.set_op_law(li, (uint8_t)(loop.law & ~kForBlock));
      return;
    }
    m.or_op_law(li, kForBlock);
    ++n;
  });
  return n;
}

void vectorize_for_interp(Module& m, uint32_t fn_idx, PassStats* stats,
                          bool block_loops) {
  int rerolled = 0;
  if (m.functions[fn_idx].role != FunctionRole::Callback &&
      (rerolled = reroll_add_chains(m, fn_idx)) != 0)
    pass_dce_and_cleanup(m, fn_idx, stats);
  // Developer switch: keep every loop a loop, to compare the whole-container
  // form with the block engine's schedule of the same loop.
  const bool no_vectorize = debug_env("STANLI_NO_VECTORIZE_LOOPS") != nullptr;
  int vectorized = no_vectorize ? 0 : -1;
  std::set<uint32_t> owners;
  if (!no_vectorize) owners = inner_unroll_owners(m, fn_idx);
  while (!owners.empty()) {
    Module trial = m;
    PassStats ts = stats ? *stats : PassStats{};
    unroll_inner_loops(trial, fn_idx, owners, &ts);
    const int n = vectorize_loops(trial, fn_idx, &ts, block_loops);
    // A vectorized loop is no longer in the function; op indices are
    // stable, since the passes only append ops.
    const FnInfo T = analyze(trial, fn_idx);
    std::set<uint32_t> kept = owners;
    for (OpId oi : T.ops) kept.erase(oi.v);
    if (kept == owners) {
      m = std::move(trial);
      if (stats) *stats = ts;
      vectorized = n;
      break;
    }
    // Retry with only the loops that vectorized: the others may have
    // been the reason that some of them did not.
    owners = std::move(kept);
  }
  if (vectorized < 0)
    vectorized = vectorize_loops(m, fn_idx, stats, block_loops);
  if (vectorized || rerolled) {
    // The vectorized loops' Gathers, constants and elementwise ops have not
    // seen the passes that ran before: fold what depends only on data,
    // merge repeated reads and forward stores into the new containers.
    PassOptions o;
    o.inplace_coalesce = false;
    pass_const_fold_and_licm(m, fn_idx, o, stats);
    if (vectorized) {
      pass_cse(m, fn_idx, o, stats);
      pass_forward_stores_and_inplace(m, fn_idx, o, stats);
    }
    pass_dce_and_cleanup(m, fn_idx, stats);
  }
  distinct_data_operands(m, fn_idx);
  vectorize_unary(m, fn_idx);
  mark_block_loops(m, fn_idx);
}

}  // namespace

ValueId RowEmitter::spread(ValueId x, int64_t w, bool lanes) {
  vector<int32_t> idx((size_t)(rows * w));
  const bool one = m.type(x).size() == 1;
  for (int64_t e = 0; e < rows * w; ++e)
    idx[(size_t)e] = (int32_t)(one ? 0 : lanes ? e / w : e % w);
  Type t = Type::vec((int32_t)(rows * w), m.type(x).elem);
  t.flags = (uint8_t)(m.type(x).flags & kStaticVar);
  return op(OpKind::Gather, 0, {x, ivec(idx)}, t, 0, 0, 0);
}

ValueId RowEmitter::concat_rows(ValueId all, const vector<int64_t>& widths) {
  // Piece k's row r follows the earlier pieces' rows r.
  vector<int32_t> idx;
  for (int64_t r = 0; r < rows; ++r) {
    int64_t off = 0;
    for (int64_t w : widths) {
      for (int64_t j = 0; j < w; ++j) idx.push_back((int32_t)(off + r * w + j));
      off += rows * w;
    }
  }
  return op(OpKind::Gather, 0, {all, ivec(idx)}, m.type(all), 0, 0, 0);
}

ValueId RowEmitter::concat(const vector<ValueId>& pieces,
                           const vector<int64_t>& widths, Type out) {
  return concat_rows(op(OpKind::Concat, 0, pieces, out, 0, 0, 0), widths);
}

ValueId RowEmitter::elementwise(const Op& o, const vector<ValueId>& ins,
                                Type out) {
  return op(o.kind, o.sub, ins, out, o.aux, o.law, o.flags);
}

ValueId RowEmitter::call(const Op& o, KernelSite site,
                         const vector<ValueId>& ins, Type out) {
  const bool throws = site.may_throw;
  m.sites.push_back(std::move(site));
  return op(OpKind::CallKernel, o.sub, ins, out, (uint32_t)m.sites.size() - 1,
            o.law, (uint8_t)(throws ? o.flags : o.flags & ~kMayThrow));
}

bool rows_site(const KernelSite& s, int64_t rows, KernelSite* out,
               bool per_row) {
  if (!s.idata.empty() || s.udata || s.stateful || s.dyn_lengths || rows < 1 ||
      s.n_in < 1)
    return false;
  const int64_t w = s.in_len[(size_t)s.n_in - 1];
  if (w < 1 || rows * w > INT_MAX) return false;
  KernelSite r;
  switch (s.opcode) {
    case OP_CUMSUM:
    case OP_SOFTMAX:
    case OP_LOG_SOFTMAX:
      // Each checks only that its vector is not empty.
      if (s.n_in != 1 || s.variant != 0 || s.out_len != w ||
          !bind_kernel_site(s.opcode, 0, {rows * w}, rows * w,
                            {(int32_t)rows, (int32_t)w, 0}, nullptr, &r))
        return false;
      r.may_throw = false;
      break;
    case OP_CATEGORICAL:
      if (s.n_in != 2 || s.in_len[0] != 1 || s.out_len != 1 ||
          !(s.variant & kCategoricalScalarOutcome) ||
          (s.variant & kCategoricalRows) ||
          !bind_kernel_site(OP_CATEGORICAL, s.variant | kCategoricalRows,
                            {rows, rows * w}, per_row ? rows : 1, {}, nullptr,
                            &r))
        return false;
      r.may_throw = s.may_throw;
      break;
    default:
      return false;
  }
  // unit_seed promises one seed of 1 for a scalar result; the rows of a
  // per-row result each have their own.
  r.unit_seed = per_row && s.opcode == OP_CATEGORICAL ? 0 : s.unit_seed;
  r.adjoint_mask = s.adjoint_mask;
  *out = std::move(r);
  return true;
}

void pass_vectorize_for_interp(Module& m, uint32_t fn_idx, PassStats* stats,
                               bool block_loops) {
  vectorize_for_interp(m, fn_idx, stats, block_loops);
}

void pass_dce_and_cleanup(Module& m, uint32_t fn_idx, PassStats* stats) {
  // One set of analyses serves each pass until one changes the IR.
  AnalysisCache C(m, fn_idx);
  for (int round = 0; round < 8; ++round) {
    int changed = C.changed(fold_control(m, fn_idx, C, stats));
    const int pruned = C.changed(prune_carried(m, fn_idx, C));
    if (stats) stats->carried_pruned += pruned;
    changed += pruned;
    changed += copy_propagate(m, fn_idx, C);
    const int removed = dead_code(m, fn_idx, C);
    if (stats) stats->ops_removed += removed;
    changed += removed;
    if (!changed) break;
  }
}

namespace {

// An op computed by a Stan Math function that may reject its arguments
// (stanlir_interp.cpp: unary_value, binary_value, special_value). Every
// table row is one. A kernel call that may throw has kMayThrow already.
}  // namespace
namespace pass_detail {
bool calls_checked_math(const Op& op) {
  switch (op.kind) {
    case OpKind::Unary:
      switch ((UnaryOp)op.sub) {
        case UnaryOp::Log1p:
          return op.aux == kLog1pChecked;
        case UnaryOp::Log1m:
        case UnaryOp::Lgamma:
        case UnaryOp::Digamma:
        case UnaryOp::Log1pExp:
        case UnaryOp::InvLogit:
        case UnaryOp::Logit:
        case UnaryOp::Table:
          return true;
        default:
          return false;
      }
    case OpKind::Binary:
      switch ((BinaryOp)op.sub) {
        case BinaryOp::LogSumExp:
        case BinaryOp::LogDiffExp:
        case BinaryOp::MultiplyLog:
        case BinaryOp::Lbeta:
          return true;
        default:
          return false;
      }
    case OpKind::Ternary:
      return (TernaryOp)op.sub == TernaryOp::LogMix;
    case OpKind::Const:
    case OpKind::Arg:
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
      return false;
  }
  return false;
}
}  // namespace pass_detail
namespace {

// An op whose pullback multiplies the adjoint by a partial that depends on
// the operands' values, and so may be infinite or NaN: a scalar rule that
// reads a primal value (unary_reads and so on, from tools/ir_schema/ops.py).
// Additions, subtractions, negation, rounding, comparisons and the ops that
// only move elements pass the adjoint on unchanged (or drop it).
bool value_dependent_pullback(const Module& m, const Op& op) {
  switch (op.kind) {
    // An opcode at or past Count_ is malformed; keep the conservative answer.
    case OpKind::Unary:
      return op.sub >= static_cast<uint32_t>(UnaryOp::Count_) ||
             unary_reads((UnaryOp)op.sub) != 0;
    case OpKind::Binary:
      return op.sub >= static_cast<uint32_t>(BinaryOp::Count_) ||
             binary_reads((BinaryOp)op.sub) != 0;
    case OpKind::Ternary:
      return ternary_reads((TernaryOp)op.sub) != 0;
    case OpKind::Reduce:
      return reduce_reads((ReduceOp)op.sub) != 0;
    case OpKind::CallKernel:
      return (KernelCall)op.sub == KernelCall::Forward &&
             m.sites[op.aux].backward != nullptr;
    case OpKind::Const:
    case OpKind::Arg:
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
      return false;
  }
  return false;
}

// An op that changes what the program returns or does: the roots of the
// values that the model reads. A check (kMayThrow, CheckIndex) is not one:
// the ops whose values only a check reads are still unread, and a loop
// that holds only checks does not make the values that it carries read.
bool value_root(const Op& op) {
  if (op.kind == OpKind::CheckIndex) return false;
  if (op.flags & kEffect) return true;
  return op_has_trait(op.kind, kTraitSideEffect);
}

}  // namespace

int mark_unread_ops(Module& m, uint32_t fn_idx, bool forward_only,
                    const GradValues* grad) {
  const FnInfo I = analyze(m, fn_idx);
  vector<uint8_t> live_op(m.num_ops(), 0), live_val(m.types.size(), 0);
  for (ValueId r : m.functions[fn_idx].results) live_val[r.v] = 1;
  // Per result, as prune_carried finds a loop's dead carried values: a
  // checked op that only a dead carried value or If result reads is unread,
  // and its pin keeps prune_carried from removing it.
  liveness(m, I.ops, live_op, live_val, value_root, ResultLiveness::PerResult);
  // The ops that only @grad partials need: live from the partials, and not
  // live from the roots and the @grad values, each loop-carried value and
  // If result taken on its own (a partial accumulated in vg's loop is
  // carried beside its value). Such an op is a derivative that nothing
  // reads: it is not pinned, and its domain check does not pin it either,
  // so the passes remove it.
  vector<uint8_t> partial_only;
  if (grad != nullptr) {
    for (const vector<ValueId>* vs : {&grad->values, &grad->partials})
      for (ValueId v : *vs)
        if (v.v >= m.types.size())
          throw std::logic_error(
              "mark_unread_ops: a @grad value is not in the module");
    for (const auto& [first, end] : grad->bodies)
      if (first > end || end > m.num_ops())
        throw std::logic_error(
            "mark_unread_ops: a @grad body is not in the module");
  }
  if (grad != nullptr && !grad->partials.empty()) {
    vector<uint8_t> partial_op(m.num_ops(), 0), partial_val(m.types.size(), 0);
    for (ValueId v : grad->partials) partial_val[v.v] = 1;
    liveness(
        m, I.ops, partial_op, partial_val, [](const Op&) { return false; },
        ResultLiveness::PerResult);
    // A @grad value that no partial reads is needed even when nothing reads
    // it, as a call's value is; one that a partial reads (a call inside
    // another vg's partial) is needed only if the roots read it.
    vector<uint8_t> keep_op(m.num_ops(), 0), keep_val(m.types.size(), 0);
    for (ValueId r : m.functions[fn_idx].results) keep_val[r.v] = 1;
    for (ValueId v : grad->values)
      if (!partial_val[v.v]) keep_val[v.v] = 1;
    liveness(m, I.ops, keep_op, keep_val, value_root,
             ResultLiveness::PerResult);
    vector<uint8_t> in_body(m.num_ops(), 0);
    for (const auto& [first, end] : grad->bodies)
      std::fill(in_body.begin() + first, in_body.begin() + end, 1);
    partial_only.assign(m.num_ops(), 0);
    for (OpId oi : I.ops) {
      const Op op = m.op(oi);
      if (!in_body[oi.v] || !partial_op[oi.v] || keep_op[oi.v] ||
          is_control(op.kind) || op.kind == OpKind::Yield ||
          (op.flags & kEffect))
        continue;
      partial_only[oi.v] = 1;
      if (op.flags & kMayThrow) m.clear_op_flags(oi, kMayThrow);
    }
  }
  int marked = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (live_op[oi.v] || op.kind == OpKind::Yield || is_control(op.kind))
      continue;
    if (!partial_only.empty() && partial_only[oi.v]) continue;
    bool var = false;
    for (int k = 0; k < op.n_out; ++k)
      var = var || m.type(m.out(op, k)).has(kStaticVar);
    const bool keep = calls_checked_math(op) ||
                      (!forward_only && var && value_dependent_pullback(m, op));
    if (!keep) continue;
    m.or_op_flags(oi, (uint8_t)(kMayThrow | kKeepUnread));
    ++marked;
  }
  return marked;
}

// ---------------------------------------------------------------------------
// Unrolling small density loops (fast mode)

namespace {

void clone_region(Module& m, RegionId src, RegionId dst,
                  std::unordered_map<uint32_t, ValueId>& vmap);

// Copies op `oi`: new values for its outputs, new regions (cloned) for its
// regions, and a new site for a kernel call. Inputs map through `vmap`;
// values that it does not map stay as they are. Returns the new op.
}  // namespace
namespace pass_detail {
OpId clone_op(Module& m, OpId oi, std::unordered_map<uint32_t, ValueId>& vmap) {
  const auto map = [&](ValueId v) {
    const auto it = vmap.find(v.v);
    return it == vmap.end() ? v : it->second;
  };
  const Op op = m.op(oi);
  vector<ValueId> ins, outs;
  for (int k = 0; k < op.n_in; ++k) ins.push_back(map(m.in(op, k)));
  for (int k = 0; k < op.n_out; ++k) {
    const ValueId y = m.out(op, k);
    const ValueId ny = add_value(m, m.type(y));
    vmap[y.v] = ny;
    outs.push_back(ny);
  }
  uint32_t aux = op.aux;
  if (op.kind == OpKind::CallKernel || op.kind == OpKind::Rng) {
    m.sites.push_back(m.sites[op.aux]);
    aux = (uint32_t)m.sites.size() - 1;
  }
  RegionId first_region{0};
  if (op.n_regions) {
    first_region = RegionId{(uint32_t)m.regions.size()};
    m.regions.resize(m.regions.size() + op.n_regions);
    for (int k = 0; k < op.n_regions; ++k)
      clone_region(m, op.region_id(k), RegionId{first_region.v + (uint32_t)k},
                   vmap);
  }
  const OpId no = add_op(m, op.kind, op.sub, ins, outs, aux, op.law, op.flags);
  if (op.n_regions) m.set_op_region(no, first_region, op.n_regions);
  return no;
}
}  // namespace pass_detail
namespace {

// Copies region `src` into the empty region `dst`: new values for its
// arguments and every op's outputs, new regions for nested ops, and a new
// site for each kernel call. Values defined outside `src` stay as they are.
void clone_region(Module& m, RegionId src, RegionId dst,
                  std::unordered_map<uint32_t, ValueId>& vmap) {
  for (ValueId a : m.region(src).args) {
    const ValueId na = add_value(m, m.type(a));
    vmap[a.v] = na;
    m.region(dst).args.push_back(na);
  }
  const vector<OpId> ops = m.region(src).ops;
  for (OpId oi : ops) {
    const OpId no = clone_op(m, oi, vmap);
    m.region(dst).ops.push_back(no);
  }
}

// Trips lo .. hi - 1 of For op `oi`, which has constant bounds, become
// one-trip copies before it, each fed by the one before; the loop itself
// keeps trip hi. pass_dce_and_cleanup then inlines every one-trip loop.
void peel_trips(Module& m, const FnInfo& J, OpId oi, int64_t lo, int64_t hi) {
  const RegionId parent = J.op_region[oi.v];
  const Op orig = m.op(oi);
  const Type tb = m.type(m.in(orig, 0));
  vector<ValueId> carried;
  for (int k = 2; k < orig.n_in; ++k) carried.push_back(m.in(orig, k));
  vector<OpId> before;
  for (int64_t t = lo; t < hi; ++t) {
    const double x = (double)t;
    const auto c = new_const(m, tb, &x);
    before.push_back(c.first);
    std::unordered_map<uint32_t, ValueId> vmap;
    const RegionId r{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    clone_region(m, orig.region_id(0), r, vmap);
    vector<ValueId> ins{c.second, c.second};
    ins.insert(ins.end(), carried.begin(), carried.end());
    vector<ValueId> outs;
    for (int k = 0; k < orig.n_out; ++k)
      outs.push_back(add_value(m, m.type(m.out(orig, k))));
    const OpId f = add_op(m, OpKind::For, 0, ins, outs);
    m.set_op_region(f, r, 1);
    before.push_back(f);
    carried = outs;
  }
  const double last = (double)hi;
  const auto c = new_const(m, tb, &last);
  before.push_back(c.first);
  vector<ValueId> ins{c.second, c.second};
  ins.insert(ins.end(), carried.begin(), carried.end());
  set_ins(m, oi, ins);
  vector<OpId>& pops = m.region(parent).ops;
  pops.insert(pops.begin() + J.op_pos[oi.v], before.begin(), before.end());
}

// A loop of at most this many trips, inside another loop, is unrolled for
// vectorize_loops, when its copies hold at most kInnerUnrollOps ops.
constexpr int64_t kInnerUnrollTrips = 16;
constexpr int64_t kInnerUnrollOps = 256;

// The loops that unroll_inner_loops may unroll, with the outer loop of each.
vector<std::pair<OpId, OpId>> inner_unroll_loops(const Module& m,
                                                 const FnInfo& I) {
  vector<std::pair<OpId, OpId>> loops;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    int64_t lo = 0, hi = 0;
    if (op.kind != OpKind::For || op.law != 0 || op.n_regions != 1 ||
        !for_bounds(m, I, op, &lo, &hi) || hi <= lo ||
        hi - lo + 1 > kInnerUnrollTrips)
      continue;
    const OpId owner = I.region_owner[I.op_region[oi.v].v];
    int64_t olo = 0, ohi = 0;
    if (!owner.valid() || m.op(owner).kind != OpKind::For ||
        !for_bounds(m, I, m.op(owner), &olo, &ohi))
      continue;
    const Region& body = m.region(op, 0);
    if ((size_t)op.n_in != body.args.size() + 1) continue;
    bool ok = true;
    for (OpId x : body.ops) {
      const Op e = m.op(x);
      if (e.n_regions || stateful_kernel(m, e) || e.kind == OpKind::Rng)
        ok = false;
    }
    if (ok && (int64_t)body.ops.size() * (hi - lo + 1) <= kInnerUnrollOps)
      loops.emplace_back(oi, owner);
  }
  return loops;
}

// The outer loops of the loops that unroll_inner_loops may unroll.
std::set<uint32_t> inner_unroll_owners(const Module& m, uint32_t fn_idx) {
  std::set<uint32_t> owners;
  for (const auto& [loop, owner] : inner_unroll_loops(m, analyze(m, fn_idx)))
    owners.insert(owner.v);
  return owners;
}

// Unrolls each For loop with constant bounds and at most kInnerUnrollTrips
// trips whose body holds no region and that is in the body of one of the For
// loops `owners` with constant bounds, such as mu += beta[k] * y[t - k] over
// the K lags of an autoregression. The copies run the body's ops in the loop's
// order, so every value keeps its bits; vectorize_loops can then turn the
// outer loop's trips into lanes. Returns the number of loops unrolled.
int unroll_inner_loops(Module& m, uint32_t fn_idx,
                       const std::set<uint32_t>& owners, PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
  vector<OpId> loops;
  for (const auto& [loop, owner] : inner_unroll_loops(m, I))
    if (owners.count(owner.v)) loops.push_back(loop);
  // Last first: copies go in front of their loop, which moves only the ops
  // after it, so the analysis still places every earlier loop.
  for (auto it = loops.rbegin(); it != loops.rend(); ++it) {
    int64_t lo = 0, hi = 0;
    for_bounds(m, I, m.op(*it), &lo, &hi);
    peel_trips(m, I, *it, lo, hi);
  }
  if (!loops.empty()) pass_dce_and_cleanup(m, fn_idx, stats);
  return (int)loops.size();
}

}  // namespace

// ---------------------------------------------------------------------------
// Dot products of runs

int pass_fuse_run_dots(Module& m, uint32_t fn_idx, bool gradient,
                       PassStats* stats) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;
  const FnInfo I = analyze(m, fn_idx);
  // Whether region r runs more than once per call: it or an ancestor is a
  // loop body.
  auto repeated = [&](RegionId r) {
    for (int guard = 0; r.valid() && guard < 1 << 20; ++guard) {
      const OpId owner = I.region_owner[r.v];
      if (owner.valid() && is_loop(m.op(owner).kind)) return true;
      r = I.region_parent[r.v];
    }
    return false;
  };
  // A value that the Bwd may read where the Fwd left it: a parameter, or an
  // Arg or Const defined once per call. Nothing overwrites these.
  auto immutable = [&](ValueId v) {
    if (v.v < I.is_param.size() && I.is_param[v.v]) return true;
    const OpId d = I.def(v);
    if (!d.valid() || repeated(I.op_region[d.v])) return false;
    const OpKind dk = m.op(d).kind;
    return dk == OpKind::Arg || dk == OpKind::Const;
  };
  struct Side {
    ValueId v, base, start;
    OpId gather{};       // the Gather that goes
    int32_t offset = 0;  // added to start (a constant run)
  };
  // The run that a Gather `g` of n elements reads, as (base, start,
  // offset): a run Gather; or a Gather at constant ascending contiguous
  // indices c0, c0 + 1, .. that are in range (it cannot throw), of a run
  // Gather that stays (so its check runs) or cannot throw, or of any value.
  auto run_of = [&](OpId g, int64_t n, ValueId* base, ValueId* start,
                    int32_t* offset) {
    const Op gop = m.op(g);
    if (gop.kind != OpKind::Gather || gop.n_in != 2 || gop.n_out != 1)
      return false;
    const ValueId x = m.in(gop, 0), idx = m.in(gop, 1);
    if (!f64(m, x) || m.type(x).size_class != SizeClass::Static) return false;
    if (gop.law & kGatherRun) {
      if (m.type(idx).elem != Elem::I32 || len(m, idx) != 1) return false;
      *base = x;
      *start = idx;
      *offset = 0;
      return true;
    }
    if (gop.law != 0 || (gop.flags & kMayThrow) || len(m, idx) != n || n < 1 ||
        m.type(idx).elem != Elem::I32)
      return false;
    const double* c = const_data(m, I, idx);
    if (!c || !(c[0] >= 0) || c[0] + (double)n > (double)len(m, x))
      return false;
    for (int64_t k = 0; k < n; ++k)
      if (c[k] != c[0] + (double)k) return false;
    *base = x;
    *start = ValueId{};
    *offset = (int32_t)c[0];
    // Through a run Gather of x: its base, at its start plus c0.
    const OpId inner = I.def(x);
    if (!inner.valid()) return true;
    const Op iop = m.op(inner);
    if (iop.kind != OpKind::Gather || !(iop.law & kGatherRun) ||
        iop.n_in != 2 || iop.n_out != 1 ||
        ((iop.flags & kMayThrow) && I.n_uses(x) == 1))
      return true;
    const ValueId ib = m.in(iop, 0), is = m.in(iop, 1);
    if (!f64(m, ib) || m.type(ib).size_class != SizeClass::Static ||
        m.type(is).elem != Elem::I32 || len(m, is) != 1)
      return true;
    *base = ib;
    *start = is;
    return true;
  };
  std::unordered_map<uint32_t, vector<OpId>> before;  // op -> new ops
  vector<uint8_t> drop(m.num_ops(), 0);
  int fused = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::CallKernel ||
        op.sub != (uint16_t)KernelCall::Forward || op.n_in != 2 ||
        op.n_out != 1 || op.n_regions != 0)
      continue;
    const KernelSite& site = m.sites[op.aux];
    if (site.opcode != OP_DOT ||
        (site.variant != 0 && site.variant != kDotEigen) ||
        site.udata != nullptr || site.stateful || site.dyn_lengths != 0 ||
        site.scratch_len != 0)
      continue;
    const ValueId y = m.out(op, 0);
    const int64_t n = len(m, m.in(op, 0));
    if (len(m, y) != 1 || !f64(m, y) || len(m, m.in(op, 1)) != n ||
        n > (int64_t)UINT32_MAX)
      continue;
    const RegionId r = I.op_region[oi.v];
    Side side[2];
    bool ok = true, any = false;
    for (int k = 0; k < 2 && ok; ++k) {
      Side& sd = side[k];
      sd.v = m.in(op, k);
      sd.base = sd.v;
      const Type& t = m.type(sd.v);
      if (t.elem != Elem::F64 || t.size_class != SizeClass::Static) ok = false;
      const OpId g = I.def(sd.v);
      if (!ok || !g.valid() || I.n_uses(sd.v) != 1 || I.op_region[g.v] != r ||
          I.op_pos[g.v] >= I.op_pos[oi.v])
        continue;
      ValueId base, start;
      int32_t offset = 0;
      if (!run_of(g, n, &base, &start, &offset)) continue;
      // The Bwd reads this side's elements when the other side takes an
      // adjoint; it may then read them in the base only if nothing
      // overwrites the base. Otherwise the run stays copied, as before.
      if (gradient && I.act(m.in(op, 1 - k)) && !immutable(base)) continue;
      sd.base = base;
      sd.start = start;
      sd.offset = offset;
      sd.gather = g;
      any = true;
    }
    if (!ok || !any) continue;
    // The runs' checks move to the dot: nothing that may throw or has an
    // effect may lie between the first of them and the dot.
    uint32_t first = I.op_pos[oi.v];
    for (const Side& sd : side)
      if (sd.gather.valid()) first = std::min(first, I.op_pos[sd.gather.v]);
    const vector<OpId>& rops = m.region(r).ops;
    for (uint32_t pos = first; pos < I.op_pos[oi.v] && ok; ++pos) {
      const OpId q = rops[pos];
      if (q == side[0].gather || q == side[1].gather) continue;
      const Op qo = m.op(q);
      if (op_is_pinned(qo) || qo.n_regions != 0) ok = false;
    }
    if (!ok) continue;
    // a is the run checked first, as the Gathers ran.
    if (side[1].gather.valid() &&
        (!side[0].gather.valid() ||
         I.op_pos[side[1].gather.v] < I.op_pos[side[0].gather.v]))
      std::swap(side[0], side[1]);
    uint8_t flags = 0;
    for (Side& sd : side) {
      if (sd.gather.valid()) {
        flags |= (uint8_t)(m.op(sd.gather).flags & kMayThrow);
        drop[sd.gather.v] = 1;
      }
      if (sd.start.valid() && sd.offset == 0) continue;
      const double at = (double)sd.offset;
      const auto c = new_const(m, Type::scalar(Elem::I32), &at);
      before[oi.v].push_back(c.first);
      if (!sd.start.valid()) {
        sd.start = c.second;
        continue;
      }
      // The run of a run: the inner start plus the offset, which the inner
      // Gather's check keeps in int range.
      const ValueId sum = add_value(m, Type::scalar(Elem::I32));
      before[oi.v].push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                                    {sd.start, c.second}, {sum}));
      sd.start = sum;
    }
    Op rw = m.op(oi);
    rw.kind = OpKind::DotRun;
    rw.sub = site.variant;
    rw.law = 0;
    rw.flags = flags;
    rw.aux = (uint32_t)n;
    m.replace_op(oi, rw);
    set_ins(m, oi, {side[0].base, side[0].start, side[1].base, side[1].start});
    ++fused;
  }
  if (!fused) return 0;
  drop.resize(m.num_ops(), 0);
  drop_ops(m, fn_idx, drop);
  if (!before.empty()) {
    vector<RegionId> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](RegionId r) { regions.push_back(r); });
    for (RegionId r : regions) {
      vector<OpId> ops;
      for (OpId oi : m.region(r).ops) {
        const auto it = before.find(oi.v);
        if (it != before.end())
          ops.insert(ops.end(), it->second.begin(), it->second.end());
        ops.push_back(oi);
      }
      m.region(r).ops = std::move(ops);
    }
  }
  if (stats) stats->dots_fused += fused;
  return fused;
}

// ---------------------------------------------------------------------------
// Loop unswitching

namespace {

// A loop body larger than this is not copied.
constexpr int64_t kUnswitchMaxLoopOps = 512;
// The ops that one function's unswitching may copy in all.
constexpr int64_t kUnswitchBudgetOps = 4096;
constexpr int kUnswitchMaxRounds = 16;

int64_t subtree_size(const Module& m, RegionId r) {
  int64_t n = 0;
  walk_region(m, r, [&](OpId, RegionId) { ++n; });
  return n;
}

// One round: every For whose body holds, at its top level, an If or a
// Select on a condition that the loop does not define becomes If(c) { the
// loop with c true } else { the loop with c false }. Each copy reads a
// constant in place of c, so the cleanup that follows folds the branch or
// the select in it, and the arm that the copy does not take is dead: a
// Select's two arms otherwise both run on every trip. Inner loops go first.
// Returns the number of loops unswitched.
int unswitch_round(Module& m, uint32_t fn_idx, int64_t* budget) {
  int n = 0;
  // A copy's condition is a constant defined outside the loop; it is folded,
  // not unswitched again.
  std::unordered_set<uint32_t> consts;
  walk_region(m, m.functions[fn_idx].body, [&](OpId oi, RegionId) {
    const Op x = m.op(oi);
    if (x.kind == OpKind::Const && x.n_out == 1) consts.insert(m.out(x, 0).v);
  });
  const auto try_loop = [&](OpId li) -> OpId {
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For ||
        (loop.law & (kForReverse | kLoopPushTrip)) || loop.n_regions != 1)
      return OpId{};
    const RegionId body = loop.region_id(0);
    std::unordered_set<uint32_t> inside;
    walk_regions(m, body, [&](RegionId r) {
      for (ValueId a : m.region(r).args) inside.insert(a.v);
      for (OpId oi : m.region(r).ops) {
        const Op x = m.op(oi);
        for (int j = 0; j < x.n_out; ++j) inside.insert(m.out(x, j).v);
      }
    });
    ValueId cond{kNone};
    for (OpId oi : m.region(body).ops) {
      const Op x = m.op(oi);
      const bool branch = x.kind == OpKind::If && x.n_regions == 2;
      const bool select = x.kind == OpKind::Select && x.n_in == 3;
      if ((!branch && !select) || x.n_in < 1) continue;
      const ValueId c = m.in(x, 0);
      if (!inside.count(c.v) && !consts.count(c.v) && len(m, c) == 1 &&
          m.type(c).elem == Elem::I1) {
        cond = c;
        break;
      }
    }
    if (cond.v == kNone) return OpId{};
    const int64_t size = subtree_size(m, body) + 1;
    if (size > kUnswitchMaxLoopOps || 2 * size > *budget) return OpId{};
    *budget -= 2 * size;
    const RegionId arms{(uint32_t)m.regions.size()};
    m.regions.resize(m.regions.size() + 2);
    vector<ValueId> loop_outs = outs_of(m, loop);
    for (uint32_t arm = 0; arm < 2; ++arm) {
      const double x = arm == 0 ? 1.0 : 0.0;
      const auto [cop, c] = new_const(m, m.type(cond), &x);
      std::unordered_map<uint32_t, ValueId> vmap{{cond.v, c}};
      const OpId copy = clone_op(m, li, vmap);
      vector<ValueId> ys;
      for (ValueId y : loop_outs) ys.push_back(vmap.at(y.v));
      const OpId yield = add_op(m, OpKind::Yield, 0, ys, {});
      m.region(RegionId{arms.v + arm}).ops = {cop, copy, yield};
    }
    vector<ValueId> outs;
    for (ValueId y : loop_outs) outs.push_back(add_value(m, m.type(y)));
    const OpId branch = add_op(m, OpKind::If, 0, {cond}, outs);
    m.set_op_region(branch, arms, 2);
    // At once: a loop around this one may be copied later in this round,
    // and its copies must read the If's results.
    Remap rm;
    for (size_t k = 0; k < outs.size(); ++k) rm.set(loop_outs[k], outs[k]);
    apply_remap(m, fn_idx, rm);
    ++n;
    return branch;
  };
  std::function<void(RegionId)> region = [&](RegionId r) {
    const vector<OpId> ops = m.region(r).ops;
    vector<OpId> out;
    out.reserve(ops.size());
    for (OpId oi : ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) region(op.region_id(k));
      const OpId branch = try_loop(oi);
      out.push_back(branch.valid() ? branch : oi);
    }
    m.region(r).ops = std::move(out);
  };
  region(m.functions[fn_idx].body);
  return n;
}

}  // namespace

int pass_unswitch_loops(Module& m, uint32_t fn_idx, const PassOptions& opt,
                        PassStats* stats) {
  int64_t budget = kUnswitchBudgetOps;
  int total = 0;
  for (int round = 0; round < kUnswitchMaxRounds; ++round) {
    const int n = unswitch_round(m, fn_idx, &budget);
    if (!n) break;
    total += n;
    // One light step per round: fold the branch in each copy, then its
    // flags (an inlined function's early returns), and let LICM move the
    // conditions that they decided out of the loop for the next round. A
    // chain of early returns takes one round per return, so the full
    // cleanup, which costs several times as much, runs once at the end.
    AnalysisCache C(m, fn_idx);
    C.changed(fold_control(m, fn_idx, C, stats));
    copy_propagate(m, fn_idx, C);
    if (opt.const_fold) {
      C.changed(algebraic_identities(m, fn_idx, C, opt, stats));
      C.changed(fold_constants(m, fn_idx, C, opt, stats));
    }
    if (opt.licm) {
      const int up = C.changed(Licm(m, fn_idx, C).run());
      if (stats) stats->licm_hoisted += up;
    }
    const int dead = dead_code(m, fn_idx, C);
    if (stats) stats->ops_removed += dead;
  }
  if (total) {
    pass_dce_and_cleanup(m, fn_idx, stats);
    if (opt.const_fold || opt.licm)
      pass_const_fold_and_licm(m, fn_idx, opt, stats);
    pass_dce_and_cleanup(m, fn_idx, stats);
  }
  if (stats) stats->loops_unswitched += total;
  return total;
}

namespace {

// An If whose two branches hold nothing but their Yields, of values from
// outside the If or of constants that the branch defines, chooses between
// those values: each of its outputs becomes a Select of the condition and
// the two yielded values, and the constants move before it. Nothing is
// computed in either branch, so nothing can throw or differ, and the
// adjoint of an output reaches the chosen value as the If's would. A loop
// body that holds such Ifs (lowering emits one for c ? a : b, and c ? a :
// 0.0 materializes the 0.0 in its branch) then runs without a branch per
// trip. Every mode.
int ifs_to_selects(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx);
  int done = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::If || op.n_regions != 2 || op.n_in != 1 ||
        op.n_out == 0 || (op.flags & kEffect))
      continue;
    const Region& t = m.region(op, 0);
    const Region& e = m.region(op, 1);
    const auto consts_then_yield = [&](const Region& r) {
      if (r.ops.empty() || !r.args.empty()) return false;
      for (size_t i = 0; i + 1 < r.ops.size(); ++i)
        if (m.op(r.ops[i]).kind != OpKind::Const) return false;
      return true;
    };
    if (!consts_then_yield(t) || !consts_then_yield(e) ||
        m.type(m.in(op, 0)).elem != Elem::I1 || len(m, m.in(op, 0)) != 1)
      continue;
    const Op ty = m.op(t.ops.back());
    const Op ey = m.op(e.ops.back());
    if (ty.kind != OpKind::Yield || ey.kind != OpKind::Yield ||
        ty.n_in != op.n_out || ey.n_in != op.n_out)
      continue;
    bool ok = true;
    for (int k = 0; ok && k < op.n_out; ++k) {
      const Type yt = m.type(m.out(op, k));
      for (const Op* br : {&ty, &ey}) {
        const Type vt = m.type(m.in(*br, k));
        ok = ok && vt.elem == yt.elem && vt.rank == yt.rank &&
             vt.size_class == SizeClass::Static &&
             yt.size_class == SizeClass::Static && vt.size() == yt.size();
      }
    }
    if (!ok) continue;
    // The branches' constants, then one Select per output, in place of the
    // If.
    vector<OpId> sel;
    for (RegionId br : {op.region_id(0), op.region_id(1)}) {
      vector<OpId>& bops = m.region(br).ops;
      sel.insert(sel.end(), bops.begin(), bops.end() - 1);
      bops.erase(bops.begin(), bops.end() - 1);
    }
    for (int k = 0; k < op.n_out; ++k)
      sel.push_back(add_op(m, OpKind::Select, 0,
                           {m.in(op, 0), m.in(ty, k), m.in(ey, k)},
                           {m.out(op, k)}));
    vector<OpId>& ops = m.region(I.op_region[oi.v]).ops;
    const auto at = std::find(ops.begin(), ops.end(), oi);
    const auto pos = at - ops.begin();
    ops.erase(at);
    ops.insert(ops.begin() + pos, sel.begin(), sel.end());
    ++done;
  }
  return done;
}

// The constant flat positions that Gather or Extract `op` reads from its
// input 0, each in range; false when they are not all known.
bool const_read_positions(const Module& m, const FnInfo& I, const Op& op,
                          std::set<int64_t>* pos) {
  const Type& t = m.type(m.in(op, 0));
  if (op.kind == OpKind::Extract) {
    const int64_t k = const_flat_index(m, I, op, 1, op.n_in - 1, t);
    if (k < 0) return false;
    pos->insert(k);
    return true;
  }
  if (op.kind != OpKind::Gather || op.n_in != 2) return false;
  const ValueId idx = m.in(op, 1);
  const double* p = const_data(m, I, idx);
  if (!p) return false;
  if (op.law == kGatherRun) {
    const int64_t n = len(m, m.out(op, 0));
    const auto at = narrow<int64_t>(p[0]);
    if (len(m, idx) != 1 || !at || *at < 0 || *at + n > (int64_t)t.size())
      return false;
    for (int64_t k = 0; k < n; ++k) pos->insert(*at + k);
    return true;
  }
  if (op.law != 0) return false;
  for (int64_t k = 0; k < len(m, idx); ++k) {
    const auto at = narrow<int64_t>(p[k]);
    if (!at || *at < 0 || *at >= (int64_t)t.size()) return false;
    pos->insert(*at);
  }
  return true;
}

// Whether every partial of op's pullback is a constant +-1 (or the op moves
// values without arithmetic), so that a zero seed pulls back as zeros only,
// whatever the operands hold.
bool unit_partials(const Op& op) {
  switch (op.kind) {
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::Copy:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
      return true;
    case OpKind::Reduce:
      return (ReduceOp)op.sub == ReduceOp::Sum;
    case OpKind::Binary:
      return (BinaryOp)op.sub == BinaryOp::Add ||
             (BinaryOp)op.sub == BinaryOp::Sub;
    case OpKind::Unary:
      return (UnaryOp)op.sub == UnaryOp::Neg;
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::ScatterAdd:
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
    case OpKind::CheckIndex:
    case OpKind::DotRun:
    case OpKind::CustomVjp:
    case OpKind::Count_:
      return false;
  }
  return false;
}

// A For loop whose trips all compute the same values runs
// one trip. Conditions, on a body without regions:
//  - every op is pure (no effect, Rng, tape or stateful kernel) and none
//    reads the induction variable;
//  - every op with an active result has unit partials (unit_partials);
//  - each carried value is yielded as a chain of single-element Inserts at
//    constant flat positions W into the body's argument, each version read
//    only by the next Insert (or the Yield);
//  - every other read of a carried argument is a Gather or Extract at
//    constant positions R with R and W disjoint.
// Values: let x0 be the initial values and x_t the values after trip t.
// Trip t reads x_{t-1} only outside W, where every trip leaves x0's
// elements, and otherwise only loop invariants; so every trip computes the
// same values, throws (or not) as trip 1 does, and writes the same elements
// at W: x_t = x_1 for t >= 1. Keeping trip 1 keeps every value and error.
// Adjoints: the values that trips 2..n compute are overwritten unread, so
// the loop's reverse sweep seeds trip n with the real adjoint (as the kept
// trip is seeded) and trips n-1..1 with +0 (InsertPull leaves +0 behind).
// Through unit partials a +0 seed pulls back as +-0 terms, never NaN (a
// partial that could be infinite, as sqrt's at 0, is why the body admits
// no other active op: 0 * inf would turn the loop's adjoint into NaN). The
// collapsed loop omits those +-0 terms. Adding +-0 to a cell leaves it
// unchanged, except that -0 + +0 is +0; a cell holds -0 only after an
// AdjMode::Assign of -0, since sums that start from +0 never give -0. So
// the gradient keeps its bits except that a component the loop would
// give as +0 may come out as -0. The two compare equal and the default
// tier allows it.
int collapse_idempotent_loops(Module& m, uint32_t fn_idx, PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
  int n = 0;
  for (OpId oi : I.ops) {
    const Op loop = m.op(oi);
    if (loop.kind != OpKind::For || loop.law != 0 || loop.n_regions != 1 ||
        loop.n_out == 0 || loop.n_in != loop.n_out + 2)
      continue;
    const Region& body = m.region(loop, 0);
    if (body.args.size() != (size_t)loop.n_out + 1 || body.ops.empty() ||
        I.n_uses(body.args[0]) != 0)
      continue;
    const Op y = m.op(body.ops.back());
    if (y.kind != OpKind::Yield || y.n_in != loop.n_out) continue;
    bool ok = true;
    for (size_t k = 0; ok && k + 1 < body.ops.size(); ++k) {
      const Op op = m.op(body.ops[k]);
      bool active = false;
      for (int o = 0; o < op.n_out; ++o) active = active || I.act(m.out(op, o));
      ok = op.n_regions == 0 && pure_kind(m, op) &&
           (!active || unit_partials(op));
    }
    std::unordered_set<uint32_t> chain;
    for (int c = 0; ok && c < loop.n_out; ++c) {
      const ValueId arg = body.args[(size_t)c + 1];
      std::set<int64_t> written, read;
      ValueId cur = m.in(y, c);
      OpId first{};
      while (ok && cur != arg) {
        const OpId d = I.def(cur);
        if (!d.valid() || I.op_region[d.v] != loop.region_id(0) ||
            !single_element_insert(m, m.op(d)) || I.n_uses(cur) != 1) {
          ok = false;
          break;
        }
        const Op w = m.op(d);
        const int64_t k =
            const_flat_index(m, I, w, 1, w.n_in - 2, m.type(m.in(w, 0)));
        if (k < 0) ok = false;
        written.insert(k);
        chain.insert(d.v);
        first = d;
        cur = m.in(w, 0);
      }
      if (!ok) break;
      for (const auto& u : I.users[arg.v]) {
        if (u.first == first && u.second == 0) continue;
        if (u.first == body.ops.back()) {  // the Yield passes it through
          if (first.valid()) ok = false;
          continue;
        }
        const Op r = m.op(u.first);
        if (u.second != 0 || !const_read_positions(m, I, r, &read)) ok = false;
      }
      for (int64_t k : read) ok = ok && !written.count(k);
    }
    if (!ok) continue;
    // Earlier rewrites in this walk may have moved the loop: its place now.
    vector<OpId>& pops = m.region(I.op_region[oi.v]).ops;
    const auto at = std::find(pops.begin(), pops.end(), oi);
    int64_t lo = 0, hi = 0;
    if (for_bounds(m, I, loop, &lo, &hi)) {
      if (hi <= lo) continue;  // no trip or one already
      const double one = (double)lo;
      const auto c = new_const(m, m.type(m.in(loop, 0)), &one);
      vector<ValueId> ins{c.second, c.second};
      for (int k = 2; k < loop.n_in; ++k) ins.push_back(m.in(loop, k));
      set_ins(m, oi, ins);
      pops.insert(at, c.first);
    } else {
      // At most one trip: hi' = hi > lo ? lo : hi, unless the loop has that
      // form already (an earlier round).
      const ValueId l = m.in(loop, 0), h = m.in(loop, 1);
      const OpId hs = I.def(h);
      if (hs.valid()) {
        const Op hsop = m.op(hs);
        if (hsop.kind == OpKind::Select && m.in(hsop, 1) == l) {
          const OpId hc = I.def(m.in(hsop, 0));
          if (hc.valid()) {
            const Op hcop = m.op(hc);
            if (hcop.kind == OpKind::Cmp && (CmpOp)hcop.sub == CmpOp::Gt &&
                m.in(hcop, 1) == l && m.in(hcop, 0) == m.in(hsop, 2))
              continue;
          }
        }
      }
      Type b1 = Type::scalar();
      b1.elem = Elem::I1;
      const ValueId gt = add_value(m, b1);
      const OpId cmp =
          add_op(m, OpKind::Cmp, (uint16_t)CmpOp::Gt, {h, l}, {gt});
      const ValueId h1 = add_value(m, m.type(h));
      const OpId sel = add_op(m, OpKind::Select, 0, {gt, l, h}, {h1});
      m.operands[m.op(oi).first_in + 1] = h1;
      pops.insert(at, {cmp, sel});
    }
    ++n;
  }
  if (stats) stats->loops_collapsed += n;
  return n;
}
}  // namespace

PassStats run_stanlir_passes(Module& m, uint32_t fn_idx,
                             const PassOptions& opt) {
  PassStats st;
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return st;
  const auto check = [&](const char* pass_name) {
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High, pass_name);
  };
  check("run_stanlir_passes:entry");
  if (opt.dce) {
    pass_dce_and_cleanup(m, fn_idx, &st);
    check("dce_and_cleanup");
  }
  // Before the term phases of Cse, which keep CmdStan's order for an input
  // that such a loop also reads (block_mixed).
  if (opt.target_sums && role == FunctionRole::LogProb &&
      hoist_counted_terms(m, fn_idx, &st)) {
    check("hoist_counted_terms");
    if (opt.dce) {
      pass_dce_and_cleanup(m, fn_idx, &st);
      check("dce_after_hoist_counted_terms");
    }
  }
  if (opt.target_sums && role == FunctionRole::LogProb) {
    pass_split_target_sums(m, fn_idx, opt, &st);
    check("split_target_sums");
  }
  for (int round = 0; round < 3; ++round) {
    const PassStats before = st;
    if (opt.store_forward || opt.inplace_coalesce) {
      PassOptions o = opt;
      o.inplace_coalesce = false;  // counted once, at the end
      pass_forward_stores_and_inplace(m, fn_idx, o, &st);
      check("forward_stores_and_inplace");
    }
    if (opt.const_fold || opt.licm) {
      pass_const_fold_and_licm(m, fn_idx, opt, &st);
      check("const_fold_and_licm");
    }
    if (opt.licm) {
      collapse_idempotent_loops(m, fn_idx, &st);
      check("collapse_idempotent_loops");
    }
    if (opt.dce) {
      pass_dce_and_cleanup(m, fn_idx, &st);
      check("dce_round");
    }
    if (opt.cse) {
      pass_cse(m, fn_idx, opt, &st);
      check("cse");
    }
    if (std::memcmp(&before, &st, sizeof st) == 0) break;
  }
  // CSE can make TargetAdds of one value out of TargetAdds of different
  // ones (the copies of an unrolled loop), which merge now.
  if (opt.target_sums && role == FunctionRole::LogProb) {
    const PassStats before = st;
    pass_split_target_sums(m, fn_idx, opt, &st);
    check("split_target_sums_post_cse");
    // Scaling terms leaves nothing dead when none were scaled.
    if (opt.dce && st.target_terms_scaled != before.target_terms_scaled) {
      pass_dce_and_cleanup(m, fn_idx, &st);
      check("dce_post_split_target_sums");
    }
  }
  // After the rounds, so that LICM has moved loop-invariant conditions out
  // of their loops. CSE then merges what the copies compute alike.
  if (opt.unswitch && pass_unswitch_loops(m, fn_idx, opt, &st)) {
    check("unswitch_loops");
    if (opt.cse) {
      pass_cse(m, fn_idx, opt, &st);
      check("cse_post_unswitch");
      if (opt.dce) {
        pass_dce_and_cleanup(m, fn_idx, &st);
        check("dce_post_unswitch");
      }
    }
  }
  // After CSE, which would merge the Selects of equal values and so make
  // density calls share an operand that reroll_add_chains needs distinct.
  if (hoist_check_loops_to_leaf_guards(m, fn_idx, &st) > 0) {
    check("hoist_check_loops_to_leaf_guards");
  }
  st.branches_folded += ifs_to_selects(m, fn_idx);
  check("ifs_to_selects");
  if (opt.gp_cov_fusion) {
    pass_fuse_gp_diagonal_updates(m, fn_idx, &st);
    check("fuse_gp_diagonal_updates");
  }
  if (opt.eigen_share) {
    pass_eigen_share(m, fn_idx, &st);
    check("eigen_share");
  }
  if (opt.vectorize_for_interp) {
    vectorize_for_interp(m, fn_idx, &st, opt.block_loops);
    check("vectorize_for_interp");
  }
  if (opt.dce) {
    pass_dce_and_cleanup(m, fn_idx, &st);
    check("dce_final");
  }
  if (opt.inplace_coalesce) {
    PassOptions o = opt;
    o.store_forward = false;
    pass_forward_stores_and_inplace(m, fn_idx, o, &st);
    check("inplace_coalesce_final");
  }
  return st;
}

int pass_sink_target_add_twosum(Module& m, uint32_t fn_idx) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role != FunctionRole::LogProb) return 0;
  // Sink TargetAdd of scalar addition / 1-output If trees whose leaves are
  // compensated TwoSum For-reduction loops (the shape of stdlib densities
  // called inside user-defined *_lpdf wrappers) directly into TargetAdd
  // inside those loops, enabling kForBlock + kForChunkReduce + FwdBwd fusion.
  const auto is_twosum_for = [&](const FnInfo& I, OpId oi,
                                 ReduceLoopShape* out_shape, int* sum_k,
                                 int* comp_k) -> bool {
    const Op op = m.op(oi);
    if (op.kind != OpKind::For || op.n_out != 2 || op.n_regions != 1 ||
        (op.law & (kForReverse | kLoopPushTrip)) != 0 || op.n_in < 4)
      return false;
    ReduceLoopShape shape;
    if (!match_reduce_loop(m, oi, &shape, &I.def_op)) return false;
    if (shape.carries.size() != 2) return false;
    int sk = -1, ck = -1;
    for (int k = 0; k < 2; ++k) {
      if (shape.carries[(size_t)k].kind == ReduceCarry::kTwoSumSum) sk = k;
      if (shape.carries[(size_t)k].kind == ReduceCarry::kTwoSumComp) ck = k;
    }
    if (sk < 0 || ck < 0 ||
        shape.carries[(size_t)sk].term != shape.carries[(size_t)ck].term)
      return false;
    const ValueId term = shape.carries[(size_t)sk].term;
    if (len(m, term) != 1 || !f64(m, term)) return false;
    for (int k = 0; k < 2; ++k) {
      const ValueId init = m.in(op, 2 + k);
      const OpId id = I.def(init);
      if (!id.valid() || m.op(id).kind != OpKind::Const) return false;
      const double v = m.pool[m.op(id).aux];
      if (v != 0.0 || std::signbit(v)) return false;
    }
    bool pure_body = true;
    walk_region(m, op.region_id(0), [&](OpId boi, RegionId) {
      const Op bo = m.op(boi);
      if (bo.kind == OpKind::TargetAdd || bo.kind == OpKind::Reject ||
          bo.kind == OpKind::FatalError || bo.kind == OpKind::Print ||
          bo.kind == OpKind::Rng || bo.kind == OpKind::CallKernel)
        pure_body = false;
    });
    if (!pure_body) return false;
    if (out_shape) *out_shape = std::move(shape);
    if (sum_k) *sum_k = sk;
    if (comp_k) *comp_k = ck;
    return true;
  };
  const auto is_twosum_add = [&](const FnInfo& I, OpId add_oi, RegionId r,
                                 OpId* loop_oi_out,
                                 ReduceLoopShape* shape_out) -> bool {
    const Op op = m.op(add_oi);
    if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::Add ||
        op.n_in != 2 || op.n_out != 1)
      return false;
    const ValueId a = m.in(op, 0), b = m.in(op, 1);
    if (a == b || I.n_uses(a) != 1 || I.n_uses(b) != 1) return false;
    const OpId da = I.def(a), db = I.def(b);
    if (!da.valid() || da != db || I.op_region[da.v] != r) return false;
    ReduceLoopShape sh;
    int sk = -1, ck = -1;
    if (!is_twosum_for(I, da, &sh, &sk, &ck)) return false;
    const ValueId s = m.out(m.op(da), sk), c = m.out(m.op(da), ck);
    if (!((a == s && b == c) || (a == c && b == s))) return false;
    if (loop_oi_out) *loop_oi_out = da;
    if (shape_out) *shape_out = std::move(sh);
    return true;
  };
  const auto no_barrier = [&](RegionId r, size_t lo_p, size_t hi_p) -> bool {
    const auto& rops = m.region(r).ops;
    for (size_t p = lo_p + 1; p < hi_p; ++p) {
      bool bad = false;
      const auto chk = [&](OpId xoi) {
        const Op x = m.op(xoi);
        if (x.kind == OpKind::TargetAdd || x.kind == OpKind::FatalError ||
            x.kind == OpKind::Print || x.kind == OpKind::Rng)
          bad = true;
      };
      chk(rops[p]);
      const Op op = m.op(rops[p]);
      for (int k = 0; !bad && k < op.n_regions; ++k)
        walk_region(m, op.region_id(k), [&](OpId xoi, RegionId) { chk(xoi); });
      if (bad) return false;
    }
    return true;
  };
  const std::function<bool(const FnInfo&, ValueId, RegionId, int)>
      leads_to_twosum =
          [&](const FnInfo& I, ValueId v, RegionId r, int depth) -> bool {
    if (depth > 12 || len(m, v) != 1 || !f64(m, v) || I.n_uses(v) != 1)
      return false;
    const OpId d = I.def(v);
    if (!d.valid() || I.op_region[d.v] != r) return false;
    const Op op = m.op(d);
    if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add &&
        op.n_in == 2 && op.n_out == 1) {
      if (is_twosum_add(I, d, r, nullptr, nullptr)) return true;
      return leads_to_twosum(I, m.in(op, 0), r, depth + 1) ||
             leads_to_twosum(I, m.in(op, 1), r, depth + 1);
    }
    if (op.kind == OpKind::If && op.n_out == 1 && op.n_regions == 2) {
      for (int b = 0; b < 2; ++b) {
        const RegionId br = op.region_id(b);
        const auto& bops = m.region(br).ops;
        if (bops.empty() || m.op(bops.back()).kind != OpKind::Yield ||
            m.op(bops.back()).n_in != 1)
          return false;
      }
      for (int b = 0; b < 2; ++b) {
        const RegionId br = op.region_id(b);
        const ValueId yv = m.in(m.op(m.region(br).ops.back()), 0);
        if (leads_to_twosum(I, yv, br, depth + 1)) return true;
      }
    }
    return false;
  };

  // Moving the wrapper's terms into the live target changes where the sums
  // round, and so where they can overflow: with a target of 1e308, a
  // wrapper `normal_lpdf(...) + a + b` at a = 1e308, b = -1e308 returns a
  // finite value, but adding a and b to the target one at a time gives
  // +Inf. The rewrite keeps the nonfinite class of the result only when
  // every value that it moves is bounded, whenever it is finite, by
  // kMaxSafeScaledAbs (derive_facts kMaxAbs). Adding such a value to a
  // finite double cannot overflow (it is far below half an ulp of DBL_MAX),
  // and up to 2^53 of them sum to less than 1e116. Then no partial sum
  // overflows in either order, and both results are nonfinite exactly when
  // the target or one of the values already is, with the same class.
  const auto bounded = [&](const FnInfo& I, ValueId v) {
    return derive_facts(m, I, v, kMaxAbs).max_abs <= kMaxSafeScaledAbs;
  };
  // Whether the tree of v, which Rules 1 and 3 would take apart, has only
  // bounded leaves: the term of each TwoSum loop and every other addend.
  // An If node that is the whole operand of the TargetAdd (depth 0) moves
  // the TargetAdd into its branches unchanged (Rule 2), where the TargetAdd
  // of each branch is checked again. An If node below an addition is
  // different: Rule 1 gives it a TargetAdd of its own, so its result is
  // added to the target before the other addends. Then the yielded value of
  // each arm must pass this check too. Otherwise `TargetAdd(if1 + if2)`,
  // where the arms that are taken yield +1e308 and -1e308, would add +1e308
  // to a target of 1e308 first and give +Inf. `has_loop` says whether the
  // tree reaches a TwoSum loop.
  const std::function<bool(const FnInfo&, ValueId, RegionId, int, bool*)>
      safe_to_split = [&](const FnInfo& I, ValueId v, RegionId r, int depth,
                          bool* has_loop) -> bool {
    if (depth > 12) return false;
    const OpId d = I.def(v);
    if (d.valid() && I.op_region[d.v] == r && I.n_uses(v) == 1 &&
        len(m, v) == 1 && f64(m, v)) {
      const Op op = m.op(d);
      if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add &&
          op.n_in == 2 && op.n_out == 1) {
        OpId loop_oi;
        ReduceLoopShape sh;
        if (is_twosum_add(I, d, r, &loop_oi, &sh)) {
          *has_loop = true;
          return bounded(I, sh.carries[0].term);
        }
        return safe_to_split(I, m.in(op, 0), r, depth + 1, has_loop) &&
               safe_to_split(I, m.in(op, 1), r, depth + 1, has_loop);
      }
      if (op.kind == OpKind::If && leads_to_twosum(I, v, r, depth)) {
        // leads_to_twosum checked that each arm ends in a one-value Yield.
        *has_loop = true;
        if (depth == 0) return true;
        for (int b = 0; b < 2; ++b) {
          const RegionId br = op.region_id(b);
          const ValueId yv = m.in(m.op(m.region(br).ops.back()), 0);
          if (!safe_to_split(I, yv, br, depth + 1, has_loop)) return false;
        }
        return true;
      }
    }
    return bounded(I, v);
  };

  int sunk = 0;
  for (int iter = 0; iter < 64; ++iter) {
    const FnInfo I = analyze(m, fn_idx);
    bool changed = false;
    vector<RegionId> regs;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](RegionId r) { regs.push_back(r); });
    for (RegionId r : regs) {
      if (changed) break;
      const auto rops = m.region(r).ops;
      std::unordered_map<uint32_t, size_t> pos;
      for (size_t p = 0; p < rops.size(); ++p) pos[rops[p].v] = p;
      for (size_t p = 0; p < rops.size() && !changed; ++p) {
        const Op ta = m.op(rops[p]);
        if (ta.kind != OpKind::TargetAdd || ta.n_in != 1) continue;
        const ValueId v = m.in(ta, 0);
        if (!leads_to_twosum(I, v, r, 0)) continue;
        bool has_loop = false;
        if (!safe_to_split(I, v, r, 0, &has_loop) || !has_loop) continue;
        const OpId d = I.def(v);
        const size_t dp = pos.at(d.v);
        if (!no_barrier(r, dp, p)) continue;
        const uint8_t ta_flags = (uint8_t)(ta.flags | kCompensated | kEffect);
        const Op dop = m.op(d);
        // Rule 3: TargetAdd(s + c) where (s, c) is a TwoSum For loop.
        OpId loop_oi;
        ReduceLoopShape sh;
        if (is_twosum_add(I, d, r, &loop_oi, &sh)) {
          const size_t lp = pos.at(loop_oi.v);
          if (!no_barrier(r, lp, p)) continue;
          const Op lop = m.op(loop_oi);
          const RegionId old_br = lop.region_id(0);
          const ValueId lo = m.in(lop, 0), hi = m.in(lop, 1);
          const ValueId iv = m.region(old_br).args[0];
          const ValueId term = sh.carries[0].term;
          std::unordered_set<uint32_t> red_set;
          for (OpId roi : sh.reduction_ops) red_set.insert(roi.v);
          const RegionId new_br{(uint32_t)m.regions.size()};
          m.regions.emplace_back();
          m.region(new_br).args = {iv};
          for (OpId boi : m.region(old_br).ops) {
            if (red_set.count(boi.v) || m.op(boi).kind == OpKind::Yield)
              continue;
            m.region(new_br).ops.push_back(boi);
          }
          m.region(new_br).ops.push_back(
              add_op(m, OpKind::TargetAdd, 0, {term}, {}, 0, 0, ta_flags));
          m.region(new_br).ops.push_back(add_op(m, OpKind::Yield, 0, {}, {}));
          Op fl = lop;
          fl.n_in = 2;
          fl.first_in = (uint32_t)m.operands.size();
          m.operands.push_back(lo);
          m.operands.push_back(hi);
          fl.n_out = 0;
          fl.first_out = (uint32_t)m.operands.size();
          fl.law = (uint8_t)(lop.law | kForBlock);
          fl.n_regions = 1;
          fl.first_region = new_br.v;
          const OpId new_loop = m.add_op(fl);
          vector<OpId> out;
          out.reserve(rops.size());
          for (size_t q = 0; q < rops.size(); ++q) {
            if (q == lp)
              out.push_back(new_loop);
            else if (q == dp || q == p)
              continue;
            else
              out.push_back(rops[q]);
          }
          m.region(r).ops = std::move(out);
          changed = true;
          ++sunk;
          break;
        }
        // Rule 2: TargetAdd(If(cond) { Yield(a) } else { Yield(b) }).
        if (dop.kind == OpKind::If && dop.n_out == 1 && dop.n_regions == 2) {
          for (int b = 0; b < 2; ++b) {
            const RegionId br = dop.region_id(b);
            auto& bops = m.region(br).ops;
            const ValueId yv = m.in(m.op(bops.back()), 0);
            bops.pop_back();
            bops.push_back(
                add_op(m, OpKind::TargetAdd, 0, {yv}, {}, 0, 0, ta_flags));
            bops.push_back(add_op(m, OpKind::Yield, 0, {}, {}));
          }
          Op ni = dop;
          ni.n_out = 0;
          ni.first_out = (uint32_t)m.operands.size();
          const OpId new_if = m.add_op(ni);
          vector<OpId> out;
          out.reserve(rops.size());
          for (size_t q = 0; q < rops.size(); ++q) {
            if (q == dp)
              out.push_back(new_if);
            else if (q == p)
              continue;
            else
              out.push_back(rops[q]);
          }
          m.region(r).ops = std::move(out);
          changed = true;
          ++sunk;
          break;
        }
        // Rule 1: TargetAdd(a + b) -> TargetAdd(a); TargetAdd(b).
        if (dop.kind == OpKind::Binary && (BinaryOp)dop.sub == BinaryOp::Add) {
          const ValueId a = m.in(dop, 0), b = m.in(dop, 1);
          const bool la = leads_to_twosum(I, a, r, 0);
          const bool lb = leads_to_twosum(I, b, r, 0);
          ValueId first = a, second = b;
          if (!la && lb) {
            first = b;
            second = a;
          } else if (la && lb) {
            const size_t pa = pos.at(I.def(a).v), pb = pos.at(I.def(b).v);
            if (pb < pa) {
              first = b;
              second = a;
            }
          }
          const OpId ta1 =
              add_op(m, OpKind::TargetAdd, 0, {first}, {}, 0, 0, ta_flags);
          const OpId ta2 =
              add_op(m, OpKind::TargetAdd, 0, {second}, {}, 0, 0, ta_flags);
          vector<OpId> out;
          out.reserve(rops.size() + 1);
          for (size_t q = 0; q < rops.size(); ++q) {
            if (q == dp) continue;
            if (q == p) {
              out.push_back(ta1);
              out.push_back(ta2);
            } else {
              out.push_back(rops[q]);
            }
          }
          m.region(r).ops = std::move(out);
          changed = true;
          ++sunk;
          break;
        }
      }
    }
    if (!changed) break;
  }
  if (sunk > 0) {
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "sink_target_add_twosum");
  }
  return sunk;
}

namespace {}  // namespace
namespace pass_detail {
bool is_hoistable_unary_kernel(const KernelSite& s, int64_t u_len) {
  if (s.stateful || s.make_state != nullptr || s.dyn_lengths != 0 ||
      s.may_throw || !s.idata.empty() || s.udata != nullptr || s.n_in != 1 ||
      s.in_len[0] != s.out_len)
    return false;
  switch (s.opcode) {
    case OP_EXPV:
    case OP_LOGV:
    case OP_TANHV:
    case OP_SQRT:
    case OP_SQUARE:
    case OP_NEG:
      return s.variant == 0;
    case OP_INV_LOGIT:
    case OP_LOGIT:
      return s.variant == kUnaryScalarExact || (s.variant == 0 && u_len > 1);
    default:
      return s.variant == 0 && is_table_unary(s.opcode);
  }
}
}  // namespace pass_detail
namespace {

// Upper bound on max_i |adj(v)[i]| proven structurally from forward uses of v,
// or +inf when unknown/unbounded. Used to ensure hoisting a
// unary op past Gather cannot overflow scatter_sum(seed) before multiplying by
// the unary derivative (e.g. sum(1e308 * (log(gather(x, idx)) - log(1e308)))).
// Note: we intentionally allow regrouping sum_i(seed_i * f'(x[j])) into
// (sum_i seed_i) * f'(x[j]) for unbounded-derivative unary ops (such as log,
// sqrt, exp, asin). On singular boundary inputs where f'(x[j]) = +-inf and some
// lane seed_i == 0 while sum_i seed_i != 0, hoisting yields +-inf (the true
// one-sided derivative limit) instead of IEEE 0 * inf = NaN; both non-finite
// gradients reject identically during HMC/NUTS sampling.
double max_seed_bound(const Module& m, uint32_t fn_idx, const FnInfo& I,
                      ValueId root) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  constexpr int kMaxDepth = 32;
  const Function& fn = m.functions.at(fn_idx);
  std::unordered_map<uint32_t, double> memo;

  auto is_result = [&](ValueId v) -> bool {
    for (ValueId r : fn.results)
      if (r == v) return true;
    return false;
  };

  auto const_max_abs = [&](ValueId v) -> double {
    if (m.type(v).size_class != SizeClass::Static) return kInf;
    const double* p = const_data(m, I, v);
    if (!p) return kInf;
    const int64_t n = len(m, v);
    double mx = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      if (!std::isfinite(p[i])) return kInf;
      mx = std::max(mx, std::fabs(p[i]));
    }
    return mx;
  };

  auto const_max_inv = [&](ValueId v) -> double {
    if (m.type(v).size_class != SizeClass::Static) return kInf;
    const double* p = const_data(m, I, v);
    if (!p) return kInf;
    const int64_t n = len(m, v);
    double mx = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      const double inv = std::fabs(1.0 / p[i]);
      if (!std::isfinite(inv)) return kInf;
      mx = std::max(mx, inv);
    }
    return mx;
  };

  // Returns true if region `use_r` is inside `def_r` without crossing any loop
  // (For/While) boundary, so each use executes at most once per evaluation of
  // v.
  auto single_trip_nested = [&](RegionId use_r, RegionId def_r) -> bool {
    RegionId r = use_r;
    for (int guard = 0; r.valid() && guard < 1 << 16; ++guard) {
      if (r == def_r) return true;
      const OpId owner = I.region_owner[r.v];
      if (!owner.valid() || m.op(owner).kind != OpKind::If) return false;
      r = I.region_parent[r.v];
    }
    return false;
  };

  std::function<double(ValueId, int)> bound_of = [&](ValueId v,
                                                     int depth) -> double {
    if (depth > kMaxDepth || is_result(v)) return kInf;
    const auto it = memo.find(v.v);
    if (it != memo.end()) return it->second < 0.0 ? kInf : it->second;
    memo[v.v] = -1.0;

    const RegionId def_r = I.region_of(v);
    const bool v_static = m.type(v).size_class == SizeClass::Static;
    const int64_t lv = v_static ? len(m, v) : -1;
    double total = 0.0;

    for (const auto& u : I.users[v.v]) {
      const OpId u_oi = u.first;
      const Op uop = m.op(u_oi);
      const int k = u.second;
      if (!single_trip_nested(I.op_region[u_oi.v], def_r)) {
        total = kInf;
        break;
      }

      double contrib = kInf;
      switch (uop.kind) {
        case OpKind::TargetAdd:
          contrib = 1.0;
          break;
        case OpKind::Cmp:
        case OpKind::CheckIndex:
        case OpKind::Print:
        case OpKind::Reject:
        case OpKind::FatalError:
          contrib = 0.0;
          break;
        case OpKind::Copy:
        case OpKind::Reshape:
        case OpKind::Concat:
          contrib = bound_of(m.out(uop, 0), depth + 1);
          break;
        case OpKind::Broadcast: {
          const ValueId out = m.out(uop, 0);
          if (m.type(out).size_class == SizeClass::Static) {
            contrib = (double)len(m, out) * bound_of(out, depth + 1);
          }
          break;
        }
        case OpKind::Extract:
          contrib = (k == 0) ? bound_of(m.out(uop, 0), depth + 1) : 0.0;
          break;
        case OpKind::Insert:
          // Insert operands are (base, idx..., val): only base (0) and the
          // inserted value (n_in - 1) receive adjoints; index operands do not.
          contrib = (k == 0 || k + 1 == uop.n_in)
                        ? bound_of(m.out(uop, 0), depth + 1)
                        : 0.0;
          break;
        case OpKind::Gather: {
          if (k != 0) {
            contrib = 0.0;
          } else {
            const ValueId out = m.out(uop, 0);
            if (m.type(out).size_class == SizeClass::Static) {
              contrib = (double)len(m, out) * bound_of(out, depth + 1);
            }
          }
          break;
        }
        case OpKind::Select:
          contrib = (k == 0) ? 0.0 : bound_of(m.out(uop, 0), depth + 1);
          break;
        case OpKind::Unary: {
          const ValueId out = m.out(uop, 0);
          // An invalid opcode (Count_ or past it) falls through to +Inf.
          if (uop.sub < static_cast<uint32_t>(UnaryOp::Count_) &&
              !unary_has_pullback((UnaryOp)uop.sub)) {
            contrib = 0.0;  // no adjoint reaches the operand
            break;
          }
          switch ((UnaryOp)uop.sub) {
            case UnaryOp::Neg:
            case UnaryOp::Fabs:
            case UnaryOp::Tanh:
            case UnaryOp::Sin:
            case UnaryOp::Cos:
            case UnaryOp::Atan:
            case UnaryOp::InvLogit:
              contrib = bound_of(out, depth + 1);
              break;
            default:
              contrib = kInf;
              break;
          }
          break;
        }
        case OpKind::Binary: {
          const ValueId out = m.out(uop, 0);
          double bcast = 1.0;
          if (v_static && lv == 1 &&
              m.type(out).size_class == SizeClass::Static && len(m, out) > 1) {
            bcast = (double)len(m, out);
          } else if (!v_static || m.type(out).size_class != SizeClass::Static) {
            break;
          }
          switch ((BinaryOp)uop.sub) {
            case BinaryOp::Add:
            case BinaryOp::Sub:
            case BinaryOp::LogSumExp:
            case BinaryOp::Fmax:
            case BinaryOp::Fmin:
              contrib = bcast * bound_of(out, depth + 1);
              break;
            case BinaryOp::Mul: {
              const double scale = const_max_abs(m.in(uop, 1 - k));
              if (std::isfinite(scale))
                contrib = bcast * scale * bound_of(out, depth + 1);
              break;
            }
            case BinaryOp::Div: {
              if (k == 0) {
                const double scale = const_max_inv(m.in(uop, 1));
                if (std::isfinite(scale))
                  contrib = bcast * scale * bound_of(out, depth + 1);
              }
              break;
            }
            default:
              contrib = kInf;
              break;
          }
          break;
        }
        case OpKind::Ternary: {
          const ValueId out = m.out(uop, 0);
          if (!v_static || m.type(out).size_class != SizeClass::Static) break;
          const double bcast =
              (lv == 1 && len(m, out) > 1) ? (double)len(m, out) : 1.0;
          if ((TernaryOp)uop.sub == TernaryOp::Fma) {
            if (k == 2) {
              contrib = bcast * bound_of(out, depth + 1);
            } else if (k == 0 || k == 1) {
              const double scale = const_max_abs(m.in(uop, 1 - k));
              if (std::isfinite(scale))
                contrib = bcast * scale * bound_of(out, depth + 1);
            }
          }
          break;
        }
        case OpKind::Reduce: {
          const ValueId out = m.out(uop, 0);
          switch ((ReduceOp)uop.sub) {
            case ReduceOp::Sum:
            case ReduceOp::Max:
            case ReduceOp::Min:
            case ReduceOp::LogSumExp:
              contrib = bound_of(out, depth + 1);
              break;
            default:
              contrib = kInf;
              break;
          }
          break;
        }
        case OpKind::CallKernel: {
          if ((KernelCall)uop.sub != KernelCall::Forward || uop.n_out != 1)
            break;
          const KernelSite& s = m.site(uop.site_id());
          if (k < 6 && ((s.adjoint_mask >> k) & 1u) == 0) {
            contrib = 0.0;
            break;
          }
          if (s.dyn_lengths != 0) break;
          const ValueId out = m.out(uop, 0);
          if (!v_static || m.type(out).size_class != SizeClass::Static) break;
          const double bcast =
              (lv == 1 && len(m, out) > 1) ? (double)len(m, out) : 1.0;
          switch (s.opcode) {
            case OP_SUM_VEC:
            case OP_MEAN:
            case OP_LOG_SUM_EXP:
            case OP_NEG:
              contrib = bound_of(out, depth + 1);
              break;
            case OP_REDUCE_ROWS:
              if (s.variant < (uint8_t)ReduceOp::Count_)
                contrib = bound_of(out, depth + 1);
              break;
            case OP_ADD:
            case OP_ADD_N:
            case OP_SUB:
            case OP_LSE2:
              contrib = bcast * bound_of(out, depth + 1);
              break;
            case OP_MUL:
              if (uop.n_in == 2) {
                const double scale = const_max_abs(m.in(uop, 1 - k));
                if (std::isfinite(scale))
                  contrib = bcast * scale * bound_of(out, depth + 1);
              }
              break;
            case OP_GATHER:
              if (k == 0)
                contrib = (double)len(m, out) * bound_of(out, depth + 1);
              break;
            default:
              contrib = kInf;
              break;
          }
          break;
        }
        case OpKind::Yield: {
          const RegionId yr = I.op_region[u_oi.v];
          const OpId owner = I.region_owner[yr.v];
          if (owner.valid() && m.op(owner).kind == OpKind::If &&
              k < m.op(owner).n_out) {
            contrib = bound_of(m.out(m.op(owner), k), depth + 1);
          }
          break;
        }
        default:
          contrib = kInf;
          break;
      }

      if (!std::isfinite(contrib)) {
        total = kInf;
        break;
      }
      total += contrib;
      if (!std::isfinite(total)) {
        total = kInf;
        break;
      }
    }

    memo[v.v] = total;
    return total;
  };

  return bound_of(root, 0);
}

}  // namespace

int pass_hoist_unary_past_gather(Module& m, uint32_t fn_idx) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;

  // Safe ceiling for ny * max_seed_bound(y): keeps
  // scatter_sum(seed) > 200 orders of magnitude below DBL_MAX (~1.8e308).
  constexpr double kMaxSafeSeedSum = 1e100;

  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, OpId> region_for;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && op.n_regions == 1)
      region_for[op.region_id(0).v] = oi;
  }
  std::unordered_map<uint32_t, vector<OpId>> before;
  // Deduplicate identical remap index tables (e.g., all K topics in ldaK
  // share the same doc[] / w[] remap indices) and their tiled slices.
  std::map<std::pair<uint32_t, vector<int32_t>>, ValueId> remap_const_cache;
  std::map<std::tuple<uint32_t, uint32_t, uint32_t, int64_t>, ValueId>
      tile_remap_cache;
  int hoisted = 0;

  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.n_in != 1 || op.n_out != 1 || op.n_regions != 0 || op_is_pinned(op))
      continue;

    const bool is_unary_op =
        op.kind == OpKind::Unary && (UnaryOp)op.sub != UnaryOp::Not &&
        (UnaryOp)op.sub != UnaryOp::INeg && (UnaryOp)op.sub != UnaryOp::IAbs;
    const bool is_unary_kernel = op.kind == OpKind::CallKernel &&
                                 (KernelCall)op.sub == KernelCall::Forward;
    if (!is_unary_op && !is_unary_kernel) continue;

    const ValueId g_val = m.in(op, 0);
    const ValueId y = m.out(op, 0);
    if (m.type(g_val).elem != Elem::F64 || m.type(y).elem != Elem::F64 ||
        m.type(g_val).size_class != SizeClass::Static ||
        m.type(y).size_class != SizeClass::Static)
      continue;
    const int64_t ny = len(m, y);
    if (ny <= 1 || len(m, g_val) != ny || !fits_i32(ny)) continue;

    const OpId g_oi = I.def(g_val);
    if (!g_oi.valid()) continue;
    const Op g_op = m.op(g_oi);

    ValueId x;
    ValueId orig_idx;
    ValueId dyn_start;
    OpId hoist_before = oi;
    int64_t total_ny = ny;
    int64_t visited_terms = ny;
    int64_t seed_terms = ny;
    vector<int32_t> at;
    vector<uint8_t> visited_mask;
    if (g_op.kind == OpKind::Gather && !(g_op.law & kGatherRun) &&
        g_op.n_in == 2 && g_op.n_out == 1 && g_op.n_regions == 0) {
      x = m.in(g_op, 0);
      orig_idx = m.in(g_op, 1);
      if (m.type(x).elem != Elem::F64 ||
          m.type(x).size_class != SizeClass::Static || len(m, orig_idx) != ny)
        continue;
      const int64_t nx = len(m, x);
      if (nx <= 0 || !fits_i32(nx)) continue;
      const double* p = const_data(m, I, orig_idx);
      if (!p) {
        // Strip-mined tile Gather: orig_idx = Gather(kGatherRun, all_idx,
        // dyn_start) inside a positive-trip For loop where x and all_idx are
        // loop-invariant and dyn_start is affine in the loop iv with every
        // executed slice proven in bounds of all_idx.
        const OpId idx_oi = I.def(orig_idx);
        const auto rf = region_for.find(I.op_region[oi.v].v);
        if (!idx_oi.valid() || rf == region_for.end()) continue;
        const Op idx_op = m.op(idx_oi);
        if (idx_op.kind != OpKind::Gather || !(idx_op.law & kGatherRun) ||
            idx_op.n_in != 2 || idx_op.n_out != 1 || idx_op.n_regions != 0)
          continue;
        const ValueId all_idx = m.in(idx_op, 0);
        const ValueId start_v = m.in(idx_op, 1);
        const OpId loop_oi = rf->second;
        const Op loop = m.op(loop_oi);
        int64_t lo = 0, hi = -1;
        Affine a;
        if (!for_bounds(m, I, loop, &lo, &hi) || hi < lo ||
            m.region(loop, 0).args.empty() || !affine_of(m, I, start_v, &a) ||
            a.iv != m.region(loop, 0).args[0].v)
          continue;
        const RegionId body_r = I.op_region[oi.v];
        if (!I.region_of(x).valid() || I.within(I.region_of(x), body_r) ||
            !I.region_of(all_idx).valid() ||
            I.within(I.region_of(all_idx), body_r))
          continue;
        p = const_data(m, I, all_idx);
        total_ny = len(m, all_idx);
        if (!p || total_ny < ny || !fits_i32(total_ny)) continue;
        const int64_t s_lo = a.coef * lo + a.off;
        const int64_t s_hi = a.coef * hi + a.off;
        const int64_t s_min = std::min(s_lo, s_hi);
        const int64_t s_max = std::max(s_lo, s_hi);
        if (s_min < 0 || s_max + ny > total_ny) continue;
        dyn_start = start_v;
        hoist_before = loop_oi;
        const int64_t trips = hi - lo + 1;
        visited_terms =
            (ny > 0 && trips > INT64_MAX / ny) ? INT64_MAX : trips * ny;
        seed_terms = std::max(total_ny, visited_terms);
        visited_mask.assign((size_t)total_ny, 0);
        if (a.coef == 0) {
          for (int64_t k = 0; k < ny; ++k)
            visited_mask[(size_t)(a.off + k)] = 1;
        } else if (std::abs(a.coef) <= ny) {
          for (int64_t k = s_min; k < s_max + ny; ++k)
            visited_mask[(size_t)k] = 1;
        } else {
          for (int64_t t = lo; t <= hi; ++t) {
            const int64_t base = a.coef * t + a.off;
            for (int64_t k = 0; k < ny; ++k)
              visited_mask[(size_t)(base + k)] = 1;
          }
        }
      }
      at.assign((size_t)total_ny, 0);
      bool ok = true;
      for (int64_t k = 0; ok && k < total_ny; ++k) {
        if (!visited_mask.empty() && !visited_mask[(size_t)k]) continue;
        const auto j = narrow<int32_t>(p[k]);
        ok = j && *j >= 0 && *j < nx;
        if (ok) at[(size_t)k] = *j;
      }
      if (!ok) continue;
    } else if (g_op.kind == OpKind::CallKernel &&
               (KernelCall)g_op.sub == KernelCall::Forward && g_op.n_in == 1 &&
               g_op.n_out == 1 && g_op.n_regions == 0) {
      const KernelSite& gs = m.site(g_op.site_id());
      if (gs.opcode != OP_GATHER ||
          (gs.variant != 0 && gs.variant != 1 && gs.variant != 6) ||
          gs.n_in != 1 || (int64_t)gs.idata.size() != ny)
        continue;
      x = m.in(g_op, 0);
      if (m.type(x).elem != Elem::F64 ||
          m.type(x).size_class != SizeClass::Static)
        continue;
      const int64_t nx = len(m, x);
      if (nx <= 0 || !fits_i32(nx)) continue;
      at = gs.idata;
      bool ok = true;
      for (int64_t k = 0; ok && k < ny; ++k)
        ok = at[(size_t)k] >= 0 && at[(size_t)k] < nx;
      if (!ok) continue;
    } else {
      continue;
    }

    // Reverse-mode safety: hoisting regroups scatter_sum(seed[i] * f'(x[idx]))
    // into scatter_sum(seed[i]) * f'(x[j]). Inactive x has no pullback; for
    // active x, require a structurally proven upper bound on sum_i |seed[i]|
    // so scatter_sum(seed) cannot overflow DBL_MAX.
    if (I.act(x)) {
      const double sb = max_seed_bound(m, fn_idx, I, y);
      if (!std::isfinite(sb) ||
          sb * static_cast<double>(seed_terms) > kMaxSafeSeedSum)
        continue;
    }

    // Deduplicate referenced indices with O(total_ny) storage (independent of
    // source size nx) so large tables with a small repeated subset U are
    // admitted. For tiled gathers, collect only indices from actually visited
    // elements so unvisited entries of x are never evaluated.
    const int64_t nx = len(m, x);
    vector<int32_t> unique_idx;
    if (visited_mask.empty()) {
      unique_idx = at;
    } else {
      unique_idx.reserve((size_t)total_ny);
      for (int64_t k = 0; k < total_ny; ++k)
        if (visited_mask[(size_t)k]) unique_idx.push_back(at[(size_t)k]);
    }
    std::sort(unique_idx.begin(), unique_idx.end());
    unique_idx.erase(std::unique(unique_idx.begin(), unique_idx.end()),
                     unique_idx.end());
    const int64_t u_len = (int64_t)unique_idx.size();
    // Profitability: full coverage (U == nx) needs no pre-gather and wins
    // whenever U < visited_terms; partial coverage (U < nx) adds a compact
    // pre-gather and index remap, so require at least a 2x reduction
    // (2 * U <= visited_terms) to amortize the extra gather (validated on
    // ldaK2 / ldaK5 and gather-heavy models).
    if (u_len <= 0 || u_len >= visited_terms) continue;
    if (u_len < nx && u_len * 2 > visited_terms) continue;

    KernelSite new_site;
    if (is_unary_kernel) {
      const KernelSite& s = m.site(op.site_id());
      if (!is_hoistable_unary_kernel(s, u_len)) continue;
      if (!bind_kernel_site(s.opcode, s.variant, {u_len}, u_len, {}, nullptr,
                            &new_site))
        continue;
      new_site.adjoint_mask = s.adjoint_mask;
      new_site.may_throw = s.may_throw;
      new_site.primal_read_mask = s.primal_read_mask;
    }

    auto& ins_pre = before[hoist_before.v];
    ValueId unary_in = x;
    Type z_type = m.type(x);
    z_type.flags = m.type(y).flags;
    ValueId gather_idx = orig_idx;

    if (u_len < nx) {
      // Compact pre-gather on only the distinct referenced indices so that
      // unreferenced elements of x are never evaluated by the unary op.
      bool is_run = true;
      for (int64_t k = 1; is_run && k < u_len; ++k)
        is_run = unique_idx[(size_t)k] == unique_idx[0] + k;

      Type u_type = Type::vec((int32_t)u_len, Elem::F64);
      u_type.flags = m.type(g_val).flags;
      const ValueId u_val = add_value(m, u_type);
      if (is_run) {
        const double start_d = (double)unique_idx[0];
        const auto c_start = new_const(m, Type::scalar(Elem::I32), &start_d);
        ins_pre.push_back(c_start.first);
        ins_pre.push_back(add_op(m, OpKind::Gather, 0, {x, c_start.second},
                                 {u_val}, 0, kGatherRun, 0));
      } else {
        vector<double> uniq_d((size_t)u_len);
        for (int64_t k = 0; k < u_len; ++k)
          uniq_d[(size_t)k] = (double)unique_idx[(size_t)k];
        const auto c_uniq =
            new_const(m, Type::vec((int32_t)u_len, Elem::I32), uniq_d.data());
        ins_pre.push_back(c_uniq.first);
        ins_pre.push_back(
            add_op(m, OpKind::Gather, 0, {x, c_uniq.second}, {u_val}, 0, 0, 0));
      }

      unary_in = u_val;
      z_type = Type::vec((int32_t)u_len, Elem::F64);
      z_type.flags = m.type(y).flags;

      vector<int32_t> remap_i((size_t)total_ny, 0);
      for (int64_t k = 0; k < total_ny; ++k) {
        if (!visited_mask.empty() && !visited_mask[(size_t)k]) continue;
        const auto it = std::lower_bound(unique_idx.begin(), unique_idx.end(),
                                         at[(size_t)k]);
        remap_i[(size_t)k] = (int32_t)(it - unique_idx.begin());
      }
      ValueId& c_remap_val = remap_const_cache[{hoist_before.v, remap_i}];
      if (!c_remap_val.valid()) {
        vector<double> remap_d(remap_i.begin(), remap_i.end());
        const auto c_remap = new_const(
            m, Type::vec((int32_t)total_ny, Elem::I32), remap_d.data());
        ins_pre.push_back(c_remap.first);
        c_remap_val = c_remap.second;
      }
      if (dyn_start.valid()) {
        ValueId& tile_remap = tile_remap_cache[{
            I.op_region[oi.v].v, c_remap_val.v, dyn_start.v, ny}];
        if (!tile_remap.valid()) {
          tile_remap = add_value(m, Type::vec((int32_t)ny, Elem::I32));
          before[oi.v].push_back(add_op(m, OpKind::Gather, 0,
                                        {c_remap_val, dyn_start}, {tile_remap},
                                        0, kGatherRun, 0));
        }
        gather_idx = tile_remap;
      } else {
        gather_idx = c_remap_val;
      }
    } else if (!gather_idx.valid()) {
      vector<double> idx_d((size_t)ny);
      for (int64_t k = 0; k < ny; ++k) idx_d[(size_t)k] = (double)at[(size_t)k];
      const auto c_idx =
          new_const(m, Type::vec((int32_t)ny, Elem::I32), idx_d.data());
      ins_pre.push_back(c_idx.first);
      gather_idx = c_idx.second;
    }

    const ValueId z_val = add_value(m, z_type);
    if (is_unary_op) {
      ins_pre.push_back(add_op(m, OpKind::Unary, op.sub, {unary_in}, {z_val},
                               op.aux, op.law,
                               (uint8_t)(op.flags & ~kMayThrow)));
    } else {
      m.sites.push_back(std::move(new_site));
      const uint32_t site_id = (uint32_t)m.sites.size() - 1;
      ins_pre.push_back(add_op(m, OpKind::CallKernel,
                               (uint16_t)KernelCall::Forward, {unary_in},
                               {z_val}, site_id, 0, 0));
    }

    set_ins(m, oi, {z_val, gather_idx});
    Op g = m.op(oi);
    g.kind = OpKind::Gather;
    g.sub = 0;
    g.aux = 0;
    g.law = 0;
    g.flags = (uint8_t)(g.flags & ~kMayThrow);
    m.replace_op(oi, g);
    ++hoisted;
  }

  if (!before.empty()) {
    for (RegionId r : I.regions) {
      vector<OpId> out;
      out.reserve(m.region(r).ops.size());
      for (OpId oi : m.region(r).ops) {
        const auto it = before.find(oi.v);
        if (it != before.end())
          out.insert(out.end(), it->second.begin(), it->second.end());
        out.push_back(oi);
      }
      m.region(r).ops = std::move(out);
    }
    pass_dce_and_cleanup(m, fn_idx);
  }
  return hoisted;
}

int pass_lower_pow_int(Module& m, uint32_t fn_idx) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;

  // Thresholds tuned against scalar JIT inlining vs kernel-call overhead:
  // lengths < 4 stay scalarized inline in JIT, while exponents <= 32 bound
  // binary exponentiation to <= 5 squarings + <= 5 multiplies per element
  // (measured on dogs_nonhierarchical and polynomial-power models).
  constexpr int64_t kPowIntMinLen = 4;
  constexpr int kPowIntMaxExp = 32;
  const FnInfo I = analyze(m, fn_idx);
  int lowered = 0;

  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.n_in != 2 || op.n_out != 1 || op.n_regions != 0 || op_is_pinned(op))
      continue;

    if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::Pow)
      continue;
    const uint8_t pow_law = op.law;
    const uint8_t adj_mask = 0x1;

    const ValueId a = m.in(op, 0);
    const ValueId b = m.in(op, 1);
    const ValueId y = m.out(op, 0);
    if (m.type(a).elem != Elem::F64 || m.type(b).elem != Elem::F64 ||
        m.type(y).elem != Elem::F64 ||
        m.type(a).size_class != SizeClass::Static ||
        m.type(b).size_class != SizeClass::Static ||
        m.type(y).size_class != SizeClass::Static)
      continue;
    const int64_t ny = len(m, y);
    const int64_t na = len(m, a);
    const int64_t nb = len(m, b);
    if (ny < kPowIntMinLen || na != ny || (nb != ny && nb != 1)) continue;
    if (I.act(b)) continue;

    const double* bp = const_data(m, I, b);
    if (!bp) continue;
    vector<int32_t> exps((size_t)nb);
    bool ok = true;
    for (int64_t k = 0; ok && k < nb; ++k) {
      const double d = bp[k];
      if (!(d >= 0.0 && d <= (double)kPowIntMaxExp && std::floor(d) == d)) {
        ok = false;
      } else {
        exps[(size_t)k] = (int32_t)d;
      }
    }
    if (!ok) continue;

    // Variant layout: bit 0 = scalar exponent broadcast, bits 1..2 = full
    // PowZeroBaseLaw (kPowZeroBaseGuarded / Scalar / Matrix).
    const uint8_t variant =
        (uint8_t)((nb == 1 ? 1u : 0u) | ((pow_law & 0x3u) << 1));
    KernelSite s;
    if (!bind_kernel_site(OP_POW_INT, variant, {ny}, ny, std::move(exps),
                          nullptr, &s))
      continue;
    s.adjoint_mask = I.act(a) ? adj_mask : 0;
    s.may_throw = false;
    s.primal_read_mask = 0x1;
    m.sites.push_back(std::move(s));

    set_ins(m, oi, {a});
    Op k = m.op(oi);
    k.kind = OpKind::CallKernel;
    k.sub = (uint16_t)KernelCall::Forward;
    k.aux = (uint32_t)m.sites.size() - 1;
    k.law = 0;
    k.flags = (uint8_t)(k.flags & ~kMayThrow);
    m.replace_op(oi, k);
    ++lowered;
  }

  return lowered;
}

// A Gather of an active real container at constant indices
// becomes a call of the OP_GATHER kernel, which the graph engine ran for
// the same op. The forward copies the same elements. The kernel's pullback
// adds the adjoints that one source element receives in ascending order,
// in a register over each run of equal indices, or by scatter_add's
// compensated sum when the indices outnumber the source 32 to 1
// (gather_bwd); the Gather's pullback adds them one at a time in descending
// order. The kernel reads its indices as integers and does not check them,
// so every index must be in range, and the call cannot throw.
//
// It runs last, after every pass that reads a Gather (GLM fusion, the run
// dots, CSE and the loop vectorizer). A short Gather stays: generated code
// copies a few elements faster than it calls a kernel.
int pass_gather_kernels(Module& m, uint32_t fn_idx) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;
  constexpr int64_t kMinLen = 16;
  // Each call counts toward the generated code's limit on kernel calls
  // outside loops; a few hundred long gathers are far below it.
  constexpr int kMaxCalls = 256;
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, OpId> region_for;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && op.n_regions == 1)
      region_for[op.region_id(0).v] = oi;
  }
  std::unordered_map<uint32_t, vector<OpId>> before;
  vector<std::pair<uint32_t, uint32_t>> emitted_sites;
  vector<OpId> deferred_tails;
  std::unordered_set<uint32_t> comp_sources;
  int n = 0;
  bool any_tiled = false;
  auto try_lower_gather = [&](OpId oi, bool force_comp_tail) -> void {
    if (n >= kMaxCalls) return;
    const Op op = m.op(oi);
    if (op.kind != OpKind::Gather || (op.law & kGatherRun) || op.n_in != 2 ||
        op.n_out != 1 || op.n_regions != 0)
      return;
    const ValueId x = m.in(op, 0), idx = m.in(op, 1), y = m.out(op, 0);
    const int64_t size = len(m, x), ny = len(m, y);
    if (m.type(x).elem != Elem::F64 || m.type(y).elem != Elem::F64 ||
        !I.act(x) || len(m, idx) != ny || !fits_i32(size))
      return;
    if (!force_comp_tail && ny < kMinLen) {
      if (ny >= 2) deferred_tails.push_back(oi);
      return;
    }
    if (force_comp_tail && (ny < 2 || !comp_sources.count(x.v))) return;
    ValueId dyn_start;
    int64_t total_ny = ny;
    int64_t tile_lo = 0, tile_hi = 0;
    Affine tile_affine{};
    const double* p = const_data(m, I, idx);
    if (!p) {
      if (force_comp_tail) return;
      // Tiled Gather: idx = Gather(kGatherRun, all_idx, dyn_start) inside a
      // static-bounds For loop where dyn_start is affine in the loop iv and
      // proven in [0, total_ny - ny] for every trip.
      const OpId idx_oi = I.def(idx);
      const auto rf = region_for.find(I.op_region[oi.v].v);
      if (!idx_oi.valid() || rf == region_for.end()) return;
      const Op idx_op = m.op(idx_oi);
      if (idx_op.kind != OpKind::Gather || !(idx_op.law & kGatherRun) ||
          idx_op.n_in != 2 || idx_op.n_out != 1 || idx_op.n_regions != 0)
        return;
      const ValueId all_idx = m.in(idx_op, 0);
      const ValueId start_v = m.in(idx_op, 1);
      const Op loop = m.op(rf->second);
      int64_t lo = 0, hi = -1;
      Affine a;
      if (!for_bounds(m, I, loop, &lo, &hi) || hi < lo ||
          m.region(loop, 0).args.empty() || !affine_of(m, I, start_v, &a) ||
          a.iv != m.region(loop, 0).args[0].v)
        return;
      p = const_data(m, I, all_idx);
      total_ny = len(m, all_idx);
      if (!p || total_ny < ny || !fits_i32(total_ny)) return;
      const int64_t s_lo = a.coef * lo + a.off;
      const int64_t s_hi = a.coef * hi + a.off;
      const int64_t s_min = std::min(s_lo, s_hi);
      const int64_t s_max = std::max(s_lo, s_hi);
      if (s_min < 0 || s_max + ny > total_ny) return;
      dyn_start = start_v;
      tile_lo = lo;
      tile_hi = hi;
      tile_affine = a;
    }
    vector<int32_t> at((size_t)total_ny);
    bool ok = true;
    for (int64_t k = 0; ok && k < total_ny; ++k) {
      const auto j = narrow<int32_t>(p[k]);
      ok = j && *j >= 0 && *j < size;
      if (ok) at[(size_t)k] = *j;
    }
    if (!ok) return;
    // A contiguous ascending run stays a Gather with kGatherRun (memcpy in
    // Fwd, contiguous add in Bwd) instead of paying indirect OP_GATHER.
    if (!dyn_start.valid()) {
      bool run = true;
      for (int64_t k = 1; run && k < ny; ++k) run = at[(size_t)k] == at[0] + k;
      if (run) {
        const double start_val = (double)at[0];
        const auto c = new_const(m, Type::scalar(Elem::I32), &start_val);
        before[oi.v].push_back(c.first);
        set_ins(m, oi, {x, c.second});
        Op g = m.op(oi);
        g.law |= kGatherRun;
        g.flags = (uint8_t)(g.flags & ~kMayThrow);
        m.replace_op(oi, g);
        return;
      }
    }
    bool all_same = true;
    bool has_adj_dup = false;
    for (int64_t k = 1; k < total_ny; ++k) {
      if (at[(size_t)k] != at[0]) all_same = false;
      if (at[(size_t)k] == at[(size_t)(k - 1)]) has_adj_dup = true;
    }
    // Keep short standalone all-equal (scalar-spread) static Gathers as IR
    // Gather so reverse AD preserves descending scatter order (kDescending);
    // OP_GATHER accumulates in ascending order. Defer them in case the same
    // source also has a compensated OP_GATHER (e.g. a strip-mined loop tail).
    if (!force_comp_tail && !dyn_start.valid() && all_same &&
        ny <= kPlainSumMax) {
      deferred_tails.push_back(oi);
      return;
    }

    // Choose compensated scatter_add (variant 6 static / variant 5 tiled)
    // whenever total visited elements exceed kPlainSumMax * size OR any single
    // source element is visited more than kPlainSumMax times across all trips.
    const int64_t trips = dyn_start.valid() ? (tile_hi - tile_lo + 1) : 1;
    const int64_t visited_total =
        (ny > 0 && trips > INT64_MAX / ny) ? INT64_MAX : trips * ny;
    bool needs_scatter = force_comp_tail || visited_total > kPlainSumMax * size;
    if (!needs_scatter) {
      int64_t max_mult = 0;
      const auto scan_max_mult = [&](const vector<int32_t>& vals) {
        if (size <= (int64_t)vals.size()) {
          vector<int32_t> counts((size_t)size, 0);
          for (int32_t idx_v : vals)
            max_mult = std::max<int64_t>(max_mult, ++counts[(size_t)idx_v]);
        } else {
          vector<int32_t> sorted = vals;
          std::sort(sorted.begin(), sorted.end());
          int64_t run_len = 0;
          for (size_t k = 0; k < sorted.size(); ++k) {
            run_len = (k > 0 && sorted[k] == sorted[k - 1]) ? run_len + 1 : 1;
            if (run_len > max_mult) max_mult = run_len;
          }
        }
      };
      if (!dyn_start.valid() ||
          (tile_affine.coef == ny && tile_affine.off == -tile_lo * ny &&
           visited_total == total_ny)) {
        scan_max_mult(at);
      } else if (visited_total <= 1000000) {
        if (size <= visited_total) {
          vector<int32_t> counts((size_t)size, 0);
          for (int64_t t = tile_lo; t <= tile_hi; ++t) {
            const int64_t base = tile_affine.coef * t + tile_affine.off;
            for (int64_t k = 0; k < ny; ++k)
              max_mult = std::max<int64_t>(
                  max_mult, ++counts[(size_t)at[(size_t)(base + k)]]);
          }
        } else {
          vector<int32_t> visited;
          visited.reserve((size_t)visited_total);
          for (int64_t t = tile_lo; t <= tile_hi; ++t) {
            const int64_t base = tile_affine.coef * t + tile_affine.off;
            for (int64_t k = 0; k < ny; ++k)
              visited.push_back(at[(size_t)(base + k)]);
          }
          scan_max_mult(visited);
        }
      } else {
        needs_scatter = true;
      }
      if (max_mult > kPlainSumMax) needs_scatter = true;
    }

    KernelSite s;
    const uint8_t variant = dyn_start.valid()
                                ? (needs_scatter ? 5 : (has_adj_dup ? 3 : 4))
                                : (needs_scatter ? 6 : (has_adj_dup ? 0 : 1));
    const vector<int64_t> in_lens =
        dyn_start.valid() ? vector<int64_t>{size, 1} : vector<int64_t>{size};
    if (!bind_kernel_site(OP_GATHER, variant, in_lens, ny, std::move(at),
                          nullptr, &s))
      return;
    s.adjoint_mask = 0x1;
    s.may_throw = false;
    m.sites.push_back(std::move(s));
    if (dyn_start.valid()) {
      set_ins(m, oi, {x, dyn_start});
      any_tiled = true;
    }
    Op g = m.op(oi);
    g.kind = OpKind::CallKernel;
    g.sub = (uint16_t)KernelCall::Forward;
    g.n_in = dyn_start.valid() ? 2 : 1;
    g.aux = (uint32_t)m.sites.size() - 1;
    g.law = 0;
    g.flags = (uint8_t)(g.flags & ~kMayThrow);
    m.replace_op(oi, g);
    emitted_sites.push_back({x.v, g.aux});
    if (variant == 5 || variant == 6) comp_sources.insert(x.v);
    ++n;
  };
  for (OpId oi : I.ops) {
    if (n >= kMaxCalls) break;
    try_lower_gather(oi, false);
  }
  // If any OP_GATHER targeting source `x` uses compensated scatter (variant 5
  // or 6), lower deferred short/all-same static tails targeting `x` and promote
  // every other OP_GATHER targeting `x` to compensated scatter so they share
  // compensation cleanly across tile/tail boundaries.
  if (!comp_sources.empty()) {
    for (OpId oi : deferred_tails) {
      if (n >= kMaxCalls) break;
      try_lower_gather(oi, true);
    }
    for (const auto& [xv, site_idx] : emitted_sites) {
      if (!comp_sources.count(xv)) continue;
      KernelSite& s = m.sites[site_idx];
      if (s.variant == 0 || s.variant == 1)
        s.variant = 6;
      else if (s.variant == 3 || s.variant == 4)
        s.variant = 5;
    }
  }
  if (!before.empty()) {
    for (RegionId r : I.regions) {
      vector<OpId> out;
      out.reserve(m.region(r).ops.size());
      for (OpId oi : m.region(r).ops) {
        const auto it = before.find(oi.v);
        if (it != before.end())
          out.insert(out.end(), it->second.begin(), it->second.end());
        out.push_back(oi);
      }
      m.region(r).ops = std::move(out);
    }
  }
  if (any_tiled) pass_dce_and_cleanup(m, fn_idx);
  return n;
}

namespace {}  // namespace
namespace pass_detail {
ValueId inline_const_i1(Builder& b, bool v) {
  const double d = v ? 1.0 : 0.0;
  const uint32_t at = (uint32_t)b.module().pool.size();
  b.module().pool.push_back(d);
  Type t = Type::scalar(Elem::I1);
  t.flags = kData;
  return b.emit1(OpKind::Const, 0, {}, t, at);
}
}  // namespace pass_detail
namespace {}  // namespace

void pass_detail_analyze_for_stdlib_inline(const Module& m, uint32_t fn_idx,
                                           std::vector<uint8_t>* active,
                                           std::vector<uint32_t>* uses,
                                           std::vector<OpId>* single_user) {
  const FnInfo I = analyze(m, fn_idx);
  *active = I.active;
  *uses = I.uses;
  single_user->assign(I.uses.size(), OpId{});
  for (size_t v = 0; v < I.uses.size(); ++v) {
    if (I.uses[v] == 1 && I.users[v].size() == 1)
      (*single_user)[v] = I.users[v][0].first;
  }
}

int pass_detail_ifs_to_selects(Module& m, uint32_t fn_idx) {
  return ifs_to_selects(m, fn_idx);
}

int pass_detail_hoist_check_loops_to_leaf_guards(Module& m, uint32_t fn_idx,
                                                 PassStats* stats) {
  return hoist_check_loops_to_leaf_guards(m, fn_idx, stats);
}

int pass_detail_mark_block_loops(Module& m, uint32_t fn_idx) {
  return mark_block_loops(m, fn_idx);
}

std::pair<ValueId, ValueId> pass_detail_emit_twosum_step(Builder& b,
                                                         ValueId sum,
                                                         ValueId comp,
                                                         ValueId term) {
  return emit_twosum_step(b, sum, comp, term);
}

namespace {

bool try_elementwise_kernel_op(const Module& m, const FnInfo& I, const Op& op,
                               OpKind* out_kind, uint16_t* out_sub) {
  if (op.kind != OpKind::CallKernel ||
      (KernelCall)op.sub != KernelCall::Forward || op_is_pinned(op) ||
      op.n_out != 1 || op.n_regions != 0)
    return false;
  const KernelSite& s = m.site(op.site_id());
  if (s.stateful || s.make_state != nullptr || s.dyn_lengths != 0 ||
      s.dyn_extent_in >= 0)
    return false;
  for (int k = 0; k < op.n_in; ++k) {
    if (I.act(m.in(op, k)) && ((s.adjoint_mask >> k) & 1u) == 0) return false;
  }
  if (op.n_in == 2) {
    if (s.opcode == OP_ADD) {
      *out_kind = OpKind::Binary;
      *out_sub = (uint16_t)BinaryOp::Add;
      return true;
    }
    if (s.opcode == OP_SUB) {
      *out_kind = OpKind::Binary;
      *out_sub = (uint16_t)BinaryOp::Sub;
      return true;
    }
    if (s.opcode == OP_MUL) {
      *out_kind = OpKind::Binary;
      *out_sub = (uint16_t)BinaryOp::Mul;
      return true;
    }
  } else if (op.n_in == 1 && s.opcode == OP_NEG) {
    *out_kind = OpKind::Unary;
    *out_sub = (uint16_t)UnaryOp::Neg;
    return true;
  }
  return false;
}

bool is_pure_elementwise_producer(const Module& m, const FnInfo& I,
                                  const Op& op) {
  OpKind ek;
  uint16_t es;
  if (try_elementwise_kernel_op(m, I, op, &ek, &es)) return true;
  if (op_is_pinned(op) || op.n_regions != 0 || op.n_out != 1 ||
      calls_checked_math(op))
    return false;
  switch (op.kind) {
    case OpKind::Unary:
      if (op.n_in != 1) return false;
      if ((UnaryOp)op.sub == UnaryOp::Log1p && op.aux == kLog1pChecked)
        return false;
      return true;
    case OpKind::Binary: {
      if (op.n_in != 2) return false;
      const auto b = (BinaryOp)op.sub;
      return b != BinaryOp::IDiv && b != BinaryOp::IMod &&
             b != BinaryOp::TripCount;
    }
    case OpKind::Ternary:
      return op.n_in == 3;
    case OpKind::Broadcast:
      return op.n_in == 1;
    case OpKind::Select:
      return op.n_in == 3;
    case OpKind::Cast:
      return op.n_in == 1 && (CastOp)op.sub == CastOp::ToF64;
    default:
      return false;
  }
}

bool is_cheap_algebraic_producer(const Module& m, const FnInfo& I,
                                 const Op& op) {
  OpKind ek;
  uint16_t es;
  if (try_elementwise_kernel_op(m, I, op, &ek, &es)) return true;
  switch (op.kind) {
    case OpKind::Binary: {
      const auto b = (BinaryOp)op.sub;
      return b == BinaryOp::Add || b == BinaryOp::Sub || b == BinaryOp::Mul ||
             b == BinaryOp::Div;
    }
    case OpKind::Unary: {
      const auto u = (UnaryOp)op.sub;
      return u == UnaryOp::Neg || u == UnaryOp::Square || u == UnaryOp::Fabs;
    }
    case OpKind::Broadcast:
      return true;
    case OpKind::Ternary:
      return (TernaryOp)op.sub == TernaryOp::Fma;
    default:
      return false;
  }
}

}  // namespace

int pass_fuse_elementwise_into_loops(Module& m, uint32_t fn_idx,
                                     const PassOptions& /*opt*/,
                                     PassStats* stats) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;

  constexpr int kMaxRounds = 6;
  constexpr int kMaxFusedOps = 16;
  // Covers 2-phase speculative checked loops (check-scan + up to 2 cold-reject
  // Extracts + 1-2 body loops after data-partitioning).
  constexpr uint32_t kMaxCheapUses = 5;

  int total_substituted = 0;
  std::unordered_map<uint32_t, uint32_t> extract_root;
  std::unordered_map<uint32_t, int> root_fused_ops;

  auto root_of = [&](uint32_t v) -> uint32_t {
    auto it = extract_root.find(v);
    return it != extract_root.end() ? it->second : v;
  };

  for (int round = 0; round < kMaxRounds; ++round) {
    const FnInfo I = analyze(m, fn_idx);
    const StageMap stage(m, fn_idx);

    // Map each eligible Extract OpId -> its producer OpId.
    std::unordered_map<uint32_t, OpId> subst_ext;
    std::unordered_set<uint32_t> affected_regions;
    int round_producers = 0;

    for (OpId prod_oi : I.ops) {
      const Op prod = m.op(prod_oi);
      if (!is_pure_elementwise_producer(m, I, prod)) continue;

      const ValueId vec = m.out(prod, 0);
      const Type vt = m.type(vec);
      if (vt.size_class != SizeClass::Static || vt.rank != 1 ||
          vt.elem != Elem::F64)
        continue;
      const int64_t vec_len = vt.size();
      if (vec_len <= 1) continue;

      // Never un-hoist Stage::Data or Stage::Build vectors into runtime loops.
      if (stage.of(vec).kind != Stage::Gradient) continue;

      const uint32_t n_uses = I.n_uses(vec);
      if (n_uses == 0) continue;
      const bool is_div =
          prod.kind == OpKind::Binary && (BinaryOp)prod.sub == BinaryOp::Div;
      if (is_div) {
        // Never duplicate Div widely (cap at 2 uses, e.g. check + body loop).
        // When active, require a statically proven strictly non-zero
        // denominator so fusing into partial-lane loops cannot drop 0/0 = NaN
        // singular pullbacks on unextracted lanes.
        if (n_uses > 2) continue;
        if (I.act(vec)) {
          const ValueId den = m.in(prod, 1);
          const bool nonzero =
              prove_bound_at(m, I, prod_oi, den, /*is_lower=*/true, 0.0,
                             /*strict=*/true) ||
              prove_bound_at(m, I, prod_oi, den, /*is_lower=*/false, 0.0,
                             /*strict=*/true);
          if (!nonzero) continue;
        }
      } else if (n_uses > 1) {
        if (n_uses > kMaxCheapUses || !is_cheap_algebraic_producer(m, I, prod))
          continue;
      }

      // Verify every operand of `prod` is scalar (len == 1) or a matching
      // static rank-1 vector of length `vec_len`.
      bool ins_ok = true;
      bool has_vec_in = false;
      for (int k = 0; k < prod.n_in; ++k) {
        const ValueId in_k = m.in(prod, k);
        const Type it = m.type(in_k);
        if (it.size_class != SizeClass::Static) {
          ins_ok = false;
          break;
        }
        const int64_t in_len = it.size();
        if (in_len == 1) continue;
        if (it.rank == 1 && in_len == vec_len) {
          has_vec_in = true;
          continue;
        }
        ins_ok = false;
        break;
      }
      if (!ins_ok) continue;
      if (prod.kind == OpKind::Broadcast &&
          (m.type(m.in(prod, 0)).elem != Elem::F64 ||
           len(m, m.in(prod, 0)) != 1))
        continue;

      const RegionId def_r = I.op_region[prod_oi.v];
      const auto uses = I.users[vec.v];
      if (uses.size() != n_uses) continue;

      // Zero-buffer guarantee: ALL uses of `vec` must be Extract(vec, {idx})
      // inside a single non-nested For loop (trip_count <= vec_len) nested
      // under `def_r` via at most `If` regions (never an enclosing second
      // loop or While).
      bool all_uses_ok = true;
      for (const auto& [use_oi, op_idx] : uses) {
        if (op_idx != 0) {
          all_uses_ok = false;
          break;
        }
        const Op ext = m.op(use_oi);
        if (ext.kind != OpKind::Extract || ext.n_in != 2 || ext.n_out != 1) {
          all_uses_ok = false;
          break;
        }
        const ValueId ext_out = m.out(ext, 0);
        if (m.type(ext_out).elem != Elem::F64 || len(m, ext_out) != 1 ||
            len(m, m.in(ext, 1)) != 1) {
          all_uses_ok = false;
          break;
        }
        // If Extract may throw, refuse unless at least one child Extract will
        // carry the exact same bounds check (e.g. never drop check on
        // Broadcast).
        if ((ext.flags & kMayThrow) != 0 && !has_vec_in) {
          all_uses_ok = false;
          break;
        }
        if (root_fused_ops[root_of(ext_out.v)] >= kMaxFusedOps) {
          all_uses_ok = false;
          break;
        }

        // Walk from `use_r` up to `def_r`: require exactly ONE enclosing For
        // loop and no other loops (For/While).
        RegionId r = I.op_region[use_oi.v];
        OpId loop_oi{};
        bool path_ok = true;
        while (r.valid() && r != def_r) {
          const OpId owner = I.region_owner[r.v];
          if (!owner.valid()) {
            path_ok = false;
            break;
          }
          const Op oop = m.op(owner);
          if (oop.kind == OpKind::For) {
            if (loop_oi.valid()) {
              path_ok = false;
              break;
            }
            loop_oi = owner;
          } else if (oop.kind != OpKind::If) {
            path_ok = false;
            break;
          }
          r = I.region_parent[r.v];
        }
        if (!path_ok || r != def_r || !loop_oi.valid()) {
          all_uses_ok = false;
          break;
        }
        // Keep CallKernel elementwise fusion out of loops with value-producing
        // If branches so scalar adjoints stay on the loop's compensated path
        // rather than splitting across uncompensated branch accumulations.
        if (prod.kind == OpKind::CallKernel) {
          const RegionId lbody = m.op(loop_oi).region_id(0);
          bool has_val_if = I.op_region[use_oi.v] != lbody;
          if (!has_val_if) {
            for (OpId boi : m.region(lbody).ops) {
              const Op bop = m.op(boi);
              if (bop.kind == OpKind::If && bop.n_out > 0) {
                has_val_if = true;
                break;
              }
            }
          }
          if (has_val_if) {
            all_uses_ok = false;
            break;
          }
        }
        int64_t lo = 0, hi = -1;
        if (!for_bounds(m, I, m.op(loop_oi), &lo, &hi)) {
          all_uses_ok = false;
          break;
        }
        const int64_t trips = (hi >= lo) ? (hi - lo + 1) : 0;
        if (trips > vec_len) {
          all_uses_ok = false;
          break;
        }
      }
      if (!all_uses_ok) continue;

      for (const auto& [use_oi, _] : uses) {
        subst_ext[use_oi.v] = prod_oi;
        affected_regions.insert(I.op_region[use_oi.v].v);
      }
      ++round_producers;
    }

    if (round_producers == 0) break;

    for (uint32_t rv : affected_regions) {
      const RegionId r{rv};
      const vector<OpId> old_ops = std::move(m.region(r).ops);
      m.region(r).ops.clear();
      m.region(r).ops.reserve(old_ops.size() + 8);
      Builder b(m);
      b.set_region(r);

      for (OpId oi : old_ops) {
        auto it = subst_ext.find(oi.v);
        if (it == subst_ext.end()) {
          m.region(r).ops.push_back(oi);
          continue;
        }
        const Op ext = m.op(oi);
        const Op prod = m.op(it->second);
        const ValueId idx = m.in(ext, 1);
        const ValueId ext_out = m.out(ext, 0);
        const uint8_t ext_flags = (uint8_t)(ext.flags & kMayThrow);
        const uint32_t root = root_of(ext_out.v);
        ++root_fused_ops[root];

        if (prod.kind == OpKind::Broadcast) {
          b.emit(OpKind::Copy, 0, {m.in(prod, 0)}, {ext_out}, 0u, 0u, 0u);
          continue;
        }

        vector<ValueId> new_ins;
        new_ins.reserve((size_t)prod.n_in);
        for (int k = 0; k < prod.n_in; ++k) {
          const ValueId in_k = m.in(prod, k);
          if (len(m, in_k) == 1) {
            new_ins.push_back(in_k);
            continue;
          }
          // Deduplicate identical vector operand within the same producer op
          // (e.g. x * x).
          ValueId reused{};
          for (int j = 0; j < k; ++j) {
            if (m.in(prod, j) == in_k) {
              reused = new_ins[(size_t)j];
              break;
            }
          }
          if (reused.valid()) {
            new_ins.push_back(reused);
            continue;
          }
          Type et = Type::scalar(m.type(in_k).elem);
          et.flags = (uint8_t)(m.type(in_k).flags & (kStaticVar | kData));
          const ValueId e =
              b.emit1(OpKind::Extract, 0, {in_k, idx}, et, 0u, 0u, ext_flags);
          extract_root[e.v] = root;
          new_ins.push_back(e);
        }
        OpKind emit_kind = prod.kind;
        uint16_t emit_sub = prod.sub;
        uint32_t emit_aux = prod.aux;
        uint8_t emit_law = prod.law;
        uint8_t emit_flags = prod.flags;
        if (try_elementwise_kernel_op(m, I, prod, &emit_kind, &emit_sub)) {
          emit_aux = 0u;
          emit_law = 0u;
          emit_flags = 0u;
        }
        b.emit(emit_kind, emit_sub, new_ins, {ext_out}, emit_aux, emit_law,
               emit_flags);
      }
    }

    total_substituted += round_producers;
    // Eliminate the now-dead producer vectors (and fold Broadcast Copies) so
    // the next round sees exact updated use counts for upstream producers.
    pass_dce_and_cleanup(m, fn_idx, stats);
  }

  if (total_substituted > 0) {
    mark_block_loops(m, fn_idx);
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "fuse_elementwise_into_loops");
  }
  return total_substituted;
}

int pass_hoist_loop_inv_div(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd ||
      role == FunctionRole::Callback)
    return 0;

  const FnInfo I = analyze(m, fn_idx);
  int hoisted = 0;

  // Rewriting `x / d` to `x * (1 / d)` can change the quotient by up to 1 ULP
  // (e.g., `49.0 / 49.0 = 1.0` vs `49.0 * (1 / 49.0) = 0.9999999999999999`).
  // Only allow the rewrite when every transitive user of the quotient stays
  // inside `body`, flows solely through smooth finite-value arithmetic (never
  // comparisons, branches, rejections, casts, indices, memory stores, or
  // boundary poles like log1m / unchecked log1p), and terminates in TargetAdd.
  auto div_uses_only_smooth_lp = [&](RegionId body, ValueId q) -> bool {
    vector<ValueId> worklist{q};
    std::unordered_set<uint32_t> seen{q.v};
    bool reached_target = false;
    while (!worklist.empty()) {
      const ValueId cur = worklist.back();
      worklist.pop_back();
      if (cur.v >= I.uses.size() || I.n_uses(cur) != I.users[cur.v].size())
        return false;
      for (const auto& u : I.users[cur.v]) {
        const OpId uoi = u.first;
        const int arg_idx = u.second;
        if (!uoi.valid() || I.op_region[uoi.v] != body) return false;
        const Op uop = m.op(uoi);
        if (uop.kind == OpKind::TargetAdd) {
          reached_target = true;
          continue;
        }
        if (op_is_pinned(uop) || uop.n_out != 1) return false;
        bool ok = false;
        switch (uop.kind) {
          case OpKind::Binary: {
            switch ((BinaryOp)uop.sub) {
              case BinaryOp::Add:
              case BinaryOp::Sub:
              case BinaryOp::Mul:
              case BinaryOp::Fmax:
              case BinaryOp::Fmin:
              case BinaryOp::Hypot:
              case BinaryOp::LogSumExp:
                ok = true;
                break;
              case BinaryOp::Div:
                ok = (arg_idx == 0);
                break;
              default:
                ok = false;
                break;
            }
            break;
          }
          case OpKind::Ternary:
            ok = ((TernaryOp)uop.sub == TernaryOp::Fma);
            break;
          case OpKind::Unary: {
            switch ((UnaryOp)uop.sub) {
              case UnaryOp::Neg:
              case UnaryOp::Fabs:
              case UnaryOp::Square:
              case UnaryOp::Log1pExp:
              case UnaryOp::InvLogit:
              case UnaryOp::Erf:
              case UnaryOp::Erfc:
              case UnaryOp::Tanh:
              case UnaryOp::Sin:
              case UnaryOp::Cos:
                ok = true;
                break;
              // exp, expm1, cosh and sinh overflow near 710, so one ULP can
              // turn a finite term into inf: 1e-308 * exp(y / s) at
              // y = 408.42642439962145, s = 0.575424586962251 is finite,
              // and inf with y * (1 / s).
              case UnaryOp::Log1p:
                // Exclude poles near -1.0 (e.g. -49.0 / 49.0 = -1.0).
                ok = prove_bound_at(m, I, uoi, m.in(uop, 0), /*is_lower=*/true,
                                    0.0, /*strict=*/false);
                break;
              default:
                ok = false;
                break;
            }
            break;
          }
          case OpKind::Select:
            // Only value arms (1 or 2), never the predicate (0).
            ok = (uop.n_in == 3 && arg_idx != 0);
            break;
          default:
            ok = false;
            break;
        }
        if (!ok) return false;
        const ValueId out = m.out(uop, 0);
        if (seen.insert(out.v).second) worklist.push_back(out);
      }
    }
    return reached_target;
  };

  auto is_hoistable_div = [&](RegionId body, OpId boi) -> bool {
    const Op bop = m.op(boi);
    if (bop.kind != OpKind::Binary || (BinaryOp)bop.sub != BinaryOp::Div ||
        (bop.flags & kMayThrow) != 0 || bop.n_in != 2 || bop.n_out != 1)
      return false;
    const ValueId x = m.in(bop, 0);
    const ValueId d = m.in(bop, 1);
    if (m.type(d).elem != Elem::F64 ||
        m.type(d).size_class != SizeClass::Static || m.type(d).size() != 1 ||
        m.type(x).elem != Elem::F64 ||
        m.type(x).size_class != SizeClass::Static || m.type(x).size() != 1 ||
        I.within(I.region_of(d), body) || !I.within(I.region_of(x), body))
      return false;
    return div_uses_only_smooth_lp(body, m.out(bop, 0));
  };

  std::function<void(RegionId)> walk = [&](RegionId r) {
    const vector<OpId> orig_ops = m.region(r).ops;
    // First check whether any For loop in this region has hoistable Divs.
    bool region_changed = false;
    for (OpId oi : orig_ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::For && op.n_out == 0 && op.n_regions == 1 &&
          (op.law & kForBlock) != 0 && (op.law & kForReverse) == 0 &&
          (op.law & kLoopPushTrip) == 0 &&
          m.region(op.region_id(0)).args.size() == 1 &&
          m.region(op.region_id(0)).ops.size() <= 64) {
        const RegionId body = op.region_id(0);
        for (OpId boi : m.region(body).ops) {
          if (is_hoistable_div(body, boi)) {
            region_changed = true;
            break;
          }
        }
      }
      if (region_changed) break;
    }

    if (!region_changed) {
      for (OpId oi : orig_ops) {
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
      return;
    }

    m.region(r).ops.clear();
    Builder b(m);
    b.set_region(r);

    for (OpId oi : orig_ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::For || op.n_out != 0 || op.n_regions != 1 ||
          (op.law & kForBlock) == 0 || (op.law & kForReverse) != 0 ||
          (op.law & kLoopPushTrip) != 0 ||
          m.region(op.region_id(0)).args.size() != 1 ||
          m.region(op.region_id(0)).ops.size() > 64) {
        m.region(r).ops.push_back(oi);
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
        continue;
      }

      const RegionId body = op.region_id(0);
      vector<ValueId> denoms;
      std::unordered_set<uint32_t> safe_divs;
      for (OpId boi : m.region(body).ops) {
        if (is_hoistable_div(body, boi)) {
          safe_divs.insert(boi.v);
          const ValueId d = m.in(m.op(boi), 1);
          if (std::find(denoms.begin(), denoms.end(), d) == denoms.end())
            denoms.push_back(d);
        }
      }

      if (denoms.empty() || denoms.size() > 4) {
        m.region(r).ops.push_back(oi);
        continue;
      }

      const ValueId orig_lo = m.in(op, 0);
      const ValueId orig_hi = m.in(op, 1);
      const uint8_t orig_law = op.law;
      const ValueId orig_iv = m.region(body).args[0];
      const vector<OpId> orig_body_ops = m.region(body).ops;

      // Classify constant vs runtime denominators.
      std::unordered_map<uint32_t, double> const_inv;
      vector<ValueId> runtime_denoms;
      for (ValueId d : denoms) {
        const double* cp = const_data(m, I, d);
        if (cp && std::isfinite(cp[0]) && std::fabs(cp[0]) > 1e-150 &&
            std::fabs(cp[0]) < 1e150) {
          const_inv[d.v] = 1.0 / cp[0];
        } else {
          runtime_denoms.push_back(d);
        }
      }

      auto emit_mul_loop =
          [&](const std::unordered_map<uint32_t, ValueId>& inv_map) {
            const size_t before_n = m.region(b.current_region()).ops.size();
            b.for_loop(
                orig_lo, orig_hi, {},
                [&](ValueId new_iv,
                    const std::vector<ValueId>&) -> std::vector<ValueId> {
                  std::unordered_map<uint32_t, ValueId> vmap;
                  vmap[orig_iv.v] = new_iv;
                  for (OpId boi : orig_body_ops) {
                    const Op bop = m.op(boi);
                    if (bop.kind == OpKind::Yield) continue;
                    if (safe_divs.count(boi.v) != 0) {
                      auto it = inv_map.find(m.in(bop, 1).v);
                      if (it != inv_map.end()) {
                        ValueId lx = m.in(bop, 0);
                        if (auto vit = vmap.find(lx.v); vit != vmap.end())
                          lx = vit->second;
                        const ValueId ny =
                            b.binary(BinaryOp::Mul, lx, it->second);
                        vmap[m.out(bop, 0).v] = ny;
                        continue;
                      }
                    }
                    const OpId cloned = clone_op(m, boi, vmap);
                    m.region(b.current_region()).ops.push_back(cloned);
                  }
                  return {};
                });
            const OpId new_loop = m.region(b.current_region()).ops[before_n];
            m.or_op_law(new_loop, orig_law);
          };

      if (runtime_denoms.empty()) {
        std::unordered_map<uint32_t, ValueId> inv_map;
        for (const auto& kv : const_inv)
          inv_map[kv.first] = b.constant(kv.second);
        emit_mul_loop(inv_map);
      } else {
        // The guard and the reciprocals are pure and cannot throw, so they
        // go in the outermost region where every denominator is defined,
        // before the op there that holds the loop: computed once, and owned
        // by a region that ReverseAd lets a fused FwdBwd loop read from. An
        // If arm (an unswitched check, say) would keep the loop unfused.
        RegionId home = r;
        OpId holder = oi;
        auto defined_above = [&](RegionId at) {
          for (ValueId d : runtime_denoms) {
            const RegionId dr = I.region_of(d);
            if (dr.valid() && !I.within(at, dr)) return false;
            if (dr == at) return false;
          }
          return true;
        };
        while (defined_above(home)) {
          const OpId owner = I.region_owner[home.v];
          if (!owner.valid() || m.op(owner).kind != OpKind::If) break;
          holder = owner;
          home = I.op_region[owner.v];
        }
        const size_t guard_from = m.region(home).ops.size();
        b.set_region(home);
        const ValueId c_lo = b.constant(1e-150);
        const ValueId c_hi = b.constant(1e150);
        ValueId all_ok{};
        for (ValueId d : runtime_denoms) {
          const ValueId ad = b.unary(UnaryOp::Fabs, d);
          const ValueId gt = b.cmp(CmpOp::Gt, ad, c_lo);
          const ValueId lt = b.cmp(CmpOp::Lt, ad, c_hi);
          const ValueId ok = b.binary(BinaryOp::And, gt, lt);
          all_ok = all_ok.valid() ? b.binary(BinaryOp::And, all_ok, ok) : ok;
        }
        // Compute inv_d outside the then-arm via Select(all_ok, d, 1.0), which
        // never divides by 0, a subnormal or inf when all_ok is false.
        std::unordered_map<uint32_t, ValueId> inv_map;
        for (const auto& kv : const_inv)
          inv_map[kv.first] = b.constant(kv.second);
        const ValueId c_one = b.constant(1.0);
        for (ValueId d : runtime_denoms) {
          const ValueId d_safe = b.select(all_ok, d, c_one);
          inv_map[d.v] = b.binary(BinaryOp::Div, c_one, d_safe);
        }
        if (home != r) {
          // Move the new ops in front of the If that holds the loop.
          auto& hops = m.region(home).ops;
          const vector<OpId> guard(hops.begin() + (ptrdiff_t)guard_from,
                                   hops.end());
          hops.resize(guard_from);
          const auto at = std::find(hops.begin(), hops.end(), holder);
          hops.insert(at, guard.begin(), guard.end());
          b.set_region(r);
        }
        b.if_else(
            all_ok,
            [&]() -> std::vector<ValueId> {
              emit_mul_loop(inv_map);
              return {};
            },
            [&]() -> std::vector<ValueId> {
              m.region(b.current_region()).ops.push_back(oi);
              return {};
            });
      }
      ++hoisted;
    }
  };

  walk(m.functions[fn_idx].body);
  if (hoisted > 0) {
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "hoist_loop_inv_div");
  }
  return hoisted;
}

}  // namespace ir
}  // namespace stanli
