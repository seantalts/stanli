// Compile-time optimization passes on StanLIR (stanli/stanlir_passes.hpp).
//
// This file holds the analyses and proofs that the passes share and the
// pass schedule (run_stanlir_passes). The passes themselves are in
//   stanlir_pass_algebra.cpp  algebraic identities, constant folding, LICM,
//                             CSE, store forwarding, post-AD cleanup
//   stanlir_pass_dce.cpp      dead code, control folding, carried-value
//                             pruning, tape rematerialization
//   stanlir_pass_data.cpp     target sums and densities, data-dependent
//                             folding, gather and elementwise kernels
//   stanlir_pass_loops.cpp    vectorization, block loops, rerolling,
//                             unrolling, run dots, unswitching
//   stanlir_pass_sroa.cpp     scalar replacement of short carried vectors
// and stanlir_passes_internal.hpp declares what they share.
//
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
// parameter-dependent values, forwards one, or hoists one out of a loop
// sums those contributions in a different grouping, which the default tier
// allows.
#include <stanli/density_layout.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_matprop.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stanlir_verify.hpp>
#include "stanlir_passes_internal.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

using namespace pass_detail;

namespace {
using std::vector;
}  // namespace
namespace pass_detail {
// ---------------------------------------------------------------------------
// Renaming

void walk_region_impl(const Module& m, RegionId r,
                      void (*fn)(void*, OpId, RegionId), void* ctx) {
  for (OpId oi : m.region(r).ops) {
    fn(ctx, oi, r);
    const Op op = m.op(oi);
    const uint32_t first = op.first_region, n = op.n_regions;
    for (uint32_t k = 0; k < n; ++k)
      walk_region_impl(m, RegionId{first + k}, fn, ctx);
  }
}

void walk_regions_impl(const Module& m, RegionId r, void (*fn)(void*, RegionId),
                       void* ctx) {
  fn(ctx, r);
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_regions; ++k)
      walk_regions_impl(m, op.region_id(k), fn, ctx);
  }
}

namespace {

struct UnboundedDensityTrait {
  uint16_t opcode;
  uint8_t any_finite_mask;
};

constexpr UnboundedDensityTrait kUnboundedDensities[] = {
    {OP_NORMAL_LPDF, 0x3u},
    {OP_STD_NORMAL_LPDF, 0x0u},
    {OP_STUDENT_T_LPDF, 0x5u},
    {OP_CAUCHY_LPDF, 0x3u},
    {OP_DOUBLE_EXP_LPDF, 0x0u},
    {OP_LOGISTIC_LPDF, 0x0u},
    {OP_BERNOULLI_LOGIT_LPMF, 0x1u},
    {OP_POISSON_LOG_LPMF, 0x1u},
    {OP_NEG_BINOMIAL_2_LOG_LPMF, 0x0u},
};

const UnboundedDensityTrait* find_unbounded_density(uint16_t opcode) {
  for (const auto& t : kUnboundedDensities)
    if (t.opcode == opcode) return &t;
  return nullptr;
}

}  // namespace

namespace {

enum class BoundRule : uint8_t {
  None,
  Forward,
  UnitInterval,
  NonNeg,
  CorrInterval,
  LowerArg1,
  UpperArg1,
  LuArgs12,
};

enum class PropRule : uint8_t {
  None,
  Forward,
  Arg0NotNan,
  Arg0NotNanIfPropNotNan,
  Constrain1Arg,
  Constrain2Args,
};

struct KernelFactRule {
  uint16_t opcode;
  BoundRule bound;
  PropRule prop;
};

constexpr KernelFactRule kKernelFactRules[] = {
    {OP_GATHER, BoundRule::Forward, PropRule::Forward},
    {OP_PHI, BoundRule::UnitInterval, PropRule::Arg0NotNan},
    {OP_PHI_APPROX, BoundRule::UnitInterval, PropRule::Arg0NotNan},
    {OP_CONSTRAIN_SIMPLEX, BoundRule::UnitInterval, PropRule::None},
    {OP_CONSTRAIN_STOCHASTIC_COLUMN, BoundRule::UnitInterval, PropRule::None},
    {OP_CONSTRAIN_STOCHASTIC_ROW, BoundRule::UnitInterval, PropRule::None},
    {OP_CONSTRAIN_POS_ORDERED, BoundRule::NonNeg,
     PropRule::Arg0NotNanIfPropNotNan},
    {OP_CONSTRAIN_CHOL_CORR, BoundRule::CorrInterval, PropRule::None},
    {OP_CONSTRAIN_LOWER, BoundRule::LowerArg1, PropRule::Constrain1Arg},
    {OP_CONSTRAIN_UPPER, BoundRule::UpperArg1, PropRule::Constrain1Arg},
    {OP_CONSTRAIN_LU, BoundRule::LuArgs12, PropRule::Constrain2Args},
};

const KernelFactRule* find_kernel_fact_rule(uint16_t opcode) {
  for (const auto& rule : kKernelFactRules)
    if (rule.opcode == opcode) return &rule;
  return nullptr;
}

}  // namespace

bool is_unbounded_panel_density(uint16_t opcode) {
  return find_unbounded_density(opcode) != nullptr;
}

bool density_accepts_any_finite(uint16_t opcode, int k) {
  if (k < 0 || k >= 8) return false;
  const UnboundedDensityTrait* t = find_unbounded_density(opcode);
  return t != nullptr && ((t->any_finite_mask >> k) & 1u) != 0;
}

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
}  // namespace
namespace pass_detail {
// `activity`: whether to compute which values derivatives reach (act).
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
}  // namespace pass_detail
namespace pass_detail {
namespace {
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
}  // namespace pass_detail
namespace pass_detail {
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

// ---------------------------------------------------------------------------
// Constants and integer ranges

bool const_scalar(const Module& m, const FnInfo& I, ValueId v, double* x) {
  const double* p = const_data(m, I, v);
  if (!p || len(m, v) != 1) return false;
  *x = p[0];
  return true;
}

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
    const int d = j;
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
}  // namespace pass_detail
namespace {
// Whether every index of a single-element Extract or Insert is in range.
bool element_index_in_range(const Module& m, const FnInfo& I, const Op& op,
                            int first, int count, const Type& t) {
  Affine a;
  if (!flat_index_affine(m, I, op, first, count, t, &a)) return false;
  return a.lo() >= 0 && a.hi() < t.size();
}
}  // namespace
namespace pass_detail {
// The flat constant element, or -1.
int64_t const_flat_index(const Module& m, const FnInfo& I, const Op& op,
                         int first, int count, const Type& t) {
  Affine a;
  if (!flat_index_affine(m, I, op, first, count, t, &a) || a.iv != kNone)
    return -1;
  if (a.off < 0 || a.off >= t.size()) return -1;
  return a.off;
}

// ---------------------------------------------------------------------------
// Op classes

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
    return (KernelCall)op.sub == KernelCall::Forward &&
           (s.forward != nullptr || is_stdlib_density_id(s.opcode)) &&
           !stateful_kernel(m, op);
  }
  return false;
}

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
}  // namespace pass_detail
namespace {
// The values that the regions of a control op read from outside it.
void outer_operands(const Module& m, const Op& op, vector<ValueId>* out) {
  vector<uint32_t> inside;
  vector<ValueId> reads;
  for (int k = 0; k < op.n_regions; ++k)
    walk_regions(m, op.region_id(k), [&](RegionId r) {
      for (ValueId a : m.region(r).args) inside.push_back(a.v);
      for (OpId oi : m.region(r).ops) {
        const Op x = m.op(oi);
        for (int j = 0; j < x.n_out; ++j) inside.push_back(m.out(x, j).v);
        for (int j = 0; j < x.n_in; ++j) reads.push_back(m.in(x, j));
      }
    });
  std::sort(inside.begin(), inside.end());
  for (ValueId v : reads)
    if (!std::binary_search(inside.begin(), inside.end(), v.v))
      out->push_back(v);
}
}  // namespace
namespace pass_detail {
// Every value that an op reads: its operands and, for a control op, what
// its regions read from outside it.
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
      case UnaryOp::Phi:
        r.not_inf = true;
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
}  // namespace
namespace pass_detail {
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
}  // namespace pass_detail
namespace {
bool value_never_inf(const Module& m, const FnInfo& I, ValueId v) {
  return derive_facts(m, I, v, kNotInf).not_inf;
}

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
}  // namespace
namespace pass_detail {
const ValueFacts* value_facts(const Module& m, const FnInfo& I, ValueId v,
                              const double* data, int64_t data_size) {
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
}  // namespace pass_detail
namespace {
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

// Matches `1.0 - p` (either Sub(1.0, p) or Add(1.0, Neg(p))).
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
  if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Sub &&
      op.n_in == 2 && is_one(m.in(op, 0)))
    return m.in(op, 1);
  if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add &&
      op.n_in == 2) {
    for (int side = 0; side < 2; ++side) {
      if (!is_one(m.in(op, side))) continue;
      const ValueId other = m.in(op, 1 - side);
      const OpId od = I.def(other);
      if (!od.valid()) continue;
      const Op oop = m.op(od);
      if (oop.kind == OpKind::Unary && (UnaryOp)oop.sub == UnaryOp::Neg &&
          oop.n_in == 1)
        return m.in(oop, 0);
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
  if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::Mul ||
      op.n_in != 2)
    return false;
  ValueId ops[2] = {m.in(op, 0), m.in(op, 1)};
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
      case UnaryOp::Phi:
        return (is_lower && (strict ? bound < 0.0 : bound <= 0.0)) ||
               (!is_lower && (strict ? bound > 1.0 : bound >= 1.0));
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
  if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Neg &&
      op.n_in == 1) {
    return rec(m.in(op, 0), !is_lower, -bound, strict);
  }
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const ValueId a = m.in(op, 0), b = m.in(op, 1);
    const BinaryOp bop = (BinaryOp)op.sub;
    if (bop == BinaryOp::Add) {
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
    if (bop == BinaryOp::Sub) {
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
    if (bop == BinaryOp::Mul) {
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
    const KernelFactRule* rule = find_kernel_fact_rule(m.sites[op.aux].opcode);
    if (rule == nullptr) return false;
    switch (rule->bound) {
      case BoundRule::Forward:
        return op.n_in >= 1 && rec(m.in(op, 0), is_lower, bound, strict);
      case BoundRule::UnitInterval:
        return (is_lower && (strict ? bound < 0.0 : bound <= 0.0)) ||
               (!is_lower && (strict ? bound > 1.0 : bound >= 1.0));
      case BoundRule::NonNeg:
        return is_lower && (strict ? bound < 0.0 : bound <= 0.0);
      case BoundRule::CorrInterval:
        return (is_lower && (strict ? bound < -1.0 : bound <= -1.0)) ||
               (!is_lower && (strict ? bound > 1.0 : bound >= 1.0));
      case BoundRule::LowerArg1:
        // exp(x) + lb: exp(-1000) == 0.0, so non-strict >= lb only.
        if (is_lower && op.n_in >= 2) {
          double lo = 0.0, hi = 0.0;
          bool all_fin = false, no_nan = false;
          if (const_min_max(m, I, m.in(op, 1), &lo, &hi, &all_fin, &no_nan) &&
              all_fin)
            return strict ? bound < lo : bound <= lo;
        }
        return false;
      case BoundRule::UpperArg1:
        if (!is_lower && op.n_in >= 2) {
          double lo = 0.0, hi = 0.0;
          bool all_fin = false, no_nan = false;
          if (const_min_max(m, I, m.in(op, 1), &lo, &hi, &all_fin, &no_nan) &&
              all_fin)
            return strict ? bound > hi : bound >= hi;
        }
        return false;
      case BoundRule::LuArgs12:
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
      case BoundRule::None:
        return false;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Guard proof goals: bounds (on every non-NaN element), NotNan, Finite,
// and split-goal second halves (Neq, NotInf).

// A Goal is one fact about x: a bound on every non-NaN element
// (prove_bound_at), not NaN, finite (prove_prop_at), or one of the two
// second-half facts (x != bound, x is not Inf) used when two guards combine.
struct Goal {
  enum Kind : uint8_t { Bound, NotNan, Finite, Neq, NotInf, LeVal };
  Kind kind = NotNan;
  bool is_lower = false;
  double bound = 0.0;
  bool strict = false;
  ValueId rhs_val{};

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
  static Goal le_val(ValueId n) {
    Goal g;
    g.kind = LeVal;
    g.rhs_val = n;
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

// Unwraps Copy and lossless integer-to-double Cast<ToF64> wrappers.
ValueId unwrap_lossless_f64(const Module& m, const FnInfo& I, ValueId v) {
  for (int hop = 0; hop < 4 && v.valid(); ++hop) {
    const OpId d = I.def(v);
    if (!d.valid()) break;
    const Op op = m.op(d);
    if (op.kind == OpKind::Copy && op.n_in == 1) {
      v = m.in(op, 0);
      continue;
    }
    if (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToF64 &&
        op.n_in == 1) {
      const Elem src = m.type(m.in(op, 0)).elem;
      if (src == Elem::I32 || src == Elem::I1) {
        v = m.in(op, 0);
        continue;
      }
    }
    break;
  }
  return v;
}

bool cond_implies_goal(const Module& m, const FnInfo& I, ValueId cond,
                       bool want_true, ValueId x, const Goal& g,
                       int depth = 0) {
  if (depth > 8) return false;
  if (len(m, cond) != 1 || len(m, x) != 1) return false;
  if (g.kind == Goal::LeVal && (!g.rhs_val.valid() || len(m, g.rhs_val) != 1))
    return false;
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
      case Goal::LeVal: {
        const ValueId ul = unwrap_lossless_f64(m, I, lhs);
        const ValueId ur = unwrap_lossless_f64(m, I, rhs);
        const ValueId ux = unwrap_lossless_f64(m, I, x);
        const ValueId un = unwrap_lossless_f64(m, I, g.rhs_val);
        if (!ul.valid() || !ur.valid() || !ux.valid() || !un.valid())
          return false;
        if (ul == ux && ur == un) {
          if (want_true)
            return cmp == CmpOp::Le || cmp == CmpOp::Lt || cmp == CmpOp::Eq;
          return cmp == CmpOp::Gt || cmp == CmpOp::Ge;
        }
        if (ul == un && ur == ux) {
          if (want_true)
            return cmp == CmpOp::Ge || cmp == CmpOp::Gt || cmp == CmpOp::Eq;
          return cmp == CmpOp::Lt || cmp == CmpOp::Le;
        }
        return false;
      }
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

// Structural equivalence of two pure scalar predicates with respective loop
// induction variables `iv_a` and `iv_b` mapped to each other.
bool expr_equiv_with_iv(const Module& m, const FnInfo& I, ValueId a,
                        ValueId iv_a, ValueId b, ValueId iv_b, int depth = 0) {
  if (depth > 12) return false;
  if (a == iv_a && b == iv_b) return true;
  if (a == iv_a || b == iv_b) return false;
  if (a == b) return true;
  const double* ca = const_data(m, I, a);
  const double* cb = const_data(m, I, b);
  if (ca && cb) {
    const int64_t la = len(m, a), lb = len(m, b);
    if (la != lb || la <= 0 || la > 16) return false;
    for (int64_t i = 0; i < la; ++i) {
      uint64_t ba = 0, bb = 0;
      std::memcpy(&ba, &ca[i], sizeof(ba));
      std::memcpy(&bb, &cb[i], sizeof(bb));
      if (ba != bb) return false;
    }
    return true;
  }
  const OpId da = I.def(a), db = I.def(b);
  if (!da.valid() || !db.valid()) return false;
  const Op oa = m.op(da), ob = m.op(db);
  if (oa.kind == OpKind::Copy && oa.n_in == 1)
    return expr_equiv_with_iv(m, I, m.in(oa, 0), iv_a, b, iv_b, depth + 1);
  if (ob.kind == OpKind::Copy && ob.n_in == 1)
    return expr_equiv_with_iv(m, I, a, iv_a, m.in(ob, 0), iv_b, depth + 1);
  if (oa.kind != ob.kind || oa.sub != ob.sub || oa.aux != ob.aux ||
      oa.n_in != ob.n_in || oa.n_regions != 0 || ob.n_regions != 0)
    return false;
  if (!pure_kind(m, oa)) return false;
  for (int k = 0; k < oa.n_in; ++k) {
    if (!expr_equiv_with_iv(m, I, m.in(oa, k), iv_a, m.in(ob, k), iv_b,
                            depth + 1))
      return false;
  }
  return true;
}

// True when `r` contains a For(lo..hi, n_out==0) loop that rejects whenever
// `bad_i(iv1)` holds (the cold reject loop emitted after a pure-Data
// Or-reduction by emit_speculative_checked_block_loop).
bool region_rejects_when_true(const Module& m, const FnInfo& I, RegionId r,
                              ValueId bad_i, ValueId iv1, ValueId iv2,
                              int depth = 0) {
  if (depth > 4) return false;
  if (region_always_rejects(m, r)) return true;
  for (OpId inner : m.region(r).ops) {
    const Op iop = m.op(inner);
    if (iop.kind != OpKind::If || iop.n_in != 1 || iop.n_regions != 2) continue;
    if (expr_equiv_with_iv(m, I, bad_i, iv1, m.in(iop, 0), iv2) &&
        region_rejects_when_true(m, I, iop.region_id(0), bad_i, iv1, iv2,
                                 depth + 1))
      return true;
    const OpId cd = I.def(m.in(iop, 0));
    if (cd.valid() && m.op(cd).kind == OpKind::Unary &&
        (UnaryOp)m.op(cd).sub == UnaryOp::Not && m.op(cd).n_in == 1 &&
        expr_equiv_with_iv(m, I, bad_i, iv1, m.in(m.op(cd), 0), iv2) &&
        region_rejects_when_true(m, I, iop.region_id(1), bad_i, iv1, iv2,
                                 depth + 1))
      return true;
  }
  return false;
}

bool region_rejects_on_or_for(const Module& m, const FnInfo& I, RegionId r,
                              int64_t lo1, int64_t hi1, ValueId iv1,
                              ValueId bad_i) {
  for (OpId oi : m.region(r).ops) {
    const Op f2 = m.op(oi);
    if (f2.kind != OpKind::For || f2.n_out != 0 || f2.n_regions != 1) continue;
    int64_t lo2 = 0, hi2 = -1;
    if (!for_bounds(m, I, f2, &lo2, &hi2) || lo2 != lo1 || hi2 != hi1) continue;
    const Region& r2 = m.region(f2.region_id(0));
    if (r2.args.size() != 1) continue;
    if (region_rejects_when_true(m, I, f2.region_id(0), bad_i, iv1, r2.args[0]))
      return true;
  }
  return false;
}

bool region_contains_reject(const Module& m, RegionId r, int depth = 0) {
  if (depth > 4) return false;
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Reject || op.kind == OpKind::FatalError) return true;
    for (int k = 0; k < op.n_regions; ++k)
      if (region_contains_reject(m, op.region_id(k), depth + 1)) return true;
  }
  return false;
}

bool region_may_reject_via_for(const Module& m, RegionId r) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && op.n_out == 0 && op.n_regions == 1 &&
        region_contains_reject(m, op.region_id(0)))
      return true;
  }
  return false;
}

bool or_for_parts(const Module& m, const FnInfo& I, ValueId cond,
                  int64_t* lo_out, int64_t* hi_out, const Region** r1_out,
                  ValueId* iv1_out, ValueId* bad_i_out) {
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
  *lo_out = lo1;
  *hi_out = hi1;
  *r1_out = &r1;
  *iv1_out = iv1;
  *bad_i_out = bad_i;
  return true;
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

bool for_extracts_imply_le(const Module& m, const FnInfo& I, const Region& r1,
                           ValueId iv1, int64_t lo1, int64_t hi1, ValueId cond,
                           bool want_true, ValueId k, ValueId n) {
  auto resolve = [&](ValueId v, ValueId* vec, ValueId* idx, bool* is_whole) {
    *vec = {};
    *idx = {};
    *is_whole = false;
    const ValueId uv = unwrap_lossless_f64(m, I, v);
    const int64_t lv = len(m, uv);
    if (lv >= 1 && lo1 == 0 && hi1 == lv - 1) {
      *vec = uv;
      *is_whole = true;
      return;
    }
    const OpId d = I.def(uv);
    if (!d.valid()) return;
    const Op op = m.op(d);
    if (op.kind == OpKind::Extract && op.n_in == 2 &&
        loop_idx_in_range(m, I, m.in(op, 1), lo1, hi1)) {
      *vec = m.in(op, 0);
      *idx = m.in(op, 1);
    }
  };
  auto find_ex = [&](ValueId vec) -> ValueId {
    for (OpId oi : r1.ops) {
      const Op eop = m.op(oi);
      if (eop.kind == OpKind::Extract && eop.n_in == 2 && eop.n_out == 1 &&
          m.in(eop, 0) == vec && m.in(eop, 1) == iv1)
        return m.out(eop, 0);
    }
    return {};
  };
  ValueId kvec{}, kidx{}, nvec{}, nidx{};
  bool kwhole = false, nwhole = false;
  resolve(k, &kvec, &kidx, &kwhole);
  resolve(n, &nvec, &nidx, &nwhole);
  if (kidx.valid() && nidx.valid() && kidx != nidx) return false;
  if ((kwhole && nidx.valid()) || (nwhole && kidx.valid())) return false;
  const ValueId gk = kvec.valid() ? find_ex(kvec) : k;
  const ValueId gn = nvec.valid() ? find_ex(nvec) : n;
  if (!gk.valid() || !gn.valid()) return false;
  return cond_implies_goal(m, I, cond, want_true, gk, Goal::le_val(gn));
}

bool for_or_guard_implies_goal(const Module& m, const FnInfo& I, ValueId cond,
                               ValueId x, const Goal& g) {
  int64_t lo1 = 0, hi1 = -1;
  const Region* r1p = nullptr;
  ValueId iv1{}, bad_i{};
  if (!or_for_parts(m, I, cond, &lo1, &hi1, &r1p, &iv1, &bad_i)) return false;
  const Region& r1 = *r1p;

  // Scalar value checked directly inside Loop 1 (ran at least 1 trip since
  // lo1 <= hi1).
  if (cond_implies_goal(m, I, bad_i, false, x, g)) return true;

  if (g.kind == Goal::LeVal)
    return for_extracts_imply_le(m, I, r1, iv1, lo1, hi1, bad_i, false, x,
                                 g.rhs_val);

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
    if (g.kind == Goal::LeVal) {
      if (for_extracts_imply_le(m, I, r1, iv1, lo1, hi1, cond, want_true, x,
                                g.rhs_val))
        return true;
      continue;
    }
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
  if (site.out_len <= 0 || g.n_out < 1 || len(m, m.out(g, 0)) <= 0)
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
    case Goal::LeVal:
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

bool kernel_prop_reqs(uint16_t opcode, int n_in, ValProp prop,
                      std::pair<int, ValProp> reqs[3], int* n_reqs) {
  const KernelFactRule* rule = find_kernel_fact_rule(opcode);
  if (rule == nullptr) return false;
  switch (rule->prop) {
    case PropRule::Forward:
      if (n_in < 1) return false;
      reqs[0] = {0, prop};
      *n_reqs = 1;
      return true;
    case PropRule::Arg0NotNan:
      if (n_in < 1) return false;
      reqs[0] = {0, ValProp::NotNan};
      *n_reqs = 1;
      return true;
    case PropRule::Arg0NotNanIfPropNotNan:
      if (prop != ValProp::NotNan || n_in < 1) return false;
      reqs[0] = {0, ValProp::NotNan};
      *n_reqs = 1;
      return true;
    case PropRule::Constrain1Arg:
      if (prop != ValProp::NotNan || n_in < 2) return false;
      reqs[0] = {0, ValProp::NotNan};
      reqs[1] = {1, ValProp::Finite};
      *n_reqs = 2;
      return true;
    case PropRule::Constrain2Args:
      if (n_in < 3) return false;
      reqs[0] = {0, ValProp::NotNan};
      reqs[1] = {1, ValProp::Finite};
      reqs[2] = {2, ValProp::Finite};
      *n_reqs = 3;
      return true;
    case PropRule::None:
      return false;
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
    std::pair<int, ValProp> reqs[3];
    int n_reqs = 0;
    if (kernel_prop_reqs(m.sites[op.aux].opcode, op.n_in, prop, reqs,
                         &n_reqs)) {
      for (int i = 0; i < n_reqs; ++i)
        if (!prove_prop_at(m, I, at_oi, m.in(op, reqs[i].first), reqs[i].second,
                           depth + 1))
          return false;
      return true;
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
  if (g.kind == Goal::LeVal) {
    const ValueId ux = unwrap_lossless_f64(m, I, x);
    const ValueId un = unwrap_lossless_f64(m, I, g.rhs_val);
    if (!ux.valid() || !un.valid()) return false;
    if (ux == un && prove_prop_at(m, I, at, ux, ValProp::NotNan, depth + 1))
      return true;
    double lo = 0.0, hi = 0.0;
    bool all_fin = false, no_nan = false;
    if (const_min_max(m, I, ux, &lo, &hi, &all_fin, &no_nan) && no_nan &&
        prove_bound_at(m, I, at, un, true, hi, false, depth + 1, hoist_root,
                       hoist_to))
      return true;
    if (const_min_max(m, I, un, &lo, &hi, &all_fin, &no_nan) && no_nan &&
        prove_bound_at(m, I, at, ux, false, lo, false, depth + 1, hoist_root,
                       hoist_to))
      return true;
    return false;
  }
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
constexpr uint8_t kGuardArm0Rejects = 1, kGuardArm1Rejects = 2, kGuardOp = 4,
                  kGuardArm0ForRejects = 8;

uint8_t guard_kind_of(const Module& m, const Op& op) {
  if (op.kind == OpKind::If && op.n_in == 1 && op.n_regions == 2) {
    uint8_t k = 0;
    if (region_always_rejects(m, op.region_id(0)))
      k |= kGuardArm0Rejects;
    else if (region_may_reject_via_for(m, op.region_id(0)))
      k |= kGuardArm0ForRejects;
    if (region_always_rejects(m, op.region_id(1))) k |= kGuardArm1Rejects;
    return k;
  }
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
      if (kind & kGuardArm0ForRejects) {
        int64_t lo1 = 0, hi1 = -1;
        const Region* r1p = nullptr;
        ValueId iv1{}, bad_i{};
        if (or_for_parts(m, I, cond, &lo1, &hi1, &r1p, &iv1, &bad_i) &&
            region_rejects_on_or_for(m, I, g_op.region_id(0), lo1, hi1, iv1,
                                     bad_i) &&
            by_cond(cond, false))
          return true;
      }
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
}  // namespace
namespace pass_detail {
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
}  // namespace pass_detail
namespace {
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

bool is_lchoose_kernel(const Module& m, const Op& op) {
  return op.kind == OpKind::CallKernel &&
         (KernelCall)op.sub == KernelCall::Forward && op.aux < m.sites.size() &&
         !m.sites[op.aux].stateful && m.sites[op.aux].opcode == OP_LCHOOSE &&
         op.n_in == 2;
}

// Whether op checks its domain when it runs. A Log1p checks only in its
// checked form, which prove_no_throw replaces by the unchecked one.
bool checks_domain(const Module& m, const Op& op) {
  if (is_lchoose_kernel(m, op)) return true;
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
  if (is_lchoose_kernel(m, op)) {
    // Stan Math's binomial_coefficient_log(n, k) is safe whenever n and k are
    // finite with n >= 0, k >= 0, and k <= n (n = k = +inf yields NaN in
    // n - k + 1 and throws; NaN inputs return NaN without throwing).
    const ValueId n = m.in(op, 0), k = m.in(op, 1);
    return prove_at(m, I, at, n, Goal::of(ValProp::Finite), 0, hoist_root,
                    hoist_to) &&
           prove_at(m, I, at, k, Goal::of(ValProp::Finite), 0, hoist_root,
                    hoist_to) &&
           prove_bound_at(m, I, at, n, true, 0.0, false, 0, hoist_root,
                          hoist_to) &&
           prove_bound_at(m, I, at, k, true, 0.0, false, 0, hoist_root,
                          hoist_to) &&
           prove_at(m, I, at, k, Goal::le_val(n), 0, hoist_root, hoist_to);
  }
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
  return checks_domain(m, op) &&
         !domain_proved_at(m, I, op, at, hoist_root, hoist_to);
}
bool op_can_ever_throw(const Module& m, const Op& op) {
  return (op.flags & (kMayThrow | kKeepUnread)) != 0 || checks_domain(m, op);
}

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
    if (domain_of(op, dom) > 0 || is_lchoose_kernel(m, op)) {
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
    vector<OpId> rep(m.num_ops(), OpId{});
    for (const auto& [old_op, new_op] : const_replace) {
      if (old_op.v >= rep.size()) rep.resize(old_op.v + 1, OpId{});
      rep[old_op.v] = new_op;
    }
    vector<RegionId> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](RegionId r) { regions.push_back(r); });
    for (RegionId r : regions) {
      for (OpId& oi : m.region(r).ops) {
        if (oi.v < rep.size() && rep[oi.v].valid()) oi = rep[oi.v];
      }
    }
  }
  if (!rm.empty()) apply_remap(m, fn_idx, rm);
  const int dropped = drop_ops(m, fn_idx, drop);
  if (st) st->ops_removed += dropped;
  return changed;
}
}  // namespace pass_detail
namespace {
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
      std::pair<int, ValProp> reqs[3];
      int n_reqs = 0;
      if (kernel_prop_reqs(m.sites[op.aux].opcode, op.n_in, prop, reqs,
                           &n_reqs)) {
        vector<LeafGuard> tmp = *leaves;
        bool ok = true;
        for (int i = 0; i < n_reqs && ok; ++i)
          ok = expand_to_leaf_guards(m, fn_idx, I, loop_oi,
                                     m.in(op, reqs[i].first), reqs[i].second,
                                     &tmp, depth + 1);
        if (ok) {
          *leaves = std::move(tmp);
          return true;
        }
      }
    }
  }

  // Base case: stop at a small static F64 leaf value dominating the loop.
  const Type& tv = m.type(v);
  if (tv.elem == Elem::F64 && tv.size() >= 1 && tv.size() <= 64) {
    add_leaf_guard(leaves, v, prop);
    return true;
  }
  return false;
}
}  // namespace
namespace pass_detail {
int hoist_check_loops_to_leaf_guards(Module& m, uint32_t fn_idx,
                                     PassStats* st) {
  if (is_post_ad_role(m.functions.at(fn_idx).role)) return 0;

  const FnInfo I = analyze(m, fn_idx, false);
  const size_t n_ops_init = m.num_ops();
  vector<uint8_t> drop_loops(n_ops_init, 0);
  vector<int32_t> wrap_idx(n_ops_init, -1);
  vector<vector<LeafGuard>> wrap_lists;
  bool any_drop = false;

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
      drop_loops[foi.v] = 1;
      any_drop = true;
    } else if (K <= 64 && K * 4 <= N) {
      wrap_idx[foi.v] = static_cast<int32_t>(wrap_lists.size());
      wrap_lists.push_back(std::move(leaves));
    }
  }

  if (!any_drop && wrap_lists.empty()) return 0;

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
      if (oi.v < n_ops_init && (drop_loops[oi.v] || wrap_idx[oi.v] >= 0)) {
        touches = true;
        break;
      }
    }
    if (!touches) continue;
    const vector<OpId> orig_ops = m.region(r).ops;
    m.region(r).ops.clear();
    b.set_region(r);
    for (OpId oi : orig_ops) {
      if (oi.v < n_ops_init && drop_loops[oi.v]) {
        ++changed;
        if (st) ++st->ops_removed;
        continue;
      }
      if (oi.v >= n_ops_init || wrap_idx[oi.v] < 0) {
        m.region(r).ops.push_back(oi);
        continue;
      }
      ValueId any_bad{};
      auto or_bad = [&](ValueId c) {
        any_bad = any_bad.valid() ? b.binary(BinaryOp::Or, any_bad, c) : c;
      };
      for (const LeafGuard& lg : wrap_lists[(size_t)wrap_idx[oi.v]]) {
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
}  // namespace pass_detail

namespace {

// Resolves `v` to a compile-time readable buffer (m.pool for Const, or
// opt.data_ptr / m.data_pool for Arg), unwrapping CheckIndex/Copy. Returns
// nullptr if `v` is not statically backed by a constant or data buffer.
const double* static_buffer_of(const Module& m, const FnInfo& I, ValueId v,
                               const double* data, int64_t data_size) {
  for (int depth = 0; depth < 16; ++depth) {
    const OpId d = I.def(v);
    if (!d.valid()) return nullptr;
    const Op op = m.op(d);
    if (op.kind == OpKind::Const && op.n_out == 1) {
      const int64_t n = len(m, v);
      if (n <= 0 || (int64_t)op.aux + n > (int64_t)m.pool.size())
        return nullptr;
      return m.pool.data() + op.aux;
    }
    if (op.kind == OpKind::Arg && op.n_out == 1) {
      const int64_t n = len(m, v);
      if (!data || n <= 0 || (int64_t)op.aux + n > data_size) return nullptr;
      return data + op.aux;
    }
    if ((op.kind == OpKind::CheckIndex || op.kind == OpKind::Copy) &&
        op.n_in >= 1) {
      v = m.in(op, 0);
      continue;
    }
    return nullptr;
  }
  return nullptr;
}

[[gnu::noinline]] ValueId ps_add_value(Module& m, Type t) {
  return add_value(m, t);
}

[[gnu::noinline]] OpId ps_add_op(Module& m, OpKind kind, uint16_t sub,
                                 std::initializer_list<ValueId> ins,
                                 std::initializer_list<ValueId> outs,
                                 uint32_t aux = 0, uint8_t law = 0,
                                 uint8_t flags = 0) {
  return add_op(m, kind, sub, ins, outs, aux, law, flags);
}

[[gnu::noinline]] ValueId ps_emit_const(Module& m, std::vector<OpId>& out,
                                        Type t, const double* vals) {
  const auto [op, v] = new_const(m, t, vals);
  out.push_back(op);
  return v;
}

[[gnu::noinline]] ValueId ps_emit_val_op(Module& m, std::vector<OpId>& out,
                                         Type t, OpKind kind, uint16_t sub,
                                         std::initializer_list<ValueId> ins,
                                         uint32_t aux = 0, uint8_t law = 0,
                                         uint8_t flags = 0) {
  const ValueId v = add_value(m, t);
  out.push_back(add_op(m, kind, sub, ins, {v}, aux, law, flags));
  return v;
}

[[gnu::noinline]] uint32_t ps_push_site(Module& m, KernelSite&& ks) {
  const uint32_t idx = static_cast<uint32_t>(m.sites.size());
  m.sites.push_back(std::move(ks));
  return idx;
}

// Emits a pure scalar I1 value testing that every element of `v` satisfies
// `|v[i]| <= bound` (when `strict` is false) or `|v[i]| < bound` (when
// `strict` is true, e.g. bound = +Inf for all_finite). NaN always fails.
ValueId emit_vec_abs_bound_check(Module& m, ValueId v, double bound,
                                 bool strict, vector<OpId>& out_ops) {
  const int64_t n = len(m, v);
  const CmpOp cmp = strict ? CmpOp::Lt : CmpOp::Le;
  const ValueId c_bound = ps_emit_const(m, out_ops, Type::scalar(), &bound);
  Type i1_t = Type::scalar(Elem::I1);
  if (n == 0) {
    const double d_true = 1.0;
    return ps_emit_const(m, out_ops, i1_t, &d_true);
  }
  if (n == 1) {
    const ValueId av = ps_emit_val_op(m, out_ops, Type::scalar(), OpKind::Unary,
                                      (uint16_t)UnaryOp::Fabs, {v});
    return ps_emit_val_op(m, out_ops, i1_t, OpKind::Cmp, (uint16_t)cmp,
                          {av, c_bound});
  }
  const double d_lo = 0.0;
  const double d_hi = static_cast<double>(n - 1);
  Type i32_t = Type::scalar(Elem::I32);
  const ValueId c_lo = ps_emit_const(m, out_ops, i32_t, &d_lo);
  const ValueId c_hi = ps_emit_const(m, out_ops, i32_t, &d_hi);

  if (n >= 16 && n <= std::numeric_limits<int32_t>::max()) {
    // Use an Elem::I32 violation count (`bad += select(in_range, 0, 1);
    // ok = (bad == 0)`) instead of an Elem::I1 And reduction so loop lowering
    // and codegen keep the fast vector/scalar path. NaN fails `cmp` and counts
    // as a violation.
    const double d_one = 1.0;
    const ValueId c_one = ps_emit_const(m, out_ops, i32_t, &d_one);

    const RegionId body_id{static_cast<uint32_t>(m.regions.size())};
    m.regions.emplace_back();
    const ValueId iv = ps_add_value(m, i32_t);
    const ValueId acc = ps_add_value(m, i32_t);
    m.regions[body_id.v].args = {iv, acc};

    vector<OpId> bops;
    const ValueId elem =
        ps_emit_val_op(m, bops, Type::scalar(), OpKind::Extract, 0, {v, iv});
    const ValueId av = ps_emit_val_op(m, bops, Type::scalar(), OpKind::Unary,
                                      (uint16_t)UnaryOp::Fabs, {elem});
    const ValueId in_range = ps_emit_val_op(m, bops, i1_t, OpKind::Cmp,
                                            (uint16_t)cmp, {av, c_bound});
    const ValueId inc = ps_emit_val_op(m, bops, i32_t, OpKind::Select, 0,
                                       {in_range, c_lo, c_one});
    const ValueId nxt = ps_emit_val_op(m, bops, i32_t, OpKind::Binary,
                                       (uint16_t)BinaryOp::Add, {acc, inc});
    bops.push_back(ps_add_op(m, OpKind::Yield, 0, {nxt}, {}));
    m.regions[body_id.v].ops = std::move(bops);

    const ValueId bad = ps_add_value(m, i32_t);
    const OpId for_op = ps_add_op(m, OpKind::For, 0, {c_lo, c_hi, c_lo}, {bad});
    m.set_op_region(for_op, body_id, 1);
    out_ops.push_back(for_op);
    return ps_emit_val_op(m, out_ops, i1_t, OpKind::Cmp, (uint16_t)CmpOp::Eq,
                          {bad, c_lo});
  }

  const double d_true = 1.0;
  const ValueId c_true = ps_emit_const(m, out_ops, i1_t, &d_true);

  const RegionId body_id{static_cast<uint32_t>(m.regions.size())};
  m.regions.emplace_back();
  const ValueId iv = ps_add_value(m, i32_t);
  const ValueId acc = ps_add_value(m, i1_t);
  m.regions[body_id.v].args = {iv, acc};

  vector<OpId> bops;
  const ValueId elem =
      ps_emit_val_op(m, bops, Type::scalar(), OpKind::Extract, 0, {v, iv});
  const ValueId av = ps_emit_val_op(m, bops, Type::scalar(), OpKind::Unary,
                                    (uint16_t)UnaryOp::Fabs, {elem});
  const ValueId one_ok =
      ps_emit_val_op(m, bops, i1_t, OpKind::Cmp, (uint16_t)cmp, {av, c_bound});
  const ValueId next_ok = ps_emit_val_op(
      m, bops, i1_t, OpKind::Binary, (uint16_t)BinaryOp::And, {acc, one_ok});
  bops.push_back(ps_add_op(m, OpKind::Yield, 0, {next_ok}, {}));
  m.regions[body_id.v].ops = std::move(bops);

  const ValueId ok = ps_add_value(m, i1_t);
  const OpId for_op = ps_add_op(m, OpKind::For, 0, {c_lo, c_hi, c_true}, {ok});
  m.set_op_region(for_op, body_id, 1);
  out_ops.push_back(for_op);
  return ok;
}

// Rewrites single-vector multi_normal_cholesky_lpdf(y | mu, s * L_data) when
// `L_data` is a statically known finite matrix with diagonal entries in
// [1e-100, 1e100] and entries bounded by 1e100, and `s` is an active scalar:
//   if (1e-100 <= s <= 1e100 && |y| <= 1e150 && |mu| <= 1e150)
//     multi_normal_cholesky_lpdf(y / s | mu / s, L_data) - n * log(s) [- log|L|
//     if propto]
//   else
//     original s * L_data and multi_normal_cholesky_lpdf(y | mu, s * L_data)
// This replaces O(n^3) trtri + O(n^2) L-partial/mul per gradient eval with two
// O(n^2) triangular solves while preserving exact domain/exception semantics.
int rewrite_scaled_mnc(Module& m, uint32_t fn_idx, const PassOptions& opt) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/true);
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = static_cast<int64_t>(m.data_pool.size());
  }

  int changed = 0;
  vector<uint8_t> moved_ops;
  vector<uint32_t> moved_keys;
  vector<OpId> local_mul_def;
  vector<uint32_t> local_mul_keys;
  std::function<void(RegionId)> walk = [&](RegionId r) {
    // Copy op list before mutating m.region(r).ops.
    const vector<OpId> orig_ops = m.region(r).ops;
    vector<OpId> new_ops;
    new_ops.reserve(orig_ops.size());

    // First recurse into nested control regions.
    for (OpId oi : orig_ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
    }

    // Track single-use Binary::Mul ops in this region so we can move
    // them into the cold fallback branch when rewritten.
    for (OpId oi : orig_ops) {
      const Op op = m.op(oi);
      if (op.n_out != 1 || (op.flags & kEffect)) continue;
      if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Mul &&
          op.n_in == 2) {
        const uint32_t vid = m.out(op, 0).v;
        if (vid >= local_mul_def.size()) local_mul_def.resize(vid + 1, OpId{});
        if (!local_mul_def[vid].valid()) local_mul_keys.push_back(vid);
        local_mul_def[vid] = oi;
      }
    }

    for (OpId oi : orig_ops) {
      if (oi.v < moved_ops.size() && moved_ops[oi.v]) continue;
      const Op op = m.op(oi);
      if (op.kind != OpKind::CallKernel ||
          (KernelCall)op.sub != KernelCall::Forward || op.n_in != 3 ||
          op.n_out != 1 || op.aux >= m.sites.size()) {
        new_ops.push_back(oi);
        continue;
      }
      const KernelSite old_site = m.sites[op.aux];
      if (old_site.opcode != OP_MULTI_NORMAL_CHOL_LPDF ||
          old_site.udata != nullptr || old_site.n_in != 3 ||
          old_site.out_len != 1) {
        new_ops.push_back(oi);
        continue;
      }
      const DensityMode dm = DensityMode::of(old_site.variant);
      if (dm.elementwise || (dm.active & 4u) == 0) {
        new_ops.push_back(oi);
        continue;
      }
      const VectorizedLayout layout = vectorized_layout(
          old_site.idata.data(), static_cast<int>(old_site.idata.size()), 2);
      if (layout.is_array(0) || layout.is_array(1) || layout.width < 1) {
        new_ops.push_back(oi);
        continue;
      }
      const int64_t n = layout.width;
      const ValueId y = m.in(op, 0);
      const ValueId mu = m.in(op, 1);
      const ValueId L_mul = m.in(op, 2);
      const ValueId out = m.out(op, 0);
      if (len(m, y) != n || len(m, mu) != n || len(m, L_mul) != n * n ||
          len(m, out) != 1 || m.type(y).rank > 1 || m.type(mu).rank > 1 ||
          !f64(m, y) || !f64(m, mu) || !f64(m, L_mul)) {
        new_ops.push_back(oi);
        continue;
      }

      const OpId mul_id = I.def(L_mul);
      if (!mul_id.valid()) {
        new_ops.push_back(oi);
        continue;
      }
      const Op mul_op = m.op(mul_id);
      if (mul_op.n_in != 2 || mul_op.n_out != 1 || (mul_op.flags & kEffect)) {
        new_ops.push_back(oi);
        continue;
      }
      if (mul_op.kind != OpKind::Binary ||
          (BinaryOp)mul_op.sub != BinaryOp::Mul) {
        new_ops.push_back(oi);
        continue;
      }

      ValueId s{}, L_data{};
      const ValueId a = m.in(mul_op, 0), b = m.in(mul_op, 1);
      if (len(m, a) == 1 && len(m, b) == n * n && f64(m, a) && f64(m, b)) {
        s = a;
        L_data = b;
      } else if (len(m, b) == 1 && len(m, a) == n * n && f64(m, b) &&
                 f64(m, a)) {
        s = b;
        L_data = a;
      } else {
        new_ops.push_back(oi);
        continue;
      }
      if (!I.active[s.v] || I.active[L_data.v]) {
        new_ops.push_back(oi);
        continue;
      }

      const double* L_ptr = static_buffer_of(m, I, L_data, data, data_size);
      if (!L_ptr) {
        new_ops.push_back(oi);
        continue;
      }
      bool L_ok = true;
      double log_det_L = 0.0;
      for (int64_t idx = 0; idx < n * n; ++idx) {
        const double x = L_ptr[idx];
        if (!std::isfinite(x) || std::fabs(x) > 1e30) {
          L_ok = false;
          break;
        }
      }
      if (L_ok) {
        for (int64_t i = 0; i < n; ++i) {
          const double d = L_ptr[i + i * n];
          if (!(d >= 1e-30 && d <= 1e30)) {
            L_ok = false;
            break;
          }
          log_det_L += std::log(d);
        }
      }
      if (!L_ok) {
        new_ops.push_back(oi);
        continue;
      }

      // Check compile-time bounds for static y / mu to avoid runtime loops.
      auto static_bounded = [&](ValueId v, bool* known_ok) -> bool {
        const double* p = static_buffer_of(m, I, v, data, data_size);
        if (!p) return false;
        *known_ok = true;
        for (int64_t i = 0; i < n; ++i) {
          if (!(std::fabs(p[i]) <= 1e30)) {
            *known_ok = false;
            break;
          }
        }
        return true;
      };
      bool y_known_ok = false, mu_known_ok = false;
      const bool y_static = static_bounded(y, &y_known_ok);
      const bool mu_static = static_bounded(mu, &mu_known_ok);
      if ((y_static && !y_known_ok) || (mu_static && !mu_known_ok)) {
        new_ops.push_back(oi);
        continue;
      }

      // Bind replacement kernel sites before mutating IR so a missing
      // kernel leaves the region untouched.
      KernelSite mnc_fast_ks, mnc_else_ks;
      // Only the centered/scaled residual is active; zero mu and L_data are
      // constant data so mnc_direct_fwd skips both inv_L and d_mu.
      const DensityMode new_dm{/*active=*/1u,
                               /*elementwise=*/false,
                               /*propto=*/dm.propto};
      if (!bind_kernel_site(OP_MULTI_NORMAL_CHOL_LPDF, new_dm.byte(),
                            {n, n, n * n}, 1, old_site.idata, nullptr,
                            &mnc_fast_ks) ||
          !bind_kernel_site(OP_MULTI_NORMAL_CHOL_LPDF, old_site.variant,
                            {n, n, n * n}, 1, old_site.idata, nullptr,
                            &mnc_else_ks)) {
        new_ops.push_back(oi);
        continue;
      }

      // Guard: 1e-30 <= s <= 1e30 and |y|, |mu| <= 1e30 (matching L_data in
      // [1e-30, 1e30]) so every forward AND reverse-mode intermediate (diff,
      // inv_s, scaled, d_scaled * diff, s^2) stays finite and well-scaled.
      // NaN/Inf/0/negative/extreme inputs take the exact original fallback.
      const double lo_s = 1e-30, hi_s = 1e30;
      const ValueId c_lo = ps_emit_const(m, new_ops, Type::scalar(), &lo_s);
      const ValueId c_hi = ps_emit_const(m, new_ops, Type::scalar(), &hi_s);
      Type i1_t = Type::scalar(Elem::I1);
      const ValueId ge_lo = ps_emit_val_op(m, new_ops, i1_t, OpKind::Cmp,
                                           (uint16_t)CmpOp::Ge, {s, c_lo});
      const ValueId le_hi = ps_emit_val_op(m, new_ops, i1_t, OpKind::Cmp,
                                           (uint16_t)CmpOp::Le, {s, c_hi});
      ValueId cond = ps_emit_val_op(m, new_ops, i1_t, OpKind::Binary,
                                    (uint16_t)BinaryOp::And, {ge_lo, le_hi});
      if (!y_static) {
        const ValueId y_ok =
            emit_vec_abs_bound_check(m, y, 1e30, /*strict=*/false, new_ops);
        cond = ps_emit_val_op(m, new_ops, i1_t, OpKind::Binary,
                              (uint16_t)BinaryOp::And, {cond, y_ok});
      }
      if (!mu_static) {
        const ValueId mu_ok =
            emit_vec_abs_bound_check(m, mu, 1e30, /*strict=*/false, new_ops);
        cond = ps_emit_val_op(m, new_ops, i1_t, OpKind::Binary,
                              (uint16_t)BinaryOp::And, {cond, mu_ok});
      }

      // Build contiguous Then and Else regions for OpKind::If.
      const RegionId then_id{static_cast<uint32_t>(m.regions.size())};
      m.regions.emplace_back();
      const RegionId else_id{static_cast<uint32_t>(m.regions.size())};
      m.regions.emplace_back();

      // Then branch: inv_s = 1 / s; diff = y - mu; scaled = diff * inv_s;
      // lp = mnc(scaled | 0, L_data) - (n * log(s) [+ log_det_L if propto]).
      // Subtracting before scaling avoids catastrophic cancellation when y and
      // mu are large and nearly equal.
      vector<OpId> tops;
      const double one = 1.0, dn = static_cast<double>(n);
      const ValueId c_one = ps_emit_const(m, tops, Type::scalar(), &one);
      const ValueId c_n = ps_emit_const(m, tops, Type::scalar(), &dn);
      Type vec_t = m.type(y);
      vec_t.flags = 0;
      const vector<double> zeros(static_cast<size_t>(n), 0.0);
      const ValueId c_zero = ps_emit_const(m, tops, vec_t, zeros.data());
      const ValueId inv_s =
          ps_emit_val_op(m, tops, Type::scalar(), OpKind::Binary,
                         (uint16_t)BinaryOp::Div, {c_one, s});
      const ValueId diff = ps_emit_val_op(m, tops, vec_t, OpKind::Binary,
                                          (uint16_t)BinaryOp::Sub, {y, mu});
      const ValueId scaled =
          ps_emit_val_op(m, tops, vec_t, OpKind::Binary,
                         (uint16_t)BinaryOp::Mul, {diff, inv_s});
      const uint32_t mnc_fast_site = ps_push_site(m, std::move(mnc_fast_ks));
      const ValueId lp_base =
          ps_emit_val_op(m, tops, Type::scalar(), OpKind::CallKernel,
                         (uint16_t)KernelCall::Forward,
                         {scaled, c_zero, L_data}, mnc_fast_site, 0, kMayThrow);
      const ValueId log_s = ps_emit_val_op(
          m, tops, Type::scalar(), OpKind::Unary, (uint16_t)UnaryOp::Log, {s});
      ValueId pen = ps_emit_val_op(m, tops, Type::scalar(), OpKind::Binary,
                                   (uint16_t)BinaryOp::Mul, {c_n, log_s});
      if (dm.propto) {
        const ValueId c_ld = ps_emit_const(m, tops, Type::scalar(), &log_det_L);
        pen = ps_emit_val_op(m, tops, Type::scalar(), OpKind::Binary,
                             (uint16_t)BinaryOp::Add, {pen, c_ld});
      }
      const ValueId lp_then =
          ps_emit_val_op(m, tops, Type::scalar(), OpKind::Binary,
                         (uint16_t)BinaryOp::Sub, {lp_base, pen});
      tops.push_back(ps_add_op(m, OpKind::Yield, 0, {lp_then}, {}));
      m.regions[then_id.v].ops = std::move(tops);

      // Else branch: move single-use local `s * L_data` in when possible, then
      // evaluate the exact original multi_normal_cholesky_lpdf.
      vector<OpId> eops;
      if (L_mul.v < local_mul_def.size() && local_mul_def[L_mul.v] == mul_id &&
          I.n_uses(L_mul) == 1) {
        eops.push_back(mul_id);
        if (mul_id.v >= moved_ops.size()) moved_ops.resize(mul_id.v + 1, 0);
        if (!moved_ops[mul_id.v]) {
          moved_ops[mul_id.v] = 1;
          moved_keys.push_back(mul_id.v);
        }
        new_ops.erase(std::remove(new_ops.begin(), new_ops.end(), mul_id),
                      new_ops.end());
      }
      const uint32_t mnc_else_site = ps_push_site(m, std::move(mnc_else_ks));
      const ValueId lp_else =
          ps_emit_val_op(m, eops, Type::scalar(), OpKind::CallKernel,
                         (uint16_t)KernelCall::Forward, {y, mu, L_mul},
                         mnc_else_site, 0, kMayThrow);
      eops.push_back(ps_add_op(m, OpKind::Yield, 0, {lp_else}, {}));
      m.regions[else_id.v].ops = std::move(eops);

      const OpId if_op = ps_add_op(m, OpKind::If, 0, {cond}, {out});
      m.set_op_region(if_op, then_id, 2);
      new_ops.push_back(if_op);
      ++changed;
    }
    for (uint32_t k : moved_keys) moved_ops[k] = 0;
    moved_keys.clear();
    for (uint32_t k : local_mul_keys) local_mul_def[k] = OpId{};
    local_mul_keys.clear();
    m.region(r).ops = std::move(new_ops);
  };
  walk(m.functions[fn_idx].body);
  return changed;
}

}  // namespace
namespace pass_detail {
// Rewrites binomial_lpmf(n, N, inv_logit(eta)) to a finite-guarded
// binomial_logit_lpmf(n, N, eta) so finite inputs skip inv_logit + log + log1m
// while eta = +-Inf / NaN preserve exact binomial_lpmf(n, N, inv_logit(eta))
// semantics (including no domain_error on +-Inf).
int rewrite_binomial_inv_logit(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
  int changed = 0;
  vector<uint8_t> moved_ops;
  vector<uint32_t> moved_keys;
  vector<uint8_t> local_ops;
  vector<uint32_t> local_ops_keys;
  std::function<void(RegionId)> walk = [&](RegionId r) {
    const vector<OpId> orig_ops = m.region(r).ops;
    vector<OpId> new_ops;
    new_ops.reserve(orig_ops.size());

    auto is_binomial_logit_guard = [&](const Op& if_op) -> bool {
      if (if_op.kind != OpKind::If || if_op.n_regions != 2 || if_op.n_out != 1)
        return false;
      const auto& t_ops = m.region(if_op.region_id(0)).ops;
      const auto& e_ops = m.region(if_op.region_id(1)).ops;
      if (t_ops.size() < 2 || e_ops.size() < 2) return false;
      if (m.op(t_ops.back()).kind != OpKind::Yield ||
          m.op(e_ops.back()).kind != OpKind::Yield)
        return false;
      const Op t_call = m.op(t_ops[t_ops.size() - 2]);
      const Op e_call = m.op(e_ops[e_ops.size() - 2]);
      if (t_call.kind != OpKind::CallKernel ||
          (KernelCall)t_call.sub != KernelCall::Forward || t_call.n_in != 1 ||
          t_call.aux >= m.sites.size() ||
          m.sites[t_call.aux].opcode != OP_BINOMIAL_LOGIT_LPMF)
        return false;
      if (e_call.kind != OpKind::CallKernel ||
          (KernelCall)e_call.sub != KernelCall::Forward || e_call.n_in != 1 ||
          e_call.aux >= m.sites.size() ||
          m.sites[e_call.aux].opcode != OP_BINOMIAL_LPMF)
        return false;
      const OpId inv_id = I.def(m.in(e_call, 0));
      if (!inv_id.valid()) return false;
      const Op inv_op = m.op(inv_id);
      return inv_op.kind == OpKind::Unary &&
             (UnaryOp)inv_op.sub == UnaryOp::InvLogit && inv_op.n_in == 1 &&
             m.in(inv_op, 0) == m.in(t_call, 0);
    };

    for (OpId oi : orig_ops) {
      const Op op = m.op(oi);
      if (is_binomial_logit_guard(op)) continue;
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
    }

    for (OpId oi : orig_ops) {
      if (oi.v >= local_ops.size()) local_ops.resize(oi.v + 1, 0);
      if (!local_ops[oi.v]) {
        local_ops[oi.v] = 1;
        local_ops_keys.push_back(oi.v);
      }
    }

    for (OpId oi : orig_ops) {
      if (oi.v < moved_ops.size() && moved_ops[oi.v]) continue;
      const Op op = m.op(oi);
      if (op.kind != OpKind::CallKernel ||
          (KernelCall)op.sub != KernelCall::Forward || op.n_in != 1 ||
          op.n_out != 1 || op.aux >= m.sites.size()) {
        new_ops.push_back(oi);
        continue;
      }
      const KernelSite old_site = m.sites[op.aux];
      if (old_site.opcode != OP_BINOMIAL_LPMF || old_site.udata != nullptr ||
          old_site.n_in != 1 || old_site.out_len != 1) {
        new_ops.push_back(oi);
        continue;
      }
      const ValueId p = m.in(op, 0);
      const ValueId out = m.out(op, 0);
      const OpId inv_id = I.def(p);
      // Require len >= 32 so the runtime |eta| <= 12 guard + If region does
      // not add net overhead on small vectors (N = 12..28).
      if (!inv_id.valid() || len(m, out) != 1 || len(m, p) < 32) {
        new_ops.push_back(oi);
        continue;
      }
      const Op inv_op = m.op(inv_id);
      if (inv_op.kind != OpKind::Unary ||
          (UnaryOp)inv_op.sub != UnaryOp::InvLogit || inv_op.n_in != 1 ||
          inv_op.n_out != 1 || (inv_op.flags & kEffect)) {
        new_ops.push_back(oi);
        continue;
      }
      const ValueId eta = m.in(inv_op, 0);
      if (!f64(m, eta) || len(m, eta) != len(m, p) || m.type(eta).rank > 1) {
        new_ops.push_back(oi);
        continue;
      }
      KernelSite logit_ks, orig_ks;
      if (!bind_kernel_site(OP_BINOMIAL_LOGIT_LPMF, old_site.variant,
                            {len(m, eta)}, 1, old_site.idata, nullptr,
                            &logit_ks) ||
          !bind_kernel_site(OP_BINOMIAL_LPMF, old_site.variant, {len(m, p)}, 1,
                            old_site.idata, nullptr, &orig_ks)) {
        new_ops.push_back(oi);
        continue;
      }

      // Guard |eta[i]| <= 12.0 where inv_logit(eta) matches binomial_lpmf on
      // both lp (~1e-13) and gradient (~1.2e-12 with logistic_slope). Larger
      // magnitudes, saturated logits, +-Inf, and NaN fall back to the original
      // binomial_lpmf(n, N, inv_logit(eta)) to preserve exact classification
      // and rounding behavior.
      const ValueId cond =
          emit_vec_abs_bound_check(m, eta, 12.0, /*strict=*/false, new_ops);

      const RegionId then_id{static_cast<uint32_t>(m.regions.size())};
      m.regions.emplace_back();
      const RegionId else_id{static_cast<uint32_t>(m.regions.size())};
      m.regions.emplace_back();

      // Then branch: binomial_logit_lpmf(n, N, eta).
      const uint32_t logit_site = ps_push_site(m, std::move(logit_ks));
      const ValueId lp_then = ps_add_value(m, Type::scalar());
      m.regions[then_id.v].ops = {
          ps_add_op(m, OpKind::CallKernel, (uint16_t)KernelCall::Forward, {eta},
                    {lp_then}, logit_site, 0, kMayThrow),
          ps_add_op(m, OpKind::Yield, 0, {lp_then}, {})};

      // Else branch: move single-use local inv_logit into the cold branch.
      vector<OpId> eops;
      if (inv_id.v < local_ops.size() && local_ops[inv_id.v] &&
          I.n_uses(p) == 1) {
        eops.push_back(inv_id);
        if (inv_id.v >= moved_ops.size()) moved_ops.resize(inv_id.v + 1, 0);
        if (!moved_ops[inv_id.v]) {
          moved_ops[inv_id.v] = 1;
          moved_keys.push_back(inv_id.v);
        }
        new_ops.erase(std::remove(new_ops.begin(), new_ops.end(), inv_id),
                      new_ops.end());
      }
      const uint32_t orig_site = ps_push_site(m, std::move(orig_ks));
      const ValueId lp_else = ps_emit_val_op(
          m, eops, Type::scalar(), OpKind::CallKernel,
          (uint16_t)KernelCall::Forward, {p}, orig_site, 0, kMayThrow);
      eops.push_back(ps_add_op(m, OpKind::Yield, 0, {lp_else}, {}));
      m.regions[else_id.v].ops = std::move(eops);

      const OpId if_op = ps_add_op(m, OpKind::If, 0, {cond}, {out});
      m.set_op_region(if_op, then_id, 2);
      new_ops.push_back(if_op);
      ++changed;
    }
    for (uint32_t k : moved_keys) moved_ops[k] = 0;
    moved_keys.clear();
    for (uint32_t k : local_ops_keys) local_ops[k] = 0;
    local_ops_keys.clear();
    m.region(r).ops = std::move(new_ops);
  };
  walk(m.functions[fn_idx].body);
  return changed;
}
}  // namespace pass_detail

PassStats run_stanlir_passes(Module& m, uint32_t fn_idx,
                             const PassOptions& opt) {
  PassStats st;
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (is_post_ad_role(role)) return st;
  const auto check = [&](const char* pass_name) {
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High, pass_name);
  };
  check("run_stanlir_passes:entry");
  if (opt.dce) {
    pass_dce_and_cleanup(m, fn_idx, &st);
    check("dce_and_cleanup");
  }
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
    if (opt.store_forward) {
      pass_forward_stores_and_inplace(m, fn_idx, opt, &st);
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
  // Unified forward matrix-structure lattice (MatProp) propagation and
  // zero-matcher specialization of OP_CHOLESKY, OP_GEMM, and OP_QUAD_FORM_SYM.
  {
    const pass_detail::FnInfo info =
        pass_detail::analyze(m, fn_idx, /*activity=*/false);
    vector<MatProp> mprop(m.types.size(), kMatNone);
    // In StanLIR, lowered matrix values are often flat rank-1 vectors of length
    // n * n rather than rank-2 Types. Track each value's proven square order
    // (0 if unknown/non-square) alongside mprop so MatProp propagates uniformly
    // through both rank-1 and rank-2 IR.
    vector<int64_t> mat_dim(m.types.size(), 0);
    const auto square_dim = [&](ValueId v) -> int64_t {
      if (mat_dim[v.v] > 0) return mat_dim[v.v];
      const Type& t = m.type(v);
      return (t.rank == 2 && t.dims[0] > 0 && t.dims[0] == t.dims[1])
                 ? t.dims[0]
                 : 0;
    };
    const auto inspect_const_square = [&](ValueId v, int64_t n) -> MatProp {
      if (n <= 0 || n > 256) return kMatNone;
      const OpId d = info.def(v);
      if (!d.valid()) return kMatNone;
      const Op dop = m.op(d);
      if (dop.kind != OpKind::Const || dop.n_out != 1 ||
          (int64_t)dop.aux + n * n > (int64_t)m.pool.size())
        return kMatNone;
      const double* p = m.pool.data() + dop.aux;
      bool exact_sym = true, lower = true, upper = true, diag = true,
           all_fin = true;
      for (int64_t j = 0; j < n && all_fin; ++j) {
        for (int64_t i = 0; i < n; ++i) {
          const double x = p[i + j * n];
          if (!std::isfinite(x)) {
            all_fin = false;
            break;
          }
          if (i < j && x != 0.0) {
            lower = false;
            diag = false;
          } else if (i > j && x != 0.0) {
            upper = false;
            diag = false;
          }
          if (i > j && bits_of(x) != bits_of(p[j + i * n])) exact_sym = false;
        }
      }
      if (!all_fin) return kMatNone;
      MatProp mp = kMatDeadZeroTriAdj;
      if (lower) mp |= kMatLowerTri;
      if (upper) mp |= kMatUpperTri;
      if (diag) mp |= kMatDiagonal;
      if (exact_sym) mp |= kMatExactSym | kMatSymmetric;
      return mp;
    };
    const auto prop_of = [&](ValueId v, int64_t expected_n) -> MatProp {
      if (mprop[v.v] != kMatNone &&
          (mat_dim[v.v] == 0 || mat_dim[v.v] == expected_n))
        return mprop[v.v];
      return inspect_const_square(v, expected_n);
    };
    // Require genuine compile-time finiteness (immutable Const with all
    // entries finite) before omitting kMatTriNeedsCheck; value_never_inf does
    // not exclude NaN (e.g. Sin(NaN) or InvLogit(NaN)).
    const auto const_all_finite = [&](ValueId v) -> bool {
      const OpId d = info.def(v);
      if (!d.valid()) return false;
      const Op dop = m.op(d);
      const int64_t n = len(m, v);
      if (dop.kind != OpKind::Const || dop.n_out != 1 || n <= 0 ||
          (int64_t)dop.aux + n > (int64_t)m.pool.size())
        return false;
      const double* p = m.pool.data() + dop.aux;
      for (int64_t i = 0; i < n; ++i)
        if (!std::isfinite(p[i])) return false;
      return true;
    };
    const auto set_variant = [&](OpId oi, uint32_t site_idx,
                                 uint8_t new_variant) {
      if (new_variant == m.sites[site_idx].variant) return;
      // Copy before push_back so reallocating m.sites cannot dangle the source.
      KernelSite tagged = m.sites[site_idx];
      tagged.variant = new_variant;
      m.sites.push_back(std::move(tagged));
      m.set_op_aux(oi, static_cast<uint32_t>(m.sites.size() - 1));
    };
    const auto is_transpose_of = [&](ValueId maybe_t, ValueId orig) -> bool {
      const OpId tid = info.def(maybe_t);
      if (!tid.valid()) return false;
      const Op top = m.op(tid);
      return top.kind == OpKind::CallKernel &&
             (KernelCall)top.sub == KernelCall::Forward && top.n_in == 1 &&
             top.aux < m.sites.size() &&
             m.sites[top.aux].opcode == OP_TRANSPOSE && m.in(top, 0) == orig;
    };

    for (OpId oi : info.ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Const && op.n_out == 1) {
        const ValueId v = m.out(op, 0);
        const int64_t n = square_dim(v);
        if (n > 0) {
          mprop[v.v] = inspect_const_square(v, n);
          mat_dim[v.v] = n;
        }
        continue;
      }
      if ((op.kind == OpKind::Copy || op.kind == OpKind::CheckIndex) &&
          op.n_in >= 1 && op.n_out == 1) {
        const ValueId in0 = m.in(op, 0), out0 = m.out(op, 0);
        mprop[out0.v] = mprop[in0.v];
        mat_dim[out0.v] = mat_dim[in0.v];
        continue;
      }
      if (op.kind == OpKind::Reshape && op.n_in == 1 && op.n_out == 1) {
        const ValueId in0 = m.in(op, 0), out0 = m.out(op, 0);
        const int64_t ni = square_dim(in0);
        if (ni > 0 && len(m, out0) == ni * ni) {
          mprop[out0.v] = mprop[in0.v];
          mat_dim[out0.v] = ni;
        }
        continue;
      }
      if (op.kind == OpKind::Binary && op.n_in == 2 && op.n_out == 1) {
        const BinaryOp bop = (BinaryOp)op.sub;
        const ValueId a = m.in(op, 0), b = m.in(op, 1), out0 = m.out(op, 0);
        const int64_t na = square_dim(a), nb = square_dim(b);
        const int64_t lo = len(m, out0);
        if (bop == BinaryOp::Mul) {
          if (na > 0 && lo == na * na && len(m, b) == 1) {
            mprop[out0.v] = mat_prop_scale(mprop[a.v], const_all_finite(b));
            mat_dim[out0.v] = na;
          } else if (nb > 0 && lo == nb * nb && len(m, a) == 1) {
            mprop[out0.v] = mat_prop_scale(mprop[b.v], const_all_finite(a));
            mat_dim[out0.v] = nb;
          }
        } else if (bop == BinaryOp::Add || bop == BinaryOp::Sub) {
          if (na > 0 && nb == na && lo == na * na) {
            mprop[out0.v] = mat_prop_meet(mprop[a.v], mprop[b.v]);
            mat_dim[out0.v] = na;
          } else if (na > 0 && lo == na * na && len(m, b) == 1) {
            mprop[out0.v] = mprop[a.v] & (kMatSymmetric | kMatExactSym);
            mat_dim[out0.v] = na;
          } else if (nb > 0 && lo == nb * nb && len(m, a) == 1) {
            mprop[out0.v] = mprop[b.v] & (kMatSymmetric | kMatExactSym);
            mat_dim[out0.v] = nb;
          }
        }
        continue;
      }
      if (op.kind != OpKind::CallKernel ||
          (KernelCall)op.sub != KernelCall::Forward || op.aux >= m.sites.size())
        continue;

      const uint32_t site_idx = op.aux;
      const ValueId out0 = op.n_out >= 1 ? m.out(op, 0) : ValueId{};
      const int64_t out_len = out0.valid() ? len(m, out0) : 0;

      // Consumers: specialize sites from propagated MatProp facts.
      // Never hold a reference into m.sites across set_variant (push_back may
      // reallocate m.sites).
      uint8_t new_variant = m.sites[site_idx].variant;
      {
        const KernelSite& site = m.sites[site_idx];
        if (site.opcode == OP_CHOLESKY && op.n_in == 1 &&
            site.idata.size() == 1 && site.idata[0] > 0 &&
            !(site.variant & kCholKnownSymmetric)) {
          if (has_mat_prop(prop_of(m.in(op, 0), site.idata[0]), kMatExactSym))
            new_variant =
                static_cast<uint8_t>(site.variant | kCholKnownSymmetric);
        } else if (site.opcode == OP_QUAD_FORM_SYM && op.n_in == 2 &&
                   site.idata.size() >= 1 && site.idata[0] > 0 &&
                   !(site.variant & kQfsExactSym)) {
          if (has_mat_prop(prop_of(m.in(op, 0), site.idata[0]), kMatExactSym))
            new_variant = static_cast<uint8_t>(site.variant | kQfsExactSym);
        } else if (site.opcode == OP_GEMM && op.n_in == 2 && site.n_in == 2 &&
                   site.variant == 0 && site.udata == nullptr &&
                   site.idata.size() == 3 && site.idata[0] > 0 &&
                   site.idata[1] > 0 && site.idata[2] > 0) {
          const int64_t ra = site.idata[0], ca = site.idata[1],
                        cb = site.idata[2];
          // Avoid stealing small or 1-column GEMMs from jit_veclift_linalg
          // (which bails when site.variant != 0), and only specialize
          // right-triangular products where triangularView beats full GEMM.
          const bool allow_left_tri = (ra >= 64) || (cb > 1 && ra >= 32);
          const bool allow_right_tri = (ca >= 32) || (ca >= 16 && ra >= 64);
          uint8_t v = 0;
          if (allow_left_tri && ra == ca && site.in_len[0] == ra * ra) {
            const MatProp pa = prop_of(m.in(op, 0), ra);
            if (has_mat_prop(pa, kMatLowerTri) ||
                has_mat_prop(pa, kMatUpperTri)) {
              v = has_mat_prop(pa, kMatLowerTri) ? kGemmLeftLowerTri
                                                 : kGemmLeftUpperTri;
              if (has_mat_prop(pa, kMatTriNeedsCheck))
                v |= kGemmCheckLeftFinite;
              if (!has_mat_prop(pa, kMatDeadZeroTriAdj)) v |= kGemmFullTriAdj;
            }
          }
          if (v == 0 && allow_right_tri && ca == cb &&
              site.in_len[1] == ca * ca) {
            const MatProp pb = prop_of(m.in(op, 1), ca);
            if (has_mat_prop(pb, kMatLowerTri) ||
                has_mat_prop(pb, kMatUpperTri)) {
              v = has_mat_prop(pb, kMatLowerTri) ? kGemmRightLowerTri
                                                 : kGemmRightUpperTri;
              if (has_mat_prop(pb, kMatTriNeedsCheck))
                v |= kGemmCheckRightFinite;
              if (!has_mat_prop(pb, kMatDeadZeroTriAdj)) v |= kGemmFullTriAdj;
            }
          }
          if (v != 0) new_variant = v;
        }
      }
      set_variant(oi, site_idx, new_variant);

      // Producers: compute output MatProp for downstream consumers.
      // Re-index m.sites because set_variant may have reallocated it.
      if (!out0.valid() || out_len <= 0) continue;
      const KernelSite& site = m.sites[m.op(oi).aux];
      switch (site.opcode) {
        case OP_CHOLESKY:
          if (site.idata.size() == 1 && site.idata[0] > 0 &&
              out_len == (int64_t)site.idata[0] * site.idata[0]) {
            mprop[out0.v] = kMatLowerTri | kMatDeadZeroTriAdj;
            mat_dim[out0.v] = site.idata[0];
          }
          break;
        case OP_CONSTRAIN_CHOL_CORR:
          if (site.idata.size() >= 3 && site.idata[0] == 1 &&
              site.idata[2] > 0 &&
              out_len == (int64_t)site.idata[2] * site.idata[2]) {
            mprop[out0.v] = kMatLowerTri | kMatDeadZeroTriAdj;
            mat_dim[out0.v] = site.idata[2];
          }
          break;
        case OP_GP_COV:
          if (!GpCovMode::of(site.variant).cross && site.idata.size() == 2 &&
              site.idata[0] > 0 &&
              out_len == (int64_t)site.idata[0] * site.idata[0]) {
            mprop[out0.v] = kMatExactSym | kMatSymmetric;
            mat_dim[out0.v] = site.idata[0];
          }
          break;
        case OP_CONSTRAIN_CORR_MATRIX:
        case OP_CONSTRAIN_COV_MATRIX:
          if (site.idata.size() >= 3 && site.idata[0] == 1 &&
              site.idata[2] > 0 &&
              out_len == (int64_t)site.idata[2] * site.idata[2]) {
            mprop[out0.v] = kMatSymmetric;
            mat_dim[out0.v] = site.idata[2];
          }
          break;
        case OP_CROSSPROD:
          if (site.idata.size() >= 2 && site.idata[1] > 0 &&
              out_len == (int64_t)site.idata[1] * site.idata[1]) {
            mprop[out0.v] = kMatSymmetric;
            mat_dim[out0.v] = site.idata[1];
          }
          break;
        case OP_MULT_LOWER_TRI_SELF_TRANSPOSE:
          if (site.idata.size() >= 2 && site.idata[0] > 0 &&
              site.idata[0] == site.idata[1] &&
              out_len == (int64_t)site.idata[0] * site.idata[0]) {
            mprop[out0.v] = kMatSymmetric;
            mat_dim[out0.v] = site.idata[0];
          }
          break;
        case OP_QUAD_FORM_SYM:
          if (!(site.variant & 1u) && site.idata.size() >= 2 &&
              site.idata[1] > 0 &&
              out_len == (int64_t)site.idata[1] * site.idata[1]) {
            mprop[out0.v] = kMatExactSym | kMatSymmetric;
            mat_dim[out0.v] = site.idata[1];
          }
          break;
        case OP_DIAG_MATRIX:
          if (site.n_in == 1 && site.in_len[0] > 0 &&
              out_len == site.in_len[0] * site.in_len[0]) {
            mprop[out0.v] = kMatDiagonal | kMatLowerTri | kMatUpperTri |
                            kMatExactSym | kMatSymmetric | kMatDeadZeroTriAdj;
            mat_dim[out0.v] = site.in_len[0];
          }
          break;
        case OP_TRANSPOSE:
          if (op.n_in == 1 && site.idata.size() >= 2 && site.idata[0] > 0 &&
              site.idata[0] == site.idata[1] &&
              out_len == (int64_t)site.idata[0] * site.idata[0]) {
            const int64_t n = site.idata[0];
            mprop[out0.v] = mat_prop_transpose(prop_of(m.in(op, 0), n));
            mat_dim[out0.v] = n;
          }
          break;
        case OP_ADD_DIAG:
          if (op.n_in >= 1 && site.idata.size() >= 2 && site.idata[0] > 0 &&
              site.idata[0] == site.idata[1] &&
              out_len == (int64_t)site.idata[0] * site.idata[0]) {
            const int64_t n = site.idata[0];
            mprop[out0.v] = prop_of(m.in(op, 0), n) & ~kMatDeadZeroTriAdj;
            mat_dim[out0.v] = n;
          }
          break;
        case OP_DIAG_MULTIPLY:
          if (op.n_in == 2 && site.idata.size() >= 2 && site.idata[0] > 0 &&
              site.idata[0] == site.idata[1] &&
              out_len == (int64_t)site.idata[0] * site.idata[0]) {
            const int64_t n = site.idata[0];
            const bool pre = (site.variant & 1u) == 0;
            const ValueId v = m.in(op, pre ? 0 : 1);
            const ValueId mat = m.in(op, pre ? 1 : 0);
            mprop[out0.v] =
                mat_prop_diag_scale(prop_of(mat, n), const_all_finite(v));
            mat_dim[out0.v] = n;
          }
          break;
        case OP_GEMM:
          if (op.n_in == 2 && site.idata.size() == 3 && site.idata[0] > 0 &&
              site.idata[0] == site.idata[2] &&
              out_len == (int64_t)site.idata[0] * site.idata[0] &&
              (is_transpose_of(m.in(op, 1), m.in(op, 0)) ||
               is_transpose_of(m.in(op, 0), m.in(op, 1)))) {
            mprop[out0.v] = kMatSymmetric;
            mat_dim[out0.v] = site.idata[0];
          }
          break;
        default:
          break;
      }
    }
  }
  if (opt.eigen_share) {
    pass_eigen_share(m, fn_idx, &st);
    check("eigen_share");
  }
  if (opt.const_fold && rewrite_scaled_mnc(m, fn_idx, opt) > 0) {
    check("rewrite_scaled_mnc");
  }
  if (opt.vectorize_for_interp) {
    vectorize_for_interp(m, fn_idx, &st, opt.block_loops);
    check("vectorize_for_interp");
  }
  if (opt.const_fold &&
      pass_detail::rewrite_binomial_inv_logit(m, fn_idx) > 0) {
    check("rewrite_binomial_inv_logit");
  }
  if (opt.dce) {
    pass_dce_and_cleanup(m, fn_idx, &st);
    check("dce_final");
  }
  return st;
}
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

int pass_detail_hoist_check_loops_to_leaf_guards(Module& m, uint32_t fn_idx,
                                                 PassStats* stats) {
  return hoist_check_loops_to_leaf_guards(m, fn_idx, stats);
}

}  // namespace ir
}  // namespace stanli
