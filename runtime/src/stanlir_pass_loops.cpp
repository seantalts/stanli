// StanLIR loop passes: vectorization of loops and unary kernels, block
// loops, rerolled add chains, unrolling, dot products of runs, loop
// unswitching, and Ifs that become Selects. The rules that every pass
// follows are at the top of stanlir_passes.cpp.
#include <stanli/debug_switch.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanli_jit.h>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_cost_model.hpp>
#include <stanli/stanlir_kernels.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stdlib_mir.hpp>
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
#include <unordered_map>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

using namespace pass_detail;

namespace {
struct ModuleSnapshot {
  Module& m;
  size_t n_types, n_ops, n_operands, n_pool, n_sites, n_regions;
  bool saved_observable_effect = false;
  uint32_t fn_idx = kNone;
  vector<Type> saved_types;
  vector<Op> saved_ops;
  vector<ValueId> saved_operands;
  vector<Region> saved_regions;
  vector<ValueId> saved_results;
  explicit ModuleSnapshot(Module& mod, bool full = false, uint32_t fn = kNone)
      : m(mod),
        n_types(mod.types.size()),
        n_ops(mod.num_ops()),
        n_operands(mod.operands.size()),
        n_pool(mod.pool.size()),
        n_sites(mod.sites.size()),
        n_regions(mod.regions.size()),
        saved_observable_effect(mod.has_observable_effect),
        fn_idx(fn) {
    if (full) {
      saved_types = mod.types;
      saved_ops.reserve(n_ops);
      for (size_t i = 0; i < n_ops; ++i)
        saved_ops.push_back(mod.op(OpId{(uint32_t)i}));
      saved_operands = mod.operands;
      saved_regions = mod.regions;
      if (fn_idx != kNone) saved_results = mod.functions[fn_idx].results;
    }
  }
  void restore() const {
    m.types.resize(n_types);
    m.truncate_ops(n_ops);
    m.operands.resize(n_operands);
    m.pool.resize(n_pool);
    m.sites.resize(n_sites);
    m.regions.resize(n_regions);
    m.has_observable_effect = saved_observable_effect;
    if (!saved_ops.empty()) {
      m.types = saved_types;
      for (size_t i = 0; i < n_ops; ++i)
        m.replace_op(OpId{(uint32_t)i}, saved_ops[i]);
      m.operands = saved_operands;
      m.regions = saved_regions;
      if (fn_idx != kNone) m.functions[fn_idx].results = saved_results;
    }
  }
};

struct OpReplacer {
  vector<vector<OpId>> replace;
  vector<uint8_t> has_replace;
  explicit OpReplacer(size_t n_ops) : replace(n_ops), has_replace(n_ops, 0) {}
  void set(uint32_t oi, vector<OpId> seq) {
    if (oi >= replace.size()) {
      replace.resize(oi + 1);
      has_replace.resize(oi + 1, 0);
    }
    replace[oi] = std::move(seq);
    has_replace[oi] = 1;
  }
  void apply(Module& m, uint32_t fn_idx) const {
    for_each_region(m, fn_idx, [&](RegionId r) {
      vector<OpId> ops;
      for (OpId oi : m.region(r).ops)
        if (oi.v >= has_replace.size() || !has_replace[oi.v])
          ops.push_back(oi);
        else
          ops.insert(ops.end(), replace[oi.v].begin(), replace[oi.v].end());
      m.region(r).ops = std::move(ops);
    });
  }
};

#if defined(__clang__)
#define LC_COLD_SIZE __attribute__((minsize))
#define LC_NOINLINE_SIZE __attribute__((noinline, minsize))
#else
#define LC_COLD_SIZE
#define LC_NOINLINE_SIZE [[gnu::noinline]]
#endif
// Shared small IR queries.
LC_NOINLINE_SIZE bool lp_def_op(const Module& m, const FnInfo& I, ValueId v,
                                Op* out) {
  const OpId d = I.def(v);
  if (!d.valid()) return false;
  *out = m.op(d);
  return true;
}
LC_NOINLINE_SIZE bool lp_def_bin(const Module& m, const FnInfo& I, ValueId v,
                                 BinaryOp bop, Op* out) {
  return lp_def_op(m, I, v, out) && out->kind == OpKind::Binary &&
         (BinaryOp)out->sub == bop && out->n_in == 2;
}
LC_NOINLINE_SIZE ValueId lp_unwrap_copy(const Module& m, const FnInfo& I,
                                        ValueId v) {
  Op op;
  for (int i = 0; i < 8 && lp_def_op(m, I, v, &op) && op.kind == OpKind::Copy &&
                  op.n_in == 1;
       ++i)
    v = m.in(op, 0);
  return v;
}
LC_NOINLINE_SIZE bool lp_exact_int(const Module& m, const FnInfo& I, ValueId v,
                                   int64_t* out) {
  const double* c = const_data(m, I, lp_unwrap_copy(m, I, v));
  if (!c || !std::isfinite(c[0]) || std::floor(c[0]) != c[0] ||
      std::fabs(c[0]) > 1e9)
    return false;
  *out = (int64_t)c[0];
  return true;
}
LC_NOINLINE_SIZE bool lp_i32_const_is(const Module& m, const FnInfo& I,
                                      ValueId v, int64_t want) {
  double cv = 0.0;
  return m.type(v).elem == Elem::I32 && const_scalar(m, I, v, &cv) &&
         cv == (double)want;
}
LC_NOINLINE_SIZE bool lp_is_sub_one(const Module& m, const FnInfo& I, ValueId v,
                                    ValueId* lhs) {
  Op op;
  int64_t one = 0;
  if (!lp_def_bin(m, I, v, BinaryOp::ISub, &op) ||
      !lp_exact_int(m, I, m.in(op, 1), &one) || one != 1)
    return false;
  *lhs = lp_unwrap_copy(m, I, m.in(op, 0));
  return true;
}
inline bool lp_is_heavy_op(const Op& op) {
  return (op.kind == OpKind::Unary &&
          unary_is_heavy(static_cast<UnaryOp>(op.sub))) ||
         (op.kind == OpKind::Binary &&
          binary_is_heavy(static_cast<BinaryOp>(op.sub)));
}

struct ValSpan {
  const ValueId* p = nullptr;
  size_t n = 0;
  ValueId buf[4]{};
  ValSpan() = default;
  ValSpan(ValueId a) : n(1), buf{a} {}
  ValSpan(ValueId a, ValueId b) : n(2), buf{a, b} {}
  ValSpan(ValueId a, ValueId b, ValueId c) : n(3), buf{a, b, c} {}
  ValSpan(ValueId a, ValueId b, ValueId c, ValueId d) : n(4), buf{a, b, c, d} {}
  ValSpan(const std::vector<ValueId>& v) : p(v.data()), n(v.size()) {}
  ValSpan(const ValueId* ptr, size_t len) : p(ptr), n(len) {}
  const ValueId* data() const { return p ? p : buf; }
};
[[gnu::noinline]] OpId lp_add_op(Module& m, OpKind kind, uint16_t sub,
                                 ValSpan ins, ValSpan outs, uint32_t aux = 0,
                                 uint8_t law = 0, uint8_t flags = 0) {
  return add_op_span(m, kind, sub, ins.data(), ins.n, outs.data(), outs.n, aux,
                     law, flags);
}
inline bool lp_is_i32_scalar(const Module& m, ValueId v) {
  return !value_is_dyn(m, v) && m.type(v).elem == Elem::I32 && len(m, v) == 1;
}
inline bool lp_is_f64_scalar(const Module& m, ValueId v) {
  return !value_is_dyn(m, v) && f64(m, v) && len(m, v) == 1;
}
inline bool lp_is_uniform_const(const double* p, int64_t n) {
  return std::all_of(p, p + n, [&](double x) { return x == p[0]; });
}
inline bool lp_eval_cmp(CmpOp op, double u, double w, bool* ok) {
  if (op == CmpOp::Lt) return u < w;
  if (op == CmpOp::Le) return u <= w;
  if (op == CmpOp::Gt) return u > w;
  if (op == CmpOp::Ge) return u >= w;
  if (op == CmpOp::Eq) return u == w;
  if (op == CmpOp::Ne) return u != w;
  *ok = false;
  return false;
}
[[gnu::noinline]] vector<ValueId> lp_new_outs_like(Module& m, const Op& loop) {
  vector<ValueId> out;
  out.reserve((size_t)loop.n_out);
  for (int k = 0; k < loop.n_out; ++k)
    out.push_back(add_value(m, m.type(m.out(loop, k))));
  return out;
}
[[gnu::noinline]] ValueId lp_emit_val_op(Module& m, std::vector<OpId>& out,
                                         OpKind kind, uint16_t sub, ValSpan ins,
                                         Type ot, uint32_t aux = 0,
                                         uint8_t law = 0, uint8_t flags = 0) {
  const ValueId y = add_value(m, ot);
  out.push_back(lp_add_op(m, kind, sub, ins, {&y, 1}, aux, law, flags));
  return y;
}
inline uint8_t lp_sflags(const Module& m, ValueId v) {
  return (uint8_t)(m.type(v).flags & kStaticVar);
}
inline Type lp_vec_type(int64_t n, Elem e = Elem::F64, uint8_t flags = 0) {
  Type t = Type::vec((int32_t)n, e);
  t.flags = flags;
  return t;
}
inline Type lp_scalar_type(Elem e = Elem::F64, uint8_t flags = 0) {
  Type t = Type::scalar(e);
  t.flags = flags;
  return t;
}
inline bool lp_is_fwd_call(const Op& op) {
  return op.kind == OpKind::CallKernel &&
         (KernelCall)op.sub == KernelCall::Forward && op.n_out == 1;
}
inline bool lp_is_affine_iv(const Module& m, const FnInfo& I, const Op& op,
                            int first, int count, const Type& t, ValueId iv,
                            int64_t coef, int64_t off) {
  Affine a;
  return flat_index_affine(m, I, op, first, count, t, &a) && a.iv == iv.v &&
         a.coef == coef && a.off == off;
}
inline bool lp_is_unit_affine(const Module& m, const FnInfo& I, const Op& op,
                              int first, int count, const Type& t, ValueId iv,
                              int64_t lo) {
  return lp_is_affine_iv(m, I, op, first, count, t, iv, 1, -lo);
}
[[gnu::noinline]] std::pair<OpId, ValueId> lp_new_i32(Module& m, int64_t val) {
  const double d = static_cast<double>(val);
  return new_const(m, Type::scalar(Elem::I32), &d);
}
[[gnu::noinline]] ValueId lp_emit_i32(Module& m, std::vector<OpId>& out,
                                      int64_t val) {
  const double d = static_cast<double>(val);
  return emit_const(m, out, Type::scalar(Elem::I32), &d);
}
[[gnu::noinline]] ValueId lp_emit_bin_i32(Module& m, std::vector<OpId>& out,
                                          BinaryOp bop, ValueId a, ValueId b) {
  return lp_emit_val_op(m, out, OpKind::Binary, (uint16_t)bop, {a, b},
                        Type::scalar(Elem::I32));
}
[[gnu::noinline]] RegionId lp_new_region(Module& m,
                                         std::vector<ValueId> args = {},
                                         std::vector<OpId> ops = {}) {
  const RegionId r{(uint32_t)m.regions.size()};
  m.regions.push_back(Region{std::move(args), std::move(ops)});
  return r;
}
[[gnu::noinline]] OpId lp_new_for(Module& m, const std::vector<ValueId>& ins,
                                  const std::vector<ValueId>& outs,
                                  RegionId body, uint8_t law = 0,
                                  uint8_t flags = 0) {
  const OpId f = lp_add_op(m, OpKind::For, 0, ins, outs, 0, law, flags);
  m.set_op_region(f, body, 1);
  return f;
}
inline bool lp_is_elem_kind(OpKind k) {
  return k == OpKind::Binary || k == OpKind::Unary || k == OpKind::Ternary ||
         k == OpKind::Cmp || k == OpKind::Select || k == OpKind::Cast;
}
inline bool lp_is_add_sub_mul(BinaryOp bo) {
  return bo == BinaryOp::Add || bo == BinaryOp::Sub || bo == BinaryOp::Mul;
}
inline bool lp_is_int_index_bin(BinaryOp bo) {
  return bo == BinaryOp::IAdd || bo == BinaryOp::ISub || bo == BinaryOp::IMul;
}
inline bool lp_is_unspread_arith(const Op& op, bool kernels, int64_t width) {
  return kernels && width > kPairwiseBlock && op.kind == OpKind::Binary &&
         op.law == 0 && lp_is_add_sub_mul((BinaryOp)op.sub);
}
inline bool lp_elem_op_vectorizable(const Op& op, bool allow_inv_logit,
                                    bool reject_int_div) {
  const bool checked_inv_logit = allow_inv_logit && op.kind == OpKind::Unary &&
                                 (UnaryOp)op.sub == UnaryOp::InvLogit &&
                                 (op.flags & kEffect) == 0;
  if (op_is_pinned(op) && !checked_inv_logit) return false;
  if (op.kind == OpKind::Binary) {
    const auto bo = (BinaryOp)op.sub;
    if (bo == BinaryOp::TripCount ||
        (reject_int_div && (bo == BinaryOp::IDiv || bo == BinaryOp::IMod)))
      return false;
  }
  return !(op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToI32);
}
inline bool lp_is_loop_effect_op(const Op& op) {
  switch (op.kind) {
    case OpKind::Print:
    case OpKind::Rng:
    case OpKind::FatalError:
    case OpKind::Insert:
    case OpKind::ScatterAdd:
    case OpKind::Gather:
    case OpKind::Copy:
    case OpKind::DotRun:
    case OpKind::CustomVjp:
      return true;
    default:
      return false;
  }
}
inline bool lp_match_for_body(const Module& m, const Op& loop, uint8_t bad_laws,
                              bool check_in, RegionId* body_r = nullptr,
                              OpId* yield_op = nullptr, Op* yield = nullptr,
                              size_t min_ops = 1) {
  if (loop.kind != OpKind::For || loop.n_regions != 1 ||
      (loop.law & bad_laws) != 0 || (check_in && loop.n_in != 2 + loop.n_out))
    return false;
  const RegionId r = loop.region_id(0);
  const Region& body = m.region(r);
  if (body.args.size() != (size_t)loop.n_out + 1 || body.ops.size() < min_ops)
    return false;
  const OpId yoi = body.ops.back();
  const Op y = m.op(yoi);
  if (y.kind != OpKind::Yield || y.n_in != loop.n_out) return false;
  if (body_r) *body_r = r;
  if (yield_op) *yield_op = yoi;
  if (yield) *yield = y;
  return true;
}
inline bool lp_same_elem_meta(const Op& a, const Op& b) {
  return a.kind == b.kind && a.sub == b.sub && a.law == b.law &&
         a.flags == b.flags && a.n_in == b.n_in;
}
[[gnu::noinline]] ValueId lp_emit_kernel_call(Module& m, vector<OpId>& out,
                                              KernelSite s, uint16_t sub,
                                              const vector<ValueId>& ins,
                                              Type ot, uint8_t law = 0,
                                              uint8_t flags = 0) {
  const uint32_t sid = push_site(m, std::move(s));
  return lp_emit_val_op(m, out, OpKind::CallKernel, sub, ins, ot, sid, law,
                        flags);
}
[[gnu::noinline]] int lp_apply_loop_rewrites(Module& m, uint32_t fn_idx,
                                             const OpReplacer& replacer,
                                             const Remap& rm, int n_loops,
                                             PassStats* stats) {
  if (!n_loops) return 0;
  replacer.apply(m, fn_idx);
  apply_remap(m, fn_idx, rm);
  dead_code(m, fn_idx);
  if (stats) stats->loops_vectorized += n_loops;
  return n_loops;
}
inline OpId lp_def_in(const FnInfo& I, ValueId v, RegionId r) {
  const OpId d = I.def(v);
  return (d.valid() && I.op_region[d.v] == r) ? d : OpId{};
}
[[gnu::noinline]] ValueId lp_emit_reshape_if(Module& m, std::vector<OpId>& out,
                                             ValueId v, Type dst) {
  return same_shape(m.type(v), dst)
             ? v
             : lp_emit_val_op(m, out, OpKind::Reshape, 0, {v}, dst);
}
bool lp_body_escapes(const Module& m, const FnInfo& I, RegionId body_r,
                     const std::vector<OpId>& body_ops, ValueId iv) {
  for (OpId oi : body_ops) {
    const Op op = m.op(oi);
    for (int j = 0; j < op.n_out; ++j)
      for (const auto& u : I.users[m.out(op, j).v])
        if (I.op_region[u.first.v] != body_r) return true;
  }
  for (const auto& u : I.users[iv.v])
    if (I.op_region[u.first.v] != body_r) return true;
  return false;
}
bool lp_match_sum_acc(const Module& m, const FnInfo& I, RegionId body_r,
                      ValueId y_in, ValueId acc, bool strict, OpId* out_op,
                      ValueId* out_lane) {
  const OpId rop_id = lp_def_in(I, y_in, body_r);
  if (!rop_id.valid()) return false;
  const Op rop = m.op(rop_id);
  if (rop.kind != OpKind::Binary || (BinaryOp)rop.sub != BinaryOp::Add ||
      rop.n_in != 2 || rop.n_out != 1)
    return false;
  if (strict &&
      (rop.law != 0 || (rop.flags & (kCompensated | kMayThrow | kNoAdjoint |
                                     kRequiresCompensatedAdjoint))))
    return false;
  const ValueId lhs = m.in(rop, 0), rhs = m.in(rop, 1);
  if (lhs == rhs || (lhs != acc && rhs != acc)) return false;
  const ValueId lane = (lhs == acc) ? rhs : lhs;
  if (I.users[acc.v].size() != 1 || I.users[acc.v][0].first != rop_id ||
      !f64(m, lane) || len(m, lane) != 1)
    return false;
  *out_op = rop_id;
  *out_lane = lane;
  return true;
}
[[gnu::noinline]] RegionId lp_new_yield_region(Module& m, vector<OpId> ops,
                                               const vector<ValueId>& ys) {
  ops.push_back(lp_add_op(m, OpKind::Yield, 0, ys, {}));
  return lp_new_region(m, {}, std::move(ops));
}
inline bool lp_is_fresh_prod_for(const Module& m, const FnInfo& I,
                                 const Function& fn, const Op& loop,
                                 int64_t* out_lo, int64_t* out_trip,
                                 RegionId* out_body, OpId* out_yield,
                                 OpId* out_ins, bool* out_heavy) {
  if ((loop.law & kForReverse) || loop.n_out != 1 || loop.n_in != 3)
    return false;
  int64_t lo = 0, hi = -1;
  if (!for_bounds(m, I, loop, &lo, &hi) || hi < lo) return false;
  const int64_t trip = hi - lo + 1;
  if (trip < 2 || trip > INT_MAX) return false;
  const ValueId out = m.out(loop, 0);
  const Type& pt = m.type(out);
  if (pt.elem != Elem::F64 || pt.rank != 1 || pt.size() != trip ||
      std::find(fn.results.begin(), fn.results.end(), out) != fn.results.end())
    return false;
  RegionId body{};
  OpId yoi{};
  Op y{};
  if (!lp_match_for_body(m, loop, kForReverse, true, &body, &yoi, &y, 2))
    return false;
  const Region& br = m.region(body);
  const OpId ins = lp_def_in(I, m.in(y, 0), body);
  if (!ins.valid()) return false;
  const Op ins_op = m.op(ins);
  if (ins_op.kind != OpKind::Insert || ins_op.n_in != 3 ||
      (ins_op.law & (kInsertRun | kInsertSaveOld)) ||
      m.in(ins_op, 0) != br.args[1] || I.users[br.args[1].v].size() != 1 ||
      !lp_is_unit_affine(m, I, ins_op, 1, 1, pt, br.args[0], lo))
    return false;
  *out_heavy = false;
  for (OpId boi : br.ops) {
    if (boi == ins || boi == yoi) continue;
    const Op bop = m.op(boi);
    if (is_control(bop.kind) || bop.kind == OpKind::CallKernel ||
        bop.kind == OpKind::TargetAdd || bop.kind == OpKind::Print ||
        bop.kind == OpKind::Rng || bop.kind == OpKind::Reject ||
        bop.kind == OpKind::FatalError || bop.kind == OpKind::Insert ||
        bop.kind == OpKind::CheckIndex || (bop.flags & kMayThrow) != 0 ||
        op_can_ever_throw(m, bop) || calls_checked_math(bop))
      return false;
    if (lp_is_heavy_op(bop)) *out_heavy = true;
  }
  if (out_lo) *out_lo = lo;
  if (out_trip) *out_trip = trip;
  if (out_body) *out_body = body;
  if (out_yield) *out_yield = yoi;
  if (out_ins) *out_ins = ins;
  return true;
}
#if defined(_MSC_VER)
#define LP_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define LP_NOINLINE __attribute__((noinline))
#else
#define LP_NOINLINE
#endif
template <typename T>
inline void lp_set_at(vector<T>& v, size_t idx, T val, const T& fill = T{}) {
  if (idx >= v.size()) v.resize(idx + 1, fill);
  v[idx] = std::move(val);
}
template <typename Vec, typename Pred>
auto lp_find_ptr(Vec& v, Pred&& pred) -> decltype(&*v.begin()) {
  const auto it = std::find_if(v.begin(), v.end(), pred);
  return it != v.end() ? &*it : nullptr;
}
template <typename K, typename V>
V& lp_assoc_slot(vector<std::pair<K, V>>& m, const K& key) {
  if (auto* p = lp_find_ptr(m, [&](const auto& e) { return e.first == key; }))
    return p->second;
  m.emplace_back(key, V{});
  return m.back().second;
}
inline int lp_find_slot(const vector<ValueId>& body_args, int n_out,
                        ValueId v) {
  for (int k = 0; k < n_out; ++k)
    if (v == body_args[(size_t)k + 1]) return k;
  return -1;
}
inline bool lp_is_plain_for(const Module& m, const Op& op) {
  return lp_match_for_body(m, op, kForReverse | kLoopPushTrip, true);
}
inline bool lp_is_plain_density(const KernelSite& s, uint16_t opcode,
                                uint8_t variant, bool allow_idata) {
  return has_op_trait(opcode, op_trait::kMergeableAnyDensity) &&
         (allow_idata ||
          (!has_op_trait(opcode, op_trait::kMergeableIdataDensity) &&
           s.idata.empty())) &&
         !(variant & DensityMode::kElementwiseBit);
}
[[gnu::noinline]] ValueId lp_emit_cmp_i32(Module& m, vector<OpId>& out,
                                          CmpOp op, ValueId a, ValueId b,
                                          Elem res_elem = Elem::I32) {
  return lp_emit_val_op(m, out, OpKind::Cmp, (uint16_t)op, {a, b},
                        Type::scalar(res_elem));
}
[[gnu::noinline]] ValueId lp_emit_broadcast_if(Module& m, vector<OpId>& out,
                                               ValueId v, int64_t width,
                                               uint8_t flags = 0) {
  return len(m, v) == 1
             ? lp_emit_val_op(m, out, OpKind::Broadcast, 0, {v},
                              lp_vec_type(width, m.type(v).elem, flags))
             : v;
}
[[gnu::noinline]] ValueId lp_emit_const_table(Module& m, vector<OpId>& pre_ops,
                                              vector<OpId>& out, bool tiled,
                                              int64_t dyn_total,
                                              ValueId dyn_base, Elem e,
                                              const double* ptr, Type out_t) {
  if (!tiled) return emit_const(m, out, out_t, ptr);
  const ValueId all_c = emit_const(m, pre_ops, lp_vec_type(dyn_total, e), ptr);
  return lp_emit_val_op(m, out, OpKind::Gather, 0, {all_c, dyn_base}, out_t, 0,
                        kGatherRun);
}
template <typename OperandFn, typename IsLaneFn>
ValueId lp_emit_elem_op(Module& m, vector<OpId>& out, const Op& op, Type out_t,
                        bool lane_op, uint8_t flags, OperandFn&& operand,
                        IsLaneFn&& is_lane) {
  vector<ValueId> ins;
  ins.reserve((size_t)op.n_in);
  bool any_lane = false;
  for (int k = 0; k < op.n_in; ++k) {
    ValueId v;
    if (!operand(m.in(op, k), &v, lane_op)) return ValueId{};
    any_lane = any_lane || is_lane(v);
    ins.push_back(v);
  }
  if (!any_lane) return ValueId{};
  return lp_emit_val_op(m, out, op.kind, op.sub, ins, out_t, op.aux, op.law,
                        flags);
}
}  // namespace

namespace {
using std::vector;
inline void lp_collect_outs(const Module& m, const Op& op, DenseBitSet& out) {
  for (int k = 0; k < op.n_out; ++k) out.insert(m.out(op, k).v);
}
void lp_collect_region_defs(const Module& m, RegionId root, DenseBitSet& out) {
  walk_regions(m, root, [&](RegionId r) {
    for (ValueId a : m.region(r).args) out.insert(a.v);
    for (OpId oi : m.region(r).ops) lp_collect_outs(m, m.op(oi), out);
  });
}

struct DenseUniformMap {
  vector<std::pair<ValueId, bool>> vals;
  bool count(uint32_t k) const {
    return k < vals.size() && vals[k].first.valid();
  }
  const std::pair<ValueId, bool>* find(uint32_t k) const {
    return count(k) ? &vals[k] : nullptr;
  }
  std::pair<ValueId, bool>& operator[](uint32_t k) {
    if (k >= vals.size()) vals.resize(k + 1, {ValueId{}, false});
    return vals[k];
  }
};
[[gnu::noinline]] ValueId lp_emit_spread_scalar(
    Module& m, vector<OpId>& idx_out, vector<OpId>& out, DenseValueMap& spread,
    ValueId& zero_index, ValueId v, int64_t width, Type dst_t, bool reshape) {
  ValueId& g = spread[v.v];
  if (!g.valid()) {
    if (!zero_index.valid()) {
      const vector<double> zeros((size_t)width, 0.0);
      zero_index =
          emit_const(m, idx_out, lp_vec_type(width, Elem::I32), zeros.data());
    }
    const Type gt = lp_vec_type(width, dst_t.elem, dst_t.flags);
    g = lp_emit_val_op(m, out, OpKind::Gather, 0, {v, zero_index}, gt);
    if (reshape) g = lp_emit_reshape_if(m, out, g, dst_t);
  }
  return g;
}

// Read-only IR overlay for LoopPlan analysis (mut == nullptr) or direct
// mutation (mut != nullptr). When mut == nullptr, `*ro` is never mutated and
// emitted constants skip double-payload pool copies.
struct PlanIr {
  const Module* ro = nullptr;
  Module* mut = nullptr;
  size_t base_types = 0;
  size_t base_ops = 0;
  size_t base_operands = 0;
  size_t base_regions = 0;
  size_t base_sites = 0;
  vector<Type> extra_types;
  vector<Op> extra_ops;
  vector<ValueId> extra_operands;
  vector<Region> extra_regions;
  vector<KernelSite> extra_sites;

  static PlanIr mutable_ir(Module& m) {
    PlanIr ir;
    ir.ro = &m;
    ir.mut = &m;
    return ir;
  }
  static PlanIr readonly_ir(const Module& m) {
    PlanIr ir;
    ir.ro = &m;
    ir.base_types = m.types.size();
    ir.base_ops = m.num_ops();
    ir.base_operands = m.operands.size();
    ir.base_regions = m.regions.size();
    ir.base_sites = m.sites.size();
    return ir;
  }
  const Module& base() const { return *ro; }
  void reset_overlay() {
    extra_types.clear();
    extra_ops.clear();
    extra_operands.clear();
    extra_regions.clear();
    extra_sites.clear();
  }
  const Type& type(ValueId v) const {
    if (mut) return mut->type(v);
    return v.v < base_types ? ro->types[v.v] : extra_types[v.v - base_types];
  }
  int64_t len(ValueId v) const { return type(v).size(); }
  bool f64(ValueId v) const { return type(v).elem == Elem::F64; }
  bool is_f64_scalar(ValueId v) const {
    return !type(v).is_dyn() && f64(v) && len(v) == 1;
  }
  uint8_t sflags(ValueId v) const {
    return (uint8_t)(type(v).flags & kStaticVar);
  }
  Op op(OpId oi) const {
    if (mut) return mut->op(oi);
    return oi.v < base_ops ? ro->op(oi) : extra_ops[oi.v - base_ops];
  }
  const KernelSite& site(uint32_t sid) const {
    if (mut) return mut->sites[sid];
    return sid < base_sites ? ro->sites[sid] : extra_sites[sid - base_sites];
  }
  ValueId operand_at(uint32_t idx) const {
    if (mut) return mut->operands[idx];
    return idx < base_operands ? ro->operands[idx]
                               : extra_operands[idx - base_operands];
  }
  ValueId in(const Op& o, int k) const {
    return operand_at(o.first_in + (uint32_t)k);
  }
  ValueId out(const Op& o, int k = 0) const {
    return operand_at(o.first_out + (uint32_t)k);
  }
  vector<ValueId> ins_of(const Op& o) const {
    if (mut) return pass_detail::ins_of(*mut, o);
    vector<ValueId> res;
    res.reserve(o.n_in);
    for (int k = 0; k < o.n_in; ++k) res.push_back(in(o, k));
    return res;
  }
  ValueId add_value(Type t) {
    if (mut) return pass_detail::add_value(*mut, t);
    const ValueId id{(uint32_t)(base_types + extra_types.size())};
    extra_types.push_back(t);
    return id;
  }
  uint32_t push_site(KernelSite s) {
    if (mut) return pass_detail::push_site(*mut, std::move(s));
    const uint32_t sid = (uint32_t)(base_sites + extra_sites.size());
    extra_sites.push_back(std::move(s));
    return sid;
  }
  OpId add_op(OpKind kind, uint16_t sub, ValSpan ins, ValSpan outs,
              uint32_t aux = 0, uint8_t law = 0, uint8_t flags = 0) {
    if (mut) return lp_add_op(*mut, kind, sub, ins, outs, aux, law, flags);
    Op o;
    o.kind = kind;
    o.sub = sub;
    o.law = law;
    o.flags = flags;
    o.aux = aux;
    o.first_in = (uint32_t)(base_operands + extra_operands.size());
    o.n_in = (uint16_t)ins.n;
    extra_operands.insert(extra_operands.end(), ins.data(), ins.data() + ins.n);
    o.first_out = (uint32_t)(base_operands + extra_operands.size());
    o.n_out = (uint16_t)outs.n;
    extra_operands.insert(extra_operands.end(), outs.data(),
                          outs.data() + outs.n);
    const OpId id{(uint32_t)(base_ops + extra_ops.size())};
    extra_ops.push_back(o);
    return id;
  }
  ValueId emit_const(vector<OpId>& out, Type t, const double* ptr) {
    if (mut) return pass_detail::emit_const(*mut, out, t, ptr);
    const ValueId y = add_value(t);
    out.push_back(add_op(OpKind::Const, 0, {}, {&y, 1}, 0));
    return y;
  }
  ValueId emit_i32(vector<OpId>& out, int64_t val) {
    if (mut) return lp_emit_i32(*mut, out, val);
    const double d = (double)val;
    return emit_const(out, Type::scalar(Elem::I32), &d);
  }
  ValueId emit_val_op(vector<OpId>& out, OpKind kind, uint16_t sub, ValSpan ins,
                      Type ot, uint32_t aux = 0, uint8_t law = 0,
                      uint8_t flags = 0) {
    if (mut)
      return lp_emit_val_op(*mut, out, kind, sub, ins, ot, aux, law, flags);
    const ValueId y = add_value(ot);
    out.push_back(add_op(kind, sub, ins, {&y, 1}, aux, law, flags));
    return y;
  }
  ValueId emit_bin_i32(vector<OpId>& out, BinaryOp bop, ValueId a, ValueId b) {
    return emit_val_op(out, OpKind::Binary, (uint16_t)bop, {a, b},
                       Type::scalar(Elem::I32));
  }
  ValueId emit_reshape_if(vector<OpId>& out, ValueId v, Type dst) {
    return same_shape(type(v), dst)
               ? v
               : emit_val_op(out, OpKind::Reshape, 0, {v}, dst);
  }
  ValueId emit_broadcast_if(vector<OpId>& out, ValueId v, int64_t width,
                            uint8_t flags = 0) {
    return len(v) == 1 ? emit_val_op(out, OpKind::Broadcast, 0, {v},
                                     lp_vec_type(width, type(v).elem, flags))
                       : v;
  }
  ValueId emit_const_table(vector<OpId>& pre_ops, vector<OpId>& out, bool tiled,
                           int64_t dyn_total, ValueId dyn_base, Elem e,
                           const double* ptr, Type out_t) {
    if (!tiled) return emit_const(out, out_t, ptr);
    const ValueId all_c = emit_const(pre_ops, lp_vec_type(dyn_total, e), ptr);
    return emit_val_op(out, OpKind::Gather, 0, {all_c, dyn_base}, out_t, 0,
                       kGatherRun);
  }
  ValueId emit_spread_scalar(vector<OpId>& idx_out, vector<OpId>& out,
                             DenseValueMap& spread, ValueId& zero_index,
                             ValueId v, int64_t width, Type dst_t,
                             bool reshape) {
    if (mut)
      return lp_emit_spread_scalar(*mut, idx_out, out, spread, zero_index, v,
                                   width, dst_t, reshape);
    ValueId& g = spread[v.v];
    if (!g.valid()) {
      if (!zero_index.valid())
        zero_index =
            emit_const(idx_out, lp_vec_type(width, Elem::I32), nullptr);
      const Type gt = lp_vec_type(width, dst_t.elem, dst_t.flags);
      g = emit_val_op(out, OpKind::Gather, 0, {v, zero_index}, gt);
      if (reshape) g = emit_reshape_if(out, g, dst_t);
    }
    return g;
  }
  ValueId emit_kernel_call(vector<OpId>& out, KernelSite s, uint16_t sub,
                           const vector<ValueId>& ins, Type ot, uint8_t law = 0,
                           uint8_t flags = 0) {
    const uint32_t sid = push_site(std::move(s));
    return emit_val_op(out, OpKind::CallKernel, sub, ins, ot, sid, law, flags);
  }
  template <typename OperandFn, typename IsLaneFn>
  ValueId emit_elem_op(vector<OpId>& out, const Op& op, Type out_t,
                       bool lane_op, uint8_t flags, OperandFn&& operand,
                       IsLaneFn&& is_lane) {
    vector<ValueId> ins;
    ins.reserve((size_t)op.n_in);
    bool any_lane = false;
    for (int k = 0; k < op.n_in; ++k) {
      ValueId v;
      if (!operand(in(op, k), &v, lane_op)) return ValueId{};
      any_lane = any_lane || is_lane(v);
      ins.push_back(v);
    }
    if (!any_lane) return ValueId{};
    return emit_val_op(out, op.kind, op.sub, ins, out_t, op.aux, op.law, flags);
  }
  RegionId new_region(vector<ValueId> args = {}, vector<OpId> ops = {}) {
    if (mut) return lp_new_region(*mut, std::move(args), std::move(ops));
    const RegionId r{(uint32_t)(base_regions + extra_regions.size())};
    extra_regions.push_back(Region{std::move(args), std::move(ops)});
    return r;
  }
  OpId new_for(const vector<ValueId>& ins, const vector<ValueId>& outs,
               RegionId body, uint8_t law = 0, uint8_t flags = 0) {
    if (mut) return lp_new_for(*mut, ins, outs, body, law, flags);
    const OpId f = add_op(OpKind::For, 0, ins, outs, 0, law, flags);
    extra_ops[f.v - base_ops].first_region = body.v;
    extra_ops[f.v - base_ops].n_regions = 1;
    return f;
  }
  ValueId row_spread(int64_t rows, vector<OpId>& out, vector<OpId>& hoisted,
                     ValueId x, int64_t w, bool lanes) {
    vector<int32_t> idx((size_t)(rows * w));
    const Type xt = type(x);
    const bool one = xt.size() == 1;
    for (int64_t e = 0; e < rows * w; ++e)
      idx[(size_t)e] = (int32_t)(one ? 0 : lanes ? e / w : e % w);
    Type t = Type::vec((int32_t)(rows * w), xt.elem);
    t.flags = (uint8_t)(xt.flags & kStaticVar);
    ValueId iv{};
    if (mut) {
      vector<double> d(idx.begin(), idx.end());
      iv = emit_const(hoisted, lp_vec_type((int64_t)d.size(), Elem::I32),
                      d.data());
    } else {
      iv = emit_const(hoisted, lp_vec_type((int64_t)idx.size(), Elem::I32),
                      nullptr);
    }
    return emit_val_op(out, OpKind::Gather, 0, {x, iv}, t, 0, 0, 0);
  }
  ValueId row_concat_rows(int64_t rows, vector<OpId>& out,
                          vector<OpId>& hoisted, ValueId all,
                          const vector<int64_t>& widths) {
    vector<int32_t> idx;
    if (mut) {
      for (int64_t r = 0; r < rows; ++r) {
        int64_t off = 0;
        for (int64_t w : widths) {
          for (int64_t j = 0; j < w; ++j)
            idx.push_back((int32_t)(off + r * w + j));
          off += rows * w;
        }
      }
    }
    int64_t total = 0;
    for (int64_t w : widths) total += rows * w;
    ValueId iv{};
    if (mut) {
      vector<double> d(idx.begin(), idx.end());
      iv = emit_const(hoisted, lp_vec_type((int64_t)d.size(), Elem::I32),
                      d.data());
    } else {
      iv = emit_const(hoisted, lp_vec_type(total, Elem::I32), nullptr);
    }
    return emit_val_op(out, OpKind::Gather, 0, {all, iv}, type(all), 0, 0, 0);
  }
  ValueId row_concat(int64_t rows, vector<OpId>& out, vector<OpId>& hoisted,
                     const vector<ValueId>& pieces,
                     const vector<int64_t>& widths, Type ot) {
    return row_concat_rows(
        rows, out, hoisted,
        emit_val_op(out, OpKind::Concat, 0, pieces, ot, 0, 0, 0), widths);
  }
  ValueId row_elementwise(vector<OpId>& out, const Op& o,
                          const vector<ValueId>& ins, Type ot) {
    return emit_val_op(out, o.kind, o.sub, ins, ot, o.aux, o.law, o.flags);
  }
  ValueId row_call(vector<OpId>& out, const Op& o, KernelSite s,
                   const vector<ValueId>& ins, Type ot) {
    const bool throws = s.may_throw;
    const uint32_t sid = push_site(std::move(s));
    return emit_val_op(out, OpKind::CallKernel, o.sub, ins, ot, sid, o.law,
                       (uint8_t)(throws ? o.flags : o.flags & ~kMayThrow));
  }
};

// Shared declarative cost model for loop/vectorization budgets.
constexpr TargetCostModel kLoopCost = default_cost_model();
constexpr int64_t kUnaryKernelMinLen = kLoopCost.unary_kernel_min_len;
// A loop of up to this many trips may evaluate its index values for every
// trip while it is vectorized.
constexpr int64_t kKnownLanesMax = int64_t{1} << 16;

// The payload of a runtime-integer density call that the lowering planned
// (log_prob), or null.
const RuntimeIntDensity* planned_int_density(const KernelSite& site) {
  if (site.opcode != OP_RUNTIME_INT_DENSITY || site.udata == nullptr)
    return nullptr;
  const auto* call = static_cast<const RuntimeIntDensity*>(site.udata.get());
  return call->planned() ? call : nullptr;
}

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
  struct Row {
    UnaryOp op;
    UnaryKernel k;
  };
  static constexpr Row kRows[] = {
      {UnaryOp::Exp, {OP_EXPV, kOut, false}},
      {UnaryOp::Tanh, {OP_TANHV, kIn, false}},
      {UnaryOp::Sqrt, {OP_SQRT, kOut, false}},
      {UnaryOp::Square, {OP_SQUARE, kIn, false}},
      {UnaryOp::Log1m, {OP_LOG1M, kIn, true}},
      {UnaryOp::InvLogit, {OP_INV_LOGIT, kIn | kOut, false, kUnaryScalarExact}},
      {UnaryOp::Logit, {OP_LOGIT, kIn, false, kUnaryScalarExact}},
      {UnaryOp::Log, {OP_LOGV, kIn, false}},
      {UnaryOp::Phi, {OP_PHI, kIn | kOut, false}},
      {UnaryOp::InvPhi, {OP_INV_PHI, kIn | kOut, false}},
  };
  for (const Row& r : kRows)
    if ((UnaryOp)op.sub == r.op) {
      *k = r.k;
      return true;
    }
  return false;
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

// Rewrites canonical elementwise High-IR ops into vector kernel calls once
// all High-IR optimizations have finished:
// - Unary ops on >= kUnaryKernelMinLen real elements (via unary_kernel).
// - Binary/Ternary specials on >= kUnaryKernelMinLen real elements (via
//   OP_SPECIAL_ELEMENTWISE), keeping distinct operands.
// - Real Binary Add/Sub/Mul on > kPairwiseBlock elements with matching or
//   scalar-broadcast operands (OP_ADD/OP_SUB/OP_MUL), preserving pairwise
//   summation for scalar-vs-vector adjoints and clearing kMayThrow because
//   operand lengths are statically compatible.
// Post-AD and Callback functions keep native ops: the exact callback runner
// takes no kernel calls (exact_direct_callback).
int lower_elementwise_kernels(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (is_post_ad_role(role) || role == FunctionRole::Callback) return 0;
  vector<OpId> ops;
  walk_region(m, m.functions[fn_idx].body,
              [&](OpId oi, RegionId) { ops.push_back(oi); });
  int n = 0;
  for (OpId oi : ops) {
    const Op op = m.op(oi);
    if (op.n_out != 1 || op_has_dyn(m, op)) continue;
    const ValueId y = m.out(op, 0);
    if (!f64(m, y)) continue;
    const int64_t y_len = len(m, y);
    KernelSite s;
    const int id = special_id(op);
    if (op.kind == OpKind::Unary && op.n_in == 1 &&
        y_len >= kUnaryKernelMinLen) {
      const ValueId x = m.in(op, 0);
      UnaryKernel k;
      if (!f64(m, x) || len(m, x) != y_len || !unary_kernel(op, &k)) continue;
      if (!bind_kernel_site(k.opcode, k.variant, {len(m, x)}, y_len, {},
                            nullptr, &s))
        continue;
      s.may_throw = k.may_throw || (op.flags & kMayThrow);
      s.primal_read_mask = k.reads;
      s.adjoint_mask = 0x01;
    } else if (id >= 0 && y_len >= kUnaryKernelMinLen &&
               op.n_in == (op.kind == OpKind::Ternary ? 3 : 2)) {
      vector<int64_t> lens;
      bool ok = true;
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId x = m.in(op, k);
        ok = ok && f64(m, x) && (len(m, x) == 1 || len(m, x) == y_len);
        // The kernel would add both partials of a value that two operands
        // share to one cell in its own order; the op adds them otherwise.
        for (int j = 0; j < k; ++j) ok = ok && m.in(op, j) != x;
        lens.push_back(len(m, x));
      }
      if (!ok || !bind_kernel_site(OP_SPECIAL_ELEMENTWISE, 0, lens, y_len, {id},
                                   nullptr, &s))
        continue;
      s.may_throw = (op.flags & kMayThrow) != 0;
      s.primal_read_mask = (uint8_t)(((1u << op.n_in) - 1u) | 0x40u);
      s.adjoint_mask = (uint8_t)((1u << op.n_in) - 1u);
    } else if (op.n_in == 2 && lp_is_unspread_arith(op, true, y_len)) {
      const ValueId x0 = m.in(op, 0), x1 = m.in(op, 1);
      const int64_t l0 = len(m, x0), l1 = len(m, x1);
      if (!f64(m, x0) || !f64(m, x1) || (l0 != y_len && l0 != 1) ||
          (l1 != y_len && l1 != 1) || (l0 == 1 && l1 == 1))
        continue;
      const uint16_t opcode = (BinaryOp)op.sub == BinaryOp::Add   ? OP_ADD
                              : (BinaryOp)op.sub == BinaryOp::Sub ? OP_SUB
                                                                  : OP_MUL;
      if (!bind_kernel_site(opcode, 0, {l0, l1}, y_len, {}, nullptr, &s))
        continue;
      s.adjoint_mask = 0x3;
      s.may_throw = false;
    } else {
      continue;
    }
    push_site(m, std::move(s));
    Op w = op;
    w.kind = OpKind::CallKernel;
    w.sub = (uint16_t)KernelCall::Forward;
    w.aux = (uint32_t)m.sites.size() - 1;
    w.law = 0;
    w.flags = m.sites.back().may_throw ? (uint8_t)(w.flags | kMayThrow)
                                       : (uint8_t)(w.flags & ~kMayThrow);
    m.replace_op(oi, w);
    ++n;
  }
  return n;
}

// Whether density `opcode` accepts every finite value of its argument `k`
// (see density_accepts_any_finite in stanlir_passes_internal.hpp).
const double* data_values(const Module& m, const FnInfo& I, ValueId v) {
  if (const double* p = const_data(m, I, v)) return p;
  return const_or_data_pool_ptr(m, I.def(v), v);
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
                       DenseBitSet* chain_ops) {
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
    if (!single_element_insert(m, op) ||
        !lp_is_affine_iv(m, I, op, 1, op.n_in - 2, t, iv, c,
                         (int64_t)j - c * lo))
      return false;
    const ValueId v = m.in(op, op.n_in - 1);
    if (len(m, v) != 1 || m.type(v).elem != t.elem) return false;
    roots.push_back(v);
  }
  DenseBitSet seen;
  vector<ChainGroup> groups;
  auto match = [&](auto&& self, const vector<ValueId>& vs) -> bool {
    vector<OpId> ops;
    for (ValueId v : vs) {
      const OpId d = I.def(v);
      if (!d.valid() || I.op_region[d.v] != body_r || I.n_uses(v) != 1)
        return false;
      const Op dop = m.op(d);
      if (dop.n_out != 1 || dop.n_regions || !seen.insert(d.v)) return false;
      ops.push_back(d);
    }
    const Op o0 = m.op(ops[0]);
    if (!lp_is_elem_kind(o0.kind) && o0.kind != OpKind::Extract &&
        o0.kind != OpKind::CallKernel)
      return false;
    for (OpId oi : ops) {
      const Op o = m.op(oi);
      if (!lp_same_elem_meta(o, o0) ||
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
      if (!self(self, us)) return false;
    }
    groups.push_back({std::move(ops)});
    return true;
  };
  if (!match(match, roots)) return false;
  out->c = c;
  out->root = roots[0];
  out->groups = std::move(groups);
  for (uint32_t k : seen.keys)
    if (seen.bits[k]) chain_ops->insert(k);
  for (OpId ins : inserts) chain_ops->insert(ins.v);
  return true;
}

bool is_single_stdlib_density_loop(const Module& m,
                                   const vector<OpId>& body_ops,
                                   int body_target_adds, int loop_n_out) {
  if (loop_n_out != 0 || body_target_adds != 1) return false;
  int n_calls = 0;
  for (OpId boi : body_ops) {
    const Op bop = m.op(boi);
    if (bop.kind == OpKind::CallKernel) {
      if (++n_calls > 1 || !lp_is_fwd_call(bop) || bop.aux >= m.sites.size() ||
          stdlib_density_n_int(m.sites[bop.aux].opcode) < 0)
        return false;
    } else if (lp_is_elem_kind(bop.kind) && bop.kind != OpKind::Cast) {
      const bool pure_elem =
          bop.n_out == 1 &&
          (bop.flags & (kEffect | kMayThrow | kKeepUnread)) == 0 &&
          !op_can_ever_throw(m, bop) && !calls_checked_math(bop) &&
          !lp_is_heavy_op(bop);
      if (!pure_elem) return false;
    } else if (bop.kind != OpKind::Extract && bop.kind != OpKind::Cast &&
               bop.kind != OpKind::TargetAdd && bop.kind != OpKind::Yield) {
      return false;
    }
  }
  return n_calls == 1;
}

template <typename RowSpreadFn, typename OutsideFn, typename KnownFn,
          typename OperandFn>
LP_NOINLINE bool emit_interleaved_chains(
    PlanIr& ir, const FnInfo& I, int64_t trip,
    const vector<Interleave>& interleaves, vector<OpId>& emitted,
    vector<ValueId>& slot_value, DenseUniformMap& uniform,
    const RowSpreadFn& row_spread, int& interleave_throwing,
    const OutsideFn& outside, const KnownFn& known_of,
    const OperandFn& operand) {
  const Module& m = ir.base();
  bool ok = true;
  for (const Interleave& il : interleaves) {
    if (!ok) break;
    const int64_t n = il.c * trip;
    auto ltype = [&](Elem e, uint8_t flags) {
      return lp_vec_type(n, e, (uint8_t)(flags & kStaticVar));
    };
    auto index_const = [&](const vector<double>& x) {
      return ir.emit_const(emitted, lp_vec_type(n, Elem::I32), x.data());
    };
    DenseValueMap lv, wide;
    auto shared = [&](ValueId v, bool lane_op, ValueId* w) {
      ValueId u;
      if (!operand(v, &u, false)) return false;
      if (ir.len(u) == 1) {
        const auto* ut = uniform.find(v.v);
        const bool active = ut ? ut->second : I.act(u);
        if (!active || !lane_op) {
          *w = u;
          return true;
        }
      } else if (ir.len(u) != trip) {
        return false;
      }
      ValueId& g = wide[u.v];
      if (!g.valid()) g = row_spread(u, il.c, true);
      *w = g;
      return true;
    };
    auto emit_group = [&](const ChainGroup& g) -> bool {
      const Op o0 = m.op(g.ops[0]);
      const ValueId out0 = m.out(o0, 0);
      if (o0.kind == OpKind::Extract) {
        const ValueId x = m.in(o0, 0);
        vector<double> idx((size_t)n);
        if (o0.n_in != 2 || !outside(x) || m.type(x).rank > 1) return false;
        for (size_t j = 0; j < g.ops.size(); ++j) {
          const vector<double>* at = known_of(m.in(m.op(g.ops[j]), 1));
          if (!at) return false;
          for (int64_t k = 0; k < trip; ++k) {
            const double e = (*at)[(size_t)k];
            if (!(e >= 0 && e < (double)m.type(x).size())) return false;
            idx[(size_t)(k * il.c + (int64_t)j)] = e;
          }
        }
        lv[out0.v] =
            ir.emit_val_op(emitted, OpKind::Gather, 0, {x, index_const(idx)},
                           ltype(m.type(x).elem, m.type(x).flags));
        return true;
      }
      const bool call = o0.kind == OpKind::CallKernel;
      if (!call && !lp_elem_op_vectorizable(o0, false, false)) return false;
      const KernelSite* site = call ? &m.sites[o0.aux] : nullptr;
      if (call &&
          (!lp_is_plain_density(*site, site->opcode, site->variant, false) ||
           !has_op_trait(site->opcode, op_trait::kMergeableDensity) ||
           site->stateful || (o0.flags & kEffect) || !f64(m, out0)))
        return false;
      vector<ValueId> ins;
      vector<int64_t> lens;
      bool any_lane = false;
      for (int k = 0; k < o0.n_in; ++k) {
        const ValueId u = m.in(o0, k);
        bool same = true;
        for (OpId oi : g.ops) same = same && m.in(m.op(oi), k) == u;
        ValueId w;
        if (same) {
          if ((call && !f64(m, u)) || !shared(u, !call, &w)) return false;
        } else {
          w = lv.get(u.v);
          if (!w.valid()) return false;
        }
        any_lane = any_lane || ir.len(w) != 1;
        ins.push_back(w);
        lens.push_back(ir.len(w));
      }
      if (!any_lane) return false;
      const Type wt = ltype(m.type(out0).elem, m.type(out0).flags);
      if (call) {
        KernelSite s;
        if (!rebind(*site, site->opcode,
                    (uint8_t)(site->variant | DensityMode::kElementwiseBit),
                    lens, n, &s) ||
            ((o0.flags & kMayThrow) && ++interleave_throwing > 1))
          return false;
        s.unit_seed = false;
        lv[out0.v] = ir.emit_kernel_call(emitted, std::move(s), o0.sub, ins, wt,
                                         o0.law, o0.flags);
      } else {
        lv[out0.v] = ir.emit_val_op(emitted, o0.kind, o0.sub, ins, wt, o0.aux,
                                    o0.law, o0.flags);
      }
      return true;
    };
    for (const ChainGroup& g : il.groups)
      if (!(ok = emit_group(g))) break;
    if (ok) slot_value[(size_t)il.slot] = lv.get(il.root.v);
  }
  return ok;
}
}  // namespace
namespace pass_detail {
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
// - A real add, subtract or multiply of more than kPairwiseBlock lanes keeps
//   a loop-invariant scalar operand unspread (no Gather); late lowering
//   (pass_lower_elementwise_kernels) turns it into the OP_ADD, OP_SUB or
//   OP_MUL kernel, whose scalar adjoint uses pairwise_sum (pairwise_sum.hpp).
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
// AD tapes a loop instead of fusing it when the loop reads an active value
// defined inside another loop (plan_fused_loops, outer_cell_ok), and a
// kept loop that runs one trip at a time is far slower in the interpreter
// than the vector form. So the rule checks for that here, before AD has
// marked what is active, by taking every real value as active: every real
// value that the body reads from outside must be defined in the function's
// top region or in an If arm around the loop that no loop encloses.
// Builds a minimal self-contained Module containing only `kept` top-level ops
// (and their subregions, referenced types/sites/pool/data_pool slices/messages
// and reachable CallUdf functions), avoiding a full Module clone when testing
// stdlib density inlining on a single loop.
bool extract_loop_slice(const Module& m, uint32_t fn_idx,
                        const vector<OpId>& kept, OpId target_li, Module* out,
                        OpId* out_li) {
  *out = Module{};
  *out_li = OpId{};
  const Function& src_fn = m.functions[fn_idx];
  std::unordered_map<uint32_t, ValueId> val_map;
  std::unordered_map<uint32_t, uint32_t> site_map;
  std::unordered_map<uint32_t, uint32_t> msg_map;
  std::unordered_map<uint32_t, uint32_t> fn_map;
  std::map<std::pair<uint32_t, int64_t>, uint32_t> pool_map;
  std::map<std::pair<uint32_t, int64_t>, uint32_t> data_map;
  vector<uint32_t> pending_fns;

  auto alloc_val = [&](ValueId v) -> ValueId {
    auto it = val_map.find(v.v);
    if (it != val_map.end()) return it->second;
    const ValueId nv{(uint32_t)out->types.size()};
    out->types.push_back(m.types[v.v]);
    val_map.emplace(v.v, nv);
    return nv;
  };
  auto copy_pool_slice =
      [&](const vector<double>& src, vector<double>& dst,
          std::map<std::pair<uint32_t, int64_t>, uint32_t>& cache, uint32_t aux,
          int64_t sz) -> uint32_t {
    if (sz < 0 || (size_t)aux > src.size() || (size_t)sz > src.size() - aux)
      return aux;
    const auto key = std::make_pair(aux, sz);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    const uint32_t at = (uint32_t)dst.size();
    dst.insert(dst.end(), src.begin() + aux, src.begin() + aux + sz);
    cache.emplace(key, at);
    return at;
  };

  auto copy_message = [&](uint32_t old_mid) -> uint32_t {
    auto it = msg_map.find(old_mid);
    if (it != msg_map.end()) return it->second;
    const uint32_t mid = (uint32_t)out->messages.size();
    out->messages.push_back(m.messages[old_mid]);
    if (old_mid < m.message_specs.size()) {
      if (out->message_specs.size() <= mid) out->message_specs.resize(mid + 1);
      out->message_specs[mid] = m.message_specs[old_mid];
    }
    msg_map.emplace(old_mid, mid);
    return mid;
  };

  auto clone_op = [&](auto&& self_region, OpId old_oi,
                      OpId* new_oi_out) -> bool {
    const Op old_op = m.op(old_oi);
    vector<ValueId> ins;
    ins.reserve(old_op.n_in);
    for (int k = 0; k < old_op.n_in; ++k) {
      const auto it = val_map.find(m.in(old_op, k).v);
      if (it == val_map.end()) return false;
      ins.push_back(it->second);
    }
    vector<ValueId> outs;
    outs.reserve(old_op.n_out);
    for (int k = 0; k < old_op.n_out; ++k)
      outs.push_back(alloc_val(m.out(old_op, k)));

    uint16_t new_sub = old_op.sub;
    uint32_t new_aux = old_op.aux;
    if (old_op.kind == OpKind::CallKernel && old_op.aux < m.sites.size()) {
      auto it = site_map.find(old_op.aux);
      if (it == site_map.end()) {
        const uint32_t sid = (uint32_t)out->sites.size();
        out->sites.push_back(m.sites[old_op.aux]);
        it = site_map.emplace(old_op.aux, sid).first;
      }
      new_aux = it->second;
    } else if (old_op.kind == OpKind::Const && old_op.n_out == 1) {
      const Type& t = m.type(m.out(old_op, 0));
      if (!t.is_dyn())
        new_aux =
            copy_pool_slice(m.pool, out->pool, pool_map, old_op.aux, t.size());
    } else if (old_op.kind == OpKind::Arg && old_op.n_out == 1 &&
               !m.data_pool.empty()) {
      const Type& t = m.type(m.out(old_op, 0));
      if (!t.is_dyn())
        new_aux = copy_pool_slice(m.data_pool, out->data_pool, data_map,
                                  old_op.aux, t.size());
    } else if ((old_op.kind == OpKind::Print || old_op.kind == OpKind::Reject ||
                old_op.kind == OpKind::FatalError) &&
               old_op.aux < m.messages.size()) {
      new_aux = copy_message(old_op.aux);
    } else if (old_op.kind == OpKind::CheckIndex && old_op.sub != 0 &&
               (size_t)(old_op.sub - 1) < m.messages.size()) {
      const uint32_t mapped_mid = copy_message((uint32_t)(old_op.sub - 1));
      if (mapped_mid >= UINT16_MAX) return false;
      new_sub = (uint16_t)(mapped_mid + 1);
    } else if (old_op.kind == OpKind::CallUdf &&
               old_op.aux < m.functions.size()) {
      auto it = fn_map.find(old_op.aux);
      if (it == fn_map.end()) {
        const uint32_t fid = (uint32_t)out->functions.size();
        out->functions.emplace_back();
        it = fn_map.emplace(old_op.aux, fid).first;
        pending_fns.push_back(old_op.aux);
      }
      new_aux = it->second;
    }

    uint32_t first_r = 0;
    if (old_op.n_regions > 0) {
      // Multi-region ops require consecutive RegionIds.
      first_r = (uint32_t)out->regions.size();
      out->regions.resize(first_r + old_op.n_regions);
      for (int k = 0; k < old_op.n_regions; ++k) {
        if (!self_region(self_region, old_op.region_id(k),
                         RegionId{first_r + (uint32_t)k}))
          return false;
      }
    }
    if (old_op.kind == OpKind::For && (old_op.law & kForBlock) &&
        old_op.aux != 0 && old_op.aux - 1 < m.regions.size()) {
      const RegionId aux_r{(uint32_t)out->regions.size()};
      out->regions.emplace_back();
      if (!self_region(self_region, RegionId{old_op.aux - 1}, aux_r))
        return false;
      new_aux = aux_r.v + 1;
    }

    Op nop = old_op;
    nop.sub = new_sub;
    nop.aux = new_aux;
    nop.first_in = (uint32_t)out->operands.size();
    out->operands.insert(out->operands.end(), ins.begin(), ins.end());
    nop.first_out = (uint32_t)out->operands.size();
    out->operands.insert(out->operands.end(), outs.begin(), outs.end());
    nop.first_region = first_r;
    const OpId new_oi = out->add_op(nop);
    if (old_oi == target_li) *out_li = new_oi;
    if (new_oi_out) *new_oi_out = new_oi;
    return true;
  };

  auto clone_region = [&](auto&& self_region, RegionId old_r,
                          RegionId new_r) -> bool {
    const Region& src_r = m.region(old_r);
    vector<ValueId> nargs;
    nargs.reserve(src_r.args.size());
    for (ValueId a : src_r.args) nargs.push_back(alloc_val(a));
    vector<OpId> nops;
    nops.reserve(src_r.ops.size());
    for (OpId oi : src_r.ops) {
      OpId noi{};
      if (!clone_op(self_region, oi, &noi)) return false;
      nops.push_back(noi);
    }
    out->regions[new_r.v].args = std::move(nargs);
    out->regions[new_r.v].ops = std::move(nops);
    return true;
  };

  out->functions.emplace_back();
  fn_map.emplace(fn_idx, 0u);
  Function& dst_fn = out->functions[0];
  dst_fn.role = src_fn.role;
  dst_fn.multi_sweep = src_fn.multi_sweep;
  dst_fn.callable_udf = src_fn.callable_udf;
  dst_fn.param_active = src_fn.param_active;
  dst_fn.params.reserve(src_fn.params.size());
  for (ValueId p : src_fn.params) dst_fn.params.push_back(alloc_val(p));
  const RegionId body_r{0};
  out->regions.emplace_back();
  dst_fn.body = body_r;
  const Region& src_body = m.region(src_fn.body);
  out->regions[body_r.v].args.reserve(src_body.args.size());
  for (ValueId a : src_body.args)
    out->regions[body_r.v].args.push_back(alloc_val(a));
  out->regions[body_r.v].ops.reserve(kept.size());
  for (OpId oi : kept) {
    OpId noi{};
    if (!clone_op(clone_region, oi, &noi)) return false;
    out->regions[body_r.v].ops.push_back(noi);
  }

  for (size_t i = 0; i < pending_fns.size(); ++i) {
    const uint32_t old_fid = pending_fns[i];
    const uint32_t new_fid = fn_map[old_fid];
    const Function& sf = m.functions[old_fid];
    const RegionId r{(uint32_t)out->regions.size()};
    out->regions.emplace_back();
    {
      Function& df = out->functions[new_fid];
      df.role = sf.role;
      df.multi_sweep = sf.multi_sweep;
      df.callable_udf = sf.callable_udf;
      df.param_active = sf.param_active;
      df.params.reserve(sf.params.size());
      for (ValueId p : sf.params) df.params.push_back(alloc_val(p));
      df.body = r;
    }
    // clone_region may append to out->functions on transitive CallUdf ops,
    // reallocating it; reacquire df afterwards.
    if (!clone_region(clone_region, sf.body, r)) return false;
    Function& df = out->functions[new_fid];
    df.results.reserve(sf.results.size());
    for (ValueId res : sf.results) {
      const auto it = val_map.find(res.v);
      if (it == val_map.end()) return false;
      df.results.push_back(it->second);
    }
  }
  return out_li->valid();
}

bool loop_runs_better_in_blocks(const Module& m, uint32_t fn_idx, OpId li) {
  const Function& fn = m.functions[fn_idx];
  const Op loop = m.op(li);
  if (fn.role != FunctionRole::LogProb || loop.n_out != 0 ||
      loop.n_regions != 1 || (loop.law & kForReverse) ||
      m.region(loop, 0).args.size() != 1)
    return false;
  bool ok = true, target = false;
  // Each density call's value, and whether an op other than a TargetAdd
  // reads it.
  vector<uint32_t> density_ids;
  walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    target = target || op.kind == OpKind::TargetAdd;
    if (op.kind == OpKind::CallKernel) {
      const uint16_t opcode = m.site(op.site_id()).opcode;
      if (op.n_out == 1 && (opcode == OP_RUNTIME_INT_DENSITY ||
                            stdlib_density_n_int(opcode) >= 0))
        density_ids.push_back(m.out(op, 0).v);
      else
        ok = false;
    }
    const bool cheap_int =
        (op.kind == OpKind::Binary &&
         (lp_is_int_index_bin((BinaryOp)op.sub) ||
          (BinaryOp)op.sub == BinaryOp::TripCount)) ||
        (op.kind == OpKind::Unary && ((UnaryOp)op.sub == UnaryOp::INeg ||
                                      (UnaryOp)op.sub == UnaryOp::IAbs));
    if (op.kind == OpKind::Insert ||
        (op.kind == OpKind::Ternary &&
         (TernaryOp)op.sub == TernaryOp::LogMix) ||
        (!cheap_int && (block_lane_call(op) || block_pullback_lane_call(op))))
      ok = false;
  });
  if (!ok || !target) return false;
  if (!density_ids.empty()) {
    std::sort(density_ids.begin(), density_ids.end());
    density_ids.erase(std::unique(density_ids.begin(), density_ids.end()),
                      density_ids.end());
    vector<int> density_uses(density_ids.size(), 0);
    vector<uint8_t> density_other(density_ids.size(), 0);
    walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        const uint32_t iv = m.in(op, k).v;
        const auto it =
            std::lower_bound(density_ids.begin(), density_ids.end(), iv);
        if (it == density_ids.end() || *it != iv) continue;
        const size_t idx = (size_t)(it - density_ids.begin());
        ++density_uses[idx];
        if (op.kind != OpKind::TargetAdd) density_other[idx] = 1;
      }
    });
    // A term that only its TargetAdd reads takes the density's vector call
    // there (vectorize_loops), which the inliner writes as one checked block
    // loop that reduces in chunks. Keep only loops whose terms feed other ops.
    for (size_t idx = 0; idx < density_ids.size(); ++idx)
      if (!density_other[idx] && density_uses[idx] == 1) return false;
  }
  DenseBitSet body_vals;
  lp_collect_region_defs(m, loop.region_id(0), body_vals);
  // The real values that the body reads from outside.
  DenseBitSet outer;
  walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId v = m.in(op, k);
      if (f64(m, v) && !body_vals.count(v.v)) outer.insert(v.v);
    }
  });
  if (!outer.empty()) {
    for (ValueId p : fn.params) outer.erase(p.v);
    // The regions from the top to the loop, up to the first one that a
    // loop (rather than an If) opens.
    std::vector<RegionId> path;
    auto find = [&](auto&& self, RegionId r, bool arms) -> bool {
      if (arms) path.push_back(r);
      for (OpId oi : m.region(r).ops) {
        if (oi == li) return true;
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_regions; ++k)
          if (self(self, op.region_id(k), arms && op.kind == OpKind::If))
            return true;
      }
      if (arms) path.pop_back();
      return false;
    };
    find(find, fn.body, true);
    for (RegionId r : path) {
      for (ValueId a : m.region(r).args) outer.erase(a.v);
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_out; ++k) outer.erase(m.out(op, k).v);
      }
    }
    if (!outer.empty()) return false;
  }
  if (!density_ids.empty()) {
    const std::vector<OpId>& top_ops = m.region(fn.body).ops;
    const auto pos = std::find(top_ops.begin(), top_ops.end(), li);
    if (pos == top_ops.end()) return false;
    DenseBitSet need;
    const auto read_by = [&](OpId oi) {
      auto add_ins = [&](const Op& op) {
        for (int k = 0; k < op.n_in; ++k) need.insert(m.in(op, k).v);
      };
      const Op op = m.op(oi);
      add_ins(op);
      for (int r = 0; r < op.n_regions; ++r)
        walk_region(m, op.region_id(r),
                    [&](OpId x, RegionId) { add_ins(m.op(x)); });
    };
    std::vector<OpId> kept{li};
    read_by(li);
    for (auto it = std::make_reverse_iterator(pos); it != top_ops.rend();
         ++it) {
      const Op op = m.op(*it);
      bool read = false;
      for (int k = 0; k < op.n_out && !read; ++k)
        read = need.count(m.out(op, k).v) != 0;
      if (!read) continue;
      kept.push_back(*it);
      read_by(*it);
    }
    std::reverse(kept.begin(), kept.end());
    Module trial;
    OpId trial_li{};
    if (!extract_loop_slice(m, fn_idx, kept, li, &trial, &trial_li))
      return false;
    try {
      if (pass_inline_stdlib_densities(trial, 0, PassOptions{}) == 0)
        return false;
    } catch (const std::logic_error&) {
      return false;
    }
    const Op t = trial.op(trial_li);
    return t.kind == OpKind::For && t.n_regions == 1 &&
           loop_runs_better_in_blocks(trial, 0, trial_li);
  }
  return plan_block_loop(m, fn, loop.first_region);
}

int vectorize_loops_impl(PlanIr& ir, uint32_t fn_idx, PassStats* stats,
                         bool block_loops, LoopPlan* plan_out) {
  const Module& m = ir.base();
  const bool kernels = m.functions[fn_idx].role != FunctionRole::Callback;
  const FnInfo I = analyze(m, fn_idx);
  OpReplacer replacer(plan_out ? 0 : m.num_ops());
  Remap rm;
  int n_loops = 0;
  if (plan_out) {
    plan_out->vectorized.assign(m.num_ops(), 0);
    plan_out->runs_in_blocks.assign(m.num_ops(), 0);
  }
  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    int64_t lo, hi;
    if (loop.kind != OpKind::For ||
        op_tree_has_dyn(m, loop, I.region_has_dyn) ||
        !for_bounds(m, I, loop, &lo, &hi) || hi < lo)
      continue;
    const int64_t trip = hi - lo + 1;
    if (trip < 2 || trip > INT_MAX) continue;
    // A loop that stays leaves nothing of the attempt in the module, whose
    // pool would otherwise keep the attempt's constants.
    const size_t snap_types = ir.mut ? ir.mut->types.size() : 0;
    const size_t snap_ops = ir.mut ? ir.mut->num_ops() : 0;
    const size_t snap_operands = ir.mut ? ir.mut->operands.size() : 0;
    const size_t snap_pool = ir.mut ? ir.mut->pool.size() : 0;
    const size_t snap_sites = ir.mut ? ir.mut->sites.size() : 0;
    const size_t snap_regions = ir.mut ? ir.mut->regions.size() : 0;
    const bool snap_obs = ir.mut ? ir.mut->has_observable_effect : false;
    const auto keep_loop = [&] {
      if (ir.mut) {
        ir.mut->types.resize(snap_types);
        ir.mut->truncate_ops(snap_ops);
        ir.mut->operands.resize(snap_operands);
        ir.mut->pool.resize(snap_pool);
        ir.mut->sites.resize(snap_sites);
        ir.mut->regions.resize(snap_regions);
        ir.mut->has_observable_effect = snap_obs;
      } else {
        ir.reset_overlay();
      }
    };
    RegionId body_r{};
    OpId yield_op{};
    if (!lp_match_for_body(m, loop, 0, false, &body_r, &yield_op)) continue;
    const vector<OpId> body_ops = m.region(body_r).ops;
    const vector<ValueId> body_args = m.region(body_r).args;
    const ValueId iv = body_args[0];
    int body_target_adds = 0;
    for (OpId oi : body_ops)
      body_target_adds += m.op(oi).kind == OpKind::TargetAdd;
    // Lane values must not escape except through Inserts and the
    // TargetAdd; the index must feed indices only.
    if (lp_body_escapes(m, I, loop.region_id(0), body_ops, iv)) continue;
    if (block_loops) {
      const bool runs_blk = loop_runs_better_in_blocks(m, fn_idx, li);
      if (plan_out) plan_out->runs_in_blocks[li.v] = runs_blk ? 2 : 1;
      if (runs_blk) continue;
    }
    // Keep a single-use fresh-assignment producer For(lo, hi) writing mu[n]
    // intact when its sole consumer is a matching For(lo, hi) loop or a
    // stdlib-inlined density CallKernel (so pass_detail_fuse_producer_loops can
    // fuse it directly into the consumer's kForBlock loop without materializing
    // O(N) Gather/Add/Mul/mu DRAM buffers).
    if (block_loops && m.functions[fn_idx].role == FunctionRole::LogProb &&
        (lo == 0 || lo == 1)) {
      int64_t plo = 0, ptrip = 0;
      RegionId pbody{};
      OpId pyoi{}, y_def{};
      bool prod_has_heavy = false;
      if (lp_is_fresh_prod_for(m, I, m.functions[fn_idx], loop, &plo, &ptrip,
                               &pbody, &pyoi, &y_def, &prod_has_heavy) &&
          I.n_uses(m.out(loop, 0)) >= 1) {
        const auto pusers = I.users[m.out(loop, 0).v];
        bool keep_prod = false;
        if (pusers.size() == 1) {
          const Op cu = m.op(pusers[0].first);
          if (lp_is_fwd_call(cu)) {
            const uint16_t opc = m.site(cu.site_id()).opcode;
            constexpr uint16_t kGlmOpcodes[] = {
                OP_BERNOULLI_LOGIT_GLM_LPMF, OP_NORMAL_ID_GLM_LPDF,
                OP_POISSON_LOG_GLM_LPMF, OP_CATEGORICAL_LOGIT_GLM_LPMF,
                OP_ORDERED_LOGISTIC_LPMF};
            const bool is_glm =
                std::find(std::begin(kGlmOpcodes), std::end(kGlmOpcodes),
                          opc) != std::end(kGlmOpcodes);
            const OpId val_def = I.def(m.in(m.op(y_def), 2));
            const bool feeds_binomial_inv_logit =
                opc == OP_BINOMIAL_LPMF && val_def.valid() &&
                m.op(val_def).kind == OpKind::Unary &&
                static_cast<UnaryOp>(m.op(val_def).sub) == UnaryOp::InvLogit;
            // Do not defer heavy producers feeding a stdlib density: it
            // inlines into separate check + eval loops, where
            // fuse_producer_loops_impl refuses to duplicate heavy ops.
            keep_prod = !is_glm && !feeds_binomial_inv_logit &&
                        !prod_has_heavy &&
                        (stdlib_density_n_int(opc) >= 0 ||
                         opc == OP_RUNTIME_INT_DENSITY) &&
                        I.op_region[pusers[0].first.v] == I.op_region[li.v];
          }
        }
        if (!keep_prod && !prod_has_heavy) {
          OpId cons_loop{};
          bool all_same_for = true;
          for (const auto& [uoi, uarg] : pusers) {
            const OpId owner = I.region_owner[I.op_region[uoi.v].v];
            int64_t clo = 0, chi = -1;
            if (uarg != 0 || m.op(uoi).kind != OpKind::Extract ||
                m.op(uoi).n_in != 2 || !owner.valid() ||
                m.op(owner).kind != OpKind::For ||
                (m.op(owner).law & kForReverse) ||
                I.op_region[owner.v] != I.op_region[li.v] ||
                !for_bounds(m, I, m.op(owner), &clo, &chi) ||
                chi - clo + 1 != trip ||
                (cons_loop.valid() && cons_loop != owner)) {
              all_same_for = false;
              break;
            }
            cons_loop = owner;
          }
          keep_prod = all_same_for && cons_loop.valid();
        }
        if (keep_prod) continue;
      }
    }
    auto outside = [&](ValueId v) {
      const RegionId r = I.region_of(v);
      return r.valid() && !I.within(r, loop.region_id(0));
    };
    // Element i - lo of whole-container access, as a flat affine index.
    auto lane_index = [&](const Op& op, int first, int count, const Type& t) {
      return t.size() == trip &&
             lp_is_unit_affine(m, I, op, first, count, t, iv, lo);
    };
    // Index values known for every trip, as the interpreter holds them.
    vector<vector<double>> known;
    const bool can_know = trip <= kKnownLanesMax;
    // The trips' values of v, or null when they are not known.
    auto known_of = [&](ValueId v) -> const vector<double>* {
      if (!can_know) return nullptr;
      if (v.v < known.size() && !known[v.v].empty()) return &known[v.v];
      vector<double> lanes;
      double x;
      if (v == iv) {
        for (int64_t k = 0; k < trip; ++k) lanes.push_back((double)(lo + k));
      } else if (outside(v) && const_scalar(m, I, v, &x)) {
        lanes.assign((size_t)trip, x);
      } else {
        return nullptr;
      }
      lp_set_at(known, v.v, std::move(lanes));
      return &known[v.v];
    };
    // Each trip's value of a pure op of known operands, as the interpreter
    // computes it; false when some trip would throw or the op is not one of
    // these.
    auto evaluate = [&](const Op& op) {
      if (!can_know || op.n_out != 1 || len(m, m.out(op, 0)) != 1) return false;
      const ValueId out0 = m.out(op, 0);
      vector<double> lanes((size_t)trip);
      auto known_pair = [&](vector<double>* a, const vector<double>** c) {
        const vector<double>* ap = known_of(m.in(op, 0));
        if (!ap) return false;
        *a = *ap;
        return (*c = known_of(m.in(op, 1))) != nullptr;
      };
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
            if ((CastOp)op.sub == CastOp::ToF64) {
              lanes[(size_t)k] = v;
            } else if ((CastOp)op.sub == CastOp::ToI32 &&
                       v >= (double)INT_MIN && v <= (double)INT_MAX) {
              lanes[(size_t)k] = std::trunc(v);
            } else {
              return false;
            }
          }
          break;
        }
        case OpKind::Binary: {
          const BinaryOp b = (BinaryOp)op.sub;
          vector<double> a;
          const vector<double>* c = nullptr;
          if (!lp_is_int_index_bin(b) || !known_pair(&a, &c)) return false;
          for (int64_t k = 0; k < trip; ++k) {
            const int64_t u = (int64_t)a[(size_t)k],
                          w = (int64_t)(*c)[(size_t)k];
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
          vector<double> a;
          const vector<double>* c = nullptr;
          if (!known_pair(&a, &c)) return false;
          bool ok_cmp = true;
          for (int64_t k = 0; k < trip && ok_cmp; ++k)
            lanes[(size_t)k] = lp_eval_cmp((CmpOp)op.sub, a[(size_t)k],
                                           (*c)[(size_t)k], &ok_cmp)
                                   ? 1.0
                                   : 0.0;
          if (!ok_cmp) return false;
          break;
        }
        default:
          return false;
      }
      lp_set_at(known, out0.v, std::move(lanes));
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
            DenseUniformMap& uniform) -> bool {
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
      DenseValueMap vec;  // lane scalar -> container
      DenseValueMap materialized;
      // Gather indices, by the index value that the trips' Extracts read.
      DenseValueMap gather_index;
      // Sliding-window kGatherRun slices waiting for OP_SUM_VEC / Reduce(Sum).
      struct SlidingGather {
        uint32_t key;
        ValueId base;
        int64_t start0;
        int64_t width;
      };
      vector<SlidingGather> sliding_gathers;
      auto find_sg = [&](uint32_t key) -> SlidingGather* {
        return lp_find_ptr(sliding_gathers, [&](const SlidingGather& sg) {
          return sg.key == key;
        });
      };
      int interleave_throwing = 0;
      // The ops of the body that may throw, in body order, and whether each
      // throws on every trip or on none (its lanes are finite data that it
      // accepts whatever their values).
      vector<uint8_t> throwers;
      // Lanes whose elements are all finite constants or finite data.
      DenseBitSet finite_lanes;
      // Number of lane-indexed reads of each carried vector slot
      // (body_args[k+1]).
      vector<uint32_t> carried_reads((size_t)loop.n_out, 0);
      bool ok = true;
      // An active loop-invariant scalar that an elementwise op reads, as one
      // Gather of it per trip (Default mode). Gather's pullback adds its
      // lanes in descending order, as the loop's backward added its trips,
      // where a broadcast operand's pullback would add them ascending: a long
      // sum that cancels can round differently in the two orders.
      DenseValueMap spread;
      DenseBitSet spread_vals;
      ValueId zero_index;
      auto spread_value = [&](ValueId w) { return spread_vals.count(w.v); };
      // The elementwise density calls emitted for the body, by their lanes:
      // the call's place in `emitted`, the scalar call's site and result, and
      // the operands' lengths.
      struct Density {
        uint32_t key;
        size_t at;
        uint32_t site;
        uint8_t variant;  // the summed call's variant
        ValueId out;
        vector<int64_t> lens;
      };
      vector<Density> densities;
      // The integers that a planned runtime-integer density reads as one
      // Concat of scalars (RuntimeIntDensity with more than one), by the
      // Concat.
      vector<std::pair<uint32_t, vector<ValueId>>> known_tuples;
      // A density term whose real arguments are loop-invariant, by the
      // scalar call's result: the term of each distinct outcome and the
      // number of trips that have it.
      vector<std::pair<uint32_t, vector<std::pair<ValueId, double>>>> repeated;
      // An op that only computes the integers of runtime-outcome densities:
      // a Concat of them, or a run of a table that holds them. The density
      // reads their values on every trip itself, or keeps the loop.
      auto runtime_outcome_ints = [&](const Op& op) {
        if ((op.kind != OpKind::Concat &&
             !(op.kind == OpKind::Gather && op.law == kGatherRun)) ||
            op.n_out != 1)
          return false;
        for (const auto& u : I.users[m.out(op, 0).v]) {
          const Op user = m.op(u.first);
          if (user.kind != OpKind::CallKernel || u.second != 0 ||
              user.aux >= m.sites.size() ||
              planned_int_density(m.sites[user.aux]) == nullptr)
            return false;
        }
        if (op.kind == OpKind::Gather) return true;
        vector<ValueId> pieces;
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId u = m.in(op, k);
          if (len(m, u) != 1) return false;
          pieces.push_back(u);
        }
        known_tuples.push_back({m.out(op, 0).v, std::move(pieces)});
        return true;
      };
      auto operand = [&](ValueId v, ValueId* out, bool lane_op) {
        if (const ValueId vv = vec.get(v.v); vv.valid()) {
          *out = vv;
          return true;
        }
        bool invariant = outside(v) && len(m, v) == 1;
        bool active = invariant && I.act(v);
        if (const auto* ut = uniform.find(v.v)) {
          v = ut->first;
          invariant = true;
          active = ut->second;
        }
        if (invariant && active && lane_op) {
          const ValueId g = ir.emit_spread_scalar(
              hoisted, emitted, spread, zero_index, v, tile_len,
              lane_type(ir.type(v).elem, ir.sflags(v)), true);
          spread_vals.insert(g.v);
          *out = g;
          return true;
        }
        if (invariant) {
          *out = v;  // a loop-invariant scalar broadcasts
          return true;
        }
        const vector<double>* kt = known_of(v);
        if (!kt || ir.len(v) != 1) return false;
        if (const ValueId mv = materialized.get(v.v); mv.valid()) {
          *out = mv;
          return true;
        }
        const vector<double>& lanes = *kt;
        const int64_t span_len = tiled ? dyn_total : tile_len;
        const double* span_ptr = lanes.data() + static_off;
        const bool is_uniform = lp_is_uniform_const(span_ptr, span_len);
        const Elem e = ir.type(v).elem;
        if (is_uniform) {
          *out = materialized[v.v] =
              ir.emit_const(hoisted, Type::scalar(e), span_ptr);
          return true;
        }
        const ValueId val =
            ir.emit_const_table(pre_ops, emitted, tiled, dyn_total, dyn_base, e,
                                span_ptr, lane_type(e, 0));
        if (all_finite(span_ptr, span_len)) finite_lanes.insert(val.v);
        *out = materialized[v.v] = val;
        return true;
      };
      // Row lanes (see above), by the per-trip vector.
      DenseValueMap rows;
      vector<std::pair<std::pair<uint32_t, int64_t>, ValueId>> spread_rows;
      auto row_type = [&](const Type& like, int64_t w) {
        return lp_vec_type(tile_len * w, like.elem,
                           (uint8_t)(like.flags & kStaticVar));
      };
      auto row_spread = [&](ValueId x, int64_t w, bool lanes) {
        return ir.row_spread(tile_len, emitted, hoisted, x, w, lanes);
      };
      // Rows that an unrolled inner loop filled, column-major: the lanes of
      // its elements end to end, so element k of row r is at k * tile_len + r.
      // OP_REDUCE_ROWS reads them in place; any other reader takes them
      // trip-major through one Gather (trip_major).
      DenseValueMap column_rows;
      auto trip_major = [&](ValueId v) -> ValueId {
        if (const ValueId rv = rows.get(v.v); rv.valid()) return rv;
        const ValueId cv = column_rows.get(v.v);
        if (!cv.valid()) return ValueId{};
        const int64_t w = ir.len(cv) / tile_len;
        const ValueId rv = ir.row_concat_rows(tile_len, emitted, hoisted, cv,
                                              vector<int64_t>((size_t)w, 1));
        rows[v.v] = rv;
        return rv;
      };
      // v read as w elements per trip: a row lane, a lane repeated w times, a
      // loop-invariant vector of w elements once per trip, or a scalar, which
      // the op broadcasts unless it needs the `whole` rows.
      auto row_operand = [&](ValueId v, int64_t w, ValueId* out,
                             bool whole = false) {
        if (const ValueId rv = trip_major(v); rv.valid()) {
          *out = rv;
          return ir.len(*out) == tile_len * w;
        }
        ValueId x = v;
        if (ir.len(v) == 1) {
          if (!operand(v, &x, true)) return false;
          if (ir.len(x) == 1 && !whole) {
            *out = x;
            return true;
          }
        } else if (ir.len(v) != w || !outside(v)) {
          return false;
        }
        ValueId& sv = lp_assoc_slot(spread_rows, {x.v, w});
        if (!sv.valid()) sv = row_spread(x, w, ir.len(v) == 1);
        *out = sv;
        return true;
      };
      // A row that the trip builds element by element: Inserts at known
      // positions into a loop-invariant init, by the value of each version,
      // with the lane (or loop-invariant scalar) stored at each position.
      struct PartialRow {
        uint32_t key;
        vector<ValueId> elem;
      };
      vector<PartialRow> partial;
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
          PartialRow* pt = lp_find_ptr(
              partial, [&](const PartialRow& pr) { return pr.key == x.v; });
          const int64_t w = len(m, x);
          if (!pt && !(outside(x) && w >= 2 && f64(m, x) && ot.rank == 1))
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
          PartialRow row =
              pt ? *pt : PartialRow{out0.v, vector<ValueId>((size_t)w)};
          row.key = out0.v;
          row.elem[(size_t)(*at)[0]] = v;
          partial.push_back(row);
          if (!std::all_of(row.elem.begin(), row.elem.end(),
                           [](ValueId e) { return e.valid(); }))
            return 1;
          vector<ValueId> pieces;
          for (ValueId e : row.elem) {
            if (ir.len(e) == 1)
              e = ir.emit_broadcast_if(emitted, e, tile_len, ir.sflags(e));
            else if (ir.len(e) != tile_len)
              return 0;
            pieces.push_back(e);
          }
          const ValueId all = ir.emit_val_op(emitted, OpKind::Concat, 0, pieces,
                                             row_type(ot, w));
          column_rows[out0.v] = all;
          return 1;
        }
        if (op.kind == OpKind::Reduce && op.n_in == 1 && len(m, out0) == 1 &&
            op.sub < (uint16_t)ReduceOp::Count_) {
          // A reduction of each trip's row: one OP_REDUCE_ROWS call, whose
          // row r is reduce_value of trip r's row, as the trip computed it.
          const int64_t w = len(m, m.in(op, 0));
          const ValueId cv = column_rows.get(m.in(op, 0).v);
          const bool cols = cv.valid();
          const ValueId rv = cols ? ValueId{} : rows.get(m.in(op, 0).v);
          if (!cols && !rv.valid()) return -1;
          const ValueId x = cols ? cv : rv;
          KernelSite rs;
          if (!bind_kernel_site(
                  OP_REDUCE_ROWS, (uint8_t)op.sub, {tile_len * w}, tile_len,
                  {(int32_t)w, (int32_t)op.law, (int32_t)op.aux,
                   cols ? 1 : (int32_t)w, cols ? (int32_t)tile_len : 1},
                  nullptr, &rs))
            return 0;
          rs.may_throw = false;
          rs.adjoint_mask = 0x1;
          vec[out0.v] = ir.emit_kernel_call(
              emitted, std::move(rs), (uint16_t)KernelCall::Forward, {x},
              lane_type(Elem::F64, (uint8_t)(ot.flags & kStaticVar)));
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
          if (len(m, base) > INT32_MAX) return 0;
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
          const bool own_adjoint =
              !I.act(base) ||
              (I.n_uses(base) == 1 &&
               (!I.def(base).valid() || m.op(I.def(base)).kind == OpKind::Arg));
          if (own_adjoint && start == 0 && len(m, base) == tile_len * w &&
              same_shape(m.type(base), rt)) {
            rows[out0.v] = base;
            return 1;
          }
          const ValueId sc = ir.emit_i32(emitted, start);
          rows[out0.v] = ir.emit_val_op(emitted, OpKind::Gather, 0, {base, sc},
                                        rt, 0, kGatherRun);
          return 1;
        }
        KernelSite rs;
        if (lp_is_fwd_call(op) && !(op.flags & kEffect) &&
            rows_site(m.sites[op.aux], tile_len, &rs, true)) {
          const int64_t w = rs.in_len[(size_t)rs.n_in - 1] / tile_len;
          ValueId z, y;
          if (!row_operand(m.in(op, op.n_in - 1), w, &z) ||
              ir.len(z) != tile_len * w)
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
            const Type yt = lp_vec_type(tile_len, ir.type(y).elem);
            if (!same_shape(ir.type(y), yt))
              y = ir.len(y) == 1 ? ir.emit_broadcast_if(emitted, y, tile_len)
                                 : ir.emit_reshape_if(emitted, y, yt);
            ins.insert(ins.begin(), y);
            if (rs.may_throw) throwers.push_back(0);
          }
          (density ? vec : rows)[out0.v] = ir.row_call(
              emitted, op, std::move(rs), ins,
              density ? lane_type(Elem::F64, (uint8_t)(ot.flags & kStaticVar))
                      : row_type(ir.type(z), w));
          return 1;
        }
        const int64_t w = ot.rank == 1 && ot.elem == Elem::F64 && ot.size() >= 2
                              ? ot.size()
                              : 0;
        if (!w) return -1;
        if (lp_is_elem_kind(op.kind)) {
          if (op_is_pinned(op)) return 0;
          vector<ValueId> ins;
          for (int k = 0; k < op.n_in; ++k) {
            ValueId x;
            if (!row_operand(m.in(op, k), w, &x)) return 0;
            ins.push_back(x);
          }
          rows[out0.v] = ir.row_elementwise(emitted, op, ins, row_type(ot, w));
          return 1;
        }
        if (op.kind == OpKind::Concat) {
          vector<ValueId> pieces;
          vector<int64_t> widths;
          for (int k = 0; k < op.n_in; ++k) {
            const ValueId u = m.in(op, k);
            ValueId x;
            if (!row_operand(u, len(m, u), &x, true) ||
                ir.type(x).elem != Elem::F64)
              return 0;
            pieces.push_back(x);
            widths.push_back(len(m, u));
          }
          rows[out0.v] = ir.row_concat(tile_len, emitted, hoisted, pieces,
                                       widths, row_type(ot, w));
          return 1;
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
      DenseBitSet chain_ops;
      if (kernels && full)
        for (int k = 0; k < loop.n_out; ++k) {
          Interleave il;
          if (interleave_chains(m, I, m.region(loop, 0), loop.region_id(0),
                                yield_op, k, iv, lo, trip, &il, &chain_ops)) {
            il.slot = k;
            interleaves.push_back(std::move(il));
          }
        }
      auto emit_sliding_sum = [&](ValueId out0, ValueId in_vec, uint8_t variant,
                                  uint8_t adj_mask, int32_t extra_idata,
                                  bool has_extra) -> bool {
        const SlidingGather* sg = find_sg(in_vec.v);
        if (!sg) return false;
        vector<int32_t> idata = {(int32_t)sg->start0, (int32_t)sg->width,
                                 (int32_t)trip};
        if (has_extra) idata.push_back(extra_idata);
        KernelSite s;
        if (!bind_kernel_site(OP_SLIDING_SUM, variant, {len(m, sg->base)}, trip,
                              std::move(idata), nullptr, &s))
          return false;
        s.may_throw = false;
        s.adjoint_mask = adj_mask;
        const uint8_t sv =
            (uint8_t)((m.type(out0).flags | m.type(sg->base).flags) &
                      kStaticVar);
        const ValueId w = ir.emit_kernel_call(
            emitted, std::move(s), (uint16_t)KernelCall::Forward, {sg->base},
            lane_type(Elem::F64, sv));
        vec[out0.v] = w;
        const double* p =
            I.act(sg->base) ? nullptr : data_values(m, I, sg->base);
        if (p && all_finite(p + sg->start0, trip + sg->width - 1))
          finite_lanes.insert(w.v);
        return true;
      };
      auto emit_gather_lane = [&](ValueId src, ValueId idx, uint8_t law,
                                  uint8_t flags_from, bool reshape_to_lane) {
        const Type gt = lp_vec_type(tile_len, ir.type(src).elem, flags_from);
        const ValueId g =
            ir.emit_val_op(emitted, OpKind::Gather, 0, {src, idx}, gt, 0, law);
        return reshape_to_lane ? ir.emit_reshape_if(
                                     emitted, g, lane_type(gt.elem, gt.flags))
                               : g;
      };
      auto emit_body_op = [&](OpId oi) -> bool {
        if (chain_ops.count(oi.v)) return true;
        const Op op = m.op(oi);
        if (runtime_outcome_ints(op)) return true;
        if (const int r = row_op(op); r >= 0) return r == 1;
        switch (op.kind) {
          case OpKind::Yield:
            return true;
          case OpKind::Const:
            // Index arithmetic, or a constant that a lane op broadcasts.
            evaluate(op);
            return true;
          case OpKind::CheckIndex: {
            const vector<double>* at =
                op.n_in == 1 ? known_of(m.in(op, 0)) : nullptr;
            if (!at || !std::all_of(at->begin(), at->end(), [&](double raw) {
                  return raw >= 1.0 && raw <= (double)op.aux;
                }))
              return false;
            if (op.n_out == 1) lp_set_at(known, m.out(op, 0).v, *at);
            return true;
          }
          case OpKind::Binary:
          case OpKind::Unary:
          case OpKind::Ternary:
          case OpKind::Cmp:
          case OpKind::Select:
          case OpKind::Cast: {
            const ValueId out0 = m.out(op, 0);
            if (evaluate(op))
              return true;  // index arithmetic, known on every trip
            Affine a;
            if (m.type(out0).elem == Elem::I32 && affine_of(m, I, out0, &a))
              return true;  // index arithmetic
            if (!lp_elem_op_vectorizable(op, true, false) || len(m, out0) != 1)
              return false;
            // A real add, subtract, multiply or pow of more than kPairwiseBlock
            // lanes keeps any loop-invariant scalar operand unspread as a
            // canonical Binary op; pass_lower_elementwise_kernels later lowers
            // Add/Sub/Mul to OP_ADD/OP_SUB/OP_MUL with pairwise scalar adjoints
            // and Pow stays inline with its scalar operand (accumulating active
            // scalar adjoints in descending order) when no active scalar is
            // shared with another op in the loop, preserving per-lane
            // cancellation while avoiding a Gather broadcast and reduction.
            if (op.kind == OpKind::Binary && kernels &&
                tile_len > kPairwiseBlock && f64(m, out0)) {
              const bool unspread_pow = (BinaryOp)op.sub == BinaryOp::Pow;
              if (unspread_pow || lp_is_unspread_arith(op, kernels, tile_len)) {
                ValueId x, y;
                if (operand(m.in(op, 0), &x, false) &&
                    operand(m.in(op, 1), &y, false) && ir.f64(x) && ir.f64(y) &&
                    (ir.len(x) == tile_len || ir.len(x) == 1) &&
                    (ir.len(y) == tile_len || ir.len(y) == 1) &&
                    ((ir.len(x) != 1 && !spread_value(x)) ||
                     (ir.len(y) != 1 && !spread_value(y)))) {
                  auto unique_active_scalar = [&](ValueId orig, ValueId val) {
                    if (ir.len(val) != 1 || !I.act(val)) return true;
                    if (uniform.count(orig.v) || spread.count(val.v))
                      return false;
                    int uses = 0;
                    for (const auto& u : I.users[orig.v])
                      if (I.within(I.op_region[u.first.v], loop.region_id(0)))
                        ++uses;
                    return uses == 1;
                  };
                  if (!unspread_pow || (unique_active_scalar(m.in(op, 0), x) &&
                                        unique_active_scalar(m.in(op, 1), y))) {
                    const uint8_t flags =
                        unspread_pow ? op.flags
                                     : (uint8_t)(op.flags & ~kMayThrow);
                    if (flags & kMayThrow) throwers.push_back(0);
                    vec[out0.v] =
                        ir.emit_val_op(emitted, OpKind::Binary, op.sub, {x, y},
                                       lane_type(Elem::F64, lp_sflags(m, out0)),
                                       0, unspread_pow ? op.law : 0, flags);
                    return true;
                  }
                }
              }
            }
            // A spread scalar is not a lane: an op of loop-invariant
            // scalars alone would compute the same value on every lane.
            const ValueId v = ir.emit_elem_op(
                emitted, op, lane_type(m.type(out0).elem, lp_sflags(m, out0)),
                true, op.flags, operand,
                [&](ValueId u) { return ir.len(u) != 1 && !spread_value(u); });
            if (!v.valid()) return false;
            if (op.flags & kMayThrow) throwers.push_back(0);
            vec[out0.v] = v;
            return true;
          }
          case OpKind::Extract: {
            const ValueId x = m.in(op, 0), out0 = m.out(op, 0);
            auto vec_or_reshape = [&](ValueId src) {
              return ir.type(src).rank <= 1
                         ? src
                         : ir.emit_reshape_if(
                               emitted, src,
                               lane_type(ir.type(src).elem, ir.sflags(src)));
            };
            if (full && lane_index(op, 1, op.n_in - 1, m.type(x))) {
              const int rslot = lp_find_slot(body_args, loop.n_out, x);
              if (rslot >= 0 && !slot_value[(size_t)rslot].valid()) {
                vec[out0.v] = vec_or_reshape(m.in(loop, rslot + 2));
                ++carried_reads[(size_t)rslot];
                return true;
              }
            }
            if (outside(x) && lane_index(op, 1, op.n_in - 1, m.type(x))) {
              evaluate(op);  // an element of constant data may be an index
              const double* p = I.act(x) ? nullptr : data_values(m, I, x);
              const bool finite = p && all_finite(p, len(m, x));
              vec[out0.v] = full ? vec_or_reshape(x)
                                 : emit_gather_lane(
                                       x,
                                       tiled ? dyn_base
                                             : ir.emit_i32(emitted, static_off),
                                       kGatherRun, lp_sflags(m, x), false);
              if (finite) finite_lanes.insert(vec[out0.v].v);
              return true;
            }
            // Affine contiguous run slice: flat index = iv + off with
            // 0 <= lo + off and hi + off < x.size() (supports partial slices
            // like s[12:192] and rank > 1 contiguous column slices without
            // allocating an index table).
            Affine a;
            if (outside(x) && len(m, out0) == 1 &&
                flat_index_affine(m, I, op, 1, op.n_in - 1, m.type(x), &a) &&
                a.iv == iv.v && a.coef == 1 && lo + a.off >= 0 &&
                hi + a.off < len(m, x)) {
              evaluate(op);  // an element of constant data may be an index
              const int64_t start0 = lo + a.off;
              ValueId run_start = dyn_base;
              if (tiled && start0 != 0)
                run_start = ir.emit_bin_i32(emitted, BinaryOp::IAdd, dyn_base,
                                            ir.emit_i32(pre_ops, start0));
              else if (!tiled)
                run_start = ir.emit_i32(emitted, start0 + static_off);
              vec[out0.v] = emit_gather_lane(x, run_start, kGatherRun,
                                             lp_sflags(m, x), true);
              const double* p = I.act(x) ? nullptr : data_values(m, I, x);
              if (p && all_finite(p + start0, trip))
                finite_lanes.insert(vec[out0.v].v);
              return true;
            }
            if (evaluate(op)) return true;  // an element of a constant
            // An element at a known index of a loop-invariant container.
            const vector<double>* at =
                op.n_in == 2 ? known_of(m.in(op, 1)) : nullptr;
            const int64_t size = len(m, x);
            if (!at || !outside(x) || m.type(x).rank > 1 || len(m, out0) != 1 ||
                !std::all_of(at->begin(), at->end(), [&](double j) {
                  return j >= 0 && j < (double)size;
                }))
              return false;
            // One index on every trip: that element, read once. Each op that
            // reads it then takes it as a loop-invariant scalar.
            if (lp_is_uniform_const(at->data(), (int64_t)at->size())) {
              if (!uniform.count(out0.v)) {
                const ValueId c = ir.emit_i32(hoisted, (int32_t)(*at)[0]);
                const Type st = lp_scalar_type(m.type(x).elem, lp_sflags(m, x));
                uniform[out0.v] = {
                    ir.emit_val_op(hoisted, OpKind::Extract, 0, {x, c}, st),
                    I.act(x)};
              }
              return true;
            }
            // A container that plain Gathers by constant indices (and
            // Reshapes) build from another, such as rep_matrix(alpha', n):
            // the trips read that one at the composed indices, without the
            // intermediate copy.
            ValueId src = x;
            vector<double> composed;
            while (!tiled) {
              const OpId d = I.def(src);
              if (!d.valid()) break;
              const Op g = m.op(d);
              if (g.kind == OpKind::Reshape && g.n_in == 1 && g.n_out == 1 &&
                  len(m, m.in(g, 0)) == len(m, src)) {
                src = m.in(g, 0);
                continue;
              }
              if (g.kind != OpKind::Gather || g.law != 0 || g.n_in != 2 ||
                  g.n_out != 1 || !outside(m.in(g, 0)) ||
                  m.type(m.in(g, 0)).elem != m.type(x).elem)
                break;
              const ValueId gi = m.in(g, 1);
              const double* p = const_data(m, I, gi);
              if (!p || len(m, gi) != len(m, src)) break;
              if (composed.empty())
                composed.assign(at->begin() + static_off,
                                at->begin() + static_off + tile_len);
              for (double& j : composed) j = p[(int64_t)j];
              src = m.in(g, 0);
            }
            if (!composed.empty()) {
              const ValueId c = ir.emit_const(
                  emitted, lp_vec_type(tile_len, Elem::I32), composed.data());
              vec[out0.v] =
                  emit_gather_lane(src, c, 0, lp_sflags(m, src), true);
              return true;
            }
            ValueId& idx = gather_index[m.in(op, 1).v];
            if (!idx.valid())
              idx = ir.emit_const_table(pre_ops, emitted, tiled, dyn_total,
                                        dyn_base, Elem::I32,
                                        at->data() + (tiled ? 0 : static_off),
                                        lp_vec_type(tile_len, Elem::I32));
            vec[out0.v] = emit_gather_lane(x, idx, 0, lp_sflags(m, x), true);
            return true;
          }
          case OpKind::Gather: {
            // Sliding-window contiguous slice: Gather(kGatherRun, base,
            // affine(iv, coef=1, off=c), W) feeding OP_SUM_VEC or Reduce(Sum).
            const ValueId out0 = op.n_out == 1 ? m.out(op, 0) : ValueId{};
            if (tiled || !kernels || !(op.law & kGatherRun) || op.n_in != 2 ||
                op.n_out != 1)
              return false;
            const ValueId base = m.in(op, 0), start_v = m.in(op, 1);
            const int64_t width = len(m, out0);
            Affine a;
            if (!outside(base) || !f64(m, base) || width < 2 ||
                !affine_of(m, I, start_v, &a) || a.iv != iv.v || a.coef != 1)
              return false;
            const int64_t start0 = lo + a.off;
            if (start0 < 0 || start0 + trip - 1 + width > len(m, base))
              return false;
            if (SlidingGather* prev = find_sg(out0.v))
              *prev = SlidingGather{out0.v, base, start0, width};
            else
              sliding_gathers.push_back(
                  SlidingGather{out0.v, base, start0, width});
            return true;
          }
          case OpKind::Reduce: {
            const ValueId out0 = op.n_out == 1 ? m.out(op, 0) : ValueId{};
            if (!kernels || (ReduceOp)op.sub != ReduceOp::Sum || op.n_in != 1 ||
                op.n_out != 1 || !lp_is_f64_scalar(m, out0))
              return false;
            return emit_sliding_sum(out0, m.in(op, 0),
                                    (uint8_t)(op.law & 0x0Fu), 0x1, 0, false);
          }
          case OpKind::CallKernel: {
            const ValueId out0 = op.n_out == 1 ? m.out(op, 0) : ValueId{};
            const KernelSite* site =
                op.aux < m.sites.size() ? &m.sites[op.aux] : nullptr;
            if (!kernels || !site || op.n_out != 1 ||
                (KernelCall)op.sub != KernelCall::Forward || site->stateful ||
                (op.flags & kEffect) || !lp_is_f64_scalar(m, out0))
              return false;
            // Sliding-window OP_SUM_VEC over a kGatherRun slice.
            if (site->opcode == OP_SUM_VEC && op.n_in == 1)
              return emit_sliding_sum(
                  out0, m.in(op, 0), (uint8_t)(site->variant & 0x0Fu),
                  site->adjoint_mask, site->idata.empty() ? 0 : site->idata[0],
                  !site->idata.empty());
            // A real-argument or integer-outcome density, as its
            // elementwise form. An integer outcome is a constant of the site's
            // idata, the same on every trip, or a runtime value of input 0
            // (a planned RuntimeIntDensity) whose trips' values are known.
            const RuntimeIntDensity* rcall = planned_int_density(*site);
            const uint16_t opcode = rcall ? rcall->opcode() : site->opcode;
            const uint8_t variant = rcall ? rcall->variant : site->variant;
            const int first_real = rcall ? 1 : 0;
            const bool is_idata_dens =
                has_op_trait(opcode, op_trait::kMergeableIdataDensity);
            if (!lp_is_plain_density(*site, opcode, variant, true) ||
                (!is_idata_dens && !site->idata.empty()) ||
                (is_idata_dens && !rcall && site->udata != nullptr))
              return false;
            const size_t header = (size_t)outcome_idata_header(opcode);
            const bool grouped = is_grouped_int_density(opcode);
            // The scalar call's idata on trip t of the tile.
            vector<int32_t> lane_idata(site->idata.begin(), site->idata.end());
            // Each integer argument's values on every trip.
            vector<vector<double>> outcomes;
            if (rcall) {
              lane_idata = rcall->idata;
              const ValueId ints = m.in(op, 0);
              const auto* kt = lp_find_ptr(known_tuples, [&](const auto& kv) {
                return kv.first == ints.v;
              });
              const OpId d = I.def(ints);
              if (kt) {
                for (ValueId u : kt->second)
                  if (const vector<double>* k = known_of(u))
                    outcomes.push_back(*k);
              } else if (len(m, ints) == 1) {
                if (const vector<double>* k = known_of(ints))
                  outcomes.push_back(*k);
              } else if (d.valid() && m.op(d).kind == OpKind::Gather &&
                         m.op(d).law == kGatherRun && m.op(d).n_in == 2) {
                // The trip's row of a table of the integers (loop data
                // tables make one of a Concat), at a known start.
                const Op g = m.op(d);
                const double* table = const_data(m, I, m.in(g, 0));
                const vector<double>* start = known_of(m.in(g, 1));
                const int64_t n = len(m, m.in(g, 0)), w = len(m, ints);
                if (table && start &&
                    std::all_of(start->begin(), start->end(), [&](double j) {
                      return j >= 0 && j + (double)w <= (double)n;
                    })) {
                  outcomes.assign((size_t)w, vector<double>((size_t)trip));
                  for (int64_t t = 0; t < trip; ++t)
                    for (int64_t j = 0; j < w; ++j)
                      outcomes[(size_t)j][(size_t)t] =
                          table[(int64_t)(*start)[(size_t)t] + j];
                }
              }
              const bool all_scalar_ints =
                  !rcall ||
                  std::all_of(
                      rcall->arguments.begin(), rcall->arguments.end(),
                      [](const auto& a) { return !a.integer || a.len == 1; });
              if (tiled || !all_scalar_ints ||
                  (int)outcomes.size() != rcall->spec->integer_args)
                return false;
              // A trip whose outcome is outside its support (negative, or
              // more successes than trials) keeps the loop rolled, so that
              // each trip makes its own call as Stan does. beta_binomial
              // returns -inf for such an outcome, and a vector call that
              // held it would return -inf with no partial for the other
              // trips either. The other densities throw, on every path.
              for (size_t t = 0; t < outcomes[0].size(); ++t)
                if (outcomes[0][t] < 0 ||
                    (grouped &&
                     (outcomes[1][t] < 0 || outcomes[0][t] > outcomes[1][t])))
                  return false;
            }
            const auto trip_idata = [&](int64_t t) {
              if (rcall)
                for (const auto& [at, from] : rcall->slots)
                  lane_idata[(size_t)at] =
                      (int32_t)outcomes[(size_t)from][(size_t)(static_off + t)];
              return lane_idata;
            };
            vector<int32_t> idata;
            if (is_idata_dens) {
              if (grouped) {
                if (lane_idata.size() != 5 || lane_idata[0] != 1 ||
                    lane_idata[2] != 1 || (lane_idata[4] >> 2) != 0)
                  return false;
                idata.assign((size_t)(2 * tile_len + 3), 0);
                idata[0] = idata[(size_t)tile_len + 1] = (int32_t)tile_len;
                for (int64_t t = 0; t < tile_len; ++t) {
                  const vector<int32_t> l = trip_idata(t);
                  idata[(size_t)t + 1] = l[1];
                  idata[(size_t)tile_len + 2 + (size_t)t] = l[3];
                }
              } else {
                if (lane_idata.size() != 1 + header) return false;
                for (int64_t t = 0; t < tile_len; ++t)
                  idata.push_back(trip_idata(t)[0]);
                idata.insert(idata.end(), lane_idata.begin() + 1,
                             lane_idata.end());
              }
            }
            vector<ValueId> ins;
            vector<int64_t> lens;
            bool any_lane = false;
            for (int k = first_real; k < op.n_in; ++k) {
              const ValueId u = m.in(op, k);
              ValueId v;
              if (header > 0 && k > first_real && outside(u) && f64(m, u) &&
                  len(m, u) >= 1) {
                // Shared cutpoints vector of an ordered density.
                v = u;
              } else if (!f64(m, u) || !operand(u, &v, false)) {
                return false;
              } else {
                any_lane = any_lane || ir.len(v) != 1;
              }
              ins.push_back(v);
              lens.push_back(ir.len(v));
            }
            if (rcall && !any_lane) {
              // Only the outcome varies by trip: one scalar call per distinct
              // outcome, which the TargetAdd adds times its count (as
              // pass_cse and pass_split_target_sums treat the copies of an
              // unrolled loop).
              std::map<vector<int32_t>, size_t> group_of;
              vector<std::pair<vector<int32_t>, double>> groups;
              for (int64_t t = 0; t < tile_len; ++t) {
                vector<int32_t> l = trip_idata(t);
                const auto g = group_of.emplace(l, groups.size());
                if (g.second) groups.push_back({std::move(l), 0.0});
                groups[g.first->second].second += 1.0;
              }
              // m.sites grows below, which moves *site.
              const uint8_t adjoint_mask =
                  (uint8_t)(site->adjoint_mask >> first_real);
              vector<std::pair<ValueId, double>> terms;
              for (auto& [scalar_idata, count] : groups) {
                KernelSite s;
                if (!bind_kernel_site(opcode, variant, lens, 1,
                                      std::move(scalar_idata), nullptr, &s))
                  return false;
                s.adjoint_mask = adjoint_mask;
                const ValueId t = ir.emit_kernel_call(
                    emitted, std::move(s), op.sub, ins,
                    lp_scalar_type(Elem::F64, lp_sflags(m, out0)), op.law,
                    op.flags);
                terms.push_back({t, count});
              }
              // Which trip's outcome fails, if one does, decides the error.
              if (op.flags & kMayThrow) throwers.push_back(0);
              repeated.push_back({out0.v, std::move(terms)});
              return true;
            }
            KernelSite s;
            bool bound = false;
            if (any_lane) {
              const uint8_t ev =
                  (uint8_t)(variant | DensityMode::kElementwiseBit);
              if (is_idata_dens) {
                bound = bind_kernel_site(opcode, ev, lens, tile_len,
                                         std::move(idata), nullptr, &s);
                if (bound)
                  s.adjoint_mask = (uint8_t)(site->adjoint_mask >> first_real);
              } else {
                bound = rebind(*site, opcode, ev, lens, tile_len, &s);
              }
            }
            if (!bound) return false;
            if (op.flags & kMayThrow) {
              // A runtime outcome may fail on some trips only.
              bool uniform_throw = rcall == nullptr;
              for (size_t k = 0; k < ins.size(); ++k)
                uniform_throw = uniform_throw &&
                                (ir.len(ins[k]) == 1 ||
                                 (finite_lanes.count(ins[k].v) &&
                                  density_accepts_any_finite(opcode, (int)k)));
              throwers.push_back(uniform_throw ? 1 : 0);
            }
            s.unit_seed = false;
            const ValueId w = ir.emit_kernel_call(
                emitted, std::move(s), op.sub, ins,
                lane_type(Elem::F64, lp_sflags(m, out0)), op.law, op.flags);
            vec[out0.v] = w;
            densities.push_back(
                {w.v, emitted.size() - 1, op.aux, variant, out0, lens});
            return true;
          }
          case OpKind::Insert: {
            if (!full) return false;
            const int slot = lp_find_slot(body_args, loop.n_out, m.in(op, 0));
            if (slot < 0 || !single_element_insert(m, op) ||
                m.in(m.op(yield_op), slot) != m.out(op, 0) ||
                slot_value[(size_t)slot].valid())
              return false;
            const ValueId v = m.in(op, op.n_in - 1);
            const ValueId vv = vec.get(v.v);
            const Type slot_t = m.type(m.in(op, 0));
            if (!vv.valid() || m.type(v).elem != slot_t.elem) return false;
            if (lane_index(op, 1, op.n_in - 2, slot_t)) {
              slot_value[(size_t)slot] = vv;
              return true;
            }
            // A flat single-index Insert at a known-data bijection
            // perm[0..trip-1] writes each trip's lane to a unique element.
            // Invert the permutation and Gather once instead of keeping the
            // scalar loop: each source lane receives exactly one pullback
            // contribution.
            if (op.n_in != 3 || slot_t.size() != trip ||
                carried_reads[(size_t)slot] != 0 ||
                m.type(m.in(op, 1)).elem != Elem::I32)
              return false;
            const vector<double>* at = known_of(m.in(op, 1));
            if (!at || at->size() != (size_t)trip) return false;
            vector<uint8_t> seen((size_t)trip, 0);
            vector<double> inv_perm((size_t)trip);
            bool identity = true;
            for (int64_t k = 0; k < trip; ++k) {
              const double raw = (*at)[(size_t)k];
              if (!std::isfinite(raw) || std::floor(raw) != raw || raw < 0.0 ||
                  raw >= (double)trip)
                return false;
              const int64_t dst = (int64_t)raw;
              if (seen[(size_t)dst]) return false;
              seen[(size_t)dst] = 1;
              inv_perm[(size_t)dst] = (double)k;
              if (dst != k) identity = false;
            }
            if (identity) {
              slot_value[(size_t)slot] = vv;
              return true;
            }
            const uint8_t sflags = ir.sflags(vv);
            const Type vt = lp_vec_type(trip, slot_t.elem, sflags);
            const ValueId src = ir.emit_reshape_if(emitted, vv, vt);
            const ValueId ic = ir.emit_const(
                emitted, lp_vec_type(trip, Elem::I32), inv_perm.data());
            const ValueId g =
                ir.emit_val_op(emitted, OpKind::Gather, 0, {src, ic}, vt);
            Type out_t = slot_t;
            out_t.flags = sflags;
            slot_value[(size_t)slot] = ir.emit_reshape_if(emitted, g, out_t);
            return true;
          }
          case OpKind::TargetAdd: {
            const auto* rt = lp_find_ptr(repeated, [&](const auto& kv) {
              return kv.first == m.in(op, 0).v;
            });
            if (rt) {
              for (const auto& [t, count] : rt->second) {
                ValueId term = t;
                if (count != 1.0)
                  term = ir.emit_val_op(
                      emitted, OpKind::Binary, (uint16_t)BinaryOp::Mul,
                      {t, ir.emit_const(emitted, Type::scalar(), &count)},
                      ir.type(t));
                emitted.push_back(ir.add_op(OpKind::TargetAdd, 0, {term}, {}, 0,
                                            0, op.flags));
              }
              return true;
            }
            const ValueId vv = vec.get(m.in(op, 0).v);
            if (!vv.valid()) return false;
            // A density term that only this TargetAdd reads
            // becomes the density's vector call, which adds the trips' terms
            // in its own order, as pass_reroll_densities' call does for the
            // trips of an unrolled loop.
            const Density* dt = lp_find_ptr(
                densities, [&](const Density& dd) { return dd.key == vv.v; });
            if (dt && I.n_uses(dt->out) == 1) {
              const Density& d = *dt;
              const Op dop = ir.op(emitted[d.at]);
              const KernelSite elem_site = ir.site(dop.aux);
              const KernelSite orig_site = ir.site(d.site);
              KernelSite s;
              if (rebind(elem_site, elem_site.opcode, d.variant, d.lens, 1,
                         &s)) {
                s.unit_seed = orig_site.unit_seed;
                const uint32_t sid = ir.push_site(std::move(s));
                const ValueId lp = ir.add_value(m.type(d.out));
                emitted[d.at] =
                    ir.add_op(OpKind::CallKernel, dop.sub, ir.ins_of(dop), {lp},
                              sid, dop.law, dop.flags);
                emitted.push_back(
                    ir.add_op(OpKind::TargetAdd, 0, {lp}, {}, 0, 0, op.flags));
                return true;
              }
            }
            emitted.push_back(
                ir.add_op(OpKind::TargetAdd, 0, {vv}, {}, 0, 0, op.flags));
            return true;
          }
          default:
            return false;
        }
      };
      for (OpId oi : body_ops)
        if (!(ok = emit_body_op(oi))) break;
      if (ok && !interleaves.empty())
        ok = emit_interleaved_chains(
            ir, I, trip, interleaves, emitted, slot_value, uniform, row_spread,
            interleave_throwing, outside, known_of, operand);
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
      // argument is read only by its Insert (and any in-place lane reads).
      for (int k = 0; ok && k < loop.n_out; ++k) {
        const ValueId a = body_args[(size_t)k + 1];
        int64_t width = 1;
        for (const Interleave& il : interleaves)
          if (il.slot == k) width = il.c;
        ok = slot_value[(size_t)k].valid() &&
             I.n_uses(a) == 1 + carried_reads[(size_t)k] &&
             len(m, a) == width * trip;
      }
      return ok;
    };
    // Skip strip-mining when the loop body is only a single TargetAdd of a
    // vectorized stdlib density CallKernel: pass_inline_stdlib_densities will
    // immediately lower it to a single kForBlock loop with O(1) stack chunks,
    // avoiding 4096-lane Gather temporaries so fuse_elementwise_into_loops can
    // fuse upstream elementwise producers straight into the density loop.
    const bool is_single_stdlib_density = is_single_stdlib_density_loop(
        m, body_ops, body_target_adds, loop.n_out);
    // Strip-mine large TargetAdd-only vectorized loops into tiles of
    // kStripMineTile lanes inside an outer For loop (plus static tails if
    // trip is not a multiple of kStripMineTile), keeping temporaries and
    // adjoints tile-sized so they fit in L2 cache and bound peak RSS.
    constexpr int64_t kStripMineTile = kLoopCost.strip_mine_tile;
    static_assert(kStripMineTile >= 2 * kFoldMinTerms);
    static_assert(kStripMineTile / 2 >= 2 * kFoldMinTerms);
    bool done = false;
    if (!is_single_stdlib_density && loop.n_out == 0 &&
        trip >= 2 * kStripMineTile) {
      // On large single-TargetAdd loops where 4096-lane tiles leave fewer
      // than 16 full tiles (e.g. ldaK5 at N=32877 -> 7 tiles), halve the
      // tile size to 2048 so OP_PAR_FOR gets >= 15 chunks and halves the
      // serial tail while preserving power-of-2 alignment.
      const bool halve_for_parfor = body_target_adds <= 1 &&
                                    trip >= 4 * kStripMineTile &&
                                    trip / kStripMineTile < 16;
      const int64_t tile_n =
          halve_for_parfor ? kStripMineTile / 2 : kStripMineTile;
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
      DenseUniformMap shared_uniform;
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
      } else {
        const ValueId tile_iv = ir.add_value(Type::scalar(Elem::I32));
        const ValueId c_step = ir.emit_i32(pre_ops, tile_n);
        const ValueId tile_base =
            ir.emit_bin_i32(loop_ops, BinaryOp::IMul, tile_iv, c_step);
        sm_ok = emit_range(tile_n, 0, q * tile_n, tile_base, loop_ops, pre_ops,
                           dummy_slots, dummy_il, shared_uniform) &&
                emit_tails();
        if (sm_ok) {
          loop_ops.push_back(ir.add_op(OpKind::Yield, 0, {}, {}));
          const RegionId body_r = ir.new_region({tile_iv}, std::move(loop_ops));
          const ValueId c_lo = ir.emit_i32(pre_ops, 0);
          const ValueId c_hi = ir.emit_i32(pre_ops, q - 1);
          pre_ops.push_back(ir.new_for({c_lo, c_hi}, {}, body_r));
        }
      }
      if (sm_ok) {
        if (plan_out) {
          plan_out->vectorized[li.v] = 1;
          ir.reset_overlay();
        } else {
          pre_ops.insert(pre_ops.end(), tail_ops.begin(), tail_ops.end());
          replacer.set(li.v, std::move(pre_ops));
        }
        ++n_loops;
        done = true;
      } else {
        keep_loop();
      }
    }
    if (!done) {
      vector<OpId> emitted;
      vector<ValueId> slot_value((size_t)loop.n_out);
      vector<Interleave> interleaves;
      DenseUniformMap uniform;
      if (!emit_range(trip, 0, 0, ValueId{}, emitted, emitted, slot_value,
                      interleaves, uniform)) {
        keep_loop();
        continue;
      }
      if (plan_out) {
        plan_out->vectorized[li.v] = 1;
        ir.reset_overlay();
      } else {
        for (int k = 0; k < loop.n_out; ++k) {
          const ValueId out = m.out(loop, k);
          const ValueId v = slot_value[(size_t)k];
          if (same_shape(ir.type(v), m.type(out))) {
            rm.set(out, v);
          } else {
            emitted.push_back(ir.add_op(OpKind::Reshape, 0, {v}, {out}));
          }
        }
        replacer.set(li.v, std::move(emitted));
      }
      ++n_loops;
    }
  }
  if (plan_out) return n_loops;
  return lp_apply_loop_rewrites(*ir.mut, fn_idx, replacer, rm, n_loops, stats);
}

LoopPlan plan_vectorizable_loops(const Module& m, uint32_t fn_idx,
                                 bool block_loops) {
  LoopPlan plan;
  PlanIr ir = PlanIr::readonly_ir(m);
  vectorize_loops_impl(ir, fn_idx, nullptr, block_loops, &plan);
  return plan;
}

int vectorize_loops(Module& m, uint32_t fn_idx, PassStats* stats,
                    bool block_loops) {
  PlanIr ir = PlanIr::mutable_ir(m);
  return vectorize_loops_impl(ir, fn_idx, stats, block_loops, nullptr);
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
    if (!lp_is_fwd_call(c) || (c.flags & kEffect) || !lp_is_f64_scalar(m, t))
      return OpId{};
    const KernelSite& s = m.sites[c.aux];
    if (!has_op_trait(s.opcode, op_trait::kMergeableAnyDensity) ||
        is_grouped_int_density(s.opcode) || s.udata || s.stateful ||
        DensityMode::of(s.variant).elementwise)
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
  vector<size_t> tail(m.types.size(), ~size_t{0});
  vector<uint32_t> tail_keys;
  for (RegionId r : I.regions) {
    for (uint32_t tk : tail_keys) tail[tk] = ~size_t{0};
    tail_keys.clear();
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::Add ||
          op.n_in != 2 || op.n_out != 1 || op_is_pinned(op))
        continue;
      const ValueId y = m.out(op, 0), x = m.in(op, 0);
      const OpId call = term(m.in(op, 1));
      if (!call.valid() || I.op_region[call.v] != r ||
          !lp_is_f64_scalar(m, y) || !lp_is_f64_scalar(m, x))
        continue;
      const size_t t_idx = x.v < tail.size() ? tail[x.v] : ~size_t{0};
      size_t ch;
      if (t_idx != ~size_t{0} && I.n_uses(x) == 1 &&
          same_call(chains[t_idx].calls[0], call) &&
          chains[t_idx].calls.size() < kMaxLanes) {
        ch = t_idx;
        tail[x.v] = ~size_t{0};
      } else {
        ch = chains.size();
        chains.push_back(Chain{r, x, {}, {}});
      }
      chains[ch].adds.push_back(oi);
      chains[ch].calls.push_back(call);
      if (tail[y.v] == ~size_t{0}) tail_keys.push_back(y.v);
      tail[y.v] = ch;
    }
  }
  vector<vector<OpId>> before(m.num_ops());  // a_n -> new ops
  vector<uint8_t> drop(m.num_ops(), 0);
  int n_chains = 0;
  for (const Chain& c : chains) {
    const size_t n = c.calls.size();
    if ((int64_t)n <= kPlainSumMax) continue;
    // Nothing between the first call and the last add may throw or have
    // an effect, except the chain's own calls.
    DenseBitSet own;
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
    auto vectorize_col = [&](auto&& self, const vector<ValueId>& col,
                             int depth) -> ValueId {
      bool equal = true, consts = true;
      vector<double> xs(n);
      for (size_t l = 0; l < n; ++l) {
        equal = equal && col[l] == col[0];
        consts = consts && const_scalar(m, I, col[l], &xs[l]);
      }
      if (equal) return col[0];
      const Elem elem = m.type(col[0]).elem;
      if (consts)
        return emit_const(m, emitted, lp_vec_type(n, elem), xs.data());
      if (depth < 16) {
        Op op0, opl;
        if (lp_def_op(m, I, col[0], &op0) && lp_is_elem_kind(op0.kind) &&
            lp_elem_op_vectorizable(op0, false, true) && op0.n_out == 1 &&
            op0.n_regions == 0 && len(m, col[0]) == 1) {
          bool same_op = true;
          for (size_t l = 1; same_op && l < n; ++l)
            same_op = lp_def_op(m, I, col[l], &opl) &&
                      lp_same_elem_meta(opl, op0) && opl.aux == op0.aux &&
                      opl.n_out == 1 && m.type(col[l]).elem == elem &&
                      len(m, col[l]) == 1;
          if (same_op) {
            const size_t mark = emitted.size();
            vector<ValueId> sub_ins;
            sub_ins.reserve((size_t)op0.n_in);
            bool ok_sub = true, any_vec = false;
            for (int j = 0; ok_sub && j < op0.n_in; ++j) {
              vector<ValueId> sub_col(n);
              for (size_t l = 0; l < n; ++l)
                sub_col[l] = m.in(m.op(I.def(col[l])), j);
              const ValueId sv = self(self, sub_col, depth + 1);
              ok_sub = sv.valid();
              if (ok_sub) {
                any_vec = any_vec || len(m, sv) != 1;
                sub_ins.push_back(sv);
              }
            }
            if (ok_sub && any_vec) {
              const bool bcast_ok = op0.kind == OpKind::Binary ||
                                    op0.kind == OpKind::Cmp ||
                                    op0.kind == OpKind::Select;
              uint8_t sv_flags = 0;
              for (ValueId& v : sub_ins) {
                if (!bcast_ok)
                  v = lp_emit_broadcast_if(m, emitted, v, n, lp_sflags(m, v));
                sv_flags |= lp_sflags(m, v);
              }
              return lp_emit_val_op(m, emitted, op0.kind, op0.sub, sub_ins,
                                    lp_vec_type(n, elem, sv_flags), op0.aux,
                                    op0.law, op0.flags);
            }
            if (ok_sub) return col[0];
            emitted.resize(mark);
          }
        }
      }
      if (elem != Elem::F64) return ValueId{};
      uint8_t sv = 0;
      for (ValueId x : col) sv |= lp_sflags(m, x);
      return lp_emit_val_op(m, emitted, OpKind::Concat, 0, col,
                            lp_vec_type(n, Elem::F64, sv));
    };
    for (int k = 0; k < first.n_in; ++k) {
      vector<ValueId> col(n);
      for (size_t l = 0; l < n; ++l) col[l] = m.in(m.op(c.calls[l]), k);
      const ValueId v = vectorize_col(vectorize_col, col, 0);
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
    const ValueId lp = lp_emit_kernel_call(
        m, emitted, std::move(s), (uint16_t)KernelCall::Forward, ins,
        lp_scalar_type(Elem::F64, flags), 0, s.may_throw ? kMayThrow : 0);
    const OpId last = c.adds.back();
    const Op last_op = m.op(last);
    m.operands[last_op.first_in] = c.head;
    m.operands[last_op.first_in + 1] = lp;
    for (OpId call : c.calls) drop[call.v] = 1;
    for (size_t k = 0; k + 1 < n; ++k) drop[c.adds[k].v] = 1;
    lp_set_at(before, last.v, std::move(emitted));
    ++n_chains;
  }
  if (!n_chains) return 0;
  splice_before_in_regions(m, fn_idx, before, &drop);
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

int distinct_data_operands(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx);
  int done = 0;
  auto walk = [&](auto&& self, RegionId r) -> void {
    vector<OpId> ops;
    ops.reserve(m.region(r).ops.size());
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      ops.push_back(oi);
      if (op.kind != OpKind::Binary || op.n_in != 2 || op.n_out != 1 ||
          !is_costly_binary_op((BinaryOp)op.sub))
        continue;
      const ValueId y = m.out(op, 0);
      const Type yt = m.type(y);
      if (yt.elem != Elem::F64 || yt.rank != 1) continue;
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
      vector<std::pair<uint64_t, int64_t>> tagged((size_t)n);
      for (int64_t e = 0; e < n; ++e) tagged[(size_t)e] = {bits_of(cv[e]), e};
      std::sort(tagged.begin(), tagged.end());
      vector<int64_t> first_pos;
      vector<int32_t> slot_of((size_t)n);
      for (size_t i = 0; i < (size_t)n; ++i) {
        if (i == 0 || tagged[i].first != tagged[i - 1].first)
          first_pos.push_back(tagged[i].second);
        slot_of[(size_t)tagged[i].second] = (int32_t)(first_pos.size() - 1);
      }
      const int64_t d = (int64_t)first_pos.size();
      if (d * kDistinctDataShare > n) continue;
      // Remap slot IDs to first-seen order so IR matches original behavior.
      vector<int64_t> sorted_first = first_pos;
      std::sort(sorted_first.begin(), sorted_first.end());
      vector<int32_t> remap_slot((size_t)d);
      vector<double> uniq((size_t)d);
      for (int64_t s = 0; s < d; ++s) {
        const auto it = std::lower_bound(
            sorted_first.begin(), sorted_first.end(), first_pos[(size_t)s]);
        remap_slot[(size_t)s] = (int32_t)(it - sorted_first.begin());
        uniq[(size_t)s] = cv[sorted_first[(size_t)s]];
      }
      vector<double> idx((size_t)n);
      for (int64_t e = 0; e < n; ++e)
        idx[(size_t)e] = remap_slot[(size_t)slot_of[(size_t)e]];
      const ValueId u =
          add_value(m, lp_vec_type(d, Elem::F64, m.type(c).flags));
      const OpId uc = const_op_for(m, u, uniq.data());
      const ValueId s = add_value(m, lp_vec_type(d, Elem::F64, yt.flags));
      vector<ValueId> ins = ins_of(m, op);
      ins[(size_t)c_at] = u;
      const OpId small = lp_add_op(m, OpKind::Binary, op.sub, ins, {s}, op.aux,
                                   op.law, op.flags);
      const auto ic = new_const(m, lp_vec_type(n, Elem::I32), idx.data());
      // The op itself becomes the Gather, so that its output keeps its id.
      Op g = op;
      g.kind = OpKind::Gather;
      g.sub = g.law = g.flags = 0;
      g.aux = 0;
      m.replace_op(oi, g);
      set_ins(m, oi, {s, ic.second});
      ops.insert(ops.end() - 1, {uc, small, ic.first});
      ++done;
    }
    m.region(r).ops = std::move(ops);
  };
  walk(walk, m.functions[fn_idx].body);
  return done;
}
void clone_region(Module& m, RegionId src, RegionId dst, DenseValueMap& vmap);

// Fixed-width tile size for strip-mining eligible runtime-trip For loops.
// Must be a power of 2 >= kUnaryKernelMinLen and >= kPairwiseBlock.
constexpr int64_t kRuntimeStripTile = 64;
static_assert((kRuntimeStripTile & (kRuntimeStripTile - 1)) == 0 &&
              kRuntimeStripTile >= 8);

// Strip-mine eligible dependency-free runtime-trip For(k = lo..hi) loops into
// a fixed-width B-lane vectorized tile loop plus scalar epilogue, guarded by
// overflow-free int32 and container bounds checks. Static-bound For loops are
// left completely untouched.
int stripmine_runtime_loops(Module& m, uint32_t fn_idx, PassStats* stats,
                            bool block_loops) {
  (void)block_loops;
  const bool kernels = m.functions[fn_idx].role != FunctionRole::Callback;
  const bool allow_target_add =
      m.functions[fn_idx].role == FunctionRole::LogProb;
  const FnInfo I = analyze(m, fn_idx);
  const int64_t B = kRuntimeStripTile;
  OpReplacer replacer(m.num_ops());
  Remap rm;
  int n_loops = 0;

  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For || loop.n_regions != 1 ||
        loop.n_in != 2 + loop.n_out ||
        (loop.law & (kForReverse | kForBlock | kForChunkReduce)) ||
        op_tree_has_dyn(m, loop, I.region_has_dyn))
      continue;
    // Never touch static-bound loops (handled by vectorize_loops).
    int64_t static_lo = 0, static_hi = 0;
    if (for_bounds(m, I, loop, &static_lo, &static_hi)) continue;
    const ValueId lo = m.in(loop, 0), hi = m.in(loop, 1);
    if (m.type(lo).elem != Elem::I32 || m.type(hi).elem != Elem::I32 ||
        len(m, lo) != 1 || len(m, hi) != 1)
      continue;

    RegionId body_r{};
    OpId yield_op{};
    Op y0{};
    if (!lp_match_for_body(m, loop, 0, false, &body_r, &yield_op, &y0, 2))
      continue;
    const vector<OpId> body_ops = m.region(body_r).ops;
    const vector<ValueId> body_args = m.region(body_r).args;
    const ValueId iv = body_args[0];

    // Skip loops containing nested control flow or side effects; require no
    // value defined inside the loop to escape outside it.
    bool escapes = false;
    bool has_target_add = false;
    for (OpId oi : body_ops) {
      if (oi == yield_op) continue;
      const Op op = m.op(oi);
      if (op.n_regions > 0 || op.kind == OpKind::Reject ||
          op.kind == OpKind::CheckIndex || lp_is_loop_effect_op(op) ||
          (op.kind == OpKind::CallKernel && stateful_kernel(m, op))) {
        escapes = true;
        break;
      }
      if (op.kind == OpKind::TargetAdd) has_target_add = true;
    }
    if (escapes || lp_body_escapes(m, I, body_r, body_ops, iv)) continue;
    if (loop.n_out == 0 && (!allow_target_add || !has_target_add)) continue;

    auto outside = [&](ValueId v) {
      const OpId d = I.def(v);
      return !d.valid() || !I.within(I.op_region[d.v], body_r);
    };

    // Classify carried slots as scalar F64 associative Sum reductions.
    // Product reductions are declined: computing tile products independently
    // of the incoming accumulator can overflow even when the sequential
    // product stays finite.
    struct RedSlot {
      OpId op_id;
      ValueId lane;
      uint8_t law;
    };
    vector<RedSlot> reds((size_t)loop.n_out);
    DenseBitSet red_ops;
    DenseBitSet acc_vals;
    bool reds_ok = true;
    for (int k = 0; k < loop.n_out && reds_ok; ++k) {
      const ValueId acc = body_args[(size_t)k + 1];
      const ValueId init_v = m.in(loop, k + 2);
      OpId rop_id{};
      ValueId lane{};
      if (!lp_is_f64_scalar(m, acc) || !lp_is_f64_scalar(m, init_v) ||
          !lp_match_sum_acc(m, I, body_r, m.in(y0, k), acc, false, &rop_id,
                            &lane) ||
          outside(lane)) {
        reds_ok = false;
        break;
      }
      reds[(size_t)k] = {rop_id, lane, m.op(rop_id).law};
      red_ops.insert(rop_id.v);
      acc_vals.insert(acc.v);
    }
    if (!reds_ok) continue;

    // Match stride-1 affine index expressions: iv, iv + b, b + iv, iv - c
    // where b / c are loop-invariant scalar i32 values.
    struct AffineBase {
      bool is_const = true;
      int64_t c = 0;
      ValueId v{};
    };
    auto match_affine_iv = [&](ValueId idx, AffineBase* out) -> bool {
      if (!lp_is_i32_scalar(m, idx)) return false;
      if (idx == iv) return (*out = {true, 0, ValueId{}}), true;
      const OpId d = lp_def_in(I, idx, body_r);
      if (!d.valid()) return false;
      const Op op = m.op(d);
      if (op.kind != OpKind::Binary || op.n_in != 2 || op.n_out != 1)
        return false;
      const BinaryOp bo = (BinaryOp)op.sub;
      const ValueId a = m.in(op, 0), b = m.in(op, 1);
      if (bo == BinaryOp::IAdd &&
          ((a == iv && outside(b)) || (b == iv && outside(a)))) {
        const ValueId other = (a == iv) ? b : a;
        if (!lp_is_i32_scalar(m, other)) return false;
        const double* p = const_data(m, I, other);
        *out = p ? AffineBase{true, (int64_t)p[0], ValueId{}}
                 : AffineBase{false, 0, other};
        return true;
      }
      if (bo == BinaryOp::ISub && a == iv && outside(b) &&
          lp_is_i32_scalar(m, b)) {
        if (const double* p = const_data(m, I, b);
            p && (int64_t)p[0] != INT32_MIN)
          return (*out = {true, -(int64_t)p[0], ValueId{}}), true;
      }
      return false;
    };

    // Pass 1: validate all Extracts and collect pure affine index ops.
    DenseBitSet index_only_ops;
    struct ExtractInfo {
      ValueId container;
      AffineBase base;
      int64_t clen = 0;
      bool valid = false;
    };
    vector<ExtractInfo> extracts;
    vector<uint32_t> extract_ids;
    bool any_extract = false;
    auto check_extract = [&](OpId oi) -> bool {
      if (oi == yield_op || red_ops.count(oi.v)) return true;
      const Op op = m.op(oi);
      if (op.kind != OpKind::Extract) return true;
      if (op.n_in != 2 || op.n_out != 1) return false;
      const ValueId cont = m.in(op, 0), idx = m.in(op, 1), out0 = m.out(op, 0);
      const Type ct = m.type(cont);
      AffineBase ab;
      if (!outside(cont) || ct.elem != Elem::F64 || ct.rank != 1 ||
          ct.size() < B || ct.size() > INT32_MAX ||
          !lp_is_f64_scalar(m, out0) || !match_affine_iv(idx, &ab))
        return false;
      if (ab.is_const) {
        const int64_t hi_cap = (ct.size() - 1) - ab.c;
        if (ab.c > ct.size() - B || ab.c <= INT32_MIN || hi_cap < 0 ||
            hi_cap > INT32_MAX)
          return false;
      }
      if (oi.v >= extracts.size()) extracts.resize(oi.v + 1);
      if (!extracts[oi.v].valid) extract_ids.push_back(oi.v);
      extracts[oi.v] = {cont, ab, ct.size(), true};
      any_extract = true;
      if (idx != iv) {
        if (const OpId id = lp_def_in(I, idx, body_r); id.valid()) {
          for (const auto& u : I.users[idx.v])
            if (m.op(u.first).kind != OpKind::Extract || u.second != 1)
              return false;
          index_only_ops.insert(id.v);
        }
      }
      return true;
    };
    bool body_ok = true;
    for (OpId oi : body_ops)
      if (!(body_ok = check_extract(oi))) break;
    if (!body_ok || !any_extract) continue;

    // Pass 2: validate all remaining body ops.
    int non_extract_throwers = 0;
    bool has_density_kernel = false;
    auto check_stmt = [&](OpId oi) -> bool {
      if (oi == yield_op || red_ops.count(oi.v) ||
          (oi.v < extracts.size() && extracts[oi.v].valid) ||
          index_only_ops.count(oi.v))
        return true;
      const Op op = m.op(oi);
      if (op.kind == OpKind::TargetAdd) return loop.n_out == 0 && op.n_in == 1;
      if (op.kind == OpKind::CallKernel) {
        if (!kernels || op.n_out != 1 || !lp_is_f64_scalar(m, m.out(op, 0)))
          return false;
        const KernelSite& site = m.sites[op.aux];
        if (!lp_is_plain_density(site, site.opcode, site.variant, false) ||
            site.udata != nullptr)
          return false;
        for (int k = 0; k < op.n_in; ++k)
          if (!f64(m, m.in(op, k))) return false;
        non_extract_throwers += (op.flags & kMayThrow) != 0;
        has_density_kernel = true;
        return true;
      }
      if (lp_is_elem_kind(op.kind) && op.kind != OpKind::Cmp &&
          op.kind != OpKind::Select) {
        if (op.n_out != 1 || !lp_is_f64_scalar(m, m.out(op, 0)) ||
            !lp_elem_op_vectorizable(op, true, true))
          return false;
        non_extract_throwers += (op.flags & kMayThrow) != 0;
        return true;
      }
      return false;
    };
    for (OpId oi : body_ops)
      if (!(body_ok = check_stmt(oi))) break;
    // Empirical gate: only strip-mine runtime loops containing a mergeable
    // density kernel (1.11x-3.16x faster on normal/gamma/student_t at N=2000).
    // Pure elementwise Sum loops stay on their zero-buffer scalar loop, which
    // beats Gather+Reduce temp buffers on ARM64 NEON.
    if (!body_ok || !has_density_kernel || non_extract_throwers > 1) continue;
    for (OpId oi : body_ops) {
      if (oi == yield_op || red_ops.count(oi.v) || index_only_ops.count(oi.v))
        continue;
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        if (acc_vals.count(v.v) ||
            (v == iv && !(op.kind == OpKind::Extract && k == 1))) {
          body_ok = false;
          break;
        }
      }
      if (!body_ok) break;
    }
    if (!body_ok) continue;

    // Rollback snapshot if emitting any op fails (e.g. rebind returns false).
    const ModuleSnapshot snap(m);

    vector<OpId> pre_ops;
    auto mk_i32 = [&](int64_t val) { return lp_emit_i32(m, pre_ops, val); };
    const ValueId c0_i = mk_i32(0);
    const ValueId c1_i = mk_i32(1);
    const ValueId c_b = mk_i32(B);
    const ValueId c_bm1 = mk_i32(B - 1);

    ValueId can_tile{};
    auto cmp_and = [&](CmpOp op, ValueId a, ValueId b) {
      const ValueId c = lp_emit_cmp_i32(m, pre_ops, op, a, b, Elem::I1);
      can_tile = can_tile.valid()
                     ? lp_emit_val_op(m, pre_ops, OpKind::Binary,
                                      (uint16_t)BinaryOp::And, {can_tile, c},
                                      Type::scalar(Elem::I1))
                     : c;
    };
    // lo >= 0 && lo <= hi && hi >= (B - 1) && lo <= hi - (B - 1)
    const ValueId hi_m_bm1 =
        lp_emit_bin_i32(m, pre_ops, BinaryOp::ISub, hi, c_bm1);
    cmp_and(CmpOp::Ge, lo, c0_i);
    cmp_and(CmpOp::Le, lo, hi);
    cmp_and(CmpOp::Ge, hi, c_bm1);
    cmp_and(CmpOp::Le, lo, hi_m_bm1);

    // Prove every Gather(kGatherRun) inside the tiled loop is strictly in
    // bounds with zero int32 overflow (deduplicated per unique base/len).
    struct BaseKey {
      uint32_t tag;  // container id for Gather cache, container len for guards
      bool is_const;
      int64_t c;
      uint32_t v;
      bool operator==(const BaseKey& o) const {
        return tag == o.tag && is_const == o.is_const && c == o.c && v == o.v;
      }
    };
    vector<BaseKey> guarded;
    for (uint32_t eoi : extract_ids) {
      const auto& ex = extracts[eoi];
      const BaseKey gk{(uint32_t)ex.clen, ex.base.is_const, ex.base.c,
                       ex.base.v.v};
      if (std::find(guarded.begin(), guarded.end(), gk) != guarded.end())
        continue;
      guarded.push_back(gk);
      if (ex.base.is_const) {
        if (ex.base.c < 0) cmp_and(CmpOp::Ge, lo, mk_i32(-ex.base.c));
        cmp_and(CmpOp::Le, hi, mk_i32((ex.clen - 1) - ex.base.c));
      } else {
        const ValueId bv = ex.base.v;
        const ValueId hi_cap = lp_emit_bin_i32(m, pre_ops, BinaryOp::ISub,
                                               mk_i32(ex.clen - 1), bv);
        cmp_and(CmpOp::Ge, bv, c0_i);
        cmp_and(CmpOp::Le, bv, mk_i32(ex.clen - B));
        cmp_and(CmpOp::Le, hi, hi_cap);
      }
    }

    // Build `then` region: tiled B-lane For(t = 0..q) + overflow-free epilogue.
    vector<OpId> then_ops;
    // span_m_b = (hi - (B - 1)) - lo, guaranteed in [0, INT32_MAX - (B - 1)].
    const ValueId span_m_b =
        lp_emit_bin_i32(m, then_ops, BinaryOp::ISub, hi_m_bm1, lo);
    const ValueId q_val =
        lp_emit_bin_i32(m, then_ops, BinaryOp::IDiv, span_m_b, c_b);

    // Tile loop body (t = 0 .. q inclusive).
    const ValueId tile_iv = add_value(m, Type::scalar(Elem::I32));
    vector<ValueId> tile_body_args = {tile_iv};
    vector<ValueId> tile_inits;
    vector<ValueId> tile_outs = lp_new_outs_like(m, loop);
    for (int k = 0; k < loop.n_out; ++k) {
      const ValueId init_v = m.in(loop, k + 2);
      tile_body_args.push_back(
          add_value(m, lp_scalar_type(Elem::F64, lp_sflags(m, init_v))));
      tile_inits.push_back(init_v);
    }
    vector<OpId> tile_ops;
    const ValueId t_off =
        lp_emit_bin_i32(m, tile_ops, BinaryOp::IMul, tile_iv, c_b);
    const ValueId k0 = lp_emit_bin_i32(m, tile_ops, BinaryOp::IAdd, lo, t_off);

    // Cache Gather(kGatherRun) per (container, base) and scalar broadcasts.
    vector<std::pair<BaseKey, ValueId>> gather_cache;
    DenseValueMap vec;
    DenseValueMap spread;
    ValueId zero_index{};
    auto lane_type = [&](Elem e, uint8_t flags) {
      return lp_vec_type(B, e, (uint8_t)(flags & kStaticVar));
    };
    auto operand = [&](ValueId v, ValueId* out, bool lane_op) -> bool {
      if (const ValueId vv = vec.get(v.v); vv.valid()) {
        *out = vv;
        return true;
      }
      if (!outside(v) || len(m, v) != 1) return false;
      *out = (lane_op && I.act(v))
                 ? lp_emit_spread_scalar(
                       m, pre_ops, tile_ops, spread, zero_index, v, B,
                       lane_type(m.type(v).elem, m.type(v).flags), false)
                 : v;
      return true;
    };

    auto emit_stmt = [&](OpId oi) -> bool {
      if (oi == yield_op || red_ops.count(oi.v) || index_only_ops.count(oi.v))
        return true;
      const Op op = m.op(oi);
      if (op.kind == OpKind::Extract) {
        const ExtractInfo& ex = extracts[oi.v];
        ValueId& g = lp_assoc_slot(
            gather_cache,
            BaseKey{ex.container.v, ex.base.is_const, ex.base.c, ex.base.v.v});
        if (!g.valid()) {
          ValueId start = k0;
          if (!ex.base.is_const || ex.base.c != 0)
            start = lp_emit_bin_i32(
                m, tile_ops, BinaryOp::IAdd, k0,
                ex.base.is_const ? mk_i32(ex.base.c) : ex.base.v);
          // Proven in-bounds by `can_tile`; clear kMayThrow.
          g = lp_emit_val_op(m, tile_ops, OpKind::Gather, 0,
                             {ex.container, start},
                             lane_type(Elem::F64, m.type(ex.container).flags),
                             0, kGatherRun, 0);
        }
        vec[m.out(op, 0).v] = g;
        return true;
      }
      if (op.kind == OpKind::TargetAdd) {
        ValueId v;
        if (!operand(m.in(op, 0), &v, false) || len(m, v) != B) return false;
        tile_ops.push_back(
            lp_add_op(m, OpKind::TargetAdd, 0, {v}, {}, 0, op.law));
        return true;
      }
      if (op.kind == OpKind::CallKernel) {
        const KernelSite orig_site = m.sites[op.aux];
        vector<ValueId> ins;
        vector<int64_t> lens;
        bool any_lane = false;
        for (int k = 0; k < op.n_in; ++k) {
          ValueId v;
          if (!operand(m.in(op, k), &v, false)) return false;
          any_lane = any_lane || len(m, v) != 1;
          ins.push_back(v);
          lens.push_back(len(m, v));
        }
        KernelSite s;
        const uint8_t ev =
            (uint8_t)(orig_site.variant | DensityMode::kElementwiseBit);
        if (!any_lane || !rebind(orig_site, orig_site.opcode, ev, lens, B, &s))
          return false;
        vec[m.out(op, 0).v] = lp_emit_kernel_call(
            m, tile_ops, std::move(s), op.sub, ins,
            lane_type(Elem::F64, m.type(m.out(op, 0)).flags), op.law, op.flags);
        return true;
      }
      // Unary / Binary / Ternary / Cast
      const ValueId out0 = m.out(op, 0);
      const bool keep_unspread = lp_is_unspread_arith(op, kernels, B);
      const uint8_t flags =
          keep_unspread ? (uint8_t)(op.flags & ~kMayThrow) : op.flags;
      const ValueId v = lp_emit_elem_op(
          m, tile_ops, op, lane_type(m.type(out0).elem, m.type(out0).flags),
          !keep_unspread, flags, operand, [&](ValueId u) {
            return len(m, u) != 1 && (keep_unspread || !spread.count(u.v));
          });
      if (!v.valid()) return false;
      vec[out0.v] = v;
      return true;
    };
    bool emit_ok = true;
    for (OpId oi : body_ops)
      if (!(emit_ok = emit_stmt(oi))) break;

    vector<ValueId> tile_yields;
    for (int k = 0; k < loop.n_out && emit_ok; ++k) {
      const RedSlot& rs = reds[(size_t)k];
      const ValueId lane_v = vec.get(rs.lane.v);
      if (!lane_v.valid() || len(m, lane_v) != B) {
        emit_ok = false;
        break;
      }
      // Reassociates acc + sum(tile), matching the associative-sum contract
      // used by static density merging (merge_density_chains) in this file.
      const ValueId tile_red = lp_emit_val_op(
          m, tile_ops, OpKind::Reduce, (uint16_t)ReduceOp::Sum, {lane_v},
          lp_scalar_type(Elem::F64, lp_sflags(m, lane_v)), 0,
          (uint8_t)SumGrouping::Pairwise, 0);
      const ValueId next_acc = lp_emit_val_op(
          m, tile_ops, OpKind::Binary, (uint16_t)BinaryOp::Add,
          {tile_body_args[(size_t)k + 1], tile_red},
          lp_scalar_type(Elem::F64, lp_sflags(m, m.out(loop, k))), 0, rs.law);
      tile_yields.push_back(next_acc);
    }

    if (!emit_ok) {
      snap.restore();
      continue;
    }

    tile_ops.push_back(lp_add_op(m, OpKind::Yield, 0, tile_yields, {}));
    const RegionId tile_r =
        lp_new_region(m, std::move(tile_body_args), std::move(tile_ops));
    vector<ValueId> tile_for_ins = {c0_i, q_val};
    tile_for_ins.insert(tile_for_ins.end(), tile_inits.begin(),
                        tile_inits.end());
    then_ops.push_back(lp_new_for(m, tile_for_ins, tile_outs, tile_r));

    // Overflow-free epilogue:
    //   done_last = lo + q * B + (B - 1)   (<= hi <= INT32_MAX)
    //   if (done_last < hi) run scalar For(done_last + 1 .. hi, tile_outs)
    const ValueId qb = lp_emit_bin_i32(m, then_ops, BinaryOp::IMul, q_val, c_b);
    const ValueId rem_base =
        lp_emit_bin_i32(m, then_ops, BinaryOp::IAdd, lo, qb);
    const ValueId done_last =
        lp_emit_bin_i32(m, then_ops, BinaryOp::IAdd, rem_base, c_bm1);
    const ValueId has_rem =
        lp_emit_cmp_i32(m, then_ops, CmpOp::Lt, done_last, hi);

    auto emit_cloned_for = [&](ValueId lo_v, ValueId hi_v,
                               const vector<ValueId>& inits,
                               const vector<ValueId>& outs, uint8_t law) {
      DenseValueMap vmap;
      const RegionId r = lp_new_region(m);
      clone_region(m, body_r, r, vmap);
      vector<ValueId> ins = {lo_v, hi_v};
      ins.insert(ins.end(), inits.begin(), inits.end());
      return lp_new_for(m, ins, outs, r, law, loop.flags);
    };

    // Epilogue `then`: scalar For(rem_lo..hi) carrying tile_outs.
    vector<OpId> epi_then_ops;
    const ValueId rem_lo =
        lp_emit_bin_i32(m, epi_then_ops, BinaryOp::IAdd, done_last, c1_i);
    const vector<ValueId> epi_for_outs = lp_new_outs_like(m, loop);
    const vector<ValueId> epi_if_outs = lp_new_outs_like(m, loop);
    epi_then_ops.push_back(
        emit_cloned_for(rem_lo, hi, tile_outs, epi_for_outs, 0));
    const RegionId epi_then_r =
        lp_new_yield_region(m, std::move(epi_then_ops), epi_for_outs);
    lp_new_yield_region(m, {}, tile_outs);
    const OpId epi_if = lp_add_op(m, OpKind::If, 0, {has_rem}, epi_if_outs);
    m.set_op_region(epi_if, epi_then_r, 2);
    then_ops.push_back(epi_if);
    const RegionId then_r =
        lp_new_yield_region(m, std::move(then_ops), epi_if_outs);
    // Outer `else`: cloned original scalar For(lo..hi) untouched.
    const RegionId else_r = lp_new_region(m);
    const vector<ValueId> else_for_outs = lp_new_outs_like(m, loop);
    const vector<ValueId> outer_if_outs = lp_new_outs_like(m, loop);
    const OpId else_for =
        emit_cloned_for(lo, hi, tile_inits, else_for_outs, loop.law);
    m.region(else_r).ops = {else_for,
                            lp_add_op(m, OpKind::Yield, 0, else_for_outs, {})};

    const OpId outer_if =
        lp_add_op(m, OpKind::If, 0, {can_tile}, outer_if_outs);
    m.set_op_region(outer_if, then_r, 2);
    pre_ops.push_back(outer_if);

    for (int k = 0; k < loop.n_out; ++k)
      rm.set(m.out(loop, k), outer_if_outs[(size_t)k]);
    replacer.set(li.v, std::move(pre_ops));
    ++n_loops;
  }

  return lp_apply_loop_rewrites(m, fn_idx, replacer, rm, n_loops, stats);
}

// Folds a runtime-bound, dependency-free carried scalar F64 Sum loop whose sole
// consumer is a TargetAdd (either directly or through an empty-guard If with a
// +0.0 else branch) into a forward n_out == 0 loop emitting TargetAdd(lane) per
// trip, provided the rewritten body is accepted by plan_block_loop. Static
// loops and loops containing CallKernel (handled by stripmine_runtime_loops)
// are left untouched.
//
// Keeping kForChunkReduce unset here preserves exact sequential order when
// pass_vectorize_for_interp runs standalone; finish_program / build_reverse_ad
// jointly promote eligible LogProb/FwdBwd loops to kForBlock | kForChunkReduce
// for zero-buffer in-register SIMD chunk reduction.
int fold_runtime_sum_to_target(Module& m, uint32_t fn_idx, bool block_loops) {
  if (!block_loops || m.functions[fn_idx].role != FunctionRole::LogProb)
    return 0;
  const FnInfo I = analyze(m, fn_idx);

  const auto is_pos_zero = [&](ValueId v) -> bool {
    const double* p = const_data(m, I, v);
    return p != nullptr && *p == 0.0 && !std::signbit(*p);
  };
  const auto body_eligible = [&](OpId li, RegionId body_r, OpId* out_add_op,
                                 ValueId* out_lane) -> bool {
    const Op loop = m.op(li);
    if (op_tree_has_dyn(m, loop, I.region_has_dyn) ||
        !lp_match_for_body(m, loop,
                           kForReverse | kLoopPushTrip | kForBlock |
                               kForChunkReduce | kForRowPanel,
                           true, nullptr, nullptr, nullptr, 2) ||
        loop.n_out != 1)
      return false;
    // Leave static-bound loops completely untouched.
    int64_t static_lo = 0, static_hi = 0;
    if (for_bounds(m, I, loop, &static_lo, &static_hi)) return false;
    if (!is_pos_zero(m.in(loop, 2)) || loop.region_id(0) != body_r)
      return false;
    const Region& body = m.region(body_r);
    const OpId yield_op = body.ops.back();
    const Op y0 = m.op(yield_op);
    const ValueId acc = body.args[1];
    if (!lp_is_f64_scalar(m, acc) || !lp_is_f64_scalar(m, m.out(loop, 0)))
      return false;
    const ValueId y_in = m.in(y0, 0);
    if (!lp_match_sum_acc(m, I, body_r, y_in, acc, true, out_add_op,
                          out_lane) ||
        I.users[y_in.v].size() != 1 || I.users[y_in.v][0].first != yield_op)
      return false;
    const OpId rop_id = *out_add_op;

    bool ok = true;
    walk_region(m, body_r, [&](OpId oi, RegionId) {
      if (!ok || oi == yield_op || oi == rop_id) return;
      const Op op = m.op(oi);
      if (is_loop(op.kind) || op.kind == OpKind::TargetAdd ||
          op.kind == OpKind::CallKernel || lp_is_loop_effect_op(op))
        return void(ok = false);
      for (int k = 0; k < op.n_out && ok; ++k) {
        const ValueId ov = m.out(op, k);
        ok = len(m, ov) == 1 &&
             std::all_of(I.users[ov.v].begin(), I.users[ov.v].end(),
                         [&](const auto& u) {
                           return I.within(I.op_region[u.first.v], body_r);
                         });
      }
    });
    return ok;
  };

  const RegionId fn_body = m.functions[fn_idx].body;
  auto op_may_write_target = [&](OpId root) -> bool {
    const Op& ro = m.op(root);
    auto is_writer = [](const Op& op) {
      return op.kind == OpKind::TargetAdd || op.kind == OpKind::CallKernel ||
             op.kind == OpKind::CustomVjp;
    };
    if (is_writer(ro)) return true;
    bool hit = false;
    for (int k = 0; !hit && k < ro.n_regions; ++k)
      walk_region(m, ro.region_id(k),
                  [&](OpId oi, RegionId) { hit |= is_writer(m.op(oi)); });
    return hit;
  };

  int n_folded = 0;
  // Only fold at top level of fn_body while target is provably still 0.0:
  // folding into per-trip TargetAdd when target already holds a contribution
  // can overflow where a local accumulator stays finite (e.g. target = 1e308
  // plus a loop over [1e308, -1e308]).
  {
    const RegionId r = fn_body;
    vector<OpId> ops = m.region(r).ops;
    bool changed = false;
    bool prior_target_write = false;
    std::vector<uint8_t> drop(ops.size(), 0);
    auto match_candidate = [&](size_t i, OpId* loop_oi, bool* via_if,
                               RegionId* if_then, OpId* ta_oi, size_t* ta_pos,
                               OpId* red_op, ValueId* lane) -> bool {
      const Op prod = m.op(ops[i]);
      if (prod.n_out != 1) return false;
      const ValueId prod_out = m.out(prod, 0);
      if (I.users[prod_out.v].size() != 1) return false;
      *ta_oi = I.users[prod_out.v][0].first;
      const Op ta = m.op(*ta_oi);
      if (ta.kind != OpKind::TargetAdd || ta.n_in != 1 || ta.n_out != 0 ||
          (ta.flags & ~(kEffect | kNoAdjoint)))
        return false;
      *ta_pos = ops.size();
      for (size_t j = i + 1; j < ops.size(); ++j) {
        if (ops[j] == *ta_oi) {
          *ta_pos = j;
          break;
        }
        if (m.op(ops[j]).kind != OpKind::Const) return false;
      }
      if (*ta_pos == ops.size()) return false;
      if (prod.kind == OpKind::For) {
        *loop_oi = ops[i];
      } else if (prod.kind == OpKind::If && prod.n_regions == 2 &&
                 prod.n_in == 1) {
        *via_if = true;
        *if_then = prod.region_id(0);
        const Region& th = m.region(*if_then);
        const Region& el = m.region(prod.region_id(1));
        if (th.ops.empty() || el.ops.empty()) return false;
        const Op th_y = m.op(th.ops.back()), el_y = m.op(el.ops.back());
        if (th_y.kind != OpKind::Yield || th_y.n_in != 1 ||
            el_y.kind != OpKind::Yield || el_y.n_in != 1 ||
            !is_pos_zero(m.in(el_y, 0)))
          return false;
        for (size_t k = 0; k + 1 < el.ops.size(); ++k)
          if (m.op(el.ops[k]).kind != OpKind::Const) return false;
        const ValueId th_v = m.in(th_y, 0);
        const OpId th_def = lp_def_in(I, th_v, *if_then);
        if (!th_def.valid() || m.op(th_def).kind != OpKind::For ||
            I.users[th_v.v].size() != 1)
          return false;
        for (size_t k = 0; k + 1 < th.ops.size(); ++k)
          if (th.ops[k] != th_def && op_may_write_target(th.ops[k]))
            return false;
        *loop_oi = th_def;
      } else {
        return false;
      }
      return body_eligible(*loop_oi, m.op(*loop_oi).region_id(0), red_op, lane);
    };
    for (size_t i = 0; i < ops.size(); ++i) {
      if (drop[i]) continue;
      if (prior_target_write) break;
      OpId loop_oi{}, ta_oi{}, red_op{};
      ValueId lane{};
      RegionId if_then{};
      size_t ta_pos = ops.size();
      bool via_if = false;
      if (!match_candidate(i, &loop_oi, &via_if, &if_then, &ta_oi, &ta_pos,
                           &red_op, &lane)) {
        if (op_may_write_target(ops[i])) prior_target_write = true;
        continue;
      }
      const Op prod = m.op(ops[i]), ta = m.op(ta_oi);
      const Op old_loop = m.op(loop_oi);
      const RegionId old_body_r = old_loop.region_id(0);

      // Snapshot sizes so we can roll back if plan_block_loop declines.
      const ModuleSnapshot snap(m);
      const Region& old_body = m.region(old_body_r);
      vector<ValueId> new_body_args = {old_body.args[0]};
      vector<OpId> new_body_ops;
      new_body_ops.reserve(old_body.ops.size());
      const OpId old_yield = old_body.ops.back();
      for (OpId oi : old_body.ops)
        if (oi != red_op && oi != old_yield) new_body_ops.push_back(oi);
      const uint8_t ta_flags = (uint8_t)(kEffect | (ta.flags & kNoAdjoint));
      new_body_ops.push_back(
          lp_add_op(m, OpKind::TargetAdd, 0, {lane}, {}, 0, 0, ta_flags));
      const RegionId new_body_r =
          lp_new_yield_region(m, std::move(new_body_ops), {});
      m.region(new_body_r).args = std::move(new_body_args);

      if (!block_simd_eligible(m, m.functions[fn_idx], new_body_r.v)) {
        snap.restore();
        if (op_may_write_target(ops[i])) prior_target_write = true;
        continue;
      }

      const OpId new_for =
          lp_new_for(m, {m.in(old_loop, 0), m.in(old_loop, 1)}, {}, new_body_r,
                     old_loop.law, old_loop.flags);
      if (!via_if) {
        ops[i] = new_for;
      } else {
        vector<OpId> new_th_ops;
        const auto& th_ops = m.region(if_then).ops;
        for (size_t k = 0; k + 1 < th_ops.size(); ++k)
          new_th_ops.push_back(th_ops[k] == loop_oi ? new_for : th_ops[k]);
        const RegionId new_th =
            lp_new_yield_region(m, std::move(new_th_ops), {});
        lp_new_yield_region(m, {}, {});
        const OpId new_if = lp_add_op(m, OpKind::If, 0, {m.in(prod, 0)}, {}, 0,
                                      prod.law, prod.flags);
        m.set_op_region(new_if, new_th, 2);
        ops[i] = new_if;
      }
      drop[ta_pos] = 1;
      changed = true;
      prior_target_write = true;
      ++n_folded;
    }
    if (changed) {
      size_t w = 0;
      for (size_t i = 0; i < ops.size(); ++i)
        if (!drop[i]) ops[w++] = ops[i];
      ops.resize(w);
      m.region(r).ops = std::move(ops);
    }
  }
  if (n_folded > 0) dead_code(m, fn_idx);
  return n_folded;
}

}  // namespace
namespace pass_detail {
// Marks kForBlock on each For loop whose trips the interpreter may run in
// blocks (exec_block_for): the loop carries no values, its body holds no
// loop, print or RNG draw, and every value that the body defines is a
// scalar. The trips then share nothing but the target and the adjoints of
// values from outside the loop.
int mark_block_loops(Module& m, uint32_t fn_idx) {
  if (m.functions[fn_idx].role != FunctionRole::LogProb) return 0;
  const vector<uint8_t> reg_dyn =
      compute_region_has_dyn(m, m.functions[fn_idx].body);
  int n = 0;
  walk_region(m, m.functions[fn_idx].body, [&](OpId li, RegionId) {
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For) return;
    const bool ok = !(loop.law & kForReverse) && loop.n_out == 0 &&
                    loop.n_regions == 1 && m.region(loop, 0).args.size() == 1 &&
                    (!op_tree_has_dyn(m, loop, reg_dyn) ||
                     for_only_1d_dyn_loads(m, loop)) &&
                    check_block_body_legality(m, loop.region_id(0));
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
  if (!owners.empty()) {
    ModuleSnapshot snap(m, /*full=*/true, fn_idx);
    while (!owners.empty()) {
      PassStats ts = stats ? *stats : PassStats{};
      unroll_inner_loops(m, fn_idx, owners, &ts);
      const int n = vectorize_loops(m, fn_idx, &ts, block_loops);
      // A vectorized loop is no longer in the function; op indices are
      // stable, since the passes only append ops.
      const FnInfo T = analyze(m, fn_idx);
      std::set<uint32_t> kept = owners;
      for (OpId oi : T.ops) kept.erase(oi.v);
      if (kept == owners) {
        if (stats) *stats = ts;
        vectorized = n;
        break;
      }
      snap.restore();
      // Retry with only the loops that vectorized: the others may have
      // been the reason that some of them did not.
      owners = std::move(kept);
    }
  }
  if (vectorized < 0)
    vectorized = vectorize_loops(m, fn_idx, stats, block_loops);
  if (vectorized || rerolled) {
    // The vectorized loops' Gathers, constants and elementwise ops have not
    // seen the passes that ran before: fold what depends only on data,
    // merge repeated reads and forward stores into the new containers.
    PassOptions o;
    AnalysisCache C(m, fn_idx);
    const_fold_and_licm(m, fn_idx, C, o, stats);
    if (vectorized) {
      pass_cse(m, fn_idx, o, stats);
      C.invalidate();
      forward_stores_and_inplace(m, fn_idx, C, o, stats);
    }
    dce_and_cleanup(m, fn_idx, C, stats);
  }
  distinct_data_operands(m, fn_idx);
  if (!no_vectorize) {
    const int sm = stripmine_runtime_loops(m, fn_idx, stats, block_loops);
    if (sm > 0) {
      PassOptions o;
      AnalysisCache C(m, fn_idx);
      const_fold_and_licm(m, fn_idx, C, o, stats);
      dce_and_cleanup(m, fn_idx, C, stats);
    }
    fold_runtime_sum_to_target(m, fn_idx, block_loops);
  }
  mark_block_loops(m, fn_idx);
}
}  // namespace pass_detail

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
  push_site(m, std::move(site));
  return op(OpKind::CallKernel, o.sub, ins, out, (uint32_t)m.sites.size() - 1,
            o.law, (uint8_t)(throws ? o.flags : o.flags & ~kMayThrow));
}

bool rows_site(const KernelSite& s, int64_t rows, KernelSite* out,
               bool per_row) {
  if (!s.idata.empty() || s.udata || s.stateful || rows < 1 || s.n_in < 1)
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

int pass_lower_elementwise_kernels(Module& m, uint32_t fn_idx) {
  return lower_elementwise_kernels(m, fn_idx);
}
namespace {
// ---------------------------------------------------------------------------
// Unrolling small density loops (fast mode)
}  // namespace
namespace pass_detail {
// Copies op `oi`: new values for its outputs, new regions (cloned) for its
// regions, and a new site for a kernel call. Inputs map through `vmap`;
// values that it does not map stay as they are. Returns the new op.
OpId clone_op(Module& m, OpId oi, DenseValueMap& vmap) {
  const auto map = [&](ValueId v) { return vmap.get_or(v.v, v); };
  const Op op = m.op(oi);
  vector<ValueId> ins = ins_of(m, op), outs;
  for (ValueId& v : ins) v = map(v);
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
  const OpId no =
      lp_add_op(m, op.kind, op.sub, ins, outs, aux, op.law, op.flags);
  if (op.n_regions) m.set_op_region(no, first_region, op.n_regions);
  return no;
}
}  // namespace pass_detail
namespace {
// Copies region `src` into the empty region `dst`: new values for its
// arguments and every op's outputs, new regions for nested ops, and a new
// site for each kernel call. Values defined outside `src` stay as they are.
void clone_region(Module& m, RegionId src, RegionId dst, DenseValueMap& vmap) {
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
  vector<ValueId> all_ins = ins_of(m, orig);
  vector<ValueId> carried(all_ins.begin() + 2, all_ins.end());
  vector<OpId> before;
  const auto make_ins = [&](int64_t t) {
    const double x = (double)t;
    const ValueId c = emit_const(m, before, tb, &x);
    vector<ValueId> ins{c, c};
    ins.insert(ins.end(), carried.begin(), carried.end());
    return ins;
  };
  for (int64_t t = lo; t < hi; ++t) {
    const vector<ValueId> ins = make_ins(t);
    DenseValueMap vmap;
    const RegionId r = lp_new_region(m);
    clone_region(m, orig.region_id(0), r, vmap);
    vector<ValueId> outs = lp_new_outs_like(m, orig);
    before.push_back(lp_new_for(m, ins, outs, r));
    carried = outs;
  }
  set_ins(m, oi, make_ins(hi));
  vector<OpId>& pops = m.region(parent).ops;
  pops.insert(pops.begin() + J.op_pos[oi.v], before.begin(), before.end());
}

// A loop of at most this many trips, inside another loop, is unrolled for
// vectorize_loops, when its copies stay within kLoopCost.inner_unroll_bytes.
constexpr int64_t kInnerUnrollTrips = kLoopCost.inner_unroll_max_trips;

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
    if (ok && estimated_code_bytes(m, op.region_id(0)) * (hi - lo + 1) <=
                  kLoopCost.inner_unroll_bytes)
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

namespace {
int localize_dead_col_carried(Module& m, uint32_t fn_idx);
}  // namespace

int pass_fuse_run_dots(Module& m, uint32_t fn_idx, bool gradient,
                       PassStats* stats) {
  if (is_post_ad_role(m.functions.at(fn_idx).role)) return 0;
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
    if (!f64(m, x)) return false;
    if (gop.law & kGatherRun) {
      if (!lp_is_i32_scalar(m, idx)) return false;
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
    Op iop;
    if (!lp_def_op(m, I, x, &iop) || iop.kind != OpKind::Gather ||
        !(iop.law & kGatherRun) || iop.n_in != 2 || iop.n_out != 1 ||
        ((iop.flags & kMayThrow) && I.n_uses(x) == 1))
      return true;
    const ValueId ib = m.in(iop, 0), is = m.in(iop, 1);
    if (!f64(m, ib) || !lp_is_i32_scalar(m, is)) return true;
    *base = ib;
    *start = is;
    return true;
  };
  vector<vector<OpId>> before(m.num_ops());  // op -> new ops
  bool any_before = false;
  vector<uint8_t> drop(m.num_ops(), 0);
  int fused = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (!lp_is_fwd_call(op) || op.n_in != 2 || op.n_regions != 0) continue;
    const KernelSite& site = m.sites[op.aux];
    if (site.opcode != OP_DOT ||
        (site.variant != 0 && site.variant != kDotEigen) ||
        site.udata != nullptr || site.stateful || site.scratch_len != 0)
      continue;
    if (op_has_dyn(m, op)) continue;
    const ValueId y = m.out(op, 0);
    const int64_t n = len(m, m.in(op, 0));
    if (!lp_is_f64_scalar(m, y) || len(m, m.in(op, 1)) != n ||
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
      if (t.elem != Elem::F64) ok = false;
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
      const auto c = lp_new_i32(m, sd.offset);
      if (oi.v >= before.size()) before.resize(oi.v + 1);
      before[oi.v].push_back(c.first);
      any_before = true;
      if (!sd.start.valid()) {
        sd.start = c.second;
        continue;
      }
      // The run of a run: the inner start plus the offset, which the inner
      // Gather's check keeps in int range.
      sd.start =
          lp_emit_bin_i32(m, before[oi.v], BinaryOp::IAdd, sd.start, c.second);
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
  if (any_before) splice_before_in_regions(m, fn_idx, before);
  if (stats) stats->dots_fused += fused;
  return fused;
}

namespace {
struct ColCtx {
  const Module* m;
  const FnInfo* I;
  ValueId iv;
  int64_t for_lo, for_hi, N;
  int64_t R = 0;
  uint8_t base_mode = 0;  // 0=unset, 1=iv (0-based), 2=iv-1 (1-based)
};

LC_COLD_SIZE bool lc_match_col_off(ColCtx& c, ValueId v) {
  Op op;
  if (!lp_def_bin(*c.m, *c.I, lp_unwrap_copy(*c.m, *c.I, v), BinaryOp::IMul,
                  &op))
    return false;
  for (int side = 0; side < 2; ++side) {
    int64_t R = 0;
    if (!lp_exact_int(*c.m, *c.I, c.m->in(op, 1 - side), &R) || R <= 0 ||
        R >= c.N || (c.N % R) != 0 || (c.R > 0 && R != c.R))
      continue;
    const int64_t max_c = c.N / R;
    const ValueId bv = lp_unwrap_copy(*c.m, *c.I, c.m->in(op, side));
    ValueId lhs;
    Op lop;
    uint8_t bm = 0;
    if (bv == c.iv) {
      if (c.for_lo >= 0 && c.for_hi < max_c) bm = 1;
    } else if (lp_is_sub_one(*c.m, *c.I, bv, &lhs) &&
               ((lhs == c.iv && c.for_lo >= 1 && c.for_hi <= max_c) ||
                (lp_def_op(*c.m, *c.I, lhs, &lop) &&
                 lop.kind == OpKind::CheckIndex && lop.n_in == 1 &&
                 lp_unwrap_copy(*c.m, *c.I, c.m->in(lop, 0)) == c.iv &&
                 (int64_t)lop.aux >= 1 && (int64_t)lop.aux <= max_c))) {
      bm = 2;
    }
    if (!bm || (c.base_mode && bm != c.base_mode)) continue;
    c.R = R;
    c.base_mode = bm;
    return true;
  }
  return false;
}

LC_COLD_SIZE bool lc_row_range(const Module& m, const FnInfo& I, ValueId v,
                               int64_t R, int64_t* lo, int64_t* hi, int depth) {
  v = lp_unwrap_copy(m, I, v);
  if (depth > 8 || m.type(v).elem != Elem::I32 || len(m, v) != 1) return false;
  int64_t k = 0;
  if (lp_exact_int(m, I, v, &k)) {
    *lo = *hi = k;
    return true;
  }
  ValueId lhs;
  Op op;
  if (lp_is_sub_one(m, I, v, &lhs) && lp_def_op(m, I, lhs, &op) &&
      op.kind == OpKind::CheckIndex && (int64_t)op.aux >= 1 &&
      (int64_t)op.aux <= R) {
    *lo = 0;
    *hi = (int64_t)op.aux - 1;
    return true;
  }
  if (!lp_def_op(m, I, v, &op) || op.kind != OpKind::Binary || op.n_in != 2)
    return false;
  const BinaryOp bop = (BinaryOp)op.sub;
  if (bop != BinaryOp::IAdd && bop != BinaryOp::ISub) return false;
  int64_t la = 0, ha = 0, lb = 0, hb = 0;
  if (!lc_row_range(m, I, m.in(op, 0), R, &la, &ha, depth + 1) ||
      !lc_row_range(m, I, m.in(op, 1), R, &lb, &hb, depth + 1))
    return false;
  *lo = bop == BinaryOp::IAdd ? la + lb : la - hb;
  *hi = bop == BinaryOp::IAdd ? ha + hb : ha - lb;
  return *lo > -(1LL << 29) && *lo < (1LL << 29) && *hi > -(1LL << 29) &&
         *hi < (1LL << 29);
}

LC_COLD_SIZE bool lc_match_col_idx(ColCtx& c, ValueId idx, int64_t width,
                                   ValueId* out_r, bool* need_zero) {
  idx = lp_unwrap_copy(*c.m, *c.I, idx);
  if (c.m->type(idx).elem != Elem::I32 || len(*c.m, idx) != 1 || width < 1)
    return false;
  ColCtx trial = c;
  if (lc_match_col_off(trial, idx) && width <= trial.R) {
    c = trial;
    *out_r = ValueId{};
    *need_zero = true;
    return true;
  }
  Op op;
  if (!lp_def_bin(*c.m, *c.I, idx, BinaryOp::IAdd, &op)) return false;
  for (int side = 0; side < 2; ++side) {
    trial = c;
    int64_t lo = 0, hi = 0;
    const ValueId rv = c.m->in(op, 1 - side);
    if (lc_match_col_off(trial, c.m->in(op, side)) &&
        lc_row_range(*c.m, *c.I, rv, trial.R, &lo, &hi, 0) && lo >= 0 &&
        hi + width <= trial.R) {
      c = trial;
      *out_r = rv;
      *need_zero = false;
      return true;
    }
  }
  return false;
}

struct LcWork {
  std::vector<int> seen;
  std::vector<ValueId> chain;
  std::vector<uint32_t> edits;  // triples: op.v, r.v, idx|(val+1)<<4|nz<<8
  std::vector<OpId> pre_ops;
};

LC_NOINLINE_SIZE bool lc_check_body_op(Module& m, ColCtx& ctx, OpId uoi,
                                       int slot, ValueId arg_v, LcWork& wb) {
  const Op uop = m.op(uoi);
  if (uop.kind == OpKind::Yield) {
    if (slot >= uop.n_in || wb.seen[m.in(uop, slot).v] < 0) return false;
    for (int q = 0; q < uop.n_in; ++q) {
      const ValueId uv = m.in(uop, q);
      if (wb.seen[uv.v] >= 0) {
        if (q != slot) return false;
        wb.seen[uv.v]++;
      }
    }
    return true;
  }
  int hits = 0, bp = -1, ip = -1;
  for (int q = 0; q < uop.n_in; ++q) hits += (wb.seen[m.in(uop, q).v] >= 0);
  if (!hits) return true;
  if (hits != 1) return false;
  int64_t w = 0;
  if (uop.kind == OpKind::DotRun && uop.n_in == 4 && uop.n_out == 1) {
    bp = wb.seen[m.in(uop, 0).v] >= 0 ? 0
                                      : (wb.seen[m.in(uop, 2).v] >= 0 ? 2 : -1);
    ip = bp + 1;
    w = (int64_t)uop.aux;
  } else if (wb.seen[m.in(uop, 0).v] >= 0 && uop.n_out == 1) {
    bp = 0;
    ip = 1;
    if (uop.kind == OpKind::Extract && uop.n_in == 2)
      w = 1;
    else if (uop.kind == OpKind::Gather && uop.n_in == 2 &&
             ((uop.law & kGatherRun) ||
              (uop.law == 0 && len(m, m.out(uop, 0)) == 1 &&
               m.type(m.in(uop, 1)).elem == Elem::I32)))
      w = len(m, m.out(uop, 0));
    else if (uop.kind == OpKind::Insert && uop.n_in == 3 &&
             !(uop.law & (kInsertSaveOld | kInsertSkipBase)))
      w = (uop.law & kInsertRun) ? len(m, m.in(uop, 2)) : 1;
  }
  ValueId rv;
  bool nz = false;
  if (bp < 0 || w < 1 || !lc_match_col_idx(ctx, m.in(uop, ip), w, &rv, &nz))
    return false;
  const ValueId bv = m.in(uop, bp);
  wb.seen[bv.v]++;
  if (uop.kind == OpKind::Insert) {
    const ValueId out = m.out(uop, 0);
    if (wb.seen[out.v] < 0) {
      wb.seen[out.v] = 0;
      wb.chain.push_back(out);
    }
  }
  wb.edits.push_back(uoi.v);
  wb.edits.push_back(rv.v);
  wb.edits.push_back((uint32_t)ip |
                     ((bv == arg_v ? (uint32_t)(bp + 1) : 0u) << 4) |
                     (nz ? 256u : 0u));
  return true;
}

// Localize a dead uniform-constant For-carried vector[R*C] whose body accesses
// only column col(iv)*R + r (0 <= r, r+width <= R) into a loop-local vector[R].
LC_NOINLINE_SIZE int localize_dead_col_carried(Module& m, uint32_t fn_idx) {
  if (is_post_ad_role(m.functions[fn_idx].role)) return 0;
  const FnInfo I = analyze(m, fn_idx);
  int localized = 0;
  LcWork wb;
  for (OpId foi : I.ops) {
    const Op fo = m.op(foi);
    RegionId body_r{};
    OpId yield_oi{};
    if (op_tree_has_dyn(m, fo, I.region_has_dyn) ||
        !lp_match_for_body(m, fo, kForReverse | kLoopPushTrip, true, &body_r,
                           &yield_oi) ||
        fo.n_out < 1)
      continue;
    const int n_out = fo.n_out;
    const ValueId iv = m.region(body_r).args[0];
    int64_t for_lo = 0, for_hi = -1;
    if (!for_bounds(m, I, fo, &for_lo, &for_hi) || for_hi < for_lo) continue;
    if (wb.seen.empty()) wb.seen.assign(m.types.size(), -1);
    wb.pre_ops.clear();
    ValueId zero_i32{}, last_fv{};
    int64_t last_R = -1;
    uint64_t last_fb = 0;
    bool any_drop = false;
    for (int k = 0; k < n_out; ++k) {
      const Op fo_k = m.op(foi);
      const ValueId out_v = m.out(fo_k, k), init_v = m.in(fo_k, k + 2);
      const Type& it = m.type(init_v);
      const int64_t N = len(m, init_v);
      if (out_v.v >= I.uses.size() || I.uses[out_v.v] != 0 ||
          it.elem != Elem::F64 || it.rank != 1 || N < 2)
        continue;
      const double* p = const_data(m, I, init_v);
      if (!p) continue;
      const uint64_t fb = bits_of(p[0]);
      bool uniform = true;
      for (int64_t i = 1; uniform && i < N; ++i) uniform = bits_of(p[i]) == fb;
      if (!uniform) continue;
      const ValueId arg_v = m.region(body_r).args[(size_t)k + 1];
      wb.chain.assign(1, arg_v);
      wb.seen[arg_v.v] = 0;
      ColCtx ctx{&m, &I, iv, for_lo, for_hi, N};
      wb.edits.clear();
      bool ok = true;
      for (OpId uoi : m.region(body_r).ops)
        if (!lc_check_body_op(m, ctx, uoi, k, arg_v, wb)) {
          ok = false;
          break;
        }
      ok = ok && ctx.R > 0 && ctx.R < N && (N % ctx.R) == 0;
      for (ValueId cv : wb.chain) {
        if (ok && (cv.v >= I.uses.size() || wb.seen[cv.v] != I.uses[cv.v]))
          ok = false;
        wb.seen[cv.v] = -1;
      }
      if (!ok) continue;
      if (!last_fv.valid() || last_R != ctx.R || last_fb != fb) {
        std::vector<double> vals((size_t)ctx.R, p[0]);
        const auto c = new_const(m, Type::vec((int32_t)ctx.R), vals.data());
        wb.pre_ops.push_back(c.first);
        last_fv = c.second;
        last_R = ctx.R;
        last_fb = fb;
        wb.seen.resize(m.types.size(), -1);
      }
      const Type rt = Type::vec((int32_t)ctx.R);
      for (ValueId cv : wb.chain) m.types[cv.v] = rt;
      for (size_t i = 0; i < wb.edits.size(); i += 3) {
        const Op uop = m.op(OpId{wb.edits[i]});
        const uint32_t meta = wb.edits[i + 2], vp = (meta >> 4) & 0xfu;
        if (vp) m.operands[uop.first_in + vp - 1] = last_fv;
        ValueId idx_v{wb.edits[i + 1]};
        if (meta & 256u) {
          if (!zero_i32.valid()) {
            const auto c = lp_new_i32(m, 0);
            wb.pre_ops.push_back(c.first);
            zero_i32 = c.second;
            wb.seen.resize(m.types.size(), -1);
          }
          idx_v = zero_i32;
        }
        m.operands[uop.first_in + (meta & 0xfu)] = idx_v;
      }
      wb.seen[out_v.v] = -2;
      any_drop = true;
      ++localized;
    }
    if (!any_drop) continue;
    const Op fc = m.op(foi), yc = m.op(yield_oi);
    auto& bargs = m.region(body_r).args;
    int w = 0;
    for (int k = 0; k < n_out; ++k) {
      const ValueId ov = m.operands[fc.first_out + k];
      if (wb.seen[ov.v] == -2) {
        wb.seen[ov.v] = -1;
        continue;
      }
      m.operands[fc.first_in + 2 + w] = m.operands[fc.first_in + 2 + k];
      m.operands[fc.first_out + w] = ov;
      bargs[(size_t)w + 1] = bargs[(size_t)k + 1];
      m.operands[yc.first_in + w] = m.operands[yc.first_in + k];
      ++w;
    }
    m.set_op_inputs(foi, fc.first_in, (uint16_t)(w + 2));
    m.set_op_outputs(foi, fc.first_out, (uint16_t)w);
    bargs.resize((size_t)w + 1);
    m.set_op_inputs(yield_oi, yc.first_in, (uint16_t)w);
    auto& pops = m.region(I.op_region[foi.v]).ops;
    const auto it = std::find(pops.begin(), pops.end(), foi);
    if (it != pops.end()) pops.insert(it, wb.pre_ops.begin(), wb.pre_ops.end());
  }
  return localized;
}
}  // namespace
namespace {
// ---------------------------------------------------------------------------
// Loop unswitching

// A loop body larger than kLoopCost.unswitch_max_loop_bytes is not copied.
constexpr int kUnswitchMaxRounds = 16;

// One round: every For whose body holds, at its top level, an If or a
// Select on a condition that the loop does not define becomes If(c) { the
// loop with c true } else { the loop with c false }. Each copy reads a
// constant in place of c, so the cleanup that follows folds the branch or
// the select in it, and the arm that the copy does not take is dead: a
// Select's two arms otherwise both run on every trip. Inner loops go first.
// Enforces unswitch_max_depth, unswitch_max_loop_ops, byte budgets, and a
// minimum savings gate per candidate condition.
// Returns the number of loops unswitched.
// Exact op-count probe with recursive early stop (counts Const/Yield ops too)
// so pathological loops cannot trigger unbounded analysis work.
bool unswitch_count_region_ops_capped(const Module& m, RegionId r, int64_t cap,
                                      int64_t* count) {
  for (OpId oi : m.region(r).ops) {
    if (++(*count) > cap) return false;
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_regions; ++k) {
      if (!unswitch_count_region_ops_capped(m, op.region_id(k), cap, count))
        return false;
    }
  }
  return true;
}

void unswitch_count_body_stats(const Module& m, RegionId r,
                               int64_t* nonconst_ops, int64_t* total_bytes) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::Const && op.kind != OpKind::Yield) ++(*nonconst_ops);
    *total_bytes += estimated_op_bytes(m, op);
    for (int k = 0; k < op.n_regions; ++k)
      unswitch_count_body_stats(m, op.region_id(k), nonconst_ops, total_bytes);
  }
}

bool unswitch_region_nontrivial(const Module& m, RegionId r) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::Yield && op.kind != OpKind::Const) return true;
  }
  return false;
}

// True if `r` (or a nested non-loop region inside `r`) contains a CheckIndex,
// which blocks kForBlock planning while guarded by an active If.
bool unswitch_region_has_check_index(const Module& m, RegionId r) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::CheckIndex) return true;
    if (op.kind == OpKind::For || op.kind == OpKind::While) continue;
    for (int k = 0; k < op.n_regions; ++k) {
      if (unswitch_region_has_check_index(m, op.region_id(k))) return true;
    }
  }
  return false;
}

// Mirrors dce_root() plus stateful forward kernels so unswitching only credits
// elimination of ops that DCE will truly drop (untaken If-arm effects vanish
// because the arm is not cloned; Select-producer effects always stay live).
bool unswitch_is_root(const Module& m, const Op& op) {
  if (op_is_pinned(op)) return true;
  if (op.kind == OpKind::Insert && (op.law & kInsertSaveOld)) return true;
  if ((op.kind == OpKind::For || op.kind == OpKind::While) &&
      (op.law & kLoopPushTrip))
    return true;
  if (op.kind == OpKind::If && (op.law & kIfPushBit)) return true;
  if (op.kind == OpKind::CallKernel) {
    if (static_cast<KernelCall>(op.sub) != KernelCall::Forward) return true;
    if (op.aux < m.sites.size() && m.sites[op.aux].stateful) return true;
  }
  return op_is_effect_or_throw(op.kind);
}

bool unswitch_can_fold_if(const Module& m, const Op& op, ValueId cond, int arm,
                          Op* out_yield) {
  if (op.kind != OpKind::If || op.n_regions != 2 || op.n_in < 1 ||
      (op.law & kIfPushBit) || m.in(op, 0) != cond)
    return false;
  const Region& live_r = m.region(op.region_id(arm == 0 ? 0 : 1));
  if (live_r.ops.empty()) return false;
  const Op y = m.op(live_r.ops.back());
  if (y.kind != OpKind::Yield || y.n_in != op.n_out) return false;
  if (out_yield) *out_yield = y;
  return true;
}

struct UnswitchDepth {
  int general = 0;
  int peel = 0;
  int family_id = -1;
};

struct UnswitchArmCost {
  int64_t surv_ops = 0;
  int64_t surv_bytes = 0;
  int64_t surv_heavy = 0;
  int64_t raw_cloned_ops = 0;
  bool folds_nontrivial_if = false;
  bool removes_block_barrier = false;
  bool folds_select = false;
  bool has_other_split = false;
};

struct UnswitchCost {
  UnswitchArmCost arm[2];
  int64_t body_nonconst_ops = 0;
  int64_t body_bytes = 0;
  int64_t net_growth_ops = 0;
  int64_t net_growth_bytes = 0;
  int64_t est_cloned_ops = 0;
  int64_t max_saved_ops = 0;
  int64_t max_saved_bytes = 0;
  int64_t max_saved_heavy = 0;
  bool folds_nontrivial_if = false;
  bool removes_block_barrier = false;
  bool folds_select = false;
  bool is_trivial_peel = false;
};

// Reverse-SSA liveness & surviving-size estimator for specializing `r` with
// `cond == (arm == 0)`. Skips dead If arms (when folding is guaranteed) and
// counts folded Select ops only when `fold_select` is true (keeping Select
// producer effects live).
bool estimate_unswitch_region(const Module& m, RegionId r, ValueId cond,
                              int arm, bool fold_select, bool skip_last_yield,
                              bool force_all_yields,
                              const DenseBitSet& all_fn_defs,
                              const DenseBitSet& inside_defs,
                              const DenseBitSet& consts, DenseBitSet* live_vals,
                              UnswitchArmCost* out) {
  const auto& ops = m.region(r).ops;
  const size_t end = (skip_last_yield && !ops.empty() &&
                      m.op(ops.back()).kind == OpKind::Yield)
                         ? ops.size() - 1
                         : ops.size();
  bool any_live = false;
  for (size_t idx = end; idx-- > 0;) {
    const Op op = m.op(ops[idx]);
    // 1. Guaranteed foldable If(cond): inline only the live arm.
    Op y_op{};
    if (unswitch_can_fold_if(m, op, cond, arm, &y_op)) {
      if (unswitch_region_nontrivial(m, op.region_id(0)) ||
          unswitch_region_nontrivial(m, op.region_id(1)))
        out->folds_nontrivial_if = true;
      if (unswitch_region_has_check_index(m, op.region_id(0)) ||
          unswitch_region_has_check_index(m, op.region_id(1)))
        out->removes_block_barrier = true;
      for (int k = 0; k < op.n_out; ++k) {
        if (live_vals->count(m.out(op, k).v))
          live_vals->insert(m.in(y_op, k).v);
      }
      if (estimate_unswitch_region(m, op.region_id(arm == 0 ? 0 : 1), cond, arm,
                                   fold_select, /*skip_last_yield=*/true,
                                   /*force_all_yields=*/false, all_fn_defs,
                                   inside_defs, consts, live_vals, out)) {
        any_live = true;
      }
      continue;
    }
    // 2. Folded Select(cond, a, b) when const_fold guarantees cleanup.
    if (fold_select && op.kind == OpKind::Select && op.n_in == 3 &&
        op.n_out == 1 && m.in(op, 0) == cond) {
      out->folds_select = true;
      if (live_vals->count(m.out(op, 0).v)) {
        live_vals->insert(m.in(op, arm == 0 ? 1 : 2).v);
      }
      continue;
    }
    // 3. Regular op (or retained control op with nested regions).
    if ((op.kind == OpKind::If && op.n_regions == 2 && !(op.law & kIfPushBit) &&
         op.n_in >= 1 && m.in(op, 0) != cond) ||
        (fold_select && op.kind == OpKind::Select && op.n_in == 3 &&
         op.n_out == 1 && m.in(op, 0) != cond)) {
      const ValueId oc = m.in(op, 0);
      if (all_fn_defs.count(oc.v) && !inside_defs.count(oc.v) &&
          !consts.count(oc.v) && len(m, oc) == 1 && m.type(oc).elem == Elem::I1)
        out->has_other_split = true;
    }

    bool out_live = false;
    for (int k = 0; k < op.n_out; ++k) {
      if (live_vals->count(m.out(op, k).v)) {
        out_live = true;
        break;
      }
    }
    const bool is_yield = op.kind == OpKind::Yield;
    const bool is_loop = op.kind == OpKind::For || op.kind == OpKind::While;
    bool nested_live = false;
    // Conservatively treat retained loop/branch yields and captures as live so
    // carry/initializer liveness always matches DCE.
    const bool keep_children_yields = is_loop || op.n_regions > 0;
    if (op.n_regions > 0) {
      for (int k = 0; k < op.n_regions; ++k) {
        if (estimate_unswitch_region(m, op.region_id(k), cond, arm, fold_select,
                                     /*skip_last_yield=*/false,
                                     keep_children_yields, all_fn_defs,
                                     inside_defs, consts, live_vals, out)) {
          nested_live = true;
        }
      }
    }
    // Match clone_op_specialize(): every non-folded op in the live arm is
    // cloned even if DCE later removes it.
    ++out->raw_cloned_ops;
    const bool live = out_live || nested_live || unswitch_is_root(m, op) ||
                      (is_yield && force_all_yields);
    if (!live) continue;
    any_live = true;
    if (op.kind != OpKind::Const && op.kind != OpKind::Yield) ++out->surv_ops;
    if (lp_is_heavy_op(op) || op.kind == OpKind::CallKernel) ++out->surv_heavy;
    out->surv_bytes += estimated_op_bytes(m, op);
    for (int k = 0; k < op.n_in; ++k) live_vals->insert(m.in(op, k).v);
  }
  return any_live;
}

UnswitchCost estimate_unswitch(const Module& m, const Op& loop, RegionId body,
                               ValueId cond, bool fold_select,
                               const DenseBitSet& all_fn_defs,
                               const DenseBitSet& inside_defs,
                               const DenseBitSet& consts,
                               int64_t body_nonconst_ops,
                               int64_t body_only_bytes) {
  UnswitchCost cost;
  cost.body_nonconst_ops = body_nonconst_ops;
  const int64_t loop_hdr_bytes = estimated_op_bytes(m, loop);
  cost.body_bytes = body_only_bytes + loop_hdr_bytes;
  // Synthetic outer If(cond) + 2 Const(I1) + 2 Yields.
  constexpr int64_t kOuterIfOverheadBytes = 16 + 2 * 4 + 2 * 4;
  constexpr int64_t kWrapperClonedOps =
      2 + 2 + 2 + 1;  // 2 loop hdrs + 2 Const + 2 Yield + 1 If
  int64_t body_heavy = 0;
  auto count_body_heavy = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (lp_is_heavy_op(op) || op.kind == OpKind::CallKernel) ++body_heavy;
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
    }
  };
  count_body_heavy(count_body_heavy, body);
  for (int arm = 0; arm < 2; ++arm) {
    DenseBitSet live_vals;
    estimate_unswitch_region(m, body, cond, arm, fold_select,
                             /*skip_last_yield=*/false,
                             /*force_all_yields=*/true, all_fn_defs,
                             inside_defs, consts, &live_vals, &cost.arm[arm]);
    cost.folds_nontrivial_if |= cost.arm[arm].folds_nontrivial_if;
    cost.removes_block_barrier |= cost.arm[arm].removes_block_barrier;
    cost.folds_select |= cost.arm[arm].folds_select;
    const int64_t saved_ops = body_nonconst_ops - cost.arm[arm].surv_ops;
    const int64_t saved_bytes = body_only_bytes - cost.arm[arm].surv_bytes;
    const int64_t saved_heavy = body_heavy - cost.arm[arm].surv_heavy;
    if (saved_ops > cost.max_saved_ops) cost.max_saved_ops = saved_ops;
    if (saved_bytes > cost.max_saved_bytes) cost.max_saved_bytes = saved_bytes;
    if (saved_heavy > cost.max_saved_heavy) cost.max_saved_heavy = saved_heavy;
  }
  const int64_t replacement_bytes = cost.arm[0].surv_bytes +
                                    cost.arm[1].surv_bytes +
                                    2 * loop_hdr_bytes + kOuterIfOverheadBytes;
  cost.net_growth_ops = std::max<int64_t>(
      0, cost.arm[0].surv_ops + cost.arm[1].surv_ops - body_nonconst_ops);
  cost.net_growth_bytes =
      std::max<int64_t>(0, replacement_bytes - cost.body_bytes);
  cost.est_cloned_ops = cost.arm[0].raw_cloned_ops +
                        cost.arm[1].raw_cloned_ops + kWrapperClonedOps;
  // A peel is terminal only when the tiny arm has no other invariant split, so
  // repeated peeling stays linear (not multiplicative).
  const bool peel0 = cost.arm[0].surv_ops <= kLoopCost.unswitch_peel_max_ops &&
                     !cost.arm[0].has_other_split;
  const bool peel1 = cost.arm[1].surv_ops <= kLoopCost.unswitch_peel_max_ops &&
                     !cost.arm[1].has_other_split;
  cost.is_trivial_peel = cost.folds_nontrivial_if && (peel0 || peel1);
  return cost;
}

bool unswitch_cost_eligible(const UnswitchCost& cost,
                            const UnswitchDepth& cur_depth, int family_copies,
                            bool fold_select, int64_t byte_budget,
                            int64_t clone_budget) {
  if (!cost.folds_nontrivial_if && !(fold_select && cost.folds_select))
    return false;
  if (family_copies >= kLoopCost.unswitch_max_total_copies) return false;
  if (cost.is_trivial_peel) {
    if (cur_depth.peel >= kLoopCost.unswitch_max_peel_depth) return false;
  } else {
    if (cur_depth.general >= kLoopCost.unswitch_max_depth) return false;
  }
  if (cost.net_growth_ops > kLoopCost.unswitch_max_growth_ops) return false;
  const int64_t max_bytes = cost.folds_nontrivial_if
                                ? kLoopCost.unswitch_max_growth_bytes
                                : kLoopCost.unswitch_max_select_growth_bytes;
  if (cost.net_growth_bytes > max_bytes) return false;
  if (cost.net_growth_bytes > byte_budget) return false;
  if (cost.est_cloned_ops > clone_budget) return false;
  if (cost.is_trivial_peel) return true;
  // Unswitching an If that wraps a CheckIndex lifts it into straight-line code
  // (or drops the dead arm), unlocking kForBlock planning even when direct
  // saved op counts are small.
  if (cost.folds_nontrivial_if && cost.removes_block_barrier) return true;
  // Require minimum savings before duplicating a loop body for non-peel If or
  // Select-only splits (preventing bloated clones for tiny saved work).
  const bool min_saved =
      cost.max_saved_heavy >= 1 ||
      cost.max_saved_ops >= kLoopCost.unswitch_min_saved_ops ||
      (cost.body_nonconst_ops > 0 &&
       cost.max_saved_ops * 100 >=
           cost.body_nonconst_ops * kLoopCost.unswitch_min_saved_pct);
  if (!min_saved) return false;
  if (cost.folds_nontrivial_if) return true;
  if (cost.net_growth_bytes > 0 &&
      cost.max_saved_bytes * 100 <
          cost.net_growth_bytes * kLoopCost.unswitch_select_min_saved_ratio_pct)
    return false;
  return true;
}

int unswitch_rank_class(const UnswitchCost& cost) {
  if (cost.is_trivial_peel) return 0;
  if (cost.folds_nontrivial_if) return 1;
  return 2;
}

bool unswitch_better_candidate(ValueId ca, const UnswitchCost& a, ValueId cb,
                               const UnswitchCost& b) {
  const int ra = unswitch_rank_class(a), rb = unswitch_rank_class(b);
  if (ra != rb) return ra < rb;
  if (ra == 0) {
    if (a.net_growth_bytes != b.net_growth_bytes)
      return a.net_growth_bytes < b.net_growth_bytes;
    if (a.max_saved_bytes != b.max_saved_bytes)
      return a.max_saved_bytes > b.max_saved_bytes;
    return ca.v < cb.v;
  }
  if (ra == 1) {
    const int64_t na = a.max_saved_bytes - a.net_growth_bytes;
    const int64_t nb = b.max_saved_bytes - b.net_growth_bytes;
    if (na != nb) return na > nb;
    if (a.max_saved_heavy != b.max_saved_heavy)
      return a.max_saved_heavy > b.max_saved_heavy;
    return ca.v < cb.v;
  }
  if (a.max_saved_heavy != b.max_saved_heavy)
    return a.max_saved_heavy > b.max_saved_heavy;
  const int64_t da = std::max<int64_t>(1, a.net_growth_bytes);
  const int64_t db = std::max<int64_t>(1, b.net_growth_bytes);
  const __int128 lhs = static_cast<__int128>(a.max_saved_bytes) * db;
  const __int128 rhs = static_cast<__int128>(b.max_saved_bytes) * da;
  if (lhs != rhs) return lhs > rhs;
  return ca.v < cb.v;
}

void clone_region_specialize(
    Module& m, RegionId src, RegionId dst, DenseValueMap& vmap, ValueId cond,
    int arm, bool fold_select, bool skip_last_yield, uint32_t root_loop,
    const UnswitchDepth& root_depth,
    std::unordered_map<uint32_t, UnswitchDepth>* depths,
    std::vector<int>* family_copies,
    std::unordered_map<uint32_t, int>* cloned_nested_fids, int64_t* cloned_ops);

OpId clone_op_specialize(Module& m, OpId oi, DenseValueMap& vmap, ValueId cond,
                         int arm, bool fold_select, uint32_t root_loop,
                         const UnswitchDepth& root_depth,
                         std::unordered_map<uint32_t, UnswitchDepth>* depths,
                         std::vector<int>* family_copies,
                         std::unordered_map<uint32_t, int>* cloned_nested_fids,
                         int64_t* cloned_ops) {
  const auto map = [&](ValueId v) { return vmap.get_or(v.v, v); };
  const Op op = m.op(oi);
  if (fold_select && op.kind == OpKind::Select && op.n_in == 3 &&
      op.n_out == 1 && m.in(op, 0) == cond) {
    vmap[m.out(op, 0).v] = map(m.in(op, arm == 0 ? 1 : 2));
    return OpId{};
  }
  vector<ValueId> ins = ins_of(m, op), outs;
  for (ValueId& v : ins) v = map(v);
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
    for (int k = 0; k < op.n_regions; ++k) {
      clone_region_specialize(
          m, op.region_id(k), RegionId{first_region.v + (uint32_t)k}, vmap,
          cond, arm, fold_select, /*skip_last_yield=*/false, root_loop,
          root_depth, depths, family_copies, cloned_nested_fids, cloned_ops);
    }
  }
  const OpId no =
      lp_add_op(m, op.kind, op.sub, ins, outs, aux, op.law, op.flags);
  if (op.n_regions) m.set_op_region(no, first_region, op.n_regions);
  ++(*cloned_ops);
  if (op.kind == OpKind::For) {
    if (oi.v == root_loop) {
      (*depths)[no.v] = root_depth;
    } else if (const auto it = depths->find(oi.v); it != depths->end()) {
      // Preserve nested loop family_id and split depths across enclosing
      // splits.
      (*depths)[no.v] = it->second;
    } else {
      // Share one new family_id across both cloned arms of an unsplit nested
      // For.
      auto [fit, inserted] = cloned_nested_fids->emplace(oi.v, -1);
      if (inserted) {
        fit->second = static_cast<int>(family_copies->size());
        family_copies->push_back(2);
      }
      UnswitchDepth nd;
      nd.family_id = fit->second;
      (*depths)[no.v] = nd;
    }
  }
  return no;
}

void clone_region_specialize(
    Module& m, RegionId src, RegionId dst, DenseValueMap& vmap, ValueId cond,
    int arm, bool fold_select, bool skip_last_yield, uint32_t root_loop,
    const UnswitchDepth& root_depth,
    std::unordered_map<uint32_t, UnswitchDepth>* depths,
    std::vector<int>* family_copies,
    std::unordered_map<uint32_t, int>* cloned_nested_fids,
    int64_t* cloned_ops) {
  if (!skip_last_yield) {
    const vector<ValueId> sargs = m.region(src).args;
    for (ValueId a : sargs) {
      const ValueId na = add_value(m, m.type(a));
      vmap[a.v] = na;
      m.region(dst).args.push_back(na);
    }
  }
  const vector<OpId> ops = m.region(src).ops;
  const size_t end = (skip_last_yield && !ops.empty() &&
                      m.op(ops.back()).kind == OpKind::Yield)
                         ? ops.size() - 1
                         : ops.size();
  for (size_t i = 0; i < end; ++i) {
    const OpId oi = ops[i];
    const Op op = m.op(oi);
    Op y_op{};
    if (unswitch_can_fold_if(m, op, cond, arm, &y_op)) {
      clone_region_specialize(m, op.region_id(arm == 0 ? 0 : 1), dst, vmap,
                              cond, arm, fold_select, /*skip_last_yield=*/true,
                              root_loop, root_depth, depths, family_copies,
                              cloned_nested_fids, cloned_ops);
      const auto map = [&](ValueId v) { return vmap.get_or(v.v, v); };
      for (int k = 0; k < op.n_out; ++k)
        vmap[m.out(op, k).v] = map(m.in(y_op, k));
      continue;
    }
    const OpId no = clone_op_specialize(
        m, oi, vmap, cond, arm, fold_select, root_loop, root_depth, depths,
        family_copies, cloned_nested_fids, cloned_ops);
    if (no.valid()) m.region(dst).ops.push_back(no);
  }
}

int unswitch_round(Module& m, uint32_t fn_idx, const PassOptions& opt,
                   int64_t* byte_budget, int64_t* clone_budget,
                   std::unordered_map<uint32_t, UnswitchDepth>* loop_depth,
                   std::vector<int>* family_copies) {
  int n = 0;
  // A copy's condition is a constant defined outside the loop; it is folded,
  // not unswitched again.
  DenseBitSet consts;
  DenseBitSet all_fn_defs;
  auto collect_args_and_defs = [&](auto&& self, RegionId r) -> void {
    for (ValueId a : m.region(r).args) all_fn_defs.insert(a.v);
    for (OpId oi : m.region(r).ops) {
      const Op x = m.op(oi);
      if (x.kind == OpKind::Const && x.n_out == 1) consts.insert(m.out(x, 0).v);
      for (int k = 0; k < x.n_out; ++k) all_fn_defs.insert(m.out(x, k).v);
      for (int k = 0; k < x.n_regions; ++k) self(self, x.region_id(k));
    }
  };
  collect_args_and_defs(collect_args_and_defs, m.functions[fn_idx].body);
  for (ValueId p : m.functions[fn_idx].params) all_fn_defs.insert(p.v);

  const auto try_loop = [&](OpId li) -> OpId {
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For ||
        (loop.law & (kForReverse | kLoopPushTrip)) || loop.n_regions != 1)
      return OpId{};
    const auto dit = loop_depth->find(li.v);
    const UnswitchDepth cur_depth =
        dit != loop_depth->end() ? dit->second : UnswitchDepth{};
    const int cur_family_copies =
        cur_depth.family_id >= 0 ? (*family_copies)[cur_depth.family_id] : 1;
    if (cur_family_copies >= kLoopCost.unswitch_max_total_copies) return OpId{};
    if (cur_depth.general >= kLoopCost.unswitch_max_depth &&
        cur_depth.peel >= kLoopCost.unswitch_max_peel_depth)
      return OpId{};
    const RegionId body = loop.region_id(0);
    int64_t scanned_ops = 0;
    if (!unswitch_count_region_ops_capped(
            m, body, kLoopCost.unswitch_max_scan_ops, &scanned_ops))
      return OpId{};
    int64_t body_nonconst_ops = 0;
    int64_t body_only_bytes = 0;
    unswitch_count_body_stats(m, body, &body_nonconst_ops, &body_only_bytes);

    DenseBitSet inside;
    lp_collect_region_defs(m, body, inside);

    DenseBitSet tried_conds;
    int candidates = 0;
    ValueId best_cond{kNone};
    UnswitchCost best_cost;

    const auto consider = [&](ValueId c) {
      if (inside.count(c.v) || consts.count(c.v) || tried_conds.count(c.v) ||
          len(m, c) != 1 || m.type(c).elem != Elem::I1)
        return;
      if (candidates >= kLoopCost.unswitch_max_candidates) return;
      tried_conds.insert(c.v);
      ++candidates;
      const UnswitchCost cost =
          estimate_unswitch(m, loop, body, c, opt.const_fold, all_fn_defs,
                            inside, consts, body_nonconst_ops, body_only_bytes);
      if (!unswitch_cost_eligible(cost, cur_depth, cur_family_copies,
                                  opt.const_fold, *byte_budget, *clone_budget))
        return;
      if (best_cond.v == kNone ||
          unswitch_better_candidate(c, cost, best_cond, best_cost)) {
        best_cond = c;
        best_cost = cost;
      }
    };
    for (OpId oi : m.region(body).ops) {
      const Op x = m.op(oi);
      const bool branch =
          x.kind == OpKind::If && x.n_regions == 2 && !(x.law & kIfPushBit);
      const bool select = opt.const_fold && x.kind == OpKind::Select &&
                          x.n_in == 3 && x.n_out == 1;
      if ((!branch && !select) || x.n_in < 1) continue;
      consider(m.in(x, 0));
      if (candidates >= kLoopCost.unswitch_max_candidates) break;
    }
    if (best_cond.v == kNone) return OpId{};

    // Preflight nested loop families: duplicating this loop doubles every
    // nested For inside its body.
    std::unordered_map<int, int> nested_fam_add;
    std::vector<RegionId> stack = {body};
    while (!stack.empty()) {
      const RegionId r = stack.back();
      stack.pop_back();
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::For && oi.v != li.v) {
          const auto dit2 = loop_depth->find(oi.v);
          if (dit2 != loop_depth->end() && dit2->second.family_id >= 0) {
            nested_fam_add[dit2->second.family_id] += 1;
          }
        }
        for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
      }
    }
    for (const auto& [fid, add_n] : nested_fam_add) {
      if ((*family_copies)[fid] + add_n > kLoopCost.unswitch_max_total_copies)
        return OpId{};
    }
    for (const auto& [fid, add_n] : nested_fam_add) {
      (*family_copies)[fid] += add_n;
    }

    UnswitchDepth next_depth = cur_depth;
    if (next_depth.family_id < 0) {
      next_depth.family_id = static_cast<int>(family_copies->size());
      family_copies->push_back(2);
    } else {
      (*family_copies)[next_depth.family_id] += 1;
    }
    if (best_cost.is_trivial_peel)
      next_depth.peel += 1;
    else
      next_depth.general += 1;

    *byte_budget -= best_cost.net_growth_bytes;
    int64_t cloned_ops = 0;
    std::unordered_map<uint32_t, int> cloned_nested_fids;
    const RegionId arms{(uint32_t)m.regions.size()};
    m.regions.resize(m.regions.size() + 2);
    vector<ValueId> loop_outs = outs_of(m, loop);
    for (uint32_t arm = 0; arm < 2; ++arm) {
      const double x = arm == 0 ? 1.0 : 0.0;
      const auto [cop, c] = new_const(m, m.type(best_cond), &x);
      DenseValueMap vmap;
      vmap.set(best_cond.v, c);
      const OpId copy = clone_op_specialize(
          m, li, vmap, best_cond, (int)arm, opt.const_fold, li.v, next_depth,
          loop_depth, family_copies, &cloned_nested_fids, &cloned_ops);
      vector<ValueId> ys;
      for (ValueId y : loop_outs) ys.push_back(vmap.at(y.v));
      m.region(RegionId{arms.v + arm}).ops = {
          cop, copy, lp_add_op(m, OpKind::Yield, 0, ys, {})};
    }
    // Account for the 2 Const(I1) + 2 Yields + 1 outer If wrapper ops.
    *clone_budget -= (cloned_ops + 5);
    vector<ValueId> outs;
    for (ValueId y : loop_outs) outs.push_back(add_value(m, m.type(y)));
    const OpId branch = lp_add_op(m, OpKind::If, 0, {best_cond}, outs);
    m.set_op_region(branch, arms, 2);
    // At once: a loop around this one may be copied later in this round,
    // and its copies must read the If's results.
    Remap rm;
    for (size_t k = 0; k < outs.size(); ++k) rm.set(loop_outs[k], outs[k]);
    apply_remap(m, fn_idx, rm);
    ++n;
    return branch;
  };
  auto region = [&](auto&& self, RegionId r) -> void {
    const vector<OpId> ops = m.region(r).ops;
    vector<OpId> out;
    out.reserve(ops.size());
    for (OpId oi : ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      const OpId branch = try_loop(oi);
      out.push_back(branch.valid() ? branch : oi);
    }
    m.region(r).ops = std::move(out);
  };
  region(region, m.functions[fn_idx].body);
  return n;
}
}  // namespace

int pass_unswitch_loops(Module& m, uint32_t fn_idx, const PassOptions& opt,
                        PassStats* stats) {
  int64_t byte_budget = kLoopCost.unswitch_budget_bytes;
  int64_t clone_budget = kLoopCost.unswitch_clone_budget_ops;
  std::unordered_map<uint32_t, UnswitchDepth> loop_depth;
  std::vector<int> family_copies;
  int total = 0;
  for (int round = 0; round < kUnswitchMaxRounds; ++round) {
    const int n = unswitch_round(m, fn_idx, opt, &byte_budget, &clone_budget,
                                 &loop_depth, &family_copies);
    if (!n) break;
    total += n;
    // One light step per round: fold the remaining flags (an inlined
    // function's early returns), and let LICM move the conditions that they
    // decided out of the loop for the next round.
    AnalysisCache C(m, fn_idx);
    C.changed(fold_control(m, fn_idx, C, stats));
    copy_propagate(m, fn_idx, C);
    if (opt.const_fold) {
      C.changed(algebraic_identities(m, fn_idx, C, opt, stats));
      C.changed(fold_constants(m, fn_idx, C, opt, stats));
    }
    if (opt.licm) {
      const int up = C.changed(run_licm(m, fn_idx, C));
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
namespace pass_detail {
// An If whose two branches hold nothing but their Yields, of values from
// outside the If or of constants that the branch defines, chooses between
// those values: each of its outputs becomes a Select of the condition and
// the two yielded values, and the constants move before it. Nothing is
// computed in either branch, so nothing can throw or differ, and the
// adjoint of an output reaches the chosen value as the If's would. A loop
// body that holds such Ifs (lowering emits one for c ? a : b, and c ? a :
// 0.0 materializes the 0.0 in its branch) then runs without a branch per
// trip. Every mode.
// Converts pure, non-throwing, side-effect-free If regions whose branches hold
// only constants or small adjoint-safe scalar arithmetic into Select ops so
// loop bodies become branch-free for kForBlock / SIMD lowering. Never hoists
// Reject, FatalError, CastOp::ToI32, IDiv/IMod, kMayThrow, or unguarded
// log/sqrt/div/pow/erfc ops, and preserves 0 * inf != NaN adjoint safety by
// allowing non-unit-partial FP ops only on finite constants or inactive data.
int ifs_to_selects(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx);
  constexpr size_t kMaxBranchOps = 8;
  const auto is_safe_pure_op = [&](OpId roi) -> bool {
    const Op x = m.op(roi);
    if (x.n_regions != 0 || (x.flags & (kEffect | kMayThrow)) != 0 ||
        op_has_dyn(m, x))
      return false;
    if (x.kind == OpKind::Const) return true;
    if (x.n_out != 1 || len(m, m.out(x, 0)) != 1) return false;
    for (int k = 0; k < x.n_in; ++k)
      if (len(m, m.in(x, k)) != 1) return false;
    bool all_data = true;
    for (int k = 0; k < x.n_in; ++k)
      all_data = all_data && !(m.type(m.in(x, k)).flags & kStaticVar);
    switch (x.kind) {
      case OpKind::Cmp:
        return x.n_in == 2 && x.sub <= (uint16_t)CmpOp::Ne;
      case OpKind::Select:
        return x.n_in == 3;
      case OpKind::Cast:
        return x.n_in == 1 && ((CastOp)x.sub == CastOp::ToF64 ||
                               (CastOp)x.sub == CastOp::ToI1);
      case OpKind::Unary: {
        if (x.n_in != 1) return false;
        const auto u = (UnaryOp)x.sub;
        if (u == UnaryOp::Neg || u == UnaryOp::INeg || u == UnaryOp::Not ||
            u == UnaryOp::IAbs || u == UnaryOp::Floor || u == UnaryOp::Ceil ||
            u == UnaryOp::Trunc || u == UnaryOp::Round)
          return true;
        return all_data && (u == UnaryOp::Square || u == UnaryOp::Fabs);
      }
      case OpKind::Binary: {
        if (x.n_in != 2) return false;
        const auto bo = (BinaryOp)x.sub;
        if (bo == BinaryOp::Add || bo == BinaryOp::Sub ||
            lp_is_int_index_bin(bo) || bo == BinaryOp::And ||
            bo == BinaryOp::Or)
          return true;
        return all_data && (bo == BinaryOp::Mul || bo == BinaryOp::Fmax ||
                            bo == BinaryOp::Fmin);
      }
      default:
        return false;
    }
  };
  int done = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::If || op.n_regions != 2 || op.n_in != 1 ||
        op.n_out == 0 || (op.flags & kEffect))
      continue;
    const Region& t = m.region(op, 0);
    const Region& e = m.region(op, 1);
    const auto safe_then_yield = [&](const Region& r) {
      return !r.ops.empty() && r.args.empty() &&
             r.ops.size() - 1 <= kMaxBranchOps &&
             std::all_of(r.ops.begin(), r.ops.end() - 1, is_safe_pure_op);
    };
    if (!safe_then_yield(t) || !safe_then_yield(e) ||
        t.ops.size() + e.ops.size() - 2 > 12 ||
        op_tree_has_dyn(m, op, I.region_has_dyn) ||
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
             vt.size() == yt.size();
      }
    }
    if (!ok) continue;
    // The branches' pure ops, then one Select per output, in place of the If.
    vector<OpId> sel;
    for (RegionId br : {op.region_id(0), op.region_id(1)}) {
      vector<OpId>& bops = m.region(br).ops;
      sel.insert(sel.end(), bops.begin(), bops.end() - 1);
      bops.erase(bops.begin(), bops.end() - 1);
    }
    for (int k = 0; k < op.n_out; ++k)
      sel.push_back(lp_add_op(m, OpKind::Select, 0,
                              {m.in(op, 0), m.in(ty, k), m.in(ey, k)},
                              {m.out(op, k)}));
    auto& ops = m.region(I.op_region[oi.v]).ops;
    const auto at = std::find(ops.begin(), ops.end(), oi);
    const auto pos = at - ops.begin();
    ops.erase(at);
    ops.insert(ops.begin() + pos, sel.begin(), sel.end());
    ++done;
  }
  return done;
}
}  // namespace pass_detail
namespace {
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
    default:
      return false;
  }
  return false;
}
}  // namespace
namespace pass_detail {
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
namespace {
// Symmetric exponential covariance fill kernel:
//   K[i, i] = diag_val
//   K[i, j] = K[j, i] = sq_alpha * exp(-sq_rho * f(x[i, j]))   (i < j)
// where f(u) = u (idata[1] == 0) or u * u (idata[1] == 1).
// in[0] = x (N*N), in[1] = sq_alpha (1), in[2] = sq_rho (1), in[3] = diag (1).
void sym_cov_exp_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  const bool is_sq = ctx.idata[1] != 0;
  const double* x = ctx.in[0].data;
  const double a = ctx.in[1].data[0];
  const double neg_rho = -ctx.in[2].data[0];
  const double diag = ctx.in[3].data[0];
  double* k = ctx.out.data;
  for (int64_t j = 0; j < n; ++j) {
    const double* xcol = x + j * n;
    double* kcol = k + j * n;
    for (int64_t i = 0; i < j; ++i) {
      const double xi = xcol[i];
      const double d = is_sq ? xi * xi : xi;
      const double v = a * std::exp(neg_rho * d);
      kcol[i] = v;
      k[j + i * n] = v;
    }
    kcol[j] = diag;
  }
}

void sym_cov_exp_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  const bool is_sq = ctx.idata[1] != 0;
  const double *x = ctx.in[0].data, *k = ctx.out.data,
               *dk = ctx.out_adj_vec.data;
  const double a = ctx.in[1].data[0], neg_rho = -ctx.in[2].data[0];
  double *dx = ctx.in_adj[0].data, *da_p = ctx.in_adj[1].data,
         *dr_p = ctx.in_adj[2].data, *dd_p = ctx.in_adj[3].data;
  const bool fast_a =
      std::isfinite(a) && std::fabs(a) >= 1e-100 && std::fabs(a) <= 1e100;
  const double inv_a = fast_a ? (1.0 / a) : 0.0;
  const double dmin = std::numeric_limits<double>::min();
  double da_num = 0.0, da_abs = 0.0, da_fb = 0.0, dr = 0.0, dd = 0.0;
  for (int64_t j = 0; j < n; ++j) {
    const double *xcol = x + j * n, *kcol = k + j * n, *dkcol = dk + j * n;
    double* dxcol = dx ? (dx + j * n) : nullptr;
    dd += dkcol[j];
    if (!dx && !da_p && !dr_p) continue;
    for (int64_t i = 0; i < j; ++i) {
      const double g = dkcol[i] + dk[j + i * n], xi = xcol[i];
      const double d = is_sq ? xi * xi : xi, v = kcol[i];
      const auto add_dr_dx = [&](double dt) {
        if (dr_p) dr += -(dt * d);
        if (dxcol) dxcol[i] += (dt * neg_rho) * (is_sq ? (2.0 * xi) : 1.0);
      };
      if (fast_a && std::isfinite(v) && std::fabs(v) >= dmin &&
          std::isfinite(g) && std::isfinite(d)) {
        const double dt = g * v;
        if (std::isfinite(dt) && (g == 0.0 || std::fabs(dt) >= dmin)) {
          if (da_p) {
            da_num += dt;
            da_abs += std::fabs(dt);
          }
          add_dr_dx(dt);
          continue;
        }
      }
      const double e = std::exp(neg_rho * d);
      if (da_p) da_fb += g * e;
      add_dr_dx((g * a) * e);
    }
  }
  if (da_p) {
    if (fast_a && (!std::isfinite(da_num) || !std::isfinite(da_abs) ||
                   (da_num != 0.0 && std::fabs(da_num) < dmin) ||
                   (da_abs > 0.0 && std::fabs(da_num) < 1e-6 * da_abs))) {
      double exact_da = 0.0;
      for (int64_t j = 0; j < n; ++j) {
        const double* xcol = x + j * n;
        const double* dkcol = dk + j * n;
        for (int64_t i = 0; i < j; ++i) {
          const double xi = xcol[i];
          const double d = is_sq ? xi * xi : xi;
          exact_da += (dkcol[i] + dk[j + i * n]) * std::exp(neg_rho * d);
        }
      }
      da_p[0] += exact_da;
    } else {
      da_p[0] += da_num * inv_a + da_fb;
    }
  }
  if (dr_p) dr_p[0] += dr;
  if (dd_p) dd_p[0] += dd;
}

LP_NOINLINE int collapse_sym_cov_exp_loops(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/true);
  auto unwrap_chk = [&](ValueId v, int64_t n) -> ValueId {
    Op op;
    return lp_def_op(m, I, v, &op) && op.kind == OpKind::CheckIndex &&
                   op.n_in == 1 && (int64_t)op.aux >= n
               ? m.in(op, 0)
               : v;
  };
  auto is_isub1 = [&](ValueId v, ValueId base, int64_t n) {
    ValueId lhs;
    return lp_is_sub_one(m, I, v, &lhs) && unwrap_chk(lhs, n) == base;
  };
  auto is_col_major = [&](ValueId v, ValueId row, ValueId col, int64_t n) {
    Op op, mul;
    if (!lp_def_bin(m, I, v, BinaryOp::IAdd, &op)) return false;
    for (int s = 0; s < 2; ++s) {
      if (!is_isub1(m.in(op, s), row, n) ||
          !lp_def_bin(m, I, m.in(op, 1 - s), BinaryOp::IMul, &mul))
        continue;
      for (int t = 0; t < 2; ++t)
        if (is_isub1(m.in(mul, t), col, n) &&
            lp_i32_const_is(m, I, m.in(mul, 1 - t), n))
          return true;
    }
    return false;
  };
  auto is_unary = [&](ValueId v, UnaryOp u, Op* out) {
    return lp_def_op(m, I, v, out) && out->kind == OpKind::Unary &&
           (UnaryOp)out->sub == u && out->n_in == 1;
  };
  auto match_outside_scalar = [&](OpId bin_oi, ValueId* sc, ValueId* other,
                                  RegionId outer_r, bool want_exp) {
    const Op op = m.op(bin_oi);
    for (int s = 0; s < 2; ++s) {
      const ValueId cand = m.in(op, s), rest = m.in(op, 1 - s);
      ValueId sv = cand;
      Op uop;
      if (want_exp) {
        if (!is_unary(rest, UnaryOp::Exp, &uop)) continue;
      } else {
        if (!is_unary(cand, UnaryOp::Neg, &uop)) continue;
        sv = m.in(uop, 0);
      }
      if (m.type(sv).rank == 0 && m.type(sv).elem == Elem::F64 &&
          !I.within(I.region_of(sv), outer_r)) {
        *sc = sv;
        *other = rest;
        return true;
      }
    }
    return false;
  };
  for (OpId outer_oi : I.ops) {
    const Op outer = m.op(outer_oi);
    RegionId outer_body_id{};
    Op oy{};
    if (outer.n_out != 1 || !lp_match_for_body(m, outer, 0xFF, true,
                                               &outer_body_id, nullptr, &oy, 2))
      continue;
    int64_t lo = 0, hi = 0;
    if (I.in_pullback[outer_body_id.v] || !for_bounds(m, I, outer, &lo, &hi) ||
        lo != 1 || hi < 1)
      continue;
    const int64_t n = hi + 1;
    const ValueId outer_out = m.out(outer, 0), k_init = m.in(outer, 2);
    if (m.type(outer_out).rank != 1 || m.type(outer_out).elem != Elem::F64 ||
        m.type(outer_out).is_dyn() || m.type(k_init).is_dyn() ||
        m.type(outer_out).size() != n * n || m.type(k_init).size() != n * n ||
        I.n_uses(outer_out) != 1 || I.users[outer_out.v].size() != 1 ||
        I.users[outer_out.v][0].second != 0)
      continue;
    const RegionId parent_reg = I.op_region[outer_oi.v];
    const OpId tail_oi = I.users[outer_out.v][0].first;
    const Op tail = m.op(tail_oi);
    if (I.op_region[tail_oi.v] != parent_reg || tail.kind != OpKind::Insert ||
        tail.n_in != 3 || tail.n_out != 1 ||
        !lp_i32_const_is(m, I, m.in(tail, 1), n * n - 1))
      continue;
    const ValueId diag_val = m.in(tail, 2);
    if (m.type(diag_val).rank != 0 || m.type(diag_val).elem != Elem::F64 ||
        I.within(I.region_of(diag_val), outer_body_id))
      continue;

    const Region& obody = m.region(outer_body_id);
    const ValueId i_iv = obody.args[0], k_out_arg = obody.args[1];
    const OpId inner_oi = lp_def_in(I, m.in(oy, 0), outer_body_id);
    if (!inner_oi.valid()) continue;
    const Op inner = m.op(inner_oi);
    RegionId inner_body_id{};
    Op iy{}, add1{};
    if (inner.n_out != 1 ||
        !lp_match_for_body(m, inner, 0xFF, true, &inner_body_id, nullptr, &iy,
                           2) ||
        !lp_def_bin(m, I, m.in(inner, 0), BinaryOp::IAdd, &add1) ||
        !((m.in(add1, 0) == i_iv && lp_i32_const_is(m, I, m.in(add1, 1), 1)) ||
          (m.in(add1, 1) == i_iv && lp_i32_const_is(m, I, m.in(add1, 0), 1))) ||
        !lp_i32_const_is(m, I, m.in(inner, 1), n))
      continue;
    auto check_insert3 = [&](OpId oi, Op* out) {
      return oi.valid() && (*out = m.op(oi)).kind == OpKind::Insert &&
             out->n_in == 3;
    };
    const OpId diag_ins_oi = lp_def_in(I, m.in(inner, 2), outer_body_id);
    Op diag_ins;
    if (!check_insert3(diag_ins_oi, &diag_ins) ||
        I.n_uses(m.in(inner, 2)) != 1 || m.in(diag_ins, 0) != k_out_arg ||
        m.in(diag_ins, 2) != diag_val ||
        !is_col_major(m.in(diag_ins, 1), i_iv, i_iv, n))
      continue;
    const bool obody_ok =
        std::all_of(obody.ops.begin(), obody.ops.end() - 1, [&](OpId oi) {
          if (oi == inner_oi || oi == diag_ins_oi) return true;
          const Op op = m.op(oi);
          return op.kind == OpKind::Const ||
                 (op.kind == OpKind::Binary &&
                  lp_is_int_index_bin((BinaryOp)op.sub));
        });
    if (!obody_ok) continue;

    const Region& ibody = m.region(inner_body_id);
    const ValueId j_iv = ibody.args[0], k_in_arg = ibody.args[1];
    const OpId k2_oi = lp_def_in(I, m.in(iy, 0), inner_body_id);
    Op k2, k1;
    if (!check_insert3(k2_oi, &k2) || !is_col_major(m.in(k2, 1), j_iv, i_iv, n))
      continue;
    const OpId k1_oi = lp_def_in(I, m.in(k2, 0), inner_body_id);
    if (!check_insert3(k1_oi, &k1) || m.in(k1, 0) != k_in_arg ||
        !is_col_major(m.in(k1, 1), i_iv, j_iv, n))
      continue;
    auto is_col_extract = [&](ValueId v, ValueId row, ValueId col, OpId* oi_out,
                              Op* op_out) {
      const OpId d = I.def(v);
      if (!d.valid()) return false;
      const Op op = m.op(d);
      if (op.kind != OpKind::Extract || op.n_in != 2 ||
          !is_col_major(m.in(op, 1), row, col, n))
        return false;
      if (oi_out) *oi_out = d;
      if (op_out) *op_out = op;
      return true;
    };
    const ValueId kv = m.in(k1, 2), mir_v = m.in(k2, 2);
    OpId mir_d{}, xd{};
    Op mir_op, xd_op;
    if (mir_v != kv && (!is_col_extract(mir_v, i_iv, j_iv, &mir_d, &mir_op) ||
                        m.in(mir_op, 0) != m.out(k1, 0)))
      continue;
    Op mul_op, dd_op;
    ValueId sq_alpha{}, exp_v{}, sq_rho{}, d_val{};
    if (!lp_def_bin(m, I, kv, BinaryOp::Mul, &mul_op) ||
        !match_outside_scalar(I.def(kv), &sq_alpha, &exp_v, outer_body_id,
                              true))
      continue;
    const ValueId exp_arg = m.in(m.op(I.def(exp_v)), 0);
    if (!lp_def_bin(m, I, exp_arg, BinaryOp::Mul, &mul_op) ||
        !match_outside_scalar(I.def(exp_arg), &sq_rho, &d_val, outer_body_id,
                              false))
      continue;
    const bool is_sq = is_unary(d_val, UnaryOp::Square, &dd_op);
    if (!is_col_extract(is_sq ? m.in(dd_op, 0) : d_val, i_iv, j_iv, &xd,
                        &xd_op))
      continue;
    const ValueId x = m.in(xd_op, 0);
    if (m.type(x).rank != 1 || m.type(x).elem != Elem::F64 ||
        m.type(x).is_dyn() || m.type(x).size() != n * n ||
        I.within(I.region_of(x), outer_body_id))
      continue;

    const bool ibody_ok =
        std::all_of(ibody.ops.begin(), ibody.ops.end() - 1, [&](OpId oi) {
          if (oi == k1_oi || oi == k2_oi) return true;
          const Op op = m.op(oi);
          if (op.kind == OpKind::CheckIndex)
            return op.n_in == 1 && (int64_t)op.aux >= n && m.in(op, 0) == j_iv;
          if (op.kind == OpKind::Binary)
            return lp_is_int_index_bin((BinaryOp)op.sub) ||
                   (BinaryOp)op.sub == BinaryOp::Mul;
          if (op.kind == OpKind::Unary)
            return (UnaryOp)op.sub == UnaryOp::Neg ||
                   (UnaryOp)op.sub == UnaryOp::Exp ||
                   (UnaryOp)op.sub == UnaryOp::Square;
          if (op.kind == OpKind::Extract)
            return oi == xd || (mir_d.valid() && oi == mir_d);
          return op.kind == OpKind::Const;
        });
    if (!ibody_ok) continue;

    const uint8_t act_mask =
        (uint8_t)((I.act(x) ? 1u : 0u) | (I.act(sq_alpha) ? 2u : 0u) |
                  (I.act(sq_rho) ? 4u : 0u) | (I.act(diag_val) ? 8u : 0u));
    KernelSite s;
    s.n_in = 4;
    s.forward = &sym_cov_exp_fwd;
    s.backward = act_mask ? &sym_cov_exp_bwd : nullptr;
    s.primal_read_mask = 0x47u;
    s.adjoint_mask = act_mask;
    s.may_throw = false;
    s.noexcept_call = true;
    s.in_len[0] = s.out_len = n * n;
    s.in_len[1] = s.in_len[2] = s.in_len[3] = 1;
    s.idata = {static_cast<int32_t>(n), is_sq ? 1 : 0};
    const OpId call_oi =
        lp_add_op(m, OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                  {x, sq_alpha, sq_rho, diag_val}, {m.out(tail, 0)},
                  push_site(m, std::move(s)));
    vector<OpId> new_pops;
    new_pops.reserve(m.region(parent_reg).ops.size());
    for (OpId po : m.region(parent_reg).ops)
      if (po != outer_oi) new_pops.push_back(po == tail_oi ? call_oi : po);
    m.region(parent_reg).ops = std::move(new_pops);
    return 1;
  }
  return 0;
}
}  // namespace

int collapse_idempotent_loops(Module& m, uint32_t fn_idx, PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
  int n = 0;
  for (OpId oi : I.ops) {
    const Op loop = m.op(oi);
    RegionId body_r{};
    OpId yield_op{};
    Op y{};
    if (!lp_match_for_body(m, loop, 0, true, &body_r, &yield_op, &y) ||
        loop.law != 0 || loop.n_out == 0)
      continue;
    const Region& body = m.region(body_r);
    if (I.n_uses(body.args[0]) != 0) continue;
    bool ok = true;
    for (size_t k = 0; ok && k + 1 < body.ops.size(); ++k) {
      const Op op = m.op(body.ops[k]);
      bool active = false;
      for (int o = 0; o < op.n_out; ++o) active = active || I.act(m.out(op, o));
      ok = op.n_regions == 0 && pure_kind(m, op) &&
           (!active || unit_partials(op));
    }
    for (int c = 0; ok && c < loop.n_out; ++c) {
      const ValueId arg = body.args[(size_t)c + 1];
      std::set<int64_t> written, read;
      ValueId cur = m.in(y, c);
      OpId first{};
      while (ok && cur != arg) {
        const OpId d = lp_def_in(I, cur, loop.region_id(0));
        if (!d.valid() || !single_element_insert(m, m.op(d)) ||
            I.n_uses(cur) != 1) {
          ok = false;
          break;
        }
        const Op w = m.op(d);
        const int64_t k =
            const_flat_index(m, I, w, 1, w.n_in - 2, m.type(m.in(w, 0)));
        if (k < 0) ok = false;
        written.insert(k);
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
      vector<ValueId> ins = ins_of(m, loop);
      ins[0] = ins[1] = c.second;
      set_ins(m, oi, ins);
      pops.insert(at, c.first);
    } else {
      // At most one trip: hi' = hi > lo ? lo : hi, unless the loop has that
      // form already (an earlier round).
      const ValueId l = m.in(loop, 0), h = m.in(loop, 1);
      Op hsop, hcop;
      if (lp_def_op(m, I, h, &hsop) && hsop.kind == OpKind::Select &&
          m.in(hsop, 1) == l && lp_def_op(m, I, m.in(hsop, 0), &hcop) &&
          hcop.kind == OpKind::Cmp && (CmpOp)hcop.sub == CmpOp::Gt &&
          m.in(hcop, 1) == l && m.in(hcop, 0) == m.in(hsop, 2))
        continue;
      vector<OpId> pre;
      const ValueId gt = lp_emit_cmp_i32(m, pre, CmpOp::Gt, h, l, Elem::I1);
      const ValueId h1 =
          lp_emit_val_op(m, pre, OpKind::Select, 0, {gt, l, h}, m.type(h));
      m.operands[m.op(oi).first_in + 1] = h1;
      pops.insert(at, pre.begin(), pre.end());
    }
    ++n;
  }
  for (int round = 0; round < 4; ++round) {
    const int sc = collapse_sym_cov_exp_loops(m, fn_idx);
    if (!sc) break;
    n += sc;
  }
  if (stats) stats->loops_collapsed += n;
  return n;
}
}  // namespace pass_detail

int pass_detail_ifs_to_selects(Module& m, uint32_t fn_idx) {
  return ifs_to_selects(m, fn_idx);
}

int pass_detail_mark_block_loops(Module& m, uint32_t fn_idx) {
  return mark_block_loops(m, fn_idx);
}

namespace {
// ---------------------------------------------------------------------------
// Unified loop fusion and consumer-sinking pass (pass_fuse_loops).
//
// Consolidates three formerly separate passes onto shared loop predicates and
// a single post-fusion cleanup cycle:
//   1. Check-loop merging (kFuseCheckLoops): adjacent same-bound For(>=48
//      trips) check + reduction loops where at most one rejects and the pure
//      loop cannot throw anywhere.
//   2. Producer-loop fusion (kFuseProducerLoops): single-use fresh-assignment
//      producer For loops cloned directly into a matching-trip consuming For.
//   3. Elementwise sinking (kFuseElementwise): pure elementwise Stage::Gradient
//      vectors whose uses are all Extracts inside non-nested For loops
//      (preserving len >= kUnaryKernelMinLen SIMD unary vector kernels and
//      pairwise-broadcast branch guards).

bool fuse_reject_only_if(const Module& m, const Op& op) {
  if (op.kind != OpKind::If || op.n_out != 0) return false;
  bool rejects = false;
  for (int r = 0; r < op.n_regions; ++r)
    for (OpId oi : m.region(op.region_id(r)).ops) {
      const OpKind k = m.op(oi).kind;
      if (k == OpKind::Reject)
        rejects = true;
      else if (k != OpKind::Const && k != OpKind::Yield)
        return false;
    }
  return rejects;
}

enum class FuseTripKind { Pure, Rejects, Other };

FuseTripKind fuse_trip_kind(const Module& m, const FnInfo& I, OpId loop_oi) {
  const Region& body = m.region(m.op(loop_oi), 0);
  bool rejects = false;
  for (size_t k = 0; k + 1 < body.ops.size(); ++k) {
    const Op x = m.op(body.ops[k]);
    if (fuse_reject_only_if(m, x)) {
      rejects = true;
      continue;
    }
    if (x.n_regions != 0 || !pure_kind(m, x) || op_is_pinned(x) ||
        op_may_throw_at(m, I, x, loop_oi))
      return FuseTripKind::Other;
    for (int j = 0; j < x.n_out; ++j)
      if (len(m, m.out(x, j)) != 1) return FuseTripKind::Other;
  }
  return rejects ? FuseTripKind::Rejects : FuseTripKind::Pure;
}

bool fuse_body_can_ever_throw(const Module& m, OpId loop_oi) {
  const Region& body = m.region(m.op(loop_oi), 0);
  for (size_t k = 0; k + 1 < body.ops.size(); ++k)
    if (op_can_ever_throw(m, m.op(body.ops[k]))) return true;
  return false;
}

bool fuse_same_bound(const Module& m, const FnInfo& I, ValueId a, ValueId b) {
  if (a == b) return true;
  double x = 0.0, y = 0.0;
  return const_scalar(m, I, a, &x) && const_scalar(m, I, b, &y) && x == y;
}

bool fuse_find_enclosing_for(const Module& m, const FnInfo& I, OpId use_oi,
                             RegionId stop_r, OpId* out_loop,
                             OpId* out_top = nullptr) {
  RegionId r = I.op_region[use_oi.v];
  OpId loop_oi{}, top_oi{};
  while (r.valid() && r != stop_r) {
    const OpId owner = I.region_owner[r.v];
    if (!owner.valid()) return false;
    const OpKind kind = m.op(owner).kind;
    if (kind == OpKind::For) {
      if (loop_oi.valid()) return false;
      loop_oi = owner;
    } else if (kind != OpKind::If) {
      return false;
    }
    top_oi = owner;
    r = I.region_parent[r.v];
  }
  if (r != stop_r || !loop_oi.valid()) return false;
  *out_loop = loop_oi;
  if (out_top) *out_top = top_oi;
  return true;
}

bool fuse_reads_any(const Module& m, RegionId r, const DenseBitSet& vs) {
  bool hit = false;
  walk_region(m, r, [&](OpId oi, RegionId) {
    const Op x = m.op(oi);
    for (int k = 0; k < x.n_in && !hit; ++k) hit = vs.count(m.in(x, k).v) > 0;
  });
  return hit;
}

constexpr int64_t kFuseMinCheckMergeTrips =
    kLoopCost.fuse_min_check_merge_trips;

bool fuse_try_merge_check_pair(Module& m, const FnInfo& I, RegionId r, size_t i,
                               size_t j) {
  const vector<OpId>& ops = m.region(r).ops;
  const OpId a_oi = ops[i], b_oi = ops[j];
  const Op a = m.op(a_oi), b = m.op(b_oi);
  if (!lp_is_plain_for(m, a) || !lp_is_plain_for(m, b)) return false;
  if (!fuse_same_bound(m, I, m.in(a, 0), m.in(b, 0)) ||
      !fuse_same_bound(m, I, m.in(a, 1), m.in(b, 1)))
    return false;
  int64_t lo = 0, hi = -1;
  if (for_bounds(m, I, a, &lo, &hi) && hi - lo + 1 < kFuseMinCheckMergeTrips)
    return false;
  const FuseTripKind ka = fuse_trip_kind(m, I, a_oi);
  const FuseTripKind kb = fuse_trip_kind(m, I, b_oi);
  if (ka == FuseTripKind::Other || kb == FuseTripKind::Other ||
      (ka == FuseTripKind::Rejects && kb == FuseTripKind::Rejects))
    return false;
  if ((ka == FuseTripKind::Pure && fuse_body_can_ever_throw(m, a_oi)) ||
      (kb == FuseTripKind::Pure && fuse_body_can_ever_throw(m, b_oi)))
    return false;
  if (2 + (size_t)a.n_out + (size_t)b.n_out > UINT16_MAX) return false;
  if (a.n_out == 0 && ka != FuseTripKind::Rejects) return false;
  if (b.n_out == 0 && kb != FuseTripKind::Rejects) return false;
  if (a.n_out == 0 && b.n_out == 0) return false;
  for (OpId lid : {a_oi, b_oi})
    if (m.op(lid).n_out > 0 && !match_reduce_loop(m, lid, nullptr, &I.def_op))
      return false;
  DenseBitSet a_outs;
  lp_collect_outs(m, a, a_outs);
  for (int k = 0; k < b.n_in; ++k)
    if (a_outs.count(m.in(b, k).v)) return false;
  if (fuse_reads_any(m, b.region_id(0), a_outs)) return false;

  const Region ra = m.region(a, 0), rb = m.region(b, 0);
  const ValueId iv = ra.args[0], iv_b = rb.args[0];
  walk_region(m, b.region_id(0), [&](OpId oi, RegionId) {
    const Op x = m.op(oi);
    for (int k = 0; k < x.n_in; ++k)
      if (m.operands[x.first_in + (uint32_t)k] == iv_b)
        m.operands[x.first_in + (uint32_t)k] = iv;
  });
  const Op ya = m.op(ra.ops.back()), yb = m.op(rb.ops.back());
  vector<ValueId> yields = ins_of(m, ya), ins = {m.in(a, 0), m.in(a, 1)}, outs,
                  args = {iv};
  for (ValueId v : ins_of(m, yb)) yields.push_back(v);
  const auto append_loop = [&](const Op& lp, const Region& rg) {
    for (int k = 0; k < lp.n_out; ++k) {
      ins.push_back(m.in(lp, 2 + k));
      outs.push_back(m.out(lp, k));
      args.push_back(rg.args[1 + (size_t)k]);
    }
  };
  append_loop(a, ra);
  append_loop(b, rb);
  vector<OpId> body(ra.ops.begin(), ra.ops.end() - 1);
  body.insert(body.end(), rb.ops.begin(), rb.ops.end() - 1);
  body.push_back(lp_add_op(m, OpKind::Yield, 0, yields, {}));
  const RegionId nr = lp_new_region(m, std::move(args), std::move(body));
  const OpId merged = lp_new_for(m, ins, outs, nr, (uint8_t)(a.law & b.law),
                                 (uint8_t)(a.flags | b.flags));
  for (RegionId old : {a.region_id(0), b.region_id(0)}) {
    m.region(old).args.clear();
    m.region(old).ops.clear();
  }
  vector<OpId>& rops = m.region(r).ops;
  rops[j] = merged;
  rops.erase(rops.begin() + (ptrdiff_t)i);
  return true;
}

int fuse_check_loops_impl(Module& m, uint32_t fn_idx) {
  int merged = 0;
  for (bool again = true; again;) {
    again = false;
    const FnInfo I = analyze(m, fn_idx, false);
    vector<RegionId> changed;
    DenseBitSet a_outs;
    for (RegionId r : I.regions) {
      bool stale = false;
      for (RegionId c : changed) stale = stale || I.within(r, c);
      if (stale) continue;
      const vector<OpId> ops = m.region(r).ops;
      bool done = false;
      for (size_t i = 0; i < ops.size() && !done; ++i) {
        const Op a = m.op(ops[i]);
        if (a.kind != OpKind::For || op_tree_has_dyn(m, a, I.region_has_dyn))
          continue;
        a_outs.clear();
        lp_collect_outs(m, a, a_outs);
        size_t j = i + 1;
        for (; j < ops.size(); ++j) {
          const Op x = m.op(ops[j]);
          if (x.kind == OpKind::For) break;
          bool movable =
              x.n_regions == 0 && pure_kind(m, x) && !op_can_ever_throw(m, x);
          for (int k = 0; k < x.n_in && movable; ++k)
            movable = a_outs.count(m.in(x, k).v) == 0;
          if (!movable) {
            j = ops.size();
            break;
          }
        }
        if (j < ops.size() && fuse_try_merge_check_pair(m, I, r, i, j)) {
          again = done = true;
          changed.push_back(r);
          ++merged;
        }
      }
    }
  }
  return merged;
}

int fuse_producer_loops_impl(Module& m, uint32_t fn_idx) {
  if (m.functions[fn_idx].role != FunctionRole::LogProb) return 0;
  int fused = 0;
  for (int round = 0; round < 16; ++round) {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    const Function& fn = m.functions[fn_idx];
    bool did = false;
    vector<size_t> consumer_idx(m.num_ops(), ~size_t{0});
    vector<uint32_t> consumer_idx_keys;
    for (OpId p_oi : I.ops) {
      const Op p_op = m.op(p_oi);
      int64_t p_lo = 0, trip = 0;
      RegionId p_body{};
      OpId ins_oi{};
      bool body_has_heavy = false;
      if (op_tree_has_dyn(m, p_op, I.region_has_dyn) ||
          !lp_is_fresh_prod_for(m, I, fn, p_op, &p_lo, &trip, &p_body, nullptr,
                                &ins_oi, &body_has_heavy))
        continue;
      const ValueId p_out = m.out(p_op, 0);
      const Type& pt = m.type(p_out);
      const ValueId p_iv = m.region(p_body).args[0];
      const ValueId val_p = m.in(m.op(ins_oi), 2);
      if (!lp_is_f64_scalar(m, val_p)) continue;

      const auto pusers = I.users[p_out.v];
      if (pusers.empty()) continue;
      const RegionId parent_r = I.op_region[p_oi.v];
      const auto& pops = m.region(parent_r).ops;
      const auto p_it = std::find(pops.begin(), pops.end(), p_oi);
      if (p_it == pops.end()) continue;

      struct ConsumerLoop {
        OpId loop_oi;
        int64_t lo = 0;
        vector<OpId> ext_ops;
      };
      vector<ConsumerLoop> consumers;
      for (uint32_t ck : consumer_idx_keys) consumer_idx[ck] = ~size_t{0};
      consumer_idx_keys.clear();
      auto check_consumer = [&](OpId uoi, uint16_t uarg) -> bool {
        if (uarg != 0) return false;
        const Op u = m.op(uoi);
        if (u.kind != OpKind::Extract || u.n_in != 2 || u.n_out != 1 ||
            len(m, m.out(u, 0)) != 1)
          return false;
        // Walk up through enclosing If arms to find the owning For loop in
        // parent_r (matching fuse_elementwise_into_loops_impl so densities
        // inlined into check + If-guarded fast/slow loops all fuse).
        OpId owner{}, top_in_parent{};
        if (!fuse_find_enclosing_for(m, I, uoi, parent_r, &owner,
                                     &top_in_parent) ||
            (m.op(owner).law & kForReverse) ||
            I.op_region[uoi.v] != m.op(owner).region_id(0))
          return false;
        const auto c_it = std::find(pops.begin(), pops.end(), top_in_parent);
        int64_t c_lo = 0, c_hi = -1;
        if (c_it == pops.end() || p_it >= c_it ||
            !for_bounds(m, I, m.op(owner), &c_lo, &c_hi) ||
            c_hi - c_lo + 1 != trip)
          return false;
        if (!lp_is_unit_affine(m, I, u, 1, 1, pt,
                               m.region(m.op(owner), 0).args[0], c_lo))
          return false;
        if (owner.v >= consumer_idx.size())
          consumer_idx.resize(owner.v + 1, ~size_t{0});
        if (consumer_idx[owner.v] == ~size_t{0}) {
          consumer_idx[owner.v] = consumers.size();
          consumer_idx_keys.push_back(owner.v);
          consumers.push_back(ConsumerLoop{owner, c_lo, {uoi}});
        } else {
          consumers[consumer_idx[owner.v]].ext_ops.push_back(uoi);
        }
        return true;
      };
      const bool users_ok = std::all_of(
          pusers.begin(), pusers.end(),
          [&](const auto& u) { return check_consumer(u.first, u.second); });
      if (!users_ok || consumers.empty()) continue;
      // Avoid duplicating heavy transcendental ops (e.g. pow/exp/log) across
      // multiple consumer loops (such as a density's finite-check loop and its
      // evaluation loop); keep the materialized producer buffer instead so each
      // expensive element is computed once.
      if (body_has_heavy && consumers.size() > 1) continue;

      const vector<OpId> p_body_ops = m.region(p_body).ops;
      Remap rm;
      bool all_cloned = true;
      for (const ConsumerLoop& cl : consumers) {
        const RegionId c_body = m.op(cl.loop_oi).region_id(0);
        const ValueId c_iv = m.region(c_body).args[0];
        DenseBitSet ext_set;
        for (OpId eoi : cl.ext_ops) ext_set.insert(eoi.v);
        const vector<OpId> old_cops = m.region(c_body).ops;
        const auto f_it =
            std::find_if(old_cops.begin(), old_cops.end(),
                         [&](OpId x) { return ext_set.count(x.v); });
        if (f_it == old_cops.end()) {
          all_cloned = false;
          break;
        }
        const size_t first_ext = (size_t)(f_it - old_cops.begin());

        DenseValueMap vmap;
        vector<OpId> cloned;
        const int64_t shift = p_lo - cl.lo;
        bool need_shifted = false;
        ValueId shifted_v{};
        if (shift == 0) {
          vmap[p_iv.v] = c_iv;
        } else {
          // Fold affine index expressions (p_iv + k) / (p_iv - k) directly
          // against `c_iv + (p_lo - c_lo)` so unit-stride Extracts keep the
          // bare consumer induction variable `c_iv` instead of `(c_iv+1)-1`.
          shifted_v = add_value(m, Type::scalar(Elem::I32));
          vmap[p_iv.v] = shifted_v;
        }
        for (size_t j = 0; j + 1 < p_body_ops.size(); ++j) {
          const OpId boi = p_body_ops[j];
          if (boi == ins_oi) continue;
          const Op bop = m.op(boi);
          if (shift != 0 && bop.kind == OpKind::Binary && bop.n_in == 2 &&
              bop.n_out == 1 && m.type(m.out(bop, 0)).elem == Elem::I32 &&
              m.in(bop, 0) == p_iv &&
              ((BinaryOp)bop.sub == BinaryOp::IAdd ||
               (BinaryOp)bop.sub == BinaryOp::ISub)) {
            double k_val = 0.0;
            if (const_scalar(m, I, m.in(bop, 1), &k_val) &&
                std::trunc(k_val) == k_val && std::abs(k_val) <= 1e9) {
              const int64_t net = shift + ((BinaryOp)bop.sub == BinaryOp::IAdd
                                               ? static_cast<int64_t>(k_val)
                                               : -static_cast<int64_t>(k_val));
              if (net == 0) {
                vmap[m.out(bop, 0).v] = c_iv;
                continue;
              }
            }
          }
          for (int k = 0; k < bop.n_in; ++k) {
            if (m.in(bop, k) == p_iv) need_shifted = true;
          }
          cloned.push_back(clone_op(m, boi, vmap));
        }
        if (shift != 0 && need_shifted) {
          const auto [sci, scv] = lp_new_i32(m, shift);
          const OpId sh_op =
              lp_add_op(m, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                        {c_iv, scv}, {shifted_v});
          cloned.insert(cloned.begin(), {sci, sh_op});
        }
        const ValueId new_val = vmap.get_or(val_p.v, val_p);

        vector<OpId> new_cops;
        new_cops.reserve(old_cops.size() + cloned.size());
        for (size_t i = 0; i < old_cops.size(); ++i) {
          if (i == first_ext)
            new_cops.insert(new_cops.end(), cloned.begin(), cloned.end());
          if (ext_set.count(old_cops[i].v)) continue;
          new_cops.push_back(old_cops[i]);
        }
        m.region(c_body).ops = std::move(new_cops);

        for (OpId eoi : cl.ext_ops) rm.set(m.out(m.op(eoi), 0), new_val);
      }
      if (!all_cloned) continue;

      apply_remap(m, fn_idx, rm);

      vector<OpId>& mut_pops = m.region(parent_r).ops;
      mut_pops.erase(std::find(mut_pops.begin(), mut_pops.end(), p_oi));

      ++fused;
      did = true;
      break;
    }
    if (!did) break;
  }
  return fused;
}

bool fuse_is_pure_elementwise_producer(const Op& op) {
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

bool fuse_is_cheap_algebraic_producer(const Op& op) {
  if (op.kind == OpKind::Binary) {
    const auto b = (BinaryOp)op.sub;
    return lp_is_add_sub_mul(b) || b == BinaryOp::Div;
  }
  if (op.kind == OpKind::Unary) {
    const auto u = (UnaryOp)op.sub;
    return u == UnaryOp::Neg || u == UnaryOp::Square || u == UnaryOp::Fabs;
  }
  return op.kind == OpKind::Broadcast ||
         (op.kind == OpKind::Ternary && (TernaryOp)op.sub == TernaryOp::Fma);
}

int fuse_elementwise_into_loops_impl(Module& m, uint32_t fn_idx,
                                     PassStats* stats) {
  if (is_post_ad_role(m.functions[fn_idx].role)) return 0;

  constexpr int kMaxRounds = 6;
  constexpr int kMaxFusedOps = 16;
  constexpr uint32_t kMaxCheapUses = 5;

  int total_substituted = 0;
  vector<uint32_t> extract_root(m.types.size(), UINT32_MAX);
  vector<int> root_fused_ops(m.types.size(), 0);

  auto root_of = [&](uint32_t v) -> uint32_t {
    return (v < extract_root.size() && extract_root[v] != UINT32_MAX)
               ? extract_root[v]
               : v;
  };

  for (int round = 0; round < kMaxRounds; ++round) {
    const FnInfo I = analyze(m, fn_idx);
    const StageMap stage(m, fn_idx);
    vector<OpId> subst_ext(m.num_ops());
    vector<uint8_t> affected_seen(m.regions.size(), 0);
    vector<uint32_t> affected_regions;
    int round_producers = 0;

    for (OpId prod_oi : I.ops) {
      const Op prod = m.op(prod_oi);
      if (!fuse_is_pure_elementwise_producer(prod)) continue;

      const ValueId vec = m.out(prod, 0);
      const Type vt = m.type(vec);
      if (vt.rank != 1 || vt.elem != Elem::F64) continue;
      const int64_t vec_len = vt.size();
      if (vec_len <= 1) continue;

      // Preserve long Unary ops (len >= kUnaryKernelMinLen) that lower to SIMD
      // vector kernels (e.g. Exp -> OP_EXPV) instead of fusing scalar calls
      // into loops. Cheap algebraic unary ops (Neg, Square, Fabs) still fuse.
      UnaryKernel uk;
      if (prod.kind == OpKind::Unary && vec_len >= kUnaryKernelMinLen &&
          !fuse_is_cheap_algebraic_producer(prod) && unary_kernel(prod, &uk))
        continue;

      if (stage.of(vec).kind != Stage::Gradient) continue;

      const uint32_t n_uses = I.n_uses(vec);
      if (n_uses == 0) continue;
      const bool is_div =
          prod.kind == OpKind::Binary && (BinaryOp)prod.sub == BinaryOp::Div;
      if (is_div) {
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
        if (n_uses > kMaxCheapUses || !fuse_is_cheap_algebraic_producer(prod))
          continue;
      }

      bool ins_ok = true;
      bool has_vec_in = false;
      for (int k = 0; k < prod.n_in; ++k) {
        const ValueId in_k = m.in(prod, k);
        const Type it = m.type(in_k);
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
      if (prod.kind == OpKind::Broadcast && !lp_is_f64_scalar(m, m.in(prod, 0)))
        continue;

      const RegionId def_r = I.op_region[prod_oi.v];
      const auto uses = I.users[vec.v];
      if (uses.size() != n_uses) continue;

      auto check_ext_use = [&](OpId use_oi, uint16_t op_idx) -> bool {
        if (op_idx != 0) return false;
        const Op ext = m.op(use_oi);
        if (ext.kind != OpKind::Extract || ext.n_in != 2 || ext.n_out != 1)
          return false;
        const ValueId ext_out = m.out(ext, 0);
        if (!lp_is_f64_scalar(m, ext_out) || len(m, m.in(ext, 1)) != 1 ||
            ((ext.flags & kMayThrow) != 0 && !has_vec_in))
          return false;
        const uint32_t rv = root_of(ext_out.v);
        if (rv < root_fused_ops.size() && root_fused_ops[rv] >= kMaxFusedOps)
          return false;
        OpId loop_oi{};
        if (!fuse_find_enclosing_for(m, I, use_oi, def_r, &loop_oi))
          return false;
        const bool is_pairwise_bcast =
            lp_is_unspread_arith(prod, true, vec_len) &&
            (len(m, m.in(prod, 0)) == 1 || len(m, m.in(prod, 1)) == 1);
        if (is_pairwise_bcast) {
          const RegionId lbody = m.op(loop_oi).region_id(0);
          if (I.op_region[use_oi.v] != lbody) return false;
          for (OpId boi : m.region(lbody).ops)
            if (m.op(boi).kind == OpKind::If && m.op(boi).n_out > 0)
              return false;
        }
        int64_t lo = 0, hi = -1;
        return for_bounds(m, I, m.op(loop_oi), &lo, &hi) &&
               ((hi >= lo) ? (hi - lo + 1) : 0) <= vec_len;
      };
      const bool all_uses_ok = std::all_of(
          uses.begin(), uses.end(),
          [&](const auto& u) { return check_ext_use(u.first, u.second); });
      if (!all_uses_ok) continue;

      for (const auto& [use_oi, _] : uses) {
        subst_ext[use_oi.v] = prod_oi;
        const uint32_t rid = I.op_region[use_oi.v].v;
        if (!affected_seen[rid]) {
          affected_seen[rid] = 1;
          affected_regions.push_back(rid);
        }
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
        if (oi.v >= subst_ext.size() || !subst_ext[oi.v].valid()) {
          m.region(r).ops.push_back(oi);
          continue;
        }
        const Op ext = m.op(oi);
        const Op prod = m.op(subst_ext[oi.v]);
        const ValueId idx = m.in(ext, 1);
        const ValueId ext_out = m.out(ext, 0);
        const uint8_t ext_flags = (uint8_t)(ext.flags & kMayThrow);
        const uint32_t root = root_of(ext_out.v);
        lp_set_at(
            root_fused_ops, root,
            (root < root_fused_ops.size() ? root_fused_ops[root] : 0) + 1);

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
          int dup = -1;
          for (int j = 0; j < k && dup < 0; ++j)
            if (m.in(prod, j) == in_k) dup = j;
          if (dup >= 0) {
            new_ins.push_back(new_ins[(size_t)dup]);
            continue;
          }
          Type et = Type::scalar(m.type(in_k).elem);
          et.flags = (uint8_t)(m.type(in_k).flags & (kStaticVar | kData));
          const ValueId e =
              b.emit1(OpKind::Extract, 0, {in_k, idx}, et, 0u, 0u, ext_flags);
          lp_set_at(extract_root, e.v, root, UINT32_MAX);
          new_ins.push_back(e);
        }
        b.emit(prod.kind, prod.sub, new_ins, {ext_out}, prod.aux, prod.law,
               prod.flags);
      }
    }

    total_substituted += round_producers;
    pass_dce_and_cleanup(m, fn_idx, stats);
  }
  return total_substituted;
}

// Hoist pure non-throwing heavy F64 cones shared by >= 2 sibling static loops.
int hoist_shared_loop_cones(Module& m, uint32_t fn_idx) {
  if (is_post_ad_role(m.functions[fn_idx].role)) return 0;
  const FnInfo I = analyze(m, fn_idx, false);
  struct LR {
    size_t pos;
    RegionId body;
    ValueId iv;
    int64_t lo, hi;
  };
  struct GRef {
    size_t li;
    OpId op;
    ValueId ix;
  };
  std::vector<uint8_t> cov(m.num_ops(), 0);
  std::vector<int64_t> memo(m.types.size(), 0);
  std::vector<ValueId> memo_ix(m.types.size());
  std::vector<uint32_t> touched;
  std::map<vector<uint64_t>, uint64_t> intern;
  auto out_of = [&](RegionId r, ValueId v) {
    const auto& a = m.region(r).args;
    return !lp_def_in(I, v, r).valid() &&
           std::find(a.begin(), a.end(), v) == a.end();
  };
  auto id_of = [&](auto&& self, const LR& lr, ValueId v, int d) -> int64_t {
    if (d > 64 || v == lr.iv || v.v >= memo.size()) return -1;
    if (memo[v.v] != 0) return memo[v.v];
    touched.push_back(v.v);
    const OpId oi = lp_def_in(I, v, lr.body);
    auto put = [&](vector<uint64_t> node, ValueId ix) -> int64_t {
      memo_ix[v.v] = ix;
      return memo[v.v] =
                 (int64_t)intern.emplace(std::move(node), intern.size() + 1)
                     .first->second;
    };
    if (!oi.valid())
      return out_of(lr.body, v) ? put({2, v.v}, {}) : (memo[v.v] = -1);
    const Op op = m.op(oi);
    if (op.n_regions || op.n_out != 1 || len(m, v) != 1 ||
        (op.kind != OpKind::Extract && op_is_pinned(op)) ||
        (op.flags & (kEffect | kKeepUnread | kRequiresCompensatedAdjoint)))
      return memo[v.v] = -1;
    if (op.kind == OpKind::Const)
      return put({3, (uint64_t)m.type(v).elem, bits_of(m.pool[op.aux])}, {});
    if (op.kind == OpKind::Extract) {
      const Type ct = m.type(m.in(op, 0));
      if (op.n_in != 2 || !out_of(lr.body, m.in(op, 0)) || ct.rank != 1 ||
          ct.size() != lr.hi - lr.lo + 1 ||
          !lp_is_unit_affine(m, I, op, 1, 1, ct, lr.iv, lr.lo))
        return memo[v.v] = -1;
      return put({4, m.in(op, 0).v, (uint64_t)ct.elem}, m.in(op, 1));
    }
    if (op.kind < OpKind::Unary || op.kind > OpKind::Cast ||
        op_can_ever_throw(m, op))
      return memo[v.v] = -1;
    vector<uint64_t> node{
        5,
        (uint64_t)op.kind | ((uint64_t)op.sub << 16) | ((uint64_t)op.law << 32),
        op.aux, (uint64_t)m.type(v).elem};
    ValueId ix{};
    for (int j = 0; j < op.n_in; ++j) {
      const ValueId cj = m.in(op, j);
      const int64_t cid = self(self, lr, cj, d + 1);
      if (cid <= 0) return memo[v.v] = -1;
      node.push_back((uint64_t)cid);
      if (!ix.valid()) ix = memo_ix[cj.v];
    }
    return put(std::move(node), ix);
  };
  auto mark = [&](auto&& self, RegionId br, OpId oi) -> void {
    if (oi.v >= cov.size() || cov[oi.v]) return;
    cov[oi.v] = 1;
    const Op op = m.op(oi);
    for (int j = 0; j < op.n_in; ++j)
      if (const OpId d = lp_def_in(I, m.in(op, j), br); d.valid())
        self(self, br, d);
  };
  int changed = 0;
  for (RegionId r : I.regions) {
    vector<OpId> ops = m.region(r).ops;
    vector<LR> lrs;
    for (size_t i = 0; i < ops.size(); ++i) {
      const Op op = m.op(ops[i]);
      int64_t lo = 0, hi = -1;
      if (lp_is_plain_for(m, op) && for_bounds(m, I, op, &lo, &hi) &&
          hi - lo + 1 >= 16 && hi - lo + 1 <= (1 << 20))
        lrs.push_back({i, op.region_id(0), m.region(op, 0).args[0], lo, hi});
    }
    std::map<std::tuple<uint64_t, int64_t, int64_t>, vector<GRef>> groups;
    for (size_t li = 0; li < lrs.size() && lrs.size() >= 2; ++li) {
      for (OpId boi : m.region(lrs[li].body).ops) {
        const Op op = m.op(boi);
        if (op.n_out != 1 || !lp_is_f64_scalar(m, m.out(op, 0)) ||
            !lp_is_heavy_op(op))
          continue;
        const ValueId ov = m.out(op, 0);
        const int64_t id = id_of(id_of, lrs[li], ov, 0);
        if (id > 0 && memo_ix[ov.v].valid())
          groups[{(uint64_t)id, lrs[li].lo, lrs[li].hi}].push_back(
              {li, boi, memo_ix[ov.v]});
      }
      for (uint32_t tv : touched) memo[tv] = 0, memo_ix[tv] = {};
      touched.clear();
    }
    std::map<size_t, vector<OpId>> ins_pre;
    for (auto it = groups.rbegin(); it != groups.rend(); ++it) {
      const auto& os = it->second;
      const size_t l0 = os[0].li;
      if (std::all_of(os.begin(), os.end(),
                      [&](const GRef& o) { return o.li == l0; }) ||
          std::any_of(os.begin(), os.end(),
                      [&](const GRef& o) { return cov[o.op.v]; }))
        continue;
      const LR& flr = lrs[l0];
      const int64_t ftrip = flr.hi - flr.lo + 1;
      DenseValueMap vm;
      auto& pre = ins_pre[flr.pos];
      const size_t pre0 = pre.size();
      auto emit = [&](auto&& self, OpId coi) -> ValueId {
        const Op c = m.op(coi);
        const ValueId oo = m.out(c, 0);
        if (const ValueId h = vm.get(oo.v); h.valid()) return h;
        vector<ValueId> ins;
        uint8_t vf = 0;
        bool av = false;
        for (int j = 0; j < c.n_in; ++j) {
          ValueId nv = m.in(c, j);
          if (const OpId kd = lp_def_in(I, nv, flr.body); kd.valid()) {
            const Op ko = m.op(kd);
            nv = ko.kind == OpKind::Extract ? m.in(ko, 0)
                 : ko.kind == OpKind::Const
                     ? (vm[nv.v] =
                            emit_const(m, pre, m.type(nv), &m.pool[ko.aux]))
                     : self(self, kd);
          }
          av |= len(m, nv) == ftrip;
          vf |= lp_sflags(m, nv);
          ins.push_back(nv);
        }
        const Elem el = m.type(oo).elem;
        const Type ot = av ? lp_vec_type(ftrip, el, el == Elem::F64 ? vf : 0)
                           : Type::scalar(el);
        return vm[oo.v] =
                   lp_emit_val_op(m, pre, c.kind, c.sub, ins, ot, c.aux, c.law,
                                  (uint8_t)(c.flags & ~kMayThrow));
      };
      const ValueId hv = emit(emit, os[0].op);
      if (len(m, hv) != ftrip) {
        pre.resize(pre0);
        continue;
      }
      for (const GRef& g : os) {
        mark(mark, lrs[g.li].body, g.op);
        Op ext = m.op(g.op);
        ext.kind = OpKind::Extract;
        ext.sub = ext.aux = ext.law = ext.flags = 0;
        m.replace_op(g.op, ext);
        set_ins(m, g.op, {hv, g.ix});
        ++changed;
      }
    }
    for (auto it = ins_pre.rbegin(); it != ins_pre.rend(); ++it)
      ops.insert(ops.begin() + (ptrdiff_t)it->first, it->second.begin(),
                 it->second.end());
    if (!ins_pre.empty()) m.region(r).ops = std::move(ops);
  }
  return changed;
}

// Fuse producer dynamic 1D loops into consumer dynamic 1D loops before AD.
// Matches:
//   %buf = DynAlloc(%n)
//   %res = If (%n > 0) {
//            %t = For(0, %n - 1, %buf) {
//              (%iv, %acc) -> ...pure..., DynStore(%acc, %iv, %val); Yield
//            }
//            Yield(%t)
//          } else {
//            Yield(%buf)
//          }
// When %res has no non-operand uses (e.g., Function::results) and is used only
// by DynDim(%res, 0) and DynLoad(%res, %c_iv) inside matching-length
// For(0, %n - 1, ...) loops (either 1 load site, or 2 load sites in opposite
// arms of the same If), clones the pure producer body inline at each DynLoad
// site and eliminates the intermediate allocation and loop.
int fuse_dyn_1d_loops_impl(Module& m, uint32_t fn_idx) {
  auto is_const_int = [](const Module& mod, const FnInfo& I, ValueId v,
                         int64_t* out) -> bool {
    double d = 0.0;
    if (!const_scalar(mod, I, v, &d) || !std::isfinite(d)) return false;
    const double r = std::trunc(d);
    if (r != d || d < -1e15 || d > 1e15) return false;
    *out = static_cast<int64_t>(r);
    return true;
  };
  auto is_sub1 = [&](const Module& mod, const FnInfo& I, ValueId hi,
                     ValueId* out_n) -> bool {
    if (!hi.valid()) return false;
    const OpId doi = I.def(hi);
    if (!doi.valid()) return false;
    const Op op = mod.op(doi);
    if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::ISub ||
        op.n_in != 2)
      return false;
    int64_t c = 0;
    if (!is_const_int(mod, I, mod.in(op, 1), &c) || c != 1) return false;
    *out_n = mod.in(op, 0);
    return true;
  };
  auto is_fn_result = [&](ValueId v) -> bool {
    const auto& res = m.functions[fn_idx].results;
    return std::find(res.begin(), res.end(), v) != res.end();
  };
  auto has_non_operand_use = [&](const FnInfo& I, ValueId v) -> bool {
    if (is_fn_result(v)) return true;
    return v.v >= I.uses.size() || I.users[v.v].size() != I.uses[v.v];
  };
  auto replace_uses_in_region = [&](auto&& self, RegionId r, ValueId from,
                                    ValueId to) -> void {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      bool hit = false;
      for (int k = 0; k < op.n_in; ++k)
        if (m.in(op, k) == from) hit = true;
      if (hit) {
        std::vector<ValueId> ins;
        ins.reserve(op.n_in);
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId v = m.in(op, k);
          ins.push_back(v == from ? to : v);
        }
        set_ins(m, oi, ins);
      }
      for (int j = 0; j < op.n_regions; ++j)
        self(self, op.region_id(j), from, to);
    }
  };
  auto replace_val_everywhere = [&](RegionId r, ValueId from, ValueId to) {
    replace_uses_in_region(replace_uses_in_region, r, from, to);
    for (ValueId& rv : m.functions[fn_idx].results)
      if (rv == from) rv = to;
  };
  auto is_proven_valid_1d_dim = [&](const FnInfo& I, ValueId dv) -> bool {
    int64_t cd = -1;
    if (is_const_int(m, I, dv, &cd)) return cd >= 0 && cd <= kMaxDynElems;
    const OpId ddoi = I.def(dv);
    if (!ddoi.valid()) return false;
    const Op dop = m.op(ddoi);
    // On 64-bit size_t, any nonnegative int32_t fits within kMaxDynElems; on
    // 32-bit/wasm32, neither a nonnegative guard nor DynDim(empty_2d, axis)
    // (e.g. [0, 536870912]) proves d <= 536870911.
    if constexpr (sizeof(size_t) < sizeof(int64_t)) return false;
    if (dop.kind == OpKind::DynDim) return true;
    if (dop.kind == OpKind::If && dop.n_in == 1 && dop.n_out == 1) {
      const Region& rr0 = m.region(dop, 0);
      const Region& rr1 = m.region(dop, 1);
      const OpId dc = I.def(m.in(dop, 0));
      int64_t z = -1;
      return rr0.ops.size() == 2 && m.op(rr0.ops[0]).kind == OpKind::Reject &&
             m.op(rr0.ops[1]).kind == OpKind::Yield &&
             m.op(rr0.ops[1]).n_in == 1 && rr1.ops.size() == 1 &&
             m.op(rr1.ops[0]).kind == OpKind::Yield &&
             m.op(rr1.ops[0]).n_in == 1 &&
             m.in(m.op(rr0.ops[1]), 0) == m.in(m.op(rr1.ops[0]), 0) &&
             dc.valid() && m.op(dc).kind == OpKind::Cmp &&
             (CmpOp)m.op(dc).sub == CmpOp::Lt &&
             m.in(m.op(dc), 0) == m.in(m.op(rr1.ops[0]), 0) &&
             is_const_int(m, I, m.in(m.op(dc), 1), &z) && z == 0;
    }
    return false;
  };
  auto uf_find = [](std::vector<uint32_t>& p, uint32_t x) -> uint32_t {
    if (x >= p.size()) return x;
    while (p[x] != x) {
      p[x] = p[p[x]];
      x = p[x];
    }
    return x;
  };
  auto uf_unite = [&](std::vector<uint32_t>& p, uint32_t a, uint32_t b) {
    if (a >= p.size() || b >= p.size()) return;
    a = uf_find(p, a);
    b = uf_find(p, b);
    if (a != b) p[a] = b;
  };
  // Verify that `if_oi` is a canonical dynamic 1D fill loop on BOTH arms:
  //   %buf = DynAlloc(%dn)            (1D, law==1)
  //   %res = If (%n > 0) {
  //            [pre...]; %f = For(0, %hn - 1, %buf) -> %fo; Yield(%fo)
  //          } else { Yield(%buf) }
  // where %dn, %hn, and %n are all proven equal under `uf`, and the For body
  // writes every element via a final DynStore(%acc, %iv, %val).
  auto is_canonical_dyn_1d_if =
      [&](const FnInfo& I, OpId if_oi, std::vector<uint32_t>& uf,
          ValueId* out_n = nullptr, OpId* out_for = nullptr,
          OpId* out_alloc = nullptr) -> bool {
    if (!if_oi.valid()) return false;
    const Op iop = m.op(if_oi);
    if (iop.kind != OpKind::If || iop.n_in != 1 || iop.n_out != 1) return false;
    const Type& rt = m.type(m.out(iop, 0));
    if (!rt.is_dyn() || rt.rank != 1 || rt.has(kMatrixLeaf)) return false;
    const OpId cdoi = I.def(m.in(iop, 0));
    if (!cdoi.valid()) return false;
    const Op cop = m.op(cdoi);
    if (cop.kind != OpKind::Cmp || (CmpOp)cop.sub != CmpOp::Gt || cop.n_in != 2)
      return false;
    int64_t zero = 0;
    if (!is_const_int(m, I, m.in(cop, 1), &zero) || zero != 0) return false;
    const ValueId n = m.in(cop, 0);
    const Region& r0 = m.region(iop, 0);
    const Region& r1 = m.region(iop, 1);
    if (r0.ops.size() < 2 || r1.ops.size() != 1) return false;
    const OpId for_oi = r0.ops[r0.ops.size() - 2];
    const Op fop = m.op(for_oi);
    if (fop.kind != OpKind::For || fop.law != 0 || fop.n_in != 3 ||
        fop.n_out != 1)
      return false;
    const Op y0 = m.op(r0.ops.back());
    const Op y1 = m.op(r1.ops[0]);
    const ValueId buf = m.in(fop, 2);
    if (y0.kind != OpKind::Yield || y0.n_in != 1 ||
        m.in(y0, 0) != m.out(fop, 0))
      return false;
    if (y1.kind != OpKind::Yield || y1.n_in != 1 || m.in(y1, 0) != buf)
      return false;
    int64_t flo = 0;
    if (!is_const_int(m, I, m.in(fop, 0), &flo) || flo != 0) return false;
    ValueId n_hi{};
    if (!is_sub1(m, I, m.in(fop, 1), &n_hi) ||
        uf_find(uf, n_hi.v) != uf_find(uf, n.v))
      return false;
    const OpId adoi = I.def(buf);
    if (!adoi.valid() || m.op(adoi).kind != OpKind::DynAlloc ||
        m.op(adoi).law != 1 || m.op(adoi).n_in != 1 || m.op(adoi).n_out != 1 ||
        uf_find(uf, m.in(m.op(adoi), 0).v) != uf_find(uf, n.v))
      return false;
    const Region& fb = m.region(fop, 0);
    if (fb.args.size() != 2 || fb.ops.size() < 2) return false;
    const Op by = m.op(fb.ops.back());
    const Op bs = m.op(fb.ops[fb.ops.size() - 2]);
    if (by.kind != OpKind::Yield || by.n_in != 1 ||
        bs.kind != OpKind::DynStore || bs.law != 0 || bs.n_in != 3 ||
        bs.n_out != 1 || m.in(bs, 0) != fb.args[1] ||
        m.in(bs, 1) != fb.args[0] || m.in(by, 0) != m.out(bs, 0))
      return false;
    // Ensure no earlier op in the loop body mutates acc.
    for (size_t k = 0; k + 2 < fb.ops.size(); ++k) {
      const Op x = m.op(fb.ops[k]);
      if (x.kind == OpKind::DynStore || x.kind == OpKind::DynScatterAdd ||
          x.kind == OpKind::DynScatterAssign)
        return false;
    }
    if (out_n) *out_n = n;
    if (out_for) *out_for = for_oi;
    if (out_alloc) *out_alloc = adoi;
    return true;
  };
  // Position-sensitive union-find step: only add facts established by `oi`
  // before the operation whose safety they justify.
  auto record_len_eq_op = [&](const FnInfo& I, OpId oi,
                              std::vector<uint32_t>& uf) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::DynDim && op.aux == 0 && op.n_in == 1 &&
        op.n_out == 1) {
      const ValueId base = m.in(op, 0);
      const ValueId dimv = m.out(op, 0);
      const OpId bdoi = I.def(base);
      if (bdoi.valid()) {
        const Op bop = m.op(bdoi);
        if (bop.kind == OpKind::DynAlloc && bop.n_in == 1 && bop.n_out == 1 &&
            bop.law == 1) {
          uf_unite(uf, dimv.v, m.in(bop, 0).v);
        } else {
          ValueId bn{};
          if (is_canonical_dyn_1d_if(I, bdoi, uf, &bn))
            uf_unite(uf, dimv.v, bn.v);
        }
      }
    } else if (op.kind == OpKind::If && op.n_in == 1 && op.n_out == 1) {
      // `dyn_check_nonneg_dim` / `check_idx_1_to` passthrough guards:
      // If (cond) { Reject; Yield(x) } else { Yield(x) } -> out.
      const Region& rr0 = m.region(op, 0);
      const Region& rr1 = m.region(op, 1);
      if (rr0.ops.size() == 2 && m.op(rr0.ops[0]).kind == OpKind::Reject &&
          m.op(rr0.ops[1]).kind == OpKind::Yield &&
          m.op(rr0.ops[1]).n_in == 1 && rr1.ops.size() == 1 &&
          m.op(rr1.ops[0]).kind == OpKind::Yield &&
          m.op(rr1.ops[0]).n_in == 1 &&
          m.in(m.op(rr0.ops[1]), 0) == m.in(m.op(rr1.ops[0]), 0)) {
        uf_unite(uf, m.out(op, 0).v, m.in(m.op(rr1.ops[0]), 0).v);
      }
    } else if (fuse_reject_only_if(m, op)) {
      // Dominating `if (a != b) Reject` (0-output) proves a == b for later ops.
      const OpId cdoi = I.def(m.in(op, 0));
      if (cdoi.valid()) {
        const Op cop = m.op(cdoi);
        if (cop.kind == OpKind::Cmp && (CmpOp)cop.sub == CmpOp::Ne &&
            cop.n_in == 2) {
          uf_unite(uf, m.in(cop, 0).v, m.in(cop, 1).v);
        }
      }
    }
  };
  auto build_len_eq_before = [&](const FnInfo& I, RegionId r,
                                 size_t limit_pos) {
    const uint32_t nv = static_cast<uint32_t>(m.types.size());
    std::vector<uint32_t> uf(nv);
    for (uint32_t i = 0; i < nv; ++i) uf[i] = i;
    const auto& rops = m.region(r).ops;
    const size_t n = std::min(limit_pos, rops.size());
    for (size_t k = 0; k < n; ++k) record_len_eq_op(I, rops[k], uf);
    return uf;
  };
  // Check whether `idx_buf` is a canonical 1D index buffer defined strictly
  // before `before_pos` in region `r` whose every element is guarded by
  // `if (raw < 1 || raw > ext) Reject` followed by `raw - 1`.
  auto is_checked_idx_buf = [&](const FnInfo& I, RegionId r, size_t before_pos,
                                ValueId buf, std::vector<uint32_t>& uf,
                                ValueId n, int64_t* out_ext) -> bool {
    const OpId doi = I.def(buf);
    if (!doi.valid() || I.op_region[doi.v] != r ||
        I.op_pos[doi.v] >= before_pos)
      return false;
    ValueId bn{};
    OpId for_oi{};
    if (!is_canonical_dyn_1d_if(I, doi, uf, &bn, &for_oi) ||
        uf_find(uf, bn.v) != uf_find(uf, n.v))
      return false;
    const Op fop = m.op(for_oi);
    const Region& fb = m.region(fop, 0);
    if (fb.ops.size() < 3) return false;
    const Op sop = m.op(fb.ops[fb.ops.size() - 2]);
    const ValueId stored = m.in(sop, 2);
    const OpId sdoi = I.def(stored);
    if (!sdoi.valid()) return false;
    const Op sub = m.op(sdoi);
    if (sub.kind != OpKind::Binary || (BinaryOp)sub.sub != BinaryOp::ISub ||
        sub.n_in != 2)
      return false;
    int64_t one = 0;
    if (!is_const_int(m, I, m.in(sub, 1), &one) || one != 1) return false;
    const OpId ci = I.def(m.in(sub, 0));
    if (!ci.valid() || m.op(ci).kind != OpKind::If || m.op(ci).n_out != 1)
      return false;
    const Op cip = m.op(ci);
    const Region& cr0 = m.region(cip, 0);
    const Region& cr1 = m.region(cip, 1);
    if (cr0.ops.size() != 2 || m.op(cr0.ops[0]).kind != OpKind::Reject ||
        m.op(cr0.ops[1]).kind != OpKind::Yield || m.op(cr0.ops[1]).n_in != 1 ||
        cr1.ops.size() != 1 || m.op(cr1.ops[0]).kind != OpKind::Yield ||
        m.op(cr1.ops[0]).n_in != 1 ||
        m.in(m.op(cr1.ops[0]), 0) != m.in(m.op(cr0.ops[1]), 0))
      return false;
    const ValueId checked_raw = m.in(m.op(cr1.ops[0]), 0);
    if (m.type(checked_raw).elem != Elem::I32) return false;
    const OpId ooi = I.def(m.in(cip, 0));
    if (!ooi.valid() || m.op(ooi).kind != OpKind::Binary ||
        (BinaryOp)m.op(ooi).sub != BinaryOp::Or || m.op(ooi).n_in != 2)
      return false;
    const OpId l0 = I.def(m.in(m.op(ooi), 0));
    const OpId l1 = I.def(m.in(m.op(ooi), 1));
    if (!l0.valid() || !l1.valid()) return false;
    const Op c0 = m.op(l0), c1 = m.op(l1);
    if (c0.kind != OpKind::Cmp || c1.kind != OpKind::Cmp ||
        (CmpOp)c0.sub != CmpOp::Lt || (CmpOp)c1.sub != CmpOp::Gt ||
        c0.n_in != 2 || c1.n_in != 2)
      return false;
    int64_t lo_b = 0, hi_b = 0;
    if (m.in(c0, 0) != checked_raw || m.in(c1, 0) != checked_raw ||
        !is_const_int(m, I, m.in(c0, 1), &lo_b) || lo_b != 1 ||
        !is_const_int(m, I, m.in(c1, 1), &hi_b) || hi_b <= 0)
      return false;
    *out_ext = hi_b;
    return true;
  };
  // Check whether `len(base) == n` holds strictly before `before_pos` in `r`.
  auto has_len_n = [&](const FnInfo& I, RegionId r, size_t before_pos,
                       ValueId base, std::vector<uint32_t>& uf,
                       ValueId n) -> bool {
    const OpId bdoi = I.def(base);
    if (!bdoi.valid() || I.op_region[bdoi.v] != r ||
        I.op_pos[bdoi.v] >= before_pos)
      return false;
    const Op bop = m.op(bdoi);
    if (bop.kind == OpKind::DynAlloc && bop.n_in == 1 && bop.n_out == 1 &&
        bop.law == 1)
      return uf_find(uf, m.in(bop, 0).v) == uf_find(uf, n.v);
    ValueId bn{};
    return is_canonical_dyn_1d_if(I, bdoi, uf, &bn) &&
           uf_find(uf, bn.v) == uf_find(uf, n.v);
  };

  int fused = 0;
  for (int iter = 0; iter < 64; ++iter) {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    bool progress = false;
    for (RegionId r : I.regions) {
      if (I.in_pullback[r.v] || !I.region_has_dyn[r.v]) continue;
      const uint32_t nv = static_cast<uint32_t>(m.types.size());
      std::vector<uint32_t> uf(nv);
      for (uint32_t i = 0; i < nv; ++i) uf[i] = i;
      const std::vector<OpId> rops = m.region(r).ops;
      for (size_t pi = 0; pi < rops.size() && !progress; ++pi) {
        const OpId if_oi = rops[pi];
        ValueId n{};
        OpId for_oi{}, adoi{};
        if (!is_canonical_dyn_1d_if(I, if_oi, uf, &n, &for_oi, &adoi)) {
          record_len_eq_op(I, if_oi, uf);
          continue;
        }
        const Op iop = m.op(if_oi);
        const ValueId res = m.out(iop, 0);
        if (has_non_operand_use(I, res)) {
          record_len_eq_op(I, if_oi, uf);
          continue;
        }
        const Region& r0 = m.region(iop, 0);
        const RegionId r0_id = iop.region_id(0);
        std::vector<OpId> r0_pre;
        std::unordered_set<uint32_t> r0_hoisted;
        bool r0_pre_ok = true;
        for (size_t k = 0; k + 2 < r0.ops.size(); ++k) {
          const OpId poi = r0.ops[k];
          const Op po = m.op(poi);
          ValueId sub_n{};
          if (po.n_out == 1 && is_sub1(m, I, m.out(po, 0), &sub_n)) {
            const ValueId pv = m.out(po, 0);
            // Skip only if its sole use in the entire function is the dead
            // For upper bound; otherwise hoist to avoid dangling references.
            if (!has_non_operand_use(I, pv) && I.users[pv.v].size() == 1 &&
                I.users[pv.v][0].first == for_oi &&
                I.users[pv.v][0].second == 1) {
              continue;
            }
            const auto in_avail = [&](ValueId v) {
              return I.region_of(v) != r0_id || r0_hoisted.count(v.v) > 0;
            };
            if (in_avail(m.in(po, 0)) && in_avail(m.in(po, 1))) {
              r0_pre.push_back(poi);
              r0_hoisted.insert(pv.v);
              continue;
            }
            r0_pre_ok = false;
            break;
          }
          if (po.kind == OpKind::Const && po.n_out == 1) {
            r0_pre.push_back(poi);
            r0_hoisted.insert(m.out(po, 0).v);
            continue;
          }
          if (po.kind == OpKind::Extract && po.n_in == 2 && po.n_out == 1) {
            const ValueId ebase = m.in(po, 0);
            const Type& bt = m.type(ebase);
            int64_t cix = 0;
            const bool base_avail =
                I.region_of(ebase) != r0_id || r0_hoisted.count(ebase.v) > 0;
            if (!bt.is_dyn() && bt.rank >= 1 && base_avail &&
                is_const_int(m, I, m.in(po, 1), &cix) && cix >= 0 &&
                cix < bt.size()) {
              r0_pre.push_back(poi);
              r0_hoisted.insert(m.out(po, 0).v);
              continue;
            }
          }
          r0_pre_ok = false;
          break;
        }
        if (!r0_pre_ok) {
          record_len_eq_op(I, if_oi, uf);
          continue;
        }
        const Op fop = m.op(for_oi);
        const Region& body = m.region(fop, 0);
        const ValueId p_iv = body.args[0];
        const Op bs = m.op(body.ops[body.ops.size() - 2]);
        const ValueId p_val = m.in(bs, 2);

        // Verify producer body is pure & in-bounds (no Reject/TargetAdd/Call/
        // trapping int div/OOB load) using only facts dominating `if_oi`.
        bool body_ok = true;
        std::vector<ValueId> p_dyn_bases;
        for (size_t k = 0; k + 2 < body.ops.size() && body_ok; ++k) {
          const Op x = m.op(body.ops[k]);
          if (x.n_regions != 0) {
            body_ok = false;
            break;
          }
          switch (x.kind) {
            case OpKind::Const:
            case OpKind::Unary:
            case OpKind::Ternary:
            case OpKind::Select:
            case OpKind::Cmp:
            case OpKind::Cast:
              break;
            case OpKind::Binary: {
              const BinaryOp bo = (BinaryOp)x.sub;
              if (bo == BinaryOp::IDiv || bo == BinaryOp::IMod) body_ok = false;
              break;
            }
            case OpKind::DynLoad: {
              if (x.law != 0 || x.n_in != 2 || m.in(x, 1) != p_iv ||
                  !has_len_n(I, r, pi, m.in(x, 0), uf, n)) {
                body_ok = false;
                break;
              }
              p_dyn_bases.push_back(m.in(x, 0));
              break;
            }
            case OpKind::Extract: {
              if (x.n_in != 2) {
                body_ok = false;
                break;
              }
              const ValueId base = m.in(x, 0);
              const ValueId ix = m.in(x, 1);
              const Type& bt = m.type(base);
              if (bt.is_dyn() || bt.rank < 1 || bt.size() <= 0) {
                body_ok = false;
                break;
              }
              const int64_t bsz = bt.size();
              int64_t cix = 0;
              if (is_const_int(m, I, ix, &cix)) {
                if (cix < 0 || cix >= bsz) body_ok = false;
                break;
              }
              // Allow Extract(base, ri + col_off) where ri is loaded from a
              // bounds-checked index buffer [0, ext) defined before `pi` and
              // 0 <= col_off, col_off + ext <= base.size().
              {
                ValueId ri = ix;
                int64_t col_off = 0;
                const OpId ix_d = I.def(ix);
                if (ix_d.valid() && m.op(ix_d).kind == OpKind::Binary &&
                    (BinaryOp)m.op(ix_d).sub == BinaryOp::IAdd &&
                    m.op(ix_d).n_in == 2 &&
                    is_const_int(m, I, m.in(m.op(ix_d), 1), &col_off)) {
                  ri = m.in(m.op(ix_d), 0);
                }
                const OpId rid = I.def(ri);
                int64_t ext = 0;
                if (col_off >= 0 && col_off < bsz && rid.valid() &&
                    m.op(rid).kind == OpKind::DynLoad && m.op(rid).law == 0 &&
                    m.op(rid).n_in == 2 && m.in(m.op(rid), 1) == p_iv &&
                    is_checked_idx_buf(I, r, pi, m.in(m.op(rid), 0), uf, n,
                                       &ext) &&
                    ext <= bsz - col_off) {
                  break;
                }
              }
              body_ok = false;
              break;
            }
            default:
              body_ok = false;
              break;
          }
        }
        if (!body_ok) {
          record_len_eq_op(I, if_oi, uf);
          continue;
        }

        // Inspect every use of `res` in the function.
        struct LoadUse {
          OpId load_oi;
          OpId c_for;
          OpId top_oi;
          RegionId load_region;
        };
        std::vector<OpId> dim_uses;
        std::vector<LoadUse> load_uses;
        bool uses_ok = true;
        for (const auto& use : I.users[res.v]) {
          const OpId uoi = use.first;
          const Op uop = m.op(uoi);
          if (uop.kind == OpKind::DynDim && uop.aux == 0 && uop.n_in == 1 &&
              uop.n_out == 1 && use.second == 0) {
            dim_uses.push_back(uoi);
            continue;
          }
          if (uop.kind == OpKind::DynLoad && uop.law == 0 && uop.n_in == 2 &&
              uop.n_out == 1 && use.second == 0) {
            OpId c_for{}, top_oi{};
            if (!fuse_find_enclosing_for(m, I, uoi, r, &c_for, &top_oi)) {
              uses_ok = false;
              break;
            }
            const size_t top_pos = I.op_pos[top_oi.v];
            if (top_pos <= pi) {
              uses_ok = false;
              break;
            }
            // Use only length-equality facts established strictly BEFORE the
            // consumer op `top_oi` (never future guards).
            std::vector<uint32_t> uf_at_c = build_len_eq_before(I, r, top_pos);
            const Op cf = m.op(c_for);
            int64_t clo = 0;
            ValueId c_n{};
            if (cf.n_in < 2 || !is_const_int(m, I, m.in(cf, 0), &clo) ||
                clo != 0 || !is_sub1(m, I, m.in(cf, 1), &c_n) ||
                uf_find(uf_at_c, c_n.v) != uf_find(uf_at_c, n.v)) {
              uses_ok = false;
              break;
            }
            const Region& cb = m.region(cf, 0);
            if (cb.args.empty() || m.in(uop, 1) != cb.args[0]) {
              uses_ok = false;
              break;
            }
            bool alias = false;
            const RegionId cb_rid = cf.region_id(0);
            walk_region(m, cb_rid, [&](OpId woi, RegionId) {
              const Op wo = m.op(woi);
              if (wo.kind == OpKind::DynStore ||
                  wo.kind == OpKind::DynScatterAdd ||
                  wo.kind == OpKind::DynScatterAssign) {
                for (ValueId b : p_dyn_bases)
                  if (m.in(wo, 0) == b) alias = true;
              }
            });
            for (int k = 2; k < cf.n_in && !alias; ++k) {
              for (ValueId b : p_dyn_bases)
                if (m.in(cf, k) == b) alias = true;
            }
            if (alias || I.op_region[uoi.v] != cb_rid) {
              uses_ok = false;
              break;
            }
            load_uses.push_back({uoi, c_for, top_oi, I.op_region[uoi.v]});
            continue;
          }
          uses_ok = false;
          break;
        }
        if (!uses_ok || load_uses.empty()) {
          record_len_eq_op(I, if_oi, uf);
          continue;
        }
        if (load_uses.size() == 2) {
          const RegionId pr0 = I.region_parent[load_uses[0].load_region.v];
          const RegionId pr1 = I.region_parent[load_uses[1].load_region.v];
          if (!pr0.valid() || !pr1.valid() || pr0 == pr1) {
            record_len_eq_op(I, if_oi, uf);
            continue;
          }
          const OpId own0 = I.region_owner[pr0.v];
          const OpId own1 = I.region_owner[pr1.v];
          if (!own0.valid() || own0 != own1 || m.op(own0).kind != OpKind::If) {
            record_len_eq_op(I, if_oi, uf);
            continue;
          }
        } else if (load_uses.size() > 2) {
          record_len_eq_op(I, if_oi, uf);
          continue;
        }

        // Rewrite DynDim(res, 0) uses (including Function::results) to `n`.
        for (const OpId doi : dim_uses) {
          const ValueId dv = m.out(m.op(doi), 0);
          replace_val_everywhere(r, dv, n);
        }
        // Hoist all surviving pre-loop ops from r0 into `r` before `if_oi`.
        if (!r0_pre.empty()) {
          auto& r_ops_pre = m.region(r).ops;
          auto ins_it = std::find(r_ops_pre.begin(), r_ops_pre.end(), if_oi);
          if (ins_it != r_ops_pre.end())
            r_ops_pre.insert(ins_it, r0_pre.begin(), r0_pre.end());
        }
        // Clone producer body inline right before each DynLoad(res, c_iv).
        for (const LoadUse& lu : load_uses) {
          const Op cf = m.op(lu.c_for);
          const ValueId c_iv = m.region(cf, 0).args[0];
          const ValueId load_out = m.out(m.op(lu.load_oi), 0);
          DenseValueMap vmap;
          vmap.set(p_iv.v, c_iv);
          std::vector<OpId> cloned;
          cloned.reserve(body.ops.size() - 2);
          for (size_t k = 0; k + 2 < body.ops.size(); ++k)
            cloned.push_back(clone_op(m, body.ops[k], vmap));
          const ValueId new_val = vmap.get_or(p_val.v, p_val);
          auto& cb_ops = m.region(lu.load_region).ops;
          auto pos_it = std::find(cb_ops.begin(), cb_ops.end(), lu.load_oi);
          if (pos_it == cb_ops.end()) continue;
          pos_it = cb_ops.erase(pos_it);
          cb_ops.insert(pos_it, cloned.begin(), cloned.end());
          replace_val_everywhere(lu.load_region, load_out, new_val);
        }
        // Remove producer If (and dead DynDim ops; DCE cleans up buf/cond).
        auto& r_ops = m.region(r).ops;
        r_ops.erase(std::remove(r_ops.begin(), r_ops.end(), if_oi),
                    r_ops.end());
        for (const OpId doi : dim_uses) {
          const RegionId dr = I.op_region[doi.v];
          if (dr.valid()) {
            auto& dops = m.region(dr).ops;
            dops.erase(std::remove(dops.begin(), dops.end(), doi), dops.end());
          }
        }
        ++fused;
        progress = true;
      }
    }
    if (!progress) break;
  }
  // Fold DynDim(DynAlloc(d), 0) -> d and drop dead 1D DynAlloc only when `d`
  // is proven nonnegative and the allocation has no non-operand uses (such as
  // Function::results).
  {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    std::vector<OpId> dead_dims, dead_allocs;
    for (RegionId r : I.regions) {
      if (I.in_pullback[r.v] || !I.region_has_dyn[r.v]) continue;
      for (OpId aoi : m.region(r).ops) {
        const Op aop = m.op(aoi);
        if (aop.kind != OpKind::DynAlloc || aop.n_out != 1 || aop.n_in != 1 ||
            aop.law != 1)
          continue;
        const ValueId av = m.out(aop, 0);
        if (has_non_operand_use(I, av)) continue;
        if (!is_proven_valid_1d_dim(I, m.in(aop, 0))) continue;
        if (I.users[av.v].empty()) {
          dead_allocs.push_back(aoi);
          ++fused;
          continue;
        }
        bool only_dim = true;
        std::vector<std::pair<OpId, ValueId>> rewrites;
        for (const auto& use : I.users[av.v]) {
          const Op uop = m.op(use.first);
          if (uop.kind != OpKind::DynDim || use.second != 0 || uop.n_out != 1 ||
              uop.aux >= (uint32_t)aop.n_in) {
            only_dim = false;
            break;
          }
          rewrites.push_back({use.first, m.in(aop, (int)uop.aux)});
        }
        if (!only_dim) continue;
        for (const auto& rw : rewrites) {
          replace_val_everywhere(r, m.out(m.op(rw.first), 0), rw.second);
          dead_dims.push_back(rw.first);
        }
        dead_allocs.push_back(aoi);
        ++fused;
      }
    }
    for (OpId oi : dead_dims) {
      const RegionId dr = I.op_region[oi.v];
      if (dr.valid()) {
        auto& ops = m.region(dr).ops;
        ops.erase(std::remove(ops.begin(), ops.end(), oi), ops.end());
      }
    }
    for (OpId oi : dead_allocs) {
      const RegionId dr = I.op_region[oi.v];
      if (dr.valid()) {
        auto& ops = m.region(dr).ops;
        ops.erase(std::remove(ops.begin(), ops.end(), oi), ops.end());
      }
    }
  }
  return fused;
}

}  // namespace

int pass_fuse_loops(Module& m, uint32_t fn_idx, const PassOptions& opt,
                    uint32_t modes, PassStats* stats) {
  if (fn_idx >= m.functions.size()) return 0;
  int total = 0;
  if (modes & kFuseCheckLoops) total += fuse_check_loops_impl(m, fn_idx);
  if (modes & kFuseProducerLoops) total += fuse_producer_loops_impl(m, fn_idx);
  if (modes & kFuseElementwise) {
    total += fuse_dyn_1d_loops_impl(m, fn_idx);
    total += fuse_elementwise_into_loops_impl(m, fn_idx, stats);
  }
  if (modes == kFuseAll)
    total += hoist_shared_loop_cones(m, fn_idx) +
             localize_dead_col_carried(m, fn_idx);
  if (total > 0) {
    if (opt.const_fold || opt.licm) pass_const_fold_and_licm(m, fn_idx, opt);
    if (opt.cse) pass_cse(m, fn_idx, opt);
    pass_dce_and_cleanup(m, fn_idx, stats);
    mark_block_loops(m, fn_idx);
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "fuse_elementwise_into_loops");
  }
  return total;
}

int pass_merge_check_loops(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return 0;
  return fuse_check_loops_impl(m, fn_idx);
}

int pass_fuse_elementwise_into_loops(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt, PassStats* stats) {
  return pass_fuse_loops(m, fn_idx, opt, kFuseElementwise, stats);
}

}  // namespace ir
}  // namespace stanli
