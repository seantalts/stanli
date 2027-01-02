// Internal declarations shared by the StanLIR pass files
// (runtime/src/stanlir_passes.cpp and runtime/src/stanlir_pass_*.cpp) and by
// runtime/src/stanlir_loop_tables.cpp, runtime/src/stanlir_stdlib_inline.cpp
// and the other sources that include this header.
#pragma once

#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_stage.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

void pass_detail_analyze_for_stdlib_inline(const Module& m, uint32_t fn_idx,
                                           std::vector<uint8_t>* active,
                                           std::vector<uint32_t>* uses,
                                           std::vector<OpId>* single_user);
int pass_detail_ifs_to_selects(Module& m, uint32_t fn_idx);
int pass_detail_hoist_check_loops_to_leaf_guards(Module& m, uint32_t fn_idx,
                                                 PassStats* stats);
int pass_detail_mark_block_loops(Module& m, uint32_t fn_idx);
int pass_detail_lower_local_short_lse_loops(Module& m, uint32_t fn_idx,
                                            const PassOptions& opt,
                                            int64_t min_k = 1);
int pass_detail_row_panel_tile(Module& m, uint32_t fn_idx);
std::pair<ValueId, ValueId> pass_detail_emit_twosum_step(Builder& b,
                                                         ValueId sum,
                                                         ValueId comp,
                                                         ValueId term);

namespace pass_detail {

inline bool is_control(OpKind k) { return op_is_control(k); }
inline bool is_loop(OpKind k) { return k == OpKind::For || k == OpKind::While; }

inline std::optional<Op> yield_of(const Module& m, const Region& r) {
  if (r.ops.empty()) return std::nullopt;
  const Op last = m.op(r.ops.back());
  if (last.kind == OpKind::Yield) return last;
  return std::nullopt;
}

inline std::vector<ValueId> ins_of(const Module& m, const Op& op) {
  std::vector<ValueId> v((size_t)op.n_in);
  for (int k = 0; k < op.n_in; ++k) v[(size_t)k] = m.in(op, k);
  return v;
}
inline std::vector<ValueId> outs_of(const Module& m, const Op& op) {
  std::vector<ValueId> v((size_t)op.n_out);
  for (int k = 0; k < op.n_out; ++k) v[(size_t)k] = m.out(op, k);
  return v;
}

inline bool same_shape(const Type& a, const Type& b) {
  if (a.elem != b.elem || a.rank != b.rank) return false;
  for (int k = 0; k < a.rank; ++k)
    if (a.dims[(size_t)k] != b.dims[(size_t)k]) return false;
  return true;
}

inline bool same_shape_flags(const Type& a, const Type& b) {
  constexpr uint8_t kMask = kStaticVar | kMatrixLeaf;
  return same_shape(a, b) && (a.flags & kMask) == (b.flags & kMask);
}

inline bool is_const_or_arg(OpKind k) {
  return k == OpKind::Const || k == OpKind::Arg;
}

inline bool is_data_arg(const Module& m, const Op& op, const double* data,
                        int64_t data_size) {
  return op.kind == OpKind::Arg && data &&
         (int64_t)op.aux + m.type(m.out(op, 0)).size() <= data_size;
}

inline void resolve_data_ptr(const Module& m, const PassOptions& opt,
                             const double** data, int64_t* data_size) {
  *data = opt.data_ptr;
  *data_size = opt.data_size;
  if (!*data && !m.data_pool.empty()) {
    *data = m.data_pool.data();
    *data_size = (int64_t)m.data_pool.size();
  }
}

inline std::optional<Op> region_yield_op(const Module& m, RegionId r,
                                         int expected_n_in = -1) {
  const auto y = yield_of(m, m.region(r));
  return (y && (expected_n_in < 0 || y->n_in == expected_n_in)) ? y
                                                                : std::nullopt;
}

inline void append_root_ops(Module& m, uint32_t fn_idx,
                            const std::vector<OpId>& ops) {
  auto& dst = m.regions[m.functions[fn_idx].body.v].ops;
  dst.insert(dst.end(), ops.begin(), ops.end());
}

inline bool replace_op_with_ops(Module& m, RegionId r, OpId target,
                                const std::vector<OpId>& rep) {
  auto& ops = m.regions[r.v].ops;
  auto it = std::find(ops.begin(), ops.end(), target);
  if (it == ops.end()) return false;
  const auto pos = it - ops.begin();
  ops.erase(it);
  ops.insert(ops.begin() + pos, rep.begin(), rep.end());
  return true;
}

inline int64_t len(const Module& m, ValueId v) { return m.type(v).size(); }
inline bool f64(const Module& m, ValueId v) {
  return m.type(v).elem == Elem::F64;
}

inline ValueId add_value(Module& m, Type t) {
  m.types.push_back(t);
  return ValueId{(uint32_t)m.types.size() - 1};
}

inline OpId add_op_span(Module& m, OpKind kind, uint16_t sub,
                        const ValueId* ins, size_t n_in, const ValueId* outs,
                        size_t n_out, uint32_t aux = 0, uint8_t law = 0,
                        uint8_t flags = 0) {
  Op op;
  op.kind = kind;
  op.sub = sub;
  op.law = law;
  op.flags = flags;
  op.aux = aux;
  op.n_in = (uint16_t)n_in;
  op.n_out = (uint16_t)n_out;
  op.first_in = (uint32_t)m.operands.size();
  if (n_in) m.operands.insert(m.operands.end(), ins, ins + n_in);
  op.first_out = (uint32_t)m.operands.size();
  if (n_out) m.operands.insert(m.operands.end(), outs, outs + n_out);
  return m.add_op(op);
}

inline OpId add_op(Module& m, OpKind kind, uint16_t sub,
                   const std::vector<ValueId>& ins,
                   const std::vector<ValueId>& outs, uint32_t aux = 0,
                   uint8_t law = 0, uint8_t flags = 0) {
  return add_op_span(m, kind, sub, ins.data(), ins.size(), outs.data(),
                     outs.size(), aux, law, flags);
}

inline OpId add_op(Module& m, OpKind kind, uint16_t sub,
                   std::initializer_list<ValueId> ins,
                   std::initializer_list<ValueId> outs, uint32_t aux = 0,
                   uint8_t law = 0, uint8_t flags = 0) {
  return add_op_span(m, kind, sub, ins.begin(), ins.size(), outs.begin(),
                     outs.size(), aux, law, flags);
}

inline OpId const_op_for(Module& m, ValueId y, const double* x) {
  const uint32_t at = (uint32_t)m.pool.size();
  const std::vector<double> v(x, x + m.type(y).size());
  m.pool.insert(m.pool.end(), v.begin(), v.end());
  return add_op_span(m, OpKind::Const, 0, nullptr, 0, &y, 1, at);
}

inline std::pair<OpId, ValueId> new_const(Module& m, Type t, const double* x) {
  t.flags = kData;
  const ValueId y = add_value(m, t);
  return {const_op_for(m, y, x), y};
}

inline ValueId emit_const(Module& m, std::vector<OpId>& out, Type t,
                          const double* x) {
  const auto c = new_const(m, t, x);
  out.push_back(c.first);
  return c.second;
}

inline ValueId emit_val_op(Module& m, std::vector<OpId>& out, Type t,
                           OpKind kind, uint16_t sub,
                           std::initializer_list<ValueId> ins, uint32_t aux = 0,
                           uint8_t law = 0, uint8_t flags = 0) {
  const ValueId y = add_value(m, t);
  out.push_back(add_op_span(m, kind, sub, ins.begin(), ins.size(), &y, 1, aux,
                            law, flags));
  return y;
}

inline ValueId emit_val_op(Module& m, std::vector<OpId>& out, Type t,
                           OpKind kind, uint16_t sub,
                           const std::vector<ValueId>& ins, uint32_t aux = 0,
                           uint8_t law = 0, uint8_t flags = 0) {
  const ValueId y = add_value(m, t);
  out.push_back(add_op_span(m, kind, sub, ins.data(), ins.size(), &y, 1, aux,
                            law, flags));
  return y;
}

inline uint32_t push_site(Module& m, KernelSite s) {
  const uint32_t id = (uint32_t)m.sites.size();
  m.sites.push_back(std::move(s));
  return id;
}

inline void prepend_ops(Module& m, RegionId r, const std::vector<OpId>& ops) {
  if (ops.empty()) return;
  std::vector<OpId>& dst = m.region(r).ops;
  dst.insert(dst.begin(), ops.begin(), ops.end());
}

inline bool is_fwd_call(const Op& op, int n_in = -1, int n_out = 1,
                        bool no_regions = false, bool pure = false) {
  return op.kind == OpKind::CallKernel &&
         static_cast<KernelCall>(op.sub) == KernelCall::Forward &&
         (n_in < 0 || op.n_in == n_in) && (n_out < 0 || op.n_out == n_out) &&
         (!no_regions || op.n_regions == 0) &&
         (!pure || (op.flags & kEffect) == 0);
}

inline bool is_fwd_kernel_op(const Module& m, const Op& op, uint16_t opcode,
                             int n_in = -1, int n_out = -1) {
  return is_fwd_call(op, n_in, n_out) && op.aux < m.sites.size() &&
         m.sites[op.aux].opcode == opcode;
}

inline bool is_plain_site(const KernelSite& s) {
  return !s.stateful && !s.make_state && s.udata == nullptr;
}

inline bool fits_i32(int64_t x) { return narrow<int32_t>(x).has_value(); }

inline uint64_t bits_of(double x) {
  uint64_t b;
  std::memcpy(&b, &x, sizeof b);
  return b;
}

struct Remap {
  std::unordered_map<uint32_t, ValueId> to;
  void set(ValueId from, ValueId v) {
    if (from != v) to[from.v] = v;
  }
  ValueId get(ValueId v) const {
    for (int guard = 0; guard < 1 << 20; ++guard) {
      const auto it = to.find(v.v);
      if (it == to.end()) return v;
      v = it->second;
    }
    return v;
  }
  bool empty() const { return to.empty(); }
};

void walk_region_impl(const Module& m, RegionId r,
                      void (*fn)(void*, OpId, RegionId), void* ctx);
void walk_regions_impl(const Module& m, RegionId r, void (*fn)(void*, RegionId),
                       void* ctx);

// Unbounded-support additive log-densities shared by loop-guard and row-panel
// passes.
bool is_unbounded_panel_density(uint16_t opcode);
// Whether density `opcode` accepts every finite value of argument `k`.
bool density_accepts_any_finite(uint16_t opcode, int k);

template <typename F>
inline void walk_region(const Module& m, RegionId r, F&& f) {
  using Fn = std::remove_reference_t<F>;
  walk_region_impl(
      m, r,
      [](void* ctx, OpId oi, RegionId rr) { (*static_cast<Fn*>(ctx))(oi, rr); },
      const_cast<void*>(static_cast<const void*>(&f)));
}

template <typename F>
inline void walk_regions(const Module& m, RegionId r, F&& f) {
  using Fn = std::remove_reference_t<F>;
  walk_regions_impl(
      m, r, [](void* ctx, RegionId rr) { (*static_cast<Fn*>(ctx))(rr); },
      const_cast<void*>(static_cast<const void*>(&f)));
}

template <typename F>
inline void walk_op_regions(const Module& m, const Op& o, F&& fn) {
  for (int k = 0; k < o.n_regions; ++k) walk_region(m, o.region_id(k), fn);
}

template <typename F>
inline void rewrite_regions(Module& m, RegionId root, F&& emit_op) {
  std::vector<RegionId> regions;
  walk_regions(m, root, [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    std::vector<OpId> ops;
    ops.reserve(m.region(r).ops.size());
    for (OpId oi : m.region(r).ops) emit_op(oi, ops);
    m.region(r).ops = std::move(ops);
  }
}

inline void erase_ops_in_fn(Module& m, uint32_t fn_idx,
                            const std::vector<OpId>& targets) {
  if (targets.empty()) return;
  walk_regions(m, m.functions[fn_idx].body, [&](RegionId r) {
    auto& ops = m.regions[r.v].ops;
    ops.erase(std::remove_if(ops.begin(), ops.end(),
                             [&](OpId id) {
                               return std::find(targets.begin(), targets.end(),
                                                id) != targets.end();
                             }),
              ops.end());
  });
}

template <typename F>
inline void for_each_region(Module& m, uint32_t fn_idx, F&& f) {
  std::vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId rr) { regions.push_back(rr); });
  for (RegionId rr : regions) f(rr);
}

inline void splice_before_in_regions(
    Module& m, uint32_t fn_idx, const std::vector<std::vector<OpId>>& before,
    const std::vector<uint8_t>* drop = nullptr) {
  for_each_region(m, fn_idx, [&](RegionId r) {
    std::vector<OpId> out;
    for (OpId oi : m.region(r).ops) {
      if (drop && oi.v < drop->size() && (*drop)[oi.v]) continue;
      if (oi.v < before.size() && !before[oi.v].empty())
        out.insert(out.end(), before[oi.v].begin(), before[oi.v].end());
      out.push_back(oi);
    }
    m.region(r).ops = std::move(out);
  });
}

inline bool is_matmul_site(const KernelSite& s, int64_t want_n = -1) {
  if (!is_plain_site(s)) return false;
  const bool ok =
      (s.opcode == OP_GEMM && (s.variant & kGemmLeftLowerTri) == 0 &&
       s.idata.size() >= 3) ||
      (s.opcode == OP_MATVEC && s.idata.size() >= 2);
  return ok && (want_n < 0 || s.idata[0] == want_n);
}

struct UserLists {
  using Use = std::pair<OpId, int>;
  struct View {
    const Use* b;
    const Use* e;
    const Use* begin() const { return b; }
    const Use* end() const { return e; }
    bool empty() const { return b == e; }
    size_t size() const { return (size_t)(e - b); }
    const Use& operator[](size_t k) const { return b[k]; }
  };
  std::vector<uint32_t> start;
  std::vector<Use> list;
  View operator[](size_t v) const {
    return {list.data() + start[v], list.data() + start[v + 1]};
  }
};

// What is known about every element of a value. [lo, hi] bounds the
// non-NaN elements, and [min_abs, max_abs] their absolute values; an empty
// interval (lo > hi) means no element is a number. not_nan and not_inf hold
// for every element. Facts that hold only below a guard are proved at a
// program point instead (prove_bound_at, prove_prop_at).
struct ValueFacts {
  bool known = false;  // false: nothing is known, and the rest is unset
  double lo = INFINITY;
  double hi = -INFINITY;
  double min_abs = INFINITY;
  double max_abs = 0.0;
  bool not_nan = false;
  bool not_inf = false;

  bool finite() const { return not_nan && not_inf; }
  bool neq_zero() const { return min_abs > 0.0; }
  // The join with one more element x.
  void add(double x) {
    if (std::isnan(x)) {
      not_nan = false;
      return;
    }
    if (std::isinf(x)) not_inf = false;
    lo = std::min(lo, x);
    hi = std::max(hi, x);
    min_abs = std::min(min_abs, std::fabs(x));
    max_abs = std::max(max_abs, std::fabs(x));
  }
};

struct FnInfo {
  std::vector<OpId> def_op;
  std::vector<RegionId> def_region;
  std::vector<uint8_t> is_arg, is_param, active;
  std::vector<uint32_t> uses;
  UserLists users;
  std::vector<RegionId> region_parent;
  std::vector<OpId> region_owner;
  std::vector<uint32_t> region_depth;
  std::vector<uint8_t> region_repeated, in_fn;
  // A region inside a CustomVjp's pullback: the reverse sweep copies its
  // ops (gen_custom_vjp), and the planners leave them alone.
  std::vector<uint8_t> in_pullback;
  std::vector<uint8_t> region_has_dyn;
  std::vector<RegionId> op_region;
  std::vector<uint32_t> op_pos;
  std::vector<RegionId> regions;
  std::vector<OpId> ops;
  // value_facts, by value. AnalysisCache clears it for each pass, since a
  // pass may read other data.
  mutable std::unordered_map<uint32_t, ValueFacts> facts;
  // The guards that prove_at reads, by op, built on its first call
  // (guard_index in stanlir_passes.cpp); AnalysisCache clears it with facts.
  // guard_kind: kGuardArm0Rejects / kGuardArm1Rejects for an If, kGuardOp
  // for a For of checks or a kernel call, 0 for any other op. prev_guard:
  // the position in the op's region of the last guard at or before it, or
  // -1. guard_region_len: each region's length when indexed; a region that
  // a pass has since changed is scanned op by op.
  mutable std::vector<uint8_t> guard_kind;
  mutable std::vector<int32_t> prev_guard;
  mutable std::vector<uint32_t> guard_region_len;

  OpId def(ValueId v) const {
    return v.v < def_op.size() ? def_op[v.v] : OpId{};
  }
  RegionId region_of(ValueId v) const {
    return v.v < def_region.size() ? def_region[v.v] : RegionId{};
  }
  bool act(ValueId v) const {
    if (!has_activity)
      throw std::logic_error(
          "StanLIR: activity asked of an analysis without it");
    return v.v < active.size() && active[v.v];
  }
  bool has_activity = false;
  uint32_t n_uses(ValueId v) const { return v.v < uses.size() ? uses[v.v] : 0; }
  bool within(RegionId r, RegionId anc) const {
    for (int guard = 0; r.valid() && guard < 1 << 20; ++guard) {
      if (r == anc) return true;
      r = r.v < region_parent.size() ? region_parent[r.v] : RegionId{};
    }
    return false;
  }
};

inline const double* const_or_data_pool_ptr(const Module& m, OpId def_id,
                                            ValueId v) {
  if (!def_id.valid()) return nullptr;
  const Op op = m.op(def_id);
  const int64_t n = m.type(v).size();
  if (op.kind == OpKind::Const &&
      static_cast<size_t>(op.aux) + static_cast<size_t>(n) <= m.pool.size())
    return m.pool.data() + op.aux;
  if (op.kind == OpKind::Arg &&
      static_cast<size_t>(op.aux) + static_cast<size_t>(n) <=
          m.data_pool.size())
    return m.data_pool.data() + op.aux;
  return nullptr;
}

inline const double* const_pool_data(const Module& m, const FnInfo& I,
                                     ValueId v, int64_t expected_len) {
  if (m.type(v).size() != expected_len) return nullptr;
  const OpId id = I.def(v);
  if (!id.valid()) return nullptr;
  const Op op = m.op(id);
  if (op.kind != OpKind::Const ||
      static_cast<size_t>(op.aux) + static_cast<size_t>(expected_len) >
          m.pool.size())
    return nullptr;
  return m.pool.data() + op.aux;
}

// Calls edge(a, b) for each forward edge from value a to value b along
// which a derivative can flow, over the non-pullback ops of `info`.
// When `ignore_kernel_masks` is true (forward-mode tangent analysis), every F64
// CallKernel input connects to every F64 output regardless of backward/mask.
template <class F>
void derivative_edges(const Module& m, const FnInfo& info, F&& edge_any,
                      bool ignore_kernel_masks = false) {
  auto edge = [&](ValueId a, ValueId b) {
    if (f64(m, a) && f64(m, b)) edge_any(a, b);
  };
  for (OpId oi : info.ops) {
    // A pullback computes adjoints, not values: nothing in it is active.
    if (info.in_pullback[info.op_region[oi.v].v]) continue;
    const Op op = m.op(oi);
    switch (op.kind) {
      case OpKind::CustomVjp: {
        // A derivative reaches the results from the differentiable
        // arguments only, through the pullback; the primal results that
        // the op passes on carry none. Skip inputs whose pullback entry is
        // provably constant zero in an effect-free pullback (e.g. stop_grad),
        // so detached values do not pollute activity or reverse-AD tapes.
        const Region& pr = m.region(op, 0);
        bool pure_pb = true;
        for (OpId poi : pr.ops) {
          const Op pop = m.op(poi);
          if (op_effects(m, poi) != kEffNone || (pop.flags & kEffect) != 0 ||
              pop.n_regions != 0) {
            pure_pb = false;
            break;
          }
        }
        const std::optional<Op> py = pure_pb ? yield_of(m, pr) : std::nullopt;
        auto is_const_zero = [&](ValueId v) {
          if (v.v >= info.def_op.size() || !info.def_op[v.v].valid())
            return false;
          const Op d = m.op(info.def_op[v.v]);
          return d.kind == OpKind::Const && m.type(v).elem == Elem::F64 &&
                 m.type(v).size() == 1 && m.pool[d.aux] == 0.0 &&
                 !std::signbit(m.pool[d.aux]);
        };
        for (int j = 0; j < (int)op.aux; ++j) {
          if (py && j < py->n_in && is_const_zero(m.in(*py, j))) continue;
          for (int k = 0; k < op.n_out; ++k) edge(m.in(op, j), m.out(op, k));
        }
        break;
      }
      case OpKind::For: {
        const Region& body = m.region(op, 0);
        const std::optional<Op> y = yield_of(m, body);
        for (int k = 0; k < op.n_out && (size_t)k + 1 < body.args.size(); ++k) {
          const ValueId a = body.args[(size_t)k + 1];
          edge(m.in(op, 2 + k), a);
          if (y && k < y->n_in) edge(m.in(*y, k), a);
          edge(a, m.out(op, k));
        }
        break;
      }
      case OpKind::While: {
        const Region& before = m.region(op, 0);
        const Region& after = m.region(op, 1);
        const std::optional<Op> yb = yield_of(m, before);
        const std::optional<Op> ya = yield_of(m, after);
        for (int k = 0; k < op.n_in && (size_t)k < before.args.size(); ++k) {
          edge(m.in(op, k), before.args[(size_t)k]);
          if (ya && k < ya->n_in) edge(m.in(*ya, k), before.args[(size_t)k]);
        }
        for (int j = 0; yb && j < op.n_out && j + 1 < yb->n_in; ++j) {
          if ((size_t)j < after.args.size())
            edge(m.in(*yb, j + 1), after.args[(size_t)j]);
          edge(m.in(*yb, j + 1), m.out(op, j));
        }
        break;
      }
      case OpKind::If:
        for (int b = 0; b < op.n_regions; ++b) {
          const std::optional<Op> y = yield_of(m, m.region(op, b));
          for (int k = 0; y && k < op.n_out && k < y->n_in; ++k)
            edge(m.in(*y, k), m.out(op, k));
        }
        break;
      case OpKind::Yield:
      case OpKind::TargetAdd:
        break;
      case OpKind::CallKernel: {
        const KernelSite& site = m.sites[op.aux];
        if (!ignore_kernel_masks && site.backward == nullptr) break;
        for (int k = 0; k < op.n_out; ++k)
          for (int j = 0; j < op.n_in; ++j)
            if (ignore_kernel_masks || ((site.adjoint_mask >> j) & 1u) != 0)
              edge(m.in(op, j), m.out(op, k));
        break;
      }
      case OpKind::Const:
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
        for (int k = 0; k < op.n_out; ++k)
          for (int j = 0; j < op.n_in; ++j) edge(m.in(op, j), m.out(op, k));
        break;
      case OpKind::DynAlloc:
        if (static_cast<DynInitKind>(op.aux) == DynInitKind::ScalarFill &&
            op.n_in >= 1 && op.n_out >= 1)
          edge(m.in(op, op.n_in - 1), m.out(op, 0));
        break;
      case OpKind::DynView:
      case OpKind::DynGather:
      case OpKind::DynMaterialize:
      case OpKind::DynNarrowToStatic:
      case OpKind::DynLoad:
        if (op.n_in >= 1 && op.n_out >= 1) edge(m.in(op, 0), m.out(op, 0));
        break;
      case OpKind::CallUdf:
        for (int i = 0; i < op.n_in; ++i)
          for (int o = 0; o < op.n_out; ++o) edge(m.in(op, i), m.out(op, o));
        break;
      case OpKind::DynStore:
        if (op.n_in >= 3 && op.n_out >= 1) {
          edge(m.in(op, 0), m.out(op, 0));
          edge(m.in(op, op.n_in - 1), m.out(op, 0));
        }
        break;
      case OpKind::DynScatterAdd:
      case OpKind::DynScatterAssign:
        if (op.n_in >= 3 && op.n_out >= 1) {
          edge(m.in(op, 0), m.out(op, 0));
          edge(m.in(op, 2), m.out(op, 0));
        }
        break;
      case OpKind::DynDim:
      case OpKind::Count_:
        break;
    }
  }
}

// Flat CSR derivative reachability graph built from `derivative_edges`.
// Shared by pass activity (`stanlir_passes.cpp`), reverse AD
// (`stanlir_ad.cpp`), and forward-mode tangent cloning (`stanlir_tangent.cpp`).
struct DerivativeGraph {
  size_t nv = 0;
  std::vector<uint32_t> fwd_start, fwd_to;
  std::vector<uint32_t> bwd_start, bwd_to;

  static DerivativeGraph build(const Module& m, const FnInfo& info,
                               bool build_bwd = false,
                               bool ignore_kernel_masks = false) {
    DerivativeGraph g;
    g.nv = m.types.size();
    g.fwd_start.assign(g.nv + 1, 0);
    if (build_bwd) g.bwd_start.assign(g.nv + 1, 0);
    derivative_edges(
        m, info,
        [&](ValueId a, ValueId b) {
          ++g.fwd_start[a.v + 1];
          if (build_bwd) ++g.bwd_start[b.v + 1];
        },
        ignore_kernel_masks);
    for (size_t v = 0; v < g.nv; ++v) {
      g.fwd_start[v + 1] += g.fwd_start[v];
      if (build_bwd) g.bwd_start[v + 1] += g.bwd_start[v];
    }
    g.fwd_to.resize(g.fwd_start[g.nv]);
    std::vector<uint32_t> fat(g.fwd_start.begin(), g.fwd_start.end() - 1);
    std::vector<uint32_t> bat;
    if (build_bwd) {
      g.bwd_to.resize(g.bwd_start[g.nv]);
      bat.assign(g.bwd_start.begin(), g.bwd_start.end() - 1);
    }
    derivative_edges(
        m, info,
        [&](ValueId a, ValueId b) {
          g.fwd_to[fat[a.v]++] = b.v;
          if (build_bwd) g.bwd_to[bat[b.v]++] = a.v;
        },
        ignore_kernel_masks);
    return g;
  }

  static std::vector<uint8_t> flood(size_t nv,
                                    const std::vector<uint32_t>& start,
                                    const std::vector<uint32_t>& to,
                                    const std::vector<uint32_t>& seeds) {
    std::vector<uint8_t> seen(nv, 0);
    std::vector<uint32_t> stack;
    stack.reserve(seeds.size());
    for (uint32_t v : seeds) {
      if (v < nv && !seen[v]) {
        seen[v] = 1;
        stack.push_back(v);
      }
    }
    while (!stack.empty()) {
      const uint32_t v = stack.back();
      stack.pop_back();
      for (uint32_t e = start[v]; e < start[v + 1]; ++e) {
        const uint32_t w = to[e];
        if (!seen[w]) {
          seen[w] = 1;
          stack.push_back(w);
        }
      }
    }
    return seen;
  }

  std::vector<uint8_t> flood_fwd(const std::vector<uint32_t>& seeds) const {
    return flood(nv, fwd_start, fwd_to, seeds);
  }
  std::vector<uint8_t> flood_bwd(const std::vector<uint32_t>& seeds) const {
    return flood(nv, bwd_start, bwd_to, seeds);
  }
};

struct Affine {
  uint32_t iv = kNone;
  int64_t coef = 0, off = 0, ivlo = 0, ivhi = 0;
  int64_t lo() const {
    return iv == kNone ? off : std::min(coef * ivlo, coef * ivhi) + off;
  }
  int64_t hi() const {
    return iv == kNone ? off : std::max(coef * ivlo, coef * ivhi) + off;
  }
  bool sane() const {
    return std::llabs(coef) <= INT_MAX && std::llabs(off) <= INT_MAX &&
           fits_i32(lo()) && fits_i32(hi());
  }
};

// Runs ops of `m` with the interpreter, in a function of their own that is
// added for the evaluator's lifetime. Values persist between runs, so an op
// may read what an earlier run computed. The module's layout is restored
// afterwards; nothing may be appended to the pool meanwhile. `m` may be
// at any stage: the evaluator calls interpret() and interpret_op() on a
// frame of its own (InterpRunner takes only IrStage::Core), and runs the
// ops that Core does not have (Reduce, Copy) itself.
class FoldEvaluator {
 public:
  FoldEvaluator(Module& m, const double* data, const std::vector<OpId>& ops,
                int64_t* evals = nullptr,
                const std::vector<ValueId>* extra_vals = nullptr);
  FoldEvaluator(const FoldEvaluator&) = delete;
  FoldEvaluator& operator=(const FoldEvaluator&) = delete;
  ~FoldEvaluator();

  bool run(const std::vector<OpId>& ops);
  bool run_one(OpId oi);
  bool run_counted(OpId oi, int64_t* budget);
  bool has_value(ValueId v) const {
    return v.v < used_.size() && used_[v.v] != 0;
  }
  bool has_prefilled(ValueId v) const {
    return v.v < prefilled_.size() && prefilled_[v.v] != 0;
  }
  void set(ValueId v, const double* x);
  const double* value(ValueId v) const;
  std::vector<double> copy(ValueId v) const;

  // RAII scope redirecting evaluation into a caller-owned scratch buffer of
  // the same layout as `vals_` so speculative evaluation never mutates main
  // evaluator state. `scratch` is initialized with prefilled Const/Arg slots
  // on first use and reused across scopes in O(1) via vector swap.
  class ScratchGuard {
   public:
    ScratchGuard(FoldEvaluator& fe, std::vector<double>& scratch)
        : fe_(fe), scratch_(scratch) {
      if (scratch_.size() != fe_.vals_.size()) {
        scratch_.assign(fe_.vals_.size(), 0.0);
        for (size_t v = 0; v < fe_.prefilled_.size(); ++v) {
          if (!fe_.prefilled_[v]) continue;
          const int64_t n = fe_.m_.types[v].size();
          const int64_t off = fe_.m_.val_offset[v];
          if (n > 0)
            std::memcpy(scratch_.data() + off, fe_.vals_.data() + off,
                        (size_t)n * sizeof(double));
        }
      }
      std::swap(fe_.vals_, scratch_);
      fe_.frame_.vals = fe_.vals_.data();
    }
    ScratchGuard(const ScratchGuard&) = delete;
    ScratchGuard& operator=(const ScratchGuard&) = delete;
    ~ScratchGuard() {
      std::swap(fe_.vals_, scratch_);
      fe_.frame_.vals = fe_.vals_.data();
    }
    void copy_from_main(ValueId v) const { copy_from_main_to(v, v); }
    void copy_from_main_to(ValueId src, ValueId dst) const {
      if (!fe_.has_value(src) || !fe_.has_value(dst)) return;
      const int64_t n = fe_.m_.types[src.v].size();
      if (n <= 0 || n != fe_.m_.types[dst.v].size()) return;
      std::memcpy(fe_.vals_.data() + fe_.m_.val_offset[dst.v],
                  scratch_.data() + fe_.m_.val_offset[src.v],
                  (size_t)n * sizeof(double));
    }

   private:
    FoldEvaluator& fe_;
    std::vector<double>& scratch_;
  };

 private:
  bool contains_non_core_op(OpId oi) const;
  bool contains_non_core(const std::vector<OpId>& ops) const;
  bool run_leaf(OpId oi);
  void copy_val(ValueId dst, ValueId src);
  bool run_high_region(RegionId r, OpId& yield_oi);
  bool run_high_op(OpId oi);
  bool run_high_ops(const std::vector<OpId>& ops);
  void layout(const std::vector<OpId>& ops,
              const std::vector<ValueId>* extra_vals);

  Module& m_;
  int64_t* evals_ = nullptr;
  std::vector<uint8_t> used_;
  std::vector<uint8_t> prefilled_;
  uint32_t fn_ = kNone;
  RegionId region_{};
  std::vector<uint32_t> saved_storage_;
  std::vector<int64_t> saved_offset_;
  int64_t saved_n_ = 0;
  std::string sink_;
  std::vector<double> vals_;
  SiteStorage sites_;
  EvalState eval_;
  IrFrame frame_;
};

void apply_remap(Module& m, uint32_t fn_idx, const Remap& rm);
int drop_ops(Module& m, uint32_t fn_idx, const std::vector<uint8_t>& drop);
FnInfo analyze(const Module& m, uint32_t fn_idx, bool activity = true);

// The analyses of one function, built when a pass first asks for them and
// shared by the passes that follow until the IR changes. A pass reports how
// many changes it made (changed); any change drops the analyses, and so does
// a change in the number of ops, values, operands, regions or constants that
// a pass forgot to count. Under STANLI_VERIFY_IR every reuse is checked
// against a fresh analyze. Do not hold the FnInfo across a call that may
// change the IR.
class AnalysisCache {
 public:
  AnalysisCache(const Module& m, uint32_t fn_idx) : m_(m), fn_(fn_idx) {}
  AnalysisCache(const AnalysisCache&) = delete;
  AnalysisCache& operator=(const AnalysisCache&) = delete;

  // With activity, FnInfo::act works too.
  const FnInfo& info(bool activity);
  // Returns n; drops the analyses when n > 0.
  int changed(int n) {
    if (n > 0) invalidate();
    return n;
  }
  void invalidate() { info_.reset(); }
  // How many times the FnInfo was built from scratch.
  int64_t builds() const { return builds_; }

 private:
  struct Stamp {
    size_t ops = 0, values = 0, operands = 0, regions = 0, pool = 0;
    bool operator==(const Stamp& o) const {
      return ops == o.ops && values == o.values && operands == o.operands &&
             regions == o.regions && pool == o.pool;
    }
  };
  Stamp stamp() const {
    return {m_.num_ops(), m_.types.size(), m_.operands.size(),
            m_.regions.size(), m_.pool.size()};
  }

  const Module& m_;
  uint32_t fn_;
  std::optional<FnInfo> info_;
  Stamp at_;
  int64_t builds_ = 0;
};

// ---------------------------------------------------------------------------
// Shared by the pass files (stanlir_passes.cpp and stanlir_pass_*.cpp).

inline void set_ins(Module& m, OpId oi, const std::vector<ValueId>& ins) {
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

inline void set_outs(Module& m, OpId oi, const std::vector<ValueId>& outs) {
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

template <typename T>
inline std::vector<T> keep_by_mask(const std::vector<T>& v,
                                   const std::vector<uint8_t>& keep,
                                   size_t prefix = 0) {
  std::vector<T> out(v.begin(),
                     v.begin() + static_cast<std::ptrdiff_t>(prefix));
  for (size_t k = prefix; k < v.size(); ++k)
    if (keep[k - prefix]) out.push_back(v[k]);
  return out;
}

// Atomically filter results of an If op and both branch Yields.
inline bool filter_if_results(Module& m, OpId if_oi,
                              const std::vector<uint8_t>& keep) {
  const Op op = m.op(if_oi);
  if (op.kind != OpKind::If || op.n_regions != 2 || keep.size() != op.n_out)
    return false;
  const RegionId rt = op.region_id(0), re = op.region_id(1);
  if (m.region(rt).ops.empty() || m.region(re).ops.empty()) return false;
  const OpId yt = m.region(rt).ops.back(), ye = m.region(re).ops.back();
  const Op ytop = m.op(yt), yeop = m.op(ye);
  if (ytop.kind != OpKind::Yield || yeop.kind != OpKind::Yield ||
      ytop.n_in != op.n_out || yeop.n_in != op.n_out)
    return false;
  set_outs(m, if_oi, keep_by_mask(outs_of(m, op), keep));
  set_ins(m, yt, keep_by_mask(ins_of(m, ytop), keep));
  set_ins(m, ye, keep_by_mask(ins_of(m, yeop), keep));
  return true;
}

// Atomically filter carried slots of a forward For op (init operands, results,
// body args after iv, and optionally body Yield operands).
inline bool filter_for_carries(Module& m, OpId for_oi,
                               const std::vector<uint8_t>& keep,
                               bool update_yield = true) {
  const Op op = m.op(for_oi);
  if (op.kind != OpKind::For || (op.law & kForReverse) != 0 ||
      op.n_regions != 1 || keep.size() != op.n_out || op.n_in != op.n_out + 2)
    return false;
  const RegionId rb = op.region_id(0);
  if (m.region(rb).args.size() != keep.size() + 1) return false;
  OpId yi{};
  if (update_yield) {
    if (m.region(rb).ops.empty()) return false;
    yi = m.region(rb).ops.back();
    const Op yop = m.op(yi);
    if (yop.kind != OpKind::Yield || yop.n_in != op.n_out) return false;
  }
  set_ins(m, for_oi, keep_by_mask(ins_of(m, op), keep, 2));
  set_outs(m, for_oi, keep_by_mask(outs_of(m, op), keep));
  m.region(rb).args = keep_by_mask(m.region(rb).args, keep, 1);
  if (update_yield) set_ins(m, yi, keep_by_mask(ins_of(m, m.op(yi)), keep));
  return true;
}

// Atomically erase one carried slot of a forward For op.
inline bool erase_for_carry(Module& m, OpId for_oi, int slot,
                            bool update_yield = true) {
  const Op op = m.op(for_oi);
  if (slot < 0 || slot >= op.n_out) return false;
  std::vector<uint8_t> keep(op.n_out, 1);
  keep[static_cast<size_t>(slot)] = 0;
  return filter_for_carries(m, for_oi, keep, update_yield);
}

// Atomically filter carried (before) and forwarded (after/result) slots of a
// While op.
inline bool filter_while_carries(Module& m, OpId while_oi,
                                 const std::vector<uint8_t>& keep_carry,
                                 const std::vector<uint8_t>& keep_fwd) {
  const Op op = m.op(while_oi);
  if (op.kind != OpKind::While || op.n_regions != 2 ||
      keep_carry.size() != op.n_in || keep_fwd.size() != op.n_out)
    return false;
  const RegionId rb = op.region_id(0), ra = op.region_id(1);
  if (m.region(rb).ops.empty() || m.region(ra).ops.empty()) return false;
  const OpId yb = m.region(rb).ops.back(), ya = m.region(ra).ops.back();
  const Op ybop = m.op(yb), yaop = m.op(ya);
  if (ybop.kind != OpKind::Yield || yaop.kind != OpKind::Yield ||
      m.region(rb).args.size() != op.n_in || yaop.n_in != op.n_in ||
      m.region(ra).args.size() != op.n_out || ybop.n_in != op.n_out + 1)
    return false;
  set_ins(m, while_oi, keep_by_mask(ins_of(m, op), keep_carry));
  set_outs(m, while_oi, keep_by_mask(outs_of(m, op), keep_fwd));
  m.region(rb).args = keep_by_mask(m.region(rb).args, keep_carry);
  m.region(ra).args = keep_by_mask(m.region(ra).args, keep_fwd);
  set_ins(m, yb, keep_by_mask(ins_of(m, ybop), keep_fwd, 1));
  set_ins(m, ya, keep_by_mask(ins_of(m, yaop), keep_carry));
  return true;
}

template <typename T>
bool same_ids(const std::vector<T>& a, const std::vector<T>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                    [](T x, T y) { return x.v == y.v; });
}

inline const double* const_data(const Module& m, const FnInfo& I, ValueId v) {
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

// Every element of a constant `v` equals x (as numbers).
inline bool const_all(const Module& m, const FnInfo& I, ValueId v, double x) {
  const double* p = const_data(m, I, v);
  if (!p) return false;
  const int64_t n = len(m, v);
  if (n < 1) return false;
  for (int64_t k = 0; k < n; ++k)
    if (!(p[k] == x)) return false;
  return true;
}

inline bool single_element_insert(const Module& m, const Op& op) {
  if (op.kind != OpKind::Insert || op.n_in < 3 || op.n_out != 1 ||
      (op.law & kInsertRun))
    return false;
  return !(op.n_in == 3 && m.type(m.in(op, 1)).rank >= 1);
}

inline std::vector<int64_t> operand_lengths(const Module& m, const Op& op) {
  std::vector<int64_t> l;
  for (int k = 0; k < op.n_in; ++k) l.push_back(len(m, m.in(op, k)));
  return l;
}

// Values whose storage slot in Module::storage_of is shared with another value
// (e.g. an in-place Insert or coalesced container version). Post-AD passes
// never CSE or hoist ops touching aliased storage.
std::vector<uint8_t> aliased_storage_values(const Module& m);

// The flat element that the index operands [first, first + count) of `op`
// select in a container of type `t`, as an affine form (the interpreter's
// flat_index). False when it cannot be expressed or a per-axis index could
// leave its axis.
bool flat_index_affine(const Module& m, const FnInfo& I, const Op& op,
                       int first, int count, const Type& t, Affine* out);

// A control op whose regions hold only pure ops (and Yields), none of
// which may throw unless `allow_throw`. When `allow_check_index` is set,
// CheckIndex ops are skipped; when `allow_reject` is set, Reject ops are too.
bool pure_subtree(const Module& m, const Op& op, bool allow_throw,
                  bool allow_reject = false, bool allow_check_index = false);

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

// The facts of a constant, or of data that `data` (by default
// m.data_pool) holds; null when v is neither.
const ValueFacts* value_facts(const Module& m, const FnInfo& I, ValueId v,
                              const double* data = nullptr,
                              int64_t data_size = 0);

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
bool prove_bound_at(const Module& m, const FnInfo& I, OpId at_oi, ValueId x,
                    bool is_lower, double bound, bool strict = false,
                    int depth = 0, OpId hoist_root = {}, OpId hoist_to = {});

enum class ValProp : uint8_t { NotNan = 0, Finite = 1 };

bool prove_prop_at(const Module& m, const FnInfo& I, OpId at_oi, ValueId x,
                   ValProp prop, int depth = 0);

// Passes that one pass file runs and another schedules. Each returns the
// number of changes it made.
int prove_no_throw(Module& m, uint32_t fn_idx, AnalysisCache& C, PassStats* st);
int rewrite_binomial_inv_logit(Module& m, uint32_t fn_idx,
                               AnalysisCache* C = nullptr);
int dce_and_cleanup(Module& m, uint32_t fn_idx, AnalysisCache& C,
                    PassStats* stats = nullptr);
// Narrow verifier-valid carry cleanup: prunes unread loop carries / dead If
// results and deletes any dead body ops that referenced them, updating `C`.
int prune_carried_and_dce(Module& m, uint32_t fn_idx, AnalysisCache& C,
                          PassStats* stats = nullptr);
int const_fold_and_licm(Module& m, uint32_t fn_idx, AnalysisCache& C,
                        const PassOptions& opt, PassStats* stats = nullptr);
int forward_stores_and_inplace(Module& m, uint32_t fn_idx, AnalysisCache& C,
                               const PassOptions& opt,
                               PassStats* stats = nullptr);
PassStats run_stanlir_passes_cached(Module& m, uint32_t fn_idx,
                                    AnalysisCache& C, const PassOptions& opt);
int sroa_small_vectors(Module& m, uint32_t fn_idx, AnalysisCache& C,
                       const PassOptions& opt);
int hoist_check_loops_to_leaf_guards(Module& m, uint32_t fn_idx, PassStats* st);
int algebraic_identities(Module& m, uint32_t fn_idx, AnalysisCache& C,
                         const PassOptions& opt, PassStats* st);
int fold_constants(Module& m, uint32_t fn_idx, AnalysisCache& C,
                   const PassOptions& opt, PassStats* st);
// Loop-invariant code motion (class Licm); returns the ops hoisted.
int run_licm(Module& m, uint32_t fn_idx, AnalysisCache& C);
int fold_control(Module& m, uint32_t fn_idx, AnalysisCache& C, PassStats* st);
int hoist_counted_terms(Module& m, uint32_t fn_idx, PassStats* stats);
int mark_block_loops(Module& m, uint32_t fn_idx);
void vectorize_for_interp(Module& m, uint32_t fn_idx, PassStats* stats,
                          bool block_loops);
int ifs_to_selects(Module& m, uint32_t fn_idx);
int collapse_idempotent_loops(Module& m, uint32_t fn_idx, PassStats* stats);

bool const_scalar(const Module& m, const FnInfo& I, ValueId v, double* x);
bool for_bounds(const Module& m, const FnInfo& I, const Op& op, int64_t* lo,
                int64_t* hi);
inline bool const_fwd_for(const Module& m, const FnInfo& I, OpId for_oi,
                          int64_t* lo, int64_t* hi) {
  if (for_oi.v >= I.op_region.size() || !I.op_region[for_oi.v].valid())
    return false;
  const Op fo = m.op(for_oi);
  return !(fo.law & kForReverse) && fo.n_regions == 1 &&
         for_bounds(m, I, fo, lo, hi) && *hi >= *lo;
}
bool affine_of(const Module& m, const FnInfo& I, ValueId v, Affine* out,
               int depth = 0);
int64_t const_flat_index(const Module& m, const FnInfo& I, const Op& op,
                         int first, int count, const Type& t);
bool stateful_kernel(const Module& m, const Op& op);
bool pure_kind(const Module& m, const Op& op);
std::vector<ValueId> all_reads(const Module& m, const Op& op);
int dead_code(Module& m, uint32_t fn_idx);
int copy_propagate(Module& m, uint32_t fn_idx);
// With a cache shared by the passes around them.
int dead_code(Module& m, uint32_t fn_idx, AnalysisCache& C);
int copy_propagate(Module& m, uint32_t fn_idx, AnalysisCache& C);
bool rebind(const KernelSite& old, uint16_t opcode, uint8_t variant,
            const std::vector<int64_t>& in_len, int64_t out_len,
            KernelSite* out);
inline bool valid_const_elements(Elem elem, const double* data, int64_t n) {
  if (elem == Elem::F64) return true;
  if (elem == Elem::I1) {
    for (int64_t i = 0; i < n; ++i)
      if (!(data[i] == 0.0 || data[i] == 1.0)) return false;
    return true;
  }
  if (elem == Elem::I32) {
    for (int64_t i = 0; i < n; ++i) {
      const double x = data[i];
      if (!std::isfinite(x) || std::trunc(x) != x ||
          x < (double)std::numeric_limits<int32_t>::min() ||
          x > (double)std::numeric_limits<int32_t>::max())
        return false;
    }
    return true;
  }
  return false;
}
bool match_twosum_carried_loop(const Module& m, const FnInfo& I, const Op& loop,
                               RegionId body_r, ValueId* sum_arg,
                               ValueId* comp_arg, ValueId* term_out,
                               ValueId* y_sum_out, ValueId* y_comp_out);
// Read-only plan produced by plan_vectorizable_loops without cloning the
// module or rewriting any regions.
struct LoopPlan {
  std::vector<uint8_t> vectorized;
  // 0 = not evaluated, 1 = false, 2 = true (loop_runs_better_in_blocks cache).
  std::vector<uint8_t> runs_in_blocks;

  bool takes(OpId oi) const {
    return oi.v < vectorized.size() && vectorized[oi.v] != 0;
  }
  uint8_t block_state(OpId oi) const {
    return oi.v < runs_in_blocks.size() ? runs_in_blocks[oi.v] : 0;
  }
};

LoopPlan plan_vectorizable_loops(const Module& m, uint32_t fn_idx,
                                 bool block_loops = true);
int vectorize_loops(Module& m, uint32_t fn_idx, PassStats* stats,
                    bool block_loops = true);
// Whether the block engines run the For `li` of a log density faster than
// the whole-container form that vectorize_loops would give it.
bool loop_runs_better_in_blocks(const Module& m, uint32_t fn_idx, OpId li);
bool calls_checked_math(const Op& op);
// Whether op may throw when it runs at `at` instead of where it is: its
// flags say so, or it checks a domain (Lbeta, Log1m, checked Log1p) that the
// guards dominating `at` do not prove. A proof that cleared kMayThrow on such
// an op holds only where the op was. hoist_root and hoist_to: as `at` will be
// once hoist_root moves in front of hoist_to.
bool op_may_throw_at(const Module& m, const FnInfo& I, const Op& op, OpId at,
                     OpId hoist_root = {}, OpId hoist_to = {});
// Whether op may throw wherever it runs: its flags say so, or it checks a
// domain when it runs, even one that a proof showed to hold at its position.
bool op_can_ever_throw(const Module& m, const Op& op);
struct DenseValueMap {
  static constexpr size_t kSmallCap = 32;
  std::vector<std::pair<uint32_t, ValueId>> small_;
  std::vector<ValueId> vals_;
  std::vector<uint32_t> keys_;
  bool dense_ = false;
  ValueId get(uint32_t k) const {
    if (dense_) return k < vals_.size() ? vals_[k] : ValueId{};
    for (const auto& kv : small_)
      if (kv.first == k) return kv.second;
    return ValueId{};
  }
  ValueId get_or(uint32_t k, ValueId fallback) const {
    const ValueId v = get(k);
    return v.valid() ? v : fallback;
  }
  bool contains(uint32_t k) const { return get(k).valid(); }
  bool count(uint32_t k) const { return contains(k); }
  void promote_(uint32_t extra_k) {
    uint32_t max_k = extra_k;
    for (const auto& kv : small_)
      if (kv.first > max_k) max_k = kv.first;
    vals_.assign(static_cast<size_t>(max_k) + 1, ValueId{});
    keys_.reserve(small_.size() + 1);
    for (const auto& kv : small_) {
      if (!vals_[kv.first].valid()) keys_.push_back(kv.first);
      vals_[kv.first] = kv.second;
    }
    small_.clear();
    dense_ = true;
  }
  ValueId& operator[](uint32_t k) {
    if (!dense_) {
      for (auto& kv : small_)
        if (kv.first == k) return kv.second;
      if (small_.size() < kSmallCap) {
        small_.push_back({k, ValueId{}});
        return small_.back().second;
      }
      promote_(k);
    }
    if (k >= vals_.size()) vals_.resize(static_cast<size_t>(k) + 1);
    if (!vals_[k].valid()) keys_.push_back(k);
    return vals_[k];
  }
  void set(uint32_t k, ValueId v) { (*this)[k] = v; }
  bool insert(uint32_t k, ValueId v = ValueId{1}) {
    ValueId& slot = (*this)[k];
    const bool is_new = !slot.valid();
    slot = v;
    return is_new;
  }
  ValueId at(uint32_t k) const { return get(k); }
  template <typename F>
  void for_each_key(F&& f) const {
    if (dense_) {
      for (uint32_t k : keys_) f(k);
    } else {
      for (const auto& kv : small_) f(kv.first);
    }
  }
  void clear() {
    if (dense_) {
      for (uint32_t k : keys_) vals_[k] = ValueId{};
      keys_.clear();
    } else {
      small_.clear();
    }
  }
};

struct DenseBitSet {
  std::vector<uint8_t> bits;
  std::vector<uint32_t> keys;
  size_t count_ = 0;
  explicit DenseBitSet(size_t n = 0) : bits(n, 0) {}
  bool empty() const { return count_ == 0; }
  bool count(uint32_t k) const { return k < bits.size() && bits[k] != 0; }
  bool has(uint32_t k) const { return count(k); }
  bool insert(uint32_t k) {
    if (k >= bits.size()) bits.resize(k + 1, 0);
    if (bits[k]) return false;
    bits[k] = 1;
    keys.push_back(k);
    ++count_;
    return true;
  }
  bool add(uint32_t k) { return insert(k); }
  void erase(uint32_t k) {
    if (k < bits.size() && bits[k]) {
      bits[k] = 0;
      --count_;
    }
  }
  void clear() {
    for (uint32_t k : keys) bits[k] = 0;
    keys.clear();
    count_ = 0;
  }
};

OpId clone_op(Module& m, OpId oi, DenseValueMap& vmap);
ValueId inline_const_i1(Builder& b, bool v);

// Cumulative preparation-time budget shared across loop-data partial
// evaluation, data-guard partitioning, loop data-reduction folding, and
// multi-shape trace recording (`pass_loop_data_tables`).
struct PrepEvalBudget {
  static constexpr int64_t kDefaultMaxEvalOps = int64_t{8} << 20;
  static constexpr int64_t kDefaultMaxTableBytes = int64_t{4} << 20;
  static constexpr int64_t kDefaultRecordMaxEvalOps = int64_t{1} << 24;
  static constexpr int64_t kDefaultRecordMaxTableBytes = int64_t{64} << 20;
  static constexpr int64_t kDefaultMaxNestedTuples = 4096;
  static constexpr int64_t kDefaultMax1DTuples = 65536;
  static constexpr int64_t kDefaultMaxZeroTableTrips = int64_t{1} << 20;
  static constexpr int kMaxLoopDepth = 8;
  static constexpr int64_t kDefaultMaxPerLoopTableBytes = 65536;
  static constexpr int64_t kDefaultMax1DTableBytes =
      65536 * static_cast<int64_t>(sizeof(double));
  static constexpr int64_t kDefaultMaxValueElems = 4096;

  int64_t eval_ops = 0;
  int64_t record_eval_ops = 0;
  int64_t table_bytes = 0;
  int64_t record_table_bytes = 0;
  int64_t max_eval_ops = kDefaultMaxEvalOps;
  int64_t max_table_bytes = kDefaultMaxTableBytes;
  int64_t record_max_eval_ops = kDefaultRecordMaxEvalOps;
  int64_t record_max_table_bytes = kDefaultRecordMaxTableBytes;
  int64_t max_nested_tuples = kDefaultMaxNestedTuples;
  int64_t max_1d_tuples = kDefaultMax1DTuples;
  int64_t max_zero_table_trips = kDefaultMaxZeroTableTrips;
  int64_t max_per_loop_table_bytes = kDefaultMaxPerLoopTableBytes;
  int64_t max_1d_table_bytes = kDefaultMax1DTableBytes;
  int64_t max_value_elems = kDefaultMaxValueElems;

  bool eval_exhausted() const { return eval_ops >= max_eval_ops; }
  bool can_eval(int64_t n) const {
    return n >= 0 && eval_ops <= max_eval_ops - n;
  }
  bool can_table(int64_t bytes) const {
    return bytes >= 0 && table_bytes <= max_table_bytes - bytes;
  }
  int64_t remaining_record_evals() const {
    return std::max<int64_t>(0, record_max_eval_ops - record_eval_ops);
  }
  int64_t remaining_record_table_bytes() const {
    return std::max<int64_t>(
        0, record_max_table_bytes - record_table_bytes - table_bytes);
  }
};

struct LoopDataSlice {
  std::vector<OpId> outer_ops;
  std::vector<OpId> inner_ops;
};

struct LoopDataEvalSummary {
  bool ok = false;
  bool all_finite = true;
  bool all_zero = true;
  bool any_zero = false;
  bool any_pos = false;
  bool any_neg = false;
  bool first_true = false;
  int64_t true_count = 0;
  double sum = 0.0;
  double comp = 0.0;
  double sum_abs = 0.0;
  double max_abs = 0.0;
};

// Reusable backward-slice collector and FoldEvaluator driver for pure data
// expressions inside counted For loops. Caches evaluated `outer_ops` across
// slices and charges a shared `PrepEvalBudget`.
class LoopDataSliceEvaluator {
 public:
  static constexpr size_t kDefaultMaxSliceOps = 256;

  LoopDataSliceEvaluator(Module& m, uint32_t fn_idx, const FnInfo& I,
                         const StageMap& stage, const PassOptions& opt,
                         PrepEvalBudget* budget);
  LoopDataSliceEvaluator(const LoopDataSliceEvaluator&) = delete;
  LoopDataSliceEvaluator& operator=(const LoopDataSliceEvaluator&) = delete;
  ~LoopDataSliceEvaluator();

  // Release FoldEvaluator before mutating `m`.
  void reset();

  bool collect_slice(const std::vector<ValueId>& roots, RegionId body_r,
                     ValueId iv, LoopDataSlice* out,
                     size_t max_slice_ops = kDefaultMaxSliceOps) const;

  LoopDataEvalSummary eval_scalar_summary(ValueId root, RegionId body_r,
                                          ValueId iv, int64_t lo, int64_t N);

  bool eval_any_conjunction(const std::vector<ValueId>& roots, RegionId body_r,
                            ValueId iv, int64_t lo, int64_t N, bool* any_true);

  bool eval_partition(ValueId cond, RegionId body_r, ValueId iv, int64_t lo,
                      int64_t N, std::vector<int32_t>* idx_true,
                      std::vector<int32_t>* idx_false);

  PrepEvalBudget& budget() { return *budget_; }
  const PrepEvalBudget& budget() const { return *budget_; }

 private:
  FoldEvaluator& ensure_ev();
  bool check_and_eval_outer(const std::vector<OpId>& outer_ops,
                            int64_t inner_cost);

  Module& m_;
  uint32_t fn_;
  const FnInfo& I_;
  const StageMap& stage_;
  const double* data_ = nullptr;
  int64_t data_size_ = 0;
  PrepEvalBudget* budget_ = nullptr;
  std::unique_ptr<FoldEvaluator> ev_;
  std::vector<uint8_t> outer_done_;
  std::vector<uint8_t> outer_failed_;
};

struct StagedLoopEvalOptions {
  bool slice_and_gather = false;
  bool hoist_and_spec = false;
  bool partition_selects = false;
  bool fold_target_terms = false;
  bool fold_carried_add_inv = false;
  bool fold_bool_or = false;
  int max_rounds = 2;
};

struct StagedLoopEvalResult {
  int slice_and_gather_rewrites = 0;
  int hoist_and_spec_rewrites = 0;
  int partition_rewrites = 0;
  int target_fold_rewrites = 0;
};

struct SpecOpMap {
  std::vector<size_t> by_op;
  std::vector<size_t> sids;
  void set(uint32_t oi, size_t sid) {
    if (oi >= by_op.size()) by_op.resize(oi + 1, ~size_t{0});
    if (by_op[oi] == ~size_t{0}) sids.push_back(sid);
    by_op[oi] = sid;
  }
  size_t get(uint32_t oi) const {
    return oi < by_op.size() ? by_op[oi] : ~size_t{0};
  }
};

int run_trip_slice_and_gather_rewrites(
    Module& m, uint32_t fn_idx, const PassOptions& opt, PassStats* stats,
    PrepEvalBudget* budget, const SpecOpMap* spec_by_op = nullptr,
    std::vector<uint8_t>* failed_spec = nullptr,
    int64_t* rem_evals_io = nullptr, int64_t* rem_doubles_io = nullptr);

int loop_data_tables_with_budget(Module& m, uint32_t fn_idx,
                                 const PassOptions& opt,
                                 const LoopTableOptions& topt, PassStats* stats,
                                 PrepEvalBudget* budget);

int partition_data_select_loops_once(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt, PassStats* stats,
                                     const FnInfo& I, const StageMap& stage,
                                     LoopDataSliceEvaluator& slice_ev);

// Whether reordering N additive terms (e.g. partitioning a loop into
// true/false index subsets) cannot overflow a finite sum into +/-Inf:
// every term has a provable finite bound with N * |terms| * max_abs <=
// kMaxSafeScaledAbs.
bool reduction_terms_reorder_safe(const Module& m, const FnInfo& I,
                                  const std::vector<ValueId>& terms, int64_t N);

int fold_loop_target_terms_once(Module& m, uint32_t fn_idx,
                                const PassOptions& opt, PassStats* stats,
                                const FnInfo& I, const StageMap& stage,
                                LoopDataSliceEvaluator& slice_ev);

int fold_carried_add_invariant_loops(
    Module& m, uint32_t fn_idx, PassStats* stats, const FnInfo& I,
    LoopDataSliceEvaluator* slice_ev = nullptr);

int fold_bool_or_reduction_loops(Module& m, const PassOptions& opt,
                                 PassStats* stats, const FnInfo& I,
                                 const StageMap& stage,
                                 LoopDataSliceEvaluator& slice_ev);

StagedLoopEvalResult run_staged_loop_partial_eval(
    Module& m, uint32_t fn_idx, const PassOptions& opt,
    const StagedLoopEvalOptions& sopt, PrepEvalBudget* budget,
    PassStats* stats = nullptr);

}  // namespace pass_detail

}  // namespace ir
}  // namespace stanli
