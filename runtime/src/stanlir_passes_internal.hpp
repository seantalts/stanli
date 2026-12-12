// Internal bridge declarations shared between runtime/src/stanlir_passes.cpp,
// runtime/src/stanlir_loop_tables.cpp, and
// runtime/src/stanlir_stdlib_inline.cpp.
#pragma once

#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_passes.hpp>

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
std::pair<ValueId, ValueId> pass_detail_emit_twosum_step(Builder& b,
                                                         ValueId sum,
                                                         ValueId comp,
                                                         ValueId term);

namespace pass_detail {

inline bool is_control(OpKind k) {
  return k == OpKind::For || k == OpKind::While || k == OpKind::If;
}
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
  if (a.elem != b.elem || a.rank != b.rank || a.layout != b.layout ||
      a.size_class != b.size_class)
    return false;
  for (int k = 0; k < a.rank; ++k)
    if (a.dims[(size_t)k] != b.dims[(size_t)k]) return false;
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

inline OpId add_op(Module& m, OpKind kind, uint16_t sub,
                   const std::vector<ValueId>& ins,
                   const std::vector<ValueId>& outs, uint32_t aux = 0,
                   uint8_t law = 0, uint8_t flags = 0) {
  Op op;
  op.kind = kind;
  op.sub = sub;
  op.law = law;
  op.flags = flags;
  op.aux = aux;
  op.n_in = (uint16_t)ins.size();
  op.n_out = (uint16_t)outs.size();
  op.first_in = (uint32_t)m.operands.size();
  m.operands.insert(m.operands.end(), ins.begin(), ins.end());
  op.first_out = (uint32_t)m.operands.size();
  m.operands.insert(m.operands.end(), outs.begin(), outs.end());
  return m.add_op(op);
}

inline OpId const_op_for(Module& m, ValueId y, const double* x) {
  const uint32_t at = (uint32_t)m.pool.size();
  const std::vector<double> v(x, x + m.type(y).size());
  m.pool.insert(m.pool.end(), v.begin(), v.end());
  return add_op(m, OpKind::Const, 0, {}, {y}, at);
}

inline std::pair<OpId, ValueId> new_const(Module& m, Type t, const double* x) {
  t.flags = kData;
  const ValueId y = add_value(m, t);
  return {const_op_for(m, y, x), y};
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

template <typename F>
void walk_region(const Module& m, RegionId r, F&& f) {
  for (OpId oi : m.region(r).ops) {
    f(oi, r);
    const Op op = m.op(oi);
    const uint32_t first = op.first_region, n = op.n_regions;
    for (uint32_t k = 0; k < n; ++k) walk_region(m, RegionId{first + k}, f);
  }
}

template <typename F>
void walk_regions(const Module& m, RegionId r, F&& f) {
  f(r);
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_regions; ++k) walk_regions(m, op.region_id(k), f);
  }
}

struct UserLists {
  using Use = std::pair<OpId, int>;
  struct View {
    const Use* b;
    const Use* e;
    const Use* begin() const { return b; }
    const Use* end() const { return e; }
    size_t size() const { return (size_t)(e - b); }
    const Use& operator[](size_t k) const { return b[k]; }
  };
  std::vector<uint32_t> start;
  std::vector<Use> list;
  View operator[](size_t v) const {
    return {list.data() + start[v], list.data() + start[v + 1]};
  }
};

struct ConstBoundsSummary {
  bool valid = false;
  double lo = INFINITY;
  double hi = -INFINITY;
  double abs_lo = INFINITY;
  double abs_hi = 0.0;
  bool all_finite = false;
  bool no_nan = false;
};

struct FnInfo {
  std::vector<OpId> def_op;
  std::vector<RegionId> def_region;
  std::vector<uint8_t> is_arg, is_param, active;
  std::vector<uint32_t> uses;
  UserLists users;
  std::vector<RegionId> region_parent;
  std::vector<OpId> region_owner;
  std::vector<uint8_t> in_fn;
  std::vector<RegionId> op_region;
  std::vector<uint32_t> op_pos;
  std::vector<RegionId> regions;
  std::vector<OpId> ops;
  mutable std::unordered_map<uint32_t, ConstBoundsSummary> const_bounds;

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
// afterwards; nothing may be appended to the pool meanwhile.
class FoldEvaluator {
 public:
  FoldEvaluator(Module& m, const double* data, const std::vector<OpId>& ops,
                int64_t* evals = nullptr);
  FoldEvaluator(const FoldEvaluator&) = delete;
  FoldEvaluator& operator=(const FoldEvaluator&) = delete;
  ~FoldEvaluator();

  bool run(const std::vector<OpId>& ops);
  bool run_one(OpId oi);
  bool run_counted(OpId oi, int64_t* budget);
  void set(ValueId v, const double* x);
  const double* value(ValueId v) const;
  std::vector<double> copy(ValueId v) const;

 private:
  bool contains_non_core_op(OpId oi) const;
  bool contains_non_core(const std::vector<OpId>& ops) const;
  bool run_leaf(OpId oi);
  void copy_val(ValueId dst, ValueId src);
  bool run_high_region(RegionId r, OpId& yield_oi);
  bool run_high_op(OpId oi);
  bool run_high_ops(const std::vector<OpId>& ops);
  void layout(const std::vector<OpId>& ops);

  Module& m_;
  int64_t* evals_ = nullptr;
  std::vector<uint8_t> used_;
  uint32_t fn_ = kNone;
  RegionId region_{};
  std::vector<uint32_t> saved_storage_;
  std::vector<int64_t> saved_offset_;
  int64_t saved_n_ = 0;
  std::string sink_;
  std::unique_ptr<InterpRunner> runner_;
};

void apply_remap(Module& m, uint32_t fn_idx, const Remap& rm);
int drop_ops(Module& m, uint32_t fn_idx, const std::vector<uint8_t>& drop);
FnInfo analyze(const Module& m, uint32_t fn_idx, bool activity = true);
bool const_scalar(const Module& m, const FnInfo& I, ValueId v, double* x);
bool for_bounds(const Module& m, const FnInfo& I, const Op& op, int64_t* lo,
                int64_t* hi);
bool affine_of(const Module& m, const FnInfo& I, ValueId v, Affine* out,
               int depth = 0);
int64_t const_flat_index(const Module& m, const FnInfo& I, const Op& op,
                         int first, int count, const Type& t);
bool pure_kind(const Module& m, const Op& op);
std::vector<ValueId> all_reads(const Module& m, const Op& op);
int dead_code(Module& m, uint32_t fn_idx);
int copy_propagate(Module& m, uint32_t fn_idx);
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
int vectorize_loops(Module& m, uint32_t fn_idx, PassStats* stats);
bool calls_checked_math(const Op& op);
OpId clone_op(Module& m, OpId oi, std::unordered_map<uint32_t, ValueId>& vmap);
bool is_hoistable_unary_kernel(const KernelSite& s, int64_t u_len);
ValueId inline_const_i1(Builder& b, bool v);

}  // namespace pass_detail

}  // namespace ir
}  // namespace stanli
