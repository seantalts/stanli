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
#include <stanli/dense_blas.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanli_jit.h>
#include <stanli/stanlir_passes.hpp>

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
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

namespace {

using std::vector;

bool is_control(OpKind k) {
  return k == OpKind::For || k == OpKind::While || k == OpKind::If;
}
bool is_loop(OpKind k) { return k == OpKind::For || k == OpKind::While; }

std::optional<Op> yield_of(const Module& m, const Region& r) {
  if (r.ops.empty()) return std::nullopt;
  const Op last = m.op(r.ops.back());
  if (last.kind == OpKind::Yield) return last;
  return std::nullopt;
}

vector<ValueId> ins_of(const Module& m, const Op& op) {
  vector<ValueId> v((size_t)op.n_in);
  for (int k = 0; k < op.n_in; ++k) v[(size_t)k] = m.in(op, k);
  return v;
}
vector<ValueId> outs_of(const Module& m, const Op& op) {
  vector<ValueId> v((size_t)op.n_out);
  for (int k = 0; k < op.n_out; ++k) v[(size_t)k] = m.out(op, k);
  return v;
}

// Same element type, rank, layout, size class and extents.
bool same_shape(const Type& a, const Type& b) {
  if (a.elem != b.elem || a.rank != b.rank || a.layout != b.layout ||
      a.size_class != b.size_class)
    return false;
  for (int k = 0; k < a.rank; ++k)
    if (a.dims[(size_t)k] != b.dims[(size_t)k]) return false;
  return true;
}

int64_t len(const Module& m, ValueId v) { return m.type(v).size(); }
bool f64(const Module& m, ValueId v) { return m.type(v).elem == Elem::F64; }

// ---------------------------------------------------------------------------
// Construction

ValueId add_value(Module& m, Type t) {
  m.types.push_back(t);
  return ValueId{(uint32_t)m.types.size() - 1};
}

OpId add_op(Module& m, OpKind kind, uint16_t sub, const vector<ValueId>& ins,
            const vector<ValueId>& outs, uint32_t aux = 0, uint8_t law = 0,
            uint8_t flags = 0) {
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

// A Const op that defines `y` (an existing value) from x[0, size(y)). x
// may point into the pool, which the insertion may move: it is copied
// first.
OpId const_op_for(Module& m, ValueId y, const double* x) {
  const uint32_t at = (uint32_t)m.pool.size();
  const vector<double> v(x, x + m.type(y).size());
  m.pool.insert(m.pool.end(), v.begin(), v.end());
  return add_op(m, OpKind::Const, 0, {}, {y}, at);
}

// A new constant value of type `t` (kData).
std::pair<OpId, ValueId> new_const(Module& m, Type t, const double* x) {
  t.flags = kData;
  const ValueId y = add_value(m, t);
  return {const_op_for(m, y, x), y};
}

// ---------------------------------------------------------------------------
// Renaming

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

// ---------------------------------------------------------------------------
// Structure of one function

// The (op, operand) reads of each value, grouped by value: users[v] is a
// view of value v's reads, in pre-order.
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
  vector<uint32_t> start;  // per value, into list; one more at the end
  vector<Use> list;
  View operator[](size_t v) const {
    return {list.data() + start[v], list.data() + start[v + 1]};
  }
};

struct ConstBoundsSummary {
  bool valid = false;
  double lo = INFINITY;
  double hi = -INFINITY;
  bool all_finite = false;
  bool no_nan = false;
};

struct FnInfo {
  vector<OpId> def_op;
  vector<RegionId> def_region;
  vector<uint8_t> is_arg, is_param, active;
  vector<uint32_t> uses;
  UserLists users;
  vector<RegionId> region_parent;
  vector<OpId> region_owner;
  vector<uint8_t> in_fn;
  vector<RegionId> op_region;
  vector<uint32_t> op_pos;
  vector<RegionId> regions;
  vector<OpId> ops;  // pre-order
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
  // Whether region `r` is `anc` or inside it.
  bool within(RegionId r, RegionId anc) const {
    for (int guard = 0; r.valid() && guard < 1 << 20; ++guard) {
      if (r == anc) return true;
      r = r.v < region_parent.size() ? region_parent[r.v] : RegionId{};
    }
    return false;
  }
};

void info_walk(const Module& m, FnInfo& in, RegionId r, RegionId parent,
               OpId owner) {
  in.in_fn[r.v] = 1;
  in.region_parent[r.v] = parent;
  in.region_owner[r.v] = owner;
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
      info_walk(m, in, op.region_id(k), r, oi);
  }
}

// Calls edge(a, b) for each forward edge from value a to value b along
// which a derivative can flow (as compute_activity builds them), over the
// ops `ops`.
template <class F>
void derivative_edges(const Module& m, const vector<OpId>& ops, F&& edge_any) {
  auto edge = [&](ValueId a, ValueId b) {
    if (f64(m, a) && f64(m, b)) edge_any(a, b);
  };
  for (OpId oi : ops) {
    const Op op = m.op(oi);
    switch (op.kind) {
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
        if (site.backward == nullptr) break;
        for (int k = 0; k < op.n_out; ++k)
          for (int j = 0; j < op.n_in; ++j)
            if ((site.adjoint_mask >> j) & 1u) edge(m.in(op, j), m.out(op, k));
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
      case OpKind::Count_:
        for (int k = 0; k < op.n_out; ++k)
          for (int j = 0; j < op.n_in; ++j) edge(m.in(op, j), m.out(op, k));
        break;
    }
  }
}

// The edges of derivative_edges, flooded from the active parameters.
void info_activity(const Module& m, uint32_t fn_idx, FnInfo& in) {
  const size_t nv = m.types.size();
  // The edges grouped by source value (a counting sort; two walks).
  vector<uint32_t> start(nv + 1, 0);
  derivative_edges(m, in.ops, [&](ValueId a, ValueId) { ++start[a.v + 1]; });
  for (size_t v = 0; v < nv; ++v) start[v + 1] += start[v];
  vector<uint32_t> to(start[nv]);
  {
    vector<uint32_t> at(start.begin(), start.end() - 1);
    derivative_edges(m, in.ops,
                     [&](ValueId a, ValueId b) { to[at[a.v]++] = b.v; });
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
FnInfo analyze(const Module& m, uint32_t fn_idx, bool activity = true) {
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
  in.in_fn.assign(nr, 0);
  in.op_region.assign(no, RegionId{});
  in.op_pos.assign(no, 0);
  const Function& fn = m.functions[fn_idx];
  for (ValueId p : fn.params) {
    in.def_region[p.v] = fn.body;
    in.is_param[p.v] = 1;
    in.is_arg[p.v] = 1;
  }
  for (ValueId r : fn.results) ++in.uses[r.v];
  info_walk(m, in, fn.body, RegionId{}, OpId{});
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

bool const_scalar(const Module& m, const FnInfo& I, ValueId v, double* x) {
  const double* p = const_data(m, I, v);
  if (!p || len(m, v) != 1) return false;
  *x = p[0];
  return true;
}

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

bool fits_i32(int64_t x) { return narrow<int32_t>(x).has_value(); }

// An integer value as coef * iv + off, where iv is the index of a For loop
// with constant bounds [ivlo, ivhi] (iv = kNone: a constant). Every step
// stays in int range, so Stan's wrapping arithmetic cannot change it.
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
               int depth = 0) {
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
    return (KernelCall)op.sub == KernelCall::Forward && s.forward != nullptr &&
           !stateful_kernel(m, op);
  }
  return false;
}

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
vector<ValueId> all_reads(const Module& m, const Op& op) {
  vector<ValueId> r = ins_of(m, op);
  if (is_control(op.kind)) outer_operands(m, op, &r);
  return r;
}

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
// True when every non-NaN evaluation of `v` is finite (never +-Inf), so
// multiplying `v` by 0.0 cannot produce 0 * Inf = NaN.
bool value_never_inf(const Module& m, const FnInfo& I, ValueId v,
                     int depth = 0) {
  if (depth > 6) return false;
  if (const double* p = const_data(m, I, v)) {
    const int64_t n = len(m, v);
    for (int64_t k = 0; k < n; ++k)
      if (!std::isfinite(p[k])) return false;
    return true;
  }
  const OpId d = I.def(v);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  if (op.kind == OpKind::Unary && op.n_in == 1) {
    switch ((UnaryOp)op.sub) {
      case UnaryOp::InvLogit:
      case UnaryOp::Tanh:
      case UnaryOp::Erf:
      case UnaryOp::Erfc:
      case UnaryOp::Sin:
      case UnaryOp::Cos:
        return true;
      case UnaryOp::Table:
        return op.aux == OP_PHI_APPROX || op.aux == OP_PHI;
      case UnaryOp::Neg:
      case UnaryOp::Fabs:
        return value_never_inf(m, I, m.in(op, 0), depth + 1);
      default:
        return false;
    }
  }
  if (op.kind == OpKind::CallKernel && op.aux < m.sites.size()) {
    switch (m.sites[op.aux].opcode) {
      case OP_INV_LOGIT:
      case OP_TANHV:
      case OP_PHI_APPROX:
      case OP_PHI:
        return true;
      default:
        return false;
    }
  }
  if ((op.kind == OpKind::Extract && op.n_in >= 2) ||
      (op.kind == OpKind::Gather && op.n_in >= 2) ||
      (op.kind == OpKind::Broadcast && op.n_in == 1) ||
      (op.kind == OpKind::Copy && op.n_in == 1)) {
    return value_never_inf(m, I, m.in(op, 0), depth + 1);
  }
  if (op.kind == OpKind::Select && op.n_in == 3) {
    return value_never_inf(m, I, m.in(op, 1), depth + 1) &&
           value_never_inf(m, I, m.in(op, 2), depth + 1);
  }
  return false;
}

bool prove_bound_at(const Module& m, const FnInfo& I, OpId at_oi, ValueId x,
                    bool is_lower, double bound, bool strict = false,
                    int depth = 0);

// Returns known element data for a Const or a data Arg backed by m.data_pool.
const double* const_or_data_ptr(const Module& m, const FnInfo& I, ValueId v) {
  if (const double* p = const_data(m, I, v)) return p;
  if (m.data_pool.empty()) return nullptr;
  const OpId d = I.def(v);
  if (!d.valid()) return nullptr;
  const Op op = m.op(d);
  if (op.kind == OpKind::Arg &&
      (int64_t)op.aux + len(m, v) <= (int64_t)m.data_pool.size())
    return m.data_pool.data() + op.aux;
  return nullptr;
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
  auto it = I.const_bounds.find(v.v);
  if (it == I.const_bounds.end()) {
    ConstBoundsSummary entry;
    const double* p = const_or_data_ptr(m, I, v);
    const int64_t n = len(m, v);
    if (p && n > 0) {
      entry.valid = true;
      entry.all_finite = true;
      entry.no_nan = true;
      for (int64_t k = 0; k < n; ++k) {
        if (std::isnan(p[k])) {
          entry.no_nan = false;
          entry.all_finite = false;
        } else {
          if (!std::isfinite(p[k])) entry.all_finite = false;
          if (p[k] < entry.lo) entry.lo = p[k];
          if (p[k] > entry.hi) entry.hi = p[k];
        }
      }
    }
    it = I.const_bounds.emplace(v.v, entry).first;
  }
  if (!it->second.valid) return false;
  if (lo_out) *lo_out = it->second.lo;
  if (hi_out) *hi_out = it->second.hi;
  if (all_finite_out) *all_finite_out = it->second.all_finite;
  if (no_nan_out) *no_nan_out = it->second.no_nan;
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

bool value_satisfies_bound(const Module& m, const FnInfo& I, OpId at_oi,
                           ValueId v, bool is_lower, double bound,
                           bool strict = false, int depth = 0) {
  if (depth > 8) return false;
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
          return prove_bound_at(m, I, at_oi, a, false, 0.0, false, depth + 1);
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
               (bound == 0.0 && prove_bound_at(m, I, at_oi, a, true, 0.0,
                                               /*strict=*/true, depth + 1));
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
        return prove_bound_at(m, I, at_oi, a, !is_lower, -bound, strict,
                              depth + 1);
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
    if (match_neg_op(m, op, v, &a))
      return prove_bound_at(m, I, at_oi, a, !is_lower, -bound, strict,
                            depth + 1);
    if (match_add_op(m, op, v, &a, &b)) {
      // Do not propagate strict=true for nonzero bound (e.g. 1e308 + 2 rounds
      // back to 1e308). For bound == 0.0, a > 0 && b >= 0 => a + b >= a > 0.0.
      if ((!strict || bound == 0.0) &&
          ((prove_bound_at(m, I, at_oi, a, is_lower, bound, strict,
                           depth + 1) &&
            prove_bound_at(m, I, at_oi, b, is_lower, 0.0, false, depth + 1)) ||
           (prove_bound_at(m, I, at_oi, a, is_lower, 0.0, false, depth + 1) &&
            prove_bound_at(m, I, at_oi, b, is_lower, bound, strict,
                           depth + 1))))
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
          if (p.valid() &&
              prove_bound_at(m, I, at_oi, p, true, 0.0, false, depth + 1) &&
              prove_bound_at(m, I, at_oi, p, false, 1.0, false, depth + 1))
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
            return prove_bound_at(m, I, at_oi, b, /*is_lower=*/false, target,
                                  strict, depth + 1);
        } else {
          const double target = hi - bound;
          if (std::isfinite(target) && (hi - target <= bound))
            return prove_bound_at(m, I, at_oi, b, /*is_lower=*/true, target,
                                  strict, depth + 1);
        }
      }
      if (const_min_max(m, I, b, &lo, &hi, &all_fin, &no_nan) && all_fin &&
          bound == 0.0) {
        if (is_lower)
          return prove_bound_at(m, I, at_oi, a, true, hi, strict, depth + 1);
        return prove_bound_at(m, I, at_oi, a, false, lo, strict, depth + 1);
      }
      return false;
    }
    if (match_mul_op(m, op, v, &a, &b)) {
      // Never strict > 0.0 due to underflow/zero.
      if (is_lower && (strict ? bound < 0.0 : bound <= 0.0) &&
          value_never_inf(m, I, a) && value_never_inf(m, I, b)) {
        if ((prove_bound_at(m, I, at_oi, a, true, 0.0, false, depth + 1) &&
             prove_bound_at(m, I, at_oi, b, true, 0.0, false, depth + 1)) ||
            (prove_bound_at(m, I, at_oi, a, false, 0.0, false, depth + 1) &&
             prove_bound_at(m, I, at_oi, b, false, 0.0, false, depth + 1)))
          return true;
      }
      if (!is_lower && (strict ? bound > 1.0 : bound >= 1.0)) {
        // Product of two values in [0, 1] is <= 1.0.
        if (prove_bound_at(m, I, at_oi, a, true, 0.0, false, depth + 1) &&
            prove_bound_at(m, I, at_oi, a, false, 1.0, false, depth + 1) &&
            prove_bound_at(m, I, at_oi, b, true, 0.0, false, depth + 1) &&
            prove_bound_at(m, I, at_oi, b, false, 1.0, false, depth + 1))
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
          (prove_bound_at(m, I, at_oi, a, true, 0.0, false, depth + 1) &&
           prove_bound_at(m, I, at_oi, b, true, 0.0, false, depth + 1)) ||
          (prove_bound_at(m, I, at_oi, a, false, 0.0, false, depth + 1) &&
           prove_bound_at(m, I, at_oi, b, false, 0.0, false, depth + 1));
      if (ab_nonneg &&
          prove_bound_at(m, I, at_oi, c, true, bound, strict, depth + 1))
        return true;
    }
    return false;
  }
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const ValueId a = m.in(op, 0), b = m.in(op, 1);
    if ((BinaryOp)op.sub == BinaryOp::Div) {
      // Denominator MUST be strictly > 0 or strictly < 0 to exclude -0.0
      // (e.g. square(x) / sqrt(-0.0) == -Inf!).
      if (is_lower && (strict ? bound < 0.0 : bound <= 0.0)) {
        return (prove_bound_at(m, I, at_oi, a, true, 0.0, false, depth + 1) &&
                prove_bound_at(m, I, at_oi, b, true, 0.0, /*strict=*/true,
                               depth + 1)) ||
               (prove_bound_at(m, I, at_oi, a, false, 0.0, false, depth + 1) &&
                prove_bound_at(m, I, at_oi, b, false, 0.0, /*strict=*/true,
                               depth + 1));
      }
    }
    return false;
  }
  if (op.kind == OpKind::Select && op.n_in == 3) {
    return prove_bound_at(m, I, at_oi, m.in(op, 1), is_lower, bound, strict,
                          depth + 1) &&
           prove_bound_at(m, I, at_oi, m.in(op, 2), is_lower, bound, strict,
                          depth + 1);
  }
  if (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToF64 &&
      op.n_in == 1) {
    return prove_bound_at(m, I, at_oi, m.in(op, 0), is_lower, bound, strict,
                          depth + 1);
  }
  if ((op.kind == OpKind::Extract && op.n_in >= 2) ||
      (op.kind == OpKind::Gather && op.n_in >= 2) ||
      ((op.kind == OpKind::Reshape || op.kind == OpKind::Broadcast ||
        op.kind == OpKind::Copy) &&
       op.n_in >= 1)) {
    return prove_bound_at(m, I, at_oi, m.in(op, 0), is_lower, bound, strict,
                          depth + 1);
  }
  if (op.kind == OpKind::Insert && op.n_in >= 3) {
    return prove_bound_at(m, I, at_oi, m.in(op, 0), is_lower, bound, strict,
                          depth + 1) &&
           prove_bound_at(m, I, at_oi, m.in(op, op.n_in - 1), is_lower, bound,
                          strict, depth + 1);
  }
  if (op.kind == OpKind::CallKernel &&
      (KernelCall)op.sub == KernelCall::Forward && op.aux < m.sites.size() &&
      op.n_out >= 1 && m.out(op, 0) == v) {
    switch (m.sites[op.aux].opcode) {
      case OP_GATHER:
        return op.n_in >= 1 &&
               prove_bound_at(m, I, at_oi, m.in(op, 0), is_lower, bound, strict,
                              depth + 1);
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

bool cond_implies_bound(const Module& m, const FnInfo& I, ValueId cond,
                        bool want_true, ValueId x, bool is_lower, double bound,
                        bool strict = false, int depth = 0) {
  if (depth > 8) return false;
  const OpId d = I.def(cond);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Not &&
      op.n_in == 1)
    return cond_implies_bound(m, I, m.in(op, 0), !want_true, x, is_lower, bound,
                              strict, depth + 1);
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const auto bop = (BinaryOp)op.sub;
    if (bop == BinaryOp::Or && !want_true)
      return cond_implies_bound(m, I, m.in(op, 0), false, x, is_lower, bound,
                                strict, depth + 1) ||
             cond_implies_bound(m, I, m.in(op, 1), false, x, is_lower, bound,
                                strict, depth + 1);
    if (bop == BinaryOp::And && want_true)
      return cond_implies_bound(m, I, m.in(op, 0), true, x, is_lower, bound,
                                strict, depth + 1) ||
             cond_implies_bound(m, I, m.in(op, 1), true, x, is_lower, bound,
                                strict, depth + 1);
  }
  if (op.kind == OpKind::Cmp && op.n_in == 2) {
    const ValueId lhs = m.in(op, 0), rhs = m.in(op, 1);
    CmpOp cmp = (CmpOp)op.sub;
    if (cmp == CmpOp::Eq || cmp == CmpOp::Ne) {
      const bool is_ne = cmp == CmpOp::Ne;
      const bool eff_true = is_ne ? want_true : !want_true;
      auto unwrap_i1 = [&](ValueId w) -> ValueId {
        const OpId wd = I.def(w);
        if (!wd.valid()) return ValueId{};
        const Op wop = m.op(wd);
        if (wop.kind == OpKind::Cast && (CastOp)wop.sub == CastOp::ToI32 &&
            wop.n_in == 1 && m.type(m.in(wop, 0)).elem == Elem::I1)
          return m.in(wop, 0);
        return ValueId{};
      };
      for (int side = 0; side < 2; ++side) {
        const ValueId val = side == 0 ? lhs : rhs;
        const ValueId zero = side == 0 ? rhs : lhs;
        if (!const_all(m, I, zero, 0.0)) continue;
        if (const ValueId b = unwrap_i1(val); b.valid()) {
          if (cond_implies_bound(m, I, b, eff_true, x, is_lower, bound, strict,
                                 depth + 1))
            return true;
          continue;
        }
        const OpId vd = I.def(val);
        if (!vd.valid()) continue;
        const Op vop = m.op(vd);
        if (vop.kind == OpKind::Select && vop.n_in == 3) {
          const ValueId sc = m.in(vop, 0), st = m.in(vop, 1), sf = m.in(vop, 2);
          // Short-circuit And: Select(c1, Cast<ToI32>(c2), 0)
          if (eff_true && const_all(m, I, sf, 0.0)) {
            if (const ValueId c2 = unwrap_i1(st); c2.valid()) {
              if (cond_implies_bound(m, I, sc, true, x, is_lower, bound, strict,
                                     depth + 1) ||
                  cond_implies_bound(m, I, c2, true, x, is_lower, bound, strict,
                                     depth + 1))
                return true;
            }
          }
          // Short-circuit Or: Select(c1, 1, Cast<ToI32>(c2))
          if (!eff_true && const_all(m, I, st, 1.0)) {
            if (const ValueId c2 = unwrap_i1(sf); c2.valid()) {
              if (cond_implies_bound(m, I, sc, false, x, is_lower, bound,
                                     strict, depth + 1) ||
                  cond_implies_bound(m, I, c2, false, x, is_lower, bound,
                                     strict, depth + 1))
                return true;
            }
          }
        }
      }
    }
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
    if (is_lower) {
      if (strict) {
        if (want_true)
          return (cmp == CmpOp::Gt && c >= bound) ||
                 ((cmp == CmpOp::Ge || cmp == CmpOp::Eq) && c > bound);
        return (cmp == CmpOp::Le && c >= bound) ||
               (cmp == CmpOp::Lt && c > bound);
      }
      if (want_true)
        return (cmp == CmpOp::Ge || cmp == CmpOp::Gt || cmp == CmpOp::Eq) &&
               c >= bound;
      return (cmp == CmpOp::Lt || cmp == CmpOp::Le) && c >= bound;
    } else {
      if (strict) {
        if (want_true)
          return (cmp == CmpOp::Lt && c <= bound) ||
                 ((cmp == CmpOp::Le || cmp == CmpOp::Eq) && c < bound);
        return (cmp == CmpOp::Ge && c <= bound) ||
               (cmp == CmpOp::Gt && c < bound);
      }
      if (want_true)
        return (cmp == CmpOp::Le || cmp == CmpOp::Lt || cmp == CmpOp::Eq) &&
               c <= bound;
      return (cmp == CmpOp::Gt || cmp == CmpOp::Ge) && c <= bound;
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

bool for_or_guard_implies_bound(const Module& m, const FnInfo& I, ValueId cond,
                                ValueId x, bool is_lower, double bound,
                                bool strict) {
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
  if (cond_implies_bound(m, I, bad_i, false, x, is_lower, bound, strict))
    return true;

  // Element Extract(vec, idx) where idx is proven to be an integer in
  // [lo1, hi1] and Loop 1 checked Extract(vec, iv1).
  const OpId xd = I.def(x);
  if (!xd.valid()) return false;
  const Op xop = m.op(xd);
  if (xop.kind != OpKind::Extract || xop.n_in != 2) return false;
  const ValueId vec = m.in(xop, 0), idx = m.in(xop, 1);
  if (!loop_idx_in_range(m, I, idx, lo1, hi1)) return false;
  for (OpId oi : r1.ops) {
    const Op eop = m.op(oi);
    if (eop.kind == OpKind::Extract && eop.n_in == 2 && eop.n_out == 1 &&
        m.in(eop, 0) == vec && m.in(eop, 1) == iv1 &&
        cond_implies_bound(m, I, bad_i, false, m.out(eop, 0), is_lower, bound,
                           strict))
      return true;
  }
  return false;
}

bool for_reject_guard_implies_bound(const Module& m, const FnInfo& I,
                                    const Op& fop, ValueId x, bool is_lower,
                                    double bound, bool strict) {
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
    const Op g = m.op(oi);
    if (g.kind != OpKind::If || g.n_in != 1 || g.n_regions != 2) continue;
    const ValueId cond = m.in(g, 0);
    bool want_true = false;
    if (region_always_rejects(m, g.region_id(0))) {
      want_true = false;
    } else if (region_always_rejects(m, g.region_id(1))) {
      want_true = true;
    } else {
      continue;
    }
    if (cond_implies_bound(m, I, cond, want_true, x, is_lower, bound, strict))
      return true;
    init_extract();
    if (!idx_ok) continue;
    for (OpId eoi : r1.ops) {
      const Op eop = m.op(eoi);
      if (eop.kind == OpKind::Extract && eop.n_in == 2 && eop.n_out == 1 &&
          m.in(eop, 0) == vec && m.in(eop, 1) == iv1 &&
          cond_implies_bound(m, I, cond, want_true, m.out(eop, 0), is_lower,
                             bound, strict))
        return true;
    }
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
  if (site.dyn_lengths != 0 || site.dyn_extent_in >= 0 || site.out_len <= 0)
    return false;
  for (int k = 0; k < site.n_in; ++k) {
    if (k >= (int)site.in_len.size() || site.in_len[(size_t)k] <= 0)
      return false;
  }
  const DensityMode dm = DensityMode::of(site.variant);
  if (dm.propto && dm.active == 0) return false;
  return true;
}

// Checks whether a dominating Forward CallKernel density op `g` already
// validated a bound on `x` (either directly as an operand, or via
// Extract/Gather of that operand).
bool call_kernel_implies_bound(const Module& m, const FnInfo& I, const Op& g,
                               ValueId x, bool is_lower, double bound,
                               bool strict) {
  if (!density_kernel_always_checks(m, g)) return false;
  if (!is_lower) return false;
  auto matches_arg = [&](int k) -> bool {
    if (k >= g.n_in) return false;
    const ValueId a = m.in(g, k);
    if (a == x) return true;
    const OpId xd = I.def(x);
    if (xd.valid()) {
      const Op xop = m.op(xd);
      if ((xop.kind == OpKind::Extract || xop.kind == OpKind::Gather) &&
          xop.n_in >= 2 && m.in(xop, 0) == a)
        return true;
    }
    return false;
  };
  const bool want_pos = bound <= 0.0;
  const bool want_nonneg = strict ? bound < 0.0 : bound <= 0.0;
  switch (m.sites[g.aux].opcode) {
    case OP_NORMAL_LPDF:
    case OP_CAUCHY_LPDF:
      return want_pos && matches_arg(2);
    case OP_STUDENT_T_LPDF:
      return want_pos && (matches_arg(1) || matches_arg(3));
    case OP_EXPONENTIAL_LPDF:
      return (want_nonneg && matches_arg(0)) || (want_pos && matches_arg(1));
    case OP_GAMMA_LPDF:
      // gamma_lpdf runs check_positive_finite on y, alpha, beta.
      return want_pos && (matches_arg(0) || matches_arg(1) || matches_arg(2));
    case OP_INV_GAMMA_LPDF:
      // inv_gamma_lpdf only runs check_not_nan on y (returns -inf for y <= 0);
      // alpha and beta are check_positive_finite.
      return want_pos && (matches_arg(1) || matches_arg(2));
    case OP_LOGNORMAL_LPDF:
      return (want_nonneg && matches_arg(0)) || (want_pos && matches_arg(2));
    case OP_BETA_LPDF:
      return want_pos && (matches_arg(1) || matches_arg(2));
    default:
      return false;
  }
}

bool prove_bound_at(const Module& m, const FnInfo& I, OpId at_oi, ValueId x,
                    bool is_lower, double bound, bool strict, int depth) {
  if (depth > 8) return false;
  if (value_satisfies_bound(m, I, at_oi, x, is_lower, bound, strict, depth))
    return true;
  RegionId cur_r = I.op_region[at_oi.v];
  uint32_t cur_pos = I.op_pos[at_oi.v];
  for (int guard = 0; cur_r.valid() && guard < 16; ++guard) {
    const auto& rops = m.region(cur_r).ops;
    const uint32_t end_p = std::min<uint32_t>(cur_pos, (uint32_t)rops.size());
    const uint32_t start_p =
        (rops.size() > 256 && end_p > 64) ? (end_p - 64) : 0u;
    for (uint32_t p = end_p; p > start_p; --p) {
      const Op g = m.op(rops[p - 1]);
      if (g.kind == OpKind::If && g.n_in == 1 && g.n_regions == 2) {
        const ValueId cond = m.in(g, 0);
        if (region_always_rejects(m, g.region_id(0)) &&
            (cond_implies_bound(m, I, cond, false, x, is_lower, bound,
                                strict) ||
             for_or_guard_implies_bound(m, I, cond, x, is_lower, bound,
                                        strict)))
          return true;
        if (region_always_rejects(m, g.region_id(1)) &&
            cond_implies_bound(m, I, cond, true, x, is_lower, bound, strict))
          return true;
      } else if (g.kind == OpKind::For && g.n_out == 0 && g.n_regions == 1 &&
                 for_reject_guard_implies_bound(m, I, g, x, is_lower, bound,
                                                strict)) {
        return true;
      } else if (g.kind == OpKind::CallKernel &&
                 call_kernel_implies_bound(m, I, g, x, is_lower, bound,
                                           strict)) {
        return true;
      }
    }
    const OpId owner = I.region_owner[cur_r.v];
    if (!owner.valid()) break;
    const Op oop = m.op(owner);
    if (oop.kind == OpKind::If && oop.n_in == 1 && oop.n_regions == 2) {
      const ValueId cond = m.in(oop, 0);
      if (cur_r == oop.region_id(0) &&
          cond_implies_bound(m, I, cond, true, x, is_lower, bound, strict))
        return true;
      if (cur_r == oop.region_id(1) &&
          (cond_implies_bound(m, I, cond, false, x, is_lower, bound, strict) ||
           for_or_guard_implies_bound(m, I, cond, x, is_lower, bound, strict)))
        return true;
    }
    cur_r = I.region_parent[cur_r.v];
    cur_pos = I.op_pos[owner.v];
  }
  return false;
}

// ---------------------------------------------------------------------------
// Non-NaN and finiteness proofs (orthogonal to non-NaN bound proofs above).
//
// `prove_bound_at` proves a bound holds for every non-NaN element of `x`.
// Folding domain checks (e.g. `x >= 0`, `x != x`, `fabs(x) == +Inf`) also
// requires knowing whether `x` can be NaN or +/-Inf.

enum class ValProp : uint8_t { NotNan = 0, Finite = 1 };

bool prove_prop_at(const Module& m, const FnInfo& I, OpId at_oi, ValueId x,
                   ValProp prop, int depth = 0);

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

bool cond_implies_not_inf(const Module& m, const FnInfo& I, ValueId cond,
                          bool want_true, ValueId x, int depth = 0) {
  if (depth > 8) return false;
  const OpId d = I.def(cond);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Not &&
      op.n_in == 1)
    return cond_implies_not_inf(m, I, m.in(op, 0), !want_true, x, depth + 1);
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const auto bop = (BinaryOp)op.sub;
    if (bop == BinaryOp::Or && !want_true)
      return cond_implies_not_inf(m, I, m.in(op, 0), false, x, depth + 1) ||
             cond_implies_not_inf(m, I, m.in(op, 1), false, x, depth + 1);
    if (bop == BinaryOp::And && want_true)
      return cond_implies_not_inf(m, I, m.in(op, 0), true, x, depth + 1) ||
             cond_implies_not_inf(m, I, m.in(op, 1), true, x, depth + 1);
  }
  if (op.kind == OpKind::Cmp && op.n_in == 2) {
    ValueId ix{};
    if (!want_true && match_is_inf_cmp(m, I, op, &ix) && ix == x) return true;
  }
  return false;
}

bool cond_implies_prop(const Module& m, const FnInfo& I, ValueId cond,
                       bool want_true, ValueId x, ValProp prop, int depth = 0) {
  if (depth > 8) return false;
  const OpId d = I.def(cond);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Not &&
      op.n_in == 1)
    return cond_implies_prop(m, I, m.in(op, 0), !want_true, x, prop, depth + 1);
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const auto bop = (BinaryOp)op.sub;
    const ValueId a = m.in(op, 0), b = m.in(op, 1);
    if (bop == BinaryOp::Or && !want_true) {
      if (cond_implies_prop(m, I, a, false, x, prop, depth + 1) ||
          cond_implies_prop(m, I, b, false, x, prop, depth + 1))
        return true;
      if (prop == ValProp::Finite) {
        // !(is_inf(x) || isnan(x)) or !(!(x > 0) || is_inf(x)) -> finite(x).
        if ((cond_implies_not_inf(m, I, a, false, x, depth + 1) &&
             cond_implies_prop(m, I, b, false, x, ValProp::NotNan,
                               depth + 1)) ||
            (cond_implies_not_inf(m, I, b, false, x, depth + 1) &&
             cond_implies_prop(m, I, a, false, x, ValProp::NotNan, depth + 1)))
          return true;
      }
      return false;
    }
    if (bop == BinaryOp::And && want_true) {
      if (cond_implies_prop(m, I, a, true, x, prop, depth + 1) ||
          cond_implies_prop(m, I, b, true, x, prop, depth + 1))
        return true;
      if (prop == ValProp::Finite) {
        // Finite lower & upper bounds both true -> finite(x).
        if (cond_implies_bound(m, I, cond, true, x, true, -1e300, false,
                               depth + 1) &&
            cond_implies_bound(m, I, cond, true, x, false, 1e300, false,
                               depth + 1) &&
            (cond_implies_prop(m, I, a, true, x, ValProp::NotNan, depth + 1) ||
             cond_implies_prop(m, I, b, true, x, ValProp::NotNan, depth + 1)))
          return true;
      }
      return false;
    }
  }
  if (op.kind == OpKind::Cmp && op.n_in == 2) {
    const ValueId lhs = m.in(op, 0), rhs = m.in(op, 1);
    const CmpOp cmp = (CmpOp)op.sub;
    // Unwrap short-circuit Select + Eq/Ne(0) patterns from stdlib checks.
    if (cmp == CmpOp::Eq || cmp == CmpOp::Ne) {
      const bool is_ne = cmp == CmpOp::Ne;
      const bool eff_true = is_ne ? want_true : !want_true;
      auto unwrap_i1 = [&](ValueId w) -> ValueId {
        const OpId wd = I.def(w);
        if (!wd.valid()) return ValueId{};
        const Op wop = m.op(wd);
        if (wop.kind == OpKind::Cast && (CastOp)wop.sub == CastOp::ToI32 &&
            wop.n_in == 1 && m.type(m.in(wop, 0)).elem == Elem::I1)
          return m.in(wop, 0);
        return ValueId{};
      };
      for (int side = 0; side < 2; ++side) {
        const ValueId val = side == 0 ? lhs : rhs;
        const ValueId zero = side == 0 ? rhs : lhs;
        if (!const_all(m, I, zero, 0.0)) continue;
        if (const ValueId b = unwrap_i1(val); b.valid()) {
          if (cond_implies_prop(m, I, b, eff_true, x, prop, depth + 1))
            return true;
          continue;
        }
        const OpId vd = I.def(val);
        if (!vd.valid()) continue;
        const Op vop = m.op(vd);
        if (vop.kind == OpKind::Select && vop.n_in == 3) {
          const ValueId sc = m.in(vop, 0), st = m.in(vop, 1), sf = m.in(vop, 2);
          // Short-circuit And: Select(c1, Cast<ToI32>(c2), 0)
          if (eff_true && const_all(m, I, sf, 0.0)) {
            if (const ValueId c2 = unwrap_i1(st); c2.valid()) {
              if (cond_implies_prop(m, I, sc, true, x, prop, depth + 1) ||
                  cond_implies_prop(m, I, c2, true, x, prop, depth + 1))
                return true;
              if (prop == ValProp::Finite &&
                  cond_implies_bound(m, I, cond, want_true, x, true, -1e300,
                                     false, depth + 1) &&
                  cond_implies_bound(m, I, cond, want_true, x, false, 1e300,
                                     false, depth + 1) &&
                  (cond_implies_prop(m, I, sc, true, x, ValProp::NotNan,
                                     depth + 1) ||
                   cond_implies_prop(m, I, c2, true, x, ValProp::NotNan,
                                     depth + 1)))
                return true;
            }
          }
          // Short-circuit Or: Select(c1, 1, Cast<ToI32>(c2))
          if (!eff_true && const_all(m, I, st, 1.0)) {
            if (const ValueId c2 = unwrap_i1(sf); c2.valid()) {
              if (cond_implies_prop(m, I, sc, false, x, prop, depth + 1) ||
                  cond_implies_prop(m, I, c2, false, x, prop, depth + 1))
                return true;
              if (prop == ValProp::Finite &&
                  ((cond_implies_not_inf(m, I, sc, false, x, depth + 1) &&
                    cond_implies_prop(m, I, c2, false, x, ValProp::NotNan,
                                      depth + 1)) ||
                   (cond_implies_not_inf(m, I, c2, false, x, depth + 1) &&
                    cond_implies_prop(m, I, sc, false, x, ValProp::NotNan,
                                      depth + 1))))
                return true;
            }
          }
        }
      }
    }
    if (prop == ValProp::NotNan) {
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
    }
  }
  return false;
}

bool for_or_guard_implies_prop(const Module& m, const FnInfo& I, ValueId cond,
                               ValueId x, ValProp prop) {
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

  if (cond_implies_prop(m, I, bad_i, false, x, prop)) return true;

  // Whole-vector check: For(0..len(x)-1) checking Extract(x, iv1).
  const int64_t lx = len(m, x);
  if (lx >= 1 && lo1 == 0 && hi1 == lx - 1) {
    for (OpId oi : r1.ops) {
      const Op eop = m.op(oi);
      if (eop.kind == OpKind::Extract && eop.n_in == 2 && eop.n_out == 1 &&
          m.in(eop, 0) == x && m.in(eop, 1) == iv1 &&
          cond_implies_prop(m, I, bad_i, false, m.out(eop, 0), prop))
        return true;
    }
  }

  const OpId xd = I.def(x);
  if (!xd.valid()) return false;
  const Op xop = m.op(xd);
  if (xop.kind != OpKind::Extract || xop.n_in != 2) return false;
  const ValueId vec = m.in(xop, 0), idx = m.in(xop, 1);
  if (!loop_idx_in_range(m, I, idx, lo1, hi1)) return false;
  for (OpId oi : r1.ops) {
    const Op eop = m.op(oi);
    if (eop.kind == OpKind::Extract && eop.n_in == 2 && eop.n_out == 1 &&
        m.in(eop, 0) == vec && m.in(eop, 1) == iv1 &&
        cond_implies_prop(m, I, bad_i, false, m.out(eop, 0), prop))
      return true;
  }
  return false;
}

bool for_reject_guard_implies_prop(const Module& m, const FnInfo& I,
                                   const Op& fop, ValueId x, ValProp prop) {
  if (fop.kind != OpKind::For || fop.n_out != 0 || fop.n_regions != 1)
    return false;
  int64_t lo1 = 0, hi1 = -1;
  if (!for_bounds(m, I, fop, &lo1, &hi1) || lo1 > hi1) return false;
  const Region& r1 = m.region(fop.region_id(0));
  if (r1.args.size() != 1 || r1.ops.empty()) return false;
  const ValueId iv1 = r1.args[0];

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
    const Op g = m.op(oi);
    if (g.kind != OpKind::If || g.n_in != 1 || g.n_regions != 2) continue;
    const ValueId cond = m.in(g, 0);
    bool want_true = false;
    if (region_always_rejects(m, g.region_id(0)))
      want_true = false;
    else if (region_always_rejects(m, g.region_id(1)))
      want_true = true;
    else
      continue;
    if (cond_implies_prop(m, I, cond, want_true, x, prop)) return true;
    if (whole_vec) {
      for (OpId eoi : r1.ops) {
        const Op eop = m.op(eoi);
        if (eop.kind == OpKind::Extract && eop.n_in == 2 && eop.n_out == 1 &&
            m.in(eop, 0) == x && m.in(eop, 1) == iv1 &&
            cond_implies_prop(m, I, cond, want_true, m.out(eop, 0), prop))
          return true;
      }
    }
    init_extract();
    if (!idx_ok) continue;
    for (OpId eoi : r1.ops) {
      const Op eop = m.op(eoi);
      if (eop.kind == OpKind::Extract && eop.n_in == 2 && eop.n_out == 1 &&
          m.in(eop, 0) == vec && m.in(eop, 1) == iv1 &&
          cond_implies_prop(m, I, cond, want_true, m.out(eop, 0), prop))
        return true;
    }
  }
  return false;
}

bool call_kernel_implies_prop(const Module& m, const FnInfo& I, const Op& g,
                              ValueId x, ValProp prop) {
  if (!density_kernel_always_checks(m, g)) return false;
  auto matches_arg = [&](int k) -> bool {
    if (k >= g.n_in) return false;
    const ValueId a = m.in(g, k);
    if (a == x) return true;
    const OpId xd = I.def(x);
    if (xd.valid()) {
      const Op xop = m.op(xd);
      if ((xop.kind == OpKind::Extract || xop.kind == OpKind::Gather) &&
          xop.n_in >= 2 && m.in(xop, 0) == a)
        return true;
    }
    return false;
  };
  const bool want_nn = prop == ValProp::NotNan;
  switch (m.sites[g.aux].opcode) {
    case OP_NORMAL_LPDF:
      // normal_lpdf runs check_not_nan(y), check_finite(mu),
      // check_positive(sigma) (accepts sigma = +Inf -> NOT Finite!).
      return (want_nn && (matches_arg(0) || matches_arg(2))) || matches_arg(1);
    case OP_CAUCHY_LPDF:
    case OP_LOGNORMAL_LPDF:
      return (want_nn && matches_arg(0)) || matches_arg(1) || matches_arg(2);
    case OP_STD_NORMAL_LPDF:
      return want_nn && matches_arg(0);
    case OP_STUDENT_T_LPDF:
      return (want_nn && matches_arg(0)) || matches_arg(1) || matches_arg(2) ||
             matches_arg(3);
    case OP_EXPONENTIAL_LPDF:
      return (want_nn && matches_arg(0)) || matches_arg(1);
    case OP_UNIFORM_LPDF:
    case OP_INV_GAMMA_LPDF:
    case OP_BETA_LPDF:
      return (want_nn && matches_arg(0)) || matches_arg(1) || matches_arg(2);
    case OP_GAMMA_LPDF:
      return matches_arg(0) || matches_arg(1) || matches_arg(2);
    default:
      return false;
  }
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
  if ((op.kind == OpKind::Extract && op.n_in >= 2) ||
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
      case OP_FMA:
        if (prop == ValProp::NotNan && op.n_in == 3)
          return prove_prop_at(m, I, at_oi, m.in(op, 0), ValProp::Finite,
                               depth + 1) &&
                 prove_prop_at(m, I, at_oi, m.in(op, 1), ValProp::Finite,
                               depth + 1) &&
                 prove_prop_at(m, I, at_oi, m.in(op, 2), ValProp::Finite,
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

bool prove_prop_at(const Module& m, const FnInfo& I, OpId at_oi, ValueId x,
                   ValProp prop, int depth) {
  if (depth > 8) return false;
  if (value_satisfies_prop(m, I, at_oi, x, prop, depth)) return true;
  RegionId cur_r = I.op_region[at_oi.v];
  uint32_t cur_pos = I.op_pos[at_oi.v];
  for (int guard = 0; cur_r.valid() && guard < 16; ++guard) {
    const auto& rops = m.region(cur_r).ops;
    const uint32_t end_p = std::min<uint32_t>(cur_pos, (uint32_t)rops.size());
    const uint32_t start_p =
        (rops.size() > 256 && end_p > 64) ? (end_p - 64) : 0u;
    for (uint32_t p = end_p; p > start_p; --p) {
      const Op g = m.op(rops[p - 1]);
      if (g.kind == OpKind::If && g.n_in == 1 && g.n_regions == 2) {
        const ValueId cond = m.in(g, 0);
        if (region_always_rejects(m, g.region_id(0)) &&
            (cond_implies_prop(m, I, cond, false, x, prop) ||
             for_or_guard_implies_prop(m, I, cond, x, prop)))
          return true;
        if (region_always_rejects(m, g.region_id(1)) &&
            cond_implies_prop(m, I, cond, true, x, prop))
          return true;
      } else if (g.kind == OpKind::For && g.n_out == 0 && g.n_regions == 1 &&
                 for_reject_guard_implies_prop(m, I, g, x, prop)) {
        return true;
      } else if (g.kind == OpKind::CallKernel &&
                 call_kernel_implies_prop(m, I, g, x, prop)) {
        return true;
      }
    }
    const OpId owner = I.region_owner[cur_r.v];
    if (!owner.valid()) break;
    const Op oop = m.op(owner);
    if (oop.kind == OpKind::If && oop.n_in == 1 && oop.n_regions == 2) {
      const ValueId cond = m.in(oop, 0);
      if (cur_r == oop.region_id(0) &&
          cond_implies_prop(m, I, cond, true, x, prop))
        return true;
      if (cur_r == oop.region_id(1) &&
          (cond_implies_prop(m, I, cond, false, x, prop) ||
           for_or_guard_implies_prop(m, I, cond, x, prop)))
        return true;
    }
    cur_r = I.region_parent[cur_r.v];
    cur_pos = I.op_pos[owner.v];
  }
  return false;
}

int prove_no_throw(Module& m, uint32_t fn_idx, PassStats* st) {
  const FnInfo I = analyze(m, fn_idx, false);
  vector<uint8_t> drop(m.num_ops(), 0);
  vector<std::pair<OpId, OpId>> const_replace;
  Remap rm;
  int changed = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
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
        if (b == BinaryOp::Lbeta) {
          if (op.n_in == 2 &&
              prove_bound_at(m, I, oi, m.in(op, 0), /*is_lower=*/true, 0.0,
                             /*strict=*/false) &&
              prove_bound_at(m, I, oi, m.in(op, 1), /*is_lower=*/true, 0.0,
                             /*strict=*/false)) {
            m.clear_op_flags(oi, kMayThrow);
            ++changed;
          }
          break;
        }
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
      case OpKind::Unary: {
        const auto uop = (UnaryOp)op.sub;
        if (op.n_in != 1) break;
        const ValueId x = m.in(op, 0);
        const bool keep_unread = (op.flags & kKeepUnread) != 0;
        if (uop == UnaryOp::Log1p &&
            (((op.flags & kMayThrow) && !keep_unread) ||
             op.aux == kLog1pChecked) &&
            prove_bound_at(m, I, oi, x, /*is_lower=*/true, -1.0)) {
          if (!keep_unread) m.clear_op_flags(oi, kMayThrow);
          if (op.aux == kLog1pChecked) m.set_op_aux(oi, 0);
          ++changed;
        } else if (uop == UnaryOp::Log1m && (op.flags & kMayThrow) &&
                   !keep_unread &&
                   prove_bound_at(m, I, oi, x, /*is_lower=*/false, 1.0)) {
          m.clear_op_flags(oi, kMayThrow);
          ++changed;
        }
        break;
      }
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
        case OP_FMA:
          if (prop == ValProp::NotNan && op.n_in == 3) {
            vector<LeafGuard> tmp = *leaves;
            if (expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 0),
                                      ValProp::Finite, &tmp, depth + 1) &&
                expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 1),
                                      ValProp::Finite, &tmp, depth + 1) &&
                expand_to_leaf_guards(m, fn_idx, I, loop_oi, m.in(op, 2),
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
      if (op.n_regions > 0 || (op.flags & (kEffect | kMayThrow)) != 0) {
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

struct DataSummary {
  double lo = INFINITY;
  double hi = -INFINITY;
  double abs_lo = INFINITY;
  double abs_hi = 0.0;
  bool has_nan = false;
  bool has_inf = false;
};

// Known data pointer for a Const or Arg value (matching fold_constants).
const double* known_data_ptr(const Module& m, const FnInfo& I, ValueId v,
                             const double* data, int64_t data_size) {
  if (const double* p = const_data(m, I, v)) return p;
  const OpId d = I.def(v);
  if (!d.valid() || !data) return nullptr;
  const Op op = m.op(d);
  if (op.kind == OpKind::Arg && (int64_t)op.aux + len(m, v) <= data_size)
    return data + op.aux;
  return nullptr;
}

// Evaluates scalar Cmp(sub, x, c) when x is known to lie in `s` (or |x| in
// [abs_lo, abs_hi] when `abs_wrapped` is true). Returns 0, 1, or -1 if
// undetermined.
int eval_summary_cmp(CmpOp sub, const DataSummary& s, bool abs_wrapped,
                     double c, bool flipped) {
  if (std::isnan(c)) return sub == CmpOp::Ne ? 1 : 0;
  if (s.has_nan) return -1;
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
  const double lo = abs_wrapped ? s.abs_lo : s.lo;
  const double hi = abs_wrapped ? s.abs_hi : s.hi;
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

int algebraic_identities(Module& m, uint32_t fn_idx, const PassOptions& opt,
                         PassStats* st) {
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, DataSummary> summaries;
  auto summarize = [&](ValueId base) -> const DataSummary* {
    const auto it = summaries.find(base.v);
    if (it != summaries.end()) return &it->second;
    const int64_t sz = len(m, base);
    if (sz <= 0) return nullptr;
    const double* p = known_data_ptr(m, I, base, data, data_size);
    if (!p) return nullptr;
    DataSummary s;
    for (int64_t k = 0; k < sz; ++k) {
      const double x = p[k];
      if (std::isnan(x)) {
        s.has_nan = true;
        continue;
      }
      if (std::isinf(x)) s.has_inf = true;
      if (x < s.lo) s.lo = x;
      if (x > s.hi) s.hi = x;
      const double ax = std::fabs(x);
      if (ax < s.abs_lo) s.abs_lo = ax;
      if (ax > s.abs_hi) s.abs_hi = ax;
    }
    return &summaries.emplace(base.v, s).first->second;
  };
  auto extract_summary = [&](ValueId v,
                             bool* abs_wrapped) -> const DataSummary* {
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
    return summarize(m.in(op, 0));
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
            for (int side = 0; side < 2; ++side) {
              const ValueId c = side == 0 ? b : a, x = side == 0 ? a : b;
              const double* p = const_data(m, I, c);
              if (!p || len(m, c) != 1) continue;
              const bool truth = p[0] != 0.0;
              if (truth == is_and) {
                if (forward_to(y, x)) break;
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
        if (u == UnaryOp::Not && m.type(x).elem != Elem::I1) break;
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
        const ValueId a = m.in(op, 0), b = m.in(op, 1);
        // Scalar comparisons against an Extract from known constant/data:
        // folds domain/support checks (is_nan, is_inf, y < 0) on observed data.
        if (a == b &&
            ((CmpOp)op.sub == CmpOp::Ne || (CmpOp)op.sub == CmpOp::Eq)) {
          bool abs_w = false;
          if (const DataSummary* s = extract_summary(a, &abs_w);
              s && !s->has_nan) {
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
          const DataSummary* s = extract_summary(lhs, &abs_w);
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
int scalarize_uniform_constants(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx, false);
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
class FoldEvaluator {
 public:
  // `ops`: every op that run() may be given. `evals`, when given, counts
  // the ops that run() evaluates.
  FoldEvaluator(Module& m, const double* data, const vector<OpId>& ops,
                int64_t* evals = nullptr)
      : m_(m), evals_(evals) {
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
    AdResult ad;
    ad.fwd_fn = fn_;
    runner_ = std::make_unique<InterpRunner>(m, ad, kNone, kNone,
                                             /*verify_core=*/false);
    runner_->set_print_sink(&sink_);
    if (data) runner_->set_data(data);
  }
  FoldEvaluator(const FoldEvaluator&) = delete;
  FoldEvaluator& operator=(const FoldEvaluator&) = delete;
  ~FoldEvaluator() {
    runner_.reset();
    m_.functions.pop_back();
    m_.regions.pop_back();
    m_.storage_of = std::move(saved_storage_);
    m_.val_offset = std::move(saved_offset_);
    m_.n_vals = saved_n_;
  }
  // The gradient path (values_only off), whose bits the Fwd computes.
  bool run(const vector<OpId>& ops) {
    if (evals_) *evals_ += (int64_t)ops.size();
    if (contains_non_core(ops)) {
      IrFrame& f = runner_->frame();
      f.tape.reset();
      f.lp = 0.0;
      f.exception = nullptr;
      return run_high_ops(ops);
    }
    m_.region(region_).ops = ops;
    const double none = 0.0;
    try {
      runner_->forward(&none);
      return true;
    } catch (...) {
      return false;
    }
  }
  // Runs op `oi` on the values that earlier runs left; false when it
  // throws.
  bool run_one(OpId oi) {
    if (evals_) ++*evals_;
    return run_leaf(oi);
  }
  // Runs op `oi` as run_one does, a loop or an If op by op, each op run
  // taking one from *budget (and crediting *evals_ for control ops and loop
  // trips so cumulative pass budgets account for them); false when an op
  // throws or *budget runs out.
  bool run_counted(OpId oi, int64_t* budget) {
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
  void set(ValueId v, const double* x) {
    std::copy(x, x + m_.types[v.v].size(), const_cast<double*>(value(v)));
  }
  const double* value(ValueId v) const {
    if (!used_[v.v])
      throw std::logic_error("StanLIR: fold value outside the evaluated ops");
    return runner_->frame().vals + m_.val_offset[v.v];
  }
  vector<double> copy(ValueId v) const {
    return vector<double>(value(v), value(v) + m_.types[v.v].size());
  }

 private:
  bool contains_non_core_op(OpId oi) const {
    const Op o = m_.op(oi);
    if (!op_legal_in(o.kind, kStageCore)) return true;
    for (int r = 0; r < o.n_regions; ++r)
      if (contains_non_core(m_.region(o, r).ops)) return true;
    return false;
  }
  bool contains_non_core(const vector<OpId>& ops) const {
    for (OpId oi : ops)
      if (contains_non_core_op(oi)) return true;
    return false;
  }
  bool run_leaf(OpId oi) {
    const Op o = m_.op(oi);
    IrFrame& f = runner_->frame();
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
  void copy_val(ValueId dst, ValueId src) {
    IrFrame& f = runner_->frame();
    const int64_t n = m_.types[dst.v].size();
    double* d = f.vals + m_.val_offset[dst.v];
    const double* s = f.vals + m_.val_offset[src.v];
    if (d != s) std::memcpy(d, s, (size_t)n * sizeof(double));
  }
  bool run_high_region(RegionId r, OpId& yield_id) {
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
  bool run_high_op(OpId oi) {
    const Op o = m_.op(oi);
    if (!is_control(o.kind)) return run_leaf(oi);
    if (!contains_non_core_op(oi)) return run_leaf(oi);
    IrFrame& f = runner_->frame();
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
      if (!run_high_region(o.region_id(0), yb_id) || !yb_id.valid())
        return false;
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
      if (!run_high_region(o.region_id(1), ya_id) || !ya_id.valid())
        return false;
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
  bool run_high_ops(const vector<OpId>& ops) {
    for (OpId oi : ops)
      if (!run_high_op(oi)) return false;
    return true;
  }

  // Storage of its own for each value that `ops` (and the regions in them)
  // read or define, as layout_values gives every value; the others are
  // never run and share offset 0. A module's other values may be many and
  // large, and a frame for all of them would cost far more than the
  // folding.
  void layout(const vector<OpId>& ops) {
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

  Module& m_;
  int64_t* evals_ = nullptr;
  vector<uint8_t> used_;
  uint32_t fn_ = kNone;
  RegionId region_{};
  vector<uint32_t> saved_storage_;
  vector<int64_t> saved_offset_;
  int64_t saved_n_ = 0;
  std::string sink_;
  std::unique_ptr<InterpRunner> runner_;
};

int fold_constants(Module& m, uint32_t fn_idx, const PassOptions& opt,
                   PassStats* st) {
  const FnInfo I = analyze(m, fn_idx, false);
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
        for (ValueId v : all_reads(m, op)) {
          const uint8_t kv = kind[v.v];
          if (kv == 0) {
            k = 0;
            break;
          }
          k = std::max(k, kv);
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

  std::unordered_set<uint32_t> ok;
  vector<vector<double>> values(candidates.size());
  {
    vector<OpId> all = sources;
    all.insert(all.end(), candidates.begin(), candidates.end());
    FoldEvaluator ev(m, data, all);
    if (ev.run(all)) {
      for (OpId oi : candidates) ok.insert(oi.v);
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
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m.out(op, j);
        const double* p = ev.value(y);
        values[c].insert(values[c].end(), p, p + len(m, y));
      }
    }
  }
  if (ok.empty()) return 0;

  // A folded value needs a constant when an op that stays reads it.
  std::unordered_set<uint32_t> needed;
  std::function<void(RegionId)> mark = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      if (ok.count(oi.v)) continue;
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) needed.insert(m.in(op, k).v);
      for (int j = 0; j < op.n_regions; ++j) mark(op.region_id(j));
    }
  };
  mark(m.functions[fn_idx].body);
  for (ValueId r : m.functions[fn_idx].results) needed.insert(r.v);

  std::unordered_map<uint32_t, vector<OpId>> replace;
  int folded = 0;
  for (size_t c = 0; c < candidates.size(); ++c) {
    const OpId oi = candidates[c];
    if (!ok.count(oi.v)) continue;
    vector<OpId> consts;
    size_t at = 0;
    const Op op = m.op(oi);
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m.out(op, j);
      const size_t n = (size_t)len(m, y);
      if (needed.count(y.v))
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
  return folded + (int)ok.size();
}

// ---------------------------------------------------------------------------
// Loop-invariant code motion

class Licm {
 public:
  Licm(Module& m, uint32_t fn_idx, const PassOptions&)
      : m_(m),
        post_ad_(m.functions[fn_idx].role == FunctionRole::FwdBwd),
        I_(analyze(m, fn_idx, !post_ad_)),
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
        if (leaves && can_hoist(li, op, inside, barrier, reject_barrier)) {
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
        if ((op.flags & (kEffect | kMayThrow)) || is_control(op.kind) ||
            op.kind == OpKind::Rng || op.kind == OpKind::CheckIndex ||
            stateful_kernel(m_, op))
          barrier = true;
        if (!reject_barrier && blocks_reject_hoist(op)) reject_barrier = true;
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
        if (x.kind == OpKind::Const && !(x.flags & (kEffect | kMayThrow))) {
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
  bool blocks_reject_hoist(const Op& op) const {
    if (op.kind == OpKind::Print || op.kind == OpKind::FatalError ||
        op.kind == OpKind::Rng || op.kind == OpKind::CheckIndex ||
        stateful_kernel(m_, op))
      return true;
    for (int k = 0; k < op.n_regions; ++k) {
      for (OpId child : m_.region(op, k).ops) {
        if (blocks_reject_hoist(m_.op(child))) return true;
      }
    }
    return false;
  }

  bool invariant_reject_if(const Op& op) const {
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
        if (!pure_kind(m_, x) || (x.flags & (kEffect | kMayThrow)))
          return false;
      }
      return has_reject;
    };
    return (is_empty(1) && is_reject_only(0)) ||
           (is_empty(0) && is_reject_only(1));
  }

  bool can_hoist(OpId li, const Op& op,
                 const std::unordered_set<uint32_t>& inside, bool barrier,
                 bool reject_barrier) const {
    bool throws = (op.flags & (kMayThrow | kKeepUnread)) != 0;
    // stan::math::lbeta always throws on negative inputs even after
    // prove_no_throw clears kMayThrow using an in-loop guard. Do not hoist
    // Lbeta past a barrier (an in-loop guard or a potentially empty loop)
    // unless both arguments are already proven nonnegative before the loop.
    if (!throws && barrier && op.kind == OpKind::Binary &&
        (BinaryOp)op.sub == BinaryOp::Lbeta && op.n_in == 2 &&
        (!prove_bound_at(m_, I_, li, m_.in(op, 0), /*is_lower=*/true, 0.0,
                         /*strict=*/false) ||
         !prove_bound_at(m_, I_, li, m_.in(op, 1), /*is_lower=*/true, 0.0,
                         /*strict=*/false))) {
      throws = true;
    }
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
      if (invariant_reject_if(op)) {
        is_reject_guard = true;
      } else if (!pure_subtree(m_, op, false)) {
        return false;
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
  FnInfo I_;
  uint32_t fn_;
  vector<uint8_t> aliased_;
  vector<uint8_t> cell_ref_;
  int hoisted_ = 0;
};

// ---------------------------------------------------------------------------
// Dead code, control folding and loop-carried values

bool dce_root(const Op& op) {
  if (op.flags & (kEffect | kMayThrow | kKeepUnread)) return true;
  if (op.kind == OpKind::Insert && (op.law & kInsertSaveOld)) return true;
  if (op.kind == OpKind::For && (op.law & kLoopPushTrip)) return true;
  if (op.kind == OpKind::While && (op.law & kLoopPushTrip)) return true;
  if (op.kind == OpKind::If && (op.law & kIfPushBit)) return true;
  if (op.kind == OpKind::CallKernel &&
      static_cast<KernelCall>(op.sub) != KernelCall::Forward)
    return true;
  return (op_traits(op.kind).traits & (kTraitSideEffect | kTraitMayThrow)) != 0;
}

// Live values of the ops in `ops` (pre-order, with nested ops), given
// `live` on entry; marks live_op. A live control op makes every operand of
// its Yields live. `root` says which ops are live whatever reads them.
void liveness(const Module& m, const vector<OpId>& ops,
              vector<uint8_t>& live_op, vector<uint8_t>& live_val,
              bool (*root)(const Op&) = dce_root) {
  std::function<bool(const Op&)> nested_live = [&](const Op& op) {
    for (int k = 0; k < op.n_regions; ++k)
      for (OpId oi : m.region(op, k).ops)
        if (m.op(oi).kind != OpKind::Yield && live_op[oi.v]) return true;
    return false;
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t p = ops.size(); p-- > 0;) {
      const OpId oi = ops[p];
      const Op op = m.op(oi);
      if (live_op[oi.v] || op.kind == OpKind::Yield) continue;
      bool live = root(op);
      for (int k = 0; !live && k < op.n_out; ++k)
        live = live_val[m.out(op, k).v] != 0;
      if (!live && is_control(op.kind)) live = nested_live(op);
      if (!live) continue;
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

int dead_code(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx, false);
  vector<uint8_t> live_op(m.num_ops(), 0), live_val(m.types.size(), 0);
  for (ValueId r : m.functions[fn_idx].results) live_val[r.v] = 1;
  liveness(m, I.ops, live_op, live_val);
  vector<uint8_t> drop(m.num_ops(), 0);
  for (OpId oi : I.ops)
    if (m.op(oi).kind != OpKind::Yield && !live_op[oi.v]) drop[oi.v] = 1;
  return drop_ops(m, fn_idx, drop);
}

int copy_propagate(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx, false);
  Remap rm;
  int n = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::Copy || op.n_in != 1 || op.n_out != 1) continue;
    if (!same_shape(m.type(m.in(op, 0)), m.type(m.out(op, 0)))) continue;
    rm.set(m.out(op, 0), m.in(op, 0));
    ++n;
  }
  apply_remap(m, fn_idx, rm);
  return n;
}

// If with a constant condition; For with zero or one trip; While whose
// first condition is constant false.
int fold_control(Module& m, uint32_t fn_idx, PassStats* st) {
  const FnInfo I = analyze(m, fn_idx, false);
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
vector<uint8_t> region_live(const Module& m, RegionId r,
                            const vector<ValueId>& seeds) {
  vector<uint8_t> live_op(m.num_ops(), 0), live_val(m.types.size(), 0);
  for (ValueId v : seeds) live_val[v.v] = 1;
  liveness(m, subtree_ops(m, r), live_op, live_val);
  return live_val;
}

template <typename T>
vector<T> keep_mask(const vector<T>& v, const vector<uint8_t>& keep,
                    size_t first = 0) {
  vector<T> out(v.begin(), v.begin() + (std::ptrdiff_t)first);
  for (size_t k = first; k < v.size(); ++k)
    if (keep[k - first]) out.push_back(v[k]);
  return out;
}

int prune_carried(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx, false);
  int pruned = 0;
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
      for (bool changed = true; changed;) {
        changed = false;
        vector<ValueId> seeds;
        const Op yop = m.op(yi);
        for (size_t k = 0; k < n; ++k)
          if (need[k]) seeds.push_back(m.in(yop, (int)k));
        const vector<uint8_t> live = region_live(m, rb, seeds);
        for (size_t k = 0; k < n; ++k)
          if (!need[k] && live[m.region(rb).args[k + 1].v]) {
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
      pruned += dead;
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
      for (bool changed = true; changed;) {
        changed = false;
        vector<ValueId> sb{m.in(ybop, 0)}, sa;
        for (size_t j = 0; j < nf; ++j)
          if (need_f[j]) sb.push_back(m.in(ybop, (int)j + 1));
        for (size_t k = 0; k < nc; ++k)
          if (need_c[k]) sa.push_back(m.in(yaop, (int)k));
        const vector<uint8_t> lb = region_live(m, rb, sb);
        const vector<uint8_t> la = region_live(m, ra, sa);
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

uint64_t bits_of(double x) {
  uint64_t b;
  std::memcpy(&b, &x, sizeof b);
  return b;
}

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
        regroup_(opt.cse_regroup),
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
  void scope(RegionId r) {
    vector<vector<uint64_t>> added;
    ops(r, added);
    for (const auto& k : added) table_.erase(k);
  }

  void ops(RegionId r, vector<vector<uint64_t>>& added) {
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
      vector<uint64_t> key;
      bool guarded = false;
      if (!make_key(oi, op, key, false, &guarded)) continue;
      const auto found = table_.find(key);
      if (found == table_.end()) {
        table_.emplace(key, oi);
        added.push_back(std::move(key));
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
    derivative_edges(m_, I_.ops,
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

  void term(OpId oi, vector<vector<uint64_t>>& added) {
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
    vector<uint64_t> at = {~0ull, id->second};
    const auto found = table_.find(at);
    if (found == table_.end()) {
      table_.emplace(at, oi);
      added.push_back(std::move(at));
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
        if (!regroup_ && !may_regroup(I_, y)) {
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
  bool regroup_;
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
        quiet = !(x.flags & (kEffect | kMayThrow)) && !is_control(x.kind) &&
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
  for (int round = 0; round < 4; ++round) {
    int changed = 0;
    changed += prove_no_throw(m, fn_idx, stats);
    if (opt.const_fold) {
      changed += algebraic_identities(m, fn_idx, opt, stats);
      changed += fold_constants(m, fn_idx, opt, stats);
      changed += scalarize_uniform_constants(m, fn_idx);
      const int dead = dead_code(m, fn_idx);
      if (stats) stats->ops_removed += dead;
    }
    if (opt.licm) {
      Licm licm(m, fn_idx, opt);
      const int up = licm.run();
      if (stats) stats->licm_hoisted += up;
      changed += up;
    }
    if (!changed) break;
  }
}

namespace {

// ---------------------------------------------------------------------------
// The recorder (pass_loop_data_tables)
//
// See pass_loop_data_tables in stanlir_passes.hpp. Proof obligations:
// - The recorded slice reads no unknown value and has no effect: known ops
//   are pure, and an effect on a path that data decides leaves the loop.
// - Recorded ops keep their order and operands, so the bits stay.
// - A known op that throws leaves the loop as it is (one in an If arm that
//   may not run is recorded instead).
// - Tables count against LoopTableOptions::cap_bytes.
// Invariants:
// - A loop binds all its carried values at once, from the trip before, and
//   only then sets its trip index: a loop may yield its own trip index or
//   another carried value into a carried position.
// - One evaluator serves the whole function; the rewrites come after.
// - Blocks read known values as constants, so a known value at a block's
//   end needs no slot write; a block that records nothing and leaves every
//   unknown slot as it was is dropped.

int vectorize_loops(Module& m, uint32_t fn_idx, PassStats* stats);
OpId clone_op(Module& m, OpId oi, std::unordered_map<uint32_t, ValueId>& vmap);
bool calls_checked_math(const Op& op);
bool is_hoistable_unary_kernel(const KernelSite& s, int64_t u_len);

// How a recorded op reads one operand.
struct RecIn {
  enum Kind : uint8_t { Local, Slot, Ext, Known };
  Kind kind = Known;
  int32_t a = 0, b = 0;  // Local: op, output; Slot: slot; Known: column
  ValueId v;             // the operand
  ValueId ext;           // Ext: the value outside the loop that it reads
  bool operator==(const RecIn& o) const {
    return kind == o.kind && a == o.a && b == o.b && v == o.v && ext == o.ext;
  }
};

struct RecInst {
  OpId oi{};
  int32_t parent = -1;  // the residual If whose arm holds it, or -1
  uint8_t arm = 0;
  bool opaque = false;  // a control op that is copied whole
  uint32_t in_at = 0, n_in = 0;
  uint32_t yield_at[2] = {0, 0};  // a residual If's yields, n_out per arm
  bool operator==(const RecInst& o) const {
    return oi == o.oi && parent == o.parent && arm == o.arm &&
           opaque == o.opaque && in_at == o.in_at && n_in == o.n_in &&
           yield_at[0] == o.yield_at[0] && yield_at[1] == o.yield_at[1];
  }
};

// What the blocks of one shape record.
struct RecShape {
  vector<RecInst> insts;
  vector<RecIn> ins;
  vector<std::pair<int32_t, RecIn>> ends;  // slots written, and their values
  int32_t n_known = 0;
  int64_t weight = 0;  // Recorder::weight of its ops
  int64_t inner = 0;   // the weight of its copied control ops
  bool operator==(const RecShape& o) const {
    return insts == o.insts && ins == o.ins && ends == o.ends;
  }
};

// A known operand of a shape: one value, an affine function of the entry
// number (an integer), or a table read at the entry's rank.
enum ColKind : uint8_t { Literal, Linear, Table };
struct Col {
  ColKind kind = Literal;
  double a = 0, b = 0;
};

// A recorded loop, ready to be emitted.
struct RecPlan {
  OpId nest{};
  RegionId parent{};
  vector<RecShape> shapes;
  vector<int32_t> shape;      // each kept block's shape
  vector<uint32_t> known_at;  // where its known operands start in `known`
  vector<double> known;       // a scalar, or a container's index in big
  struct Slot {
    ValueId member, init;
    bool unknown = false;
    // A known initial value, and whether the slot still holds it: blocks
    // read it from the slot, so that the first block shares a shape.
    vector<double> known;
    bool pristine = false;
  };
  vector<Slot> slots;
  struct Result {
    int32_t slot = -1;
    ValueId ext;
    bool is_known = false;
    vector<double> known;
  };
  vector<Result> results;
  // Filled when it is accepted: each shape's columns and entries, the order
  // of the dispatch, and whether a shape reads a table at its rank.
  vector<vector<Col>> cols;
  vector<vector<int32_t>> entries;
  vector<int32_t> order;
  bool ranks = false;
  bool speculative = false;
};

class Recorder {
 public:
  Recorder(Module& m, uint32_t fn, const PassOptions& opt,
           const LoopTableOptions& topt, PassStats* st)
      : m_(m), fn_(fn), opt_(opt), st_(st) {
    data_ = opt.data_ptr;
    data_size_ = opt.data_size;
    if (!data_ && !m.data_pool.empty()) {
      data_ = m.data_pool.data();
      data_size_ = (int64_t)m.data_pool.size();
    }
    budget_ = topt.max_evals;
    cap_ = topt.cap_bytes / (int64_t)sizeof(double);
  }

  void record() {
    const RegionId body = m_.functions[fn_].body;
    // A copy: the evaluator adds a region.
    const vector<OpId> ops = m_.region(body).ops;
    stage_ = std::make_unique<StageMap>(m_, fn_);
    ev_ = std::make_unique<FoldEvaluator>(m_, data_, ops,
                                          st_ ? &st_->record_visits : nullptr);
    bind_.assign(m_.types.size(), kUnbound);
    stamp_.assign(m_.types.size(), 0);
    for (ValueId p : m_.functions[fn_].params) bind_[p.v] = kSelf;
    classify(body);
    outside(body);
    ev_.reset();
  }

  bool has_speculative() const {
    for (const RecPlan& p : plans_)
      if (p.speculative) return true;
    return false;
  }

  void drop_plans(const std::unordered_set<size_t>& drop_idx) {
    vector<RecPlan> kept;
    kept.reserve(plans_.size());
    for (size_t i = 0; i < plans_.size(); ++i)
      if (!drop_idx.count(i)) kept.push_back(std::move(plans_[i]));
    plans_ = std::move(kept);
  }

  int64_t remaining_evals() const { return budget_; }
  int64_t remaining_doubles() const { return cap_; }

  int apply(vector<std::pair<size_t, OpId>>* spec_loops = nullptr) {
    if (plans_.empty() && folds_.empty() && checks_.empty()) return 0;
    literal_.clear();
    cloned_.clear();
    Remap rm;
    vector<OpId> entry;
    for (size_t i = 0; i < plans_.size(); ++i) {
      const OpId fl = emit(plans_[i], rm, entry);
      if (spec_loops && plans_[i].speculative && fl.valid())
        spec_loops->push_back({i, fl});
    }
    for (const auto& f : folds_) {
      const auto c = new_const(m_, m_.type(f.first), f.second.data());
      entry.push_back(c.first);
      rm.set(f.first, c.second);
    }
    vector<uint8_t> drop(m_.num_ops(), 0);
    for (OpId oi : checks_) drop[oi.v] = 1;
    drop_ops(m_, fn_, drop);
    vector<OpId>& eops = m_.region(m_.functions[fn_].body).ops;
    eops.insert(eops.begin(), entry.begin(), entry.end());
    apply_remap(m_, fn_, rm);
    if (st_) st_->recorded_loops += (int)plans_.size();
    return (int)(plans_.size() + folds_.size() + checks_.size());
  }

  int run() {
    record();
    return apply();
  }

 private:
  static constexpr int32_t kUnbound = -3, kSelf = -2, kKnown = -1;
  enum class Fail : uint8_t { None, Cut, Stop };
  struct Sym {
    int32_t block = -1;  // -1: a value outside the loop
    int32_t inst = 0, out = 0;
    ValueId ext;
  };

  // ---- outside every recorded loop ----

  // What the walks ask of each op, once: whether it is a constant, which
  // is evaluated here, or an op without regions that may be evaluated
  // when its operands are known (known_op).
  enum : uint8_t { kOther, kConst, kLeaf };
  void classify(RegionId body) {
    class_.assign(m_.num_ops(), kOther);
    walk_region(m_, body, [&](OpId oi, RegionId) {
      const Op o = m_.op(oi);
      if (o.kind == OpKind::Const) {
        if (ev_->run_one(oi)) {
          class_[oi.v] = kConst;
          set_known(m_.out(o, 0));
        }
        return;
      }
      if (o.n_regions) return;
      bool leaf =
          o.kind == OpKind::Arg
              ? data_ && (int64_t)o.aux + len(m_, m_.out(o, 0)) <= data_size_
              : pure_kind(m_, o) || o.kind == OpKind::CheckIndex;
      for (int j = 0; leaf && j < o.n_out; ++j) leaf = data_stage(m_.out(o, j));
      if (leaf) class_[oi.v] = kLeaf;
    });
  }

  void outside(RegionId r) {
    for (OpId oi : m_.region(r).ops) {
      if (m_.op(oi).kind == OpKind::Yield) return;
      if (class_[oi.v] == kConst) continue;
      outside_op(oi, r);
    }
  }

  void outside_op(OpId oi, RegionId r) {
    const Op o = m_.op(oi);
    double c = 0;
    switch (o.kind) {
      case OpKind::For:
        if (!(o.law & kForReverse) && o.n_regions == 1 &&
            known_scalar(m_.in(o, 0), &c) && known_scalar(m_.in(o, 1), &c) &&
            record(oi, r))
          return;
        break;
      case OpKind::If:
        if (known_scalar(m_.in(o, 0), &c)) {
          const RegionId arm = o.region_id(c != 0.0 ? 0 : 1);
          outside(arm);
          const std::optional<Op> y = yield_of(m_, m_.region(arm));
          for (int j = 0; j < o.n_out; ++j) {
            const ValueId x = m_.in(*y, j), out = m_.out(o, j);
            if (bind_[x.v] == kKnown) {
              ev_->set(out, ev_->value(x));
              set_known(out);
              fold(out);
            } else {
              bind_[out.v] = kSelf;
            }
          }
          return;
        }
        break;
      case OpKind::While:
        if (known_whole(oi) && ev_->run_counted(oi, &budget_)) {
          for (int j = 0; j < o.n_out; ++j) fold(m_.out(o, j));
          return;
        }
        break;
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
      case OpKind::CallKernel:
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
      case OpKind::Count_:
        if (known_op(oi) && ev_->run_one(oi)) {
          // Data-stage work outside the recorded loops moves to prep: its
          // results become constants, and the op goes, an index check or an
          // op that may throw included, since it passed.
          bool moves = o.kind != OpKind::Arg && o.kind != OpKind::Const;
          for (int j = 0; j < o.n_out; ++j) {
            set_known(m_.out(o, j));
            moves = moves && fold(m_.out(o, j));
          }
          if (moves) checks_.push_back(oi);
        } else {
          for (int j = 0; j < o.n_out; ++j) bind_[m_.out(o, j).v] = kSelf;
        }
        return;
    }
    // A control op that is not known: its regions see unknown arguments,
    // and loops inside them may still be recorded on their own.
    for (int k = 0; k < o.n_regions; ++k) {
      const RegionId rr = o.region_id(k);
      for (ValueId a : m_.region(rr).args) bind_[a.v] = kSelf;
      outside(rr);
    }
    for (int j = 0; j < o.n_out; ++j) bind_[m_.out(o, j).v] = kSelf;
  }

  // A known value outside the recorded loops, to become a constant.
  bool fold(ValueId v) {
    set_known(v);
    const double* x = ev_->value(v);
    if (cap_ < len(m_, v)) return false;
    cap_ -= len(m_, v);
    folds_.emplace_back(v, vector<double>(x, x + len(m_, v)));
    return true;
  }

  // ---- the lattice ----

  // A function call (a unary op or a kernel), which a table saves; moving,
  // indexing and plain arithmetic are not worth a table read.
  bool computes(const Op& o) const {
    return o.kind == OpKind::Unary || o.kind == OpKind::CallKernel;
  }

  void set_known(ValueId v) {
    bind_[v.v] = kKnown;
    stamp_[v.v] = epoch_;
  }
  void set_bind(ValueId v, int32_t b) {
    bind_[v.v] = b;
    stamp_[v.v] = epoch_;
  }
  bool known_scalar(ValueId v, double* x) {
    if (bind_[v.v] != kKnown || len(m_, v) != 1) return false;
    *x = ev_->value(v)[0];
    return true;
  }
  // An op without regions that the evaluator may run: pure (or an index
  // check) with results staged before Gradient, on known operands. Data
  // Args are known; there are none without data.
  bool known_op(OpId oi) {
    if (class_[oi.v] != kLeaf) return false;
    const Op o = m_.op(oi);
    for (int j = 0; j < o.n_in; ++j)
      if (bind_[m_.in(o, j).v] != kKnown) return false;
    return true;
  }
  // Whether v may be evaluated at prep: its stage (StageMap) is before
  // Gradient.
  bool data_stage(ValueId v) const {
    return stage_->of(v).kind != Stage::Gradient;
  }
  // A control op whose subtree holds only ops that the walk may evaluate
  // (known_op's class) and reads only known values: the evaluator runs it
  // whole.
  bool known_whole(OpId oi) {
    int32_t whole = whole_.get(oi.v);
    if (whole < 0) {
      const Op o = m_.op(oi);
      whole = !(o.kind == OpKind::For && (o.law & kForReverse));
      for (int k = 0; whole && k < o.n_regions; ++k)
        for (OpId x : m_.region(o, k).ops) {
          const OpKind xk = m_.op(x).kind;
          whole = whole && (class_[x.v] != kOther || xk == OpKind::Yield ||
                            (is_control(xk) && known_whole(x)));
        }
      whole_.put(oi.v, whole);
    }
    if (!whole) return false;
    for (ValueId v : reads(oi))
      if (bind_[v.v] != kKnown) return false;
    return true;
  }
  // An op's size in the program: one, plus the elements of its results,
  // plus those of the ops in its regions.
  int64_t out_len(const Op& o) {
    int64_t n = 0;
    for (int j = 0; j < o.n_out; ++j) n += len(m_, m_.out(o, j));
    return n;
  }
  int64_t weight(OpId oi) {
    if (oi.v < weight_.size() && weight_[oi.v] >= 0) return weight_[oi.v];
    const Op o = m_.op(oi);
    int64_t w = 1 + out_len(o);
    for (int k = 0; k < o.n_regions; ++k)
      for (OpId x : m_.region(o, k).ops) w += weight(x);
    if (oi.v >= weight_.size()) weight_.resize(oi.v + 1, -1);
    return weight_[oi.v] = w;
  }
  const vector<ValueId>& reads(OpId oi) {
    int32_t at = reads_at_.get(oi.v);
    if (at < 0) {
      at = (int32_t)reads_.size();
      reads_.push_back(all_reads(m_, m_.op(oi)));
      reads_at_.put(oi.v, at);
    }
    return reads_[(size_t)at];
  }
  // The loops that vectorize_loops takes from the function as it is now:
  // the recorder leaves them whole, since a table loop or an unrolled copy
  // of one runs slower than its vector ops.
  bool vector_loop(OpId oi) {
    if (!vec_done_) {
      vec_done_ = true;
      Module trial = m_;
      if (vectorize_loops(trial, fn_, nullptr)) {
        // A vectorized loop is no longer in the function; op indices are
        // stable, since passes only append ops.
        std::unordered_set<uint32_t> kept;
        walk_region(trial, trial.functions[fn_].body,
                    [&](OpId x, RegionId) { kept.insert(x.v); });
        walk_region(m_, m_.functions[fn_].body, [&](OpId x, RegionId) {
          if (m_.op(x).kind == OpKind::For && !kept.count(x.v))
            vec_.insert(x.v);
        });
      }
    }
    return vec_.count(oi.v) != 0;
  }

  // ---- one loop ----

  // Records For `nest` (in region `parent`) at the deepest cut that works,
  // and keeps its plan; false when no cut does.
  bool record(OpId nest, RegionId parent) {
    const Op fo = m_.op(nest);
    int depth = 0;
    bool branches = false;
    std::function<void(RegionId, int)> scan = [&](RegionId r, int d) {
      for (OpId oi : m_.region(r).ops) {
        const Op o = m_.op(oi);
        if (o.kind == OpKind::For) depth = std::max(depth, d + 1);
        branches = branches || is_control(o.kind) || computes(o);
        for (int k = 0; k < o.n_regions; ++k)
          scan(o.region_id(k), d + (o.kind == OpKind::For));
      }
    };
    scan(fo.region_id(0), 0);
    // Also record a loop with a modified data-stage carried container alongside
    // gradient-stage carried state: turning the data-stage recurrence into a
    // table lets hoist_trip_slices + gather_copy_loop vectorize the loop.
    data_carried_ = false;
    if (!branches && !known_whole(nest)) {
      const Region& body = m_.region(fo, 0);
      const std::optional<Op> y = yield_of(m_, body);
      bool has_data_container = false, has_grad_carried = false;
      if (y && body.args.size() == (size_t)fo.n_out + 1 &&
          y->n_in == fo.n_out) {
        for (size_t k = 1; k < body.args.size(); ++k) {
          const ValueId a = body.args[k];
          if (data_stage(a)) {
            if (len(m_, a) > 1 && m_.in(*y, (int)k - 1) != a)
              has_data_container = true;
          } else {
            has_grad_carried = true;
          }
        }
      }
      data_carried_ = has_data_container && has_grad_carried;
    }
    // Without a branch, an inner loop or a call there is nothing for data
    // to decide, unless the loop is known whole or carries a data-stage
    // container; a loop that the vectorizer takes stays for it.
    if ((!branches && !known_whole(nest) && !data_carried_) ||
        vector_loop(nest))
      return false;
    // The emitted body may be at most about twice the loop's own code and
    // values (weight): a cut that unrolls more than that grows the program
    // and its frame, and the bound also stops such a recording early.
    max_body_ = 2 * weight(nest) + 32;
    max_copied_ = weight(nest) + 16;
    // The outermost cut first: its blocks are the loop's own trips.
    for (target_ = 0; target_ <= depth; ++target_) {
      ++epoch_;
      plan_ = RecPlan{};
      plan_.nest = nest;
      plan_.parent = parent;
      syms_.clear();
      alias_.clear();
      slot_index_.clear();
      slot_cur_.clear();
      shape_of_.clear();
      fail_ = Fail::None;
      visits_ = resolved_ = recorded_ = body_ = whole_ops_ = 0;
      rec_depth_ = INT_MAX;
      limit_ = budget_;
      block_ = -1;
      arm_ = -1;
      const bool ok = op(nest, 0) && results();
      budget_ = limit_ - visits_;
      if (fail_ == Fail::Stop || budget_ <= 0) return false;
      // Whether an op is known does not depend on the cut: a cut at or
      // below the shallowest op that the parameters reach records it
      // outside every block.
      if (!ok && rec_depth_ <= target_ + 1) return false;
      if (!ok || !accept()) continue;
      plans_.push_back(std::move(plan_));
      for (int j = 0; j < fo.n_out; ++j)
        if (!plans_.back().results[(size_t)j].is_known)
          bind_[m_.out(fo, j).v] = kSelf;
      return true;
    }
    return false;
  }

  bool fail(Fail f = Fail::Cut) {
    if (fail_ != Fail::Stop) fail_ = f;
    return false;
  }

  // The binding of `v` as a loop may carry it: a value outside every
  // recorded loop gets one alias per recording.
  int32_t bound(ValueId v) {
    const int32_t b = bind_[v.v];
    if (b != kSelf) return b;
    int32_t a = alias_.get(v.v);
    if (a < 0) {
      Sym s;
      s.ext = v;
      syms_.push_back(s);
      a = (int32_t)syms_.size() - 1;
      alias_.put(v.v, a);
    }
    return a;
  }

  // How the current block reads `v`.
  bool read(ValueId v, RecIn* in) {
    in->v = v;
    const int32_t b = bind_[v.v];
    if (b == kUnbound) return fail();
    if (b == kSelf || (b == kKnown && stamp_[v.v] != epoch_)) {
      in->kind = RecIn::Ext;
      in->ext = v;
      return true;
    }
    if (b == kKnown && block_ >= 0) {
      const int32_t at = slot_index_.get(v.v);
      RecPlan::Slot* sl = at < 0 ? nullptr : &plan_.slots[(size_t)at];
      if (sl && sl->pristine) {
        sl->unknown = true;
        in->kind = RecIn::Slot;
        in->a = at;
        return true;
      }
    }
    if (b == kKnown) {
      in->kind = RecIn::Known;
      in->a = n_known_++;
      plan_.known.push_back(known_value(v));
      return true;
    }
    const Sym& s = syms_[(size_t)b];
    if (s.block == block_ && block_ >= 0) {
      in->kind = RecIn::Local;
      in->a = s.inst;
      in->b = s.out;
      return true;
    }
    // A value that a slot holds at the start of the block is read from the
    // slot, even one from outside: a block that passes it on writes nothing.
    for (const auto& st : start_)
      if (st.first == b) {
        in->kind = RecIn::Slot;
        in->a = st.second;
        return true;
      }
    if (s.block != -1) return fail();
    in->kind = RecIn::Ext;
    in->ext = s.ext;
    return true;
  }

  // A known scalar, or a known container's index in big_.
  double known_value(ValueId v) {
    const double* x = ev_->value(v);
    const int64_t n = len(m_, v);
    if (n == 1) return x[0];
    uint64_t h = (uint64_t)n;
    for (int64_t i = 0; i < n; i += n / 16 + 1) {
      uint64_t bits;
      std::memcpy(&bits, &x[i], sizeof bits);
      h = (h ^ bits) * 1099511628211ull;
    }
    vector<uint32_t>& same = big_of_[h];
    for (uint32_t k : same)
      if ((int64_t)big_[k].size() == n &&
          std::memcmp(big_[k].data(), x, (size_t)n * sizeof(double)) == 0)
        return (double)k;
    big_.emplace_back(x, x + n);
    same.push_back((uint32_t)big_.size() - 1);
    return (double)same.back();
  }

  int32_t slot_of(ValueId member) {
    const int32_t at = slot_index_.get(member.v);
    if (at >= 0) return at;
    slot_index_.put(member.v, (int32_t)plan_.slots.size());
    RecPlan::Slot s;
    s.member = member;
    plan_.slots.push_back(s);
    slot_cur_.push_back(kUnbound);
    return (int32_t)plan_.slots.size() - 1;
  }

  // Binds each to[j] as from[j] is bound, all at once.
  bool bind_all(const ValueId* to, size_t n_to, const vector<ValueId>& from) {
    if (n_to != from.size()) return fail(Fail::Stop);
    binds_.resize(from.size());
    snap_.clear();
    snap_at_.resize(from.size());
    for (size_t j = 0; j < from.size(); ++j) {
      binds_[j] = bound(from[j]);
      if (binds_[j] == kUnbound) return fail(Fail::Stop);
      if (binds_[j] != kKnown) continue;
      if (!same_shape(m_.type(to[j]), m_.type(from[j])))
        return fail(Fail::Stop);
      snap_at_[j] = snap_.size();
      const double* p = ev_->value(from[j]);
      snap_.insert(snap_.end(), p, p + len(m_, from[j]));
    }
    for (size_t j = 0; j < n_to; ++j) {
      if (binds_[j] == kKnown) ev_->set(to[j], snap_.data() + snap_at_[j]);
      set_bind(to[j], binds_[j]);
    }
    return true;
  }
  bool bind_all(const vector<ValueId>& to, const vector<ValueId>& from) {
    return bind_all(to.data(), to.size(), from);
  }
  // Binds the results of op `o` to `from`.
  bool bind_outs(const Op& o, const vector<ValueId>& from) {
    return bind_all(&m_.operands[o.first_out], (size_t)o.n_out, from);
  }

  bool begin_block(const Region& body) {
    block_ = (int32_t)plan_.shape.size();
    plan_.known_at.push_back((uint32_t)plan_.known.size());
    n_known_ = 0;
    cur_.insts.clear();
    cur_.ins.clear();
    cur_.ends.clear();
    cur_.n_known = 0;
    cur_.weight = cur_.inner = 0;
    start_.clear();
    for (size_t k = 1; k < body.args.size(); ++k) {
      const ValueId a = body.args[k];
      const int32_t b = bind_[a.v];
      const bool fresh = slot_index_.get(a.v) < 0;
      const int32_t s = slot_of(a);
      if (b == kKnown && fresh) {
        const double* x = ev_->value(a);
        plan_.slots[(size_t)s].known.assign(x, x + len(m_, a));
        plan_.slots[(size_t)s].pristine = true;
      }
      if (b == kKnown) continue;
      int32_t& cur = slot_cur_[(size_t)s];
      if (cur == kUnbound && syms_[(size_t)b].block == -1) {
        plan_.slots[(size_t)s].init = syms_[(size_t)b].ext;
        plan_.slots[(size_t)s].unknown = true;
        cur = b;
      }
      if (cur != b) return fail();
      start_.emplace_back(b, s);
    }
    return true;
  }

  bool end_block(const Region& body, const Op& y) {
    bool acts = !cur_.insts.empty();
    for (size_t k = 1; k < body.args.size(); ++k) {
      const ValueId v = m_.in(y, (int)k - 1);
      const int32_t s = slot_of(body.args[k]);
      const int32_t b = bound(v);
      if (b == kUnbound) return fail();
      slot_cur_[(size_t)s] = b;
      RecPlan::Slot& sl = plan_.slots[(size_t)s];
      if (b == kKnown) {
        sl.pristine =
            sl.pristine && std::memcmp(ev_->value(v), sl.known.data(),
                                       sl.known.size() * sizeof(double)) == 0;
        continue;
      }
      sl.pristine = false;
      RecIn in;
      if (!read(v, &in)) return false;
      plan_.slots[(size_t)s].unknown = true;
      if (in.kind == RecIn::Slot && in.a == s) continue;
      cur_.ends.emplace_back(s, in);
      acts = true;
    }
    if (!acts) {
      ++resolved_;
      plan_.known.resize(plan_.known_at.back());
      plan_.known_at.pop_back();
    } else {
      cur_.n_known = n_known_;
      uint64_t h = 1469598103934665603ull;
      const auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; };
      for (const RecInst& x : cur_.insts) mix(x.oi.v * 31u + x.n_in);
      for (const RecIn& x : cur_.ins)
        mix(((uint64_t)x.kind << 56) ^ ((uint64_t)x.a << 28) ^ (uint64_t)x.b ^
            ((uint64_t)x.ext.v << 20));
      for (const auto& e : cur_.ends)
        mix((uint64_t)e.first << 32 | e.second.kind);
      int32_t shape = -1;
      for (int32_t s : shape_of_[h])
        if (plan_.shapes[(size_t)s] == cur_) shape = s;
      if (shape < 0) {
        // The shapes together may not outgrow the loop's code.
        if ((body_ += cur_.weight) > max_body_) return fail();
        shape = (int32_t)plan_.shapes.size();
        shape_of_[h].push_back(shape);
        plan_.shapes.push_back(cur_);
      }
      plan_.shape.push_back(shape);
    }
    block_ = -1;
    start_.clear();
    return true;
  }

  bool region(RegionId r, int depth, std::optional<Op>* yield) {
    yield->reset();
    for (OpId oi : m_.region(r).ops) {
      const Op o = m_.op(oi);
      if (o.kind == OpKind::Yield) {
        *yield = o;
        return true;
      }
      // A constant is known from the start and costs a loop nothing.
      if (class_[oi.v] == kConst) {
        stamp_[m_.out(o, 0).v] = epoch_;
        continue;
      }
      // The common case, without op()'s cases: a known op that runs.
      if (o.kind != OpKind::Arg && known_op(oi) && visits_ < limit_ &&
          eval(oi)) {
        ++visits_;
        continue;
      }
      if (!op(oi, depth)) return false;
    }
    return true;
  }

  // Records op `oi` at loop depth `depth` (the recorded For's is 0).
  bool op(OpId oi, int depth) {
    if (fail_ != Fail::None) return false;
    depth_ = depth;
    if (++visits_ > limit_) return fail(Fail::Stop);
    const Op o = m_.op(oi);
    switch (o.kind) {
      case OpKind::For:
        return op_for(oi, depth);
      case OpKind::While:
        if (known_whole(oi)) return run_known(oi);
        if (block_ < 0 || soft_) return op_while(oi, depth);
        {
          // A While whose condition turns out unknown is copied whole.
          const size_t n_insts = cur_.insts.size(), n_ins = cur_.ins.size(),
                       n_known = plan_.known.size();
          const int32_t nk = n_known_;
          soft_ = true;
          const bool ok = op_while(oi, depth);
          soft_ = false;
          if (ok) return true;
          if (!unknown_cond_ || fail_ == Fail::Stop) return false;
          unknown_cond_ = false;
          fail_ = Fail::None;
          cur_.insts.resize(n_insts);
          cur_.ins.resize(n_ins);
          plan_.known.resize(n_known);
          n_known_ = nk;
          return opaque(oi);
        }
      case OpKind::If: {
        double c = 0;
        if (!known_scalar(m_.in(o, 0), &c) || !data_stage(m_.in(o, 0)))
          return residual_if(oi, depth);
        ++resolved_;
        std::optional<Op> y;
        if (!region(o.region_id(c != 0.0 ? 0 : 1), depth, &y)) return false;
        for (int j = 0; j < o.n_out; ++j) {
          const ValueId x = m_.in(*y, j), out = m_.out(o, j);
          const int32_t b = bound(x);
          if (b == kKnown) ev_->set(out, ev_->value(x));
          set_bind(out, b);
        }
        return true;
      }
      case OpKind::Print:
      case OpKind::Reject:
      case OpKind::FatalError:
        // An effect on a known path leaves the loop alone; in an arm that
        // the parameters choose, it is recorded in its place.
        if (arm_ < 0) return fail(Fail::Stop);
        return instance(oi) >= 0;
      case OpKind::Rng:
        return fail(Fail::Stop);
      case OpKind::TargetAdd: {
        // Adding a known +0.0 changes nothing: the target starts at +0.0,
        // and in round-to-nearest no sum of terms makes it -0.0.
        const ValueId x = m_.in(o, 0);
        const double* p = bind_[x.v] == kKnown ? ev_->value(x) : nullptr;
        bool zero = p != nullptr;
        for (int64_t e = 0; zero && e < len(m_, x); ++e)
          zero = p[e] == 0.0 && !std::signbit(p[e]);
        if (zero) return ++resolved_, true;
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
      case OpKind::CallKernel:
      case OpKind::Yield:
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
      case OpKind::Count_:
        break;
    }
    if (known_op(oi)) {
      // A data argument that the walk evaluated costs a loop nothing.
      if (o.kind == OpKind::Arg && bind_[m_.out(o, 0).v] == kKnown) {
        stamp_[m_.out(o, 0).v] = epoch_;
        --visits_;
        return true;
      }
      if (eval(oi)) return true;
      // It throws: on a known path the loop throws too; in an arm that may
      // not run, the op is recorded.
      if (arm_ < 0) return fail(Fail::Stop);
    }
    return instance(oi) >= 0;
  }

  // Runs known op `oi`; false when it throws.
  bool eval(OpId oi) {
    if (!ev_->run_one(oi)) return false;
    const Op o = m_.op(oi);
    for (int j = 0; j < o.n_out; ++j) set_known(m_.out(o, j));
    resolved_ += computes(o);
    return true;
  }

  // A control op that data decide whole: its work moves to prep, and its
  // ops count toward what the loop ran, inner loops for one trip.
  bool run_known(OpId oi) {
    int64_t left = limit_ - visits_;
    const bool ran = ev_->run_counted(oi, &left);
    limit_ = visits_ + left;
    if (!ran) return fail(Fail::Stop);
    ++resolved_;
    const Op w = m_.op(oi);
    double lo = 0, hi = 0;
    const int64_t trips = w.kind == OpKind::For &&
                                  known_scalar(m_.in(w, 0), &lo) &&
                                  known_scalar(m_.in(w, 1), &hi)
                              ? std::max<int64_t>(0, (int64_t)(hi - lo) + 1)
                              : 1;
    int64_t n = 0;
    for (int k = 0; k < w.n_regions; ++k)
      walk_region(m_, w.region_id(k), [&](OpId, RegionId) { ++n; });
    whole_ops_ += trips * n;
    for (int j = 0; j < w.n_out; ++j) set_known(m_.out(w, j));
    return true;
  }

  bool op_for(OpId oi, int depth) {
    const Op o = m_.op(oi);
    if ((o.law & kForReverse) || o.n_regions != 1) return fail(Fail::Stop);
    double lo = 0, hi = 0;
    if (!known_scalar(m_.in(o, 0), &lo) || !known_scalar(m_.in(o, 1), &hi))
      return block_ >= 0 ? opaque(oi) : fail();
    if (known_whole(oi)) return run_known(oi);
    if (depth > 0 && vector_loop(oi))
      return depth > target_ && block_ >= 0 ? opaque(oi) : fail();
    if (depth > target_ && block_ < 0) return fail();
    const Region& body = m_.region(o, 0);
    const size_t k = body.args.size() - 1;
    if ((size_t)o.n_in != k + 2 || (size_t)o.n_out != k)
      return fail(Fail::Stop);
    vector<ValueId> cur(&m_.operands[o.first_in + 2],
                        &m_.operands[o.first_in + 2] + k);
    const bool cut = depth == target_ && arm_ < 0;
    for (double t = lo; t <= hi; t += 1.0) {
      // Two trips that resolve nothing, or record more than half of what
      // they visit, show a table loop that does not pay: stop rather than
      // record the rest.
      if (depth == 0 && t > lo + 1 && !data_carried_ &&
          (!resolved_ || 2 * recorded_ > visits_ + whole_ops_))
        return fail(Fail::Stop);
      // Each trip costs a visit, one with an empty body too.
      if (visits_ > --limit_) return fail(Fail::Stop);
      if (!bind_all(body.args.data() + 1, k, cur)) return false;
      ev_->set(body.args[0], &t);
      set_known(body.args[0]);
      if (cut && !begin_block(body)) return false;
      std::optional<Op> y;
      if (!region(o.region_id(0), depth + 1, &y)) return false;
      if (!y || (size_t)y->n_in != k) return fail(Fail::Stop);
      if (cut && !end_block(body, *y)) return false;
      for (size_t j = 0; j < k; ++j) cur[j] = m_.in(*y, (int)j);
    }
    return bind_outs(o, cur);
  }

  bool op_while(OpId oi, int depth) {
    const Op o = m_.op(oi);
    const Region& before = m_.region(o, 0);
    const Region& after = m_.region(o, 1);
    vector<ValueId> cur = ins_of(m_, o), from;
    if (o.n_regions != 2 || cur.size() != before.args.size())
      return fail(Fail::Stop);
    for (;;) {
      if (!bind_all(before.args, cur)) return false;
      std::optional<Op> yb;
      if (!region(o.region_id(0), depth, &yb)) return false;
      double c = 0;
      if (!yb || yb->n_in != o.n_out + 1 ||
          (size_t)yb->n_in != after.args.size() + 1)
        return fail(Fail::Stop);
      if (!known_scalar(m_.in(*yb, 0), &c)) {
        unknown_cond_ = soft_;
        return fail();
      }
      from.clear();
      for (int j = 1; j < yb->n_in; ++j) from.push_back(m_.in(*yb, j));
      if (c == 0.0) return bind_outs(o, from);
      if (!bind_all(after.args, from)) return false;
      std::optional<Op> ya;
      if (!region(o.region_id(1), depth, &ya)) return false;
      if (!ya || (size_t)ya->n_in != cur.size()) return fail(Fail::Stop);
      for (size_t j = 0; j < cur.size(); ++j) cur[j] = m_.in(*ya, (int)j);
    }
  }

  // Appends op `oi` to the current block with the operands `vals` reads;
  // returns its index, or -1.
  int32_t add_inst(OpId oi, const ValueId* vals, uint32_t n_vals, bool opaque) {
    rec_depth_ = std::min(rec_depth_, depth_);
    const Op o = m_.op(oi);
    cur_.weight += opaque ? weight(oi) : 1 + out_len(o);
    if (block_ < 0 || cur_.weight > max_body_) {
      fail();
      return -1;
    }
    // Built in place: a copy assembled field by field and then moved as a
    // whole stalls store forwarding on x86-64.
    const uint32_t in_at = (uint32_t)cur_.ins.size();
    cur_.ins.resize(in_at + n_vals);
    for (uint32_t j = 0; j < n_vals; ++j)
      if (!read(vals[j], &cur_.ins[in_at + j])) return -1;
    RecInst& x = cur_.insts.emplace_back();
    x.oi = oi;
    x.parent = arm_ < 0 ? -1 : arm_ / 2;
    x.arm = (uint8_t)(arm_ < 0 ? 0 : arm_ % 2);
    x.opaque = opaque;
    x.in_at = in_at;
    x.n_in = n_vals;
    ++recorded_;
    const int32_t at = (int32_t)cur_.insts.size() - 1;
    local_syms(o, at);
    return at;
  }

  // Binds the results of op `o`, recorded as instance `at` of the current
  // block.
  void local_syms(const Op& o, int32_t at) {
    for (int j = 0; j < o.n_out; ++j) {
      Sym& s = syms_.emplace_back();
      s.block = block_;
      s.inst = at;
      s.out = j;
      set_bind(m_.out(o, j), (int32_t)syms_.size() - 1);
    }
  }

  int32_t instance(OpId oi) {
    const Op o = m_.op(oi);
    const uint32_t n = o.kind == OpKind::If ? 1u : (uint32_t)o.n_in;
    return add_inst(oi, n ? &m_.operands[o.first_in] : nullptr, n, false);
  }

  // A control op copied whole: its ops run as they did, so they count on
  // both sides of accept's comparison, by weight (their values' elements
  // measure their work), though the recording does not visit them.
  bool opaque(OpId oi) {
    const vector<ValueId>& r = reads(oi);
    if (add_inst(oi, r.data(), (uint32_t)r.size(), true) < 0) return false;
    cur_.inner += weight(oi);
    return true;
  }

  // An If on an unknown condition: both arms, each recorded as it would
  // run. One that holds a loop is copied whole.
  bool residual_if(OpId oi, int depth) {
    int32_t loops = loops_in_.get(oi.v);
    if (loops < 0) {
      loops = 0;
      const Op o = m_.op(oi);
      for (int k = 0; k < o.n_regions; ++k)
        walk_region(m_, o.region_id(k), [&](OpId x, RegionId) {
          loops = loops || is_loop(m_.op(x).kind);
        });
      loops_in_.put(oi.v, loops);
    }
    if (loops) return opaque(oi);
    const int32_t at = instance(oi);
    if (at < 0) return false;
    const Op o = m_.op(oi);
    // Its outputs are defined after its arms.
    for (int b = 0; b < 2; ++b) {
      const int32_t saved = arm_;
      arm_ = at * 2 + b;
      std::optional<Op> y;
      const bool ok = region(o.region_id(b), depth, &y);
      arm_ = saved;
      if (!ok) return false;
      if (o.n_out > 0 && (!y || y->n_in != o.n_out)) return fail(Fail::Stop);
      const uint32_t in_at = (uint32_t)cur_.ins.size();
      cur_.insts[(size_t)at].yield_at[b] = in_at;
      cur_.ins.resize(in_at + (uint32_t)o.n_out);
      for (int j = 0; j < o.n_out; ++j)
        if (!read(m_.in(*y, j), &cur_.ins[in_at + (uint32_t)j])) return false;
    }
    local_syms(o, at);
    return true;
  }

  // The recorded loop's results: known values, a slot, or a value outside.
  bool results() {
    const Op o = m_.op(plan_.nest);
    for (int j = 0; j < o.n_out; ++j) {
      const ValueId v = m_.out(o, j);
      RecPlan::Result r;
      const int32_t b = bind_[v.v];
      if (b == kKnown) {
        const double* x = ev_->value(v);
        r.is_known = true;
        r.known.assign(x, x + len(m_, v));
      } else if (b >= 0 && syms_[(size_t)b].block == -1) {
        r.ext = syms_[(size_t)b].ext;
      } else if (b >= 0) {
        for (size_t s = 0; s < slot_cur_.size() && r.slot < 0; ++s)
          if (slot_cur_[s] == b) r.slot = (int32_t)s;
        if (r.slot < 0) return false;
      } else {
        return false;
      }
      plan_.results.push_back(std::move(r));
    }
    return true;
  }

  // ---- the decision and the table loop ----

  // The type of each known column of a shape.
  static vector<ValueId> columns(const RecShape& sh) {
    vector<ValueId> t((size_t)sh.n_known);
    for (const RecIn& in : sh.ins)
      if (in.kind == RecIn::Known) t[(size_t)in.a] = in.v;
    return t;
  }

  // Whether the plan pays: the blocks run at most half the ops that the
  // loop ran, within the code and table limits. Fills cols_ and entries_.
  bool accept() {
    RecPlan& p = plan_;
    const size_t S = p.shapes.size();
    const int64_t N = (int64_t)p.shape.size();
    entries_.assign(S, {});
    for (int64_t e = 0; e < N; ++e)
      entries_[(size_t)p.shape[(size_t)e]].push_back((int32_t)e);
    cols_.assign(S, {});
    int64_t tables = S > 1 ? N * (int64_t)(S - 1) : 0, body = 0, after = 0,
            copies = 0;
    ranks_ = false;
    for (size_t sh = 0; sh < S; ++sh) {
      const RecShape& first = p.shapes[sh];
      const vector<ValueId> type = columns(first);
      const vector<int32_t>& es = entries_[sh];
      int64_t cost = (int64_t)first.insts.size() + 1;
      body += first.weight;
      copies += first.inner;
      cols_[sh].resize((size_t)first.n_known);
      for (int32_t j = 0; j < first.n_known; ++j) {
        const auto at = [&](int32_t e) {
          return p.known[p.known_at[(size_t)e] + (size_t)j];
        };
        const double x0 = at(es[0]);
        bool same = true;
        for (int32_t e : es)
          same = same &&
                 std::memcmp(&x0, &p.known[p.known_at[(size_t)e] + (size_t)j],
                             sizeof x0) == 0;
        Col& c = cols_[sh][(size_t)j];
        if (same) continue;
        const int64_t L = len(m_, type[(size_t)j]);
        if (L == 1 && m_.type(type[(size_t)j]).elem == Elem::I32 &&
            es.size() > 1) {
          // Affine in the entry number.
          // k * b + a runs in int for each entry k: b, a and k * b at the
          // first and last entries must fit.
          const double slope = (at(es[1]) - x0) / (double)(es[1] - es[0]);
          bool affine = narrow<int32_t>(slope) &&
                        narrow<int32_t>(x0 - slope * (double)es[0]) &&
                        narrow<int32_t>(slope * (double)es.front()) &&
                        narrow<int32_t>(slope * (double)es.back());
          for (int32_t e : es)
            affine = affine && at(e) == x0 + slope * (double)(e - es[0]);
          if (affine) {
            c.kind = Linear;
            c.b = slope;
            c.a = x0 - slope * (double)es[0];
            cost += 2;
            continue;
          }
        }
        c.kind = Table;
        ranks_ = true;
        tables += (int64_t)es.size() * L;
        cost += L > 1 ? 2 : 1;
      }
      after += (int64_t)es.size() * cost;
    }
    // The dispatch: each shape but the last costs a read and a branch.
    order_.resize(S);
    for (size_t sh = 0; sh < S; ++sh) order_[sh] = (int32_t)sh;
    std::stable_sort(order_.begin(), order_.end(), [&](int32_t x, int32_t y) {
      return entries_[(size_t)x].size() > entries_[(size_t)y].size();
    });
    const size_t D = order_.size();
    // Shapes used once or twice each are an unrolled copy, not a table.
    if (N > 0 && 2 * D > (size_t)N + 1) return false;
    for (size_t pos = 0; pos < D; ++pos)
      after += 2 * (int64_t)std::min(pos + 1, D - 1) *
               (int64_t)entries_[(size_t)order_[pos]].size();
    ranks_ = ranks_ && D > 1;
    if (ranks_) {
      tables += N;
      after += N;
    }
    for (const auto& r : p.results) tables += (int64_t)r.known.size();
    // The recording must resolve control that data decide (a branch or a
    // block that does nothing) or save a function call, and the table loop
    // must run fewer ops than the loop did (copied control ops run as
    // before, so neither side counts them), within the code and table
    // limits; copied control ops may not grow the program. For a loop with
    // a modified data-stage carried container (data_carried_), accept a
    // single-shape table loop that eliminates a data-stage carried slot and
    // exposes a vector table column so slice hoisting can vectorize it.
    bool data_slice_ok = false;
    if (data_carried_ && D == 1 && N >= 2) {
      bool elim_data = false, has_vec_tbl = false;
      for (const auto& sl : p.slots)
        if (!sl.unknown && len(m_, sl.member) > 1) elim_data = true;
      const vector<ValueId> type = columns(p.shapes[0]);
      for (size_t j = 0; j < cols_[0].size(); ++j)
        if (cols_[0][j].kind == Table && len(m_, type[j]) > 1)
          has_vec_tbl = true;
      data_slice_ok = elim_data && has_vec_tbl;
    }
    const bool base_reject =
        (!resolved_ && N > 0) || after >= visits_ + whole_ops_;
    if ((!data_slice_ok && base_reject) || body > max_body_ ||
        copies > max_copied_ || tables > cap_)
      return false;
    cap_ -= tables;
    p.cols = std::move(cols_);
    p.entries = std::move(entries_);
    p.order = std::move(order_);
    p.ranks = ranks_;
    p.speculative = data_slice_ok && base_reject;
    return true;
  }

  // Replaces plan `p`'s loop by the table loop; the results' renames go to
  // `rm`, and the constants to `entry` (the start of the function).
  OpId emit(RecPlan& p, Remap& rm, vector<OpId>& entry) {
    const Op fo = m_.op(p.nest);
    const size_t S = p.shapes.size();
    const int64_t N = (int64_t)p.shape.size();
    const auto constant = [&](Type t, const double* x) {
      const auto c = new_const(m_, t, x);
      entry.push_back(c.first);
      return c.second;
    };
    const Type ti = Type::scalar(Elem::I32);
    vector<int32_t> slot_pos(p.slots.size(), -1);
    vector<ValueId> inits, outs, args;
    for (size_t s = 0; s < p.slots.size(); ++s) {
      if (!p.slots[s].unknown) continue;
      slot_pos[s] = (int32_t)inits.size();
      const Type t = m_.type(p.slots[s].member);
      if (p.slots[s].init.valid()) {
        inits.push_back(p.slots[s].init);
      } else if (!p.slots[s].known.empty()) {
        inits.push_back(constant(t, p.slots[s].known.data()));
      } else {
        // Only read after a block writes it.
        const vector<double> zero((size_t)t.size(), 0.0);
        inits.push_back(constant(t, zero.data()));
      }
      outs.push_back(add_value(m_, t));
      args.push_back(add_value(m_, t));
    }
    const ValueId k = add_value(m_, ti);
    // Whether each entry has each shape but the last, and its rank among
    // the entries of its shape.
    const size_t D = p.order.size();
    vector<ValueId> cond(D);
    for (size_t pos = 0; pos + 1 < D; ++pos) {
      vector<double> x((size_t)N, 0.0);
      for (int32_t e : p.entries[(size_t)p.order[pos]]) x[(size_t)e] = 1.0;
      cond[pos] = constant(Type::vec((int32_t)N, Elem::I1), x.data());
    }
    vector<OpId> loop_ops;
    ValueId rank = k;
    if (p.ranks) {
      vector<double> x((size_t)N, 0.0);
      for (const auto& es : p.entries)
        for (size_t r = 0; r < es.size(); ++r) x[(size_t)es[r]] = (double)r;
      rank = add_value(m_, ti);
      loop_ops.push_back(add_op(
          m_, OpKind::Extract, 0,
          {constant(Type::vec((int32_t)N, Elem::I32), x.data()), k}, {rank}));
    }
    std::map<std::pair<size_t, int32_t>, ValueId> col_val;
    const auto column = [&](size_t sh, const RecIn& in, vector<OpId>& ops) {
      const Col& c = p.cols[sh][(size_t)in.a];
      const Type t = m_.type(in.v);
      const int64_t L = t.size();
      const auto value = [&](int32_t e) {
        return p.known[p.known_at[(size_t)e] + (size_t)in.a];
      };
      const auto data = [&](double x) {
        return L == 1 ? vector<double>{x} : big_[(size_t)x];
      };
      const auto key = std::make_pair(sh, in.a);
      if (c.kind == Literal) {
        // Equal literals share one constant.
        const double x = value(p.entries[sh][0]);
        int64_t bits;
        std::memcpy(&bits, &x, sizeof bits);
        auto it = literal_.find(type_key(t, bits));
        if (it == literal_.end())
          it = literal_.emplace(type_key(t, bits), constant(t, data(x).data()))
                   .first;
        return it->second;
      }
      if (c.kind == Linear) {
        ValueId v = k;
        const auto arith = [&](BinaryOp op, double x) {
          const ValueId y = add_value(m_, ti);
          ops.push_back(add_op(m_, OpKind::Binary, (uint16_t)op,
                               {v, constant(ti, &x)}, {y}));
          v = y;
        };
        if (c.b != 1.0) arith(BinaryOp::IMul, c.b);
        if (c.a != 0.0) arith(BinaryOp::IAdd, c.a);
        if (!same_shape(m_.type(v), t) || m_.type(v).flags != t.flags) {
          const ValueId y = add_value(m_, t);
          ops.push_back(add_op(m_, OpKind::Copy, 0, {v}, {y}));
          v = y;
        }
        return v;
      }
      auto it = col_val.find(key);
      if (it == col_val.end()) {
        vector<double> x;
        for (int32_t e : p.entries[sh]) {
          const vector<double> d = data(value(e));
          x.insert(x.end(), d.begin(), d.end());
        }
        it = col_val
                 .emplace(key, constant(Type::vec((int32_t)x.size(), t.elem),
                                        x.data()))
                 .first;
      }
      const ValueId y = add_value(m_, t);
      if (L == 1) {
        ops.push_back(add_op(m_, OpKind::Extract, 0, {it->second, rank}, {y}));
        return y;
      }
      // A run of the table at rank * L.
      const double w = (double)L;
      const ValueId start = add_value(m_, ti);
      ops.push_back(add_op(m_, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                           {rank, constant(ti, &w)}, {start}));
      const ValueId g =
          t.rank == 1 ? y : add_value(m_, Type::vec((int32_t)L, t.elem));
      ops.push_back(add_op(m_, OpKind::Gather, 0, {it->second, start}, {g}, 0,
                           kGatherRun));
      if (g != y) ops.push_back(add_op(m_, OpKind::Reshape, 0, {g}, {y}));
      return y;
    };
    // One shape's ops; returns the slots' values at its end.
    const auto emit_shape = [&](size_t sh, const vector<ValueId>& slot_vals,
                                vector<OpId>& ops) {
      const RecShape& s = p.shapes[sh];
      vector<vector<int32_t>> kids(2 * s.insts.size() + 1);  // last: the top
      for (size_t at = 0; at < s.insts.size(); ++at) {
        const RecInst& x = s.insts[at];
        kids[x.parent < 0 ? kids.size() - 1 : (size_t)(2 * x.parent + x.arm)]
            .push_back((int32_t)at);
      }
      vector<vector<ValueId>> local(s.insts.size());
      const auto val = [&](const RecIn& in, vector<OpId>& into) -> ValueId {
        switch (in.kind) {
          case RecIn::Local:
            return local[(size_t)in.a][(size_t)in.b];
          case RecIn::Slot:
            return slot_vals[(size_t)slot_pos[(size_t)in.a]];
          case RecIn::Ext:
            return in.ext;
          case RecIn::Known:
            break;
        }
        return column(sh, in, into);
      };
      std::function<void(const vector<int32_t>&, vector<OpId>&)> list =
          [&](const vector<int32_t>& l, vector<OpId>& into) {
            for (int32_t at : l) {
              const RecInst& x = s.insts[(size_t)at];
              const Op o = m_.op(x.oi);
              vector<ValueId> ins;
              for (uint32_t j = 0; j < x.n_in; ++j)
                ins.push_back(val(s.ins[x.in_at + j], into));
              if (x.opaque) {
                std::unordered_map<uint32_t, ValueId> vmap;
                for (uint32_t j = 0; j < x.n_in; ++j)
                  vmap[s.ins[x.in_at + j].v.v] = ins[j];
                const OpId no = clone_op(m_, x.oi, vmap);
                into.push_back(no);
                const Op nop = m_.op(no);
                // Its constants become one each, not one per copy.
                for (int r = 0; r < nop.n_regions; ++r)
                  walk_region(m_, nop.region_id(r), [&](OpId c, RegionId) {
                    const Op co = m_.op(c);
                    if (co.kind != OpKind::Const) return;
                    const ValueId y = m_.out(co, 0);
                    auto it = cloned_.find(type_key(m_.type(y), co.aux));
                    if (it == cloned_.end()) {
                      const ValueId z = add_value(m_, m_.type(y));
                      entry.push_back(
                          add_op(m_, OpKind::Const, 0, {}, {z}, co.aux));
                      it = cloned_.emplace(type_key(m_.type(y), co.aux), z)
                               .first;
                    }
                    rm.set(y, it->second);
                  });
                local[(size_t)at] = outs_of(m_, nop);
                continue;
              }
              vector<ValueId> ys;
              for (int j = 0; j < o.n_out; ++j)
                ys.push_back(add_value(m_, m_.type(m_.out(o, j))));
              uint32_t aux = o.aux;
              if (o.kind == OpKind::CallKernel || o.kind == OpKind::Rng) {
                m_.sites.push_back(m_.sites[o.aux]);
                aux = (uint32_t)m_.sites.size() - 1;
              }
              RegionId rr{};
              if (o.kind == OpKind::If) {
                rr = RegionId{(uint32_t)m_.regions.size()};
                m_.regions.resize(m_.regions.size() + 2);
                for (int b = 0; b < 2; ++b) {
                  vector<OpId> arm_ops;
                  list(kids[(size_t)(2 * at + b)], arm_ops);
                  vector<ValueId> yv;
                  for (int j = 0; j < o.n_out; ++j)
                    yv.push_back(
                        val(s.ins[x.yield_at[b] + (uint32_t)j], arm_ops));
                  arm_ops.push_back(add_op(m_, OpKind::Yield, 0, yv, {}));
                  m_.region(RegionId{rr.v + (uint32_t)b}).ops =
                      std::move(arm_ops);
                }
              }
              const OpId no =
                  add_op(m_, o.kind, o.sub, ins, ys, aux, o.law, o.flags);
              if (o.kind == OpKind::If) m_.set_op_region(no, rr, 2);
              into.push_back(no);
              local[(size_t)at] = std::move(ys);
            }
          };
      list(kids.back(), ops);
      vector<ValueId> end = slot_vals;
      for (const auto& e : s.ends)
        if (slot_pos[(size_t)e.first] >= 0)
          end[(size_t)slot_pos[(size_t)e.first]] = val(e.second, ops);
      return end;
    };
    std::function<vector<ValueId>(size_t, const vector<ValueId>&,
                                  vector<OpId>&)>
        dispatch = [&](size_t pos, const vector<ValueId>& slot_vals,
                       vector<OpId>& ops) {
          if (pos + 1 >= D)
            return emit_shape((size_t)p.order[pos], slot_vals, ops);
          const ValueId c = add_value(m_, Type::scalar(Elem::I1));
          ops.push_back(add_op(m_, OpKind::Extract, 0, {cond[pos], k}, {c}));
          const RegionId rr{(uint32_t)m_.regions.size()};
          m_.regions.resize(m_.regions.size() + 2);
          vector<ValueId> ys;
          for (ValueId v : slot_vals) ys.push_back(add_value(m_, m_.type(v)));
          for (int b = 0; b < 2; ++b) {
            vector<OpId> arm_ops;
            const vector<ValueId> end =
                b == 0 ? emit_shape((size_t)p.order[pos], slot_vals, arm_ops)
                       : dispatch(pos + 1, slot_vals, arm_ops);
            arm_ops.push_back(add_op(m_, OpKind::Yield, 0, end, {}));
            m_.region(RegionId{rr.v + (uint32_t)b}).ops = std::move(arm_ops);
          }
          const OpId br = add_op(m_, OpKind::If, 0, {c}, ys);
          m_.set_op_region(br, rr, 2);
          ops.push_back(br);
          return ys;
        };
    vector<OpId>& pops = m_.region(p.parent).ops;
    const auto at = std::find(pops.begin(), pops.end(), p.nest);
    const size_t pos = (size_t)(at - pops.begin());
    pops.erase(at);
    OpId emitted_for{};
    if (N > 0) {
      const RegionId body_r{(uint32_t)m_.regions.size()};
      m_.regions.emplace_back();
      const vector<ValueId> end = dispatch(0, args, loop_ops);
      loop_ops.push_back(add_op(m_, OpKind::Yield, 0, end, {}));
      vector<ValueId> a{k};
      a.insert(a.end(), args.begin(), args.end());
      m_.region(body_r).args = std::move(a);
      m_.region(body_r).ops = std::move(loop_ops);
      const double lo = 0, hi = (double)(N - 1);
      vector<ValueId> ins{constant(ti, &lo), constant(ti, &hi)};
      ins.insert(ins.end(), inits.begin(), inits.end());
      const OpId fl = add_op(m_, OpKind::For, 0, ins, outs);
      m_.set_op_region(fl, body_r, 1);
      vector<OpId>& parent_ops = m_.region(p.parent).ops;
      parent_ops.insert(parent_ops.begin() + (std::ptrdiff_t)pos, fl);
      emitted_for = fl;
    } else {
      outs = inits;
    }
    for (int j = 0; j < fo.n_out; ++j) {
      const RecPlan::Result& r = p.results[(size_t)j];
      const ValueId out = m_.out(fo, j);
      if (r.slot >= 0)
        rm.set(out, outs[(size_t)slot_pos[(size_t)r.slot]]);
      else if (r.ext.valid())
        rm.set(out, r.ext);
      else
        rm.set(out, constant(m_.type(out), r.known.data()));
    }
    return emitted_for;
  }

  Module& m_;
  uint32_t fn_;
  const PassOptions& opt_;
  PassStats* st_;
  const double* data_ = nullptr;
  int64_t data_size_ = 0;
  int64_t budget_ = 0, cap_ = 0;
  std::unique_ptr<FoldEvaluator> ev_;
  std::unique_ptr<StageMap> stage_;
  vector<int32_t> bind_;
  vector<uint32_t> stamp_;  // the recording that bound each value
  uint32_t epoch_ = 0;
  // A map from op or value indices to int32_t (-1: none), which clears in
  // time proportional to its entries.
  struct IndexMap {
    vector<int32_t> at;
    vector<uint32_t> keys;
    int32_t get(uint32_t k) const { return k < at.size() ? at[k] : -1; }
    void put(uint32_t k, int32_t x) {
      if (k >= at.size()) at.resize(k + 1, -1);
      if (at[k] < 0) keys.push_back(k);
      at[k] = x;
    }
    void clear() {
      for (uint32_t k : keys) at[k] = -1;
      keys.clear();
    }
  };
  vector<vector<ValueId>> reads_;
  IndexMap reads_at_, loops_in_, whole_;
  vector<uint8_t> class_;
  vector<int64_t> weight_;
  bool vec_done_ = false;
  std::unordered_set<uint32_t> vec_;
  vector<RecPlan> plans_;
  vector<std::pair<ValueId, vector<double>>> folds_;
  vector<OpId> checks_;
  // The constants of the table loops: literals by value (or container) and
  // type, and the constants that copied control ops hold, by pool offset.
  static vector<int64_t> type_key(const Type& t, int64_t x) {
    return {x,         (int64_t)t.elem, t.rank,
            t.layout,  t.flags,         (int64_t)t.size_class,
            t.dims[0], t.dims[1],       t.dims[2],
            t.dims[3]};
  }
  std::map<vector<int64_t>, ValueId> literal_, cloned_;
  vector<vector<double>> big_;  // known containers
  std::unordered_map<uint64_t, vector<uint32_t>> big_of_;
  // The recording in progress.
  RecPlan plan_;
  int target_ = 0, depth_ = 0, rec_depth_ = INT_MAX;
  int64_t max_body_ = 0, visits_ = 0, limit_ = 0;
  // The most that the shapes' copies of control ops may weigh together;
  // the control and work that the recording resolved, the ops it recorded
  // and the weight of its shapes.
  int64_t max_copied_ = 0, resolved_ = 0, recorded_ = 0, body_ = 0;
  // The ops that the control ops run whole (run_known) would have run.
  int64_t whole_ops_ = 0;
  Fail fail_ = Fail::None;
  vector<Sym> syms_;
  IndexMap alias_, slot_index_;
  vector<int32_t> slot_cur_;
  std::unordered_map<uint64_t, vector<int32_t>> shape_of_;
  bool soft_ = false, unknown_cond_ = false;
  RecShape cur_;
  int32_t block_ = -1, arm_ = -1, n_known_ = 0;
  vector<std::pair<int32_t, int32_t>> start_;  // the slot of each unknown
  vector<int32_t> binds_;
  vector<double> snap_;
  vector<size_t> snap_at_;
  vector<vector<Col>> cols_;
  vector<vector<int32_t>> entries_;
  vector<int32_t> order_;
  bool ranks_ = false;
  bool data_carried_ = false;
};

// Adjoint alias classes across Copy and Insert (matching stanlir_ad.cpp's
// copy_propagate and plan_cells). Every Copy(in0 -> out) and Insert(in0 -> out)
// unites in0 and out into one class; leaf_uses counts all non-Copy operand uses
// across the function (including nested regions) plus fn.results.
struct AliasClasses {
  vector<uint32_t> parent;
  vector<int> leaf_uses;
  vector<uint8_t> in_results;
  vector<uint8_t> req_comp;
  std::unordered_map<uint32_t, vector<std::pair<OpId, int>>> class_uses;

  uint32_t find(uint32_t v) const {
    while (parent[v] != v) v = parent[v];
    return v;
  }
  uint32_t find(ValueId v) const { return find(v.v); }
  int uses(ValueId v) const { return leaf_uses[find(v.v)]; }
  bool is_result(ValueId v) const { return in_results[find(v.v)] != 0; }
  bool requires_compensated(ValueId v) const {
    return v.valid() && v.v < req_comp.size() && req_comp[find(v.v)] != 0;
  }
  const vector<std::pair<OpId, int>>& uses_of_root(uint32_t root) const {
    static const vector<std::pair<OpId, int>> kEmpty;
    const auto it = class_uses.find(root);
    return it != class_uses.end() ? it->second : kEmpty;
  }
  const vector<std::pair<OpId, int>>& uses_of(ValueId v) const {
    return uses_of_root(find(v.v));
  }
};

AliasClasses build_alias_classes(const Module& m, uint32_t fn_idx,
                                 const FnInfo& I) {
  AliasClasses ac;
  const size_t nv = m.types.size();
  ac.parent.resize(nv);
  for (size_t v = 0; v < nv; ++v) ac.parent[v] = (uint32_t)v;
  auto unite = [&](ValueId a, ValueId b) {
    if (!a.valid() || !b.valid() || a.v >= nv || b.v >= nv) return;
    const uint32_t ra = ac.find(a.v), rb = ac.find(b.v);
    if (ra != rb) ac.parent[std::max(ra, rb)] = std::min(ra, rb);
  };
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if ((op.kind == OpKind::Copy && op.n_in == 1 && op.n_out == 1) ||
        (op.kind == OpKind::Insert && op.n_in >= 1 && op.n_out == 1))
      unite(m.in(op, 0), m.out(op, 0));
  }
  for (size_t v = 0; v < nv; ++v) ac.parent[v] = ac.find((uint32_t)v);
  ac.leaf_uses.assign(nv, 0);
  ac.in_results.assign(nv, 0);
  ac.req_comp.assign(nv, 0);
  for (ValueId r : m.functions[fn_idx].results) {
    if (!r.valid() || r.v >= nv) continue;
    const uint32_t root = ac.parent[r.v];
    ++ac.leaf_uses[root];
    ac.in_results[root] = 1;
  }
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if ((op.flags & kRequiresCompensatedAdjoint) != 0) {
      for (int o = 0; o < op.n_out; ++o) {
        const ValueId out_v = m.out(op, o);
        if (out_v.valid() && out_v.v < nv) ac.req_comp[ac.parent[out_v.v]] = 1;
      }
    }
    for (int k = 0; k < op.n_in; ++k) {
      if (op.kind == OpKind::Copy && op.n_in == 1 && op.n_out == 1 && k == 0)
        continue;
      const ValueId in_v = m.in(op, k);
      if (!in_v.valid() || in_v.v >= nv) continue;
      const uint32_t root = ac.parent[in_v.v];
      ++ac.leaf_uses[root];
      ac.class_uses[root].push_back({oi, k});
    }
  }
  return ac;
}

// Elementwise ops inside a constant-bound For loop whose operands are
// contiguous trip slices Gather(kGatherRun)(X, L*iv + off) and (for Binary /
// Ternary / binary kernels) loop-invariant scalars move before the loop as one
// vector op over all T * L elements, and the body reads each trip's slice via
// Gather(kGatherRun). Preserves exact element values; in Default mode, active
// invariant scalars (or constant-index Extracts of invariant containers) must
// have a single use in a top-level loop that does not compensate that cell's
// adjoint fold (including across Copy/Insert aliases, with no conflicting
// reads of the same alias class/cell) and are spread via OP_GATHER variant 2
// (idata = {flat_idx, T, L, flags}, flags = grouped | (pairwise << 1)) so
// reverse AD accumulates in descending trip order, preserving per-trip sum
// boundaries when Extract is loop-local and add_sum pairwise reduction for
// OP_ADD/OP_SUB/OP_MUL kernels (OP_DIV with an active scalar is only hoisted
// when the active scalar is operand 0 and operand 1 is inactive, with
// pairwise == 0); active external slices require non-overlapping alias-class
// accesses across the loop body; and active scalar ops are not copied across
// trips. Ops that may throw or call checked Stan Math functions stay in the
// loop.
int hoist_trip_slices(Module& m, uint32_t fn_idx, OpId for_oi) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/true);
  if (for_oi.v >= I.op_region.size() || !I.op_region[for_oi.v].valid())
    return 0;
  const AliasClasses alias = build_alias_classes(m, fn_idx, I);
  const FunctionRole fn_role = m.functions[fn_idx].role;
  bool in_enclosing_loop = false;
  for (RegionId r = I.op_region[for_oi.v]; r.valid();
       r = I.region_parent[r.v]) {
    const OpId owner = I.region_owner[r.v];
    if (owner.valid() && (m.op(owner).kind == OpKind::For ||
                          m.op(owner).kind == OpKind::While)) {
      in_enclosing_loop = true;
      break;
    }
  }
  const Op fo = m.op(for_oi);
  int64_t lo = 0, hi = 0;
  if ((fo.law & kForReverse) || !for_bounds(m, I, fo, &lo, &hi) || hi < lo ||
      fo.n_regions != 1)
    return 0;
  const int64_t T = hi - lo + 1;
  if (T < 2 || T > INT32_MAX) return 0;
  const RegionId body = fo.region_id(0);
  if (m.region(body).args.empty()) return 0;
  const ValueId iv = m.region(body).args[0];
  const auto invariant = [&](ValueId v) {
    const RegionId r = I.region_of(v);
    return r.valid() && !I.within(r, body);
  };
  vector<OpId> before;
  // A scalar that the body computes from invariant values alone by pure
  // ops that cannot throw (e.g. Extract of a parameter vector at a constant
  // in-range index): a copy of its computation before the loop. In Default
  // mode, active scalar ops are never copied across trips.
  std::unordered_map<uint32_t, ValueId> copied;
  std::function<bool(ValueId, int)> can_outside = [&](ValueId v,
                                                      int depth) -> bool {
    if (invariant(v)) return true;
    if (I.act(v)) return false;
    if (copied.count(v.v)) return true;
    const OpId d = I.def(v);
    if (depth > 8 || !d.valid() || I.op_region[d.v] != body || len(m, v) != 1)
      return false;
    const Op op = m.op(d);
    const bool safe =
        (!(op.flags & kMayThrow) && !calls_checked_math(op)) ||
        (op.kind == OpKind::Extract && op.n_in >= 2 &&
         const_flat_index(m, I, op, 1, op.n_in - 1, m.type(m.in(op, 0))) >= 0);
    if (op.n_out != 1 || op.n_regions != 0 || !safe || !pure_kind(m, op) ||
        op.kind == OpKind::CallKernel)
      return false;
    for (int k = 0; k < op.n_in; ++k)
      if (!can_outside(m.in(op, k), depth + 1)) return false;
    return true;
  };
  std::function<ValueId(ValueId, int)> outside = [&](ValueId v,
                                                     int depth) -> ValueId {
    if (invariant(v)) return v;
    const auto it = copied.find(v.v);
    if (it != copied.end()) return it->second;
    const OpId d = I.def(v);
    const Op op = m.op(d);
    vector<ValueId> ins;
    ins.reserve((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k)
      ins.push_back(outside(m.in(op, k), depth + 1));
    const ValueId y = add_value(m, m.type(v));
    before.push_back(add_op(m, op.kind, op.sub, ins, {y}, op.aux, op.law,
                            (uint8_t)(op.flags & ~kMayThrow)));
    copied[v.v] = y;
    return y;
  };
  // Default mode: spread an active invariant scalar (or constant-index Extract
  // of an invariant container) into a length-(T*L) OP_GATHER variant-2 kernel
  // (idata = {flat_idx, T, L, flags}, flags = grouped | (pairwise << 1)) so
  // reverse AD accumulates in descending trip order, matching per-trip sum
  // boundaries when Extract is loop-local (grouped == 1) and add_sum pairwise
  // reduction for OP_ADD/OP_SUB/OP_MUL kernels (pairwise == 1).
  using CellKey = std::pair<uint32_t, int64_t>;  // (base_root, flat_idx)
  std::set<CellKey> claimed_cells;
  struct ActiveScalar {
    bool is_spread = false;
    ValueId base;
    int64_t flat_idx = 0;
    bool grouped = false;
    KernelSite site;
  };
  const auto check_active_scalar = [&](OpId use_oi, int use_k, ValueId u,
                                       ActiveScalar* out) -> bool {
    ValueId base;
    int64_t flat_idx = 0;
    OpId extract_op;
    if (invariant(u)) {
      base = u;
      flat_idx = 0;
    } else {
      const OpId d = I.def(u);
      if (!d.valid() || I.op_region[d.v] != body) return false;
      const Op dop = m.op(d);
      if (dop.kind != OpKind::Extract || dop.n_in < 2 || dop.n_out != 1)
        return false;
      const ValueId src = m.in(dop, 0);
      if (!invariant(src) || !f64(m, src) ||
          m.type(src).size_class != SizeClass::Static)
        return false;
      const int64_t fi =
          const_flat_index(m, I, dop, 1, dop.n_in - 1, m.type(src));
      if (fi < 0) return false;
      base = src;
      flat_idx = fi;
      extract_op = d;
    }
    // Compensation safety guard in Default mode: if ReverseAd would fold
    // `base`'s adjoint cell with compensated accumulation (enclosing loop,
    // kRequiresCompensatedAdjoint on any Copy/Insert alias, or
    // T >= kFoldMinTerms * len(base)), keep the scalar in the loop so plain
    // accumulation in OP_GATHER variant 2 never diverges from a compensated
    // fold.
    const bool req_comp =
        fn_role != FunctionRole::Callback &&
        (alias.requires_compensated(u) || alias.requires_compensated(base));
    if (in_enclosing_loop || req_comp ||
        folds_compensated(fn_role, T, len(m, base), /*in_loop=*/false))
      return false;
    const uint32_t base_root = alias.find(base);
    if (claimed_cells.count({base_root, flat_idx})) return false;
    // Single-use-in-loop guard: u's entire Copy/Insert alias class must be
    // read only at (use_oi, use_k) inside `body` (including nested regions),
    // so hoisting cannot change cross-trip interleaving of adjoints.
    int u_body_uses = 0;
    for (const auto& usr : alias.uses_of(u)) {
      if (!I.within(I.op_region[usr.first.v], body)) continue;
      if (usr.first != use_oi || usr.second != use_k) return false;
      ++u_body_uses;
    }
    if (u_body_uses != 1) return false;
    // If u is an Extract(base, flat_idx) inside `body`, verify no other op in
    // `body` (including nested regions) reads `base`'s alias class at the same
    // or unknown index.
    if (extract_op.valid()) {
      for (const auto& usr : alias.uses_of_root(base_root)) {
        if (!I.within(I.op_region[usr.first.v], body)) continue;
        if (usr.first == extract_op && usr.second == 0) continue;
        const Op uop = m.op(usr.first);
        if (uop.kind == OpKind::Extract && usr.second == 0 && uop.n_in >= 2) {
          const int64_t fi2 = const_flat_index(m, I, uop, 1, uop.n_in - 1,
                                               m.type(m.in(uop, 0)));
          if (fi2 >= 0 && fi2 != flat_idx) continue;
        }
        return false;
      }
    }
    out->is_spread = true;
    out->base = base;
    out->flat_idx = flat_idx;
    out->grouped = extract_op.valid();
    return true;
  };
  const auto emit_spread = [&](ActiveScalar& as, int64_t L) -> ValueId {
    const int64_t total_len = T * L;
    Type gt = Type::vec((int32_t)total_len);
    gt.flags = (uint8_t)(m.type(as.base).flags & kStaticVar);
    const ValueId g = add_value(m, gt);
    m.sites.push_back(std::move(as.site));
    before.push_back(add_op(m, OpKind::CallKernel,
                            (uint16_t)KernelCall::Forward, {as.base}, {g},
                            (uint32_t)m.sites.size() - 1));
    claimed_cells.insert({alias.find(as.base), as.flat_idx});
    return g;
  };
  struct Slice {
    ValueId x;                // the invariant vector (may be updated by whole)
    int64_t s0 = 0;           // where the first trip's slice starts
    ValueId start;            // the trip's start expression in the body
    bool zero_based = false;  // true iff start == (iv - lo) * L
    bool hoisted = false;     // true iff x was created by hoisting in this loop
    OpId slice_op;            // original Gather(kGatherRun) for external slices
    uint32_t orig_x_root = 0;  // alias.find(original x) for external slices
    int64_t orig_s0 = 0;       // original s0 before whole() mutation
  };
  std::unordered_map<uint32_t, Slice> slices;
  std::unordered_map<uint32_t, OpId> replace;
  const auto check_active_slice = [&](OpId use_oi, ValueId u, const Slice& s,
                                      int64_t L) -> bool {
    if (s.hoisted) {
      // Freshly hoisted intermediate: disjoint across trips. Ensure no earlier
      // non-hoisted op (or nested-region op) in `body` reads u's alias class,
      // which would reverse contribution order when `use_oi` moves before the
      // loop.
      for (const auto& usr : alias.uses_of(u)) {
        if (!I.within(I.op_region[usr.first.v], body)) continue;
        if (usr.first == use_oi || replace.count(usr.first.v)) continue;
        if (I.op_region[usr.first.v] == body &&
            I.op_pos[usr.first.v] > I.op_pos[use_oi.v])
          continue;
        return false;
      }
      return true;
    }
    // External invariant active slice: require u's alias class to be consumed
    // only by `use_oi` inside `body`, and verify no other read of the source
    // alias class inside `body` (including nested regions) overlaps
    // [orig_s0, orig_s0 + T * L).
    for (const auto& usr : alias.uses_of(u)) {
      if (!I.within(I.op_region[usr.first.v], body)) continue;
      if (usr.first != use_oi) return false;
    }
    const int64_t lo_idx = s.orig_s0;
    const int64_t hi_idx = s.orig_s0 + T * L;
    for (const auto& usr : alias.uses_of_root(s.orig_x_root)) {
      if (!I.within(I.op_region[usr.first.v], body)) continue;
      if (usr.first == s.slice_op && usr.second == 0) continue;
      const Op uop = m.op(usr.first);
      if (uop.kind == OpKind::Extract && usr.second == 0 && uop.n_in >= 2) {
        const int64_t fi =
            const_flat_index(m, I, uop, 1, uop.n_in - 1, m.type(m.in(uop, 0)));
        if (fi >= 0 && (fi < lo_idx || fi >= hi_idx)) continue;
      } else if (uop.kind == OpKind::Gather && uop.law == kGatherRun &&
                 usr.second == 0 && uop.n_in == 2 && uop.n_out == 1 &&
                 I.op_region[usr.first.v] == body) {
        const int64_t L2 = len(m, m.out(uop, 0));
        Affine a2;
        if (L2 >= 1 && T <= INT32_MAX / L2 &&
            affine_of(m, I, m.in(uop, 1), &a2) && a2.iv == iv.v &&
            a2.coef == L2) {
          const int64_t s2_lo = L2 * lo + a2.off;
          const int64_t s2_hi = s2_lo + T * L2;
          if (s2_lo >= 0 && s2_hi <= len(m, m.in(uop, 0)) &&
              (s2_hi <= lo_idx || hi_idx <= s2_lo))
            continue;
        }
      }
      return false;
    }
    return true;
  };
  vector<OpId> body_prefix;
  std::unordered_map<int64_t, ValueId> trip_start_for_L;
  const auto get_trip_start = [&](int64_t L, const Slice& first) -> ValueId {
    if (first.zero_based) return first.start;
    auto it = trip_start_for_L.find(L);
    if (it != trip_start_for_L.end()) return it->second;
    const Type ti = Type::scalar(Elem::I32);
    ValueId idx = iv;
    if (lo != 0) {
      const double lo_d = (double)lo;
      const auto lo_c = new_const(m, ti, &lo_d);
      before.push_back(lo_c.first);
      const ValueId sub = add_value(m, ti);
      body_prefix.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                                   {iv, lo_c.second}, {sub}));
      idx = sub;
    }
    const double l_d = (double)L;
    const auto l_c = new_const(m, ti, &l_d);
    before.push_back(l_c.first);
    const ValueId st = add_value(m, ti);
    body_prefix.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                                 {idx, l_c.second}, {st}));
    trip_start_for_L[L] = st;
    return st;
  };
  // The whole vector of a slice: X itself, or its T * L elements from s0.
  const auto whole = [&](const Slice& s, int64_t L) {
    if (s.s0 == 0 && len(m, s.x) == T * L) return s.x;
    const double s0 = (double)s.s0;
    const auto c = new_const(m, Type::scalar(Elem::I32), &s0);
    before.push_back(c.first);
    Type t = Type::vec((int32_t)(T * L));
    t.flags = (uint8_t)(m.type(s.x).flags & kStaticVar);
    const ValueId w = add_value(m, t);
    before.push_back(add_op(m, OpKind::Gather, 0, {s.x, c.second}, {w}, 0,
                            kGatherRun, kMayThrow));
    return w;
  };
  int n = 0;
  const vector<OpId> body_ops = m.region(body).ops;
  for (OpId oi : body_ops) {
    const Op op = m.op(oi);
    if (op.n_out != 1 || op.n_regions != 0) continue;
    const ValueId y = m.out(op, 0);
    const int64_t L = len(m, y);
    if (L < 2 || T > INT32_MAX / L || m.type(y).rank != 1 || !f64(m, y) ||
        m.type(y).size_class != SizeClass::Static)
      continue;
    if (op.kind == OpKind::Gather && op.law == kGatherRun && op.n_in == 2) {
      const ValueId x = m.in(op, 0);
      Affine a;
      if (!invariant(x) || !f64(m, x) || m.type(x).rank != 1 ||
          m.type(x).size_class != SizeClass::Static ||
          !affine_of(m, I, m.in(op, 1), &a) || a.iv != iv.v || a.coef != L)
        continue;
      const int64_t s0 = L * lo + a.off;
      if (s0 < 0 || s0 + T * L > len(m, x)) continue;
      slices[y.v] = Slice{
          x, s0, m.in(op, 1), s0 == 0, /*hoisted=*/false, oi, alias.find(x),
          s0};
      continue;
    }
    bool kernel = false;
    bool kernel_binary = false;
    if (op.kind == OpKind::CallKernel) {
      const KernelSite& s = m.sites[op.aux];
      if ((KernelCall)op.sub != KernelCall::Forward || s.udata || s.stateful ||
          s.dyn_lengths != 0 || s.may_throw || !s.idata.empty())
        continue;
      if (op.n_in == 2 && s.variant == 0 &&
          (s.opcode == OP_ADD || s.opcode == OP_SUB || s.opcode == OP_MUL ||
           s.opcode == OP_DIV)) {
        kernel = true;
        kernel_binary = true;
      } else if (op.n_in == 1 && is_hoistable_unary_kernel(s, L)) {
        kernel = true;
      } else {
        continue;
      }
    } else if (op.kind == OpKind::Binary) {
      const BinaryOp b = (BinaryOp)op.sub;
      if (b >= BinaryOp::IAdd && b <= BinaryOp::TripCount) continue;
    } else if (op.kind == OpKind::Unary) {
      const UnaryOp u = (UnaryOp)op.sub;
      if (u == UnaryOp::INeg || u == UnaryOp::Not || u == UnaryOp::IAbs)
        continue;
    } else if (op.kind != OpKind::Ternary) {
      continue;
    }
    const bool checked =
        calls_checked_math(op) &&
        !(op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::InvLogit);
    if ((op.flags & (kMayThrow | kEffect)) || checked) continue;
    const bool scalars_ok = kernel_binary || op.kind == OpKind::Binary ||
                            op.kind == OpKind::Ternary;
    const Slice* first = nullptr;
    bool ok = true;
    for (int k = 0; ok && k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      const auto it = slices.find(u.v);
      if (it != slices.end() && len(m, u) == L) {
        if (!first) first = &it->second;
        continue;
      }
      ok = scalars_ok && len(m, u) == 1 && f64(m, u);
    }
    if (!ok || !first) continue;
    // Phase 1: validate every slice and scalar operand and check kernel
    // rebinding before mutating Module.
    vector<ActiveScalar> active_scalars((size_t)op.n_in);
    std::set<CellKey> new_cells;
    const int64_t total_len = T * L;
    for (int k = 0; ok && k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      const auto sit = slices.find(u.v);
      if (sit != slices.end() && len(m, u) == L) {
        if (I.act(u)) ok = check_active_slice(oi, u, sit->second, L);
        continue;
      }
      if (!I.act(u)) {
        ok = can_outside(u, 0);
      } else {
        // OP_DIV vector/vector uses div_partials when operand 1 is active,
        // which differs from scalar-divisor / scalar-numerator formulas in
        // div_bwd. In Default mode, only allow spreading an active scalar
        // numerator (k == 0) when the divisor (operand 1) is inactive.
        if (kernel_binary && m.sites[op.aux].opcode == OP_DIV &&
            (k != 0 || I.act(m.in(op, 1)))) {
          ok = false;
          break;
        }
        ok = check_active_scalar(oi, k, u, &active_scalars[(size_t)k]);
        if (ok) {
          auto& as = active_scalars[(size_t)k];
          const CellKey ck{alias.find(as.base), as.flat_idx};
          if (!new_cells.insert(ck).second) {
            ok = false;
            break;
          }
          const bool pairwise =
              kernel_binary && m.sites[op.aux].opcode != OP_DIV;
          const int32_t spread_flags =
              (as.grouped ? 1 : 0) | (pairwise ? 2 : 0);
          const int64_t base_len = len(m, as.base);
          if (as.flat_idx < 0 || as.flat_idx >= base_len ||
              as.flat_idx > INT32_MAX || !fits_i32(base_len) || T > INT32_MAX ||
              L > INT32_MAX ||
              !bind_kernel_site(
                  OP_GATHER, /*variant=*/2, {base_len}, total_len,
                  {(int32_t)as.flat_idx, (int32_t)T, (int32_t)L, spread_flags},
                  nullptr, &as.site)) {
            ok = false;
            break;
          }
          as.site.adjoint_mask = 0x1;
          as.site.may_throw = false;
        }
      }
    }
    if (!ok) continue;
    vector<int64_t> lens;
    lens.reserve((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      const auto it = slices.find(u.v);
      if ((it != slices.end() && len(m, u) == L) ||
          active_scalars[(size_t)k].is_spread)
        lens.push_back(total_len);
      else
        lens.push_back(1);
    }
    KernelSite ns;
    if (kernel) {
      const KernelSite& old_s = m.sites[op.aux];
      if (!rebind(old_s, old_s.opcode, old_s.variant, lens, total_len, &ns))
        continue;
    }
    // Phase 2: commit — guaranteed to succeed.
    vector<ValueId> scalar((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      if (slices.count(u.v) && len(m, u) == L) continue;
      if (active_scalars[(size_t)k].is_spread) {
        scalar[(size_t)k] = emit_spread(active_scalars[(size_t)k], L);
      } else {
        scalar[(size_t)k] = outside(u, 0);
      }
    }
    vector<ValueId> ins;
    ins.reserve((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      const auto it = slices.find(u.v);
      ValueId v = scalar[(size_t)k].valid() ? scalar[(size_t)k] : u;
      if (it != slices.end() && len(m, u) == L) {
        if (it->second.s0 != 0 || len(m, it->second.x) != T * L) {
          it->second.x = whole(it->second, L);
          it->second.s0 = 0;
        }
        v = it->second.x;
      }
      ins.push_back(v);
    }
    Type ht = Type::vec((int32_t)(T * L));
    ht.flags = (uint8_t)(m.type(y).flags & kStaticVar);
    if (kernel) {
      const ValueId h = add_value(m, ht);
      m.sites.push_back(std::move(ns));
      before.push_back(add_op(m, OpKind::CallKernel, op.sub, ins, {h},
                              (uint32_t)m.sites.size() - 1, op.law, op.flags));
      const ValueId start = get_trip_start(L, *first);
      replace[oi.v] =
          add_op(m, OpKind::Gather, 0, {h, start}, {y}, 0, kGatherRun);
      slices[y.v] = Slice{h, 0, start, true, /*hoisted=*/true};
    } else {
      const ValueId h = add_value(m, ht);
      before.push_back(
          add_op(m, op.kind, op.sub, ins, {h}, op.aux, op.law, op.flags));
      const ValueId start = get_trip_start(L, *first);
      replace[oi.v] =
          add_op(m, OpKind::Gather, 0, {h, start}, {y}, 0, kGatherRun);
      slices[y.v] = Slice{h, 0, start, true, /*hoisted=*/true};
    }
    ++n;
  }
  if (!n) return 0;
  vector<OpId>& bops = m.region(body).ops;
  for (OpId& oi : bops) {
    const auto it = replace.find(oi.v);
    if (it != replace.end()) oi = it->second;
  }
  if (!body_prefix.empty())
    bops.insert(bops.begin(), body_prefix.begin(), body_prefix.end());
  vector<OpId>& pops = m.region(I.op_region[for_oi.v]).ops;
  pops.insert(pops.begin() + (ptrdiff_t)I.op_pos[for_oi.v], before.begin(),
              before.end());
  return n;
}

// A copy loop: a constant-bound For loop carrying one f64 container `x` that
// only computes data indices and moves elements from `x` and outside f64
// containers into `x`. Runs once at compile time with element markers via
// FoldEvaluator::set (without mutating `m`) to compute the final permutation,
// then replaces the loop by one Gather (or identity if trivial). Keeps the
// loop if it throws, exceeds the shared evaluation/table budget, or (in
// Default mode) if any active source element feeds two outputs.
int gather_copy_loop(Module& m, uint32_t fn_idx, OpId for_oi,
                     const PassOptions& opt, int64_t* rem_evals,
                     int64_t* rem_doubles) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/true);
  if (for_oi.v >= I.op_region.size() || !I.op_region[for_oi.v].valid())
    return 0;
  const Op fo = m.op(for_oi);
  int64_t lo = 0, hi = 0;
  if ((fo.law & kForReverse) || !for_bounds(m, I, fo, &lo, &hi) || hi < lo ||
      fo.n_regions != 1 || fo.n_out != 1 || fo.n_in != 3)
    return 0;
  const RegionId body = fo.region_id(0);
  const Region& R = m.region(body);
  if (R.args.size() != 2 || R.ops.empty()) return 0;
  const Op yi = m.op(R.ops.back());
  if (yi.kind != OpKind::Yield || yi.n_in != 1) return 0;
  const ValueId x = R.args[1], init = m.in(fo, 2), out = m.out(fo, 0);
  const Type xt = m.type(x);
  if (!f64(m, x) || xt.size_class != SizeClass::Static) return 0;
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }
  vector<uint8_t> is_data(m.types.size(), 0), moved(m.types.size(), 0);
  vector<OpId> data_defs;
  std::unordered_set<uint32_t> data_def_set;
  vector<ValueId> sources{init};
  std::unordered_set<uint32_t> source_set{init.v};
  is_data[R.args[0].v] = 1;
  moved[x.v] = 1;
  std::unordered_set<uint32_t> data_read, moved_read{init.v};
  const auto outside_data = [&](ValueId v) {
    const OpId d = I.def(v);
    if (!d.valid() || I.within(I.op_region[d.v], body)) return false;
    const Op op = m.op(d);
    return op.kind == OpKind::Const ||
           (op.kind == OpKind::Arg && data &&
            (int64_t)op.aux + len(m, v) <= data_size);
  };
  const auto data_value = [&](ValueId v) {
    if (is_data[v.v]) return true;
    if (!outside_data(v)) return false;
    data_read.insert(v.v);
    const OpId d = I.def(v);
    if (data_def_set.insert(d.v).second) data_defs.push_back(d);
    return true;
  };
  const auto moved_value = [&](ValueId v) {
    if (moved[v.v]) return true;
    const RegionId r = I.region_of(v);
    if (!r.valid() || I.within(r, body) || !f64(m, v) ||
        m.type(v).size_class != SizeClass::Static)
      return false;
    moved_read.insert(v.v);
    if (source_set.insert(v.v).second) sources.push_back(v);
    return true;
  };
  for (size_t p = 0; p + 1 < R.ops.size(); ++p) {
    const Op op = m.op(R.ops[p]);
    if (op.n_regions != 0 ||
        (op.kind != OpKind::CheckIndex && (op.flags & kEffect)))
      return 0;
    bool all_data = op.kind == OpKind::CheckIndex || pure_kind(m, op);
    for (int k = 0; all_data && k < op.n_in; ++k)
      all_data = data_value(m.in(op, k));
    if (all_data) {
      for (int j = 0; j < op.n_out; ++j) is_data[m.out(op, j).v] = 1;
      continue;
    }
    if (op.n_out != 1 || !f64(m, m.out(op, 0))) return 0;
    bool ok = true;
    switch (op.kind) {
      case OpKind::Extract:
      case OpKind::Gather:
      case OpKind::Reshape:
      case OpKind::Copy:
        ok = moved_value(m.in(op, 0));
        for (int k = 1; ok && k < op.n_in; ++k) ok = data_value(m.in(op, k));
        break;
      case OpKind::Insert:
        ok = op.n_in >= 3 && moved_value(m.in(op, 0)) &&
             moved_value(m.in(op, op.n_in - 1));
        for (int k = 1; ok && k + 1 < op.n_in; ++k)
          ok = data_value(m.in(op, k));
        break;
      case OpKind::Concat:
        for (int k = 0; ok && k < op.n_in; ++k) ok = moved_value(m.in(op, k));
        break;
      default:
        ok = false;
    }
    if (!ok) return 0;
    moved[m.out(op, 0).v] = 1;
  }
  if (!moved_value(m.in(yi, 0))) return 0;
  for (uint32_t v : moved_read)
    if (data_read.count(v)) return 0;
  int64_t total = 0;
  vector<int64_t> offset;
  for (ValueId s : sources) {
    offset.push_back(total);
    total += len(m, s);
  }
  vector<OpId> setup = data_defs;
  for (int k = 0; k < 2; ++k) {
    const OpId d = I.def(m.in(fo, k));
    if (d.valid() && data_def_set.insert(d.v).second) setup.push_back(d);
  }
  const int64_t setup_n = (int64_t)setup.size();
  const int64_t ops_per_trip = std::max<int64_t>(1, (int64_t)R.ops.size());
  if (total > (int64_t)INT32_MAX || (rem_doubles && total > *rem_doubles) ||
      (rem_evals && (*rem_evals <= setup_n ||
                     (hi - lo + 1) > (*rem_evals - setup_n) / ops_per_trip)))
    return 0;
  vector<double> codes;
  {
    vector<OpId> run = setup;
    run.push_back(for_oi);
    FoldEvaluator ev(m, data, run);
    for (OpId d : setup) {
      if (rem_evals) {
        if (*rem_evals <= 0) return 0;
        --*rem_evals;
      }
      if (!ev.run_one(d)) return 0;
    }
    for (size_t s = 0; s < sources.size(); ++s) {
      vector<double> v((size_t)len(m, sources[s]));
      for (size_t e = 0; e < v.size(); ++e)
        v[e] = (double)(offset[s] + (int64_t)e);
      ev.set(sources[s], v.data());
    }
    int64_t local_budget = rem_evals ? *rem_evals : (int64_t{1} << 24);
    const bool ok_run = ev.run_counted(for_oi, &local_budget);
    if (rem_evals) *rem_evals = local_budget;
    if (!ok_run) return 0;
    const double* p = ev.value(out);
    codes.assign(p, p + len(m, out));
  }
  const AliasClasses alias = build_alias_classes(m, fn_idx, I);
  vector<int32_t> idx;
  idx.reserve(codes.size());
  vector<uint8_t> used(sources.size(), 0);
  std::set<std::pair<uint32_t, int64_t>> seen_active_cells;
  for (double c : codes) {
    if (!(c >= 0 && c < (double)total) || c != std::trunc(c)) return 0;
    const int64_t e = (int64_t)c;
    size_t s = sources.size() - 1;
    while (offset[s] > e) --s;
    if (I.act(sources[s])) {
      const int64_t elem_off = e - offset[s];
      if (!seen_active_cells.insert({alias.find(sources[s]), elem_off}).second)
        return 0;
    }
    idx.push_back((int32_t)e);
    used[s] = 1;
  }
  vector<int64_t> shift(sources.size(), 0);
  int64_t at = 0;
  int used_parts = 0;
  for (size_t s = 0; s < sources.size(); ++s) {
    if (!used[s]) continue;
    shift[s] = at - offset[s];
    at += len(m, sources[s]);
    ++used_parts;
  }
  if (!used_parts) return 0;
  for (int32_t& e : idx) {
    size_t s = sources.size() - 1;
    while (offset[s] > e) --s;
    e = (int32_t)(e + shift[s]);
  }
  bool is_identity = (int64_t)idx.size() == at;
  for (size_t k = 0; is_identity && k < idx.size(); ++k)
    is_identity = idx[k] == (int32_t)k;
  if (!is_identity && rem_doubles && (int64_t)idx.size() > *rem_doubles)
    return 0;
  vector<OpId> ops;
  vector<ValueId> parts;
  for (size_t s = 0; s < sources.size(); ++s) {
    if (!used[s]) continue;
    ValueId v = sources[s];
    if (m.type(v).rank != 1) {
      Type ft = Type::vec((int32_t)len(m, v));
      ft.flags = (uint8_t)(m.type(v).flags & kStaticVar);
      const ValueId f = add_value(m, ft);
      ops.push_back(add_op(m, OpKind::Reshape, 0, {v}, {f}));
      v = f;
    }
    parts.push_back(v);
  }
  ValueId src = parts[0];
  if (parts.size() > 1) {
    uint8_t sv = 0;
    for (ValueId v : parts) sv |= (uint8_t)(m.type(v).flags & kStaticVar);
    Type ct = Type::vec((int32_t)at);
    ct.flags = sv;
    src = add_value(m, ct);
    ops.push_back(add_op(m, OpKind::Concat, 0, parts, {src}));
  }
  ValueId g;
  if (is_identity) {
    g = src;
  } else {
    if (rem_doubles) *rem_doubles -= (int64_t)idx.size();
    vector<double> fi(idx.begin(), idx.end());
    const auto ic =
        new_const(m, Type::vec((int32_t)idx.size(), Elem::I32), fi.data());
    ops.push_back(ic.first);
    Type gt = Type::vec((int32_t)idx.size());
    gt.flags = (uint8_t)((m.type(src).flags | xt.flags) & kStaticVar);
    g = add_value(m, gt);
    ops.push_back(add_op(m, OpKind::Gather, 0, {src, ic.second}, {g}));
  }
  if (!same_shape(m.type(g), m.type(out)) ||
      (m.type(g).flags & kStaticVar) != (m.type(out).flags & kStaticVar)) {
    Type rt = m.type(out);
    rt.flags = (uint8_t)((m.type(g).flags | xt.flags) & kStaticVar);
    const ValueId r = add_value(m, rt);
    ops.push_back(add_op(m, OpKind::Reshape, 0, {g}, {r}));
    g = r;
  }
  vector<OpId>& pops = m.region(I.op_region[for_oi.v]).ops;
  const size_t pos = I.op_pos[for_oi.v];
  pops.erase(pops.begin() + (ptrdiff_t)pos);
  pops.insert(pops.begin() + (ptrdiff_t)pos, ops.begin(), ops.end());
  Remap rm;
  rm.set(out, g);
  apply_remap(m, fn_idx, rm);
  return 1;
}

// Composes Gather(Gather(x, idx1), idx2) (looking through size-preserving
// Reshape/Copy) when both index operands are constant and in range. In Default
// mode with an active source `x`, requires both `idx1` and `idx2` to be
// injective, g1/g2 and hops to lie in the same region, and either:
//   (A) every intermediate value along the chain has sole use (placing the
//       fused Gather at g1's exact position so x_bar is accumulated at g1's
//       original reverse-mode point, and taking the identity shortcut only
//       when x itself has sole use); or
//   (B) x has sole use (g1 only) and one intermediate value fans out to
//       pairwise-disjoint same-region constant Gather/Extract consumers (so
//       each x_bar slot is written at most once).
// Collapses to kGatherRun when the composed indices are contiguous,
// eliminating intermediate transpose Gathers (e.g. dogs' row-major ->
// col-major -> row-slice round trip).
int fuse_const_gathers(Module& m, uint32_t fn_idx, int64_t* rem_doubles) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/true);
  const AliasClasses alias = build_alias_classes(m, fn_idx, I);
  const auto const_gather_indices = [&](const Op& g, int64_t src_len,
                                        vector<int32_t>* out) -> bool {
    if (g.kind != OpKind::Gather || g.n_in != 2 || g.n_out != 1) return false;
    const int64_t out_len = len(m, m.out(g, 0));
    if (out_len <= 0 || src_len <= 0) return false;
    const ValueId idx_v = m.in(g, 1);
    const OpId idx_def = I.def(idx_v);
    if (!idx_def.valid() || m.op(idx_def).kind != OpKind::Const) return false;
    const Op co = m.op(idx_def);
    if (g.law & kGatherRun) {
      if (len(m, idx_v) != 1 || co.aux >= m.pool.size()) return false;
      const double s = m.pool[co.aux];
      if (!std::isfinite(s) || std::trunc(s) != s || !narrow<int32_t>(s))
        return false;
      const int64_t s0 = (int64_t)s;
      if (s0 < 0 || out_len > src_len - s0) return false;
      out->resize((size_t)out_len);
      for (int64_t k = 0; k < out_len; ++k)
        (*out)[(size_t)k] = (int32_t)(s0 + k);
      return true;
    }
    if (len(m, idx_v) != out_len ||
        (int64_t)co.aux + out_len > (int64_t)m.pool.size())
      return false;
    out->resize((size_t)out_len);
    for (int64_t k = 0; k < out_len; ++k) {
      const double v = m.pool[co.aux + (size_t)k];
      if (!std::isfinite(v) || std::trunc(v) != v || !narrow<int32_t>(v) ||
          v < 0 || v >= (double)src_len)
        return false;
      (*out)[(size_t)k] = (int32_t)v;
    }
    return true;
  };
  const auto is_injective = [](const vector<int32_t>& idx) {
    if (idx.size() <= 1) return true;
    vector<int32_t> s = idx;
    std::sort(s.begin(), s.end());
    return std::adjacent_find(s.begin(), s.end()) == s.end();
  };
  vector<OpId> entry;
  std::unordered_map<uint32_t, vector<OpId>> repl;
  std::unordered_set<uint32_t> claimed_ops;
  Remap rm;
  int n = 0;
  for (OpId oi : I.ops) {
    if (claimed_ops.count(oi.v)) continue;
    const Op g2 = m.op(oi);
    if (g2.kind != OpKind::Gather || g2.n_in != 2 || g2.n_out != 1) continue;
    ValueId src2 = m.in(g2, 0);
    if (m.type(src2).size_class != SizeClass::Static) continue;
    vector<int32_t> idx2;
    if (!const_gather_indices(g2, len(m, src2), &idx2)) continue;
    // Look through size- and element-type-preserving Reshape / Copy to an
    // underlying Gather.
    ValueId cur = src2;
    vector<ValueId> chain_vals{src2};
    vector<OpId> hop_ops;
    for (int hop = 0; hop < 4; ++hop) {
      const OpId d = I.def(cur);
      if (!d.valid()) break;
      const Op op = m.op(d);
      if (op.kind == OpKind::Reshape || op.kind == OpKind::Copy) {
        if (op.n_in != 1 || op.n_out != 1) break;
        const ValueId next = m.in(op, 0);
        const Type tc = m.type(cur), tn = m.type(next);
        if (tc.size_class != SizeClass::Static ||
            tn.size_class != SizeClass::Static || tc.size() != tn.size() ||
            tc.elem != tn.elem)
          break;
        hop_ops.push_back(d);
        cur = next;
        chain_vals.push_back(cur);
        continue;
      }
      break;
    }
    const OpId g1_id = I.def(cur);
    if (!g1_id.valid() || m.op(g1_id).kind != OpKind::Gather) continue;
    if (claimed_ops.count(g1_id.v)) continue;
    bool hop_claimed = false;
    for (OpId h : hop_ops)
      if (claimed_ops.count(h.v)) hop_claimed = true;
    if (hop_claimed) continue;
    const Op g1 = m.op(g1_id);
    const ValueId x = m.in(g1, 0);
    const ValueId out = m.out(g2, 0);
    const Type ot = m.type(out);
    if (m.type(x).rank != 1 || m.type(x).size_class != SizeClass::Static ||
        m.type(x).elem != m.type(cur).elem || m.type(cur).elem != ot.elem)
      continue;
    const RegionId xr = I.region_of(x);
    if (!xr.valid() || !I.within(I.op_region[oi.v], xr)) continue;
    vector<int32_t> idx1;
    if (!const_gather_indices(g1, len(m, x), &idx1)) continue;
    bool bounds_ok = (int64_t)idx1.size() == len(m, cur);
    for (size_t k = 0; bounds_ok && k < idx2.size(); ++k)
      bounds_ok = idx2[k] >= 0 && (size_t)idx2[k] < idx1.size();
    if (!bounds_ok) continue;
    const bool active_default = I.act(x);
    bool place_at_g1 = false;
    if (active_default) {
      if (!is_injective(idx1) || !is_injective(idx2)) continue;
      if (I.op_region[g1_id.v] != I.op_region[oi.v]) continue;
      bool hops_same_region = true;
      for (OpId h : hop_ops)
        if (I.op_region[h.v] != I.op_region[oi.v]) hops_same_region = false;
      if (!hops_same_region) continue;
      // Proof A: sole-use intermediate alias classes -> place fused Gather at
      // g1's exact position (preserving x_bar accumulation order even if x has
      // other consumers).
      ValueId fan;
      uint32_t fan_root = UINT32_MAX;
      int multi_classes = 0;
      for (ValueId v : chain_vals) {
        const uint32_t vr = alias.find(v);
        if (alias.uses(v) != 1) {
          if (vr != fan_root) {
            fan = v;
            fan_root = vr;
            ++multi_classes;
          }
        }
      }
      if (multi_classes == 0) {
        place_at_g1 = true;
      } else if (multi_classes == 1 && alias.uses(x) == 1) {
        // Proof B: x's alias class has sole use (g1 only) and one intermediate
        // alias class `fan_root` fans out to pairwise-disjoint constant
        // Gather/Extract consumers in the same region -> each x_bar slot is
        // written at most once.
        bool disjoint_ok = !alias.is_result(fan);
        vector<uint8_t> touched((size_t)len(m, fan), 0);
        for (const auto& usr : alias.uses_of_root(fan_root)) {
          if (!disjoint_ok) break;
          const OpId uoi = usr.first;
          if (usr.second != 0 || I.op_region[uoi.v] != I.op_region[g1_id.v]) {
            disjoint_ok = false;
            break;
          }
          const Op uop = m.op(uoi);
          const ValueId u_in = m.in(uop, 0);
          if (len(m, u_in) != len(m, fan)) {
            disjoint_ok = false;
            break;
          }
          if (uop.kind == OpKind::Gather) {
            vector<int32_t> uidx;
            if (!const_gather_indices(uop, len(m, u_in), &uidx) ||
                !is_injective(uidx)) {
              disjoint_ok = false;
              break;
            }
            for (int32_t e : uidx) {
              if (e < 0 || (size_t)e >= touched.size() || touched[(size_t)e]) {
                disjoint_ok = false;
                break;
              }
              touched[(size_t)e] = 1;
            }
          } else if (uop.kind == OpKind::Extract && uop.n_in >= 2) {
            const int64_t fi =
                const_flat_index(m, I, uop, 1, uop.n_in - 1, m.type(u_in));
            if (fi < 0 || (size_t)fi >= touched.size() || touched[(size_t)fi]) {
              disjoint_ok = false;
              break;
            }
            touched[(size_t)fi] = 1;
          } else {
            disjoint_ok = false;
            break;
          }
        }
        if (!disjoint_ok) continue;
      } else {
        continue;
      }
    }
    vector<int32_t> comp(idx2.size());
    bool run = true;
    for (size_t k = 0; k < idx2.size(); ++k) {
      comp[k] = idx1[(size_t)idx2[k]];
      if (k > 0 && comp[k] != comp[k - 1] + 1) run = false;
    }
    vector<OpId> seq;
    const bool identity_ok =
        run && comp[0] == 0 && (int64_t)comp.size() == len(m, x) &&
        same_shape(m.type(x), ot) &&
        (m.type(x).flags & kStaticVar) == (ot.flags & kStaticVar) &&
        (!active_default || alias.uses(x) == 1);
    if (identity_ok) {
      repl[oi.v] = {};
      claimed_ops.insert(oi.v);
      if (place_at_g1) {
        repl[g1_id.v] = {};
        claimed_ops.insert(g1_id.v);
        for (OpId h : hop_ops) {
          repl[h.v] = {};
          claimed_ops.insert(h.v);
        }
      }
      rm.set(out, x);
      ++n;
      continue;
    }
    const int64_t need = run ? 1 : (int64_t)comp.size();
    if (rem_doubles && need > *rem_doubles) continue;
    if (rem_doubles) *rem_doubles -= need;
    const Type gt = ot.rank == 1 ? ot : [&] {
      Type t = Type::vec((int32_t)comp.size(), ot.elem);
      t.flags = (uint8_t)(ot.flags & kStaticVar);
      return t;
    }();
    const ValueId gv = ot.rank == 1 ? out : add_value(m, gt);
    if (run) {
      const double s0 = (double)comp[0];
      const auto sc = new_const(m, Type::scalar(Elem::I32), &s0);
      entry.push_back(sc.first);
      seq.push_back(
          add_op(m, OpKind::Gather, 0, {x, sc.second}, {gv}, 0, kGatherRun));
    } else {
      vector<double> fi(comp.begin(), comp.end());
      const auto ic =
          new_const(m, Type::vec((int32_t)comp.size(), Elem::I32), fi.data());
      entry.push_back(ic.first);
      seq.push_back(add_op(m, OpKind::Gather, 0, {x, ic.second}, {gv}));
    }
    if (gv != out) seq.push_back(add_op(m, OpKind::Reshape, 0, {gv}, {out}));
    if (place_at_g1) {
      repl[g1_id.v] = std::move(seq);
      repl[oi.v] = {};
      claimed_ops.insert(g1_id.v);
      claimed_ops.insert(oi.v);
      for (OpId h : hop_ops) {
        repl[h.v] = {};
        claimed_ops.insert(h.v);
      }
    } else {
      repl[oi.v] = std::move(seq);
      claimed_ops.insert(oi.v);
    }
    ++n;
  }
  if (!n) return 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    ops.reserve(m.region(r).ops.size());
    for (OpId oi : m.region(r).ops) {
      const auto it = repl.find(oi.v);
      if (it != repl.end())
        ops.insert(ops.end(), it->second.begin(), it->second.end());
      else
        ops.push_back(oi);
    }
    m.region(r).ops = std::move(ops);
  }
  if (!entry.empty()) {
    vector<OpId>& eops = m.region(m.functions[fn_idx].body).ops;
    eops.insert(eops.begin(), entry.begin(), entry.end());
  }
  if (!rm.empty()) apply_remap(m, fn_idx, rm);
  return n;
}

}  // namespace

int pass_loop_data_tables(Module& m, uint32_t fn_idx, const PassOptions& opt,
                          const LoopTableOptions& topt, PassStats* stats) {
  Recorder rec(m, fn_idx, opt, topt, stats);
  rec.record();
  const bool has_spec = rec.has_speculative();
  Module snap;
  PassStats snap_stats;
  if (has_spec) {
    snap = m;
    if (stats) snap_stats = *stats;
  }
  // Share one evaluation budget across all follow-on attempts (including a
  // retry after speculative rollback); table-double budget resets on rollback
  // since rolling back `m` discards the first attempt's tables.
  int64_t rem_evals = rec.remaining_evals();
  const auto run_post = [&](int total,
                            const vector<std::pair<size_t, OpId>>& spec_loops,
                            std::unordered_set<size_t>* failed_spec) -> int {
    if (total) {
      const int removed = dead_code(m, fn_idx);
      if (stats) stats->ops_removed += removed;
    }
    int64_t rem_doubles = rec.remaining_doubles();
    std::unordered_map<uint32_t, size_t> spec_by_op;
    for (const auto& kv : spec_loops) spec_by_op[kv.second.v] = kv.first;
    std::unordered_set<size_t> spec_helped;
    // Hoist per-trip vector ops over data tables and collapse copy loops to one
    // Gather (innermost loops first so nested loops can collapse bottom-up).
    vector<OpId> fors;
    walk_region(m, m.functions[fn_idx].body, [&](OpId oi, RegionId) {
      if (m.op(oi).kind == OpKind::For) fors.push_back(oi);
    });
    int slice_changes = 0;
    for (auto it = fors.rbegin(); it != fors.rend(); ++it) {
      const int h = hoist_trip_slices(m, fn_idx, *it);
      if (h) {
        dead_code(m, fn_idx);
        slice_changes += h;
      }
      const int g =
          gather_copy_loop(m, fn_idx, *it, opt, &rem_evals, &rem_doubles);
      if (g) slice_changes += g;
      if (h || g) {
        const auto sit = spec_by_op.find(it->v);
        if (sit != spec_by_op.end()) spec_helped.insert(sit->second);
      }
    }
    if (failed_spec) {
      for (const auto& kv : spec_loops)
        if (!spec_helped.count(kv.first)) failed_spec->insert(kv.first);
      if (!failed_spec->empty()) return 0;
    }
    if (slice_changes) {
      slice_changes += fuse_const_gathers(m, fn_idx, &rem_doubles);
      const int removed = dead_code(m, fn_idx);
      if (stats) stats->ops_removed += removed;
      total += slice_changes;
    }
    return total;
  };
  vector<std::pair<size_t, OpId>> spec_loops;
  int total = rec.apply(has_spec ? &spec_loops : nullptr);
  std::unordered_set<size_t> failed_spec;
  total = run_post(total, spec_loops, has_spec ? &failed_spec : nullptr);
  if (!failed_spec.empty()) {
    m = std::move(snap);
    if (stats) *stats = snap_stats;
    rec.drop_plans(failed_spec);
    total = rec.apply(nullptr);
    total = run_post(total, {}, nullptr);
  }
  return total;
}

namespace {

bool data_pure_subtree(const Module& m, const Op& op) {
  for (int k = 0; k < op.n_regions; ++k)
    for (OpId oi : m.region(op, k).ops) {
      const Op x = m.op(oi);
      if (x.kind == OpKind::Yield || x.kind == OpKind::CheckIndex) continue;
      if (is_control(x.kind)) {
        if (x.kind == OpKind::For && (x.law & (kForReverse | kLoopPushTrip)))
          return false;
        if (x.kind == OpKind::While && (x.law & kLoopPushTrip)) return false;
        if (x.kind == OpKind::If && (x.law & kIfPushBit)) return false;
        if (!data_pure_subtree(m, x)) return false;
        continue;
      }
      if (!pure_kind(m, x)) return false;
    }
  return true;
}

// Like data_pure_subtree, but also permits OpKind::Reject (throwing domain
// checks). Used for zero-table check-loop elimination and O(1) data reductions
// that are only rewritten when every trip succeeds without throwing.
bool data_check_only_subtree(const Module& m, const Op& op) {
  for (int k = 0; k < op.n_regions; ++k)
    for (OpId oi : m.region(op, k).ops) {
      const Op x = m.op(oi);
      if (x.kind == OpKind::Yield || x.kind == OpKind::CheckIndex ||
          x.kind == OpKind::Reject)
        continue;
      if (is_control(x.kind)) {
        if (x.kind == OpKind::For && (x.law & (kForReverse | kLoopPushTrip)))
          return false;
        if (x.kind == OpKind::While && (x.law & kLoopPushTrip)) return false;
        if (x.kind == OpKind::If && (x.law & kIfPushBit)) return false;
        if (!data_check_only_subtree(m, x)) return false;
        continue;
      }
      if (!pure_kind(m, x)) return false;
    }
  return true;
}

bool valid_const_elements(Elem elem, const double* data, int64_t n) {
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

bool all_slices_identical(const vector<double>& data, int64_t T,
                          int64_t elem_len) {
  if (T <= 1) return true;
  const double* base = data.data();
  for (int64_t t = 1; t < T; ++t) {
    const double* cur = base + t * elem_len;
    for (int64_t k = 0; k < elem_len; ++k)
      if (bits_of(base[k]) != bits_of(cur[k])) return false;
  }
  return true;
}

class LoopDataHoistAndSpec {
 public:
  static constexpr int64_t kMaxTuples = 4096;
  static constexpr int64_t kMax1DTuples = 65536;
  static constexpr int64_t kMaxZeroTableTrips = int64_t{1} << 20;
  static constexpr int kMaxLoopDepth = 8;
  static constexpr int64_t kMaxTableBytes = 65536;
  static constexpr int64_t kMax1DTableBytes = 65536 * (int64_t)sizeof(double);
  static constexpr int64_t kMaxTotalTableBytes = int64_t{4} << 20;
  static constexpr int64_t kMaxEvalOps = int64_t{8} << 20;
  static constexpr int64_t kMaxValueElems = 4096;

  LoopDataHoistAndSpec(Module& m, uint32_t fn_idx, const PassOptions& opt,
                       PassStats* stats, int64_t* total_table_bytes,
                       int64_t* total_eval_ops)
      : m_(m),
        fn_(fn_idx),
        stats_(stats),
        stage_(m, fn_idx),
        total_table_bytes_(total_table_bytes),
        eval_count_(total_eval_ops) {
    data_ = opt.data_ptr;
    data_size_ = opt.data_size;
    if (!data_ && !m.data_pool.empty()) {
      data_ = m.data_pool.data();
      data_size_ = (int64_t)m.data_pool.size();
    }
  }

  int run() {
    if (*eval_count_ >= kMaxEvalOps) return 0;
    const RegionId body = m_.functions[fn_].body;
    {
      const vector<OpId> top_ops = m_.region(body).ops;
      ev_ = std::make_unique<FoldEvaluator>(m_, data_, top_ops, eval_count_);
      Scope root;
      root.T = 1;
      root.tuples.push_back({});
      // Populate all 0-input Const and valid Data Arg ops across the function.
      walk_region(m_, body, [&](OpId oi, RegionId) {
        if (*eval_count_ >= kMaxEvalOps) return;
        const Op op = m_.op(oi);
        if (op.kind == OpKind::Const && op.n_out == 1) {
          const ValueId y = m_.out(op, 0);
          if (ev_->run_one(oi)) {
            ValEntry ve;
            ve.uniform = true;
            ve.elem_len = len(m_, y);
            ve.iv_deps = 0;
            ve.data = ev_->copy(y);
            root.local_vals.emplace(y.v, std::move(ve));
            is_const_val_.insert(y.v);
          }
        } else if (op.kind == OpKind::Arg && op.n_out == 1) {
          const ValueId y = m_.out(op, 0);
          if (data_ && (int64_t)op.aux + len(m_, y) <= data_size_ &&
              ev_->run_one(oi)) {
            ValEntry ve;
            ve.uniform = true;
            ve.elem_len = len(m_, y);
            ve.iv_deps = 0;
            ve.data = ev_->copy(y);
            root.local_vals.emplace(y.v, std::move(ve));
          }
        }
      });
      walk(body, root);
      ev_.reset();
    }
    if (uniform_op_folds_.empty() && use_const_repls_.empty() &&
        dead_checks_.empty() && table_cands_.empty())
      return 0;
    return apply_rewrites();
  }

 private:
  struct LoopFrame {
    OpId loop_op{};
    ValueId iv{};
    int64_t lo = 0;
    int64_t hi = 0;
    int64_t trip = 0;
  };

  struct ValEntry {
    bool uniform = false;
    int heavy_count = 0;
    int64_t elem_len = 0;
    uint64_t iv_deps = 0;
    int cone_cost = 0;
    vector<double> data;
  };

  struct Scope {
    const Scope* parent = nullptr;
    bool inherit_nonuniform = true;
    int64_t T = 1;
    vector<int32_t> parent_map;
    vector<LoopFrame> loops;
    vector<std::array<int64_t, kMaxLoopDepth>> tuples;
    mutable std::unordered_map<uint32_t, ValEntry> local_vals;
  };

  struct UseConstRepl {
    OpId user{};
    int operand_idx = 0;
    Type type{};
    vector<double> val;
  };

  struct TableCand {
    OpId oi{};
    ValueId y{};
    RegionId region{};
    vector<LoopFrame> deps;
    vector<double> table;
    int64_t entries = 0;
    int64_t elem_len = 0;
    int cone_cost = 0;
  };

  const ValEntry* lookup(ValueId v, const Scope& sc) const {
    auto it = sc.local_vals.find(v.v);
    if (it != sc.local_vals.end()) return &it->second;
    if (sc.parent == nullptr) return nullptr;
    const ValEntry* pv = lookup(v, *sc.parent);
    if (pv == nullptr) return nullptr;
    if (pv->uniform) return pv;
    if (!sc.inherit_nonuniform) return nullptr;
    // Project parent non-uniform entry along sc.parent_map.
    ValEntry proj;
    proj.heavy_count = pv->heavy_count;
    proj.elem_len = pv->elem_len;
    proj.iv_deps = pv->iv_deps;
    proj.cone_cost = pv->cone_cost;
    proj.data.resize((size_t)(sc.T * pv->elem_len));
    for (int64_t t = 0; t < sc.T; ++t) {
      const int32_t pt = sc.parent_map[(size_t)t];
      std::copy_n(pv->data.data() + (int64_t)pt * pv->elem_len, pv->elem_len,
                  proj.data.data() + t * pv->elem_len);
    }
    if (all_slices_identical(proj.data, sc.T, pv->elem_len)) {
      proj.uniform = true;
      proj.heavy_count = 0;
      proj.iv_deps = 0;
      proj.data.resize((size_t)pv->elem_len);
    }
    auto [ins_it, _] = sc.local_vals.emplace(v.v, std::move(proj));
    return &ins_it->second;
  }

  void set_ev_for_tuple(ValueId v, const ValEntry& ve, int64_t t) {
    if (ve.uniform)
      ev_->set(v, ve.data.data());
    else
      ev_->set(v, ve.data.data() + t * ve.elem_len);
  }

  bool can_replace_use_with_const(ValueId old_v, const ValEntry& ve) const {
    if (!ve.uniform || is_const_val_.count(old_v.v)) return false;
    const Type& t = m_.type(old_v);
    if (t.flags & kStaticVar) return false;
    if (t.size_class != SizeClass::Static || ve.elem_len <= 0 ||
        ve.elem_len > 64)
      return false;
    return valid_const_elements(t.elem, ve.data.data(), ve.elem_len);
  }

  void maybe_replace_uniform_operands(OpId oi, const Op& op, const Scope& sc,
                                      int first_operand = 0) {
    for (int k = first_operand; k < op.n_in; ++k) {
      const ValueId in_v = m_.in(op, k);
      const ValEntry* ve = lookup(in_v, sc);
      if (ve && can_replace_use_with_const(in_v, *ve)) {
        use_const_repls_.push_back({oi, k, m_.type(in_v), ve->data});
      }
    }
  }

  static bool is_heavy_data_op(const Op& op) {
    switch (op.kind) {
      case OpKind::Extract:
      case OpKind::Gather:
      case OpKind::Select:
      case OpKind::Unary:
      case OpKind::CallKernel:
      case OpKind::Reduce:
      case OpKind::For:
      case OpKind::If:
      case OpKind::While:
        return true;
      default:
        return false;
    }
  }

  void try_record_table_cand(OpId oi, const Op& op, RegionId r,
                             const ValEntry& ve, const Scope& sc) {
    if (ve.uniform || ve.iv_deps == 0 || op.n_out != 1) return;
    const ValueId y = m_.out(op, 0);
    const Type& yt = m_.type(y);
    if (yt.size_class != SizeClass::Static || ve.elem_len <= 0) return;
    // Never replace pure integer arithmetic or a single direct Extract(data,
    // affine_iv) with a duplicate constant table: require either an expensive
    // op (Unary/CallKernel/Reduce/For/If/While) or >= 2 heavy ops (e.g.
    // indirect Gather/Extract, Extract + Cmp/Select/Cast).
    const bool always_worth =
        op.kind == OpKind::CallKernel || op.kind == OpKind::Unary ||
        op.kind == OpKind::Reduce || op.kind == OpKind::For ||
        op.kind == OpKind::If || op.kind == OpKind::While;
    if (!always_worth && ve.heavy_count < 2) return;

    auto try_build = [&](uint64_t mask, TableCand* out) -> bool {
      vector<int> dims;
      for (size_t d = 0; d < sc.loops.size(); ++d) {
        if ((mask >> d) & 1ULL) {
          if (m_.type(sc.loops[d].iv).elem != Elem::I32) return false;
          if (sc.loops[d].trip <= 0) return false;
          dims.push_back((int)d);
        }
      }
      if (dims.empty()) return false;
      const int64_t max_tuples = dims.size() == 1 ? kMax1DTuples : kMaxTuples;
      const int64_t max_bytes =
          dims.size() == 1 ? kMax1DTableBytes : kMaxTableBytes;
      int64_t P = 1;
      for (int d : dims) {
        if (P > max_tuples / sc.loops[(size_t)d].trip) return false;
        P *= sc.loops[(size_t)d].trip;
      }
      if (P < 2 || P > max_tuples) return false;
      // Only table-ize if the replaced cone is strictly heavier than the
      // flat-index + lookup ops we would emit (except for expensive ops).
      const int idx_cost = (int)dims.size() * 2 + (ve.elem_len > 1 ? 1 : 0);
      if (!always_worth && ve.cone_cost <= idx_cost) return false;
      if (P > max_bytes / ((int64_t)sizeof(double) * ve.elem_len)) return false;
      const int64_t cand_bytes = P * ve.elem_len * (int64_t)sizeof(double);
      if (*total_table_bytes_ + reserved_table_bytes_ + cand_bytes >
          kMaxTotalTableBytes)
        return false;
      vector<double> tbl((size_t)(P * ve.elem_len), 0.0);
      vector<uint8_t> filled((size_t)P, 0);
      for (int64_t t = 0; t < sc.T; ++t) {
        int64_t slot = 0;
        for (int d : dims) {
          const int64_t off =
              sc.tuples[(size_t)t][(size_t)d] - sc.loops[(size_t)d].lo;
          if (off < 0 || off >= sc.loops[(size_t)d].trip) return false;
          slot = slot * sc.loops[(size_t)d].trip + off;
        }
        const double* src = ve.data.data() + t * ve.elem_len;
        if (!valid_const_elements(yt.elem, src, ve.elem_len)) return false;
        double* dst = tbl.data() + slot * ve.elem_len;
        if (filled[(size_t)slot]) {
          for (int64_t k = 0; k < ve.elem_len; ++k)
            if (bits_of(dst[k]) != bits_of(src[k])) return false;
        } else {
          std::copy_n(src, ve.elem_len, dst);
          filled[(size_t)slot] = 1;
        }
      }
      out->oi = oi;
      out->y = y;
      out->region = r;
      out->deps.clear();
      for (int d : dims) out->deps.push_back(sc.loops[(size_t)d]);
      out->table = std::move(tbl);
      out->entries = P;
      out->elem_len = ve.elem_len;
      out->cone_cost = ve.cone_cost;
      return true;
    };

    TableCand cand;
    if (try_build(ve.iv_deps, &cand)) {
      reserved_table_bytes_ +=
          (int64_t)cand.table.size() * (int64_t)sizeof(double);
      table_cands_.push_back(std::move(cand));
      return;
    }
    // Retry with all loops that actually vary across sc.tuples.
    uint64_t all_varying = 0;
    for (size_t d = 0; d < sc.loops.size(); ++d) {
      const int64_t v0 = sc.tuples[0][d];
      for (int64_t t = 1; t < sc.T; ++t) {
        if (sc.tuples[(size_t)t][d] != v0) {
          all_varying |= (1ULL << d);
          break;
        }
      }
    }
    if (all_varying != ve.iv_deps && try_build(all_varying, &cand)) {
      reserved_table_bytes_ +=
          (int64_t)cand.table.size() * (int64_t)sizeof(double);
      table_cands_.push_back(std::move(cand));
    }
  }

  void walk(RegionId r, Scope& sc) {
    if (sc.T <= 0 || *eval_count_ >= kMaxEvalOps) return;
    for (OpId oi : m_.region(r).ops) {
      if (*eval_count_ >= kMaxEvalOps) return;
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Yield || op.kind == OpKind::Const ||
          op.kind == OpKind::Arg)
        continue;
      walk_op(oi, op, r, sc);
    }
  }

  void walk_op(OpId oi, const Op& op, RegionId r, Scope& sc) {
    if (op.kind == OpKind::CheckIndex) {
      const ValueId in_v = m_.in(op, 0);
      const ValEntry* idx_v = lookup(in_v, sc);
      const double bound = (double)(int64_t)op.aux;
      if (idx_v) {
        bool all_ok = true;
        if (idx_v->uniform) {
          const double raw = idx_v->data[0];
          all_ok = (raw >= 1.0 && raw <= bound);
        } else {
          for (int64_t t = 0; t < sc.T; ++t) {
            const double raw = idx_v->data[(size_t)t];
            if (!(raw >= 1.0 && raw <= bound)) {
              all_ok = false;
              break;
            }
          }
        }
        if (all_ok) {
          if (op.n_out == 0) {
            dead_checks_.push_back(oi);
            return;
          }
          const ValueId out_v = m_.out(op, 0);
          sc.local_vals[out_v.v] = *idx_v;
          if (idx_v->uniform && valid_const_elements(m_.type(out_v).elem,
                                                     idx_v->data.data(), 1)) {
            uniform_op_folds_.emplace(oi.v,
                                      vector<vector<double>>{idx_v->data});
            return;
          }
          if (same_shape(m_.type(out_v), m_.type(in_v)) &&
              (m_.type(out_v).flags & kStaticVar) ==
                  (m_.type(in_v).flags & kStaticVar)) {
            check_remaps_.set(out_v, in_v);
            dead_checks_.push_back(oi);
            return;
          }
        }
      }
      maybe_replace_uniform_operands(oi, op, sc);
      return;
    }

    if (op.kind == OpKind::If) {
      walk_if(oi, op, sc);
      return;
    }

    if (op.kind == OpKind::For) {
      walk_for(oi, op, r, sc);
      return;
    }

    if (op.kind == OpKind::While) {
      walk_while(oi, op, sc);
      return;
    }

    // Non-control leaf op.
    if (!pure_kind(m_, op) || op.n_out == 0) {
      maybe_replace_uniform_operands(oi, op, sc);
      return;
    }
    bool all_known = true;
    bool all_uniform = true;
    int heavy = is_heavy_data_op(op) ? 1 : 0;
    uint64_t deps = 0;
    int max_in_cone = 0;
    int sum_in_cone = 0;
    vector<const ValEntry*> ins((size_t)op.n_in, nullptr);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId iv = m_.in(op, k);
      const ValEntry* ve = lookup(iv, sc);
      if (!ve) {
        all_known = false;
        break;
      }
      ins[(size_t)k] = ve;
      if (!ve->uniform) {
        all_uniform = false;
        heavy = std::min(100, heavy + ve->heavy_count);
        deps |= ve->iv_deps;
        sum_in_cone += ve->cone_cost;
        max_in_cone = std::max(max_in_cone, ve->cone_cost);
      }
    }
    if (!all_known) {
      maybe_replace_uniform_operands(oi, op, sc);
      return;
    }
    // Check stage and size bounds.
    int64_t total_out_len = 0;
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m_.out(op, j);
      if (stage_.of(y).kind == Stage::Gradient) {
        maybe_replace_uniform_operands(oi, op, sc);
        return;
      }
      const int64_t L = len(m_, y);
      if (L <= 0 || (!all_uniform && L > kMaxValueElems)) {
        maybe_replace_uniform_operands(oi, op, sc);
        return;
      }
      total_out_len += L;
    }

    if (all_uniform) {
      for (int k = 0; k < op.n_in; ++k)
        ev_->set(m_.in(op, k), ins[(size_t)k]->data.data());
      if (!ev_->run_one(oi)) {
        maybe_replace_uniform_operands(oi, op, sc);
        return;
      }
      vector<vector<double>> out_vals;
      bool valid_const = true;
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m_.out(op, j);
        vector<double> v = ev_->copy(y);
        if (!valid_const_elements(m_.type(y).elem, v.data(), (int64_t)v.size()))
          valid_const = false;
        ValEntry ve;
        ve.uniform = true;
        ve.elem_len = (int64_t)v.size();
        ve.iv_deps = 0;
        ve.cone_cost = 0;
        ve.data = v;
        sc.local_vals[y.v] = std::move(ve);
        out_vals.push_back(std::move(v));
      }
      if (valid_const) {
        uniform_op_folds_.emplace(oi.v, std::move(out_vals));
      }
      return;
    }

    // Non-uniform inputs across sc.T active tuples.
    if (sc.T * total_out_len > 65536 || *eval_count_ + sc.T > kMaxEvalOps) {
      maybe_replace_uniform_operands(oi, op, sc);
      return;
    }
    vector<vector<double>> out_bufs((size_t)op.n_out);
    for (int j = 0; j < op.n_out; ++j)
      out_bufs[(size_t)j].resize((size_t)(sc.T * len(m_, m_.out(op, j))));
    // Set uniform inputs once.
    for (int k = 0; k < op.n_in; ++k)
      if (ins[(size_t)k]->uniform)
        ev_->set(m_.in(op, k), ins[(size_t)k]->data.data());
    for (int64_t t = 0; t < sc.T; ++t) {
      for (int k = 0; k < op.n_in; ++k)
        if (!ins[(size_t)k]->uniform)
          set_ev_for_tuple(m_.in(op, k), *ins[(size_t)k], t);
      if (!ev_->run_one(oi)) {
        maybe_replace_uniform_operands(oi, op, sc);
        return;
      }
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m_.out(op, j);
        const int64_t L = len(m_, y);
        std::copy_n(ev_->value(y), L, out_bufs[(size_t)j].data() + t * L);
      }
    }

    bool all_outs_uniform = true;
    bool all_outs_valid_const = true;
    vector<vector<double>> uniform_vals((size_t)op.n_out);
    const int cone = std::min(100, std::max(max_in_cone, sum_in_cone) + 1);
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m_.out(op, j);
      const int64_t L = len(m_, y);
      ValEntry ve;
      ve.elem_len = L;
      if (all_slices_identical(out_bufs[(size_t)j], sc.T, L)) {
        ve.uniform = true;
        ve.iv_deps = 0;
        ve.cone_cost = 0;
        ve.data.assign(out_bufs[(size_t)j].begin(),
                       out_bufs[(size_t)j].begin() + L);
        if (!valid_const_elements(m_.type(y).elem, ve.data.data(), L))
          all_outs_valid_const = false;
        uniform_vals[(size_t)j] = ve.data;
      } else {
        all_outs_uniform = false;
        ve.uniform = false;
        ve.heavy_count = heavy;
        ve.iv_deps = deps;
        ve.cone_cost = cone;
        ve.data = std::move(out_bufs[(size_t)j]);
      }
      auto [it, _] = sc.local_vals.emplace(y.v, std::move(ve));
      if (!it->second.uniform && op.n_out == 1)
        try_record_table_cand(oi, op, r, it->second, sc);
    }
    if (all_outs_uniform && all_outs_valid_const) {
      uniform_op_folds_.emplace(oi.v, std::move(uniform_vals));
    } else if (!all_outs_uniform) {
      maybe_replace_uniform_operands(oi, op, sc);
    }
  }

  void walk_if(OpId oi, const Op& op, Scope& sc) {
    const ValueId cond = m_.in(op, 0);
    const ValEntry* cv = lookup(cond, sc);
    if (!cv) {
      // Stage::Gradient condition: walk both arms conservatively with same
      // active tuples, leaving outputs unknown.
      for (int arm = 0; arm < 2; ++arm) {
        Scope child;
        child.parent = &sc;
        child.inherit_nonuniform = true;
        child.T = sc.T;
        child.parent_map.resize((size_t)sc.T);
        for (int64_t t = 0; t < sc.T; ++t)
          child.parent_map[(size_t)t] = (int32_t)t;
        child.loops = sc.loops;
        child.tuples = sc.tuples;
        walk(op.region_id(arm), child);
      }
      return;
    }

    vector<int32_t> then_idx, else_idx;
    for (int64_t t = 0; t < sc.T; ++t) {
      const double c = cv->uniform ? cv->data[0] : cv->data[(size_t)t];
      if (c != 0.0)
        then_idx.push_back((int32_t)t);
      else
        else_idx.push_back((int32_t)t);
    }

    if (else_idx.empty() || then_idx.empty()) {
      const bool take_then = else_idx.empty();
      const double cval = take_then ? 1.0 : 0.0;
      if (!is_const_val_.count(cond.v)) {
        use_const_repls_.push_back({oi, 0, m_.type(cond), {cval}});
      }
      const RegionId live_r = op.region_id(take_then ? 0 : 1);
      Scope child;
      child.parent = &sc;
      child.inherit_nonuniform = true;
      child.T = sc.T;
      child.parent_map.resize((size_t)sc.T);
      for (int64_t t = 0; t < sc.T; ++t)
        child.parent_map[(size_t)t] = (int32_t)t;
      child.loops = sc.loops;
      child.tuples = sc.tuples;
      walk(live_r, child);
      const std::optional<Op> yop = yield_of(m_, m_.region(live_r));
      if (yop) {
        for (int j = 0; j < op.n_out; ++j) {
          const ValEntry* yv = lookup(m_.in(*yop, j), child);
          if (yv) sc.local_vals[m_.out(op, j).v] = *yv;
        }
      }
      return;
    }

    // Both arms are reachable on different subsets of active tuples.
    auto make_sub = [&](const vector<int32_t>& idx) {
      Scope child;
      child.parent = &sc;
      child.inherit_nonuniform = true;
      child.T = (int64_t)idx.size();
      child.parent_map = idx;
      child.loops = sc.loops;
      child.tuples.reserve(idx.size());
      for (int32_t pt : idx) child.tuples.push_back(sc.tuples[(size_t)pt]);
      return child;
    };
    Scope s_then = make_sub(then_idx);
    Scope s_else = make_sub(else_idx);
    walk(op.region_id(0), s_then);
    walk(op.region_id(1), s_else);

    const std::optional<Op> yt = yield_of(m_, m_.region(op.region_id(0)));
    const std::optional<Op> ye = yield_of(m_, m_.region(op.region_id(1)));
    if (!yt || !ye) return;
    bool all_outs_uniform = op.n_out > 0 && data_pure_subtree(m_, op);
    bool all_outs_valid = true;
    vector<vector<double>> uvals((size_t)op.n_out);
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId out_v = m_.out(op, j);
      const ValEntry* vt = lookup(m_.in(*yt, j), s_then);
      const ValEntry* ve = lookup(m_.in(*ye, j), s_else);
      const int64_t L = len(m_, out_v);
      if (!vt || !ve || L <= 0 || L > kMaxValueElems || sc.T * L > 65536) {
        all_outs_uniform = false;
        continue;
      }
      ValEntry merged;
      merged.elem_len = L;
      merged.iv_deps = cv->iv_deps | vt->iv_deps | ve->iv_deps;
      merged.cone_cost =
          std::min(100, std::max(vt->cone_cost, ve->cone_cost) + 1);
      merged.data.resize((size_t)(sc.T * L));
      for (size_t i = 0; i < then_idx.size(); ++i) {
        const double* src =
            vt->uniform ? vt->data.data() : vt->data.data() + (int64_t)i * L;
        std::copy_n(src, L, merged.data.data() + (int64_t)then_idx[i] * L);
      }
      for (size_t i = 0; i < else_idx.size(); ++i) {
        const double* src =
            ve->uniform ? ve->data.data() : ve->data.data() + (int64_t)i * L;
        std::copy_n(src, L, merged.data.data() + (int64_t)else_idx[i] * L);
      }
      if (all_slices_identical(merged.data, sc.T, L)) {
        merged.uniform = true;
        merged.iv_deps = 0;
        merged.cone_cost = 0;
        merged.data.resize((size_t)L);
        if (!valid_const_elements(m_.type(out_v).elem, merged.data.data(), L))
          all_outs_valid = false;
        uvals[(size_t)j] = merged.data;
      } else {
        all_outs_uniform = false;
      }
      sc.local_vals[out_v.v] = std::move(merged);
    }
    if (all_outs_uniform && all_outs_valid) {
      uniform_op_folds_.emplace(oi.v, std::move(uvals));
    }
  }

  void walk_for(OpId oi, const Op& op, RegionId r, Scope& sc) {
    if ((op.law & kForReverse) || op.n_regions != 1) return;

    // Subcase 1: Entire For loop is a pure Stage::Data (or data-only check)
    // subtree!
    if (data_check_only_subtree(m_, op)) {
      const vector<ValueId> reads = all_reads(m_, op);
      bool all_known = true;
      bool all_uniform = true;
      uint64_t deps = 0;
      vector<const ValEntry*> rvals;
      rvals.reserve(reads.size());
      for (ValueId rv : reads) {
        const ValEntry* ve = lookup(rv, sc);
        if (!ve) {
          all_known = false;
          break;
        }
        rvals.push_back(ve);
        if (!ve->uniform) {
          all_uniform = false;
          deps |= ve->iv_deps;
        }
      }
      int64_t sum_out = 0;
      bool all_scalar_outs = (op.n_out > 0);
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m_.out(op, j);
        if (stage_.of(y).kind == Stage::Gradient) all_known = false;
        const int64_t L = len(m_, y);
        if (L != 1) all_scalar_outs = false;
        sum_out += L;
      }
      // Zero-table check loops (n_out == 0) and O(1)-space scalar reductions
      // (uniform inputs, all carried outputs scalar) produce 0 bytes or 8 bytes
      // per output rather than an N-element table, so lift the 4096 trip cap.
      const bool o1_space = all_uniform && (op.n_out == 0 || all_scalar_outs);
      int64_t known_trip = -1;
      const ValEntry* lo_chk = lookup(m_.in(op, 0), sc);
      const ValEntry* hi_chk = lookup(m_.in(op, 1), sc);
      if (lo_chk && hi_chk && lo_chk->uniform && hi_chk->uniform &&
          std::isfinite(lo_chk->data[0]) && std::isfinite(hi_chk->data[0]) &&
          std::trunc(lo_chk->data[0]) == lo_chk->data[0] &&
          std::trunc(hi_chk->data[0]) == hi_chk->data[0]) {
        known_trip = std::max<int64_t>(
            0, (int64_t)hi_chk->data[0] - (int64_t)lo_chk->data[0] + 1);
      }
      const bool trip_within_cap =
          known_trip < 0 ||
          known_trip <= (o1_space ? kMaxZeroTableTrips : kMax1DTuples);
      if (all_known && trip_within_cap &&
          (all_uniform || sc.T * sum_out <= 65536)) {
        const int64_t n_eval = all_uniform ? 1 : sc.T;
        vector<vector<double>> out_bufs((size_t)op.n_out);
        for (int j = 0; j < op.n_out; ++j)
          out_bufs[(size_t)j].resize((size_t)(n_eval * len(m_, m_.out(op, j))));
        bool ok = true;
        int64_t budget =
            o1_space
                ? std::max<int64_t>(0, kMaxEvalOps - *eval_count_)
                : std::min<int64_t>(
                      std::max<int64_t>(0, kMaxEvalOps - *eval_count_), 65536);
        for (int64_t t = 0; t < n_eval && ok; ++t) {
          for (size_t k = 0; k < reads.size(); ++k)
            set_ev_for_tuple(reads[k], *rvals[k], t);
          if (!ev_->run_counted(oi, &budget)) {
            ok = false;
            break;
          }
          for (int j = 0; j < op.n_out; ++j) {
            const ValueId y = m_.out(op, j);
            const int64_t L = len(m_, y);
            std::copy_n(ev_->value(y), L, out_bufs[(size_t)j].data() + t * L);
          }
        }
        if (ok) {
          if (op.n_out == 0) {
            // Every trip of this pure data check loop passed without throwing:
            // delete the entire loop (0 bytes of table memory).
            dead_checks_.push_back(oi);
            return;
          }
          bool all_u = true;
          bool all_valid = true;
          vector<vector<double>> uvals((size_t)op.n_out);
          for (int j = 0; j < op.n_out; ++j) {
            const ValueId y = m_.out(op, j);
            const int64_t L = len(m_, y);
            ValEntry ve;
            ve.elem_len = L;
            if (all_slices_identical(out_bufs[(size_t)j], n_eval, L)) {
              ve.uniform = true;
              ve.iv_deps = 0;
              ve.cone_cost = 0;
              ve.data.assign(out_bufs[(size_t)j].begin(),
                             out_bufs[(size_t)j].begin() + L);
              if (!valid_const_elements(m_.type(y).elem, ve.data.data(), L))
                all_valid = false;
              uvals[(size_t)j] = ve.data;
            } else {
              all_u = false;
              ve.uniform = false;
              ve.heavy_count = 2;
              ve.iv_deps = deps;
              ve.cone_cost = 10;
              ve.data = std::move(out_bufs[(size_t)j]);
            }
            auto [it, _] = sc.local_vals.emplace(y.v, std::move(ve));
            if (!it->second.uniform && op.n_out == 1)
              try_record_table_cand(oi, op, r, it->second, sc);
          }
          if (all_u && all_valid) {
            uniform_op_folds_.emplace(oi.v, std::move(uvals));
            return;
          }
          // Non-uniform pure Data loop: outputs are now known in `sc`;
          // still fall through to optimize inside if it stays.
        }
      }
    }

    // Subcase 2: Check whether loop bounds are uniform constants.
    const ValueId lo_v = m_.in(op, 0), hi_v = m_.in(op, 1);
    const ValEntry* lo_e = lookup(lo_v, sc);
    const ValEntry* hi_e = lookup(hi_v, sc);
    maybe_replace_uniform_operands(oi, op, sc);

    const RegionId body_r = op.region_id(0);
    const Region& body = m_.region(body_r);
    const std::optional<Op> yop = yield_of(m_, body);

    if (lo_e && hi_e && lo_e->uniform && hi_e->uniform &&
        std::isfinite(lo_e->data[0]) && std::isfinite(hi_e->data[0]) &&
        std::trunc(lo_e->data[0]) == lo_e->data[0] &&
        std::trunc(hi_e->data[0]) == hi_e->data[0]) {
      const int64_t lo = (int64_t)lo_e->data[0];
      const int64_t hi = (int64_t)hi_e->data[0];
      const int64_t trip = std::max<int64_t>(0, hi - lo + 1);
      if (trip == 0) {
        for (int j = 0; j < op.n_out; ++j) {
          const ValEntry* iv = lookup(m_.in(op, 2 + j), sc);
          if (iv) sc.local_vals[m_.out(op, j).v] = *iv;
        }
        return;
      }
      const int64_t max_t = sc.loops.empty() ? kMax1DTuples : kMaxTuples;
      if (sc.loops.size() < kMaxLoopDepth && trip <= max_t / sc.T) {
        const size_t d = sc.loops.size();
        Scope child;
        child.parent = &sc;
        child.inherit_nonuniform = true;
        child.T = sc.T * trip;
        child.loops = sc.loops;
        child.loops.push_back({oi, body.args[0], lo, hi, trip});
        child.parent_map.resize((size_t)child.T);
        child.tuples.resize((size_t)child.T);
        for (int64_t t = 0; t < sc.T; ++t) {
          for (int64_t k = 0; k < trip; ++k) {
            const int64_t idx = t * trip + k;
            child.parent_map[(size_t)idx] = (int32_t)t;
            child.tuples[(size_t)idx] = sc.tuples[(size_t)t];
            child.tuples[(size_t)idx][d] = lo + k;
          }
        }
        // Populate IV value.
        ValEntry iv_ve;
        iv_ve.elem_len = 1;
        if (trip == 1) {
          iv_ve.uniform = true;
          iv_ve.iv_deps = 0;
          iv_ve.data = {(double)lo};
        } else {
          iv_ve.uniform = false;
          iv_ve.iv_deps = 1ULL << d;
          iv_ve.cone_cost = 0;
          iv_ve.data.resize((size_t)child.T);
          for (int64_t idx = 0; idx < child.T; ++idx)
            iv_ve.data[(size_t)idx] = (double)child.tuples[(size_t)idx][d];
        }
        child.local_vals[body.args[0].v] = std::move(iv_ve);
        // Unchanged carried values keep their initial value inside the body.
        if (yop) {
          for (size_t k = 1; k < body.args.size(); ++k) {
            if (m_.in(*yop, (int)(k - 1)) == body.args[k]) {
              const ValEntry* init_e = lookup(m_.in(op, (int)(1 + k)), sc);
              if (init_e) {
                if (init_e->uniform) {
                  child.local_vals[body.args[k].v] = *init_e;
                } else {
                  const ValEntry* proj = lookup(m_.in(op, (int)(1 + k)), child);
                  if (proj) child.local_vals[body.args[k].v] = *proj;
                }
              }
            }
          }
        }
        walk(body_r, child);
        return;
      }
    }

    // Unexpanded loop: only uniform outer values remain valid inside.
    Scope child;
    child.parent = &sc;
    child.inherit_nonuniform = false;
    child.T = 1;
    child.tuples.push_back({});
    walk(body_r, child);
  }

  void walk_while(OpId oi, const Op& op, Scope& sc) {
    if (data_pure_subtree(m_, op)) {
      const vector<ValueId> reads = all_reads(m_, op);
      bool all_known = true;
      bool all_uniform = true;
      vector<const ValEntry*> rvals;
      for (ValueId rv : reads) {
        const ValEntry* ve = lookup(rv, sc);
        if (!ve) {
          all_known = false;
          break;
        }
        rvals.push_back(ve);
        if (!ve->uniform) all_uniform = false;
      }
      for (int j = 0; j < op.n_out; ++j)
        if (stage_.of(m_.out(op, j)).kind == Stage::Gradient) all_known = false;
      if (all_known && all_uniform) {
        for (size_t k = 0; k < reads.size(); ++k)
          ev_->set(reads[k], rvals[k]->data.data());
        int64_t budget = std::min<int64_t>(
            std::max<int64_t>(0, kMaxEvalOps - *eval_count_), 65536);
        if (ev_->run_counted(oi, &budget)) {
          vector<vector<double>> uvals;
          bool valid = true;
          for (int j = 0; j < op.n_out; ++j) {
            const ValueId y = m_.out(op, j);
            vector<double> v = ev_->copy(y);
            if (!valid_const_elements(m_.type(y).elem, v.data(),
                                      (int64_t)v.size()))
              valid = false;
            ValEntry ve;
            ve.uniform = true;
            ve.elem_len = (int64_t)v.size();
            ve.data = v;
            sc.local_vals[y.v] = std::move(ve);
            uvals.push_back(std::move(v));
          }
          if (valid) {
            uniform_op_folds_.emplace(oi.v, std::move(uvals));
            return;
          }
        }
      }
    }
    maybe_replace_uniform_operands(oi, op, sc);
    for (int k = 0; k < op.n_regions; ++k) {
      Scope child;
      child.parent = &sc;
      child.inherit_nonuniform = false;
      child.T = 1;
      child.tuples.push_back({});
      walk(op.region_id(k), child);
    }
  }

  int apply_rewrites() {
    const RegionId fn_body = m_.functions[fn_].body;
    vector<uint8_t> dropped(m_.num_ops(), 0);
    auto mark_dropped = [&](OpId root) {
      dropped[root.v] = 1;
      const Op rop = m_.op(root);
      for (int k = 0; k < rop.n_regions; ++k)
        walk_region(m_, rop.region_id(k),
                    [&](OpId inner, RegionId) { dropped[inner.v] = 1; });
    };
    for (OpId oi : dead_checks_) mark_dropped(oi);
    for (const auto& [oid, _] : uniform_op_folds_) mark_dropped(OpId{oid});

    // Index table candidates by op id.
    std::unordered_map<uint32_t, size_t> cand_of_op;
    for (size_t i = 0; i < table_cands_.size(); ++i) {
      if (!dropped[table_cands_[i].oi.v])
        cand_of_op.emplace(table_cands_[i].oi.v, i);
    }

    // Track operands replaced by use_const_repls so frontier analysis does not
    // treat them as reading their old value.
    std::map<std::pair<uint32_t, int>, size_t> use_repl_at;
    for (size_t i = 0; i < use_const_repls_.size(); ++i) {
      if (!dropped[use_const_repls_[i].user.v])
        use_repl_at[{use_const_repls_[i].user.v,
                     use_const_repls_[i].operand_idx}] = i;
    }

    // Reverse-order frontier selection: emit tables only for boundary sinks
    // actually read by surviving residual ops.
    vector<OpId> all_ops;
    walk_region(m_, fn_body, [&](OpId oi, RegionId) { all_ops.push_back(oi); });
    vector<uint8_t> need_val(m_.types.size(), 0);
    for (ValueId r : m_.functions[fn_].results) need_val[r.v] = 1;
    vector<uint8_t> emit_table(table_cands_.size(), 0);

    for (auto it = all_ops.rbegin(); it != all_ops.rend(); ++it) {
      const OpId oi = *it;
      if (dropped[oi.v]) continue;
      const Op op = m_.op(oi);
      auto cit = cand_of_op.find(oi.v);
      if (cit != cand_of_op.end()) {
        const TableCand& cand = table_cands_[cit->second];
        if (!need_val[cand.y.v]) continue;
        const int64_t bytes =
            (int64_t)cand.table.size() * (int64_t)sizeof(double);
        if (*total_table_bytes_ + bytes <= kMaxTotalTableBytes) {
          emit_table[cit->second] = 1;
          *total_table_bytes_ += bytes;
          continue;  // Inputs of oi are replaced by the table + loop IVs!
        }
      }
      for (int k = 0; k < op.n_in; ++k) {
        if (use_repl_at.count({oi.v, k})) continue;
        need_val[check_remaps_.get(m_.in(op, k)).v] = 1;
      }
    }

    int rewrites = 0;
    vector<OpId> entry_ops;

    // Deduplicated constant builder for entry_ops.
    std::map<vector<uint64_t>, ValueId> const_dedup;
    const auto make_entry_const = [&](Type t, const vector<double>& vals) {
      t.flags = (uint8_t)(t.flags & kStaticVar);
      if (!(t.flags & kStaticVar)) t.flags = kData;
      vector<uint64_t> key;
      key.reserve(8 + vals.size());
      key.push_back((uint64_t)t.elem | (uint64_t)t.rank << 8 |
                    (uint64_t)t.layout << 16 | (uint64_t)t.flags << 24 |
                    (uint64_t)t.size_class << 32);
      for (int k = 0; k < 4; ++k) key.push_back((uint64_t)t.dims[(size_t)k]);
      for (double x : vals) key.push_back(bits_of(x));
      auto it = const_dedup.find(key);
      if (it != const_dedup.end()) return it->second;
      const ValueId y = add_value(m_, t);
      entry_ops.push_back(const_op_for(m_, y, vals.data()));
      const_dedup.emplace(std::move(key), y);
      return y;
    };

    // 1. Apply use_const_repls on surviving ops.
    for (const auto& [key, idx] : use_repl_at) {
      const UseConstRepl& r = use_const_repls_[idx];
      const Op op = m_.op(r.user);
      const ValueId cv = make_entry_const(r.type, r.val);
      m_.operands[op.first_in + (uint32_t)r.operand_idx] = cv;
      ++rewrites;
    }

    // 2. Materialize uniform_op_folds as Const ops in entry_ops (reusing their
    // existing ValueIds so all uses automatically see them!).
    for (OpId oi : all_ops) {
      auto fit = uniform_op_folds_.find(oi.v);
      if (fit == uniform_op_folds_.end()) continue;
      const Op op = m_.op(oi);
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m_.out(op, j);
        entry_ops.push_back(const_op_for(m_, y, fit->second[(size_t)j].data()));
      }
      ++rewrites;
      if (stats_) ++stats_->data_folded;
    }

    // 3. Count dead checks removed.
    rewrites += (int)dead_checks_.size();
    if (stats_) stats_->ops_removed += (int)dead_checks_.size();

    // 4. Build table-replacement op sequences.
    std::unordered_map<uint32_t, vector<OpId>> replace_with;
    const Type ti = Type::scalar(Elem::I32);
    for (size_t i = 0; i < table_cands_.size(); ++i) {
      if (!emit_table[i]) continue;
      const TableCand& c = table_cands_[i];
      const Type yt = m_.type(c.y);
      Type tbl_t = Type::vec((int32_t)(c.entries * c.elem_len), yt.elem);
      tbl_t.flags = kData;
      const ValueId tbl_v = make_entry_const(tbl_t, c.table);

      vector<OpId> seq;
      ValueId flat_idx;
      for (size_t d = 0; d < c.deps.size(); ++d) {
        const LoopFrame& lf = c.deps[d];
        ValueId term = lf.iv;
        if (lf.lo != 0) {
          const ValueId lo_c = make_entry_const(ti, {(double)lf.lo});
          term = add_value(m_, ti);
          seq.push_back(add_op(m_, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                               {lf.iv, lo_c}, {term}));
        }
        if (d == 0) {
          flat_idx = term;
        } else {
          const ValueId trip_c = make_entry_const(ti, {(double)lf.trip});
          const ValueId prod = add_value(m_, ti);
          seq.push_back(add_op(m_, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                               {flat_idx, trip_c}, {prod}));
          const ValueId sum = add_value(m_, ti);
          seq.push_back(add_op(m_, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                               {prod, term}, {sum}));
          flat_idx = sum;
        }
      }
      if (c.elem_len == 1) {
        if (yt.rank == 0) {
          seq.push_back(
              add_op(m_, OpKind::Extract, 0, {tbl_v, flat_idx}, {c.y}));
        } else {
          Type st = Type::scalar(yt.elem);
          st.flags = (uint8_t)(yt.flags & kStaticVar);
          const ValueId sv = add_value(m_, st);
          seq.push_back(
              add_op(m_, OpKind::Extract, 0, {tbl_v, flat_idx}, {sv}));
          seq.push_back(add_op(m_, OpKind::Reshape, 0, {sv}, {c.y}));
        }
      } else {
        const ValueId w_c = make_entry_const(ti, {(double)c.elem_len});
        const ValueId start = add_value(m_, ti);
        seq.push_back(add_op(m_, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                             {flat_idx, w_c}, {start}));
        if (yt.rank == 1) {
          seq.push_back(add_op(m_, OpKind::Gather, 0, {tbl_v, start}, {c.y}, 0,
                               kGatherRun));
        } else {
          Type gt = Type::vec((int32_t)c.elem_len, yt.elem);
          gt.flags = (uint8_t)(yt.flags & kStaticVar);
          const ValueId gv = add_value(m_, gt);
          seq.push_back(add_op(m_, OpKind::Gather, 0, {tbl_v, start}, {gv}, 0,
                               kGatherRun));
          seq.push_back(add_op(m_, OpKind::Reshape, 0, {gv}, {c.y}));
        }
      }
      replace_with.emplace(c.oi.v, std::move(seq));
      ++rewrites;
    }

    if (rewrites == 0) return 0;

    // 5. Rewrite regions: drop folded/dead ops and splice table lookups.
    vector<RegionId> regions;
    walk_regions(m_, fn_body, [&](RegionId r) { regions.push_back(r); });
    for (RegionId r : regions) {
      vector<OpId> ops;
      ops.reserve(m_.region(r).ops.size());
      for (OpId oi : m_.region(r).ops) {
        if (dropped[oi.v]) continue;
        auto rit = replace_with.find(oi.v);
        if (rit != replace_with.end()) {
          ops.insert(ops.end(), rit->second.begin(), rit->second.end());
        } else {
          ops.push_back(oi);
        }
      }
      m_.region(r).ops = std::move(ops);
    }

    // 6. Prepend new Const ops to fn_body and apply CheckIndex pass-through
    // remaps.
    if (!entry_ops.empty()) {
      vector<OpId>& eops = m_.region(fn_body).ops;
      eops.insert(eops.begin(), entry_ops.begin(), entry_ops.end());
    }
    if (!check_remaps_.empty()) {
      apply_remap(m_, fn_, check_remaps_);
    }
    return rewrites;
  }

  Module& m_;
  uint32_t fn_;
  PassStats* stats_;
  StageMap stage_;
  const double* data_ = nullptr;
  int64_t data_size_ = 0;
  int64_t* total_table_bytes_ = nullptr;
  int64_t reserved_table_bytes_ = 0;
  int64_t* eval_count_ = nullptr;
  std::unique_ptr<FoldEvaluator> ev_;
  std::unordered_set<uint32_t> is_const_val_;
  std::unordered_map<uint32_t, vector<vector<double>>> uniform_op_folds_;
  vector<UseConstRepl> use_const_repls_;
  vector<OpId> dead_checks_;
  Remap check_remaps_;
  vector<TableCand> table_cands_;
};

}  // namespace

int pass_loop_data_hoist_and_spec(Module& m, uint32_t fn_idx,
                                  const PassOptions& opt, PassStats* stats,
                                  int64_t* total_table_bytes,
                                  int64_t* total_eval_ops) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;
  int64_t local_tbl_bytes = 0;
  int64_t local_eval_ops = 0;
  int64_t* tbl_bytes = total_table_bytes ? total_table_bytes : &local_tbl_bytes;
  int64_t* eval_ops = total_eval_ops ? total_eval_ops : &local_eval_ops;
  int total = 0;
  for (int round = 0; round < 2; ++round) {
    const int n =
        LoopDataHoistAndSpec(m, fn_idx, opt, stats, tbl_bytes, eval_ops).run();
    if (n == 0) break;
    total += n;
    pass_dce_and_cleanup(m, fn_idx, stats);
  }
  return total;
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

// Returns a finite upper bound on |v| whenever v is finite, or +Inf if
// unbounded. Used to prove that scaling v by `scale` cannot turn a finite
// per-trip value into +/-Inf (and thus cannot introduce Inf - Inf = NaN).
double max_abs_finite(const Module& m, const FnInfo& I, ValueId v,
                      int depth = 0) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  if (depth > 8) return kInf;
  double c = 0.0;
  if (const_scalar(m, I, v, &c)) return std::isfinite(c) ? std::abs(c) : kInf;
  const OpId d_id = I.def(v);
  if (!d_id.valid()) return kInf;
  const Op d = m.op(d_id);
  if (d.kind == OpKind::Unary && d.n_in == 1) {
    switch ((UnaryOp)d.sub) {
      case UnaryOp::Log:
      case UnaryOp::Log1p:
      case UnaryOp::Log1m:
      case UnaryOp::Logit:
        return 750.0;
      case UnaryOp::InvLogit:
      case UnaryOp::Sin:
      case UnaryOp::Cos:
      case UnaryOp::Tanh:
      case UnaryOp::Erf:
        return 1.0;
      case UnaryOp::Erfc:
      case UnaryOp::Atan:
      case UnaryOp::Asin:
      case UnaryOp::Acos:
        return 4.0;
      case UnaryOp::Sqrt: {
        const double b = max_abs_finite(m, I, m.in(d, 0), depth + 1);
        return std::isfinite(b) ? std::sqrt(b) : 1.4e154;
      }
      case UnaryOp::Neg:
      case UnaryOp::Fabs:
        return max_abs_finite(m, I, m.in(d, 0), depth + 1);
      case UnaryOp::Floor:
      case UnaryOp::Ceil:
      case UnaryOp::Trunc:
      case UnaryOp::Round: {
        const double b = max_abs_finite(m, I, m.in(d, 0), depth + 1);
        return std::isfinite(b) ? (b + 1.0) : kInf;
      }
      case UnaryOp::Lgamma: {
        const double b = max_abs_finite(m, I, m.in(d, 0), depth + 1);
        // For finite lgamma(x) with |x| <= b <= 1e80, |lgamma(x)| <=
        // b * ln(max(b, 1)) + 1000 <= b * 200 + 1000 (handles both x > 0 and
        // non-integer negative IEEE-754 doubles via reflection formula).
        return (std::isfinite(b) && b <= 1e80) ? (b * 200.0 + 1000.0) : kInf;
      }
      default:
        return kInf;
    }
  }
  if (d.kind == OpKind::Binary && d.n_in == 2) {
    const BinaryOp bop = (BinaryOp)d.sub;
    if (bop == BinaryOp::Add || bop == BinaryOp::Sub) {
      const double a = max_abs_finite(m, I, m.in(d, 0), depth + 1);
      const double b = max_abs_finite(m, I, m.in(d, 1), depth + 1);
      return (std::isfinite(a) && std::isfinite(b)) ? (a + b) : kInf;
    }
    if (bop == BinaryOp::Mul) {
      const double a = max_abs_finite(m, I, m.in(d, 0), depth + 1);
      const double b = max_abs_finite(m, I, m.in(d, 1), depth + 1);
      return (std::isfinite(a) && std::isfinite(b)) ? (a * b) : kInf;
    }
    if (bop == BinaryOp::Div) {
      double denom = 0.0;
      if (const_scalar(m, I, m.in(d, 1), &denom) && std::isfinite(denom) &&
          denom != 0.0) {
        const double a = max_abs_finite(m, I, m.in(d, 0), depth + 1);
        return std::isfinite(a) ? (a / std::abs(denom)) : kInf;
      }
    }
    return kInf;
  }
  if (d.kind == OpKind::Select && d.n_in == 3) {
    const double a = max_abs_finite(m, I, m.in(d, 1), depth + 1);
    const double b = max_abs_finite(m, I, m.in(d, 2), depth + 1);
    return (std::isfinite(a) && std::isfinite(b)) ? std::max(a, b) : kInf;
  }
  return kInf;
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
  const double bound = max_abs_finite(m, I, v);
  return std::isfinite(bound) && (bound * scale <= kMaxSafeScaledAbs);
}

int fold_loop_target_terms_once(Module& m, uint32_t fn_idx,
                                const PassOptions& opt, PassStats* stats,
                                int64_t* eval_ops) {
  static constexpr int64_t kMaxFoldTrips = int64_t{1} << 20;
  static constexpr int64_t kMaxTotalEvals = int64_t{8} << 20;
  static constexpr size_t kMaxFlattenLeaves = 64;
  static constexpr size_t kMaxTreeVisits = 256;

  if (*eval_ops >= kMaxTotalEvals) return 0;

  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }

  const FnInfo I = analyze(m, fn_idx);
  const StageMap stage(m, fn_idx);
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

  struct DataEvalSummary {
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

  vector<LoopPlan> plans;
  {
    std::unique_ptr<FoldEvaluator> ev;
    const auto ensure_ev = [&]() -> FoldEvaluator& {
      if (!ev) {
        const vector<OpId> top_ops = m.region(fn_body).ops;
        ev = std::make_unique<FoldEvaluator>(m, data, top_ops, eval_ops);
      }
      return *ev;
    };

    const auto eval_data_expr = [&](ValueId target, RegionId body_r, ValueId iv,
                                    int64_t lo, int64_t N) -> DataEvalSummary {
      static constexpr size_t kMaxSliceOps = 256;
      DataEvalSummary res;
      if (len(m, target) != 1 || stage.of(target).kind == Stage::Gradient)
        return res;
      // Check remaining eval_ops budget BEFORE collecting the backward slice.
      if (*eval_ops + N > kMaxTotalEvals) return res;
      // Iteratively collect topological backward slice of `target`, capped at
      // kMaxSliceOps to bound compile-time work on deep pure-data chains.
      vector<OpId> outer_ops;
      vector<OpId> inner_ops;
      std::unordered_set<uint32_t> visited;
      struct SliceFrame {
        ValueId v{};
        bool expanded = false;
      };
      static constexpr size_t kMaxSliceSteps = kMaxSliceOps * 4;
      size_t slice_steps = 0;
      vector<SliceFrame> work;
      work.push_back({target, false});
      while (!work.empty()) {
        if (++slice_steps > kMaxSliceSteps || work.size() > kMaxSliceOps)
          return res;
        const SliceFrame fr = work.back();
        work.pop_back();
        if (fr.expanded) {
          const OpId d_id = I.def(fr.v);
          const RegionId dr = I.region_of(fr.v);
          if (dr.valid() && I.within(dr, body_r))
            inner_ops.push_back(d_id);
          else
            outer_ops.push_back(d_id);
          continue;
        }
        if (!visited.insert(fr.v.v).second) continue;
        if (visited.size() > kMaxSliceOps) return res;
        const OpId d_id = I.def(fr.v);
        if (!d_id.valid()) {
          if (fr.v != iv) return res;
          continue;
        }
        const Op d = m.op(d_id);
        if (d.kind == OpKind::Arg) {
          if (!data || (int64_t)d.aux + len(m, fr.v) > data_size) return res;
          work.push_back({fr.v, true});
          continue;
        }
        if (d.kind == OpKind::Const) {
          work.push_back({fr.v, true});
          continue;
        }
        if (d.n_regions != 0 || !pure_kind(m, d) ||
            (d.flags & kMayThrow) != 0 ||
            stage.of(fr.v).kind == Stage::Gradient) {
          return res;
        }
        if (work.size() + 1 + (size_t)d.n_in > kMaxSliceOps) return res;
        work.push_back({fr.v, true});
        for (int k = d.n_in - 1; k >= 0; --k) {
          work.push_back({m.in(d, k), false});
        }
      }

      const int64_t est_evals =
          (int64_t)outer_ops.size() +
          N * std::max<int64_t>(1, (int64_t)inner_ops.size());
      if (*eval_ops + est_evals > kMaxTotalEvals) return res;

      FoldEvaluator& fe = ensure_ev();
      for (OpId oi : outer_ops) {
        if (!fe.run_one(oi)) return res;
      }

      // Debit trip-loop cost before running even when inner_ops is empty.
      if (inner_ops.empty()) *eval_ops += N;

      // Neumaier compensated sum across iv = lo..hi.
      double sum = 0.0;
      double comp = 0.0;
      double sum_abs = 0.0;
      for (int64_t t = 0; t < N; ++t) {
        const double iv_val = (double)(lo + t);
        fe.set(iv, &iv_val);
        for (OpId oi : inner_ops) {
          if (!fe.run_one(oi)) return res;
        }
        const double val = *fe.value(target);
        if (!std::isfinite(val)) {
          res.all_finite = false;
        } else {
          if (val == 0.0)
            res.any_zero = true;
          else
            res.all_zero = false;
          if (val > 0.0) res.any_pos = true;
          if (val < 0.0) res.any_neg = true;
          const double aval = std::abs(val);
          res.max_abs = std::max(res.max_abs, aval);
          sum_abs += aval;
          const double next = sum + val;
          if (std::abs(sum) >= aval)
            comp += (sum - next) + val;
          else
            comp += (val - next) + sum;
          sum = next;
        }
        if (val != 0.0) {
          ++res.true_count;
          if (t == 0) res.first_true = true;
        }
      }
      const double sum_hi = sum + comp;
      double sum_lo = 0.0;
      if (std::isfinite(sum_hi) && std::isfinite(sum) && std::isfinite(comp)) {
        sum_lo = (std::abs(sum) >= std::abs(comp)) ? ((sum - sum_hi) + comp)
                                                   : ((comp - sum_hi) + sum);
        if (!std::isfinite(sum_lo)) sum_lo = 0.0;
      }
      res.sum = sum_hi;
      res.comp = sum_lo;
      res.sum_abs = sum_abs;
      res.ok = true;
      return res;
    };

    for (OpId li : I.ops) {
      if (*eval_ops >= kMaxTotalEvals) break;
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
        if (*eval_ops >= kMaxTotalEvals) {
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
                    eval_data_expr(d_val, body_r, iv, lo, N);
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
                  eval_data_expr(cond, body_r, iv, lo, N);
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
            const DataEvalSummary ds = eval_data_expr(t, body_r, iv, lo, N);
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
  }  // FoldEvaluator destroyed here before mutating Module.

  if (plans.empty()) return 0;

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
                                     PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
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

}  // namespace

int pass_fold_loop_target_terms(Module& m, uint32_t fn_idx,
                                const PassOptions& opt, PassStats* stats,
                                int64_t* total_eval_ops) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;
  int64_t local_eval_ops = 0;
  int64_t* eval_ops = total_eval_ops ? total_eval_ops : &local_eval_ops;
  int total = 0;
  for (int round = 0; round < 2; ++round) {
    int n = fold_loop_target_terms_once(m, fn_idx, opt, stats, eval_ops);
    n += fold_carried_add_invariant_loops(m, fn_idx, stats);
    if (n == 0) break;
    total += n;
    pass_dce_and_cleanup(m, fn_idx, stats);
  }
  return total;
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
  auto is_fused_for = [&](OpId oi) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::For || (op.law & kForReverse)) return false;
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

  auto remat_alu_op = [&](const Op& op,
                          const std::unordered_map<uint32_t, ValueId>& outer) {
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

  using VMap = std::unordered_map<uint32_t, ValueId>;

  auto optimize_pair = [&](RegionId fwd_body, RegionId rev_body,
                           const VMap& outer_map) -> VMap {
    VMap child_map = outer_map;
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
    VMap avail = outer_map;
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
      auto prev_it = avail.find(fv.v);
      if (prev_it != avail.end() && prev_it->second != pv) {
        rm.set(pv, prev_it->second);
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

    // Export all values that now live in rev_body's scope to nested pairs.
    for (const auto& kv : avail) child_map[kv.first] = kv.second;
    return child_map;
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

        VMap prefix = outer_map;
        if (same) {
          for (ValueId a : m.region(fwd_r).args)
            if (!(a.v < aliased.size() && aliased[a.v])) prefix[a.v] = a;
        }

        // First recurse into any fused For loops in fwd_r (when same).
        if (same) {
          VMap cur = prefix;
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

        vector<std::pair<OpId, VMap>> fwd_loops;
        VMap cur = prefix;
        for (OpId oi : fops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::For && !(op.law & kForReverse) &&
              !is_fused_for(oi) && region_pushes_f64(op.region_id(0))) {
            fwd_loops.push_back({oi, cur});
          }
          if (same) {
            for (int k = 0; k < op.n_out; ++k) {
              const ValueId y = m.out(op, k);
              if (!(y.v < aliased.size() && aliased[y.v])) cur[y.v] = y;
            }
          }
        }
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
            const VMap child_map = optimize_pair(fb, rb, fwd_loops[i].second);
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
    Licm licm(m, fn_idx, opt);
    hoisted = licm.run();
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

void pass_dense_blas(Module& m, uint32_t fn_idx, PassStats* stats) {
#ifdef STANLI_ACCELERATE
  if (!accelerated_kernels_active()) return;
  const FnInfo I = analyze(m, fn_idx);
  int n = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::CallKernel ||
        (KernelCall)op.sub != KernelCall::Forward || op.n_in > 6 ||
        op.n_out < 1)
      continue;
    const KernelSite& site = m.sites[op.aux];
    stanli::Op g;
    g.opcode = site.opcode;
    g.variant = site.variant;
    g.n_in = op.n_in;
    for (int k = 0; k < op.n_in; ++k) g.in[k] = k;
    g.out = op.n_in;
    g.idata = site.idata.empty() ? nullptr : site.idata.data();
    g.n_idata = (int64_t)site.idata.size();
    g.udata = site.udata.get();
    vector<Slot> slots((size_t)op.n_in + 1);
    for (int k = 0; k < op.n_in; ++k)
      slots[(size_t)k].len = len(m, m.in(op, k));
    slots.back().len = len(m, m.out(op, 0));
    const uint16_t to = blas::accelerated_opcode(g, slots.data());
    if (to == site.opcode) continue;
    KernelSite s;
    if (!rebind(site, to, site.variant, operand_lengths(m, op),
                len(m, m.out(op, 0)), &s))
      continue;
    m.sites.push_back(std::move(s));
    m.set_op_aux(oi, (uint32_t)m.sites.size() - 1);
    ++n;
  }
  if (stats) stats->dense_blas_rewrites += n;
#else
  (void)m;
  (void)fn_idx;
  (void)stats;
#endif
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
// - a call that has a rows form (rows_site): cumsum and softmax of a row
//   lane, as one grouped call, and a categorical density of a lane outcome
//   and a row lane that only the TargetAdd reads, as one call of its rows
//   form, which adds the rows' terms in trip order before the target does;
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
int vectorize_loops(Module& m, uint32_t fn_idx, PassStats* stats) {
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
    if (escapes) continue;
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
      // Row lanes (see above), by the per-trip vector, and the rows calls
      // that only the TargetAdd reads, by the per-trip term.
      std::unordered_map<uint32_t, ValueId> rows, summed;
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
        KernelSite rs;
        if (op.kind == OpKind::CallKernel &&
            (KernelCall)op.sub == KernelCall::Forward &&
            !(op.flags & kEffect) &&
            rows_site(m.sites[op.aux], tile_len, &rs)) {
          const int64_t w = rs.in_len[(size_t)rs.n_in - 1] / tile_len;
          ValueId z, y;
          if (!row_operand(m.in(op, op.n_in - 1), w, &z) ||
              len(m, z) != tile_len * w)
            return 0;
          vector<ValueId> ins{z};
          const bool density = rs.out_len == 1;
          if (density) {
            // The outcomes, one per trip; the term goes only to the TargetAdd.
            if (I.n_uses(out0) != 1 || !operand(m.in(op, 0), &y, false))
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
          (density ? summed : rows)[out0.v] = re.call(
              op, std::move(rs), ins, density ? ot : row_type(m.type(z), w));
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
            if (op.flags & (kMayThrow | kEffect)) return 0;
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
            if ((op.flags & (kMayThrow | kEffect)) || len(m, out0) != 1 ||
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
            if (const auto st = summed.find(m.in(op, 0).v);
                st != summed.end()) {
              ++target_adds;
              emitted.push_back(add_op(m, OpKind::TargetAdd, 0, {st->second},
                                       {}, 0, 0, op.flags));
              break;
            }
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
              ((o0.flags & (kMayThrow | kEffect)) ||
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
    // kStripMineTile lanes inside an outer For loop (plus a static tail if
    // trip is not a multiple of kStripMineTile), keeping temporaries and
    // adjoints tile-sized so they fit in L2 cache and bound peak RSS.
    constexpr int64_t kStripMineTile = 4096;
    bool done = false;
    if (loop.n_out == 0 && trip >= 2 * kStripMineTile) {
      int64_t tile_n = kStripMineTile;
      int64_t q = trip / tile_n;
      int64_t r = trip % tile_n;
      if (r == 1) {
        --q;
        r += tile_n;
      }
      vector<OpId> pre_ops, loop_ops, tail_ops;
      vector<ValueId> dummy_slots;
      vector<Interleave> dummy_il;
      std::unordered_map<uint32_t, std::pair<ValueId, bool>> shared_uniform;
      bool sm_ok = false;
      if (q == 1) {
        // Avoid emitting a trivial 1-trip For(0..0) loop (whose dynamic
        // Gather(kGatherRun, all_idx, 0) slice would otherwise be orphaned at
        // top level after trivial loop unrolling). Emit two direct static
        // ranges instead.
        sm_ok = emit_range(tile_n, 0, 0, ValueId{}, pre_ops, pre_ops,
                           dummy_slots, dummy_il, shared_uniform);
        if (sm_ok && r > 0) {
          sm_ok = emit_range(r, tile_n, 0, ValueId{}, tail_ops, pre_ops,
                             dummy_slots, dummy_il, shared_uniform);
        }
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
                           dummy_slots, dummy_il, shared_uniform);
        if (sm_ok && r > 0) {
          sm_ok = emit_range(r, q * tile_n, 0, ValueId{}, tail_ops, pre_ops,
                             dummy_slots, dummy_il, shared_uniform);
        }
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
          op.n_in != 2 || op.n_out != 1 || (op.flags & (kEffect | kMayThrow)))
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
      quiet = !(x.flags & (kEffect | kMayThrow)) &&
              x.kind != OpKind::CheckIndex && x.kind != OpKind::Rng &&
              !stateful_kernel(m, x) &&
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
          bool same_op =
              vec_kind && safe_sub && op0.n_out == 1 && op0.n_regions == 0 &&
              !(op0.flags & (kEffect | kMayThrow)) && len(m, col[0]) == 1;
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
    if (loop.kind != OpKind::For || (loop.law & kForReverse) ||
        loop.n_out != 0 || loop.n_regions != 1 ||
        m.region(loop, 0).args.size() != 1)
      return;
    bool ok = true;
    walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
      const Op op = m.op(oi);
      if (is_loop(op.kind) || op.kind == OpKind::Print ||
          op.kind == OpKind::Rng || op.kind == OpKind::FatalError ||
          (op.kind == OpKind::CallKernel && stateful_kernel(m, op)))
        ok = false;
      for (int k = 0; k < op.n_out; ++k) ok = ok && len(m, m.out(op, k)) == 1;
    });
    if (!ok) return;
    m.or_op_law(li, kForBlock);
    ++n;
  });
  return n;
}

void vectorize_for_interp(Module& m, uint32_t fn_idx, PassStats* stats) {
  int rerolled = 0;
  if (m.functions[fn_idx].role != FunctionRole::Callback &&
      (rerolled = reroll_add_chains(m, fn_idx)) != 0)
    pass_dce_and_cleanup(m, fn_idx, stats);
  int vectorized = -1;
  std::set<uint32_t> owners = inner_unroll_owners(m, fn_idx);
  while (!owners.empty()) {
    Module trial = m;
    PassStats ts = stats ? *stats : PassStats{};
    unroll_inner_loops(trial, fn_idx, owners, &ts);
    const int n = vectorize_loops(trial, fn_idx, &ts);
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
  if (vectorized < 0) vectorized = vectorize_loops(m, fn_idx, stats);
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

bool rows_site(const KernelSite& s, int64_t rows, KernelSite* out) {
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
                            {rows, rows * w}, 1, {}, nullptr, &r))
        return false;
      r.may_throw = s.may_throw;
      break;
    default:
      return false;
  }
  r.unit_seed = s.unit_seed;
  r.adjoint_mask = s.adjoint_mask;
  *out = std::move(r);
  return true;
}

void pass_vectorize_for_interp(Module& m, uint32_t fn_idx, PassStats* stats) {
  vectorize_for_interp(m, fn_idx, stats);
}

void pass_dce_and_cleanup(Module& m, uint32_t fn_idx, PassStats* stats) {
  for (int round = 0; round < 8; ++round) {
    int changed = fold_control(m, fn_idx, stats);
    const int pruned = prune_carried(m, fn_idx);
    if (stats) stats->carried_pruned += pruned;
    changed += pruned;
    changed += copy_propagate(m, fn_idx);
    const int removed = dead_code(m, fn_idx);
    if (stats) stats->ops_removed += removed;
    changed += removed;
    if (!changed) break;
  }
}

namespace {

// An op computed by a Stan Math function that may reject its arguments
// (stanlir_interp.cpp: unary_value, binary_value, special_value). Every
// table row is one. A kernel call that may throw has kMayThrow already.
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
    case OpKind::Count_:
      return false;
  }
  return false;
}

// An op whose pullback multiplies the adjoint by a partial that depends on
// the operands' values, and so may be infinite or NaN. Additions,
// subtractions, negation, rounding, comparisons and the ops that only move
// elements pass the adjoint on unchanged (or drop it).
bool value_dependent_pullback(const Module& m, const Op& op) {
  switch (op.kind) {
    case OpKind::Unary:
      switch ((UnaryOp)op.sub) {
        case UnaryOp::Neg:
        case UnaryOp::Floor:
        case UnaryOp::Ceil:
        case UnaryOp::Trunc:
        case UnaryOp::Round:
        case UnaryOp::INeg:
        case UnaryOp::Not:
        case UnaryOp::IAbs:
          return false;
        default:
          return true;
      }
    case OpKind::Binary:
      switch ((BinaryOp)op.sub) {
        case BinaryOp::Add:
        case BinaryOp::Sub:
        case BinaryOp::IAdd:
        case BinaryOp::ISub:
        case BinaryOp::IMul:
        case BinaryOp::IDiv:
        case BinaryOp::IMod:
        case BinaryOp::And:
        case BinaryOp::Or:
        case BinaryOp::TripCount:
          return false;
        default:
          return true;
      }
    case OpKind::Ternary:
      return true;
    case OpKind::Reduce:
      return (ReduceOp)op.sub != ReduceOp::Sum;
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

int mark_unread_ops(Module& m, uint32_t fn_idx, bool forward_only) {
  const FnInfo I = analyze(m, fn_idx);
  vector<uint8_t> live_op(m.num_ops(), 0), live_val(m.types.size(), 0);
  for (ValueId r : m.functions[fn_idx].results) live_val[r.v] = 1;
  liveness(m, I.ops, live_op, live_val, value_root);
  int marked = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (live_op[oi.v] || op.kind == OpKind::Yield || is_control(op.kind))
      continue;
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
      if ((qo.flags & (kEffect | kMayThrow)) || qo.n_regions != 0) ok = false;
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

// One round: every For whose body holds, at its top level, an If on a
// condition that the loop does not define becomes If(c) { the loop with c
// true } else { the loop with c false }. Each copy reads a constant in place
// of c, so the cleanup that follows folds the branch in it. Inner loops go
// first. Returns the number of loops unswitched.
int unswitch_round(Module& m, uint32_t fn_idx, int64_t* budget) {
  int n = 0;
  const auto try_loop = [&](OpId li) -> OpId {
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For || loop.law != 0 || loop.n_regions != 1)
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
      if (x.kind != OpKind::If || x.n_regions != 2 || x.n_in < 1) continue;
      const ValueId c = m.in(x, 0);
      if (!inside.count(c.v) && len(m, c) == 1 && m.type(c).elem == Elem::I1) {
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
    fold_control(m, fn_idx, stats);
    copy_propagate(m, fn_idx);
    if (opt.const_fold) fold_constants(m, fn_idx, opt, stats);
    if (opt.licm) {
      Licm licm(m, fn_idx, opt);
      const int up = licm.run();
      if (stats) stats->licm_hoisted += up;
    }
    const int dead = dead_code(m, fn_idx);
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
    vectorize_for_interp(m, fn_idx, &st);
    check("vectorize_for_interp");
  }
  if (opt.dense_blas) {
    pass_dense_blas(m, fn_idx, &st);
    check("dense_blas");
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

namespace {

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

// Upper bound on max_i |adj(v)[i]| proven structurally from forward uses of v,
// or +inf when unknown/unbounded. Used to ensure hoisting a
// unary op past Gather cannot overflow scatter_sum(seed) before multiplying by
// the unary derivative (e.g. sum(1e308 * (log(gather(x, idx)) - log(1e308)))).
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
            case UnaryOp::Floor:
            case UnaryOp::Ceil:
            case UnaryOp::Trunc:
            case UnaryOp::Round:
            case UnaryOp::Not:
            case UnaryOp::INeg:
            case UnaryOp::IAbs:
              contrib = 0.0;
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
            case BinaryOp::Fmax:
            case BinaryOp::Fmin:
            case BinaryOp::LogSumExp:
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
            case OP_SUM_ROWS:
            case OP_MEAN:
            case OP_LOG_SUM_EXP:
            case OP_LOG_SUM_EXP_ROWS:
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
            case OP_DIV:
              if (uop.n_in == 2 && k == 0) {
                const double scale = const_max_inv(m.in(uop, 1));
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
    if (op.n_in != 1 || op.n_out != 1 || op.n_regions != 0 ||
        (op.flags & (kEffect | kMayThrow | kKeepUnread)) != 0)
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
    if (op.n_in != 2 || op.n_out != 1 || op.n_regions != 0 ||
        (op.flags & (kEffect | kMayThrow | kKeepUnread)) != 0)
      continue;

    uint8_t pow_law = kPowZeroBaseGuarded;
    uint8_t adj_mask = 0x1;
    if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Pow) {
      pow_law = op.law;
    } else if (op.kind == OpKind::CallKernel &&
               (KernelCall)op.sub == KernelCall::Forward) {
      const KernelSite& s = m.site(op.site_id());
      if (s.opcode != OP_POW || s.stateful || s.make_state != nullptr ||
          s.dyn_lengths != 0 || s.n_in != 2)
        continue;
      pow_law = s.variant;
      adj_mask = (uint8_t)(s.adjoint_mask & 0x1u);
    } else {
      continue;
    }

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

namespace {

ValueId inline_const_i1(Builder& b, bool v) {
  const double d = v ? 1.0 : 0.0;
  const uint32_t at = (uint32_t)b.module().pool.size();
  b.module().pool.push_back(d);
  Type t = Type::scalar(Elem::I1);
  t.flags = kData;
  return b.emit1(OpKind::Const, 0, {}, t, at);
}

ValueId inline_unary(Builder& b, UnaryOp op, ValueId x, uint32_t aux,
                     uint8_t law, uint8_t flags) {
  Type t = Type::scalar(Elem::F64);
  if (op == UnaryOp::Not) {
    t.elem = Elem::I1;
  } else if (op == UnaryOp::INeg || op == UnaryOp::IAbs) {
    t.elem = Elem::I32;
  } else {
    t.flags = (uint8_t)(b.module().type(x).flags & kStaticVar);
  }
  return b.emit1(OpKind::Unary, (uint16_t)op, {x}, t, aux, law,
                 (uint8_t)(flags & kMayThrow));
}

ValueId inline_binary(Builder& b, BinaryOp op, ValueId a, ValueId x,
                      uint8_t law, uint8_t flags) {
  if (op == BinaryOp::Fmax || op == BinaryOp::Fmin) {
    return b.binary(op, a, x);
  }
  Type t = Type::scalar(Elem::F64);
  if (op == BinaryOp::And || op == BinaryOp::Or) {
    t.elem = Elem::I1;
  } else if (op == BinaryOp::IAdd || op == BinaryOp::ISub ||
             op == BinaryOp::IMul || op == BinaryOp::IDiv ||
             op == BinaryOp::IMod || op == BinaryOp::TripCount) {
    t.elem = Elem::I32;
  } else {
    t.flags = (uint8_t)((b.module().type(a).flags | b.module().type(x).flags) &
                        kStaticVar);
  }
  uint8_t fl = (uint8_t)(flags & kMayThrow);
  if (op == BinaryOp::IDiv || op == BinaryOp::IMod) fl |= kMayThrow;
  return b.emit1(OpKind::Binary, (uint16_t)op, {a, x}, t, 0, law, fl);
}

ValueId inline_cast(Builder& b, CastOp op, ValueId x, uint8_t flags) {
  Type t = Type::scalar(Elem::F64);
  if (op == CastOp::ToF64) {
    t.flags = (uint8_t)(b.module().type(x).flags & kStaticVar);
  } else if (op == CastOp::ToI32) {
    t.elem = Elem::I32;
  } else {
    t.elem = Elem::I1;
  }
  return b.emit1(OpKind::Cast, (uint16_t)op, {x}, t, 0, 0,
                 (uint8_t)(flags & kMayThrow));
}

void inline_reject(Builder& b, MessageError err,
                   std::initializer_list<const char*> chunks,
                   std::initializer_list<bool> integer,
                   std::initializer_list<ValueId> vals) {
  MessageSpec spec;
  spec.error = err;
  for (const char* c : chunks) spec.chunks.emplace_back(c);
  for (bool i : integer) {
    spec.shapes.emplace_back();
    spec.shapes.back().integer = i;
  }
  b.message(OpKind::Reject, spec, std::vector<ValueId>(vals));
}

[[maybe_unused]] ValueId inline_scalar_binary(Builder& b, uint16_t opcode,
                                              ValueId a, ValueId x,
                                              uint8_t flags) {
  if (opcode == OP_LBETA) {
    // Preserve kMayThrow until prove_no_throw verifies nonnegativity of both
    // arguments; LICM also re-checks nonnegativity before hoisting past guards.
    Type out_t = Type::scalar(Elem::F64);
    out_t.flags =
        (uint8_t)((b.module().type(a).flags | b.module().type(x).flags) &
                  kStaticVar);
    return b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Lbeta, {a, x}, out_t, 0,
                   0, (uint8_t)(flags & kMayThrow));
  }
  KernelSite s;
  if (!bind_kernel_site(opcode, 0, {1, 1}, 1, {}, nullptr, &s))
    return ValueId{};
  // Always enable adjoint flow into both operands; reverse AD masks by actual
  // activity from compute_activity.
  s.adjoint_mask = 3u;
  s.may_throw = (flags & kMayThrow) != 0;
  const uint32_t sid = b.add_site(std::move(s));
  Type out_t = Type::scalar(Elem::F64);
  out_t.flags =
      (uint8_t)((b.module().type(a).flags | b.module().type(x).flags) &
                kStaticVar);
  return b.call_kernel(sid, {a, x}, {out_t})[0];
}

// Extracts an Elem::I1 "outside support" predicate from a raw support value
// (0.0 or -inf) in C++ on real StanLIR ops, avoiding redundant Select(-inf, 0)
// + Cmp::Eq(..., -inf) chains when the support op already ends in a Select.
[[maybe_unused]] ValueId inline_outside_from_support(Builder& b,
                                                     ValueId sup_val) {
  const Module& m = b.module();
  const Region& reg = m.region(b.current_region());
  auto const_f64_in_region = [&](ValueId v, double* out) -> bool {
    for (auto it = reg.ops.rbegin(); it != reg.ops.rend(); ++it) {
      const Op op = m.op(*it);
      if (op.n_out == 1 && m.out(op, 0) == v) {
        if (op.kind == OpKind::Const && m.type(v).elem == Elem::F64 &&
            op.aux < m.pool.size()) {
          *out = m.pool[op.aux];
          return true;
        }
        return false;
      }
    }
    return false;
  };
  for (auto it = reg.ops.rbegin(); it != reg.ops.rend(); ++it) {
    const Op op = m.op(*it);
    if (op.n_out == 1 && m.out(op, 0) == sup_val) {
      if (op.kind == OpKind::Select && op.n_in == 3) {
        double av = 0.0, bv = 0.0;
        const bool ha = const_f64_in_region(m.in(op, 1), &av);
        const bool hb = const_f64_in_region(m.in(op, 2), &bv);
        const double neg_inf = -std::numeric_limits<double>::infinity();
        if (ha && hb) {
          if (av == neg_inf && bv != neg_inf) return m.in(op, 0);
          if (bv == neg_inf && av != neg_inf)
            return inline_unary(b, UnaryOp::Not, m.in(op, 0), 0u, 0u, 0u);
        }
      }
      break;
    }
  }
  return b.cmp(CmpOp::Eq, sup_val,
               b.constant(-std::numeric_limits<double>::infinity()));
}

bool stdlib_region_always_rejects(const Module& m, RegionId rr) {
  for (OpId oi : m.region(rr).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Reject) return true;
    if (op.kind == OpKind::For && op.n_regions == 1 &&
        stdlib_region_always_rejects(m, op.region_id(0)))
      return true;
    if (op.kind == OpKind::If && op.n_regions == 2 &&
        stdlib_region_always_rejects(m, op.region_id(0)) &&
        stdlib_region_always_rejects(m, op.region_id(1)))
      return true;
  }
  return false;
}

// Rewrites a freshly emitted raw check sequence (containing If(cond){Reject})
// in `b.current_region()` starting at `start_idx` into a pure Elem::I1
// failure predicate `is_bad` (stripping the Reject branches).
ValueId extract_reject_pred_from_emitted(Builder& b, size_t start_idx) {
  Module& m = b.module();
  const RegionId r = b.current_region();
  std::vector<OpId> emitted(m.region(r).ops.begin() + (ptrdiff_t)start_idx,
                            m.region(r).ops.end());
  m.region(r).ops.resize(start_idx);

  ValueId pred{};
  auto or_pred = [&](ValueId c) {
    if (!pred.valid())
      pred = c;
    else
      pred = b.binary(BinaryOp::Or, pred, c);
  };

  std::function<void(const std::vector<OpId>&)> process =
      [&](const std::vector<OpId>& ops) {
        for (OpId oi : ops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::Yield) continue;
          if (op.kind == OpKind::If && op.n_out == 0 && op.n_regions == 2 &&
              stdlib_region_always_rejects(m, op.region_id(0))) {
            or_pred(m.in(op, 0));
            const std::vector<OpId> else_ops = m.region(op.region_id(1)).ops;
            process(else_ops);
            continue;
          }
          m.region(r).ops.push_back(oi);
        }
      };
  process(emitted);
  return pred.valid() ? pred : inline_const_i1(b, false);
}

// Picks the single matching Reject op inside a stdlib check's always-rejecting
// region `r` given whether the named argument is a vector (`is_vec_name`).
OpId pick_check_reject_op(const Module& m, RegionId r, bool is_vec_name) {
  auto first_reject_in = [&](RegionId rr) -> OpId {
    for (OpId oi : m.region(rr).ops) {
      if (m.op(oi).kind == OpKind::Reject) return oi;
    }
    return OpId{};
  };
  OpId direct_rej{};
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::If && op.n_out == 0 && op.n_regions == 2) {
      if (is_vec_name) {
        if (OpId r_vec = first_reject_in(op.region_id(0)); r_vec.valid())
          return r_vec;
      } else {
        if (OpId r_sca = first_reject_in(op.region_id(1)); r_sca.valid())
          return r_sca;
      }
      continue;
    }
    if (op.kind == OpKind::Reject && !direct_rej.valid()) direct_rej = oi;
  }
  return direct_rej;
}

// Rewrites a freshly emitted stdlib check sequence in `b.current_region()`
// starting at `start_idx` so every rejecting If(cond) has a single Reject +
// empty Yield in its then-arm (100% is_reject_only for kForBlock SIMD) and an
// empty else-arm (flattening any chained checks in else-arms sequentially).
void simplify_emitted_inline_check(Builder& b, size_t start_idx,
                                   bool is_vec_name) {
  Module& m = b.module();
  const RegionId r = b.current_region();
  std::vector<OpId> emitted(m.region(r).ops.begin() + (ptrdiff_t)start_idx,
                            m.region(r).ops.end());
  m.region(r).ops.resize(start_idx);

  std::function<void(const std::vector<OpId>&)> process =
      [&](const std::vector<OpId>& ops) {
        for (OpId oi : ops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::Yield) continue;
          if (op.kind == OpKind::If && op.n_out == 0 && op.n_regions == 2 &&
              stdlib_region_always_rejects(m, op.region_id(0))) {
            const RegionId rt = op.region_id(0);
            const RegionId re = op.region_id(1);
            const OpId rej = pick_check_reject_op(m, rt, is_vec_name);
            if (rej.valid()) {
              std::vector<OpId> new_then = {rej};
              if (!m.region(rt).ops.empty() &&
                  m.op(m.region(rt).ops.back()).kind == OpKind::Yield)
                new_then.push_back(m.region(rt).ops.back());
              m.region(rt).ops = std::move(new_then);

              const std::vector<OpId> else_ops = m.region(re).ops;
              std::vector<OpId> new_else;
              if (!else_ops.empty() &&
                  m.op(else_ops.back()).kind == OpKind::Yield)
                new_else.push_back(else_ops.back());
              m.region(re).ops = std::move(new_else);

              m.region(r).ops.push_back(oi);
              process(else_ops);
              continue;
            }
          }
          m.region(r).ops.push_back(oi);
        }
      };
  process(emitted);
}

struct StdlibCheckSpec {
  uint32_t arg_mask = 0;
  int name_idx = 0;
  std::function<void(Builder&, const std::vector<ValueId>&, ValueId)>
      emit_check;
};

struct StdlibVecLoopSpec {
  const std::vector<ValueId>* args = nullptr;
  int n_int = 0;
  int64_t N = 0;
  uint32_t data_mask = 0;
  uint8_t target_add_flags = 0;
  std::vector<StdlibCheckSpec> checks;
  uint32_t support_arg_mask = 0;
  std::function<ValueId(Builder&, const std::vector<ValueId>&)> emit_support;
  std::function<ValueId(Builder&, const std::vector<ValueId>&)> emit_body;
};

thread_local ValueId* g_stdlib_vec_out = nullptr;

struct ScopedStdlibVecOut {
  ValueId* prev;
  explicit ScopedStdlibVecOut(ValueId* out) : prev(g_stdlib_vec_out) {
    g_stdlib_vec_out = out;
  }
  ~ScopedStdlibVecOut() { g_stdlib_vec_out = prev; }
};

// Lowers a vectorized (N > 1) stdlib density using its shared dumb scalar
// check/support/body builders into M2's two-phase speculative checked block
// loop, extracting `is_bad` and `is_outside_support` directly on StanLIR IR.
[[maybe_unused]] void emit_stdlib_vec_checked_loop(
    Builder& b, const StdlibVecLoopSpec& vspec) {
  const std::vector<ValueId>& args = *vspec.args;
  const size_t K = args.size();
  std::vector<bool> is_vec(K, false);
  uint32_t vec_mask = 0u;
  for (size_t k = 0; k < K; ++k) {
    is_vec[k] = len(b.module(), args[k]) > 1;
    if (is_vec[k]) vec_mask |= 1u << k;
  }

  std::vector<ValueId> rarg_scalar((size_t)vspec.n_int);
  for (int k = 0; k < vspec.n_int; ++k) {
    if (!is_vec[(size_t)k])
      rarg_scalar[(size_t)k] =
          inline_cast(b, CastOp::ToF64, args[(size_t)k], 0u);
  }

  auto build_elem_args = [&](Builder& bb, ValueId iv, uint32_t mask,
                             bool cast_ints) -> std::vector<ValueId> {
    std::vector<ValueId> out(K);
    for (size_t k = 0; k < K; ++k) {
      if (mask != 0u && ((mask >> k) & 1u) == 0u) continue;
      if (cast_ints && (int)k < vspec.n_int) {
        if (!is_vec[k]) {
          out[k] = rarg_scalar[k];
        } else {
          Type et = Type::scalar(bb.module().type(args[k]).elem);
          et.flags = (uint8_t)(bb.module().type(args[k]).flags & kStaticVar);
          const ValueId e =
              bb.emit1(OpKind::Extract, 0, {args[k], iv}, et, 0, 0, 0u);
          out[k] = inline_cast(bb, CastOp::ToF64, e, 0u);
        }
      } else if (!is_vec[k]) {
        out[k] = args[k];
      } else {
        Type et = Type::scalar(bb.module().type(args[k]).elem);
        et.flags = (uint8_t)(bb.module().type(args[k]).flags & kStaticVar);
        out[k] = bb.emit1(OpKind::Extract, 0, {args[k], iv}, et, 0, 0, 0u);
      }
    }
    return out;
  };

  SpeculativeCheckedLoopSpec spec;
  spec.lo = b.constant_i32(0);
  spec.hi = b.constant_i32((int32_t)(vspec.N - 1));
  spec.target_add_flags = vspec.target_add_flags;
  spec.out_value = g_stdlib_vec_out;

  for (const StdlibCheckSpec& c : vspec.checks) {
    SpeculativeArgCheck chk;
    chk.is_scalar = (vec_mask & c.arg_mask) == 0u;
    chk.is_data = (c.arg_mask & ~vspec.data_mask) == 0u;
    chk.is_bad = [&, c](Builder& bb, ValueId iv) -> ValueId {
      const size_t start = bb.module().region(bb.current_region()).ops.size();
      const std::vector<ValueId> eargs =
          build_elem_args(bb, iv, c.arg_mask, /*cast_ints=*/false);
      c.emit_check(bb, eargs, bb.constant_i32(0));
      return extract_reject_pred_from_emitted(bb, start);
    };
    chk.reject_at = [&, c](Builder& bb, ValueId iv) {
      const ValueId idx_val =
          is_vec[(size_t)c.name_idx]
              ? bb.binary(BinaryOp::IAdd, iv, bb.constant_i32(1))
              : bb.constant_i32(0);
      const std::vector<ValueId> eargs =
          build_elem_args(bb, iv, c.arg_mask, /*cast_ints=*/false);
      c.emit_check(bb, eargs, idx_val);
    };
    chk.emit_inline_check = [&, c](Builder& bb, ValueId iv) {
      const bool vec_name = is_vec[(size_t)c.name_idx];
      const ValueId idx_val =
          vec_name ? bb.binary(BinaryOp::IAdd, iv, bb.constant_i32(1))
                   : bb.constant_i32(0);
      const std::vector<ValueId> eargs =
          build_elem_args(bb, iv, c.arg_mask, /*cast_ints=*/false);
      const size_t start = bb.module().region(bb.current_region()).ops.size();
      c.emit_check(bb, eargs, idx_val);
      simplify_emitted_inline_check(bb, start, vec_name);
    };
    spec.checks.push_back(std::move(chk));
  }

  if (vspec.emit_support) {
    spec.oos_is_scalar = (vec_mask & vspec.support_arg_mask) == 0u;
    spec.oos_is_data = (vspec.support_arg_mask & ~vspec.data_mask) == 0u;
    spec.is_outside_support = [&](Builder& bb, ValueId iv) -> ValueId {
      const std::vector<ValueId> rargs =
          build_elem_args(bb, iv, vspec.support_arg_mask, /*cast_ints=*/true);
      return inline_outside_from_support(bb, vspec.emit_support(bb, rargs));
    };
  }

  if (vspec.emit_body) {
    spec.emit_body = [&](Builder& bb, ValueId iv) -> ValueId {
      const std::vector<ValueId> rargs =
          build_elem_args(bb, iv, 0u, /*cast_ints=*/true);
      return vspec.emit_body(bb, rargs);
    };
  }

  emit_speculative_checked_block_loop(b, spec);
}

#include "../stdlib/gen/stdlib_inline.inc"

}  // namespace

bool is_lgamma_discrete_lpmf(uint16_t opcode) {
  switch (opcode) {
    case OP_POISSON_LPMF:
    case OP_POISSON_LOG_LPMF:
    case OP_BINOMIAL_LPMF:
    case OP_BINOMIAL_LOGIT_LPMF:
    case OP_NEG_BINOMIAL_2_LPMF:
    case OP_NEG_BINOMIAL_2_LOG_LPMF:
      return true;
    default:
      return false;
  }
}

bool stdlib_vec_inline_graduated(uint16_t opcode) {
  switch (opcode) {
    case OP_BERNOULLI_LPMF:
    case OP_BERNOULLI_LOGIT_LPMF:
    case OP_BINOMIAL_LPMF:
    case OP_BINOMIAL_LOGIT_LPMF:
    case OP_POISSON_LPMF:
    case OP_POISSON_LOG_LPMF:
    case OP_NEG_BINOMIAL_2_LPMF:
    case OP_NEG_BINOMIAL_2_LOG_LPMF:
    case OP_BETA_LPDF:
    case OP_CAUCHY_LPDF:
    case OP_LOGNORMAL_LPDF:
    case OP_GAMMA_LPDF:
    case OP_INV_GAMMA_LPDF:
    case OP_NORMAL_LPDF:
    case OP_STD_NORMAL_LPDF:
    case OP_STUDENT_T_LPDF:
      return true;
    default:
      return false;
  }
}

int pass_inline_stdlib_densities(Module& m, uint32_t fn_idx,
                                 const PassOptions& opt, PassStats* stats) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;

  const FnInfo I = analyze(m, fn_idx);
  const StageMap stage(m, fn_idx);

  // Determine if `op` is a scalar (N == 1) or vectorized (N > 1) stdlib
  // density call eligible for StanLIR inlining. Returns N (> 0) if eligible,
  // or 0 if not eligible.
  auto classify_call = [&](const Op& op, bool allow_vec) -> int64_t {
    if (op.kind != OpKind::CallKernel ||
        (KernelCall)op.sub != KernelCall::Forward ||
        (op.flags & (kEffect | kKeepUnread)) != 0 || op.n_out != 1 ||
        op.n_regions != 0)
      return 0;
    const Type& out_t = m.type(m.out(op, 0));
    if (out_t.size_class != SizeClass::Static || out_t.size() != 1 ||
        out_t.elem != Elem::F64)
      return 0;
    const KernelSite& site = m.site(op.site_id());
    if (site.stateful || site.make_state != nullptr || site.dyn_lengths != 0 ||
        site.dyn_extent_in >= 0)
      return 0;

    if (site.opcode == OP_RUNTIME_INT_DENSITY &&
        site.forward == &runtime_outcome_fwd && site.udata != nullptr) {
      const auto& call =
          *static_cast<const RuntimeOutcomeCall*>(site.udata.get());
      const int n_int = stdlib_inline_n_int(call.opcode);
      if (n_int <= 0 || call.n_int != n_int ||
          DensityMode::of(call.variant).elementwise || op.n_in < 1)
        return 0;
      const Type& it0 = m.type(m.in(op, 0));
      if (it0.size_class != SizeClass::Static || it0.elem != Elem::F64)
        return 0;
      // For RuntimeOutcomeCall, only support scalar runtime integer slots
      // (either all n_int slots scalar for N == 1, or N > 1 where int args
      // are scalar runtime slots / known constant vectors).
      if ((int)call.slots.size() != n_int || it0.size() != n_int) return 0;
      int64_t N = 1;
      for (int k = 1; k < op.n_in; ++k) {
        const ValueId in_v = m.in(op, k);
        const Type& it = m.type(in_v);
        if (it.size_class != SizeClass::Static || it.elem != Elem::F64)
          return 0;
        const int64_t L = it.size();
        if (L <= 0) return 0;
        if (L > 1) {
          if (N == 1)
            N = L;
          else if (N != L)
            return 0;
        }
        if (I.act(in_v) && ((site.adjoint_mask >> k) & 1u) == 0) return 0;
      }
      if (N == 1) return has_stdlib_density_inline(call.opcode) ? 1 : 0;
      if (!allow_vec || !has_stdlib_density_vec_inline(call.opcode) ||
          (!opt.inline_all_vec_stdlib &&
           !stdlib_vec_inline_graduated(call.opcode)))
        return 0;
      return N;
    }

    if (DensityMode::of(site.variant).elementwise) return 0;
    const bool ok_scalar = has_stdlib_density_inline(site.opcode);
    const bool ok_vec =
        allow_vec && has_stdlib_density_vec_inline(site.opcode) &&
        (opt.inline_all_vec_stdlib || stdlib_vec_inline_graduated(site.opcode));
    if (!ok_scalar && !ok_vec) return 0;

    int64_t N = 1;
    const int n_int = stdlib_inline_n_int(site.opcode);
    if (n_int == 1) {
      const int64_t L = (int64_t)site.idata.size();
      if (L <= 0) return 0;
      if (L > 1) N = L;
    } else if (n_int == 2) {
      IntGroups groups;
      if (!try_int_groups(site.idata.data(), (int64_t)site.idata.size(), 2,
                          &groups))
        return 0;
      for (int g = 0; g < 2; ++g) {
        const int64_t L = groups.group[g].count;
        if (L <= 0) return 0;
        if (L > 1) {
          if (N == 1)
            N = L;
          else if (N != L)
            return 0;
        }
      }
    } else if (n_int > 2) {
      return 0;
    }

    for (int k = 0; k < op.n_in; ++k) {
      const ValueId in_v = m.in(op, k);
      const Type& it = m.type(in_v);
      if (it.size_class != SizeClass::Static || it.elem != Elem::F64) return 0;
      const int64_t L = it.size();
      if (L <= 0) return 0;
      if (L > 1) {
        if (N == 1)
          N = L;
        else if (N != L)
          return 0;
      }
      // Do not inline if the kernel site intentionally suppresses adjoint flow
      // into an active argument: inlined ops propagate adjoints through all
      // active operands.
      if (I.act(in_v) && ((site.adjoint_mask >> k) & 1u) == 0) return 0;
    }
    if (N == 1) return ok_scalar ? 1 : 0;
    return ok_vec ? N : 0;
  };

  // Determine if `op` is an elementwise vectorized OP_BERNOULLI_LPMF call
  // (e.g. produced by pass_reroll_densities for Mb_model / Mt_model).
  auto is_elementwise_bernoulli = [&](const Op& op) -> int64_t {
    if (op.kind != OpKind::CallKernel ||
        (KernelCall)op.sub != KernelCall::Forward ||
        (op.flags & (kEffect | kKeepUnread)) != 0 || op.n_out != 1 ||
        op.n_in != 1 || op.n_regions != 0)
      return 0;
    const Type& out_t = m.type(m.out(op, 0));
    if (out_t.size_class != SizeClass::Static || out_t.rank != 1 ||
        out_t.elem != Elem::F64 || out_t.size() <= 1)
      return 0;
    const KernelSite& site = m.site(op.site_id());
    if (site.stateful || site.make_state != nullptr || site.dyn_lengths != 0 ||
        site.dyn_extent_in >= 0 || site.opcode != OP_BERNOULLI_LPMF ||
        !DensityMode::of(site.variant).elementwise)
      return 0;
    const int64_t N = out_t.size();
    if (site.idata.size() != 1 && (int64_t)site.idata.size() != N) return 0;
    const ValueId p_v = m.in(op, 0);
    const Type& pt = m.type(p_v);
    if (pt.size_class != SizeClass::Static || pt.elem != Elem::F64 ||
        (pt.size() != 1 && pt.size() != N))
      return 0;
    if (I.act(p_v) && ((site.adjoint_mask & 1u) == 0)) return 0;
    // Only inline elementwise OP_BERNOULLI_LPMF when every integer outcome
    // y[i] is already verified in {0, 1} at compile/prep time (so y can never
    // reject and lane-first validation reduces identically to checking p in
    // lane order 0..N-1). Also leave mixed-y with broadcast scalar p on the
    // kernel so per-lane weighted pullbacks cancel in reverse lane order, and
    // require N >= 64 for mixed-y vector p to amortize the check loop.
    bool all_zero = true, all_one = true;
    for (int32_t yv : site.idata) {
      if (yv != 0 && yv != 1) return 0;
      if (yv != 0) all_zero = false;
      if (yv != 1) all_one = false;
    }
    if (!all_zero && !all_one) {
      if (pt.size() == 1 || N < 64) return 0;
    }
    return N;
  };

  Builder b(m);
  int n_inlined = 0;
  int n_norm_hoisted = 0;
  std::function<void(RegionId)> rewrite = [&](RegionId r) {
    const vector<OpId> orig_ops = m.region(r).ops;
    // Map CallKernel index -> consumed TargetAdd index in `orig_ops` for
    // vectorized (N > 1) direct-TargetAdd stdlib calls.
    std::unordered_map<size_t, size_t> vec_ta_of;
    std::unordered_set<size_t> consumed_ta;
    for (size_t i = 0; i < orig_ops.size(); ++i) {
      const Op op = m.op(orig_ops[i]);
      if (op.n_regions > 0) continue;
      const int64_t N = classify_call(op, /*allow_vec=*/opt.inline_vec_stdlib);
      if (N <= 1) continue;
      const ValueId old_out = m.out(op, 0);
      if (old_out.v >= I.uses.size() || I.uses[old_out.v] != 1 ||
          I.users[old_out.v].size() != 1)
        continue;
      const OpId ta_oi = I.users[old_out.v][0].first;
      const Op ta_op = m.op(ta_oi);
      if (ta_op.kind != OpKind::TargetAdd || ta_op.n_in != 1 ||
          m.in(ta_op, 0) != old_out)
        continue;
      // Find ta_oi in orig_ops after i with no intervening
      // effect/throwing/region op.
      size_t ta_idx = orig_ops.size();
      bool barrier = false;
      for (size_t j = i + 1; j < orig_ops.size(); ++j) {
        if (orig_ops[j] == ta_oi) {
          ta_idx = j;
          break;
        }
        const Op mid = m.op(orig_ops[j]);
        if (mid.n_regions > 0 || (mid.flags & (kEffect | kMayThrow)) != 0) {
          barrier = true;
          break;
        }
      }
      if (!barrier && ta_idx < orig_ops.size()) {
        vec_ta_of.emplace(i, ta_idx);
        consumed_ta.insert(ta_idx);
      }
    }

    m.region(r).ops.clear();
    for (size_t i = 0; i < orig_ops.size(); ++i) {
      if (consumed_ta.count(i)) continue;
      const OpId oi = orig_ops[i];
      const Op op = m.op(oi);
      if (op.n_regions > 0) {
        for (int k = 0; k < op.n_regions; ++k) rewrite(op.region_id(k));
        m.region(r).ops.push_back(oi);
        continue;
      }
      const int64_t elem_bern_N =
          opt.inline_vec_stdlib ? is_elementwise_bernoulli(op) : 0;
      if (elem_bern_N > 1) {
        const KernelSite site = m.site(op.site_id());
        const ValueId p_v = m.in(op, 0);
        const ValueId old_out = m.out(op, 0);
        const DensityMode mode = DensityMode::of(site.variant);
        const uint8_t full_active = (uint8_t)(mode.active << 1);
        b.set_region(r);
        // Every y[i] is pre-verified in {0, 1}, so lane-first validation
        // reduces identically to checking p in lane order 0..N-1 with scalar
        // diagnostic shape (idx = 0, matching the rerolled scalar kernel).
        {
          const bool p_is_vec = len(m, p_v) > 1;
          const ValueId dummy_y = b.constant_i32(0);
          auto p_elem_at = [&](Builder& bb, ValueId iv) -> ValueId {
            if (!p_is_vec) return p_v;
            Type et = Type::scalar(Elem::F64);
            et.flags = (uint8_t)(m.type(p_v).flags & kStaticVar);
            return bb.emit1(OpKind::Extract, 0, {p_v, iv}, et, 0, 0, 0u);
          };
          SpeculativeCheckedLoopSpec cspec;
          cspec.lo = b.constant_i32(0);
          cspec.hi = b.constant_i32((int32_t)(elem_bern_N - 1));
          SpeculativeArgCheck pchk;
          pchk.is_scalar = !p_is_vec;
          pchk.is_data = stage.of(p_v).kind != Stage::Gradient;
          pchk.is_bad = [&](Builder& bb, ValueId iv) -> ValueId {
            const size_t start =
                bb.module().region(bb.current_region()).ops.size();
            emit_bernoulli_lpmf_check_1(bb, {dummy_y, p_elem_at(bb, iv)},
                                        bb.constant_i32(0));
            return extract_reject_pred_from_emitted(bb, start);
          };
          pchk.reject_at = [&](Builder& bb, ValueId iv) {
            emit_bernoulli_lpmf_check_1(bb, {dummy_y, p_elem_at(bb, iv)},
                                        bb.constant_i32(0));
          };
          pchk.emit_inline_check = [&](Builder& bb, ValueId iv) {
            const size_t start =
                bb.module().region(bb.current_region()).ops.size();
            emit_bernoulli_lpmf_check_1(bb, {dummy_y, p_elem_at(bb, iv)},
                                        bb.constant_i32(0));
            simplify_emitted_inline_check(bb, start, /*vec_name=*/false);
          };
          cspec.checks.push_back(std::move(pchk));
          emit_speculative_checked_block_loop(b, cspec);
        }
        const bool keep = !mode.propto || (full_active & 0x3u) != 0;
        const uint8_t var_flag = (uint8_t)(m.type(p_v).flags & kStaticVar);
        Type vec_f64 = Type::vec((int32_t)elem_bern_N, Elem::F64);
        vec_f64.flags = var_flag;
        ValueId res{};
        if (!keep) {
          res = b.emit1(OpKind::Broadcast, 0, {b.constant(0.0)},
                        Type::vec((int32_t)elem_bern_N, Elem::F64));
        } else {
          bool all_zero = true;
          bool all_one = true;
          for (int32_t yv : site.idata) {
            if (yv != 0) all_zero = false;
            if (yv != 1) all_one = false;
          }
          const ValueId p_vec =
              len(m, p_v) == 1 ? b.emit1(OpKind::Broadcast, 0, {p_v}, vec_f64)
                               : p_v;
          if (all_zero) {
            res = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {p_vec},
                          vec_f64);
          } else if (all_one) {
            res = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {p_vec},
                          vec_f64);
          } else {
            const uint32_t at = (uint32_t)m.pool.size();
            m.pool.reserve(m.pool.size() + (size_t)elem_bern_N);
            for (int64_t k = 0; k < elem_bern_N; ++k) {
              const int32_t yv = site.idata.size() == 1 ? site.idata[0]
                                                        : site.idata[(size_t)k];
              m.pool.push_back(yv == 1 ? 1.0 : 0.0);
            }
            Type mask_t = Type::vec((int32_t)elem_bern_N, Elem::I1);
            mask_t.flags = kData;
            const ValueId y_is_1 = b.emit1(OpKind::Const, 0, {}, mask_t, at);
            const ValueId v1 = b.emit1(
                OpKind::Select, 0, {y_is_1, p_vec, b.constant(1.0)}, vec_f64);
            const ValueId v0 = b.emit1(
                OpKind::Select, 0, {y_is_1, b.constant(0.0), p_vec}, vec_f64);
            const ValueId l1 =
                b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {v1}, vec_f64);
            const ValueId l0 =
                b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {v0}, vec_f64);
            res = b.emit1(OpKind::Select, 0, {y_is_1, l1, l0}, vec_f64);
          }
        }
        b.emit(OpKind::Copy, 0, {res}, {old_out});
        ++n_inlined;
        continue;
      }
      const auto vit = vec_ta_of.find(i);
      const bool is_vec_ta = vit != vec_ta_of.end();
      const int64_t N = classify_call(op, /*allow_vec=*/opt.inline_vec_stdlib);
      if (N > 0) {
        const KernelSite site = m.site(op.site_id());
        const vector<ValueId> ins = ins_of(m, op);
        const ValueId old_out = m.out(op, 0);
        b.set_region(r);
        uint16_t opcode = site.opcode;
        DensityMode mode = DensityMode::of(site.variant);
        vector<ValueId> full_args;
        uint8_t full_active = mode.active;
        uint32_t data_mask = 0u;
        if (site.opcode == OP_RUNTIME_INT_DENSITY &&
            site.forward == &runtime_outcome_fwd && site.udata != nullptr) {
          const auto& call =
              *static_cast<const RuntimeOutcomeCall*>(site.udata.get());
          opcode = call.opcode;
          mode = DensityMode::of(call.variant);
          full_active = (uint8_t)(mode.active << call.n_int);
          const bool int_is_data = stage.of(ins[0]).kind != Stage::Gradient;
          if (call.n_int == 1) {
            full_args.push_back(inline_cast(b, CastOp::ToI32, ins[0], 0u));
            if (int_is_data) data_mask |= 1u;
          } else {
            for (int j = 0; j < call.n_int; ++j) {
              const ValueId elem =
                  b.emit1(OpKind::Extract, 0, {ins[0], b.constant_i32(j)},
                          Type::scalar(Elem::F64));
              full_args.push_back(inline_cast(b, CastOp::ToI32, elem, 0u));
              if (int_is_data) data_mask |= 1u << j;
            }
          }
          for (size_t k = 1; k < ins.size(); ++k) {
            if (stage.of(ins[k]).kind != Stage::Gradient)
              data_mask |= 1u << (call.n_int + (int)(k - 1));
            full_args.push_back(ins[k]);
          }
        } else {
          const int n_int = stdlib_inline_n_int(site.opcode);
          full_active = (uint8_t)(mode.active << n_int);
          if (n_int == 1) {
            if (site.idata.size() == 1) {
              full_args.push_back(b.constant_i32(site.idata[0]));
            } else {
              full_args.push_back(b.constant_ivec(site.idata));
            }
            data_mask |= 1u;
          } else if (n_int == 2) {
            const IntGroups groups =
                int_groups(site.idata.data(), (int64_t)site.idata.size(), 2);
            for (int g = 0; g < 2; ++g) {
              if (groups.group[g].count == 1) {
                full_args.push_back(b.constant_i32(groups.group[g].values[0]));
              } else {
                std::vector<int32_t> vals(
                    groups.group[g].values,
                    groups.group[g].values + groups.group[g].count);
                full_args.push_back(b.constant_ivec(vals));
              }
              data_mask |= 1u << g;
            }
          }
          for (size_t k = 0; k < ins.size(); ++k) {
            if (stage.of(ins[k]).kind != Stage::Gradient)
              data_mask |= 1u << (n_int + (int)k);
            full_args.push_back(ins[k]);
          }
        }
        if (N == 1) {
          const ValueId res = emit_stdlib_density_inline(
              opcode, b, full_args, full_active, mode.propto);
          if (res.valid()) {
            b.emit(OpKind::Copy, 0, {res}, {old_out});
            ++n_inlined;
            continue;
          }
        } else if (is_vec_ta) {
          const Op ta_op = m.op(orig_ops[vit->second]);
          const uint8_t ta_flags =
              (uint8_t)((ta_op.flags & ~kEffect) | kCompensated);
          ScopedStdlibVecOut guard(nullptr);
          if (emit_stdlib_density_vec_inline(opcode, b, full_args, N,
                                             full_active, mode.propto, ta_flags,
                                             data_mask)) {
            ++n_inlined;
            continue;
          }
        } else if (opt.inline_all_vec_stdlib ||
                   !is_lgamma_discrete_lpmf(opcode)) {
          ValueId res{};
          ScopedStdlibVecOut guard(&res);
          if (emit_stdlib_density_vec_inline(opcode, b, full_args, N,
                                             full_active, mode.propto, 0u,
                                             data_mask) &&
              res.valid()) {
            b.emit(OpKind::Copy, 0, {res}, {old_out});
            ++n_inlined;
            continue;
          }
        }
      } else if (op.kind == OpKind::CallKernel &&
                 (KernelCall)op.sub == KernelCall::Forward &&
                 (op.flags & (kEffect | kKeepUnread)) == 0 && op.n_out == 1 &&
                 op.n_regions == 0) {
        // Hoist compile-time constant integer normalizing terms (lchoose /
        // -lgamma(y+1)) out of elementwise !propto discrete LPMF calls into a
        // Const vector + propto CallKernel + Add, avoiding redundant per-eval
        // lgamma calls without any runtime cache sidecar.
        const KernelSite site = m.site(op.site_id());
        const DensityMode mode = DensityMode::of(site.variant);
        const ValueId old_out = m.out(op, 0);
        const Type out_t = m.type(old_out);
        if (mode.elementwise && !mode.propto && mode.active != 0 &&
            !site.stateful && site.make_state == nullptr &&
            site.dyn_lengths == 0 && site.dyn_extent_in < 0 &&
            out_t.size_class == SizeClass::Static && out_t.elem == Elem::F64 &&
            out_t.size() > 1 &&
            (site.opcode == OP_BINOMIAL_LOGIT_LPMF ||
             site.opcode == OP_BINOMIAL_LPMF ||
             site.opcode == OP_POISSON_LPMF ||
             site.opcode == OP_POISSON_LOG_LPMF)) {
          const int64_t len = out_t.size();
          std::vector<double> c((size_t)len, 0.0);
          bool ok = true;
          bool all_zero = true;
          if (site.opcode == OP_BINOMIAL_LOGIT_LPMF ||
              site.opcode == OP_BINOMIAL_LPMF) {
            IntGroups groups;
            if (!try_int_groups(site.idata.data(), (int64_t)site.idata.size(),
                                2, &groups)) {
              ok = false;
            } else {
              const auto& g0 = groups.group[0];
              const auto& g1 = groups.group[1];
              if ((g0.count != 1 && g0.count != len) ||
                  (g1.count != 1 && g1.count != len)) {
                ok = false;
              } else {
                for (int64_t k = 0; k < len; ++k) {
                  const int32_t nv = g0.values[g0.count == 1 ? 0 : k];
                  const int32_t Nv = g1.values[g1.count == 1 ? 0 : k];
                  if (Nv < 0 || nv < 0 || nv > Nv || Nv > 1000000) {
                    ok = false;
                    break;
                  }
                  if (nv > 0 && nv < Nv) {
                    c[(size_t)k] = stanli::binomial_coefficient_log_f64(
                        (double)Nv, (double)nv);
                    all_zero = false;
                  }
                }
              }
            }
          } else {
            const int64_t ilen = (int64_t)site.idata.size();
            if (ilen != 1 && ilen != len) {
              ok = false;
            } else {
              for (int64_t k = 0; k < len; ++k) {
                const int32_t yv = site.idata[ilen == 1 ? 0 : (size_t)k];
                if (yv < 0 || yv > 1000000) {
                  ok = false;
                  break;
                }
                if (yv > 1) {
                  c[(size_t)k] = -std::lgamma((double)yv + 1.0);
                  all_zero = false;
                }
              }
            }
          }
          if (ok) {
            b.set_region(r);
            KernelSite psite = site;
            psite.variant = DensityMode{mode.active, true, true}.byte();
            const uint32_t psid = b.add_site(std::move(psite));
            const vector<ValueId> ins = ins_of(m, op);
            if (all_zero) {
              b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins,
                     {old_out}, psid, op.law, op.flags);
            } else {
              const ValueId lp_p =
                  b.emit1(OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                          ins, out_t, psid, op.law, op.flags);
              const ValueId c_val = b.constant_vec(c);
              b.emit(OpKind::Binary, (uint16_t)BinaryOp::Add, {c_val, lp_p},
                     {old_out});
            }
            ++n_norm_hoisted;
            continue;
          }
        }
      }
      m.region(r).ops.push_back(oi);
    }
  };
  rewrite(m.functions[fn_idx].body);

  if (n_inlined == 0 && n_norm_hoisted == 0) return 0;

  PassStats local;
  PassStats* st = stats ? stats : &local;
  st->stdlib_inlined += n_inlined;
  for (int round = 0; round < 2; ++round) {
    st->branches_folded += ifs_to_selects(m, fn_idx);
    if (opt.const_fold || opt.licm)
      pass_const_fold_and_licm(m, fn_idx, opt, st);
    if (opt.dce) pass_dce_and_cleanup(m, fn_idx, st);
    if (opt.cse) pass_cse(m, fn_idx, opt, st);
  }
  if (opt.dce) pass_dce_and_cleanup(m, fn_idx, st);
  if (hoist_check_loops_to_leaf_guards(m, fn_idx, st) > 0 && opt.dce)
    pass_dce_and_cleanup(m, fn_idx, st);
  mark_block_loops(m, fn_idx);
  assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                        "inline_stdlib_densities");
  return n_inlined;
}

void emit_speculative_checked_block_loop(
    Builder& b, const SpeculativeCheckedLoopSpec& spec) {
  auto const_i1 = [&](bool v) -> ValueId {
    const uint32_t at = (uint32_t)b.module().pool.size();
    b.module().pool.push_back(v ? 1.0 : 0.0);
    Type t = Type::scalar(Elem::I1);
    t.flags = kData;
    return b.emit1(OpKind::Const, 0, {}, t, at);
  };
  auto to_i1 = [&](ValueId v) -> ValueId {
    if (b.module().type(v).elem == Elem::I1) return v;
    return b.cast(CastOp::ToI1, v);
  };

  auto mark_if_block_ok = [&](OpId loop_oi) {
    const Op loop = b.module().op(loop_oi);
    bool block_ok = loop.kind == OpKind::For && loop.n_out == 0 &&
                    loop.n_regions == 1 &&
                    b.module().region(loop, 0).args.size() == 1;
    if (block_ok) {
      walk_region(b.module(), loop.region_id(0), [&](OpId oi, RegionId) {
        const Op op = b.module().op(oi);
        if (is_loop(op.kind) || op.kind == OpKind::Print ||
            op.kind == OpKind::Rng || op.kind == OpKind::FatalError ||
            (op.kind == OpKind::CallKernel && stateful_kernel(b.module(), op)))
          block_ok = false;
        for (int k = 0; k < op.n_out; ++k)
          block_ok = block_ok && len(b.module(), b.module().out(op, k)) == 1;
      });
    }
    if (block_ok) b.module().or_op_law(loop_oi, kForBlock);
  };

  // Loop 2:
  //  - Direct TargetAdd mode (`spec.out_value == nullptr`): n_out == 0
  //    kForBlock / kForChunkReduce eligible loop emitting TargetAdd directly.
  //  - Value-returning mode (`spec.out_value != nullptr`): n_out == 2
  //    compensated Knuth TwoSum accumulator For(lo, hi, {0.0, 0.0}) loop
  //    yielding {s, comp + Select(|s| < +inf, e, 0.0)}, returning
  //    final_sum + final_comp.
  // Activity propagates naturally via compute_activity (never set kStaticVar
  // on a Const value).
  auto emit_body_loop = [&]() {
    if (spec.out_value != nullptr) {
      if (!spec.emit_body) {
        *spec.out_value = b.constant(0.0);
        return;
      }
      ValueId sum_carried{};
      ValueId comp_carried{};
      ValueId yielded_s{};
      std::vector<ValueId> outs = b.for_loop(
          spec.lo, spec.hi, {b.constant(0.0), b.constant(0.0)},
          [&](ValueId iv,
              const std::vector<ValueId>& carried) -> std::vector<ValueId> {
            sum_carried = carried[0];
            comp_carried = carried[1];
            const ValueId term = spec.emit_body(b, iv);
            const auto [ns, nc] =
                emit_twosum_step(b, carried[0], carried[1], term);
            yielded_s = ns;
            return {ns, nc};
          });
      const uint8_t var_flag =
          (uint8_t)(b.module().type(yielded_s).flags & kStaticVar);
      b.module().types[sum_carried.v].flags = var_flag;
      b.module().types[comp_carried.v].flags = var_flag;
      b.module().types[outs[0].v].flags = var_flag;
      b.module().types[outs[1].v].flags = var_flag;
      *spec.out_value = b.binary(BinaryOp::Add, outs[0], outs[1]);
      return;
    }
    if (!spec.emit_body) return;
    b.for_loop(
        spec.lo, spec.hi, {},
        [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
          const ValueId term = spec.emit_body(b, iv);
          b.emit(OpKind::TargetAdd, 0, {term}, {}, 0, 0,
                 (uint8_t)(kEffect | spec.target_add_flags));
          return {};
        });
    mark_if_block_ok(b.module().region(b.current_region()).ops.back());
  };

  const bool has_checks = !spec.checks.empty();
  const bool has_oos = static_cast<bool>(spec.is_outside_support);
  if (!has_checks && !has_oos) {
    emit_body_loop();
    return;
  }

  // Emit argument checks in exact Stan argument order (arg0[lo..hi], then
  // arg1[lo..hi], ...) BEFORE any_oos and BEFORE Loop 2 (so frame.lp is 100%
  // untouched on reject, and any_bad always rejects before any_oos returns
  // -inf):
  //  - scalar checks: O(1) inline If(bad) { Reject }.
  //  - pure-Data vector checks: dedicated pure-Data For(lo, hi) Or-reduction
  //    folded to Const(false) at prep time by LoopDataHoistAndSpec (0 runtime
  //    cost); on invalid data, cold reject loop throws exact Stan error.
  //  - runtime vector checks: n_out == 0 kForBlock SIMD check loop with
  //    is_reject_only If(bad_i) { Reject } lowered as register-fused F64X2 SIMD
  //    with exact lane-order replay on failure.
  for (const auto& chk : spec.checks) {
    if (chk.is_scalar) {
      if (chk.emit_inline_check) {
        chk.emit_inline_check(b, spec.lo);
      } else {
        const ValueId bad_k = to_i1(chk.is_bad(b, spec.lo));
        b.if_else(
            bad_k,
            [&]() -> std::vector<ValueId> {
              chk.reject_at(b, spec.lo);
              return {};
            },
            [&]() -> std::vector<ValueId> { return {}; });
      }
    } else if (chk.is_data) {
      std::vector<ValueId> douts = b.for_loop(
          spec.lo, spec.hi, {const_i1(false)},
          [&](ValueId iv,
              const std::vector<ValueId>& carried) -> std::vector<ValueId> {
            return {
                b.binary(BinaryOp::Or, carried[0], to_i1(chk.is_bad(b, iv)))};
          });
      b.if_else(
          douts[0],
          [&]() -> std::vector<ValueId> {
            b.for_loop(
                spec.lo, spec.hi, {},
                [&](ValueId iv,
                    const std::vector<ValueId>&) -> std::vector<ValueId> {
                  const ValueId bad_k = to_i1(chk.is_bad(b, iv));
                  b.if_else(
                      bad_k,
                      [&]() -> std::vector<ValueId> {
                        chk.reject_at(b, iv);
                        return {};
                      },
                      [&]() -> std::vector<ValueId> { return {}; });
                  return {};
                });
            return {};
          },
          [&]() -> std::vector<ValueId> { return {}; });
    } else {
      b.for_loop(
          spec.lo, spec.hi, {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            if (chk.emit_inline_check) {
              chk.emit_inline_check(b, iv);
            } else {
              const ValueId bad_i = to_i1(chk.is_bad(b, iv));
              b.if_else(
                  bad_i,
                  [&]() -> std::vector<ValueId> {
                    chk.reject_at(b, iv);
                    return {};
                  },
                  [&]() -> std::vector<ValueId> { return {}; });
              // Hoist pure integer operand setup (e.g. lane1 = iv + 1) out of
              // the Reject arm so the If arm is 100% is_reject_only for SIMD.
              Module& m = b.module();
              const RegionId body_r = b.current_region();
              const OpId if_oi = m.region(body_r).ops.back();
              const Op if_op = m.op(if_oi);
              if (if_op.kind == OpKind::If && if_op.n_out == 0 &&
                  if_op.n_regions == 2) {
                const RegionId rt = if_op.region_id(0);
                std::vector<OpId> hoisted;
                std::vector<OpId> kept;
                bool can_hoist = true;
                for (OpId oi : m.region(rt).ops) {
                  const Op op = m.op(oi);
                  if (op.kind == OpKind::Reject || op.kind == OpKind::Yield) {
                    kept.push_back(oi);
                  } else if (op.kind == OpKind::Const ||
                             (op.kind == OpKind::Binary &&
                              !(op.flags & (kEffect | kMayThrow)) &&
                              ((BinaryOp)op.sub == BinaryOp::IAdd ||
                               (BinaryOp)op.sub == BinaryOp::ISub ||
                               (BinaryOp)op.sub == BinaryOp::IMul))) {
                    hoisted.push_back(oi);
                  } else {
                    can_hoist = false;
                    break;
                  }
                }
                if (can_hoist && !hoisted.empty()) {
                  auto& bops = m.region(body_r).ops;
                  bops.pop_back();
                  for (OpId hoi : hoisted) bops.push_back(hoi);
                  bops.push_back(if_oi);
                  m.region(rt).ops = std::move(kept);
                }
              }
            }
            return {};
          });
      mark_if_block_ok(b.module().region(b.current_region()).ops.back());
    }
  }

  if (!has_oos) {
    emit_body_loop();
    return;
  }

  ValueId any_oos{};
  if (spec.oos_is_scalar) {
    any_oos = to_i1(spec.is_outside_support(b, spec.lo));
  } else {
    std::vector<ValueId> douts = b.for_loop(
        spec.lo, spec.hi, {const_i1(false)},
        [&](ValueId iv,
            const std::vector<ValueId>& carried) -> std::vector<ValueId> {
          return {b.binary(BinaryOp::Or, carried[0],
                           to_i1(spec.is_outside_support(b, iv)))};
        });
    any_oos = douts[0];
  }

  // On any_oos, Loop 2 NEVER executes in forward OR backward (split or joint),
  // so singular lanes (e.g. log(0) -> 0/0) never receive a reverse sweep:
  // density adjoints stay exact 0.0 while other target contributions (priors)
  // preserve their gradients.
  if (spec.out_value != nullptr) {
    std::vector<ValueId> res = b.if_else(
        any_oos,
        [&]() -> std::vector<ValueId> {
          return {b.constant(-std::numeric_limits<double>::infinity())};
        },
        [&]() -> std::vector<ValueId> {
          emit_body_loop();
          return {*spec.out_value};
        });
    *spec.out_value = res[0];
  } else {
    b.if_else(
        any_oos,
        [&]() -> std::vector<ValueId> {
          b.target_add(b.constant(-std::numeric_limits<double>::infinity()));
          return {};
        },
        [&]() -> std::vector<ValueId> {
          emit_body_loop();
          return {};
        });
  }
}

namespace {

bool is_heavy_partition_op(const Module& m, const Op& op) {
  if (op.kind == OpKind::Unary) {
    switch ((UnaryOp)op.sub) {
      case UnaryOp::Log:
      case UnaryOp::Log1m:
      case UnaryOp::Log1p:
      case UnaryOp::Log1pExp:
      case UnaryOp::Exp:
      case UnaryOp::Lgamma:
      case UnaryOp::Digamma:
      case UnaryOp::Erfc:
      case UnaryOp::InvLogit:
        return true;
      default:
        return false;
    }
  }
  if (op.kind == OpKind::Binary && ((BinaryOp)op.sub == BinaryOp::Pow ||
                                    (BinaryOp)op.sub == BinaryOp::Lbeta))
    return true;
  if (op.kind == OpKind::CallKernel &&
      (KernelCall)op.sub == KernelCall::Forward && op.aux < m.sites.size()) {
    const uint16_t opc = m.sites[op.aux].opcode;
    if (opc == OP_LBETA || opc == OP_LCHOOSE) return true;
  }
  return false;
}

bool loop_safe_for_data_partition(const Module& m, RegionId r,
                                  bool top_level = true,
                                  bool allow_target_add = true) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Yield) continue;
    if (op.kind == OpKind::TargetAdd) {
      if (!top_level || !allow_target_add) return false;
      continue;
    }
    if (is_loop(op.kind) || op.kind == OpKind::Reject ||
        op.kind == OpKind::FatalError || op.kind == OpKind::Print ||
        op.kind == OpKind::Rng)
      return false;
    if (op.kind == OpKind::If) {
      if (op.law & kIfPushBit) return false;
      for (int k = 0; k < op.n_regions; ++k)
        if (!loop_safe_for_data_partition(m, op.region_id(k), false, false))
          return false;
      continue;
    }
    if (!pure_kind(m, op)) return false;
  }
  return true;
}

// Counts heavy transcendental ops reachable from TargetAdd roots (and an
// optional scalar reduction term root) in `body_r` when `cond` is forced to
// `force_val` (-1 = unforced, 0 = false, 1 = true).
int count_reachable_heavy_ops(const Module& m, const FnInfo& I, RegionId body_r,
                              ValueId cond, int force_val,
                              ValueId extra_root = {}) {
  std::unordered_set<uint32_t> visited_vals;
  std::unordered_set<uint32_t> visited_ops;
  vector<ValueId> work;

  auto mark_val = [&](ValueId v) {
    if (!v.valid()) return;
    if (!I.within(I.region_of(v), body_r)) return;
    if (visited_vals.insert(v.v).second) work.push_back(v);
  };

  if (extra_root.valid()) mark_val(extra_root);

  std::function<void(RegionId)> seed_region = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::TargetAdd) {
        for (int k = 0; k < op.n_in; ++k) mark_val(m.in(op, k));
      } else if (op.kind == OpKind::If) {
        if (force_val >= 0 && op.n_in == 1 && m.in(op, 0) == cond &&
            op.n_regions == 2) {
          seed_region(op.region_id(force_val ? 0 : 1));
        } else {
          mark_val(m.in(op, 0));
          for (int k = 0; k < op.n_regions; ++k) seed_region(op.region_id(k));
        }
      }
    }
  };
  seed_region(body_r);

  int heavy = 0;
  while (!work.empty()) {
    const ValueId v = work.back();
    work.pop_back();
    const OpId def_id = I.def(v);
    if (!def_id.valid() || !visited_ops.insert(def_id.v).second) continue;
    const Op op = m.op(def_id);
    if (is_heavy_partition_op(m, op)) ++heavy;
    if (op.kind == OpKind::Select && op.n_in == 3 && force_val >= 0 &&
        m.in(op, 0) == cond) {
      mark_val(m.in(op, force_val ? 1 : 2));
      continue;
    }
    if (op.kind == OpKind::If && op.n_in == 1 && op.n_regions == 2 &&
        force_val >= 0 && m.in(op, 0) == cond) {
      const RegionId arm = op.region_id(force_val ? 0 : 1);
      for (OpId aoi : m.region(arm).ops) {
        const Op aop = m.op(aoi);
        if (aop.kind == OpKind::Yield) {
          for (int k = 0; k < aop.n_in; ++k) mark_val(m.in(aop, k));
        }
      }
      continue;
    }
    for (int k = 0; k < op.n_in; ++k) mark_val(m.in(op, k));
    for (int r = 0; r < op.n_regions; ++r) {
      const RegionId arm = op.region_id(r);
      for (OpId aoi : m.region(arm).ops) {
        const Op aop = m.op(aoi);
        if (aop.kind == OpKind::Yield) {
          for (int k = 0; k < aop.n_in; ++k) mark_val(m.in(aop, k));
        }
      }
    }
  }
  return heavy;
}

// Evaluates a value `v` to a compile-time scalar constant assuming `cond` is
// forced to `force_val` (0 or 1), unwinding simple Select(cond, a, b) chains.
bool const_under_forced_cond(const Module& m, const FnInfo& I, ValueId v,
                             ValueId cond, int force_val, double* out,
                             int depth = 0) {
  if (depth > 6 || !v.valid()) return false;
  if (const_scalar(m, I, v, out)) return true;
  const OpId d = I.def(v);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  if (op.kind == OpKind::Select && op.n_in == 3 && m.in(op, 0) == cond) {
    return const_under_forced_cond(m, I, m.in(op, force_val ? 1 : 2), cond,
                                   force_val, out, depth + 1);
  }
  return false;
}

// Counts kMayThrow ops that actually execute in `body_r` when `cond` is forced
// to `force_val` (0 or 1). Walks all ops in `body_r` (skipping only untaken
// `If(cond)` arms) because eager `kMayThrow` ops feeding an unselected `Select`
// operand remain DCE roots and still execute unless their inputs fold to a
// provably non-throwing constant under `cond = force_val`.
int count_reachable_throwing_ops(const Module& m, const FnInfo& I,
                                 RegionId body_r, ValueId cond, int force_val) {
  int throwing = 0;
  std::function<void(RegionId)> walk = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::If && op.n_in == 1 && m.in(op, 0) == cond &&
          op.n_regions == 2) {
        walk(op.region_id(force_val ? 0 : 1));
        continue;
      }
      if ((op.flags & kMayThrow) != 0) {
        bool folds_safe = false;
        if (op.kind == OpKind::Unary && op.n_in == 1) {
          double c = 0.0;
          const auto u = (UnaryOp)op.sub;
          if ((u == UnaryOp::Log1p || u == UnaryOp::Log1m) &&
              const_under_forced_cond(m, I, m.in(op, 0), cond, force_val, &c) &&
              !std::isnan(c) && (u == UnaryOp::Log1p ? c >= -1.0 : c <= 1.0)) {
            folds_safe = true;
          }
        }
        if (!folds_safe) ++throwing;
      }
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
    }
  };
  walk(body_r);
  return throwing;
}

}  // namespace

int pass_partition_data_select_loops(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt, PassStats* stats) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;

  constexpr int64_t kMinTrips = 16;
  constexpr int64_t kMaxTrips = 1 << 20;
  constexpr int64_t kMaxSliceOps = 256;
  constexpr int64_t kMaxTotalEvals = 1 << 22;

  int total_rewrites = 0;
  int64_t eval_ops = 0;

  for (int round = 0; round < 2; ++round) {
    const FnInfo I = analyze(m, fn_idx);
    const StageMap stage(m, fn_idx);
    const double* data_ptr = m.data_pool.empty() ? nullptr : m.data_pool.data();

    // Pre-collect all ops in the function for FoldEvaluator if needed.
    std::unique_ptr<FoldEvaluator> ev;
    auto ensure_ev = [&]() -> FoldEvaluator& {
      if (!ev)
        ev = std::make_unique<FoldEvaluator>(m, data_ptr, I.ops, &eval_ops);
      return *ev;
    };

    struct PartitionPlan {
      OpId loop_oi{};
      RegionId parent_r{};
      RegionId body_r{};
      ValueId iv{};
      ValueId cond{};
      uint8_t loop_law = 0;
      bool is_carried_add = false;
      bool is_twosum_carried = false;
      ValueId acc{};
      ValueId comp_acc{};
      ValueId yield_val{};
      ValueId yield_comp{};
      ValueId orig_init{};
      ValueId orig_init_comp{};
      ValueId orig_out{};
      ValueId orig_out_comp{};
      std::vector<int32_t> idx_true;
      std::vector<int32_t> idx_false;
    };
    vector<PartitionPlan> plans;

    for (OpId li : I.ops) {
      if (eval_ops >= kMaxTotalEvals) break;
      const Op loop = m.op(li);
      int64_t lo = 0, hi = -1;
      if (loop.kind != OpKind::For ||
          (loop.n_out != 0 && loop.n_out != 1 && loop.n_out != 2) ||
          (loop.law & (kForReverse | kLoopPushTrip)) != 0 ||
          loop.n_regions != 1 || !for_bounds(m, I, loop, &lo, &hi) || lo != 0)
        continue;
      const int64_t N = hi - lo + 1;
      if (N < 1 || N > kMaxTrips) continue;

      const RegionId body_r = loop.region_id(0);
      const Region& body = m.region(body_r);
      if (body.ops.empty()) continue;
      const Op y_op = m.op(body.ops.back());
      if (y_op.kind != OpKind::Yield) continue;

      const bool is_carried_add = (loop.n_out == 1 || loop.n_out == 2);
      const bool is_twosum_carried = (loop.n_out == 2);
      ValueId acc_v{};
      ValueId comp_acc_v{};
      ValueId term_root{};
      ValueId yield_val{};
      ValueId yield_comp{};
      if (loop.n_out == 0) {
        if (body.args.size() != 1 || y_op.n_in != 0) continue;
        if (!loop_safe_for_data_partition(m, body_r, true, true)) continue;
      } else if (loop.n_out == 1) {
        if (body.args.size() != 2 || y_op.n_in != 1) continue;
        acc_v = body.args[1];
        if (len(m, acc_v) != 1 || !f64(m, acc_v) || I.n_uses(acc_v) != 1)
          continue;
        yield_val = m.in(y_op, 0);
        const OpId add_oi = I.def(yield_val);
        if (!add_oi.valid() || I.region_of(yield_val) != body_r) continue;
        const Op add_op = m.op(add_oi);
        if (add_op.kind != OpKind::Binary ||
            (BinaryOp)add_op.sub != BinaryOp::Add || add_op.n_in != 2 ||
            add_op.law != 0)
          continue;
        if (m.in(add_op, 0) == acc_v)
          term_root = m.in(add_op, 1);
        else if (m.in(add_op, 1) == acc_v)
          term_root = m.in(add_op, 0);
        else
          continue;
        if (!loop_safe_for_data_partition(m, body_r, true, false)) continue;
      } else {
        if (!match_twosum_carried_loop(m, I, loop, body_r, &acc_v, &comp_acc_v,
                                       &term_root, &yield_val, &yield_comp))
          continue;
        if (!loop_safe_for_data_partition(m, body_r, true, false)) continue;
      }

      const ValueId iv = body.args[0];

      // Collect candidate Stage::Data boolean predicates defined inside body_r
      // that gate a Select or pure If.
      vector<ValueId> candidates;
      std::unordered_set<uint32_t> seen_cands;
      for (OpId boi : body.ops) {
        const Op bop = m.op(boi);
        ValueId c{};
        if (bop.kind == OpKind::Select && bop.n_in == 3) {
          c = m.in(bop, 0);
        } else if (bop.kind == OpKind::If && bop.n_in == 1 &&
                   bop.n_regions == 2) {
          c = m.in(bop, 0);
        } else {
          continue;
        }
        if (!c.valid() || !seen_cands.insert(c.v).second) continue;
        if (m.type(c).elem != Elem::I1 || len(m, c) != 1) continue;
        if (stage.of(c).kind == Stage::Gradient) continue;
        if (!I.within(I.region_of(c), body_r)) continue;
        candidates.push_back(c);
      }
      if (candidates.empty()) continue;

      // Find parent region of `li`.
      const RegionId parent_r =
          li.v < I.op_region.size() ? I.op_region[li.v] : RegionId{};
      if (!parent_r.valid()) continue;

      // Check whether the loop indexes any Stage::Gradient vector. When it
      // does not (e.g., scalar parameter like `bernoulli(theta)`), splitting
      // lets `pass_fold_target_terms` collapse each partition to O(1), so we
      // split down to N >= 4. When it does index a gradient vector, splitting
      // converts contiguous affine SIMD into indirect gather + scatter-add, so
      // we only split non-empty partitions when heavy transcendental work
      // drops by at least 25%.
      bool has_grad_extract = false;
      for (OpId boi : body.ops) {
        const Op bop = m.op(boi);
        if (bop.kind == OpKind::Extract && bop.n_in >= 2 &&
            stage.of(m.in(bop, 0)).kind == Stage::Gradient) {
          has_grad_extract = true;
          break;
        }
      }
      const int64_t min_split_trips =
          is_carried_add ? 2 : (has_grad_extract ? kMinTrips : 4);

      // Pick the first candidate that genuinely eliminates at least one heavy
      // transcendental op in at least one arm. Splitting into two loops
      // requires N >= min_split_trips and at most one throwing arm (so
      // exceptions are never reordered across arms); folding a 100%-constant
      // predicate in-place never reorders iterations and needs no gather
      // overhead.
      for (ValueId chosen_cond : candidates) {
        if (eval_ops >= kMaxTotalEvals) break;
        const int h_total =
            count_reachable_heavy_ops(m, I, body_r, chosen_cond, -1, term_root);
        if (h_total == 0) continue;
        const int h_true =
            count_reachable_heavy_ops(m, I, body_r, chosen_cond, 1, term_root);
        const int h_false =
            count_reachable_heavy_ops(m, I, body_r, chosen_cond, 0, term_root);
        if (h_true >= h_total && h_false >= h_total) continue;
        const int t_true =
            count_reachable_throwing_ops(m, I, body_r, chosen_cond, 1);
        const int t_false =
            count_reachable_throwing_ops(m, I, body_r, chosen_cond, 0);
        const bool can_split =
            (N >= min_split_trips) && !(t_true > 0 && t_false > 0);

        // Build backward slice of `chosen_cond` (outer_ops + inner_ops).
        vector<OpId> outer_ops, inner_ops;
        std::unordered_set<uint32_t> visited;
        struct Frame {
          ValueId v;
          bool post;
        };
        vector<Frame> work = {{chosen_cond, false}};
        bool slice_ok = true;
        while (!work.empty()) {
          const Frame fr = work.back();
          work.pop_back();
          if (fr.v == iv) continue;
          if (fr.post) {
            const OpId d = I.def(fr.v);
            if (d.valid()) {
              if (I.within(I.region_of(fr.v), body_r))
                inner_ops.push_back(d);
              else
                outer_ops.push_back(d);
            }
            continue;
          }
          if (!visited.insert(fr.v.v).second) continue;
          if (stage.of(fr.v).kind == Stage::Gradient) {
            slice_ok = false;
            break;
          }
          const OpId def_id = I.def(fr.v);
          if (!def_id.valid()) {
            // Any region argument other than the candidate loop's own `iv`
            // (including an enclosing loop's induction variable or carried arg)
            // is not bound in FoldEvaluator and varies at runtime.
            slice_ok = false;
            break;
          }
          const Op d = m.op(def_id);
          if (d.n_regions > 0 ||
              (!pure_kind(m, d) && d.kind != OpKind::Const &&
               d.kind != OpKind::Arg) ||
              (d.flags & kMayThrow) != 0) {
            slice_ok = false;
            break;
          }
          if (outer_ops.size() + inner_ops.size() + work.size() >
              (size_t)kMaxSliceOps) {
            slice_ok = false;
            break;
          }
          work.push_back({fr.v, true});
          for (int k = d.n_in - 1; k >= 0; --k)
            work.push_back({m.in(d, k), false});
        }
        if (!slice_ok || inner_ops.empty()) continue;

        const int64_t est_evals =
            (int64_t)outer_ops.size() + N * (int64_t)inner_ops.size();
        if (eval_ops + est_evals > kMaxTotalEvals) continue;

        FoldEvaluator& fe = ensure_ev();
        bool eval_ok = true;
        for (OpId oi : outer_ops) {
          if (!fe.run_one(oi)) {
            eval_ok = false;
            break;
          }
        }
        if (!eval_ok) continue;

        std::vector<int32_t> idx_true, idx_false;
        idx_true.reserve((size_t)N);
        idx_false.reserve((size_t)N);
        for (int64_t t = 0; t < N; ++t) {
          const double iv_val = (double)t;
          fe.set(iv, &iv_val);
          for (OpId oi : inner_ops) {
            if (!fe.run_one(oi)) {
              eval_ok = false;
              break;
            }
          }
          if (!eval_ok) break;
          const double val = *fe.value(chosen_cond);
          if (val != 0.0)
            idx_true.push_back((int32_t)t);
          else
            idx_false.push_back((int32_t)t);
        }
        if (!eval_ok) continue;

        if (!idx_true.empty() && !idx_false.empty()) {
          if (!can_split) continue;
          if (has_grad_extract && !is_carried_add) {
            const int64_t unsplit_heavy = N * (int64_t)h_total;
            const int64_t split_heavy =
                (int64_t)idx_true.size() * (int64_t)h_true +
                (int64_t)idx_false.size() * (int64_t)h_false;
            const int64_t saved_heavy = unsplit_heavy - split_heavy;
            // Splitting a gradient-vector loop turns contiguous affine SIMD
            // into indirect gather + scatter-add; require >= 25% reduction in
            // heavy transcendental ops.
            if (saved_heavy * 4 < unsplit_heavy) continue;
          }
        }

        PartitionPlan plan;
        plan.loop_oi = li;
        plan.parent_r = parent_r;
        plan.body_r = body_r;
        plan.iv = iv;
        plan.cond = chosen_cond;
        plan.loop_law = loop.law;
        plan.is_carried_add = is_carried_add;
        plan.is_twosum_carried = is_twosum_carried;
        if (is_carried_add) {
          plan.acc = acc_v;
          plan.yield_val = yield_val;
          plan.orig_init = m.in(loop, 2);
          plan.orig_out = m.out(loop, 0);
          if (is_twosum_carried) {
            plan.comp_acc = comp_acc_v;
            plan.yield_comp = yield_comp;
            plan.orig_init_comp = m.in(loop, 3);
            plan.orig_out_comp = m.out(loop, 1);
          }
        }
        plan.idx_true = std::move(idx_true);
        plan.idx_false = std::move(idx_false);
        plans.push_back(std::move(plan));
        break;
      }
    }

    // Release FoldEvaluator BEFORE mutating `m`!
    ev.reset();

    if (plans.empty()) break;

    Builder b(m);
    // Group plans by parent region so we rewrite each parent region once.
    std::unordered_map<uint32_t, const PartitionPlan*> plan_by_loop;
    for (const auto& p : plans) plan_by_loop[p.loop_oi.v] = &p;

    std::unordered_set<uint32_t> touched_parents;
    for (const auto& p : plans) {
      if (p.idx_true.empty() || p.idx_false.empty()) {
        // One partition is empty: fold `cond` to constant true/false in-place
        // with ZERO gather overhead!
        const bool const_val = p.idx_false.empty();
        b.set_region(p.body_r);
        const ValueId c_val = inline_const_i1(b, const_val);
        const OpId c_op = m.region(p.body_r).ops.back();
        m.region(p.body_r).ops.pop_back();
        // Insert c_op at the start of body_r and remap cond -> c_val in body_r.
        m.region(p.body_r).ops.insert(m.region(p.body_r).ops.begin(), c_op);
        Remap rm;
        rm.set(p.cond, c_val);
        apply_remap(m, fn_idx, rm);
        ++total_rewrites;
        continue;
      }
      touched_parents.insert(p.parent_r.v);
    }

    for (uint32_t pr_v : touched_parents) {
      const RegionId pr{pr_v};
      const vector<OpId> orig_ops = m.region(pr).ops;
      m.region(pr).ops.clear();
      b.set_region(pr);
      for (OpId oi : orig_ops) {
        auto it = plan_by_loop.find(oi.v);
        if (it == plan_by_loop.end() || it->second->idx_true.empty() ||
            it->second->idx_false.empty()) {
          m.region(pr).ops.push_back(oi);
          continue;
        }
        const PartitionPlan& p = *it->second;
        const vector<OpId> orig_body = m.region(p.body_r).ops;
        const OpId cond_def = I.def(p.cond);

        if (p.is_twosum_carried) {
          ValueId cur_sum = p.orig_init;
          ValueId cur_comp = p.orig_init_comp;
          auto emit_twosum_part = [&](const std::vector<int32_t>& idxs,
                                      bool cval) {
            if (idxs.size() == 1) {
              const ValueId mapped_iv = b.constant_i32(idxs[0]);
              const ValueId const_c = inline_const_i1(b, cval);
              std::unordered_map<uint32_t, ValueId> vmap;
              vmap[p.iv.v] = mapped_iv;
              vmap[p.cond.v] = const_c;
              vmap[p.acc.v] = cur_sum;
              vmap[p.comp_acc.v] = cur_comp;
              for (OpId boi : orig_body) {
                if (boi == cond_def) continue;
                if (m.op(boi).kind == OpKind::Yield) continue;
                const OpId cloned = clone_op(m, boi, vmap);
                m.region(pr).ops.push_back(cloned);
              }
              cur_sum = vmap.at(p.yield_val.v);
              cur_comp = vmap.at(p.yield_comp.v);
              return;
            }
            const ValueId idx_vec = b.constant_ivec(idxs);
            ValueId new_sum_c{};
            ValueId new_comp_c{};
            ValueId new_yield_s{};
            std::vector<ValueId> outs = b.for_loop(
                b.constant_i32(0), b.constant_i32((int32_t)(idxs.size() - 1)),
                {cur_sum, cur_comp},
                [&](ValueId k, const std::vector<ValueId>& carried)
                    -> std::vector<ValueId> {
                  new_sum_c = carried[0];
                  new_comp_c = carried[1];
                  const ValueId mapped_iv =
                      b.emit1(OpKind::Extract, 0, {idx_vec, k},
                              Type::scalar(Elem::I32), 0, 0, 0u);
                  const ValueId const_c = inline_const_i1(b, cval);
                  std::unordered_map<uint32_t, ValueId> vmap;
                  vmap[p.iv.v] = mapped_iv;
                  vmap[p.cond.v] = const_c;
                  vmap[p.acc.v] = carried[0];
                  vmap[p.comp_acc.v] = carried[1];
                  const RegionId cur_r = b.current_region();
                  for (OpId boi : orig_body) {
                    if (boi == cond_def) continue;
                    if (m.op(boi).kind == OpKind::Yield) continue;
                    const OpId cloned = clone_op(m, boi, vmap);
                    m.region(cur_r).ops.push_back(cloned);
                  }
                  new_yield_s = vmap.at(p.yield_val.v);
                  return {new_yield_s, vmap.at(p.yield_comp.v)};
                });
            const uint8_t vf =
                (uint8_t)(m.type(new_yield_s).flags & kStaticVar);
            m.types[new_sum_c.v].flags = vf;
            m.types[new_comp_c.v].flags = vf;
            m.types[outs[0].v].flags = vf;
            m.types[outs[1].v].flags = vf;
            cur_sum = outs[0];
            cur_comp = outs[1];
          };
          emit_twosum_part(p.idx_true, true);
          emit_twosum_part(p.idx_false, false);
          b.emit(OpKind::Copy, 0, {cur_sum}, {p.orig_out});
          b.emit(OpKind::Copy, 0, {cur_comp}, {p.orig_out_comp});
        } else if (p.is_carried_add) {
          ValueId cur_acc = p.orig_init;
          auto emit_carried_part = [&](const std::vector<int32_t>& idxs,
                                       bool cval) {
            if (idxs.size() == 1) {
              const ValueId mapped_iv = b.constant_i32(idxs[0]);
              const ValueId const_c = inline_const_i1(b, cval);
              std::unordered_map<uint32_t, ValueId> vmap;
              vmap[p.iv.v] = mapped_iv;
              vmap[p.cond.v] = const_c;
              vmap[p.acc.v] = cur_acc;
              for (OpId boi : orig_body) {
                if (boi == cond_def) continue;
                if (m.op(boi).kind == OpKind::Yield) continue;
                const OpId cloned = clone_op(m, boi, vmap);
                m.region(pr).ops.push_back(cloned);
              }
              cur_acc = vmap.at(p.yield_val.v);
              return;
            }
            const ValueId idx_vec = b.constant_ivec(idxs);
            ValueId new_carried{};
            ValueId new_yield{};
            std::vector<ValueId> outs = b.for_loop(
                b.constant_i32(0), b.constant_i32((int32_t)(idxs.size() - 1)),
                {cur_acc},
                [&](ValueId k, const std::vector<ValueId>& carried)
                    -> std::vector<ValueId> {
                  new_carried = carried[0];
                  const ValueId mapped_iv =
                      b.emit1(OpKind::Extract, 0, {idx_vec, k},
                              Type::scalar(Elem::I32), 0, 0, 0u);
                  const ValueId const_c = inline_const_i1(b, cval);
                  std::unordered_map<uint32_t, ValueId> vmap;
                  vmap[p.iv.v] = mapped_iv;
                  vmap[p.cond.v] = const_c;
                  vmap[p.acc.v] = carried[0];
                  const RegionId cur_r = b.current_region();
                  for (OpId boi : orig_body) {
                    if (boi == cond_def) continue;
                    if (m.op(boi).kind == OpKind::Yield) continue;
                    const OpId cloned = clone_op(m, boi, vmap);
                    m.region(cur_r).ops.push_back(cloned);
                  }
                  new_yield = vmap.at(p.yield_val.v);
                  return {new_yield};
                });
            const uint8_t vf = (uint8_t)(m.type(new_yield).flags & kStaticVar);
            m.types[new_carried.v].flags = vf;
            m.types[outs[0].v].flags = vf;
            cur_acc = outs[0];
          };
          emit_carried_part(p.idx_true, true);
          emit_carried_part(p.idx_false, false);
          b.emit(OpKind::Copy, 0, {cur_acc}, {p.orig_out});
        } else {
          auto emit_part = [&](const std::vector<int32_t>& idxs, bool cval) {
            const ValueId idx_vec = b.constant_ivec(idxs);
            b.for_loop(
                b.constant_i32(0), b.constant_i32((int32_t)(idxs.size() - 1)),
                {},
                [&](ValueId k,
                    const std::vector<ValueId>&) -> std::vector<ValueId> {
                  const ValueId mapped_iv =
                      b.emit1(OpKind::Extract, 0, {idx_vec, k},
                              Type::scalar(Elem::I32), 0, 0, 0u);
                  const ValueId const_c = inline_const_i1(b, cval);
                  std::unordered_map<uint32_t, ValueId> vmap;
                  vmap[p.iv.v] = mapped_iv;
                  vmap[p.cond.v] = const_c;
                  const RegionId cur_r = b.current_region();
                  for (OpId boi : orig_body) {
                    if (boi == cond_def) continue;
                    if (m.op(boi).kind == OpKind::Yield) continue;
                    const OpId cloned = clone_op(m, boi, vmap);
                    m.region(cur_r).ops.push_back(cloned);
                  }
                  return {};
                });
            const OpId new_loop = m.region(pr).ops.back();
            if (p.loop_law & kForBlock) m.or_op_law(new_loop, kForBlock);
          };

          emit_part(p.idx_true, true);
          emit_part(p.idx_false, false);
        }
        ++total_rewrites;
      }
    }

    // Immediately fold the newly constant conditions and eliminate dead
    // transcendental branches so round 2 (if any) sees clean IR.
    pass_const_fold_and_licm(m, fn_idx, opt, stats);
    pass_dce_and_cleanup(m, fn_idx, stats);
  }

  if (total_rewrites > 0) {
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "partition_data_select_loops");
  }
  return total_rewrites;
}

namespace {

bool try_elementwise_kernel_op(const Module& m, const FnInfo& I, const Op& op,
                               OpKind* out_kind, uint16_t* out_sub) {
  if (op.kind != OpKind::CallKernel ||
      (KernelCall)op.sub != KernelCall::Forward ||
      (op.flags & (kEffect | kMayThrow | kKeepUnread)) != 0 || op.n_out != 1 ||
      op.n_regions != 0)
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
  if ((op.flags & (kEffect | kMayThrow | kKeepUnread)) != 0 ||
      op.n_regions != 0 || op.n_out != 1 || calls_checked_math(op))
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
        if ((uop.flags & (kMayThrow | kEffect)) != 0 || uop.n_out != 1)
          return false;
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
              case UnaryOp::Exp:
              case UnaryOp::Expm1:
              case UnaryOp::Log1pExp:
              case UnaryOp::InvLogit:
              case UnaryOp::Erf:
              case UnaryOp::Erfc:
              case UnaryOp::Tanh:
              case UnaryOp::Sin:
              case UnaryOp::Cos:
              case UnaryOp::Cosh:
              case UnaryOp::Sinh:
                ok = true;
                break;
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
        // Compute inv_d in the enclosing region (not inside the then-arm) via
        // Select(all_ok, d, 1.0) so ReverseAd sees inv_d owned by the outer
        // region and keeps the cloned For loop eligible for joint FwdBwd
        // fusion, while never dividing by 0/subnormal/inf when all_ok is false.
        std::unordered_map<uint32_t, ValueId> inv_map;
        for (const auto& kv : const_inv)
          inv_map[kv.first] = b.constant(kv.second);
        const ValueId c_one = b.constant(1.0);
        for (ValueId d : runtime_denoms) {
          const ValueId d_safe = b.select(all_ok, d, c_one);
          inv_map[d.v] = b.binary(BinaryOp::Div, c_one, d_safe);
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
