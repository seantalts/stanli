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

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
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

const Op* yield_of(const Module& m, const Region& r) {
  if (r.ops.empty()) return nullptr;
  const Op& last = m.ops[r.ops.back()];
  return last.kind == OpKind::Yield ? &last : nullptr;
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

uint32_t add_op(Module& m, OpKind kind, uint16_t sub,
                const vector<ValueId>& ins, const vector<ValueId>& outs,
                uint32_t aux = 0, uint8_t law = 0, uint8_t flags = 0) {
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
  m.ops.push_back(op);
  return (uint32_t)m.ops.size() - 1;
}

void set_ins(Module& m, uint32_t oi, const vector<ValueId>& ins) {
  Op& op = m.ops[oi];
  if (ins.size() <= op.n_in) {
    for (size_t k = 0; k < ins.size(); ++k)
      m.operands[op.first_in + (uint32_t)k] = ins[k];
  } else {
    op.first_in = (uint32_t)m.operands.size();
    m.operands.insert(m.operands.end(), ins.begin(), ins.end());
  }
  op.n_in = (uint16_t)ins.size();
}

void set_outs(Module& m, uint32_t oi, const vector<ValueId>& outs) {
  Op& op = m.ops[oi];
  if (outs.size() <= op.n_out) {
    for (size_t k = 0; k < outs.size(); ++k)
      m.operands[op.first_out + (uint32_t)k] = outs[k];
  } else {
    op.first_out = (uint32_t)m.operands.size();
    m.operands.insert(m.operands.end(), outs.begin(), outs.end());
  }
  op.n_out = (uint16_t)outs.size();
}

// A Const op that defines `y` (an existing value) from x[0, size(y)).
uint32_t const_op_for(Module& m, ValueId y, const double* x) {
  const uint32_t at = (uint32_t)m.pool.size();
  m.pool.insert(m.pool.end(), x, x + m.type(y).size());
  return add_op(m, OpKind::Const, 0, {}, {y}, at);
}

// A new constant value of type `t` (kData).
std::pair<uint32_t, ValueId> new_const(Module& m, Type t, const double* x) {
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
void walk_region(const Module& m, uint32_t r, F&& f) {
  for (uint32_t oi : m.regions[r].ops) {
    f(oi, r);
    const Op& op = m.ops[oi];
    for (int k = 0; k < op.n_regions; ++k)
      walk_region(m, op.first_region + (uint32_t)k, f);
  }
}

template <typename F>
void walk_regions(const Module& m, uint32_t r, F&& f) {
  f(r);
  for (uint32_t oi : m.regions[r].ops) {
    const Op& op = m.ops[oi];
    for (int k = 0; k < op.n_regions; ++k)
      walk_regions(m, op.first_region + (uint32_t)k, f);
  }
}

void apply_remap(Module& m, uint32_t fn_idx, const Remap& rm) {
  if (rm.empty()) return;
  walk_region(m, m.functions[fn_idx].body, [&](uint32_t oi, uint32_t) {
    const Op& op = m.ops[oi];
    for (int k = 0; k < op.n_in; ++k) {
      ValueId& v = m.operands[op.first_in + (uint32_t)k];
      v = rm.get(v);
    }
  });
  for (ValueId& r : m.functions[fn_idx].results) r = rm.get(r);
}

// Removes the ops marked in `drop` from every region of the function.
int drop_ops(Module& m, uint32_t fn_idx, const vector<uint8_t>& drop) {
  int n = 0;
  vector<uint32_t> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](uint32_t r) { regions.push_back(r); });
  for (uint32_t r : regions) {
    vector<uint32_t>& ops = m.regions[r].ops;
    const size_t before = ops.size();
    ops.erase(std::remove_if(ops.begin(), ops.end(),
                             [&](uint32_t oi) {
                               return oi < drop.size() && drop[oi] != 0;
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
  using Use = std::pair<uint32_t, int>;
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

struct FnInfo {
  vector<uint32_t> def_op, def_region;
  vector<uint8_t> is_arg, is_param, active;
  vector<uint32_t> uses;
  UserLists users;
  vector<uint32_t> region_parent, region_owner;
  vector<uint8_t> in_fn;
  vector<uint32_t> op_region, op_pos;
  vector<uint32_t> regions, ops;  // pre-order

  uint32_t def(ValueId v) const {
    return v.v < def_op.size() ? def_op[v.v] : kNone;
  }
  uint32_t region_of(ValueId v) const {
    return v.v < def_region.size() ? def_region[v.v] : kNone;
  }
  bool act(ValueId v) const { return v.v < active.size() && active[v.v]; }
  uint32_t n_uses(ValueId v) const { return v.v < uses.size() ? uses[v.v] : 0; }
  // Whether region `r` is `anc` or inside it.
  bool within(uint32_t r, uint32_t anc) const {
    for (int guard = 0; r != kNone && guard < 1 << 20; ++guard) {
      if (r == anc) return true;
      r = r < region_parent.size() ? region_parent[r] : kNone;
    }
    return false;
  }
};

void info_walk(const Module& m, FnInfo& in, uint32_t r, uint32_t parent,
               uint32_t owner) {
  in.in_fn[r] = 1;
  in.region_parent[r] = parent;
  in.region_owner[r] = owner;
  in.regions.push_back(r);
  for (ValueId a : m.regions[r].args) {
    in.def_region[a.v] = r;
    in.is_arg[a.v] = 1;
  }
  const vector<uint32_t>& ops = m.regions[r].ops;
  for (uint32_t pos = 0; pos < ops.size(); ++pos) {
    const uint32_t oi = ops[pos];
    const Op& op = m.ops[oi];
    in.ops.push_back(oi);
    in.op_region[oi] = r;
    in.op_pos[oi] = pos;
    for (int k = 0; k < op.n_in; ++k) ++in.uses[m.in(op, k).v];
    for (int k = 0; k < op.n_out; ++k) {
      const ValueId y = m.out(op, k);
      in.def_op[y.v] = oi;
      in.def_region[y.v] = r;
    }
    for (int k = 0; k < op.n_regions; ++k)
      info_walk(m, in, op.first_region + (uint32_t)k, r, oi);
  }
}

// Calls edge(a, b) for each forward edge from value a to value b along
// which a derivative can flow (as compute_activity builds them), over the
// ops `ops`.
template <class F>
void derivative_edges(const Module& m, const vector<uint32_t>& ops,
                      F&& edge_any) {
  auto edge = [&](ValueId a, ValueId b) {
    if (f64(m, a) && f64(m, b)) edge_any(a, b);
  };
  for (uint32_t oi : ops) {
    const Op& op = m.ops[oi];
    switch (op.kind) {
      case OpKind::For: {
        const Region& body = m.region(op, 0);
        const Op* y = yield_of(m, body);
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
        const Op* yb = yield_of(m, before);
        const Op* ya = yield_of(m, after);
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
          const Op* y = yield_of(m, m.region(op, b));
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
      default:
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

FnInfo analyze(const Module& m, uint32_t fn_idx) {
  FnInfo in;
  const size_t nv = m.types.size(), nr = m.regions.size(), no = m.ops.size();
  in.def_op.assign(nv, kNone);
  in.def_region.assign(nv, kNone);
  in.is_arg.assign(nv, 0);
  in.is_param.assign(nv, 0);
  in.active.assign(nv, 0);
  in.uses.assign(nv, 0);

  in.region_parent.assign(nr, kNone);
  in.region_owner.assign(nr, kNone);
  in.in_fn.assign(nr, 0);
  in.op_region.assign(no, kNone);
  in.op_pos.assign(no, 0);
  const Function& fn = m.functions[fn_idx];
  for (ValueId p : fn.params) {
    in.def_region[p.v] = fn.body;
    in.is_param[p.v] = 1;
    in.is_arg[p.v] = 1;
  }
  for (ValueId r : fn.results) ++in.uses[r.v];
  info_walk(m, in, fn.body, kNone, kNone);
  // users: a counting sort of the operand reads by value, in pre-order.
  in.users.start.assign(nv + 1, 0);
  for (uint32_t oi : in.ops) {
    const Op& op = m.ops[oi];
    for (int k = 0; k < op.n_in; ++k) ++in.users.start[m.in(op, k).v + 1];
  }
  for (size_t v = 0; v < nv; ++v) in.users.start[v + 1] += in.users.start[v];
  in.users.list.resize(in.users.start[nv]);
  {
    vector<uint32_t> at(in.users.start.begin(), in.users.start.end() - 1);
    for (uint32_t oi : in.ops) {
      const Op& op = m.ops[oi];
      for (int k = 0; k < op.n_in; ++k)
        in.users.list[at[m.in(op, k).v]++] = {oi, k};
    }
  }
  info_activity(m, fn_idx, in);
  return in;
}

// Whether a pass may change how the adjoint of `v` is accumulated.
// Only Fast mode regroups an active value's adjoint; Default mode makes
// only the exact merges of whole-number adjoints (Cse's term phases).
bool may_regroup(const FnInfo& I, FpMode mode, ValueId v) {
  return mode == FpMode::Fast || !I.act(v);
}

// ---------------------------------------------------------------------------
// Constants and integer ranges

const double* const_data(const Module& m, const FnInfo& I, ValueId v) {
  const uint32_t d = I.def(v);
  if (d == kNone || m.ops[d].kind != OpKind::Const) return nullptr;
  return m.pool.data() + m.ops[d].aux;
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

bool fits_i32(int64_t x) { return x >= INT_MIN && x <= INT_MAX; }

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
  if (a != std::trunc(a) || b != std::trunc(b) || !fits_i32((int64_t)a) ||
      !fits_i32((int64_t)b))
    return false;
  *lo = (int64_t)a;
  *hi = (int64_t)b;
  return true;
}

bool affine_of(const Module& m, const FnInfo& I, ValueId v, Affine* out,
               int depth = 0) {
  if (depth > 32 || m.type(v).elem != Elem::I32 || len(m, v) != 1) return false;
  double x;
  if (const_scalar(m, I, v, &x)) {
    if (x != std::trunc(x) || !fits_i32((int64_t)x)) return false;
    *out = Affine{kNone, 0, (int64_t)x, 0, 0};
    return true;
  }
  const uint32_t d = I.def(v);
  if (d == kNone) {
    const uint32_t r = I.region_of(v);
    if (r == kNone || !I.is_arg[v.v] || I.is_param[v.v]) return false;
    const uint32_t owner = I.region_owner[r];
    if (owner == kNone) return false;
    const Op& fo = m.ops[owner];
    int64_t lo, hi;
    if (fo.kind != OpKind::For || m.regions[r].args.empty() ||
        m.regions[r].args[0] != v || !for_bounds(m, I, fo, &lo, &hi) || lo > hi)
      return false;
    *out = Affine{v.v, 1, 0, lo, hi};
    return true;
  }
  const Op& op = m.ops[d];
  if (op.kind == OpKind::Copy && op.n_in == 1)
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
  switch (op.kind) {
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
    case OpKind::Copy:
      return true;
    case OpKind::CallKernel: {
      const KernelSite& s = m.sites[op.aux];
      return (KernelCall)op.sub == KernelCall::Forward &&
             s.forward != nullptr && !stateful_kernel(m, op);
    }
    default:
      return false;
  }
}

// A control op whose regions hold only pure ops (and Yields), none of
// which may throw unless `allow_throw`.
bool pure_subtree(const Module& m, const Op& op, bool allow_throw) {
  for (int k = 0; k < op.n_regions; ++k)
    for (uint32_t oi : m.region(op, k).ops) {
      const Op& x = m.ops[oi];
      if (x.kind == OpKind::Yield) continue;
      if (!allow_throw && (x.flags & kMayThrow)) return false;
      if (is_control(x.kind)) {
        if (x.kind == OpKind::For && (x.law & kForReverse)) return false;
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
    walk_regions(m, op.first_region + (uint32_t)k, [&](uint32_t r) {
      for (ValueId a : m.regions[r].args) inside.insert(a.v);
      for (uint32_t oi : m.regions[r].ops) {
        const Op& x = m.ops[oi];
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

int prove_no_throw(Module& m, uint32_t fn_idx, PassStats* st) {
  const FnInfo I = analyze(m, fn_idx);
  vector<uint8_t> drop(m.ops.size(), 0);
  int changed = 0;
  for (uint32_t oi : I.ops) {
    Op& op = m.ops[oi];
    switch (op.kind) {
      case OpKind::CheckIndex: {
        Affine a;
        if (affine_of(m, I, m.in(op, 0), &a) && a.lo() >= 1 &&
            a.hi() <= (int64_t)op.aux) {
          drop[oi] = 1;
          ++changed;
        }
        break;
      }
      case OpKind::Extract: {
        if (!(op.flags & kMayThrow)) break;
        const Type& t = m.type(m.in(op, 0));
        if (element_index_in_range(m, I, op, 1, op.n_in - 1, t)) {
          op.flags = (uint8_t)(op.flags & ~kMayThrow);
          ++changed;
        }
        break;
      }
      case OpKind::Insert: {
        if (!(op.flags & kMayThrow)) break;
        const Type& t = m.type(m.in(op, 0));
        const int n_idx = op.n_in - 2;
        const ValueId v = m.in(op, op.n_in - 1);
        if (n_idx == 1 && m.type(m.in(op, 1)).rank >= 1) {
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
        op.flags = (uint8_t)(op.flags & ~kMayThrow);
        ++changed;
        break;
      }
      case OpKind::Gather:
      case OpKind::ScatterAdd: {
        if (!(op.flags & kMayThrow)) break;
        const ValueId idx = m.in(op, 1);
        const int64_t size = op.kind == OpKind::Gather ? len(m, m.in(op, 0))
                                                       : len(m, m.out(op, 0));
        const double* p = const_data(m, I, idx);
        if (!p) break;
        bool ok = true;
        for (int64_t k = 0, n = len(m, idx); ok && k < n; ++k)
          ok = p[k] == std::trunc(p[k]) && p[k] >= 0 && p[k] < size;
        if (op.kind == OpKind::Gather && (op.law & kGatherRun))
          ok = ok && p[0] + (double)len(m, m.out(op, 0)) <= (double)size;
        if (op.kind == OpKind::ScatterAdd) {
          const int64_t lv = len(m, m.in(op, 2));
          ok = ok && (lv == 1 || lv >= len(m, idx));
        }
        if (!ok) break;
        op.flags = (uint8_t)(op.flags & ~kMayThrow);
        ++changed;
        break;
      }
      case OpKind::Binary: {
        const BinaryOp b = (BinaryOp)op.sub;
        if (!(op.flags & kMayThrow) ||
            (b != BinaryOp::IDiv && b != BinaryOp::IMod))
          break;
        const double* p = const_data(m, I, m.in(op, 1));
        if (!p) break;
        bool ok = true;
        for (int64_t k = 0, n = len(m, m.in(op, 1)); ok && k < n; ++k)
          ok = p[k] != 0.0 && p[k] == std::trunc(p[k]);
        if (!ok) break;
        op.flags = (uint8_t)(op.flags & ~kMayThrow);
        ++changed;
        break;
      }
      case OpKind::Cast: {
        // ToI32 of an I1 (0 or 1) is never NaN or out of range.
        if (!(op.flags & kMayThrow) || (CastOp)op.sub != CastOp::ToI32 ||
            m.type(m.in(op, 0)).elem != Elem::I1)
          break;
        op.flags = (uint8_t)(op.flags & ~kMayThrow);
        ++changed;
        break;
      }
      default:
        break;
    }
  }
  const int dropped = drop_ops(m, fn_idx, drop);
  if (st) st->ops_removed += dropped;
  return changed;
}

// ---------------------------------------------------------------------------
// Algebraic identities

int algebraic_identities(Module& m, uint32_t fn_idx, FpMode mode,
                         PassStats* st) {
  const FnInfo I = analyze(m, fn_idx);
  Remap rm;
  vector<std::pair<uint32_t, uint32_t>> const_replace;  // (op, new const op)
  int n = 0;
  // `out` takes the value of `x`: same shape, and an adjoint grouping the
  // mode allows (a single-use x receives exactly what out would have).
  auto forward_to = [&](ValueId out, ValueId x) {
    if (!same_shape(m.type(out), m.type(x))) return false;
    if (!may_regroup(I, mode, x) && I.n_uses(x) != 1) return false;
    rm.set(out, x);
    ++n;
    return true;
  };
  for (uint32_t oi : I.ops) {
    const Op op = m.ops[oi];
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
            if (const_all(m, I, b, 1.0) && may_regroup(I, mode, a))
              forward_to(y, a);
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
        const uint32_t d = I.def(m.in(op, 0));
        if (d == kNone) break;
        const Op& inner = m.ops[d];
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
        // Ne(Cast<ToI32>(b), 0) is b for an I1 b: the cast gives 0 or 1,
        // so it cannot throw, and the comparison gives b back. Lowering
        // emits this chain for a Stan condition that is itself a
        // comparison.
        if ((CmpOp)op.sub != CmpOp::Ne) break;
        for (int side = 0; side < 2; ++side) {
          const ValueId c = m.in(op, side), z = m.in(op, 1 - side);
          if (!const_all(m, I, z, 0.0)) continue;
          const uint32_t d = I.def(c);
          if (d == kNone) continue;
          const Op& cast = m.ops[d];
          if (cast.kind != OpKind::Cast || (CastOp)cast.sub != CastOp::ToI32)
            continue;
          const ValueId b = m.in(cast, 0);
          if (m.type(b).elem != Elem::I1) continue;
          if (forward_to(y, b)) break;
        }
        break;
      }
      default:
        break;
    }
  }
  if (!const_replace.empty()) {
    std::unordered_map<uint32_t, uint32_t> by_op(const_replace.begin(),
                                                 const_replace.end());
    vector<uint32_t> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](uint32_t r) { regions.push_back(r); });
    for (uint32_t r : regions)
      for (uint32_t& oi : m.regions[r].ops) {
        const auto it = by_op.find(oi);
        if (it != by_op.end()) oi = it->second;
      }
  }
  apply_remap(m, fn_idx, rm);
  if (st) st->algebraic_rewrites += n;
  return n;
}

// A constant vector whose elements are all equal, read by an elementwise
// op that broadcasts a scalar, becomes a scalar constant there.
int scalarize_uniform_constants(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, ValueId> scalar_of;
  vector<std::pair<uint32_t, uint32_t>> inserts;  // (before op, const op)
  int n = 0;
  for (uint32_t oi : I.ops) {
    const Op op = m.ops[oi];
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
      default:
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
    std::unordered_map<uint32_t, uint32_t> after(inserts.begin(),
                                                 inserts.end());
    vector<uint32_t> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](uint32_t r) { regions.push_back(r); });
    for (uint32_t r : regions) {
      vector<uint32_t> ops;
      for (uint32_t oi : m.regions[r].ops) {
        ops.push_back(oi);
        const auto it = after.find(oi);
        if (it != after.end()) ops.push_back(it->second);
      }
      m.regions[r].ops = std::move(ops);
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
  FoldEvaluator(Module& m, const double* data, const vector<uint32_t>& ops,
                int64_t* evals = nullptr)
      : m_(m), evals_(evals) {
    saved_storage_ = m.storage_of;
    saved_offset_ = m.val_offset;
    saved_n_ = m.n_vals;
    fn_ = (uint32_t)m.functions.size();
    region_ = (uint32_t)m.regions.size();
    m.regions.emplace_back();
    Function f;
    f.role = FunctionRole::LogProb;
    f.body = region_;
    m.functions.push_back(f);
    layout(ops);
    AdResult ad;
    ad.fwd_fn = fn_;
    runner_ = std::make_unique<InterpRunner>(m, ad);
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
  bool run(const vector<uint32_t>& ops) {
    if (evals_) *evals_ += (int64_t)ops.size();
    m_.regions[region_].ops = ops;
    const double none = 0.0;
    try {
      runner_->forward(&none);
      return true;
    } catch (...) {
      return false;
    }
  }
  const double* value(ValueId v) const {
    if (!used_[v.v])
      throw std::logic_error("StanLIR: fold value outside the evaluated ops");
    return runner_->frame().vals + m_.val_offset[v.v];
  }

 private:
  // Storage of its own for each value that `ops` (and the regions in them)
  // read or define, as layout_values gives every value; the others are
  // never run and share offset 0. A module's other values may be many and
  // large, and a frame for all of them would cost far more than the
  // folding.
  void layout(const vector<uint32_t>& ops) {
    const size_t nv = m_.types.size();
    vector<uint8_t>& used = used_;
    used.assign(nv, 0);
    std::function<void(uint32_t)> mark = [&](uint32_t oi) {
      const Op& op = m_.ops[oi];
      for (int k = 0; k < op.n_in; ++k) used[m_.in(op, k).v] = 1;
      for (int k = 0; k < op.n_out; ++k) used[m_.out(op, k).v] = 1;
      for (int r = 0; r < op.n_regions; ++r) {
        const Region& region = m_.regions[op.first_region + (uint32_t)r];
        for (ValueId a : region.args) used[a.v] = 1;
        for (uint32_t child : region.ops) mark(child);
      }
    };
    for (uint32_t oi : ops) mark(oi);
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
  uint32_t fn_ = kNone, region_ = kNone;
  vector<uint32_t> saved_storage_;
  vector<int64_t> saved_offset_;
  int64_t saved_n_ = 0;
  std::string sink_;
  std::unique_ptr<InterpRunner> runner_;
};

int fold_constants(Module& m, uint32_t fn_idx, const PassOptions& opt,
                   PassStats* st) {
  const FnInfo I = analyze(m, fn_idx);
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }
  // 1: constants only; 2: also data.
  vector<uint8_t> kind(m.types.size(), 0);
  vector<uint32_t> sources;     // Const and Arg ops to run first
  vector<uint32_t> candidates;  // outermost foldable ops, pre-order
  std::unordered_map<uint32_t, uint8_t> cand_kind;

  auto foldable_op = [&](const Op& op) {
    if (op.kind == OpKind::CheckIndex) return true;
    if (op.kind == OpKind::For && (op.law & kForReverse)) return false;
    if (is_control(op.kind)) return pure_subtree(m, op, true);
    return pure_kind(m, op);
  };
  std::function<void(uint32_t)> visit = [&](uint32_t r) {
    for (uint32_t oi : m.regions[r].ops) {
      const Op& op = m.ops[oi];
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
        cand_kind[oi] = k;
        continue;
      }
      for (int j = 0; j < op.n_regions; ++j)
        visit(op.first_region + (uint32_t)j);
    }
  };
  visit(m.functions[fn_idx].body);
  if (candidates.empty()) return 0;

  std::unordered_set<uint32_t> ok;
  vector<vector<double>> values(candidates.size());
  {
    vector<uint32_t> all = sources;
    all.insert(all.end(), candidates.begin(), candidates.end());
    FoldEvaluator ev(m, data, all);
    if (ev.run(all)) {
      ok.insert(candidates.begin(), candidates.end());
    } else {
      // Some op throws on these values: run them one at a time, skipping
      // those that read a value that could not be computed.
      ev.run(sources);
      std::unordered_set<uint32_t> failed;
      for (uint32_t oi : candidates) {
        const Op& op = m.ops[oi];
        bool deps = true;
        for (ValueId v : all_reads(m, op))
          if (failed.count(v.v)) deps = false;
        if (deps && ev.run({oi})) {
          ok.insert(oi);
          continue;
        }
        for (int j = 0; j < op.n_out; ++j) failed.insert(m.out(op, j).v);
      }
    }
    for (size_t c = 0; c < candidates.size(); ++c) {
      const uint32_t oi = candidates[c];
      if (!ok.count(oi)) continue;
      const Op& op = m.ops[oi];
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
  std::function<void(uint32_t)> mark = [&](uint32_t r) {
    for (uint32_t oi : m.regions[r].ops) {
      if (ok.count(oi)) continue;
      const Op& op = m.ops[oi];
      for (int k = 0; k < op.n_in; ++k) needed.insert(m.in(op, k).v);
      for (int j = 0; j < op.n_regions; ++j)
        mark(op.first_region + (uint32_t)j);
    }
  };
  mark(m.functions[fn_idx].body);
  for (ValueId r : m.functions[fn_idx].results) needed.insert(r.v);

  std::unordered_map<uint32_t, vector<uint32_t>> replace;
  int folded = 0;
  for (size_t c = 0; c < candidates.size(); ++c) {
    const uint32_t oi = candidates[c];
    if (!ok.count(oi)) continue;
    vector<uint32_t> consts;
    size_t at = 0;
    const Op op = m.ops[oi];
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
        if (cand_kind[oi] == 2)
          ++st->data_folded;
        else
          ++st->const_folded;
      }
    } else if (st) {
      ++st->ops_removed;
    }
    replace[oi] = std::move(consts);
  }
  vector<uint32_t> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](uint32_t r) { regions.push_back(r); });
  for (uint32_t r : regions) {
    vector<uint32_t> ops;
    for (uint32_t oi : m.regions[r].ops) {
      const auto it = replace.find(oi);
      if (it == replace.end()) {
        ops.push_back(oi);
      } else {
        ops.insert(ops.end(), it->second.begin(), it->second.end());
      }
    }
    m.regions[r].ops = std::move(ops);
  }
  return folded + (int)ok.size();
}

// ---------------------------------------------------------------------------
// Loop-invariant code motion

class Licm {
 public:
  Licm(Module& m, uint32_t fn_idx, const PassOptions& opt)
      : m_(m), I_(analyze(m, fn_idx)), mode_(opt.fp_mode), fn_(fn_idx) {}

  int run() {
    region(m_.functions[fn_].body);
    return hoisted_;
  }

 private:
  void region(uint32_t r) {
    const vector<uint32_t> ops = m_.regions[r].ops;
    vector<uint32_t> out;
    for (uint32_t oi : ops) {
      const Op op = m_.ops[oi];
      for (int k = 0; k < op.n_regions; ++k)
        region(op.first_region + (uint32_t)k);
      if (is_loop(op.kind) &&
          !(op.kind == OpKind::For && (op.law & kForReverse))) {
        const vector<uint32_t> up = hoist(oi);
        out.insert(out.end(), up.begin(), up.end());
      }
      out.push_back(oi);
    }
    m_.regions[r].ops = std::move(out);
  }

  // Hoists what it can out of loop `li`; returns the hoisted ops in order.
  vector<uint32_t> hoist(uint32_t li) {
    const Op loop = m_.ops[li];
    std::unordered_set<uint32_t> inside;
    for (int k = 0; k < loop.n_regions; ++k)
      walk_regions(m_, loop.first_region + (uint32_t)k, [&](uint32_t r) {
        for (ValueId a : m_.regions[r].args) inside.insert(a.v);
        for (uint32_t oi : m_.regions[r].ops) {
          const Op& x = m_.ops[oi];
          for (int j = 0; j < x.n_out; ++j) inside.insert(m_.out(x, j).v);
        }
      });
    bool runs_once = false, folds = true;
    if (loop.kind == OpKind::For) {
      int64_t lo, hi;
      runs_once = for_bounds(m_, I_, loop, &lo, &hi) && lo <= hi;
      // An active value leaves only a loop whose trips' adjoints the
      // reverse AD folds compensated (at least kFoldMinTerms trips; a While
      // has an unknown count, which folds). Below that, the hoisted value's
      // adjoint would be a plain sum of the trips' adjoints, measured
      // beyond the default tier from about 100 trips (test_stanlir_passes,
      // licm_active_trips_*), where the loop's per-trip products are not.
      folds = runs_once && hi - lo + 1 >= kFoldMinTerms;
    }
    vector<uint32_t> up;
    for (int k = 0; k < loop.n_regions; ++k) {
      const uint32_t r = loop.first_region + (uint32_t)k;
      // A While's before region runs at least once; its after region and
      // a For body with unknown or empty bounds may not run.
      const bool first_runs = loop.kind == OpKind::While ? k == 0 : runs_once;
      const bool active_out = loop.kind == OpKind::While ? k == 0 : folds;
      bool barrier = !first_runs;
      vector<uint32_t> keep;
      for (uint32_t oi : m_.regions[r].ops) {
        const Op& op = m_.ops[oi];
        if (op.kind != OpKind::Yield &&
            can_hoist(op, inside, barrier, active_out)) {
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
      }
      m_.regions[r].ops = std::move(keep);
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
  void lift_consts(uint32_t if_oi, std::unordered_set<uint32_t>& inside,
                   vector<uint32_t>& up) {
    const Op op = m_.ops[if_oi];
    for (int k = 0; k < op.n_regions; ++k) {
      const uint32_t r = op.first_region + (uint32_t)k;
      vector<uint32_t> keep;
      for (uint32_t oi : m_.regions[r].ops) {
        const Op& x = m_.ops[oi];
        if (x.kind == OpKind::Const && !(x.flags & (kEffect | kMayThrow))) {
          up.push_back(oi);
          for (int j = 0; j < x.n_out; ++j) inside.erase(m_.out(x, j).v);
          ++hoisted_;
          continue;
        }
        if (x.kind == OpKind::If) lift_consts(oi, inside, up);
        keep.push_back(oi);
      }
      m_.regions[r].ops = std::move(keep);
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
  bool active_may_leave(ValueId v, bool runs) const {
    return !I_.act(v) || mode_ == FpMode::Fast || runs;
  }

  bool can_hoist(const Op& op, const std::unordered_set<uint32_t>& inside,
                 bool barrier, bool runs) const {
    bool throws = (op.flags & kMayThrow) != 0;
    if (op.kind == OpKind::CheckIndex) {
      throws = true;
    } else if (is_control(op.kind)) {
      if (op.kind == OpKind::For && (op.law & kForReverse)) return false;
      if (!pure_subtree(m_, op, false)) return false;
    } else if (!pure_kind(m_, op)) {
      return false;
    }
    if (throws && barrier) return false;
    // A static read of an active container (an Extract at constant
    // indices) is a load: moving it saves nothing, and the vectorizer reads
    // such Extracts in the loop as elements at known indices, for a lane
    // Gather or an interleaved chain. As in Cse (PR #755), it stays next
    // to its reader outside Fast.
    if (mode_ != FpMode::Fast && op.kind == OpKind::Extract && op.n_out == 1 &&
        I_.act(m_.out(op, 0))) {
      bool static_read = true;
      for (int k = 1; static_read && k < op.n_in; ++k)
        static_read = const_data(m_, I_, m_.in(op, k)) != nullptr;
      if (static_read) return false;
    }
    for (int j = 0; j < op.n_out; ++j)
      if (!active_may_leave(m_.out(op, j), runs)) return false;
    for (ValueId v : all_reads(m_, op))
      if (inside.count(v.v)) return false;
    return true;
  }

  Module& m_;
  FnInfo I_;
  FpMode mode_;
  uint32_t fn_;
  int hoisted_ = 0;
};

// ---------------------------------------------------------------------------
// Dead code, control folding and loop-carried values

bool dce_root(const Op& op) {
  if (op.flags & (kEffect | kMayThrow)) return true;
  switch (op.kind) {
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::Rng:
    case OpKind::CheckIndex:
    case OpKind::TapePushF64:
    case OpKind::TapePushBit:
    case OpKind::TapePushTrip:
    case OpKind::TapePopF64:
    case OpKind::TapePopBit:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadF64:
    case OpKind::TapeReadBit:
    case OpKind::TapeReadTrip:
    case OpKind::AdjAccum:
    case OpKind::AdjZero:
      return true;
    default:
      return false;
  }
}

// Live values of the ops in `ops` (pre-order, with nested ops), given
// `live` on entry; marks live_op. A live control op makes every operand of
// its Yields live. `root` says which ops are live whatever reads them.
void liveness(const Module& m, const vector<uint32_t>& ops,
              vector<uint8_t>& live_op, vector<uint8_t>& live_val,
              bool (*root)(const Op&) = dce_root) {
  std::function<bool(const Op&)> nested_live = [&](const Op& op) {
    for (int k = 0; k < op.n_regions; ++k)
      for (uint32_t oi : m.region(op, k).ops)
        if (m.ops[oi].kind != OpKind::Yield && live_op[oi]) return true;
    return false;
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t p = ops.size(); p-- > 0;) {
      const uint32_t oi = ops[p];
      const Op& op = m.ops[oi];
      if (live_op[oi] || op.kind == OpKind::Yield) continue;
      bool live = root(op);
      for (int k = 0; !live && k < op.n_out; ++k)
        live = live_val[m.out(op, k).v] != 0;
      if (!live && is_control(op.kind)) live = nested_live(op);
      if (!live) continue;
      live_op[oi] = 1;
      changed = true;
      for (int k = 0; k < op.n_in; ++k) live_val[m.in(op, k).v] = 1;
      for (int r = 0; r < op.n_regions; ++r) {
        const Op* y = yield_of(m, m.region(op, r));
        for (int k = 0; y && k < y->n_in; ++k) live_val[m.in(*y, k).v] = 1;
      }
    }
  }
}

int dead_code(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx);
  vector<uint8_t> live_op(m.ops.size(), 0), live_val(m.types.size(), 0);
  for (ValueId r : m.functions[fn_idx].results) live_val[r.v] = 1;
  liveness(m, I.ops, live_op, live_val);
  vector<uint8_t> drop(m.ops.size(), 0);
  for (uint32_t oi : I.ops)
    if (m.ops[oi].kind != OpKind::Yield && !live_op[oi]) drop[oi] = 1;
  return drop_ops(m, fn_idx, drop);
}

int copy_propagate(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx);
  Remap rm;
  int n = 0;
  for (uint32_t oi : I.ops) {
    const Op& op = m.ops[oi];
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
  const FnInfo I = analyze(m, fn_idx);
  Remap rm;
  int n = 0;
  // Whether `v` is a constant scalar, looking through the renames made so
  // far.
  auto cval = [&](ValueId v, double* x) {
    return const_scalar(m, I, rm.get(v), x);
  };
  std::function<void(uint32_t)> region = [&](uint32_t r) {
    const vector<uint32_t> ops = m.regions[r].ops;
    vector<uint32_t> out;
    auto inline_region = [&](uint32_t inner) {
      region(inner);
      for (uint32_t oi : m.regions[inner].ops)
        if (m.ops[oi].kind != OpKind::Yield) out.push_back(oi);
      return yield_of(m, m.regions[inner]);
    };
    for (uint32_t oi : ops) {
      const Op op = m.ops[oi];
      double c;
      if (op.kind == OpKind::If && op.n_regions == 2 && cval(m.in(op, 0), &c)) {
        const Op* y = inline_region(op.first_region + (c != 0.0 ? 0u : 1u));
        for (int k = 0; y && k < op.n_out && k < y->n_in; ++k)
          rm.set(m.out(op, k), m.in(*y, k));
        ++n;
        if (st) ++st->branches_folded;
        continue;
      }
      double lo, hi;
      if (op.kind == OpKind::For && !(op.law & kForReverse) &&
          cval(m.in(op, 0), &lo) && cval(m.in(op, 1), &hi)) {
        const double trip = hi - lo + 1;
        const Region& body = m.region(op, 0);
        if (trip <= 0) {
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
          const Op* y = inline_region(op.first_region);
          for (int k = 0; y && k < op.n_out && k < y->n_in; ++k)
            rm.set(m.out(op, k), m.in(*y, k));
          ++n;
          if (st) ++st->branches_folded;
          continue;
        }
      }
      if (op.kind == OpKind::While && op.n_regions == 2) {
        const Region& before = m.region(op, 0);
        const Op* yb = yield_of(m, before);
        double cond;
        if (yb && yb->n_in >= 1 && cval(m.in(*yb, 0), &cond) && cond == 0.0) {
          for (int k = 0; k < op.n_in && (size_t)k < before.args.size(); ++k)
            rm.set(before.args[(size_t)k], m.in(op, k));
          const Op* y = inline_region(op.first_region);
          for (int j = 0; y && j < op.n_out && j + 1 < y->n_in; ++j)
            rm.set(m.out(op, j), m.in(*y, j + 1));
          ++n;
          if (st) ++st->branches_folded;
          continue;
        }
      }
      for (int k = 0; k < op.n_regions; ++k)
        region(op.first_region + (uint32_t)k);
      out.push_back(oi);
    }
    m.regions[r].ops = std::move(out);
  };
  region(m.functions[fn_idx].body);
  apply_remap(m, fn_idx, rm);
  return n;
}

// The ops of a region and its nested regions, pre-order.
vector<uint32_t> subtree_ops(const Module& m, uint32_t r) {
  vector<uint32_t> ops;
  walk_region(m, r, [&](uint32_t oi, uint32_t) { ops.push_back(oi); });
  return ops;
}

// Live values of region `r` (and nested regions) when `seeds` are live.
vector<uint8_t> region_live(const Module& m, uint32_t r,
                            const vector<ValueId>& seeds) {
  vector<uint8_t> live_op(m.ops.size(), 0), live_val(m.types.size(), 0);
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
  const FnInfo I = analyze(m, fn_idx);
  int pruned = 0;
  for (uint32_t oi : I.ops) {
    const Op op = m.ops[oi];
    if (op.kind == OpKind::For && !(op.law & kForReverse)) {
      const uint32_t rb = op.first_region;
      const uint32_t yi =
          m.regions[rb].ops.empty() ? kNone : m.regions[rb].ops.back();
      if (yi == kNone || m.ops[yi].kind != OpKind::Yield) continue;
      const size_t n = op.n_out;
      if (m.regions[rb].args.size() != n + 1 || m.ops[yi].n_in != n) continue;
      vector<uint8_t> need(n, 0);
      for (size_t k = 0; k < n; ++k) need[k] = I.n_uses(m.out(op, (int)k)) > 0;
      for (bool changed = true; changed;) {
        changed = false;
        vector<ValueId> seeds;
        for (size_t k = 0; k < n; ++k)
          if (need[k]) seeds.push_back(m.in(m.ops[yi], (int)k));
        const vector<uint8_t> live = region_live(m, rb, seeds);
        for (size_t k = 0; k < n; ++k)
          if (!need[k] && live[m.regions[rb].args[k + 1].v]) {
            need[k] = 1;
            changed = true;
          }
      }
      const int dead = (int)std::count(need.begin(), need.end(), 0);
      if (dead == 0) continue;
      set_ins(m, oi, keep_mask(ins_of(m, op), need, 2));
      set_outs(m, oi, keep_mask(outs_of(m, op), need));
      m.regions[rb].args = keep_mask(m.regions[rb].args, need, 1);
      set_ins(m, yi, keep_mask(ins_of(m, m.ops[yi]), need));
      pruned += dead;
    } else if (op.kind == OpKind::While && op.n_regions == 2) {
      const uint32_t rb = op.first_region, ra = rb + 1;
      if (m.regions[rb].ops.empty() || m.regions[ra].ops.empty()) continue;
      const uint32_t yb = m.regions[rb].ops.back(),
                     ya = m.regions[ra].ops.back();
      if (m.ops[yb].kind != OpKind::Yield || m.ops[ya].kind != OpKind::Yield)
        continue;
      const size_t nc = op.n_in, nf = op.n_out;
      if (m.regions[rb].args.size() != nc || m.ops[ya].n_in != nc ||
          m.regions[ra].args.size() != nf || m.ops[yb].n_in != nf + 1)
        continue;
      vector<uint8_t> need_c(nc, 0), need_f(nf, 0);
      for (size_t j = 0; j < nf; ++j)
        need_f[j] = I.n_uses(m.out(op, (int)j)) > 0;
      for (bool changed = true; changed;) {
        changed = false;
        vector<ValueId> sb{m.in(m.ops[yb], 0)}, sa;
        for (size_t j = 0; j < nf; ++j)
          if (need_f[j]) sb.push_back(m.in(m.ops[yb], (int)j + 1));
        for (size_t k = 0; k < nc; ++k)
          if (need_c[k]) sa.push_back(m.in(m.ops[ya], (int)k));
        const vector<uint8_t> lb = region_live(m, rb, sb);
        const vector<uint8_t> la = region_live(m, ra, sa);
        for (size_t j = 0; j < nf; ++j)
          if (!need_f[j] && la[m.regions[ra].args[j].v]) {
            need_f[j] = 1;
            changed = true;
          }
        for (size_t k = 0; k < nc; ++k)
          if (!need_c[k] && lb[m.regions[rb].args[k].v]) {
            need_c[k] = 1;
            changed = true;
          }
      }
      const int dead = (int)std::count(need_c.begin(), need_c.end(), 0) +
                       (int)std::count(need_f.begin(), need_f.end(), 0);
      if (dead == 0) continue;
      set_ins(m, oi, keep_mask(ins_of(m, op), need_c));
      set_outs(m, oi, keep_mask(outs_of(m, op), need_f));
      m.regions[rb].args = keep_mask(m.regions[rb].args, need_c);
      m.regions[ra].args = keep_mask(m.regions[ra].args, need_f);
      set_ins(m, yb, keep_mask(ins_of(m, m.ops[yb]), need_f, 1));
      set_ins(m, ya, keep_mask(ins_of(m, m.ops[ya]), need_c));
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

void push_type(vector<uint64_t>& key, const Type& t) {
  key.push_back(
      (uint64_t)t.elem | (uint64_t)t.rank << 8 | (uint64_t)t.layout << 16 |
      (uint64_t)(t.flags & kStaticVar) << 24 | (uint64_t)t.size_class << 32);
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
        I_(analyze(m, fn_idx)),
        mode_(opt.fp_mode),
        fn_(fn_idx),
        drop_(m.ops.size(), 0) {}

  int run() {
    const uint32_t body = m_.functions[fn_].body;
    scope(body);
    if (mode_ == FpMode::Default && whole_values()) {
      // The term phases rewrite operands in place and record their merges
      // in rm_ and drop_: keep what the value walk left, to run them again
      // when a merge would leave a mixed sum (block_mixed).
      vector<ValueId> operands;
      for (uint32_t oi : I_.ops) {
        const Op& op = m_.ops[oi];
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
        for (uint32_t oi : I_.ops) {
          const Op& op = m_.ops[oi];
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
  void scope(uint32_t r) {
    vector<vector<uint64_t>> added;
    ops(r, added);
    for (const auto& k : added) table_.erase(k);
  }

  void ops(uint32_t r, vector<vector<uint64_t>>& added) {
    for (uint32_t oi : m_.regions[r].ops) {
      if (drop_[oi]) continue;
      const Op& op = m_.ops[oi];
      for (int k = 0; k < op.n_in; ++k) {
        ValueId& v = m_.operands[op.first_in + (uint32_t)k];
        v = rm_.get(v);
      }
      // Every region sees the scope around the op. A While's after region
      // does not see its before region: build_reverse_ad passes values
      // between the two only through the before region's Yield.
      if (op.n_regions > 0) {
        for (int k = 0; k < op.n_regions; ++k)
          scope(op.first_region + (uint32_t)k);
        continue;
      }
      if (phase_ != Phase::Values) {
        term(oi, added);
        continue;
      }
      vector<uint64_t> key;
      bool guarded = false;
      if (!make_key(op, key, false, &guarded)) continue;
      const auto found = table_.find(key);
      if (found == table_.end()) {
        table_.emplace(key, oi);
        added.push_back(std::move(key));
        continue;
      }
      if (guarded && !adjoint_free_merge(found->second, oi)) continue;
      const Op& keep = m_.ops[found->second];
      for (int j = 0; j < op.n_out; ++j) {
        rm_.set(m_.out(op, j), m_.out(keep, j));
        if (!sink_.empty()) sink_[m_.out(keep, j).v] |= sink_[m_.out(op, j).v];
      }
      drop_[oi] = 1;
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
  bool adjoint_free_merge(uint32_t keep, uint32_t y) {
    const uint32_t r = I_.op_region[keep];
    if (r != I_.op_region[y] || I_.op_pos[y] <= I_.op_pos[keep] ||
        I_.op_pos[y] - I_.op_pos[keep] > kAdjointFreeSpan)
      return false;
    if (sink_.empty()) find_sinks();
    auto reaches = [&](uint32_t oi) {
      const Op& op = m_.ops[oi];
      if (op.n_regions || op.kind == OpKind::TargetAdd) return true;
      for (int j = 0; j < op.n_out; ++j)
        if (sink_[m_.out(op, j).v]) return true;
      return false;
    };
    if (reaches(keep) && reaches(y)) return false;
    const vector<uint32_t>& ops = m_.regions[r].ops;
    for (uint32_t p = I_.op_pos[keep] + 1; p < I_.op_pos[y]; ++p)
      if (!drop_[ops[p]] && reaches(ops[p])) return false;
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
    for (uint32_t oi : I_.ops) {
      const Op& op = m_.ops[oi];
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
    return I_.op_region[I_.users[v.v][0].first] == I_.region_of(v);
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
      const Op& op = m_.ops[I_.ops[p]];
      if (op.n_out != 1) continue;
      const ValueId y = m_.out(op, 0);
      if (!I_.act(y) || !f64(m_, y) || I_.n_uses(y) == 0 ||
          I_.n_uses(y) != I_.users[y.v].size())
        continue;
      bool whole = true, top = true;
      for (const auto& use : I_.users[y.v]) {
        const Op& u = m_.ops[use.first];
        if (u.kind == OpKind::TargetAdd && u.n_in == 1) continue;
        top = false;
        whole = whole && u.kind == OpKind::Binary &&
                (BinaryOp)u.sub == BinaryOp::Add && u.law == 0 && u.n_in == 2 &&
                u.n_out == 1 && len(m_, y) == 1 && len(m_, m_.out(u, 0)) == 1 &&
                (flags_[m_.out(u, 0).v] & kWhole);
      }
      bool reach = whole;
      if (!reach && single(y)) {
        const Op& u = m_.ops[I_.users[y.v][0].first];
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
  int64_t element(uint32_t oi) const {
    const Op& op = m_.ops[oi];
    if (op.kind != OpKind::Extract || op.n_in < 2) return -1;
    return const_flat_index(m_, I_, op, 1, op.n_in - 1, m_.type(m_.in(op, 0)));
  }

  // Whether the Extract `oi`, whose index is affine in a loop index, reads
  // flat element `e` on no trip. With e = -1: whether `oi` is such an
  // Extract.
  bool misses(uint32_t oi, int64_t e) const {
    const Op& op = m_.ops[oi];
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
  bool merged_member(uint32_t oi, std::unordered_map<uint32_t, bool>& memo) {
    const auto it = memo.find(oi);
    if (it != memo.end()) return it->second;
    const Op& op = m_.ops[oi];
    bool r = false;
    if (op.n_out == 1) {
      const ValueId y = m_.out(op, 0);
      r = kept_.count(y.v) != 0;
      if (!r && single(y)) r = merged_member(I_.users[y.v][0].first, memo);
    }
    memo[oi] = r;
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
    auto merged = [&](uint32_t oi) {
      return (drop_[oi] && !before[oi]) || merged_member(oi, memo);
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
      vector<std::pair<uint32_t, Tally>> affine;
    };
    std::map<std::pair<uint32_t, uint32_t>, Reads> reads;
    auto reads_of = [&](ValueId x, uint32_t r) -> const Reads& {
      const auto [it, fresh] = reads.try_emplace({x.v, r});
      Reads& R = it->second;
      if (!fresh) return R;
      uint32_t last = kNone;
      for (const auto& use : I_.users[x.v]) {
        if (use.first == last) continue;
        last = use.first;
        Tally t;
        if (merged(use.first))
          t.lumped = 1;
        else
          t.sequential = I_.op_region[use.first] == r ? 1 : kMixedLoop;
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
    for (uint32_t oi : I_.ops) {
      if (!merged(oi)) continue;
      const Op& op = m_.ops[oi];
      const uint32_t r = I_.op_region[oi];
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
  bool in_tree(ValueId v, uint32_t r) const {
    return I_.region_of(v) == r && tree_.count(v.v) && !kept_.count(v.v) &&
           single(v);
  }

  void term(uint32_t oi, vector<vector<uint64_t>>& added) {
    const Op& op = m_.ops[oi];
    if (op.n_out != 1 || op.kind == OpKind::CheckIndex) return;
    const ValueId y = m_.out(op, 0);
    if (!(flags_[y.v] & kReach)) return;
    // A tree that reads a blocked value keeps no key, so neither it nor a
    // tree above it merges.
    for (int k = 0; k < op.n_in; ++k)
      if (blocked(m_.in(op, k), k == 0 ? element(oi) : -1)) return;
    key_.clear();
    if (!make_key(op, key_, true)) return;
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
    const ValueId keep = m_.out(m_.ops[found->second], 0);
    rm_.set(y, keep);
    kept_.insert(keep.v);
    drop_tree(oi);
  }

  void drop_tree(uint32_t oi) {
    drop_[oi] = 1;
    ++removed_;
    const Op& op = m_.ops[oi];
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId v = m_.in(op, k);
      if (in_tree(v, I_.op_region[oi])) drop_tree(I_.def(v));
    }
  }

  // With `tree`, an active output may merge, and an input in the op's tree
  // (in_tree) stands for its tree's key rather than its own value.
  // `guarded`: set when an output is active and the mode does not let it
  // regroup, so that the merge needs adjoint_free_merge.
  bool make_key(const Op& op, vector<uint64_t>& key, bool tree = false,
                bool* guarded = nullptr) const {
    if (op.kind == OpKind::CheckIndex) {
      key = {(uint64_t)op.kind, op.sub, op.aux, m_.in(op, 0).v};
      return true;
    }
    if (!pure_kind(m_, op) || op.n_out < 1) return false;
    bool all_const_idx = op.kind == OpKind::Extract;
    for (int k = 1; all_const_idx && k < op.n_in; ++k)
      all_const_idx = const_data(m_, I_, m_.in(op, k)) != nullptr;
    for (int j = 0; j < op.n_out && !tree; ++j) {
      const ValueId y = m_.out(op, j);
      // PR #755: a static read of an active value stays next to its reader.
      if (all_const_idx && I_.act(y)) return false;
      if (!may_regroup(I_, mode_, y)) {
        if (!guarded) return false;
        *guarded = true;
      }
    }
    key.push_back((uint64_t)op.kind | (uint64_t)op.sub << 16 |
                  (uint64_t)op.law << 32 |
                  (uint64_t)(op.flags & ~kMayThrow) << 40);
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
      default:
        key.push_back(op.aux);
        break;
    }
    vector<uint64_t> ins((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId v = m_.in(op, k);
      const bool sub = tree && in_tree(v, I_.op_region[&op - m_.ops.data()]);
      ins[(size_t)k] = sub ? 1ull << 63 | tree_.at(v.v) : v.v;
    }
    if (commutative(op) && ins.size() == 2 && ins[0] > ins[1])
      std::swap(ins[0], ins[1]);
    for (uint64_t v : ins) key.push_back(v);
    for (int j = 0; j < op.n_out; ++j) push_type(key, m_.type(m_.out(op, j)));
    return true;
  }

  Module& m_;
  FnInfo I_;
  FpMode mode_;
  uint32_t fn_;
  Phase phase_ = Phase::Values;
  Remap rm_;
  vector<uint8_t> drop_;
  std::unordered_map<vector<uint64_t>, uint32_t, KeyHash> table_;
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
  if (op.kind != OpKind::Insert || op.n_in < 3 || op.n_out != 1) return false;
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
bool exact_forward(const Module& m, const FnInfo& I, uint32_t w, uint32_t e) {
  const Op& ins = m.ops[w];
  const ValueId v = m.in(ins, ins.n_in - 1), x = m.out(ins, 0);
  // A function result counts as a use but has no user.
  if (I.n_uses(v) != 1 || I.n_uses(x) != I.users[x.v].size()) return false;
  const int count = ins.n_in - 2;
  const Type& t = m.type(x);
  bool read = false;
  for (const auto& u : I.users[x.v]) {
    const Op& r = m.ops[u.first];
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

int forward_stores(Module& m, uint32_t fn_idx, FpMode mode, PassStats* st) {
  const FnInfo I = analyze(m, fn_idx);
  Remap rm;
  int n = 0;
  for (uint32_t oi : I.ops) {
    const Op& e = m.ops[oi];
    if (e.kind != OpKind::Extract || e.n_out != 1) continue;
    const ValueId y = m.out(e, 0);
    const int count = e.n_in - 1;
    const Type& t = m.type(m.in(e, 0));
    ValueId src = m.in(e, 0);
    bool done = false;
    for (int guard = 0; guard < 1 << 16 && !done; ++guard) {
      const uint32_t d = I.def(src);
      if (d == kNone) break;
      const Op& w = m.ops[d];
      if (single_element_insert(m, w) && w.n_in - 2 == count &&
          same_shape(m.type(m.in(w, 0)), t)) {
        const IndexRel rel = compare_index(m, I, w, 1, e, 1, count, t);
        if (rel == IndexRel::Same) {
          const ValueId v = m.in(w, w.n_in - 1);
          if (len(m, v) == 1 && m.type(v).elem == m.type(y).elem &&
              ((may_regroup(I, mode, v) && may_regroup(I, mode, y)) ||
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
            may_regroup(I, mode, s)) {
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
        Op& c = m.ops[oi];
        const double x = m.pool[w.aux + (size_t)k];
        c.kind = OpKind::Const;
        c.sub = 0;
        c.law = 0;
        c.flags = 0;
        c.n_in = 0;
        c.aux = (uint32_t)m.pool.size();
        m.pool.push_back(x);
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
                may_regroup(I, mode, part)) {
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
    if (!done && src != m.in(e, 0) && may_regroup(I, mode, y) &&
        may_regroup(I, mode, src)) {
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
  const FnInfo I = analyze(m, fn_idx);
  vector<uint8_t> drop(m.ops.size(), 0);
  int n = 0;
  for (uint32_t oi : I.ops) {
    const Op& w2 = m.ops[oi];
    if (!single_element_insert(m, w2)) continue;
    const ValueId mid = m.in(w2, 0);
    const uint32_t d = I.def(mid);
    if (d == kNone || drop[d] || I.n_uses(mid) != 1) continue;
    const Op& w1 = m.ops[d];
    if (!single_element_insert(m, w1) || w1.n_in != w2.n_in) continue;
    const Type& t = m.type(mid);
    if (compare_index(m, I, w1, 1, w2, 1, w2.n_in - 2, t) != IndexRel::Same)
      continue;
    if (I.op_region[d] != I.op_region[oi]) continue;
    if (w1.flags & kMayThrow) {
      const vector<uint32_t>& ops = m.regions[I.op_region[oi]].ops;
      bool quiet = true;
      for (uint32_t p = I.op_pos[d] + 1; quiet && p < I.op_pos[oi]; ++p) {
        const Op& x = m.ops[ops[p]];
        quiet = !(x.flags & (kEffect | kMayThrow)) && !is_control(x.kind) &&
                x.kind != OpKind::CallKernel;
      }
      if (!quiet) continue;
    }
    m.operands[w2.first_in] = m.in(w1, 0);
    drop[d] = 1;
    ++n;
  }
  drop_ops(m, fn_idx, drop);
  if (st) st->dead_stores_elided += n;
  return n;
}

// A chain of single-use Inserts with constant indices that writes every
// element of its container becomes one Concat of the values that remain.
int concat_full_extent_stores(Module& m, uint32_t fn_idx, FpMode mode,
                              PassStats* st) {
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>>
      replace;  // tail op -> (concat op, reshape op or kNone)
  vector<uint8_t> in_chain(m.ops.size(), 0);
  int n = 0;
  for (size_t p = I.ops.size(); p-- > 0;) {
    const uint32_t tail = I.ops[p];
    const Op& top = m.ops[tail];
    if (in_chain[tail] || !single_element_insert(m, top)) continue;
    const ValueId out = m.out(top, 0);
    const Type t = m.type(out);
    const int64_t size = t.size();
    if (size < 2 || size > 4096) continue;
    vector<ValueId> at((size_t)size);
    vector<uint8_t> set((size_t)size, 0);
    int64_t covered = 0;
    vector<uint32_t> chain;
    uint32_t cur = tail;
    bool ok = true;
    while (true) {
      const Op& w = m.ops[cur];
      if (!single_element_insert(m, w) || (w.flags & kMayThrow) ||
          I.op_region[cur] != I.op_region[tail] ||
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
      const uint32_t d = I.def(base);
      if (d == kNone || I.n_uses(base) != 1) {
        ok = false;
        break;
      }
      cur = d;
    }
    if (!ok || covered != size || chain.size() < 2) continue;
    if (mode != FpMode::Fast) {
      std::unordered_set<uint32_t> seen;
      bool distinct = true;
      for (ValueId v : at)
        if (I.act(v) && !seen.insert(v.v).second) distinct = false;
      if (!distinct) continue;
    }
    for (uint32_t c : chain) in_chain[c] = 1;
    uint32_t concat, reshape = kNone;
    if (t.rank == 1) {
      concat = add_op(m, OpKind::Concat, 0, at, {out});
    } else {
      Type vt = Type::vec((int32_t)size, t.elem);
      vt.flags = (uint8_t)(t.flags & kStaticVar);
      const ValueId flat = add_value(m, vt);
      concat = add_op(m, OpKind::Concat, 0, at, {flat});
      reshape = add_op(m, OpKind::Reshape, 0, {flat}, {out});
    }
    replace[tail] = {concat, reshape};
    n += (int)chain.size() - 1;
  }
  if (replace.empty()) return 0;
  vector<uint32_t> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](uint32_t r) { regions.push_back(r); });
  for (uint32_t r : regions) {
    vector<uint32_t> ops;
    for (uint32_t oi : m.regions[r].ops) {
      const auto it = replace.find(oi);
      if (it == replace.end()) {
        ops.push_back(oi);
        continue;
      }
      ops.push_back(it->second.first);
      if (it->second.second != kNone) ops.push_back(it->second.second);
    }
    m.regions[r].ops = std::move(ops);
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

void pass_split_target_sums(Module& m, uint32_t fn_idx, const PassOptions& opt,
                            PassStats* stats) {
  if (opt.fp_mode == FpMode::Fast) {
    const FnInfo I = analyze(m, fn_idx);
    std::unordered_map<uint32_t, vector<uint32_t>> replace;
    auto plain_add = [&](ValueId v) {
      const uint32_t d = I.def(v);
      if (d == kNone) return false;
      const Op& op = m.ops[d];
      return op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add &&
             op.law == 0 && op.n_in == 2 && len(m, v) == 1 && f64(m, v) &&
             len(m, m.in(op, 0)) == 1 && len(m, m.in(op, 1)) == 1 &&
             f64(m, m.in(op, 0)) && f64(m, m.in(op, 1));
    };
    for (uint32_t oi : I.ops) {
      const Op op = m.ops[oi];
      if (op.kind != OpKind::TargetAdd || op.n_in != 1) continue;
      const ValueId x = m.in(op, 0);
      if (!plain_add(x) || I.n_uses(x) != 1) continue;
      vector<ValueId> leaves;
      std::function<void(ValueId, bool)> flatten = [&](ValueId v, bool root) {
        if (plain_add(v) && (root || I.n_uses(v) == 1)) {
          const Op& a = m.ops[I.def(v)];
          flatten(m.in(a, 0), false);
          flatten(m.in(a, 1), false);
          return;
        }
        leaves.push_back(v);
      };
      flatten(x, true);
      vector<uint32_t> adds;
      for (ValueId leaf : leaves) {
        double z;
        if (const_scalar(m, I, leaf, &z) && z == 0.0 && !std::signbit(z))
          continue;
        adds.push_back(
            add_op(m, OpKind::TargetAdd, 0, {leaf}, {}, 0, 0, op.flags));
      }
      if (stats) stats->target_terms_split += (int)leaves.size();
      replace[oi] = std::move(adds);
    }
    if (!replace.empty()) {
      vector<uint32_t> regions;
      walk_regions(m, m.functions[fn_idx].body,
                   [&](uint32_t r) { regions.push_back(r); });
      for (uint32_t r : regions) {
        vector<uint32_t> ops;
        for (uint32_t oi : m.regions[r].ops) {
          const auto it = replace.find(oi);
          if (it == replace.end())
            ops.push_back(oi);
          else
            ops.insert(ops.end(), it->second.begin(), it->second.end());
        }
        m.regions[r].ops = std::move(ops);
      }
      dead_code(m, fn_idx);
    }
  }
  // Repeated terms of one region.
  vector<uint32_t> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](uint32_t r) { regions.push_back(r); });
  for (uint32_t r : regions) {
    std::unordered_map<uint32_t, vector<size_t>> at;
    const vector<uint32_t>& ops = m.regions[r].ops;
    for (size_t p = 0; p < ops.size(); ++p) {
      const Op& op = m.ops[ops[p]];
      if (op.kind == OpKind::TargetAdd && op.n_in == 1 && f64(m, m.in(op, 0)))
        at[m.in(op, 0).v].push_back(p);
    }
    std::unordered_map<size_t, vector<uint32_t>> replace;
    std::unordered_set<size_t> gone;
    for (const auto& e : at) {
      if (e.second.size() < 2) continue;
      const ValueId v{e.first};
      const double k = (double)e.second.size();
      const auto kc = new_const(m, Type::scalar(), &k);
      Type pt = m.type(v);
      pt.flags = (uint8_t)(pt.flags & kStaticVar);
      const ValueId prod = add_value(m, pt);
      const uint32_t mul = add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Mul,
                                  {v, kc.second}, {prod});
      const uint32_t first = ops[e.second[0]];
      const uint32_t ta =
          add_op(m, OpKind::TargetAdd, 0, {prod}, {}, 0, 0, m.ops[first].flags);
      replace[e.second[0]] = {kc.first, mul, ta};
      for (size_t q = 1; q < e.second.size(); ++q) gone.insert(e.second[q]);
      if (stats) stats->target_terms_scaled += (int)e.second.size() - 1;
    }
    if (replace.empty()) continue;
    vector<uint32_t> out;
    for (size_t p = 0; p < ops.size(); ++p) {
      if (gone.count(p)) continue;
      const auto it = replace.find(p);
      if (it == replace.end())
        out.push_back(ops[p]);
      else
        out.insert(out.end(), it->second.begin(), it->second.end());
    }
    m.regions[r].ops = std::move(out);
  }
}

int pass_sum_density_runs(Module& m, uint32_t fn_idx, PassStats* stats) {
  const uint32_t body = m.functions[fn_idx].body;
  const FnInfo I = analyze(m, fn_idx);
  // The density call that defines a TargetAdd's term, when the term is a
  // scalar that only that TargetAdd reads.
  const auto density_term = [&](const Op& ta, uint32_t* site) {
    if (ta.kind != OpKind::TargetAdd || ta.n_in != 1) return false;
    const ValueId x = m.in(ta, 0);
    if (len(m, x) != 1 || !f64(m, x) || I.n_uses(x) != 1) return false;
    const uint32_t d = I.def(x);
    if (d == kNone || I.op_region[d] != body) return false;
    const Op& call = m.ops[d];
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
  const auto adds_to_target = [&](uint32_t oi) {
    bool found = false;
    for (uint16_t k = 0; k < m.ops[oi].n_regions; ++k)
      walk_region(m, m.ops[oi].first_region + k, [&](uint32_t x, uint32_t) {
        if (m.ops[x].kind == OpKind::TargetAdd) found = true;
      });
    return found;
  };
  const vector<uint32_t> ops = m.regions[body].ops;
  // The longest chain of body ops that leads to each op. The trips of a loop
  // that a vector call could stand for compute their terms the same way, so
  // the terms are equally deep; a term that a value carried from trip to
  // trip reaches is deeper on every trip.
  std::unordered_map<uint32_t, int64_t> depth;
  for (uint32_t oi : ops) {
    int64_t d = 0;
    const Op& op = m.ops[oi];
    for (int k = 0; k < op.n_in; ++k) {
      const auto it = depth.find(I.def(m.in(op, k)));
      if (it != depth.end()) d = std::max(d, it->second + 1);
    }
    depth[oi] = d;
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
    const Op& op = m.ops[ops[p]];
    if (op.kind == OpKind::TargetAdd) {
      uint32_t site = 0;
      if (!density_term(op, &site)) {
        close();
        continue;
      }
      const int64_t d = depth[I.def(m.in(op, 0))];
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
  std::unordered_map<size_t, vector<uint32_t>> replace;
  std::unordered_set<size_t> gone;
  for (const Run& run : runs) {
    uint8_t flags = 0;
    for (ValueId t : run.terms)
      flags |= (uint8_t)(m.type(t).flags & kStaticVar);
    Type st = Type::scalar();
    st.flags = flags;
    vector<uint32_t> emitted;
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
    const uint32_t last = ops[run.at.back()];
    emitted.push_back(
        add_op(m, OpKind::TargetAdd, 0, {total}, {}, 0, 0, m.ops[last].flags));
    for (size_t k = 0; k + 1 < run.at.size(); ++k) gone.insert(run.at[k]);
    replace[run.at.back()] = std::move(emitted);
    if (stats) stats->target_terms_summed += (int)run.terms.size();
  }
  vector<uint32_t> out;
  for (size_t p = 0; p < ops.size(); ++p) {
    if (gone.count(p)) continue;
    const auto it = replace.find(p);
    if (it == replace.end())
      out.push_back(ops[p]);
    else
      out.insert(out.end(), it->second.begin(), it->second.end());
  }
  m.regions[body].ops = std::move(out);
  return (int)runs.size();
}

void pass_fuse_gp_diagonal_updates(Module& m, uint32_t fn_idx,
                                   PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
  vector<uint8_t> drop(m.ops.size(), 0);
  // op -> ops to emit in its place (the fused kernel, maybe a constant).
  std::unordered_map<uint32_t, vector<uint32_t>> replace;
  Remap rm;
  int fused = 0;
  // `j` is the jitter if it is a scalar F64 that the kernel at `ki` can
  // read: defined before it, or a constant that can be cloned before it.
  // Returns the value to pass (kNone: unusable) and appends a clone op.
  auto jitter_for = [&](ValueId j, uint32_t ki, vector<uint32_t>& pre) {
    if (len(m, j) != 1 || !f64(m, j)) return ValueId{};
    const uint32_t d = I.def(j);
    const uint32_t kr = I.op_region[ki];
    if (d == kNone) {
      // A parameter or a region argument of an enclosing region.
      const uint32_t r = I.region_of(j);
      if (r != kNone && I.within(kr, r)) return j;
      return ValueId{};
    }
    const uint32_t jr = I.op_region[d];
    if (jr == kr ? I.op_pos[d] < I.op_pos[ki] : (I.within(kr, jr) && jr != kr))
      return j;
    if (m.ops[d].kind == OpKind::Const) {
      const auto c = new_const(m, m.type(j), m.pool.data() + m.ops[d].aux);
      pre.push_back(c.first);
      return c.second;
    }
    return ValueId{};
  };
  for (uint32_t ki : I.ops) {
    const Op kop = m.ops[ki];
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
    vector<uint32_t> chain_ops;
    // Pattern 1: an unrolled chain in the kernel's region.
    {
      ValueId cur = k0;
      bool ok = true;
      vector<uint32_t> ops;
      for (int64_t d = 0; ok && d < n; ++d) {
        if (I.n_uses(cur) != 2) {
          ok = false;
          break;
        }
        uint32_t ri = kNone, wi = kNone;
        for (const auto& u : I.users[cur.v]) {
          const Op& x = m.ops[u.first];
          if (x.kind == OpKind::Extract && u.second == 0)
            ri = u.first;
          else if (single_element_insert(m, x) && u.second == 0)
            wi = u.first;
        }
        if (ri == kNone || wi == kNone || I.op_region[ri] != I.op_region[ki] ||
            I.op_region[wi] != I.op_region[ki]) {
          ok = false;
          break;
        }
        const Op& rd = m.ops[ri];
        const Op& wr = m.ops[wi];
        const int64_t want = d * (n + 1);
        if (const_flat_index(m, I, rd, 1, rd.n_in - 1, kt) != want ||
            const_flat_index(m, I, wr, 1, wr.n_in - 2, kt) != want) {
          ok = false;
          break;
        }
        const ValueId sum = m.in(wr, wr.n_in - 1);
        const uint32_t ai = I.def(sum);
        ValueId other;
        if (ai == kNone || !diag_add(m.ops[ai], m.out(rd, 0), &other) ||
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
    uint32_t loop = kNone;
    if (!result.valid() && I.n_uses(k0) == 1 && I.users[k0.v].size() == 1) {
      const auto u = I.users[k0.v][0];
      const Op& f = m.ops[u.first];
      int64_t lo, hi;
      if (f.kind == OpKind::For && f.n_out == 1 && u.second == 2 &&
          for_bounds(m, I, f, &lo, &hi) && hi - lo + 1 == n &&
          m.region(f, 0).args.size() == 2) {
        const Region& body = m.region(f, 0);
        const ValueId c = body.args[1];
        const Op* y = yield_of(m, body);
        bool ok = y && y->n_in == 1;
        uint32_t ri = kNone, ai = kNone, wi = kNone;
        for (uint32_t oi : body.ops) {
          if (!ok) break;
          const Op& x = m.ops[oi];
          switch (x.kind) {
            case OpKind::Yield:
              break;
            case OpKind::Extract:
              ok = ri == kNone && m.in(x, 0) == c;
              ri = oi;
              break;
            case OpKind::Insert:
              ok = wi == kNone && single_element_insert(m, x) &&
                   m.in(x, 0) == c && m.in(*y, 0) == m.out(x, 0);
              wi = oi;
              break;
            case OpKind::Binary:
              if ((BinaryOp)x.sub == BinaryOp::Add && f64(m, m.out(x, 0))) {
                ok = ai == kNone;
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
            default:
              ok = false;
              break;
          }
        }
        ValueId other;
        ok = ok && ri != kNone && ai != kNone && wi != kNone &&
             I.n_uses(c) == 2 && I.n_uses(m.out(m.ops[wi], 0)) == 1;
        ok = ok && diag_add(m.ops[ai], m.out(m.ops[ri], 0), &other) &&
             m.in(m.ops[wi], m.ops[wi].n_in - 1) == m.out(m.ops[ai], 0);
        if (ok) {
          // Both accesses select element (i - lo, i - lo).
          const Op& rd = m.ops[ri];
          const Op& wr = m.ops[wi];
          Affine ar, aw;
          ok = flat_index_affine(m, I, rd, 1, rd.n_in - 1, kt, &ar) &&
               flat_index_affine(m, I, wr, 1, wr.n_in - 2, kt, &aw) &&
               ar.iv == body.args[0].v && aw.iv == ar.iv && ar.coef == n + 1 &&
               aw.coef == ar.coef && aw.off == ar.off &&
               ar.coef * lo + ar.off == 0;
        }
        // The jitter must not change between trips: defined outside.
        if (ok && I.within(I.region_of(other), f.first_region)) ok = false;
        if (ok) {
          jitter = other;
          result = m.out(f, 0);
          loop = u.first;
        }
      }
    }
    if (!result.valid()) continue;
    vector<uint32_t> pre;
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
    vector<ValueId> ins = ins_of(m, m.ops[ki]);
    ins.push_back(j);
    set_ins(m, ki, ins);
    m.ops[ki].aux = new_site;
    rm.set(result, k0);
    for (uint32_t c : chain_ops) drop[c] = 1;
    if (loop != kNone) drop[loop] = 1;
    if (!pre.empty()) {
      pre.push_back(ki);
      replace[ki] = std::move(pre);
    }
    ++fused;
  }
  if (!fused) return;
  if (!replace.empty()) {
    vector<uint32_t> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](uint32_t r) { regions.push_back(r); });
    for (uint32_t r : regions) {
      vector<uint32_t> ops;
      for (uint32_t oi : m.regions[r].ops) {
        const auto it = replace.find(oi);
        if (it == replace.end())
          ops.push_back(oi);
        else
          ops.insert(ops.end(), it->second.begin(), it->second.end());
      }
      m.regions[r].ops = std::move(ops);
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
    const uint32_t d = I.def(v);
    if (d == kNone || m.ops[d].kind != OpKind::Arg ||
        (int64_t)m.ops[d].aux + len(m, v) > (int64_t)m.data_pool.size())
      return nullptr;
    return m.data_pool.data() + m.ops[d].aux;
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
    default:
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
  std::unordered_map<uint32_t, vector<uint32_t>> replace;
  for (uint32_t li : I.ops) {
    const Op loop = m.ops[li];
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
    const vector<uint32_t>& bops = body.ops;
    size_t pos = 0;
    while (pos + 1 < bops.size() &&
           trip_values(m, I, m.ops[bops[pos]], iv, lo, trip, known))
      ++pos;
    vector<double> taken((size_t)trip, 1.0);
    vector<uint32_t> tops(bops.begin() + (ptrdiff_t)pos, bops.end() - 1);
    const Op& at = m.ops[bops[pos]];
    if (pos + 2 == bops.size() && at.kind == OpKind::If && at.n_out == 0 &&
        at.n_regions == 2 && m.region(at, 1).ops.size() == 1) {
      const auto it = known.find(m.in(at, 0).v);
      if (it == known.end()) continue;
      taken = it->second;
      const vector<uint32_t>& then = m.region(at, 0).ops;
      if (then.empty() || m.ops[then.back()].kind != OpKind::Yield ||
          m.ops[then.back()].n_in != 0)
        continue;
      tops.assign(then.begin(), then.end() - 1);
    }
    if (m.ops[bops.back()].kind != OpKind::Yield || m.ops[bops.back()].n_in)
      continue;
    // The term's ops read only values from outside the loop and each
    // other, and end in its one TargetAdd.
    vector<uint32_t> moved;
    uint32_t target = kNone;
    std::unordered_set<uint32_t> inside;
    bool ok = !tops.empty();
    for (uint32_t oi : tops) {
      const Op& op = m.ops[oi];
      if (target != kNone || op.n_regions) {
        ok = false;
        break;
      }
      for (int k = 0; ok && k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        const uint32_t r = I.region_of(v);
        ok = inside.count(v.v) ||
             (r != kNone && !I.within(r, loop.first_region));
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
    if (!ok || target == kNone) continue;
    int64_t k = 0;
    for (double t : taken) k += t != 0;
    vector<uint32_t> ops;
    if (k > 0) {
      ops = moved;
      const ValueId v = m.in(m.ops[target], 0);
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
        ops.push_back(add_op(m, OpKind::TargetAdd, 0, {prod}, {}, 0, 0,
                             m.ops[target].flags));
      }
    }
    replace[li] = std::move(ops);
    if (stats) stats->target_terms_scaled += (int)std::max<int64_t>(k - 1, 0);
  }
  if (replace.empty()) return 0;
  vector<uint32_t> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](uint32_t r) { regions.push_back(r); });
  for (uint32_t r : regions) {
    vector<uint32_t> ops;
    for (uint32_t oi : m.regions[r].ops) {
      const auto it = replace.find(oi);
      if (it == replace.end())
        ops.push_back(oi);
      else
        ops.insert(ops.end(), it->second.begin(), it->second.end());
    }
    m.regions[r].ops = std::move(ops);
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
      changed += algebraic_identities(m, fn_idx, opt.fp_mode, stats);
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

// ---------------------------------------------------------------------------
// Per-trip data tables

namespace {

// An op that only moves or indexes integers and data: tabling a value that
// only such ops compute saves nothing.
bool table_cheap(const Op& op) {
  switch (op.kind) {
    case OpKind::Const:
    case OpKind::Extract:
    case OpKind::Cast:
    case OpKind::CheckIndex:
      return true;
    case OpKind::Binary:
      return (BinaryOp)op.sub == BinaryOp::IAdd ||
             (BinaryOp)op.sub == BinaryOp::ISub ||
             (BinaryOp)op.sub == BinaryOp::IMul;
    default:
      return false;
  }
}

// The data-only slice of a loop body: the ops of `body`'s own region whose
// operands are the trip index `iv`, constants and data, in order. kind[v] is
// 1 for a value that is the same at every trip (constants, data) and 2 for
// one that depends on the trip. Values defined outside the body count only
// when a Const or a data Arg defines them; those defining ops are `sources`.
struct DataSlice {
  vector<uint8_t> kind;
  vector<uint32_t> sources;
  vector<uint32_t> cone;
};

DataSlice data_slice(const Module& m, const FnInfo& I, uint32_t body,
                     ValueId iv, const double* data, int64_t data_size) {
  DataSlice ds;
  ds.kind.assign(m.types.size(), 0);
  std::unordered_set<uint32_t> source_set;
  ds.kind[iv.v] = 2;
  const auto outside = [&](ValueId v) -> uint8_t {
    const uint32_t d = I.def(v);
    if (d == kNone || I.within(I.op_region[d], body)) return 0;
    const Op& op = m.ops[d];
    const bool ok =
        op.kind == OpKind::Const || (op.kind == OpKind::Arg && data &&
                                     (int64_t)op.aux + len(m, v) <= data_size);
    if (!ok) return 0;
    if (source_set.insert(d).second) ds.sources.push_back(d);
    return 1;
  };
  for (uint32_t oi : m.regions[body].ops) {
    const Op& op = m.ops[oi];
    if (op.n_regions != 0 || op.kind == OpKind::Yield ||
        (op.kind != OpKind::CheckIndex && !pure_kind(m, op)))
      continue;
    uint8_t k = 1;
    for (int j = 0; j < op.n_in && k; ++j) {
      const ValueId v = m.in(op, j);
      const uint8_t kv = ds.kind[v.v] ? ds.kind[v.v] : outside(v);
      k = kv ? std::max(k, kv) : 0;
    }
    if (!k) continue;
    for (int j = 0; j < op.n_out; ++j) ds.kind[m.out(op, j).v] = k;
    ds.cone.push_back(oi);
  }
  return ds;
}

// Splits `ops` (in program order) into the ops that read, directly or
// inside their regions, a value of `seeds` or of an earlier op that does,
// and the others, which compute the same values on every trip of a probe.
// A FoldEvaluator keeps each value in storage of its own, so it may run the
// others once before the trips: their values persist, and a throw from one
// of them leaves the loop alone as a throw on the first trip would.
void split_by_trip(const Module& m, const vector<uint32_t>& ops,
                   const vector<ValueId>& seeds, vector<uint32_t>* once,
                   vector<uint32_t>* per_trip) {
  std::unordered_set<uint32_t> variant;
  for (ValueId v : seeds) variant.insert(v.v);
  for (uint32_t oi : ops) {
    const Op& op = m.ops[oi];
    bool v = false;
    for (ValueId r : all_reads(m, op)) v = v || variant.count(r.v);
    if (v)
      for (int j = 0; j < op.n_out; ++j) variant.insert(m.out(op, j).v);
    (v ? per_trip : once)->push_back(oi);
  }
}

// One For loop's tables; returns the number of values tabled.
int table_loop(Module& m, const FnInfo& I, uint32_t for_oi,
               const PassOptions& opt, int64_t* cap_doubles, int64_t cap_evals,
               PassStats* st) {
  const Op fo = m.ops[for_oi];
  int64_t lo = 0, hi = 0;
  if (!for_bounds(m, I, fo, &lo, &hi) || hi <= lo) return 0;
  const int64_t T = hi - lo + 1;
  const uint32_t body = fo.first_region;
  const Region& R = m.regions[body];
  if (R.args.empty()) return 0;
  const ValueId iv = R.args[0];
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }

  DataSlice ds = data_slice(m, I, body, iv, data, data_size);
  vector<uint8_t>& kind = ds.kind;
  vector<uint32_t>& sources = ds.sources;
  vector<uint32_t>& cone = ds.cone;
  // The values that the trip's other work reads: a scalar that depends on
  // the trip and is computed by more than indexing.
  const auto body_def = [&](ValueId v) {
    const uint32_t d = I.def(v);
    return d != kNone && I.op_region[d] == body ? d : kNone;
  };
  std::unordered_set<uint32_t> in_cone(cone.begin(), cone.end());
  vector<ValueId> frontier;
  std::unordered_set<uint32_t> seen;
  for (uint32_t oi : R.ops) {
    if (in_cone.count(oi)) continue;
    for (ValueId v : all_reads(m, m.ops[oi])) {
      const uint32_t d = body_def(v);
      if (d == kNone || !in_cone.count(d) || kind[v.v] != 2 || len(m, v) != 1 ||
          m.type(v).elem == Elem::I1 || !seen.insert(v.v).second)
        continue;
      frontier.push_back(v);
    }
  }
  // Keep the values whose computation does more than index.
  vector<ValueId> tabled;
  for (ValueId y : frontier) {
    bool work = false;
    vector<ValueId> stack{y};
    std::unordered_set<uint32_t> visited;
    while (!stack.empty() && !work) {
      const ValueId v = stack.back();
      stack.pop_back();
      const uint32_t d = body_def(v);
      if (d == kNone || !visited.insert(d).second) continue;
      if (!table_cheap(m.ops[d])) work = true;
      for (int j = 0; j < m.ops[d].n_in; ++j)
        stack.push_back(m.in(m.ops[d], j));
    }
    if (work) tabled.push_back(y);
  }
  if (tabled.empty()) return 0;
  if (T * (int64_t)tabled.size() > *cap_doubles ||
      T * (int64_t)cone.size() > cap_evals)
    return 0;

  // Run the data-only ops once per trip, with the index as a constant.
  vector<vector<double>> table(tabled.size(), vector<double>((size_t)T));
  {
    const double first = (double)lo;
    const uint32_t iv_op = const_op_for(m, iv, &first);
    const uint32_t iv_at = m.ops[iv_op].aux;
    vector<uint32_t> run{iv_op};
    run.insert(run.end(), sources.begin(), sources.end());
    run.insert(run.end(), cone.begin(), cone.end());
    FoldEvaluator ev(m, data, run, st ? &st->probe_evals : nullptr);
    vector<uint32_t> once = sources, trip{iv_op};
    split_by_trip(m, cone, {iv}, &once, &trip);
    if (!ev.run(once)) return 0;
    for (int64_t t = 0; t < T; ++t) {
      m.pool[iv_at] = (double)(lo + t);
      // A trip that throws keeps the loop as it is: it throws at run time.
      if (!ev.run(trip)) return 0;
      for (size_t k = 0; k < tabled.size(); ++k)
        table[k][(size_t)t] = ev.value(tabled[k])[0];
    }
  }

  // Each tabled value becomes an Extract from its table at iv - lo. Every
  // trip ran without an exception, so no op of the data-only slice can
  // throw: its CheckIndex ops go, and dead_code removes the rest of the
  // slice that nothing reads any more.
  *cap_doubles -= T * (int64_t)tabled.size();
  for (uint32_t oi : cone) m.ops[oi].flags &= (uint8_t)~kMayThrow;
  const uint32_t parent = I.op_region[for_oi];
  vector<uint32_t> before;  // ops that go before the For
  vector<uint32_t> head;    // ops that go first in the body
  ValueId idx = iv;
  if (lo != 0) {
    const double l = (double)lo;
    Type ti = m.type(iv);
    const auto c = new_const(m, ti, &l);
    before.push_back(c.first);
    Type tr = m.type(iv);
    tr.flags = 0;
    idx = add_value(m, tr);
    head.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                          {iv, c.second}, {idx}));
  }
  std::unordered_map<uint32_t, uint32_t> replace;
  for (size_t k = 0; k < tabled.size(); ++k) {
    const ValueId y = tabled[k];
    Type tt = Type::vec((int32_t)T);
    tt.elem = m.type(y).elem;
    const auto c = new_const(m, tt, table[k].data());
    before.push_back(c.first);
    replace[I.def(y)] = add_op(m, OpKind::Extract, 0, {c.second, idx}, {y});
  }
  vector<uint32_t> ops = head;
  for (uint32_t oi : m.regions[body].ops) {
    const auto it = replace.find(oi);
    if (it != replace.end()) {
      ops.push_back(it->second);
    } else if (!(m.ops[oi].kind == OpKind::CheckIndex && in_cone.count(oi))) {
      ops.push_back(oi);
    }
  }
  m.regions[body].ops = std::move(ops);
  vector<uint32_t>& pops = m.regions[parent].ops;
  pops.insert(pops.begin() + I.op_pos[for_oi], before.begin(), before.end());
  if (st) st->data_tables += (int)tabled.size();
  return (int)tabled.size();
}

// Carried data tables: a For loop with constant bounds that carries values
// computed only from data, constants and its trip index next to values
// that depend on parameters (dogs: n_avoid and n_shock, which an inner
// recurrence over trials fills, next to p). fold_constants folds only
// whole ops, so it cannot fold such a loop, and table_loop tables only the
// scalars of the body's own region.
//
// A data slot is one whose initial value is a constant or data and whose
// yielded value only data ops compute. An op of the body's own region is a
// data op when it is pure (or a CheckIndex, or a control op whose regions
// hold only pure ops) and reads only the trip index, data slots,
// constants, data and data ops' values. The data ops run at compile time,
// trip by trip, with the interpreter, the data slots carried from trip to
// trip as the loop carries them; a trip that throws leaves the loop alone.
// Each data value that another op of the loop reads then comes from a
// table of its values by trip: an Extract for a scalar, a run Gather for a
// container. Those are the values that the loop computed, bit for bit, so
// the rewrite holds in every mode. The data slots' final values become
// constants, and the data slots go with the data ops that they reach,
// which no other op reads any more: the loop carries only what depends on
// parameters, which the passes after this one see as an ordinary loop.
// Data ops that no data slot reaches, such as the trip's index arithmetic,
// stay. Returns 1 when it rewrites the loop.
// pure_subtree's rule with allow_throw, which also lets CheckIndex through:
// an index check has no result and no effect but its exception.
bool data_subtree(const Module& m, const Op& op) {
  for (int k = 0; k < op.n_regions; ++k)
    for (uint32_t oi : m.region(op, k).ops) {
      const Op& x = m.ops[oi];
      if (x.kind == OpKind::Yield || x.kind == OpKind::CheckIndex) continue;
      if (is_control(x.kind)) {
        if ((x.kind == OpKind::For && (x.law & kForReverse)) ||
            !data_subtree(m, x))
          return false;
        continue;
      }
      if (!pure_kind(m, x)) return false;
    }
  return true;
}

int table_carried(Module& m, uint32_t fn_idx, const FnInfo& I, uint32_t for_oi,
                  const PassOptions& opt, int64_t* cap_doubles,
                  int64_t cap_evals, PassStats* st) {
  if (for_oi >= I.op_region.size() || I.op_region[for_oi] == kNone) return 0;
  const Op fo = m.ops[for_oi];
  int64_t lo = 0, hi = 0;
  if (!for_bounds(m, I, fo, &lo, &hi) || hi < lo || fo.n_regions != 1) return 0;
  const int64_t T = hi - lo + 1;
  const size_t k = fo.n_out;
  const uint32_t body = fo.first_region;
  if (k == 0 || fo.n_in != k + 2 || m.regions[body].args.size() != k + 1 ||
      m.regions[body].ops.empty())
    return 0;
  const vector<uint32_t> ops = m.regions[body].ops;
  const vector<ValueId> args = m.regions[body].args;
  const uint32_t yi = ops.back();
  if (m.ops[yi].kind != OpKind::Yield || m.ops[yi].n_in != k) return 0;
  const ValueId iv = args[0];
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }
  // A value defined outside the loop by a Const or a data Arg.
  vector<uint32_t> sources;
  std::unordered_set<uint32_t> source_set;
  const auto outside = [&](ValueId v) {
    const uint32_t d = I.def(v);
    if (d == kNone || I.within(I.op_region[d], body)) return false;
    const Op& op = m.ops[d];
    if (op.kind != OpKind::Const && !(op.kind == OpKind::Arg && data &&
                                      (int64_t)op.aux + len(m, v) <= data_size))
      return false;
    if (source_set.insert(d).second) sources.push_back(d);
    return true;
  };
  vector<uint8_t> slot(k, 0);
  for (size_t s = 0; s < k; ++s) slot[s] = outside(m.in(fo, (int)s + 2));
  vector<uint8_t> is_data, data_op;
  for (bool changed = true; changed;) {
    changed = false;
    is_data.assign(m.types.size(), 0);
    is_data[iv.v] = 1;
    for (size_t s = 0; s < k; ++s)
      if (slot[s]) is_data[args[s + 1].v] = 1;
    data_op.assign(ops.size(), 0);
    for (size_t p = 0; p + 1 < ops.size(); ++p) {
      const Op& op = m.ops[ops[p]];
      bool ok;
      if (op.kind == OpKind::CheckIndex)
        ok = true;
      else if (op.kind == OpKind::For && (op.law & kForReverse))
        ok = false;
      else if (is_control(op.kind))
        ok = data_subtree(m, op);
      else if (op.kind == OpKind::Arg)
        ok = data && (int64_t)op.aux + len(m, m.out(op, 0)) <= data_size;
      else
        ok = pure_kind(m, op);
      for (ValueId v : all_reads(m, op)) {
        if (!ok) break;
        ok = is_data[v.v] || outside(v);
      }
      if (!ok) continue;
      data_op[p] = 1;
      for (int j = 0; j < op.n_out; ++j) is_data[m.out(op, j).v] = 1;
    }
    for (size_t s = 0; s < k; ++s) {
      const ValueId y = m.in(m.ops[yi], (int)s);
      if (slot[s] && !is_data[y.v] && !outside(y)) {
        slot[s] = 0;
        changed = true;
      }
    }
  }
  // Some slots must be data, and some not: a loop of data alone is
  // fold_constants'.
  const size_t n_data = (size_t)std::count(slot.begin(), slot.end(), 1);
  if (n_data == 0 || n_data == k) return 0;
  // The data ops that the data slots reach (`carried`) go; the others, such
  // as the index arithmetic of the trip, stay as they are.
  vector<uint8_t> carried(m.types.size(), 0), goes(ops.size(), 0);
  for (size_t s = 0; s < k; ++s)
    if (slot[s]) carried[args[s + 1].v] = 1;
  for (size_t p = 0; p + 1 < ops.size(); ++p) {
    if (!data_op[p]) continue;
    const Op& op = m.ops[ops[p]];
    for (ValueId v : all_reads(m, op)) goes[p] = goes[p] || carried[v.v];
    if (goes[p])
      for (int j = 0; j < op.n_out; ++j) carried[m.out(op, j).v] = 1;
  }
  // The frontier: values of the ops that go which the other ops read, or
  // the other slots yield.
  vector<ValueId> frontier;
  std::unordered_set<uint32_t> in_frontier;
  bool ok = true;
  const auto note = [&](ValueId v) {
    if (v.v >= carried.size() || !carried[v.v] ||
        !in_frontier.insert(v.v).second)
      return;
    const Type& t = m.type(v);
    // A data slot's own value is read before the trip changes it; a
    // table of it would need the trip's first value, which the
    // evaluation does not keep apart. Leave such loops.
    if (I.def(v) == kNone || t.size_class != SizeClass::Static ||
        t.elem == Elem::I1)
      ok = false;
    frontier.push_back(v);
  };
  for (size_t p = 0; p + 1 < ops.size(); ++p)
    if (!goes[p])
      for (ValueId v : all_reads(m, m.ops[ops[p]])) note(v);
  for (size_t s = 0; s < k; ++s)
    if (!slot[s]) note(m.in(m.ops[yi], (int)s));
  if (!ok) return 0;
  int64_t width = 0, evals = 0;
  for (ValueId f : frontier) width += len(m, f);
  for (size_t p = 0; p + 1 < ops.size(); ++p)
    if (data_op[p]) {
      ++evals;
      const Op& op = m.ops[ops[p]];
      for (int r = 0; r < op.n_regions; ++r)
        evals += (int64_t)subtree_ops(m, op.first_region + (uint32_t)r).size();
    }
  if (T * width > *cap_doubles || T * evals > cap_evals) return 0;

  // Run the data ops trip by trip.
  vector<vector<double>> table(frontier.size());
  vector<vector<double>> last(k);
  {
    const double first = (double)lo;
    const uint32_t iv_op = const_op_for(m, iv, &first);
    const uint32_t iv_at = m.ops[iv_op].aux;
    vector<uint32_t> init, next, trip{iv_op};
    for (size_t s = 0; s < k; ++s) {
      if (!slot[s]) continue;
      const ValueId a = args[s + 1], y = m.in(m.ops[yi], (int)s);
      init.push_back(add_op(m, OpKind::Copy, 0, {m.in(fo, (int)s + 2)}, {a}));
      if (y != a) next.push_back(add_op(m, OpKind::Copy, 0, {y}, {a}));
    }
    vector<uint32_t> body_data;
    for (size_t p = 0; p + 1 < ops.size(); ++p)
      if (data_op[p]) body_data.push_back(ops[p]);
    vector<uint32_t> all = sources;
    all.insert(all.end(), init.begin(), init.end());
    all.insert(all.end(), next.begin(), next.end());
    all.push_back(iv_op);
    all.insert(all.end(), body_data.begin(), body_data.end());
    FoldEvaluator ev(m, data, all, st ? &st->probe_evals : nullptr);
    vector<ValueId> seeds{iv};
    for (size_t s = 0; s < k; ++s)
      if (slot[s]) seeds.push_back(args[s + 1]);
    vector<uint32_t> once = sources;
    split_by_trip(m, body_data, seeds, &once, &trip);
    if (!ev.run(once)) return 0;
    for (size_t f = 0; f < frontier.size(); ++f)
      table[f].reserve((size_t)(T * len(m, frontier[f])));
    for (int64_t t = 0; t < T; ++t) {
      m.pool[iv_at] = (double)(lo + t);
      if (!ev.run(t == 0 ? init : next) || !ev.run(trip)) return 0;
      for (size_t f = 0; f < frontier.size(); ++f) {
        const double* p = ev.value(frontier[f]);
        table[f].insert(table[f].end(), p, p + len(m, frontier[f]));
      }
    }
    for (size_t s = 0; s < k; ++s)
      if (slot[s]) {
        const ValueId y = m.in(m.ops[yi], (int)s);
        const double* p = ev.value(y);
        last[s].assign(p, p + len(m, y));
      }
  }

  // Each frontier value is read from its table at the head of the body.
  *cap_doubles -= T * width;
  vector<uint32_t> before, head;
  ValueId idx = iv;
  if (lo != 0) {
    const double l = (double)lo;
    const auto c = new_const(m, m.type(iv), &l);
    before.push_back(c.first);
    Type tr = m.type(iv);
    tr.flags = 0;
    idx = add_value(m, tr);
    head.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                          {iv, c.second}, {idx}));
  }
  for (size_t f = 0; f < frontier.size(); ++f) {
    const ValueId y = frontier[f];
    const Type yt = m.type(y);
    const int64_t L = yt.size();
    Type tt = Type::vec((int32_t)(T * L), yt.elem);
    const auto c = new_const(m, tt, table[f].data());
    before.push_back(c.first);
    if (L == 1 && yt.rank == 0) {
      head.push_back(add_op(m, OpKind::Extract, 0, {c.second, idx}, {y}));
      continue;
    }
    const double w = (double)L;
    const auto lc = new_const(m, m.type(iv), &w);
    before.push_back(lc.first);
    Type st0 = m.type(iv);
    st0.flags = 0;
    const ValueId start = add_value(m, st0);
    head.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                          {idx, lc.second}, {start}));
    // The run lies in the table on every trip: no check can fail.
    if (yt.rank == 1) {
      head.push_back(
          add_op(m, OpKind::Gather, 0, {c.second, start}, {y}, 0, kGatherRun));
    } else {
      Type gt = Type::vec((int32_t)L, yt.elem);
      gt.flags = (uint8_t)(yt.flags & kStaticVar);
      const ValueId g = add_value(m, gt);
      head.push_back(
          add_op(m, OpKind::Gather, 0, {c.second, start}, {g}, 0, kGatherRun));
      head.push_back(add_op(m, OpKind::Reshape, 0, {g}, {y}));
    }
  }
  // The data slots' final values, for the readers after the loop.
  Remap rm;
  for (size_t s = 0; s < k; ++s) {
    const ValueId out = m.out(fo, (int)s);
    if (!slot[s] || I.n_uses(out) == 0) continue;
    const auto c = new_const(m, m.type(out), last[s].data());
    before.push_back(c.first);
    rm.set(out, c.second);
  }
  // The body without its data ops, the loop without its data slots.
  vector<uint32_t> body_ops = head;
  for (size_t p = 0; p < ops.size(); ++p)
    if (!goes[p]) body_ops.push_back(ops[p]);
  m.regions[body].ops = std::move(body_ops);
  vector<uint8_t> keep(k);
  for (size_t s = 0; s < k; ++s) keep[s] = !slot[s];
  set_ins(m, yi, keep_mask(ins_of(m, m.ops[yi]), keep));
  m.regions[body].args = keep_mask(args, keep, 1);
  set_ins(m, for_oi, keep_mask(ins_of(m, fo), keep, 2));
  set_outs(m, for_oi, keep_mask(outs_of(m, fo), keep));
  vector<uint32_t>& pops = m.regions[I.op_region[for_oi]].ops;
  pops.insert(pops.begin() + I.op_pos[for_oi], before.begin(), before.end());
  apply_remap(m, fn_idx, rm);
  if (st) st->data_tables += (int)frontier.size();
  return 1;
}

bool calls_checked_math(const Op& op);  // defined below

// Trip-sliced elementwise ops: in a For loop with constant bounds lo..hi
// (T trips), a trip slice is a run Gather of L elements of a loop-invariant
// vector X from (iv - lo) * L + s0 on, so that the trips' slices are the
// T * L elements of X from s0 on, in order (table_carried's tables, read
// by trip). An elementwise op of the body's own region (a real Unary,
// Binary or Ternary, or the OP_ADD, OP_SUB or OP_MUL kernel that lowering
// writes for long containers) whose operands are trip slices of one L and,
// for a Binary or a kernel, loop-invariant scalars, computes on every trip
// the slice of the same op over the whole vectors. It moves before the
// loop as that op, and the body reads its trip's slice of the result,
// which later ops of the body may take as a slice in turn. Each element is
// computed as before, from the same operands, and receives the same
// adjoint. An invariant scalar's adjoint becomes one sum over all trips
// where the loop added each trip's sum. An op that may throw, or that calls a
// checked Stan Math function, stays. Returns the number of ops moved.
int hoist_trip_slices(Module& m, uint32_t fn_idx, uint32_t for_oi) {
  const FnInfo I = analyze(m, fn_idx);
  if (for_oi >= I.op_region.size() || I.op_region[for_oi] == kNone) return 0;
  const Op fo = m.ops[for_oi];
  int64_t lo = 0, hi = 0;
  if (!for_bounds(m, I, fo, &lo, &hi) || hi < lo || fo.n_regions != 1) return 0;
  const int64_t T = hi - lo + 1;
  const uint32_t body = fo.first_region;
  if (m.regions[body].args.empty()) return 0;
  const ValueId iv = m.regions[body].args[0];
  const auto invariant = [&](ValueId v) {
    const uint32_t r = I.region_of(v);
    return r != kNone && !I.within(r, body);
  };
  vector<uint32_t> before;
  // A scalar that the body computes from invariant values alone by pure
  // ops that cannot throw (an Extract of a parameter vector at a constant
  // index): a copy of its computation before the loop, for the moved ops.
  std::unordered_map<uint32_t, ValueId> copied;
  vector<uint32_t> fresh;  // the values copied for the current op
  std::function<ValueId(ValueId, int)> outside = [&](ValueId v,
                                                     int depth) -> ValueId {
    if (invariant(v)) return v;
    const auto it = copied.find(v.v);
    if (it != copied.end()) return it->second;
    const uint32_t d = I.def(v);
    if (depth > 8 || d == kNone || I.op_region[d] != body || len(m, v) != 1)
      return ValueId{};
    const Op op = m.ops[d];
    // An Extract at an index that cannot leave the container cannot throw
    // (prove_no_throw, which runs later, would say so).
    const bool safe =
        (!(op.flags & kMayThrow) && !calls_checked_math(op)) ||
        (op.kind == OpKind::Extract && op.n_in >= 2 &&
         const_flat_index(m, I, op, 1, op.n_in - 1, m.type(m.in(op, 0))) >= 0);
    if (op.n_out != 1 || op.n_regions != 0 || !safe || !pure_kind(m, op) ||
        op.kind == OpKind::CallKernel)
      return ValueId{};
    vector<ValueId> ins;
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId u = outside(m.in(op, k), depth + 1);
      if (!u.valid()) return ValueId{};
      ins.push_back(u);
    }
    const ValueId y = add_value(m, m.type(v));
    before.push_back(add_op(m, op.kind, op.sub, ins, {y}, op.aux, op.law,
                            (uint8_t)(op.flags & ~kMayThrow)));
    copied[v.v] = y;
    fresh.push_back(v.v);
    return y;
  };
  struct Slice {
    ValueId x;       // the invariant vector, or kNone before it is made
    int64_t s0 = 0;  // where the first trip's slice starts
    ValueId start;   // the trip's start, in the body
  };
  std::unordered_map<uint32_t, Slice> slices;
  std::unordered_map<uint32_t, uint32_t> replace;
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
  for (uint32_t oi : m.regions[body].ops) {
    const Op op = m.ops[oi];
    if (op.n_out != 1 || op.n_regions != 0) continue;
    const ValueId y = m.out(op, 0);
    const int64_t L = len(m, y);
    if (L < 2 || m.type(y).rank != 1 || !f64(m, y) ||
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
      slices[y.v] = Slice{x, s0, m.in(op, 1)};
      continue;
    }
    bool kernel = false;
    if (op.kind == OpKind::CallKernel) {
      const KernelSite& s = m.sites[op.aux];
      kernel = (KernelCall)op.sub == KernelCall::Forward && op.n_in == 2 &&
               s.variant == 0 && !s.udata && !s.stateful &&
               s.dyn_lengths == 0 &&
               (s.opcode == OP_ADD || s.opcode == OP_SUB || s.opcode == OP_MUL);
      if (!kernel) continue;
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
    // A read op of a checked Stan Math function has no kMayThrow, but
    // moving it would raise its error before earlier trips run.
    if ((op.flags & (kMayThrow | kEffect)) || calls_checked_math(op)) continue;
    const bool scalars_ok = kernel || op.kind == OpKind::Binary;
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
    // The scalar operands, outside the loop.
    vector<ValueId> scalar(op.n_in);
    const size_t mark = before.size();
    for (int k = 0; ok && k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      if (slices.count(u.v) && len(m, u) == L) continue;
      scalar[(size_t)k] = outside(u, 0);
      ok = scalar[(size_t)k].valid();
    }
    if (!ok) {
      // The copies made for this op go: nothing reads them.
      before.resize(mark);
      for (uint32_t v : fresh) copied.erase(v);
      fresh.clear();
      continue;
    }
    fresh.clear();
    const ValueId start = first->start;
    vector<ValueId> ins;
    vector<int64_t> lens;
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
      lens.push_back(len(m, v));
    }
    Type ht = Type::vec((int32_t)(T * L));
    ht.flags = (uint8_t)(m.type(y).flags & kStaticVar);
    const ValueId h = add_value(m, ht);
    if (kernel) {
      KernelSite s;
      if (!rebind(m.sites[op.aux], m.sites[op.aux].opcode, 0, lens, T * L, &s))
        continue;
      m.sites.push_back(std::move(s));
      before.push_back(add_op(m, OpKind::CallKernel, op.sub, ins, {h},
                              (uint32_t)m.sites.size() - 1, op.law, op.flags));
    } else {
      before.push_back(
          add_op(m, op.kind, op.sub, ins, {h}, op.aux, op.law, op.flags));
    }
    // The trip's slice of the result: in range on every trip.
    replace[oi] = add_op(m, OpKind::Gather, 0, {h, start}, {y}, 0, kGatherRun);
    slices[y.v] = Slice{h, 0, start};
    ++n;
  }
  if (!n) return 0;
  for (uint32_t& oi : m.regions[body].ops) {
    const auto it = replace.find(oi);
    if (it != replace.end()) oi = it->second;
  }
  vector<uint32_t>& pops = m.regions[I.op_region[for_oi]].ops;
  pops.insert(pops.begin() + I.op_pos[for_oi], before.begin(), before.end());
  return n;
}

// A copy loop: a For loop with constant bounds that carries one container
// x and only moves elements into it. Each op of its body either computes
// from the trip index, constants and data only (index arithmetic and its
// checks), or moves elements: an Extract, Gather, Insert, Reshape, Copy or
// Concat of moved values (x, values from outside the loop, and the results
// of such ops) at data indices. Every element of the final x is then an
// element of x's initial value or of one of those outside values. The loop
// runs once at compile time with each such value replaced by markers, the
// numbers of its elements in a concatenation of them all, and the markers
// that the final x holds name its elements' sources: the loop becomes one
// Gather of that concatenation. Its forward copies the same elements, and
// each element's adjoint reaches its source; when a source element feeds
// two elements, the Gather adds the two adjoints in its own order. A loop
// whose run throws stays. Returns 1 when
// it rewrites the loop.
int gather_copy_loop(Module& m, uint32_t fn_idx, uint32_t for_oi,
                     const PassOptions& opt, int64_t cap_evals) {
  const FnInfo I = analyze(m, fn_idx);
  if (for_oi >= I.op_region.size() || I.op_region[for_oi] == kNone) return 0;
  const Op fo = m.ops[for_oi];
  int64_t lo = 0, hi = 0;
  if (!for_bounds(m, I, fo, &lo, &hi) || hi < lo || fo.n_regions != 1 ||
      fo.n_out != 1 || fo.n_in != 3)
    return 0;
  const uint32_t body = fo.first_region;
  const Region& R = m.regions[body];
  if (R.args.size() != 2 || R.ops.empty()) return 0;
  const uint32_t yi = R.ops.back();
  if (m.ops[yi].kind != OpKind::Yield || m.ops[yi].n_in != 1) return 0;
  const ValueId x = R.args[1], init = m.in(fo, 2), out = m.out(fo, 0);
  const Type xt = m.type(x);
  if (!f64(m, x) || xt.size_class != SizeClass::Static) return 0;
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }
  // Data values: the trip index, outside constants and data, and what data
  // ops compute from them. Moved values: x, other outside f64 values, and
  // the results of moving ops.
  vector<uint8_t> is_data(m.types.size(), 0), moved(m.types.size(), 0);
  vector<uint32_t> data_defs;  // outside ops that define data values
  vector<ValueId> sources{init};
  std::unordered_set<uint32_t> source_set{init.v};
  is_data[R.args[0].v] = 1;
  moved[x.v] = 1;
  std::unordered_set<uint32_t> data_read, moved_read{init.v};
  const auto outside_data = [&](ValueId v) {
    const uint32_t d = I.def(v);
    if (d == kNone || I.within(I.op_region[d], body)) return false;
    const Op& op = m.ops[d];
    return op.kind == OpKind::Const ||
           (op.kind == OpKind::Arg && data &&
            (int64_t)op.aux + len(m, v) <= data_size);
  };
  const auto data_value = [&](ValueId v) {
    if (is_data[v.v]) return true;
    if (!outside_data(v)) return false;
    data_read.insert(v.v);
    data_defs.push_back(I.def(v));
    return true;
  };
  const auto moved_value = [&](ValueId v) {
    if (moved[v.v]) return true;
    const uint32_t r = I.region_of(v);
    if (r == kNone || I.within(r, body) || !f64(m, v) ||
        m.type(v).size_class != SizeClass::Static)
      return false;
    moved_read.insert(v.v);
    if (source_set.insert(v.v).second) sources.push_back(v);
    return true;
  };
  for (size_t p = 0; p + 1 < R.ops.size(); ++p) {
    const Op& op = m.ops[R.ops[p]];
    // An index check's only effect is its exception, which the run at
    // compile time would raise.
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
    // A moving op: its first operand (every operand of a Concat, and an
    // Insert's last) moved, the others data.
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
  if (!moved_value(m.in(m.ops[yi], 0))) return 0;
  // A value that both moves and indexes would need its markers and its
  // values at once.
  for (uint32_t v : moved_read)
    if (data_read.count(v)) return 0;
  // Markers: each source's elements numbered in one concatenation.
  int64_t total = 0;
  vector<int64_t> offset;
  for (ValueId s : sources) {
    offset.push_back(total);
    total += len(m, s);
  }
  if (total > (int64_t)INT32_MAX ||
      (hi - lo + 1) * (int64_t)R.ops.size() > cap_evals)
    return 0;
  vector<double> codes;
  {
    vector<uint32_t> marks;
    for (size_t s = 0; s < sources.size(); ++s) {
      vector<double> v((size_t)len(m, sources[s]));
      for (size_t e = 0; e < v.size(); ++e)
        v[e] = (double)(offset[s] + (int64_t)e);
      marks.push_back(const_op_for(m, sources[s], v.data()));
    }
    vector<uint32_t> run = data_defs;
    run.insert(run.end(), marks.begin(), marks.end());
    for (int k = 0; k < 2; ++k) {
      const uint32_t d = I.def(m.in(fo, k));
      if (d != kNone) run.push_back(d);
    }
    run.push_back(for_oi);
    FoldEvaluator ev(m, data, run);
    if (!ev.run(run)) return 0;
    const double* p = ev.value(out);
    codes.assign(p, p + len(m, out));
  }
  vector<int32_t> idx;
  vector<uint8_t> used(sources.size(), 0);
  vector<uint8_t> seen((size_t)total, 0);
  bool injective = true;
  for (double c : codes) {
    if (!(c >= 0 && c < (double)total) || c != std::trunc(c)) return 0;
    const int64_t e = (int64_t)c;
    injective = injective && !seen[(size_t)e];
    seen[(size_t)e] = 1;
    idx.push_back((int32_t)e);
    size_t s = sources.size() - 1;
    while (offset[s] > e) --s;
    used[s] = 1;
  }
  // The Gather reads the sources that it uses, concatenated.
  vector<uint32_t> ops;
  vector<ValueId> parts;
  vector<int64_t> shift(sources.size(), 0);
  int64_t at = 0;
  for (size_t s = 0; s < sources.size(); ++s) {
    if (!used[s]) continue;
    shift[s] = at - offset[s];
    ValueId v = sources[s];
    if (m.type(v).rank != 1) {
      Type ft = Type::vec((int32_t)len(m, v));
      ft.flags = (uint8_t)(m.type(v).flags & kStaticVar);
      const ValueId f = add_value(m, ft);
      ops.push_back(add_op(m, OpKind::Reshape, 0, {v}, {f}));
      v = f;
    }
    parts.push_back(v);
    at += len(m, v);
  }
  for (int32_t& e : idx) {
    size_t s = sources.size() - 1;
    while (offset[s] > e) --s;
    e = (int32_t)(e + shift[s]);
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
  vector<double> fi(idx.begin(), idx.end());
  const auto ic =
      new_const(m, Type::vec((int32_t)idx.size(), Elem::I32), fi.data());
  ops.push_back(ic.first);
  Type gt = Type::vec((int32_t)idx.size());
  gt.flags = (uint8_t)((m.type(src).flags | xt.flags) & kStaticVar);
  ValueId g = add_value(m, gt);
  ops.push_back(add_op(m, OpKind::Gather, 0, {src, ic.second}, {g}));
  if (m.type(out).rank != 1) {
    Type rt = m.type(out);
    rt.flags = gt.flags;
    const ValueId r = add_value(m, rt);
    ops.push_back(add_op(m, OpKind::Reshape, 0, {g}, {r}));
    g = r;
  }
  vector<uint32_t>& pops = m.regions[I.op_region[for_oi]].ops;
  const size_t pos = I.op_pos[for_oi];
  pops.erase(pops.begin() + (ptrdiff_t)pos);
  pops.insert(pops.begin() + (ptrdiff_t)pos, ops.begin(), ops.end());
  Remap rm;
  rm.set(out, g);
  apply_remap(m, fn_idx, rm);
  return 1;
}

// Active-trip compaction: a For loop with constant bounds that does all its
// work under guards runs only the trips where the guards can hold.
//
// The guards form a chain. At level 0 the region is the loop body; at each
// level the region ends with an If G and a Yield. Every carried value that
// the region yields is either the value carried in or an output of G whose
// else branch yields the value carried in (G's else branch holds nothing
// but its Yield). Level l + 1 is G_l's then branch, while the same holds
// there. The ops before G at each level ("pre-ops") either belong to the
// probe, or are pure and cannot throw. A trip on which some G_l condition is
// false therefore leaves every carried value as it was and has no effect.
//
// The probe is the slice of pre-ops whose operands are the trip index,
// constants, data, and with `outer` also the trip index of the enclosing
// For loop, which must have constant bounds too. An If that holds only pure
// ops belongs to it when all it reads does. `necessary` collects probed
// values that must all be nonzero for some G_l condition to hold (the
// condition itself, through Cmp Ne 0, Cast, and an If or Select whose other
// side is 0). The probe runs at compile time at every trip (every pair of
// trips with `outer`); one that throws leaves the loop alone. An If before G
// that the probe does not cover, and that may throw or has an effect, is
// allowed only when its condition is the single necessary value, since a
// skipped trip then takes its else branch, which must be safe.
//
// The loop then iterates over the trips where every necessary value is
// nonzero, in ascending order, and reads its trip index from a table; with
// `outer`, a second table gives each outer trip's range of the first. Those
// trips run the original body, so values and their order of evaluation do
// not change. With no active trip the loop runs zero times. Only a loop
// that skips at least half its trips changes. Returns 1 when it changes.
int compact_loop(Module& m, const FnInfo& I, uint32_t for_oi,
                 const PassOptions& opt, int64_t* cap_doubles,
                 int64_t cap_evals, bool outer, PassStats* st) {
  const Op fo = m.ops[for_oi];
  if (fo.law != 0) return 0;
  int64_t lo = 0, hi = 0;
  if (!for_bounds(m, I, fo, &lo, &hi) || hi <= lo) return 0;
  const int64_t T = hi - lo + 1;
  const uint32_t body = fo.first_region;
  const size_t n_carried =
      m.regions[body].args.empty() ? 0 : m.regions[body].args.size() - 1;
  if (m.regions[body].args.empty() || m.regions[body].ops.size() < 2 ||
      m.type(m.regions[body].args[0]).elem != Elem::I32 ||
      fo.n_in != 2 + n_carried)
    return 0;
  const ValueId iv = m.regions[body].args[0];
  const vector<ValueId> carried(m.regions[body].args.begin() + 1,
                                m.regions[body].args.end());

  // The enclosing For loop, when the probe also runs over its trips.
  ValueId oiv;
  int64_t olo = 0, ohi = 0;
  if (outer) {
    uint32_t r = I.op_region[for_oi];
    uint32_t outer_oi = kNone;
    while (r != kNone && I.region_owner[r] != kNone) {
      const uint32_t owner = I.region_owner[r];
      if (m.ops[owner].kind == OpKind::For) {
        outer_oi = owner;
        break;
      }
      if (m.ops[owner].kind != OpKind::If) return 0;
      r = I.op_region[owner];
    }
    if (outer_oi == kNone) return 0;
    const Op& of = m.ops[outer_oi];
    if (of.law != 0 || !for_bounds(m, I, of, &olo, &ohi) || ohi < olo ||
        m.regions[of.first_region].args.empty())
      return 0;
    oiv = m.regions[of.first_region].args[0];
    if (m.type(oiv).elem != Elem::I32) return 0;
  }
  const int64_t TO = outer ? ohi - olo + 1 : 1;

  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }
  vector<uint8_t> known(m.types.size(), 0);
  known[iv.v] = 1;
  if (outer) known[oiv.v] = 1;
  vector<uint32_t> sources, probe;
  std::unordered_set<uint32_t> source_set;
  const auto is_known = [&](ValueId v) {
    if (known[v.v]) return true;
    const uint32_t d = I.def(v);
    if (d == kNone || I.within(I.op_region[d], body)) return false;
    const Op& op = m.ops[d];
    if (!(op.kind == OpKind::Const ||
          (op.kind == OpKind::Arg && data &&
           (int64_t)op.aux + len(m, v) <= data_size)))
      return false;
    if (source_set.insert(d).second) sources.push_back(d);
    known[v.v] = 1;
    return true;
  };
  // An If whose branches hold only pure ops, index checks and such Ifs: the
  // probe may run it, and a check that fails stops the compaction.
  std::function<bool(const Op&)> probe_subtree = [&](const Op& op) {
    if (op.kind != OpKind::If || (op.flags & kEffect)) return false;
    for (int k = 0; k < op.n_regions; ++k)
      for (uint32_t x : m.region(op, k).ops) {
        const Op& e = m.ops[x];
        if (e.kind == OpKind::Yield || e.kind == OpKind::CheckIndex) continue;
        if (e.n_regions ? !probe_subtree(e) : !pure_kind(m, e)) return false;
      }
    return true;
  };
  const auto include = [&](uint32_t oi) {
    const Op& op = m.ops[oi];
    if (op.n_regions == 0) {
      if (op.kind == OpKind::Yield ||
          (op.kind != OpKind::CheckIndex && !pure_kind(m, op)))
        return false;
      for (int j = 0; j < op.n_in; ++j)
        if (!is_known(m.in(op, j))) return false;
    } else {
      if (op.kind != OpKind::If || !probe_subtree(op)) return false;
      for (ValueId v : all_reads(m, op))
        if (!is_known(v)) return false;
    }
    for (int j = 0; j < op.n_out; ++j) known[m.out(op, j).v] = 1;
    probe.push_back(oi);
    return true;
  };
  const auto safe = [&](const Op& op) {
    // A Cast of an integer or a boolean cannot throw, whatever its flags.
    if (op.kind == OpKind::Cast && !(op.flags & kEffect) &&
        m.type(m.in(op, 0)).elem != Elem::F64)
      return true;
    if (op.flags & (kMayThrow | kEffect)) return false;
    if (is_control(op.kind))
      return op.kind == OpKind::If && pure_subtree(m, op, false);
    return pure_kind(m, op);
  };

  // Data-only scalars that are all nonzero whenever `v` is nonzero.
  vector<ValueId> necessary;
  std::function<void(ValueId, int)> collect = [&](ValueId v, int depth) {
    if (depth > 16 || len(m, v) != 1) return;
    if (known[v.v]) {
      if (I.def(v) != kNone && !I.within(I.op_region[I.def(v)], body)) return;
      necessary.push_back(v);
      return;
    }
    const uint32_t d = I.def(v);
    if (d == kNone || !I.within(I.op_region[d], body)) return;
    const Op& op = m.ops[d];
    switch (op.kind) {
      case OpKind::Cast:
        collect(m.in(op, 0), depth + 1);
        return;
      case OpKind::Cmp:
        if ((CmpOp)op.sub != CmpOp::Ne) return;
        if (const_all(m, I, m.in(op, 1), 0.0))
          collect(m.in(op, 0), depth + 1);
        else if (const_all(m, I, m.in(op, 0), 0.0))
          collect(m.in(op, 1), depth + 1);
        return;
      case OpKind::Select:
        if (const_all(m, I, m.in(op, 2), 0.0)) collect(m.in(op, 0), depth + 1);
        return;
      case OpKind::If: {
        int k = 0;
        while (k < op.n_out && m.out(op, k) != v) ++k;
        const Op& ey = m.ops[m.region(op, 1).ops.back()];
        if (k < op.n_out && ey.kind == OpKind::Yield && ey.n_in == op.n_out &&
            const_all(m, I, m.in(ey, k), 0.0))
          collect(m.in(op, 0), depth + 1);
        return;
      }
      default:
        return;
    }
  };

  // Walk the guard chain.
  vector<ValueId> conditional;  // conditions of the unprobed Ifs
  vector<int> pos(n_carried);
  for (size_t j = 0; j < n_carried; ++j) pos[j] = (int)j;
  uint32_t reg = body;
  for (int level = 0;; ++level) {
    const vector<uint32_t> ops = m.regions[reg].ops;
    if (ops.size() < 2) break;
    const Op& y = m.ops[ops.back()];
    const Op& g = m.ops[ops[ops.size() - 2]];
    if (y.kind != OpKind::Yield || g.kind != OpKind::If || g.n_regions != 2)
      break;
    const vector<uint32_t>& els = m.region(g, 1).ops;
    if (els.size() != 1 || m.ops[els[0]].kind != OpKind::Yield ||
        m.ops[els[0]].n_in != g.n_out)
      break;
    const Op& ey = m.ops[els[0]];
    vector<int> next(n_carried, -1);
    bool ok = true;
    for (size_t j = 0; j < n_carried && ok; ++j) {
      if (pos[j] < 0) continue;
      if (pos[j] >= y.n_in) {
        ok = false;
        break;
      }
      const ValueId yv = m.in(y, pos[j]);
      if (yv == carried[j]) continue;
      int k = 0;
      while (k < g.n_out && m.out(g, k) != yv) ++k;
      if (k == g.n_out || m.in(ey, k) != carried[j]) ok = false;
      next[j] = k;
    }
    if (!ok) break;
    // The pre-ops of this level.
    const size_t probed = probe.size();
    const size_t had_conditional = conditional.size();
    for (size_t p = 0; p + 2 < ops.size() && ok; ++p) {
      const uint32_t oi = ops[p];
      if (include(oi) || safe(m.ops[oi])) continue;
      const Op& op = m.ops[oi];
      if (op.kind == OpKind::If) {
        bool else_safe = true;
        for (uint32_t x : m.region(op, 1).ops)
          if (m.ops[x].kind != OpKind::Yield && !safe(m.ops[x]))
            else_safe = false;
        if (else_safe) {
          conditional.push_back(m.in(op, 0));
          continue;
        }
      }
      ok = false;
    }
    if (!ok) {
      // This level's pre-ops run only when the earlier guards hold.
      for (size_t p = probed; p < probe.size(); ++p)
        for (int j = 0; j < m.ops[probe[p]].n_out; ++j)
          known[m.out(m.ops[probe[p]], j).v] = 0;
      probe.resize(probed);
      conditional.resize(had_conditional);
      break;
    }
    collect(m.in(g, 0), 0);
    pos = next;
    reg = g.first_region;
  }
  if (necessary.empty()) return 0;
  for (ValueId c : conditional)
    if (necessary.size() != 1 || c != necessary[0]) return 0;
  if (T * TO * (int64_t)(probe.size() + sources.size() + 2) > cap_evals)
    return 0;

  // The probe at every trip, with the indices as constants.
  vector<int32_t> active;
  vector<int32_t> start;  // with `outer`: per outer trip, into active
  {
    const double first = (double)lo;
    const uint32_t iv_op = const_op_for(m, iv, &first);
    const uint32_t iv_at = m.ops[iv_op].aux;
    vector<uint32_t> run{iv_op};
    uint32_t oiv_at = 0;
    if (outer) {
      const double ofirst = (double)olo;
      const uint32_t oiv_op = const_op_for(m, oiv, &ofirst);
      oiv_at = m.ops[oiv_op].aux;
      run.push_back(oiv_op);
    }
    run.insert(run.end(), sources.begin(), sources.end());
    run.insert(run.end(), probe.begin(), probe.end());
    FoldEvaluator ev(m, data, run, st ? &st->probe_evals : nullptr);
    vector<uint32_t> once = sources;
    vector<uint32_t> trip(run.begin(), run.begin() + (outer ? 2 : 1));
    vector<ValueId> seeds{iv};
    if (outer) seeds.push_back(oiv);
    split_by_trip(m, probe, seeds, &once, &trip);
    if (!ev.run(once)) return 0;
    run = std::move(trip);
    for (int64_t w = 0; w < TO; ++w) {
      if (outer) {
        m.pool[oiv_at] = (double)(olo + w);
        start.push_back((int32_t)active.size());
      }
      for (int64_t t = 0; t < T; ++t) {
        m.pool[iv_at] = (double)(lo + t);
        // A trip that throws keeps the loop as it is: it throws at run time.
        if (!ev.run(run)) return 0;
        bool on = true;
        for (ValueId v : necessary) on = on && ev.value(v)[0] != 0.0;
        if (on) active.push_back((int32_t)(lo + t));
      }
    }
    if (outer) start.push_back((int32_t)active.size());
  }
  // Worth an indirection only when it skips at least half the trips.
  if ((int64_t)active.size() * 2 > T * TO) return 0;
  if ((int64_t)(active.size() + start.size()) > *cap_doubles) return 0;
  *cap_doubles -= (int64_t)(active.size() + start.size());

  // For idx in first .. last { iv = active[idx]; body }.
  const uint32_t parent = I.op_region[for_oi];
  vector<uint32_t> before;
  const Type tb = m.type(m.in(fo, 0));
  Type ti = m.type(iv);
  ti.flags = 0;
  const auto table_of = [&](const vector<int32_t>& v) {
    vector<double> x(v.begin(), v.end());
    if (x.empty()) x.push_back((double)lo);
    Type tt = Type::vec((int32_t)x.size());
    tt.elem = m.type(iv).elem;
    const auto c = new_const(m, tt, x.data());
    before.push_back(c.first);
    return c.second;
  };
  ValueId first, last;
  if (!outer) {
    const double zero = 0.0, end = (double)active.size() - 1.0;
    const auto c_lo = new_const(m, tb, &zero);
    const auto c_hi = new_const(m, tb, &end);
    before.push_back(c_lo.first);
    before.push_back(c_hi.first);
    first = c_lo.second;
    last = c_hi.second;
  } else {
    // first = start[w - olo], last = start[w - olo + 1] - 1.
    const ValueId starts = table_of(start);
    const double one = 1.0, base = (double)olo;
    const auto c_one = new_const(m, ti, &one);
    const auto c_base = new_const(m, ti, &base);
    before.push_back(c_one.first);
    before.push_back(c_base.first);
    const ValueId w = add_value(m, ti), w1 = add_value(m, ti);
    before.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                            {oiv, c_base.second}, {w}));
    before.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                            {w, c_one.second}, {w1}));
    first = add_value(m, ti);
    const ValueId end = add_value(m, ti);
    last = add_value(m, ti);
    before.push_back(add_op(m, OpKind::Extract, 0, {starts, w}, {first}));
    before.push_back(add_op(m, OpKind::Extract, 0, {starts, w1}, {end}));
    before.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                            {end, c_one.second}, {last}));
  }
  const ValueId trips = table_of(active);
  const ValueId idx = add_value(m, ti);
  const uint32_t read = add_op(m, OpKind::Extract, 0, {trips, idx}, {iv});
  m.regions[body].ops.insert(m.regions[body].ops.begin(), read);
  m.regions[body].args[0] = idx;
  m.operands[m.ops[for_oi].first_in + 0] = first;
  m.operands[m.ops[for_oi].first_in + 1] = last;
  vector<uint32_t>& pops = m.regions[parent].ops;
  pops.insert(pops.begin() + I.op_pos[for_oi], before.begin(), before.end());
  if (st) ++st->compacted_loops;
  return 1;
}

}  // namespace

int pass_loop_data_tables(Module& m, uint32_t fn_idx, const PassOptions& opt,
                          const LoopTableOptions& topt, PassStats* stats) {
  int total = 0;
  // Innermost loops first: a table of an inner loop makes its body cheap,
  // and an outer loop's data-only slice then ends at the inner For. The
  // function's structure is analyzed again only after a step changes it: a
  // step that declines may add constants and values that no region holds,
  // which no later step looks up.
  FnInfo I = analyze(m, fn_idx);
  const auto changed = [&](int rc) {
    if (rc) I = analyze(m, fn_idx);
    return rc;
  };
  vector<uint32_t> loops;
  for (uint32_t oi : I.ops)
    if (m.ops[oi].kind == OpKind::For && !(m.ops[oi].law & kForReverse))
      loops.push_back(oi);
  int64_t budget = topt.cap_bytes / (int64_t)sizeof(double);
  // Compaction first, innermost loops first: a compacted loop's tables then
  // hold only its active trips.
  int compacted = 0;
  for (auto it = loops.rbegin(); it != loops.rend(); ++it)
    for (bool outer : {false, true})
      if (changed(compact_loop(m, I, *it, opt, &budget, topt.max_evals, outer,
                               stats))) {
        ++compacted;
        break;
      }
  // Carried data tables next: a loop that keeps only its active slots may
  // still have scalars for table_loop.
  int carried = 0;
  for (auto it = loops.rbegin(); it != loops.rend(); ++it)
    carried += changed(
        table_carried(m, fn_idx, I, *it, opt, &budget, topt.max_evals, stats));
  if (carried) {
    // Their data ops went with them: only loops still in the function.
    vector<uint32_t> kept;
    for (uint32_t oi : I.ops)
      if (m.ops[oi].kind == OpKind::For && !(m.ops[oi].law & kForReverse))
        kept.push_back(oi);
    loops = std::move(kept);
  }
  for (auto it = loops.rbegin(); it != loops.rend(); ++it)
    total +=
        changed(table_loop(m, I, *it, opt, &budget, topt.max_evals, stats));
  // A loop that table_carried left with trip slices of its tables: the
  // elementwise work on them moves out of the loop, and a loop that then
  // only moves elements becomes one Gather.
  if (carried) {
    for (auto it = loops.rbegin(); it != loops.rend(); ++it) {
      if (!hoist_trip_slices(m, fn_idx, *it)) continue;
      ++total;
      dead_code(m, fn_idx);
      total += gather_copy_loop(m, fn_idx, *it, opt, topt.max_evals);
    }
  }
  total += compacted + carried;
  if (total) {
    const int removed = dead_code(m, fn_idx);
    if (stats) stats->ops_removed += removed;
  }
  return total;
}

int64_t compact_pool(Module& m) {
  vector<uint8_t> reached(m.ops.size(), 0);
  for (const Function& f : m.functions)
    if (f.body != kNone)
      walk_regions(m, f.body, [&](uint32_t r) {
        for (uint32_t oi : m.regions[r].ops) reached[oi] = 1;
      });
  vector<double> pool;
  std::map<std::pair<uint32_t, int64_t>, uint32_t> moved;
  int64_t dead_len = 0;
  for (size_t oi = 0; oi < m.ops.size(); ++oi) {
    const Op& op = m.ops[oi];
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
  for (size_t oi = 0; oi < m.ops.size(); ++oi) {
    Op& op = m.ops[oi];
    if (op.kind != OpKind::Const || op.n_out != 1) continue;
    op.aux = reached[oi] ? moved.at({op.aux, m.type(m.out(op)).size()})
                         : (uint32_t)zeros_at;
  }
  const int64_t removed = (int64_t)m.pool.size() - (int64_t)pool.size();
  m.pool = std::move(pool);
  m.pool.shrink_to_fit();
  return removed;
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
  std::map<std::pair<uint32_t, int64_t>, uint32_t> owners;
  int shared = 0;
  std::function<void(uint32_t)> scope;
  std::function<void(uint32_t, vector<std::pair<uint32_t, int64_t>>&)> ops;
  ops = [&](uint32_t r, vector<std::pair<uint32_t, int64_t>>& added) {
    for (uint32_t oi : m.regions[r].ops) {
      const Op& op = m.ops[oi];
      for (int k = 0; k < op.n_regions; ++k)
        scope(op.first_region + (uint32_t)k);
      int64_t n;
      if (!eligible(op, &n)) continue;
      const auto key = std::make_pair(m.in(op, 0).v, n);
      const auto found = owners.find(key);
      if (found == owners.end()) {
        owners.emplace(key, oi);
        added.push_back(key);
        continue;
      }
      const uint32_t owner = found->second;
      const uint16_t opcode = m.sites[op.aux].opcode;
      const uint16_t owner_opcode = m.sites[m.ops[owner].aux].opcode;
      if (owner_opcode == opcode) continue;
      // The reader's kernel: inputs {A, vectors, values}.
      const bool owner_values = owner_opcode == OP_EIGENVALUES_SYM;
      KernelSite rs;
      if (!rebind(m.sites[op.aux], opcode, kEigFromPair, {n * n, n * n, n},
                  len(m, m.out(op, 0)), &rs))
        continue;
      rs.adjoint_mask = (uint8_t)(rs.adjoint_mask & 1u);
      if (m.ops[owner].n_out == 1) {
        Type ht = owner_values ? Type::mat((int32_t)n, (int32_t)n)
                               : Type::vec((int32_t)n);
        ht.flags = 0;
        const ValueId hidden = add_value(m, ht);
        set_outs(m, owner, {m.out(m.ops[owner], 0), hidden});
      }
      const Op& ow = m.ops[owner];
      const ValueId vectors = owner_values ? m.out(ow, 1) : m.out(ow, 0);
      const ValueId values = owner_values ? m.out(ow, 0) : m.out(ow, 1);
      const uint32_t site = (uint32_t)m.sites.size();
      m.sites.push_back(std::move(rs));
      set_ins(m, oi, {m.in(m.ops[oi], 0), vectors, values});
      m.ops[oi].aux = site;
      ++shared;
    }
  };
  scope = [&](uint32_t r) {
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
      int changed = forward_stores(m, fn_idx, opt.fp_mode, stats);
      changed += elide_overwritten_stores(m, fn_idx, stats);
      changed += concat_full_extent_stores(m, fn_idx, opt.fp_mode, stats);
      if (!changed) break;
      dead_code(m, fn_idx);
    }
  }
  if (opt.inplace_coalesce && stats) {
    // An Insert whose base nothing else reads, and which is not a
    // parameter, constant or data: coalesce_versions lets the two share
    // storage, so the Insert writes one element instead of copying.
    const FnInfo I = analyze(m, fn_idx);
    for (uint32_t oi : I.ops) {
      const Op& op = m.ops[oi];
      if (op.kind != OpKind::Insert) continue;
      const ValueId base = m.in(op, 0);
      const uint32_t d = I.def(base);
      if (I.n_uses(base) != 1 || I.is_param[base.v]) continue;
      if (d != kNone &&
          (m.ops[d].kind == OpKind::Const || m.ops[d].kind == OpKind::Arg))
        continue;
      ++stats->inplace_coalesced;
    }
  }
}

void pass_fuse_fma(Module& m, uint32_t fn_idx, bool allow_fma,
                   PassStats* stats) {
  if (!allow_fma) return;
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, vector<uint32_t>> before;  // op -> new ops
  int fused = 0;
  // Mul(a, b) that this op may absorb: single use, same region, F64, and
  // the size of the result (a product that broadcasts would sum its
  // adjoint over the elements first).
  auto product = [&](ValueId p, uint32_t at, const Op& add) {
    const uint32_t d = I.def(p);
    if (d == kNone || I.n_uses(p) != 1) return kNone;
    const Op& mul = m.ops[d];
    if (mul.kind != OpKind::Binary || (BinaryOp)mul.sub != BinaryOp::Mul ||
        mul.n_in != 2 || mul.flags != 0 || I.op_region[d] != I.op_region[at])
      return kNone;
    if (!f64(m, m.in(mul, 0)) || !f64(m, m.in(mul, 1)) || !f64(m, p) ||
        len(m, p) != len(m, m.out(add, 0)))
      return kNone;
    return d;
  };
  // -x: a new constant when x is one, otherwise a Neg op before `at`.
  auto negate = [&](ValueId x, uint32_t at) {
    if (const double* p = const_data(m, I, x)) {
      vector<double> v(p, p + len(m, x));
      for (double& e : v) e = -e;
      const auto c = new_const(m, m.type(x), v.data());
      before[at].push_back(c.first);
      return c.second;
    }
    Type t = m.type(x);
    t.flags = (uint8_t)(t.flags & kStaticVar);
    const ValueId y = add_value(m, t);
    before[at].push_back(
        add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Neg, {x}, {y}));
    return y;
  };
  for (uint32_t oi : I.ops) {
    const Op op = m.ops[oi];
    if (op.kind != OpKind::Binary || op.n_in != 2 || op.n_out != 1) continue;
    const BinaryOp b = (BinaryOp)op.sub;
    if ((b != BinaryOp::Add && b != BinaryOp::Sub) || op.law != 0) continue;
    const ValueId y = m.out(op, 0), l = m.in(op, 0), r = m.in(op, 1);
    if (!f64(m, y) || !f64(m, l) || !f64(m, r)) continue;
    uint32_t mi = product(l, oi, op);
    bool left = true;
    if (mi == kNone) {
      mi = product(r, oi, op);
      left = false;
    }
    if (mi == kNone) continue;
    const Op& mul = m.ops[mi];
    ValueId a = m.in(mul, 0), bb = m.in(mul, 1);
    ValueId c = left ? r : l;
    if (b == BinaryOp::Sub) {
      if (left) {
        c = negate(c, oi);  // a * b - c
      } else if (const_data(m, I, bb) && !const_data(m, I, a)) {
        bb = negate(bb, oi);  // c - a * b
      } else {
        a = negate(a, oi);
      }
    }
    Op& rw = m.ops[oi];
    rw.kind = OpKind::Ternary;
    rw.sub = (uint16_t)TernaryOp::Fma;
    rw.law = 0;
    set_ins(m, oi, {a, bb, c});
    ++fused;
  }
  if (!before.empty()) {
    vector<uint32_t> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](uint32_t r) { regions.push_back(r); });
    for (uint32_t r : regions) {
      vector<uint32_t> ops;
      for (uint32_t oi : m.regions[r].ops) {
        const auto it = before.find(oi);
        if (it != before.end())
          ops.insert(ops.end(), it->second.begin(), it->second.end());
        ops.push_back(oi);
      }
      m.regions[r].ops = std::move(ops);
    }
  }
  if (fused) dead_code(m, fn_idx);
  if (stats) stats->fma_fused += fused;
}

void pass_dense_blas(Module& m, uint32_t fn_idx, PassStats* stats) {
#ifdef STANLI_ACCELERATE
  if (!accelerated_kernels_active()) return;
  const FnInfo I = analyze(m, fn_idx);
  int n = 0;
  for (uint32_t oi : I.ops) {
    const Op& op = m.ops[oi];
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
    m.ops[oi].aux = (uint32_t)m.sites.size() - 1;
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
  vector<uint32_t> ops;
  walk_region(m, m.functions[fn_idx].body,
              [&](uint32_t oi, uint32_t) { ops.push_back(oi); });
  int n = 0;
  for (uint32_t oi : ops) {
    const Op op = m.ops[oi];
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
    Op& w = m.ops[oi];
    w.kind = OpKind::CallKernel;
    w.sub = (uint16_t)KernelCall::Forward;
    w.aux = (uint32_t)m.sites.size() - 1;
    w.law = 0;
    if (m.sites.back().may_throw) w.flags |= kMayThrow;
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
    default:
      return false;
  }
}

// The elements of `v` when they are constants or the module's data.
const double* data_values(const Module& m, const FnInfo& I, ValueId v) {
  if (const double* p = const_data(m, I, v)) return p;
  const uint32_t d = I.def(v);
  if (d == kNone || m.ops[d].kind != OpKind::Arg ||
      (int64_t)m.ops[d].aux + len(m, v) > (int64_t)m.data_pool.size())
    return nullptr;
  return m.data_pool.data() + m.ops[d].aux;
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
  vector<uint32_t> ops;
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
                       uint32_t body_r, uint32_t yield_op, int slot, ValueId iv,
                       int64_t lo, int64_t trip, Interleave* out,
                       std::unordered_set<uint32_t>* chain_ops) {
  const ValueId arg = body.args[(size_t)slot + 1];
  ValueId cur = m.in(m.ops[yield_op], slot);
  vector<uint32_t> inserts;
  for (;;) {
    const uint32_t d = I.def(cur);
    if (d == kNone || I.op_region[d] != body_r ||
        m.ops[d].kind != OpKind::Insert)
      break;
    if (!inserts.empty() && I.n_uses(cur) != 1) return false;
    inserts.push_back(d);
    cur = m.in(m.ops[d], 0);
  }
  if (cur != arg || inserts.size() < 2) return false;
  std::reverse(inserts.begin(), inserts.end());
  const int64_t c = (int64_t)inserts.size();
  const Type& t = m.type(arg);
  if (t.size() != c * trip) return false;
  vector<ValueId> roots;
  for (size_t j = 0; j < inserts.size(); ++j) {
    const Op& op = m.ops[inserts[j]];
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
        vector<uint32_t> ops;
        for (ValueId v : vs) {
          const uint32_t d = I.def(v);
          if (d == kNone || I.op_region[d] != body_r || I.n_uses(v) != 1 ||
              m.ops[d].n_out != 1 || m.ops[d].n_regions ||
              !seen.insert(d).second)
            return false;
          ops.push_back(d);
        }
        const Op& o0 = m.ops[ops[0]];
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
          default:
            return false;
        }
        for (uint32_t oi : ops) {
          const Op& o = m.ops[oi];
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
          for (uint32_t oi : ops) us.push_back(m.in(m.ops[oi], k));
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
  chain_ops->insert(inserts.begin(), inserts.end());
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
int vectorize_loops(Module& m, uint32_t fn_idx, FpMode mode, PassStats* stats) {
  const bool kernels = m.functions[fn_idx].role != FunctionRole::Callback;
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, vector<uint32_t>> replace;
  Remap rm;
  int n_loops = 0;
  for (uint32_t li : I.ops) {
    const Op loop = m.ops[li];
    int64_t lo, hi;
    if (loop.kind != OpKind::For || !for_bounds(m, I, loop, &lo, &hi) ||
        hi < lo)
      continue;
    const int64_t trip = hi - lo + 1;
    if (trip < 2 || trip > INT_MAX) continue;
    // A loop that stays leaves nothing of the attempt in the module, whose
    // pool would otherwise keep the attempt's constants.
    const size_t n_types = m.types.size(), n_ops = m.ops.size(),
                 n_operands = m.operands.size(), n_pool = m.pool.size(),
                 n_sites = m.sites.size();
    const auto keep_loop = [&] {
      m.types.resize(n_types);
      m.ops.resize(n_ops);
      m.operands.resize(n_operands);
      m.pool.resize(n_pool);
      m.sites.resize(n_sites);
    };
    const Region& body = m.region(loop, 0);
    // An index, not a pointer: emitting ops below grows Module::ops.
    const Op* y0 = yield_of(m, body);
    if (!y0 || body.args.size() != (size_t)loop.n_out + 1 ||
        y0->n_in != loop.n_out)
      continue;
    const uint32_t yield_op = body.ops.back();
    const ValueId iv = body.args[0];
    // The lane type: a carried container's shape, or a vector.
    Type lane = Type::vec((int32_t)trip);
    for (int k = 0; k < loop.n_out; ++k)
      if (len(m, body.args[(size_t)k + 1]) == trip)
        lane = m.type(body.args[(size_t)k + 1]);
    lane.flags = 0;
    auto outside = [&](ValueId v) {
      const uint32_t r = I.region_of(v);
      return r != kNone && !I.within(r, loop.first_region);
    };
    // Element i - lo of whole-container access, as a flat affine index.
    auto lane_index = [&](const Op& op, int first, int count, const Type& t) {
      Affine a;
      return t.size() == trip &&
             flat_index_affine(m, I, op, first, count, t, &a) && a.iv == iv.v &&
             a.coef == 1 && a.off == -lo;
    };
    auto lane_type = [&](Elem e, uint8_t flags) {
      Type t = lane;
      t.elem = e;
      t.flags = flags;
      return t;
    };
    std::unordered_map<uint32_t, ValueId> vec;  // lane scalar -> container
    // Index values known for every trip, as the interpreter holds them.
    std::unordered_map<uint32_t, vector<double>> known;
    std::unordered_map<uint32_t, ValueId> materialized;
    // Gather indices, by the index value that the trips' Extracts read.
    std::unordered_map<uint32_t, ValueId> gather_index;
    vector<uint32_t> emitted;
    vector<ValueId> slot_value((size_t)loop.n_out);
    int target_adds = 0, interleave_throwing = 0;
    // The ops of the body that may throw, in body order, and whether each
    // throws on every trip or on none (its lanes are finite data that it
    // accepts whatever their values).
    vector<uint8_t> throwers;
    // Lanes whose elements are all finite constants or finite data.
    std::unordered_set<uint32_t> finite_lanes;
    bool ok = true;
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
        default:
          return false;
      }
      known[out0.v] = std::move(lanes);
      return true;
    };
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
    // A trip's element of a loop-invariant container at one index that
    // every trip reads: that element, read once before the loop, and
    // whether the container is active.
    std::unordered_map<uint32_t, std::pair<ValueId, bool>> uniform;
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
      if (invariant && active && lane_op && mode == FpMode::Default) {
        ValueId& g = spread[v.v];
        if (!g.valid()) {
          if (!zero_index.valid()) {
            const vector<double> zeros((size_t)trip, 0.0);
            const auto c =
                new_const(m, Type::vec((int32_t)trip, Elem::I32), zeros.data());
            emitted.push_back(c.first);
            zero_index = c.second;
          }
          Type gt = Type::vec((int32_t)trip, m.type(v).elem);
          gt.flags = (uint8_t)(m.type(v).flags & kStaticVar);
          g = add_value(m, gt);
          emitted.push_back(add_op(m, OpKind::Gather, 0, {v, zero_index}, {g}));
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
      const auto kt = known.find(v.v);
      if (kt == known.end() || len(m, v) != 1) return false;
      const auto mt = materialized.find(v.v);
      if (mt != materialized.end()) {
        *out = mt->second;
        return true;
      }
      const vector<double>& lanes = kt->second;
      const bool uniform = std::all_of(lanes.begin(), lanes.end(),
                                       [&](double x) { return x == lanes[0]; });
      const Elem e = m.type(v).elem;
      const auto c = new_const(m, uniform ? Type::scalar(e) : lane_type(e, 0),
                               lanes.data());
      emitted.push_back(c.first);
      if (!uniform && all_finite(lanes.data(), trip))
        finite_lanes.insert(c.second.v);
      *out = materialized[v.v] = c.second;
      return true;
    };
    // Row lanes (see above), by the per-trip vector, and the rows calls
    // that only the TargetAdd reads, by the per-trip term.
    std::unordered_map<uint32_t, ValueId> rows, summed;
    std::map<std::pair<uint32_t, int64_t>, ValueId> spread_rows;
    auto row_type = [&](const Type& like, int64_t w) {
      Type t = Type::vec((int32_t)(trip * w), like.elem);
      t.flags = (uint8_t)(like.flags & kStaticVar);
      return t;
    };
    auto emit_const = [&](const vector<double>& x, Elem e) {
      const auto c = new_const(m, Type::vec((int32_t)x.size(), e), x.data());
      emitted.push_back(c.first);
      return c.second;
    };
    RowEmitter re{
        m, trip,
        [&](OpKind kind, uint16_t sub, const vector<ValueId>& ins, Type t,
            uint32_t aux, uint8_t law, uint8_t flags) {
          const ValueId y = add_value(m, t);
          emitted.push_back(add_op(m, kind, sub, ins, {y}, aux, law, flags));
          return y;
        },
        [&](const vector<int32_t>& idx) {
          return emit_const(vector<double>(idx.begin(), idx.end()), Elem::I32);
        }};
    // Rows that an unrolled inner loop filled, column-major: the lanes of
    // its elements end to end, so element k of row r is at k * trip + r.
    // OP_REDUCE_ROWS reads them in place; any other reader takes them
    // trip-major through one Gather (trip_major).
    std::unordered_map<uint32_t, ValueId> column_rows;
    auto trip_major = [&](ValueId v) {
      const auto rt = rows.find(v.v);
      if (rt != rows.end()) return rt;
      const auto ct = column_rows.find(v.v);
      if (ct == column_rows.end()) return rt;
      const int64_t w = len(m, ct->second) / trip;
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
        return len(m, *out) == trip * w;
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
            Type bt = Type::vec((int32_t)trip, Elem::F64);
            bt.flags = (uint8_t)(m.type(e).flags & kStaticVar);
            const ValueId b = add_value(m, bt);
            emitted.push_back(add_op(m, OpKind::Broadcast, 0, {e}, {b}));
            e = b;
          } else if (len(m, e) != trip) {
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
        if (!bind_kernel_site(OP_REDUCE_ROWS, (uint8_t)op.sub, {trip * w}, trip,
                              {(int32_t)w, (int32_t)op.law, (int32_t)op.aux,
                               cols ? 1 : (int32_t)w, cols ? (int32_t)trip : 1},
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
          (KernelCall)op.sub == KernelCall::Forward && !(op.flags & kEffect) &&
          rows_site(m.sites[op.aux], trip, &rs)) {
        const int64_t w = rs.in_len[(size_t)rs.n_in - 1] / trip;
        ValueId z, y;
        if (!row_operand(m.in(op, op.n_in - 1), w, &z) || len(m, z) != trip * w)
          return 0;
        vector<ValueId> ins{z};
        const bool density = rs.out_len == 1;
        if (density) {
          // The outcomes, one per trip; the term goes only to the TargetAdd.
          if (I.n_uses(out0) != 1 || !operand(m.in(op, 0), &y, false)) return 0;
          const Type yt = Type::vec((int32_t)trip, m.type(y).elem);
          if (!same_shape(m.type(y), yt)) {
            const ValueId w1 = add_value(m, yt);
            emitted.push_back(
                add_op(m, len(m, y) == 1 ? OpKind::Broadcast : OpKind::Reshape,
                       0, {y}, {w1}));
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
        default:
          return -1;
      }
    };
    // Interleaved stores: a carried container of C * trip elements that
    // each trip writes with C single-element Inserts, at flat elements
    // C * (i - lo) + j for its j-th Insert in body order, of values that C
    // isomorphic chains of ops compute (interleave_chains). Each chain
    // position becomes one op over C * trip lanes in trip-major order,
    // which is the order in which the loop ran them: the elements keep
    // their bits, a failing call raises the loop's first error, and a
    // Gather's pullback adds in the loop's descending order.
    vector<Interleave> interleaves;
    std::unordered_set<uint32_t> chain_ops;
    if (kernels)
      for (int k = 0; k < loop.n_out; ++k) {
        Interleave il;
        if (interleave_chains(m, I, body, loop.first_region, yield_op, k, iv,
                              lo, trip, &il, &chain_ops)) {
          il.slot = k;
          interleaves.push_back(std::move(il));
        }
      }
    for (uint32_t oi : body.ops) {
      if (!ok) break;
      if (chain_ops.count(oi)) continue;
      const Op op = m.ops[oi];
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
          if (op.kind == OpKind::Binary && kernels && trip > kPairwiseBlock &&
              f64(m, out0) &&
              ((BinaryOp)op.sub == BinaryOp::Add ||
               (BinaryOp)op.sub == BinaryOp::Sub ||
               (BinaryOp)op.sub == BinaryOp::Mul)) {
            ValueId x, y;
            KernelSite s;
            if (operand(m.in(op, 0), &x, false) &&
                operand(m.in(op, 1), &y, false) && f64(m, x) && f64(m, y) &&
                (len(m, x) == trip || len(m, x) == 1) &&
                (len(m, y) == trip || len(m, y) == 1) &&
                (len(m, x) != 1 || len(m, y) != 1) &&
                bind_kernel_site((BinaryOp)op.sub == BinaryOp::Add   ? OP_ADD
                                 : (BinaryOp)op.sub == BinaryOp::Sub ? OP_SUB
                                                                     : OP_MUL,
                                 0, {len(m, x), len(m, y)}, trip, {}, nullptr,
                                 &s)) {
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
            if (same_shape(m.type(x), lane) || m.type(x).rank <= 1) {
              vec[out0.v] = x;
            } else {
              const ValueId w = add_value(
                  m, lane_type(m.type(x).elem,
                               (uint8_t)(m.type(x).flags & kStaticVar)));
              emitted.push_back(add_op(m, OpKind::Reshape, 0, {x}, {w}));
              vec[out0.v] = w;
            }
            if (finite) finite_lanes.insert(vec[out0.v].v);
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
            const int32_t j = (int32_t)(*at)[0];
            const double jd = (double)j;
            const auto c = new_const(m, Type::scalar(Elem::I32), &jd);
            emitted.push_back(c.first);
            Type st = Type::scalar(m.type(x).elem);
            st.flags = (uint8_t)(m.type(x).flags & kStaticVar);
            const ValueId s = add_value(m, st);
            emitted.push_back(
                add_op(m, OpKind::Extract, 0, {x, c.second}, {s}));
            uniform[out0.v] = {s, I.act(x)};
            break;
          }
          ValueId& idx = gather_index[m.in(op, 1).v];
          if (!idx.valid()) {
            const auto c =
                new_const(m, Type::vec((int32_t)trip, Elem::I32), at->data());
            emitted.push_back(c.first);
            idx = c.second;
          }
          Type gt = Type::vec((int32_t)trip, m.type(x).elem);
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
        case OpKind::CallKernel: {
          // A real-argument density, as its elementwise form.
          const ValueId out0 = op.n_out == 1 ? m.out(op, 0) : ValueId{};
          const KernelSite* site =
              op.aux < m.sites.size() ? &m.sites[op.aux] : nullptr;
          if (!kernels || !site || op.n_out != 1 ||
              (KernelCall)op.sub != KernelCall::Forward ||
              !has_op_trait(site->opcode, op_trait::kMergeableDensity) ||
              !site->idata.empty() || site->stateful || site->dyn_lengths ||
              (site->variant & DensityMode::kElementwiseBit) ||
              (op.flags & kEffect) || len(m, out0) != 1 || !f64(m, out0)) {
            ok = false;
            break;
          }
          vector<ValueId> ins;
          vector<int64_t> lens;
          bool any_lane = false;
          for (int k = 0; ok && k < op.n_in; ++k) {
            const ValueId u = m.in(op, k);
            ValueId v;
            if (!f64(m, u) || !operand(u, &v, false)) {
              ok = false;
              break;
            }
            any_lane = any_lane || len(m, v) != 1;
            ins.push_back(v);
            lens.push_back(len(m, v));
          }
          KernelSite s;
          if (!ok || !any_lane ||
              !rebind(*site, site->opcode,
                      (uint8_t)(site->variant | DensityMode::kElementwiseBit),
                      lens, trip, &s)) {
            ok = false;
            break;
          }
          if (op.flags & kMayThrow) {
            bool uniform_throw = true;
            for (size_t k = 0; k < ins.size(); ++k)
              uniform_throw =
                  uniform_throw && (len(m, ins[k]) == 1 ||
                                    (finite_lanes.count(ins[k].v) &&
                                     accepts_any_finite(site->opcode, (int)k)));
            throwers.push_back(uniform_throw ? 1 : 0);
          }
          s.unit_seed = false;
          m.sites.push_back(std::move(s));
          const ValueId w = add_value(
              m,
              lane_type(Elem::F64, (uint8_t)(m.type(out0).flags & kStaticVar)));
          emitted.push_back(add_op(m, OpKind::CallKernel, op.sub, ins, {w},
                                   (uint32_t)m.sites.size() - 1, op.law,
                                   op.flags));
          vec[out0.v] = w;
          densities[w.v] = {emitted.size() - 1, op.aux, out0, lens};
          break;
        }
        case OpKind::Insert: {
          int slot = -1;
          for (int k = 0; k < loop.n_out; ++k)
            if (m.in(op, 0) == body.args[(size_t)k + 1]) slot = k;
          if (slot < 0 || !single_element_insert(m, op) ||
              !lane_index(op, 1, op.n_in - 2, m.type(m.in(op, 0))) ||
              m.in(m.ops[yield_op], slot) != m.out(op, 0) ||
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
          if (const auto st = summed.find(m.in(op, 0).v); st != summed.end()) {
            ok = ++target_adds == 1;
            emitted.push_back(add_op(m, OpKind::TargetAdd, 0, {st->second}, {},
                                     0, 0, op.flags));
            break;
          }
          const auto it = vec.find(m.in(op, 0).v);
          if (it == vec.end() || ++target_adds > 1) {
            ok = false;
            break;
          }
          // A density term that only this TargetAdd reads
          // becomes the density's vector call, which adds the trips' terms
          // in its own order, as pass_reroll_densities' call does for the
          // trips of an unrolled loop.
          const auto dt = densities.find(it->second.v);
          if (dt != densities.end() && I.n_uses(dt->second.out) == 1) {
            const Density& d = dt->second;
            const Op dop = m.ops[emitted[d.at]];
            const KernelSite old = m.sites[d.site];
            KernelSite s;
            if (rebind(old, old.opcode, old.variant, d.lens, 1, &s)) {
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
          emitted.push_back(add_op(m, OpKind::TargetAdd, 0, {it->second}, {}, 0,
                                   0, op.flags));
          break;
        }
        default:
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
        const auto c = new_const(m, Type::vec((int32_t)n, Elem::I32), x.data());
        emitted.push_back(c.first);
        return c.second;
      };
      std::unordered_map<uint32_t, ValueId> lv, wide;
      ValueId repeat, zeros;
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
          if (!active || !lane_op || mode == FpMode::Fast) {
            *w = u;
            return true;
          }
          ValueId& g = wide[u.v];
          if (!g.valid()) {
            if (!zeros.valid()) zeros = index_const(vector<double>((size_t)n));
            g = add_value(m, ltype(m.type(u).elem, m.type(u).flags));
            emitted.push_back(add_op(m, OpKind::Gather, 0, {u, zeros}, {g}));
          }
          *w = g;
          return true;
        }
        if (len(m, u) != trip) return false;
        ValueId& g = wide[u.v];
        if (!g.valid()) {
          if (!repeat.valid()) {
            vector<double> r((size_t)n);
            for (int64_t e = 0; e < n; ++e) r[(size_t)e] = (double)(e / il.c);
            repeat = index_const(r);
          }
          g = add_value(m, ltype(m.type(u).elem, m.type(u).flags));
          emitted.push_back(add_op(m, OpKind::Gather, 0, {u, repeat}, {g}));
        }
        *w = g;
        return true;
      };
      for (const ChainGroup& g : il.groups) {
        if (!ok) break;
        const Op o0 = m.ops[g.ops[0]];
        const ValueId out0 = m.out(o0, 0);
        if (o0.kind == OpKind::Extract) {
          // Elements of a loop-invariant container at indices known on
          // every trip: one Gather in trip-major order.
          const ValueId x = m.in(o0, 0);
          vector<double> idx((size_t)n);
          ok = o0.n_in == 2 && outside(x) && m.type(x).rank <= 1;
          for (size_t j = 0; ok && j < g.ops.size(); ++j) {
            const vector<double>* at = known_of(m.in(m.ops[g.ops[j]], 1));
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
          for (uint32_t oi : g.ops) same = same && m.in(m.ops[oi], k) == u;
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
    if (!ok) {
      keep_loop();
      continue;
    }
    // Every carried value is one container written whole; each carried
    // argument is read only by its Insert.
    for (int k = 0; ok && k < loop.n_out; ++k) {
      const ValueId a = body.args[(size_t)k + 1];
      int64_t width = 1;
      for (const Interleave& il : interleaves)
        if (il.slot == k) width = il.c;
      ok = slot_value[(size_t)k].valid() && I.n_uses(a) == 1 &&
           len(m, a) == width * trip;
    }
    // Lane values must not escape except through Inserts and the
    // TargetAdd; the index must feed indices only.
    for (uint32_t oi : body.ops) {
      if (!ok) break;
      const Op& op = m.ops[oi];
      for (int j = 0; ok && j < op.n_out; ++j)
        for (const auto& u : I.users[m.out(op, j).v])
          if (I.op_region[u.first] != loop.first_region) ok = false;
    }
    for (const auto& u : I.users[iv.v])
      if (I.op_region[u.first] != loop.first_region) ok = false;
    if (!ok) {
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
    replace[li] = std::move(emitted);
    ++n_loops;
  }
  if (!n_loops) return 0;
  vector<uint32_t> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](uint32_t r) { regions.push_back(r); });
  for (uint32_t r : regions) {
    vector<uint32_t> ops;
    for (uint32_t oi : m.regions[r].ops) {
      const auto it = replace.find(oi);
      if (it == replace.end())
        ops.push_back(oi);
      else
        ops.insert(ops.end(), it->second.begin(), it->second.end());
    }
    m.regions[r].ops = std::move(ops);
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
  auto term = [&](ValueId t) -> uint32_t {
    const uint32_t d = I.def(t);
    if (d == kNone || I.n_uses(t) != 1 || I.users[t.v].size() != 1)
      return kNone;
    const Op& c = m.ops[d];
    if (c.kind != OpKind::CallKernel ||
        (KernelCall)c.sub != KernelCall::Forward || c.n_out != 1 ||
        (c.flags & kEffect) || len(m, t) != 1 || !f64(m, t))
      return kNone;
    const KernelSite& s = m.sites[c.aux];
    if (!has_op_trait(s.opcode, op_trait::kMergeableAnyDensity) ||
        s.opcode == OP_BINOMIAL_LPMF || s.opcode == OP_BINOMIAL_LOGIT_LPMF ||
        s.opcode == OP_BETA_BINOMIAL_LPMF || s.udata || s.stateful ||
        s.dyn_lengths != 0 || DensityMode::of(s.variant).elementwise)
      return kNone;
    const bool outcomes =
        has_op_trait(s.opcode, op_trait::kMergeableIdataDensity);
    const size_t header = (size_t)outcome_idata_header(s.opcode);
    if (s.idata.size() != (outcomes ? 1 + header : 0)) return kNone;
    // One term per lane: a scalar argument, except the cutpoints of an
    // ordered density, which every lane of a chain must share.
    for (int k = 0; k < c.n_in; ++k)
      if (len(m, m.in(c, k)) != 1 && (header == 0 || k == 0)) return kNone;
    return d;
  };
  auto same_call = [&](uint32_t a, uint32_t b) {
    const Op &x = m.ops[a], &y = m.ops[b];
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
    uint32_t region = kNone;
    ValueId head;
    vector<uint32_t> adds, calls;
  };
  vector<Chain> chains;
  for (uint32_t r : I.regions) {
    std::unordered_map<uint32_t, size_t> tail;  // a_k -> its chain
    for (uint32_t oi : m.regions[r].ops) {
      const Op& op = m.ops[oi];
      if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::Add ||
          op.n_in != 2 || op.n_out != 1 || (op.flags & (kEffect | kMayThrow)))
        continue;
      const ValueId y = m.out(op, 0), x = m.in(op, 0);
      const uint32_t call = term(m.in(op, 1));
      if (call == kNone || I.op_region[call] != r || len(m, y) != 1 ||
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
  std::unordered_map<uint32_t, vector<uint32_t>> before;  // a_n -> new ops
  vector<uint8_t> drop(m.ops.size(), 0);
  int n_chains = 0;
  for (const Chain& c : chains) {
    const size_t n = c.calls.size();
    if ((int64_t)n <= kPlainSumMax) continue;
    // Nothing between the first call and the last add may throw or have
    // an effect, except the chain's own calls.
    std::unordered_set<uint32_t> own(c.calls.begin(), c.calls.end());
    own.insert(c.adds.begin(), c.adds.end());
    const vector<uint32_t>& ops = m.regions[c.region].ops;
    uint32_t from = I.op_pos[c.adds.back()];
    for (uint32_t call : c.calls) from = std::min(from, I.op_pos[call]);
    bool quiet = true;
    for (uint32_t p = from; quiet && p < I.op_pos[c.adds.back()]; ++p) {
      const Op& x = m.ops[ops[p]];
      if (own.count(ops[p])) continue;
      quiet = !(x.flags & (kEffect | kMayThrow)) &&
              x.kind != OpKind::CheckIndex && x.kind != OpKind::Rng &&
              !stateful_kernel(m, x) &&
              (!is_control(x.kind) ||
               (x.kind == OpKind::If && pure_subtree(m, x, false)));
    }
    if (!quiet) continue;
    const Op first = m.ops[c.calls[0]];
    const KernelSite site0 = m.sites[first.aux];
    // The vector call has n terms when its outcomes are in idata or some
    // argument varies across the lanes; such an argument must be an f64,
    // which the Concat or the constant vector holds.
    bool lanes = has_op_trait(site0.opcode, op_trait::kMergeableIdataDensity),
         fits = true;
    for (int k = 0; k < first.n_in; ++k)
      for (size_t l = 1; l < n; ++l)
        if (m.in(m.ops[c.calls[l]], k) != m.in(first, k)) {
          lanes = true;
          for (uint32_t call : c.calls)
            fits = fits && f64(m, m.in(m.ops[call], k));
          break;
        }
    if (!lanes || !fits) continue;
    vector<uint32_t> emitted;
    vector<ValueId> ins;
    vector<int64_t> lens;
    uint8_t flags = 0;
    for (int k = 0; k < first.n_in; ++k) {
      vector<ValueId> col(n);
      bool equal = true, consts = true;
      vector<double> xs(n);
      for (size_t l = 0; l < n; ++l) {
        col[l] = m.in(m.ops[c.calls[l]], k);
        equal = equal && col[l] == col[0];
        consts = consts && const_scalar(m, I, col[l], &xs[l]);
      }
      ValueId v = col[0];
      if (!equal) {
        if (consts) {
          const auto cv = new_const(m, Type::vec((int32_t)n), xs.data());
          emitted.push_back(cv.first);
          v = cv.second;
        } else {
          uint8_t sv = 0;
          for (ValueId x : col) sv |= (uint8_t)(m.type(x).flags & kStaticVar);
          Type t = Type::vec((int32_t)n);
          t.flags = sv;
          v = add_value(m, t);
          emitted.push_back(add_op(m, OpKind::Concat, 0, col, {v}));
        }
      }
      ins.push_back(v);
      lens.push_back(len(m, v));
      flags |= (uint8_t)(m.type(v).flags & kStaticVar);
    }
    vector<int32_t> idata;
    if (has_op_trait(site0.opcode, op_trait::kMergeableIdataDensity)) {
      for (uint32_t call : c.calls)
        idata.push_back(m.sites[m.ops[call].aux].idata[0]);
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
    const uint32_t last = c.adds.back();
    m.operands[m.ops[last].first_in] = c.head;
    m.operands[m.ops[last].first_in + 1] = lp;
    for (uint32_t call : c.calls) drop[call] = 1;
    for (size_t k = 0; k + 1 < n; ++k) drop[c.adds[k]] = 1;
    before[last] = std::move(emitted);
    ++n_chains;
  }
  if (!n_chains) return 0;
  vector<uint32_t> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](uint32_t r) { regions.push_back(r); });
  for (uint32_t r : regions) {
    vector<uint32_t> out;
    for (uint32_t oi : m.regions[r].ops) {
      if (oi < drop.size() && drop[oi]) continue;
      const auto it = before.find(oi);
      if (it != before.end())
        out.insert(out.end(), it->second.begin(), it->second.end());
      out.push_back(oi);
    }
    m.regions[r].ops = std::move(out);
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
  std::function<void(uint32_t)> walk = [&](uint32_t r) {
    vector<uint32_t> ops;
    ops.reserve(m.regions[r].ops.size());
    for (uint32_t oi : m.regions[r].ops) {
      for (int k = 0; k < m.ops[oi].n_regions; ++k)
        walk(m.ops[oi].first_region + (uint32_t)k);
      const Op op = m.ops[oi];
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
        const uint32_t d = I.def(v);
        if (len(m, v) == n && d != kNone && m.ops[d].kind == OpKind::Const &&
            m.type(v).elem == Elem::F64)
          c_at = k;
      }
      if (c_at < 0 || len(m, m.in(op, 1 - c_at)) != 1) continue;
      const ValueId c = m.in(op, c_at);
      const double* cv = &m.pool[m.ops[I.def(c)].aux];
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
      const uint32_t uc = const_op_for(m, u, uniq.data());
      Type st = Type::vec((int32_t)d);
      st.flags = yt.flags;
      const ValueId s = add_value(m, st);
      vector<ValueId> ins{m.in(op, 0), m.in(op, 1)};
      ins[(size_t)c_at] = u;
      const uint32_t small =
          add_op(m, OpKind::Binary, op.sub, ins, {s}, op.aux, op.law, op.flags);
      const auto ic =
          new_const(m, Type::vec((int32_t)n, Elem::I32), idx.data());
      // The op itself becomes the Gather, so that its output keeps its id.
      Op& g = m.ops[oi];
      g.kind = OpKind::Gather;
      g.sub = 0;
      g.law = 0;
      g.flags = 0;
      g.aux = 0;
      set_ins(m, oi, {s, ic.second});
      ops.insert(ops.end() - 1, {uc, small, ic.first});
      ++done;
    }
    m.regions[r].ops = std::move(ops);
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
  walk_region(m, m.functions[fn_idx].body, [&](uint32_t li, uint32_t) {
    Op& loop = m.ops[li];
    if (loop.kind != OpKind::For || (loop.law & kForReverse) ||
        loop.n_out != 0 || loop.n_regions != 1 ||
        m.region(loop, 0).args.size() != 1)
      return;
    bool ok = true;
    walk_region(m, loop.first_region, [&](uint32_t oi, uint32_t) {
      const Op& op = m.ops[oi];
      if (is_loop(op.kind) || op.kind == OpKind::Print ||
          op.kind == OpKind::Rng || op.kind == OpKind::FatalError ||
          (op.kind == OpKind::CallKernel && stateful_kernel(m, op)))
        ok = false;
      for (int k = 0; k < op.n_out; ++k) ok = ok && len(m, m.out(op, k)) == 1;
    });
    if (!ok) return;
    loop.law |= kForBlock;
    ++n;
  });
  return n;
}

void vectorize_for_interp(Module& m, uint32_t fn_idx, FpMode mode,
                          PassStats* stats) {
  if (m.functions[fn_idx].role != FunctionRole::Callback &&
      reroll_add_chains(m, fn_idx))
    pass_dce_and_cleanup(m, fn_idx, stats);
  int vectorized = -1;
  std::set<uint32_t> owners = inner_unroll_owners(m, fn_idx);
  while (!owners.empty()) {
    Module trial = m;
    PassStats ts = stats ? *stats : PassStats{};
    unroll_inner_loops(trial, fn_idx, owners, &ts);
    const int n = vectorize_loops(trial, fn_idx, mode, &ts);
    // A vectorized loop is no longer in the function; op indices are
    // stable, since the passes only append ops.
    const FnInfo T = analyze(trial, fn_idx);
    std::set<uint32_t> kept = owners;
    for (uint32_t oi : T.ops) kept.erase(oi);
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
  if (vectorized < 0) vectorized = vectorize_loops(m, fn_idx, mode, stats);
  if (vectorized) {
    // The vectorized loops' Gathers, constants and elementwise ops have not
    // seen the passes that ran before: fold what depends only on data,
    // merge repeated reads and forward stores into the new containers.
    PassOptions o;
    o.fp_mode = mode;
    o.inplace_coalesce = false;
    pass_const_fold_and_licm(m, fn_idx, o, stats);
    pass_cse(m, fn_idx, o, stats);
    pass_forward_stores_and_inplace(m, fn_idx, o, stats);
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
  // Called without PassOptions (the whole-model lowering, after GLM fusion).
  vectorize_for_interp(m, fn_idx, FpMode::Default, stats);
}

void pass_dce_and_cleanup(Module& m, uint32_t fn_idx, PassStats* stats) {
  for (int round = 0; round < 4; ++round) {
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
    default:
      return false;
  }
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
    default:
      return false;
  }
}

// An op that changes what the program returns or does: the roots of the
// values that the model reads. A check (kMayThrow, CheckIndex) is not one:
// the ops whose values only a check reads are still unread, and a loop
// that holds only checks does not make the values that it carries read.
bool value_root(const Op& op) {
  if (op.kind == OpKind::CheckIndex) return false;
  if (op.flags & kEffect) return true;
  switch (op.kind) {
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::Rng:
      return true;
    default:
      return false;
  }
}

}  // namespace

int mark_unread_ops(Module& m, uint32_t fn_idx, bool forward_only) {
  const FnInfo I = analyze(m, fn_idx);
  vector<uint8_t> live_op(m.ops.size(), 0), live_val(m.types.size(), 0);
  for (ValueId r : m.functions[fn_idx].results) live_val[r.v] = 1;
  liveness(m, I.ops, live_op, live_val, value_root);
  int marked = 0;
  for (uint32_t oi : I.ops) {
    Op& op = m.ops[oi];
    if (live_op[oi] || op.kind == OpKind::Yield || is_control(op.kind))
      continue;
    bool var = false;
    for (int k = 0; k < op.n_out; ++k)
      var = var || m.type(m.out(op, k)).has(kStaticVar);
    const bool keep = calls_checked_math(op) ||
                      (!forward_only && var && value_dependent_pullback(m, op));
    if (!keep) continue;
    op.flags = (uint8_t)(op.flags | kMayThrow | kKeepUnread);
    ++marked;
  }
  return marked;
}

// ---------------------------------------------------------------------------
// Unrolling small density loops (fast mode)

namespace {

void clone_region(Module& m, uint32_t src, uint32_t dst,
                  std::unordered_map<uint32_t, ValueId>& vmap);

// Copies op `oi`: new values for its outputs, new regions (cloned) for its
// regions, and a new site for a kernel call. Inputs map through `vmap`;
// values that it does not map stay as they are. Returns the new op.
uint32_t clone_op(Module& m, uint32_t oi,
                  std::unordered_map<uint32_t, ValueId>& vmap) {
  const auto map = [&](ValueId v) {
    const auto it = vmap.find(v.v);
    return it == vmap.end() ? v : it->second;
  };
  const Op op = m.ops[oi];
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
  uint32_t first_region = 0;
  if (op.n_regions) {
    first_region = (uint32_t)m.regions.size();
    m.regions.resize(m.regions.size() + op.n_regions);
    for (uint16_t k = 0; k < op.n_regions; ++k)
      clone_region(m, op.first_region + k, first_region + k, vmap);
  }
  const uint32_t no =
      add_op(m, op.kind, op.sub, ins, outs, aux, op.law, op.flags);
  m.ops[no].n_regions = op.n_regions;
  m.ops[no].first_region = first_region;
  return no;
}

// Copies region `src` into the empty region `dst`: new values for its
// arguments and every op's outputs, new regions for nested ops, and a new
// site for each kernel call. Values defined outside `src` stay as they are.
void clone_region(Module& m, uint32_t src, uint32_t dst,
                  std::unordered_map<uint32_t, ValueId>& vmap) {
  for (ValueId a : m.regions[src].args) {
    const ValueId na = add_value(m, m.type(a));
    vmap[a.v] = na;
    m.regions[dst].args.push_back(na);
  }
  const vector<uint32_t> ops = m.regions[src].ops;
  for (uint32_t oi : ops) {
    const uint32_t no = clone_op(m, oi, vmap);
    m.regions[dst].ops.push_back(no);
  }
}

// Trips lo .. hi - 1 of For op `oi`, which has constant bounds, become
// one-trip copies before it, each fed by the one before; the loop itself
// keeps trip hi. pass_dce_and_cleanup then inlines every one-trip loop.
void peel_trips(Module& m, const FnInfo& J, uint32_t oi, int64_t lo,
                int64_t hi) {
  const uint32_t parent = J.op_region[oi];
  const Type tb = m.type(m.in(m.ops[oi], 0));
  vector<ValueId> carried;
  for (int k = 2; k < m.ops[oi].n_in; ++k)
    carried.push_back(m.in(m.ops[oi], k));
  vector<uint32_t> before;
  for (int64_t t = lo; t < hi; ++t) {
    const double x = (double)t;
    const auto c = new_const(m, tb, &x);
    before.push_back(c.first);
    std::unordered_map<uint32_t, ValueId> vmap;
    const uint32_t r = (uint32_t)m.regions.size();
    m.regions.emplace_back();
    clone_region(m, m.ops[oi].first_region, r, vmap);
    vector<ValueId> ins{c.second, c.second};
    ins.insert(ins.end(), carried.begin(), carried.end());
    vector<ValueId> outs;
    for (int k = 0; k < m.ops[oi].n_out; ++k)
      outs.push_back(add_value(m, m.type(m.out(m.ops[oi], k))));
    const uint32_t f = add_op(m, OpKind::For, 0, ins, outs);
    m.ops[f].n_regions = 1;
    m.ops[f].first_region = r;
    before.push_back(f);
    carried = outs;
  }
  const double last = (double)hi;
  const auto c = new_const(m, tb, &last);
  before.push_back(c.first);
  vector<ValueId> ins{c.second, c.second};
  ins.insert(ins.end(), carried.begin(), carried.end());
  set_ins(m, oi, ins);
  vector<uint32_t>& pops = m.regions[parent].ops;
  pops.insert(pops.begin() + J.op_pos[oi], before.begin(), before.end());
}

// A loop of at most this many trips, inside another loop, is unrolled for
// vectorize_loops, when its copies hold at most kInnerUnrollOps ops.
constexpr int64_t kInnerUnrollTrips = 16;
constexpr int64_t kInnerUnrollOps = 256;

// The loops that unroll_inner_loops may unroll, with the outer loop of each.
vector<std::pair<uint32_t, uint32_t>> inner_unroll_loops(const Module& m,
                                                         const FnInfo& I) {
  vector<std::pair<uint32_t, uint32_t>> loops;
  for (uint32_t oi : I.ops) {
    const Op& op = m.ops[oi];
    int64_t lo = 0, hi = 0;
    if (op.kind != OpKind::For || op.law != 0 || op.n_regions != 1 ||
        !for_bounds(m, I, op, &lo, &hi) || hi <= lo ||
        hi - lo + 1 > kInnerUnrollTrips)
      continue;
    const uint32_t owner = I.region_owner[I.op_region[oi]];
    int64_t olo = 0, ohi = 0;
    if (owner == kNone || m.ops[owner].kind != OpKind::For ||
        !for_bounds(m, I, m.ops[owner], &olo, &ohi))
      continue;
    const Region& body = m.region(op, 0);
    if ((size_t)op.n_in != body.args.size() + 1) continue;
    bool ok = true;
    for (uint32_t x : body.ops) {
      const Op& e = m.ops[x];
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
    owners.insert(owner);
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
  vector<uint32_t> loops;
  for (const auto& [loop, owner] : inner_unroll_loops(m, I))
    if (owners.count(owner)) loops.push_back(loop);
  // Last first: copies go in front of their loop, which moves only the ops
  // after it, so the analysis still places every earlier loop.
  for (auto it = loops.rbegin(); it != loops.rend(); ++it) {
    int64_t lo = 0, hi = 0;
    for_bounds(m, I, m.ops[*it], &lo, &hi);
    peel_trips(m, I, *it, lo, hi);
  }
  if (!loops.empty()) pass_dce_and_cleanup(m, fn_idx, stats);
  return (int)loops.size();
}

}  // namespace

int pass_unroll_density_loops(Module& m, uint32_t fn_idx,
                              const PassOptions& opt, int64_t max_trips,
                              int64_t max_ops, PassStats* stats) {
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }
  // A bound that a Const or a scalar data Arg defines.
  const auto bounds = [&](const FnInfo& I, const Op& op, int64_t* lo,
                          int64_t* hi) {
    int64_t b[2];
    for (int k = 0; k < 2; ++k) {
      const ValueId v = m.in(op, k);
      double x;
      const uint32_t d = I.def(v);
      if (const_scalar(m, I, v, &x)) {
      } else if (d != kNone && m.ops[d].kind == OpKind::Arg && data &&
                 len(m, v) == 1 && (int64_t)m.ops[d].aux < data_size) {
        x = data[m.ops[d].aux];
      } else {
        return false;
      }
      if (x != std::trunc(x) || !fits_i32((int64_t)x)) return false;
      b[k] = (int64_t)x;
    }
    *lo = b[0];
    *hi = b[1];
    return true;
  };
  const FnInfo I = analyze(m, fn_idx);
  vector<uint32_t> loops;
  for (uint32_t oi : I.ops) {
    const Op& op = m.ops[oi];
    int64_t lo = 0, hi = 0;
    if (op.kind != OpKind::For || op.law != 0 || op.n_regions != 1 ||
        !bounds(I, op, &lo, &hi) || hi <= lo || hi - lo + 1 > max_trips)
      continue;
    const Region& body = m.region(op, 0);
    if (body.args.empty() || (size_t)op.n_in != body.args.size() + 1) continue;
    bool ok = true, density = false;
    int64_t n_ops = 0;
    walk_region(m, op.first_region, [&](uint32_t x, uint32_t) {
      const Op& e = m.ops[x];
      ++n_ops;
      // The copies run every op in its original order, effects included;
      // a kernel with state keeps it per site, so its copies would not
      // share it.
      if (is_loop(e.kind) || stateful_kernel(m, e) || e.kind == OpKind::Rng)
        ok = false;
      if (e.kind == OpKind::CallKernel &&
          has_op_trait(m.sites[e.aux].opcode, op_trait::kMergeableAnyDensity))
        density = true;
    });
    if (ok && density && n_ops * (hi - lo + 1) <= max_ops) loops.push_back(oi);
  }
  int unrolled = 0;
  for (uint32_t oi : loops) {
    const FnInfo J = analyze(m, fn_idx);
    int64_t lo = 0, hi = 0;
    if (!bounds(J, m.ops[oi], &lo, &hi)) continue;
    peel_trips(m, J, oi, lo, hi);
    ++unrolled;
  }
  if (unrolled) pass_dce_and_cleanup(m, fn_idx, stats);
  return unrolled;
}

// ---------------------------------------------------------------------------
// Dot products of runs

int pass_fuse_run_dots(Module& m, uint32_t fn_idx, bool gradient,
                       PassStats* stats) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp)
    return 0;
  const FnInfo I = analyze(m, fn_idx);
  // Whether region r runs more than once per call: it or an ancestor is a
  // loop body.
  auto repeated = [&](uint32_t r) {
    for (int guard = 0; r != kNone && guard < 1 << 20; ++guard) {
      const uint32_t owner = I.region_owner[r];
      if (owner != kNone && is_loop(m.ops[owner].kind)) return true;
      r = I.region_parent[r];
    }
    return false;
  };
  // A value that the Bwd may read where the Fwd left it: a parameter, or an
  // Arg or Const defined once per call. Nothing overwrites these.
  auto immutable = [&](ValueId v) {
    if (v.v < I.is_param.size() && I.is_param[v.v]) return true;
    const uint32_t d = I.def(v);
    if (d == kNone || repeated(I.op_region[d])) return false;
    return m.ops[d].kind == OpKind::Arg || m.ops[d].kind == OpKind::Const;
  };
  struct Side {
    ValueId v, base, start;
    uint32_t gather = kNone;  // the Gather that goes
    int32_t offset = 0;       // added to start (a constant run)
  };
  // The run that a Gather `g` of n elements reads, as (base, start,
  // offset): a run Gather; or a Gather at constant ascending contiguous
  // indices c0, c0 + 1, .. that are in range (it cannot throw), of a run
  // Gather that stays (so its check runs) or cannot throw, or of any value.
  auto run_of = [&](uint32_t g, int64_t n, ValueId* base, ValueId* start,
                    int32_t* offset) {
    const Op& gop = m.ops[g];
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
    const uint32_t inner = I.def(x);
    if (inner == kNone) return true;
    const Op& iop = m.ops[inner];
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
  std::unordered_map<uint32_t, vector<uint32_t>> before;  // op -> new ops
  vector<uint8_t> drop(m.ops.size(), 0);
  int fused = 0;
  for (uint32_t oi : I.ops) {
    const Op op = m.ops[oi];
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
    const uint32_t r = I.op_region[oi];
    Side side[2];
    bool ok = true, any = false;
    for (int k = 0; k < 2 && ok; ++k) {
      Side& sd = side[k];
      sd.v = m.in(op, k);
      sd.base = sd.v;
      const Type& t = m.type(sd.v);
      if (t.elem != Elem::F64 || t.size_class != SizeClass::Static) ok = false;
      const uint32_t g = I.def(sd.v);
      if (!ok || g == kNone || I.n_uses(sd.v) != 1 || I.op_region[g] != r ||
          I.op_pos[g] >= I.op_pos[oi])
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
    uint32_t first = I.op_pos[oi];
    for (const Side& sd : side)
      if (sd.gather != kNone) first = std::min(first, I.op_pos[sd.gather]);
    const vector<uint32_t>& rops = m.regions[r].ops;
    for (uint32_t pos = first; pos < I.op_pos[oi] && ok; ++pos) {
      const uint32_t q = rops[pos];
      if (q == side[0].gather || q == side[1].gather) continue;
      const Op& qo = m.ops[q];
      if ((qo.flags & (kEffect | kMayThrow)) || qo.n_regions != 0) ok = false;
    }
    if (!ok) continue;
    // a is the run checked first, as the Gathers ran.
    if (side[1].gather != kNone &&
        (side[0].gather == kNone ||
         I.op_pos[side[1].gather] < I.op_pos[side[0].gather]))
      std::swap(side[0], side[1]);
    uint8_t flags = 0;
    for (Side& sd : side) {
      if (sd.gather != kNone) {
        flags |= (uint8_t)(m.ops[sd.gather].flags & kMayThrow);
        drop[sd.gather] = 1;
      }
      if (sd.start.valid() && sd.offset == 0) continue;
      const double at = (double)sd.offset;
      const auto c = new_const(m, Type::scalar(Elem::I32), &at);
      before[oi].push_back(c.first);
      if (!sd.start.valid()) {
        sd.start = c.second;
        continue;
      }
      // The run of a run: the inner start plus the offset, which the inner
      // Gather's check keeps in int range.
      const ValueId sum = add_value(m, Type::scalar(Elem::I32));
      before[oi].push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                                  {sd.start, c.second}, {sum}));
      sd.start = sum;
    }
    Op& rw = m.ops[oi];
    rw.kind = OpKind::DotRun;
    rw.sub = site.variant;
    rw.law = 0;
    rw.flags = flags;
    rw.aux = (uint32_t)n;
    set_ins(m, oi, {side[0].base, side[0].start, side[1].base, side[1].start});
    ++fused;
  }
  if (!fused) return 0;
  drop.resize(m.ops.size(), 0);
  drop_ops(m, fn_idx, drop);
  if (!before.empty()) {
    vector<uint32_t> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](uint32_t r) { regions.push_back(r); });
    for (uint32_t r : regions) {
      vector<uint32_t> ops;
      for (uint32_t oi : m.regions[r].ops) {
        const auto it = before.find(oi);
        if (it != before.end())
          ops.insert(ops.end(), it->second.begin(), it->second.end());
        ops.push_back(oi);
      }
      m.regions[r].ops = std::move(ops);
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

int64_t subtree_size(const Module& m, uint32_t r) {
  int64_t n = 0;
  walk_region(m, r, [&](uint32_t, uint32_t) { ++n; });
  return n;
}

// One round: every For whose body holds, at its top level, an If on a
// condition that the loop does not define becomes If(c) { the loop with c
// true } else { the loop with c false }. Each copy reads a constant in place
// of c, so the cleanup that follows folds the branch in it. Inner loops go
// first. Returns the number of loops unswitched.
int unswitch_round(Module& m, uint32_t fn_idx, int64_t* budget) {
  int n = 0;
  const auto try_loop = [&](uint32_t li) -> uint32_t {
    const Op loop = m.ops[li];
    if (loop.kind != OpKind::For || loop.law != 0 || loop.n_regions != 1)
      return kNone;
    const uint32_t body = loop.first_region;
    std::unordered_set<uint32_t> inside;
    walk_regions(m, body, [&](uint32_t r) {
      for (ValueId a : m.regions[r].args) inside.insert(a.v);
      for (uint32_t oi : m.regions[r].ops) {
        const Op& x = m.ops[oi];
        for (int j = 0; j < x.n_out; ++j) inside.insert(m.out(x, j).v);
      }
    });
    ValueId cond{kNone};
    for (uint32_t oi : m.regions[body].ops) {
      const Op& x = m.ops[oi];
      if (x.kind != OpKind::If || x.n_regions != 2 || x.n_in < 1) continue;
      const ValueId c = m.in(x, 0);
      if (!inside.count(c.v) && len(m, c) == 1 && m.type(c).elem == Elem::I1) {
        cond = c;
        break;
      }
    }
    if (cond.v == kNone) return kNone;
    const int64_t size = subtree_size(m, body) + 1;
    if (size > kUnswitchMaxLoopOps || 2 * size > *budget) return kNone;
    *budget -= 2 * size;
    const uint32_t arms = (uint32_t)m.regions.size();
    m.regions.resize(m.regions.size() + 2);
    vector<ValueId> loop_outs = outs_of(m, loop);
    for (uint32_t arm = 0; arm < 2; ++arm) {
      const double x = arm == 0 ? 1.0 : 0.0;
      const auto [cop, c] = new_const(m, m.type(cond), &x);
      std::unordered_map<uint32_t, ValueId> vmap{{cond.v, c}};
      const uint32_t copy = clone_op(m, li, vmap);
      vector<ValueId> ys;
      for (ValueId y : loop_outs) ys.push_back(vmap.at(y.v));
      const uint32_t yield = add_op(m, OpKind::Yield, 0, ys, {});
      m.regions[arms + arm].ops = {cop, copy, yield};
    }
    vector<ValueId> outs;
    for (ValueId y : loop_outs) outs.push_back(add_value(m, m.type(y)));
    const uint32_t branch = add_op(m, OpKind::If, 0, {cond}, outs);
    m.ops[branch].n_regions = 2;
    m.ops[branch].first_region = arms;
    // At once: a loop around this one may be copied later in this round,
    // and its copies must read the If's results.
    Remap rm;
    for (size_t k = 0; k < outs.size(); ++k) rm.set(loop_outs[k], outs[k]);
    apply_remap(m, fn_idx, rm);
    ++n;
    return branch;
  };
  std::function<void(uint32_t)> region = [&](uint32_t r) {
    const vector<uint32_t> ops = m.regions[r].ops;
    vector<uint32_t> out;
    out.reserve(ops.size());
    for (uint32_t oi : ops) {
      const Op op = m.ops[oi];
      for (int k = 0; k < op.n_regions; ++k)
        region(op.first_region + (uint32_t)k);
      const uint32_t branch = try_loop(oi);
      out.push_back(branch != kNone ? branch : oi);
    }
    m.regions[r].ops = std::move(out);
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
// outside the If, chooses between those values: each of its outputs
// becomes a Select of the condition and the two yielded values. Nothing is
// computed in either branch, so nothing can throw or differ, and the
// adjoint of an output reaches the chosen value as the If's would. A loop
// body that holds such Ifs (lowering emits one for c ? a : b) then runs
// without a branch per trip. Every mode.
int ifs_to_selects(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx);
  int done = 0;
  for (uint32_t oi : I.ops) {
    const Op op = m.ops[oi];
    if (op.kind != OpKind::If || op.n_regions != 2 || op.n_in != 1 ||
        op.n_out == 0 || (op.flags & kEffect))
      continue;
    const Region& t = m.regions[op.first_region];
    const Region& e = m.regions[op.first_region + 1];
    if (t.ops.size() != 1 || e.ops.size() != 1 || !t.args.empty() ||
        !e.args.empty() || m.type(m.in(op, 0)).elem != Elem::I1 ||
        len(m, m.in(op, 0)) != 1)
      continue;
    // Copies: add_op below grows m.ops.
    const Op ty = m.ops[t.ops[0]];
    const Op ey = m.ops[e.ops[0]];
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
    // One Select per output, in place of the If.
    vector<uint32_t> sel;
    for (int k = 0; k < op.n_out; ++k)
      sel.push_back(add_op(m, OpKind::Select, 0,
                           {m.in(op, 0), m.in(ty, k), m.in(ey, k)},
                           {m.out(op, k)}));
    vector<uint32_t>& ops = m.regions[I.op_region[oi]].ops;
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
    if (len(m, idx) != 1 || p[0] != std::trunc(p[0]) || p[0] < 0 ||
        p[0] + (double)n > (double)t.size())
      return false;
    for (int64_t k = 0; k < n; ++k) pos->insert((int64_t)p[0] + k);
    return true;
  }
  if (op.law != 0) return false;
  for (int64_t k = 0; k < len(m, idx); ++k) {
    if (p[k] != std::trunc(p[k]) || p[k] < 0 || p[k] >= (double)t.size())
      return false;
    pos->insert((int64_t)p[k]);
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
    default:
      return false;
  }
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
  for (uint32_t oi : I.ops) {
    const Op loop = m.ops[oi];
    if (loop.kind != OpKind::For || loop.law != 0 || loop.n_regions != 1 ||
        loop.n_out == 0 || loop.n_in != loop.n_out + 2)
      continue;
    const Region& body = m.region(loop, 0);
    if (body.args.size() != (size_t)loop.n_out + 1 || body.ops.empty() ||
        I.n_uses(body.args[0]) != 0)
      continue;
    const Op& y = m.ops[body.ops.back()];
    if (y.kind != OpKind::Yield || y.n_in != loop.n_out) continue;
    bool ok = true;
    for (size_t k = 0; ok && k + 1 < body.ops.size(); ++k) {
      const Op& op = m.ops[body.ops[k]];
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
      uint32_t first = kNone;
      while (ok && cur != arg) {
        const uint32_t d = I.def(cur);
        if (d == kNone || I.op_region[d] != loop.first_region ||
            !single_element_insert(m, m.ops[d]) || I.n_uses(cur) != 1) {
          ok = false;
          break;
        }
        const Op& w = m.ops[d];
        const int64_t k =
            const_flat_index(m, I, w, 1, w.n_in - 2, m.type(m.in(w, 0)));
        if (k < 0) ok = false;
        written.insert(k);
        chain.insert(d);
        first = d;
        cur = m.in(w, 0);
      }
      if (!ok) break;
      for (const auto& u : I.users[arg.v]) {
        if (u.first == first && u.second == 0) continue;
        if (u.first == body.ops.back()) {  // the Yield passes it through
          if (first != kNone) ok = false;
          continue;
        }
        const Op& r = m.ops[u.first];
        if (u.second != 0 || !const_read_positions(m, I, r, &read)) ok = false;
      }
      for (int64_t k : read) ok = ok && !written.count(k);
    }
    if (!ok) continue;
    // Earlier rewrites in this walk may have moved the loop: its place now.
    vector<uint32_t>& pops = m.regions[I.op_region[oi]].ops;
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
      const uint32_t hs = I.def(h);
      if (hs != kNone && m.ops[hs].kind == OpKind::Select &&
          m.in(m.ops[hs], 1) == l) {
        const uint32_t hc = I.def(m.in(m.ops[hs], 0));
        if (hc != kNone && m.ops[hc].kind == OpKind::Cmp &&
            (CmpOp)m.ops[hc].sub == CmpOp::Gt && m.in(m.ops[hc], 1) == l &&
            m.in(m.ops[hc], 0) == m.in(m.ops[hs], 2))
          continue;
      }
      Type b1 = Type::scalar();
      b1.elem = Elem::I1;
      const ValueId gt = add_value(m, b1);
      const uint32_t cmp =
          add_op(m, OpKind::Cmp, (uint16_t)CmpOp::Gt, {h, l}, {gt});
      const ValueId h1 = add_value(m, m.type(h));
      const uint32_t sel = add_op(m, OpKind::Select, 0, {gt, l, h}, {h1});
      m.operands[m.ops[oi].first_in + 1] = h1;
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
      role == FunctionRole::Jvp)
    return st;
  // FMA rounds once where CmdStan rounds twice: Fast mode only.
  const bool allow_fma = opt.fuse_fma && opt.fp_mode == FpMode::Fast;
  if (opt.dce) pass_dce_and_cleanup(m, fn_idx, &st);
  // Before the term phases of Cse, which keep CmdStan's order for an input
  // that such a loop also reads (block_mixed).
  if (opt.target_sums && role == FunctionRole::LogProb &&
      hoist_counted_terms(m, fn_idx, &st) && opt.dce)
    pass_dce_and_cleanup(m, fn_idx, &st);
  if (opt.target_sums && role == FunctionRole::LogProb)
    pass_split_target_sums(m, fn_idx, opt, &st);
  for (int round = 0; round < 3; ++round) {
    const PassStats before = st;
    if (opt.store_forward || opt.inplace_coalesce) {
      PassOptions o = opt;
      o.inplace_coalesce = false;  // counted once, at the end
      pass_forward_stores_and_inplace(m, fn_idx, o, &st);
    }
    if (opt.const_fold || opt.licm)
      pass_const_fold_and_licm(m, fn_idx, opt, &st);
    if (opt.licm) collapse_idempotent_loops(m, fn_idx, &st);
    if (opt.dce) pass_dce_and_cleanup(m, fn_idx, &st);
    if (opt.cse) pass_cse(m, fn_idx, opt, &st);
    if (std::memcmp(&before, &st, sizeof st) == 0) break;
  }
  // CSE can make TargetAdds of one value out of TargetAdds of different
  // ones (the copies of an unrolled loop), which merge now.
  if (opt.target_sums && role == FunctionRole::LogProb) {
    const PassStats before = st;
    pass_split_target_sums(m, fn_idx, opt, &st);
    // Default mode only scales terms, which leaves nothing dead when it
    // scales none.
    if (opt.dce && (opt.fp_mode == FpMode::Fast ||
                    st.target_terms_scaled != before.target_terms_scaled))
      pass_dce_and_cleanup(m, fn_idx, &st);
  }
  // After the rounds, so that LICM has moved loop-invariant conditions out
  // of their loops. CSE then merges what the copies compute alike.
  if (opt.unswitch && pass_unswitch_loops(m, fn_idx, opt, &st) && opt.cse) {
    pass_cse(m, fn_idx, opt, &st);
    if (opt.dce) pass_dce_and_cleanup(m, fn_idx, &st);
  }
  // After CSE, which would merge the Selects of equal values and so make
  // density calls share an operand that reroll_add_chains needs distinct.
  st.branches_folded += ifs_to_selects(m, fn_idx);
  if (opt.gp_cov_fusion) pass_fuse_gp_diagonal_updates(m, fn_idx, &st);
  if (opt.eigen_share) pass_eigen_share(m, fn_idx, &st);
  if (opt.vectorize_for_interp)
    vectorize_for_interp(m, fn_idx, opt.fp_mode, &st);
  pass_fuse_fma(m, fn_idx, allow_fma, &st);
  if (opt.dense_blas) pass_dense_blas(m, fn_idx, &st);
  if (opt.dce) pass_dce_and_cleanup(m, fn_idx, &st);
  if (opt.inplace_coalesce) {
    PassOptions o = opt;
    o.store_forward = false;
    pass_forward_stores_and_inplace(m, fn_idx, o, &st);
  }
  return st;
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
      role == FunctionRole::Jvp)
    return 0;
  constexpr int64_t kMinLen = 16;
  // Each call counts toward the generated code's limit on kernel calls
  // outside loops; a few hundred long gathers are far below it.
  constexpr int kMaxCalls = 256;
  const FnInfo I = analyze(m, fn_idx);
  int n = 0;
  for (uint32_t oi : I.ops) {
    if (n >= kMaxCalls) break;
    const Op op = m.ops[oi];
    if (op.kind != OpKind::Gather || (op.law & kGatherRun) || op.n_in != 2 ||
        op.n_out != 1 || op.n_regions != 0)
      continue;
    const ValueId x = m.in(op, 0), idx = m.in(op, 1), y = m.out(op, 0);
    const int64_t size = len(m, x), ny = len(m, y);
    if (m.type(x).elem != Elem::F64 || m.type(y).elem != Elem::F64 ||
        !I.act(x) || ny < kMinLen || len(m, idx) != ny || !fits_i32(size))
      continue;
    const double* p = const_data(m, I, idx);
    if (!p) continue;
    vector<int32_t> at((size_t)ny);
    bool ok = true;
    for (int64_t k = 0; ok && k < ny; ++k) {
      ok = p[k] == std::trunc(p[k]) && p[k] >= 0 && p[k] < (double)size;
      if (ok) at[(size_t)k] = (int32_t)p[k];
    }
    KernelSite s;
    if (!ok ||
        !bind_kernel_site(OP_GATHER, 0, {size}, ny, std::move(at), nullptr, &s))
      continue;
    s.adjoint_mask = 0x1;
    s.may_throw = false;
    m.sites.push_back(std::move(s));
    Op& g = m.ops[oi];
    g.kind = OpKind::CallKernel;
    g.sub = (uint16_t)KernelCall::Forward;
    g.n_in = 1;
    g.aux = (uint32_t)m.sites.size() - 1;
    g.law = 0;
    g.flags = (uint8_t)(g.flags & ~kMayThrow);
    ++n;
  }
  return n;
}

}  // namespace ir
}  // namespace stanli
