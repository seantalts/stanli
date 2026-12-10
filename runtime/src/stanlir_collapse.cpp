// Observation collapse on StanLIR. See stanli/stanlir_collapse.hpp and the
// shared evaluators in stanli/collapse.hpp.
//
// Analysis. Every element that a likelihood term reads gets an expression
// id. Ids are assigned by exact lookup of the expression's words (its op,
// the ids of its operands, or a data value's bit pattern), never by hash
// alone, so a collision cannot put two different observations in one group.
// Values are SSA, so a value's elements are numbered once, on demand, and
// only for the values that a term reaches. A For loop's body is evaluated
// trip by trip with its loop variable bound to each trip's number; data-only
// index arithmetic is folded to numbers, so every index the body uses is
// known and checked here, at preparation time.
//
// Rewrite. A collapsing term is re-emitted over one representative per row
// or group. Its arguments are rebuilt from their expressions at the place
// the term is evaluated: elements that one earlier value holds are taken
// from it (by a gather when that value is shorter than the rows, which is
// cheaper than evaluating its producer once per row), and other expressions
// are emitted again over the representatives, op by op. Ops that built the
// full-length arguments are removed when nothing reads them any more.
#include <stanli/debug_switch.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_collapse.hpp>

#include "collapse_linear.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {
void register_collapse_kernels();  // collapse_kernels.cpp
namespace ir {
namespace {

// ---------------------------------------------------------------------------
// Kernel registration

// The kernels that this pass emits are registered on first use, after the
// built-in ones, and not with them.
bool ensure_collapse_kernels() {
  static std::once_flag once;
  std::call_once(once, [] {
    find_kernel(OP_ADD);  // the built-in kernels first
    register_collapse_kernels();
  });
  return find_kernel(OP_LINEAR_GAUSSIAN_LPDF) != nullptr;
}

// ---------------------------------------------------------------------------
// Densities

bool has_int_groups(uint16_t opcode) {
  return opcode == OP_BINOMIAL_LPMF || opcode == OP_BINOMIAL_LOGIT_LPMF ||
         opcode == OP_BETA_BINOMIAL_LPMF;
}

bool has_statistic(uint16_t opcode) {
  return opcode == OP_NORMAL_LPDF || opcode == OP_LOGNORMAL_LPDF;
}

bool is_density(uint16_t opcode) {
  return has_op_trait(opcode, op_trait::kMergeableAnyDensity);
}

// The GLM densities over integer outcomes, and the family of each (-1: by
// rows).
bool count_glm(uint16_t opcode, int* kind) {
  switch (opcode) {
    case OP_BERNOULLI_LOGIT_GLM_LPMF:
      *kind = kFamilyBernoulliLogit;
      return true;
    case OP_POISSON_LOG_GLM_LPMF:
      *kind = kFamilyPoissonLog;
      return true;
    case OP_BINOMIAL_LOGIT_GLM_LPMF:
      *kind = kFamilyBinomialLogit;
      return true;
    case OP_NEG_BINOMIAL_2_LOG_GLM_LPMF:
      *kind = -1;
      return true;
    default:
      return false;
  }
}

// The integer outcomes of a density site, read from its idata.
struct Outcomes {
  bool ok = true;
  bool grouped = false;
  int64_t width = 1;
  std::vector<std::pair<const int*, int64_t>> groups;  // values, length
  int at(size_t group, int64_t i) const {
    return groups[group].first[groups[group].second == 1 ? 0 : i];
  }
};

Outcomes outcomes_of(uint16_t opcode, const std::vector<int32_t>& idata) {
  Outcomes o;
  if (!has_op_trait(opcode, op_trait::kMergeableIdataDensity)) return o;
  const int* d = idata.data();
  const int64_t n = (int64_t)idata.size();
  if (!has_int_groups(opcode)) {
    if (n < 1 || outcome_idata_header(opcode)) {
      o.ok = false;
      return o;
    }
    o.groups.emplace_back(d, n);
    o.width = n;
    return o;
  }
  o.grouped = true;
  if (n < 1) {
    o.ok = false;
    return o;
  }
  IntGroups groups;
  try {
    groups = int_groups(d, n, 2);
  } catch (const std::exception&) {
    o.ok = false;
    return o;
  }
  for (int k = 0; k < groups.n; ++k) {
    const int64_t len = groups.group[k].count;
    if (len < 1 || (len != 1 && o.width != 1 && o.width != len)) {
      o.ok = false;
      return o;
    }
    if (len != 1) o.width = len;
    o.groups.emplace_back(groups.group[k].values, len);
  }
  return o;
}

// ---------------------------------------------------------------------------
// Expressions

using Ex = uint32_t;
constexpr Ex kNoEx = UINT32_MAX;

enum class NodeKind : uint8_t {
  Data,    // a data value
  Leaf,    // an element this analysis does not see into
  Op,      // an elementwise StanLIR op
  Kernel,  // a pure kernel: a scalar call, or one element of an
           // elementwise one
  MatRow,  // one row of a data matrix times a vector
  XRow,    // the bits of one data row (only ever a key)
};

struct Node {
  NodeKind kind = NodeKind::Data;
  bool active = false;     // depends on an active parameter
  bool has_value = false;  // `value` is the element's value
  Elem elem = Elem::F64;
  uint8_t type_flags = 0;  // the original result's kStaticVar
  uint8_t op_flags = 0;    // the original op's flags
  OpKind op = OpKind::Const;
  uint16_t sub = 0;
  uint8_t law = 0;
  uint32_t aux = 0;
  uint32_t site = kNone;  // Kernel: a site with this contract
  // Leaf: the value and element it is (kNone: a value inside a loop body,
  // which no rewrite can read). MatRow: the matrix value and row.
  uint32_t v = kNone;
  int64_t k = 0;
  uint32_t beta = kNone;  // MatRow: the vector value
  double value = 0;
  std::vector<Ex> args;
};

struct WordsHash {
  size_t operator()(const std::vector<int64_t>& w) const {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ w.size();
    for (int64_t x : w) {
      h ^= (uint64_t)x;
      h *= 0xff51afd7ed558ccdull;
      h ^= h >> 29;
    }
    return (size_t)h;
  }
};

constexpr int64_t kTagData = -1;
constexpr int64_t kTagLeaf = -2;
constexpr int64_t kTagOp = -3;
constexpr int64_t kTagKernel = -4;
constexpr int64_t kTagMatRow = -5;
constexpr int64_t kTagRow = -6;

// Kernel immediates past this many leave the call unnumbered.
constexpr size_t kMaxKeyedIdata = 64;

int64_t bits_of(double x) {
  int64_t b;
  std::memcpy(&b, &x, sizeof b);
  return b;
}

struct Exprs {
  std::vector<Node> nodes;
  // Where an expression is already held: the first original value of the
  // function found to hold it, and the element.
  std::vector<std::pair<uint32_t, int64_t>> home;
  std::unordered_map<std::vector<int64_t>, Ex, WordsHash> table;
  int64_t fresh = 0;

  Ex intern(const std::vector<int64_t>& key, Node&& n) {
    const auto it = table.find(key);
    if (it != table.end()) return it->second;
    const Ex id = (Ex)nodes.size();
    nodes.push_back(std::move(n));
    home.emplace_back(kNone, 0);
    table.emplace(key, id);
    return id;
  }

  Ex data(double x, Elem e) {
    Node n;
    n.kind = NodeKind::Data;
    n.has_value = true;
    n.value = x;
    n.elem = e;
    return intern({kTagData, bits_of(x)}, std::move(n));
  }

  // An element of value v; `homed` false for a value inside a loop body,
  // which is then equal to nothing.
  Ex leaf(uint32_t v, int64_t k, bool active, Elem e, bool homed) {
    Node n;
    n.kind = NodeKind::Leaf;
    n.active = active;
    n.elem = e;
    n.v = homed ? v : kNone;
    n.k = k;
    const Ex id =
        homed ? intern({kTagLeaf, (int64_t)v, k}, std::move(n))
              : intern({kTagLeaf, (int64_t)v, k, -1, fresh++}, std::move(n));
    if (homed && home[id].first == kNone) home[id] = {v, k};
    return id;
  }

  // One number for a row of numbers.
  Ex row(const std::vector<int64_t>& words) {
    std::vector<int64_t> key{kTagRow};
    key.insert(key.end(), words.begin(), words.end());
    Node n;
    n.kind = NodeKind::XRow;
    return intern(key, std::move(n));
  }
};

// The values a pass reads from one function: where each is defined, who
// reads it, and whether it may depend on an active parameter.
struct Ctx {
  const Module& m;
  uint32_t fn_idx;
  const Function& f;
  RegionId body;
  const double* data;
  int64_t data_len;

  std::vector<OpId> def_op;       // invalid for parameters and region args
  std::vector<int32_t> def_pos;   // position in the body region, or -1
  std::vector<int32_t> op_pos;    // per op: position in the body, or -1
  std::vector<int32_t> param_of;  // parameter index, or -1
  std::vector<int32_t> uses;
  std::vector<OpId> user;  // the op reading it, when uses == 1
  std::vector<uint8_t> active;
  std::vector<uint8_t> in_fn;

  Exprs ex;
  std::unordered_map<uint32_t, std::vector<Ex>> memo;

  Ctx(const Module& module, uint32_t fn, const double* d, int64_t len)
      : m(module),
        fn_idx(fn),
        f(module.functions[fn]),
        body(module.functions[fn].body),
        data(d),
        data_len(len) {
    const size_t nv = m.types.size();
    def_op.assign(nv, OpId{});
    def_pos.assign(nv, -1);
    param_of.assign(nv, -1);
    uses.assign(nv, 0);
    user.assign(nv, OpId{});
    active.assign(nv, 0);
    in_fn.assign(nv, 0);
    op_pos.assign(m.num_ops(), -1);
    for (size_t p = 0; p < f.params.size(); ++p) {
      const uint32_t v = f.params[p].v;
      param_of[v] = (int32_t)p;
      in_fn[v] = 1;
      active[v] = f.param_active.empty() || f.param_active[p] != 0;
    }
    walk(body, true);
    for (ValueId r : f.results) count_use(r.v, OpId{});
  }

  void count_use(uint32_t v, OpId op) {
    if (v >= uses.size()) return;
    ++uses[v];
    user[v] = uses[v] == 1 ? op : OpId{};
  }

  // Definitions, uses and activity, in program order. The values a loop or
  // branch produces, and its region arguments, are taken to be active.
  void walk(RegionId region, bool top) {
    const Region& r = m.region(region);
    for (ValueId a : r.args) {
      in_fn[a.v] = 1;
      active[a.v] = 1;
    }
    for (size_t pos = 0; pos < r.ops.size(); ++pos) {
      const OpId oi = r.ops[pos];
      const Op op = m.op(oi);
      if (top) op_pos[oi.v] = (int32_t)pos;
      bool any = false;
      for (int k = 0; k < op.n_in; ++k) {
        const uint32_t v = m.in(op, k).v;
        count_use(v, oi);
        any |= v < active.size() && active[v] != 0;
      }
      const bool control = op.kind == OpKind::For || op.kind == OpKind::While ||
                           op.kind == OpKind::If;
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k), false);
      for (int k = 0; k < op.n_out; ++k) {
        const uint32_t v = m.out(op, k).v;
        def_op[v] = oi;
        in_fn[v] = 1;
        if (top) def_pos[v] = (int32_t)pos;
        active[v] = (uint8_t)(any || control);
        if (op.kind == OpKind::Const || op.kind == OpKind::Arg) active[v] = 0;
      }
    }
  }

  int64_t len(uint32_t v) const { return m.types[v].size(); }

  // The bind-time values of a Const or Arg, or null.
  const double* data_of(uint32_t v) const {
    const OpId d = def_op[v];
    if (!d.valid()) return nullptr;
    const Op op = m.op(d);
    const int64_t n = len(v);
    if (op.kind == OpKind::Const)
      return (int64_t)op.aux + n <= (int64_t)m.pool.size()
                 ? m.pool.data() + op.aux
                 : nullptr;
    if (op.kind == OpKind::Arg)
      return data != nullptr && (int64_t)op.aux + n <= data_len ? data + op.aux
                                                                : nullptr;
    return nullptr;
  }

  bool top_level(uint32_t v) const {
    return param_of[v] >= 0 || def_pos[v] >= 0;
  }

  std::vector<Ex> opaque(uint32_t v, bool homed) {
    std::vector<Ex> out((size_t)len(v));
    const bool a = active[v] != 0 || !homed;
    for (size_t k = 0; k < out.size(); ++k)
      out[k] = ex.leaf(v, (int64_t)k, a, m.types[v].elem, homed);
    return out;
  }

  // The elements of a value of the top-level region (or a parameter).
  const std::vector<Ex>& elems(uint32_t v);
};

// A loop body's values, trip by trip.
using Env = std::unordered_map<uint32_t, std::vector<Ex>>;

// What evaluating one op found out besides its value.
struct Eval {
  bool may_throw = false;  // some element may throw at run time
};

// Folds f64 arithmetic only where it gives the interpreter's bits.
bool fold_unary(UnaryOp op, double x, double* y) {
  switch (op) {
    case UnaryOp::Neg:
      *y = -x;
      return true;
    case UnaryOp::Exp:
      *y = std::exp(x);
      return true;
    case UnaryOp::Log:
      *y = std::log(x);
      return true;
    case UnaryOp::Log1p:
      *y = std::log1p(x);
      return true;
    case UnaryOp::Expm1:
      *y = std::expm1(x);
      return true;
    case UnaryOp::Sqrt:
      *y = std::sqrt(x);
      return true;
    case UnaryOp::Square:
      *y = x * x;
      return true;
    case UnaryOp::Fabs:
      *y = std::fabs(x);
      return true;
    case UnaryOp::Inv:
      *y = 1.0 / x;
      return true;
    case UnaryOp::Floor:
      *y = std::floor(x);
      return true;
    case UnaryOp::Ceil:
      *y = std::ceil(x);
      return true;
    case UnaryOp::Trunc:
      *y = std::trunc(x);
      return true;
    case UnaryOp::Not:
      *y = x == 0.0 ? 1.0 : 0.0;
      return true;
    case UnaryOp::INeg:
      if (!(x >= (double)INT32_MIN && x <= INT32_MAX)) return false;
      *y = (double)int_negate((int)x);
      return true;
    case UnaryOp::IAbs: {
      if (!(x >= (double)INT32_MIN && x <= INT32_MAX)) return false;
      const int v = (int)x;
      *y = (double)(v < 0 ? -v : v);
      return true;
    }
    default:
      return false;
  }
}

bool int_fits(double x) { return x >= (double)INT32_MIN && x <= INT32_MAX; }

bool fold_binary(BinaryOp op, double a, double b, double* y) {
  const auto ints = [&] { return int_fits(a) && int_fits(b); };
  switch (op) {
    case BinaryOp::Add:
      *y = a + b;
      return true;
    case BinaryOp::Sub:
      *y = a - b;
      return true;
    case BinaryOp::Mul:
      *y = a * b;
      return true;
    case BinaryOp::Div:
      *y = a / b;
      return true;
    case BinaryOp::Pow:
      *y = std::pow(a, b);
      return true;
    // The interpreter's own integer arithmetic; only a zero divisor throws.
    case BinaryOp::IAdd:
      if (!ints()) return false;
      *y = (double)int_arith(IntOp::Add, (int)a, (int)b);
      return true;
    case BinaryOp::ISub:
      if (!ints()) return false;
      *y = (double)int_arith(IntOp::Sub, (int)a, (int)b);
      return true;
    case BinaryOp::IMul:
      if (!ints()) return false;
      *y = (double)int_arith(IntOp::Mul, (int)a, (int)b);
      return true;
    case BinaryOp::IDiv:
      if (!ints() || (int)b == 0) return false;
      *y = (double)int_arith(IntOp::Div, (int)a, (int)b);
      return true;
    case BinaryOp::IMod:
      if (!ints() || (int)b == 0) return false;
      *y = (double)int_arith(IntOp::Mod, (int)a, (int)b);
      return true;
    case BinaryOp::And:
      *y = (a != 0.0 && b != 0.0) ? 1.0 : 0.0;
      return true;
    case BinaryOp::Or:
      *y = (a != 0.0 || b != 0.0) ? 1.0 : 0.0;
      return true;
    case BinaryOp::TripCount:
      *y = (double)std::max<int64_t>(0, (int64_t)b - (int64_t)a + 1);
      return true;
    default:
      return false;
  }
}

bool fold_cmp(CmpOp op, double a, double b, double* y) {
  bool r;
  switch (op) {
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
  *y = r ? 1.0 : 0.0;
  return true;
}

// An index the interpreter's checked_index accepts, or -1.
int64_t checked(double raw, int64_t size) {
  if (!(raw >= -9.0e15 && raw <= 9.0e15) || raw != std::trunc(raw)) return -1;
  const int64_t i = (int64_t)raw;
  return i >= 0 && i < size ? i : -1;
}

// Integer division throws on a zero divisor; the rest of the integer
// arithmetic wraps.
bool binary_may_throw(BinaryOp op) {
  return op == BinaryOp::IDiv || op == BinaryOp::IMod;
}

// One elementwise node, folded to its value where the operands have one.
Ex make_op(Ctx& c, const Op& op, const Type& out, const std::vector<Ex>& args,
           Eval& ev) {
  Node n;
  n.kind = NodeKind::Op;
  n.op = op.kind;
  n.sub = op.sub;
  n.law = op.law;
  n.aux = op.aux;
  n.elem = out.elem;
  n.type_flags = out.flags & kStaticVar;
  n.op_flags = op.flags;
  n.args = args;
  bool known = true;
  for (Ex a : args) {
    n.active |= c.ex.nodes[a].active;
    known &= c.ex.nodes[a].has_value;
  }
  const auto val = [&](int j) { return c.ex.nodes[args[(size_t)j]].value; };
  double y = 0;
  bool folded = false;
  if (known) {
    switch (op.kind) {
      case OpKind::Unary:
        folded = fold_unary((UnaryOp)op.sub, val(0), &y);
        break;
      case OpKind::Binary:
        folded = fold_binary((BinaryOp)op.sub, val(0), val(1), &y);
        if (!folded && binary_may_throw((BinaryOp)op.sub)) ev.may_throw = true;
        break;
      case OpKind::Cmp:
        folded = fold_cmp((CmpOp)op.sub, val(0), val(1), &y);
        break;
      case OpKind::Select:
        y = val(0) != 0.0 ? val(1) : val(2);
        folded = true;
        break;
      case OpKind::Cast:
        switch ((CastOp)op.sub) {
          case CastOp::ToF64:
            y = val(0);
            folded = true;
            break;
          case CastOp::ToI32:
            folded = val(0) >= (double)INT32_MIN && val(0) <= (double)INT32_MAX;
            if (folded)
              y = std::trunc(val(0));
            else
              ev.may_throw = true;
            break;
          case CastOp::ToI1:
            y = val(0) != 0.0 ? 1.0 : 0.0;
            folded = true;
            break;
          default:
            break;
        }
        break;
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::Ternary:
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
        break;
    }
  } else if ((op.kind == OpKind::Binary &&
              binary_may_throw((BinaryOp)op.sub)) ||
             (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToI32)) {
    ev.may_throw = true;
  }
  // A value that folds exactly to data is that data; integer arithmetic,
  // comparisons, selections and casts always do, so index chains reduce to
  // numbers. A folded real op keeps its structure (the rewrite emits it
  // again) and carries its value for the affine analysis.
  const bool exact = op.kind != OpKind::Unary && op.kind != OpKind::Binary;
  const bool int_op =
      (op.kind == OpKind::Binary &&
       ((BinaryOp)op.sub == BinaryOp::IAdd ||
        (BinaryOp)op.sub == BinaryOp::ISub ||
        (BinaryOp)op.sub == BinaryOp::IMul ||
        (BinaryOp)op.sub == BinaryOp::IDiv ||
        (BinaryOp)op.sub == BinaryOp::IMod ||
        (BinaryOp)op.sub == BinaryOp::And || (BinaryOp)op.sub == BinaryOp::Or ||
        (BinaryOp)op.sub == BinaryOp::TripCount)) ||
      (op.kind == OpKind::Unary &&
       ((UnaryOp)op.sub == UnaryOp::INeg || (UnaryOp)op.sub == UnaryOp::IAbs ||
        (UnaryOp)op.sub == UnaryOp::Not));
  if (folded && (exact || int_op)) return c.ex.data(y, out.elem);
  std::vector<int64_t> key{kTagOp,          (int64_t)op.kind,
                           (int64_t)op.sub, (int64_t)op.law,
                           (int64_t)op.aux, (int64_t)out.elem};
  for (Ex a : args) key.push_back((int64_t)a);
  if (folded) {
    n.has_value = true;
    n.value = y;
  }
  return c.ex.intern(key, std::move(n));
}

Ex make_kernel(Ctx& c, uint32_t site_idx, const KernelSite& s, const Type& out,
               const std::vector<Ex>& args) {
  Node n;
  n.kind = NodeKind::Kernel;
  n.site = site_idx;
  n.elem = out.elem;
  n.type_flags = out.flags & kStaticVar;
  n.args = args;
  for (Ex a : args) n.active |= c.ex.nodes[a].active;
  std::vector<int64_t> key{kTagKernel,         (int64_t)s.opcode,
                           (int64_t)s.variant, (int64_t)s.adjoint_mask,
                           (int64_t)s.n_in,    (int64_t)s.idata.size()};
  key.insert(key.end(), s.idata.begin(), s.idata.end());
  for (Ex a : args) key.push_back((int64_t)a);
  return c.ex.intern(key, std::move(n));
}

// The elements of every output of `op`, with `env` holding a loop body's
// values (null at the top level). An element this analysis cannot see into
// is a leaf: equal only to itself.
std::vector<std::vector<Ex>> eval_op(Ctx& c, const Op& op, Env* env, Eval& ev) {
  const Module& m = c.m;
  const auto get = [&](ValueId v) -> const std::vector<Ex>& {
    if (env != nullptr) {
      const auto it = env->find(v.v);
      if (it != env->end()) return it->second;
    }
    return c.elems(v.v);
  };
  const bool homed = env == nullptr;
  std::vector<std::vector<Ex>> outs((size_t)op.n_out);
  const auto opaque_all = [&] {
    for (int k = 0; k < op.n_out; ++k)
      outs[(size_t)k] = c.opaque(m.out(op, k).v, homed);
    return outs;
  };
  if (op.n_out == 0) return outs;
  const ValueId y = m.out(op);
  const Type& ty = m.type(y);
  const int64_t len = ty.size();
  std::vector<Ex>& out = outs[0];
  switch (op.kind) {
    case OpKind::Const:
    case OpKind::Arg: {
      const double* d = nullptr;
      if (op.kind == OpKind::Const) {
        if ((int64_t)op.aux + len <= (int64_t)m.pool.size())
          d = m.pool.data() + op.aux;
      } else if (c.data != nullptr && (int64_t)op.aux + len <= c.data_len) {
        d = c.data + op.aux;
      }
      if (d == nullptr) return opaque_all();
      out.resize((size_t)len);
      for (int64_t k = 0; k < len; ++k)
        out[(size_t)k] = c.ex.data(d[k], ty.elem);
      return outs;
    }
    case OpKind::Unary:
    case OpKind::Binary:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast: {
      std::vector<const std::vector<Ex>*> in((size_t)op.n_in);
      for (int j = 0; j < op.n_in; ++j) {
        in[(size_t)j] = &get(m.in(op, j));
        const int64_t l = (int64_t)in[(size_t)j]->size();
        if (l != 1 && l != len) return opaque_all();
      }
      out.resize((size_t)len);
      std::vector<Ex> args((size_t)op.n_in);
      for (int64_t k = 0; k < len; ++k) {
        for (int j = 0; j < op.n_in; ++j) {
          const auto& a = *in[(size_t)j];
          args[(size_t)j] = a[a.size() == 1 ? 0 : (size_t)k];
        }
        out[(size_t)k] = make_op(c, op, ty, args, ev);
      }
      return outs;
    }
    case OpKind::Extract: {
      const ValueId xv = m.in(op, 0);
      const std::vector<Ex>& x = get(xv);
      const Type& tx = m.type(xv);
      const int count = op.n_in - 1;
      int64_t flat = -1;
      bool known = true;
      std::vector<double> idx;
      for (int j = 0; j < count; ++j) {
        const std::vector<Ex>& ij = get(m.in(op, 1 + j));
        known &= ij.size() == 1 && c.ex.nodes[ij[0]].has_value &&
                 c.ex.nodes[ij[0]].kind == NodeKind::Data;
        if (known) idx.push_back(c.ex.nodes[ij[0]].value);
      }
      if (known) {
        if (count == 1 && tx.rank != 1) {
          flat = checked(idx[0], tx.size());
        } else if (count == tx.rank) {
          int64_t stride = 1;
          flat = 0;
          for (int j = 0; j < count && flat >= 0; ++j) {
            const int d = tx.layout == 0 ? j : count - 1 - j;
            const int64_t i = checked(idx[(size_t)d], tx.dims[(size_t)d]);
            if (i < 0) {
              flat = -1;
              break;
            }
            flat += i * stride;
            stride *= tx.dims[(size_t)d];
          }
        }
      }
      if (flat < 0 || flat >= (int64_t)x.size()) {
        ev.may_throw = true;
        return opaque_all();
      }
      out = {x[(size_t)flat]};
      return outs;
    }
    case OpKind::Gather: {
      const std::vector<Ex>& x = get(m.in(op, 0));
      const std::vector<Ex>& idx = get(m.in(op, 1));
      if (op.law & kGatherRun) {
        if (idx.size() != 1) return opaque_all();
        const Node& n = c.ex.nodes[idx[0]];
        const int64_t s =
            n.kind == NodeKind::Data ? checked(n.value, (int64_t)x.size()) : -1;
        if (s < 0 || len > (int64_t)x.size() - s) {
          ev.may_throw = true;
          return opaque_all();
        }
        out.assign(x.begin() + s, x.begin() + s + len);
        return outs;
      }
      if ((int64_t)idx.size() != len) return opaque_all();
      out.resize((size_t)len);
      for (int64_t k = 0; k < len; ++k) {
        const Node& n = c.ex.nodes[idx[(size_t)k]];
        const int64_t i =
            n.kind == NodeKind::Data ? checked(n.value, (int64_t)x.size()) : -1;
        if (i < 0) {
          ev.may_throw = true;
          return opaque_all();
        }
        out[(size_t)k] = x[(size_t)i];
      }
      return outs;
    }
    case OpKind::Insert: {
      const ValueId xv = m.in(op, 0);
      const Type& tx = m.type(xv);
      const int count = op.n_in - 2;
      out = get(xv);
      const std::vector<Ex>& v = get(m.in(op, op.n_in - 1));
      int64_t flat = -1;
      if (!(op.law & kInsertRun) && v.size() == 1 &&
          (count == tx.rank || (count == 1 && tx.rank != 1))) {
        std::vector<double> idx;
        bool known = true;
        for (int j = 0; j < count; ++j) {
          const std::vector<Ex>& ij = get(m.in(op, 1 + j));
          known &= ij.size() == 1 && c.ex.nodes[ij[0]].kind == NodeKind::Data;
          if (known) idx.push_back(c.ex.nodes[ij[0]].value);
        }
        if (known && count == 1 && tx.rank != 1) {
          flat = checked(idx[0], tx.size());
        } else if (known) {
          int64_t stride = 1;
          flat = 0;
          for (int j = 0; j < count; ++j) {
            const int d = tx.layout == 0 ? j : count - 1 - j;
            const int64_t i = checked(idx[(size_t)d], tx.dims[(size_t)d]);
            if (i < 0) {
              flat = -1;
              break;
            }
            flat += i * stride;
            stride *= tx.dims[(size_t)d];
          }
        }
      }
      if (flat < 0 || flat >= (int64_t)out.size()) {
        ev.may_throw = true;
        return opaque_all();
      }
      out[(size_t)flat] = v[0];
      return outs;
    }
    case OpKind::Broadcast: {
      const std::vector<Ex>& x = get(m.in(op, 0));
      if (x.size() != 1) return opaque_all();
      out.assign((size_t)len, x[0]);
      return outs;
    }
    case OpKind::Reshape:
    case OpKind::Copy: {
      out = get(m.in(op, 0));
      if ((int64_t)out.size() != len) return opaque_all();
      return outs;
    }
    case OpKind::Concat: {
      for (int j = 0; j < op.n_in; ++j) {
        const std::vector<Ex>& x = get(m.in(op, j));
        out.insert(out.end(), x.begin(), x.end());
      }
      if ((int64_t)out.size() != len) return opaque_all();
      return outs;
    }
    case OpKind::CallKernel: {
      const KernelSite& s = m.sites[op.aux];
      if (s.udata != nullptr || s.stateful || s.dyn_lengths != 0 ||
          op.n_out != 1 || s.idata.size() > kMaxKeyedIdata) {
        ev.may_throw |= s.may_throw;
        return opaque_all();
      }
      // Rows of a data matrix times a vector: two rows agree when their
      // data agree bitwise. The vector is taken whole.
      if (s.opcode == OP_MATVEC && op.n_in == 2 && s.idata.size() == 2 &&
          s.idata[0] == len) {
        const ValueId xv = m.in(op, 0), bv = m.in(op, 1);
        const int64_t rows = s.idata[0], cols = s.idata[1];
        const double* x =
            c.top_level(xv.v) && !c.active[xv.v] ? c.data_of(xv.v) : nullptr;
        if (x == nullptr || !c.top_level(bv.v) || c.len(bv.v) != cols ||
            c.len(xv.v) != rows * cols)
          return opaque_all();
        const std::vector<Ex>& beta = c.elems(bv.v);
        bool any = false;
        for (Ex b : beta) any |= c.ex.nodes[b].active;
        out.resize((size_t)rows);
        std::vector<int64_t> words((size_t)cols);
        for (int64_t r = 0; r < rows; ++r) {
          for (int64_t col = 0; col < cols; ++col)
            words[(size_t)col] = bits_of(x[col * rows + r]);
          const Ex xr = c.ex.row(words);
          Node n;
          n.kind = NodeKind::MatRow;
          n.active = any;
          n.v = xv.v;
          n.k = r;
          n.beta = bv.v;
          n.elem = Elem::F64;
          n.type_flags = ty.flags & kStaticVar;
          out[(size_t)r] = c.ex.intern({kTagMatRow, (int64_t)xr, (int64_t)bv.v},
                                       std::move(n));
        }
        return outs;
      }
      // A kernel applied element by element.
      if (has_op_trait(s.opcode, op_trait::kWidenable) && op.n_in >= 1 &&
          op.n_in <= 3 && s.idata.empty()) {
        std::vector<const std::vector<Ex>*> in((size_t)op.n_in);
        bool fits = true;
        for (int j = 0; j < op.n_in; ++j) {
          in[(size_t)j] = &get(m.in(op, j));
          const int64_t l = (int64_t)in[(size_t)j]->size();
          fits &= l == 1 || l == len;
        }
        if (fits) {
          out.resize((size_t)len);
          std::vector<Ex> args((size_t)op.n_in);
          for (int64_t k = 0; k < len; ++k) {
            for (int j = 0; j < op.n_in; ++j) {
              const auto& a = *in[(size_t)j];
              args[(size_t)j] = a[a.size() == 1 ? 0 : (size_t)k];
            }
            out[(size_t)k] = make_kernel(c, op.aux, s, ty, args);
          }
          return outs;
        }
      }
      // A scalar call: one value of its scalar inputs and immediates.
      if (len == 1) {
        std::vector<Ex> args;
        bool scalar = true;
        for (int j = 0; j < op.n_in && scalar; ++j) {
          const std::vector<Ex>& a = get(m.in(op, j));
          scalar = a.size() == 1;
          if (scalar) args.push_back(a[0]);
        }
        if (scalar) {
          out = {make_kernel(c, op.aux, s, ty, args)};
          return outs;
        }
      }
      ev.may_throw |= s.may_throw;
      return opaque_all();
    }
    case OpKind::ScatterAdd:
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
    case OpKind::CheckIndex: {
      const std::vector<Ex>& x = get(m.in(op, 0));
      if (x.size() == 1 && c.ex.nodes[x[0]].kind == NodeKind::Data &&
          c.ex.nodes[x[0]].value >= 1.0 &&
          c.ex.nodes[x[0]].value <= (double)op.aux) {
        out = x;
        return outs;
      }
      ev.may_throw = true;
      return opaque_all();
    }
    case OpKind::DotRun:
    case OpKind::Count_:
      ev.may_throw |= (op.flags & kMayThrow) != 0;
      return opaque_all();
  }
  return opaque_all();
}

const std::vector<Ex>& Ctx::elems(uint32_t v) {
  const auto hit = memo.find(v);
  if (hit != memo.end()) return hit->second;
  std::vector<std::vector<Ex>> outs;
  std::vector<uint32_t> vals;
  if (param_of[v] >= 0 || !def_op[v].valid() || def_pos[v] < 0) {
    outs.push_back(opaque(v, top_level(v)));
    vals.push_back(v);
  } else {
    const Op op = m.op(def_op[v]);
    Eval ev;
    outs = eval_op(*this, op, nullptr, ev);
    for (int k = 0; k < op.n_out; ++k) vals.push_back(m.out(op, k).v);
  }
  for (size_t k = 0; k < vals.size(); ++k) {
    for (size_t e = 0; e < outs[k].size(); ++e)
      if (ex.home[outs[k][e]].first == kNone &&
          ex.nodes[outs[k][e]].kind != NodeKind::Data)
        ex.home[outs[k][e]] = {vals[k], (int64_t)e};
    memo[vals[k]] = std::move(outs[k]);
  }
  return memo[v];
}

// ---------------------------------------------------------------------------
// Affine forms (collapse.cpp's Affine, over expressions)

constexpr int64_t kLinearMaxParameters = 256;
constexpr int64_t kLinearMaxTerms = 4000000;

struct Affine {
  Ctx& c;
  std::vector<Ex> leaves;
  std::unordered_map<Ex, int> leaf_of;
  int64_t budget = kLinearMaxTerms;
  std::unordered_map<Ex, LinearRow> memo;

  explicit Affine(Ctx& ctx) : c(ctx) {}
  bool failed() const { return budget < 0; }

  LinearRow leaf(Ex e) {
    const auto ins = leaf_of.emplace(e, (int)leaves.size());
    if (ins.second) leaves.push_back(e);
    LinearRow r;
    r.terms.emplace_back(ins.first->second, 1.0);
    --budget;
    return r;
  }

  // into += k * x, both sorted by leaf.
  void axpy(LinearRow& into, double k, const LinearRow& x) {
    into.constant += k * x.constant;
    if (x.terms.empty()) return;
    std::vector<std::pair<int, double>> merged;
    merged.reserve(into.terms.size() + x.terms.size());
    size_t a = 0, b = 0;
    while (a < into.terms.size() || b < x.terms.size()) {
      if (b == x.terms.size() ||
          (a < into.terms.size() && into.terms[a].first < x.terms[b].first)) {
        merged.push_back(into.terms[a++]);
      } else if (a == into.terms.size() ||
                 x.terms[b].first < into.terms[a].first) {
        merged.emplace_back(x.terms[b].first, k * x.terms[b].second);
        ++b;
      } else {
        merged.emplace_back(into.terms[a].first,
                            into.terms[a].second + k * x.terms[b].second);
        ++a;
        ++b;
      }
    }
    budget -= (int64_t)merged.size();
    into.terms = std::move(merged);
  }

  bool product(LinearRow& into, const LinearRow& a, const LinearRow& b) {
    if (!a.terms.empty() && !b.terms.empty()) return false;
    const LinearRow& scaled = a.terms.empty() ? b : a;
    const double k = a.terms.empty() ? a.constant : b.constant;
    into = LinearRow{};
    axpy(into, k, scaled);
    return true;
  }

  LinearRow row(Ex e) {
    if (failed()) return LinearRow{};
    const auto hit = memo.find(e);
    if (hit != memo.end()) return hit->second;
    LinearRow r = row_uncached(e);
    if (!failed()) memo.emplace(e, r);
    return r;
  }

  LinearRow row_uncached(Ex e) {
    const Node n = c.ex.nodes[e];  // a copy: rows of a matvec grow `nodes`
    if (n.has_value && n.elem == Elem::F64 && std::isfinite(n.value)) {
      LinearRow r;
      r.constant = n.value;
      return r;
    }
    if (n.elem != Elem::F64) return leaf(e);
    if (n.kind == NodeKind::Op) {
      const auto arg = [&](int j) { return row(n.args[(size_t)j]); };
      LinearRow r;
      switch (n.op) {
        case OpKind::Unary:
          if ((UnaryOp)n.sub != UnaryOp::Neg) return leaf(e);
          axpy(r, -1.0, arg(0));
          return r;
        case OpKind::Binary:
          switch ((BinaryOp)n.sub) {
            case BinaryOp::Add:
              r = arg(0);
              axpy(r, 1.0, arg(1));
              return r;
            case BinaryOp::Sub:
              r = arg(0);
              axpy(r, -1.0, arg(1));
              return r;
            case BinaryOp::Mul:
              if (product(r, arg(0), arg(1))) return r;
              return leaf(e);
            case BinaryOp::Div: {
              const LinearRow d = arg(1);
              if (!d.terms.empty() || d.constant == 0) return leaf(e);
              axpy(r, 1.0 / d.constant, arg(0));
              return r;
            }
            default:
              return leaf(e);
          }
        case OpKind::Ternary:
          if ((TernaryOp)n.sub != TernaryOp::Fma) return leaf(e);
          if (!product(r, arg(0), arg(1))) return leaf(e);
          axpy(r, 1.0, arg(2));
          return r;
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
          return leaf(e);
      }
      return leaf(e);
    }
    if (n.kind == NodeKind::MatRow) {
      const double* x = c.data_of(n.v);
      const int64_t cols = c.len(n.beta);
      const int64_t rows = c.len(n.v) / std::max<int64_t>(cols, 1);
      const std::vector<Ex> beta = c.elems(n.beta);
      LinearRow r;
      for (int64_t col = 0; col < cols && !failed(); ++col) {
        const double coefficient = x[col * rows + n.k];
        if (coefficient != 0) axpy(r, coefficient, row(beta[(size_t)col]));
      }
      return r;
    }
    return leaf(e);
  }
};

// A quadratic form is worth it when its triangular products are at most
// half the work of forming the locations group by group.
bool worth_a_line(const Affine& affine, const std::vector<LinearRow>& lines) {
  const int64_t p = (int64_t)affine.leaves.size();
  const int64_t groups = (int64_t)lines.size();
  int64_t terms = 0;
  for (const LinearRow& line : lines) terms += (int64_t)line.terms.size();
  return !affine.failed() && p >= 1 && p <= kLinearMaxParameters &&
         p <= groups && 2 * p * p <= terms + 3 * groups;
}

// Puts the leaves in the order of the values that hold them, so that a
// parameter vector read whole packs as itself, and renames the lines'
// terms to match.
std::vector<Ex> order_leaves(const Ctx& c, const Affine& affine,
                             std::vector<LinearRow>& lines) {
  const size_t p = affine.leaves.size();
  std::vector<int> order(p), place(p);
  for (size_t k = 0; k < p; ++k) order[k] = (int)k;
  const auto where = [&](int k) {
    const auto h = c.ex.home[affine.leaves[(size_t)k]];
    return std::make_tuple(h.first, h.second, affine.leaves[(size_t)k]);
  };
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return where(a) < where(b); });
  for (size_t k = 0; k < p; ++k) place[(size_t)order[k]] = (int)k;
  for (LinearRow& line : lines) {
    for (auto& term : line.terms) term.first = place[(size_t)term.first];
    std::sort(line.terms.begin(), line.terms.end());
  }
  std::vector<Ex> leaves;
  for (size_t k = 0; k < p; ++k)
    leaves.push_back(affine.leaves[(size_t)order[k]]);
  return leaves;
}

// ---------------------------------------------------------------------------
// Terms and plans

// One observation: its integer outcomes and the element of each real
// argument.
struct Obs {
  int out[2] = {0, 0};
  std::vector<Ex> args;
};

enum class Source : uint8_t { Vector, Family, Loop };

enum class How : uint8_t {
  None,
  Rows,          // elementwise density over the distinct rows, weighted
  NormalGroups,  // OP_NORMAL_GROUPED_LPDF
  FamilyGroups,  // OP_FAMILY_GROUPED_LPDF
  Linear,        // OP_LINEAR_GAUSSIAN_LPDF
  GlmGroups,     // a count GLM's family, over the distinct design rows
  GlmRows,       // neg_binomial_2_log_glm, by rows
};

struct Term {
  Source source = Source::Vector;
  uint32_t site = kNone;  // a representative site
  uint16_t opcode = 0;
  uint8_t variant = 0;
  int n_in = 0;
  int n_groups = 0;  // integer outcome groups
  bool grouped = false;
  std::vector<Obs> obs;
  // Where the term is rewritten, and the top-level positions it replaces.
  uint32_t at = 0;
  std::vector<uint32_t> drop;
  int loop = -1;  // index in Analysis::loops
  size_t report = 0;
  // Each argument's elements across the observations are one value of the
  // top level (vector terms): that value.
  std::vector<uint32_t> arg_values;
};

struct Plan {
  size_t term = 0;
  How how = How::None;
  std::vector<int> rep;
  std::vector<double> count;
  std::vector<double> statistics;
  double constant = 0;
  uint8_t variant = 0;
  bool propto = false;
  int kind = -1;
  // Per kernel parameter, its value at each representative.
  std::vector<std::vector<Ex>> params;
  // Linear: the leaves theta packs, the kernel's data, the shared scale.
  std::vector<Ex> leaves;
  std::vector<double> linear;
  Ex sigma = kNoEx;
  // GLMs: the kept design rows (column-major), the coefficient vector, the
  // intercept and (neg_binomial) precision at each kept row, the outcomes.
  std::vector<double> design;
  int64_t cols = 0;
  uint32_t beta = kNone;
  std::vector<Ex> alpha, phi;
  std::vector<int> outcomes;
  uint8_t nb_active = 0;
  int64_t observations = 0;
  int64_t rows = 0;  // what the rewrite keeps
};

struct Loop {
  uint32_t op = kNone;
  uint32_t pos = 0;
  std::vector<size_t> terms;
  bool ok = true;
};

struct Analysis {
  CollapseReport report;
  std::vector<Term> terms;
  std::vector<Plan> plans;  // the terms that collapse
  std::vector<Loop> loops;
};

// Densities whose elementwise form (densities_lpmf.cpp) costs per element
// what their summed one does pay the recorder's ratio; the others trade one
// vectorized call for W native calls.
int64_t ratio_of(uint16_t opcode) {
  switch (opcode) {
    case OP_BERNOULLI_LPMF:
    case OP_BERNOULLI_LOGIT_LPMF:
    case OP_BINOMIAL_LPMF:
    case OP_BINOMIAL_LOGIT_LPMF:
      return kCollapseNativeRatio;
    default:
      return kCollapseRecorderRatio;
  }
}

void refuse(CollapseTerm& t, const char* why) {
  if (t.refusal == nullptr) t.refusal = why;
}

// Groups the observations by a key of their elements; returns each one's
// group and fills `rep` with the first observation of each.
std::vector<int> group_by(Ctx& c, const Term& term, bool with_variate,
                          bool with_outcomes, std::vector<int>& rep) {
  std::unordered_map<Ex, int> group_of;
  std::vector<int> member;
  member.reserve(term.obs.size());
  const bool real_variate = term.n_groups == 0;
  std::vector<int64_t> words;
  for (size_t i = 0; i < term.obs.size(); ++i) {
    const Obs& o = term.obs[i];
    words.clear();
    if (with_outcomes)
      for (int q = 0; q < term.n_groups; ++q) words.push_back(o.out[q]);
    for (size_t j = (real_variate && !with_variate) ? 1 : 0; j < o.args.size();
         ++j)
      words.push_back((int64_t)o.args[j]);
    const Ex key =
        words.size() == 1 && !with_outcomes ? (Ex)words[0] : c.ex.row(words);
    const auto ins = group_of.emplace(key, (int)rep.size());
    if (ins.second) rep.push_back((int)i);
    member.push_back(ins.first->second);
  }
  return member;
}

std::vector<Ex> at_reps(const Term& term, const std::vector<int>& rep,
                        size_t arg) {
  std::vector<Ex> out;
  out.reserve(rep.size());
  for (int r : rep) out.push_back(term.obs[(size_t)r].args[arg]);
  return out;
}

bool all_same(const std::vector<Ex>& v) {
  for (Ex e : v)
    if (e != v[0]) return false;
  return true;
}

// The plan for a density term; `t` is its report entry.
bool plan_density(Ctx& c, const Term& term, CollapseTerm& t, Plan& plan,
                  bool allow_rows) {
  const int64_t n = (int64_t)term.obs.size();
  const bool real_variate = term.n_groups == 0;
  const DensityMode mode = DensityMode::of(term.variant);
  t.n = n;
  bool data_variate = !real_variate;
  if (real_variate) {
    data_variate = n > 0;
    for (const Obs& o : term.obs) data_variate &= !c.ex.nodes[o.args[0]].active;
  }
  t.variate_is_data = data_variate;

  std::vector<int> rows_rep;
  const std::vector<int> rows_member = group_by(c, term, true, true, rows_rep);
  t.rows = (int64_t)rows_rep.size();

  bool by_statistic = false, by_line = false;
  Plan stat;
  stat.term = plan.term;
  stat.observations = n;
  const auto values_of_variate = [&](std::vector<double>& y) {
    y.clear();
    for (const Obs& o : term.obs) {
      const Node& v = c.ex.nodes[o.args[0]];
      if (!v.has_value) return false;
      y.push_back(v.value);
    }
    return true;
  };
  if (has_statistic(term.opcode) && data_variate && term.n_in == 3) {
    const bool lognormal = term.opcode == OP_LOGNORMAL_LPDF;
    std::vector<int> member = group_by(c, term, false, false, stat.rep);
    t.groups = (int64_t)stat.rep.size();
    std::vector<double> y;
    bool poolable = values_of_variate(y);
    for (size_t i = 0; poolable && i < y.size(); ++i)
      poolable = std::isfinite(y[i]) && (!lognormal || y[i] > 0);
    const bool usable = poolable && n >= kCollapseMinObservations;
    by_statistic = usable && kCollapseNativeRatio * t.groups <= n;
    const std::vector<Ex> sigma = at_reps(term, stat.rep, 2);
    bool try_line = usable && all_same(sigma);
    Affine affine(c);
    std::vector<LinearRow> lines;
    if (try_line) {
      for (int r : stat.rep)
        lines.push_back(affine.row(term.obs[(size_t)r].args[1]));
      try_line = worth_a_line(affine, lines);
    }
    if (by_statistic || try_line) {
      Compensated log_y;
      if (lognormal)
        for (double& v : y) {
          v = std::log(v);
          log_y.add(v);
        }
      stat.constant = -log_y.value();
      stat.statistics = grouped_statistics(y, member, stat.rep.size());
      if (stat.statistics.empty() || !std::isfinite(stat.constant)) {
        by_statistic = false;
        try_line = false;
      }
    }
    stat.propto = mode.propto;
    stat.variant = (uint8_t)((mode.is_active(1) ? kGroupedLocationActive : 0) |
                             (mode.is_active(2) ? kGroupedScaleActive : 0) |
                             (lognormal ? kGroupedLognormal : 0) |
                             (stat.propto ? kGroupedPropto : 0));
    if (try_line) {
      stat.leaves = order_leaves(c, affine, lines);
      stat.linear = linear_gaussian_data((int64_t)stat.leaves.size(), lines,
                                         stat.statistics);
      by_line = !stat.linear.empty();
    }
    if (by_line) {
      stat.how = How::Linear;
      stat.sigma = sigma[0];
      stat.rows = (int64_t)stat.leaves.size();
    } else if (by_statistic) {
      stat.how = How::NormalGroups;
      stat.params = {at_reps(term, stat.rep, 1), sigma};
      stat.rows = t.groups;
    }
  }
  const int kind = family_of_opcode(term.opcode);
  const int first = real_variate ? 1 : 0;
  if (kind >= 0 && data_variate &&
      term.n_in == first + family_parameters(kind)) {
    stat = Plan{};
    stat.term = plan.term;
    stat.observations = n;
    std::vector<int> member = group_by(c, term, false, false, stat.rep);
    t.groups = (int64_t)stat.rep.size();
    std::vector<double> y;
    bool valid = !real_variate || values_of_variate(y);
    const size_t groups = stat.rep.size();
    std::vector<Compensated> sum(2 * groups);
    Compensated constant;
    for (int64_t i = 0; valid && i < n; ++i) {
      const Obs& o = term.obs[(size_t)i];
      const double value = real_variate ? y[(size_t)i] : (double)o.out[0];
      const double second = term.n_groups > 1 ? (double)o.out[1] : 0.0;
      double terms[3];
      valid = family_observation(kind, value, second, terms);
      sum[(size_t)member[(size_t)i]].add(terms[0]);
      sum[groups + (size_t)member[(size_t)i]].add(terms[1]);
      constant.add(terms[2]);
    }
    if (!valid) refuse(t, "an outcome outside the density's support");
    by_statistic = valid && n >= kCollapseMinObservations &&
                   kCollapseNativeRatio * t.groups <= n;
    if (by_statistic) {
      stat.how = How::FamilyGroups;
      stat.kind = kind;
      stat.statistics.assign((size_t)kFamilyStatColumns * groups, 0.0);
      for (int g : member) stat.statistics[(size_t)g] += 1.0;
      for (size_t k = 0; k < 2 * groups; ++k)
        stat.statistics[groups + k] = sum[k].value();
      stat.constant = constant.value();
      stat.propto = mode.propto;
      stat.variant = stat.propto ? kFamilyPropto : 0;
      for (int k = 0; k < family_parameters(kind); ++k) {
        stat.params.push_back(at_reps(term, stat.rep, (size_t)(first + k)));
        if (mode.is_active(first + k))
          stat.variant |= k == 0 ? kFamilyFirstActive : kFamilySecondActive;
      }
      stat.rows = t.groups;
    }
  }
  if (mode.elementwise) refuse(t, "elementwise output");
  if (n < kCollapseMinObservations) refuse(t, "too few observations");
  const bool rows_pay = allow_rows && ratio_of(term.opcode) * t.rows <= n;
  if (!by_statistic && !by_line && !rows_pay)
    refuse(t, "too few repeated rows");
  if (t.refusal != nullptr) return false;
  if (by_line || by_statistic) {
    t.evaluator = by_line ? "linear" : "groups";
    plan = std::move(stat);
  } else {
    t.evaluator = "rows";
    plan.how = How::Rows;
    plan.rep = std::move(rows_rep);
    plan.count.assign(plan.rep.size(), 0.0);
    for (int g : rows_member) plan.count[(size_t)g] += 1.0;
    plan.observations = n;
    plan.rows = t.rows;
  }
  return true;
}

// ---------------------------------------------------------------------------
// GLMs (top-level vector terms only)

bool plan_normal_glm(Ctx& c, const Op& op, CollapseTerm& t, Plan& plan) {
  const KernelSite& s = c.m.sites[op.aux];
  if (op.n_in != 5 || s.idata.size() < (size_t)kGlmHeader) return false;
  GlmLayout layout;
  try {
    layout = glm_layout(s.idata.data(), (int64_t)s.idata.size());
  } catch (const std::exception&) {
    return false;
  }
  const int64_t rows = layout.rows, cols = layout.cols;
  t.n = t.rows = rows;
  const DensityMode mode = DensityMode::of(s.variant);
  t.variate_is_data = !mode.is_active(0);
  const uint32_t yv = c.m.in(op, 0).v, xv = c.m.in(op, 1).v;
  const uint32_t av = c.m.in(op, 2).v, bv = c.m.in(op, 3).v;
  const double* y = c.active[yv] ? nullptr : c.data_of(yv);
  const double* x = c.active[xv] ? nullptr : c.data_of(xv);
  bool usable = y != nullptr && x != nullptr && (mode.active & 0x03u) == 0 &&
                !mode.elementwise && !layout.row_vector_design() &&
                c.len(yv) == rows && c.len(xv) == rows * cols &&
                (c.len(av) == 1 || c.len(av) == rows) && c.len(bv) == cols &&
                c.len(c.m.in(op, 4).v) == 1 && rows >= kCollapseMinObservations;
  for (int64_t i = 0; usable && i < rows; ++i) usable = std::isfinite(y[i]);
  bool by_line = false;
  if (usable) {
    const std::vector<Ex> alpha = c.elems(av);
    std::vector<int> member;
    std::unordered_map<Ex, int> group_of;
    std::vector<int64_t> words;
    for (int64_t i = 0; i < rows; ++i) {
      words.assign({(int64_t)alpha[alpha.size() == 1 ? 0 : (size_t)i]});
      for (int64_t col = 0; col < cols; ++col)
        words.push_back(bits_of(x[col * rows + i]));
      const auto ins = group_of.emplace(c.ex.row(words), (int)plan.rep.size());
      if (ins.second) plan.rep.push_back((int)i);
      member.push_back(ins.first->second);
    }
    t.groups = (int64_t)plan.rep.size();
    Affine affine(c);
    std::vector<LinearRow> lines;
    for (int r : plan.rep)
      lines.push_back(affine.row(alpha[alpha.size() == 1 ? 0 : (size_t)r]));
    const std::vector<Ex> beta = c.elems(bv);
    std::vector<LinearRow> beta_rows;
    for (Ex b : beta) beta_rows.push_back(affine.row(b));
    for (size_t k = 0; k < lines.size() && !affine.failed(); ++k)
      for (int64_t col = 0; col < cols; ++col) {
        const double coefficient = x[col * rows + plan.rep[k]];
        if (coefficient != 0)
          affine.axpy(lines[k], coefficient, beta_rows[(size_t)col]);
      }
    if (worth_a_line(affine, lines)) {
      std::vector<double> yv_(y, y + rows);
      plan.statistics = grouped_statistics(yv_, member, plan.rep.size());
      plan.propto = mode.propto;
      // This kernel binds its scale as a parameter whatever it is, so
      // Stan keeps the scale's log term under propto too.
      plan.variant =
          (uint8_t)(kGroupedLocationActive | kGroupedScaleActive | kGroupedGlm |
                    (plan.propto ? kGroupedPropto : 0));
      if (!plan.statistics.empty()) {
        plan.leaves = order_leaves(c, affine, lines);
        plan.linear = linear_gaussian_data((int64_t)plan.leaves.size(), lines,
                                           plan.statistics);
        by_line = !plan.linear.empty();
      }
    }
  }
  if (!by_line) {
    refuse(t, usable ? "too few repeated rows"
                     : "argument shapes are not per observation");
    return false;
  }
  t.evaluator = "linear";
  plan.how = How::Linear;
  plan.sigma = c.elems(c.m.in(op, 4).v)[0];
  plan.constant = 0;
  plan.observations = rows;
  plan.rows = (int64_t)plan.leaves.size();
  return true;
}

bool plan_count_glm(Ctx& c, const Op& op, int glm_kind, CollapseTerm& t,
                    Plan& plan) {
  const KernelSite& s = c.m.sites[op.aux];
  const bool by_rows = glm_kind < 0;
  const bool binomial = s.opcode == OP_BINOMIAL_LOGIT_GLM_LPMF;
  GlmLayout layout;
  try {
    layout = glm_layout(s.idata.data(), (int64_t)s.idata.size());
  } catch (const std::exception&) {
    refuse(t, "argument shapes are not per observation");
    return false;
  }
  const bool vectors = layout.flags == 0;
  const int64_t rows = layout.rows, cols = layout.cols;
  t.n = t.rows = std::max<int64_t>(rows, 0);
  t.variate_is_data = true;
  const DensityMode mode = DensityMode::of(s.variant);
  bool usable = op.n_in == (by_rows ? 4 : 3) && !mode.elementwise;
  const auto in_len = [&](int j) { return c.len(c.m.in(op, j).v); };
  const uint32_t xv = c.m.in(op, 0).v;
  const double* x = usable && !c.active[xv] ? c.data_of(xv) : nullptr;
  usable = x != nullptr && vectors && rows >= 0 && cols >= 1 &&
           layout.n_outcomes == (binomial ? 2 : 1) * rows &&
           in_len(0) == rows * cols && (in_len(1) == 1 || in_len(1) == rows) &&
           in_len(2) == cols &&
           (!by_rows || in_len(3) == 1 || in_len(3) == rows);
  const bool enough = usable && rows >= kCollapseMinObservations;
  bool valid = enough;
  const int64_t ratio = by_rows ? kCollapseRecorderRatio : kCollapseNativeRatio;
  if (enough) {
    const std::vector<Ex> alpha = c.elems(c.m.in(op, 1).v);
    const std::vector<Ex> phi =
        by_rows ? c.elems(c.m.in(op, 3).v) : std::vector<Ex>{};
    std::vector<int> member;
    std::unordered_map<Ex, int> group_of;
    std::vector<int64_t> words;
    for (int64_t i = 0; i < rows; ++i) {
      words.assign({(int64_t)alpha[alpha.size() == 1 ? 0 : (size_t)i]});
      if (by_rows) {
        words.push_back((int64_t)phi[phi.size() == 1 ? 0 : (size_t)i]);
        words.push_back(layout.outcomes[i]);
      }
      for (int64_t col = 0; col < cols; ++col)
        words.push_back(bits_of(x[col * rows + i]));
      const auto ins = group_of.emplace(c.ex.row(words), (int)plan.rep.size());
      if (ins.second) plan.rep.push_back((int)i);
      member.push_back(ins.first->second);
    }
    const size_t groups = plan.rep.size();
    (by_rows ? t.rows : t.groups) = (int64_t)groups;
    plan.count.assign(groups, 0.0);
    for (int g : member) plan.count[(size_t)g] += 1.0;
    plan.propto = mode.propto;
    std::vector<Compensated> sum(2 * groups);
    Compensated constant;
    const bool nb_phi_active = (mode.active & 0x8u) != 0;
    const double* phi_data =
        by_rows && plan.propto && !nb_phi_active && !c.active[c.m.in(op, 3).v]
            ? c.data_of(c.m.in(op, 3).v)
            : nullptr;
    if (by_rows && plan.propto && !nb_phi_active && phi_data == nullptr)
      valid = false;
    for (int64_t i = 0; valid && i < rows; ++i) {
      const double y = layout.outcomes[i];
      if (by_rows) {
        // Under propto, Stan's GLM and neg_binomial_2_log_lpmf differ by
        // +lgamma(y + 1) when phi is active, and by -phi * log(phi) when
        // phi is data (the GLM folds -phi * log(phi) into logsumexp).
        valid = y >= 0;
        if (plan.propto) {
          if (nb_phi_active) {
            constant.add(std::lgamma(y + 1.0));
          } else {
            const double pv =
                c.len(c.m.in(op, 3).v) == 1 ? phi_data[0] : phi_data[i];
            valid = valid && std::isfinite(pv) && pv > 0.0;
            if (valid) constant.add(-pv * std::log(pv));
          }
        }
        continue;
      }
      double terms[3];
      valid = family_observation(
          glm_kind, y, binomial ? (double)layout.outcomes[rows + i] : 0.0,
          terms);
      sum[(size_t)member[(size_t)i]].add(terms[0]);
      sum[groups + (size_t)member[(size_t)i]].add(terms[1]);
      constant.add(terms[2]);
    }
    plan.constant = constant.value();
    if (by_rows) {
      for (int r : plan.rep) plan.outcomes.push_back(layout.outcomes[r]);
      for (int r : plan.rep)
        plan.phi.push_back(phi[phi.size() == 1 ? 0 : (size_t)r]);
      plan.nb_active = (uint8_t)(((mode.active & 0x7u) != 0 ? 1u : 0u) |
                                 (nb_phi_active ? 2u : 0u));
    } else {
      plan.statistics.assign((size_t)kFamilyStatColumns * groups, 0.0);
      std::copy(plan.count.begin(), plan.count.end(), plan.statistics.begin());
      for (size_t k = 0; k < 2 * groups; ++k)
        plan.statistics[groups + k] = sum[k].value();
    }
    plan.design.reserve(groups * (size_t)cols);
    for (int64_t col = 0; col < cols; ++col)
      for (int r : plan.rep) plan.design.push_back(x[col * rows + r]);
    for (int r : plan.rep)
      plan.alpha.push_back(alpha[alpha.size() == 1 ? 0 : (size_t)r]);
  }
  if (!usable)
    refuse(t, "argument shapes are not per observation");
  else if (!enough)
    refuse(t, "too few observations");
  else if (!valid)
    refuse(t, "an outcome outside the density's support");
  else if (ratio * (int64_t)plan.rep.size() > rows)
    refuse(t, "too few repeated rows");
  if (t.refusal != nullptr) return false;
  t.evaluator = by_rows ? "rows" : "groups";
  plan.how = by_rows ? How::GlmRows : How::GlmGroups;
  plan.kind = glm_kind;
  plan.cols = cols;
  plan.beta = c.m.in(op, 2).v;
  plan.observations = rows;
  plan.rows = (int64_t)plan.rep.size();
  return true;
}

// ---------------------------------------------------------------------------
// Collecting terms

// The observations of one density call whose real arguments have the
// elements `args`; false when their shapes are not per observation.
bool observations(const KernelSite& s, const std::vector<std::vector<Ex>>& args,
                  Term& term) {
  const Outcomes o = outcomes_of(s.opcode, s.idata);
  if (!o.ok) return false;
  const bool real_variate = o.groups.empty();
  int64_t n = o.width;
  for (const auto& a : args) {
    const int64_t len = (int64_t)a.size();
    if (len == 1) continue;
    if (n != 1 && n != len) return false;
    n = len;
  }
  if (!real_variate && !o.grouped && o.width != n) return false;
  if (o.groups.size() > 2) return false;
  term.n_groups = (int)o.groups.size();
  term.grouped = o.grouped;
  for (int64_t i = 0; i < n; ++i) {
    Obs ob;
    for (size_t q = 0; q < o.groups.size(); ++q) ob.out[q] = o.at(q, i);
    ob.args.resize(args.size());
    for (size_t j = 0; j < args.size(); ++j)
      ob.args[j] = args[j][args[j].size() == 1 ? 0 : (size_t)i];
    term.obs.push_back(std::move(ob));
  }
  return true;
}

bool is_effect(const Module& m, const Op& op) {
  switch (op.kind) {
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::Rng:
      return true;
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
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TargetAdd:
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
  for (int r = 0; r < op.n_regions; ++r)
    for (OpId oi : m.region(op, r).ops)
      if (is_effect(m, m.op(oi))) return true;
  return false;
}

// A density CallKernel this pass can read: a summed call of a registered
// density, bound without payloads.
bool readable_density(const Module& m, const Op& op) {
  if (op.kind != OpKind::CallKernel || op.n_out != 1) return false;
  const KernelSite& s = m.sites[op.aux];
  return s.udata == nullptr && !s.stateful && s.dyn_lengths == 0 &&
         m.type(m.out(op)).size() == 1;
}

// The loop body's terms, trip by trip; false when the loop must stay.
bool analyze_loop(Ctx& c, Analysis& a, uint32_t pos, const char** why) {
  const Module& m = c.m;
  const Region& body = m.region(c.body);
  const OpId oi = body.ops[pos];
  const Op op = m.op(oi);
  *why = "a loop this pass cannot evaluate";
  if (op.law != 0 || op.n_regions != 1 || op.n_in < 2) return false;
  for (int k = 0; k < op.n_out; ++k)
    if (c.uses[m.out(op, k).v] != 0) return false;
  const std::vector<Ex>& lo = c.elems(m.in(op, 0).v);
  const std::vector<Ex>& hi = c.elems(m.in(op, 1).v);
  if (lo.size() != 1 || hi.size() != 1 ||
      c.ex.nodes[lo[0]].kind != NodeKind::Data ||
      c.ex.nodes[hi[0]].kind != NodeKind::Data)
    return false;
  const int64_t first = (int64_t)c.ex.nodes[lo[0]].value;
  const int64_t last = (int64_t)c.ex.nodes[hi[0]].value;
  const int64_t trips = std::max<int64_t>(0, last - first + 1);
  const Region& r = m.region(op, 0);
  if (r.args.size() != (size_t)op.n_in - 1) return false;
  // The body: only ops this pass evaluates, densities each added to the
  // target once, and no effects.
  std::vector<OpId> densities;
  std::unordered_map<uint32_t, int> body_uses;
  for (OpId bi : r.ops) {
    const Op bo = m.op(bi);
    for (int k = 0; k < bo.n_in; ++k) ++body_uses[m.in(bo, k).v];
  }
  for (OpId bi : r.ops) {
    const Op b = m.op(bi);
    switch (b.kind) {
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast:
      case OpKind::Extract:
      case OpKind::Gather:
      case OpKind::Insert:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Copy:
      case OpKind::Concat:
      case OpKind::CheckIndex:
      case OpKind::Yield:
        break;
      case OpKind::CallKernel: {
        const KernelSite& s = m.sites[b.aux];
        const bool density = is_density(s.opcode) && readable_density(m, b);
        const uint32_t y = b.n_out == 1 ? m.out(b).v : kNone;
        if (density) {
          if (y == kNone || c.uses[y] != 1 || !c.user[y].valid() ||
              m.op(c.user[y]).kind != OpKind::TargetAdd) {
            *why = "a density in the loop is not a target term";
            return false;
          }
          densities.push_back(bi);
        } else if (s.may_throw && y != kNone && body_uses[y] == 0) {
          *why = "the loop calls a kernel whose result is unused";
          return false;
        }
        break;
      }
      case OpKind::TargetAdd: {
        const uint32_t x = m.in(b, 0).v;
        const OpId d = c.def_op[x];
        if (!d.valid() || m.op(d).kind != OpKind::CallKernel ||
            !is_density(m.sites[m.op(d).aux].opcode)) {
          *why = "the loop adds a term that is not a density";
          return false;
        }
        break;
      }
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::Rng:
        *why = "the loop has an effect";
        return false;
      case OpKind::ScatterAdd:
      case OpKind::Reduce:
      case OpKind::For:
      case OpKind::While:
      case OpKind::If:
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
      case OpKind::DotRun:
      case OpKind::Count_:
        *why = "the loop has nested control flow";
        return false;
    }
  }
  if (densities.empty()) return false;
  // Bounds the analysis: every op of the body once per trip.
  constexpr int64_t kMaxEvaluations = int64_t{1} << 26;
  if (trips * (int64_t)r.ops.size() > kMaxEvaluations) {
    *why = "the loop is too long to evaluate";
    return false;
  }
  Loop loop;
  loop.op = oi.v;
  loop.pos = pos;
  std::unordered_map<uint32_t, size_t> term_of;
  for (OpId d : densities) {
    const Op dop = m.op(d);
    Term t;
    t.source = Source::Loop;
    t.site = dop.aux;
    const KernelSite& s = m.sites[t.site];
    t.opcode = s.opcode;
    t.variant = s.variant;
    t.n_in = dop.n_in;
    t.at = pos;
    t.loop = (int)a.loops.size();
    term_of[d.v] = a.terms.size();
    loop.terms.push_back(a.terms.size());
    a.terms.push_back(std::move(t));
  }
  // Region args: the loop variable, then the carried values.
  std::vector<std::vector<Ex>> carried;
  for (int k = 2; k < op.n_in; ++k) carried.push_back(c.elems(m.in(op, k).v));
  Env env;
  bool ok = true;
  *why = "an index in the loop may be out of range";
  for (int64_t i = first; ok && i <= last; ++i) {
    env.clear();
    env[r.args[0].v] = {c.ex.data((double)i, m.type(r.args[0]).elem)};
    for (size_t k = 0; k < carried.size(); ++k)
      env[r.args[k + 1].v] = carried[k];
    for (OpId bi : r.ops) {
      const Op b = m.op(bi);
      if (b.kind == OpKind::Yield) {
        for (int k = 0; k < b.n_in; ++k) {
          const auto it = env.find(m.in(b, k).v);
          carried[(size_t)k] =
              it != env.end() ? it->second : c.elems(m.in(b, k).v);
        }
        continue;
      }
      if (b.kind == OpKind::TargetAdd) continue;
      if (b.kind == OpKind::CheckIndex) {
        const ValueId iv = m.in(b, 0);
        const auto it = env.find(iv.v);
        const std::vector<Ex>& x = it != env.end() ? it->second : c.elems(iv.v);
        if (x.size() != 1 || c.ex.nodes[x[0]].kind != NodeKind::Data ||
            !(c.ex.nodes[x[0]].value >= 1.0 &&
              c.ex.nodes[x[0]].value <= (double)b.aux)) {
          ok = false;
          break;
        }
        if (b.n_out == 1) env[m.out(b, 0).v] = x;
        continue;
      }
      if (b.kind == OpKind::CallKernel && term_of.count(bi.v)) {
        std::vector<std::vector<Ex>> args;
        for (int k = 0; k < b.n_in; ++k) {
          const auto it = env.find(m.in(b, k).v);
          args.push_back(it != env.end() ? it->second : c.elems(m.in(b, k).v));
        }
        if (!observations(m.sites[b.aux], args, a.terms[term_of[bi.v]])) {
          *why = "argument shapes are not per observation";
          ok = false;
          break;
        }
        continue;
      }
      Eval ev;
      std::vector<std::vector<Ex>> outs = eval_op(c, b, &env, ev);
      if (ev.may_throw) {
        ok = false;
        break;
      }
      for (int k = 0; k < b.n_out; ++k)
        env[m.out(b, k).v] = std::move(outs[(size_t)k]);
    }
  }
  if (!ok) {
    for (size_t t : loop.terms) a.terms[t].obs.clear();
  }
  loop.ok = ok;
  a.loops.push_back(std::move(loop));
  return ok;
}

Analysis analyze(Ctx& c) {
  Analysis a;
  const Module& m = c.m;
  const Region& body = m.region(c.body);
  CollapseReport& report = a.report;

  // Scalar density terms that may form a family, by their contract.
  struct FamilyKey {
    uint16_t opcode;
    uint8_t variant, mask;
    int n_in, groups;
    bool operator<(const FamilyKey& o) const {
      return std::tie(opcode, variant, mask, n_in, groups) <
             std::tie(o.opcode, o.variant, o.mask, o.n_in, o.groups);
    }
  };
  std::map<FamilyKey, std::vector<uint32_t>> families;  // positions

  for (uint32_t pos = 0; pos < body.ops.size(); ++pos) {
    const OpId oi = body.ops[pos];
    const Op op = m.op(oi);
    if (op.kind == OpKind::CallKernel && m.sites[op.aux].udata != nullptr)
      ++report.opaque_ops[m.sites[op.aux].opcode];
    if (op.kind == OpKind::For) {
      const size_t first = a.terms.size();
      const char* why = nullptr;
      const bool ok = analyze_loop(c, a, pos, &why);
      if (a.terms.size() == first) {
        // Refused before its terms were read: one entry for the loop.
        const Region& lb = m.region(op, 0);
        for (OpId bi : lb.ops) {
          const Op d = m.op(bi);
          if (d.kind != OpKind::CallKernel ||
              !is_density(m.sites[d.aux].opcode))
            continue;
          CollapseTerm ct;
          ct.op = (int)oi.v;
          ct.opcode = m.sites[d.aux].opcode;
          ct.ops = 1;
          refuse(ct, why != nullptr ? why : "a loop this pass cannot evaluate");
          report.terms.push_back(ct);
          break;
        }
        continue;
      }
      Loop& loop = a.loops.back();
      bool all = ok;
      for (size_t t : loop.terms) {
        Term& term = a.terms[t];
        CollapseTerm ct;
        ct.op = (int)oi.v;
        ct.opcode = term.opcode;
        ct.ops = 1;
        term.report = report.terms.size();
        if (!ok) {
          refuse(ct, why);
        } else {
          Plan plan;
          plan.term = t;
          if (plan_density(c, term, ct, plan, true)) {
            a.plans.push_back(std::move(plan));
          } else {
            all = false;
          }
        }
        report.terms.push_back(ct);
      }
      if (ok && !all) {
        // The loop stays whole: none of its terms is rewritten.
        loop.ok = false;
        for (size_t t : loop.terms) {
          CollapseTerm& ct = report.terms[a.terms[t].report];
          if (ct.refusal == nullptr) {
            ct.refusal = "another term of its loop does not collapse";
            ct.evaluator = nullptr;
          }
        }
        a.plans.erase(std::remove_if(a.plans.begin(), a.plans.end(),
                                     [&](const Plan& p) {
                                       return a.terms[p.term].loop ==
                                              (int)a.loops.size() - 1;
                                     }),
                      a.plans.end());
      }
      continue;
    }
    if (op.kind != OpKind::CallKernel || !readable_density(m, op)) continue;
    const KernelSite& s = m.sites[op.aux];
    const uint32_t y = m.out(op).v;
    const bool sole_target = c.uses[y] == 1 && c.user[y].valid() &&
                             m.op(c.user[y]).kind == OpKind::TargetAdd;
    bool op_active = false;
    for (int k = 0; k < op.n_in; ++k) op_active |= c.active[m.in(op, k).v] != 0;
    if (!op_active || !sole_target) continue;
    // The TargetAdd, in the same region.
    if (c.op_pos[c.user[y].v] < 0) continue;
    const uint32_t add_pos = (uint32_t)c.op_pos[c.user[y].v];

    int glm_kind = -1;
    if (s.opcode == OP_NORMAL_ID_GLM_LPDF || count_glm(s.opcode, &glm_kind)) {
      CollapseTerm ct;
      ct.op = (int)oi.v;
      ct.opcode = s.opcode;
      ct.ops = 1;
      Term term;
      term.source = Source::Vector;
      term.site = op.aux;
      term.opcode = s.opcode;
      term.variant = s.variant;
      term.n_in = op.n_in;
      term.at = pos;
      term.drop = {pos, add_pos};
      for (int k = 0; k < op.n_in; ++k)
        term.arg_values.push_back(m.in(op, k).v);
      term.report = report.terms.size();
      Plan plan;
      plan.term = a.terms.size();
      const bool ok = s.opcode == OP_NORMAL_ID_GLM_LPDF
                          ? plan_normal_glm(c, op, ct, plan)
                          : plan_count_glm(c, op, glm_kind, ct, plan);
      if (s.opcode == OP_NORMAL_ID_GLM_LPDF && !ok && ct.refusal == nullptr)
        refuse(ct, "argument shapes are not per observation");
      a.terms.push_back(std::move(term));
      if (ok) a.plans.push_back(std::move(plan));
      report.terms.push_back(ct);
      continue;
    }
    if (!is_density(s.opcode)) continue;

    std::vector<std::vector<Ex>> args;
    bool vector = false;
    for (int k = 0; k < op.n_in; ++k) {
      args.push_back(c.elems(m.in(op, k).v));
      vector |= args.back().size() > 1;
    }
    const Outcomes outcomes = outcomes_of(s.opcode, s.idata);
    vector |= outcomes.width > 1;
    Term term;
    term.source = Source::Vector;
    term.site = op.aux;
    term.opcode = s.opcode;
    term.variant = s.variant;
    term.n_in = op.n_in;
    term.at = pos;
    term.drop = {pos, add_pos};
    for (int k = 0; k < op.n_in; ++k) term.arg_values.push_back(m.in(op, k).v);
    if (!vector) {
      // A scalar term: one observation of a possible family.
      const int kind = family_of_opcode(s.opcode);
      const int n_args = has_statistic(s.opcode) ? 2
                         : kind >= 0             ? family_parameters(kind)
                                                 : 0;
      if (n_args > 0 && outcomes.ok && outcomes.groups.size() <= 2 &&
          op.n_in == (outcomes.groups.empty() ? 1 : 0) + n_args &&
          !DensityMode::of(s.variant).elementwise)
        families[FamilyKey{s.opcode, s.variant, s.adjoint_mask, op.n_in,
                           (int)outcomes.groups.size()}]
            .push_back(pos);
      continue;
    }
    CollapseTerm ct;
    ct.op = (int)oi.v;
    ct.opcode = s.opcode;
    ct.ops = 1;
    term.report = report.terms.size();
    Plan plan;
    plan.term = a.terms.size();
    if (!observations(s, args, term)) {
      ct.n = (int64_t)outcomes.width;
      refuse(ct, "argument shapes are not per observation");
      a.terms.push_back(std::move(term));
      report.terms.push_back(ct);
      continue;
    }
    const bool ok = plan_density(c, term, ct, plan, true);
    a.terms.push_back(std::move(term));
    if (ok) a.plans.push_back(std::move(plan));
    report.terms.push_back(ct);
  }

  // Families of scalar terms: the one vector term an unrolled loop would
  // have been. Rewritten where the last of them is, so every argument is
  // defined there; nothing that prints, rejects or draws may lie between.
  for (auto& entry : families) {
    const std::vector<uint32_t>& members = entry.second;
    if ((int64_t)members.size() < kCollapseMinObservations) continue;
    const uint32_t first = members.front(), last = members.back();
    bool clear = true;
    for (uint32_t p = first; clear && p <= last; ++p)
      clear = !is_effect(m, m.op(body.ops[p]));
    Term term;
    term.source = Source::Family;
    term.site = m.op(body.ops[last]).aux;
    term.opcode = entry.first.opcode;
    term.variant = entry.first.variant;
    term.n_in = entry.first.n_in;
    term.at = last;
    CollapseTerm ct;
    ct.op = (int)body.ops[first].v;
    ct.opcode = term.opcode;
    ct.ops = (int64_t)members.size();
    bool shaped = true;
    for (uint32_t p : members) {
      const Op op = m.op(body.ops[p]);
      std::vector<std::vector<Ex>> args;
      for (int k = 0; k < op.n_in; ++k) args.push_back(c.elems(m.in(op, k).v));
      shaped &= observations(m.sites[op.aux], args, term);
      term.drop.push_back(p);
      term.drop.push_back((uint32_t)c.op_pos[c.user[m.out(op).v].v]);
    }
    term.report = report.terms.size();
    Plan plan;
    plan.term = a.terms.size();
    bool ok = false;
    if (!shaped) {
      refuse(ct, "argument shapes are not per observation");
    } else if (!clear) {
      ct.n = (int64_t)term.obs.size();
      refuse(ct, "an effect lies between its terms");
    } else {
      ok = plan_density(c, term, ct, plan, false);
    }
    ct.ops = (int64_t)members.size();
    a.terms.push_back(std::move(term));
    if (ok) a.plans.push_back(std::move(plan));
    report.terms.push_back(ct);
  }
  return a;
}

// ---------------------------------------------------------------------------
// Rewriting

struct Emitter {
  Ctx& c;
  Module& m;
  Builder b;
  uint32_t at;  // the top-level position the new ops go before
  std::map<std::vector<Ex>, ValueId> lists;
  std::unordered_map<Ex, ValueId> ones;
  int fallbacks = 0;
  bool failed = false;
  const std::vector<uint8_t>& removed;  // per value: its op was replaced

  Emitter(Ctx& ctx, Module& module, uint32_t pos,
          const std::vector<uint8_t>& gone)
      : c(ctx), m(module), b(module), at(pos), removed(gone) {
    b.set_region(c.body);
  }

  bool visible(uint32_t v) const {
    if (v >= c.param_of.size()) return false;
    if (c.param_of[v] >= 0) return true;
    return c.def_pos[v] >= 0 && (uint32_t)c.def_pos[v] < at &&
           !(v < removed.size() && removed[v]);
  }

  Type type_of(const Node& n, int64_t len) const {
    Type t = len == 1 ? Type::scalar(n.elem) : Type::vec((int32_t)len, n.elem);
    t.flags = n.type_flags;
    return t;
  }

  ValueId const_vec(const std::vector<double>& x, Elem e) {
    const uint32_t off = (uint32_t)m.pool.size();
    m.pool.insert(m.pool.end(), x.begin(), x.end());
    Type t = x.size() == 1 ? Type::scalar(e) : Type::vec((int32_t)x.size(), e);
    t.flags = kData;
    return b.emit1(OpKind::Const, 0, {}, t, off);
  }

  ValueId index_vec(const std::vector<int64_t>& ks) {
    std::vector<int32_t> idx(ks.begin(), ks.end());
    return b.constant_ivec(idx);
  }

  // A site for `opcode` bound at these lengths, with `like`'s mask.
  ValueId call(uint16_t opcode, uint8_t variant, std::vector<int32_t> idata,
               uint8_t mask, const std::vector<ValueId>& ins, int64_t out_len) {
    std::vector<int64_t> lens;
    for (ValueId v : ins) lens.push_back(m.type(v).size());
    KernelSite s;
    if (!bind_kernel_site(opcode, variant, lens, out_len, std::move(idata),
                          nullptr, &s)) {
      failed = true;
      return ValueId{};
    }
    s.adjoint_mask = mask;
    const uint32_t site = b.add_site(std::move(s));
    const Type t = out_len == 1 ? Type::scalar() : Type::vec((int32_t)out_len);
    return b.call_kernel(site, ins, {t})[0];
  }

  // Rows of the data matrix `x` (rows x cols, column-major) times `beta`.
  ValueId matvec(const double* x, int64_t rows, int64_t cols,
                 const std::vector<int64_t>& pick, uint32_t beta) {
    if (!visible(beta)) {
      failed = true;
      return ValueId{};
    }
    const int64_t kept = (int64_t)pick.size();
    std::vector<double> picked((size_t)(kept * cols));
    for (int64_t col = 0; col < cols; ++col)
      for (int64_t r = 0; r < kept; ++r)
        picked[(size_t)(col * kept + r)] = x[col * rows + pick[(size_t)r]];
    const ValueId xd = const_vec(picked, Elem::F64);
    return call(OP_MATVEC, 0, {(int32_t)kept, (int32_t)cols}, 0x2,
                {xd, ValueId{beta}}, kept);
  }

  // Whether re-emitting v's producer over chosen elements is something
  // this rewrite does (and not a gather of v).
  bool restructurable(uint32_t v) const {
    const OpId d = c.def_op[v];
    if (!d.valid()) return false;
    const Op op = c.m.op(d);
    switch (op.kind) {
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast:
      case OpKind::Gather:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Copy:
      case OpKind::Concat:
      case OpKind::Extract:
      case OpKind::Insert:
        return true;
      case OpKind::CallKernel: {
        const KernelSite& s = c.m.sites[op.aux];
        return s.opcode == OP_MATVEC ||
               has_op_trait(s.opcode, op_trait::kWidenable);
      }
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::ScatterAdd:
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
      case OpKind::CheckIndex:
      case OpKind::DotRun:
      case OpKind::Count_:
        return false;
    }
    return false;
  }

  ValueId one(Ex e) {
    if (failed) return ValueId{};
    const auto hit = ones.find(e);
    if (hit != ones.end()) return hit->second;
    const ValueId v = one_uncached(e);
    if (!failed) ones.emplace(e, v);
    return v;
  }

  ValueId one_uncached(Ex e) {
    const Node n = c.ex.nodes[e];
    if (n.kind == NodeKind::Data) return const_vec({n.value}, n.elem);
    const auto h = c.ex.home[e];
    if (h.first != kNone && visible(h.first)) {
      if (c.len(h.first) == 1) return ValueId{h.first};
      return b.extract(ValueId{h.first}, {b.constant_i32((int32_t)h.second)});
    }
    return structural({e});
  }

  // One value holding `list`, element by element: a scalar when every
  // element is the same expression.
  ValueId list(const std::vector<Ex>& l) {
    if (failed) return ValueId{};
    if (all_same(l)) return one(l[0]);
    const auto hit = lists.find(l);
    if (hit != lists.end()) return hit->second;
    const ValueId v = list_uncached(l);
    if (!failed) lists.emplace(l, v);
    return v;
  }

  ValueId list_uncached(const std::vector<Ex>& l) {
    const int64_t g = (int64_t)l.size();
    bool data = true;
    for (Ex e : l) data &= c.ex.nodes[e].kind == NodeKind::Data;
    if (data) {
      std::vector<double> x;
      for (Ex e : l) x.push_back(c.ex.nodes[e].value);
      return const_vec(x, c.ex.nodes[l[0]].elem);
    }
    // Held by one earlier value.
    const uint32_t v = c.ex.home[l[0]].first;
    bool held = v != kNone && visible(v);
    std::vector<int64_t> ks;
    for (Ex e : l) {
      held &= c.ex.home[e].first == v;
      if (!held) break;
      ks.push_back(c.ex.home[e].second);
    }
    if (held) {
      bool identity = g == c.len(v);
      for (int64_t k = 0; identity && k < g; ++k) identity = ks[(size_t)k] == k;
      if (identity) return ValueId{v};
      // Re-emitting an elementwise producer at the kept elements does its
      // work once per kept element. Where they outnumber the elements of
      // v, so that some repeat, v is shorter than the rows: gathering it
      // costs less (collapse.cpp, from PR #755).
      if (g > c.len(v) || !restructurable(v))
        return b.gather(ValueId{v}, index_vec(ks));
    }
    const Mark k = mark();
    const ValueId s = structural(l);
    if (!failed || !held) return s;
    // Gathered from the full-length value, whose producer keeps running.
    rollback(k);
    failed = false;
    ++fallbacks;
    return b.gather(ValueId{v}, index_vec(ks));
  }

  // Everything emitted since a mark can be taken back.
  struct Mark {
    size_t ops, types, operands, pool, sites, body;
  };
  Mark mark() const {
    return Mark{m.num_ops(),   m.types.size(), m.operands.size(),
                m.pool.size(), m.sites.size(), m.region(c.body).ops.size()};
  }
  void rollback(const Mark& k) {
    m.truncate_ops(k.ops);
    m.types.resize(k.types);
    m.operands.resize(k.operands);
    m.pool.resize(k.pool);
    m.sites.resize(k.sites);
    m.region(c.body).ops.resize(k.body);
    lists.clear();
    ones.clear();
  }

  // The expressions' shared op, emitted again over their operands; or the
  // elements laid end to end in runs by the value that holds them.
  ValueId structural(const std::vector<Ex>& l) {
    const Node& n0 = c.ex.nodes[l[0]];
    const int64_t g = (int64_t)l.size();
    bool same = n0.kind == NodeKind::Op || n0.kind == NodeKind::Kernel ||
                n0.kind == NodeKind::MatRow;
    for (Ex e : l) {
      if (!same) break;
      const Node& n = c.ex.nodes[e];
      same = n.kind == n0.kind && n.args.size() == n0.args.size() &&
             n.elem == n0.elem;
      if (!same) break;
      if (n.kind == NodeKind::Op)
        same = n.op == n0.op && n.sub == n0.sub && n.law == n0.law &&
               n.aux == n0.aux;
      else if (n.kind == NodeKind::Kernel)
        same =
            c.m.sites[n.site].opcode == c.m.sites[n0.site].opcode &&
            c.m.sites[n.site].variant == c.m.sites[n0.site].variant &&
            c.m.sites[n.site].idata == c.m.sites[n0.site].idata &&
            c.m.sites[n.site].adjoint_mask == c.m.sites[n0.site].adjoint_mask;
      else
        same = n.v == n0.v && n.beta == n0.beta;
    }
    if (same) {
      if (n0.kind == NodeKind::MatRow) {
        const double* x = c.data_of(n0.v);
        const int64_t cols = c.len(n0.beta);
        const int64_t rows = c.len(n0.v) / std::max<int64_t>(cols, 1);
        std::vector<int64_t> pick;
        for (Ex e : l) pick.push_back(c.ex.nodes[e].k);
        if (x == nullptr) {
          failed = true;
          return ValueId{};
        }
        return matvec(x, rows, cols, pick, n0.beta);
      }
      const Node n = n0;  // a copy: emitting may grow `nodes`
      std::vector<ValueId> ins;
      int64_t width = 1;
      for (size_t j = 0; j < n.args.size(); ++j) {
        std::vector<Ex> arg;
        arg.reserve(l.size());
        for (Ex e : l) arg.push_back(c.ex.nodes[e].args[j]);
        ins.push_back(list(arg));
        if (failed) return ValueId{};
        width = std::max<int64_t>(width, m.type(ins.back()).size());
      }
      if (n.kind == NodeKind::Kernel) {
        const KernelSite& s = c.m.sites[n.site];
        return call(s.opcode, s.variant, s.idata, s.adjoint_mask, ins, width);
      }
      return b.emit1(n.op, n.sub, ins, type_of(n, width), n.aux, n.law,
                     n.op_flags);
    }
    if (g == 1) {
      failed = true;
      return ValueId{};
    }
    // Runs of elements held by one value, or single elements.
    constexpr int64_t kMaxPieces = 4096;
    std::vector<ValueId> parts;
    for (size_t i = 0; i < l.size();) {
      const uint32_t v = c.ex.home[l[i]].first;
      size_t j = i + 1;
      if (v != kNone && visible(v))
        while (j < l.size() && c.ex.home[l[j]].first == v) ++j;
      const std::vector<Ex> run(l.begin() + (long)i, l.begin() + (long)j);
      ValueId part = run.size() == 1 ? one(run[0]) : list(run);
      if (failed) return ValueId{};
      if (run.size() > 1 && m.type(part).size() == 1)
        part = b.broadcast(part,
                           Type::vec((int32_t)run.size(), m.type(part).elem));
      parts.push_back(part);
      if ((int64_t)parts.size() > kMaxPieces) {
        failed = true;
        return ValueId{};
      }
      i = j;
    }
    if (parts.size() == 1) return parts[0];
    // Concat takes reals; integers are cast first.
    for (ValueId& p : parts)
      if (m.type(p).elem != Elem::F64) p = b.cast(CastOp::ToF64, p);
    return b.concat(parts);
  }
};

// The ops a rewrite emits for one plan, at the emitter's position; the
// lp value to add to the target.
ValueId emit_plan(Emitter& e, const Analysis& a, const Plan& plan) {
  Module& m = e.m;
  const Term& term = a.terms[plan.term];
  const KernelSite site = m.sites[term.site];  // a copy: sites grow
  switch (plan.how) {
    case How::Rows: {
      std::vector<ValueId> ins;
      for (int j = 0; j < term.n_in; ++j) {
        ins.push_back(e.list(at_reps(term, plan.rep, (size_t)j)));
        if (e.failed) return ValueId{};
      }
      const int64_t rows = (int64_t)plan.rep.size();
      // The outcomes at the kept rows, one per row in every group.
      std::vector<int32_t> idata;
      for (int q = 0; q < term.n_groups; ++q) {
        if (term.grouped) idata.push_back((int32_t)rows);
        for (int r : plan.rep) idata.push_back(term.obs[(size_t)r].out[q]);
      }
      if (term.grouped) idata.push_back(0);
      // Every argument one value: the outcome list sets the length.
      const ValueId lp = e.call(site.opcode, elementwise_density(site.variant),
                                std::move(idata), site.adjoint_mask, ins, rows);
      if (e.failed) return ValueId{};
      const ValueId w = e.const_vec(plan.count, Elem::F64);
      if (rows == 1) return e.b.binary(BinaryOp::Mul, lp, w);
      return e.call(OP_DOT, 0, {}, 0x1, {lp, w}, 1);
    }
    case How::NormalGroups: {
      const ValueId mu = e.list(plan.params[0]);
      const ValueId sigma = e.list(plan.params[1]);
      if (e.failed) return ValueId{};
      const ValueId stats = e.const_vec(plan.statistics, Elem::F64);
      const ValueId k = e.b.constant(plan.propto ? 0.0 : plan.constant);
      return e.call(OP_NORMAL_GROUPED_LPDF, plan.variant, {}, 0x6,
                    {stats, mu, sigma, k}, 1);
    }
    case How::FamilyGroups: {
      std::vector<ValueId> ins;
      ins.push_back(e.const_vec(plan.statistics, Elem::F64));
      ins.push_back(e.b.constant(plan.propto ? 0.0 : plan.constant));
      for (const auto& p : plan.params) {
        ins.push_back(e.list(p));
        if (e.failed) return ValueId{};
      }
      const uint8_t mask = (uint8_t)(plan.params.size() == 2 ? 0xC : 0x4);
      return e.call(OP_FAMILY_GROUPED_LPDF, plan.variant, {plan.kind}, mask,
                    ins, 1);
    }
    case How::Linear: {
      const ValueId theta = e.list(plan.leaves);
      const ValueId sigma = e.one(plan.sigma);
      if (e.failed) return ValueId{};
      const ValueId data = e.const_vec(plan.linear, Elem::F64);
      const ValueId k = e.b.constant(plan.propto ? 0.0 : plan.constant);
      return e.call(OP_LINEAR_GAUSSIAN_LPDF, plan.variant, {}, 0x6,
                    {data, theta, sigma, k}, 1);
    }
    case How::GlmGroups:
    case How::GlmRows: {
      const int64_t rows = (int64_t)plan.rep.size();
      if (!e.visible(plan.beta)) {
        e.failed = true;
        return ValueId{};
      }
      const ValueId product = e.call(
          OP_MATVEC, 0, {(int32_t)rows, (int32_t)plan.cols}, 0x2,
          {e.const_vec(plan.design, Elem::F64), ValueId{plan.beta}}, rows);
      if (e.failed) return ValueId{};
      const ValueId alpha = e.list(plan.alpha);
      if (e.failed) return ValueId{};
      const ValueId eta = e.b.binary(BinaryOp::Add, product, alpha);
      if (plan.how == How::GlmGroups) {
        const ValueId stats = e.const_vec(plan.statistics, Elem::F64);
        const ValueId k = e.b.constant(plan.propto ? 0.0 : plan.constant);
        return e.call(OP_FAMILY_GROUPED_LPDF,
                      (uint8_t)(kFamilyFirstActive | kFamilyGlm |
                                (plan.propto ? kFamilyPropto : 0)),
                      {plan.kind}, 0x4, {stats, k, eta}, 1);
      }
      const ValueId phi = e.list(plan.phi);
      if (e.failed) return ValueId{};
      const uint8_t variant =
          DensityMode{plan.nb_active, true, plan.propto}.byte();
      std::vector<int32_t> outcomes(plan.outcomes.begin(), plan.outcomes.end());
      const ValueId lp = e.call(OP_NEG_BINOMIAL_2_LOG_LPMF, variant,
                                std::move(outcomes), 0x3, {eta, phi}, rows);
      if (e.failed) return ValueId{};
      const ValueId w = e.const_vec(plan.count, Elem::F64);
      ValueId sum = rows == 1 ? e.b.binary(BinaryOp::Mul, lp, w)
                              : e.call(OP_DOT, 0, {}, 0x1, {lp, w}, 1);
      if (plan.propto && plan.constant != 0.0)
        sum = e.b.binary(BinaryOp::Add, sum, e.b.constant(plan.constant));
      return sum;
    }
    default:
      e.failed = true;
      return ValueId{};
  }
}

// Ops that compute a value and nothing else, which may go when nothing
// reads them: the shapes the analysis models, with their indices checked.
bool removable(const Op& op) {
  if ((op.flags & kEffect) != 0) return false;
  switch (op.kind) {
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Unary:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Copy:
    case OpKind::Concat:
      return true;
    case OpKind::Binary:
    case OpKind::Cast:
      return (op.flags & kMayThrow) == 0;
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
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
    case OpKind::CheckIndex:
    case OpKind::DotRun:
    case OpKind::Count_:
      return false;
  }
  return false;
}

}  // namespace

CollapseReport analyze_collapse(const Module& m, uint32_t fn_idx,
                                const CollapseOptions& opt) {
  const double* data = opt.data != nullptr ? opt.data : m.data_pool.data();
  const int64_t len =
      opt.data != nullptr ? opt.data_len : (int64_t)m.data_pool.size();
  Ctx c(m, fn_idx, data, len);
  return analyze(c).report;
}

CollapseStats pass_collapse(Module& m, uint32_t fn_idx,
                            const CollapseOptions& opt,
                            CollapseReport* report) {
  CollapseStats st;
  if (!opt.ignore_env && debug_env("STANLI_NO_COLLAPSE")) return st;
  if (fn_idx >= m.functions.size()) return st;
  if (!ensure_collapse_kernels()) return st;
  const double* data = opt.data != nullptr ? opt.data : m.data_pool.data();
  const int64_t data_len =
      opt.data != nullptr ? opt.data_len : (int64_t)m.data_pool.size();
  Ctx c(m, fn_idx, data, data_len);
  Analysis a = analyze(c);
  const RegionId body_idx = m.functions[fn_idx].body;
  const size_t n_old = m.region(body_idx).ops.size();
  std::vector<std::vector<OpId>> before(n_old + 1);
  std::vector<uint8_t> drop(n_old, 0);
  std::vector<uint8_t> removed(m.types.size(), 0);

  struct Mark {
    size_t ops, types, operands, pool, sites, body;
  };
  const auto mark = [&] {
    return Mark{m.num_ops(),   m.types.size(), m.operands.size(),
                m.pool.size(), m.sites.size(), m.region(body_idx).ops.size()};
  };
  const auto rollback = [&](const Mark& k) {
    m.truncate_ops(k.ops);
    m.types.resize(k.types);
    m.operands.resize(k.operands);
    m.pool.resize(k.pool);
    m.sites.resize(k.sites);
    m.region(body_idx).ops.resize(k.body);
  };
  // Moves what an emitter appended to the body to before position `at`.
  const auto splice = [&](const Mark& k, uint32_t at) {
    std::vector<OpId>& ops = m.region(body_idx).ops;
    before[at].insert(before[at].end(), ops.begin() + (long)k.body, ops.end());
    ops.resize(k.body);
  };
  const auto refuse_after = [&](const Plan& plan, const char* why) {
    CollapseTerm& t = a.report.terms[a.terms[plan.term].report];
    t.refusal = why;
    t.evaluator = nullptr;
  };
  const auto count = [&](const Plan& plan) {
    switch (plan.how) {
      case How::Rows:
      case How::GlmRows:
        ++st.vector_terms;
        break;
      case How::Linear:
        ++st.linear_terms;
        break;
      default:
        ++st.statistic_terms;
        break;
    }
    st.observations += plan.observations;
    st.rows += plan.rows;
  };
  // Where an argument could only be gathered from its full-length vector,
  // the ops behind it still run in full and only the density shrinks: that
  // is taken back unless the rows are few enough to pay on their own.
  const auto unpaid = [&](const Emitter& e, const Plan& plan) {
    return plan.how != How::Linear && e.fallbacks > 0 &&
           kCollapseUnrestrictedRatio * plan.rows > plan.observations;
  };

  // Loops: all of a loop's terms or none.
  std::vector<std::vector<const Plan*>> loop_plans(a.loops.size());
  for (const Plan& plan : a.plans) {
    const Term& term = a.terms[plan.term];
    if (term.loop >= 0) {
      loop_plans[(size_t)term.loop].push_back(&plan);
      continue;
    }
    const Mark k = mark();
    Emitter e(c, m, term.at, removed);
    const ValueId lp = emit_plan(e, a, plan);
    if (e.failed || unpaid(e, plan)) {
      rollback(k);
      refuse_after(plan, "its arguments could not be restricted");
      continue;
    }
    e.b.target_add(lp);
    splice(k, term.at);
    for (uint32_t p : term.drop) {
      drop[p] = 1;
      const Op op = m.op(m.region(body_idx).ops[p]);
      for (int j = 0; j < op.n_out; ++j) removed[m.out(op, j).v] = 1;
    }
    count(plan);
  }
  for (size_t l = 0; l < a.loops.size(); ++l) {
    const Loop& loop = a.loops[l];
    if (!loop.ok || loop_plans[l].size() != loop.terms.size()) continue;
    const Mark k = mark();
    std::vector<ValueId> lps;
    bool ok = true;
    for (const Plan* plan : loop_plans[l]) {
      Emitter e(c, m, loop.pos, removed);
      lps.push_back(emit_plan(e, a, *plan));
      if (e.failed || unpaid(e, *plan)) {
        ok = false;
        break;
      }
    }
    if (!ok) {
      rollback(k);
      for (const Plan* plan : loop_plans[l])
        refuse_after(*plan, "its arguments could not be restricted");
      continue;
    }
    Builder b(m);
    b.set_region(body_idx);
    for (ValueId lp : lps) b.target_add(lp);
    splice(k, loop.pos);
    drop[loop.pos] = 1;
    for (const Plan* plan : loop_plans[l]) count(*plan);
  }

  // Scalar target terms: equal values are one term and a count. Every
  // repeated value is merged, or none is (collapse.cpp's rule, priced in op
  // dispatches): each further value that holds the term is an op only this
  // pass can save, each repeat a fifth of one; a merge costs a multiply.
  {
    const Region& body = m.region(body_idx);
    struct Seen {
      uint32_t first_pos = 0;
      int count = 0;
      std::unordered_set<uint32_t> places;
      std::vector<uint32_t> positions;
    };
    std::vector<Ex> order;
    std::unordered_map<Ex, Seen> seen;
    for (uint32_t pos = 0; pos < n_old; ++pos) {
      if (drop[pos]) continue;
      const Op op = m.op(body.ops[pos]);
      if (op.kind != OpKind::TargetAdd || op.n_in != 1) continue;
      const uint32_t x = m.in(op, 0).v;
      if (x >= c.def_pos.size() || c.len(x) != 1 || !c.top_level(x) ||
          removed[x])
        continue;
      const Ex e = c.elems(x)[0];
      Seen fresh;
      fresh.first_pos = pos;
      auto ins = seen.emplace(e, std::move(fresh));
      if (ins.second) order.push_back(e);
      Seen& s = ins.first->second;
      ++s.count;
      s.places.insert(x);
      s.positions.push_back(pos);
    }
    double saved = 0;
    int repeats = 0;
    for (Ex e : order) {
      const Seen& s = seen[e];
      if (s.count < 2) continue;
      repeats += s.count - 1;
      saved += (double)(s.places.size() - 1) + 0.2 * (s.count - 1) - 1.0;
    }
    if (repeats > 0 && saved >= (double)kCollapseMinObservations) {
      for (Ex e : order) {
        const Seen& s = seen[e];
        if (s.count < 2) continue;
        const uint32_t first = s.positions[0];
        const Op add = m.op(body.ops[first]);
        const ValueId x = m.in(add, 0);
        const Mark k = mark();
        Builder b(m);
        b.set_region(body_idx);
        const ValueId w = b.constant((double)s.count);
        b.target_add(b.binary(BinaryOp::Mul, x, w));
        splice(k, first);
        for (uint32_t p : s.positions) drop[p] = 1;
      }
      st.scalar_terms_merged = repeats;
    }
  }

  const bool changed = st.vector_terms + st.statistic_terms + st.linear_terms +
                           st.scalar_terms_merged >
                       0;
  if (changed) {
    std::vector<OpId>& ops = m.region(body_idx).ops;
    std::vector<OpId> rebuilt;
    rebuilt.reserve(ops.size() + 16);
    for (size_t p = 0; p < n_old; ++p) {
      rebuilt.insert(rebuilt.end(), before[p].begin(), before[p].end());
      if (!drop[p]) rebuilt.push_back(ops[p]);
    }
    rebuilt.insert(rebuilt.end(), before[n_old].begin(), before[n_old].end());
    ops = std::move(rebuilt);

    // Remove what nothing reads any more: pure ops, and gathers, extracts
    // and the kernels this pass models where they cannot throw.
    std::vector<int32_t> uses(m.types.size(), 0);
    std::vector<RegionId> stack{body_idx};
    while (!stack.empty()) {
      const RegionId r = stack.back();
      stack.pop_back();
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_in; ++k) ++uses[m.in(op, k).v];
        for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
      }
    }
    for (ValueId r : m.functions[fn_idx].results) ++uses[r.v];
    std::unordered_map<uint32_t, const double*> const_of;
    for (OpId oi : ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Const && op.n_out == 1 &&
          (int64_t)op.aux + m.type(m.out(op)).size() <= (int64_t)m.pool.size())
        const_of[m.out(op).v] = m.pool.data() + op.aux;
    }
    const auto in_range = [&](ValueId idx, int64_t size) {
      const auto it = const_of.find(idx.v);
      if (it == const_of.end()) return false;
      for (int64_t k = 0, n = m.type(idx).size(); k < n; ++k)
        if (checked(it->second[k], size) < 0) return false;
      return true;
    };
    const auto sweepable = [&](const Op& op) {
      if (removable(op)) return true;
      switch (op.kind) {
        case OpKind::Gather:
          if (op.law & kGatherRun) {
            const auto it = const_of.find(m.in(op, 1).v);
            if (it == const_of.end()) return false;
            const int64_t size = m.type(m.in(op, 0)).size();
            const int64_t s = checked(it->second[0], size);
            return s >= 0 && m.type(m.out(op, 0)).size() <= size - s;
          }
          return in_range(m.in(op, 1), m.type(m.in(op, 0)).size());
        case OpKind::Extract:
          return op.n_in == 2 &&
                 in_range(m.in(op, 1), m.type(m.in(op, 0)).size());
        case OpKind::CallKernel: {
          const KernelSite& s = m.sites[op.aux];
          if (s.stateful || s.udata != nullptr) return false;
          if (s.opcode == OP_MATVEC) return true;
          return has_op_trait(s.opcode, op_trait::kWidenable) &&
                 !is_density(s.opcode);
        }
        case OpKind::Const:
        case OpKind::Arg:
        case OpKind::Unary:
        case OpKind::Binary:
        case OpKind::Ternary:
        case OpKind::Cmp:
        case OpKind::Select:
        case OpKind::Cast:
        case OpKind::Insert:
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
      return false;
    };
    std::vector<uint8_t> dead(ops.size(), 0);
    for (size_t p = ops.size(); p-- > 0;) {
      const Op op = m.op(ops[p]);
      if (op.n_out == 0 || !sweepable(op)) continue;
      bool unused = true;
      for (int k = 0; k < op.n_out; ++k) unused &= uses[m.out(op, k).v] == 0;
      if (!unused) continue;
      dead[p] = 1;
      ++st.ops_removed;
      for (int k = 0; k < op.n_in; ++k) --uses[m.in(op, k).v];
    }
    std::vector<OpId> kept;
    kept.reserve(ops.size());
    for (size_t p = 0; p < ops.size(); ++p)
      if (!dead[p]) kept.push_back(ops[p]);
    ops = std::move(kept);
    if (opt.run_cleanup) run_cleanup_passes(m, fn_idx);
  }
  if (report != nullptr) *report = std::move(a.report);
  return st;
}

}  // namespace ir
}  // namespace stanli
