// The micro-optimizer: block-parameter simplification, constant folding
// and IEEE-exact identities, value numbering over the dominator tree,
// local store-to-load forwarding, branch folding and dead code removal.
//
// Every rewrite keeps the exact result bits (NaN payloads aside, which the
// IR leaves unspecified). In particular x + 0.0 is not x (-0.0 + 0.0 is
// +0.0) and x * 0.0 is not 0.0 (NaN, infinities, signed zeros).
#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <unordered_map>

#include "microjit/codegen.hpp"
#include "microjit/semantics.hpp"

namespace microjit {
namespace {

struct Key {
  uint8_t op, type, aux, aux2;
  uint32_t a, b, c;
  bool operator==(const Key& o) const {
    return op == o.op && type == o.type && aux == o.aux && aux2 == o.aux2 &&
           a == o.a && b == o.b && c == o.c;
  }
};
struct KeyHash {
  size_t operator()(const Key& k) const {
    uint64_t h = (uint64_t)k.op | (uint64_t)k.type << 8 |
                 (uint64_t)k.aux << 16 | (uint64_t)k.aux2 << 24;
    h = h * 0x9E3779B97F4A7C15ull ^ k.a;
    h = h * 0x9E3779B97F4A7C15ull ^ k.b;
    h = h * 0x9E3779B97F4A7C15ull ^ k.c;
    return (size_t)(h ^ (h >> 29));
  }
};

bool commutative(Op op, Type t) {
  switch (op) {
    case Op::Add:
    case Op::Mul:
    case Op::And:
    case Op::Or:
    case Op::Xor:
      return true;
    default:
      (void)t;
      return false;
  }
}

class Opt {
 public:
  explicit Opt(Function& f) : fn_(f) {}
  void run();

 private:
  Function& fn_;
  std::vector<uint32_t> repl_;
  std::vector<uint32_t> new_consts_;
  std::unordered_map<Key, uint32_t, KeyHash> table_;
  std::vector<Key> undo_;
  std::vector<uint8_t> escapes_;
  // A known memory word: what a load at (base, idx, key, scale, type) gives.
  struct MemEntry {
    uint32_t base;
    bool idx;
    uint32_t key;  // displacement or index value
    uint8_t scale;
    Type type;
    uint32_t value;
  };
  // Per block: the known words at its end, while its dominator subtree is
  // being walked; and how many edges enter it.
  std::vector<std::vector<MemEntry>> mem_out_;
  std::vector<uint32_t> n_in_;

  uint32_t R(uint32_t v) {
    while (v < repl_.size() && repl_[v] != kNone) v = repl_[v];
    return v;
  }
  bool is_c(uint32_t v) const { return fn_.is_const(v); }
  uint64_t cb(uint32_t v) const { return fn_.const_bits(v); }
  void replace(uint32_t id, uint32_t with) { repl_[id] = with; }
  void make_const(Inst& in, Type t, uint64_t bits) {
    in.op = t == Type::I32   ? Op::ConstI32
            : t == Type::I64 ? Op::ConstI64
                             : Op::ConstF64;
    in.type = t;
    in.aux = in.aux2 = 0;
    in.a = (uint32_t)bits;
    in.b = t == Type::I32 ? kNone : (uint32_t)(bits >> 32);
    in.c = kNone;
    if (t == Type::I32) in.b = kNone;
  }
  uint32_t new_const(Type t, uint64_t bits) {
    Inst in;
    make_const(in, t, bits);
    const uint32_t id = (uint32_t)fn_.insts.size();
    fn_.insts.push_back(in);
    repl_.push_back(kNone);
    escapes_.push_back(0);
    new_consts_.push_back(id);
    return id;
  }
  // Returns true when the instruction was removed (replaced).
  bool simplify(uint32_t id);
  void params();
  void forward_block(uint32_t b, uint32_t idom);
  void dce();
};

// Block parameters whose incoming arguments are all one value v (or the
// parameter itself) become v.
void Opt::params() {
  const std::vector<uint32_t> order = rpo(fn_);
  std::vector<std::vector<std::pair<uint32_t, int>>> in_edges(
      fn_.blocks.size());
  bool changed = true;
  while (changed) {
    changed = false;
    std::vector<uint32_t> seen(fn_.insts.size(), kNone);
    for (uint32_t b : order) {
      Function::Edge e[2];
      const int ns = fn_.succs(fn_.insts[fn_.blocks[b].insts.back()], e);
      for (int k = 0; k < ns; ++k) {
        const BlockData& tb = fn_.blocks[e[k].block];
        for (uint32_t i = 0; i < e[k].n; ++i) {
          const uint32_t p = tb.params[i];
          if (repl_[p] != kNone) continue;
          const uint32_t a = R(e[k].args[i]);
          if (a == p) continue;
          if (seen[p] == kNone)
            seen[p] = a;
          else if (seen[p] != a)
            seen[p] = kNone - 1;  // several values
        }
      }
    }
    for (uint32_t b : order) {
      if (b == 0) continue;
      for (uint32_t p : fn_.blocks[b].params)
        if (repl_[p] == kNone && seen[p] != kNone && seen[p] != kNone - 1) {
          repl_[p] = seen[p];
          changed = true;
        }
    }
  }
}

bool Opt::simplify(uint32_t id) {
  Inst& in = fn_.insts[id];
  const Type t = in.type;
  const bool scalar = t == Type::I32 || t == Type::I64 || t == Type::F64;
  // Canonical operand order for commutative ops: constant second.
  if (commutative(in.op, t) && is_c(in.a) && !is_c(in.b)) std::swap(in.a, in.b);

  switch (in.op) {
    case Op::Add:
    case Op::Sub:
    case Op::Mul:
    case Op::Div:
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::Shl:
    case Op::Lshr:
    case Op::Ashr: {
      if (scalar && is_c(in.a) && is_c(in.b)) {
        make_const(in, t, sem::binop(in.op, t, cb(in.a), cb(in.b)));
        return false;
      }
      if (t == Type::I32 || t == Type::I64) {
        if (is_c(in.b)) {
          const uint64_t k =
              t == Type::I32 ? (uint64_t)(uint32_t)cb(in.b) : cb(in.b);
          const uint64_t ones = t == Type::I32 ? 0xFFFFFFFFull : ~0ull;
          switch (in.op) {
            case Op::Add:
            case Op::Sub:
            case Op::Or:
            case Op::Xor:
              if (k == 0) return replace(id, in.a), true;
              break;
            case Op::Shl:
            case Op::Lshr:
            case Op::Ashr:
              if ((k & (t == Type::I32 ? 31 : 63)) == 0)
                return replace(id, in.a), true;
              break;
            case Op::Mul:
              if (k == 1) return replace(id, in.a), true;
              if (k == 0) return make_const(in, t, 0), false;
              if ((k & (k - 1)) == 0) {  // x * 2^s -> x << s
                int s = 0;
                while (!((k >> s) & 1)) ++s;
                // new_const grows fn_.insts: take the reference again.
                const uint32_t sc = new_const(t, (uint64_t)s);
                Inst& in2 = fn_.insts[id];
                in2.op = Op::Shl;
                in2.b = sc;
                return false;
              }
              break;
            case Op::Div:
              if (k == 1) return replace(id, in.a), true;
              break;
            case Op::And:
              if (k == 0) return make_const(in, t, 0), false;
              if ((k & ones) == ones) return replace(id, in.a), true;
              break;
            default:
              break;
          }
        }
        if (in.a == in.b) {
          if (in.op == Op::Sub || in.op == Op::Xor)
            return make_const(in, t, 0), false;
          if (in.op == Op::And || in.op == Op::Or)
            return replace(id, in.a), true;
        }
      }
      if (t == Type::F64 && is_c(in.b)) {
        const uint64_t k = cb(in.b);
        const uint64_t one = 0x3FF0000000000000ull, pzero = 0,
                       nzero = 1ull << 63;
        if ((in.op == Op::Mul || in.op == Op::Div) && k == one)
          return replace(id, in.a), true;  // x * 1, x / 1
        if ((in.op == Op::Sub && k == pzero) ||
            (in.op == Op::Add && k == nzero))
          return replace(id, in.a), true;  // x - (+0), x + (-0)
        if (in.op == Op::Mul && k == 0x4000000000000000ull) {  // x * 2 -> x + x
          in.op = Op::Add;
          in.b = in.a;
        }
      }
      return false;
    }
    case Op::Neg:
    case Op::Abs:
    case Op::Sqrt:
    case Op::Floor:
    case Op::Ceil:
    case Op::Trunc:
    case Op::Round:
    case Op::RoundEven:
      if (scalar && is_c(in.a))
        return make_const(in, t, sem::unop(in.op, t, cb(in.a))), false;
      if (in.op == Op::Neg && fn_.insts[in.a].op == Op::Neg)
        return replace(id, fn_.insts[in.a].a), true;
      if ((in.op == Op::Floor || in.op == Op::Ceil || in.op == Op::Trunc ||
           in.op == Op::Round || in.op == Op::RoundEven) &&
          fn_.insts[in.a].op == in.op)
        return replace(id, in.a), true;  // idempotent
      return false;
    case Op::Fma:
      if (t == Type::F64 && is_c(in.a) && is_c(in.b) && is_c(in.c))
        return make_const(
                   in, t,
                   sem::fma((FmaKind)in.aux, cb(in.a), cb(in.b), cb(in.c))),
               false;
      return false;
    case Op::Cmp: {
      const Type st = fn_.insts[in.a].type;
      if (st != Type::F64V && is_c(in.a) && is_c(in.b))
        return make_const(in, Type::I32,
                          sem::cmp((Cond)in.aux, st, cb(in.a), cb(in.b))),
               false;
      if (in.a == in.b && (st == Type::I32 || st == Type::I64)) {
        const Cond c = (Cond)in.aux;
        const bool r = c == Cond::Eq || c == Cond::Le || c == Cond::Ge ||
                       c == Cond::Ule || c == Cond::Uge;
        return make_const(in, Type::I32, r), false;
      }
      return false;
    }
    case Op::Select:
      if (is_c(in.a))
        return replace(id, (uint32_t)cb(in.a) ? in.b : in.c), true;
      if (in.b == in.c) return replace(id, in.b), true;
      return false;
    case Op::Bitcast:
    case Op::Sext:
    case Op::Zext:
    case Op::Narrow:
    case Op::I32ToF64:
    case Op::I64ToF64:
    case Op::F64ToI32:
    case Op::F64ToI64: {
      if (scalar && is_c(in.a))
        return make_const(in, t, sem::convert(in.op, cb(in.a))), false;
      const Inst& src = fn_.insts[in.a];
      if (in.op == Op::Bitcast && src.op == Op::Bitcast &&
          fn_.insts[src.a].type == t)
        return replace(id, src.a), true;
      if (in.op == Op::Narrow && (src.op == Op::Sext || src.op == Op::Zext))
        return replace(id, src.a), true;
      return false;
    }
    case Op::Load:
    case Op::Store: {
      // [p + c1] + c2 -> [p + (c1 + c2)];  [p + q] -> [p + q << 0];
      // [p + (i << s)] -> [p + i << s].
      if (in.aux2 & 1) return false;
      const Inst& base = fn_.insts[in.a];
      if (base.op != Op::Add || base.type != Type::I64) return false;
      if (is_c(base.b)) {
        // Wrapping sum (the IR's add wraps), then a range check.
        const int64_t d = (int64_t)((uint64_t)(int64_t)(int32_t)in.b +
                                    fn_.const_bits(base.b));
        if (d >= INT32_MIN && d <= INT32_MAX) {
          in.b = (uint32_t)(int32_t)d;
          in.a = base.a;
        }
        return false;
      }
      if ((int32_t)in.b != 0) return false;
      const Inst& q = fn_.insts[base.b];
      uint32_t idx = base.b;
      int s = 0;
      if (q.op == Op::Shl && is_c(q.b) && (cb(q.b) & 63) <= 3) {
        idx = q.a;
        s = (int)(cb(q.b) & 63);
      }
      in.aux2 = 1;
      in.aux = (uint8_t)s;
      in.b = idx;
      in.a = base.a;
      return false;
    }
    case Op::BrCond: {
      Function::Edge e[2];
      fn_.succs(in, e);
      int take = -1;
      if (is_c(in.a))
        take = (uint32_t)cb(in.a) ? 0 : 1;
      else if (e[0].block == e[1].block && e[0].n == e[1].n &&
               std::equal(e[0].args, e[0].args + e[0].n, e[1].args))
        take = 0;
      if (take >= 0) {
        const uint32_t off = in.b;
        const uint32_t tn = fn_.extra[off + 1];
        in.op = Op::Br;
        if (take == 0) {
          in.a = fn_.extra[off];
          in.b = off + 2;
          in.c = tn;
        } else {
          in.a = fn_.extra[off + 2 + tn];
          in.c = fn_.extra[off + 3 + tn];
          in.b = off + 4 + tn;
        }
      }
      return false;
    }
    default:
      return false;
  }
}

// Store-to-load forwarding and load reuse within one block.
// Store-to-load forwarding within b. A block with one incoming edge starts
// from what its predecessor (then its immediate dominator) knew at its end.
void Opt::forward_block(uint32_t b, uint32_t idom) {
  using Entry = MemEntry;
  std::vector<Entry> mem;
  if (b != 0 && n_in_[b] == 1 && idom != kNone) mem = mem_out_[idom];
  const int W = fn_.lanes;
  auto size = [W](Type t) {
    return t == Type::I32 ? 4 : is_vector(t) ? 8 * W : 8;
  };
  auto private_alloca = [&](uint32_t v) {
    return fn_.insts[v].op == Op::Alloca && !escapes_[v];
  };
  auto may_alias = [&](const Entry& e, uint32_t base, bool idx, uint32_t key,
                       Type t) {
    if (e.base != base) {
      // A pointer that is not a private alloca cannot point into one.
      return !(private_alloca(e.base) || private_alloca(base));
    }
    if (e.idx || idx) return true;
    const int64_t a0 = (int32_t)e.key, a1 = a0 + size(e.type);
    const int64_t b0 = (int32_t)key, b1 = b0 + size(t);
    return a0 < b1 && b0 < a1;
  };
  std::vector<uint32_t>& insts = fn_.blocks[b].insts;
  size_t w = 0;
  for (uint32_t id : insts) {
    Inst& in = fn_.insts[id];
    if (in.op == Op::Call) {
      size_t k = 0;
      for (const Entry& e : mem)
        if (private_alloca(e.base)) mem[k++] = e;
      mem.resize(k);
    } else if (in.op == Op::Load || in.op == Op::Store) {
      const bool idx = in.aux2 & 1;
      const Entry probe{in.a, idx, in.b, in.aux, in.type, kNone};
      if (in.op == Op::Load) {
        bool hit = false;
        for (const Entry& e : mem)
          if (e.base == probe.base && e.idx == probe.idx &&
              e.key == probe.key && e.scale == probe.scale &&
              e.type == probe.type) {
            replace(id, e.value);
            hit = true;
            break;
          }
        if (hit) continue;  // removed
        Entry e = probe;
        e.value = id;
        mem.push_back(e);
      } else {
        size_t k = 0;
        for (const Entry& e : mem)
          if (!may_alias(e, in.a, idx, in.b, in.type)) mem[k++] = e;
        mem.resize(k);
        Entry e = probe;
        e.value = in.c;
        mem.push_back(e);
      }
    }
    insts[w++] = id;
  }
  insts.resize(w);
  // Bound the work that a long chain of blocks carries along.
  constexpr size_t kMaxCarried = 64;
  if (mem.size() > kMaxCarried)
    mem.erase(mem.begin(), mem.end() - (ptrdiff_t)kMaxCarried);
  mem_out_[b] = std::move(mem);
}

void Opt::dce() {
  // A branch argument is live only when its block parameter is: a value
  // that only flows around a loop into parameters nothing reads is dead,
  // and so are those parameters. Entry parameters are the signature.
  const std::vector<uint32_t> order = rpo(fn_);
  const size_t nb = fn_.blocks.size();
  std::vector<uint8_t> live(fn_.insts.size(), 0);
  // Per parameter: its block and index; per block: the edges into it.
  std::vector<std::pair<uint32_t, uint32_t>> param_at(fn_.insts.size(),
                                                      {kNone, 0});
  for (uint32_t b = 1; b < nb; ++b)
    for (uint32_t i = 0; i < fn_.blocks[b].params.size(); ++i)
      param_at[fn_.blocks[b].params[i]] = {b, i};
  std::vector<std::vector<std::pair<uint32_t, int>>> in_edges(nb);
  for (uint32_t b : order) {
    const uint32_t t = fn_.blocks[b].insts.back();
    Function::Edge e[2];
    const int ns = fn_.succs(fn_.insts[t], e);
    for (int k = 0; k < ns; ++k) in_edges[e[k].block].push_back({t, k});
  }
  std::vector<uint32_t> work;
  const auto mark = [&](uint32_t u) {
    if (!live[u]) {
      live[u] = 1;
      work.push_back(u);
    }
  };
  for (uint32_t b : order)
    for (uint32_t id : fn_.blocks[b].insts) {
      const Op op = fn_.insts[id].op;
      if (op == Op::Store || op == Op::Call || is_terminator(op)) mark(id);
      // A TrapIf whose condition is the constant 0 never exits.
      if (op == Op::TrapIf) {
        const uint32_t c = fn_.insts[id].a;
        if (!(fn_.insts[c].op == Op::ConstI32 && fn_.insts[c].a == 0)) mark(id);
      }
    }
  while (!work.empty()) {
    const uint32_t id = work.back();
    work.pop_back();
    const Inst& in = fn_.insts[id];
    if (in.op == Op::Br || in.op == Op::BrCond) {
      if (in.op == Op::BrCond) mark(in.a);
      continue;
    }
    if (in.op == Op::Param) {
      const auto pa = param_at[id];
      if (pa.first == kNone) continue;  // an entry parameter
      for (const auto& te : in_edges[pa.first]) {
        uint32_t n = 0;
        const uint32_t* a =
            fn_.edge_args_mut(fn_.insts[te.first], te.second, &n);
        mark(a[pa.second]);
      }
      continue;
    }
    for_each_operand(fn_, in, mark);
  }
  for (uint32_t b : order) {
    std::vector<uint32_t>& insts = fn_.blocks[b].insts;
    size_t w = 0;
    for (uint32_t id : insts)
      if (live[id]) insts[w++] = id;
    insts.resize(w);
  }
  // Drop the dead parameters and their arguments. The argument lists only
  // shrink, so each one is compacted where it lies.
  std::vector<std::vector<uint8_t>> keep(nb);
  bool any = false;
  for (uint32_t b = 1; b < nb; ++b) {
    const std::vector<uint32_t>& ps = fn_.blocks[b].params;
    keep[b].resize(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) {
      keep[b][i] = live[ps[i]];
      any |= !live[ps[i]];
    }
  }
  if (!any) return;
  for (uint32_t b = 0; b < nb; ++b) {
    if (fn_.blocks[b].insts.empty()) continue;
    Inst& t = fn_.insts[fn_.blocks[b].insts.back()];
    if (t.op == Op::Br) {
      if (t.a == 0) continue;
      uint32_t w = 0;
      for (uint32_t i = 0; i < t.c; ++i)
        if (keep[t.a][i]) fn_.extra[t.b + w++] = fn_.extra[t.b + i];
      t.c = w;
    } else if (t.op == Op::BrCond) {
      uint32_t r = t.b, w = t.b;
      for (int k = 0; k < 2; ++k) {
        const uint32_t tb = fn_.extra[r], n = fn_.extra[r + 1];
        const uint32_t at = w;
        fn_.extra[w] = tb;
        w += 2;
        uint32_t m = 0;
        for (uint32_t i = 0; i < n; ++i)
          if (tb == 0 || keep[tb][i]) fn_.extra[w + m++] = fn_.extra[r + 2 + i];
        fn_.extra[at + 1] = m;
        w += m;
        r += 2 + n;
      }
    }
  }
  for (uint32_t b = 1; b < nb; ++b) {
    std::vector<uint32_t>& ps = fn_.blocks[b].params;
    size_t w = 0;
    for (size_t i = 0; i < ps.size(); ++i)
      if (keep[b][i]) {
        fn_.insts[ps[i]].b = (uint32_t)w;  // a Param records its index
        ps[w++] = ps[i];
      }
    ps.resize(w);
  }
}

void Opt::run() {
  const size_t n0 = fn_.insts.size();
  repl_.assign(n0, kNone);
  escapes_.assign(n0, 0);
  // Allocas whose address is used other than as a load/store base escape.
  for (const BlockData& bd : fn_.blocks)
    for (uint32_t id : bd.insts) {
      const Inst& in = fn_.insts[id];
      for_each_operand(fn_, in, [&](uint32_t u) {
        if (fn_.insts[u].op != Op::Alloca) return;
        const bool as_base = (in.op == Op::Load || in.op == Op::Store) &&
                             in.a == u && !((in.aux2 & 1) && in.b == u) &&
                             !(in.op == Op::Store && in.c == u);
        if (!as_base) escapes_[u] = 1;
      });
    }
  params();

  // Walk the dominator tree: rewrite operands, simplify, number values.
  const std::vector<uint32_t> order = rpo(fn_);
  const std::vector<uint32_t> idom = dominators(fn_, order);
  std::vector<std::vector<uint32_t>> kids(fn_.blocks.size());
  for (uint32_t b : order)
    if (b != 0 && idom[b] != kNone) kids[idom[b]].push_back(b);
  mem_out_.assign(fn_.blocks.size(), {});
  n_in_.assign(fn_.blocks.size(), 0);
  for (uint32_t b : order) {
    Function::Edge e[2];
    const int ns = fn_.succs(fn_.insts[fn_.blocks[b].insts.back()], e);
    for (int k = 0; k < ns; ++k) ++n_in_[e[k].block];
  }
  struct Frame {
    uint32_t b;
    size_t undo_mark;
    size_t next_kid;
  };
  std::vector<Frame> st;
  st.push_back({0, 0, 0});
  bool entered = false;
  while (!st.empty()) {
    Frame& f = st.back();
    if (!entered) {
      f.undo_mark = undo_.size();
      std::vector<uint32_t>& insts = fn_.blocks[f.b].insts;
      size_t w = 0;
      for (uint32_t id : insts) {
        for_each_operand_mut(fn_, fn_.insts[id],
                             [&](uint32_t& u) { u = R(u); });
        if (simplify(id)) continue;
        const Inst& in = fn_.insts[id];  // simplify may grow fn_.insts
        if (is_pure(in.op)) {
          Key k{(uint8_t)in.op,
                (uint8_t)in.type,
                in.aux,
                in.aux2,
                in.a,
                in.b,
                in.c};
          if (commutative(in.op, in.type) && k.a > k.b) std::swap(k.a, k.b);
          auto it = table_.find(k);
          if (it != table_.end()) {
            replace(id, it->second);
            continue;
          }
          table_.emplace(k, id);
          undo_.push_back(k);
        }
        insts[w++] = id;
      }
      insts.resize(w);
      forward_block(f.b, f.b == 0 ? kNone : idom[f.b]);
      entered = true;
    }
    if (f.next_kid < kids[f.b].size()) {
      const uint32_t k = kids[f.b][f.next_kid++];
      st.push_back({k, 0, 0});
      entered = false;
      continue;
    }
    while (undo_.size() > f.undo_mark) {
      table_.erase(undo_.back());
      undo_.pop_back();
    }
    mem_out_[f.b].clear();
    mem_out_[f.b].shrink_to_fit();
    st.pop_back();
  }
  // New constants go at the top of the entry block.
  if (!new_consts_.empty()) {
    std::vector<uint32_t>& e = fn_.blocks[0].insts;
    e.insert(e.begin(), new_consts_.begin(), new_consts_.end());
  }
  // Resolve operands everywhere once more (forwarded loads, late repls).
  for (uint32_t b : rpo(fn_))
    for (uint32_t id : fn_.blocks[b].insts)
      for_each_operand_mut(fn_, fn_.insts[id], [&](uint32_t& u) { u = R(u); });
  dce();
}

}  // namespace

void optimize(Function& fn) {
  Opt o(fn);
  o.run();
}

}  // namespace microjit
