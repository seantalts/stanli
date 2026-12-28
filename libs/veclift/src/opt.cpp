// The micro-optimizer: block-parameter simplification, constant folding
// and IEEE-exact identities, value numbering over the dominator tree,
// local store-to-load forwarding, branch folding and dead code removal.
// Also close_loops, which compile() runs on its copy before register
// allocation.
//
// Every rewrite keeps the exact result bits (NaN payloads aside, which the
// IR leaves unspecified). In particular x + 0.0 is not x (-0.0 + 0.0 is
// +0.0) and x * 0.0 is not 0.0 (NaN, infinities, signed zeros).
#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <unordered_map>

#include "veclift/codegen.hpp"
#include "veclift/semantics.hpp"
#include "regalloc.hpp"

namespace veclift {
namespace {

// optimize()'s promote_budget when it is not given: about half the
// registers of a class on a target with 25 or more.
constexpr int kPromoteBudget = 12;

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

static bool is_nomem_call(const Inst& in) {
  return in.op == Op::Call && (in.aux2 & kCallNoMem) != 0;
}
struct CallKey {
  uint64_t fn_ptr;
  uint32_t sig;
  uint8_t type;
  std::vector<uint32_t> args;
  bool operator==(const CallKey& o) const {
    return fn_ptr == o.fn_ptr && sig == o.sig && type == o.type &&
           args == o.args;
  }
};
struct CallKeyHash {
  size_t operator()(const CallKey& k) const {
    uint64_t h = k.fn_ptr * 0x9E3779B97F4A7C15ull ^
                 ((uint64_t)k.sig | ((uint64_t)k.type << 32));
    for (uint32_t a : k.args) h = h * 0x9E3779B97F4A7C15ull ^ a;
    return (size_t)(h ^ (h >> 29));
  }
};

bool commutative(Op op) {
  switch (op) {
    case Op::Add:
    case Op::Mul:
    case Op::And:
    case Op::Or:
    case Op::Xor:
      return true;
    default:
      return false;
  }
}

class Opt {
 public:
  Opt(Function& f, const OptOptions& o) : fn_(f), oo_(o) {}
  void run();
  void exits();

 private:
  Function& fn_;
  OptOptions oo_;
  std::vector<uint32_t> repl_;
  std::vector<uint32_t> new_consts_;
  std::unordered_map<Key, uint32_t, KeyHash> table_;
  std::vector<Key> undo_;
  std::vector<uint8_t> escapes_;
  // A known memory word: what a load at (base, idx, key, scale, type) gives.
  // alias: the access's alias class; readonly: no store or call changes it.
  struct MemEntry {
    uint32_t base;
    bool idx;
    uint32_t key;  // displacement or index value
    uint8_t scale;
    uint8_t size;  // access width in bytes (1, 2, 4, 8, or 8 * lanes)
    Type type;
    uint32_t value;
    uint8_t alias = 0;
    bool readonly = false;
    bool stored = false;  // known from a store, not a load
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
  uint32_t vector_from_words(const std::vector<MemEntry>& mem,
                             const MemEntry& load, uint32_t b);
  void dce();
  void gvn(const std::vector<uint32_t>* fwd_only = nullptr);
  void resolve();
  // Loop-invariant loads and scalar promotion (LICM); see loops().
  struct Loop {
    uint32_t head;
    uint32_t parent = kNone;       // the enclosing loop
    std::vector<uint32_t> blocks;  // all of them, inner loops' included
  };
  bool loops();
  bool find_loops(std::vector<Loop>& ls, std::vector<uint32_t>& idom);
  struct LicmCand {
    uint32_t base, disp;
    Type type;
    uint8_t bits;
    bool movable = false, movable_st = false, hot = false, stored = false,
         bad = false;
    double score = 0;
  };
  bool loop_licm(uint32_t li);
  uint32_t licm_ensure_preheader(
      uint32_t li, uint32_t h,
      const std::vector<std::pair<uint32_t, int>>& out_edges, uint32_t& P);
  void licm_topo_order(uint32_t li, uint32_t h, std::vector<uint32_t>& topo,
                       std::vector<std::pair<uint32_t, uint32_t>>& back);
  bool licm_hoist(uint32_t li, uint32_t h,
                  const std::vector<std::pair<uint32_t, int>>& out_edges,
                  uint32_t& P, const std::vector<uint32_t>& topo,
                  const std::vector<uint32_t>& stores, bool any_call);
  std::vector<LicmCand> licm_promote_cands(
      uint32_t li, const std::vector<uint32_t>& mems,
      const std::vector<uint8_t>& gather_aliases, bool any_call);
  bool licm_can_promote_cfg(
      uint32_t li, uint32_t h, const std::vector<uint32_t>& topo,
      const std::vector<std::pair<uint32_t, uint32_t>>& back) const;
  void licm_sync_exits(uint32_t li, uint32_t b, const std::vector<LicmCand>& xs,
                       const std::vector<uint32_t>& vals,
                       const std::vector<uint8_t>& synced);
  bool licm_promote(uint32_t li, uint32_t h,
                    const std::vector<std::pair<uint32_t, int>>& out_edges,
                    uint32_t& P, const std::vector<uint32_t>& topo,
                    const std::vector<std::pair<uint32_t, uint32_t>>& back,
                    const std::vector<uint32_t>& mems,
                    const std::vector<uint8_t>& gather_aliases, bool any_call);
  struct MemIndex;
  void index_mems(const std::vector<uint32_t>& ids, MemIndex& ix) const;
  template <class Skip>
  bool aliases_any(const MemIndex& ix, const Inst& probe, Skip skip) const;
  bool private_alloca(uint32_t v) const {
    return fn_.insts[v].op == Op::Alloca && !escapes_[v];
  }
  // Whether two accesses may touch a common byte: (base, idx, key, size,
  // alias) each; the rule that forwarding, dead stores and LICM share.
  bool may_alias(uint32_t base1, bool idx1, uint32_t key1, int sz1,
                 uint8_t alias1, uint32_t base2, bool idx2, uint32_t key2,
                 int sz2, uint8_t alias2) const;
  int mem_size(Op op, Type t) const {
    if (op == Op::Load8Z || op == Op::Store8) return 1;
    if (op == Op::Load16Z || op == Op::Store16) return 2;
    return t == Type::I32 ? 4 : is_vector(t) ? 8 * fn_.lanes : 8;
  }
  uint32_t new_inst(const Inst& in, uint32_t block);
  void append_edge_args(uint32_t term, uint32_t target,
                        const std::vector<uint32_t>& add);
  uint32_t split_edge(uint32_t from, int which);
  bool in_loop(uint32_t b, uint32_t loop) const;
  // loops(): per block its innermost loop and incoming edges; per value
  // the block that defines it.
  std::vector<Loop>* loops_ = nullptr;
  std::vector<uint32_t> loop_of_, def_blk_;
  std::vector<std::vector<std::pair<uint32_t, int>>> in_edges_;
  // Per value: scratch marks for loop_licm, all 0 between loops.
  std::vector<uint8_t> mark_;
  // The preheaders that loop_licm added code to.
  std::vector<uint32_t> preheaders_;
};

// Block parameters whose incoming arguments are all one value v (or the
// parameter itself) become v.
void Opt::params() {
  const std::vector<uint32_t> order = rpo(fn_);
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
  if (commutative(in.op) && is_c(in.a) && !is_c(in.b)) std::swap(in.a, in.b);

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
        } else if (in.op == Op::Div) {
          const uint64_t frac = k & 0x000FFFFFFFFFFFFFull;
          const uint64_t exp = (k >> 52) & 0x7FFull;
          if (k == 0x3FE0000000000000ull) {  // x / 0.5 -> x + x
            in.op = Op::Add;
            in.b = in.a;
          } else if (frac == 0 && exp >= 1 && exp <= 2045) {
            // Exact normal ±2^e -> mul by exact normal ±2^-e (skip 2^1023,
            // whose reciprocal is subnormal). new_const grows fn_.insts.
            const uint64_t recip = (k & nzero) | ((2046ull - exp) << 52);
            const uint32_t rc = new_const(Type::F64, recip);
            Inst& in2 = fn_.insts[id];
            in2.op = Op::Mul;
            in2.b = rc;
          }
        }
      }
      if (t == Type::F64 || t == Type::F64V) {
        Inst& f = fn_.insts[id];
        if (f.op == Op::Add) {
          if (fn_.insts[f.b].op == Op::Neg) {
            f.op = Op::Sub;
            f.b = R(fn_.insts[f.b].a);
          } else if (fn_.insts[f.a].op == Op::Neg) {
            f.op = Op::Sub;
            const uint32_t x = R(fn_.insts[f.a].a);
            f.a = f.b;
            f.b = x;
          }
        } else if (f.op == Op::Sub && fn_.insts[f.b].op == Op::Neg) {
          f.op = Op::Add;
          f.b = R(fn_.insts[f.b].a);
        } else if ((f.op == Op::Mul || f.op == Op::Div) &&
                   fn_.insts[f.a].op == Op::Neg &&
                   fn_.insts[f.b].op == Op::Neg) {
          f.a = R(fn_.insts[f.a].a);
          f.b = R(fn_.insts[f.b].a);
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
    case Op::Load8Z:
    case Op::Load16Z:
    case Op::Store:
    case Op::Store8:
    case Op::Store16: {
      // [p + c1] + c2 -> [p + (c1 + c2)];  [p + q] -> [p + q << 0];
      // [p + (i << s)] -> [p + i << s].
      if (in.aux2 & kMemIndexed) return false;
      const Inst& base = fn_.insts[in.a];
      if (base.op != Op::Add || base.type != Type::I64) return false;
      const auto same_block = [&](uint32_t x, uint32_t y) {
        return x < def_blk_.size() && y < def_blk_.size() &&
               def_blk_[x] != kNone && def_blk_[x] == def_blk_[y];
      };
      if (is_c(base.b)) {
        // Wrapping sum (the IR's add wraps), then a range check.
        const int64_t d = (int64_t)((uint64_t)(int64_t)(int32_t)in.b +
                                    fn_.const_bits(base.b));
        if (d >= INT32_MIN && d <= INT32_MAX) {
          if (!same_block(base.a, in.a)) in.aux2 &= (uint8_t)~kMemMovable;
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
      if (!same_block(base.a, in.a) || !same_block(idx, in.a))
        in.aux2 &= (uint8_t)~kMemMovable;
      in.aux2 |= kMemIndexed;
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

bool Opt::may_alias(uint32_t base1, bool idx1, uint32_t key1, int sz1,
                    uint8_t alias1, uint32_t base2, bool idx2, uint32_t key2,
                    int sz2, uint8_t alias2) const {
  // Different nonzero alias classes never overlap (the builder's promise).
  if (alias1 != 0 && alias2 != 0 && alias1 != alias2) return false;
  if (base1 != base2) {
    // A pointer that is not a private alloca cannot point into one.
    return !(private_alloca(base1) || private_alloca(base2));
  }
  if (idx1 || idx2) return true;
  const int64_t a0 = (int32_t)key1, a1 = a0 + sz1;
  const int64_t b0 = (int32_t)key2, b1 = b0 + sz2;
  return a0 < b1 && b0 < a1;
}

// For a vector load of f64 lanes at a fixed displacement whose every lane
// mem holds as an f64 word from a store: appends to fn_.insts a splat of lane 0
// and an insert of each other lane, and returns the last (the ids are
// consecutive). kNone otherwise.
uint32_t Opt::vector_from_words(const std::vector<MemEntry>& mem,
                                const MemEntry& load, uint32_t b) {
  if (load.type != Type::F64V || load.idx || fn_.lanes > 8) return kNone;
  uint32_t lane[8];
  for (int l = 0; l < fn_.lanes; ++l) {
    const int64_t at = (int64_t)(int32_t)load.key + 8 * (int64_t)l;
    lane[l] = kNone;
    for (const MemEntry& e : mem)
      if (e.base == load.base && !e.idx && e.type == Type::F64 && e.stored &&
          (int64_t)(int32_t)e.key == at)
        lane[l] = e.value;
    if (lane[l] == kNone) return kNone;
  }
  Inst in;
  in.op = Op::Vsplat;
  in.type = Type::F64V;
  in.a = lane[0];
  uint32_t v = new_inst(in, b);
  for (int l = 1; l < fn_.lanes; ++l) {
    Inst ins;
    ins.op = Op::Vinsert;
    ins.type = Type::F64V;
    ins.a = v;
    ins.b = lane[l];
    ins.aux = (uint8_t)l;
    v = new_inst(ins, b);
  }
  return v;
}

// Store-to-load forwarding, load reuse and dead stores within b. A block
// with one incoming edge starts from what its predecessor (then its
// immediate dominator) knew at its end.
// - A load of a word that memory is known to hold becomes that value; a
//   readonly word stays known across every store and call.
// - A vector load whose lanes were stored as f64 words becomes a splat and
//   lane inserts of the stored values. A wide load from narrower stores
//   cannot take its data from the store buffer and waits until they reach
//   the cache. (Words known only from loads stay a vector load.)
// - A store of the value that memory already holds is dropped.
// - A store that a later store in b overwrites (same address and type),
//   with nothing between them that may read the word (a load that may
//   alias it, a call that may read memory, a TrapIf exit), is dropped.
void Opt::forward_block(uint32_t b, uint32_t idom) {
  using Entry = MemEntry;
  std::vector<Entry> mem;
  if (b != 0 && n_in_[b] == 1 && idom != kNone) mem = mem_out_[idom];
  const auto alias_e = [&](const Entry& e, const Entry& p) {
    return may_alias(e.base, e.idx, e.key, e.size, e.alias, p.base, p.idx,
                     p.key, p.size, p.alias);
  };
  const auto same_word = [](const Entry& e, const Entry& p) {
    return e.base == p.base && e.idx == p.idx && e.key == p.key &&
           e.scale == p.scale && e.size == p.size && e.type == p.type;
  };
  // Stores that nothing has read since: (entry, inst id).
  std::vector<std::pair<Entry, uint32_t>> pending;
  std::vector<uint32_t> dead;
  const auto keep_private = [&](auto& v, auto base_of) {
    size_t k = 0;
    for (auto& e : v)
      if (private_alloca(base_of(e))) v[k++] = e;
    v.resize(k);
  };
  std::vector<uint32_t> out;
  out.reserve(fn_.blocks[b].insts.size());
  for (const uint32_t id : fn_.blocks[b].insts) {
    const Inst& in = fn_.insts[id];
    if (in.op == Op::Call) {
      if (!(in.aux2 & kCallNoMem)) {
        size_t k = 0;
        for (const Entry& e : mem)
          if (e.readonly || private_alloca(e.base)) mem[k++] = e;
        mem.resize(k);
        keep_private(pending, [](const auto& pe) { return pe.first.base; });
      }
    } else if (in.op == Op::TrapIf) {
      // The exit may hand memory to the caller: every store so far counts.
      keep_private(pending, [](const auto& pe) { return pe.first.base; });
    } else if (in.op == Op::Vgather) {
      // A non-readonly gather may read any offset within its alias class:
      // pending stores that could alias it cannot be dead-store eliminated.
      const MemTag tag = mem_tag(in);
      if (!tag.readonly) {
        size_t k = 0;
        for (auto& pe : pending) {
          const bool may_alias = tag.alias == 0 || pe.first.alias == 0 ||
                                 tag.alias == pe.first.alias;
          if (!may_alias) pending[k++] = pe;
        }
        pending.resize(k);
      }
    } else if (is_mem_op(in.op)) {
      const MemTag tag = mem_tag(in);
      Entry probe{in.a,
                  is_indexed(in),
                  in.b,
                  in.aux,
                  (uint8_t)mem_size(in.op, in.type),
                  in.type,
                  kNone,
                  tag.alias,
                  tag.readonly};
      if (is_load(in.op)) {
        bool hit = false;
        // Narrow stores carry unmasked i32 values; do not forward them to
        // zero-extending loads (a prior Load8Z/Load16Z entry is masked).
        for (const Entry& e : mem)
          if (same_word(e, probe) && !(e.stored && probe.size < 4)) {
            replace(id, e.value);
            hit = true;
            break;
          }
        if (hit) continue;  // removed
        const uint32_t built = vector_from_words(mem, probe, b);
        if (built != kNone) {
          replace(id, built);
          for (int l = fn_.lanes - 1; l >= 0; --l)
            out.push_back(built - (uint32_t)l);
          probe.value = built;
          mem.push_back(probe);
          continue;
        }
        // A readonly word is not one that any store writes.
        if (!tag.readonly) {
          size_t k = 0;
          for (auto& pe : pending)
            if (!alias_e(pe.first, probe)) pending[k++] = pe;
          pending.resize(k);
        }
        probe.value = id;
        mem.push_back(probe);
      } else {
        bool same = false;
        for (const Entry& e : mem)
          if (same_word(e, probe) && e.value == in.c) same = true;
        if (same) continue;  // memory holds the value already
        for (size_t k = 0; k < pending.size(); ++k)
          if (same_word(pending[k].first, probe)) {
            dead.push_back(pending[k].second);
            pending.erase(pending.begin() + (ptrdiff_t)k);
            break;
          }
        size_t k = 0;
        for (const Entry& e : mem)
          if (e.readonly || !alias_e(e, probe)) mem[k++] = e;
        mem.resize(k);
        probe.value = in.c;
        probe.stored = true;
        mem.push_back(probe);
        pending.push_back({probe, id});
      }
    }
    out.push_back(id);
  }
  std::vector<uint32_t>& insts = fn_.blocks[b].insts;
  insts = std::move(out);
  if (!dead.empty()) {
    std::sort(dead.begin(), dead.end());
    size_t k = 0;
    for (uint32_t id : insts)
      if (!std::binary_search(dead.begin(), dead.end(), id)) insts[k++] = id;
    insts.resize(k);
  }
  // Bound the work that a long chain of blocks carries along.
  constexpr size_t kMaxCarried = 64;
  if (mem.size() > kMaxCarried)
    mem.erase(mem.begin(), mem.end() - (ptrdiff_t)kMaxCarried);
  mem_out_[b] = std::move(mem);
}

// ---------------------------------------------------------------------------
// Loops: loop-invariant loads and scalar promotion
// ---------------------------------------------------------------------------

uint32_t Opt::new_inst(const Inst& in, uint32_t block) {
  const uint32_t id = (uint32_t)fn_.insts.size();
  fn_.insts.push_back(in);
  repl_.push_back(kNone);
  escapes_.push_back(0);
  def_blk_.push_back(block);
  return id;
}

// Appends `add` to the arguments of every edge of terminator `term` that
// goes to `target`. The record is rewritten at the end of extra.
void Opt::append_edge_args(uint32_t term, uint32_t target,
                           const std::vector<uint32_t>& add) {
  Function::Edge e[2];
  const int ns = fn_.succs(fn_.insts[term], e);
  std::vector<uint32_t> rec;
  for (int k = 0; k < ns; ++k) {
    std::vector<uint32_t> args(e[k].args, e[k].args + e[k].n);
    if (e[k].block == target) args.insert(args.end(), add.begin(), add.end());
    if (fn_.insts[term].op == Op::BrCond) {
      rec.push_back(e[k].block);
      rec.push_back((uint32_t)args.size());
    }
    rec.insert(rec.end(), args.begin(), args.end());
  }
  Inst& t = fn_.insts[term];
  t.b = (uint32_t)fn_.extra.size();
  if (t.op == Op::Br) t.c = (uint32_t)rec.size();
  fn_.extra.insert(fn_.extra.end(), rec.begin(), rec.end());
}

// Puts a new block s on edge `which` of from's terminator: the edge goes to
// s with no arguments, and s branches on with the edge's old arguments.
uint32_t Opt::split_edge(uint32_t from, int which) {
  const uint32_t term = fn_.blocks[from].insts.back();
  Function::Edge e[2];
  const int ns = fn_.succs(fn_.insts[term], e);
  const uint32_t t = e[which].block;
  // Copies: the edges' arguments point into extra, which grows below.
  std::vector<uint32_t> eargs[2];
  for (int k = 0; k < ns; ++k) eargs[k].assign(e[k].args, e[k].args + e[k].n);
  const std::vector<uint32_t>& args = eargs[which];
  const uint32_t s = (uint32_t)fn_.blocks.size();
  fn_.blocks.emplace_back();
  fn_.blocks[s].cold = fn_.blocks[t].cold;
  Inst br;
  br.op = Op::Br;
  br.a = t;
  br.b = (uint32_t)fn_.extra.size();
  br.c = (uint32_t)args.size();
  fn_.extra.insert(fn_.extra.end(), args.begin(), args.end());
  fn_.blocks[s].insts.push_back(new_inst(br, s));
  // Rewrite from's terminator with edge `which` going to s.
  std::vector<uint32_t> rec;
  for (int k = 0; k < ns; ++k) {
    const bool here = k == which;
    if (fn_.insts[term].op == Op::BrCond) {
      rec.push_back(here ? s : e[k].block);
      rec.push_back(here ? 0 : e[k].n);
    } else if (here) {
      continue;
    }
    if (!here) rec.insert(rec.end(), eargs[k].begin(), eargs[k].end());
  }
  Inst& ti = fn_.insts[term];
  if (ti.op == Op::Br) {
    ti.a = s;
    ti.b = (uint32_t)fn_.extra.size();
    ti.c = 0;
  } else {
    ti.b = (uint32_t)fn_.extra.size();
    fn_.extra.insert(fn_.extra.end(), rec.begin(), rec.end());
  }
  for (auto& pe : in_edges_[t])
    if (pe.first == from && pe.second == which) pe = {s, 0};
  in_edges_.push_back({{from, which}});
  return s;
}

bool Opt::in_loop(uint32_t b, uint32_t loop) const {
  uint32_t l = b < loop_of_.size() ? loop_of_[b] : kNone;
  while (l != kNone && l != loop) l = (*loops_)[l].parent;
  return l == loop;
}

// Finds the natural loops (inner ones first) and runs loop_licm on each.
// Returns whether any loop changed.
bool Opt::loops() {
  std::vector<Loop> ls;
  std::vector<uint32_t> idom;
  if (!find_loops(ls, idom)) return false;
  bool changed = false;
  for (uint32_t li = 0; li < (uint32_t)ls.size(); ++li)
    changed |= loop_licm(li);
  loops_ = nullptr;
  return changed;
}

// The natural loops (inner ones first) into ls, and loops_, loop_of_,
// in_edges_, def_blk_ and the immediate dominators. False when there is
// no loop.
bool Opt::find_loops(std::vector<Loop>& ls, std::vector<uint32_t>& idom) {
  const std::vector<uint32_t> order = rpo(fn_);
  const size_t nb = fn_.blocks.size();
  // A back edge goes to a block no later in reverse post-order: without
  // one, there is no loop and no need for dominators.
  std::vector<uint32_t> at(nb, kNone);
  for (size_t i = 0; i < order.size(); ++i) at[order[i]] = (uint32_t)i;
  in_edges_.assign(nb, {});
  bool any_retreat = false;
  for (uint32_t b : order) {
    Function::Edge e[2];
    const int ns = fn_.succs(fn_.insts[fn_.blocks[b].insts.back()], e);
    for (int k = 0; k < ns; ++k) {
      in_edges_[e[k].block].push_back({b, k});
      any_retreat |= at[e[k].block] <= at[b];
    }
  }
  if (!any_retreat) return false;
  idom = dominators(fn_, order);
  const DomOrder dom = dom_order(idom, order);
  bool any_back = false;
  for (uint32_t b : order)
    for (const auto& pe : in_edges_[b]) any_back |= dom.dominates(b, pe.first);
  if (!any_back) return false;
  def_blk_.assign(fn_.insts.size(), kNone);
  for (uint32_t b : order) {
    for (uint32_t p : fn_.blocks[b].params) def_blk_[p] = b;
    for (uint32_t id : fn_.blocks[b].insts) def_blk_[id] = b;
  }
  ls.clear();
  loops_ = &ls;
  loop_of_.assign(nb, kNone);
  // Headers from the last in reverse post-order: inner loops come first.
  for (size_t i = order.size(); i-- > 0;) {
    const uint32_t h = order[i];
    std::vector<uint32_t> work;
    for (const auto& pe : in_edges_[h])
      if (dom.dominates(h, pe.first)) work.push_back(pe.first);
    if (work.empty()) continue;
    const uint32_t li = (uint32_t)ls.size();
    ls.push_back(Loop{h, kNone, {h}});
    loop_of_[h] = li;
    while (!work.empty()) {
      const uint32_t u = work.back();
      work.pop_back();
      if (loop_of_[u] == kNone) {
        loop_of_[u] = li;
        ls[li].blocks.push_back(u);
        for (const auto& pe : in_edges_[u]) work.push_back(pe.first);
        continue;
      }
      uint32_t l = loop_of_[u];
      while (ls[l].parent != kNone) l = ls[l].parent;
      if (l == li) continue;
      // An inner loop: all of it is in this one; go on from its entries.
      ls[l].parent = li;
      ls[li].blocks.insert(ls[li].blocks.end(), ls[l].blocks.begin(),
                           ls[l].blocks.end());
      for (const auto& pe : in_edges_[ls[l].head])
        if (!dom.dominates(ls[l].head, pe.first)) work.push_back(pe.first);
    }
  }
  return true;
}

// Values that a loop defines and code after the loop reads leave it
// through parameters of its exit blocks (loop-closed SSA), where an exit
// block is entered by its one edge. A use that an exit block dominates
// reads the parameter. The register allocator gives each value one
// interval over the blocks in layout order, and an exit block is laid out
// after the loop's body: a header parameter that the exit reads would
// otherwise stay live through the whole body, so that the value for the
// next trip could not take its register and the back edge would copy it
// on every trip. The exit edge copies it once instead, or not at all when
// the parameter takes the same register.
void Opt::exits() {
  repl_.assign(fn_.insts.size(), kNone);
  escapes_.assign(fn_.insts.size(), 0);
  std::vector<Loop> ls;
  std::vector<uint32_t> idom;
  if (!find_loops(ls, idom)) return;
  // Phase 1 decides and makes the parameters; extra, which holds the
  // operands of branches and calls, changes only after it.
  struct Use {
    uint32_t id, from, to;
  };
  std::vector<Use> uses;
  std::unordered_map<uint64_t, uint32_t> param_of;  // (block, value)
  std::vector<std::vector<uint32_t>> args(fn_.blocks.size());
  std::vector<uint32_t> chain;
  for (uint32_t b : rpo(fn_))
    for (uint32_t id : fn_.blocks[b].insts) {
      // A copy: new parameters grow insts.
      const Inst in = fn_.insts[id];
      for_each_operand(fn_, in, [&](uint32_t v) {
        const uint32_t d = def_blk_[v];
        // Constants and allocas stay: they hold no register through the
        // loop (constants are built where used, and some operands must
        // be constants).
        if (d == kNone || d == b || is_c(v) || fn_.insts[v].op == Op::Alloca ||
            loop_of_[d] == kNone || in_loop(b, loop_of_[d]))
          return;
        // d dominates b. On the dominator tree path from d down to b,
        // each exit of a loop around the current definition takes over.
        chain.clear();
        for (uint32_t x = b; x != d; x = idom[x]) {
          if (x == 0 || idom[x] == kNone) return;
          chain.push_back(x);
        }
        uint32_t cur = v;
        for (size_t i = chain.size(); i-- > 0;) {
          const uint32_t x = chain[i];
          if (in_edges_[x].size() != 1) continue;
          const uint32_t u = in_edges_[x][0].first;
          bool leaves = false;
          for (uint32_t l = loop_of_[def_blk_[cur]]; l != kNone && !leaves;
               l = ls[l].parent)
            leaves = in_loop(u, l) && !in_loop(x, l);
          if (!leaves) continue;
          const uint64_t key = (uint64_t)x << 32 | cur;
          auto it = param_of.find(key);
          if (it == param_of.end()) {
            Inst pi;
            pi.op = Op::Param;
            pi.type = fn_.insts[cur].type;
            pi.a = x;
            pi.b = (uint32_t)fn_.blocks[x].params.size();
            const uint32_t p = new_inst(pi, x);
            fn_.blocks[x].params.push_back(p);
            args[x].push_back(cur);
            it = param_of.emplace(key, p).first;
          }
          cur = it->second;
        }
        if (cur != v) uses.push_back({id, v, cur});
      });
    }
  // Calls and branches may share their operand records in extra, so each
  // instruction that changes first gets a record of its own.
  std::vector<char> owns(fn_.insts.size(), 0);
  for (const Use& u : uses) {
    Inst& in = fn_.insts[u.id];
    if (!owns[u.id]) {
      owns[u.id] = 1;
      if (in.op == Op::Call) {
        const uint32_t at = in.a, n = 2 + in.b;
        in.a = (uint32_t)fn_.extra.size();
        for (uint32_t i = 0; i < n; ++i) fn_.extra.push_back(fn_.extra[at + i]);
      } else if (in.op == Op::Br || in.op == Op::BrCond) {
        append_edge_args(u.id, kNone, {});
      }
    }
    for_each_operand_mut(fn_, fn_.insts[u.id], [&](uint32_t& w) {
      if (w == u.from) w = u.to;
    });
  }
  for (uint32_t x = 0; x < (uint32_t)args.size(); ++x)
    if (!args[x].empty())
      append_edge_args(fn_.blocks[in_edges_[x][0].first].insts.back(), x,
                       args[x]);
  loops_ = nullptr;
}

// The accesses of a loop that memory may change (non-readonly loads and
// stores), by alias class and then by base, so that whether any of them
// may alias an access takes no scan over all of them (see aliases_any).
struct Opt::MemIndex {
  struct Base {
    std::vector<uint32_t> indexed;  // accesses with an index operand
    // The others, by displacement (sorted when built).
    std::vector<std::pair<int64_t, uint32_t>> at;
  };
  struct Class {
    size_t shared = 0;  // accesses whose base is not a private alloca
    std::unordered_map<uint32_t, Base> bases;
  };
  Class cls[kMaxAliasClass + 1];
  uint32_t used = 0;  // bit c: class c has an access
};

void Opt::index_mems(const std::vector<uint32_t>& ids, MemIndex& ix) const {
  for (uint32_t id : ids) {
    const Inst& in = fn_.insts[id];
    const uint8_t c = alias_class(in);
    MemIndex::Class& k = ix.cls[c];
    ix.used |= 1u << c;
    if (!private_alloca(in.a)) ++k.shared;
    MemIndex::Base& b = k.bases[in.a];
    if (is_indexed(in))
      b.indexed.push_back(id);
    else
      b.at.push_back({(int64_t)(int32_t)in.b, id});
  }
  for (MemIndex::Class& k : ix.cls)
    for (auto& b : k.bases) std::sort(b.second.at.begin(), b.second.at.end());
}

// Whether an access in ix other than those that skip(id) accepts may
// alias `probe` (a load or store): may_alias, class by class. Accesses
// with another base alias unless either base is a private alloca, and
// skip() never accepts one of those.
template <class Skip>
bool Opt::aliases_any(const MemIndex& ix, const Inst& probe, Skip skip) const {
  const uint8_t pc = alias_class(probe);
  const bool priv = private_alloca(probe.a);
  const int64_t p0 = (int32_t)probe.b, p1 = p0 + mem_size(probe.op, probe.type);
  const int64_t widest = mem_size(Op::Load, Type::F64V);
  for (uint32_t c = 0; c <= kMaxAliasClass; ++c) {
    if (!((ix.used >> c) & 1u) || (pc != 0 && c != 0 && c != pc)) continue;
    const MemIndex::Class& k = ix.cls[c];
    auto it = k.bases.find(probe.a);
    const MemIndex::Base* b = it == k.bases.end() ? nullptr : &it->second;
    const size_t same = b ? b->indexed.size() + b->at.size() : 0;
    if (!priv && k.shared > same) return true;  // another base
    if (!b) continue;
    for (uint32_t id : b->indexed)
      if (!skip(id)) return true;
    if (is_indexed(probe)) {
      for (const auto& a : b->at)
        if (!skip(a.second)) return true;
      continue;
    }
    for (auto a = std::lower_bound(b->at.begin(), b->at.end(),
                                   std::make_pair(p0 - widest, uint32_t(0)));
         a != b->at.end() && a->first < p1; ++a)
      if (a->first +
                  mem_size(fn_.insts[a->second].op, fn_.insts[a->second].type) >
              p0 &&
          !skip(a->second))
        return true;
  }
  return false;
}

// One loop L with preheader P (reused if L has a single outside Br entry,
// or lazily synthesized only when hoisting or promotion emits code into P):
// 1. Loop-invariant code moves to P, in one pass over L's blocks in an
//    order where each block follows those that reach it without a back
//    edge, so that a chain of invariant values moves together:
//    - loads that are movable, whose operands are defined outside L
//      (not values that move in this pass: the address may be readable
//      only where the code that computes it ran) and whose memory nothing
//      in L can change (a readonly load; else no call that may write
//      memory and no store that may alias it). When a value moves, every
//      access that reads it as a base or index stops being movable, so a
//      value that LICM moved earlier (for an inner loop, or in an earlier
//      optimize()) cannot justify moving such an access;
//    - pure ops (total, so they may run where L would not) outside cold
//      blocks whose operands are defined outside L, or move with them.
//      A constant moves only when code that moves reads it. So does an
//      integer op that is not a conversion or a division: an address or
//      index computed outside L would hold a general-purpose register
//      through the whole loop for an instruction that costs about as
//      much as the register.
// 2. Scalar promotion: a word X = [base + disp] of one type, with base defined
//    outside L, at least one movable access (so that P may load it and an exit
//    may store it) and one in a hot block, and with every other access in L
//    that may alias it readonly, lives in a header parameter: P loads it, L's
//    loads of it become the value, its stores update the value, and the value
//    is stored back at each exit of L, before each TrapIf and around each call
//    (calls must be in cold blocks), where memory may not hold it yet. Accesses
//    and calls in inner loops of L rule the word out (inner loops, done first,
//    have their own). Each word holds a register around the whole loop, so no
//    more than OptOptions::promote_budget words of each register class are
//    promoted: those that the most accesses read and write, counting an access
//    in a cold block 1/64.
// Returns whether L changed.
uint32_t Opt::licm_ensure_preheader(
    uint32_t li, uint32_t h,
    const std::vector<std::pair<uint32_t, int>>& out_edges, uint32_t& P) {
  if (P != kNone) return P;
  std::vector<Loop>& ls = *loops_;
  if (out_edges.size() == 1) {
    P = split_edge(out_edges[0].first, out_edges[0].second);
  } else {
    P = (uint32_t)fn_.blocks.size();
    fn_.blocks.emplace_back();
    fn_.blocks[P].cold = fn_.blocks[h].cold;
    std::vector<uint32_t> p_args;
    p_args.reserve(fn_.blocks[h].params.size());
    for (size_t i = 0; i < fn_.blocks[h].params.size(); ++i) {
      Inst pi;
      pi.op = Op::Param;
      pi.type = fn_.insts[fn_.blocks[h].params[i]].type;
      pi.a = P;
      pi.b = (uint32_t)i;
      const uint32_t id = new_inst(pi, P);
      fn_.blocks[P].params.push_back(id);
      p_args.push_back(id);
    }
    Inst br;
    br.op = Op::Br;
    br.a = h;
    br.b = (uint32_t)fn_.extra.size();
    br.c = (uint32_t)p_args.size();
    fn_.extra.insert(fn_.extra.end(), p_args.begin(), p_args.end());
    fn_.blocks[P].insts.push_back(new_inst(br, P));
    for (const auto& pe : out_edges) {
      Inst& ti = fn_.insts[fn_.blocks[pe.first].insts.back()];
      if (ti.op == Op::Br) {
        if (ti.a == h) ti.a = P;
      } else if (ti.op == Op::BrCond) {
        const uint32_t off = ti.b;
        const uint32_t tn = fn_.extra[off + 1];
        const uint32_t fn_n = fn_.extra[off + 3 + tn];
        if (fn_.extra[off] == h || fn_.extra[off + 2 + tn] == h) {
          const uint32_t len = 4 + tn + fn_n;
          const uint32_t copy = (uint32_t)fn_.extra.size();
          fn_.extra.reserve(copy + len);
          for (uint32_t k = 0; k < len; ++k)
            fn_.extra.push_back(fn_.extra[off + k]);
          if (fn_.extra[copy] == h) fn_.extra[copy] = P;
          if (fn_.extra[copy + 2 + tn] == h) fn_.extra[copy + 2 + tn] = P;
          ti.b = copy;
        }
      }
    }
    auto& hin = in_edges_[h];
    size_t w = 0;
    for (const auto& pe : hin)
      if (in_loop(pe.first, li)) hin[w++] = pe;
    hin.resize(w);
    hin.push_back({P, 0});
    in_edges_.push_back(out_edges);
  }
  // P belongs to every enclosing loop that contains all outside entries.
  uint32_t l = ls[li].parent;
  while (l != kNone) {
    bool all_in = true;
    for (const auto& pe : out_edges) all_in &= in_loop(pe.first, l);
    if (all_in) break;
    l = ls[l].parent;
  }
  loop_of_.push_back(l);
  for (; l != kNone; l = ls[l].parent) ls[l].blocks.push_back(P);
  mark_.resize(fn_.insts.size(), 0);
  return P;
}

void Opt::licm_topo_order(uint32_t li, uint32_t h, std::vector<uint32_t>& topo,
                          std::vector<std::pair<uint32_t, uint32_t>>& back) {
  std::unordered_map<uint32_t, uint8_t> state;  // 1 on the stack, 2 done
  std::vector<std::pair<uint32_t, int>> st{{h, 0}};
  state[h] = 1;
  while (!st.empty()) {
    auto& top = st.back();
    Function::Edge e[2];
    const int ns = fn_.succs(fn_.insts[fn_.blocks[top.first].insts.back()], e);
    if (top.second < ns) {
      const uint32_t t = e[top.second++].block;
      if (!in_loop(t, li)) continue;
      const uint8_t s = state[t];
      if (s == 1)
        back.push_back({top.first, t});
      else if (s == 0) {
        state[t] = 1;
        st.push_back({t, 0});
      }
      continue;
    }
    state[top.first] = 2;
    topo.push_back(top.first);
    st.pop_back();
  }
  std::reverse(topo.begin(), topo.end());
}

bool Opt::licm_hoist(uint32_t li, uint32_t h,
                     const std::vector<std::pair<uint32_t, int>>& out_edges,
                     uint32_t& P, const std::vector<uint32_t>& topo,
                     const std::vector<uint32_t>& stores, bool any_call) {
  std::vector<Loop>& ls = *loops_;
  const auto invariant = [&](uint32_t v) {
    return def_blk_[v] != kNone && !in_loop(def_blk_[v], li);
  };
  MemIndex st_ix;
  index_mems(stores, st_ix);
  // Candidates in order; marked (mark_) while they are considered.
  std::vector<uint32_t> cand;
  mark_.resize(fn_.insts.size(), 0);
  const auto inv = [&](uint32_t v) { return mark_[v] || invariant(v); };
  for (uint32_t b : topo)
    for (uint32_t id : fn_.blocks[b].insts) {
      const Inst& in = fn_.insts[id];
      bool ok;
      if (is_load(in.op)) {
        ok = (in.aux2 & kMemMovable) && invariant(in.a) &&
             (!is_indexed(in) || invariant(in.b)) &&
             ((in.aux2 & kMemReadonly) ||
              (!any_call &&
               !aliases_any(st_ix, in, [](uint32_t) { return false; })));
      } else if (in.op == Op::Vgather) {
        ok = (in.aux2 & kMemMovable) && invariant(in.a) && invariant(in.b) &&
             ((in.aux2 & kMemReadonly) || (!any_call && stores.empty()));
      } else if (fn_.is_const(id)) {
        ok = true;  // moves only with code that reads it (below)
      } else {
        // kCallNoMem may still throw, so never hoist calls out of loops.
        ok = is_pure(in.op) && !fn_.blocks[b].cold;
        for_each_operand(fn_, in, [&](uint32_t u) { ok = ok && inv(u); });
      }
      if (!ok) continue;
      mark_[id] = 1;
      cand.push_back(id);
    }
  // From the last: an integer op stays unless code that moves reads it.
  // mark_ becomes 2 for each value that such code reads.
  std::vector<uint8_t> keep(cand.size(), 0);
  for (size_t i = cand.size(); i-- > 0;) {
    const uint32_t id = cand[i];
    const Inst& in = fn_.insts[id];
    bool always = is_load(in.op) || in.op == Op::Vgather ||
                  (reg_class(in.type) == 1 && !fn_.is_const(id));
    switch (in.op) {
      case Op::Div:
      case Op::Sext:
      case Op::Zext:
      case Op::Narrow:
      case Op::F64ToI32:
      case Op::F64ToI64:
      case Op::Bitcast:
        always = true;
        break;
      default:
        break;
    }
    keep[i] = always || mark_[id] == 2;
    if (keep[i])
      for_each_operand(fn_, in, [&](uint32_t u) {
        if (mark_[u]) mark_[u] = 2;
      });
  }
  std::vector<uint32_t> moved;
  for (size_t i = 0; i < cand.size(); ++i) {
    mark_[cand[i]] = 0;
    if (!keep[i]) continue;
    moved.push_back(cand[i]);
    mark_[cand[i]] = 1;  // until removed from its block below
  }
  if (moved.empty()) return false;
  licm_ensure_preheader(li, h, out_edges, P);
  preheaders_.push_back(P);
  for (uint32_t b : ls[li].blocks) {
    std::vector<uint32_t>& insts = fn_.blocks[b].insts;
    size_t w = 0;
    for (uint32_t id : insts)
      if (!mark_[id]) insts[w++] = id;
    insts.resize(w);
  }
  std::vector<uint32_t>& pi = fn_.blocks[P].insts;
  pi.insert(pi.end() - 1, moved.begin(), moved.end());
  for (uint32_t id : moved) {
    def_blk_[id] = P;
    mark_[id] = 1;
  }
  // Clear kMemMovable on accesses reading moved base/index values.
  for (const BlockData& bd : fn_.blocks)
    for (uint32_t id : bd.insts) {
      Inst& in = fn_.insts[id];
      if ((is_mem_op(in.op) &&
           (mark_[in.a] || (is_indexed(in) && mark_[in.b]))) ||
          (in.op == Op::Vgather && (mark_[in.a] || mark_[in.b])))
        in.aux2 &= (uint8_t)~kMemMovable;
    }
  for (uint32_t id : moved) mark_[id] = 0;
  return true;
}

namespace {
uint64_t licm_word_key(uint32_t base, uint32_t disp) {
  return (uint64_t)base << 32 | disp;
}
}  // namespace

std::vector<Opt::LicmCand> Opt::licm_promote_cands(
    uint32_t li, const std::vector<uint32_t>& mems,
    const std::vector<uint8_t>& gather_aliases, bool any_call) {
  std::vector<Loop>& ls = *loops_;
  const auto addr_invariant = [&](uint32_t v) {
    return def_blk_[v] != kNone && !in_loop(def_blk_[v], li);
  };
  const auto exact = [](const Inst& in, const LicmCand& c) {
    return (in.op == Op::Load ? !(in.aux2 & kMemReadonly)
                              : in.op == Op::Store) &&
           !is_indexed(in) && in.a == c.base && in.b == c.disp &&
           in.type == c.type;
  };
  std::vector<LicmCand> cs;
  std::unordered_map<uint64_t, std::vector<uint32_t>> cs_at;
  for (uint32_t b : ls[li].blocks)
    for (uint32_t id : fn_.blocks[b].insts) {
      const Inst& in = fn_.insts[id];
      if (!((in.op == Op::Load && !(in.aux2 & kMemReadonly)) ||
            in.op == Op::Store) ||
          is_indexed(in) || !addr_invariant(in.a))
        continue;
      std::vector<uint32_t>& at = cs_at[licm_word_key(in.a, in.b)];
      size_t k = 0;
      while (k < at.size() && cs[at[k]].type != in.type) ++k;
      if (k == at.size()) {
        at.push_back((uint32_t)cs.size());
        cs.push_back(LicmCand{in.a, in.b, in.type,
                              (uint8_t)(alias_class(in) << kAliasShift)});
      }
      LicmCand& c = cs[at[k]];
      if (alias_class(in) != (c.bits >> kAliasShift)) c.bad = true;
      c.movable |= (in.aux2 & kMemMovable) != 0;
      c.movable_st |= in.op == Op::Store && (in.aux2 & kMemMovable) != 0;
      c.hot |= in.op == Op::Load && !fn_.blocks[b].cold;
      c.stored |= in.op == Op::Store;
      c.bad |= loop_of_[b] != li;
      c.score += fn_.blocks[b].cold ? 1.0 / 64 : 1.0;
    }
  MemIndex mem_ix;
  index_mems(mems, mem_ix);
  std::vector<uint32_t> ok;
  for (uint32_t k = 0; k < (uint32_t)cs.size(); ++k) {
    const LicmCand& c = cs[k];
    if (c.bad || !c.movable || (c.stored && !c.movable_st) || !c.hot ||
        !(c.stored || any_call))
      continue;
    Inst probe;
    probe.op = Op::Load;
    probe.type = c.type;
    probe.a = c.base;
    probe.b = c.disp;
    probe.aux2 = c.bits;
    const uint8_t c_alias = (uint8_t)(c.bits >> kAliasShift);
    bool gather_may_alias = false;
    for (uint8_t ga : gather_aliases) {
      if (ga == 0 || c_alias == 0 || ga == c_alias) {
        gather_may_alias = true;
        break;
      }
    }
    if (!gather_may_alias && !aliases_any(mem_ix, probe, [&](uint32_t m) {
          return exact(fn_.insts[m], c);
        }))
      ok.push_back(k);
  }
  std::vector<uint32_t> rank = ok;
  std::stable_sort(rank.begin(), rank.end(), [&](uint32_t a, uint32_t b) {
    return cs[a].score > cs[b].score;
  });
  int left[2] = {oo_.promote_budget[0], oo_.promote_budget[1]};
  std::vector<uint8_t> take(cs.size(), 0);
  for (uint32_t k : rank) {
    int& n = left[reg_class(cs[k].type)];
    if (n > 0) {
      --n;
      take[k] = 1;
    }
  }
  std::vector<LicmCand> xs;
  for (uint32_t k : ok)
    if (take[k]) xs.push_back(cs[k]);
  return xs;
}

bool Opt::licm_can_promote_cfg(
    uint32_t li, uint32_t h, const std::vector<uint32_t>& topo,
    const std::vector<std::pair<uint32_t, uint32_t>>& back) const {
  const std::vector<Loop>& ls = *loops_;
  if (topo.size() != ls[li].blocks.size()) return false;
  for (const auto& be : back) {
    if (be.second == h) continue;
    bool natural = false;
    for (uint32_t l = loop_of_[be.first]; l != kNone && l != li;
         l = ls[l].parent)
      natural |= ls[l].head == be.second;
    if (!natural) return false;
  }
  for (uint32_t b : topo)
    if (b != h)
      for (const auto& pe : in_edges_[b])
        if (!in_loop(pe.first, li)) return false;
  return true;
}

void Opt::licm_sync_exits(uint32_t li, uint32_t b,
                          const std::vector<LicmCand>& xs,
                          const std::vector<uint32_t>& vals,
                          const std::vector<uint8_t>& synced) {
  std::vector<Loop>& ls = *loops_;
  const size_t nx = xs.size();
  Function::Edge e[2];
  const int ns = fn_.succs(fn_.insts[fn_.blocks[b].insts.back()], e);
  uint32_t targets[2] = {kNone, kNone};
  for (int k = 0; k < ns; ++k) targets[k] = e[k].block;
  for (int k = 0; k < ns; ++k) {
    const uint32_t t = targets[k];
    if (in_loop(t, li)) continue;
    bool need = false;
    for (size_t x = 0; x < nx; ++x) need |= !synced[x];
    if (!need) continue;
    uint32_t at = t;
    if (in_edges_[t].size() != 1) {
      at = split_edge(b, k);
      uint32_t l = loop_of_[t];
      while (l != kNone && !in_loop(b, l)) l = ls[l].parent;
      loop_of_.push_back(l);
      for (; l != kNone; l = ls[l].parent) ls[l].blocks.push_back(at);
    }
    std::vector<uint32_t> sts;
    for (size_t x = 0; x < nx; ++x) {
      if (synced[x]) continue;
      Inst st;
      st.op = Op::Store;
      st.type = xs[x].type;
      st.aux2 = xs[x].bits;
      st.a = xs[x].base;
      st.b = xs[x].disp;
      st.c = vals[x];
      sts.push_back(new_inst(st, at));
    }
    std::vector<uint32_t>& ti = fn_.blocks[at].insts;
    ti.insert(ti.begin(), sts.begin(), sts.end());
  }
}

bool Opt::licm_promote(uint32_t li, uint32_t h,
                       const std::vector<std::pair<uint32_t, int>>& out_edges,
                       uint32_t& P, const std::vector<uint32_t>& topo,
                       const std::vector<std::pair<uint32_t, uint32_t>>& back,
                       const std::vector<uint32_t>& mems,
                       const std::vector<uint8_t>& gather_aliases,
                       bool any_call) {
  const auto exact = [](const Inst& in, const LicmCand& c) {
    return (in.op == Op::Load ? !(in.aux2 & kMemReadonly)
                              : in.op == Op::Store) &&
           !is_indexed(in) && in.a == c.base && in.b == c.disp &&
           in.type == c.type;
  };
  std::vector<LicmCand> xs =
      licm_promote_cands(li, mems, gather_aliases, any_call);
  if (xs.empty() || !licm_can_promote_cfg(li, h, topo, back)) return false;
  std::unordered_map<uint64_t, std::vector<uint32_t>> x_at;
  for (uint32_t x = 0; x < (uint32_t)xs.size(); ++x)
    x_at[licm_word_key(xs[x].base, xs[x].disp)].push_back(x);
  const size_t nx = xs.size();
  const auto is_back = [&](uint32_t from, uint32_t to) {
    for (const auto& be : back)
      if (be.first == from && be.second == to) return true;
    return false;
  };
  licm_ensure_preheader(li, h, out_edges, P);
  std::vector<uint32_t> hp(nx), init(nx);
  for (size_t x = 0; x < nx; ++x) {
    Inst pi;
    pi.op = Op::Param;
    pi.type = xs[x].type;
    pi.a = h;
    pi.b = (uint32_t)fn_.blocks[h].params.size();
    hp[x] = new_inst(pi, h);
    fn_.blocks[h].params.push_back(hp[x]);
    Inst ld;
    ld.op = Op::Load;
    ld.type = xs[x].type;
    ld.aux2 = (uint8_t)(xs[x].bits | kMemMovable);
    ld.a = xs[x].base;
    ld.b = xs[x].disp;
    init[x] = new_inst(ld, P);
    fn_.blocks[P].insts.insert(fn_.blocks[P].insts.end() - 1, init[x]);
  }
  append_edge_args(fn_.blocks[P].insts.back(), h, init);
  const auto mk_store = [&](size_t x, uint32_t v, uint32_t blk) {
    Inst st;
    st.op = Op::Store;
    st.type = xs[x].type;
    st.aux2 = xs[x].bits;
    st.a = xs[x].base;
    st.b = xs[x].disp;
    st.c = v;
    return new_inst(st, blk);
  };
  const auto mk_load = [&](size_t x, uint32_t blk) {
    Inst ld;
    ld.op = Op::Load;
    ld.type = xs[x].type;
    ld.aux2 = (uint8_t)(xs[x].bits | kMemMovable);
    ld.a = xs[x].base;
    ld.b = xs[x].disp;
    return new_inst(ld, blk);
  };
  struct State {
    std::vector<uint32_t> v;
    std::vector<uint8_t> synced;
  };
  std::unordered_map<uint32_t, State> out;
  for (uint32_t b : topo) {
    State cur;
    cur.v.resize(nx);
    cur.synced.assign(nx, 0);
    if (b == h) {
      for (size_t x = 0; x < nx; ++x) {
        cur.v[x] = hp[x];
        cur.synced[x] = !xs[x].stored;
      }
    } else {
      std::vector<std::pair<uint32_t, int>> fwd;
      std::vector<uint32_t> back_from;
      for (const auto& pe : in_edges_[b]) {
        if (is_back(pe.first, b))
          back_from.push_back(pe.first);
        else
          fwd.push_back(pe);
      }
      std::vector<uint32_t> added;
      for (size_t x = 0; x < nx; ++x) {
        const State& s0 = out.at(fwd[0].first);
        uint32_t v = s0.v[x];
        uint8_t sy = s0.synced[x];
        bool same = true;
        for (const auto& pe : fwd) {
          const State& s = out.at(pe.first);
          same &= s.v[x] == v;
          sy &= s.synced[x];
        }
        if (!same) {
          Inst pi;
          pi.op = Op::Param;
          pi.type = xs[x].type;
          pi.a = b;
          pi.b = (uint32_t)fn_.blocks[b].params.size();
          v = new_inst(pi, b);
          fn_.blocks[b].params.push_back(v);
          added.push_back((uint32_t)x);
        }
        cur.v[x] = v;
        cur.synced[x] = sy;
      }
      if (!added.empty()) {
        std::vector<uint32_t> done;
        for (const auto& pe : fwd) {
          if (std::find(done.begin(), done.end(), pe.first) != done.end())
            continue;
          done.push_back(pe.first);
          std::vector<uint32_t> a;
          for (uint32_t x : added) a.push_back(out.at(pe.first).v[x]);
          append_edge_args(fn_.blocks[pe.first].insts.back(), b, a);
        }
        for (uint32_t u : back_from) {
          if (std::find(done.begin(), done.end(), u) != done.end()) continue;
          done.push_back(u);
          std::vector<uint32_t> a;
          for (uint32_t x : added) a.push_back(cur.v[x]);
          append_edge_args(fn_.blocks[u].insts.back(), b, a);
        }
      }
    }
    std::vector<uint32_t> nw;
    const auto sync_all = [&]() {
      for (size_t x = 0; x < nx; ++x)
        if (!cur.synced[x]) {
          nw.push_back(mk_store(x, cur.v[x], b));
          cur.synced[x] = 1;
        }
    };
    for (uint32_t id : fn_.blocks[b].insts) {
      const Inst in = fn_.insts[id];
      size_t x = nx;
      if ((in.op == Op::Load || in.op == Op::Store) && !is_indexed(in)) {
        auto it = x_at.find(licm_word_key(in.a, in.b));
        if (it != x_at.end())
          for (uint32_t y : it->second)
            if (exact(in, xs[y])) x = y;
      }
      if (x < nx) {
        if (is_load(in.op)) {
          replace(id, cur.v[x]);
        } else {
          cur.v[x] = R(in.c);
          cur.synced[x] = 0;
        }
        continue;
      }
      if (in.op == Op::TrapIf) sync_all();
      if (in.op == Op::Call && !(in.aux2 & kCallNoMem)) {
        sync_all();
        nw.push_back(id);
        for (size_t y = 0; y < nx; ++y) {
          cur.v[y] = mk_load(y, b);
          nw.push_back(cur.v[y]);
        }
        continue;
      }
      nw.push_back(id);
    }
    fn_.blocks[b].insts = std::move(nw);
    licm_sync_exits(li, b, xs, cur.v, cur.synced);
    out[b] = std::move(cur);
  }
  for (const auto& pe : in_edges_[h]) {
    if (pe.first == P) continue;
    bool seen = false;
    for (const auto& q : in_edges_[h])
      if (&q < &pe && q.first == pe.first) seen = true;
    if (seen) continue;
    append_edge_args(fn_.blocks[pe.first].insts.back(), h, out.at(pe.first).v);
  }
  preheaders_.push_back(P);
  return true;
}

bool Opt::loop_licm(uint32_t li) {
  std::vector<Loop>& ls = *loops_;
  const uint32_t h = ls[li].head;
  std::vector<std::pair<uint32_t, int>> out_edges;
  for (const auto& pe : in_edges_[h])
    if (!in_loop(pe.first, li)) out_edges.push_back(pe);
  if (out_edges.empty()) return false;
  uint32_t P = kNone;
  if (out_edges.size() == 1 &&
      fn_.insts[fn_.blocks[out_edges[0].first].insts.back()].op == Op::Br)
    P = out_edges[0].first;
  bool any_call = false, hot_call = false, inner_call = false;
  std::vector<uint32_t> stores, mems;
  std::vector<uint8_t> gather_aliases;
  for (uint32_t b : ls[li].blocks)
    for (uint32_t id : fn_.blocks[b].insts) {
      const Inst& in = fn_.insts[id];
      if (in.op == Op::Call && !(in.aux2 & kCallNoMem)) {
        any_call = true;
        hot_call |= !fn_.blocks[b].cold;
        inner_call |= loop_of_[b] != li;
      } else if (is_store(in.op)) {
        stores.push_back(id);
      }
      if ((is_load(in.op) && !(in.aux2 & kMemReadonly)) || is_store(in.op))
        mems.push_back(id);
      if (in.op == Op::Vgather && !(in.aux2 & kMemReadonly))
        gather_aliases.push_back(alias_class(in));
    }
  for (uint32_t b : ls[li].blocks)
    for (uint32_t id : fn_.blocks[b].insts)
      for_each_operand_mut(fn_, fn_.insts[id], [&](uint32_t& u) { u = R(u); });

  std::vector<uint32_t> topo;
  std::vector<std::pair<uint32_t, uint32_t>> back;
  licm_topo_order(li, h, topo, back);

  bool changed = false;
  if (oo_.hoist)
    changed |= licm_hoist(li, h, out_edges, P, topo, stores, any_call);
  if (!oo_.promote || hot_call || inner_call) return changed;
  changed |= licm_promote(li, h, out_edges, P, topo, back, mems, gather_aliases,
                          any_call);
  return changed;
}

// Makes each block that no path reaches (order lists those that one does)
// an empty loop to itself, with no parameters. The passes see only
// reachable predecessors, so when one of them adds parameters to a block,
// it leaves the branches of dead blocks (some of which died when a
// constant branch folded) one argument per parameter short; verify checks
// those on every block. This also drops the dead blocks' calls and other
// code.
void empty_dead_blocks(Function& fn, const std::vector<uint32_t>& order) {
  std::vector<uint8_t> reached(fn.blocks.size(), 0);
  for (uint32_t b : order) reached[b] = 1;
  for (uint32_t b = 1; b < fn.blocks.size(); ++b) {
    if (reached[b]) continue;
    BlockData& bd = fn.blocks[b];
    bd.params.clear();
    if (bd.insts.empty()) continue;  // not a valid function; leave it
    const uint32_t t = bd.insts.back();
    Inst br;
    br.op = Op::Br;
    br.a = b;
    br.b = 0;
    br.c = 0;
    fn.insts[t] = br;
    bd.insts.assign(1, t);
  }
}

void Opt::dce() {
  // A branch argument is live only when its block parameter is: a value
  // that only flows around a loop into parameters nothing reads is dead,
  // and so are those parameters. Entry parameters are the signature.
  const std::vector<uint32_t> order = rpo(fn_);
  const size_t nb = fn_.blocks.size();
  empty_dead_blocks(fn_, order);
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
      // kCallNoMem may still throw, so treat all calls as DCE roots.
      if (is_store(op) || op == Op::Call || is_terminator(op)) mark(id);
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
  // Dead blocks now pass no arguments, so only reachable branches change.
  // An edge passes as many arguments as its target has parameters
  // (verify's first pass); one that does not, in a function that was
  // never verified, is left alone rather than read past keep.
  const auto fits = [&](uint32_t target, uint32_t n) {
    return target == 0 || keep[target].size() == n;
  };
  for (uint32_t b : order) {
    Inst& t = fn_.insts[fn_.blocks[b].insts.back()];
    if (t.op == Op::Br) {
      if (t.a == 0 || !fits(t.a, t.c)) continue;
      uint32_t w = 0;
      for (uint32_t i = 0; i < t.c; ++i)
        if (keep[t.a][i]) fn_.extra[t.b + w++] = fn_.extra[t.b + i];
      t.c = w;
    } else if (t.op == Op::BrCond) {
      const uint32_t p = t.b, q = p + 2 + fn_.extra[p + 1];
      if (!fits(fn_.extra[p], fn_.extra[p + 1]) ||
          !fits(fn_.extra[q], fn_.extra[q + 1]))
        continue;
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
        const bool as_base = is_mem_op(in.op) && in.a == u &&
                             !((in.aux2 & kMemIndexed) && in.b == u) &&
                             !(is_store(in.op) && in.c == u);
        if (!as_base) escapes_[u] = 1;
      });
    }
  params();
  gvn();
  if (loops()) {
    // Hoisted code meets copies of itself in the preheader (from sibling
    // loops, or loads that the preheader already made), and promoted
    // words turn loads into values that simplify: number and simplify
    // once more, and forward memory again in the preheaders only (the
    // costly part of the walk, and the only blocks with new loads).
    resolve();
    params();
    gvn(&preheaders_);
  }
  resolve();
  dce();
}

// Operands everywhere as repl_ leaves them (forwarded loads, late
// replacements).
void Opt::resolve() {
  for (uint32_t b : rpo(fn_))
    for (uint32_t id : fn_.blocks[b].insts)
      for_each_operand_mut(fn_, fn_.insts[id], [&](uint32_t& u) { u = R(u); });
}

// Walks the dominator tree: rewrites operands, simplifies, numbers
// values and forwards stores to loads within blocks (forward_block), in
// every block or in those of fwd_only.
void Opt::gvn(const std::vector<uint32_t>* fwd_only) {
  const std::vector<uint32_t> order = rpo(fn_);
  def_blk_.assign(fn_.insts.size(), kNone);
  for (uint32_t b : order) {
    for (uint32_t p : fn_.blocks[b].params) def_blk_[p] = b;
    for (uint32_t id : fn_.blocks[b].insts) def_blk_[id] = b;
  }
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
  std::vector<uint8_t> fwd(fn_.blocks.size(), fwd_only ? 0 : 1);
  if (fwd_only)
    for (uint32_t b : *fwd_only) fwd[b] = 1;
  struct Frame {
    uint32_t b;
    size_t undo_mark;
    size_t call_undo_mark;
    size_t next_kid;
  };
  std::unordered_map<CallKey, uint32_t, CallKeyHash> call_table;
  std::vector<CallKey> call_undo;
  std::vector<Frame> st;
  st.push_back({0, 0, 0, 0});
  bool entered = false;
  while (!st.empty()) {
    Frame& f = st.back();
    if (!entered) {
      f.undo_mark = undo_.size();
      f.call_undo_mark = call_undo.size();
      std::vector<uint32_t>& insts = fn_.blocks[f.b].insts;
      size_t w = 0;
      for (uint32_t id : insts) {
        for_each_operand_mut(fn_, fn_.insts[id],
                             [&](uint32_t& u) { u = R(u); });
        if (simplify(id)) continue;
        const Inst& in = fn_.insts[id];  // simplify may grow fn_.insts
        // A readonly load gives the same value wherever it runs: the
        // dominating one serves (it has run, so this adds no fault).
        // A dominating nomem call with identical callee/sig/type/args has
        // already executed on every path (preserving any throw).
        if (is_nomem_call(in) && in.type != Type::Void) {
          const uint64_t fn_ptr =
              (uint64_t)fn_.extra[in.a] | ((uint64_t)fn_.extra[in.a + 1] << 32);
          CallKey ck{fn_ptr, in.c, (uint8_t)in.type, {}};
          ck.args.reserve(in.b);
          for (uint32_t i = 0; i < in.b; ++i)
            ck.args.push_back(fn_.extra[in.a + 2 + i]);
          auto it = call_table.find(ck);
          if (it != call_table.end()) {
            replace(id, it->second);
            continue;
          }
          call_undo.push_back(ck);
          call_table.emplace(std::move(ck), id);
        } else if (is_pure(in.op) ||
                   ((is_load(in.op) || in.op == Op::Vgather) &&
                    (in.aux2 & kMemReadonly))) {
          Key k{(uint8_t)in.op,
                (uint8_t)in.type,
                in.aux,
                in.aux2,
                in.a,
                in.b,
                in.c};
          if (commutative(in.op) && k.a > k.b) std::swap(k.a, k.b);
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
      if (fwd[f.b]) forward_block(f.b, f.b == 0 ? kNone : idom[f.b]);
      entered = true;
    }
    if (f.next_kid < kids[f.b].size()) {
      const uint32_t k = kids[f.b][f.next_kid++];
      st.push_back({k, 0, 0, 0});
      entered = false;
      continue;
    }
    while (undo_.size() > f.undo_mark) {
      table_.erase(undo_.back());
      undo_.pop_back();
    }
    while (call_undo.size() > f.call_undo_mark) {
      call_table.erase(call_undo.back());
      call_undo.pop_back();
    }
    mem_out_[f.b].clear();
    mem_out_[f.b].shrink_to_fit();
    st.pop_back();
  }
  // New constants go at the top of the entry block.
  if (!new_consts_.empty()) {
    std::vector<uint32_t>& e = fn_.blocks[0].insts;
    e.insert(e.begin(), new_consts_.begin(), new_consts_.end());
    new_consts_.clear();
  }
}

}  // namespace

void optimize(Function& fn, const OptOptions& opt) {
  OptOptions oo = opt;
  for (int& b : oo.promote_budget)
    if (b < 0) b = kPromoteBudget;
  Opt o(fn, oo);
  o.run();
}

void close_loops(Function& fn) {
  // compile runs this with the optimizer off too, when dce has not
  // emptied the dead blocks.
  empty_dead_blocks(fn, rpo(fn));
  Opt o(fn, OptOptions());
  o.exits();
}

}  // namespace veclift
