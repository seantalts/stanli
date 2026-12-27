// IR helpers, the Builder, verify() and dump().
#include "veclift/ir.hpp"

#include <cinttypes>
#include <cstdarg>
#include <cstdio>

#include "veclift/semantics.hpp"

namespace veclift {

const char* type_name(Type t) {
  static const char* const n[] = {"void", "i32",  "i64", "f64",
                                  "f64v", "i64v", "mv"};
  return (int)t < kNumTypes ? n[(int)t] : "?";
}
const char* op_name(Op op) {
  static const char* const n[] = {
#define VECLIFT_NAME(x) #x,
      VECLIFT_OPS(VECLIFT_NAME)
#undef VECLIFT_NAME
  };
  return (int)op < (int)Op::NumOps ? n[(int)op] : "?";
}
const char* cond_name(Cond c) {
  static const char* const n[] = {"eq",  "ne",  "lt",  "le",  "gt",  "ge",
                                  "ult", "ule", "ugt", "uge", "ord", "uno"};
  return (int)c <= (int)Cond::Uno ? n[(int)c] : "?";
}

bool op_legal(Op op, Type t, Type src) {
  using T = Type;
  auto in = [t](std::initializer_list<T> l) {
    for (T x : l)
      if (x == t) return true;
    return false;
  };
  switch (op) {
    case Op::Param:
      return t != T::Void;
    case Op::ConstI32:
      return t == T::I32;
    case Op::ConstI64:
      return t == T::I64;
    case Op::ConstF64:
      return t == T::F64;
    case Op::Add:
    case Op::Sub:
      return in({T::I32, T::I64, T::F64, T::F64V, T::I64V});
    case Op::Mul:
    case Op::Div:
      return in({T::I32, T::I64, T::F64, T::F64V});
    case Op::And:
    case Op::Or:
    case Op::Xor:
      return in({T::I32, T::I64, T::I64V, T::MV});
    case Op::Shl:
    case Op::Lshr:
      return in({T::I32, T::I64, T::I64V});
    case Op::Ashr:
      return in({T::I32, T::I64});
    case Op::Neg:
      return in({T::I32, T::I64, T::F64, T::F64V});
    case Op::Abs:
    case Op::Sqrt:
    case Op::Floor:
    case Op::Ceil:
    case Op::Trunc:
    case Op::Round:
    case Op::RoundEven:
    case Op::Fma:
      return in({T::F64, T::F64V});
    case Op::Cmp:
      return (t == T::I32 &&
              (src == T::I32 || src == T::I64 || src == T::F64)) ||
             (t == T::MV && src == T::F64V);
    case Op::Select:
      return t != T::Void;
    case Op::Bitcast:
      return (t == T::I64 && src == T::F64) || (t == T::F64 && src == T::I64) ||
             (t == T::F64V && src == T::I64V) ||
             (t == T::I64V && src == T::F64V) ||
             (t == T::MV && src == T::I64V) || (t == T::I64V && src == T::MV);
    case Op::Sext:
    case Op::Zext:
      return t == T::I64 && src == T::I32;
    case Op::Narrow:
      return t == T::I32 && src == T::I64;
    case Op::I32ToF64:
      return t == T::F64 && src == T::I32;
    case Op::I64ToF64:
      return t == T::F64 && src == T::I64;
    case Op::F64ToI32:
      return t == T::I32 && src == T::F64;
    case Op::F64ToI64:
      return t == T::I64 && src == T::F64;
    case Op::Load:
    case Op::Store:
      return in({T::I32, T::I64, T::F64, T::F64V, T::I64V});
    case Op::Load8Z:
    case Op::Load16Z:
    case Op::Store8:
    case Op::Store16:
      return t == T::I32;
    case Op::Alloca:
      return t == T::I64;
    case Op::Call:
      return in({T::Void, T::I32, T::I64, T::F64});
    case Op::Vsplat:
      return (t == T::F64V && src == T::F64) || (t == T::I64V && src == T::I64);
    case Op::Vextract:
      return (t == T::F64 && src == T::F64V) || (t == T::I64 && src == T::I64V);
    case Op::Vinsert:
      return t == T::F64V || t == T::I64V;
    case Op::Vselect:
      return in({T::F64V, T::I64V, T::MV});
    case Op::Vgather:
      return t == T::F64V || t == T::I64V;
    case Op::Vhadd:
      return t == T::F64 && src == T::F64V;
    case Op::Vany:
    case Op::Vall:
    case Op::Vmovemask:
      return t == T::I32 && src == T::MV;
    case Op::Br:
    case Op::BrCond:
    case Op::Ret:
      return t == T::Void;
    case Op::TrapIf:
      return t == T::Void && src == T::I32;
    default:
      return false;
  }
}

// --- Function ---------------------------------------------------------------

uint64_t Function::const_bits(uint32_t v) const {
  const Inst& in = insts[v];
  if (in.op == Op::ConstI32) return sem::i32(in.a);
  return (uint64_t)in.a | (uint64_t)in.b << 32;
}
int64_t Function::const_i(uint32_t v) const { return (int64_t)const_bits(v); }
double Function::const_f(uint32_t v) const { return sem::f64(const_bits(v)); }
const void* Function::call_target(const Inst& in) const {
  const uint64_t p = (uint64_t)extra[in.a] | (uint64_t)extra[in.a + 1] << 32;
  return reinterpret_cast<const void*>((uintptr_t)p);
}
int Function::succs(const Inst& t, Edge out[2]) const {
  if (t.op == Op::Br) {
    out[0] = Edge{t.a, t.c ? &extra[t.b] : nullptr, t.c};
    return 1;
  }
  if (t.op == Op::BrCond) {
    const uint32_t* p = &extra[t.b];
    out[0] = Edge{p[0], p + 2, p[1]};
    const uint32_t* q = p + 2 + p[1];
    out[1] = Edge{q[0], q + 2, q[1]};
    return 2;
  }
  return 0;
}
uint32_t* Function::edge_args_mut(const Inst& t, int which, uint32_t* n) {
  if (t.op == Op::Br) {
    *n = t.c;
    return t.c ? &extra[t.b] : nullptr;
  }
  uint32_t* p = &extra[t.b];
  if (which == 1) p += 2 + p[1];
  *n = p[1];
  return p + 2;
}

// --- Builder ----------------------------------------------------------------

Builder::Builder(Function& f, int lanes, const Sig& sig) : f_(f) {
  f_ = Function();
  f_.lanes = lanes;
  f_.sig = sig;
  block(sig.args);
}

Block Builder::block(const std::vector<Type>& params) {
  const uint32_t id = (uint32_t)f_.blocks.size();
  f_.blocks.emplace_back();
  for (size_t i = 0; i < params.size(); ++i) {
    Inst in;
    in.op = Op::Param;
    in.type = params[i];
    in.a = id;
    in.b = (uint32_t)i;
    f_.blocks[id].params.push_back((uint32_t)f_.insts.size());
    f_.insts.push_back(in);
  }
  return Block{id};
}

Value Builder::emit(const Inst& in) {
  const uint32_t id = (uint32_t)f_.insts.size();
  f_.insts.push_back(in);
  f_.blocks[cur_].insts.push_back(id);
  return Value{id};
}

Value Builder::ci32(int32_t v) {
  Inst in;
  in.op = Op::ConstI32;
  in.type = Type::I32;
  in.a = (uint32_t)v;
  return emit(in);
}
Value Builder::ci64(int64_t v) {
  Inst in;
  in.op = Op::ConstI64;
  in.type = Type::I64;
  in.a = (uint32_t)(uint64_t)v;
  in.b = (uint32_t)((uint64_t)v >> 32);
  return emit(in);
}
Value Builder::cf64(double v) {
  const uint64_t b = sem::bits(v);
  Inst in;
  in.op = Op::ConstF64;
  in.type = Type::F64;
  in.a = (uint32_t)b;
  in.b = (uint32_t)(b >> 32);
  return emit(in);
}
Value Builder::bin(Op op, Value a, Value b) {
  Inst in;
  in.op = op;
  in.type = type(a);
  in.a = a.id;
  in.b = b.id;
  return emit(in);
}
Value Builder::un(Op op, Value a) {
  Inst in;
  in.op = op;
  in.type = type(a);
  in.a = a.id;
  return emit(in);
}
Value Builder::conv(Op op, Value a, Type to) {
  Inst in;
  in.op = op;
  in.type = to;
  in.a = a.id;
  return emit(in);
}
Value Builder::fma(Value a, Value b, Value c, FmaKind k) {
  Inst in;
  in.op = Op::Fma;
  in.type = type(a);
  in.aux = (uint8_t)k;
  in.a = a.id;
  in.b = b.id;
  in.c = c.id;
  return emit(in);
}
Value Builder::cmp(Cond c, Value a, Value b) {
  Inst in;
  in.op = Op::Cmp;
  in.type = type(a) == Type::F64V ? Type::MV : Type::I32;
  in.aux = (uint8_t)c;
  in.a = a.id;
  in.b = b.id;
  return emit(in);
}
Value Builder::select(Value cond, Value a, Value b) {
  Inst in;
  in.op = Op::Select;
  in.type = type(a);
  in.a = cond.id;
  in.b = a.id;
  in.c = b.id;
  return emit(in);
}
Value Builder::bitcast(Value a, Type to) { return conv(Op::Bitcast, a, to); }
Value Builder::load(Type t, Value base, int32_t disp, MemTag tag) {
  Inst in;
  in.op = Op::Load;
  in.type = t;
  in.aux2 = mem_tag_bits(tag);
  in.a = base.id;
  in.b = (uint32_t)disp;
  return emit(in);
}
Value Builder::load_idx(Type t, Value base, Value idx, int log2_scale,
                        MemTag tag) {
  Inst in;
  in.op = Op::Load;
  in.type = t;
  in.aux = (uint8_t)log2_scale;
  in.aux2 = (uint8_t)(kMemIndexed | mem_tag_bits(tag));
  in.a = base.id;
  in.b = idx.id;
  return emit(in);
}
Value Builder::load8z(Value base, int32_t disp, MemTag tag) {
  Inst in;
  in.op = Op::Load8Z;
  in.type = Type::I32;
  in.aux2 = mem_tag_bits(tag);
  in.a = base.id;
  in.b = (uint32_t)disp;
  return emit(in);
}
Value Builder::load8z_idx(Value base, Value idx, int log2_scale, MemTag tag) {
  Inst in;
  in.op = Op::Load8Z;
  in.type = Type::I32;
  in.aux = (uint8_t)log2_scale;
  in.aux2 = (uint8_t)(kMemIndexed | mem_tag_bits(tag));
  in.a = base.id;
  in.b = idx.id;
  return emit(in);
}
Value Builder::load16z(Value base, int32_t disp, MemTag tag) {
  Inst in;
  in.op = Op::Load16Z;
  in.type = Type::I32;
  in.aux2 = mem_tag_bits(tag);
  in.a = base.id;
  in.b = (uint32_t)disp;
  return emit(in);
}
Value Builder::load16z_idx(Value base, Value idx, int log2_scale, MemTag tag) {
  Inst in;
  in.op = Op::Load16Z;
  in.type = Type::I32;
  in.aux = (uint8_t)log2_scale;
  in.aux2 = (uint8_t)(kMemIndexed | mem_tag_bits(tag));
  in.a = base.id;
  in.b = idx.id;
  return emit(in);
}
void Builder::store(Value v, Value base, int32_t disp, MemTag tag) {
  Inst in;
  in.op = Op::Store;
  in.type = type(v);
  in.aux2 = mem_tag_bits(tag);
  in.a = base.id;
  in.b = (uint32_t)disp;
  in.c = v.id;
  emit(in);
}
void Builder::store_idx(Value v, Value base, Value idx, int log2_scale,
                        MemTag tag) {
  Inst in;
  in.op = Op::Store;
  in.type = type(v);
  in.aux = (uint8_t)log2_scale;
  in.aux2 = (uint8_t)(kMemIndexed | mem_tag_bits(tag));
  in.a = base.id;
  in.b = idx.id;
  in.c = v.id;
  emit(in);
}
void Builder::store8(Value v, Value base, int32_t disp, MemTag tag) {
  Inst in;
  in.op = Op::Store8;
  in.type = type(v);
  in.aux2 = mem_tag_bits(tag);
  in.a = base.id;
  in.b = (uint32_t)disp;
  in.c = v.id;
  emit(in);
}
void Builder::store8_idx(Value v, Value base, Value idx, int log2_scale,
                         MemTag tag) {
  Inst in;
  in.op = Op::Store8;
  in.type = type(v);
  in.aux = (uint8_t)log2_scale;
  in.aux2 = (uint8_t)(kMemIndexed | mem_tag_bits(tag));
  in.a = base.id;
  in.b = idx.id;
  in.c = v.id;
  emit(in);
}
void Builder::store16(Value v, Value base, int32_t disp, MemTag tag) {
  Inst in;
  in.op = Op::Store16;
  in.type = type(v);
  in.aux2 = mem_tag_bits(tag);
  in.a = base.id;
  in.b = (uint32_t)disp;
  in.c = v.id;
  emit(in);
}
void Builder::store16_idx(Value v, Value base, Value idx, int log2_scale,
                          MemTag tag) {
  Inst in;
  in.op = Op::Store16;
  in.type = type(v);
  in.aux = (uint8_t)log2_scale;
  in.aux2 = (uint8_t)(kMemIndexed | mem_tag_bits(tag));
  in.a = base.id;
  in.b = idx.id;
  in.c = v.id;
  emit(in);
}
Value Builder::alloca_(uint32_t bytes, uint32_t align) {
  Inst in;
  in.op = Op::Alloca;
  in.type = Type::I64;
  in.a = bytes;
  in.b = align;
  return emit(in);
}
Value Builder::call(const void* fn, const Sig& sig,
                    const std::vector<Value>& args, bool nomem) {
  uint32_t si = 0;
  while (si < f_.sigs.size() && !(f_.sigs[si] == sig)) ++si;
  if (si == f_.sigs.size()) f_.sigs.push_back(sig);
  Inst in;
  in.op = Op::Call;
  in.type = sig.ret;
  in.a = (uint32_t)f_.extra.size();
  in.b = (uint32_t)args.size();
  in.c = si;
  in.aux2 = nomem ? kCallNoMem : 0;
  const uint64_t p = (uint64_t)(uintptr_t)fn;
  f_.extra.push_back((uint32_t)p);
  f_.extra.push_back((uint32_t)(p >> 32));
  for (Value v : args) f_.extra.push_back(v.id);
  return emit(in);
}
Value Builder::splat(Value s) {
  return conv(Op::Vsplat, s, type(s) == Type::F64 ? Type::F64V : Type::I64V);
}
Value Builder::extract(Value v, int lane) {
  Inst in;
  in.op = Op::Vextract;
  in.type = type(v) == Type::F64V ? Type::F64 : Type::I64;
  in.aux = (uint8_t)lane;
  in.a = v.id;
  return emit(in);
}
Value Builder::insert(Value v, Value s, int lane) {
  Inst in;
  in.op = Op::Vinsert;
  in.type = type(v);
  in.aux = (uint8_t)lane;
  in.a = v.id;
  in.b = s.id;
  return emit(in);
}
Value Builder::vselect(Value mask, Value a, Value b) {
  Inst in;
  in.op = Op::Vselect;
  in.type = type(a);
  in.a = mask.id;
  in.b = a.id;
  in.c = b.id;
  return emit(in);
}
Value Builder::vgather(Type t, Value base, Value idx, int log2_scale,
                       int32_t disp, MemTag tag) {
  Inst in;
  in.op = Op::Vgather;
  in.type = t;
  in.aux = (uint8_t)log2_scale;
  in.aux2 = mem_tag_bits(tag);
  in.a = base.id;
  in.b = idx.id;
  in.c = (uint32_t)disp;
  return emit(in);
}
Value Builder::hadd(Value v) { return conv(Op::Vhadd, v, Type::F64); }
Value Builder::any(Value m) { return conv(Op::Vany, m, Type::I32); }
Value Builder::all(Value m) { return conv(Op::Vall, m, Type::I32); }
Value Builder::movemask(Value m) { return conv(Op::Vmovemask, m, Type::I32); }

void Builder::br(Block b, const std::vector<Value>& args) {
  Inst in;
  in.op = Op::Br;
  in.a = b.id;
  in.b = (uint32_t)f_.extra.size();
  in.c = (uint32_t)args.size();
  for (Value v : args) f_.extra.push_back(v.id);
  emit(in);
}
void Builder::br_cond(Value cond, Block t, const std::vector<Value>& targs,
                      Block f, const std::vector<Value>& fargs) {
  Inst in;
  in.op = Op::BrCond;
  in.a = cond.id;
  in.b = (uint32_t)f_.extra.size();
  f_.extra.push_back(t.id);
  f_.extra.push_back((uint32_t)targs.size());
  for (Value v : targs) f_.extra.push_back(v.id);
  f_.extra.push_back(f.id);
  f_.extra.push_back((uint32_t)fargs.size());
  for (Value v : fargs) f_.extra.push_back(v.id);
  emit(in);
}
void Builder::ret(Value v) {
  Inst in;
  in.op = Op::Ret;
  in.a = v.id;
  emit(in);
}
void Builder::trap_if(Value cond, int32_t code) {
  Inst in;
  in.op = Op::TrapIf;
  in.a = cond.id;
  in.b = (uint32_t)code;
  emit(in);
}

// --- CFG --------------------------------------------------------------------

std::vector<uint32_t> rpo(const Function& fn) {
  const size_t nb = fn.blocks.size();
  std::vector<uint32_t> post;
  post.reserve(nb);
  std::vector<uint8_t> state(nb, 0);
  // Iterative DFS: stack of (block, next successor index).
  std::vector<std::pair<uint32_t, int>> st;
  if (nb == 0) return post;
  st.push_back({0, 0});
  state[0] = 1;
  while (!st.empty()) {
    auto& top = st.back();
    const BlockData& bd = fn.blocks[top.first];
    Function::Edge e[2];
    int ns = 0;
    if (!bd.insts.empty()) ns = fn.succs(fn.insts[bd.insts.back()], e);
    if (top.second < ns) {
      // Of two successors, the one created later is visited first, so it
      // comes later in the result: a loop body created before the loop's
      // exit is laid out right after its header, and the values that the
      // loop carries have short intervals.
      const int k =
          ns == 2 && e[0].block < e[1].block ? 1 - top.second : top.second;
      ++top.second;
      const uint32_t s = e[k].block;
      if (s < nb && !state[s]) {
        state[s] = 1;
        st.push_back({s, 0});
      }
    } else {
      post.push_back(top.first);
      st.pop_back();
    }
  }
  return std::vector<uint32_t>(post.rbegin(), post.rend());
}

std::vector<uint32_t> dominators(const Function& fn,
                                 const std::vector<uint32_t>& order) {
  const size_t nb = fn.blocks.size();
  std::vector<uint32_t> idx(nb, kNone), idom(nb, kNone);
  for (size_t i = 0; i < order.size(); ++i) idx[order[i]] = (uint32_t)i;
  std::vector<std::vector<uint32_t>> preds(nb);
  for (uint32_t b : order) {
    Function::Edge e[2];
    const BlockData& bd = fn.blocks[b];
    const int ns = fn.succs(fn.insts[bd.insts.back()], e);
    for (int k = 0; k < ns; ++k) preds[e[k].block].push_back(b);
  }
  if (order.empty()) return idom;
  idom[order[0]] = order[0];
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t i = 1; i < order.size(); ++i) {
      const uint32_t b = order[i];
      uint32_t nd = kNone;
      // Deepest predecessor first (preds is in rpo order): the running
      // intersection then only climbs, so a block with thousands of
      // predecessors along a chain costs linear time, not quadratic.
      for (auto it = preds[b].rbegin(); it != preds[b].rend(); ++it) {
        const uint32_t p = *it;
        if (idom[p] == kNone) continue;
        if (nd == kNone) {
          nd = p;
          continue;
        }
        uint32_t x = p, y = nd;
        while (x != y) {
          while (idx[x] > idx[y]) x = idom[x];
          while (idx[y] > idx[x]) y = idom[y];
        }
        nd = x;
      }
      if (nd != idom[b]) {
        idom[b] = nd;
        changed = true;
      }
    }
  }
  return idom;
}

DomOrder dom_order(const std::vector<uint32_t>& idom,
                   const std::vector<uint32_t>& order) {
  const size_t nb = idom.size();
  DomOrder d;
  d.pre.assign(nb, kNone);
  d.post.assign(nb, kNone);
  std::vector<std::vector<uint32_t>> kids(nb);
  for (uint32_t b : order)
    if (idom[b] != kNone && idom[b] != b) kids[idom[b]].push_back(b);
  uint32_t n_pre = 0, n_post = 0;
  std::vector<std::pair<uint32_t, size_t>> st;
  if (!order.empty()) {
    st.push_back({order[0], 0});
    d.pre[order[0]] = n_pre++;
  }
  while (!st.empty()) {
    auto& top = st.back();
    if (top.second < kids[top.first].size()) {
      const uint32_t c = kids[top.first][top.second++];
      d.pre[c] = n_pre++;
      st.push_back({c, 0});
    } else {
      d.post[top.first] = n_post++;
      st.pop_back();
    }
  }
  return d;
}

// --- verify -----------------------------------------------------------------

namespace {
#if defined(__GNUC__) || defined(__clang__)
#define VECLIFT_IR_COLD __attribute__((noinline, cold))
#else
#define VECLIFT_IR_COLD
#endif

VECLIFT_IR_COLD bool failf(std::string* err, const char* fmt, ...) {
  if (err) {
    char buf[192];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    *err = buf;
  }
  return false;
}

VECLIFT_IR_COLD bool fail_at(std::string* err, const Function& fn, uint32_t v,
                             const char* fmt, ...) {
  if (err) {
    char buf[224];
    int n = std::snprintf(buf, sizeof buf, "v%u (%s): ", v,
                          op_name(fn.insts[v].op));
    if (n > 0 && (size_t)n < sizeof buf) {
      va_list ap;
      va_start(ap, fmt);
      std::vsnprintf(buf + n, sizeof buf - (size_t)n, fmt, ap);
      va_end(ap);
    }
    *err = buf;
  }
  return false;
}

VECLIFT_IR_COLD void appendf(std::string& s, const char* fmt, ...) {
  char buf[128];
  va_list ap;
  va_start(ap, fmt);
  const int n = std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  if (n > 0) s.append(buf, (size_t)n < sizeof buf ? (size_t)n : sizeof buf - 1);
}
#undef VECLIFT_IR_COLD
}  // namespace

namespace {
// Value operands in a, b, c for ops that for_each_operand's default case
// covers (0 for the others).
int op_arity(Op op) {
  switch (op) {
    case Op::Add:
    case Op::Sub:
    case Op::Mul:
    case Op::Div:
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::Shl:
    case Op::Lshr:
    case Op::Ashr:
    case Op::Cmp:
    case Op::Vinsert:
      return 2;
    case Op::Fma:
    case Op::Select:
    case Op::Vselect:
      return 3;
    case Op::Param:
    case Op::ConstI32:
    case Op::ConstI64:
    case Op::ConstF64:
    case Op::Alloca:
    case Op::Load:
    case Op::Load8Z:
    case Op::Load16Z:
    case Op::Vgather:
    case Op::Store:
    case Op::Store8:
    case Op::Store16:
    case Op::Call:
    case Op::Br:
    case Op::BrCond:
    case Op::Ret:
      return 0;
    default:
      return 1;
  }
}
}  // namespace

bool verify(const Function& fn, std::string* err) {
  const size_t ni = fn.insts.size(), nb = fn.blocks.size();
  if (nb == 0) return failf(err, "no blocks");
  if (fn.lanes < 1 || fn.lanes > 8 || (fn.lanes & (fn.lanes - 1)))
    return failf(err, "lanes must be 1, 2, 4 or 8");
  // Where each value is defined: block and position (-1 for a param).
  std::vector<uint32_t> def_block(ni, kNone);
  std::vector<int32_t> def_pos(ni, 0);
  for (uint32_t b = 0; b < nb; ++b) {
    const BlockData& bd = fn.blocks[b];
    for (size_t i = 0; i < bd.params.size(); ++i) {
      const uint32_t v = bd.params[i];
      if (v >= ni || fn.insts[v].op != Op::Param || fn.insts[v].a != b ||
          fn.insts[v].b != i || fn.insts[v].type == Type::Void ||
          (unsigned)fn.insts[v].type >= (unsigned)kNumTypes)
        return failf(err, "block %u: bad param", b);
      if (def_block[v] != kNone) return failf(err, "v%u defined twice", v);
      def_block[v] = b;
      def_pos[v] = -1;
    }
    if (bd.insts.empty()) return failf(err, "block %u has no terminator", b);
    for (size_t i = 0; i < bd.insts.size(); ++i) {
      const uint32_t v = bd.insts[i];
      if (v >= ni) return failf(err, "bad instruction id");
      if (def_block[v] != kNone) return failf(err, "v%u placed twice", v);
      def_block[v] = b;
      def_pos[v] = (int32_t)i;
      const bool last = i + 1 == bd.insts.size();
      if (is_terminator(fn.insts[v].op) != last)
        return failf(err, "block %u: terminator must be last and only last", b);
    }
  }
  // Structure first: types, op codes, branch targets, extra-pool ranges
  // and operand ids, so that the passes below never index out of range.
  auto bad_type = [](Type t) { return (unsigned)t >= (unsigned)kNumTypes; };
  auto bad_sig = [&](const Sig& s) {
    if (bad_type(s.ret) || (s.ptr_ret && s.ret != Type::I64)) return true;
    for (size_t i = 0; i < s.args.size(); ++i) {
      const Type t = s.args[i];
      if (bad_type(t) || t == Type::Void) return true;
      if (i < 32 && (s.ptr_args >> i & 1) && t != Type::I64) return true;
    }
    return s.args.size() < 32 && (s.ptr_args >> s.args.size()) != 0;
  };
  if (bad_sig(fn.sig)) return failf(err, "bad type in the signature");
  for (const Sig& s : fn.sigs)
    if (bad_sig(s)) return failf(err, "bad type in a call signature");
  // Every Alloca, placed or not: the interpreter and the allocator lay out
  // frames from the whole instruction list.
  for (uint32_t v = 0; v < ni; ++v) {
    const Inst& in = fn.insts[v];
    if (in.op == Op::Alloca && (in.a == 0 || in.a > kMaxFrameBytes ||
                                in.b == 0 || (in.b & (in.b - 1)) || in.b > 16))
      return fail_at(err, fn, v, "alloca size/alignment");
  }
  const uint64_t ne = fn.extra.size();
  for (uint32_t b = 0; b < nb; ++b)
    for (uint32_t v : fn.blocks[b].insts) {
      const Inst& in = fn.insts[v];
      if ((unsigned)in.op >= (unsigned)Op::NumOps)
        return failf(err, "v%u: bad op", v);
      if (bad_type(in.type)) return failf(err, "v%u: bad type", v);
      bool ok = true;
      switch (in.op) {
        case Op::Call:
          ok = in.c < fn.sigs.size() && (uint64_t)in.a + 2 + in.b <= ne;
          break;
        // A branch passes one argument per parameter of its target, in
        // every block: the optimizer edits the argument lists of blocks
        // that no path reaches too, and indexes them by the target's
        // parameters.
        case Op::Br:
          ok = in.a < nb && (in.c == 0 || (uint64_t)in.b + in.c <= ne) &&
               fn.blocks[in.a].params.size() == in.c;
          break;
        case Op::BrCond: {
          const uint64_t p = in.b;
          ok = p + 2 <= ne && fn.extra[p] < nb &&
               fn.blocks[fn.extra[p]].params.size() == fn.extra[p + 1];
          const uint64_t q = ok ? p + 2 + fn.extra[p + 1] : 0;
          ok = ok && q + 2 <= ne && fn.extra[q] < nb &&
               q + 2 + fn.extra[q + 1] <= ne &&
               fn.blocks[fn.extra[q]].params.size() == fn.extra[q + 1];
          break;
        }
        default: {
          const int n = op_arity(in.op);
          ok = (n < 1 || in.a != kNone) && (n < 2 || in.b != kNone) &&
               (n < 3 || in.c != kNone);
          if (is_mem_op(in.op))
            ok = in.a != kNone && (!(in.aux2 & kMemIndexed) || in.b != kNone) &&
                 (is_load(in.op) || in.c != kNone);
          break;
        }
      }
      if (!ok) return fail_at(err, fn, v, "malformed");
      for_each_operand(fn, in, [&](uint32_t u) { ok = ok && u < ni; });
      if (!ok) return fail_at(err, fn, v, "operand out of range");
    }
  if (fn.blocks[0].params.size() != fn.sig.args.size())
    return failf(err, "entry params do not match the signature");
  for (size_t i = 0; i < fn.sig.args.size(); ++i)
    if (fn.insts[fn.blocks[0].params[i]].type != fn.sig.args[i] ||
        is_vector(fn.sig.args[i]))
      return failf(err, "entry param type mismatch");
  if (is_vector(fn.sig.ret)) return failf(err, "vector return type");

  const std::vector<uint32_t> order = rpo(fn);
  const std::vector<uint32_t> idom = dominators(fn, order);
  // Dominance tests in O(1); walking the idom chain made verify quadratic
  // on long chains of diamonds.
  const DomOrder dom = dom_order(idom, order);
  auto dominates = [&](uint32_t a, uint32_t b) { return dom.dominates(a, b); };
  auto T = [&](uint32_t v) { return fn.insts[v].type; };
  for (uint32_t b : order) {
    const BlockData& bd = fn.blocks[b];
    for (size_t i = 0; i < bd.insts.size(); ++i) {
      const uint32_t v = bd.insts[i];
      const Inst& in = fn.insts[v];
      bool bad = false;
      for_each_operand(fn, in, [&](uint32_t u) {
        if (bad) return;
        if (u >= ni || def_block[u] == kNone) {
          bad = true;
          return;
        }
        const uint32_t db = def_block[u];
        if (idom[db] == kNone || !dominates(db, b) ||
            (db == b && def_pos[u] >= (int32_t)i))
          bad = true;
        if (fn.insts[u].type == Type::Void) bad = true;
      });
      if (bad) return fail_at(err, fn, v, "operand does not dominate its use");
      Type src = Type::Void;
      switch (in.op) {
        case Op::Param:
          return fail_at(err, fn, v, "param inside a block body");
        case Op::Add:
        case Op::Sub:
        case Op::Mul:
        case Op::Div:
        case Op::And:
        case Op::Or:
        case Op::Xor:
        case Op::Ashr:
          if (T(in.a) != in.type || T(in.b) != in.type)
            return fail_at(err, fn, v, "operand types");
          break;
        case Op::Shl:
        case Op::Lshr:
          if (in.type == Type::I64V) {
            if (T(in.a) != in.type || fn.insts[in.b].op != Op::ConstI64)
              return fail_at(err, fn, v,
                             "i64v shifts take a constant i64 count");
          } else if (T(in.a) != in.type || T(in.b) != in.type) {
            return fail_at(err, fn, v, "operand types");
          }
          break;
        case Op::Neg:
        case Op::Abs:
        case Op::Sqrt:
        case Op::Floor:
        case Op::Ceil:
        case Op::Trunc:
        case Op::Round:
        case Op::RoundEven:
          if (T(in.a) != in.type) return fail_at(err, fn, v, "operand type");
          break;
        case Op::Fma:
          if (T(in.a) != in.type || T(in.b) != in.type || T(in.c) != in.type ||
              in.aux > 3)
            return fail_at(err, fn, v, "operand types");
          break;
        case Op::Cmp:
          src = T(in.a);
          if (T(in.b) != src || in.aux > (uint8_t)Cond::Uno)
            return fail_at(err, fn, v, "operand types");
          if (is_float(src) ? (in.aux >= (uint8_t)Cond::Ult &&
                               in.aux <= (uint8_t)Cond::Uge)
                            : in.aux >= (uint8_t)Cond::Ord)
            return fail_at(err, fn, v, "condition does not apply to this type");
          break;
        case Op::Select:
          if (T(in.a) != Type::I32 || T(in.b) != in.type || T(in.c) != in.type)
            return fail_at(err, fn, v, "operand types");
          break;
        case Op::Vselect:
          if (T(in.a) != Type::MV || T(in.b) != in.type || T(in.c) != in.type)
            return fail_at(err, fn, v, "operand types");
          break;
        case Op::Bitcast:
        case Op::Sext:
        case Op::Zext:
        case Op::Narrow:
        case Op::I32ToF64:
        case Op::I64ToF64:
        case Op::F64ToI32:
        case Op::F64ToI64:
        case Op::Vsplat:
        case Op::Vextract:
        case Op::Vhadd:
        case Op::Vany:
        case Op::Vall:
        case Op::Vmovemask:
          src = T(in.a);
          if (in.op == Op::Vextract && in.aux >= fn.lanes)
            return fail_at(err, fn, v, "lane out of range");
          break;
        case Op::Vinsert:
          if (T(in.a) != in.type || T(in.b) != sem::lane_type(in.type) ||
              in.aux >= fn.lanes)
            return fail_at(err, fn, v, "operand types or lane");
          break;
        case Op::Load:
        case Op::Load8Z:
        case Op::Load16Z:
        case Op::Store:
        case Op::Store8:
        case Op::Store16:
          if (T(in.a) != Type::I64)
            return fail_at(err, fn, v, "base must be i64");
          if ((in.aux2 & kMemIndexed) && (T(in.b) != Type::I64 || in.aux > 3))
            return fail_at(err, fn, v, "index must be i64, scale 1/2/4/8");
          if (!(in.aux2 & kMemIndexed) && in.aux != 0)
            return fail_at(err, fn, v, "scale without an index");
          if (is_store(in.op) && (in.aux2 & kMemReadonly))
            return fail_at(err, fn, v, "readonly store");
          if (is_store(in.op) && T(in.c) != in.type)
            return fail_at(err, fn, v, "stored type");
          break;
        case Op::Vgather:
          if (T(in.a) != Type::I64)
            return fail_at(err, fn, v, "base must be i64");
          if (T(in.b) != Type::I64V)
            return fail_at(err, fn, v, "gather index must be i64v");
          if (in.aux > 3)
            return fail_at(err, fn, v, "gather scale must be 1/2/4/8");
          if (in.aux2 & kMemIndexed)
            return fail_at(err, fn, v, "gather must not set kMemIndexed");
          break;
        case Op::Call: {
          if (in.c >= fn.sigs.size())
            return fail_at(err, fn, v, "bad signature");
          const Sig& s = fn.sigs[in.c];
          if (s.ret != in.type || s.args.size() != in.b)
            return fail_at(err, fn, v, "call does not match its signature");
          if (in.aux2 & ~kCallNoMem)
            return fail_at(err, fn, v, "unknown call flags");
          const uint32_t* a = fn.call_args(in);
          for (uint32_t k = 0; k < in.b; ++k)
            if (T(a[k]) != s.args[k] || is_vector(s.args[k]) ||
                s.args[k] == Type::Void)
              return fail_at(err, fn, v, "argument %u type", k);
          break;
        }
        case Op::Br:
        case Op::BrCond: {
          if (in.op == Op::BrCond && T(in.a) != Type::I32)
            return fail_at(err, fn, v, "condition must be i32");
          Function::Edge e[2];
          const int ns = fn.succs(in, e);
          for (int k = 0; k < ns; ++k) {
            if (e[k].block >= nb || e[k].block == 0)
              return fail_at(err, fn, v, "bad target block");
            const BlockData& tb = fn.blocks[e[k].block];
            if (tb.params.size() != e[k].n)
              return fail_at(err, fn, v, "argument count for block %u",
                             e[k].block);
            for (uint32_t j = 0; j < e[k].n; ++j)
              if (T(e[k].args[j]) != T(tb.params[j]))
                return fail_at(err, fn, v, "argument type for block %u",
                               e[k].block);
          }
          break;
        }
        case Op::TrapIf:
          if (T(in.a) != Type::I32)
            return fail_at(err, fn, v, "condition must be i32");
          if (fn.sig.ret != Type::I32 && fn.sig.ret != Type::I64)
            return fail_at(err, fn, v, "the function must return i32 or i64");
          src = Type::I32;
          break;
        case Op::Ret:
          if ((in.a == kNone) != (fn.sig.ret == Type::Void) ||
              (in.a != kNone && T(in.a) != fn.sig.ret))
            return fail_at(err, fn, v, "return type");
          break;
        default:
          break;
      }
      if (!op_legal(in.op, in.type, src))
        return src != Type::Void
                   ? fail_at(err, fn, v, "illegal type %s from %s",
                             type_name(in.type), type_name(src))
                   : fail_at(err, fn, v, "illegal type %s", type_name(in.type));
    }
  }
  return true;
}

// --- dump -------------------------------------------------------------------

std::string dump(const Function& fn) {
  std::string s;
  auto val = [&](uint32_t v) { appendf(s, "v%u", v); };
  auto vlist = [&](const uint32_t* a, uint32_t n) {
    s += "(";
    for (uint32_t i = 0; i < n; ++i) appendf(s, i ? ", v%u" : "v%u", a[i]);
    s += ")";
  };
  appendf(s, "function W=%d -> %s\n", fn.lanes, type_name(fn.sig.ret));
  for (uint32_t b = 0; b < fn.blocks.size(); ++b) {
    const BlockData& bd = fn.blocks[b];
    appendf(s, "b%u(", b);
    for (size_t i = 0; i < bd.params.size(); ++i)
      appendf(s, i ? ", v%u:%s" : "v%u:%s", bd.params[i],
              type_name(fn.insts[bd.params[i]].type));
    s += "):\n";
    for (uint32_t v : bd.insts) {
      const Inst& in = fn.insts[v];
      if (in.type != Type::Void && !is_store(in.op))
        appendf(s, "  v%u:%s = %s", v, type_name(in.type), op_name(in.op));
      else
        appendf(s, "  %s", op_name(in.op));
      switch (in.op) {
        case Op::ConstI32:
        case Op::ConstI64:
          appendf(s, " %" PRId64, fn.const_i(v));
          break;
        case Op::ConstF64:
          appendf(s, " %.17g (0x%016" PRIx64 ")", fn.const_f(v),
                  fn.const_bits(v));
          break;
        case Op::Vgather:
          appendf(s, " [v%u + v%u << %u", in.a, in.b, (unsigned)in.aux);
          if ((int32_t)in.c != 0) appendf(s, " + %d", (int32_t)in.c);
          s += "]";
          if (alias_class(in)) appendf(s, " alias%u", alias_class(in));
          if (in.aux2 & kMemReadonly) s += " readonly";
          if (in.aux2 & kMemMovable) s += " movable";
          break;
        case Op::Load:
        case Op::Load8Z:
        case Op::Load16Z:
        case Op::Store:
        case Op::Store8:
        case Op::Store16:
          if (is_store(in.op))
            appendf(s, " %s v%u, [v%u", type_name(in.type), in.c, in.a);
          else
            appendf(s, " [v%u", in.a);
          if (in.aux2 & kMemIndexed)
            appendf(s, " + v%u << %u]", in.b, (unsigned)in.aux);
          else
            appendf(s, " + %d]", (int32_t)in.b);
          if (alias_class(in)) appendf(s, " alias%u", alias_class(in));
          if (in.aux2 & kMemReadonly) s += " readonly";
          if (in.aux2 & kMemMovable) s += " movable";
          break;
        case Op::Alloca:
          appendf(s, " %u, align %u", in.a, in.b);
          break;
        case Op::Call:
          appendf(s, " %p sig%u ", fn.call_target(in), in.c);
          vlist(fn.call_args(in), in.b);
          if (in.aux2 & kCallNoMem) s += " nomem";
          break;
        case Op::Br:
        case Op::BrCond: {
          if (in.op == Op::BrCond) appendf(s, " v%u,", in.a);
          Function::Edge e[2];
          const int ns = fn.succs(in, e);
          for (int k = 0; k < ns; ++k) {
            appendf(s, k ? ", b%u" : " b%u", e[k].block);
            vlist(e[k].args, e[k].n);
          }
          break;
        }
        case Op::TrapIf:
          appendf(s, " v%u, %d", in.a, (int32_t)in.b);
          break;
        default: {
          if (in.op == Op::Cmp) appendf(s, ".%s", cond_name((Cond)in.aux));
          if (in.op == Op::Fma && in.aux) {
            static const char* const k[] = {"", ".ms", ".nma", ".nms"};
            s += k[in.aux & 3];
          }
          bool first = true;
          for_each_operand(fn, in, [&](uint32_t u) {
            s += first ? " " : ", ";
            first = false;
            val(u);
          });
          if (in.op == Op::Vextract || in.op == Op::Vinsert)
            appendf(s, ", lane %u", (unsigned)in.aux);
          break;
        }
      }
      s += "\n";
    }
  }
  return s;
}

}  // namespace veclift
