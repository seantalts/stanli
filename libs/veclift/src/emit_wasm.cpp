// The WebAssembly backend (wasm.hpp): one module in the binary format from
// veclift functions. WebAssembly has typed locals without limit, so there
// is no register allocation: each SSA value gets a local, and values whose
// live ranges are apart share one.
//
// Structure (Ramsey, "Beyond Relooper", ICFP 2022). Over the dominator
// tree, a block x is emitted as
//   [loop]  block_{y_k} ... block_{y_1} <x's code> end <tree of y_1> ...
//           end <tree of y_k>  [end]
// where y_1..y_k are x's dominator-tree children that two or more forward
// edges reach (merge nodes), innermost first in reverse postorder, and the
// loop wraps x when a back edge reaches it. A branch to a merge node or
// back to a loop header is a br to its label; a branch to any other block
// (its only forward predecessor is the branch) emits that block's tree in
// place. This needs reducible control flow: a function with a retreating
// edge to a block that does not dominate its source runs as a loop that
// dispatches on a block index instead.
//
// Liveness walks each value's uses back to its definition (SSA path
// exploration). A value's live range is the hull of the positions, in
// reverse postorder, where it is live, plus the ends of the predecessors
// that write it as a block parameter. Values of one type whose hulls do not
// meet share a local; a hull covers every point where the value is live in
// any execution, so sharing never overwrites a live value.
#include <algorithm>
#include <cstring>
#include <functional>
#include <queue>

#include "backend.hpp"
#include "veclift/wasm.hpp"

namespace veclift {

namespace {

// --- encoding
// -----------------------------------------------------------------

constexpr uint8_t kI32 = 0x7F, kI64 = 0x7E, kF64 = 0x7C, kV128 = 0x7B;

struct Buf {
  std::vector<uint8_t> b;
  void u8(uint8_t x) { b.push_back(x); }
  void uleb(uint64_t x) {
    do {
      uint8_t c = x & 0x7F;
      x >>= 7;
      if (x) c |= 0x80;
      b.push_back(c);
    } while (x);
  }
  void sleb(int64_t x) {
    while (true) {
      const uint8_t c = x & 0x7F;
      x >>= 7;  // arithmetic shift
      if ((x == 0 && !(c & 0x40)) || (x == -1 && (c & 0x40))) {
        b.push_back(c);
        return;
      }
      b.push_back(c | 0x80);
    }
  }
  void u64le(uint64_t x) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t)(x >> (8 * i)));
  }
  void name(const std::string& s) {
    uleb(s.size());
    b.insert(b.end(), s.begin(), s.end());
  }
  void append(const Buf& o) { b.insert(b.end(), o.b.begin(), o.b.end()); }
  void section(uint8_t id, const Buf& body) {
    u8(id);
    uleb(body.b.size());
    append(body);
  }
  // Opcodes.
  void simd(uint32_t op) {
    u8(0xFD);
    uleb(op);
  }
  void i32c(int32_t v) {
    u8(0x41);
    sleb(v);
  }
  void i64c(int64_t v) {
    u8(0x42);
    sleb(v);
  }
  void f64c(uint64_t bits) {
    u8(0x44);
    u64le(bits);
  }
  void v128c(uint64_t lo, uint64_t hi) {
    simd(12);
    u64le(lo);
    u64le(hi);
  }
  void local_get(uint32_t l) {
    u8(0x20);
    uleb(l);
  }
  void local_set(uint32_t l) {
    u8(0x21);
    uleb(l);
  }
  void mem(uint8_t op, uint32_t align, uint32_t off) {
    u8(op);
    uleb(align);
    uleb(off);
  }
  void simd_mem(uint32_t op, uint32_t off) {
    simd(op);
    uleb(4);
    uleb(off);
  }
};

uint8_t valtype(Type t) {
  switch (t) {
    case Type::I32:
      return kI32;
    case Type::I64:
      return kI64;
    case Type::F64:
      return kF64;
    default:
      return kV128;
  }
}
// Local groups, one per WebAssembly value type.
int group(Type t) {
  switch (t) {
    case Type::I32:
      return 0;
    case Type::I64:
      return 1;
    case Type::F64:
      return 2;
    default:
      return 3;
  }
}
constexpr uint8_t kGroupType[4] = {kI32, kI64, kF64, kV128};

struct FuncType {
  std::vector<uint8_t> params, results;
  bool operator==(const FuncType& o) const {
    return params == o.params && results == o.results;
  }
};
struct TypeTable {
  std::vector<FuncType> v;
  uint32_t index(const FuncType& t) {
    for (uint32_t i = 0; i < v.size(); ++i)
      if (v[i] == t) return i;
    v.push_back(t);
    return (uint32_t)v.size() - 1;
  }
};
// A Sig as WebAssembly sees it: pointer arguments and results are i32.
FuncType wasm_type(const Sig& s, bool frame_arg) {
  FuncType f;
  for (size_t i = 0; i < s.args.size(); ++i)
    f.params.push_back(i < 32 && (s.ptr_args >> i & 1) ? kI32
                                                       : valtype(s.args[i]));
  if (frame_arg) f.params.push_back(kI32);
  if (s.ret != Type::Void)
    f.results.push_back(s.ptr_ret ? kI32 : valtype(s.ret));
  return f;
}

// --- one function
// -------------------------------------------------------------

class FnEmitter {
 public:
  FnEmitter(const Function& fn, const WasmOptions& o, TypeTable& types)
      : f_(fn), o_(o), types_(types) {}
  bool run(Buf& body, uint32_t* frame_bytes, WasmModule& stats,
           std::string* err);

 private:
  const Function& f_;
  const WasmOptions& o_;
  TypeTable& types_;
  std::string err_;
  Buf out_;

  // The CFG over reachable blocks.
  std::vector<uint32_t> order_;  // reverse postorder
  std::vector<uint32_t> rpo_;    // block -> index in order_, or kNone
  std::vector<uint32_t> idom_;
  std::vector<std::vector<uint32_t>> preds_, kids_;
  std::vector<uint8_t> header_, merge_;
  bool dispatch_ = false;

  // Locals.
  std::vector<uint32_t> local_;  // value -> local, or kNone
  std::vector<uint32_t> alloca_off_;
  uint32_t nparams_ = 0, frame_local_ = 0;
  uint32_t tmp_i32_ = 0, tmp_f64_ = 0, tmp_v128_ = 0;
  uint32_t group_count_[4] = {0, 0, 0, 0};
  int values_ = 0, shared_locals_ = 0;  // statistics

  // Labels from outermost to innermost: (block, is loop), or kNone for an
  // if and for the dispatch loop.
  struct Label {
    uint32_t block;
    bool loop;
  };
  std::vector<Label> labels_;

  bool fail(const std::string& m) {
    if (err_.empty()) err_ = m;
    return false;
  }
  void analyze();
  void assign_locals();
  uint32_t depth_of(uint32_t block, bool loop) {
    for (size_t i = labels_.size(); i-- > 0;)
      if (labels_[i].block == block && labels_[i].loop == loop)
        return (uint32_t)(labels_.size() - 1 - i);
    fail("internal: no label for a branch");
    return 0;
  }
  void open(uint8_t op, uint32_t block, bool loop) {
    out_.u8(op);
    out_.u8(0x40);
    labels_.push_back({block, loop});
  }
  void close() {
    out_.u8(0x0B);
    labels_.pop_back();
  }

  void get(uint32_t v);
  void set(uint32_t v);  // local.set, or drop for a value without a local
  void addr(const Inst& in, uint32_t* off);
  void inst(uint32_t id);
  void binary(const Inst& in);
  void unary(const Inst& in);
  void cmp(const Inst& in);
  void int_div(const Inst& in);
  void round(const Inst& in);
  void edge_moves(const Function::Edge& e);
  void structured();
  void dispatch();
};

bool FnEmitter::run(Buf& body, uint32_t* frame_bytes, WasmModule& stats,
                    std::string* err) {
  analyze();
  assign_locals();
  // Allocas (every one, placed or not, as the interpreter lays them out).
  // The sum is 64-bit and checked: each alloca may take up to
  // kMaxFrameBytes, so four of them would wrap a 32-bit total to 0, giving
  // a later alloca the first one's offset and the host a 0-byte frame.
  alloca_off_.assign(f_.insts.size(), 0);
  uint64_t frame = 0;
  for (uint32_t v = 0; v < f_.insts.size(); ++v) {
    const Inst& in = f_.insts[v];
    if (in.op != Op::Alloca) continue;
    frame = (frame + in.b - 1) / in.b * in.b;
    if (frame + in.a > kMaxFrameBytes) {
      if (err) *err = "stack frame larger than 1 GiB";
      return false;
    }
    alloca_off_[v] = (uint32_t)frame;
    frame += in.a;
  }
  *frame_bytes = (uint32_t)((frame + 15) / 16 * 16);
  // The arguments into the entry block's parameter locals.
  const std::vector<uint32_t>& ps = f_.blocks[0].params;
  for (size_t i = 0; i < ps.size(); ++i) {
    if (local_[ps[i]] == kNone) continue;
    out_.local_get((uint32_t)i);
    if (i < 32 && (f_.sig.ptr_args >> i & 1)) out_.u8(0xAD);  // extend_u
    out_.local_set(local_[ps[i]]);
  }
  if (dispatch_)
    dispatch();
  else
    structured();
  out_.u8(0x00);  // unreachable: every path has returned
  out_.u8(0x0B);
  if (!err_.empty()) {
    if (err) *err = err_;
    return false;
  }
  Buf decl;
  uint32_t groups = 0;
  for (int g = 0; g < 4; ++g) groups += group_count_[g] != 0;
  decl.uleb(groups);
  for (int g = 0; g < 4; ++g)
    if (group_count_[g]) {
      decl.uleb(group_count_[g]);
      decl.u8(kGroupType[g]);
    }
  // The JavaScript API's limit on one function body (V8 and SpiderMonkey
  // refuse a module with a larger one).
  constexpr size_t kMaxBody = 7654321;
  if (decl.b.size() + out_.b.size() > kMaxBody) {
    if (err)
      *err = "function body of " +
             std::to_string(decl.b.size() + out_.b.size()) +
             " bytes is over the WebAssembly limit of 7654321";
    return false;
  }
  body.uleb(decl.b.size() + out_.b.size());
  body.append(decl);
  body.append(out_);
  stats.dispatched += dispatch_;
  stats.values += values_;
  stats.locals += shared_locals_;
  return true;
}

void FnEmitter::analyze() {
  const size_t nb = f_.blocks.size();
  order_ = rpo(f_);
  idom_ = dominators(f_, order_);
  const DomOrder dom = dom_order(idom_, order_);
  rpo_.assign(nb, kNone);
  for (uint32_t i = 0; i < order_.size(); ++i) rpo_[order_[i]] = i;
  preds_.assign(nb, {});
  kids_.assign(nb, {});
  header_.assign(nb, 0);
  merge_.assign(nb, 0);
  std::vector<uint32_t> fwd_in(nb, 0);
  bool irreducible = false;
  for (uint32_t b : order_) {
    if (b != 0) kids_[idom_[b]].push_back(b);  // in reverse postorder
    const Inst& t = f_.insts[f_.blocks[b].insts.back()];
    Function::Edge e[2];
    const int n = t.op == Op::Ret ? 0 : f_.succs(t, e);
    for (int k = 0; k < n; ++k) {
      const uint32_t s = e[k].block;
      preds_[s].push_back(b);
      if (rpo_[s] <= rpo_[b]) {
        if (dom.dominates(s, b))
          header_[s] = 1;
        else
          irreducible = true;
      } else {
        ++fwd_in[s];
      }
    }
  }
  for (size_t b = 0; b < nb; ++b) merge_[b] = fwd_in[b] >= 2;
  dispatch_ = irreducible || o_.force_dispatch;
}

void FnEmitter::assign_locals() {
  const size_t ni = f_.insts.size(), nb = f_.blocks.size();
  // Positions in reverse postorder: a block's start, each instruction, and
  // its end.
  std::vector<uint32_t> start(nb, 0), end(nb, 0), pos(ni, 0),
      def_block(ni, kNone);
  uint32_t p = 0;
  for (uint32_t b : order_) {
    start[b] = p++;
    for (uint32_t v : f_.blocks[b].params) {
      pos[v] = start[b];
      def_block[v] = b;
    }
    for (uint32_t id : f_.blocks[b].insts) {
      pos[id] = p++;
      def_block[id] = b;
    }
    end[b] = p++;
  }
  // Uses in reachable blocks: (value, block, position).
  struct Use {
    uint32_t v, block, at;
  };
  std::vector<Use> uses;
  for (uint32_t b : order_)
    for (uint32_t id : f_.blocks[b].insts)
      for_each_operand(f_, f_.insts[id], [&](uint32_t u) {
        if (!f_.is_const(u)) uses.push_back({u, b, pos[id]});
      });
  std::stable_sort(uses.begin(), uses.end(),
                   [](const Use& a, const Use& b) { return a.v < b.v; });
  std::vector<uint32_t> lo(ni, kNone), hi(ni, 0);
  auto cover = [&](uint32_t v, uint32_t at) {
    lo[v] = std::min(lo[v], at);
    hi[v] = std::max(hi[v], at);
  };
  std::vector<uint32_t> live_in(nb, kNone), work;
  for (size_t i = 0; i < uses.size(); ++i) {
    const Use& u = uses[i];
    const uint32_t v = u.v;
    if (def_block[v] == kNone) continue;  // defined in an unreachable block
    if (lo[v] == kNone) cover(v, pos[v]);
    cover(v, u.at);
    if (u.block == def_block[v] || live_in[u.block] == v) continue;
    live_in[u.block] = v;
    cover(v, start[u.block]);
    work.push_back(u.block);
    while (!work.empty()) {
      const uint32_t b = work.back();
      work.pop_back();
      for (uint32_t x : preds_[b]) {
        cover(v, end[x]);
        if (x != def_block[v] && live_in[x] != v) {
          live_in[x] = v;
          cover(v, start[x]);
          work.push_back(x);
        }
      }
    }
  }
  // A block parameter is written at the end of each predecessor.
  for (uint32_t b : order_) {
    const Inst& t = f_.insts[f_.blocks[b].insts.back()];
    if (t.op == Op::Ret) continue;
    Function::Edge e[2];
    const int n = f_.succs(t, e);
    for (int k = 0; k < n; ++k)
      for (uint32_t q : f_.blocks[e[k].block].params)
        if (lo[q] != kNone) cover(q, pos[f_.blocks[b].insts.back()]);
  }
  // Linear scan with unlimited registers, per type group. Locals 0..
  // nparams_-1 are the function's parameters; then per group its scratch
  // locals, then its shared value locals.
  nparams_ = (uint32_t)f_.sig.args.size() + 1;
  frame_local_ = nparams_ - 1;
  std::vector<uint32_t> vs;
  for (uint32_t v = 0; v < ni; ++v)
    if (lo[v] != kNone) vs.push_back(v);
  std::sort(vs.begin(), vs.end(), [&](uint32_t a, uint32_t b) {
    return lo[a] != lo[b] ? lo[a] < lo[b] : a < b;
  });
  const uint32_t scratch[4] = {1, 0, 1, 1};  // dispatch label, Round temps
  std::vector<uint32_t> color(ni, kNone);
  uint32_t ncolor[4] = {0, 0, 0, 0};
  using Act = std::pair<uint32_t, uint32_t>;  // (hi, color)
  std::priority_queue<Act, std::vector<Act>, std::greater<Act>> active[4];
  std::vector<uint32_t> free_[4];
  for (uint32_t v : vs) {
    const int g = group(f_.insts[v].type);
    while (!active[g].empty() && active[g].top().first < lo[v]) {
      free_[g].push_back(active[g].top().second);
      active[g].pop();
    }
    uint32_t c;
    if (!free_[g].empty()) {
      c = free_[g].back();
      free_[g].pop_back();
    } else {
      c = ncolor[g]++;
    }
    color[v] = c;
    active[g].push({hi[v], c});
  }
  values_ = (int)vs.size();
  shared_locals_ = (int)(ncolor[0] + ncolor[1] + ncolor[2] + ncolor[3]);
  uint32_t base[4];
  uint32_t next = nparams_;
  for (int g = 0; g < 4; ++g) {
    base[g] = next;
    group_count_[g] = scratch[g] + ncolor[g];
    next += group_count_[g];
  }
  tmp_i32_ = base[0];
  tmp_f64_ = base[2];
  tmp_v128_ = base[3];
  local_.assign(ni, kNone);
  for (uint32_t v : vs) {
    const int g = group(f_.insts[v].type);
    local_[v] = base[g] + scratch[g] + color[v];
  }
}

// --- values
// ---------------------------------------------------------------------

void FnEmitter::get(uint32_t v) {
  const Inst& in = f_.insts[v];
  switch (in.op) {
    case Op::ConstI32:
      out_.i32c((int32_t)in.a);
      return;
    case Op::ConstI64:
      out_.i64c((int64_t)f_.const_bits(v));
      return;
    case Op::ConstF64:
      out_.f64c(f_.const_bits(v));
      return;
    default:
      break;
  }
  if (local_[v] == kNone) {
    fail("internal: value v" + std::to_string(v) + " has no local");
    return;
  }
  out_.local_get(local_[v]);
}

void FnEmitter::set(uint32_t v) {
  if (local_[v] != kNone)
    out_.local_set(local_[v]);
  else
    out_.u8(0x1A);  // drop
}

// Leaves the i32 address on the stack (*off, the memarg offset, is 0).
void FnEmitter::addr(const Inst& in, uint32_t* off) {
  *off = 0;
  get(in.a);
  out_.u8(0xA7);  // i32.wrap_i64
  if (is_indexed(in)) {
    get(in.b);
    out_.u8(0xA7);
    if (in.aux) {
      out_.i32c(in.aux);
      out_.u8(0x74);  // i32.shl
    }
    out_.u8(0x6A);  // i32.add
    return;
  }
  // The displacement goes in with i32.add, which wraps as the address
  // arithmetic does; a memarg offset would be added without wrapping.
  const int32_t disp = (int32_t)in.b;
  if (disp != 0) {
    out_.i32c(disp);
    out_.u8(0x6A);
  }
}

// --- instructions
// -----------------------------------------------------------------

void FnEmitter::binary(const Inst& in) {
  const Type t = in.type;
  if (in.op == Op::Div && (t == Type::I32 || t == Type::I64)) {
    int_div(in);
    return;
  }
  if (t == Type::I64V && (in.op == Op::Shl || in.op == Op::Lshr)) {
    // The count is a constant i64 (verify), taken modulo 64 as here.
    get(in.a);
    out_.i32c((int32_t)(f_.const_bits(in.b) & 63));
    out_.simd(in.op == Op::Shl ? 203 : 205);
    return;
  }
  get(in.a);
  get(in.b);
  switch (t) {
    case Type::I32: {
      static const uint8_t ops[] = {0x6A, 0x6B, 0x6C, 0,    0x71,
                                    0x72, 0x73, 0x74, 0x76, 0x75};
      out_.u8(ops[(int)in.op - (int)Op::Add]);
      return;
    }
    case Type::I64: {
      static const uint8_t ops[] = {0x7C, 0x7D, 0x7E, 0,    0x83,
                                    0x84, 0x85, 0x86, 0x88, 0x87};
      out_.u8(ops[(int)in.op - (int)Op::Add]);
      return;
    }
    case Type::F64: {
      static const uint8_t ops[] = {0xA0, 0xA1, 0xA2, 0xA3};
      out_.u8(ops[(int)in.op - (int)Op::Add]);
      return;
    }
    case Type::F64V: {
      static const uint32_t ops[] = {240, 241, 242, 243};
      out_.simd(ops[(int)in.op - (int)Op::Add]);
      return;
    }
    default:  // I64V, MV
      switch (in.op) {
        case Op::Add:
          out_.simd(206);
          return;
        case Op::Sub:
          out_.simd(209);
          return;
        case Op::And:
          out_.simd(78);
          return;
        case Op::Or:
          out_.simd(80);
          return;
        case Op::Xor:
          out_.simd(81);
          return;
        default:
          fail(std::string("no WebAssembly form for ") + op_name(in.op) + " " +
               type_name(t));
          return;
      }
  }
}

// Div by zero gives 0 and MIN / -1 gives MIN; WebAssembly traps on both,
// so the divisor becomes 1 there: b == 0 ? 0 : a / (bad ? 1 : b).
void FnEmitter::int_div(const Inst& in) {
  const bool w = in.type == Type::I64;
  auto c = [&](int64_t x) {
    if (w)
      out_.i64c(x);
    else
      out_.i32c((int32_t)x);
  };
  const uint8_t eqz = w ? 0x50 : 0x45, eq = w ? 0x51 : 0x46;
  c(0);
  get(in.a);
  c(1);
  get(in.b);
  get(in.b);
  out_.u8(eqz);
  get(in.a);
  c(w ? INT64_MIN : INT32_MIN);
  out_.u8(eq);
  get(in.b);
  c(-1);
  out_.u8(eq);
  out_.u8(0x71);             // i32.and
  out_.u8(0x72);             // i32.or
  out_.u8(0x1B);             // select: the divisor
  out_.u8(w ? 0x7F : 0x6D);  // div_s
  get(in.b);
  out_.u8(eqz);
  out_.u8(0x1B);
}

// Round half away from zero: t = trunc(x); |x - t| >= 0.5 ? t + copysign(1,
// x) : t. x - t is exact, and so is t + 1 wherever |x - t| can be 0.5.
void FnEmitter::round(const Inst& in) {
  if (in.type == Type::F64) {
    get(in.a);
    out_.u8(0x9D);  // f64.trunc
    out_.local_set(tmp_f64_);
    out_.local_get(tmp_f64_);
    out_.f64c(0x3FF0000000000000ull);
    get(in.a);
    out_.u8(0xA6);  // f64.copysign
    out_.u8(0xA0);
    out_.local_get(tmp_f64_);
    get(in.a);
    out_.local_get(tmp_f64_);
    out_.u8(0xA1);
    out_.u8(0x99);  // f64.abs
    out_.f64c(0x3FE0000000000000ull);
    out_.u8(0x66);  // f64.ge
    out_.u8(0x1B);
    return;
  }
  const uint64_t sign = 0x8000000000000000ull, one = 0x3FF0000000000000ull,
                 half = 0x3FE0000000000000ull;
  get(in.a);
  out_.simd(122);  // f64x2.trunc
  out_.local_set(tmp_v128_);
  out_.local_get(tmp_v128_);
  get(in.a);
  out_.v128c(sign, sign);
  out_.simd(78);  // and
  out_.v128c(one, one);
  out_.simd(80);   // or: copysign(1, x)
  out_.simd(240);  // f64x2.add
  out_.local_get(tmp_v128_);
  get(in.a);
  out_.local_get(tmp_v128_);
  out_.simd(241);
  out_.simd(236);  // f64x2.abs
  out_.v128c(half, half);
  out_.simd(76);  // f64x2.ge
  out_.simd(82);  // bitselect
}

void FnEmitter::unary(const Inst& in) {
  const Type t = in.type;
  if (in.op == Op::Round) {
    round(in);
    return;
  }
  if (in.op == Op::Neg && (t == Type::I32 || t == Type::I64)) {
    if (t == Type::I32)
      out_.i32c(0);
    else
      out_.i64c(0);
    get(in.a);
    out_.u8(t == Type::I32 ? 0x6B : 0x7D);
    return;
  }
  get(in.a);
  if (t == Type::F64) {
    switch (in.op) {
      case Op::Neg:
        out_.u8(0x9A);
        return;
      case Op::Abs:
        out_.u8(0x99);
        return;
      case Op::Sqrt:
        out_.u8(0x9F);
        return;
      case Op::Floor:
        out_.u8(0x9C);
        return;
      case Op::Ceil:
        out_.u8(0x9B);
        return;
      case Op::Trunc:
        out_.u8(0x9D);
        return;
      case Op::RoundEven:
        out_.u8(0x9E);
        return;
      default:
        break;
    }
  } else if (t == Type::F64V) {
    switch (in.op) {
      case Op::Neg:
        out_.simd(237);
        return;
      case Op::Abs:
        out_.simd(236);
        return;
      case Op::Sqrt:
        out_.simd(239);
        return;
      case Op::Floor:
        out_.simd(117);
        return;
      case Op::Ceil:
        out_.simd(116);
        return;
      case Op::Trunc:
        out_.simd(122);
        return;
      case Op::RoundEven:
        out_.simd(148);
        return;
      default:
        break;
    }
  }
  fail(std::string("no WebAssembly form for ") + op_name(in.op) + " " +
       type_name(t));
}

void FnEmitter::cmp(const Inst& in) {
  const Type st = f_.insts[in.a].type;
  const Cond c = (Cond)in.aux;
  if (st == Type::F64 || st == Type::F64V) {
    const bool v = st == Type::F64V;
    if (c == Cond::Ord || c == Cond::Uno) {
      // Ord: a == a && b == b; Uno: a != a || b != b.
      const bool ord = c == Cond::Ord;
      for (uint32_t x : {in.a, in.b}) {
        get(x);
        get(x);
        if (v)
          out_.simd(ord ? 71 : 72);
        else
          out_.u8(ord ? 0x61 : 0x62);
      }
      if (v)
        out_.simd(ord ? 78 : 80);
      else
        out_.u8(ord ? 0x71 : 0x72);
      return;
    }
    get(in.a);
    get(in.b);
    // Eq, Ne, Lt, Le, Gt, Ge
    static const uint8_t s[] = {0x61, 0x62, 0x63, 0x65, 0x64, 0x66};
    static const uint32_t w[] = {71, 72, 73, 75, 74, 76};
    if ((int)c > (int)Cond::Ge) {
      fail("unsigned compare of f64");
      return;
    }
    if (v)
      out_.simd(w[(int)c]);
    else
      out_.u8(s[(int)c]);
    return;
  }
  get(in.a);
  get(in.b);
  // Eq, Ne, Lt, Le, Gt, Ge, Ult, Ule, Ugt, Uge
  static const uint8_t i32ops[] = {0x46, 0x47, 0x48, 0x4C, 0x4A,
                                   0x4E, 0x49, 0x4D, 0x4B, 0x4F};
  static const uint8_t i64ops[] = {0x51, 0x52, 0x53, 0x57, 0x55,
                                   0x59, 0x54, 0x58, 0x56, 0x5A};
  if ((int)c > (int)Cond::Uge) {
    fail("Ord/Uno compare of integers");
    return;
  }
  out_.u8(st == Type::I32 ? i32ops[(int)c] : i64ops[(int)c]);
}

void FnEmitter::inst(uint32_t id) {
  const Inst& in = f_.insts[id];
  switch (in.op) {
    case Op::Param:
    case Op::ConstI32:
    case Op::ConstI64:
    case Op::ConstF64:
      return;  // parameters have locals; constants are built at each use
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
      if (local_[id] == kNone) return;  // dead and pure
      binary(in);
      break;
    case Op::Neg:
    case Op::Abs:
    case Op::Sqrt:
    case Op::Floor:
    case Op::Ceil:
    case Op::Trunc:
    case Op::Round:
    case Op::RoundEven:
      if (local_[id] == kNone) return;
      unary(in);
      break;
    case Op::Fma:
      fail("internal: Fma survived legalization");
      return;
    case Op::Cmp:
      if (local_[id] == kNone) return;
      cmp(in);
      break;
    case Op::Select:
      if (local_[id] == kNone) return;
      get(in.b);
      get(in.c);
      get(in.a);
      out_.u8(0x1B);
      break;
    case Op::Bitcast: {
      if (local_[id] == kNone) return;
      get(in.a);
      const Type from = f_.insts[in.a].type;
      if (in.type == Type::I64 && from == Type::F64)
        out_.u8(0xBD);
      else if (in.type == Type::F64 && from == Type::I64)
        out_.u8(0xBF);
      break;  // vector to vector: the same v128
    }
    case Op::Sext:
    case Op::Zext:
    case Op::Narrow:
    case Op::I32ToF64:
    case Op::I64ToF64:
      if (local_[id] == kNone) return;
      get(in.a);
      out_.u8(in.op == Op::Sext       ? 0xAC
              : in.op == Op::Zext     ? 0xAD
              : in.op == Op::Narrow   ? 0xA7
              : in.op == Op::I32ToF64 ? 0xB7
                                      : 0xB9);
      break;
    case Op::F64ToI32:
    case Op::F64ToI64: {
      // NaN and out-of-range inputs give MIN: the saturating truncation
      // where the input is in range, else MIN.
      if (local_[id] == kNone) return;
      const bool w = in.op == Op::F64ToI64;
      get(in.a);
      out_.u8(0xFC);
      out_.uleb(w ? 6 : 2);  // i64/i32.trunc_sat_f64_s
      if (w)
        out_.i64c(INT64_MIN);
      else
        out_.i32c(INT32_MIN);
      get(in.a);
      double lo = w ? -9223372036854775808.0 : -2147483649.0;
      double hi = w ? 9223372036854775808.0 : 2147483648.0;
      uint64_t lb, hb;
      std::memcpy(&lb, &lo, 8);
      std::memcpy(&hb, &hi, 8);
      out_.f64c(lb);
      out_.u8(w ? 0x66 : 0x64);  // x >= -2^63 / x > -2^31 - 1
      get(in.a);
      out_.f64c(hb);
      out_.u8(0x63);  // x < hi
      out_.u8(0x71);
      out_.u8(0x1B);
      break;
    }
    case Op::Load:
    case Op::Load8Z:
    case Op::Load16Z: {
      uint32_t off;
      addr(in, &off);
      if (in.op == Op::Load8Z) {
        out_.mem(0x2D, 0, off);
      } else if (in.op == Op::Load16Z) {
        out_.mem(0x2F, 1, off);
      } else {
        switch (in.type) {
          case Type::I32:
            out_.mem(0x28, 2, off);
            break;
          case Type::I64:
            out_.mem(0x29, 3, off);
            break;
          case Type::F64:
            out_.mem(0x2B, 3, off);
            break;
          default:
            out_.simd_mem(0, off);
            break;
        }
      }
      break;
    }
    case Op::Store:
    case Op::Store8:
    case Op::Store16: {
      uint32_t off;
      addr(in, &off);
      get(in.c);
      if (in.op == Op::Store8) {
        out_.mem(0x3A, 0, off);
      } else if (in.op == Op::Store16) {
        out_.mem(0x3B, 1, off);
      } else {
        switch (f_.insts[in.c].type) {
          case Type::I32:
            out_.mem(0x36, 2, off);
            break;
          case Type::I64:
            out_.mem(0x37, 3, off);
            break;
          case Type::F64:
            out_.mem(0x39, 3, off);
            break;
          default:
            out_.simd_mem(11, off);
            break;
        }
      }
      return;
    }
    case Op::Alloca:
      if (local_[id] == kNone) return;
      out_.local_get(frame_local_);
      if (alloca_off_[id]) {
        out_.i32c((int32_t)alloca_off_[id]);
        out_.u8(0x6A);
      }
      out_.u8(0xAD);  // i64.extend_i32_u
      break;
    case Op::Call: {
      const Sig& sig = f_.sigs[in.c];
      const uint32_t* a = f_.call_args(in);
      for (uint32_t i = 0; i < in.b; ++i) {
        get(a[i]);
        if (i < 32 && (sig.ptr_args >> i & 1)) out_.u8(0xA7);
      }
      const void* target = f_.call_target(in);
      out_.i32c((int32_t)(o_.table_index ? o_.table_index(target, o_.user)
                                         : (uint32_t)(uintptr_t)target));
      out_.u8(0x11);  // call_indirect
      out_.uleb(types_.index(wasm_type(sig, false)));
      out_.u8(0x00);  // table 0
      if (in.type == Type::Void) return;
      if (sig.ptr_ret) out_.u8(0xAD);
      break;
    }
    case Op::Vsplat:
      if (local_[id] == kNone) return;
      get(in.a);
      out_.simd(in.type == Type::F64V ? 20 : 18);
      break;
    case Op::Vextract:
      if (local_[id] == kNone) return;
      get(in.a);
      out_.simd(in.type == Type::F64 ? 33 : 29);
      out_.u8(in.aux);
      break;
    case Op::Vinsert:
      if (local_[id] == kNone) return;
      get(in.a);
      get(in.b);
      out_.simd(in.type == Type::F64V ? 34 : 30);
      out_.u8(in.aux);
      break;
    case Op::Vgather: {
      const int32_t disp = (int32_t)in.c;
      out_.simd(12);  // v128.const 0
      for (int k = 0; k < 16; ++k) out_.u8(0);
      for (int l = 0; l < 2; ++l) {
        get(in.a);
        get(in.b);
        out_.simd(29);  // i64x2.extract_lane
        out_.u8((uint8_t)l);
        if (in.aux > 0) {
          out_.i64c(in.aux);
          out_.u8(0x86);  // i64.shl
        }
        out_.u8(0x7C);  // i64.add
        if (disp != 0) {
          out_.i64c((int64_t)disp);
          out_.u8(0x7C);  // i64.add
        }
        out_.u8(0xA7);  // i32.wrap_i64
        out_.mem(in.type == Type::F64V ? 0x2B : 0x29, 3, 0);
        out_.simd(in.type == Type::F64V ? 34 : 30);  // replace_lane
        out_.u8((uint8_t)l);
      }
      if (local_[id] == kNone) {
        out_.u8(0x1A);  // drop unused result after executing loads
        return;
      }
      break;
    }
    case Op::Vselect:
      if (local_[id] == kNone) return;
      get(in.b);
      get(in.c);
      get(in.a);
      out_.simd(82);
      break;
    case Op::Vhadd:
      if (local_[id] == kNone) return;
      get(in.a);
      out_.simd(33);
      out_.u8(0);
      get(in.a);
      out_.simd(33);
      out_.u8(1);
      out_.u8(0xA0);
      break;
    case Op::Vany:
    case Op::Vall:
    case Op::Vmovemask:
      if (local_[id] == kNone) return;
      get(in.a);
      out_.simd(in.op == Op::Vany ? 83 : in.op == Op::Vall ? 195 : 196);
      break;
    case Op::TrapIf:
      get(in.a);
      out_.u8(0x04);
      out_.u8(0x40);
      // The function's WebAssembly result: a pointer result is an i32.
      if (f_.sig.ret == Type::I64 && !f_.sig.ptr_ret)
        out_.i64c((int64_t)(int32_t)in.b);
      else
        out_.i32c((int32_t)in.b);
      out_.u8(0x0F);  // return
      out_.u8(0x0B);
      return;
    case Op::Br:
    case Op::BrCond:
    case Op::Ret:
    case Op::NumOps:
      fail("internal: terminator in the body");
      return;
  }
  set(id);
}

// The parallel copy of an edge: every argument onto the stack, then the
// parameters from the top down.
void FnEmitter::edge_moves(const Function::Edge& e) {
  const std::vector<uint32_t>& ps = f_.blocks[e.block].params;
  for (uint32_t i = 0; i < e.n; ++i) get(e.args[i]);
  for (uint32_t i = e.n; i-- > 0;) set(ps[i]);
}

// --- control flow
// ----------------------------------------------------------------

void FnEmitter::structured() {
  // An explicit stack of tasks instead of recursion: the dominator tree of
  // a long chain of blocks is as deep as the chain.
  enum Kind : uint8_t { DoTree, NodeWithin, Body, Edge, Else, End };
  struct Task {
    Kind k;
    uint32_t a, b;
  };
  std::vector<std::vector<uint32_t>> merges(f_.blocks.size());
  for (uint32_t x : order_)
    for (size_t i = kids_[x].size(); i-- > 0;)  // decreasing postorder
      if (merge_[kids_[x][i]]) merges[x].push_back(kids_[x][i]);
  std::vector<Task> tasks{{DoTree, 0, 0}};
  while (!tasks.empty() && err_.empty()) {
    const Task t = tasks.back();
    tasks.pop_back();
    switch (t.k) {
      case DoTree:
        if (header_[t.a]) {
          open(0x03, t.a, true);
          tasks.push_back({End, 0, 0});
        }
        tasks.push_back({NodeWithin, t.a, 0});
        break;
      case NodeWithin: {
        const std::vector<uint32_t>& ys = merges[t.a];
        if (t.b == ys.size()) {
          tasks.push_back({Body, t.a, 0});
          break;
        }
        const uint32_t y = ys[t.b];
        open(0x02, y, false);
        tasks.push_back({DoTree, y, 0});
        tasks.push_back({End, 0, 0});
        tasks.push_back({NodeWithin, t.a, t.b + 1});
        break;
      }
      case Body: {
        const std::vector<uint32_t>& is = f_.blocks[t.a].insts;
        for (size_t i = 0; i + 1 < is.size(); ++i) inst(is[i]);
        const Inst& term = f_.insts[is.back()];
        if (term.op == Op::Ret) {
          if (term.a != kNone) {
            get(term.a);
            if (f_.sig.ptr_ret) out_.u8(0xA7);
          }
          out_.u8(0x0F);
        } else if (term.op == Op::Br) {
          tasks.push_back({Edge, t.a, 0});
        } else {
          get(term.a);
          open(0x04, kNone, false);
          tasks.push_back({End, 0, 0});
          tasks.push_back({Edge, t.a, 1});
          tasks.push_back({Else, 0, 0});
          tasks.push_back({Edge, t.a, 0});
        }
        break;
      }
      case Edge: {
        const Inst& term = f_.insts[f_.blocks[t.a].insts.back()];
        Function::Edge e[2];
        f_.succs(term, e);
        const Function::Edge& ed = e[t.b];
        edge_moves(ed);
        const uint32_t s = ed.block;
        if (rpo_[s] <= rpo_[t.a]) {
          out_.u8(0x0C);
          out_.uleb(depth_of(s, true));
        } else if (merge_[s]) {
          out_.u8(0x0C);
          out_.uleb(depth_of(s, false));
        } else {
          tasks.push_back({DoTree, s, 0});
        }
        break;
      }
      case Else:
        out_.u8(0x05);
        break;
      case End:
        close();
        break;
    }
  }
}

// One loop around a br_table over every block:
//   loop  block_{n-1} ... block_0  br_table(label)  end <block 0> ...
//   end <block n-1>  end
// A branch sets the label and continues the loop.
void FnEmitter::dispatch() {
  const uint32_t n = (uint32_t)order_.size();
  out_.i32c(0);  // the entry is first in reverse postorder
  out_.local_set(tmp_i32_);
  open(0x03, kNone, true);
  for (uint32_t k = n; k-- > 0;) open(0x02, order_[k], false);
  out_.local_get(tmp_i32_);
  out_.u8(0x0E);  // br_table
  out_.uleb(n);
  for (uint32_t k = 0; k < n; ++k) out_.uleb(k);
  out_.uleb(n - 1);
  auto jump = [&](const Function::Edge& e) {
    edge_moves(e);
    out_.i32c((int32_t)rpo_[e.block]);
    out_.local_set(tmp_i32_);
    out_.u8(0x0C);
    out_.uleb(depth_of(kNone, true));
  };
  for (uint32_t k = 0; k < n && err_.empty(); ++k) {
    close();
    const uint32_t b = order_[k];
    const std::vector<uint32_t>& is = f_.blocks[b].insts;
    for (size_t i = 0; i + 1 < is.size(); ++i) inst(is[i]);
    const Inst& term = f_.insts[is.back()];
    if (term.op == Op::Ret) {
      if (term.a != kNone) {
        get(term.a);
        if (f_.sig.ptr_ret) out_.u8(0xA7);
      }
      out_.u8(0x0F);
      continue;
    }
    Function::Edge e[2];
    const int ne = f_.succs(term, e);
    if (ne == 1) {
      jump(e[0]);
      continue;
    }
    get(term.a);
    open(0x04, kNone, false);
    jump(e[0]);
    out_.u8(0x05);
    jump(e[1]);
    close();
  }
  close();  // the loop
}

}  // namespace

std::vector<WasmBuiltin> wasm_builtins() {
  const Target t = Target::wasm_simd128();
  const void* fma = legalize_helper(Op::Fma, t);
  return {{"fma", fma, Sig{Type::F64, {Type::F64, Type::F64, Type::F64}}}};
}

bool compile_wasm(const std::vector<WasmFunc>& fns, const WasmOptions& opt,
                  WasmModule& out, std::string* err) {
  out = WasmModule();
  const Target target = Target::wasm_simd128();
  TypeTable types;
  std::vector<uint32_t> fn_type;
  Buf code;
  code.uleb(fns.size());
  bool calls = false;
  for (const WasmFunc& wf : fns) {
    if (!wf.fn || wf.fn->lanes != target.lanes) {
      if (err) *err = "a WebAssembly function has W = 2";
      return false;
    }
    if (!verify(*wf.fn, err)) return false;
    Function fn = *wf.fn;
    if (opt.optimize) {
      // Locals are not registers, so the default budget is well past a
      // register file's. It stays finite because every call in a loop
      // (in a cold block) reloads each promoted word after it: 200 words
      // around 200 calls make a body of 1.5 MB.
      OptOptions passes = opt.passes;
      for (int& b : passes.promote_budget)
        if (b < 0) b = 64;
      optimize(fn, passes);
      if (opt.verify_each && !verify(fn, err)) {
        if (err) *err = wf.name + ": post-optimize: " + *err;
        return false;
      }
    }
    if (!legalize(fn, target)) {
      if (err) *err = "no helper functions for WebAssembly";
      return false;
    }
    if (opt.verify_each && !verify(fn, err)) {
      if (err) *err = wf.name + ": post-legalize: " + *err;
      return false;
    }
    // The calls that can run: FnEmitter emits the reachable blocks only.
    for (uint32_t b : rpo(fn))
      for (uint32_t id : fn.blocks[b].insts)
        calls |= fn.insts[id].op == Op::Call;
    fn_type.push_back(types.index(wasm_type(fn.sig, true)));
    FnEmitter em(fn, opt, types);
    uint32_t frame = 0;
    std::string e;
    if (!em.run(code, &frame, out, &e)) {
      if (err) *err = wf.name + ": " + e;
      return false;
    }
    out.frame_bytes.push_back(frame);
  }
  Buf m;
  m.b = {0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00};
  Buf ty;
  ty.uleb(types.v.size());
  for (const FuncType& t : types.v) {
    ty.u8(0x60);
    ty.uleb(t.params.size());
    ty.b.insert(ty.b.end(), t.params.begin(), t.params.end());
    ty.uleb(t.results.size());
    ty.b.insert(ty.b.end(), t.results.begin(), t.results.end());
  }
  m.section(1, ty);
  Buf im;
  im.uleb(calls ? 2 : 1);
  im.name("env");
  im.name("memory");
  im.u8(0x02);  // memory, no maximum, at least 0 pages
  im.u8(0x00);
  im.uleb(0);
  if (calls) {
    im.name("env");
    im.name("table");
    im.u8(0x01);  // table of funcref, at least 0 entries
    im.u8(0x70);
    im.u8(0x00);
    im.uleb(0);
  }
  m.section(2, im);
  Buf fs;
  fs.uleb(fn_type.size());
  for (uint32_t t : fn_type) fs.uleb(t);
  m.section(3, fs);
  Buf ex;
  ex.uleb(fns.size());
  for (size_t k = 0; k < fns.size(); ++k) {
    ex.name(fns[k].name);
    ex.u8(0x00);
    ex.uleb(k);
  }
  m.section(7, ex);
  m.section(10, code);
  out.bytes = std::move(m.b);
  return true;
}

}  // namespace veclift
