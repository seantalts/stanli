// veclift IR: a flat-arena SSA form with basic blocks and block
// parameters (in the style of Cranelift), scalar types i32/i64/f64 and
// vector types whose width W is the target's f64 lane count.
//
// Every instruction is 16 bytes in one array (Function::insts); a value is
// the index of the instruction that defines it. Operands that do not fit
// in the three 32-bit fields (call arguments, branch arguments, 64-bit
// constants) live in Function::extra.
//
// Semantics are fixed so that every backend and the interpreter give the
// same bits (see semantics.hpp for the scalar rules):
// - f64 arithmetic is IEEE 754 binary64, round to nearest even, no
//   contraction: a multiply-add is fused only when written as Fma.
// - NaN payloads and NaN signs are unspecified. Everything else, including
//   the sign of zero, is exact.
// - Integer arithmetic wraps. Div by zero gives 0 and MIN / -1 gives MIN.
//   Shift counts are taken modulo the bit width.
// - F64ToI32/F64ToI64 truncate; NaN and out-of-range inputs give the
//   minimum integer (0x80000000 / 0x8000000000000000).
// - An i32 in a register has unspecified upper bits; every i32 op ignores
//   them.
// - Vector ops are lane-wise. A mask (mv) lane is all ones (true) or all
//   zeros. Compares and mask logic always produce such masks; a mask made
//   by Bitcast from i64v must be one too, or Vselect, Vany and Vall are
//   undefined (backends test the sign bit, a single bit or the whole lane).
//   Vhadd sums lanes by halving: v = lo + hi lane-wise until one lane is
//   left (W=2: l0+l1; W=4: (l0+l2)+(l1+l3)).
// - Allocas are private stack slots of at most 16-byte alignment, valid
//   until the function returns.
// - Memory tags (MemTag) are promises that the builder makes about memory;
//   a program that breaks one is undefined. With no tags, every access may
//   alias every other one, and a call may read and write any memory except
//   private allocas. The tags:
//   * alias class (1..kMaxAliasClass; 0 is "any"): for the whole call of
//     the function, each nonzero class names a region of memory, and the
//     regions of different classes share no byte. Every access of class c
//     touches only c's region, including accesses on paths that the call
//     does not take: the optimizer may move a load of class c, or write a
//     word of class c back, across accesses of other classes on any path.
//     (Two arms that use different classes for the same address in one
//     call break this, even if only one arm runs.)
//   * readonly (loads): no store and no call writes the bytes that the
//     load reads while the function runs, so the load gives the same value
//     wherever it runs.
//   * movable: the address is readable (and, for a store, writable)
//     wherever the access's operands are defined, and nothing else (no
//     other thread) uses it while the function runs. A load may then run
//     earlier than written, or on a path that did not run it, and a word
//     may be written back with the value that it holds. When optimize()
//     moves the code that computes an access's base or index to an
//     earlier block, it clears the access's movable tag.
//   * nomem (calls): the callee is a deterministic function of its
//     arguments (such as log) that reads and writes no memory that the
//     function can see, so GVN may merge dominated duplicate calls; DCE
//     and LICM still keep calls in place in case the callee can throw.
#ifndef VECLIFT_IR_HPP
#define VECLIFT_IR_HPP

#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace veclift {

enum class Type : uint8_t { Void, I32, I64, F64, F64V, I64V, MV };
constexpr int kNumTypes = 7;
inline bool is_vector(Type t) {
  return t == Type::F64V || t == Type::I64V || t == Type::MV;
}
inline bool is_float(Type t) { return t == Type::F64 || t == Type::F64V; }
inline bool is_int_scalar(Type t) { return t == Type::I32 || t == Type::I64; }
// The register class a value lives in: 0 general purpose, 1 FP/vector.
inline int reg_class(Type t) { return is_int_scalar(t) ? 0 : 1; }
const char* type_name(Type t);

#define VECLIFT_OPS(X) \
  X(Param)             \
  X(ConstI32)          \
  X(ConstI64)          \
  X(ConstF64)          \
  X(Add)               \
  X(Sub)               \
  X(Mul)               \
  X(Div)               \
  X(And)               \
  X(Or)                \
  X(Xor)               \
  X(Shl)               \
  X(Lshr)              \
  X(Ashr)              \
  X(Neg)               \
  X(Abs)               \
  X(Sqrt)              \
  X(Floor)             \
  X(Ceil)              \
  X(Trunc)             \
  X(Round)             \
  X(RoundEven)         \
  X(Fma)               \
  X(Cmp)               \
  X(Select)            \
  X(Bitcast)           \
  X(Sext)              \
  X(Zext)              \
  X(Narrow)            \
  X(I32ToF64)          \
  X(I64ToF64)          \
  X(F64ToI32)          \
  X(F64ToI64)          \
  X(Load)              \
  X(Load8Z)            \
  X(Load16Z)           \
  X(Store)             \
  X(Store8)            \
  X(Store16)           \
  X(Alloca)            \
  X(Call)              \
  X(Vsplat)            \
  X(Vextract)          \
  X(Vinsert)           \
  X(Vselect)           \
  X(Vgather)           \
  X(Vhadd)             \
  X(Vany)              \
  X(Vall)              \
  X(Vmovemask)         \
  X(Br)                \
  X(BrCond)            \
  X(Ret)               \
  X(TrapIf)

enum class Op : uint8_t {
#define VECLIFT_ENUM(n) n,
  VECLIFT_OPS(VECLIFT_ENUM)
#undef VECLIFT_ENUM
      NumOps
};
const char* op_name(Op op);

// Compare conditions. For integers Lt..Ge are signed and Ult..Uge
// unsigned. For f64: Eq, Lt, Le, Gt, Ge are false when either side is
// NaN; Ne is true then (C's !=); Ord/Uno test for NaN.
enum class Cond : uint8_t {
  Eq,
  Ne,
  Lt,
  Le,
  Gt,
  Ge,
  Ult,
  Ule,
  Ugt,
  Uge,
  Ord,
  Uno
};
const char* cond_name(Cond c);

// Fma variants (aux): MulAdd a*b+c, MulSub a*b-c, NegMulAdd -(a*b)+c,
// NegMulSub -(a*b)-c, each rounded once.
enum class FmaKind : uint8_t { MulAdd, MulSub, NegMulAdd, NegMulSub };

constexpr uint32_t kNone = 0xFFFFFFFFu;

// The largest stack frame of a function, in bytes: no Alloca may ask for
// more, and every backend refuses a function whose frame (its allocas, and
// spill slots where there are any) is larger. Offsets within the frame then
// fit in 31 bits with room to spare.
constexpr uint32_t kMaxFrameBytes = 1u << 30;

struct Value {
  uint32_t id = kNone;
  bool valid() const { return id != kNone; }
  friend bool operator==(Value a, Value b) { return a.id == b.id; }
  friend bool operator!=(Value a, Value b) { return a.id != b.id; }
};
struct Block {
  uint32_t id = kNone;
};

// One instruction (16 bytes). Field use by op:
//   Param      a = block, b = index
//   ConstI32   a = bits;  ConstI64/ConstF64: a = low, b = high 32 bits
//   unary      a;  binary a, b;  Fma a, b, c (aux = FmaKind)
//   Cmp        a, b (aux = Cond)        Select   a = cond (i32), b, c
//   Vselect    a = mask, b, c           Vextract a (aux = lane)
//   Vgather    a = base (i64), b = idx (i64v), c = int32 disp,
//              aux = log2_scale (0..3), aux2 = MemTag bits (never
//              kMemIndexed); lane l reads 8 bytes at
//              base + (idx[l] << aux) + (int32_t)c into F64V or I64V
//   Vinsert    a = vector, b = scalar (aux = lane)
//   Vmovemask  a = mask (mv); result i32 with bit k = bit 63 (sign bit) of
//              lane k (upper bits 0), even for non-canonical masks.
//   Load       a = base; aux2 & kMemIndexed: b = index (scaled by
//              1 << aux), else b = int32 displacement. The rest of aux2
//              holds the MemTag: kMemReadonly, kMemMovable and the alias
//              class in bits 3-7 (mem_tag/set_mem_tag).
//   Load8Z     as Load, zero-extended 8-bit load (result i32)
//   Load16Z    as Load, zero-extended 16-bit load (result i32)
//   Store      as Load, c = the stored value (type is that value's type);
//              never kMemReadonly
//   Store8     as Store, stores the low 8 bits of i32 c (never kMemReadonly)
//   Store16    as Store, stores the low 16 bits of i32 c (never kMemReadonly)
//   Alloca     a = bytes, b = alignment (result i64: a frame address)
//   Call       a = offset in extra of {fn low, fn high, args...},
//              b = argument count, c = signature index; aux2 = kCallNoMem
//              or 0
//   Br         a = target block, b = extra offset of args, c = count
//   BrCond     a = cond (i32), b = extra offset of
//              {true block, n, args..., false block, n, args...}
//   Ret        a = value or kNone
//   TrapIf     a = cond (i32), b = an int32 exit code (not a value): when
//              cond is nonzero the function returns the code (sign-extended
//              to an i64 return type); otherwise execution goes on in the
//              same block. A cold exit with no CFG edge, so that many
//              checks need no shared failure block.
struct Inst {
  Op op = Op::Param;
  Type type = Type::Void;  // result type (Store: the stored type)
  uint8_t aux = 0;
  uint8_t aux2 = 0;
  uint32_t a = kNone, b = kNone, c = kNone;
};
static_assert(sizeof(Inst) == 16, "Inst is 16 bytes");

// Load/Store aux2 bits. Bit 0 is the addressing mode; bits 1-7 the MemTag.
constexpr uint8_t kMemIndexed = 1;
constexpr uint8_t kMemReadonly = 2;  // loads only
constexpr uint8_t kMemMovable = 4;
constexpr int kAliasShift = 3;
constexpr uint8_t kMaxAliasClass = 31;
// Call aux2: the callee touches no memory that the function can see.
constexpr uint8_t kCallNoMem = 1;

// What the builder promises about one memory access (see the top of this
// file). The default promises nothing.
struct MemTag {
  uint8_t alias = 0;  // 0: may alias anything; else 1..kMaxAliasClass
  bool readonly = false;
  bool movable = false;
};
inline MemTag mem_tag(const Inst& in) {
  return MemTag{(uint8_t)(in.aux2 >> kAliasShift),
                (in.aux2 & kMemReadonly) != 0, (in.aux2 & kMemMovable) != 0};
}
inline uint8_t mem_tag_bits(const MemTag& t) {
  return (uint8_t)((t.alias << kAliasShift) | (t.readonly ? kMemReadonly : 0) |
                   (t.movable ? kMemMovable : 0));
}
inline uint8_t alias_class(const Inst& in) {
  return (uint8_t)(in.aux2 >> kAliasShift);
}
inline bool is_indexed(const Inst& in) { return (in.aux2 & kMemIndexed) != 0; }

struct Sig {
  Type ret = Type::Void;
  std::vector<Type> args;  // each I32, I64 or F64
  // Bit i: argument i (an I64) is a pointer, which a target with 32-bit
  // pointers (WebAssembly) passes as its low 32 bits. ptr_ret: the I64
  // result is a pointer, which such a target zero-extends. 64-bit targets
  // ignore both. Arguments past 31 are never pointers.
  uint32_t ptr_args = 0;
  bool ptr_ret = false;
  bool operator==(const Sig& o) const {
    return ret == o.ret && args == o.args && ptr_args == o.ptr_args &&
           ptr_ret == o.ptr_ret;
  }
};

namespace detail {
// sizeof(T) for an integral T, else 0 (never sizeof(void)).
template <class T, bool = std::is_integral<T>::value>
struct int_size {
  static constexpr size_t value = 0;
};
template <class T>
struct int_size<T, true> {
  static constexpr size_t value = sizeof(T);
};
template <class T>
constexpr Type c_type() {
  static_assert(std::is_pointer<T>::value || std::is_same<T, double>::value ||
                    std::is_void<T>::value || int_size<T>::value == 4 ||
                    int_size<T>::value == 8,
                "sig_of: a C function of pointers, doubles and 32- or "
                "64-bit integers");
  return std::is_void<T>::value           ? Type::Void
         : std::is_pointer<T>::value      ? Type::I64
         : std::is_same<T, double>::value ? Type::F64
         : int_size<T>::value == 8        ? Type::I64
                                          : Type::I32;
}
}  // namespace detail

// The Sig of a C function, with its pointer arguments and result marked:
// b.call((const void*)&f, sig_of(&f), args).
template <class R, class... A>
Sig sig_of(R (*)(A...)) {
  Sig s{detail::c_type<R>(), {detail::c_type<A>()...}};
  const bool ptr[] = {std::is_pointer<A>::value..., false};
  for (size_t i = 0; i + 1 < sizeof ptr && i < 32; ++i)
    if (ptr[i]) s.ptr_args |= 1u << i;
  s.ptr_ret = std::is_pointer<R>::value;
  return s;
}

struct BlockData {
  std::vector<uint32_t> params;  // value ids (Param insts)
  std::vector<uint32_t> insts;   // in order; the last is the terminator
  // A rarely run block (a slow path): laid out after the other blocks.
  bool cold = false;
};

struct Function {
  int lanes = 2;  // W: f64 lanes per vector
  Sig sig;        // the function's own signature (entry block params)
  std::vector<Inst> insts;
  std::vector<uint32_t> extra;
  std::vector<BlockData> blocks;  // blocks[0] is the entry
  std::vector<Sig> sigs;          // call signatures

  const Inst& inst(Value v) const { return insts[v.id]; }
  Type type_of(uint32_t v) const { return insts[v].type; }
  int64_t const_i(uint32_t v) const;  // ConstI32 (sign-extended) / ConstI64
  double const_f(uint32_t v) const;
  uint64_t const_bits(uint32_t v) const;
  bool is_const(uint32_t v) const {
    const Op o = insts[v].op;
    return o == Op::ConstI32 || o == Op::ConstI64 || o == Op::ConstF64;
  }
  // Calls
  const void* call_target(const Inst& in) const;
  const uint32_t* call_args(const Inst& in) const { return &extra[in.a + 2]; }
  // Successor edges of a terminator: (block, args, count).
  struct Edge {
    uint32_t block;
    const uint32_t* args;
    uint32_t n;
  };
  int succs(const Inst& term, Edge out[2]) const;
  uint32_t* edge_args_mut(const Inst& term, int which, uint32_t* n);
};

namespace detail {
// The operand layout of every op, once: Fn and In are Function and Inst,
// both const (f receives each operand id) or neither (f receives a
// reference to each operand field, to rewrite it).
template <class Fn, class In, class F>
void for_each_operand_impl(Fn& fn, In& in, F&& f) {
  static_assert(std::is_const<Fn>::value == std::is_const<In>::value,
                "Function and Inst must be both const or both mutable");
  switch (in.op) {
    case Op::Param:
    case Op::ConstI32:
    case Op::ConstI64:
    case Op::ConstF64:
    case Op::Alloca:
      return;
    case Op::Load:
    case Op::Load8Z:
    case Op::Load16Z:
      f(in.a);
      if (in.aux2 & kMemIndexed) f(in.b);
      return;
    case Op::Vgather:
      f(in.a);
      f(in.b);
      return;
    case Op::Store:
    case Op::Store8:
    case Op::Store16:
      f(in.a);
      if (in.aux2 & kMemIndexed) f(in.b);
      f(in.c);
      return;
    case Op::Call:  // the arguments follow the target in fn.extra
      for (uint32_t i = 0; i < in.b; ++i) f(fn.extra[in.a + 2 + i]);
      return;
    case Op::Br:
    case Op::BrCond: {
      if (in.op == Op::BrCond) f(in.a);
      if constexpr (std::is_const<Fn>::value) {
        Function::Edge e[2];
        const int n = fn.succs(in, e);
        for (int k = 0; k < n; ++k)
          for (uint32_t i = 0; i < e[k].n; ++i) f(e[k].args[i]);
      } else {
        const int ns = in.op == Op::Br ? 1 : 2;
        for (int k = 0; k < ns; ++k) {
          uint32_t n = 0;
          uint32_t* a = fn.edge_args_mut(in, k, &n);
          for (uint32_t i = 0; i < n; ++i) f(a[i]);
        }
      }
      return;
    }
    case Op::Ret:
      if (in.a != kNone) f(in.a);
      return;
    case Op::TrapIf:
      f(in.a);
      return;
    default:
      if (in.a != kNone) f(in.a);
      if (in.b != kNone) f(in.b);
      if (in.c != kNone) f(in.c);
      return;
  }
}
}  // namespace detail

// Calls f(value_id) for each value operand of `in`.
template <class F>
void for_each_operand(const Function& fn, const Inst& in, F&& f) {
  detail::for_each_operand_impl(fn, in, std::forward<F>(f));
}
// The same for mutation (operand rewriting): f(uint32_t&).
template <class F>
void for_each_operand_mut(Function& fn, Inst& in, F&& f) {
  detail::for_each_operand_impl(fn, in, std::forward<F>(f));
}

inline bool is_load(Op op) {
  return op == Op::Load || op == Op::Load8Z || op == Op::Load16Z;
}
inline bool is_store(Op op) {
  return op == Op::Store || op == Op::Store8 || op == Op::Store16;
}
inline bool is_mem_op(Op op) { return is_load(op) || is_store(op); }
inline bool is_terminator(Op op) {
  return op == Op::Br || op == Op::BrCond || op == Op::Ret;
}
// Ops without side effects, which GVN may merge and DCE may delete.
inline bool is_pure(Op op) {
  return !(is_mem_op(op) || op == Op::Vgather || op == Op::Call ||
           op == Op::Alloca || op == Op::Param || op == Op::TrapIf ||
           is_terminator(op));
}

// Whether `op` with result type `t` (and, where it differs, operand type
// `src`) is in the IR. The one table that verify(), the backends and the
// fuzzer share.
bool op_legal(Op op, Type t, Type src = Type::Void);

// Builds a Function. Values must be defined before use in a dominating
// position; verify() checks it.
class Builder {
 public:
  Builder(Function& f, int lanes, const Sig& sig);
  Function& fn() { return f_; }
  int lanes() const { return f_.lanes; }

  Block entry() const { return Block{0}; }
  Value arg(int i) const { return Value{f_.blocks[0].params[(size_t)i]}; }
  Block block(const std::vector<Type>& params = {});
  Value param(Block b, int i) const {
    return Value{f_.blocks[b.id].params[(size_t)i]};
  }
  void set_block(Block b) { cur_ = b.id; }
  // Marks b as rarely run (BlockData::cold).
  void set_cold(Block b) { f_.blocks[b.id].cold = true; }
  Block current() const { return Block{cur_}; }

  Value ci32(int32_t v);
  Value ci64(int64_t v);
  Value cf64(double v);

  Value add(Value a, Value b) { return bin(Op::Add, a, b); }
  Value sub(Value a, Value b) { return bin(Op::Sub, a, b); }
  Value mul(Value a, Value b) { return bin(Op::Mul, a, b); }
  Value div(Value a, Value b) { return bin(Op::Div, a, b); }
  Value band(Value a, Value b) { return bin(Op::And, a, b); }
  Value bor(Value a, Value b) { return bin(Op::Or, a, b); }
  Value bxor(Value a, Value b) { return bin(Op::Xor, a, b); }
  Value shl(Value a, Value b) { return bin(Op::Shl, a, b); }
  Value lshr(Value a, Value b) { return bin(Op::Lshr, a, b); }
  Value ashr(Value a, Value b) { return bin(Op::Ashr, a, b); }
  Value neg(Value a) { return un(Op::Neg, a); }
  Value abs(Value a) { return un(Op::Abs, a); }
  Value sqrt(Value a) { return un(Op::Sqrt, a); }
  Value floor(Value a) { return un(Op::Floor, a); }
  Value ceil(Value a) { return un(Op::Ceil, a); }
  Value trunc(Value a) { return un(Op::Trunc, a); }
  Value round(Value a) { return un(Op::Round, a); }  // half away from zero
  Value round_even(Value a) { return un(Op::RoundEven, a); }
  Value fma(Value a, Value b, Value c, FmaKind k = FmaKind::MulAdd);
  // Scalar compare (i32 0/1) or vector compare (mv) by operand type.
  Value cmp(Cond c, Value a, Value b);
  Value select(Value cond, Value a, Value b);
  Value bitcast(Value a, Type to);
  Value sext(Value a) { return conv(Op::Sext, a, Type::I64); }
  Value zext(Value a) { return conv(Op::Zext, a, Type::I64); }
  Value narrow(Value a) { return conv(Op::Narrow, a, Type::I32); }
  Value i32_to_f64(Value a) { return conv(Op::I32ToF64, a, Type::F64); }
  Value i64_to_f64(Value a) { return conv(Op::I64ToF64, a, Type::F64); }
  Value f64_to_i32(Value a) { return conv(Op::F64ToI32, a, Type::I32); }
  Value f64_to_i64(Value a) { return conv(Op::F64ToI64, a, Type::I64); }

  // [base + disp] and [base + (idx << log2_scale)], with what the builder
  // promises about the memory (MemTag; a store is never readonly).
  Value load(Type t, Value base, int32_t disp = 0, MemTag tag = {});
  Value load_idx(Type t, Value base, Value idx, int log2_scale,
                 MemTag tag = {});
  Value load8z(Value base, int32_t disp = 0, MemTag tag = {});
  Value load8z_idx(Value base, Value idx, int log2_scale, MemTag tag = {});
  Value load16z(Value base, int32_t disp = 0, MemTag tag = {});
  Value load16z_idx(Value base, Value idx, int log2_scale, MemTag tag = {});
  void store(Value v, Value base, int32_t disp = 0, MemTag tag = {});
  void store_idx(Value v, Value base, Value idx, int log2_scale,
                 MemTag tag = {});
  void store8(Value v, Value base, int32_t disp = 0, MemTag tag = {});
  void store8_idx(Value v, Value base, Value idx, int log2_scale,
                  MemTag tag = {});
  void store16(Value v, Value base, int32_t disp = 0, MemTag tag = {});
  void store16_idx(Value v, Value base, Value idx, int log2_scale,
                   MemTag tag = {});
  // A private stack slot; align is a power of two up to 16.
  Value alloca_(uint32_t bytes, uint32_t align = 16);

  // Calls fn (a C function with signature sig). nomem: fn is a deterministic
  // function of its arguments that reads and writes no memory the function
  // can see (kCallNoMem); GVN may merge dominated duplicates.
  Value call(const void* fn, const Sig& sig, const std::vector<Value>& args,
             bool nomem = false);

  Value splat(Value s);
  Value extract(Value v, int lane);
  Value insert(Value v, Value s, int lane);
  Value vselect(Value mask, Value a, Value b);
  Value vgather(Type t, Value base, Value idx, int log2_scale = 3,
                int32_t disp = 0, MemTag tag = MemTag{});
  Value hadd(Value v);
  Value any(Value m);
  Value all(Value m);
  Value movemask(Value m);

  void br(Block b, const std::vector<Value>& args = {});
  void br_cond(Value cond, Block t, const std::vector<Value>& targs, Block f,
               const std::vector<Value>& fargs);
  void ret(Value v = Value{});
  // Returns `code` when cond (i32) is nonzero; the function returns an
  // i32 or i64. Not a terminator: the block goes on.
  void trap_if(Value cond, int32_t code);

  Type type(Value v) const { return f_.insts[v.id].type; }

 private:
  Value bin(Op op, Value a, Value b);
  Value un(Op op, Value a);
  Value conv(Op op, Value a, Type to);
  Value emit(const Inst& in);
  Function& f_;
  uint32_t cur_ = 0;
};

// Checks types, legal (op, type) pairs, SSA dominance, terminators, branch
// arguments against block parameters and call arguments against their
// signatures. Returns false with a message in err.
bool verify(const Function& fn, std::string* err);

// Text form of the function, for tests and debugging.
std::string dump(const Function& fn);

// Reverse post-order of the blocks reachable from the entry.
std::vector<uint32_t> rpo(const Function& fn);
// Immediate dominators (idom[entry] = entry; unreachable: kNone), given rpo.
std::vector<uint32_t> dominators(const Function& fn,
                                 const std::vector<uint32_t>& order);
// Preorder and postorder numbers of the dominator tree: dominance in O(1).
struct DomOrder {
  std::vector<uint32_t> pre, post;
  // Whether a dominates b (both reachable; a block dominates itself).
  bool dominates(uint32_t a, uint32_t b) const {
    return pre[a] != kNone && pre[b] != kNone && pre[a] <= pre[b] &&
           post[b] <= post[a];
  }
};
DomOrder dom_order(const std::vector<uint32_t>& idom,
                   const std::vector<uint32_t>& order);

}  // namespace veclift

#endif
