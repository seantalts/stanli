// StanLIR: a structured, region-based IR for one model function, and its
// compile-time reverse-mode AD.
//
// A Module holds every function of a model in one value space. A value is an
// SSA name with a static Type; it lives in a slot of IrFrame::vals (integers
// and booleans are stored exactly, as doubles). Control flow is structured:
// For, While and If own regions, a region ends with Yield, and loop-carried
// values are region arguments. build_reverse_ad turns one function into a
// Fwd function (the same program plus explicit tape pushes) and a Bwd
// function (explicit tape pops and adjoint updates). The interpreter here and
// the native code generator (stanli_jit.h) both run exactly that post-AD IR.
//
// Indices in the IR are 0-based; the front end subtracts Stan's 1. Matrices
// are column-major (Type::layout 0), as in Stan and Eigen.
#ifndef STANLI_STANLIR_HPP
#define STANLI_STANLIR_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/message.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanli_jit.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

inline constexpr uint32_t kNone = UINT32_MAX;

// x as an integer of type T when T holds the same number (for a floating x:
// a whole, finite number in T's range); nothing otherwise. A wider value
// is narrowed through this, or .value() where it cannot fail.
template <typename T, typename F>
std::optional<T> narrow(F x) {
  static_assert(std::is_integral_v<T> && std::is_arithmetic_v<F>);
  if constexpr (std::is_floating_point_v<F>) {
    // Both ends of T's range are powers of two, exact in F.
    const F top = std::ldexp(F(1), std::numeric_limits<T>::digits);
    const F bottom = std::is_signed_v<T> ? -top : F(0);
    if (!(x >= bottom && x < top) || x != std::trunc(x)) return std::nullopt;
    return static_cast<T>(x);
  } else {
    const T y = static_cast<T>(x);
    if (static_cast<F>(y) != x || (y < T{}) != (x < F{})) return std::nullopt;
    return y;
  }
}

// Kernel scratch on the tape starts on a multiple of this many doubles
// (64 bytes).
inline constexpr int64_t kScratchAlignment = 8;

using KernelFn = void (*)(KernelCtx&);

enum class Elem : uint8_t { F64, I32, I1 };
enum class SizeClass : uint8_t { Static, BoundedLive, Unbounded };

// kStaticVar is the caller's static type (a Stan var, from MIR); no pass
// changes it, and it decides overload-dependent rules such as the fmax tie
// law. kNeedsAdjoint is computed by compute_activity and only prunes
// pullbacks.
enum TypeFlags : uint8_t {
  kNoTypeFlags = 0,
  kStaticVar = 1u << 0,
  kNeedsAdjoint = 1u << 1,
  kData = 1u << 2,
};

struct Type {
  Elem elem = Elem::F64;
  uint8_t rank = 0;    // 0..4
  uint8_t layout = 0;  // 0 column-major, 1 row-major
  uint8_t flags = 0;   // TypeFlags
  SizeClass size_class = SizeClass::Static;
  // Static extent, or the proved capacity of a live extent (which is then an
  // op operand, not part of the type).
  std::array<int32_t, 4> dims{{1, 1, 1, 1}};

  int64_t size() const {
    int64_t n = 1;
    for (int k = 0; k < rank; ++k) n *= dims[(size_t)k];
    return n;
  }
  bool has(uint8_t f) const { return (flags & f) != 0; }

  static Type scalar(Elem e = Elem::F64) {
    Type t;
    t.elem = e;
    return t;
  }
  static Type vec(int32_t n, Elem e = Elem::F64) {
    Type t;
    t.elem = e;
    t.rank = 1;
    t.dims[0] = n;
    return t;
  }
  static Type mat(int32_t rows, int32_t cols, Elem e = Elem::F64) {
    Type t;
    t.elem = e;
    t.rank = 2;
    t.dims[0] = rows;
    t.dims[1] = cols;
    return t;
  }
};

struct ValueId {
  uint32_t v = kNone;
  bool valid() const { return v != kNone; }
  bool operator==(ValueId o) const { return v == o.v; }
  bool operator!=(ValueId o) const { return v != o.v; }
};

enum class OpKind : uint16_t {
  Const,       // aux: offset in Module::pool
  Arg,         // aux: offset in IrFrame::data
  Unary,       // sub: UnaryOp; elementwise
  Binary,      // sub: BinaryOp; elementwise, a scalar side broadcasts
  Ternary,     // sub: TernaryOp
  Cmp,         // sub: CmpOp -> I1
  Select,      // (c, a, b): elementwise c ? a : b
  Cast,        // sub: CastOp
  Extract,     // (x, i0[, i1..]) -> scalar x[i0, i1, ..]
  Insert,      // (x, idx.., v) -> x'; law: kInsertSaveOld
  Gather,      // (x, idx) -> y[n] = x[idx[n]]; law: kGatherRun
  ScatterAdd,  // (base, idx, v) -> y = base; y[idx[n]] += v[n]
  Broadcast,   // (scalar) -> container of the output type
  Reshape,     // (x) -> same elements, new type
  Concat,      // (a, b, ..) -> elements of a, then b, ..
  Reduce,      // sub: ReduceOp; law: SumGrouping; aux: phase offset
  CallKernel,  // sub: KernelCall; aux: site index
  For,         // see ForLaw
  While,       // (init..) regions [before, after]
  If,          // (c) regions [then, else]
  Yield,       // region terminator
  TargetAdd,   // lp += x[0]; lp += x[1]; ... (one addition per element)
  Reject,      // aux: message; operands are printed after it
  FatalError,  // aux: message
  Print,       // aux: message
  Rng,         // like CallKernel, forward only (write_array)
  TapePushF64,
  TapePopF64,
  TapePushBit,
  TapePopBit,
  TapePushTrip,
  TapePopTrip,
  TapeReadF64,
  TapeReadBit,
  TapeReadTrip,
  AdjAccum,  // sub: AdjMode
  AdjZero,   // (v[, idx..]): the whole cell or indexed elements
  AdjRead,   // (v[, idx..]) -> the cell or one indexed element
  Copy,
  // (i): Stan's 1-based index i must lie in [1, aux]; otherwise throws
  // std::out_of_range with Stan Math's message. No result.
  CheckIndex,
  // (a, a_start, b, b_start) -> the dot product of the runs
  // a[a_start, a_start + aux) and b[b_start, b_start + aux), each start an
  // I32 that is checked as a Gather of kGatherRun checks it, a's run first.
  // sub: OP_DOT's variant (0, or kDotEigen). The value is dot_value's on
  // the runs, which is OP_DOT's on the gathered copies, bit for bit.
  // pass_fuse_run_dots makes it from a run Gather and OP_DOT.
  DotRun,
  Count_
};

// UnaryOp::Log1p's aux: Stan Math's log1p, which throws a domain error for
// x < -1. Without it (aux 0) the op is std::log1p.
inline constexpr uint32_t kLog1pChecked = 1;
// Op::aux of a Ternary Fma that contract_fma made from a multiply and an
// add. An explicit fma() (aux 0) is always exactly rounded; a contracted
// one is fused where the hardware has a fused multiply-add and computed as
// (a * b) + c where it has none.
inline constexpr uint32_t kFmaContracted = 1;
// With kFmaContracted: the op is -(a * b) + c (from c - a * b) ...
inline constexpr uint32_t kFmaNegProduct = 2;
// ... or a * b - c (from a * b - c).
inline constexpr uint32_t kFmaNegAddend = 4;
// The same negations in a TernaryRule's aux (above its active bits).
inline constexpr uint32_t kRuleNegProduct = 1u << 19;
inline constexpr uint32_t kRuleNegAddend = 1u << 20;

enum class UnaryOp : uint16_t {
  Neg,
  Exp,
  Log,
  Log1p,
  Expm1,
  Sin,
  Cos,
  Tan,
  Sqrt,
  Square,
  Fabs,
  Tanh,
  Sinh,
  Cosh,
  Atan,
  Asin,
  Acos,
  Lgamma,
  Erf,
  Erfc,
  Floor,
  Ceil,
  Trunc,
  Round,
  Inv,
  InvLogit,
  Logit,
  INeg,  // I32
  Not,   // I1
  Log1m,
  IAbs,  // I32
  // aux: a graph opcode of STANLI_SCALAR_UNARY_LIST (optable.hpp); value
  // and pullback are that table's row, so they match the graph kernel.
  Table,
  Count_
};

enum class BinaryOp : uint16_t {
  Add,
  Sub,
  Mul,
  Div,   // law: DivLaw
  Pow,   // law: PowZeroBaseLaw
  Fmax,  // law: bit 0 a is a static var, bit 1 b is (extremum_rule)
  Fmin,
  Atan2,
  Hypot,
  IAdd,  // I32, int_arith
  ISub,
  IMul,
  IDiv,
  IMod,
  And,  // I1
  Or,
  TripCount,    // (lo, hi) -> max(0, hi - lo + 1), exact in int64
  LogSumExp,    // stan::math::log_sum_exp(a, b)
  LogDiffExp,   // stan::math::log_diff_exp(a, b)
  MultiplyLog,  // stan::math::multiply_log(a, b)
  Count_
};

enum class TernaryOp : uint16_t {
  Fma,
  LogMix,  // stan::math::log_mix(theta, lambda1, lambda2)
  Count_
};
enum class CmpOp : uint16_t { Lt, Le, Gt, Ge, Eq, Ne, Count_ };
enum class ReduceOp : uint16_t { Sum, Max, Min, LogSumExp, Count_ };
// ToI32 rejects NaN and values outside int's range; it truncates.
enum class CastOp : uint16_t { ToF64, ToI32, ToI1, Count_ };

enum class KernelCall : uint16_t {
  Forward = 0,
  // Forward whose scratch stays on the f64 tape for the backward:
  // [pad][scratch_len doubles][pad as a double].
  ForwardSaveScratch = 1,
  // operands: orig inputs (law of them), primal inputs, orig outputs,
  // primal outputs. Pops (or, Read, reads) the scratch block.
  BackwardPop = 2,
  BackwardRead = 3,
  // The summed pullback of dens::density_bwd, without the kernel call;
  // operands and scratch as BackwardPop's and BackwardRead's, one scalar
  // output. The scratch holds the partials of the inputs in order, then a
  // flag that is 0 when the result does not depend on any active input.
  // When the flag is not 0, every input that is active in the site's
  // variant and adjoint mask, and has a cell, gets cell[i] += seed *
  // partial[i], where seed is the output's adjoint (0 without a cell).
  // Only ReverseAd emits these, for a site whose backward it has
  // identified as that function (summed_density_pullback).
  DensityBackwardPop = 4,
  DensityBackwardRead = 5,
};

// Op::law of For.
enum ForLaw : uint8_t {
  // Reverse: inputs (trip); the body runs trip times with no arguments.
  kForReverse = 1u << 0,
  // Push the trip count on the trip stack after the loop (For, While).
  kLoopPushTrip = 1u << 1,
  // The trips are independent but for the target and adjoint sums: the
  // interpreter may run the body over a block of trips at once
  // (mark_block_loops). Generated code ignores it.
  kForBlock = 1u << 2,
};
// Op::law of If: push the condition on the bit stack after the branch.
inline constexpr uint8_t kIfPushBit = 1u << 1;
// Op::law of Insert: push the elements it overwrites (all read before any
// write) on the f64 tape before writing.
inline constexpr uint8_t kInsertSaveOld = 1u << 0;
// Op::law of AdjAccum Scatter and of ScatterAdd: visit n in descending order.
inline constexpr uint8_t kDescending = 1u << 0;
// Op::law of Gather and of AdjAccum Scatter: idx is one I32 start s, and
// element n of the run is s + n (y[n] = x[s + n]; adj[dst][s + n] +=
// src[n]). A slice at a runtime offset reads a contiguous run, which this
// copies without an index per element.
inline constexpr uint8_t kGatherRun = 1u << 1;

// AdjAccum's sub. Operand 0 (and 1, 2 for the rules) name the values whose
// adjoint cells receive the update; the remaining operands are values.
enum class AdjMode : uint16_t {
  Whole,       // (dst, src): adj[dst] += src; a scalar dst sums src in order, a
               // scalar src broadcasts
  Assign,      // (dst, src): adj[dst] = src
  Index,       // (dst, src, i0[, i1..]): adj[dst][i] += src
  Slice,       // (dst, src): adj[dst][k] += src[aux + k]
  Scatter,     // (dst, src, idx): adj[dst][idx[n]] += src[n]; law
               // kDescending, kGatherRun
  GatherFrom,  // (dst, src, idx): adj[dst][n] += src[idx[n]]
  InsertPull,  // (dst_v, cell_x', idx): for k descending,
               // adj[v][k] += adj[x'][idx[k]], then adj[x'][idx[k]] = 0
  Lp,          // (dst): adj[dst] += IrFrame::lp_adj
  SelectRoute,  // (dst, c, seed): adj[dst] += seed where (c != 0) == aux
  UnaryRule,    // (dst, x, y, seed); aux: UnaryOp
  BinaryRule,   // (dst_a, dst_b, a, b, y, seed); aux: BinaryOp |
                // a_active << 16 | b_active << 17; law: the op's law
  TernaryRule,  // (dst_a, dst_b, dst_c, a, b, c, y, seed); aux: TernaryOp |
                // active bits << 16..18 | kRuleNegProduct | kRuleNegAddend
  ReduceRule,   // (dst, x, y, seed); aux: ReduceOp
  // DotRun's pullback: (dst_a, dst_b, a, a_start, b, b_start, seed); aux:
  // the run length; law bit 0: adj[dst_a][a_start + k] += 0.0 + seed *
  // b[b_start + k], bit 1: the same for b (dot_pullback).
  DotRule,
  Count_
};

// The primal values that a pullback reads: bit 0 the first operand (x or
// a), bit 1 the second (b), bit 2 the result.
inline constexpr uint8_t kReadsA = 1, kReadsB = 2, kReadsY = 4;
inline uint8_t unary_reads(UnaryOp op) {
  switch (op) {
    case UnaryOp::Exp:
    case UnaryOp::Tan:
    case UnaryOp::Sqrt:
      return kReadsY;
    // expm1's rule (the graph's table row) reads x where y <= -0.5.
    case UnaryOp::Expm1:
    case UnaryOp::InvLogit:
    case UnaryOp::Table:
      return kReadsA | kReadsY;
    case UnaryOp::IAbs:
    case UnaryOp::Neg:
    case UnaryOp::Floor:
    case UnaryOp::Ceil:
    case UnaryOp::Trunc:
    case UnaryOp::Round:
    case UnaryOp::INeg:
    case UnaryOp::Not:
    case UnaryOp::Count_:
      return 0;
    default:
      return kReadsA;
  }
}
// Floor, ceil, trunc and round have no pullback (Stan's derivative is 0 and
// a disconnected operand must not turn an infinite adjoint into NaN).
inline bool unary_has_pullback(UnaryOp op) {
  switch (op) {
    case UnaryOp::Floor:
    case UnaryOp::Ceil:
    case UnaryOp::Trunc:
    case UnaryOp::Round:
    case UnaryOp::INeg:
    case UnaryOp::IAbs:
    case UnaryOp::Not:
    case UnaryOp::Count_:
      return false;
    default:
      return true;
  }
}
inline uint8_t binary_reads(BinaryOp op) {
  switch (op) {
    case BinaryOp::Add:
    case BinaryOp::Sub:
      return 0;
    case BinaryOp::Mul:
    case BinaryOp::Fmax:
    case BinaryOp::Fmin:
    case BinaryOp::Atan2:
    case BinaryOp::LogSumExp:
    case BinaryOp::LogDiffExp:
    case BinaryOp::MultiplyLog:
      return kReadsA | kReadsB;
    default:
      return kReadsA | kReadsB | kReadsY;
  }
}
inline uint8_t reduce_reads(ReduceOp op) {
  return op == ReduceOp::Sum ? 0 : (uint8_t)(kReadsA | kReadsY);
}

enum OpFlags : uint8_t {
  kNoOpFlags = 0,
  kEffect = 1u << 0,
  kMayThrow = 1u << 1,
  kNoAdjoint = 1u << 2,
  // The model computes this op's value but nothing reads it. Stan Math
  // still evaluates it, so it may reject its arguments, and runs its
  // pullback with a zero adjoint, which turns a non-finite partial into a
  // NaN gradient. mark_unread_ops sets it with kMayThrow, which keeps the
  // op where it is; its outputs are activity sinks (compute_activity).
  kKeepUnread = 1u << 4,
  // An AdjAccum or a kernel's backward inside a loop: each addition that it
  // makes to a cell with a compensation cell (Function::comp_cell) is a
  // compensated (Knuth two-sum) addition into the pair. The fold across a
  // loop's trips is then the same in every engine: trip by trip, each
  // trip's additions in op order, each compensated; after the loop the
  // compensation is added to the cell (an AdjAccum Whole) and zeroed.
  kCompensated = STANLI_SLR1_OP_COMPENSATED,
};

// The fewest terms (per element of the cell) whose sum the reverse AD folds
// compensated (kCompensated); see stanlir_ad.cpp.
inline constexpr int64_t kFoldMinTerms = 256;

struct Op {
  OpKind kind = OpKind::Const;
  uint16_t sub = 0;
  uint8_t law = 0;
  uint8_t flags = 0;
  uint16_t n_in = 0;
  uint16_t n_out = 0;
  uint16_t n_regions = 0;
  uint32_t first_in = 0;   // in Module::operands
  uint32_t first_out = 0;  // in Module::operands
  uint32_t first_region = 0;
  uint32_t aux = 0;
};

// Whether operand k of an AdjAccum in `mode`, with the op's aux and law, is
// a cell that it adds to: a rule's inactive operands have none.
inline bool adj_writes(AdjMode mode, uint32_t aux, uint8_t law, int k) {
  switch (mode) {
    case AdjMode::BinaryRule:
      return k < 2 && ((aux >> (16 + k)) & 1u);
    case AdjMode::TernaryRule:
      return k < 3 && ((aux >> (16 + k)) & 1u);
    case AdjMode::DotRule:
      return k < 2 && ((law >> k) & 1u);
    default:
      return k == 0;
  }
}
inline bool adj_writes(const Op& op, int k) {
  return adj_writes((AdjMode)op.sub, op.aux, op.law, k);
}

struct Region {
  std::vector<ValueId> args;
  std::vector<uint32_t> ops;
};

enum class FunctionRole : uint8_t {
  LogProb,
  LogProbDouble,
  WriteArray,
  Callback,
  Fwd,
  Bwd,
  Jvp
};

// Whether the reverse AD folds compensated (kCompensated) the adjoints that
// a value of `size` elements, defined in a function of `role`, receives
// from `terms` trips of the For loops that it is outside of (-1: a count
// that preparation does not know); `in_loop`: it is defined inside a loop.
// A cell of several elements spreads the terms over its elements, and its
// compensation is zeroed and flushed once per trip of the loops that it is
// defined in. LICM moves an active value out of a loop only when this holds.
inline bool folds_compensated(FunctionRole role, int64_t terms, int64_t size,
                              bool in_loop) {
  // A callback (an ODE right-hand side, an algebraic system) runs its
  // loops over a few state elements, many times per gradient: its sums
  // stay sequential, the rule's cost without its accuracy.
  if (role == FunctionRole::Callback) return false;
  size = std::max<int64_t>(1, size);
  return terms >= 0 ? terms >= kFoldMinTerms * size : size == 1 || !in_loop;
}

struct Function {
  uint32_t body = kNone;
  std::vector<ValueId> params;
  std::vector<ValueId> results;
  FunctionRole role = FunctionRole::LogProb;
  bool multi_sweep = false;
  // Per parameter: 0 when the caller holds it as data (an island live-in
  // that no parameter reaches yet). Such a parameter keeps its kStaticVar
  // (overloads and laws stay those of its MIR type) but gets no adjoint.
  // Empty means every parameter is active.
  std::vector<uint8_t> param_active;
  // Adjoint cells (Fwd and Bwd of one AD pair carry the same map). Values in
  // one class share a cell; kNone has none.
  uint32_t n_adj_cells = 0;
  std::vector<uint32_t> val_to_adj_cell;
  std::vector<int64_t> adj_cell_offset;
  int64_t n_adj = 0;
  // Per adjoint cell: the cell that holds the compensation of the additions
  // that kCompensated ops make to it, or kNone (empty: none has one).
  std::vector<uint32_t> comp_cell;
};

using MakeStateFn = KernelState* (*)(const stanli::Op&, const Slot*);

// One CallKernel's kernel and its fixed contract.
struct KernelSite {
  uint16_t opcode = 0;
  uint8_t variant = 0;
  bool unit_seed = false;
  uint8_t n_in = 0;
  KernelFn forward = nullptr;
  KernelFn backward = nullptr;
  BackwardPrimalReadFn primal_reads = nullptr;
  int64_t scratch_len = 0;
  std::vector<int32_t> idata;
  std::shared_ptr<const void> udata;
  bool stateful = false;
  bool may_throw = true;
  // Used when primal_reads is null: bits 0..5 inputs, bits 6..7 outputs.
  uint8_t primal_read_mask = 0xFF;
  // The inputs that may receive an adjoint (the graph op's
  // input_adjoint_mask). Activity does not flow through the others, and the
  // Bwd passes them no adjoint buffer, so an integer or data slot of an
  // active kernel stays without a derivative.
  uint8_t adjoint_mask = 0x3F;
  // Kernel::make_state for a stateful kernel, and the bound lengths it is
  // sized from. Every runner creates its own state per site.
  MakeStateFn make_state = nullptr;
  std::array<int64_t, 6> in_len{};
  int64_t out_len = 0;
  // Op::dyn_lengths, dyn_extent_in and dyn_capacity: operands that are
  // logical views into a fixed capacity. Each call applies
  // apply_dynamic_length to its own context; a forward zeroes the output's
  // tail past the live length.
  uint8_t dyn_lengths = 0;
  int8_t dyn_extent_in = -1;
  int64_t dyn_capacity = 0;
  // A cheap, deterministic forward without a pullback (a read of an
  // immutable table). The Bwd may run it again from the same operands
  // instead of saving its result on the tape.
  bool rematerializable = false;
};

// Whether `opcode` is a row of STANLI_SCALAR_UNARY_LIST (UnaryOp::Table).
bool is_table_unary(uint32_t opcode);

// How many blocks of trips the interpreter has run (kForBlock), process-wide.
uint64_t interp_block_runs();

// The short log_sum_exp, of n <= kShortLogSumExp elements x[0, n), which the
// interpreter (reduce_value, reduce_pullback) and generated code (lower.rs)
// each compute, with the same bits: n == 0 gives -inf. Otherwise m is
// x[0], replaced in order of k by each x[k] > m. When m is not finite,
// the value y is the first NaN element, or m when there is none (a NaN m
// means x[0] is one); else y = m + log(s), where s adds
// exp(x[k] - m) in order of k starting from 0. The pullback with seed t
// adds t * exp(x[k] - y) to element k, in order of k. Each exp and log is
// one libm call. A longer log_sum_exp takes Stan Math's form.
inline constexpr int64_t kShortLogSumExp = STANLI_SLR1_SHORT_LOG_SUM_EXP_MAX;

// The Reduce op `op` with law `law` and aux `aux` over x[0, n), and its
// pullback with result y and seed t into c[0, n): the interpreter's own
// reduce_value and reduce_pullback, which OP_REDUCE_ROWS applies to each row.
double reduce_row_value(ReduceOp op, uint8_t law, uint32_t aux, const double* x,
                        int64_t n);
void reduce_row_pullback(ReduceOp op, const double* x, int64_t n, double y,
                         double t, double* c);

// log1m, log_sum_exp, log_diff_exp, multiply_log and log_mix by
// STANLI_JIT_SPECIAL_* id: the value, and the partials times t added to
// adj[0..2], as the interpreter and generated code compute them.
double special_value(uint32_t id, double a, double b, double c);
void special_pullback(uint32_t id, double a, double b, double c, double y,
                      double t, double* adj);

// OP_DOT's forward value for a[0, n) and b[0, n) and its variant (0 or
// kDotEigen); the kernel itself calls this function.
double dot_value(const double* a, const double* b, int64_t n,
                 uint32_t variant) noexcept;
// One side of OP_DOT's pullback, scattered into a run: c[k] += 0.0 + seed
// * x[k] for k in [0, n). The kernel adds seed * x[k] into a zeroed
// adjoint, which a run scatter then adds into c; this is the same sum.
void dot_pullback(double* c, const double* x, int64_t n, double seed) noexcept;

// A KernelSite bound to the registered kernel for `opcode` and sized for
// these input and output lengths (scratch, state, primal reads). Returns
// false when no kernel is registered.
bool bind_kernel_site(uint16_t opcode, uint8_t variant,
                      const std::vector<int64_t>& in_len, int64_t out_len,
                      std::vector<int32_t> idata,
                      std::shared_ptr<const void> udata, KernelSite* site);

struct Module {
  std::vector<Type> types;  // one per value
  std::vector<Op> ops;
  std::vector<ValueId> operands;
  std::vector<Region> regions;
  std::vector<Function> functions;
  std::vector<double> pool;  // constants
  std::vector<KernelSite> sites;
  std::vector<std::string> messages;
  // Optional templates, by message index: when present (non-empty chunks),
  // the message renders its operands the way Stan prints them and Reject
  // throws the template's error class. `messages` then holds the plain text
  // with the values left out.
  std::vector<MessageSpec> message_specs;
  std::vector<int32_t> idata;
  std::vector<double> data_pool;  // default IrFrame::data
  // Filled by layout_values. Values that share storage (an in-place Insert)
  // have one offset.
  std::vector<uint32_t> storage_of;
  std::vector<int64_t> val_offset;
  int64_t n_vals = 0;

  const Type& type(ValueId v) const { return types[v.v]; }
  ValueId in(const Op& op, int k) const {
    return operands[op.first_in + (uint32_t)k];
  }
  ValueId out(const Op& op, int k = 0) const {
    return operands[op.first_out + (uint32_t)k];
  }
  const Region& region(const Op& op, int k) const {
    return regions[op.first_region + (uint32_t)k];
  }
};

// Value-only stacks for the reverse sweep. Bwd pops (single sweep) or
// reads below a cursor (multi-sweep); the Fwd only pushes. Storage persists
// across evaluations at its high-water mark. f64 storage is 64-byte aligned.
struct TapeArena {
  double* f64 = nullptr;
  int64_t f64_top = 0;
  int64_t f64_cap = 0;
  int64_t f64_cursor = 0;
  uint64_t* bits = nullptr;
  int64_t bit_top = 0;
  int64_t bit_cap = 0;  // in bits, a multiple of 64
  int64_t bit_cursor = 0;
  int64_t* trips = nullptr;
  int64_t trip_top = 0;
  int64_t trip_cap = 0;
  int64_t trip_cursor = 0;

  TapeArena() = default;
  TapeArena(const TapeArena&) = delete;
  TapeArena& operator=(const TapeArena&) = delete;
  TapeArena(TapeArena&& o) noexcept { swap(o); }
  TapeArena& operator=(TapeArena&& o) noexcept {
    swap(o);
    return *this;
  }
  ~TapeArena() { release(); }

  void swap(TapeArena& o) noexcept;
  void release() noexcept;
  // Empties every stack and keeps the storage.
  void reset() noexcept {
    f64_top = f64_cursor = bit_top = bit_cursor = trip_top = trip_cursor = 0;
  }
  // Bwd entry in multi-sweep mode.
  void rewind_cursors() noexcept {
    f64_cursor = f64_top;
    bit_cursor = bit_top;
    trip_cursor = trip_top;
  }
  // Capacity for `need` items in stack `which` (0 f64, 1 bits, 2 trips),
  // keeping the contents. Throws std::bad_alloc.
  void grow(int which, int64_t need);
  void reserve_f64(int64_t need) {
    if (need > f64_cap) grow(0, need);
  }
  void push_f64(const double* x, int64_t n) {
    reserve_f64(f64_top + n);
    for (int64_t k = 0; k < n; ++k) f64[f64_top + k] = x[k];
    f64_top += n;
  }
  void push_bit(bool b) {
    if (bit_top + 1 > bit_cap) grow(1, bit_top + 1);
    const uint64_t mask = uint64_t{1} << (bit_top & 63);
    if (b)
      bits[bit_top >> 6] |= mask;
    else
      bits[bit_top >> 6] &= ~mask;
    ++bit_top;
  }
  bool bit_at(int64_t i) const {
    return ((bits[i >> 6] >> (i & 63)) & 1u) != 0;
  }
  void push_trip(int64_t t) {
    if (trip_top + 1 > trip_cap) grow(2, trip_top + 1);
    trips[trip_top++] = t;
  }
};

// One activation of a StanLIR function. Every InterpRunner owns its own, so
// a kernel may run a nested StanLIR function without touching this frame.
struct IrFrame {
  double* vals = nullptr;
  int64_t n_vals = 0;
  double* adj = nullptr;
  int64_t n_adj = 0;
  const double* data = nullptr;
  const double* pool = nullptr;
  TapeArena tape;
  KernelCtx* ctxs = nullptr;  // one per KernelSite
  int64_t n_ctxs = 0;
  const void* const* fns = nullptr;       // stanli_jit_fn_id table
  const void* const* site_fns = nullptr;  // forward, backward per site
  EvalState* eval_state = nullptr;
  double lp = 0.0;
  double lp_adj = 1.0;
  int32_t mode = 0;  // 0 LogProb, 1 LogProbDouble, 2 WriteArray
  bool reverse_ready = false;
  bool multi_sweep = false;
  std::exception_ptr exception;
  std::string* print_sink = nullptr;
  // One per KernelSite: the runner's state for a stateful kernel, or null.
  KernelState* const* states = nullptr;
  // The Module being run; the message-template callout reads it.
  const void* module = nullptr;
  // Bit f: function f's generated code has stored the call-invariant
  // fields of its kernel calls' own contexts in ctxs. Cleared whenever an
  // address that those fields hold changes.
  uint64_t ctx_bound = 0;
  // The compensation of the target's kCompensated additions (a TargetAdd in
  // a loop, or of several terms): added to lp when the function that made
  // them returns.
  double lp_comp = 0.0;
};

static_assert(std::is_standard_layout<TapeArena>::value,
              "the JIT reads TapeArena by offset");
static_assert(std::is_standard_layout<IrFrame>::value,
              "the JIT reads IrFrame by offset");

stanli_jit_frame_offsets make_frame_offsets();
// The CallKernel and Rng ops of `m`. Each has a KernelCtx of its own in
// IrFrame::ctxs, after the one per KernelSite, in op order.
size_t kernel_call_ops(const Module& m);

// ---------------------------------------------------------------------------
// Construction

class Builder {
 public:
  explicit Builder(Module& m) : m_(m) {}
  Module& module() { return m_; }

  // Starts a function and makes its body the current region.
  uint32_t begin_function(FunctionRole role);
  uint32_t current_function() const { return fn_; }
  // A parameter. `static_var` says whether the MIR type is a var; `active`
  // whether it may receive an adjoint (see Function::param_active).
  ValueId param(Type t, bool static_var = true, bool active = true);
  void set_results(const std::vector<ValueId>& results);

  ValueId new_value(Type t);
  void mark_static_var(ValueId v) { m_.types[v.v].flags |= kStaticVar; }
  uint32_t add_site(KernelSite site);
  uint32_t add_message(std::string text);
  uint32_t add_message(const MessageSpec& spec);

  ValueId constant(double x);
  ValueId constant_i32(int32_t x);
  ValueId constant_vec(const std::vector<double>& x);
  ValueId constant_ivec(const std::vector<int32_t>& x);
  ValueId data(Type t, int64_t offset);

  ValueId unary(UnaryOp op, ValueId x);
  // Fmax/Fmin take their law from the operands' kStaticVar; Pow and Div
  // take `law` (PowZeroBaseLaw, DivLaw).
  ValueId binary(BinaryOp op, ValueId a, ValueId b, uint8_t law = 0);
  ValueId fma(ValueId a, ValueId b, ValueId c);
  ValueId cmp(CmpOp op, ValueId a, ValueId b);
  ValueId select(ValueId c, ValueId a, ValueId b);
  ValueId cast(CastOp op, ValueId x);
  ValueId copy(ValueId x);
  ValueId extract(ValueId x, const std::vector<ValueId>& idx);
  ValueId insert(ValueId x, const std::vector<ValueId>& idx, ValueId v);
  ValueId gather(ValueId x, ValueId idx);
  // A Gather of kGatherRun: the n elements of x from the I32 start on.
  ValueId gather_run(ValueId x, ValueId start, int32_t n);
  ValueId scatter_add(ValueId base, ValueId idx, ValueId v);
  ValueId broadcast(ValueId x, Type t);
  ValueId reshape(ValueId x, Type t);
  ValueId concat(const std::vector<ValueId>& parts);
  ValueId reduce(ReduceOp op, ValueId x,
                 SumGrouping grouping = SumGrouping::InOrder,
                 int64_t phase = 0);
  std::vector<ValueId> call_kernel(uint32_t site,
                                   const std::vector<ValueId>& ins,
                                   const std::vector<Type>& outs);
  // A draw from the RNG kernel at `site`: a CallKernel that is an effect,
  // so it runs exactly once, in order, even when its value is unused.
  std::vector<ValueId> rng(uint32_t site, const std::vector<ValueId>& ins,
                           const std::vector<Type>& outs);
  void target_add(ValueId x);
  void reject(const std::string& msg, const std::vector<ValueId>& args = {});
  void fatal_error(const std::string& msg,
                   const std::vector<ValueId>& args = {});
  void print(const std::string& msg, const std::vector<ValueId>& args = {});
  // The same three effects with a Stan message template.
  void message(OpKind kind, const MessageSpec& spec,
               const std::vector<ValueId>& args);
  // A Reject that reports a program stanli cannot lower, not a Stan
  // error. Like CheckIndex it may throw and dead-code elimination keeps it,
  // but it is not an effect: the program need not run for it alone.
  void unsupported_check(const MessageSpec& spec);
  // Throws std::out_of_range unless 1 <= i <= extent (Stan's index rule).
  // A non-empty `label` is Stan Math's name for the indexing, such as
  // "vector[uni] indexing", and the message is Stan's; sub holds its
  // message index plus one.
  void check_index(ValueId i, int64_t extent, const std::string& label = {});

  using ForBody = std::function<std::vector<ValueId>(
      ValueId i, const std::vector<ValueId>& carried)>;
  // for (i in lo:hi), Stan's inclusive bounds; returns the final carried.
  std::vector<ValueId> for_loop(ValueId lo, ValueId hi,
                                const std::vector<ValueId>& init,
                                const ForBody& body);
  // before(carried) returns {condition, forwarded}; after(forwarded)
  // returns the next carried. Returns the forwarded values of the last
  // `before`, whose condition was false.
  using WhileBefore = std::function<std::pair<ValueId, std::vector<ValueId>>(
      const std::vector<ValueId>& carried)>;
  using WhileAfter = std::function<std::vector<ValueId>(
      const std::vector<ValueId>& forwarded)>;
  std::vector<ValueId> while_loop(const std::vector<ValueId>& init,
                                  const WhileBefore& before,
                                  const WhileAfter& after);
  using Branch = std::function<std::vector<ValueId>()>;
  std::vector<ValueId> if_else(ValueId c, const Branch& then_branch,
                               const Branch& else_branch);

  // Low level: appends an op to the current region.
  uint32_t emit(OpKind kind, uint16_t sub, const std::vector<ValueId>& ins,
                const std::vector<ValueId>& outs, uint32_t aux = 0,
                uint8_t law = 0, uint8_t flags = 0, uint16_t n_regions = 0,
                uint32_t first_region = 0);
  ValueId emit1(OpKind kind, uint16_t sub, const std::vector<ValueId>& ins,
                Type out, uint32_t aux = 0, uint8_t law = 0, uint8_t flags = 0);
  uint32_t current_region() const { return region_; }
  void set_region(uint32_t r) { region_ = r; }

  // A point that rollback() returns the module and this builder to: the
  // sizes of the module's tables, the current function and region, and the
  // current region's op count. Everything that the builder added since is
  // dropped. It assumes that the module grew only by the builder's
  // appends: new values, ops, regions and table entries, ops at the end
  // of the current region or of regions added since, and parameters of
  // the current function (whose whole record the mark keeps).
  struct Mark {
    size_t types = 0, ops = 0, operands = 0, regions = 0, functions = 0;
    size_t pool = 0, sites = 0, messages = 0, message_specs = 0, idata = 0;
    size_t data_pool = 0, storage_of = 0, region_ops = 0;
    uint32_t fn = kNone, region = kNone;
    Function function;
  };
  Mark mark() const;
  void rollback(const Mark& at);

  // The pool offset of a run of values that this builder added before, or
  // of `x` appended now. A program reads the same data container (a
  // matrix of setup rows, a table of indexes) at many sites, and a copy
  // in the pool for each would grow it far beyond the data. Its values
  // must not be changed in place.
  uint32_t pool_offset(const std::vector<double>& x);

 private:
  uint8_t static_var_of(std::initializer_list<ValueId> ins) const;
  Module& m_;
  uint32_t fn_ = kNone;
  uint32_t region_ = kNone;
  std::unordered_map<uint64_t, std::vector<uint32_t>> pooled_;
};

// ---------------------------------------------------------------------------
// Passes

struct AdOptions {
  bool multi_sweep = false;
  bool run_cleanup = true;
  // Contract multiplies into their adds (contract_fma).
  bool contract_fma = true;
};
struct AdResult {
  uint32_t fwd_fn = kNone;
  uint32_t bwd_fn = kNone;
};

// Sets kNeedsAdjoint on the function's values: depends on a parameter and
// reaches a TargetAdd or a result. Never changes kStaticVar.
void compute_activity(Module& m, uint32_t fn_idx);
// Copy propagation, dead-code elimination (never an op with kEffect or
// kMayThrow, nor a Yield) and removal of adjoint updates to values without
// kNeedsAdjoint. No algebraic folding: x+0, x*0, x-x and 0/x stay.
void run_cleanup_passes(Module& m, uint32_t fn_idx);
// Lets SSA versions of a container (an Insert's base and result, a
// branch's results and yields, a loop's carried values) share storage
// where the old version is dead, through Module::storage_of. Call before
// layout_values, on a function without a reverse sweep; build_reverse_ad
// does the same for the functions that it generates.
void coalesce_versions(Module& m, uint32_t fn_idx);
// Assigns IrFrame::vals offsets to every value of the module.
// STANLI_STRICT selected a numeric tier that no longer exists. When it is
// set to anything but 0, the first call says once, through emit_diagnostic,
// that it is ignored.
// Called wherever a program is finished.
void note_strict_env_ignored();
// Turns each multiply whose only use is an add or subtract in the same
// region into a contracted Fma (kFmaContracted). Every pipeline runs it
// once, after cleanup and before AD, version
// coalescing and layout, so a values-only forward fuses the same pairs as
// the gradient's.
void contract_fma(Module& m);
// Lays out the values.
void layout_values(Module& m);
// A run [begin, end) of IrFrame::adj.
struct AdjRange {
  int64_t begin = 0;
  int64_t end = 0;
};
// The adjoint cells that a run of function `fn` (a Bwd function) can read
// or write: the cells of its parameters, its results, the values that its
// ops name as inputs or outputs at any depth and its regions' arguments,
// plus the cells of `also` (the values whose cells a caller seeds or reads,
// such as the forward's parameters and results). Sorted, disjoint and
// merged. A sweep that starts with these cells at zero gives the bits it
// gives from an all-zero array, and leaves every other cell as it was.
std::vector<AdjRange> touched_adjoint_ranges(
    const Module& m, uint32_t fn, const std::vector<ValueId>& also = {});
AdResult build_reverse_ad(Module& m, uint32_t fn_idx, AdOptions opt = {});
// `jacobian`, when not null, asks for STANLI_JIT_ENTRY_JACOBIAN of the pair
// (fwd_fn, bwd_fn) and holds the adjoint cells that it zeroes before each
// sweep (touched_adjoint_ranges).
std::vector<uint8_t> serialize_slr1(
    const Module& m, uint32_t fwd_fn, uint32_t bwd_fn = kNone,
    uint32_t wa_fn = kNone, uint32_t jvp_fn = kNone,
    const std::vector<AdjRange>* jacobian = nullptr);

// Runs a function of `m` on `frame`: 0, or 1 with frame.exception set.
int32_t interpret(const Module& m, uint32_t fn_idx, IrFrame& frame) noexcept;
// Runs op `oi` alone (a control op with its regions), as function fn_idx's
// interpreter would, on `frame`: the compile-time evaluation of single ops.
// Returns 0, or 1 with frame.exception set.
int32_t interpret_op(const Module& m, uint32_t fn_idx, IrFrame& frame,
                     uint32_t oi) noexcept;

class JitRunner;

// The native forward and reverse entries of an AD pair, for a caller that
// runs them many times (a solver callback's Jacobian) without
// JitRunner::run's per-call entry search and fork check
// (JitRunner::direct). Each entry takes the frame and `base` and returns
// what JitRunner::run returns.
using JacobianIo = stanli_jit_jacobian_io;
struct JitDirect {
  using EntryFn = int32_t (*)(IrFrame* frame, const void* base);
  using JacobianFn = int32_t (*)(IrFrame* frame, const void* base,
                                 const JacobianIo* io);
  const void* exec = nullptr;
  EntryFn fwd = nullptr;
  EntryFn bwd = nullptr;
  // The pair's Jacobian entry (STANLI_JIT_ENTRY_JACOBIAN), when compiled.
  JacobianFn jac = nullptr;
  const void* base = nullptr;
  explicit operator bool() const { return fwd != nullptr; }
};

// Owns one IrFrame and runs the functions of an AD pair (and, optionally,
// the plain log density and a write_array function) on it.
class OpProfile;

class InterpRunner {
 public:
  InterpRunner(const Module& m, AdResult ad, uint32_t logprob_fn = kNone,
               uint32_t wa_fn = kNone);
  InterpRunner(const InterpRunner&) = delete;
  InterpRunner& operator=(const InterpRunner&) = delete;

  void set_data(const double* data) {
    if (data != frame_.data) frame_.ctx_bound = 0;
    frame_.data = data;
  }
  void set_print_sink(std::string* sink) { frame_.print_sink = sink; }

  // LogProb: the Fwd, recording the tape; returns lp.
  double forward(const double* params);
  // The gradient of lp. Needs a forward since the last backward unless the
  // pair is multi-sweep.
  void backward(double* grad);
  // log_prob<double>: the plain function, values only.
  double forward_double(const double* params);
  void write_array(const double* params, double* out, WaRng* rng = nullptr);
  // A callback: results of the Fwd, then one vector-Jacobian product per
  // seed. Multi-sweep pairs allow any number of backward sweeps.
  void callback_forward(const double* params, double* results);
  void callback_backward(const double* seeds, double* grad);
  // callback_forward on io.inputs, then the Jacobian rows, written where
  // `io` says: row r from one reverse sweep with result element r's
  // adjoint 1 and every other cell that the sweep can touch 0
  // (touched_adjoint_ranges), which gives the bits of callback_backward
  // seeded with that element. A single-sweep pair allows one result
  // element. Native code runs it through the pair's Jacobian entry when
  // there is one.
  void callback_jacobian(const JacobianIo& io);
  // One reverse sweep seeded with `seeds` on the results (null: zero) and
  // `lp_adj` on the accumulated target; writes the parameter gradient.
  void reverse(const double* seeds, double lp_adj, double* grad);
  // The same sweep with each parameter's adjoint cell starting from
  // grad's value instead of zero; grad receives the totals.
  void reverse_continue(const double* seeds, double lp_adj, double* grad);
  // The results that the last forward of the AD pair (or write_array) left.
  void read_results(uint32_t fn, double* out) const;
  uint32_t fwd_fn() const { return ad_.fwd_fn; }

  IrFrame& frame() { return frame_; }
  const EvalState& eval_state() const { return eval_; }
  // The chain's reduce_sum team, which an OP_REDUCE_SUM site runs its
  // children on (null: the calling thread alone).
  void set_reduce_context(ReduceExecutionContext* context) {
    eval_.reduce = context;
  }
  // Runs every function through `code` from now on: its generated code
  // where it has an entry, the interpreter otherwise. Both give the same
  // bits. `code` must have been compiled from this runner's module; null
  // goes back to the interpreter.
  void set_jit(std::shared_ptr<const JitRunner> code);
  // Runs the plain function (forward_double) through `code`, which was
  // compiled for it alone, instead of set_jit's code.
  void set_values_jit(std::shared_ptr<const JitRunner> code);
  const JitRunner* jit() const { return jit_ ? jit_.get() : values_jit_.get(); }
  // Counts and times every op of every run in `prof` (stanlir_profile.hpp),
  // which must come from profile_open for this runner's module. Generated
  // code is not profiled: a profiled runner must not have set_jit's code.
  void set_profile(std::shared_ptr<OpProfile> prof);
  int64_t n_params() const;
  int64_t n_results() const;

 private:
  void prepare(int32_t mode, bool values_only);
  // The part of prepare outside the frame's tape, lp and mode, which the
  // Jacobian entry sets itself.
  void prepare_eval(int32_t mode, bool values_only);
  void load_params(const Function& fn, const double* params);
  // Fills the Args' slots of prefill_ when frame_.data is the module's
  // data, and records which data they hold (see Prefill).
  void fill_args();
  void run_or_throw(uint32_t fn);
  // Records n adjoint elements zeroed outside any op, from tick `since`.
  void note_zeroed(int64_t n, uint64_t since);
  void run_backward(const double* seeds, double lp_adj, double* grad,
                    bool continue_params = false);
  [[noreturn]] void throw_failure();

  const Module& m_;
  AdResult ad_;
  uint32_t lp_fn_;
  uint32_t wa_fn_;
  std::vector<double> vals_;
  std::vector<double> adj_;
  // Per parameter and per result of the forward function, in order: its
  // adjoint cell's offset in adj_ (-1 for none) and its length.
  struct CellAt {
    int64_t off;
    int64_t len;
  };
  std::vector<CellAt> param_cells_, result_cells_;
  // The same for the values of the forward function's parameters and
  // results: their offsets in vals_.
  std::vector<CellAt> param_vals_, result_vals_;
  std::vector<KernelCtx> ctxs_;
  std::vector<std::unique_ptr<KernelState>> states_;
  std::vector<KernelState*> state_ptrs_;
  std::vector<const void*> site_fns_;
  EvalState eval_;
  IrFrame frame_;
  std::shared_ptr<const JitRunner> jit_;
  std::shared_ptr<const JitRunner> values_jit_;
  // jit_'s entries for the AD pair, which forward, the reverse sweeps and
  // callback_jacobian call directly; empty without native code for both
  // functions.
  JitDirect direct_;
  // The cells that callback_jacobian zeroes before each sweep, computed at
  // its first call.
  std::vector<AdjRange> jac_zero_;
  bool jac_zero_ready_ = false;
  // The Const and Arg outputs that vals_ holds from construction on, whose
  // ops the interpreter skips (stanlir_interp.cpp); null for none.
  struct Prefill;
  std::shared_ptr<Prefill> prefill_;
  std::shared_ptr<OpProfile> prof_;
};

}  // namespace ir
}  // namespace stanli

// Runtime trampolines shared by the interpreter and generated code. Neither
// throws: a C++ exception is stored in frame->exception and 1 is returned.
extern "C" int32_t stanli_ir_call(stanli::KernelCtx* ctx,
                                  stanli::ir::KernelFn fn,
                                  stanli::ir::IrFrame* frame) noexcept;
extern "C" int32_t stanli_ir_grow(stanli::ir::IrFrame* frame, int32_t which,
                                  int64_t need) noexcept;
// STANLI_JIT_FN_COUNT callouts, indexed by stanli_jit_fn_id.
extern "C" const void* const* stanli_jit_default_fns() noexcept;

#endif
