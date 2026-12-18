// The JIT: a code generator for post-AD StanLIR-Core modules that reads
// ir::Module directly. It lowers each function to the SSA IR of
// libs/microjit, which compiles it for the host: ARM64 (NEON) or x86-64
// (SSE2, SSE4.1 or AVX2+FMA) under AAPCS64, Apple64, SysV or Win64, or in an
// Emscripten build, a WebAssembly module with SIMD128 that the browser
// compiles (microjit::compile_wasm). The frontend has no code for any one
// instruction set; vector loops take their width from the target
// (Target::f64_lanes). Native builds have it with STANLI_ENABLE_JIT (the
// default on ARM64 and x86-64 hosts; STANLI_HAS_JIT), and JitRunner runs
// its entries directly. The Emscripten builds always have it
// (STANLI_HAS_WASM_JIT), and JitRunner runs its modules through
// JavaScript.
//
// Layout:
//   jit_microjit_emit.hpp   the emitter: IR walker, SSA environment, op
//   lowering jit_microjit.cpp        the driver (compile, install, run), scalar
//   ops, loops jit_microjit_vec.cpp    ops on vectors of any length
//   jit_microjit_block.cpp  FOR_BLOCK and chunk-reduce loops
//   jit_helpers.cpp         the C-ABI helpers that generated code calls
//
// Results are bitwise those of the interpreter: generated code computes
// each op in the interpreter's order with the interpreter's own functions,
// and runs FOR_BLOCK loops from the interpreter's block programs
// (stanlir_block_prog.hpp). Internal to the runtime.
//
// Known differences. The runtime compiles a program on a worker thread
// while its runners interpret, and each runner switches to the compiled
// code at the start of a later evaluation, so which evaluations run native
// code depends on timing. That is sound only because both paths give the
// same bits; test_jit_bits checks it over the corpus (TESTING.md). The one
// exception is the sign bit of a NaN that arithmetic produces, which
// depends on how the C++ compiler arranged an expression (clang rewrites
// `t * -sin(x)` as `(-t) * sin(x)`), so differential tests compare NaNs by
// class, not by bits.
#ifndef STANLI_JIT_MICROJIT_HPP
#define STANLI_JIT_MICROJIT_HPP

#include <stanli/stanli_jit.h>
#include <stanli/stanlir.hpp>

#if defined(STANLI_HAS_JIT) || defined(STANLI_HAS_WASM_JIT)
#define STANLI_CPPJIT_FRONTEND 1
#endif

#ifdef STANLI_CPPJIT_FRONTEND
#include <microjit/codegen.hpp>
#include <microjit/exec.hpp>
#endif

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace stanli {
namespace ir {

// Per-op interpreter fallback for ops that the JIT does not lower yet
// (stanlir_interp.cpp): interpret_op with the op's VM code compiled once.
// skip/source are InterpRunner's prefill arrays, so that kernels read data
// operands of two or more elements in place as InterpRunner does.
struct FallbackSkips {
  const uint8_t* skip = nullptr;
  size_t n = 0;
  const double* data = nullptr;
  const int32_t* source = nullptr;
  size_t n_source = 0;
};
void* interpret_op_prepare(const Module& m, uint32_t fn_idx, IrFrame& frame,
                           OpId oi, const FallbackSkips& sk) noexcept;
int32_t interpret_op_cached(void* prepared, const Module& m, uint32_t fn_idx,
                            IrFrame& frame, OpId oi) noexcept;
void interpret_op_release(void* prepared) noexcept;

#ifdef STANLI_CPPJIT_FRONTEND  // the JIT itself
namespace cppjit {

// Whether this build and target have the C++ JIT.
bool built() noexcept;

struct Stats {
  uint64_t ops_native = 0;      // static ops lowered to machine code
  uint64_t ops_fallback = 0;    // static ops that call the interpreter
  uint64_t kernel_calls = 0;    // CallKernel/Rng sites
  uint64_t block_loops = 0;     // FOR_BLOCK loops run as NEON blocks
  uint64_t guarded_loops = 0;   // FOR_BLOCK loops native below the threshold
  uint64_t vm_loops = 0;        // ... that hand longer loops to the VM
  uint64_t unrolled_loops = 0;  // For loops emitted as copies of the body
  uint64_t pinned_fp = 0;       // loop-carried values kept in registers
  uint64_t env_spills = 0;      // times the environment grew past kEnvCap
  uint64_t code_bytes = 0;
  double compile_us = 0;
  std::string fallback_kinds;  // "Kind.sub xN,..." of the fallback ops
  std::string target;          // the microjit target and lanes: "x64-avx2/W4"
  // A WebAssembly target: locals after reuse, and functions that run as a
  // dispatch loop (irreducible control flow).
  int wasm_locals = 0;
  int wasm_dispatched = 0;
};

// One kernel call (CallKernel Forward/ForwardSaveScratch/BackwardPop/
// BackwardRead with static lengths) with the interpreter's lookups done.
struct KernelSlot {
  uint32_t site;
  uint8_t call;  // KernelCall
  uint8_t unit_seed;
  int n;                                    // inputs
  int64_t in_off[6], in_len[6], in_adj[6];  // vals / adj offsets (-1 none)
  uint8_t in_src[6];  // 0: vals; 1: pool + in_aux (Const); 2: data + in_aux
  uint32_t in_aux[6];
  int64_t out_off, out_len, out2_off, out2_len;
  int64_t out_adj, out_adj_len, out2_adj;  // adj offsets (-1 none)
  int64_t scratch_len;
  // The fast path (lower_kernel): the op's own context in frame.ctxs, which
  // h_fill_ctxs fills once per frame, and the site fields that it stores.
  uint32_t ctx = 0;
  uint8_t variant = 0;
  // A site whose inputs have run-time lengths (KernelSite::dyn_lengths):
  // h_kernel and h_kernel_dyn narrow the views as the interpreter does.
  uint8_t dyn_lengths = 0;
  int8_t dyn_extent_in = -1;
  int64_t dyn_capacity = 0;
  // A kCompensated backward call (the interpreter's exec_kernel_fold): the
  // distinct cells that have a compensation, as adj offsets and lengths.
  // fold_direct: the gather pullback that takes the compensation as its
  // scratch.
  int n_fold = 0;
  bool fold_direct = false;
  int64_t fold_cell[8], fold_comp[8], fold_len[8];
};

// The kernel calls of one function that use their own contexts. The entry
// calls h_fill_ctxs while bit fn of IrFrame::ctx_bound is clear.
struct CtxFill {
  std::vector<const KernelSlot*> ops;
  int64_t need = 0;  // contexts that the frame must have
  uint32_t fn = 0;
};

// One AdjAccum.BinaryRule of length 1 (the interpreter's vm_adj_bin_gen).
struct BinRule {
  int64_t ca, cb, va, vb, vy, vs;
  uint8_t bop, law, ow;
};

struct FallbackSlot {
  FallbackSkips sk;
  const Module* m = nullptr;
  uint32_t fn = 0;
  uint32_t op = 0;
  // STANLI_CPP_JIT_COUNT (debug switch): how often the slot ran, and its
  // label ("Kind.sub" with "@loop" inside a loop); Code's destructor prints
  // the counts.
  bool count = false;
  mutable std::atomic<uint64_t> calls{0};
  std::string label;
  // The key of this slot's prepared op in each frame's FrameOpCache:
  // unique in the process, so that a later slot at the same address never
  // finds this one's op.
  const uint64_t uid = next_uid();
  static uint64_t next_uid() noexcept;
};

struct AdjRuleSlot;
struct VElemSlot;

// Per value of one function: whether Emitter::put may defer its store, and
// how many of the function's ops read it (Emitter::build_defer).
struct DeferInfo {
  std::vector<uint8_t> ok;
  std::vector<uint32_t> readers;
};

// One installation of a module's entries, all from one fork epoch.
struct ExecMem {
  microjit::ExecMem fn[STANLI_JIT_FUNCTION_ENTRY_COUNT];
  // That epoch, or 0 when no entry is installed (is_current compares it).
  uint64_t epoch = 0;
  // The Jacobian entry (STANLI_JIT_ENTRY_JACOBIAN) of entries 0 and 1, when
  // compiled: it calls them by address, so each installation builds its own.
  microjit::ExecMem jac;
};

// What the Jacobian entry needs to know of the module: per parameter and
// result of the forward, its value offset, length and adjoint cell (-1:
// none), and the cells that the backward can touch.
struct JacPlan {
  struct Io {
    int64_t off = 0, len = 0, cell = -1;
  };
  std::vector<Io> params, results;
  std::vector<AdjRange> zero;
};

// The fork epoch of this process (microjit::fork_epoch): nonzero, and new
// in each child of fork().
uint64_t fork_epoch() noexcept;
// Whether the host can run generated code (an ARM64 or x86-64 host), or,
// in an Emscripten build, whether the frontend can emit a module (always;
// whether the engine can compile it is JavaScript's question).
bool target_supported() noexcept;
// Whether this process can map executable memory: target_supported, and a
// probe install of one instruction succeeds. Probed once per fork epoch.
// Always false in an Emscripten build.
bool exec_available() noexcept;

// The compiled code of one module: immutable after compile(), so any number
// of threads may run it, each with its own frame. After fork() the first
// run in the child installs the code again.
struct Code {
  // Per entry: the machine code (empty bytes: no such entry).
  microjit::Code fn[STANLI_JIT_FUNCTION_ENTRY_COUNT];
  bool has[STANLI_JIT_FUNCTION_ENTRY_COUNT] = {false, false, false, false};
  const Module* m = nullptr;
  // The interpreter fallback reads Arg slots that InterpRunner fills from
  // the module's own data; with other data bound, run() declines.
  bool needs_own_data = false;
  std::vector<uint8_t> skip;
  std::vector<int32_t> source;
  std::vector<std::unique_ptr<FallbackSlot>> slots;
  // STANLI_CPP_JIT_COUNT (debug switch): per block loop, how often it was
  // entered, failed its entry checks, ran a block, and replayed a block.
  struct BlockCounts {
    uint32_t op = 0;
    uint64_t n[4] = {0, 0, 0, 0};
  };
  std::vector<std::unique_ptr<BlockCounts>> block_counts;
  std::vector<std::unique_ptr<BinRule>> bin_rules;
  std::vector<std::unique_ptr<KernelSlot>> kernels;
  std::vector<std::unique_ptr<CtxFill>> fills;
  // Per value: stored by every function (Emitter::build_defer).
  std::vector<uint8_t> defer_shared;
  std::vector<std::unique_ptr<AdjRuleSlot>> adj_rules;
  std::vector<std::unique_ptr<VElemSlot>> velems;
  // Set when the module asked for a Jacobian entry (compile's `jacobian`).
  std::unique_ptr<JacPlan> jac;
  microjit::Target target;
  // A WebAssembly target: one module (microjit::compile_wasm) in which
  // export "e<k>" is entry k, and per entry the bytes of the alloca area
  // that each call passes as its last argument. fn[] stays empty.
  std::vector<uint8_t> wasm;
  uint32_t wasm_frame[STANLI_JIT_FUNCTION_ENTRY_COUNT] = {0, 0, 0, 0};

  // The installed copy for the current fork epoch.
  mutable std::mutex install_mu;
  mutable std::atomic<const ExecMem*> exec{nullptr};
  mutable std::vector<std::unique_ptr<ExecMem>> installs;
  ~Code();
  // The current installation, installing the code again after a fork;
  // null when the process refuses executable memory.
  const ExecMem* current() const noexcept;
};

struct Compiled {
  std::shared_ptr<Code> code;
  std::string error;  // non-empty: nothing compiled
  Stats stats;
};

// Compiles functions want[0..3] (kNone: skipped); want[k] becomes entry k.
// With `jacobian` (the cells that want[1] can touch), each installation
// also gets the Jacobian entry of entries 0 and 1.
Compiled compile(const Module& m,
                 const uint32_t want[STANLI_JIT_FUNCTION_ENTRY_COUNT],
                 const std::vector<AdjRange>* jacobian = nullptr);
// The Jacobian entry of installation `e`, or null.
using JacobianFn = int32_t (*)(IrFrame* frame, const void* base,
                               const JacobianIo* io);
JacobianFn jacobian_fn(const ExecMem& e) noexcept;

// The address of entry k in the current installation, or null.
using EntryFn = int32_t (*)(IrFrame* frame, const void* base);
EntryFn entry_fn(const Code& code, int entry) noexcept;
// The address of entry k in installation `e` of `code`, or null.
EntryFn entry_fn(const Code& code, const ExecMem& e, int entry) noexcept;
// Whether installation `e` may still be called in this process. A JitDirect
// keeps the installation that its entries point into: after a fork, another
// caller may install a fresh copy, and that must not make the parent's
// entries callable again.
inline bool is_current(const ExecMem& e) noexcept {
  return e.epoch != 0 && e.epoch == microjit::epoch_now();
}

// Runs entry k on the frame: 0 ok, 1 error stored in the frame, -1 not
// runnable (no such entry, other data bound, no executable memory).
int32_t run(const Code& code, int entry, IrFrame& frame) noexcept;

// ---- Helpers that generated code calls (jit_helpers.cpp) ------------------
// C ABI, never throw: 0 ok, 1 with the exception stored in the frame.
int32_t h_fallback(IrFrame* f, const FallbackSlot* s) noexcept;
int32_t h_unary(IrFrame* f, uint32_t op, uint32_t aux, double x,
                double* out) noexcept;
int32_t h_binary(IrFrame* f, uint32_t op, double a, double b,
                 double* out) noexcept;
int32_t h_unary_pb(IrFrame* f, uint32_t aux, uint32_t ow, double x, double y,
                   double t, double* cell) noexcept;
int32_t h_binary_pb(IrFrame* f, const BinRule* r) noexcept;
int32_t h_kernel(IrFrame* f, const KernelSlot* s) noexcept;
// A fast-path call of kernel fn at a site with run-time lengths.
int32_t h_kernel_dyn(IrFrame* f, const KernelSlot* s, const void* fn) noexcept;
int32_t h_fill_ctxs(IrFrame* f, const CtxFill* c) noexcept;
void h_fold_lp(IrFrame* f, double x) noexcept;
void h_fold_cell(double* c, double* e, double x) noexcept;
int32_t h_tape_grow(IrFrame* f, int32_t which, int64_t need) noexcept;
int32_t h_push_bit(IrFrame* f, double c) noexcept;
int32_t h_push_trip(IrFrame* f, int64_t t) noexcept;
void h_copy(double* dst, const double* src, int64_t n) noexcept;
void h_zero(double* dst, int64_t n) noexcept;

// FOR_BLOCK loops (jit_lower_block.cpp). h_block_bank returns this
// thread's tile bank, 64-byte aligned, zeroed when it grows, of at least
// `bytes` bytes; null (with the exception stored) when it cannot grow.
double* h_block_bank(IrFrame* f, int64_t bytes) noexcept;
// One call of a lane loop of a block program (blk::UnaryLoop and the
// others), which generated code writes into the bank: kind 0 UnaryLoop(p0,
// p1, n, aux), 1 BinaryLoop(p0, p1, p2, n), 2 UnaryPbLoop(p0, p1, p2, p3, n,
// aux), 3 BinaryPbLoop(p0, ..., p5, n, law).
// An AdjAccum rule over vectors (the interpreter's vm_adj_unary_v,
// vm_adj_bin_gen, vm_adj_fma_rule and vm_adj_fma_fold). Offsets are in doubles;
// a cell offset of -1 is an inactive operand. sa/sb/sc are 0 for a broadcast
// operand.
struct AdjRuleSlot {
  int64_t ca, cb, cc;
  int64_t ea, eb, ec;  // compensation cells (FMA fold), or -1
  int64_t va, vb, vc, vy, vseed;
  int64_t len;
  uint32_t op_aux;  // UnaryRule: the rule's aux; BinaryRule: the BinaryOp
  uint8_t law, sa, sb, sc;
  uint8_t ow;     // kAdjOverwrite
  uint8_t neg_p;  // FMA rule: kRuleNegProduct
  uint8_t neg_c;  // FMA rule: kRuleNegAddend
};
int32_t h_adj_unary_v(IrFrame* f, const AdjRuleSlot* r) noexcept;
int32_t h_adj_unary_fold(IrFrame* f, const AdjRuleSlot* r) noexcept;
int32_t h_adj_bin_v(IrFrame* f, const AdjRuleSlot* r) noexcept;
// The same, specialized to one op (h_adj_unary_v or h_adj_bin_v otherwise).
const void* adj_unary_v_fn(uint32_t op_aux);
const void* adj_bin_v_fn(uint32_t op);
const void* unary_pb_fn(uint32_t aux);  // h_unary_pb for one op
const void* binary_pb_fn(uint32_t op);  // h_binary_pb for one op
void h_adj_fma_v(IrFrame* f, const AdjRuleSlot* r) noexcept;
void h_adj_fma_fold(IrFrame* f, const AdjRuleSlot* r) noexcept;
// LogMix over len elements: y = special_value(LOG_MIX, a, b, c), and its
// pullback as exec_adj_accum_cold runs it (va, vb, vc, vy, vseed; sa, sb,
// sc; ca, cb, cc; ow).
int32_t h_log_mix_v(IrFrame* f, const AdjRuleSlot* r) noexcept;
int32_t h_log_mix_pb(IrFrame* f, const AdjRuleSlot* r) noexcept;

// A Unary (kind 0), Binary (1) or FMA Ternary (2) op over a vector, run by
// the interpreter's VUnary/VAdd/.../VBinGen/VFma loops. strides packs the
// operand strides as the interpreter does; alias is its overlap bit.
struct VElemSlot {
  uint32_t kind, op, aux, len;
  uint32_t y, a, b, c;
  uint16_t strides;
  uint8_t alias;
};
int32_t h_velem(IrFrame* f, const VElemSlot* s) noexcept;

struct BlkCall {
  void (*fn)();
  const double* p[6];
  int64_t n;
  uint64_t aux;
  uint64_t kind;
};
int32_t h_blk_call(IrFrame* f, const BlkCall* c) noexcept;

// The interpreter's unary_value / binary_value for one op, as a plain
// function that cannot throw, or nullptr when the op can throw (checked
// log1p, integer ops, tables) and needs h_unary / h_binary.
using PureUnary = double (*)(double);
using PureBinary = double (*)(double, double);
PureUnary pure_unary(uint16_t op, uint32_t aux) noexcept;
PureBinary pure_binary(uint16_t op) noexcept;

}  // namespace cppjit
#endif  // STANLI_CPPJIT_FRONTEND
}  // namespace ir
}  // namespace stanli

#endif
