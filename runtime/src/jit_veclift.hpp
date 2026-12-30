// The JIT: a code generator for post-AD StanLIR-Core modules that reads
// ir::Module directly. It lowers each function to the SSA IR of
// libs/veclift, which compiles it for the host: ARM64 (NEON) or x86-64
// (SSE2, SSE4.1 or AVX2+FMA) under AAPCS64, Apple64, SysV or Win64, or in an
// Emscripten build, a WebAssembly module with SIMD128 that the browser
// compiles (veclift::compile_wasm). The frontend has no code for any one
// instruction set; vector loops take their width from the target
// (Target::f64_lanes). Native builds have it with STANLI_ENABLE_JIT (the
// default on ARM64 and x86-64 hosts; STANLI_HAS_JIT), and JitRunner runs
// its entries directly. The Emscripten builds always have it
// (STANLI_HAS_WASM_JIT), and JitRunner runs its modules through
// JavaScript.
//
// Layout:
//   jit_veclift_emit.hpp   the emitter: IR walker, SSA environment, op
//   lowering jit_veclift.cpp        the driver (compile, install, run), scalar
//   ops, loops jit_veclift_vec.cpp    ops on vectors of any length
//   jit_veclift_block.cpp  FOR_BLOCK and chunk-reduce loops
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
#ifndef STANLI_JIT_VECLIFT_HPP
#define STANLI_JIT_VECLIFT_HPP

#include <atomic>
#include <thread>
#include <stanli/stanli_jit.h>
#include <stanli/stanlir.hpp>

#include "stanlir_kernel_exec.hpp"

#if defined(STANLI_HAS_JIT) || defined(STANLI_HAS_WASM_JIT)
#define STANLI_CPPJIT_FRONTEND 1
#endif

#ifdef STANLI_CPPJIT_FRONTEND
#include <veclift/cache.hpp>
#include <veclift/codegen.hpp>
#include <veclift/exec.hpp>
#endif

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace stanli {
namespace ir {

// Shared message and CheckIndex error formatting (stanlir_interp.cpp), used by
// jit_helpers.cpp so native code produces identical messages and exceptions.
void exec_op_message(const Module& m, IrFrame& f, int32_t kind, uint32_t aux,
                     size_t n, const double* const* values,
                     const int64_t* lens);
[[noreturn]] void exec_check_index_fail(const Module& m, double raw,
                                        int64_t size, uint32_t sub);

#ifdef STANLI_CPPJIT_FRONTEND  // the JIT itself
namespace cppjit {

// Whether this build and target have the C++ JIT.
bool built() noexcept;

struct Stats {
  uint64_t ops_native = 0;      // static ops lowered to machine code
  uint64_t kernel_calls = 0;    // CallKernel/Rng sites
  uint64_t block_loops = 0;     // FOR_BLOCK loops run as SIMD blocks
  uint64_t unrolled_loops = 0;  // For loops emitted as copies of the body
  uint64_t env_spills = 0;      // times the environment grew past kEnvCap
  uint64_t code_bytes = 0;
  double compile_us = 0;
  std::string target;  // the veclift target and lanes: "x64-avx2/W4"
  // A WebAssembly target: locals after reuse, and functions that run as a
  // dispatch loop (irreducible control flow).
  int wasm_locals = 0;
  int wasm_dispatched = 0;
};

// One kernel call (CallKernel Forward/ForwardSaveScratch/BackwardPop/
// BackwardRead or Rng with static lengths) with the interpreter's lookups done.
struct KernelSlot {
  uint32_t site;
  uint8_t call;  // KernelCall
  uint8_t unit_seed;
  int n;  // inputs
  int64_t in_off[6], in_len[6], in_adj[6],
      in_adj_len[6];  // vals / adj offsets (-1 none)
  uint8_t in_src[6];  // 0: vals; 1: pool + in_aux (Const); 2: data + in_aux
  uint32_t in_aux[6];
  int64_t out_off, out_len, out2_off, out2_len;
  int64_t out_adj, out_adj_len, out2_adj;  // adj offsets (-1 none)
  int64_t scratch_len;
  // The fast path (lower_kernel): the op's own context in frame.ctxs, which
  // h_fill_ctxs fills once per frame, and the site fields that it stores.
  uint32_t ctx = 0;
  uint8_t variant = 0;
  // A kCompensated backward call (the interpreter's exec_kernel_fold): the
  // distinct cells that have a compensation, as adj offsets and lengths.
  // fold_direct: the gather pullback that takes the compensation as its
  // scratch.
  int n_fold = 0;
  bool fold_direct = false;
  FoldCell fold[kMaxFoldCells];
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

// Parallel copy pairs for overlapping carried values / yields of length > 16.
struct CopyPair {
  int64_t dst, src, len;
};
struct CopyParallelSlot {
  std::vector<CopyPair> pairs;
};

// Cold Print / Reject / FatalError op metadata.
struct MessageSlot {
  int32_t kind = 0;  // 0: Print, 1: Reject, 2: FatalError
  uint32_t aux = 0;
  std::vector<int64_t> offs;
  std::vector<int64_t> lens;
};

// Vector-indexed OpKind::Insert metadata.
struct InsertVecSlot {
  int64_t y_off = 0, x_off = 0, size = 0;
  int64_t idx_off = 0, n_idx = 0;
  int64_t v_off = 0, lv = 0;
  uint8_t save_old = 0;
};

// Compensated DensityBackwardPop / DensityBackwardRead metadata.
struct DensityBwdSlot {
  int64_t scratch_len = 0;
  int64_t out_adj = -1;
  int n_args = 0;
  int64_t arg_cell[6] = {};
  int64_t arg_off[6] = {};
  int64_t arg_len[6] = {};
  int n_fold = 0;
  FoldCell fold[kMaxFoldCells] = {};
  uint8_t is_read = 0;
  uint8_t ow = 0;
};

struct AdjRuleSlot;
struct VElemSlot;

// Per value of one function: whether Emitter::put may defer its store, and
// how many of the function's ops read it (Emitter::build_defer).
struct DeferInfo {
  std::vector<uint8_t> ok;
  std::vector<uint32_t> readers;
};

// One installation of a module's entries, packed into one W^X slab per fork
// epoch.
struct ExecMem {
#ifdef STANLI_CPPJIT_FRONTEND
  veclift::OwnedExecSlab slab;
  // The Jacobian entry (STANLI_JIT_ENTRY_JACOBIAN) of entries 0 and 1, when
  // compiled: it calls them by address, so each installation builds its own.
  veclift::OwnedExecMem jac;
#endif
  void* fn[STANLI_JIT_FUNCTION_ENTRY_COUNT] = {nullptr, nullptr, nullptr,
                                               nullptr};
  // That epoch, or 0 when no entry is installed (is_current compares it).
  uint64_t epoch = 0;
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

// The fork epoch of this process (veclift::fork_epoch): nonzero, and new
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
  veclift::Code fn[STANLI_JIT_FUNCTION_ENTRY_COUNT];
  bool has[STANLI_JIT_FUNCTION_ENTRY_COUNT] = {false, false, false, false};
  const Module* m = nullptr;
  // Fill-once Arg ops skipped at compile time expect the module's own data;
  // with other data bound, run() declines.
  bool needs_own_data = false;
  std::vector<int32_t> source;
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
  std::vector<std::unique_ptr<CopyParallelSlot>> copy_parallels;
  std::vector<std::unique_ptr<MessageSlot>> messages;
  std::vector<std::unique_ptr<InsertVecSlot>> insert_vecs;
  std::vector<std::unique_ptr<DensityBwdSlot>> density_bwds;
  // Set when the module asked for a Jacobian entry (compile's `jacobian`).
  std::unique_ptr<JacPlan> jac;
  veclift::Target target;
  // A WebAssembly target: one module (veclift::compile_wasm) in which
  // export "e<k>" is entry k, and per entry the bytes of the alloca area
  // that each call passes as its last argument. fn[] stays empty.
  std::vector<uint8_t> wasm;
  uint32_t wasm_frame[STANLI_JIT_FUNCTION_ENTRY_COUNT] = {0, 0, 0, 0};

  // The installed copy for the current fork epoch. Uses an epoch-tagged lock
  // so a forked child can immediately reclaim a lock held by a parent thread.
  struct InstallLock {
    mutable std::atomic<uint64_t> held_epoch{0};
    void lock() const noexcept {
#if defined(_WIN32) || defined(__EMSCRIPTEN__)
      uint64_t expected = 0;
      while (!held_epoch.compare_exchange_weak(
          expected, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
        expected = 0;
        std::this_thread::yield();
      }
#else
      const uint64_t me = veclift::fork_epoch();
      for (;;) {
        uint64_t cur = held_epoch.load(std::memory_order_relaxed);
        if (cur != me &&
            held_epoch.compare_exchange_weak(cur, me, std::memory_order_acquire,
                                             std::memory_order_relaxed))
          return;
        std::this_thread::yield();
      }
#endif
    }
    void unlock() const noexcept {
      held_epoch.store(0, std::memory_order_release);
    }
  };
  mutable InstallLock install_mu;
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
  return e.epoch != 0 && e.epoch == veclift::epoch_now();
}

// Runs entry k on the frame: 0 ok, 1 error stored in the frame, -1 not
// runnable (no such entry, other data bound, no executable memory).
int32_t run(const Code& code, int entry, IrFrame& frame) noexcept;

// ---- Helpers that generated code calls (jit_helpers.cpp) ------------------
// C ABI, never throw: 0 ok, 1 with the exception stored in the frame.
int32_t h_unary(IrFrame* f, uint32_t op, uint32_t aux, double x,
                double* out) noexcept;
int32_t h_binary(IrFrame* f, uint32_t op, double a, double b,
                 double* out) noexcept;
int32_t h_kernel(IrFrame* f, const KernelSlot* s) noexcept;
int32_t h_fill_ctxs(IrFrame* f, const CtxFill* c) noexcept;
int32_t h_density_bwd_fold(IrFrame* f, const DensityBwdSlot* s) noexcept;
void h_fold_cell(double* c, double* e, double x) noexcept;
int32_t h_tape_grow(IrFrame* f, int32_t which, int64_t need) noexcept;
int32_t h_push_bit(IrFrame* f, double c) noexcept;
int32_t h_push_trip(IrFrame* f, int64_t t) noexcept;
void h_copy(double* dst, const double* src, int64_t n) noexcept;
void h_zero(double* dst, int64_t n) noexcept;
int32_t h_copy_parallel(IrFrame* f, const CopyParallelSlot* s) noexcept;
int32_t h_message(IrFrame* f, const MessageSlot* s) noexcept;
int32_t h_insert_vec(IrFrame* f, const InsertVecSlot* s) noexcept;

// Cold error-throw helpers: store the exact interpreter exception and return 1.
int32_t h_throw_index(IrFrame* f, double raw, int64_t size) noexcept;
int32_t h_throw_check_index(IrFrame* f, double raw, int64_t size,
                            uint32_t sub) noexcept;
int32_t h_throw_cast_i32(IrFrame* f) noexcept;
int32_t h_throw_range(IrFrame* f) noexcept;
int32_t h_throw_tape_underflow(IrFrame* f, int32_t which) noexcept;
int32_t h_throw_logic(IrFrame* f, const char* msg) noexcept;
int32_t h_throw_invalid_arg(IrFrame* f, const char* msg) noexcept;

// FOR_BLOCK loops (jit_lower_block.cpp). h_block_bank returns this
// thread's tile bank, 64-byte aligned, zeroed when it grows, of at least
// `bytes` bytes; null (with the exception stored) when it cannot grow.
double* h_block_bank(IrFrame* f, int64_t bytes) noexcept;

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
int32_t h_adj_unary_fold(IrFrame* f, const AdjRuleSlot* r) noexcept;
int32_t h_adj_bin_fold(IrFrame* f, const AdjRuleSlot* r) noexcept;
// The helpers that run them (vm_adj_unary_v and vm_adj_bin_gen), compiled
// for the rule's op where there is a copy for it.
const void* adj_unary_v_fn(uint32_t op_aux);
const void* adj_bin_v_fn(uint32_t op);
// The helpers for one element of a UnaryRule (int32_t(IrFrame*, aux, ow, x,
// y, t, cell)) and a BinaryRule (int32_t(IrFrame*, const BinRule*)).
const void* unary_pb_fn(uint32_t aux);
const void* binary_pb_fn(uint32_t op);
void h_adj_fma_v(IrFrame* f, const AdjRuleSlot* r) noexcept;
void h_adj_fma_fold(IrFrame* f, const AdjRuleSlot* r) noexcept;
void h_adj_fma_fold_alias(IrFrame* f, const AdjRuleSlot* r) noexcept;
// LogMix over len elements: y = special_value(LOG_MIX, a, b, c), and its
// pullback as ColdCtx::exec_adj_accum runs it (va, vb, vc, vy, vseed; sa, sb,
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

// The interpreter's unary_value / binary_value for one op, as a plain
// function that cannot throw, or nullptr when the op can throw (checked
// log1p, integer ops, tables) and needs h_unary / h_binary.
using PureUnary = double (*)(double);
using PureBinary = double (*)(double, double);
PureUnary pure_unary(uint16_t op, uint32_t aux) noexcept;
PureBinary pure_binary(uint16_t op) noexcept;
// libm std::log for adjoint rules (pow_rule, lmultiply_rule) that call
// std::log directly rather than unary_value_of<UnaryOp::Log>.
double std_log_pure(double x) noexcept;
double std_fma_pure(double a, double b, double c) noexcept;
double erfc_slope_pure(double x) noexcept;
double digamma_pure(double x) noexcept;
double phi_unchecked_pure(double x) noexcept;
double inv_phi_unchecked_pure(double x) noexcept;
double lbeta_unchecked_pure(double a, double b) noexcept;

}  // namespace cppjit
#endif  // STANLI_CPPJIT_FRONTEND
}  // namespace ir
}  // namespace stanli

#endif
