// Zero-dependency C++ StanLIR-Core -> WebAssembly binary emitter.
//
// Emits a compact, valid WebAssembly binary module directly from a verified
// StanLIR-Core Module (or StanLirProgram), supporting both WASM SIMD128
// (f64x2 / v128 for kForBlock BlockLoopPlan loops and vector ops) and pure
// scalar f64 fallback (emit_simd128 = false).
//
// ABI:
// - Imports `env.memory` (shared linear memory with stanli.wasm) and only the
//   minimal `env.*` C runtime helpers actually referenced by the module.
// - Exports `run_forward(ctx: i32) -> f64`, `run_backward(ctx: i32, seed:
// f64)`,
//   `run_fwd_bwd(ctx: i32) -> f64`, `run_write_array(ctx: i32) -> i32`, and
//   `run_plain(ctx: i32) -> f64` according to which functions are requested.
// - Every exported function receives a pointer to a WasmExecCtx in linear
//   memory whose layout is identical on wasm32 and 64-bit native hosts.
#ifndef STANLI_STANLIR_WASM_EMIT_HPP
#define STANLI_STANLIR_WASM_EMIT_HPP

#include <stanli/stanlir.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_runner.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace stanli {
namespace ir {

// Fixed-layout execution context passed by linear-memory offset (`i32`) to
// emitted WASM functions. All pointers are stored as 32-bit linear memory
// offsets so the struct layout is identical on wasm32 and 64-bit native hosts
// (enabling bit-exact native unit testing of the emitter).
struct alignas(8) WasmExecCtx {
  uint32_t frame = 0;       // offset 0:   IrFrame* (for C helper callouts)
  uint32_t vals = 0;        // offset 4:   IrFrame::vals (double*)
  uint32_t adj = 0;         // offset 8:   IrFrame::adj (double*)
  uint32_t data = 0;        // offset 12:  IrFrame::data (const double*)
  uint32_t pool = 0;        // offset 16:  IrFrame::pool (const double*)
  uint32_t scratch = 0;     // offset 20:  aligned double* scratch buffer
  uint32_t tape_f64 = 0;    // offset 24:  TapeArena::f64 (double*)
  uint32_t tape_bits = 0;   // offset 28:  TapeArena::bits (uint64_t*)
  uint32_t tape_trips = 0;  // offset 32:  TapeArena::trips (int64_t*)
  uint32_t status = 0;      // offset 36:  0 = ok, 1 = exception stored in frame
  int64_t tape_f64_top = 0;   // offset 40
  int64_t tape_f64_cap = 0;   // offset 48
  int64_t tape_f64_cur = 0;   // offset 56
  int64_t tape_bit_top = 0;   // offset 64
  int64_t tape_bit_cap = 0;   // offset 72
  int64_t tape_bit_cur = 0;   // offset 80
  int64_t tape_trip_top = 0;  // offset 88
  int64_t tape_trip_cap = 0;  // offset 96
  int64_t tape_trip_cur = 0;  // offset 104
  double lp = 0.0;            // offset 112
  double lp_comp = 0.0;       // offset 120
  double lp_adj = 1.0;        // offset 128
};

static_assert(offsetof(WasmExecCtx, frame) == 0);
static_assert(offsetof(WasmExecCtx, vals) == 4);
static_assert(offsetof(WasmExecCtx, adj) == 8);
static_assert(offsetof(WasmExecCtx, data) == 12);
static_assert(offsetof(WasmExecCtx, pool) == 16);
static_assert(offsetof(WasmExecCtx, scratch) == 20);
static_assert(offsetof(WasmExecCtx, tape_f64) == 24);
static_assert(offsetof(WasmExecCtx, tape_bits) == 28);
static_assert(offsetof(WasmExecCtx, tape_trips) == 32);
static_assert(offsetof(WasmExecCtx, status) == 36);
static_assert(offsetof(WasmExecCtx, tape_f64_top) == 40);
static_assert(offsetof(WasmExecCtx, tape_f64_cap) == 48);
static_assert(offsetof(WasmExecCtx, tape_f64_cur) == 56);
static_assert(offsetof(WasmExecCtx, tape_bit_top) == 64);
static_assert(offsetof(WasmExecCtx, tape_bit_cap) == 72);
static_assert(offsetof(WasmExecCtx, tape_bit_cur) == 80);
static_assert(offsetof(WasmExecCtx, tape_trip_top) == 88);
static_assert(offsetof(WasmExecCtx, tape_trip_cap) == 96);
static_assert(offsetof(WasmExecCtx, tape_trip_cur) == 104);
static_assert(offsetof(WasmExecCtx, lp) == 112);
static_assert(offsetof(WasmExecCtx, lp_comp) == 120);
static_assert(offsetof(WasmExecCtx, lp_adj) == 128);
static_assert(sizeof(WasmExecCtx) == 136);

struct WasmEmitOptions {
  // Emit WASM SIMD128 (0xfd prefix, f64x2 / v128) instructions for eligible
  // kForBlock (BlockLoopPlan) loops and contiguous vector ops. When false,
  // emits pure scalar f64 WASM with zero 0xfd opcodes.
  bool emit_simd128 = true;
  // Function indices in Module::functions to emit and export (kNone to omit).
  uint32_t fwd_fn = kNone;  // exported as "run_forward"(ctx: i32) -> f64
  uint32_t bwd_fn = kNone;  // exported as "run_backward"(ctx: i32, seed: f64)
  uint32_t fwdbwd_fn = kNone;  // exported as "run_fwd_bwd"(ctx: i32) -> f64
  uint32_t wa_fn = kNone;      // exported as "run_write_array"(ctx: i32) -> i32
  uint32_t plain_fn = kNone;   // exported as "run_plain"(ctx: i32) -> f64
};

struct WasmEmitStats {
  uint32_t ops_emitted = 0;
  // kForBlock loops emitted with the interpreter's block schedule, and how
  // many of them are kForChunkReduce loops.
  uint32_t block_loops = 0;
  uint32_t chunk_loops = 0;
  uint32_t imports_used = 0;
  uint32_t functions_emitted = 0;
  // Scalar IrFrame::vals slots kept in WebAssembly locals.
  uint32_t slots_in_locals = 0;
};

struct WasmEmitResult {
  bool ok = false;
  std::vector<uint8_t> wasm_bytes;
  // Empty when ok == true; describes why emission declined to fall back to
  // InterpRunner cleanly.
  std::string reason;
  // Minimum number of doubles required in WasmExecCtx::scratch.
  int64_t scratch_doubles = 64;
  WasmEmitStats stats;
};

// Emit a WebAssembly binary module for the requested functions of `m`.
WasmEmitResult emit_stanlir_wasm(const Module& m, const WasmEmitOptions& opts);

// Which passes of a kForBlock loop with a known trip count the emitter must
// keep, and the block width B that the loop uses at run time. One function
// gives both answers so that the emitter never omits a pass that the run
// time dispatch can reach. B follows vm_run_block_for in stanlir_interp.cpp:
// B = trip & ~3 for a loop with fewer than 64 trips whose bounds are both
// top-level Consts, else 64. A loop that int_range proves has 32 trips but
// whose bounds are defined inside a branch therefore keeps B = 64, runs no
// full block, and needs the tail pass.
struct WasmBlockTripPlan {
  bool known = false;   // the trip count is a compile-time constant
  int64_t trip = -1;    // trip count when known
  int64_t B = 64;       // block width when known
  bool i32_ok = false;  // the indices fit in int32 (when known)
  bool need_full = true;
  bool need_tail = true;
  // The scalar pass is needed for trips that the full and tail passes leave
  // (the emitter also keeps it when the body can fail or for other reasons).
  bool need_scalar = true;
};

inline WasmBlockTripPlan wasm_block_trip_plan(bool known, int64_t lo,
                                              int64_t hi, bool const_bounds,
                                              int lane_width) {
  constexpr int64_t kMinTrips = 9;  // kMinBlockTrips in stanlir_interp.cpp
  WasmBlockTripPlan p;
  if (!known) return p;
  p.known = true;
  p.trip = hi >= lo ? hi - lo + 1 : 0;
  p.i32_ok = lo >= std::numeric_limits<int32_t>::min() &&
             lo <= std::numeric_limits<int32_t>::max() &&
             p.trip <= int64_t{std::numeric_limits<int32_t>::max()} + 1 - lo;
  p.B = (const_bounds && p.trip < kBlockLanes) ? (p.trip & ~int64_t{3})
                                               : kBlockLanes;
  p.need_full = p.i32_ok && p.trip >= kMinTrips && p.trip >= p.B;
  p.need_tail =
      p.i32_ok && ((p.need_full ? p.trip % p.B : p.trip) >= lane_width);
  p.need_scalar = !p.i32_ok || (p.trip % lane_width) != 0;
  return p;
}

// Convenience overload emitting all present entry functions of `program`.
WasmEmitResult emit_stanlir_wasm(const StanLirProgram& program,
                                 bool emit_simd128 = true);

// Sync IrFrame <-> WasmExecCtx (used by Emscripten WASM JIT runner).
#if defined(__EMSCRIPTEN__)
void sync_frame_to_wasm_ctx(const IrFrame& frame, double* scratch,
                            WasmExecCtx* ctx) noexcept;
void sync_wasm_ctx_to_frame(const WasmExecCtx& ctx, IrFrame* frame) noexcept;
#endif

}  // namespace ir
}  // namespace stanli

// C helper trampolines bound as `env.*` imports by the Emscripten WASM JIT
// host. Compiled on all platforms so native tests can verify linkage.
extern "C" {
double stanli_wasm_math_unary(stanli::ir::WasmExecCtx* ctx, int32_t op,
                              double x) noexcept;
double stanli_wasm_math_ternary(stanli::ir::WasmExecCtx* ctx, int32_t op,
                                double a, double b, double c) noexcept;
int32_t stanli_wasm_table_value(stanli::ir::WasmExecCtx* ctx,
                                uint32_t op_and_table, double x,
                                double* out) noexcept;
double stanli_wasm_table_pullback(uint32_t op_and_table, double x, double y,
                                  double seed, double acc) noexcept;
int32_t stanli_wasm_binary_value(stanli::ir::WasmExecCtx* ctx, uint32_t op,
                                 double a, double b, double* out) noexcept;
void stanli_wasm_binary_pullback(uint32_t op, uint32_t law, double a, double b,
                                 double y, double seed, double* adj) noexcept;
void stanli_wasm_ternary_pullback(uint32_t op, double a, double b, double c,
                                  double y, double seed, double* adj) noexcept;
int32_t stanli_wasm_call_kernel(stanli::ir::WasmExecCtx* ctx, uint32_t fn_idx,
                                uint32_t op_idx) noexcept;
void stanli_wasm_block_unary(int32_t fn_id, const double* in, double* out,
                             int32_t nb) noexcept;
void stanli_wasm_block_binary(int32_t fn_id, const double* a, const double* b,
                              double* out, int32_t nb) noexcept;
int32_t stanli_wasm_tape_grow(stanli::ir::WasmExecCtx* ctx, int32_t which,
                              int64_t need) noexcept;
int32_t stanli_wasm_message(stanli::ir::WasmExecCtx* ctx, uint32_t fn_idx,
                            uint32_t op_idx) noexcept;
int32_t stanli_wasm_check_index(stanli::ir::WasmExecCtx* ctx, double raw,
                                int64_t size, uint32_t sub) noexcept;
double stanli_wasm_dot_value(const double* a, const double* b, int64_t n,
                             uint32_t variant) noexcept;
void stanli_wasm_dot_pullback(double* adj, const double* x, int64_t n,
                              double seed) noexcept;
int32_t stanli_wasm_cast_i32_fail(stanli::ir::WasmExecCtx* ctx) noexcept;
int32_t stanli_wasm_tape_underflow(stanli::ir::WasmExecCtx* ctx,
                                   int32_t which) noexcept;
}

#endif
