// WebAssembly modules (SIMD128, wasm32) from veclift functions.
//
// compile_wasm() turns one or more Functions with W = 2 into one module in
// the binary format. A WebAssembly engine compiles and runs it; nothing
// here touches executable memory. The module
// - imports its memory as env.memory, and, when any function calls, the
//   host's function table as env.table (funcref);
// - exports function k under WasmFunc::name.
//
// Values and addresses. Every scalar and vector type maps to a WebAssembly
// value type (i32, i64, f64; f64v, i64v and mv to v128). An address is an
// I64 value, as on every target; a load or store computes base + disp (or
// base + index << scale) in i32 arithmetic from the low 32 bits, so
// addresses agree with a 64-bit target's modulo 2^32.
//
// Calls. A Call becomes call_indirect through env.table, at the index that
// WasmOptions::table_index gives for the call target. By default that is
// the target's address itself, which is its table index when this code
// itself runs as WebAssembly in the instance whose table the module
// imports (an Emscripten build of veclift). An argument that the Sig marks
// as a pointer passes as an i32 (its low 32 bits), and a pointer result is
// zero-extended, so the callee sees the C types of a wasm32 build. A Fma
// becomes a call of the helper that wasm_builtins() names: WebAssembly has
// no fused multiply-add whose rounding is fixed.
//
// Exports. Export k takes the WebAssembly types of its Sig's arguments
// (pointer arguments as i32) and then one more i32: the address of a
// scratch area of WasmModule::frame_bytes[k] bytes, 16-byte aligned, that
// holds the function's allocas. Callers give each running call its own
// area, so that calls may nest. It returns its Sig's result (a pointer
// result as i32). A TrapIf returns its code; nothing else traps unless an
// access leaves the memory.
//
// Control flow. Reducible control flow becomes nested block, loop and if
// (Ramsey, "Beyond Relooper", 2022, over the dominator tree). A function
// with an irreducible cycle runs as one loop that dispatches on a block
// index (br_table).
#ifndef VECLIFT_WASM_HPP
#define VECLIFT_WASM_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "veclift/codegen.hpp"
#include "veclift/ir.hpp"

namespace veclift {

struct WasmFunc {
  const Function* fn = nullptr;
  std::string name;  // the export name
};

struct WasmOptions {
  bool optimize = true;
  OptOptions passes;
  // The table index of a call target (null: its address). user is passed
  // through.
  uint32_t (*table_index)(const void* target, void* user) = nullptr;
  void* user = nullptr;
  // Testing aid: every function through the dispatch loop.
  bool force_dispatch = false;
  // Testing/verification aid: verify each function after optimize() and
  // legalize().
  bool verify_each = false;
};

struct WasmModule {
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> frame_bytes;  // per function: its scratch area
  // Statistics, summed over the functions.
  int locals = 0;      // locals after reuse (parameters excluded)
  int values = 0;      // SSA values that needed a local
  int dispatched = 0;  // functions that run as a dispatch loop
};

// Verifies each function (W must be 2), optimizes a copy, and encodes the
// module. False with err when a function fails verify(), uses something
// that the module cannot express, or has a body over the engines' limit of
// 7,654,321 bytes.
bool compile_wasm(const std::vector<WasmFunc>& fns, const WasmOptions& opt,
                  WasmModule& out, std::string* err);

// The C functions that compiled code calls although the IR names them
// nowhere (the helpers of ops that WebAssembly lacks), for a host whose
// table_index maps call targets itself.
struct WasmBuiltin {
  const char* name;  // "fma"
  const void* fn;
  Sig sig;
};
std::vector<WasmBuiltin> wasm_builtins();

}  // namespace veclift

#endif
