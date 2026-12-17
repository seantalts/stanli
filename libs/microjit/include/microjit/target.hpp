// Targets: an instruction set tier, a calling convention and the register
// files that the allocator works with.
#ifndef MICROJIT_TARGET_HPP
#define MICROJIT_TARGET_HPP

#include <cstdint>

namespace microjit {

// Wasm: WebAssembly with SIMD128 and 32-bit linear memory (wasm32). Its
// code is a module that a WebAssembly engine compiles (wasm.hpp), not
// machine code: compile() and install() refuse it.
enum class Isa : uint8_t { A64, X64, Wasm };
// AAPCS64 (Linux), Apple64 (AAPCS64 with Apple's packed stack arguments),
// SysV (x86-64 Linux/macOS), Win64, Wasm (WebAssembly's own calls).
enum class Abi : uint8_t { AAPCS64, Apple64, SysV, Win64, Wasm };

struct Target {
  Isa isa = Isa::A64;
  Abi abi = Abi::AAPCS64;
  int lanes = 2;         // f64 lanes per vector register (W)
  bool has_fma = false;  // fused multiply-add instructions
  bool has_round =
      false;          // floor/ceil/trunc/nearest instructions (frint*, roundsd)
  bool vex = false;   // x86: VEX (AVX) encodings, three-operand SSE ops
  bool avx2 = false;  // x86: 256-bit integer ops

  int f64_lanes() const { return lanes; }
  // Bytes of a pointer. An address is an I64 value on every target; a
  // target with 4-byte pointers uses its low 32 bits.
  int ptr_bytes() const { return isa == Isa::Wasm ? 4 : 8; }
  const char* name() const;

  // The best tier of the host CPU (CPUID on x86-64).
  static Target host();
  static Target a64_neon(Abi abi);
  static Target x64_sse2(Abi abi);
  static Target x64_sse41(Abi abi);
  static Target x64_avx2(Abi abi);  // W = 4, FMA
  static Target wasm_simd128();     // W = 2 (f64x2), no FMA
  static Abi host_abi();
};

// Whether code for t runs on this machine.
bool host_can_run(const Target& t);

// The register files and calling convention as the allocator sees them.
// Register numbers are the hardware numbers (x0-x30 / v0-v31 on A64;
// rax=0 .. r15=15 / xmm0-15 on x86-64). Class 0 is GP, class 1 FP/vector.
struct RegInfo {
  int8_t order[2][32];  // allocatable registers in preference order
  int norder[2];
  uint32_t callee_saved[2];   // bit per register
  int callee_saved_bytes[2];  // how many low bytes a call preserves
  int8_t scratch[2][3];       // never allocated; free in every instruction
  int8_t args[2][8];          // argument registers
  int nargs[2];
  bool positional = false;  // Win64: argument i uses slot i of either class
  int8_t ret[2];
  int shadow = 0;            // home space the caller reserves (Win64: 32)
  bool apple_stack = false;  // stack arguments packed by natural size
  int vbytes = 16;           // bytes of a vector register as used (16, 32)
  // Whether any f64 constant loads into a register without another
  // register (x86-64: from an immediate; AArch64: from a pc-relative
  // literal pool). Regalloc then rematerializes constants, never spills.
  bool any_f64_imm = false;
  bool a64 = false;  // AArch64 (immediate ranges differ from x86-64)
};
RegInfo reg_info(const Target& t);

}  // namespace microjit

#endif
