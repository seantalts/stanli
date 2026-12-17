// Target tiers, CPU detection and register files.
#include "microjit/target.hpp"

#include <initializer_list>

#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace microjit {

namespace {
struct X86Features {
  bool sse41 = false, avx = false, avx2 = false, fma = false;
};
[[maybe_unused]] X86Features x86_features() {
  X86Features f;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  // libgcc's checks include the OS support for AVX state (XGETBV).
  __builtin_cpu_init();
  f.sse41 = __builtin_cpu_supports("sse4.1");
  f.avx = __builtin_cpu_supports("avx");
  f.avx2 = f.avx && __builtin_cpu_supports("avx2");
  f.fma = f.avx && __builtin_cpu_supports("fma");
#elif defined(_MSC_VER) && defined(_M_X64)
  int r[4];
  __cpuid(r, 1);
  const bool osxsave = (r[2] >> 27) & 1;
  const bool avx_os = osxsave && ((_xgetbv(0) & 6) == 6);
  f.sse41 = (r[2] >> 19) & 1;
  f.avx = avx_os && ((r[2] >> 28) & 1);
  f.fma = f.avx && ((r[2] >> 12) & 1);
  __cpuidex(r, 7, 0);
  f.avx2 = f.avx && ((r[1] >> 5) & 1);
#endif
  return f;
}
}  // namespace

Abi Target::host_abi() {
#if defined(_WIN32)
  return Abi::Win64;
#elif defined(__aarch64__) && defined(__APPLE__)
  return Abi::Apple64;
#elif defined(__aarch64__)
  return Abi::AAPCS64;
#else
  return Abi::SysV;
#endif
}

Target Target::a64_neon(Abi abi) {
  Target t;
  t.isa = Isa::A64;
  t.abi = abi;
  t.lanes = 2;
  t.has_fma = true;
  t.has_round = true;
  return t;
}
Target Target::x64_sse2(Abi abi) {
  Target t;
  t.isa = Isa::X64;
  t.abi = abi;
  t.lanes = 2;
  return t;
}
Target Target::x64_sse41(Abi abi) {
  Target t = x64_sse2(abi);
  t.has_round = true;
  return t;
}
Target Target::x64_avx2(Abi abi) {
  Target t = x64_sse41(abi);
  t.lanes = 4;
  t.vex = true;
  t.avx2 = true;
  t.has_fma = true;
  return t;
}

Target Target::wasm_simd128() {
  Target t;
  t.isa = Isa::Wasm;
  t.abi = Abi::Wasm;
  t.lanes = 2;
  // f64.floor/ceil/trunc/nearest exist; Round (half away from zero) is
  // built from them. Relaxed SIMD's madd may or may not fuse, so Fma is a
  // call (legalize).
  t.has_round = true;
  return t;
}

Target Target::host() {
#if defined(__aarch64__) || defined(_M_ARM64)
  return a64_neon(host_abi());
#else
  const X86Features f = x86_features();
  if (f.avx2 && f.fma) return x64_avx2(host_abi());
  if (f.sse41) return x64_sse41(host_abi());
  return x64_sse2(host_abi());
#endif
}

bool host_can_run(const Target& t) {
  if (t.isa == Isa::Wasm) return false;  // a WebAssembly engine runs it
  if (t.abi != Target::host_abi()) {
    // SysV code can run under Win64 hosts and vice versa only through a
    // compiler attribute (ms_abi / sysv_abi); the tests use that.
    const bool x64 = t.isa == Isa::X64;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!x64) return false;
#else
    (void)x64;
    return false;
#endif
  }
#if defined(__aarch64__) || defined(_M_ARM64)
  return t.isa == Isa::A64;
#elif defined(__x86_64__) || defined(_M_X64)
  if (t.isa != Isa::X64) return false;
  const X86Features f = x86_features();
  if (t.has_round && !f.sse41) return false;
  if (t.vex && !f.avx) return false;
  if (t.avx2 && !f.avx2) return false;
  if (t.has_fma && !f.fma) return false;
  return true;
#else
  (void)t;
  return false;
#endif
}

const char* Target::name() const {
  if (isa == Isa::A64) return "a64-neon";
  if (isa == Isa::Wasm) return "wasm-simd128";
  if (avx2) return abi == Abi::Win64 ? "x64-avx2-win64" : "x64-avx2";
  if (has_round) return abi == Abi::Win64 ? "x64-sse41-win64" : "x64-sse41";
  return abi == Abi::Win64 ? "x64-sse2-win64" : "x64-sse2";
}

namespace {
void set(int8_t* dst, int* n, std::initializer_list<int> regs) {
  *n = 0;
  for (int r : regs) dst[(*n)++] = (int8_t)r;
}
uint32_t mask(std::initializer_list<int> regs) {
  uint32_t m = 0;
  for (int r : regs) m |= 1u << r;
  return m;
}
}  // namespace

RegInfo reg_info(const Target& t) {
  RegInfo r{};
  int n = 0;
  if (t.isa == Isa::A64) {
    r.a64 = true;
    // x15-x17 scratch (x16/x17 are IP0/IP1), x18 platform, x29 fp, x30 lr.
    set(r.order[0], &r.norder[0],
        {9, 10, 11, 12, 13, 14, 0,  1,  2,  3,  4,  5, 6,
         7, 8,  19, 20, 21, 22, 23, 24, 25, 26, 27, 28});
    set(r.order[1], &r.norder[1],
        {16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 0, 1,
         2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15});
    r.callee_saved[0] = mask({19, 20, 21, 22, 23, 24, 25, 26, 27, 28});
    r.callee_saved[1] = mask({8, 9, 10, 11, 12, 13, 14, 15});
    r.callee_saved_bytes[0] = 8;
    r.callee_saved_bytes[1] = 8;  // only d8-d15, never the full q register
    r.any_f64_imm = true;         // a pc-relative load from the literal pool
    r.scratch[0][0] = 16;
    r.scratch[0][1] = 17;
    r.scratch[0][2] = 15;
    r.scratch[1][0] = 29;
    r.scratch[1][1] = 30;
    r.scratch[1][2] = 31;
    set(r.args[0], &r.nargs[0], {0, 1, 2, 3, 4, 5, 6, 7});
    set(r.args[1], &r.nargs[1], {0, 1, 2, 3, 4, 5, 6, 7});
    r.ret[0] = 0;
    r.ret[1] = 0;
    r.apple_stack = t.abi == Abi::Apple64;
    r.vbytes = 16;
    return r;
  }
  // x86-64. rax, rcx, rdx are scratch (idiv, shifts by cl, call targets);
  // rsp and rbp are the stack and frame pointers.
  r.scratch[0][0] = 0;
  r.scratch[0][1] = 1;
  r.scratch[0][2] = 2;
  r.ret[0] = 0;
  r.ret[1] = 0;
  r.callee_saved_bytes[0] = 8;
  r.vbytes = t.lanes * 8;
  r.any_f64_imm = true;
  if (t.abi == Abi::Win64) {
    set(r.order[0], &r.norder[0], {10, 11, 8, 9, 3, 6, 7, 12, 13, 14, 15});
    set(r.order[1], &r.norder[1],
        {0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
    r.callee_saved[0] = mask({3, 6, 7, 12, 13, 14, 15});
    r.callee_saved[1] = mask({6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
    r.callee_saved_bytes[1] = 16;  // xmm6-15; ymm upper halves are volatile
    r.scratch[1][0] = 4;
    r.scratch[1][1] = 5;
    r.scratch[1][2] = 3;
    set(r.args[0], &r.nargs[0], {1, 2, 8, 9});
    set(r.args[1], &r.nargs[1], {0, 1, 2, 3});
    r.positional = true;
    r.shadow = 32;
  } else {
    set(r.order[0], &r.norder[0], {10, 11, 8, 9, 6, 7, 3, 12, 13, 14, 15});
    set(r.order[1], &r.norder[1], {8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7});
    r.callee_saved[0] = mask({3, 12, 13, 14, 15});
    r.callee_saved[1] = 0;
    r.callee_saved_bytes[1] = 0;
    r.scratch[1][0] = 13;
    r.scratch[1][1] = 14;
    r.scratch[1][2] = 15;
    set(r.args[0], &r.nargs[0], {7, 6, 2, 1, 8, 9});
    set(r.args[1], &r.nargs[1], {0, 1, 2, 3, 4, 5, 6, 7});
  }
  (void)n;
  return r;
}

}  // namespace microjit
