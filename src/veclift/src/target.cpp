// Target tiers, CPU detection and register files.
#include "veclift/target.hpp"

#include <cstdlib>
#include <cstring>
#include <initializer_list>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#elif defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace veclift {

namespace detail {
bool env_avx512_opt_in() noexcept {
  const char* v = std::getenv("VECLIFT_AVX512");
  return v != nullptr && std::strcmp(v, "1") == 0;
}
}  // namespace detail

namespace {
struct X86Features {
  bool sse41 = false, avx = false, avx2 = false, fma = false, avx512 = false;
};
[[maybe_unused]] uint64_t read_xcr0() noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  uint32_t lo = 0, hi = 0;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return (uint64_t)lo | ((uint64_t)hi << 32);
#elif defined(_MSC_VER) && defined(_M_X64)
  return (uint64_t)_xgetbv(0);
#else
  return 0;
#endif
}
[[maybe_unused]] X86Features x86_features() {
  X86Features f;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  unsigned int max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf >= 1) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid(1, eax, ebx, ecx, edx);
    const bool osxsave = ((ecx >> 27) & 1u) != 0;
    const uint64_t xcr0 = osxsave ? read_xcr0() : 0;
    // XCR0 bits 1,2 = XMM+YMM; bits 5,6,7 = opmask + ZMM_Hi256 + Hi16_ZMM.
    const bool avx_os = osxsave && ((xcr0 & 0x06u) == 0x06u);
    const bool avx512_os = osxsave && ((xcr0 & 0xE6u) == 0xE6u);
    f.sse41 = ((ecx >> 19) & 1u) != 0;
    f.avx = avx_os && (((ecx >> 28) & 1u) != 0);
    f.fma = f.avx && (((ecx >> 12) & 1u) != 0);
    if (max_leaf >= 7) {
      __cpuid_count(7, 0, eax, ebx, ecx, edx);
      f.avx2 = f.avx && (((ebx >> 5) & 1u) != 0);
      const bool avx512f = ((ebx >> 16) & 1u) != 0;
      const bool avx512dq = ((ebx >> 17) & 1u) != 0;
      const bool avx512vl = ((ebx >> 31) & 1u) != 0;
      f.avx512 =
          avx512_os && f.avx2 && f.fma && avx512f && avx512dq && avx512vl;
    }
  }
#elif defined(_MSC_VER) && defined(_M_X64)
  int r[4];
  __cpuid(r, 0);
  const int max_leaf = r[0];
  if (max_leaf >= 1) {
    __cpuid(r, 1);
    const bool osxsave = ((r[2] >> 27) & 1) != 0;
    const uint64_t xcr0 = osxsave ? read_xcr0() : 0;
    const bool avx_os = osxsave && ((xcr0 & 0x06u) == 0x06u);
    const bool avx512_os = osxsave && ((xcr0 & 0xE6u) == 0xE6u);
    f.sse41 = ((r[2] >> 19) & 1) != 0;
    f.avx = avx_os && (((r[2] >> 28) & 1) != 0);
    f.fma = f.avx && (((r[2] >> 12) & 1) != 0);
    if (max_leaf >= 7) {
      __cpuidex(r, 7, 0);
      f.avx2 = f.avx && (((r[1] >> 5) & 1) != 0);
      const bool avx512f = ((r[1] >> 16) & 1) != 0;
      const bool avx512dq = ((r[1] >> 17) & 1) != 0;
      const bool avx512vl = ((r[1] >> 31) & 1) != 0;
      f.avx512 =
          avx512_os && f.avx2 && f.fma && avx512f && avx512dq && avx512vl;
    }
  }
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
Target Target::x64_avx512(Abi abi) {
  Target t = x64_avx2(abi);
  t.lanes = 8;
  t.avx512 = true;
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
  // Runtime auto-dispatch to AVX-512 stays opt-in (VECLIFT_AVX512=1) until
  // verified on real AVX-512 silicon or an AVX-512 emulator.
  if (f.avx512 && detail::env_avx512_opt_in()) return x64_avx512(host_abi());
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
  if (t.avx512 && !f.avx512) return false;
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
  if (avx512) return abi == Abi::Win64 ? "x64-avx512-win64" : "x64-avx512";
  if (avx2) return abi == Abi::Win64 ? "x64-avx2-win64" : "x64-avx2";
  if (has_round) return abi == Abi::Win64 ? "x64-sse41-win64" : "x64-sse41";
  return abi == Abi::Win64 ? "x64-sse2-win64" : "x64-sse2";
}

bool Target::from_name(const char* name, Target& out) noexcept {
  if (!name) return false;
  if (std::strcmp(name, "a64-neon") == 0) {
    out = a64_neon(Abi::AAPCS64);
  } else if (std::strcmp(name, "wasm-simd128") == 0) {
    out = wasm_simd128();
  } else if (std::strcmp(name, "x64-avx512") == 0) {
    out = x64_avx512(Abi::SysV);
  } else if (std::strcmp(name, "x64-avx512-win64") == 0) {
    out = x64_avx512(Abi::Win64);
  } else if (std::strcmp(name, "x64-avx2") == 0) {
    out = x64_avx2(Abi::SysV);
  } else if (std::strcmp(name, "x64-avx2-win64") == 0) {
    out = x64_avx2(Abi::Win64);
  } else if (std::strcmp(name, "x64-sse41") == 0) {
    out = x64_sse41(Abi::SysV);
  } else if (std::strcmp(name, "x64-sse41-win64") == 0) {
    out = x64_sse41(Abi::Win64);
  } else if (std::strcmp(name, "x64-sse2") == 0) {
    out = x64_sse2(Abi::SysV);
  } else if (std::strcmp(name, "x64-sse2-win64") == 0) {
    out = x64_sse2(Abi::Win64);
  } else {
    return false;
  }
  return true;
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
  if (t.abi == Abi::Win64) {
    set(r.order[0], &r.norder[0], {10, 11, 8, 9, 3, 6, 7, 12, 13, 14, 15});
    r.callee_saved[0] = mask({3, 6, 7, 12, 13, 14, 15});
    r.callee_saved[1] = mask({6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
    r.callee_saved_bytes[1] = 16;  // xmm6-15; ymm/zmm upper parts are volatile
    if (t.avx512) {
      set(r.order[1], &r.norder[1],
          {0,  1,  2,  3,  4, 5, 16, 17, 18, 19, 20, 21, 22, 23, 24,
           25, 26, 27, 28, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15});
      r.scratch[1][0] = 29;
      r.scratch[1][1] = 30;
      r.scratch[1][2] = 31;
    } else {
      set(r.order[1], &r.norder[1],
          {0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
      r.scratch[1][0] = 4;
      r.scratch[1][1] = 5;
      r.scratch[1][2] = 3;
    }
    set(r.args[0], &r.nargs[0], {1, 2, 8, 9});
    set(r.args[1], &r.nargs[1], {0, 1, 2, 3});
    r.positional = true;
    r.shadow = 32;
  } else {
    set(r.order[0], &r.norder[0], {10, 11, 8, 9, 6, 7, 3, 12, 13, 14, 15});
    r.callee_saved[0] = mask({3, 12, 13, 14, 15});
    r.callee_saved[1] = 0;
    r.callee_saved_bytes[1] = 0;
    if (t.avx512) {
      set(r.order[1], &r.norder[1],
          {8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
           23, 24, 25, 26, 27, 28, 0,  1,  2,  3,  4,  5,  6,  7});
      r.scratch[1][0] = 29;
      r.scratch[1][1] = 30;
      r.scratch[1][2] = 31;
    } else {
      set(r.order[1], &r.norder[1], {8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7});
      r.scratch[1][0] = 13;
      r.scratch[1][1] = 14;
      r.scratch[1][2] = 15;
    }
    set(r.args[0], &r.nargs[0], {7, 6, 2, 1, 8, 9});
    set(r.args[1], &r.nargs[1], {0, 1, 2, 3, 4, 5, 6, 7});
  }
  return r;
}

}  // namespace veclift
