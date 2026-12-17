// Calls JIT code through an assembly trampoline that checks the calling
// convention: it places arguments of any scalar signature in registers
// and stack slots, loads random sentinels into every callee-saved
// register first, and checks after the return that the callee preserved
// them (rbx, r12-r15 under SysV; also rsi, rdi and all 128 bits of
// xmm6-15 under Win64; x19-x28 and d8-d15 under AAPCS64). i32 arguments
// carry garbage in their upper 32 bits, which the IR leaves unspecified.
//
// The x86-64 trampoline uses SSE2 only, so the test binaries stay within
// the baseline ISA. Win64 code runs on Linux and macOS hosts this way.
#ifndef MICROJIT_TESTS_ABI_CALL_HPP
#define MICROJIT_TESTS_ABI_CALL_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "microjit/ir.hpp"
#include "microjit/target.hpp"

namespace mjt {

struct CallCtx {
  uint64_t fn;          // 0
  uint64_t gp[8];       // 8: x86 rdi rsi rdx rcx r8 r9 | A64 x0-x7
  uint64_t fp[8];       // 72: xmm0-7 / d0-d7 (low 64 bits)
  uint64_t stack[16];   // 136: bytes at the outgoing stack arguments
  uint64_t stack_base;  // 264: x86: bytes of home space below them (0 or 32)
  uint64_t ms;          // 272: x86: the callee is Win64 (sentinels in xmm6-7)
  uint64_t gs[10];      // 280: GP sentinels: rbx r12-r15 | x19-x28
  uint64_t fs[20];      // 360: FP sentinels: xmm6-15 (16 bytes each) | d8-d15
  uint64_t ret_gp;      // 520
  uint64_t ret_fp;      // 528
  uint64_t ga[10];      // 536: GP registers after the call (x86: + rsi, rdi)
  uint64_t fa[20];      // 616: FP registers after the call
};
static_assert(offsetof(CallCtx, stack) == 136 && offsetof(CallCtx, gs) == 280 &&
                  offsetof(CallCtx, ret_gp) == 520 &&
                  offsetof(CallCtx, fa) == 616 && sizeof(CallCtx) == 776,
              "the trampoline hard-codes these offsets");

#if defined(__APPLE__)
#define MJT_SYM "_mjt_call_checked"
#define MJT_TYPE ""
#elif defined(_WIN32)
#define MJT_SYM "mjt_call_checked"
#define MJT_TYPE ""
#else
#define MJT_SYM "mjt_call_checked"
#define MJT_TYPE ".type mjt_call_checked, @function\n"
#endif

// The x86-64 trampoline takes its argument in rdi (SysV) on every host;
// Windows compilers call it through the sysv_abi attribute.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define MJT_HAVE_CALL_CHECKED 1
#define MJT_TRAMPOLINE_ABI __attribute__((sysv_abi))
asm(".text\n"
    ".p2align 4\n"
    ".globl " MJT_SYM "\n" MJT_TYPE MJT_SYM
    ":\n"
    "pushq %rbp\n movq %rsp, %rbp\n"
    "pushq %rbx\n pushq %r12\n pushq %r13\n pushq %r14\n pushq %r15\n pushq "
    "%rdi\n"
    "subq $160, %rsp\n"
    "movq 264(%rdi), %rax\n leaq (%rsp,%rax), %r11\n"
    ".irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n"
    "movq 136+8*\\i(%rdi), %rax\n movq %rax, 8*\\i(%r11)\n"
    ".endr\n"
    ".irp i,0,1,2,3,4,5,6,7\n movsd 72+8*\\i(%rdi), %xmm\\i\n .endr\n"
    ".irp i,8,9,10,11,12,13,14,15\n movdqu 360+16*(\\i-6)(%rdi), %xmm\\i\n "
    ".endr\n"
    "cmpq $0, 272(%rdi)\n je 1f\n"
    "movdqu 360(%rdi), %xmm6\n movdqu 376(%rdi), %xmm7\n"
    "1:\n"
    "movq 280(%rdi), %rbx\n movq 288(%rdi), %r12\n movq 296(%rdi), %r13\n"
    "movq 304(%rdi), %r14\n movq 312(%rdi), %r15\n"
    "movq 0(%rdi), %r11\n"
    "movq 16(%rdi), %rsi\n movq 24(%rdi), %rdx\n movq 32(%rdi), %rcx\n"
    "movq 40(%rdi), %r8\n movq 48(%rdi), %r9\n movq 8(%rdi), %rdi\n"
    "callq *%r11\n"
    "movq %rdi, (%rsp)\n movq 160(%rsp), %rdi\n"
    "movq %rax, 520(%rdi)\n movq %xmm0, 528(%rdi)\n"
    "movq %rbx, 536(%rdi)\n movq %r12, 544(%rdi)\n movq %r13, 552(%rdi)\n"
    "movq %r14, 560(%rdi)\n movq %r15, 568(%rdi)\n movq %rsi, 576(%rdi)\n"
    "movq (%rsp), %rax\n movq %rax, 584(%rdi)\n"
    ".irp i,6,7,8,9,10,11,12,13,14,15\n movdqu %xmm\\i, 616+16*(\\i-6)(%rdi)\n "
    ".endr\n"
    "addq $160, %rsp\n"
    "popq %rdi\n popq %r15\n popq %r14\n popq %r13\n popq %r12\n popq %rbx\n "
    "popq %rbp\n"
    "ret\n");
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(_WIN32)
#define MJT_HAVE_CALL_CHECKED 1
#define MJT_TRAMPOLINE_ABI
asm(".text\n"
    ".p2align 4\n"
    ".globl " MJT_SYM "\n" MJT_TYPE MJT_SYM
    ":\n"
    "stp x29, x30, [sp, #-16]!\n mov x29, sp\n"
    "stp x19, x20, [sp, #-16]!\n stp x21, x22, [sp, #-16]!\n stp x23, x24, "
    "[sp, #-16]!\n"
    "stp x25, x26, [sp, #-16]!\n stp x27, x28, [sp, #-16]!\n"
    "stp d8, d9, [sp, #-16]!\n stp d10, d11, [sp, #-16]!\n stp d12, d13, [sp, "
    "#-16]!\n"
    "stp d14, d15, [sp, #-16]!\n"
    "str x0, [sp, #-16]!\n sub sp, sp, #128\n"
    "ldp x9, x10, [x0, #136]\n stp x9, x10, [sp, #0]\n"
    "ldp x9, x10, [x0, #152]\n stp x9, x10, [sp, #16]\n"
    "ldp x9, x10, [x0, #168]\n stp x9, x10, [sp, #32]\n"
    "ldp x9, x10, [x0, #184]\n stp x9, x10, [sp, #48]\n"
    "ldp x9, x10, [x0, #200]\n stp x9, x10, [sp, #64]\n"
    "ldp x9, x10, [x0, #216]\n stp x9, x10, [sp, #80]\n"
    "ldp x9, x10, [x0, #232]\n stp x9, x10, [sp, #96]\n"
    "ldp x9, x10, [x0, #248]\n stp x9, x10, [sp, #112]\n"
    "ldp x19, x20, [x0, #280]\n ldp x21, x22, [x0, #296]\n ldp x23, x24, [x0, "
    "#312]\n"
    "ldp x25, x26, [x0, #328]\n ldp x27, x28, [x0, #344]\n"
    "ldp d8, d9, [x0, #360]\n ldp d10, d11, [x0, #376]\n ldp d12, d13, [x0, "
    "#392]\n"
    "ldp d14, d15, [x0, #408]\n"
    "ldp d0, d1, [x0, #72]\n ldp d2, d3, [x0, #88]\n ldp d4, d5, [x0, #104]\n"
    "ldp d6, d7, [x0, #120]\n"
    "ldr x16, [x0]\n"
    "ldp x6, x7, [x0, #56]\n ldp x4, x5, [x0, #40]\n ldp x2, x3, [x0, #24]\n"
    "ldp x0, x1, [x0, #8]\n"
    "blr x16\n"
    "ldr x9, [sp, #128]\n add x10, x9, #520\n"
    "str x0, [x10, #0]\n str d0, [x10, #8]\n"
    "stp x19, x20, [x10, #16]\n stp x21, x22, [x10, #32]\n stp x23, x24, [x10, "
    "#48]\n"
    "stp x25, x26, [x10, #64]\n stp x27, x28, [x10, #80]\n"
    "stp d8, d9, [x10, #96]\n stp d10, d11, [x10, #112]\n stp d12, d13, [x10, "
    "#128]\n"
    "stp d14, d15, [x10, #144]\n"
    "add sp, sp, #144\n"
    "ldp d14, d15, [sp], #16\n ldp d12, d13, [sp], #16\n ldp d10, d11, [sp], "
    "#16\n"
    "ldp d8, d9, [sp], #16\n"
    "ldp x27, x28, [sp], #16\n ldp x25, x26, [sp], #16\n ldp x23, x24, [sp], "
    "#16\n"
    "ldp x21, x22, [sp], #16\n ldp x19, x20, [sp], #16\n"
    "ldp x29, x30, [sp], #16\n"
    "ret\n");
#endif

#ifdef MJT_HAVE_CALL_CHECKED
extern "C" MJT_TRAMPOLINE_ABI void mjt_call_checked(CallCtx*);
#endif

inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// Calls entry (code for target t) with arguments vals of the given scalar
// types. ret receives the result bits. False with err when the call is
// unsupported or the callee broke a callee-saved register.
inline bool call_checked(const microjit::Target& t, const void* entry,
                         const std::vector<microjit::Type>& types,
                         const std::vector<uint64_t>& vals, microjit::Type ret,
                         uint64_t* out, std::string* err, uint64_t salt) {
  using microjit::Abi;
  using microjit::Type;
#ifndef MJT_HAVE_CALL_CHECKED
  (void)t, (void)entry, (void)types, (void)vals, (void)ret, (void)out,
      (void)salt;
  if (err) *err = "no checking trampoline for this host";
  return false;
#else
  CallCtx c;
  std::memset(&c, 0, sizeof c);
  c.fn = (uint64_t)(uintptr_t)entry;
  for (int i = 0; i < 10; ++i) c.gs[i] = mix64(salt * 64 + (uint64_t)i + 1);
  for (int i = 0; i < 20; ++i) c.fs[i] = mix64(salt * 64 + 32 + (uint64_t)i);
  uint8_t* stk = reinterpret_cast<uint8_t*>(c.stack);
  size_t soff = 0;
  auto push_stack = [&](uint64_t v, size_t bytes) {
    soff = (soff + bytes - 1) / bytes * bytes;
    if (soff + bytes > sizeof c.stack) return false;
    std::memcpy(stk + soff, &v, bytes);
    soff += bytes;
    return true;
  };
  int ng = 0, nf = 0;
  for (size_t i = 0; i < types.size(); ++i) {
    uint64_t v = vals[i];
    const bool fl = types[i] == Type::F64;
    if (types[i] == Type::I32)
      v = (v & 0xFFFFFFFFull) | mix64(salt + 99 * i) << 32;
    bool ok = true;
    if (t.abi == Abi::Win64) {
      static const int greg[4] = {3, 2, 4, 5};  // rcx rdx r8 r9 in gp[] order
      if (i < 4) {
        if (fl)
          c.fp[i] = v;
        else
          c.gp[greg[i]] = v;
      } else {
        ok = push_stack(v, 8);
      }
    } else if (fl ? nf < 8 : ng < (t.isa == microjit::Isa::X64 ? 6 : 8)) {
      if (fl)
        c.fp[nf++] = v;
      else
        c.gp[ng++] = v;
    } else {
      ok =
          push_stack(v, t.abi == Abi::Apple64 && types[i] == Type::I32 ? 4 : 8);
    }
    if (!ok) {
      if (err) *err = "too many stack arguments for the trampoline";
      return false;
    }
  }
  if (t.abi == Abi::Win64) {
    c.ms = 1;
    c.stack_base = 32;
    c.gp[0] = c.gs[5];  // rdi and rsi are callee-saved under Win64
    c.gp[1] = c.gs[6];
  }
  mjt_call_checked(&c);
  const char* bad = nullptr;
  if (t.isa == microjit::Isa::X64) {
    static const char* names[] = {"rbx", "r12", "r13", "r14",
                                  "r15", "rsi", "rdi"};
    for (int i = 0; i < 5 && !bad; ++i)
      if (c.ga[i] != c.gs[i]) bad = names[i];
    if (t.abi == Abi::Win64) {
      if (!bad && c.ga[5] != c.gp[1]) bad = names[5];
      if (!bad && c.ga[6] != c.gp[0]) bad = names[6];
      static const char* xn[] = {"xmm6",  "xmm7",  "xmm8",  "xmm9",  "xmm10",
                                 "xmm11", "xmm12", "xmm13", "xmm14", "xmm15"};
      for (int i = 0; i < 20 && !bad; ++i)
        if (c.fa[i] != c.fs[i]) bad = xn[i / 2];
    }
  } else {
    static const char* gn[] = {"x19", "x20", "x21", "x22", "x23",
                               "x24", "x25", "x26", "x27", "x28"};
    static const char* fn[] = {"d8",  "d9",  "d10", "d11",
                               "d12", "d13", "d14", "d15"};
    for (int i = 0; i < 10 && !bad; ++i)
      if (c.ga[i] != c.gs[i]) bad = gn[i];
    for (int i = 0; i < 8 && !bad; ++i)
      if (c.fa[i] != c.fs[i]) bad = fn[i];
  }
  if (bad) {
    if (err) *err = std::string("callee-saved register not preserved: ") + bad;
    return false;
  }
  *out = ret == Type::F64   ? c.ret_fp
         : ret == Type::I32 ? (c.ret_gp & 0xFFFFFFFFull)
                            : c.ret_gp;
  return true;
#endif
}

}  // namespace mjt

#endif
