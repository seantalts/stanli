// x86-64 instruction encoders: integer, SSE2/SSE4.1 (legacy encoding),
// AVX/AVX2/FMA3 (VEX encoding) and AVX-512F/DQ/VL (EVEX encoding), with
// labels, rel32 branch fixups and a pool of 32-byte (or 64-byte for EVEX)
// constants addressed RIP-relative. Internal to veclift.
//
// Register numbers are hardware numbers (rax = 0 .. r15 = 15, xmm/ymm/zmm0-31).
// The code that this assembler emits runs only after a CPUID check
// (Target::host / host_can_run); the C++ itself is baseline x86-64.
#ifndef VECLIFT_X64_ENC_HPP
#define VECLIFT_X64_ENC_HPP

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace veclift {
namespace x64 {

enum Gpr : int {
  RAX = 0,
  RCX = 1,
  RDX = 2,
  RBX = 3,
  RSP = 4,
  RBP = 5,
  RSI = 6,
  RDI = 7,
  R8 = 8,
  R9 = 9,
  R10 = 10,
  R11 = 11,
  R12 = 12,
  R13 = 13,
  R14 = 14,
  R15 = 15
};
// Condition codes (low nibble of jcc / setcc / cmovcc).
enum CC : uint8_t {
  CC_O = 0,
  CC_NO = 1,
  CC_B = 2,
  CC_AE = 3,
  CC_E = 4,
  CC_NE = 5,
  CC_BE = 6,
  CC_A = 7,
  CC_S = 8,
  CC_NS = 9,
  CC_P = 10,
  CC_NP = 11,
  CC_L = 12,
  CC_GE = 13,
  CC_LE = 14,
  CC_G = 15
};
// ALU ops: the /digit of 81 /n and the base opcode of `op r/m, r`.
enum Alu : uint8_t { ADD = 0, OR = 1, AND = 4, SUB = 5, XOR = 6, CMP = 7 };
// SSE prefixes in VEX order.
enum Pp : int { P_NONE = 0, P_66 = 1, P_F3 = 2, P_F2 = 3 };
// Opcode maps.
enum Map : int { M_0F = 1, M_0F38 = 2, M_0F3A = 3 };

struct Mem {
  int base = -1;  // -1: RIP-relative to `lit` (a literal pool entry)
  int index = -1;
  int scale = 0;  // log2
  int32_t disp = 0;
  int lit = -1;
};
inline Mem mem(int base, int32_t disp) {
  Mem m;
  m.base = base;
  m.disp = disp;
  return m;
}
inline Mem mem_idx(int base, int index, int scale, int32_t disp = 0) {
  Mem m;
  m.base = base;
  m.index = index;
  m.scale = scale;
  m.disp = disp;
  return m;
}

class Asm {
 public:
  std::vector<uint8_t> b;
  std::string err;
  bool vex = false;   // encode SSE ops with VEX (three-operand)
  bool evex = false;  // encode FP/vector ops with EVEX (AVX-512, zmm0-31)

  void fail(const char* why) {
    if (err.empty()) err = why;
  }
  size_t pos() const { return b.size(); }
  void b8(uint8_t x) { b.push_back(x); }
  void d32(uint32_t x) {
    for (int i = 0; i < 4; ++i) b8((uint8_t)(x >> (8 * i)));
  }
  void d64(uint64_t x) {
    for (int i = 0; i < 8; ++i) b8((uint8_t)(x >> (8 * i)));
  }
  // Pads with the recommended multi-byte NOPs (Intel SDM, NOP) to a
  // multiple of n bytes (a power of two).
  void align(int n) {
    static const uint8_t nops[9][9] = {
        {0x90},
        {0x66, 0x90},
        {0x0F, 0x1F, 0x00},
        {0x0F, 0x1F, 0x40, 0x00},
        {0x0F, 0x1F, 0x44, 0x00, 0x00},
        {0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00},
        {0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00},
        {0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00},
        {0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00}};
    size_t pad = (size_t)(-(int64_t)b.size()) & (size_t)(n - 1);
    while (pad > 0) {
      const size_t k = pad < 9 ? pad : 9;
      b.insert(b.end(), nops[k - 1], nops[k - 1] + k);
      pad -= k;
    }
  }

  // --- labels and literals -------------------------------------------------
  int label() {
    labels_.push_back(-1);
    return (int)labels_.size() - 1;
  }
  void bind(int l) {
    labels_[(size_t)l] = (int64_t)b.size();
    last_bind = b.size();
  }
  size_t last_bind = (size_t)-1;  // position of the last bound label
  // A 32-byte (or 64-byte when evex) constant (deduplicated); use with Mem.lit.
  int literal(const uint64_t v[4]) {
    const uint64_t v8[8] = {v[0], v[1], v[2], v[3], 0, 0, 0, 0};
    return literal8(v8);
  }
  int literal8(const uint64_t v[8]) {
    const size_t nbytes = evex ? 64 : 32;
    for (size_t i = 0; i < lits_.size(); ++i)
      if (std::memcmp(lits_[i].v, v, nbytes) == 0) return (int)i;
    Lit l{};
    std::memcpy(l.v, v, nbytes);
    l.label = label();
    lits_.push_back(l);
    return (int)lits_.size() - 1;
  }
  int splat_literal(uint64_t x) {
    const uint64_t v[8] = {x, x, x, x, x, x, x, x};
    return literal8(v);
  }
  Mem lit(int i) const {
    Mem m;
    m.lit = i;
    return m;
  }
  // Appends the literal pool and resolves every fixup.
  bool finish() {
    if (!lits_.empty()) {
      const size_t lit_align = evex ? 64 : 32;
      const size_t lit_words = evex ? 8 : 4;
      while (b.size() % lit_align) b8(0xCC);
      for (const Lit& l : lits_) {
        bind(l.label);
        for (size_t i = 0; i < lit_words; ++i) d64(l.v[i]);
      }
    }
    for (const Fix& f : fixes_) {
      const int64_t to = labels_[(size_t)f.label];
      if (to < 0) {
        fail("unbound label");
        return false;
      }
      const int64_t d = to - (int64_t)(f.at + 4 + (size_t)f.tail);
      if (d < INT32_MIN || d > INT32_MAX)
        return fail("rel32 out of range"), false;
      for (int i = 0; i < 4; ++i)
        b[f.at + (size_t)i] = (uint8_t)((uint32_t)d >> (8 * i));
    }
    return err.empty();
  }

  // --- encoding core --------------------------------------------------------
  void rex(bool w, int r, int x, int bb, bool force = false) {
    const uint8_t v = (uint8_t)(0x40 | (w ? 8 : 0) | ((r >> 3) & 1) << 2 |
                                ((x >> 3) & 1) << 1 | ((bb >> 3) & 1));
    if (v != 0x40 || force) b8(v);
  }
  void rex_m(bool w, int r, const Mem& m, bool force = false) {
    rex(w, r, m.index < 0 ? 0 : m.index, m.base < 0 ? 0 : m.base, force);
  }
  void modrm_r(int reg, int rm) {
    b8((uint8_t)(0xC0 | (reg & 7) << 3 | (rm & 7)));
  }
  // ModRM, SIB and displacement; `tail` counts the immediate bytes that
  // follow (RIP-relative displacements are relative to the next insn).
  // When `evex_scale > 0`, disp8 uses EVEX compressed disp8*N scaling.
  void modrm_m(int reg, const Mem& m, int tail, int evex_scale = 0) {
    const int r = (reg & 7) << 3;
    if (m.lit >= 0) {
      b8((uint8_t)(r | 5));
      fixes_.push_back({b.size(), lits_[(size_t)m.lit].label, tail});
      d32(0);
      return;
    }
    const int bb = m.base & 7;
    int32_t disp = m.disp;
    int md = 0;
    if (disp == 0 && bb != 5) {
      md = 0;
    } else if (evex_scale > 0) {
      if (disp % evex_scale == 0) {
        const int32_t s = disp / evex_scale;
        if (s >= -128 && s <= 127) {
          md = 1;
          disp = s;
        } else {
          md = 2;
        }
      } else {
        md = 2;
      }
    } else {
      md = (disp >= -128 && disp <= 127) ? 1 : 2;
    }
    if (m.index >= 0) {
      b8((uint8_t)(md << 6 | r | 4));
      b8((uint8_t)(m.scale << 6 | (m.index & 7) << 3 | bb));
    } else if (bb == 4) {
      b8((uint8_t)(md << 6 | r | 4));
      b8(0x24);
    } else {
      b8((uint8_t)(md << 6 | r | bb));
    }
    if (md == 1) b8((uint8_t)(int8_t)disp);
    if (md == 2) d32((uint32_t)disp);
  }
  // [pre] [REX] [0F [38|3A]] op ModRM; rm is a register when m is null.
  void legacy(uint8_t pre, int map, bool w, uint8_t op, int reg, int rm,
              const Mem* m, int tail, bool force_rex = false) {
    if (pre) b8(pre);
    if (m)
      rex_m(w, reg, *m, force_rex);
    else
      rex(w, reg, 0, rm, force_rex);
    if (map >= 1) b8(0x0F);
    if (map == 2) b8(0x38);
    if (map == 3) b8(0x3A);
    b8(op);
    if (m)
      modrm_m(reg, *m, tail);
    else
      modrm_r(reg, rm);
  }
  // VEX: pp, map, W, L (256-bit), vvvv (the extra source, 0 when none).
  void vexop(int pp, int map, bool w, bool l256, uint8_t op, int reg, int vvvv,
             int rm, const Mem* m, int tail) {
    const int x = m && m->index >= 0 ? m->index : 0;
    const int bb = m ? (m->base >= 0 ? m->base : 0) : rm;
    const bool R = (reg & 8) != 0, X = (x & 8) != 0, B = (bb & 8) != 0;
    const uint8_t last = (uint8_t)((~vvvv & 15) << 3 | (l256 ? 4 : 0) | pp);
    if (!X && !B && !w && map == 1) {
      b8(0xC5);
      b8((uint8_t)((R ? 0 : 0x80) | last));
    } else {
      b8(0xC4);
      b8((uint8_t)((R ? 0 : 0x80) | (X ? 0 : 0x40) | (B ? 0 : 0x20) | map));
      b8((uint8_t)((w ? 0x80 : 0) | last));
    }
    b8(op);
    if (m)
      modrm_m(reg, *m, tail);
    else
      modrm_r(reg, rm);
  }
  // Returns the EVEX compressed displacement scale N (disp8*N) for a memory
  // operand when callers omit an explicit override.
  static int evex_disp8_scale(int pp, int map, bool w, int ll, uint8_t op) {
    if (map == M_0F) {
      if (pp == P_F2) {
        if (op == 0x2A) return w ? 8 : 4;  // vcvtsi2sd r/m32 or r/m64
        return 8;  // scalar double (vmovsd, vaddsd, vcvttsd2si, ...)
      }
      if (pp == P_F3 && op == 0x2A) return w ? 8 : 4;  // vcvtsi2ss
      if (pp == P_66 && (op == 0x2E || op == 0x2F))
        return 8;  // vucomisd / vcomisd (T1S, 64-bit)
      if (pp == P_66 && (op == 0x6E || op == 0x7E))
        return w ? 8 : 4;  // vmovq / vmovd
    } else if (map == M_0F38) {
      if (pp == P_66) {
        if (op == 0x19 || op == 0x59) return 8;  // vbroadcastsd / vpbroadcastq
        if (op == 0x18 || op == 0x58) return 4;  // vbroadcastss / vpbroadcastd
        // Scalar FMA (vfmadd/vfmsub/vfnmadd/vfnmsub *sd/*ss).
        if ((op & 0xF9) == 0x99 || (op & 0xF9) == 0xA9 || (op & 0xF9) == 0xB9)
          return w ? 8 : 4;
      }
    } else if (map == M_0F3A) {
      if (pp == P_66) {
        if (op == 0x0B) return 8;  // vrndscalesd (T1S, 64-bit)
        if (op == 0x0A) return 4;  // vrndscaless (T1S, 32-bit)
        if (op == 0x18 || op == 0x19 || op == 0x38 || op == 0x39)
          return 16;  // v{insert,extract}{f,i}64x2 (m128)
        if (op == 0x1A || op == 0x1B || op == 0x3A || op == 0x3B)
          return 32;  // v{insert,extract}{f,i}64x4 (m256)
      }
    }
    return ll == 2 ? 64 : ll == 1 ? 32 : 16;
  }
  // EVEX (AVX-512): 0x62 P0 P1 P2 op ModRM.
  //   ll: 0 = 128-bit/LIG, 1 = 256-bit, 2 = 512-bit.
  //   vvvv: 0..31 (pass 0 when unused; emits vvvv=1111, V'=1).
  //   aaa: opmask k0..k7 (0 = unmasked); z: zeroing-masking.
  //   evex_scale: disp8*N scaling (< 0 derives from instruction tuple rules).
  //   vsib: when true, EVEX.V' encodes bit 4 of m->index (AVX-512 gather).
  void evexop(int pp, int map, bool w, int ll, uint8_t op, int reg, int vvvv,
              int rm, const Mem* m, int tail, int aaa = 0, bool z = false,
              int evex_scale = -1, bool vsib = false) {
    const int v = vvvv < 0 ? 0 : vvvv;
    // For register operands, EVEX encodes bit 4 of ModRM.rm in inverted P0.X.
    const int x_bit =
        m ? (m->index >= 0 ? (m->index >> 3) & 1 : 0) : (rm >> 4) & 1;
    const int b_bit =
        m ? (m->base >= 0 ? (m->base >> 3) & 1 : 0) : (rm >> 3) & 1;
    const int r_bit = (reg >> 3) & 1;
    const int r4_bit = (reg >> 4) & 1;
    const int vp_bit =
        (vsib && m && m->index >= 0) ? ((m->index >> 4) & 1) : ((v >> 4) & 1);
    b8(0x62);
    b8((uint8_t)((r_bit ? 0 : 0x80) | (x_bit ? 0 : 0x40) | (b_bit ? 0 : 0x20) |
                 (r4_bit ? 0 : 0x10) | (map & 7)));
    b8((uint8_t)((w ? 0x80 : 0) | ((~v & 15) << 3) | 0x04 | (pp & 3)));
    b8((uint8_t)((z ? 0x80 : 0) | ((ll & 3) << 5) | (vp_bit ? 0 : 0x08) |
                 (aaa & 7)));
    b8(op);
    if (m) {
      const int scale =
          evex_scale >= 0 ? evex_scale : evex_disp8_scale(pp, map, w, ll, op);
      modrm_m(reg, *m, tail, scale);
    } else {
      modrm_r(reg, rm);
    }
  }
  // An SSE-family op `reg = reg op rm` (legacy), `reg = src1 op rm` (VEX),
  // or EVEX (when `evex` is true; `l256` selects 512-bit, W defaults to 1).
  // src1 = -1 means no vvvv source. imm < 0: no immediate.
  void sse(int pp, int map, uint8_t op, int reg, int src1, int rm, const Mem* m,
           bool l256 = false, bool w = false, int imm = -1) {
    const int tail = imm >= 0 ? 1 : 0;
    if (evex) {
      evexop(pp, map, true, l256 ? 2 : 0, op, reg, src1 < 0 ? 0 : src1, rm, m,
             tail);
    } else if (vex) {
      vexop(pp, map, w, l256, op, reg, src1 < 0 ? 0 : src1, rm, m, tail);
    } else {
      static const uint8_t pre[4] = {0, 0x66, 0xF3, 0xF2};
      legacy(pre[pp], map, w, op, reg, rm, m, tail);
    }
    if (imm >= 0) b8((uint8_t)imm);
  }
  // AVX-512 opmask helpers (VEX-encoded kmovw, EVEX-encoded vpmov/vblendmpd).
  void kmovw_kr(int k, int r) {
    vexop(P_NONE, M_0F, false, false, 0x92, k, 0, r, nullptr, 0);
  }
  void kmovw_rk(int r, int k) {
    vexop(P_NONE, M_0F, false, false, 0x93, r, 0, k, nullptr, 0);
  }
  void vpmovm2q(int zmm, int k) {
    evexop(P_F3, M_0F38, true, 2, 0x38, zmm, 0, k, nullptr, 0);
  }
  void vpmovq2m(int k, int zmm) {
    evexop(P_F3, M_0F38, true, 2, 0x39, k, 0, zmm, nullptr, 0);
  }
  // d = k ? a : b (EVEX.512.66.0F38.W1 65 /r, merging writemask k).
  void vblendmpd(int d, int k, int b, int a) {
    evexop(P_66, M_0F38, true, 2, 0x65, d, b, a, nullptr, 0, k, false);
  }

  // --- integer
  // ----------------------------------------------------------------
  void mov_rr(bool w, int d, int s) {
    if (d == s && w) return;
    legacy(0, 0, w, 0x89, s, d, nullptr, 0);
  }
  void mov_ri(int d, uint64_t v) {
    if (v <= 0xFFFFFFFFull) {  // mov r32, imm32 (zero-extends)
      rex(false, 0, 0, d);
      b8((uint8_t)(0xB8 | (d & 7)));
      d32((uint32_t)v);
    } else if ((int64_t)v >= INT32_MIN && (int64_t)v <= INT32_MAX) {
      rex(true, 0, 0, d);
      b8(0xC7);
      modrm_r(0, d);
      d32((uint32_t)v);
    } else {
      rex(true, 0, 0, d);
      b8((uint8_t)(0xB8 | (d & 7)));
      d64(v);
    }
  }
  void load(bool w, int r, const Mem& m) { legacy(0, 0, w, 0x8B, r, 0, &m, 0); }
  void load8z(int r, const Mem& m) { legacy(0, 1, false, 0xB6, r, 0, &m, 0); }
  void load16z(int r, const Mem& m) { legacy(0, 1, false, 0xB7, r, 0, &m, 0); }
  void store(bool w, const Mem& m, int r) {
    legacy(0, 0, w, 0x89, r, 0, &m, 0);
  }
  void store8(const Mem& m, int r) {
    legacy(0, 0, false, 0x88, r, 0, &m, 0, r >= 4);
  }
  void store16(const Mem& m, int r) {
    legacy(0x66, 0, false, 0x89, r, 0, &m, 0);
  }
  void lea(int r, const Mem& m) { legacy(0, 0, true, 0x8D, r, 0, &m, 0); }
  void alu_rr(Alu op, bool w, int d, int s) {
    legacy(0, 0, w, (uint8_t)(op * 8 + 1), s, d, nullptr, 0);
  }
  void alu_ri(Alu op, bool w, int d, int32_t imm) {
    if (imm >= -128 && imm <= 127) {
      legacy(0, 0, w, 0x83, op, d, nullptr, 0);
      b8((uint8_t)(int8_t)imm);
    } else {
      legacy(0, 0, w, 0x81, op, d, nullptr, 0);
      d32((uint32_t)imm);
    }
  }
  void imul(bool w, int d, int s) { legacy(0, 1, w, 0xAF, d, s, nullptr, 0); }
  void neg(bool w, int d) { legacy(0, 0, w, 0xF7, 3, d, nullptr, 0); }
  void idiv(bool w, int s) { legacy(0, 0, w, 0xF7, 7, s, nullptr, 0); }
  void cqo(bool w) {
    if (w) b8(0x48);
    b8(0x99);
  }
  // ext: 4 shl, 5 shr, 7 sar.
  void shift_ri(int ext, bool w, int d, uint8_t s) {
    legacy(0, 0, w, 0xC1, ext, d, nullptr, 0);
    b8(s);
  }
  void shift_cl(int ext, bool w, int d) {
    legacy(0, 0, w, 0xD3, ext, d, nullptr, 0);
  }
  void test_rr(bool w, int a, int s) {
    legacy(0, 0, w, 0x85, s, a, nullptr, 0);
  }
  void test_m32(const Mem& m, int r) { legacy(0, 0, false, 0x85, r, 0, &m, 0); }
  void setcc(CC cc, int r) {
    legacy(0, 1, false, (uint8_t)(0x90 | cc), 0, r, nullptr, 0, r >= 4);
  }
  void movzx8(int d, int s) {
    legacy(0, 1, false, 0xB6, d, s, nullptr, 0, s >= 4);
  }
  void cmov(CC cc, bool w, int d, int s) {
    legacy(0, 1, w, (uint8_t)(0x40 | cc), d, s, nullptr, 0);
  }
  void movsxd(int d, int s) { legacy(0, 0, true, 0x63, d, s, nullptr, 0); }
  void push(int r) {
    rex(false, 0, 0, r);
    b8((uint8_t)(0x50 | (r & 7)));
  }
  void pop(int r) {
    rex(false, 0, 0, r);
    b8((uint8_t)(0x58 | (r & 7)));
  }
  void call_r(int r) { legacy(0, 0, false, 0xFF, 2, r, nullptr, 0); }
  void ret() { b8(0xC3); }
  void jmp(int l) {
    b8(0xE9);
    fixes_.push_back({b.size(), l, 0});
    d32(0);
  }
  void jcc(CC cc, int l) {
    b8(0x0F);
    b8((uint8_t)(0x80 | cc));
    fixes_.push_back({b.size(), l, 0});
    d32(0);
  }
  void vzeroupper() {
    b8(0xC5);
    b8(0xF8);
    b8(0x77);
  }

  // --- SSE moves
  // --------------------------------------------------------------
  // Whole-register copy (xmm, or ymm when l256).
  void movapd(int d, int s, bool l256 = false) {
    if (d != s) sse(P_66, M_0F, 0x28, d, -1, s, nullptr, l256);
  }
  void movsd_load(int x, const Mem& m) { sse(P_F2, M_0F, 0x10, x, -1, 0, &m); }
  void movsd_store(const Mem& m, int x) { sse(P_F2, M_0F, 0x11, x, -1, 0, &m); }
  void movupd_load(int x, const Mem& m, bool l256) {
    sse(P_66, M_0F, 0x10, x, -1, 0, &m, l256);
  }
  void movupd_store(const Mem& m, int x, bool l256) {
    sse(P_66, M_0F, 0x11, x, -1, 0, &m, l256);
  }
  void movq_xr(int x, int r) {  // xmm = r64 (upper lanes zero)
    if (evex)
      evexop(P_66, M_0F, true, 0, 0x6E, x, 0, r, nullptr, 0);
    else if (vex)
      vexop(P_66, M_0F, true, false, 0x6E, x, 0, r, nullptr, 0);
    else
      legacy(0x66, 1, true, 0x6E, x, r, nullptr, 0);
  }
  void movq_rx(int r, int x) {
    if (evex)
      evexop(P_66, M_0F, true, 0, 0x7E, x, 0, r, nullptr, 0);
    else if (vex)
      vexop(P_66, M_0F, true, false, 0x7E, x, 0, r, nullptr, 0);
    else
      legacy(0x66, 1, true, 0x7E, x, r, nullptr, 0);
  }
  void movmskpd(int r, int x, bool l256) {
    sse(P_66, M_0F, 0x50, r, -1, x, nullptr, l256);
  }

 private:
  struct Fix {
    size_t at;
    int label;
    int tail;
  };
  struct Lit {
    uint64_t v[8];
    int label;
  };
  std::vector<int64_t> labels_;
  std::vector<Fix> fixes_;
  std::vector<Lit> lits_;
};

}  // namespace x64
}  // namespace veclift

#endif
