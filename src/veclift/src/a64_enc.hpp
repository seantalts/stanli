// ARM64 (A64) instruction encoders: scalar integer, scalar FP and NEON
// f64x2, with labels and range-checked branch fixups. Encodings follow the
// Arm Architecture Reference Manual (ARMv8-A). Internal to veclift.
//
// Register numbers are hardware numbers; 31 is xzr or sp depending on the
// instruction, as in the manual. Every method appends whole 32-bit words.
#ifndef VECLIFT_A64_ENC_HPP
#define VECLIFT_A64_ENC_HPP

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace veclift {
namespace a64 {

enum Cond : uint32_t {
  EQ = 0,
  NE = 1,
  HS = 2,
  LO = 3,
  MI = 4,
  PL = 5,
  VS = 6,
  VC = 7,
  HI = 8,
  LS = 9,
  GE = 10,
  LT = 11,
  GT = 12,
  LE = 13,
  AL = 14
};
inline Cond invert(Cond c) { return (Cond)((uint32_t)c ^ 1u); }
constexpr int ZR = 31, SP = 31;

// Whether fmov's 8-bit immediate (sign, 3 exponent bits, 4 mantissa bits:
// +-(16 + m) / 16 * 2^e for e in [-3, 4]) gives the f64 with these bits;
// *imm8 gets it.
inline bool fp_imm8(uint64_t bits, uint32_t* imm8) {
  for (uint32_t i = 0; i < 256; ++i) {
    const uint64_t sign = i >> 7, b = (i >> 6) & 1u, cd = (i >> 4) & 3u,
                   mant = i & 15u;
    const uint64_t exp = (b ^ 1u) << 10 | (b ? 0xFFu : 0u) << 2 | cd;
    if ((sign << 63 | exp << 52 | mant << 48) == bits) {
      *imm8 = i;
      return true;
    }
  }
  return false;
}

class Asm {
 public:
  std::vector<uint32_t> w;
  std::string err;
  bool far = false;         // see bcond
  bool far_needed = false;  // finish() found a branch or literal too far
  static constexpr uint32_t kSkip = 2u << 5;  // imm19 of +8 bytes

  void fail(const char* why) {
    if (err.empty()) err = why;
  }
  void put(uint32_t x) { w.push_back(x); }
  size_t pos() const { return w.size(); }

  // --- labels -------------------------------------------------------------
  int label() {
    labels_.push_back(-1);
    return (int)labels_.size() - 1;
  }
  void bind(int l) {
    labels_[(size_t)l] = (int64_t)w.size();
    last_bind = w.size();
  }
  size_t last_bind = (size_t)-1;  // position of the last bound label
  bool finish() {
    for (const Fix& f : fixes_) {
      const int64_t to = labels_[(size_t)f.label];
      if (to < 0) {
        fail("unbound label");
        return false;
      }
      const int64_t d = to - (int64_t)f.at;
      uint32_t& x = w[f.at];
      if (f.kind == 0) {
        if (d < -(1 << 25) || d >= (1 << 25))
          return fail("b out of range"), false;
        x |= (uint32_t)(d & 0x3FFFFFF);
      } else {
        if (d < -(1 << 18) || d >= (1 << 18)) {
          far_needed = true;
          return fail("conditional branch out of range (+-1 MB)"), false;
        }
        x |= (uint32_t)(d & 0x7FFFF) << 5;
      }
    }
    // The literal pool: each distinct constant once, 8-byte aligned.
    if (!lits_.empty()) {
      if (w.size() & 1) put(0);  // never executed: code ends in ret or b
      std::unordered_map<uint64_t, size_t> pool;
      for (const auto& l : lits_) {
        auto ins = pool.emplace(l.second, w.size());
        if (ins.second) {
          put((uint32_t)l.second);
          put((uint32_t)(l.second >> 32));
        }
        const size_t at = ins.first->second;
        const int64_t d = (int64_t)at - (int64_t)l.first;
        if (d >= (1 << 18)) {
          far_needed = true;
          return fail("literal pool out of range (+-1 MB)"), false;
        }
        w[l.first] |= (uint32_t)(d & 0x7FFFF) << 5;
      }
    }
    // The 128-bit literal pool: each distinct splatted constant once, 16-byte
    // aligned.
    if (!qlits_.empty()) {
      while (w.size() & 3) put(0);
      std::unordered_map<uint64_t, size_t> qpool;
      for (const auto& l : qlits_) {
        auto ins = qpool.emplace(l.second, w.size());
        if (ins.second) {
          put((uint32_t)l.second);
          put((uint32_t)(l.second >> 32));
          put((uint32_t)l.second);
          put((uint32_t)(l.second >> 32));
        }
        const size_t at = ins.first->second;
        const int64_t d = (int64_t)at - (int64_t)l.first;
        if (d >= (1 << 18)) {
          far_needed = true;
          return fail("literal pool out of range (+-1 MB)"), false;
        }
        w[l.first] |= (uint32_t)(d & 0x7FFFF) << 5;
      }
    }
    return err.empty();
  }

  // --- integer ------------------------------------------------------------
  static uint32_t sf(bool x) { return x ? 0x80000000u : 0u; }
  void rrr(uint32_t op, int d, int n, int m) {
    put(op | (uint32_t)m << 16 | (uint32_t)n << 5 | (uint32_t)d);
  }
  void movz(bool x, int d, uint32_t imm16, int hw) {
    put(sf(x) | 0x52800000u | (uint32_t)hw << 21 | imm16 << 5 | (uint32_t)d);
  }
  void movk(bool x, int d, uint32_t imm16, int hw) {
    put(sf(x) | 0x72800000u | (uint32_t)hw << 21 | imm16 << 5 | (uint32_t)d);
  }
  void movn(bool x, int d, uint32_t imm16, int hw) {
    put(sf(x) | 0x12800000u | (uint32_t)hw << 21 | imm16 << 5 | (uint32_t)d);
  }
  // d = v (64-bit), with movz/movn and the fewest movk.
  void mov_imm(int d, uint64_t v) {
    int zeros = 0, ones = 0;
    for (int hw = 0; hw < 4; ++hw) {
      const uint32_t p = (uint32_t)(v >> (16 * hw)) & 0xFFFF;
      zeros += p == 0;
      ones += p == 0xFFFF;
    }
    if (ones > zeros) {
      int first = -1;
      for (int hw = 0; hw < 4; ++hw) {
        const uint32_t p = (uint32_t)(v >> (16 * hw)) & 0xFFFF;
        if (p == 0xFFFF) continue;
        if (first < 0) {
          movn(true, d, ~p & 0xFFFF, hw);
          first = hw;
        } else {
          movk(true, d, p, hw);
        }
      }
      if (first < 0) movn(true, d, 0, 0);
      return;
    }
    bool done = false;
    for (int hw = 0; hw < 4; ++hw) {
      const uint32_t p = (uint32_t)(v >> (16 * hw)) & 0xFFFF;
      if (p == 0) continue;
      if (!done)
        movz(true, d, p, hw);
      else
        movk(true, d, p, hw);
      done = true;
    }
    if (!done) movz(true, d, 0, 0);
  }
  void mov(int d, int n) {
    if (d != n) rrr(0xAA0003E0u, d, 0, n);
  }  // orr
  void mov_w(int d, int n) { rrr(0x2A0003E0u, d, 0, n); }  // zero-extends
  void add(bool x, int d, int n, int m) { rrr(sf(x) | 0x0B000000u, d, n, m); }
  void sub(bool x, int d, int n, int m) { rrr(sf(x) | 0x4B000000u, d, n, m); }
  void add_lsl(int d, int n, int m, int sh) {
    put(0x8B000000u | (uint32_t)m << 16 | (uint32_t)sh << 10 |
        (uint32_t)n << 5 | (uint32_t)d);
  }
  // add/sub with an extended register (uxtx): the forms that take sp.
  void add_ext(int d, int n, int m) { rrr(0x8B206000u, d, n, m); }
  // Immediate add/sub; imm < 4096, or imm < 2^24 with the low 12 bits zero.
  bool add_imm(bool x, int d, int n, uint32_t imm) {
    if (imm < 4096)
      put(sf(x) | 0x11000000u | imm << 10 | (uint32_t)n << 5 | (uint32_t)d);
    else if ((imm & 0xFFF) == 0 && (imm >> 12) < 4096)
      put(sf(x) | 0x11400000u | (imm >> 12) << 10 | (uint32_t)n << 5 |
          (uint32_t)d);
    else
      return false;
    return true;
  }
  bool sub_imm(bool x, int d, int n, uint32_t imm) {
    if (imm < 4096)
      put(sf(x) | 0x51000000u | imm << 10 | (uint32_t)n << 5 | (uint32_t)d);
    else if ((imm & 0xFFF) == 0 && (imm >> 12) < 4096)
      put(sf(x) | 0x51400000u | (imm >> 12) << 10 | (uint32_t)n << 5 |
          (uint32_t)d);
    else
      return false;
    return true;
  }
  void mul(bool x, int d, int n, int m) { rrr(sf(x) | 0x1B007C00u, d, n, m); }
  void sdiv(bool x, int d, int n, int m) { rrr(sf(x) | 0x1AC00C00u, d, n, m); }
  void and_(bool x, int d, int n, int m) { rrr(sf(x) | 0x0A000000u, d, n, m); }
  void orr(bool x, int d, int n, int m) { rrr(sf(x) | 0x2A000000u, d, n, m); }
  void eor(bool x, int d, int n, int m) { rrr(sf(x) | 0x4A000000u, d, n, m); }
  void lslv(bool x, int d, int n, int m) { rrr(sf(x) | 0x1AC02000u, d, n, m); }
  void lsrv(bool x, int d, int n, int m) { rrr(sf(x) | 0x1AC02400u, d, n, m); }
  void asrv(bool x, int d, int n, int m) { rrr(sf(x) | 0x1AC02800u, d, n, m); }
  // Shifts by a constant 0 <= s < width (UBFM / SBFM aliases).
  void bfm(uint32_t op, bool x, int d, int n, uint32_t immr, uint32_t imms) {
    put(op | (x ? 0x80400000u : 0u) | immr << 16 | imms << 10 |
        (uint32_t)n << 5 | (uint32_t)d);
  }
  void lsl_imm(bool x, int d, int n, uint32_t s) {
    const uint32_t w = x ? 64 : 32;
    bfm(0x53000000u, x, d, n, (w - s) % w, w - 1 - s);
  }
  void lsr_imm(bool x, int d, int n, uint32_t s) {
    bfm(0x53000000u, x, d, n, s, x ? 63 : 31);
  }
  void asr_imm(bool x, int d, int n, uint32_t s) {
    bfm(0x13000000u, x, d, n, s, x ? 63 : 31);
  }
  void neg(bool x, int d, int m) { rrr(sf(x) | 0x4B0003E0u, d, 0, m); }
  void cmp(bool x, int n, int m) { rrr(sf(x) | 0x6B00001Fu, 0, n, m); }
  void subs_imm(bool x, int d, int n, uint32_t imm) {  // imm < 4096
    put(sf(x) | 0x71000000u | imm << 10 | (uint32_t)n << 5 | (uint32_t)d);
  }
  void cmp_imm(bool x, int n, uint32_t imm) {  // imm < 4096
    put(sf(x) | 0x7100001Fu | imm << 10 | (uint32_t)n << 5);
  }
  void cmn_imm(bool x, int n, uint32_t imm) {
    put(sf(x) | 0x3100001Fu | imm << 10 | (uint32_t)n << 5);
  }
  // cmp xn, wm, sxtw
  void cmp_sxtw(int n, int m) { rrr(0xEB20C01Fu, 0, n, m); }
  void csel(bool x, int d, int n, int m, Cond c) {
    put(sf(x) | 0x1A800000u | (uint32_t)m << 16 | (uint32_t)c << 12 |
        (uint32_t)n << 5 | (uint32_t)d);
  }
  void cset(int d, Cond c) {  // w
    put(0x1A9F07E0u | (uint32_t)invert(c) << 12 | (uint32_t)d);
  }
  void csetm(int d, Cond c) {  // x: all ones or zero
    put(0xDA9F03E0u | (uint32_t)invert(c) << 12 | (uint32_t)d);
  }
  void sxtw(int d, int n) { put(0x93407C00u | (uint32_t)n << 5 | (uint32_t)d); }

  // --- loads/stores -------------------------------------------------------
  // size: 1 (b), 2 (h), 4 (w), 8 (x), 108 (d), 116 (q): GP or FP register file.
  enum Size { B1 = 1, H2 = 2, W4 = 4, X8 = 8, D8 = 108, Q16 = 116 };
  static uint32_t uimm_op(int sz, bool load) {
    switch (sz) {
      case B1:
        return load ? 0x39400000u : 0x39000000u;
      case H2:
        return load ? 0x79400000u : 0x79000000u;
      case W4:
        return load ? 0xB9400000u : 0xB9000000u;
      case X8:
        return load ? 0xF9400000u : 0xF9000000u;
      case D8:
        return load ? 0xFD400000u : 0xFD000000u;
      default:
        return load ? 0x3DC00000u : 0x3D800000u;
    }
  }
  static uint32_t unscaled_op(int sz, bool load) {
    switch (sz) {
      case B1:
        return load ? 0x38400000u : 0x38000000u;
      case H2:
        return load ? 0x78400000u : 0x78000000u;
      case W4:
        return load ? 0xB8400000u : 0xB8000000u;
      case X8:
        return load ? 0xF8400000u : 0xF8000000u;
      case D8:
        return load ? 0xFC400000u : 0xFC000000u;
      default:
        return load ? 0x3CC00000u : 0x3C800000u;
    }
  }
  static uint32_t regoff_op(int sz, bool load) {  // [n, m] option lsl, S=0
    switch (sz) {
      case B1:
        return load ? 0x38606800u : 0x38206800u;
      case H2:
        return load ? 0x78606800u : 0x78206800u;
      case W4:
        return load ? 0xB8606800u : 0xB8206800u;
      case X8:
        return load ? 0xF8606800u : 0xF8206800u;
      case D8:
        return load ? 0xFC606800u : 0xFC206800u;
      default:
        return load ? 0x3CE06800u : 0x3CA06800u;
    }
  }
  static int log2_bytes(int sz) {
    return sz == B1                 ? 0
           : sz == H2               ? 1
           : sz == W4               ? 2
           : (sz == X8 || sz == D8) ? 3
                                    : 4;
  }
  // [n + off] when encodable in one instruction; false otherwise.
  bool mem_imm(int sz, bool load, int t, int n, int64_t off) {
    const int lg = log2_bytes(sz);
    if (off >= 0 && (off & ((1 << lg) - 1)) == 0 && (off >> lg) < 4096) {
      put(uimm_op(sz, load) | (uint32_t)(off >> lg) << 10 | (uint32_t)n << 5 |
          (uint32_t)t);
      return true;
    }
    if (off >= -256 && off < 256) {
      put(unscaled_op(sz, load) | (uint32_t)(off & 0x1FF) << 12 |
          (uint32_t)n << 5 | (uint32_t)t);
      return true;
    }
    return false;
  }
  // [n + (m << sh)], sh is 0 or log2 of the access size.
  void mem_reg(int sz, bool load, int t, int n, int m, bool scaled) {
    put(regoff_op(sz, load) | (scaled ? 0x1000u : 0u) | (uint32_t)m << 16 |
        (uint32_t)n << 5 | (uint32_t)t);
  }
  void stp_x_pre(int a, int b, int n, int off) {
    put(0xA9800000u | (uint32_t)((off / 8) & 0x7F) << 15 | (uint32_t)b << 10 |
        (uint32_t)n << 5 | (uint32_t)a);
  }
  void ldp_x_post(int a, int b, int n, int off) {
    put(0xA8C00000u | (uint32_t)((off / 8) & 0x7F) << 15 | (uint32_t)b << 10 |
        (uint32_t)n << 5 | (uint32_t)a);
  }
  // stp/ldp of two x (fp: d) registers at [n + off]: a at off, b at off + 8
  // (off a multiple of 8 in [-512, 504]).
  void pair(bool fp, bool load, int a, int b, int n, int off) {
    put((fp ? 0x6D000000u : 0xA9000000u) | (load ? 0x400000u : 0u) |
        (uint32_t)((off / 8) & 0x7F) << 15 | (uint32_t)b << 10 |
        (uint32_t)n << 5 | (uint32_t)a);
  }
  // d = the double with these bits, loaded pc-relative from a pool that
  // finish() appends after the code (one instruction, no other register).
  // With `far` (the pool may be out of ldr's +-1 MB reach), the constant
  // sits inline, branched over.
  void ldr_lit_d(int t, uint64_t bits) {
    if (far) {
      if (w.size() & 1) put(0xD503201Fu);        // nop: the literal 8-aligned
      put(0x5C000000u | 2u << 5 | (uint32_t)t);  // ldr dT, [pc + 8]
      put(0x14000003u);                          // b over the literal
      put((uint32_t)bits);
      put((uint32_t)(bits >> 32));
      return;
    }
    lits_.push_back({w.size(), bits});
    put(0x5C000000u | (uint32_t)t);
  }
  // q = both 64-bit lanes set to bits, loaded pc-relative from a 16-byte
  // aligned pool appended by finish() (one instruction, no scratch register).
  void ldr_lit_q(int t, uint64_t bits) {
    if (far) {
      while ((w.size() + 2) & 3) put(0xD503201Fu);  // nop: 16-byte align
      put(0x9C000000u | 2u << 5 | (uint32_t)t);     // ldr qT, [pc + 8]
      put(0x14000005u);                             // b over 16-byte literal
      put((uint32_t)bits);
      put((uint32_t)(bits >> 32));
      put((uint32_t)bits);
      put((uint32_t)(bits >> 32));
      return;
    }
    qlits_.push_back({w.size(), bits});
    put(0x9C000000u | (uint32_t)t);
  }

  // --- scalar FP (double) -------------------------------------------------
  void fadd(int d, int n, int m) { rrr(0x1E602800u, d, n, m); }
  void fsub(int d, int n, int m) { rrr(0x1E603800u, d, n, m); }
  void fmul(int d, int n, int m) { rrr(0x1E600800u, d, n, m); }
  void fdiv(int d, int n, int m) { rrr(0x1E601800u, d, n, m); }
  // op: 0x1F400000 fmadd (a + n*m), 0x1F408000 fmsub (a - n*m),
  // 0x1F600000 fnmadd (-a - n*m), 0x1F608000 fnmsub (n*m - a).
  void fma4(uint32_t op, int d, int n, int m, int a) {
    put(op | (uint32_t)m << 16 | (uint32_t)a << 10 | (uint32_t)n << 5 |
        (uint32_t)d);
  }
  void f1(uint32_t op, int d, int n) {
    put(op | (uint32_t)n << 5 | (uint32_t)d);
  }
  enum : uint32_t {
    FSQRT = 0x1E61C000u,
    FNEG = 0x1E614000u,
    FABS = 0x1E60C000u,
    FRINTM = 0x1E654000u,
    FRINTP = 0x1E64C000u,
    FRINTZ = 0x1E65C000u,
    FRINTA = 0x1E664000u,
    FRINTN = 0x1E644000u,
    SCVTF_X = 0x9E620000u,
    SCVTF_W = 0x1E620000u,
    FCVTZS_X = 0x9E780000u,
    FMOV_DX = 0x9E670000u,
    FMOV_XD = 0x9E660000u
  };
  void fcmp(int n, int m) {
    put(0x1E602000u | (uint32_t)m << 16 | (uint32_t)n << 5);
  }
  void fcsel(int d, int n, int m, Cond c) {
    put(0x1E600C00u | (uint32_t)m << 16 | (uint32_t)c << 12 | (uint32_t)n << 5 |
        (uint32_t)d);
  }
  // mov dd, vn.d[1]
  void dup_d1(int d, int n) { f1(0x5E180400u, d, n); }

  // --- NEON (2d) ----------------------------------------------------------
  enum : uint32_t {
    VFADD = 0x4E60D400u,
    VFSUB = 0x4EE0D400u,
    VFMUL = 0x6E60DC00u,
    VFDIV = 0x6E60FC00u,
    VFMLA = 0x4E60CC00u,
    VFMLS = 0x4EE0CC00u,
    VADD = 0x4EE08400u,
    VSUB = 0x6EE08400u,
    VAND = 0x4E201C00u,
    VORR = 0x4EA01C00u,
    VEOR = 0x6E201C00u,
    VBSL = 0x6E601C00u,
    VBIT = 0x6EA01C00u,
    VBIF = 0x6EE01C00u,
    VFCMEQ = 0x4E60E400u,
    VFCMGE = 0x6E60E400u,
    VFCMGT = 0x6EE0E400u,
    VFSQRT = 0x6EE1F800u,
    VFNEG = 0x6EE0F800u,
    VFABS = 0x4EE0F800u,
    VFRINTM = 0x4E619800u,
    VFRINTP = 0x4EE18800u,
    VFRINTZ = 0x4EE19800u,
    VFRINTA = 0x6E618800u,
    VFRINTN = 0x4E618800u,
    VNOT = 0x6E205800u,
    ADDP_D = 0x5EF1B800u,
    FADDP_D = 0x7E70D800u
  };
  void vmov(int d, int n) {
    if (d != n) rrr(VORR, d, n, n);
  }
  void dup_x(int d, int n) { f1(0x4E080C00u, d, n); }      // vd.2d = xn
  void dup_elem0(int d, int n) { f1(0x4E080400u, d, n); }  // vd.2d = vn.d[0]
  void movi_2d_zero(int d) { put(0x6F00E400u | (uint32_t)d); }  // vd.2d = 0
  // vd.2d = the f64 of fmov's 8-bit immediate in each lane (fp_imm8).
  void fmov_2d(int d, uint32_t imm8) {
    put(0x6F00F400u | (imm8 >> 5 & 7u) << 16 | (imm8 & 31u) << 5 | (uint32_t)d);
  }
  void ins_x(int d, int lane, int n) {  // vd.d[lane] = xn
    f1(lane ? 0x4E181C00u : 0x4E081C00u, d, n);
  }
  void ins_elem(int d, int lane, int n,
                int src_lane) {  // vd.d[lane] = vn.d[src]
    put(0x6E000400u | (uint32_t)((lane << 4) | 8) << 16 |
        (uint32_t)(src_lane << 3) << 11 | (uint32_t)n << 5 | (uint32_t)d);
  }
  void umov(int d, int n, int lane) {
    f1(lane ? 0x4E183C00u : 0x4E083C00u, d, n);
  }
  void shl_2d(int d, int n, int s) {
    f1(0x4F405400u | (uint32_t)s << 16, d, n);
  }
  void ushr_2d(int d, int n, int s) {  // 1 <= s <= 64
    f1(0x6F000400u | (uint32_t)(128 - s) << 16, d, n);
  }

  // --- branches -----------------------------------------------------------
  void b(int l) {
    fixes_.push_back({w.size(), l, 0});
    put(0x14000000u);
  }
  // With `far` set, a conditional branch becomes the inverted branch over
  // a b, which reaches +-128 MB instead of +-1 MB.
  void bcond(Cond c, int l) {
    if (far && c == AL) return b(l);
    if (far) return put(0x54000000u | kSkip | ((uint32_t)c ^ 1u)), b(l);
    fixes_.push_back({w.size(), l, 1});
    put(0x54000000u | (uint32_t)c);
  }
  void cbz(bool x, int t, int l) {
    if (far) return put(sf(x) | 0x35000000u | kSkip | (uint32_t)t), b(l);
    fixes_.push_back({w.size(), l, 1});
    put(sf(x) | 0x34000000u | (uint32_t)t);
  }
  void cbnz(bool x, int t, int l) {
    if (far) return put(sf(x) | 0x34000000u | kSkip | (uint32_t)t), b(l);
    fixes_.push_back({w.size(), l, 1});
    put(sf(x) | 0x35000000u | (uint32_t)t);
  }
  void blr(int n) { put(0xD63F0000u | (uint32_t)n << 5); }
  void ret() { put(0xD65F03C0u); }

 private:
  struct Fix {
    size_t at;
    int label;
    int kind;  // 0 imm26, 1 imm19
  };
  std::vector<int64_t> labels_;
  std::vector<Fix> fixes_;
  std::vector<std::pair<size_t, uint64_t>> lits_;   // ldr_lit_d: (at, bits)
  std::vector<std::pair<size_t, uint64_t>> qlits_;  // ldr_lit_q: (at, bits)
};

}  // namespace a64
}  // namespace veclift

#endif
