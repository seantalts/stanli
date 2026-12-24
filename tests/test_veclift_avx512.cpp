// Unit tests and EVEX encoding oracle generator for the veclift x64-avx512
// backend and jit_blas AVX-512 tile.
//
// Safe to build and run on machines without AVX-512 silicon (including arm64
// and non-AVX-512 x86-64): verifies encoding, compilation, register-allocator
// spill counts, and safety gates without executing AVX-512 instructions.
//
// Pass `--emit-oracle <path>` to emit raw EVEX bytes + GAS Intel-syntax lines
// and full compiled x64-avx512 functions for verification with GNU objdump/as.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <stanli/jit_blas.hpp>
#include <veclift/codegen.hpp>
#include <veclift/ir.hpp>
#include <veclift/target.hpp>

#include "../libs/veclift/src/x64_enc.hpp"

namespace veclift {
namespace detail {
bool env_avx512_opt_in() noexcept;
}  // namespace detail
}  // namespace veclift

namespace {

namespace vl = ::veclift;
namespace x64 = ::veclift::x64;

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
  _putenv_s(name, val ? val : "");
#else
  if (val)
    setenv(name, val, 1);
  else
    unsetenv(name);
#endif
}

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::printf("FAIL: %s\n", msg);
    ++g_failures;
  }
}

struct OracleCase {
  std::string name;
  std::vector<uint8_t> bytes;
  std::string gas;  // GNU as Intel-syntax line (empty for multi-insn / skip)
};

struct FuncCase {
  std::string name;
  std::vector<uint8_t> bytes;
  std::vector<uint64_t> known_lits;  // splat constants placed in literal pool
};

std::string to_hex(const std::vector<uint8_t>& b) {
  static const char kHex[] = "0123456789abcdef";
  std::string s;
  s.reserve(b.size() * 2);
  for (uint8_t x : b) {
    s.push_back(kHex[x >> 4]);
    s.push_back(kHex[x & 0xF]);
  }
  return s;
}

const char* gpr64(int r) {
  static const char* const kNames[16] = {
      "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
      "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
  return kNames[r & 15];
}

const char* gpr32(int r) {
  static const char* const kNames[16] = {
      "eax", "ecx", "edx",  "ebx",  "esp",  "ebp",  "esi",  "edi",
      "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"};
  return kNames[r & 15];
}

std::string vec_name(char prefix, int r) {
  return std::string(1, prefix) + "mm" + std::to_string(r);
}

std::string k_name(int k) { return "k" + std::to_string(k); }

std::string fmt_mem(const x64::Mem& m, const char* size_kw) {
  std::ostringstream os;
  os << size_kw << " PTR [";
  os << gpr64(m.base);
  if (m.index >= 0) {
    os << "+" << gpr64(m.index);
    if (m.scale > 0) os << "*" << (1 << m.scale);
  }
  if (m.disp > 0) os << "+" << m.disp;
  if (m.disp < 0) os << m.disp;
  os << "]";
  return os.str();
}

x64::Asm make_evex_asm() {
  x64::Asm a;
  a.vex = true;
  a.evex = true;
  return a;
}

std::vector<OracleCase> build_oracle_cases() {
  std::vector<OracleCase> out;
  auto add = [&](const std::string& name, const x64::Asm& a,
                 const std::string& gas) {
    if (!a.err.empty()) {
      std::printf("FAIL: asm error in %s: %s\n", name.c_str(), a.err.c_str());
      ++g_failures;
      return;
    }
    out.push_back({name, a.b, gas});
  };

  const int kRegs[] = {0, 1, 7, 8, 12, 13, 15, 16, 17, 23, 24, 28, 30, 31};
  const int kGprs[] = {0, 1, 4, 5, 6, 7, 8, 11, 12, 13, 15};

  // 1. Register-bit sweep: exercise EVEX R, R', X, B, V', vvvv for EVERY
  // zmm0..31.
  for (int r = 0; r < 32; ++r) {
    {
      x64::Asm a = make_evex_asm();
      const int v = (r + 11) & 31;
      const int m = (r + 23) & 31;
      a.sse(x64::P_66, x64::M_0F, 0x58, r, v, m, nullptr, true);
      add("vaddpd_sweep_d_" + std::to_string(r), a,
          "vaddpd " + vec_name('z', r) + ", " + vec_name('z', v) + ", " +
              vec_name('z', m));
    }
    {
      x64::Asm a = make_evex_asm();
      const int d = (r + 5) & 31;
      const int m = (r + 19) & 31;
      a.sse(x64::P_66, x64::M_0F, 0x59, d, r, m, nullptr, true);
      add("vmulpd_sweep_v_" + std::to_string(r), a,
          "vmulpd " + vec_name('z', d) + ", " + vec_name('z', r) + ", " +
              vec_name('z', m));
    }
    {
      x64::Asm a = make_evex_asm();
      const int d = (r + 7) & 31;
      const int v = (r + 17) & 31;
      a.sse(x64::P_66, x64::M_0F, 0x5C, d, v, r, nullptr, true);
      add("vsubpd_sweep_m_" + std::to_string(r), a,
          "vsubpd " + vec_name('z', d) + ", " + vec_name('z', v) + ", " +
              vec_name('z', r));
    }
  }

  // 2. Moves: vmovapd (zmm/xmm) + vmovupd/vmovsd load/store with disp0,
  //    EVEX disp8*N boundaries, unaligned disp32, rbp/r13/rsp/r12, SIB.
  for (int d : {0, 8, 15, 16, 24, 31}) {
    const int s = (d + 17) & 31;
    {
      x64::Asm a = make_evex_asm();
      a.movapd(d, s, true);
      add("vmovapd_z_" + std::to_string(d) + "_" + std::to_string(s), a,
          "{evex} vmovapd " + vec_name('z', d) + ", " + vec_name('z', s));
    }
    {
      x64::Asm a = make_evex_asm();
      a.movapd(d, s, false);
      add("vmovapd_x_" + std::to_string(d) + "_" + std::to_string(s), a,
          "{evex} vmovapd " + vec_name('x', d) + ", " + vec_name('x', s));
    }
  }

  const int32_t kZmmDisps[] = {0, 64, -64, 128,  8128,  -8192,
                               8, 63, 65,  8192, -8256, 65536};
  for (int base : {0, 4, 5, 7, 8, 12, 13, 15}) {
    for (int32_t disp : kZmmDisps) {
      const x64::Mem m = x64::mem(base, disp);
      const int r = (base * 3 + (disp & 7)) & 31;
      {
        x64::Asm a = make_evex_asm();
        a.movupd_load(r, m, true);
        add("vmovupd_ld_b" + std::to_string(base) + "_d" + std::to_string(disp),
            a,
            "{evex} vmovupd " + vec_name('z', r) + ", " +
                fmt_mem(m, "ZMMWORD"));
      }
      {
        x64::Asm a = make_evex_asm();
        a.movupd_store(m, r, true);
        add("vmovupd_st_b" + std::to_string(base) + "_d" + std::to_string(disp),
            a,
            "{evex} vmovupd " + fmt_mem(m, "ZMMWORD") + ", " +
                vec_name('z', r));
      }
    }
  }

  // SIB addressing for vmovupd and vmovsd with r8..r15 base/index and scales.
  for (int base : {0, 4, 5, 8, 12, 13, 15}) {
    for (int idx : {1, 7, 8, 12, 15}) {
      for (int scale : {0, 3}) {
        const x64::Mem m = x64::mem_idx(base, idx, scale, scale ? 128 : 0);
        const int r = (base + idx + 16) & 31;
        {
          x64::Asm a = make_evex_asm();
          a.movupd_load(r, m, true);
          add("vmovupd_sib_b" + std::to_string(base) + "_i" +
                  std::to_string(idx) + "_s" + std::to_string(scale),
              a,
              "{evex} vmovupd " + vec_name('z', r) + ", " +
                  fmt_mem(m, "ZMMWORD"));
        }
        {
          x64::Asm a = make_evex_asm();
          a.movsd_load(r, m);
          add("vmovsd_sib_b" + std::to_string(base) + "_i" +
                  std::to_string(idx) + "_s" + std::to_string(scale),
              a,
              "{evex} vmovsd " + vec_name('x', r) + ", " + fmt_mem(m, "QWORD"));
        }
      }
    }
  }

  // vmovsd disp8*8 boundaries + unaligned disp32.
  const int32_t kSdDisps[] = {0, 8, -8, 1016, -1024, 4, 1024, -1032, 4096};
  for (int base : {4, 5, 12, 13, 15}) {
    for (int32_t disp : kSdDisps) {
      const x64::Mem m = x64::mem(base, disp);
      const int r = (base + 20) & 31;
      {
        x64::Asm a = make_evex_asm();
        a.movsd_load(r, m);
        add("vmovsd_ld_b" + std::to_string(base) + "_d" + std::to_string(disp),
            a,
            "{evex} vmovsd " + vec_name('x', r) + ", " + fmt_mem(m, "QWORD"));
      }
      {
        x64::Asm a = make_evex_asm();
        a.movsd_store(m, r);
        add("vmovsd_st_b" + std::to_string(base) + "_d" + std::to_string(disp),
            a,
            "{evex} vmovsd " + fmt_mem(m, "QWORD") + ", " + vec_name('x', r));
      }
    }
  }

  // 2b. Win64 xmm6..15 prologue/epilogue save/restore (EVEX.128 vmovapd W=1).
  for (int r : {6, 7, 12, 15}) {
    for (int32_t disp : {0, 16, 128, 2032, 2048}) {
      const x64::Mem m = x64::mem(x64::RSP, disp);
      {
        x64::Asm a = make_evex_asm();
        a.evexop(x64::P_66, x64::M_0F, true, 0, 0x29, r, 0, 0, &m, 0, 0, false,
                 16);
        add("vmovapd_win64_st_" + std::to_string(r) + "_d" +
                std::to_string(disp),
            a,
            "{evex} vmovapd " + fmt_mem(m, "XMMWORD") + ", " +
                vec_name('x', r));
      }
      {
        x64::Asm a = make_evex_asm();
        a.evexop(x64::P_66, x64::M_0F, true, 0, 0x28, r, 0, 0, &m, 0, 0, false,
                 16);
        add("vmovapd_win64_ld_" + std::to_string(r) + "_d" +
                std::to_string(disp),
            a,
            "{evex} vmovapd " + vec_name('x', r) + ", " +
                fmt_mem(m, "XMMWORD"));
      }
    }
  }

  // 3. vmovq xmm <-> r64.
  for (int x : {0, 7, 8, 15, 16, 23, 24, 31}) {
    for (int g : {0, 7, 8, 12, 13, 15}) {
      {
        x64::Asm a = make_evex_asm();
        a.movq_xr(x, g);
        add("vmovq_xr_" + std::to_string(x) + "_" + std::to_string(g), a,
            "{evex} vmovq " + vec_name('x', x) + ", " + gpr64(g));
      }
      {
        x64::Asm a = make_evex_asm();
        a.movq_rx(g, x);
        add("vmovq_rx_" + std::to_string(g) + "_" + std::to_string(x), a,
            std::string("{evex} vmovq ") + gpr64(g) + ", " + vec_name('x', x));
      }
    }
  }

  // 4. Arithmetic, bitwise (AVX512DQ), integer vector ops, shifts, sqrt.
  struct BinOp {
    const char* mnem;
    int pp;
    uint8_t op;
    bool scalar;
  };
  const BinOp kBins[] = {
      {"vaddpd", x64::P_66, 0x58, false}, {"vsubpd", x64::P_66, 0x5C, false},
      {"vmulpd", x64::P_66, 0x59, false}, {"vdivpd", x64::P_66, 0x5E, false},
      {"vaddsd", x64::P_F2, 0x58, true},  {"vsubsd", x64::P_F2, 0x5C, true},
      {"vmulsd", x64::P_F2, 0x59, true},  {"vdivsd", x64::P_F2, 0x5E, true},
      {"vpaddq", x64::P_66, 0xD4, false}, {"vpsubq", x64::P_66, 0xFB, false},
      {"vandpd", x64::P_66, 0x54, false}, {"vandnpd", x64::P_66, 0x55, false},
      {"vorpd", x64::P_66, 0x56, false},  {"vxorpd", x64::P_66, 0x57, false},
  };
  for (const BinOp& bo : kBins) {
    for (int d : {0, 8, 16, 31}) {
      const int v = (d + 9) & 31, m = (d + 21) & 31;
      x64::Asm a = make_evex_asm();
      a.sse(bo.pp, x64::M_0F, bo.op, d, v, m, nullptr, !bo.scalar);
      const char p = bo.scalar ? 'x' : 'z';
      add(std::string(bo.mnem) + "_" + std::to_string(d), a,
          std::string("{evex} ") + bo.mnem + " " + vec_name(p, d) + ", " +
              vec_name(p, v) + ", " + vec_name(p, m));
    }
  }

  // Shifts: vpsllq / vpsrlq imm8.
  for (int imm : {0, 1, 7, 32, 63}) {
    for (int d : {0, 15, 16, 31}) {
      const int s = (d + 13) & 31;
      {
        x64::Asm a = make_evex_asm();
        a.sse(x64::P_66, x64::M_0F, 0x73, 6, d, s, nullptr, true, false, imm);
        add("vpsllq_" + std::to_string(d) + "_" + std::to_string(imm), a,
            "{evex} vpsllq " + vec_name('z', d) + ", " + vec_name('z', s) +
                ", " + std::to_string(imm));
      }
      {
        x64::Asm a = make_evex_asm();
        a.sse(x64::P_66, x64::M_0F, 0x73, 2, d, s, nullptr, true, false, imm);
        add("vpsrlq_" + std::to_string(d) + "_" + std::to_string(imm), a,
            "{evex} vpsrlq " + vec_name('z', d) + ", " + vec_name('z', s) +
                ", " + std::to_string(imm));
      }
    }
  }

  // Sqrt + vxorpd zero idiom.
  for (int d : {0, 8, 15, 16, 24, 31}) {
    const int s = (d + 11) & 31;
    {
      x64::Asm a = make_evex_asm();
      a.sse(x64::P_66, x64::M_0F, 0x51, d, -1, s, nullptr, true);
      add("vsqrtpd_" + std::to_string(d), a,
          "{evex} vsqrtpd " + vec_name('z', d) + ", " + vec_name('z', s));
    }
    {
      x64::Asm a = make_evex_asm();
      a.sse(x64::P_F2, x64::M_0F, 0x51, d, s, s, nullptr);
      add("vsqrtsd_" + std::to_string(d), a,
          "{evex} vsqrtsd " + vec_name('x', d) + ", " + vec_name('x', s) +
              ", " + vec_name('x', s));
    }
    {
      x64::Asm a = make_evex_asm();
      a.sse(x64::P_66, x64::M_0F, 0x57, d, d, d, nullptr);
      add("vxorpd_zero_x_" + std::to_string(d), a,
          "{evex} vxorpd " + vec_name('x', d) + ", " + vec_name('x', d) + ", " +
              vec_name('x', d));
    }
  }

  // 5. Rounding: vrndscalepd and vrndscalesd (imm = 8, 9, 10, 11).
  for (int imm : {8, 9, 10, 11}) {
    for (int d : {0, 15, 16, 31}) {
      const int s = (d + 7) & 31;
      {
        x64::Asm a = make_evex_asm();
        a.evexop(x64::P_66, x64::M_0F3A, true, 2, 0x09, d, 0, s, nullptr, 1);
        a.b8((uint8_t)imm);
        add("vrndscalepd_" + std::to_string(d) + "_" + std::to_string(imm), a,
            "vrndscalepd " + vec_name('z', d) + ", " + vec_name('z', s) + ", " +
                std::to_string(imm));
      }
      {
        x64::Asm a = make_evex_asm();
        a.evexop(x64::P_66, x64::M_0F3A, true, 0, 0x0B, d, s, s, nullptr, 1);
        a.b8((uint8_t)imm);
        add("vrndscalesd_" + std::to_string(d) + "_" + std::to_string(imm), a,
            "vrndscalesd " + vec_name('x', d) + ", " + vec_name('x', s) + ", " +
                vec_name('x', s) + ", " + std::to_string(imm));
      }
    }
  }

  // 6. All 4 FMA kinds x 231/213 x pd/sd.
  const char* kFmaNames[4] = {"vfmadd", "vfmsub", "vfnmadd", "vfnmsub"};
  for (int k = 0; k < 4; ++k) {
    for (int form = 0; form < 2; ++form) {  // 0 = 231, 1 = 213
      for (int sd = 0; sd < 2; ++sd) {
        const uint8_t op = (uint8_t)((form == 0 ? 0xB8 : 0xA8) + 2 * k + sd);
        const std::string mnem = std::string(kFmaNames[k]) +
                                 (form == 0 ? "231" : "213") +
                                 (sd ? "sd" : "pd");
        for (int d : {0, 15, 16, 31}) {
          const int v = (d + 10) & 31, m = (d + 22) & 31;
          x64::Asm a = make_evex_asm();
          a.sse(x64::P_66, x64::M_0F38, op, d, v, m, nullptr, sd == 0, true);
          const char p = sd ? 'x' : 'z';
          add(mnem + "_" + std::to_string(d), a,
              "{evex} " + mnem + " " + vec_name(p, d) + ", " + vec_name(p, v) +
                  ", " + vec_name(p, m));
        }
      }
    }
  }

  // 7. Compares + opmasks: vucomisd, vcmppd, vpmovm2q, vpmovq2m, kmovw,
  //    vblendmpd.
  for (int r : {0, 8, 16, 31}) {
    const int s = (r + 17) & 31;
    x64::Asm a = make_evex_asm();
    a.sse(x64::P_66, x64::M_0F, 0x2E, r, -1, s, nullptr);
    add("vucomisd_" + std::to_string(r), a,
        "{evex} vucomisd " + vec_name('x', r) + ", " + vec_name('x', s));
  }
  for (int pred : {0, 1, 2, 3, 4, 5, 7}) {
    for (int k : {1, 3, 7}) {
      const int v = (k * 5 + pred) & 31;
      const int m = (v + 17) & 31;
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F, true, 2, 0xC2, k, v, m, nullptr, 1);
      a.b8((uint8_t)pred);
      add("vcmppd_k" + std::to_string(k) + "_p" + std::to_string(pred), a,
          "vcmppd " + k_name(k) + ", " + vec_name('z', v) + ", " +
              vec_name('z', m) + ", " + std::to_string(pred));
    }
  }
  for (int k : {1, 2, 4, 7}) {
    for (int r : {0, 7, 8, 15, 16, 23, 24, 31}) {
      {
        x64::Asm a = make_evex_asm();
        a.vpmovm2q(r, k);
        add("vpmovm2q_" + std::to_string(r) + "_k" + std::to_string(k), a,
            "vpmovm2q " + vec_name('z', r) + ", " + k_name(k));
      }
      {
        x64::Asm a = make_evex_asm();
        a.vpmovq2m(k, r);
        add("vpmovq2m_k" + std::to_string(k) + "_" + std::to_string(r), a,
            "vpmovq2m " + k_name(k) + ", " + vec_name('z', r));
      }
    }
    for (int g : kGprs) {
      {
        x64::Asm a = make_evex_asm();
        a.kmovw_kr(k, g);
        add("kmovw_kr_k" + std::to_string(k) + "_g" + std::to_string(g), a,
            "kmovw " + k_name(k) + ", " + gpr32(g));
      }
      {
        x64::Asm a = make_evex_asm();
        a.kmovw_rk(g, k);
        add("kmovw_rk_g" + std::to_string(g) + "_k" + std::to_string(k), a,
            std::string("kmovw ") + gpr32(g) + ", " + k_name(k));
      }
    }
    for (int d : {0, 15, 16, 31}) {
      const int v = (d + 7) & 31, m = (d + 20) & 31;
      x64::Asm a = make_evex_asm();
      a.vblendmpd(d, k, v, m);
      add("vblendmpd_k" + std::to_string(k) + "_" + std::to_string(d), a,
          "vblendmpd " + vec_name('z', d) + "{" + k_name(k) + "}, " +
              vec_name('z', v) + ", " + vec_name('z', m));
    }
  }

  // 8. Conversions: vcvtsi2sd (W=0/1), vcvttsd2si (W=0/1).
  for (int w = 0; w < 2; ++w) {
    for (int r : {0, 15, 16, 31}) {
      for (int g : {0, 7, 8, 15}) {
        {
          x64::Asm a = make_evex_asm();
          a.evexop(x64::P_F2, x64::M_0F, w != 0, 0, 0x2A, r, r, g, nullptr, 0);
          add("vcvtsi2sd_w" + std::to_string(w) + "_" + std::to_string(r) +
                  "_" + std::to_string(g),
              a,
              "{evex} vcvtsi2sd " + vec_name('x', r) + ", " + vec_name('x', r) +
                  ", " + (w ? gpr64(g) : gpr32(g)));
        }
        {
          x64::Asm a = make_evex_asm();
          a.evexop(x64::P_F2, x64::M_0F, w != 0, 0, 0x2C, g, 0, r, nullptr, 0);
          add("vcvttsd2si_w" + std::to_string(w) + "_" + std::to_string(g) +
                  "_" + std::to_string(r),
              a,
              std::string("{evex} vcvttsd2si ") + (w ? gpr64(g) : gpr32(g)) +
                  ", " + vec_name('x', r));
        }
      }
    }
  }

  // 9. Broadcasts, extracts, unpckhpd, narrow vaddpd (256/128 for Vhadd).
  for (int d : kRegs) {
    const int s = (d + 19) & 31;
    {
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F38, true, 2, 0x19, d, 0, s, nullptr, 0);
      add("vbroadcastsd_" + std::to_string(d), a,
          "vbroadcastsd " + vec_name('z', d) + ", " + vec_name('x', s));
    }
    {
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F, true, 0, 0x15, d, s, s, nullptr, 0);
      add("vunpckhpd_" + std::to_string(d), a,
          "{evex} vunpckhpd " + vec_name('x', d) + ", " + vec_name('x', s) +
              ", " + vec_name('x', s));
    }
  }
  for (int d : {0, 8, 15, 16, 24, 31}) {
    for (int g : {0, 7, 8, 12, 15}) {
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F38, true, 2, 0x7C, d, 0, g, nullptr, 0);
      add("vpbroadcastq_r_" + std::to_string(d) + "_" + std::to_string(g), a,
          "vpbroadcastq " + vec_name('z', d) + ", " + gpr64(g));
    }
    for (int imm = 0; imm < 4; ++imm) {
      const int s = (d + 13) & 31;
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F3A, true, 2, 0x19, s, 0, d, nullptr, 1);
      a.b8((uint8_t)imm);
      add("vextractf64x2_512_" + std::to_string(d) + "_" + std::to_string(imm),
          a,
          "vextractf64x2 " + vec_name('x', d) + ", " + vec_name('z', s) + ", " +
              std::to_string(imm));
    }
    for (int imm = 0; imm < 2; ++imm) {
      const int s = (d + 13) & 31;
      {
        x64::Asm a = make_evex_asm();
        a.evexop(x64::P_66, x64::M_0F3A, true, 1, 0x19, s, 0, d, nullptr, 1);
        a.b8((uint8_t)imm);
        add("vextractf64x2_256_" + std::to_string(d) + "_" +
                std::to_string(imm),
            a,
            "vextractf64x2 " + vec_name('x', d) + ", " + vec_name('y', s) +
                ", " + std::to_string(imm));
      }
      {
        x64::Asm a = make_evex_asm();
        a.evexop(x64::P_66, x64::M_0F3A, true, 2, 0x1B, s, 0, d, nullptr, 1);
        a.b8((uint8_t)imm);
        add("vextractf64x4_" + std::to_string(d) + "_" + std::to_string(imm), a,
            "vextractf64x4 " + vec_name('y', d) + ", " + vec_name('z', s) +
                ", " + std::to_string(imm));
      }
    }
    const int v = (d + 9) & 31, m = (d + 21) & 31;
    {
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F, true, 1, 0x58, d, v, m, nullptr, 0);
      add("vaddpd_256_" + std::to_string(d), a,
          "{evex} vaddpd " + vec_name('y', d) + ", " + vec_name('y', v) + ", " +
              vec_name('y', m));
    }
    {
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F, true, 0, 0x58, d, v, m, nullptr, 0);
      add("vaddpd_128_" + std::to_string(d), a,
          "{evex} vaddpd " + vec_name('x', d) + ", " + vec_name('x', v) + ", " +
              vec_name('x', m));
    }
  }

  // 9b. Non-full tuple memory forms (testing EVEX disp8*N auto-scaling).
  // vbroadcastsd zmm, m64 -> disp8*8.
  for (int base : {4, 5, 12, 13}) {
    for (int32_t disp : {0, 8, 64, -8, 1016, -1024, 4, 1024, -1032}) {
      const x64::Mem m = x64::mem(base, disp);
      const int d = (base + 16) & 31;
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F38, true, 2, 0x19, d, 0, 0, &m, 0);
      add("vbroadcastsd_mem_b" + std::to_string(base) + "_d" +
              std::to_string(disp),
          a, "vbroadcastsd " + vec_name('z', d) + ", " + fmt_mem(m, "QWORD"));
    }
  }
  // vextractf64x2 m128, zmm, imm -> disp8*16.
  for (int base : {4, 12, 13}) {
    for (int32_t disp : {0, 16, 64, -16, 2032, -2048, 8, 2048, -2064}) {
      const x64::Mem m = x64::mem(base, disp);
      const int s = (base + 12) & 31;
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F3A, true, 2, 0x19, s, 0, 0, &m, 1);
      a.b8(2);
      add("vextractf64x2_mem_b" + std::to_string(base) + "_d" +
              std::to_string(disp),
          a,
          "vextractf64x2 " + fmt_mem(m, "XMMWORD") + ", " + vec_name('z', s) +
              ", 2");
    }
  }
  // vextractf64x4 m256, zmm, imm -> disp8*32.
  for (int base : {4, 12, 13}) {
    for (int32_t disp : {0, 32, 64, -32, 4064, -4096, 16, 4096, -4128}) {
      const x64::Mem m = x64::mem(base, disp);
      const int s = (base + 12) & 31;
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F3A, true, 2, 0x1B, s, 0, 0, &m, 1);
      a.b8(1);
      add("vextractf64x4_mem_b" + std::to_string(base) + "_d" +
              std::to_string(disp),
          a,
          "vextractf64x4 " + fmt_mem(m, "YMMWORD") + ", " + vec_name('z', s) +
              ", 1");
    }
  }
  // vcvtsi2sd xmm, xmm, m32 (W=0 -> disp8*4) and m64 (W=1 -> disp8*8).
  for (int32_t disp : {0, 4, 16, -4, 508, -512, 2, 512, -516}) {
    const x64::Mem m = x64::mem(x64::R12, disp);
    x64::Asm a = make_evex_asm();
    a.evexop(x64::P_F2, x64::M_0F, false, 0, 0x2A, 16, 17, 0, &m, 0);
    add("vcvtsi2sd_w0_mem_d" + std::to_string(disp), a,
        "{evex} vcvtsi2sd xmm16, xmm17, " + fmt_mem(m, "DWORD"));
  }
  for (int32_t disp : {0, 8, 64, -8, 1016, -1024, 4, 1024, -1032}) {
    const x64::Mem m = x64::mem(x64::R12, disp);
    x64::Asm a = make_evex_asm();
    a.evexop(x64::P_F2, x64::M_0F, true, 0, 0x2A, 16, 17, 0, &m, 0);
    add("vcvtsi2sd_w1_mem_d" + std::to_string(disp), a,
        "{evex} vcvtsi2sd xmm16, xmm17, " + fmt_mem(m, "QWORD"));
  }
  // Scalar P_66 / M_0F38 / M_0F3A / M_0F T1S memory forms (all disp8*8).
  for (int32_t disp : {64, 1016, -1024, 4}) {
    const x64::Mem m = x64::mem(x64::R12, disp);
    {
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F38, true, 0, 0xB9, 16, 17, 0, &m, 0);
      add("vfmadd231sd_mem_d" + std::to_string(disp), a,
          "{evex} vfmadd231sd xmm16, xmm17, " + fmt_mem(m, "QWORD"));
    }
    {
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F3A, true, 0, 0x0B, 16, 17, 0, &m, 1);
      a.b8(8);
      add("vrndscalesd_mem_d" + std::to_string(disp), a,
          "vrndscalesd xmm16, xmm17, " + fmt_mem(m, "QWORD") + ", 8");
    }
    {
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_66, x64::M_0F, true, 0, 0x2E, 16, 0, 0, &m, 0);
      add("vucomisd_mem_d" + std::to_string(disp), a,
          "{evex} vucomisd xmm16, " + fmt_mem(m, "QWORD"));
    }
    {
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_F2, x64::M_0F, false, 0, 0x2C, 12, 0, 0, &m, 0);
      add("vcvttsd2si_w0_mem_d" + std::to_string(disp), a,
          "{evex} vcvttsd2si r12d, " + fmt_mem(m, "QWORD"));
    }
    {
      x64::Asm a = make_evex_asm();
      a.evexop(x64::P_F2, x64::M_0F, true, 0, 0x2C, 12, 0, 0, &m, 0);
      add("vcvttsd2si_w1_mem_d" + std::to_string(disp), a,
          "{evex} vcvttsd2si r12, " + fmt_mem(m, "QWORD"));
    }
  }
  {
    const x64::Mem m = x64::mem(x64::R12, 64);
    x64::Asm a = make_evex_asm();
    a.evexop(x64::P_66, x64::M_0F, true, 0, 0x6E, 16, 0, 0, &m, 0);
    add("vmovq_ld_mem_d64", a, "{evex} vmovq xmm16, " + fmt_mem(m, "QWORD"));
  }
  {
    const x64::Mem m = x64::mem(x64::R12, 64);
    x64::Asm a = make_evex_asm();
    a.evexop(x64::P_66, x64::M_0F, true, 0, 0x7E, 16, 0, 0, &m, 0);
    add("vmovq_st_mem_d64", a,
        "{evex} vmovq " + fmt_mem(m, "QWORD") + ", xmm16");
  }

  return out;
}

void dummy_callee(int64_t) {}

// Builds a kitchen-sink W = 8 IR function exercising every veclift op and
// keeping >20 live vectors across a call to force zmm16..zmm31 allocation and
// save/reload codegen.
vl::Function build_kitchen_sink() {
  using namespace vl;
  Function fn;
  const Sig sig{Type::F64, {Type::I64, Type::I64, Type::I64}, 0b111};
  Builder b(fn, 8, sig);
  const Value in_p = b.arg(0), out_p = b.arg(1), n_i64 = b.arg(2);

  // Alloca + loads (disp and indexed).
  const Value scratch = b.alloca_(128, 16);
  const Value v0 = b.load(Type::F64V, in_p, 0);
  const Value v1 = b.load(Type::F64V, in_p, 64);
  const Value v2 = b.load_idx(Type::F64V, in_p, n_i64, 3);
  const Value iv0 = b.load(Type::I64V, in_p, 128);
  const Value s0 = b.load(Type::F64, in_p, 192);
  const Value i32v = b.load(Type::I32, in_p, 200);
  const Value i64v = b.load(Type::I64, in_p, 208);

  // Vector arithmetic, FMA (all 4 kinds), sqrt, neg, abs, rounding.
  Value acc = b.add(v0, v1);
  acc = b.sub(acc, v2);
  acc = b.mul(acc, v0);
  acc = b.div(acc, v1);
  acc = b.fma(acc, v0, v1, FmaKind::MulAdd);
  acc = b.fma(acc, v1, v2, FmaKind::MulSub);
  acc = b.fma(acc, v2, v0, FmaKind::NegMulAdd);
  acc = b.fma(acc, v0, v2, FmaKind::NegMulSub);
  acc = b.sqrt(b.abs(b.neg(acc)));
  acc = b.add(acc, b.floor(v0));
  acc = b.add(acc, b.ceil(v1));
  acc = b.add(acc, b.trunc(v2));
  acc = b.add(acc, b.round_even(v0));
  acc = b.add(acc, b.round(v1));

  // Scalar rounding, sqrt, fma, conversions, bitcasts.
  Value sf = b.round(b.add(s0, b.sqrt(b.abs(b.neg(s0)))));
  sf = b.floor(sf);
  sf = b.ceil(sf);
  sf = b.trunc(sf);
  sf = b.round_even(sf);
  sf = b.fma(sf, s0, b.cf64(1.5), FmaKind::MulAdd);
  const Value si64 = b.add(b.f64_to_i64(sf), b.sext(i32v));
  const Value si32 = b.add(b.f64_to_i32(sf), b.narrow(i64v));
  sf = b.add(sf, b.i32_to_f64(si32));
  sf = b.add(sf, b.i64_to_f64(si64));
  const Value bc_i = b.bitcast(sf, Type::I64);
  sf = b.add(sf, b.bitcast(b.bxor(bc_i, b.ci64(1)), Type::F64));

  // Vector integer ops, shifts, bitcast, cmp, vselect, vany, vall.
  Value iv = b.add(iv0, b.splat(si64));
  iv = b.sub(iv, b.shl(iv0, b.ci64(3)));
  iv = b.bxor(iv, b.lshr(iv0, b.ci64(5)));
  iv = b.band(iv, b.bor(iv0, b.bitcast(v0, Type::I64V)));
  const Value m_lt = b.cmp(Cond::Lt, v0, v1);
  const Value m_eq = b.cmp(Cond::Eq, v0, v2);
  const Value m_ne = b.cmp(Cond::Ne, v1, v2);
  const Value m_le = b.cmp(Cond::Le, v0, v1);
  const Value m_gt = b.cmp(Cond::Gt, v0, v1);
  const Value m_ge = b.cmp(Cond::Ge, v0, v1);
  const Value m_ord = b.cmp(Cond::Ord, v0, v1);
  const Value m_uno = b.cmp(Cond::Uno, v0, v1);
  const Value m_all = b.band(
      b.bor(m_lt, m_eq), b.bor(b.band(m_ne, m_le),
                               b.band(b.bor(m_gt, m_ge), b.bor(m_ord, m_uno))));
  acc = b.vselect(m_all, acc, b.bitcast(iv, Type::F64V));
  const Value any_f = b.any(m_all);
  const Value all_f = b.all(m_all);

  // Vextract / Vinsert across ALL 8 lanes (F64 and I64).
  for (int lane = 0; lane < 8; ++lane) {
    const Value ef = b.extract(acc, lane);
    acc = b.insert(acc, b.add(ef, sf), lane);
    const Value ei = b.extract(iv, lane);
    iv = b.insert(iv, b.add(ei, b.ci64(lane)), lane);
  }
  acc = b.add(acc, b.bitcast(iv, Type::F64V));

  // Force >20 live vector values across a call to exercise zmm16..zmm31.
  std::vector<Value> live;
  for (int i = 0; i < 24; ++i) {
    live.push_back(b.load(Type::F64V, in_p, i * 64));
  }
  b.call((const void*)&dummy_callee, sig_of(&dummy_callee), {n_i64});
  Value sum_live = acc;
  for (Value lv : live) sum_live = b.add(sum_live, lv);

  // Store vector & scalar + select + hadd.
  b.store(sum_live, scratch, 0);
  b.store(sum_live, out_p, 0);
  b.store(sf, out_p, 64);
  const Value sc =
      b.select(b.cmp(Cond::Ne, any_f, all_f), b.hadd(sum_live), sf);
  const Value sc2 = b.select(b.cmp(Cond::Eq, sf, s0), sc, b.cf64(2.0));
  b.ret(sc2);
  return fn;
}

bool check_compile_avx512(std::vector<FuncCase>& func_cases) {
  bool ok = true;
  vl::Function fn = build_kitchen_sink();
  std::string err;
  if (!vl::verify(fn, &err)) {
    std::printf("FAIL: kitchen_sink verify: %s\n", err.c_str());
    return false;
  }

  for (vl::Abi abi : {vl::Abi::SysV, vl::Abi::Win64}) {
    const vl::Target t = vl::Target::x64_avx512(abi);
    for (int opt_mode = 0; opt_mode < 3; ++opt_mode) {
      vl::CompileOptions co;
      co.optimize = opt_mode >= 1;
      if (opt_mode == 2) co.regalloc_stress = 0x5120A5A5ull;
      vl::Code code;
      if (!vl::compile(fn, t, code, &err, co)) {
        std::printf("FAIL: compile %s opt=%d: %s\n", t.name(), opt_mode,
                    err.c_str());
        ok = false;
        continue;
      }
      if (code.bytes.empty()) {
        std::printf("FAIL: empty code for %s opt=%d\n", t.name(), opt_mode);
        ok = false;
        continue;
      }
      if (opt_mode < 2) {
        func_cases.push_back(
            {std::string(t.name()) + "_kitchen_opt" + std::to_string(opt_mode),
             code.bytes,
             {0x8000000000000000ull, 0x7FFFFFFFFFFFFFFFull,
              0x3FF0000000000000ull, 0x3FE0000000000000ull,
              0x3FF8000000000000ull, 0x4000000000000000ull}});
      }
    }
  }
  return ok;
}

void check_target_and_safety_gate() {
  const vl::Target t_sysv = vl::Target::x64_avx512(vl::Abi::SysV);
  const vl::Target t_win = vl::Target::x64_avx512(vl::Abi::Win64);
  check(t_sysv.isa == vl::Isa::X64, "avx512 isa is X64");
  check(t_sysv.lanes == 8, "avx512 lanes == 8");
  check(t_sysv.f64_lanes() == 8, "avx512 f64_lanes == 8");
  check(t_sysv.has_fma, "avx512 has_fma");
  check(t_sysv.has_round, "avx512 has_round");
  check(t_sysv.vex, "avx512 vex");
  check(t_sysv.avx2, "avx512 avx2");
  check(t_sysv.avx512, "avx512 flag");
  check(std::strcmp(t_sysv.name(), "x64-avx512") == 0, "sysv name");
  check(std::strcmp(t_win.name(), "x64-avx512-win64") == 0, "win64 name");

  const vl::RegInfo ri_sysv = vl::reg_info(t_sysv);
  check(ri_sysv.vbytes == 64, "sysv vbytes == 64");
  check(ri_sysv.norder[1] == 29, "sysv has 29 allocatable zmm regs");
  check(ri_sysv.callee_saved[1] == 0, "sysv has no callee-saved zmm regs");
  check(ri_sysv.scratch[1][0] == 29 && ri_sysv.scratch[1][1] == 30 &&
            ri_sysv.scratch[1][2] == 31,
        "sysv scratch zmm29..31");

  const vl::RegInfo ri_win = vl::reg_info(t_win);
  check(ri_win.vbytes == 64, "win64 vbytes == 64");
  check(ri_win.norder[1] == 29, "win64 has 29 allocatable zmm regs");
  check(ri_win.callee_saved_bytes[1] == 16, "win64 callee-saved xmm6..15");
  check(ri_win.scratch[1][0] == 29 && ri_win.scratch[1][1] == 30 &&
            ri_win.scratch[1][2] == 31,
        "win64 scratch zmm29..31");

  // Strict opt-in: ONLY exact "1" enables VECLIFT_AVX512.
  const char* orig_env = std::getenv("VECLIFT_AVX512");
  const bool had_orig = orig_env != nullptr;
  const std::string saved_env = had_orig ? orig_env : "";

  set_env_var("VECLIFT_AVX512", nullptr);
  check(!vl::detail::env_avx512_opt_in(), "unset VECLIFT_AVX512 must be false");
  check(!vl::Target::host().avx512,
        "Target::host() must not auto-dispatch AVX-512 when unset");

  const char* const kRejected[] = {
      "",   "0",   "2",        "true", "TRUE", "false", "off", "no",
      "on", "yes", "disabled", " 1",   "1 ",   "10",    "01",  "1\n"};
  for (const char* val : kRejected) {
    set_env_var("VECLIFT_AVX512", val);
    const std::string msg_gate =
        std::string("VECLIFT_AVX512=\"") + val + "\" must be rejected";
    check(!vl::detail::env_avx512_opt_in(), msg_gate.c_str());
    const std::string msg_host =
        std::string("Target::host() must stay non-AVX-512 for \"") + val + "\"";
    check(!vl::Target::host().avx512, msg_host.c_str());
  }

  set_env_var("VECLIFT_AVX512", "1");
  check(vl::detail::env_avx512_opt_in(),
        "VECLIFT_AVX512=\"1\" must enable opt-in gate");

  set_env_var("VECLIFT_AVX512", had_orig ? saved_env.c_str() : nullptr);
  std::printf("test_veclift_avx512: host=%s host_can_run(x64-avx512)=%d\n",
              vl::Target::host().name(), vl::host_can_run(t_sysv) ? 1 : 0);
}

void check_jit_blas_spills() {
  const auto check_tile = [](const char* name, int mr, int nr, int exp_mr,
                             int exp_nr, int exp_lanes) {
    const stanli::jit_blas::Info info =
        stanli::jit_blas::compile_info(name, mr, nr);
    std::printf(
        "jit_blas compile_info(%s, %d, %d): avail=%d tile=%dx%d lanes=%d "
        "spills=(%d,%d) bytes=(%zu,%zu)\n",
        name, mr, nr, info.available ? 1 : 0, info.mr, info.nr, info.lanes,
        info.spills_beta0, info.spills_betagen, info.code_bytes_beta0,
        info.code_bytes_betagen);
    check(info.available, "jit_blas compile_info available");
    check(info.mr == exp_mr, "jit_blas mr");
    check(info.nr == exp_nr, "jit_blas nr");
    check(info.lanes == exp_lanes, "jit_blas lanes");
    check(info.spills_beta0 == 0, "jit_blas beta0 0 spills");
    check(info.spills_betagen == 0, "jit_blas betagen 0 spills");
  };
  check_tile("x64-avx512", 0, 0, 16, 6, 8);
  check_tile("x64-avx512-win64", 0, 0, 16, 6, 8);
  check_tile("x64-avx512", 16, 4, 16, 4, 8);
  check_tile("x64-avx2", 0, 0, 8, 6, 4);
  check_tile("x64-sse2", 0, 0, 4, 4, 2);
  check_tile("a64-neon", 0, 0, 8, 4, 2);
}

// Golden EVEX byte sequences verified byte-for-byte against GNU as --64 so
// normal ctest runs catch encoder regressions on every platform without needing
// external binutils.
void check_golden_evex_bytes(const std::vector<OracleCase>& inst_cases) {
  std::unordered_map<std::string, std::string> by_name;
  by_name.reserve(inst_cases.size());
  for (const OracleCase& c : inst_cases) {
    by_name.emplace(c.name, to_hex(c.bytes));
  }

  struct Golden {
    const char* name;
    const char* hex;
  };
  static const Golden kGolden[] = {
      // zmm0..31 register bits (R, R', X, B, V', vvvv)
      {"vaddpd_sweep_d_0", "62b1a54858c7"},
      {"vaddpd_sweep_d_15", "6271ad4058fe"},
      {"vaddpd_sweep_d_16", "62e1a54058c7"},
      {"vaddpd_sweep_d_31", "6221ad4858fe"},
      {"vmulpd_sweep_v_16", "62e1fd4059eb"},
      {"vmulpd_sweep_v_31", "62b1854059e2"},
      {"vsubpd_sweep_m_16", "62a1f5485cf8"},
      {"vsubpd_sweep_m_31", "6291fd405cf7"},
      // k1..k7 opmasks, compares, mask<->vec, mask<->gpr, blend
      {"vcmppd_k1_p0", "62b1d548c2ce00"},
      {"vcmppd_k3_p2", "62f1f540c2da02"},
      {"vcmppd_k7_p5", "6291bd48c2f905"},
      {"vpmovm2q_0_k1", "62f2fe4838c1"},
      {"vpmovm2q_31_k7", "6262fe4838ff"},
      {"vpmovq2m_k4_24", "6292fe4839e0"},
      {"vpmovq2m_k7_31", "6292fe4839ff"},
      {"kmovw_kr_k1_g0", "c5f892c8"},
      {"kmovw_rk_g15_k7", "c57893ff"},
      {"vblendmpd_k1_0", "62b2c54965c4"},
      {"vblendmpd_k7_31", "6222cd4f65fb"},
      // disp8*64 (vmovupd zmm)
      {"vmovupd_ld_b5_d0", "6271fd48107d00"},
      {"vmovupd_ld_b12_d64", "62d1fd4810642401"},
      {"vmovupd_ld_b13_d-64", "62d1fd48107dff"},
      {"vmovupd_ld_b8_d8128", "6241fd4810407f"},
      {"vmovupd_ld_b4_d-8192", "6271fd4810642480"},
      {"vmovupd_ld_b12_d8", "62d1fd4810a42408000000"},
      {"vmovupd_ld_b12_d8192", "62d1fd4810a42400200000"},
      {"vmovupd_st_b15_d64", "6251fd48116f01"},
      // disp8*8 (vmovsd)
      {"vmovsd_ld_b12_d8", "62d1ff0810442401"},
      {"vmovsd_ld_b13_d1016", "62d1ff08104d7f"},
      {"vmovsd_ld_b5_d-1024", "6261ff08104d80"},
      {"vmovsd_ld_b12_d1024", "62d1ff0810842400040000"},
      {"vmovsd_st_b4_d4", "6261ff0811842404000000"},
      // SIB addressing (r12/r13/r15/rsp base/index)
      {"vmovupd_sib_b12_i15_s3", "6211fd48105cfc02"},
      {"vmovupd_sib_b4_i12_s3", "62b1fd481044e402"},
      {"vmovupd_sib_b13_i8_s0", "6291fd48106c0500"},
      {"vmovsd_sib_b12_i15_s3", "6211ff08105cfc10"},
      {"vmovsd_sib_b5_i12_s3", "62b1ff08104ce510"},
      // Non-full tuple memory forms: disp8*8, disp8*16, disp8*32, disp8*4
      {"vbroadcastsd_mem_b12_d64", "6242fd4819642408"},
      {"vbroadcastsd_mem_b13_d1016", "6242fd48196d7f"},
      {"vbroadcastsd_mem_b5_d-1024", "62e2fd48196d80"},
      {"vbroadcastsd_mem_b12_d1024", "6242fd4819a42400040000"},
      {"vbroadcastsd_mem_b12_d4", "6242fd4819a42404000000"},
      {"vextractf64x2_mem_b12_d16", "6243fd481944240102"},
      {"vextractf64x2_mem_b13_d2032", "6243fd48194d7f02"},
      {"vextractf64x2_mem_b4_d-2048", "62e3fd481944248002"},
      {"vextractf64x2_mem_b12_d2048", "6243fd481984240008000002"},
      {"vextractf64x2_mem_b12_d8", "6243fd481984240800000002"},
      {"vextractf64x4_mem_b12_d32", "6243fd481b44240101"},
      {"vextractf64x4_mem_b13_d4064", "6243fd481b4d7f01"},
      {"vextractf64x4_mem_b4_d-4096", "62e3fd481b44248001"},
      {"vextractf64x4_mem_b12_d4096", "6243fd481b84240010000001"},
      {"vextractf64x4_mem_b12_d16", "6243fd481b84241000000001"},
      {"vcvtsi2sd_w0_mem_d4", "62c177002a442401"},
      {"vcvtsi2sd_w0_mem_d508", "62c177002a44247f"},
      {"vcvtsi2sd_w0_mem_d-512", "62c177002a442480"},
      {"vcvtsi2sd_w0_mem_d512", "62c177002a842400020000"},
      {"vcvtsi2sd_w0_mem_d2", "62c177002a842402000000"},
      {"vcvtsi2sd_w1_mem_d8", "62c1f7002a442401"},
      {"vcvtsi2sd_w1_mem_d1016", "62c1f7002a44247f"},
      {"vfmadd231sd_mem_d64", "62c2f500b9442408"},
      {"vrndscalesd_mem_d64", "62c3f5000b44240808"},
      {"vucomisd_mem_d64", "62c1fd082e442408"},
      {"vcvttsd2si_w0_mem_d64", "62517f082c642408"},
      {"vcvttsd2si_w1_mem_d64", "6251ff082c642408"},
      {"vmovq_ld_mem_d64", "62c1fd086e442408"},
      {"vmovq_st_mem_d64", "62c1fd087e442408"},
      // FMA (reg)
      {"vfmadd231pd_16", "62e2ad40b8c6"},
      {"vfmsub213pd_31", "6222b548aafd"},
      {"vfnmadd231sd_16", "62e2ad00bdc6"},
      {"vfnmsub213sd_31", "6222b508affd"},
      // Broadcast & extract (reg)
      {"vbroadcastsd_16", "62e2fd4819c3"},
      {"vpbroadcastq_r_16_12", "62c2fd487cc4"},
      {"vextractf64x2_512_16_3", "6223fd4819e803"},
      {"vextractf64x2_256_31_1", "6213fd2819e701"},
      {"vextractf64x4_16_1", "6223fd481be801"},
      // Rounding, conversions, vmovq (reg)
      {"vrndscalepd_16_9", "62a3fd4809c709"},
      {"vrndscalesd_31_10", "6263cd080bfe0a"},
      {"vcvtsi2sd_w0_16_8", "62c17f002ac0"},
      {"vcvtsi2sd_w1_31_15", "624187002aff"},
      {"vcvttsd2si_w1_15_31", "6211ff082cff"},
      {"vmovq_xr_16_12", "62c1fd086ec4"},
      {"vmovq_rx_15_31", "6241fd087eff"},
      // Win64 vmovapd save/restore
      {"vmovapd_win64_st_6_d0", "62f1fd08293424"},
      {"vmovapd_win64_st_15_d2032", "6271fd08297c247f"},
      {"vmovapd_win64_st_15_d2048", "6271fd0829bc2400080000"},
      {"vmovapd_win64_ld_6_d128", "62f1fd0828742408"},
      {"vmovapd_win64_ld_12_d2032", "6271fd082864247f"},
  };

  size_t matched = 0;
  for (const Golden& g : kGolden) {
    const auto it = by_name.find(g.name);
    if (it == by_name.end()) {
      std::printf("FAIL: missing golden EVEX case %s\n", g.name);
      ++g_failures;
      continue;
    }
    if (it->second != g.hex) {
      std::printf("FAIL: golden EVEX mismatch %s: got=%s exp=%s\n", g.name,
                  it->second.c_str(), g.hex);
      ++g_failures;
      continue;
    }
    ++matched;
  }
  std::printf("test_veclift_avx512: %zu/%zu golden EVEX byte checks matched\n",
              matched, sizeof(kGolden) / sizeof(kGolden[0]));
}

}  // namespace

int main(int argc, char** argv) {
  std::string oracle_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--emit-oracle") == 0 && i + 1 < argc) {
      oracle_path = argv[++i];
    }
  }

  check_target_and_safety_gate();
  const std::vector<OracleCase> inst_cases = build_oracle_cases();
  check_golden_evex_bytes(inst_cases);
  std::vector<FuncCase> func_cases;
  check(check_compile_avx512(func_cases), "compile x64-avx512 kitchen sink");
  check_jit_blas_spills();

  std::printf(
      "test_veclift_avx512: emitted %zu EVEX oracle cases, %zu compiled "
      "functions\n",
      inst_cases.size(), func_cases.size());

  if (!oracle_path.empty()) {
    std::ofstream os(oracle_path);
    if (!os) {
      std::printf("FAIL: cannot open oracle output %s\n", oracle_path.c_str());
      return 1;
    }
    for (const OracleCase& c : inst_cases) {
      os << "INST\t" << c.name << "\t" << to_hex(c.bytes) << "\t" << c.gas
         << "\n";
    }
    for (const FuncCase& f : func_cases) {
      os << "FUNC\t" << f.name << "\t" << to_hex(f.bytes) << "\t";
      for (size_t i = 0; i < f.known_lits.size(); ++i) {
        if (i) os << ",";
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx",
                      (unsigned long long)f.known_lits[i]);
        os << buf;
      }
      os << "\n";
    }
    os.close();
  }

  if (g_failures == 0) {
    std::printf("test_veclift_avx512: PASS\n");
    return 0;
  }
  std::printf("test_veclift_avx512: %d FAILURE(S)\n", g_failures);
  return 1;
}
