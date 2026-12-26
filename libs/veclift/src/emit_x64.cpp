// x86-64 emitter: lowers allocated veclift IR to SSE2, SSE4.1 (W = 2,
// legacy two-operand encodings), AVX2 + FMA3 (W = 4, VEX encodings), or
// AVX-512F/DQ/VL + FMA3 (W = 8, EVEX encodings, zmm0-zmm31), under the SysV
// or Win64 calling convention.
//
// Frame: push rbp; mov rbp, rsp; push callee-saved GPRs; sub rsp, S;
// save xmm6-15 (Win64) with movaps. rsp stays fixed in the body, so the
// epilogue is add rsp, S; pops; ret, which is the epilogue shape that the
// Win64 unwinder recognizes. The unwind info declares no frame register:
// rbp is an ordinary pushed register to the unwinder, and the saved xmm
// offsets are relative to the body's rsp. Frames above one page are
// probed page by page before rsp moves past them.
#include "backend.hpp"
#include "veclift/semantics.hpp"
#include "x64_enc.hpp"

namespace veclift {
namespace {

using namespace x64;  // NOLINT: the encoder's names do not clash here

// Win64 unwind operation codes.
enum : uint8_t {
  UWOP_PUSH_NONVOL = 0,
  UWOP_ALLOC_LARGE = 1,
  UWOP_ALLOC_SMALL = 2,
  UWOP_SAVE_XMM128 = 8,
  UWOP_SAVE_XMM128_FAR = 9
};

CC int_cc(Cond c) {
  switch (c) {
    case Cond::Eq:
      return CC_E;
    case Cond::Ne:
      return CC_NE;
    case Cond::Lt:
      return CC_L;
    case Cond::Le:
      return CC_LE;
    case Cond::Gt:
      return CC_G;
    case Cond::Ge:
      return CC_GE;
    case Cond::Ult:
      return CC_B;
    case Cond::Ule:
      return CC_BE;
    case Cond::Ugt:
      return CC_A;
    default:
      return CC_AE;  // Uge
  }
}

class X64Emitter final : public Emitter {
 public:
  X64Emitter(const Target& t, const RegInfo& ri) : Emitter(t, ri) {
    as_.vex = t.vex;
    as_.evex = t.avx512;
    wide_ = ri.vbytes >= 32;
  }

  void prologue(int32_t outgoing) override;
  void epilogue() override;

  void load_imm(int r, uint64_t v) override { as_.mov_ri(r, v); }
  int label() override { return as_.label(); }
  void bind(int l) override { as_.bind(l); }
  void align(int bytes) override { as_.align(bytes); }
  void jump(int l) override { as_.jmp(l); }
  void branch(uint32_t v, bool nz, int l) override {
    const int r = G(v, 0);
    as_.test_rr(false, r, r);
    as_.jcc(nz ? CC_NE : CC_E, l);
  }
  // The ucomisd of F64 Cmp `in`, as the Cmp lowering: a < b as b > a.
  void f64_compare(const Inst& in) {
    const Cond c = (Cond)in.aux;
    const int a = F(in.a, 0), b = F(in.b, 1);
    const bool swap = c == Cond::Lt || c == Cond::Le;
    as_.sse(P_66, M_0F, 0x2E, swap ? b : a, -1, swap ? a : b, nullptr);
  }
  // After f64_compare: jumps to l when Cmp `c` is t. ucomisd sets ZF, PF
  // and CF when unordered, so Eq is ZF and not PF, and Ne is not ZF or PF:
  // two jumps.
  void f64_jump(Cond c, bool t, int l) {
    if (c == Cond::Eq || c == Cond::Ne) {
      if ((c == Cond::Eq) == t) {
        const int skip = as_.label();
        as_.jcc(CC_P, skip);
        as_.jcc(CC_E, l);
        as_.bind(skip);
      } else {
        as_.jcc(CC_NE, l);
        as_.jcc(CC_P, l);
      }
      return;
    }
    const CC cc = f64_cc(c);
    // Inverting the low bit negates the condition code.
    as_.jcc(t ? cc : (CC)(cc ^ 1u), l);
  }
  // The one condition code of f64 Cmp `c` after f64_compare (not Eq/Ne).
  static CC f64_cc(Cond c) {
    return c == Cond::Lt || c == Cond::Gt   ? CC_A
           : c == Cond::Le || c == Cond::Ge ? CC_AE
           : c == Cond::Ord                 ? CC_NP
                                            : CC_P;
  }
  // Sets the flags as scalar Cmp `in`. Moves, loads and constants (mov,
  // not xor) leave them as they are, so the operands of the instruction
  // that reads them may be loaded after.
  void cmp_flags(const Inst& in) {
    if (I(in.a).type == Type::F64)
      f64_compare(in);
    else
      int_cmp(in);
  }
  // After cmp_flags(in): jumps to l when Cmp `in` is t.
  void cmp_jump(const Inst& in, bool t, int l) {
    if (I(in.a).type == Type::F64) return f64_jump((Cond)in.aux, t, l);
    const CC cc = int_cc((Cond)in.aux);
    as_.jcc(t ? cc : (CC)(cc ^ 1u), l);
  }
  void branch_cmp(uint32_t id, bool t, int l) override {
    cmp_flags(I(id));
    cmp_jump(I(id), t, l);
  }
  void call(const void* f) override {
    // The callee may use legacy SSE encodings: clear the upper halves.
    if (t_.vex) as_.vzeroupper();
    as_.mov_ri(RAX, (uint64_t)(uintptr_t)f);
    as_.call_r(RAX);
  }
  bool finish(Code& out, std::string* err) override {
    if (!as_.finish()) {
      if (err) *err = "x64: " + as_.err;
      return false;
    }
    out.bytes = as_.b;
    out.frame_bytes = frame_;
    out.unwind = unwind_;
    return true;
  }
  void inst(uint32_t id) override;

 protected:
  size_t code_pos() const override { return as_.pos(); }
  size_t last_bind() const override { return as_.last_bind; }
  void emit_fail(const char* msg) override { as_.fail(msg); }
  void emit_imm(int r, uint32_t v, int cls) override {
    const Inst& in = I(v);
    switch (remat_inst(*fn_, in, ri_)) {
      case Remat::Alloca:
        return as_.lea(r, mem(RSP, al_->alloca_off[v]));
      case Remat::Splat: {
        // A literal of W copies; xorpd for zero. Neither touches the flags.
        const uint64_t bits = fn_->const_bits(in.a);
        if (bits == 0) return as_.sse(P_66, M_0F, 0x57, r, r, r, nullptr);
        return as_.movupd_load(r, as_.lit(as_.splat_literal(bits)), wide_);
      }
      case Remat::Add: {
        // lea, not add: flags may be live here. An i32 takes the 64-bit
        // sum, whose low half is the i32 sum.
        int64_t k = 0;
        imm_b(*fn_, in, ri_, &k);
        // base in its register, else loaded or built in r (a folded
        // address Add's base may be in a slot).
        int base = r;
        if (L(in.a).kind == Loc::Reg)
          base = L(in.a).reg;
        else
          move(Loc::r(r), L(in.a), 0, vb(in.a));
        return as_.lea(r, mem(base, (int32_t)k));
      }
      default:
        break;
    }
    const uint64_t bits = fn_->const_bits(v);
    if (cls)
      fconst(r, bits);
    else  // mov, not xor: flags may be live here
      as_.mov_ri(r, in.type == Type::I32 ? (uint32_t)bits : bits);
  }
  void emit_reg_move(int d, int s, int cls, int bytes) override {
    if (cls)
      as_.movapd(d, s, wide_);
    else
      as_.mov_rr(bytes == 8, d, s);  // a 32-bit mov zero-extends
  }
  void emit_mem_move(bool load, int r, Loc slot, int cls, int bytes) override {
    const Mem m = M(slot);
    if (cls == 0) {
      if (load)
        as_.load(bytes == 8, r, m);
      else
        as_.store(bytes == 8, m, r);
    } else if (bytes == 8) {
      if (load)
        as_.movsd_load(r, m);
      else
        as_.movsd_store(m, r);
    } else {
      if (load)
        as_.movupd_load(r, m, bytes >= 32);
      else
        as_.movupd_store(m, r, bytes >= 32);
    }
  }

 private:
  struct Save {
    int reg;
    int32_t off;
  };
  struct UCode {
    uint8_t at, op, info;
    std::vector<uint16_t> slots;
  };
  Asm as_;
  bool wide_ = false;
  std::vector<int> gsaves_;
  std::vector<Save> xsaves_;
  int32_t frame_ = 0;  // bytes subtracted from rsp after the pushes
  std::vector<UCode> ucodes_;
  std::vector<uint8_t> unwind_;

  // Whether vector ops on type t use 256-bit registers.
  bool L256(Type t) const { return is_vector(t) && wide_; }
  static Mem M(const Loc& l) {
    return mem(l.kind == Loc::Fp ? RBP : RSP, l.off);
  }

  // Builds f64 constant bits in register d.
  void fconst(int d, uint64_t bits) {
    if (bits == 0)
      as_.sse(P_66, M_0F, 0x57, d, d, d, nullptr);  // xorpd
    else
      as_.movsd_load(d, as_.lit(as_.splat_literal(bits)));
  }
  // An address operand that is built where it is used (Loc::Imm), as a
  // register (or sp) plus a displacement: an Add of an immediate to a
  // register (regalloc: that register holds its value all along) or an
  // alloca, down the chain. Stops at anything else, which G() loads. The
  // sum stays far inside int64_t: each step adds less than 2^31 in size.
  struct Folded {
    uint32_t v;    // the value left to load (kNone: reg is sp)
    int64_t disp;  // added to it
  };
  Folded fold_addr(uint32_t v, bool allow_sp) const {
    int64_t disp = 0;
    for (int n = 0; n < 64 && L(v).kind == Loc::Imm; ++n) {
      const Inst& in = I(v);
      const Remat r = remat_inst(*fn_, in, ri_);
      if (r == Remat::Add && in.type == Type::I64) {
        int64_t k = 0;
        imm_b(*fn_, in, ri_, &k);
        disp += k;
        v = in.a;
      } else if (r == Remat::Alloca && allow_sp) {
        return {kNone, disp + al_->alloca_off[v]};
      } else {
        break;
      }
    }
    return {v, disp};
  }
  // The memory operand of Load/Store `in`: [base + disp] or [base + index
  // << scale], with the Adds and allocas of fold_addr folded into base,
  // index and displacement when the displacement still fits in 32 bits.
  // The base may be sp (an alloca; sp is never an index); rbp and r13 as
  // a base, and rsp and r12, have their own encodings (x64::Asm).
  Mem address(const Inst& in) {
    const bool idx = (in.aux2 & kMemIndexed) != 0;
    const Folded b = fold_addr(in.a, true);
    const Folded x = idx ? fold_addr(in.b, false) : Folded{kNone, 0};
    const int64_t disp = (idx ? 0 : (int64_t)(int32_t)in.b) + b.disp +
                         x.disp * ((int64_t)1 << in.aux);
    if (disp >= INT32_MIN && disp <= INT32_MAX) {
      const int base = b.v == kNone ? RSP : G(b.v, 0);
      return idx ? mem_idx(base, G(x.v, 1), in.aux, (int32_t)disp)
                 : mem(base, (int32_t)disp);
    }
    const int base = G(in.a, 0);
    return idx ? mem_idx(base, G(in.b, 1), in.aux) : mem(base, (int32_t)in.b);
  }
  // Copies value v into GP register r.
  void gload(int r, uint32_t v) {
    if (L(v).kind == Loc::Reg)
      as_.mov_rr(true, r, L(v).reg);
    else
      move(Loc::r(r), L(v), 0, vb(v));
  }
  // Sets the flags as cmp of the integer operands a and b.
  void int_cmp(const Inst& in) {
    const bool w = I(in.a).type == Type::I64;
    int64_t k;
    if (imm_b(*fn_, in, ri_, &k))
      as_.alu_ri(CMP, w, G(in.a, 0), (int32_t)k);
    else
      as_.alu_rr(CMP, w, G(in.a, 0), G(in.b, 1));
  }
  void setcc(CC cc, int d) {
    as_.setcc(cc, d);
    as_.movzx8(d, d);
  }
  // d = a op b for an SSE-family op (map 0F unless given). Legacy
  // encodings are two-operand; scratch 2 holds a when d aliases b.
  void bin(int pp, uint8_t op, int d, int a, int b, bool l, bool commutative,
           int map = M_0F, int imm = -1) {
    if (t_.vex) return as_.sse(pp, map, op, d, a, b, nullptr, l, false, imm);
    if (d == b && d != a) {
      if (commutative)
        return as_.sse(pp, map, op, d, -1, a, nullptr, false, false, imm);
      const int s = scratch(1, 2);
      as_.movapd(s, a);
      as_.sse(pp, map, op, s, -1, b, nullptr, false, false, imm);
      as_.movapd(d, s);
      return;
    }
    as_.movapd(d, a);
    as_.sse(pp, map, op, d, -1, b, nullptr, false, false, imm);
  }
  // d = a op [literal] (bitwise ops with a constant mask).
  void bin_lit(uint8_t op, int d, int a, uint64_t bits, bool l) {
    const Mem m = as_.lit(as_.splat_literal(bits));
    if (t_.vex) return as_.sse(P_66, M_0F, op, d, a, 0, &m, l);
    as_.movapd(d, a);
    as_.sse(P_66, M_0F, op, d, -1, 0, &m);
  }
  void round(int d, int a, int imm, bool l) {
    if (t_.avx512) {
      if (l) {
        as_.evexop(P_66, M_0F3A, true, 2, 0x09, d, 0, a, nullptr, 1);
      } else {
        as_.evexop(P_66, M_0F3A, true, 0, 0x0B, d, a, a, nullptr, 1);
      }
      as_.b8((uint8_t)imm);
      return;
    }
    as_.sse(P_66, M_0F3A, 0x09, d, -1, a, nullptr, l, false, imm);
  }
  void round_away(int d, int a, bool l);
  void int_binop(uint32_t id, const Inst& in);
  void unwind_code(uint8_t op, uint8_t info, std::vector<uint16_t> slots = {}) {
    ucodes_.push_back({(uint8_t)as_.pos(), op, info, std::move(slots)});
    if (as_.pos() > 255) as_.fail("prologue longer than 255 bytes");
  }
};

void X64Emitter::prologue(int32_t outgoing) {
  if (t_.lanes != (t_.avx512 ? 8 : t_.vex ? 4 : 2))
    as_.fail("x64: lane count does not match the tier");
  for (int r = 0; r < 16; ++r)
    if ((al_->used[0] >> r & 1u) && (ri_.callee_saved[0] >> r & 1u))
      gsaves_.push_back(r);
  int32_t off = (outgoing + al_->frame_bytes + 15) / 16 * 16;
  for (int r = 0; r < 16; ++r)
    if ((al_->used[1] >> r & 1u) && (ri_.callee_saved[1] >> r & 1u)) {
      xsaves_.push_back({r, off});
      off += 16;
    }
  // Entry rsp is 8 mod 16; after push rbp and k pushes it is 8k mod 16.
  const int k = (int)gsaves_.size();
  frame_ = off + (k & 1 ? 8 : 0);
  const bool win = t_.abi == Abi::Win64;
  const bool probe = frame_ >= 4096;
  if (probe && win) {
    // __chkstk's walk: touch each page below rsp, top down, before any
    // stack pointer change (no unwind codes needed yet).
    const int32_t total = 8 + 8 * k + frame_;
    as_.lea(R11, mem(RSP, -total));
    as_.mov_rr(true, RAX, RSP);
    const int top = as_.label();
    as_.bind(top);
    as_.alu_ri(SUB, true, RAX, 4096);
    as_.test_m32(mem(RAX, 0), RAX);
    as_.alu_rr(CMP, true, RAX, R11);
    as_.jcc(CC_A, top);
  }
  as_.push(RBP);
  unwind_code(UWOP_PUSH_NONVOL, RBP);
  as_.mov_rr(true, RBP, RSP);
  for (int r : gsaves_) {
    as_.push(r);
    unwind_code(UWOP_PUSH_NONVOL, (uint8_t)r);
  }
  if (probe && !win) {
    // Move rsp down one page at a time, touching each page.
    as_.lea(R11, mem(RSP, -frame_));
    const int top = as_.label();
    as_.bind(top);
    as_.alu_ri(SUB, true, RSP, 4096);
    as_.test_m32(mem(RSP, 0), RAX);
    as_.alu_rr(CMP, true, RSP, R11);
    as_.jcc(CC_A, top);
    as_.mov_rr(true, RSP, R11);
  } else if (frame_ > 0) {
    as_.alu_ri(SUB, true, RSP, frame_);
  }
  if (frame_ > 0) {
    if (frame_ <= 128)
      unwind_code(UWOP_ALLOC_SMALL, (uint8_t)((frame_ - 8) / 8));
    else if (frame_ <= 512 * 1024 - 8)
      unwind_code(UWOP_ALLOC_LARGE, 0, {(uint16_t)(frame_ / 8)});
    else
      unwind_code(UWOP_ALLOC_LARGE, 1,
                  {(uint16_t)frame_, (uint16_t)((uint32_t)frame_ >> 16)});
  }
  for (const Save& s : xsaves_) {
    const Mem m = mem(RSP, s.off);
    if (t_.avx512)
      as_.evexop(P_66, M_0F, true, 0, 0x29, s.reg, 0, 0, &m, 0, 0, false,
                 16);  // vmovapd [rsp+off], xmm (16-byte aligned)
    else
      as_.sse(P_NONE, M_0F, 0x29, s.reg, -1, 0, &m);  // movaps [rsp+off], xmm
    if (s.off / 16 <= 0xFFFF)
      unwind_code(UWOP_SAVE_XMM128, (uint8_t)s.reg, {(uint16_t)(s.off / 16)});
    else
      unwind_code(UWOP_SAVE_XMM128_FAR, (uint8_t)s.reg,
                  {(uint16_t)s.off, (uint16_t)((uint32_t)s.off >> 16)});
  }
  if (!win) return;
  // UNWIND_INFO: version 1, no flags, prologue size, code count, no frame
  // register; codes in reverse prologue order, padded to an even count.
  std::vector<uint16_t> codes;
  for (size_t i = ucodes_.size(); i-- > 0;) {
    const UCode& u = ucodes_[i];
    codes.push_back((uint16_t)(u.at | (u.op | u.info << 4) << 8));
    for (uint16_t s : u.slots) codes.push_back(s);
  }
  if (codes.size() > 255) as_.fail("too many unwind codes");
  unwind_.push_back(1);
  unwind_.push_back((uint8_t)as_.pos());
  unwind_.push_back((uint8_t)codes.size());
  unwind_.push_back(0);
  if (codes.size() & 1) codes.push_back(0);
  for (uint16_t c : codes) {
    unwind_.push_back((uint8_t)c);
    unwind_.push_back((uint8_t)(c >> 8));
  }
}

void X64Emitter::epilogue() {
  for (const Save& s : xsaves_) {
    const Mem m = mem(RSP, s.off);
    if (t_.avx512)
      as_.evexop(P_66, M_0F, true, 0, 0x28, s.reg, 0, 0, &m, 0, 0, false,
                 16);  // vmovapd xmm, [rsp+off]
    else
      as_.sse(P_NONE, M_0F, 0x28, s.reg, -1, 0, &m);  // movaps xmm, [rsp+off]
  }
  if (t_.vex) as_.vzeroupper();  // the result is in xmm0 or rax
  if (frame_ > 0) as_.alu_ri(ADD, true, RSP, frame_);
  for (size_t i = gsaves_.size(); i-- > 0;) as_.pop(gsaves_[i]);
  as_.pop(RBP);
  as_.ret();
}

// round half away from zero: t = trunc(a); r = t + copysign(1, a) when
// |a - t| >= 0.5. a - t is exact. Computed as r = t - y with y = +0 or
// -copysign(1, a - t), because t - (+0) keeps t's sign even for t = -0.
void X64Emitter::round_away(int d, int a, bool l) {
  const int t = scratch(1, 1), y = scratch(1, 2);
  round(t, a, 11, l);
  bin(P_66, 0x5C, y, a, t, l, false);  // y = a - t (a is dead after this)
  {
    const Mem sign = as_.lit(as_.splat_literal(0x8000000000000000ull));
    if (t_.vex)
      as_.sse(P_66, M_0F, 0x55, d, y, 0, &sign, l);  // d = ~y & sign
    else {
      as_.movapd(d, y);
      as_.sse(P_66, M_0F, 0x55, d, -1, 0, &sign);
    }
  }
  bin_lit(0x56, d, d, 0x3FF0000000000000ull, l);  // d = copysign(1, -(a - t))
  bin_lit(0x54, y, y, 0x7FFFFFFFFFFFFFFFull, l);  // y = |a - t|
  {
    const Mem half = as_.lit(as_.splat_literal(0x3FE0000000000000ull));
    if (t_.avx512) {
      as_.evexop(P_66, M_0F, true, l ? 2 : 0, 0xC2, 1, y, 0, &half, 1, 0, false,
                 l ? 64 : 16);
      as_.b8(5);  // !(y < 0.5)
      as_.vpmovm2q(y, 1);
    } else if (t_.vex)
      as_.sse(P_66, M_0F, 0xC2, y, y, 0, &half, l, false, 5);  // !(y < 0.5)
    else
      as_.sse(P_66, M_0F, 0xC2, y, -1, 0, &half, false, false, 5);
  }
  bin(P_66, 0x54, d, d, y, l, true);   // d = mask & d
  bin(P_66, 0x5C, d, t, d, l, false);  // d = t - d
}

void X64Emitter::int_binop(uint32_t id, const Inst& in) {
  const bool w = in.type == Type::I64;
  switch (in.op) {
    case Op::Div: {
      // x / 0 = 0 and MIN / -1 = MIN (= -MIN); idiv traps on both.
      gload(RCX, in.b);
      gload(RAX, in.a);
      const int lz = as_.label(), ldo = as_.label(), ldone = as_.label();
      as_.test_rr(w, RCX, RCX);
      as_.jcc(CC_E, lz);
      as_.alu_ri(CMP, w, RCX, -1);
      as_.jcc(CC_NE, ldo);
      as_.neg(w, RAX);
      as_.jmp(ldone);
      as_.bind(ldo);
      as_.cqo(w);
      as_.idiv(w, RCX);
      as_.jmp(ldone);
      as_.bind(lz);
      as_.alu_rr(XOR, false, RAX, RAX);
      as_.bind(ldone);
      const int d = D(id, 0);
      as_.mov_rr(true, d, RAX);
      return W(id, d);
    }
    case Op::Shl:
    case Op::Lshr:
    case Op::Ashr: {
      const int ext = in.op == Op::Shl ? 4 : in.op == Op::Lshr ? 5 : 7;
      int64_t k;
      if (imm_b(*fn_, in, ri_, &k)) {
        const int d = D(id, 0);
        gload(d, in.a);
        as_.shift_ri(ext, w, d, (uint8_t)k);
        return W(id, d);
      }
      gload(RCX, in.b);  // first: d may alias b
      const int d = D(id, 0);
      gload(d, in.a);
      as_.shift_cl(ext, w, d);
      return W(id, d);
    }
    default:
      break;
  }
  int64_t k;
  if ((in.op == Op::Add || in.op == Op::Sub) && imm_b(*fn_, in, ri_, &k)) {
    const int d = D(id, 0);
    gload(d, in.a);
    as_.alu_ri(in.op == Op::Add ? ADD : SUB, w, d, (int32_t)k);
    return W(id, d);
  }
  const int b = G(in.b, 1), d = D(id, 0);
  const int ra = L(in.a).kind == Loc::Reg ? L(in.a).reg : -1;
  auto op = [&](int dd, int src) {
    switch (in.op) {
      case Op::Add:
        as_.alu_rr(ADD, w, dd, src);
        break;
      case Op::Sub:
        as_.alu_rr(SUB, w, dd, src);
        break;
      case Op::Mul:
        as_.imul(w, dd, src);
        break;
      case Op::And:
        as_.alu_rr(AND, w, dd, src);
        break;
      case Op::Or:
        as_.alu_rr(OR, w, dd, src);
        break;
      default:
        as_.alu_rr(XOR, w, dd, src);
        break;
    }
  };
  if (d == b && ra != d) {
    if (in.op != Op::Sub) {
      op(d, G(in.a, 0));
    } else {
      gload(RAX, in.a);
      op(RAX, b);
      as_.mov_rr(true, d, RAX);
    }
  } else {
    gload(d, in.a);
    op(d, b);
  }
  W(id, d);
}

void X64Emitter::inst(uint32_t id) {
  const Inst& in = I(id);
  const Type t = in.type;
  const bool l = L256(t);
  switch (in.op) {
    case Op::ConstI32:
    case Op::ConstI64: {
      const int d = D(id, 0);
      const uint64_t v = fn_->const_bits(id);
      if (v == 0)
        as_.alu_rr(XOR, false, d, d);
      else
        as_.mov_ri(d, t == Type::I32 ? (uint32_t)v : v);
      return W(id, d);
    }
    case Op::ConstF64: {
      const int d = D(id, 1);
      fconst(d, fn_->const_bits(id));
      return W(id, d);
    }
    case Op::Add:
    case Op::Sub:
    case Op::Mul:
    case Op::Div:
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::Shl:
    case Op::Lshr:
    case Op::Ashr: {
      if (t == Type::I32 || t == Type::I64) return int_binop(id, in);
      if ((in.op == Op::Shl || in.op == Op::Lshr)) {  // i64v, constant count
        const int a = F(in.a, 0), d = D(id, 1);
        const int s = (int)(fn_->const_bits(in.b) & 63),
                  ext = in.op == Op::Shl ? 6 : 2;
        if (t_.vex) {
          as_.sse(P_66, M_0F, 0x73, ext, d, a, nullptr, l, false, s);
        } else {
          as_.movapd(d, a);
          as_.sse(P_66, M_0F, 0x73, ext, -1, d, nullptr, false, false, s);
        }
        return W(id, d);
      }
      const int a = F(in.a, 0), b = F(in.b, 1), d = D(id, 1);
      const int pp = t == Type::F64 ? P_F2 : P_66;
      uint8_t op = 0;
      bool comm = true;
      switch (in.op) {
        case Op::Add:
          op = t == Type::I64V ? 0xD4 : 0x58;
          break;
        case Op::Sub:
          op = t == Type::I64V ? 0xFB : 0x5C, comm = false;
          break;
        case Op::Mul:
          op = 0x59;
          break;
        case Op::Div:
          op = 0x5E, comm = false;
          break;
        case Op::And:
          op = 0x54;
          break;
        case Op::Or:
          op = 0x56;
          break;
        default:
          op = 0x57;
          break;
      }
      bin(pp, op, d, a, b, l, comm);
      return W(id, d);
    }
    case Op::Neg:
      if (t == Type::I32 || t == Type::I64) {
        const int d = D(id, 0);
        gload(d, in.a);
        as_.neg(t == Type::I64, d);
        return W(id, d);
      }
      [[fallthrough]];
    case Op::Abs: {
      const int a = F(in.a, 0), d = D(id, 1);
      if (in.op == Op::Neg)
        bin_lit(0x57, d, a, 0x8000000000000000ull, l);
      else
        bin_lit(0x54, d, a, 0x7FFFFFFFFFFFFFFFull, l);
      return W(id, d);
    }
    case Op::Sqrt: {
      const int a = F(in.a, 0), d = D(id, 1);
      if (t == Type::F64)
        as_.sse(P_F2, M_0F, 0x51, d, a, a, nullptr);
      else
        as_.sse(P_66, M_0F, 0x51, d, -1, a, nullptr, l);
      return W(id, d);
    }
    case Op::Floor:
    case Op::Ceil:
    case Op::Trunc:
    case Op::RoundEven:
    case Op::Round: {
      if (!t_.has_round)
        return as_.fail("x64: rounding needs SSE4.1 (not legalized)");
      const int a = F(in.a, 0), d = D(id, 1);
      // Bit 3 suppresses the inexact exception.
      if (in.op == Op::Round)
        round_away(d, a, l);
      else
        round(d, a,
              in.op == Op::Floor   ? 9
              : in.op == Op::Ceil  ? 10
              : in.op == Op::Trunc ? 11
                                   : 8,
              l);
      return W(id, d);
    }
    case Op::Fma: {
      if (!t_.has_fma) return as_.fail("x64: fma needs FMA3 (not legalized)");
      const int a = F(in.a, 0), b = F(in.b, 1), c = F(in.c, 2), d = D(id, 1);
      // vfmadd/vfmsub/vfnmadd/vfnmsub: 231 is d = vvvv*rm + d and 213 is
      // d = vvvv*d + rm; sd forms are the pd opcode + 1.
      const int k = in.aux, sd = t == Type::F64 ? 1 : 0;
      const uint8_t op231 = (uint8_t)(0xB8 + 2 * k + sd),
                    op213 = (uint8_t)(0xA8 + 2 * k + sd);
      if (d == c)
        as_.sse(P_66, M_0F38, op231, d, a, b, nullptr, l, true);
      else if (d == a)
        as_.sse(P_66, M_0F38, op213, d, b, c, nullptr, l, true);
      else if (d == b)
        as_.sse(P_66, M_0F38, op213, d, a, c, nullptr, l, true);
      else {
        as_.movapd(d, c, l);
        as_.sse(P_66, M_0F38, op231, d, a, b, nullptr, l, true);
      }
      return W(id, d);
    }
    case Op::Cmp: {
      const Type st = I(in.a).type;
      const Cond c = (Cond)in.aux;
      if (st == Type::I32 || st == Type::I64) {
        int_cmp(in);
        const int d = D(id, 0);
        setcc(int_cc(c), d);
        return W(id, d);
      }
      if (st == Type::F64) {
        // ucomisd: unordered sets ZF, PF and CF. a < b is b > a (CF = ZF
        // = 0), which is false when unordered.
        const int a = F(in.a, 0), b = F(in.b, 1), d = D(id, 0);
        const bool swap = c == Cond::Lt || c == Cond::Le;
        as_.sse(P_66, M_0F, 0x2E, swap ? b : a, -1, swap ? a : b, nullptr);
        switch (c) {
          case Cond::Eq:
            as_.setcc(CC_NP, RCX);
            as_.setcc(CC_E, d);
            as_.alu_rr(AND, false, d, RCX);
            as_.movzx8(d, d);
            break;
          case Cond::Ne:
            as_.setcc(CC_P, RCX);
            as_.setcc(CC_NE, d);
            as_.alu_rr(OR, false, d, RCX);
            as_.movzx8(d, d);
            break;
          case Cond::Lt:
          case Cond::Gt:
            setcc(CC_A, d);
            break;
          case Cond::Le:
          case Cond::Ge:
            setcc(CC_AE, d);
            break;
          case Cond::Ord:
            setcc(CC_NP, d);
            break;
          default:
            setcc(CC_P, d);
            break;  // Uno
        }
        return W(id, d);
      }
      // cmppd predicates: 0 eq, 1 lt, 2 le, 3 unord, 4 neq (true when
      // unordered), 7 ord. a > b is b < a.
      const int a = F(in.a, 0), b = F(in.b, 1), d = D(id, 1);
      int pred = 0;
      bool swap = false, comm = true;
      switch (c) {
        case Cond::Eq:
          pred = 0;
          break;
        case Cond::Ne:
          pred = 4;
          break;
        case Cond::Lt:
          pred = 1, comm = false;
          break;
        case Cond::Le:
          pred = 2, comm = false;
          break;
        case Cond::Gt:
          pred = 1, swap = true, comm = false;
          break;
        case Cond::Ge:
          pred = 2, swap = true, comm = false;
          break;
        case Cond::Ord:
          pred = 7;
          break;
        default:
          pred = 3;
          break;
      }
      if (t_.avx512) {
        as_.evexop(P_66, M_0F, true, L256(st) ? 2 : 0, 0xC2, 1, swap ? b : a,
                   swap ? a : b, nullptr, 1);
        as_.b8((uint8_t)pred);
        as_.vpmovm2q(d, 1);
      } else {
        bin(P_66, 0xC2, d, swap ? b : a, swap ? a : b, L256(st), comm, M_0F,
            pred);
      }
      return W(id, d);
    }
    case Op::Select: {
      if (fused_cmp(in.a)) {
        // The compare, then a cmov or the branch that the Select makes
        // anyway, on its flags. The compare reads its operands before the
        // Select writes d.
        const Inst& ci = I(in.a);
        cmp_flags(ci);
        if (t == Type::I32 || t == Type::I64) {
          const CC cc = I(ci.a).type == Type::F64 ? f64_cc((Cond)ci.aux)
                                                  : int_cc((Cond)ci.aux);
          const int a = G(in.b, 1), b = G(in.c, 2), d = D(id, 0);
          if (d == a) {
            as_.cmov((CC)(cc ^ 1u), true, d, b);
          } else {
            if (d != b) as_.mov_rr(true, d, b);  // flags survive mov
            as_.cmov(cc, true, d, a);
          }
          return W(id, d);
        }
        const int a = F(in.b, 1), b = F(in.c, 2), d = D(id, 1);
        const int skip = as_.label();
        if (d == a) {
          cmp_jump(ci, true, skip);
          as_.movapd(d, b, wide_);
        } else {
          if (d != b) as_.movapd(d, b, wide_);
          cmp_jump(ci, false, skip);
          as_.movapd(d, a, wide_);
        }
        as_.bind(skip);
        return W(id, d);
      }
      const int cnd = G(in.a, 0);
      if (t == Type::I32 || t == Type::I64) {
        const int a = G(in.b, 1), b = G(in.c, 2), d = D(id, 0);
        as_.test_rr(false, cnd, cnd);
        if (d == a) {
          as_.cmov(CC_E, true, d, b);
        } else {
          as_.mov_rr(true, d, b);  // flags survive mov
          as_.cmov(CC_NE, true, d, a);
        }
        return W(id, d);
      }
      const int a = F(in.b, 1), b = F(in.c, 2), d = D(id, 1);
      const int skip = as_.label();
      as_.test_rr(false, cnd, cnd);
      if (d == a) {
        as_.jcc(CC_NE, skip);
        as_.movapd(d, b, wide_);
      } else if (d == b) {
        as_.jcc(CC_E, skip);
        as_.movapd(d, a, wide_);
      } else {
        as_.movapd(d, b, wide_);
        as_.jcc(CC_E, skip);
        as_.movapd(d, a, wide_);
      }
      as_.bind(skip);
      return W(id, d);
    }
    case Op::Vgather: {
      const int base = G(in.a, t_.avx512 ? 1 : 0);
      int idx = F(in.b, 1);
      const int dst = D(id, 1);
      const int32_t disp = (int32_t)in.c;
      if (t_.avx512) {
        if (dst == idx) {
          const int tmp = scratch(1, 1);
          as_.movapd(tmp, idx, true);
          idx = tmp;
        }
        as_.mov_ri(RAX, 0xFF);
        as_.kmovw_kr(1, RAX);
        const Mem m = mem_idx(base, idx, in.aux, disp);
        as_.evexop(P_66, M_0F38, true, 2, t == Type::F64V ? 0x93 : 0x91, dst, 0,
                   0, &m, 0, 1, false, 8, /*vsib=*/true);
        return W(id, dst);
      }
      if (t_.avx2) {
        if (dst == idx) {
          const int tmp = scratch(1, 1);
          as_.movapd(tmp, idx, true);
          idx = tmp;
        }
        const int mask = scratch(1, 2);
        as_.vexop(P_66, M_0F, false, true, 0x76, mask, mask, mask, nullptr,
                  0);  // vpcmpeqd all-ones mask
        const Mem m = mem_idx(base, idx, in.aux, disp);
        as_.vexop(P_66, M_0F38, true, true, t == Type::F64V ? 0x93 : 0x91, dst,
                  mask, 0, &m, 0);
        return W(id, dst);
      }
      if (dst == idx) {
        const int tmp = scratch(1, 1);
        as_.movapd(tmp, idx, false);
        idx = tmp;
      }
      const int gtmp = scratch(0, 1);
      const int ftmp = scratch(1, 2);
      for (int l = 0; l < t_.lanes; ++l) {
        as_.movapd(ftmp, idx, false);
        if (l != 0)
          as_.sse(P_66, M_0F, 0x15, ftmp, t_.vex ? ftmp : -1, ftmp, nullptr);
        as_.movq_rx(gtmp, ftmp);
        const Mem m = mem_idx(base, gtmp, in.aux, disp);
        if (t == Type::F64V) {
          as_.movsd_load(ftmp, m);
        } else {
          as_.load(true, gtmp, m);
          as_.movq_xr(ftmp, gtmp);
        }
        if (l == 0)
          as_.movapd(dst, ftmp, false);
        else
          as_.sse(P_66, M_0F, 0x14, dst, t_.vex ? dst : -1, ftmp, nullptr);
      }
      return W(id, dst);
    }
    case Op::Vselect: {
      const int m = F(in.a, 0), a = F(in.b, 1), b = F(in.c, 2);
      if (t_.avx512) {
        const int d = D(id, 1);
        as_.vpmovq2m(1, m);
        as_.vblendmpd(d, 1, b, a);  // d = k1 ? a : b
        return W(id, d);
      }
      if (t_.vex) {  // vblendvpd: lanes of rm where the mask's sign bit is set
        const int d = D(id, 1);
        as_.sse(P_66, M_0F3A, 0x4B, d, b, a, nullptr, l, false, m << 4);
        return W(id, d);
      }
      // d = b ^ ((a ^ b) & m). A spilled result is built in scratch 1
      // (free, or a's copy). When d aliases m or b, the scratch register
      // of that operand is free (it is in a register).
      const int d = L(id).kind == Loc::Reg ? L(id).reg : scratch(1, 1);
      if (d != m && d != b) {
        as_.movapd(d, a);
        as_.sse(P_66, M_0F, 0x57, d, -1, b, nullptr);
        as_.sse(P_66, M_0F, 0x54, d, -1, m, nullptr);
        as_.sse(P_66, M_0F, 0x57, d, -1, b, nullptr);
      } else {
        const int tmp = d == b ? scratch(1, 2) : scratch(1, 0);
        as_.movapd(tmp, a);
        as_.sse(P_66, M_0F, 0x57, tmp, -1, b, nullptr);
        as_.sse(P_66, M_0F, 0x54, tmp, -1, m, nullptr);
        if (d == b) {
          as_.sse(P_66, M_0F, 0x57, d, -1, tmp, nullptr);
        } else {
          as_.sse(P_66, M_0F, 0x57, tmp, -1, b, nullptr);
          as_.movapd(d, tmp);
        }
      }
      return W(id, d);
    }
    case Op::Bitcast: {
      if (t == Type::I64) {
        const int a = F(in.a, 0), d = D(id, 0);
        as_.movq_rx(d, a);
        return W(id, d);
      }
      if (t == Type::F64) {
        const int a = G(in.a, 0), d = D(id, 1);
        as_.movq_xr(d, a);
        return W(id, d);
      }
      const int a = F(in.a, 0), d = D(id, 1);
      as_.movapd(d, a, l);
      return W(id, d);
    }
    case Op::Sext:
    case Op::Zext:
    case Op::Narrow: {
      const int a = G(in.a, 0), d = D(id, 0);
      if (in.op == Op::Sext)
        as_.movsxd(d, a);
      else
        as_.mov_rr(false, d, a);
      return W(id, d);
    }
    case Op::I32ToF64:
    case Op::I64ToF64: {
      const int a = G(in.a, 0), d = D(id, 1);
      // cvtsi2sd merges into d's upper lane, so it waits for d's last
      // writer. Zeroing d first (an idiom with no latency) breaks that
      // dependency, which a loop otherwise carries from one trip to the next.
      as_.sse(P_66, M_0F, 0x57, d, d, d, nullptr);  // xorpd d, d
      if (t_.avx512)
        as_.evexop(P_F2, M_0F, in.op == Op::I64ToF64, 0, 0x2A, d, d, a, nullptr,
                   0);
      else
        as_.sse(P_F2, M_0F, 0x2A, d, d, a, nullptr, false,
                in.op == Op::I64ToF64);
      return W(id, d);
    }
    case Op::F64ToI32:
    case Op::F64ToI64: {
      // cvttsd2si gives the minimum integer for NaN and out-of-range
      // inputs, which is the IR's rule.
      const int a = F(in.a, 0), d = D(id, 0);
      if (t_.avx512)
        as_.evexop(P_F2, M_0F, in.op == Op::F64ToI64, 0, 0x2C, d, 0, a, nullptr,
                   0);
      else
        as_.sse(P_F2, M_0F, 0x2C, d, -1, a, nullptr, false,
                in.op == Op::F64ToI64);
      return W(id, d);
    }
    case Op::Load:
    case Op::Load8Z:
    case Op::Load16Z:
    case Op::Store:
    case Op::Store8:
    case Op::Store16: {
      const bool load = is_load(in.op);
      const Mem m = address(in);
      const int cls = reg_class(t);
      const int r = load ? D(id, cls) : cls ? F(in.c, 2) : G(in.c, 2);
      if (in.op == Op::Load8Z) {
        as_.load8z(r, m);
      } else if (in.op == Op::Load16Z) {
        as_.load16z(r, m);
      } else if (in.op == Op::Store8) {
        as_.store8(m, r);
      } else if (in.op == Op::Store16) {
        as_.store16(m, r);
      } else {
        switch (t) {
          case Type::I32:
          case Type::I64:
            if (load)
              as_.load(t == Type::I64, r, m);
            else
              as_.store(t == Type::I64, m, r);
            break;
          case Type::F64:
            if (load)
              as_.movsd_load(r, m);
            else
              as_.movsd_store(m, r);
            break;
          default:
            if (load)
              as_.movupd_load(r, m, l);
            else
              as_.movupd_store(m, r, l);
            break;
        }
      }
      if (load) W(id, r);
      return;
    }
    case Op::Alloca: {
      const int d = D(id, 0);
      as_.lea(d, mem(RSP, al_->alloca_off[id]));
      return W(id, d);
    }
    case Op::Vsplat: {
      const int d = D(id, 1);
      if (t == Type::F64V) {
        const int a = F(in.a, 0);
        if (t_.vex) {
          as_.sse(P_66, M_0F38, 0x19, d, -1, a, nullptr, true);  // vbroadcastsd
        } else {
          as_.movapd(d, a);
          as_.sse(P_66, M_0F, 0x14, d, -1, d, nullptr);  // unpcklpd
        }
      } else if (t_.avx512) {
        // vpbroadcastq zmm, r64
        as_.evexop(P_66, M_0F38, true, 2, 0x7C, d, 0, G(in.a, 0), nullptr, 0);
      } else {
        as_.movq_xr(d, G(in.a, 0));
        if (t_.vex)
          as_.sse(P_66, M_0F38, 0x59, d, -1, d, nullptr, true);  // vpbroadcastq
        else
          as_.sse(P_66, M_0F, 0x6C, d, -1, d, nullptr);  // punpcklqdq
      }
      return W(id, d);
    }
    case Op::Vextract: {
      int h = F(in.a, 0);
      int lane = in.aux;
      if (t_.avx512) {
        if (lane >= 2) {  // vextractf64x2 s1, zmm, lane/2
          as_.evexop(P_66, M_0F3A, true, 2, 0x19, h, 0, scratch(1, 1), nullptr,
                     1);
          as_.b8((uint8_t)(lane >> 1));
          h = scratch(1, 1);
          lane &= 1;
        }
      } else if (lane >= 2) {  // vextractf128 s1, ymm, 1
        as_.sse(P_66, M_0F3A, 0x19, h, -1, scratch(1, 1), nullptr, true, false,
                1);
        h = scratch(1, 1);
        lane -= 2;
      }
      const int x = t == Type::F64 ? D(id, 1) : scratch(1, 2);
      if (lane == 0) {
        as_.movapd(x, h);
      } else if (t_.vex) {
        as_.sse(P_66, M_0F, 0x15, x, h, h, nullptr);  // vunpckhpd
      } else {
        as_.movapd(x, h);
        as_.sse(P_66, M_0F, 0x15, x, -1, x, nullptr);
      }
      if (t == Type::F64) return W(id, x);
      const int d = D(id, 0);
      as_.movq_rx(d, x);
      return W(id, d);
    }
    case Op::Vinsert: {
      const int v = F(in.a, 0), d = D(id, 1);
      int s;
      if (t == Type::F64V) {
        s = F(in.b, 1);
      } else {
        s = scratch(1, 2);
        as_.movq_xr(s, G(in.b, 0));
      }
      if (t_.avx512) {
        const int y = scratch(1, 2);
        as_.evexop(P_66, M_0F38, true, 2, 0x19, y, 0, s, nullptr, 0);
        as_.mov_ri(RAX, (uint32_t)(1u << in.aux));
        as_.kmovw_kr(1, RAX);
        as_.vblendmpd(d, 1, v, y);
        return W(id, d);
      }
      if (t_.vex) {  // broadcast the scalar, then blend its lane in
        const int y = scratch(1, 2);
        as_.sse(P_66, M_0F38, 0x19, y, -1, s, nullptr, true);
        as_.sse(P_66, M_0F3A, 0x0D, d, v, y, nullptr, true, false, 1 << in.aux);
        return W(id, d);
      }
      if (s == d && d != v) {
        as_.movapd(scratch(1, 2), s);
        s = scratch(1, 2);
      }
      as_.movapd(d, v);
      if (in.aux == 0)
        as_.sse(P_F2, M_0F, 0x10, d, -1, s, nullptr);  // movsd
      else
        as_.sse(P_66, M_0F, 0x14, d, -1, s, nullptr);  // unpcklpd
      return W(id, d);
    }
    case Op::Vhadd: {
      int a = F(in.a, 0);
      const int d = D(id, 1), hi = scratch(1, 2);
      if (t_.avx512) {
        // Halving reduction: (l0+l4)+(l2+l6) + (l1+l5)+(l3+l7).
        const int s1 = scratch(1, 1);
        as_.evexop(P_66, M_0F3A, true, 2, 0x1B, a, 0, s1, nullptr,
                   1);  // vextractf64x4 s1, a, 1
        as_.b8(1);
        as_.evexop(P_66, M_0F, true, 1, 0x58, s1, s1, a, nullptr,
                   0);  // vaddpd ymm s1, s1, a
        as_.evexop(P_66, M_0F3A, true, 1, 0x19, s1, 0, hi, nullptr,
                   1);  // vextractf64x2 hi, ymm s1, 1
        as_.b8(1);
        as_.evexop(P_66, M_0F, true, 0, 0x58, s1, s1, hi, nullptr,
                   0);  // vaddpd xmm s1, s1, hi
        as_.evexop(P_66, M_0F, true, 0, 0x15, hi, s1, s1, nullptr,
                   0);  // vunpckhpd xmm hi, s1, s1
        as_.evexop(P_F2, M_0F, true, 0, 0x58, d, s1, hi, nullptr,
                   0);  // vaddsd xmm d, s1, hi
        return W(id, d);
      }
      if (wide_) {  // fold 256 to 128 bits: s1 = lo + hi halves
        const int s1 = scratch(1, 1);
        as_.sse(P_66, M_0F3A, 0x19, a, -1, s1, nullptr, true, false, 1);
        as_.sse(P_66, M_0F, 0x58, s1, s1, a, nullptr);
        a = s1;
      }
      if (t_.vex) {
        as_.sse(P_66, M_0F, 0x15, hi, a, a, nullptr);
      } else {
        as_.movapd(hi, a);
        as_.sse(P_66, M_0F, 0x15, hi, -1, hi, nullptr);
      }
      bin(P_F2, 0x58, d, a, hi, false, true);
      return W(id, d);
    }
    case Op::Vmovemask:
    case Op::Vany:
    case Op::Vall: {
      const int m = F(in.a, 0), d = D(id, 0);
      if (t_.avx512) {
        as_.vpmovq2m(1, m);
        as_.kmovw_rk(d, 1);
      } else {
        as_.movmskpd(d, m, wide_);
      }
      if (in.op == Op::Vany) {
        as_.test_rr(false, d, d);
        setcc(CC_NE, d);
      } else if (in.op == Op::Vall) {
        as_.alu_ri(CMP, false, d, (1 << t_.lanes) - 1);
        setcc(CC_E, d);
      }
      return W(id, d);
    }
    default:
      as_.fail("x64: unexpected instruction");
      return;
  }
}

}  // namespace

std::unique_ptr<Emitter> make_x64_emitter(const Target& t, const RegInfo& ri) {
  return std::unique_ptr<Emitter>(new X64Emitter(t, ri));
}

}  // namespace veclift
