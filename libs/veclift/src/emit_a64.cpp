// AArch64 emitter: lowers allocated veclift IR to A64 + NEON (W = 2).
#include "a64_enc.hpp"
#include "backend.hpp"
#include "veclift/semantics.hpp"

namespace veclift {
namespace {

using a64::AL;
using a64::Asm;
using a64::EQ;
using a64::GE;
using a64::GT;
using a64::HI;
using a64::HS;
using a64::LE;
using a64::LO;
using a64::LS;
using a64::LT;
using a64::MI;
using a64::NE;
using a64::SP;
using a64::VC;
using a64::VS;
using a64::ZR;

a64::Cond int_cond(Cond c) {
  switch (c) {
    case Cond::Eq:
      return EQ;
    case Cond::Ne:
      return NE;
    case Cond::Lt:
      return LT;
    case Cond::Le:
      return LE;
    case Cond::Gt:
      return GT;
    case Cond::Ge:
      return GE;
    case Cond::Ult:
      return LO;
    case Cond::Ule:
      return LS;
    case Cond::Ugt:
      return HI;
    case Cond::Uge:
      return HS;
    default:
      return AL;
  }
}
// After fcmp: unordered sets C and V.
a64::Cond fp_cond(Cond c) {
  switch (c) {
    case Cond::Eq:
      return EQ;
    case Cond::Ne:
      return NE;
    case Cond::Lt:
      return MI;
    case Cond::Le:
      return LS;
    case Cond::Gt:
      return GT;
    case Cond::Ge:
      return GE;
    case Cond::Ord:
      return VC;
    case Cond::Uno:
      return VS;
    default:
      return AL;
  }
}

class A64Emitter final : public Emitter {
 public:
  using Emitter::Emitter;

  // Frame: x29/x30 pair, callee-saved registers just below it (small
  // negative offsets from x29, whatever the frame size), then spill
  // slots and allocas above the outgoing argument area at sp.
  void prologue(int32_t outgoing) override {
    if (t_.lanes != 2) as_.fail("a64: NEON vectors have 2 lanes");
    as_.stp_x_pre(29, 30, SP, -16);
    as_.add_imm(true, 29, SP, 0);  // mov x29, sp
    for (int cls = 0; cls < 2; ++cls)
      for (int r = 0; r < 32; ++r)
        if ((al_->used[cls] >> r & 1u) && (ri_.callee_saved[cls] >> r & 1u))
          saves_.push_back({cls, r, -8 * (int32_t)(saves_.size() + 1)});
    frame_ = (outgoing + al_->frame_bytes + 8 * (int32_t)saves_.size() + 15) /
             16 * 16;
    if (frame_ >= 1 << 24) as_.fail("frame too large");
    int32_t rest = frame_;
    if (frame_ >= 4096) {
      // Lower sp a page at a time and touch each page, so that a large
      // frame cannot step over a guard page.
      const int top = as_.label();
      as_.mov_imm(17, (uint64_t)(frame_ / 4096));
      as_.bind(top);
      as_.sub_imm(true, SP, SP, 4096);
      mem(Asm::X8, false, ZR, SP, 0);  // str xzr, [sp]
      as_.subs_imm(true, 17, 17, 1);
      as_.bcond(NE, top);
      rest = frame_ % 4096;
    }
    if (rest > 0) as_.sub_imm(true, SP, SP, (uint32_t)rest);
    save_regs(false);
  }
  // Callee-saved registers in stp/ldp pairs where two of one class are
  // next to each other.
  void save_regs(bool load) {
    for (size_t i = 0; i < saves_.size(); ++i) {
      const Save& s = saves_[i];
      if (i + 1 < saves_.size() && saves_[i + 1].cls == s.cls) {
        const Save& t = saves_[i + 1];  // t.off == s.off - 8
        as_.pair(s.cls != 0, load, t.reg, s.reg, 29, t.off);
        ++i;
        continue;
      }
      mem(s.cls ? Asm::D8 : Asm::X8, load, s.reg, 29, s.off);
    }
  }
  void epilogue() override {
    save_regs(true);
    as_.add_imm(true, SP, 29, 0);  // mov sp, x29
    as_.ldp_x_post(29, 30, SP, 16);
    as_.ret();
  }

  void set_far_branches() override { as_.far = true; }
  bool needs_far_branches() const override { return as_.far_needed; }

  int label() override { return as_.label(); }
  void bind(int l) override { as_.bind(l); }
  void align(int bytes) override {
    while ((as_.w.size() * 4) % (size_t)bytes) as_.put(0xD503201Fu);  // nop
  }
  void jump(int l) override { as_.b(l); }
  void branch(uint32_t v, bool nz, int l) override {
    const int r = G(v, 0);
    if (nz)
      as_.cbnz(false, r, l);
    else
      as_.cbz(false, r, l);
  }
  void load_imm(int r, uint64_t v) override { as_.mov_imm(r, v); }
  void branch_cmp(uint32_t id, bool t, int l) override {
    const a64::Cond cc = cmp_flags(I(id));
    // Inverting the low bit negates the condition, unordered included.
    as_.bcond(t ? cc : (a64::Cond)(cc ^ 1u), l);
  }
  void call(const void* f) override {
    as_.mov_imm(16, (uint64_t)(uintptr_t)f);
    as_.blr(16);
  }

  bool finish(Code& out, std::string* err) override {
    if (!as_.finish()) {
      if (err) *err = "a64: " + as_.err;
      return false;
    }
    out.bytes.resize(as_.w.size() * 4);
    std::memcpy(out.bytes.data(), as_.w.data(), out.bytes.size());
    out.frame_bytes = frame_;
    return true;
  }

  void inst(uint32_t id) override;

 private:
  void emit_binop(uint32_t id, const Inst& in, Type t, bool x);
  void emit_unary(uint32_t id, const Inst& in, Type t, bool x);
  void emit_fma(uint32_t id, const Inst& in, Type t);
  void emit_cmp(uint32_t id, const Inst& in);
  void emit_select(uint32_t id, const Inst& in, Type t);
  void emit_mem_op(uint32_t id, const Inst& in);
  void emit_vgather(uint32_t id, const Inst& in, Type t);
  void emit_vinsert(uint32_t id, const Inst& in, Type t);
  void emit_vmask_pred(uint32_t id, const Inst& in);

 protected:
  size_t code_pos() const override { return as_.pos(); }
  size_t last_bind() const override { return as_.last_bind; }
  void emit_fail(const char* msg) override { as_.fail(msg); }
  void emit_imm(int r, uint32_t v, int cls) override {
    const Inst& in = I(v);
    switch (remat_inst(*fn_, in, ri_)) {
      case Remat::Alloca:
        return alloca_addr(r, al_->alloca_off[v]);
      case Remat::Splat: {
        // One instruction (remat_inst admits no other constant): movi for
        // zero, else fmov. Otherwise the scalar, then a lane copy.
        const uint64_t bits = fn_->const_bits(in.a);
        uint32_t imm8 = 0;
        if (bits == 0) return as_.movi_2d_zero(r);
        if (a64::fp_imm8(bits, &imm8)) return as_.fmov_2d(r, imm8);
        fconst(r, bits);
        return as_.dup_elem0(r, r);
      }
      case Remat::Add: {
        // add/sub immediate, which leave the flags as they are (|k| <
        // 4096). An i32 takes the 64-bit sum, whose low half is the i32 sum.
        int64_t k = 0;
        imm_b(*fn_, in, ri_, &k);
        // base in its register, else loaded or built in r (a folded
        // address Add's base may be in a slot).
        int base = r;
        if (L(in.a).kind == Loc::Reg)
          base = L(in.a).reg;
        else
          move(Loc::r(r), L(in.a), 0, vb(in.a));
        if (k < 0)
          as_.sub_imm(true, r, base, (uint32_t)-k);
        else
          as_.add_imm(true, r, base, (uint32_t)k);
        return;
      }
      default:
        break;
    }
    const uint64_t bits = fn_->const_bits(v);
    if (cls)
      fconst(r, bits);
    else
      as_.mov_imm(r, bits);
  }
  void emit_reg_move(int d, int s, int cls, int bytes) override {
    if (cls)
      as_.vmov(d, s);
    else if (bytes == 4)
      as_.mov_w(d, s);
    else
      as_.mov(d, s);
  }
  void emit_mem_move(bool load, int r, Loc slot, int cls, int bytes) override {
    const int sz = cls ? (bytes > 8 ? Asm::Q16 : Asm::D8)
                       : (bytes == 4 ? Asm::W4 : Asm::X8);
    mem(sz, load, r, slot.kind == Loc::Fp ? 29 : SP, slot.off);
  }

 private:
  struct Save {
    int cls, reg;
    int32_t off;
  };
  Asm as_;
  std::vector<Save> saves_;
  int32_t frame_ = 0;

  void mem(int sz, bool load, int t, int n, int64_t off) {
    if (as_.mem_imm(sz, load, t, n, off)) return;
    // A slot beyond the immediate range of sp. Every scratch register
    // (x15-x17) may hold an operand here, and x29 must keep pointing at
    // the frame record for profilers and unwinders, so the address goes in
    // x30: the prologue saved it, the epilogue reloads it, the allocator
    // never assigns it, and in the body only a call (blr) writes it.
    if (n != SP || off < 0 || off >= (int64_t)1 << 24) {
      as_.fail("frame offset out of range (frame too large)");
      return;
    }
    as_.add_imm(true, kFarBase, SP, (uint32_t)(off & ~(int64_t)0xFFF));
    if (!as_.mem_imm(sz, load, t, kFarBase, off & 0xFFF))
      as_.fail("misaligned frame slot");
  }
  static constexpr int kFarBase = 30;  // x30 (lr), see mem()
  void fconst(int d, uint64_t bits);
  // d = sp + off (an alloca's address), with no other register: an offset
  // beyond add's immediate goes into d first (add with an extended
  // register reads it before writing d).
  void alloca_addr(int d, int32_t off) {
    if (as_.add_imm(true, d, SP, (uint32_t)off)) return;
    as_.mov_imm(d, (uint64_t)(uint32_t)off);
    as_.add_ext(d, SP, d);
  }
  // Sets the flags as scalar Cmp `in` and returns its condition. Moves,
  // loads and constants (mov_imm, fconst) leave the flags as they are.
  a64::Cond cmp_flags(const Inst& in) {
    if (I(in.a).type == Type::F64) {
      as_.fcmp(F(in.a, 0), F(in.b, 1));
      return fp_cond((Cond)in.aux);
    }
    int_cmp(in);
    return int_cond((Cond)in.aux);
  }
  // Sets the flags as cmp of the integer operands a and b.
  void int_cmp(const Inst& in) {
    const bool x = I(in.a).type == Type::I64;
    int64_t k;
    if (!imm_b(*fn_, in, ri_, &k)) return as_.cmp(x, G(in.a, 0), G(in.b, 1));
    if (k >= 0)
      as_.cmp_imm(x, G(in.a, 0), (uint32_t)k);
    else
      as_.cmn_imm(x, G(in.a, 0), (uint32_t)-k);
  }
};

void A64Emitter::fconst(int d, uint64_t bits) {
  if (bits == 0) return as_.f1(Asm::FMOV_DX, d, ZR);
  uint32_t imm8;
  if (a64::fp_imm8(bits, &imm8))
    return as_.put(0x1E601000u | imm8 << 13 | (uint32_t)d);
  as_.ldr_lit_d(d, bits);
}

void A64Emitter::emit_binop(uint32_t id, const Inst& in, Type t, bool x) {
  int64_t k;
  if ((t == Type::I32 || t == Type::I64) && imm_b(*fn_, in, ri_, &k)) {
    const int a = G(in.a, 0), d = D(id, 0);
    const uint32_t u = (uint32_t)(k < 0 ? -k : k);
    switch (in.op) {
      case Op::Add:
        k < 0 ? (void)as_.sub_imm(x, d, a, u) : (void)as_.add_imm(x, d, a, u);
        break;
      case Op::Sub:
        k < 0 ? (void)as_.add_imm(x, d, a, u) : (void)as_.sub_imm(x, d, a, u);
        break;
      case Op::Shl:
        as_.lsl_imm(x, d, a, u);
        break;
      case Op::Lshr:
        as_.lsr_imm(x, d, a, u);
        break;
      default:
        as_.asr_imm(x, d, a, u);
        break;
    }
    return W(id, d);
  }
  if (t == Type::I32 || t == Type::I64) {
    const int a = G(in.a, 0), b = G(in.b, 1), d = D(id, 0);
    switch (in.op) {
      case Op::Add:
        as_.add(x, d, a, b);
        break;
      case Op::Sub:
        as_.sub(x, d, a, b);
        break;
      case Op::Mul:
        as_.mul(x, d, a, b);
        break;
      case Op::Div:
        as_.sdiv(x, d, a, b);
        break;
      case Op::And:
        as_.and_(x, d, a, b);
        break;
      case Op::Or:
        as_.orr(x, d, a, b);
        break;
      case Op::Xor:
        as_.eor(x, d, a, b);
        break;
      case Op::Shl:
        as_.lslv(x, d, a, b);
        break;
      case Op::Lshr:
        as_.lsrv(x, d, a, b);
        break;
      default:
        as_.asrv(x, d, a, b);
        break;
    }
    return W(id, d);
  }
  if (t == Type::F64) {
    const int a = F(in.a, 0), b = F(in.b, 1), d = D(id, 1);
    switch (in.op) {
      case Op::Add:
        as_.fadd(d, a, b);
        break;
      case Op::Sub:
        as_.fsub(d, a, b);
        break;
      case Op::Mul:
        as_.fmul(d, a, b);
        break;
      default:
        as_.fdiv(d, a, b);
        break;
    }
    return W(id, d);
  }
  const int a = F(in.a, 0), d = D(id, 1);
  if (in.op == Op::Shl || in.op == Op::Lshr) {
    const int s = (int)(fn_->const_bits(in.b) & 63);
    if (s == 0)
      as_.vmov(d, a);
    else if (in.op == Op::Shl)
      as_.shl_2d(d, a, s);
    else
      as_.ushr_2d(d, a, s);
    return W(id, d);
  }
  const int b = F(in.b, 1);
  uint32_t op = 0;
  switch (in.op) {
    case Op::Add:
      op = t == Type::F64V ? Asm::VFADD : Asm::VADD;
      break;
    case Op::Sub:
      op = t == Type::F64V ? Asm::VFSUB : Asm::VSUB;
      break;
    case Op::Mul:
      op = Asm::VFMUL;
      break;
    case Op::Div:
      op = Asm::VFDIV;
      break;
    case Op::And:
      op = Asm::VAND;
      break;
    case Op::Or:
      op = Asm::VORR;
      break;
    default:
      op = Asm::VEOR;
      break;
  }
  as_.rrr(op, d, a, b);
  return W(id, d);
}

void A64Emitter::emit_unary(uint32_t id, const Inst& in, Type t, bool x) {
  if (in.op == Op::Neg && (t == Type::I32 || t == Type::I64)) {
    const int a = G(in.a, 0), d = D(id, 0);
    as_.neg(x, d, a);
    return W(id, d);
  }
  const bool v = t == Type::F64V;
  const int a = F(in.a, 0), d = D(id, 1);
  uint32_t op = 0;
  switch (in.op) {
    case Op::Neg:
      op = v ? +Asm::VFNEG : +Asm::FNEG;
      break;
    case Op::Abs:
      op = v ? +Asm::VFABS : +Asm::FABS;
      break;
    case Op::Sqrt:
      op = v ? +Asm::VFSQRT : +Asm::FSQRT;
      break;
    case Op::Floor:
      op = v ? +Asm::VFRINTM : +Asm::FRINTM;
      break;
    case Op::Ceil:
      op = v ? +Asm::VFRINTP : +Asm::FRINTP;
      break;
    case Op::Trunc:
      op = v ? +Asm::VFRINTZ : +Asm::FRINTZ;
      break;
    case Op::Round:
      op = v ? +Asm::VFRINTA : +Asm::FRINTA;
      break;
    default:
      op = v ? +Asm::VFRINTN : +Asm::FRINTN;
      break;
  }
  as_.f1(op, d, a);
  return W(id, d);
}

void A64Emitter::emit_fma(uint32_t id, const Inst& in, Type t) {
  const int a = F(in.a, 0), b = F(in.b, 1), c = F(in.c, 2);
  const FmaKind k = (FmaKind)in.aux;
  int d = D(id, 1);
  if (t == Type::F64) {
    static const uint32_t ops[4] = {0x1F400000u, 0x1F608000u, 0x1F408000u,
                                    0x1F600000u};
    as_.fma4(ops[(int)k], d, a, b, c);
    return W(id, d);
  }
  // fmla/fmls accumulate into the addend's register. When d is also a
  // multiplicand (even if it is c too), accumulate in scratch 2: it
  // holds c's reload when c is spilled, and is free otherwise.
  const int dd = d;
  if (d == a || d == b) d = scratch(1, 2);
  // a*b - c = (-c) + a*b and -(a*b) - c = (-c) - a*b. Negating c is
  // exact; negating the fused result is not (signed zeros).
  const bool negc = k == FmaKind::MulSub || k == FmaKind::NegMulSub;
  if (negc)
    as_.f1(Asm::VFNEG, d, c);
  else
    as_.vmov(d, c);
  const bool sub = k == FmaKind::NegMulAdd || k == FmaKind::NegMulSub;
  as_.rrr(sub ? Asm::VFMLS : Asm::VFMLA, d, a, b);
  as_.vmov(dd, d);
  return W(id, dd);
}

void A64Emitter::emit_cmp(uint32_t id, const Inst& in) {
  const Type st = I(in.a).type;
  const Cond c = (Cond)in.aux;
  if (st == Type::I32 || st == Type::I64) {
    int_cmp(in);
    const int d = D(id, 0);
    as_.cset(d, int_cond(c));
    return W(id, d);
  }
  if (st == Type::F64) {
    const int a = F(in.a, 0), b = F(in.b, 1), d = D(id, 0);
    as_.fcmp(a, b);
    as_.cset(d, fp_cond(c));
    return W(id, d);
  }
  const int a = F(in.a, 0), b = F(in.b, 1), d = D(id, 1);
  switch (c) {
    case Cond::Eq:
      as_.rrr(Asm::VFCMEQ, d, a, b);
      break;
    case Cond::Ne:
      as_.rrr(Asm::VFCMEQ, d, a, b);
      as_.f1(Asm::VNOT, d, d);
      break;
    case Cond::Lt:
      as_.rrr(Asm::VFCMGT, d, b, a);
      break;
    case Cond::Le:
      as_.rrr(Asm::VFCMGE, d, b, a);
      break;
    case Cond::Gt:
      as_.rrr(Asm::VFCMGT, d, a, b);
      break;
    case Cond::Ge:
      as_.rrr(Asm::VFCMGE, d, a, b);
      break;
    default: {  // Ord / Uno
      const int t2 = scratch(1, 2);
      as_.rrr(Asm::VFCMEQ, t2, a, a);
      as_.rrr(Asm::VFCMEQ, d, b, b);
      as_.rrr(Asm::VAND, d, d, t2);
      if (c == Cond::Uno) as_.f1(Asm::VNOT, d, d);
      break;
    }
  }
  return W(id, d);
}

void A64Emitter::emit_select(uint32_t id, const Inst& in, Type t) {
  // The flags of a fused Cmp, or a test of the i32 condition. The
  // compare reads its operands before d (which may alias them) is
  // written.
  a64::Cond cc = NE;
  if (fused_cmp(in.a))
    cc = cmp_flags(I(in.a));
  else
    as_.cmp_imm(false, G(in.a, 0), 0);
  if (t == Type::I32 || t == Type::I64) {
    const int a = G(in.b, 1), b = G(in.c, 2), d = D(id, 0);
    as_.csel(true, d, a, b, cc);
    return W(id, d);
  }
  const int a = F(in.b, 1), b = F(in.c, 2), d = D(id, 1);
  if (t == Type::F64) {
    as_.fcsel(d, a, b, cc);
    return W(id, d);
  }
  const int m = scratch(1, 0);
  as_.csetm(scratch(0, 0), cc);
  as_.dup_x(m, scratch(0, 0));
  as_.rrr(Asm::VBSL, m, a, b);
  as_.vmov(d, m);
  return W(id, d);
}

void A64Emitter::emit_mem_op(uint32_t id, const Inst& in) {
  const Type vt = in.type;
  const int sz = (in.op == Op::Load8Z || in.op == Op::Store8)     ? Asm::B1
                 : (in.op == Op::Load16Z || in.op == Op::Store16) ? Asm::H2
                 : vt == Type::I32                                ? Asm::W4
                 : vt == Type::I64                                ? Asm::X8
                 : vt == Type::F64                                ? Asm::D8
                                                                  : Asm::Q16;
  const bool load = is_load(in.op);
  const int base = G(in.a, 0);
  const int cls = reg_class(vt);
  const int r = load ? D(id, cls) : cls ? F(in.c, 2) : G(in.c, 2);
  if (in.aux2 & kMemIndexed) {
    const int idx = G(in.b, 1);
    const int lg = Asm::log2_bytes(sz);
    if (in.aux == 0 || in.aux == lg) {
      as_.mem_reg(sz, load, r, base, idx, in.aux != 0);
    } else {
      as_.add_lsl(scratch(0, 0), base, idx, in.aux);
      as_.mem_imm(sz, load, r, scratch(0, 0), 0);
    }
  } else {
    const int32_t off = (int32_t)in.b;
    if (!as_.mem_imm(sz, load, r, base, off)) {
      as_.mov_imm(scratch(0, 1), (uint64_t)(int64_t)off);
      as_.mem_reg(sz, load, r, base, scratch(0, 1), false);
    }
  }
  if (load) W(id, r);
}

void A64Emitter::emit_vgather(uint32_t id, const Inst& in, Type t) {
  const int base = G(in.a, 0);
  int idx = F(in.b, 1);
  const int dst = D(id, 1);
  const int32_t disp = (int32_t)in.c;
  if (dst == idx) {
    const int tmp = scratch(1, 1);
    as_.vmov(tmp, idx);
    idx = tmp;
  }
  const int gtmp = scratch(0, 1);
  const int gdisp = scratch(0, 2);
  const int ftmp = scratch(1, 2);
  for (int l = 0; l < t_.lanes; ++l) {
    as_.umov(gtmp, idx, l);
    as_.add_lsl(gtmp, base, gtmp, in.aux);
    if (t == Type::F64V) {
      if (!as_.mem_imm(Asm::D8, true, ftmp, gtmp, disp)) {
        as_.mov_imm(gdisp, (uint64_t)(int64_t)disp);
        as_.mem_reg(Asm::D8, true, ftmp, gtmp, gdisp, false);
      }
      as_.ins_elem(dst, l, ftmp, 0);
    } else {
      if (!as_.mem_imm(Asm::X8, true, gtmp, gtmp, disp)) {
        as_.mov_imm(gdisp, (uint64_t)(int64_t)disp);
        as_.mem_reg(Asm::X8, true, gtmp, gtmp, gdisp, false);
      }
      as_.ins_x(dst, l, gtmp);
    }
  }
  return W(id, dst);
}

void A64Emitter::emit_vinsert(uint32_t id, const Inst& in, Type t) {
  const int v = F(in.a, 0), d = D(id, 1);
  if (t == Type::F64V) {
    int s = F(in.b, 1);
    if (s == d && d != v) {
      as_.vmov(scratch(1, 2), s);
      s = scratch(1, 2);
    }
    as_.vmov(d, v);
    as_.ins_elem(d, in.aux, s, 0);
  } else {
    const int s = G(in.b, 0);
    as_.vmov(d, v);
    as_.ins_x(d, in.aux, s);
  }
  return W(id, d);
}

void A64Emitter::emit_vmask_pred(uint32_t id, const Inst& in) {
  const int m = F(in.a, 0), d = D(id, 0), s = scratch(1, 2);
  as_.f1(Asm::ADDP_D, s, m);  // lanes are 0 or -1: sum 0, -1 or -2
  as_.f1(Asm::FMOV_XD, d, s);
  if (in.op == Op::Vany) {
    as_.cmp_imm(true, d, 0);
    as_.cset(d, NE);
  } else {
    as_.cmn_imm(true, d, 2);
    as_.cset(d, EQ);
  }
  return W(id, d);
}

void A64Emitter::inst(uint32_t id) {
  const Inst& in = I(id);
  const Type t = in.type;
  const bool x = t == Type::I64;
  switch (in.op) {
    case Op::ConstI32:
    case Op::ConstI64: {
      const int d = D(id, 0);
      as_.mov_imm(d, fn_->const_bits(id));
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
    case Op::Ashr:
      return emit_binop(id, in, t, x);
    case Op::Neg:
    case Op::Abs:
    case Op::Sqrt:
    case Op::Floor:
    case Op::Ceil:
    case Op::Trunc:
    case Op::Round:
    case Op::RoundEven:
      return emit_unary(id, in, t, x);
    case Op::Fma:
      return emit_fma(id, in, t);
    case Op::Cmp:
      return emit_cmp(id, in);
    case Op::Select:
      return emit_select(id, in, t);
    case Op::Vselect: {
      const int m = F(in.a, 0), a = F(in.b, 1), b = F(in.c, 2), d = D(id, 1);
      if (d == m)
        as_.rrr(Asm::VBSL, d, a, b);
      else if (d == a)
        as_.rrr(Asm::VBIF, d, b, m);
      else if (d == b)
        as_.rrr(Asm::VBIT, d, a, m);
      else {
        as_.vmov(d, m);
        as_.rrr(Asm::VBSL, d, a, b);
      }
      return W(id, d);
    }
    case Op::Bitcast: {
      if (t == Type::I64) {
        const int a = F(in.a, 0), d = D(id, 0);
        as_.f1(Asm::FMOV_XD, d, a);
        return W(id, d);
      }
      if (t == Type::F64) {
        const int a = G(in.a, 0), d = D(id, 1);
        as_.f1(Asm::FMOV_DX, d, a);
        return W(id, d);
      }
      const int a = F(in.a, 0), d = D(id, 1);
      as_.vmov(d, a);
      return W(id, d);
    }
    case Op::Sext:
    case Op::Zext:
    case Op::Narrow: {
      const int a = G(in.a, 0), d = D(id, 0);
      if (in.op == Op::Sext)
        as_.sxtw(d, a);
      else
        as_.mov_w(d, a);
      return W(id, d);
    }
    case Op::I32ToF64:
    case Op::I64ToF64: {
      const int a = G(in.a, 0), d = D(id, 1);
      as_.f1(in.op == Op::I32ToF64 ? Asm::SCVTF_W : Asm::SCVTF_X, d, a);
      return W(id, d);
    }
    case Op::F64ToI32:
    case Op::F64ToI64: {
      // fcvtzs saturates and maps NaN to 0; the IR (x86's rule) gives the
      // minimum integer for NaN and out-of-range inputs.
      const int a = F(in.a, 0), d = D(id, 0), mn = scratch(0, 1);
      as_.f1(Asm::FCVTZS_X, d, a);
      if (in.op == Op::F64ToI64) {
        as_.mov_imm(mn, 0x8000000000000000ull);
        as_.cmn_imm(true, d, 1);  // V set iff d == INT64_MAX (overflow)
        as_.csel(true, d, mn, d, VS);
      } else {
        as_.movz(false, mn, 0x8000, 1);
        as_.cmp_sxtw(d, d);  // NE when the result does not fit in i32
        as_.csel(false, d, mn, d, NE);
      }
      as_.fcmp(a, a);
      as_.csel(true, d, mn, d, VS);
      return W(id, d);
    }
    case Op::Load:
    case Op::Load8Z:
    case Op::Load16Z:
    case Op::Store:
    case Op::Store8:
    case Op::Store16:
      return emit_mem_op(id, in);
    case Op::Alloca: {
      const int d = D(id, 0);
      alloca_addr(d, al_->alloca_off[id]);
      return W(id, d);
    }
    case Op::Vsplat: {
      const int d = D(id, 1);
      if (t == Type::F64V)
        as_.dup_elem0(d, F(in.a, 0));
      else
        as_.dup_x(d, G(in.a, 0));
      return W(id, d);
    }
    case Op::Vextract: {
      const int a = F(in.a, 0);
      if (t == Type::F64) {
        const int d = D(id, 1);
        if (in.aux == 0)
          as_.vmov(d, a);
        else
          as_.dup_d1(d, a);
        return W(id, d);
      }
      const int d = D(id, 0);
      as_.umov(d, a, in.aux);
      return W(id, d);
    }
    case Op::Vgather:
      return emit_vgather(id, in, t);
    case Op::Vinsert:
      return emit_vinsert(id, in, t);
    case Op::Vhadd: {
      const int a = F(in.a, 0), d = D(id, 1);
      as_.f1(Asm::FADDP_D, d, a);
      return W(id, d);
    }
    case Op::Vany:
    case Op::Vall:
      return emit_vmask_pred(id, in);
    case Op::Vmovemask: {
      const int m = F(in.a, 0), d = D(id, 0), t = scratch(0, 1);
      as_.umov(d, m, 0);
      as_.umov(t, m, 1);
      as_.lsr_imm(true, d, d, 63);
      as_.lsr_imm(true, t, t, 63);
      as_.add_lsl(d, d, t, 1);
      return W(id, d);
    }
    default:
      as_.fail("a64: unexpected instruction");
      return;
  }
}

}  // namespace

std::unique_ptr<Emitter> make_a64_emitter(const Target& t, const RegInfo& ri) {
  return std::unique_ptr<Emitter>(new A64Emitter(t, ri));
}

}  // namespace veclift
