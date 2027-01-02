// AArch64 emitter: lowers allocated veclift IR to A64 + NEON (W = 2).
#include <algorithm>

#include "a64_enc.hpp"
#include "backend.hpp"
#include "veclift/semantics.hpp"

namespace veclift {
namespace {

using namespace a64;  // NOLINT: the encoder's names do not clash here

a64::Cond int_cond(veclift::Cond c) {
  static_assert((int)veclift::Cond::Uno == 11, "cond order");
  static const a64::Cond kMap[] = {EQ, NE, LT, LE, GT, GE,
                                   LO, LS, HI, HS, AL, AL};
  return (unsigned)c <= (unsigned)veclift::Cond::Uno ? kMap[(int)c] : AL;
}
// After fcmp: unordered sets C and V.
a64::Cond fp_cond(veclift::Cond c) {
  static const a64::Cond kMap[] = {EQ, NE, MI, LS, GT, GE,
                                   AL, AL, AL, AL, VC, VS};
  return (unsigned)c <= (unsigned)veclift::Cond::Uno ? kMap[(int)c] : AL;
}

class A64Emitter final : public Emitter {
 public:
  using Emitter::Emitter;

  // Frame: x29/x30 pair, callee-saved registers just below it (small
  // negative offsets from x29, whatever the frame size), then spill
  // slots and allocas above the outgoing argument area at sp.
  void prologue(int32_t outgoing) override {
    if (t_.lanes != 2) as_.fail("a64: NEON vectors have 2 lanes");
    compute_guarded_indices();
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
    nz ? as_.cbnz(false, r, l) : as_.cbz(false, r, l);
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
        // One instruction: movi for zero, fmov for fp_imm8, else a pc-relative
        // 128-bit literal load (matching x86-64's RIP-relative load).
        const uint64_t bits = fn_->const_bits(in.a);
        uint32_t imm8 = 0;
        if (bits == 0) return as_.movi_2d_zero(r);
        if (a64::fp_imm8(bits, &imm8)) return as_.fmov_2d(r, imm8);
        return as_.ldr_lit_q(r, bits);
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
    cls ? as_.vmov(d, s) : (bytes == 4 ? as_.mov_w(d, s) : as_.mov(d, s));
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
  std::vector<uint8_t> guarded_f64_to_i64_;
  int32_t frame_ = 0;

  // Marks Op::F64ToI64 results `x` whose sole observable uses are guarded by
  //   c1 = Cmp.Ne(I64ToF64(x), raw)
  //   c2 = Cmp.Uge(x, lim)   with 0 <= lim < 2^62
  //   BrCond(Or(c1, c2), fail_blk, ok_blk)
  // where no path from fail_blk reaches a use of `x` or `I64ToF64(x)`
  // (stopping if control loops back to x's defining block). On ARM64, raw
  // `fcvtzs x, raw` maps NaN to 0 (rejected by c1), >= 2^63/+Inf to INT64_MAX
  // (rejected by c2), and < 0/-Inf to negative (rejected by unsigned c2), so
  // the 5-instruction x86-semantics INT64_MIN fixup is unobservable.
  void compute_guarded_indices() {
    if (!fn_) return;
    const size_t ni = fn_->insts.size();
    const size_t nb = fn_->blocks.size();
    guarded_f64_to_i64_.assign(ni, 0);
    std::vector<uint32_t> def_blk(ni, kNone);
    std::vector<uint32_t> use_cnt(ni, 0);
    for (uint32_t b = 0; b < (uint32_t)nb; ++b)
      for (uint32_t id : fn_->blocks[b].insts) {
        def_blk[id] = b;
        for_each_operand(*fn_, fn_->insts[id], [&](uint32_t u) {
          if (u < ni) ++use_cnt[u];
        });
      }
    std::vector<uint32_t> seen(nb, 0);
    uint32_t stamp = 0;
    auto check_or_pair = [&](uint32_t b, uint32_t br_id, uint32_t c1_id,
                             uint32_t c2_id) {
      if (c1_id >= ni || c2_id >= ni) return;
      // Neither comparison may escape the matched Or: raw fcvtzs flips c2
      // on NaN (0 vs INT64_MIN) and c1 on >= 2^63 (INT64_MAX vs INT64_MIN).
      if (use_cnt[c1_id] != 1 || use_cnt[c2_id] != 1) return;
      const Inst& c1 = fn_->insts[c1_id];
      const Inst& c2 = fn_->insts[c2_id];
      if (c1.op != Op::Cmp || (veclift::Cond)c1.aux != veclift::Cond::Ne)
        return;
      if (c2.op != Op::Cmp || (veclift::Cond)c2.aux != veclift::Cond::Uge)
        return;
      if (!fn_->is_const(c2.b)) return;
      const uint64_t lim = fn_->const_bits(c2.b);
      if (lim >= (1ull << 62)) return;
      const uint32_t x = c2.a;
      if (x >= ni || def_blk[x] != b) return;
      const Inst& xi = fn_->insts[x];
      if (xi.op != Op::F64ToI64 || xi.type != Type::I64) return;
      const uint32_t raw = xi.a;
      if (raw >= ni || fn_->insts[raw].type != Type::F64) return;
      auto is_i2f_x = [&](uint32_t v) {
        return v < ni && fn_->insts[v].op == Op::I64ToF64 &&
               fn_->insts[v].type == Type::F64 && fn_->insts[v].a == x;
      };
      uint32_t i2f_id = kNone;
      if (is_i2f_x(c1.a) && c1.b == raw)
        i2f_id = c1.a;
      else if (is_i2f_x(c1.b) && c1.a == raw)
        i2f_id = c1.b;
      else
        return;
      const Inst& br = fn_->insts[br_id];
      Function::Edge edges[2];
      if (fn_->succs(br, edges) != 2) return;
      const Function::Edge& fail_edge = edges[0];
      for (uint32_t i = 0; i < fail_edge.n; ++i)
        if (fail_edge.args[i] == x || fail_edge.args[i] == i2f_id) return;
      // Ensure `x` and `i2f_id` have no other uses in `b` (except `ok` edge
      // args, where the guard guarantees exact equality with x86 semantics),
      // and no path from fail_edge.block reads either before re-entering `b`.
      for (uint32_t id : fn_->blocks[b].insts) {
        if (id == br_id) continue;
        bool bad_use = false;
        for_each_operand(*fn_, fn_->insts[id], [&](uint32_t u) {
          if (u == x && id != c2_id && id != i2f_id) bad_use = true;
          if (u == i2f_id && id != c1_id) bad_use = true;
        });
        if (bad_use) return;
      }
      if (++stamp == 0) {
        std::fill(seen.begin(), seen.end(), 0);
        stamp = 1;
      }
      std::vector<uint32_t> stack{fail_edge.block};
      while (!stack.empty()) {
        const uint32_t cur = stack.back();
        stack.pop_back();
        if (cur == b || cur >= nb || seen[cur] == stamp) continue;
        seen[cur] = stamp;
        for (uint32_t id : fn_->blocks[cur].insts) {
          bool bad_use = false;
          for_each_operand(*fn_, fn_->insts[id], [&](uint32_t u) {
            if (u == x || u == i2f_id) bad_use = true;
          });
          if (bad_use) return;
        }
        const auto& is = fn_->blocks[cur].insts;
        if (is.empty()) continue;
        Function::Edge te[2];
        const int nt = fn_->succs(fn_->insts[is.back()], te);
        for (int k = 0; k < nt; ++k) stack.push_back(te[k].block);
      }
      guarded_f64_to_i64_[x] = 1;
    };
    for (uint32_t b = 0; b < (uint32_t)nb; ++b) {
      const auto& is = fn_->blocks[b].insts;
      if (is.empty()) continue;
      const uint32_t br_id = is.back();
      const Inst& br = fn_->insts[br_id];
      if (br.op != Op::BrCond) continue;
      const uint32_t cond_id = br.a;
      if (cond_id >= ni || def_blk[cond_id] != b) continue;
      const Inst& cond = fn_->insts[cond_id];
      if (cond.op != Op::Or) continue;
      check_or_pair(b, br_id, cond.a, cond.b);
      check_or_pair(b, br_id, cond.b, cond.a);
    }
  }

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
  void mem_disp(int sz, bool load, int r, int base, int32_t disp, int tmp) {
    if (!as_.mem_imm(sz, load, r, base, disp)) {
      as_.mov_imm(tmp, (uint64_t)(int64_t)disp);
      as_.mem_reg(sz, load, r, base, tmp, false);
    }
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
      return fp_cond((veclift::Cond)in.aux);
    }
    int_cmp(in);
    return int_cond((veclift::Cond)in.aux);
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
  if (is_int_scalar(t) && imm_b(*fn_, in, ri_, &k)) {
    const int a = G(in.a, 0), d = D(id, 0);
    const uint32_t u = (uint32_t)(k < 0 ? -k : k);
    if (in.op == Op::Add || in.op == Op::Sub)
      (in.op == Op::Add) == (k >= 0) ? as_.add_imm(x, d, a, u)
                                     : as_.sub_imm(x, d, a, u);
    else if (in.op == Op::Shl)
      as_.lsl_imm(x, d, a, u);
    else if (in.op == Op::Lshr)
      as_.lsr_imm(x, d, a, u);
    else
      as_.asr_imm(x, d, a, u);
    return W(id, d);
  }
  if (is_int_scalar(t)) {
    static_assert((int)Op::Ashr - (int)Op::Add == 9, "bin op order");
    using BinFn = void (Asm::*)(bool, int, int, int);
    static const BinFn kInt[] = {&Asm::add,  &Asm::sub, &Asm::mul, &Asm::sdiv,
                                 &Asm::and_, &Asm::orr, &Asm::eor, &Asm::lslv,
                                 &Asm::lsrv, &Asm::asrv};
    const int a = G(in.a, 0), b = G(in.b, 1), d = D(id, 0);
    (as_.*kInt[(int)in.op - (int)Op::Add])(x, d, a, b);
    return W(id, d);
  }
  if (t == Type::F64) {
    static_assert((int)Op::Div - (int)Op::Add == 3, "fp bin op order");
    using FBinFn = void (Asm::*)(int, int, int);
    static const FBinFn kF64[] = {&Asm::fadd, &Asm::fsub, &Asm::fmul,
                                  &Asm::fdiv};
    const int a = F(in.a, 0), b = F(in.b, 1), d = D(id, 1);
    (as_.*kF64[(int)in.op - (int)Op::Add])(d, a, b);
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
  static_assert((int)Op::Xor - (int)Op::Add == 6, "vec bin op order");
  const int b = F(in.b, 1);
  const uint32_t kVec[] = {t == Type::F64V ? Asm::VFADD : Asm::VADD,
                           t == Type::F64V ? Asm::VFSUB : Asm::VSUB,
                           Asm::VFMUL,
                           Asm::VFDIV,
                           Asm::VAND,
                           Asm::VORR,
                           Asm::VEOR};
  as_.rrr(kVec[(int)in.op - (int)Op::Add], d, a, b);
  return W(id, d);
}

void A64Emitter::emit_unary(uint32_t id, const Inst& in, Type t, bool x) {
  if (in.op == Op::Neg && is_int_scalar(t)) {
    const int a = G(in.a, 0), d = D(id, 0);
    as_.neg(x, d, a);
    return W(id, d);
  }
  static_assert((int)Op::RoundEven - (int)Op::Neg == 7, "unary op order");
  static const uint32_t kUnary[][2] = {
      {Asm::FNEG, Asm::VFNEG},     {Asm::FABS, Asm::VFABS},
      {Asm::FSQRT, Asm::VFSQRT},   {Asm::FRINTM, Asm::VFRINTM},
      {Asm::FRINTP, Asm::VFRINTP}, {Asm::FRINTZ, Asm::VFRINTZ},
      {Asm::FRINTA, Asm::VFRINTA}, {Asm::FRINTN, Asm::VFRINTN}};
  const int a = F(in.a, 0), d = D(id, 1);
  as_.f1(kUnary[(int)in.op - (int)Op::Neg][t == Type::F64V], d, a);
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
  const veclift::Cond c = (veclift::Cond)in.aux;
  if (is_int_scalar(st)) {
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
  if (c == veclift::Cond::Eq || c == veclift::Cond::Ne) {
    as_.rrr(Asm::VFCMEQ, d, a, b);
    if (c == veclift::Cond::Ne) as_.f1(Asm::VNOT, d, d);
  } else if (c == veclift::Cond::Ord || c == veclift::Cond::Uno) {
    const int t2 = scratch(1, 2);
    as_.rrr(Asm::VFCMEQ, t2, a, a);
    as_.rrr(Asm::VFCMEQ, d, b, b);
    as_.rrr(Asm::VAND, d, d, t2);
    if (c == veclift::Cond::Uno) as_.f1(Asm::VNOT, d, d);
  } else {
    const bool gt = c == veclift::Cond::Lt || c == veclift::Cond::Gt;
    const bool sw = c == veclift::Cond::Lt || c == veclift::Cond::Le;
    as_.rrr(gt ? Asm::VFCMGT : Asm::VFCMGE, d, sw ? b : a, sw ? a : b);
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
    mem_disp(sz, load, r, base, (int32_t)in.b, scratch(0, 1));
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
  const bool is_f = t == Type::F64V;
  for (int l = 0; l < t_.lanes; ++l) {
    as_.umov(gtmp, idx, l);
    as_.add_lsl(gtmp, base, gtmp, in.aux);
    mem_disp(is_f ? Asm::D8 : Asm::X8, true, is_f ? ftmp : gtmp, gtmp, disp,
             gdisp);
    if (is_f)
      as_.ins_elem(dst, l, ftmp, 0);
    else
      as_.ins_x(dst, l, gtmp);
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
  if (in.op == Op::Vany)
    as_.cmp_imm(true, d, 0);
  else
    as_.cmn_imm(true, d, 2);
  as_.cset(d, in.op == Op::Vany ? NE : EQ);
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
      if (in.op == Op::F64ToI64 && id < guarded_f64_to_i64_.size() &&
          guarded_f64_to_i64_[id]) {
        const int a = F(in.a, 0), d = D(id, 0);
        as_.f1(Asm::FCVTZS_X, d, a);
        return W(id, d);
      }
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
