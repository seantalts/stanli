// Linear-scan register allocation shared by both backends (internal).
//
// Blocks are laid out in reverse post-order, except that cold blocks
// (BlockData::cold, and blocks that only cold blocks reach) go after all
// the others. Every instruction gets an even position, in reverse
// post-order with each cold block placed right after its nearest hot
// dominator, so that a slow path does not lengthen the intervals of the
// hot code that it skips. A value lives in one place for its whole life: a
// register, or a stack slot (spilled). Its interval is the hull of the
// positions where it is live (block liveness, so a value used inside a
// loop stays allocated around the whole loop). An instruction may write
// its result to the register of an operand that dies at it, so emitters
// must allow the destination to alias any operand.
//
// Values live across a call take a callee-saved register when one is free
// and wide enough for the type (AArch64 preserves only the low 64 bits of
// v8-v15; Win64 only the low 128 bits of xmm6-15), else a caller-saved
// register that the code generator stores before the call and reloads
// after it (save_slot), else a stack slot. A constant that would be
// spilled, or saved around calls, is instead built again where it is used
// (Loc::Imm), when that needs no register besides its destination.
#ifndef MICROJIT_REGALLOC_HPP
#define MICROJIT_REGALLOC_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "microjit/ir.hpp"
#include "microjit/target.hpp"

namespace microjit {

struct Loc {
  // Sp/Fp: [sp/fp + off]. Imm: the constant that instruction `off`
  // defines, built in place (only ever a move's source).
  enum Kind : uint8_t { None, Reg, Sp, Fp, Imm };
  Kind kind = None;
  int8_t reg = -1;
  int32_t off = 0;
  static Loc r(int x) {
    Loc l;
    l.kind = Reg;
    l.reg = (int8_t)x;
    return l;
  }
  static Loc sp(int32_t o) {
    Loc l;
    l.kind = Sp;
    l.off = o;
    return l;
  }
  static Loc imm(uint32_t v) {
    Loc l;
    l.kind = Imm;
    l.off = (int32_t)v;
    return l;
  }
  static Loc fp(int32_t o) {
    Loc l;
    l.kind = Fp;
    l.off = o;
    return l;
  }
  bool operator==(const Loc& o) const {
    return kind == o.kind && (kind == Reg ? reg == o.reg : off == o.off);
  }
  bool operator!=(const Loc& o) const { return !(*this == o); }
};

struct Allocation {
  std::vector<uint32_t> order;  // block layout (emission order)
  std::vector<Loc> loc;         // per value
  std::vector<int32_t>
      save_slot;  // per value: sp offset when saved around calls, else -1
  std::vector<int32_t> alloca_off;  // per Alloca value: sp offset
  // Per call instruction id: values to store before and reload after.
  std::vector<std::vector<uint32_t>> call_saves;
  uint32_t used[2] = {0, 0};  // registers assigned, per class
  int32_t frame_bytes = 0;    // spill, save and alloca area, from base
  int nspilled = 0;
};

// Whether an a64 fmov (immediate) encodes the f64 with these bits.
bool fmov_imm8(uint64_t bits);

// Whether the emitters encode operand b of `in` in the instruction: an
// integer constant b of an Add, Sub, Cmp or shift that fits the immediate
// form (a64: |b| < 4096, x86-64: 32 bits; shifts: 0 <= b < width). Such
// an operand needs no register. *v gets its value.
bool imm_b(const Function& fn, const Inst& in, const RegInfo& ri,
           int64_t* v = nullptr);

// for_each_operand without an operand that imm_b encodes.
template <class F>
void for_each_reg_operand(const Function& fn, const Inst& in, const RegInfo& ri,
                          F&& f) {
  if (!imm_b(fn, in, ri)) return for_each_operand(fn, in, f);
  if (in.a != kNone) f(in.a);
  if (in.c != kNone) f(in.c);
}

// Bytes a value of type t occupies in a register or slot.
int value_bytes(Type t, const RegInfo& ri);

// Allocates fn's values. Slots start at sp + base (the outgoing argument
// area lies below). A nonzero stress seed randomizes the choices (tests).
bool allocate(const Function& fn, const RegInfo& ri, int32_t base,
              Allocation& out, std::string* err, uint64_t stress = 0);

}  // namespace microjit

#endif
