// The interface between the shared code generator (codegen.cpp) and an
// instruction set's emitter (emit_a64.cpp, emit_x64.cpp). Internal.
//
// The driver walks the blocks in layout order. It handles block
// parameters, branches, calls (argument marshalling, saving values in
// caller-saved registers) and returns, through the emitter's primitive
// methods; the emitter lowers every other instruction itself.
#ifndef VECLIFT_BACKEND_HPP
#define VECLIFT_BACKEND_HPP

#include <memory>
#include <string>
#include <vector>

#include "veclift/codegen.hpp"
#include "veclift/ir.hpp"
#include "veclift/target.hpp"
#include "regalloc.hpp"

namespace veclift {

// Where argument i of a call lives at the call: a register of its class,
// or [sp + off] (outgoing area). For incoming arguments the stack offset
// is relative to the first stack argument.
struct ArgLoc {
  bool in_reg = false;
  int8_t reg = -1;
  int32_t off = 0;
  int bytes = 8;  // stack slot bytes (4 for i32 under Apple64)
};
// Fills out[i] for each argument type; returns the bytes of stack the
// caller reserves (stack arguments and shadow space, 16-byte aligned).
int32_t abi_args(const RegInfo& ri, const std::vector<Type>& types,
                 std::vector<ArgLoc>& out);

class Emitter {
 public:
  Emitter(const Target& t, const RegInfo& ri) : t_(t), ri_(ri) {}
  virtual ~Emitter() = default;

  void attach(const Function* fn, const Allocation* al) {
    fn_ = fn;
    al_ = al;
  }
  // Frame setup: callee-saved registers in al->used, sp lowered by
  // outgoing + al->frame_bytes (+ saves), 16-byte aligned.
  virtual void prologue(int32_t outgoing) = 0;
  // Restores and returns (the result is already in the return register).
  virtual void epilogue() = 0;
  // fp-relative offset of the first incoming stack argument: both frames
  // keep the caller's frame pointer and the return address below it.
  int32_t incoming_base() const { return 16; }

  // Asks for conditional branches that reach any label in the code, and
  // tells whether finish() failed for want of them.
  virtual void set_far_branches() {}
  virtual bool needs_far_branches() const { return false; }

  virtual int label() = 0;
  virtual void bind(int l) = 0;
  // Pads with no-ops to a multiple of bytes (a power of two) from the
  // start of the code, which exec.hpp places on a page boundary.
  virtual void align(int bytes) = 0;
  virtual void jump(int l) = 0;
  // Branches to l when the i32 value v is nonzero (or zero).
  virtual void branch(uint32_t v, bool if_nonzero, int l) = 0;
  // Whether branch_cmp can lower scalar Cmp `cmp` as a compare and one
  // conditional branch, without its i32 result.
  virtual bool can_branch_cmp(uint32_t cmp) const {
    (void)cmp;
    return false;
  }
  // Compares as Cmp `cmp` does and branches to l when the result is
  // if_true; only when can_branch_cmp(cmp).
  virtual void branch_cmp(uint32_t cmp, bool if_true, int l) {
    (void)cmp;
    (void)if_true;
    (void)l;
  }
  // Whether inst() can lower Select `sel` with the scalar Cmp `cmp` right
  // before it, which only `sel` reads, as a compare and branches, without
  // the Cmp's i32 result. inst() then reads fused_cmp(cmp).
  virtual bool can_select_cmp(uint32_t sel, uint32_t cmp) const {
    (void)sel;
    (void)cmp;
    return false;
  }
  void set_fused(const std::vector<uint8_t>* fused) { fused_ = fused; }
  bool fused_cmp(uint32_t id) const {
    return fused_ && id < fused_->size() && (*fused_)[id];
  }
  // Copies bytes (4, 8, 16 or 32) between two locations of class cls.
  // Register to register moves always copy the whole register. A load
  // from the slot that the last code stored from a register copies that
  // register instead (see Held).
  void move(Loc dst, Loc src, int cls, int bytes);
  virtual void call(const void* fn) = 0;
  // Puts v in general register r.
  virtual void load_imm(int r, uint64_t v) = 0;
  // Lowers one instruction other than Param, Call and terminators.
  virtual void inst(uint32_t id) = 0;
  virtual bool finish(Code& out, std::string* err) = 0;

  int scratch(int cls, int k) const { return ri_.scratch[cls][k]; }

 protected:
  // The instruction set's side of move(). Positions are in the emitter's
  // own unit (a64: words, x86-64: bytes).
  virtual size_t code_pos() const = 0;
  virtual size_t last_bind() const = 0;  // where the last label was bound
  virtual void emit_fail(const char* msg) = 0;
  // Builds the constant that instruction v defines in register r of class
  // cls, leaving the condition flags as they are.
  virtual void emit_imm(int r, uint32_t v, int cls) = 0;
  // Register copy: the whole register, except a 4-byte GP copy, which
  // zero-extends as a 4-byte load does.
  virtual void emit_reg_move(int d, int s, int cls, int bytes) = 0;
  // Load (or store) of register r from (or to) the stack slot.
  virtual void emit_mem_move(bool load, int r, Loc slot, int cls,
                             int bytes) = 0;

  const Inst& I(uint32_t v) const { return fn_->insts[v]; }
  const Loc& L(uint32_t v) const { return al_->loc[v]; }
  int vb(uint32_t v) const { return value_bytes(I(v).type, ri_); }
  // Operand v in a register of class 0 (G) or 1 (F): its own, or scratch
  // k after a reload.
  int G(uint32_t v, int k) {
    if (L(v).kind == Loc::Reg) return L(v).reg;
    const int s = scratch(0, k);
    move(Loc::r(s), L(v), 0, vb(v));
    return s;
  }
  int F(uint32_t v, int k) {
    if (L(v).kind == Loc::Reg) return L(v).reg;
    const int s = scratch(1, k);
    move(Loc::r(s), L(v), 1, vb(v));
    return s;
  }
  // Destination register for v and its write-back.
  int D(uint32_t v, int cls) const {
    return L(v).kind == Loc::Reg ? L(v).reg : scratch(cls, 0);
  }
  void W(uint32_t v, int r) {
    if (L(v).kind == Loc::Sp)
      move(L(v), Loc::r(r), reg_class(I(v).type), vb(v));
  }

  Target t_;
  RegInfo ri_;
  const std::vector<uint8_t>* fused_ = nullptr;
  const Function* fn_ = nullptr;
  const Allocation* al_ = nullptr;

 private:
  // A slot that the last emitted code stored from a register that still
  // holds the value. A load from the slot that follows at once copies the
  // register instead, so the value does not wait for the store to
  // forward. Only loads into other registers may come in between; any
  // other code, or a label bound since the store, ends it.
  struct Held {
    int reg = -1, cls = 0, bytes = 0;
    Loc::Kind kind = Loc::Sp;
    int32_t off = 0;
    size_t at = 0;
  } held_;
  // Whether held_ still describes the registers: nothing but loads into
  // other registers since the store, and no label bound after it.
  bool held_live() const {
    return held_.reg >= 0 && held_.at == code_pos() && last_bind() != held_.at;
  }
  bool reuse_held(int r, const Loc& slot, int cls, int bytes);
};

std::unique_ptr<Emitter> make_a64_emitter(const Target& t, const RegInfo& ri);
std::unique_ptr<Emitter> make_x64_emitter(const Target& t, const RegInfo& ri);

// Rewrites ops that the target lacks (FMA without FMA3, rounding without
// SSE4.1) into calls of exact C helpers. False when no helpers exist for
// t's calling convention.
bool legalize(Function& fn, const Target& t);
// The helper that legalize() calls for op (Fma, Floor, Ceil, Trunc, Round,
// RoundEven) on t, or null.
const void* legalize_helper(Op op, const Target& t);

}  // namespace veclift

#endif
