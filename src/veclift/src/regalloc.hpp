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
// Each value first tries registers that save moves. A block parameter
// tries its arguments' registers, from the edges that run most often. Any
// other value tries the register of the parameter that it is passed to,
// when that is already placed (so a loop's next value takes its header
// parameter's register), then that of an operand that dies at it (on
// x86-64 an instruction overwrites its first operand). compile() first
// runs close_loops, so that a loop's values do not stay live through the
// loop because code after it reads them.
//
// Values live across a call compete for the callee-saved registers that
// are wide enough for their type (AArch64 preserves only the low 64 bits
// of v8-v15; Win64 only the low 128 bits of xmm6-15). The allocator gives
// them to the set of such values that saves the most, weighted by how
// often each call runs, with no more values at any point than there are
// registers (pick_intervals). A value without one takes a caller-saved
// register that the code generator saves to a slot (save_slot) and
// reloads after each call, or a stack slot when that is cheaper. Where
// more values are live than there are registers, such a value competes
// for a register with what it saves over its stack slot once it is saved
// around its calls; a value that no callee-saved register can hold, and
// that saving would cost more than its slot, goes to its slot directly.
// A value that holds a callee-saved register but loses that competition
// gives the register up, so that it does not keep out the values that
// win. The save
// is a store before each call, or one store where the value is defined
// when that runs less often than the calls. A constant that would be
// spilled, or saved around calls, is instead built again where it is used
// (Loc::Imm), when that needs no register besides its destination. So
// is an alloca, a splat of a constant, and an Add of a register and an
// immediate whose register outlives it (remat_inst), unless a branch or
// call passes it on; where the scan must spill, these go first.
#ifndef VECLIFT_REGALLOC_HPP
#define VECLIFT_REGALLOC_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "veclift/ir.hpp"
#include "veclift/target.hpp"

namespace veclift {

struct Loc {
  // Sp/Fp: [sp/fp + off]. Imm: the value that instruction `off` defines,
  // built in place (remat_inst; only ever a move's source).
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
  // Per value: a Cmp that the instruction right after it lowers
  // (can_fuse_cmp). It has no location; the code generator emits nothing
  // for it, and its operands live until that instruction.
  std::vector<uint8_t> fused;
  // Per block: the header of a natural loop, and not cold.
  std::vector<uint8_t> loop_head;
  // Per block: how often it runs, 8^(loop depth), and 1/64 of that in cold
  // blocks.
  std::vector<double> freq;
  std::vector<Loc> loc;  // per value
  std::vector<int32_t>
      save_slot;  // per value: sp offset when saved around calls, else -1
  std::vector<int32_t> alloca_off;  // per Alloca value: sp offset
  // Per call instruction id: values to reload after it, and to store
  // before it unless save_at_def.
  std::vector<std::vector<uint32_t>> call_saves;
  // Per value: its save slot is written once, right after its definition
  // (or, for a block parameter, at the start of its block).
  std::vector<uint8_t> save_at_def;
  uint32_t used[2] = {0, 0};  // registers assigned, per class
  int32_t frame_bytes = 0;    // spill, save and alloca area, from base
  int nspilled = 0;
  // What the values live across calls cost in memory accesses, weighted by
  // how often their blocks run (see Code::call_cost).
  double call_cost = 0;
  // The weighted uses and definitions of spilled values (Code::spill_cost).
  double spill_cost = 0;
};

// Whether the emitters encode operand b of `in` in the instruction: an
// integer constant b of an Add, Sub, Cmp or shift that fits the immediate
// form (a64: |b| < 4096, x86-64: 32 bits; shifts: 0 <= b < width). Such
// an operand needs no register. *v gets its value.
bool imm_b(const Function& fn, const Inst& in, const RegInfo& ri,
           int64_t* v = nullptr);

// How a move can build the value that `in` defines in its destination
// register alone, without changing the condition flags (Loc::Imm): a
// constant; an Alloca (sp + its offset); a Vsplat of a constant (x86-64:
// from a literal; AArch64: only zero, movi, or an fmov immediate); or
// Add(base, k) for a k that
// imm_b encodes (lea, or add/sub immediate), reading base from its own
// location: a register or another such value, or also a slot for an Add
// that x86-64 folds into addresses (addr_fold). The allocator decides
// which values it builds this way (allocate()).
enum class Remat : uint8_t { None, Const, Alloca, Splat, Add };
Remat remat_inst(const Function& fn, const Inst& in, const RegInfo& ri);

// Whether x86-64 may fold Add `in` = base + k (an i64, k an imm_b
// immediate, base not itself an Add) into the memory operands of the
// loads and stores that use it, as [base + index << scale + k + disp].
// The allocator folds such an Add when loads and stores are its only
// uses, and it is not a store's stored value: the Add then has no
// interval and no code (Loc::Imm), and each access reads base in its
// place. An access whose displacement would not fit in 32 bits builds
// the Add in a scratch register instead (lea), which reads base there
// too.
bool addr_fold(const Function& fn, const Inst& in, const RegInfo& ri);

// Whether the emitters lower Cmp `cmp`, which `user` (the instruction
// right after it) alone reads, together with `user`, without the Cmp's
// i32 result: a scalar compare that sets the flags, then a conditional
// branch (BrCond, TrapIf) or a select on them. Every Select fuses on
// AArch64 (csel, fcsel, or a mask from csetm). x86-64 selects integers
// with one cmov, which tests one condition code, and other types with a
// branch; an f64 Eq or Ne compare needs two codes (ZF and PF), so an
// integer Select does not fuse with one.
bool can_fuse_cmp(const Function& fn, const Inst& user, uint32_t cmp,
                  const RegInfo& ri);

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

// From intervals (start[i], end[i]) with benefits w[i], picks a subset of
// largest total benefit in which no more than k intervals overlap at any
// point (intervals that only touch do not overlap). Intervals with
// start >= end or w <= 0 are never picked. Exact: a min-cost flow over the
// interval graph, solved separately for each group of intervals that
// overlap one another (a group with no more than k intervals is picked
// whole). The input need not be sorted; input sorted by start skips a
// sort.
std::vector<uint8_t> pick_intervals(const std::vector<int32_t>& start,
                                    const std::vector<int32_t>& end,
                                    const std::vector<double>& w, int k);

// Loop-closed SSA (opt.cpp): a use of a value after a loop that defines
// it reads a new parameter of the loop's exit block instead, wherever that
// block is entered by its one edge and dominates the use. Intervals are
// hulls in layout order, so this ends a loop's values with the loop.
void close_loops(Function& fn);

// Allocates fn's values. Slots start at sp + base (the outgoing argument
// area lies below). A nonzero stress seed randomizes the choices (tests).
bool allocate(const Function& fn, const RegInfo& ri, int32_t base,
              Allocation& out, std::string* err, uint64_t stress = 0);

// Independently verifies an Allocation against fn's exact block liveness:
// block layout coverage, valid locations, no overlapping simultaneously live
// physical registers or stack slots, valid Loc::Imm rematerializations, and
// preservation of values live across calls.
bool verify_allocation(const Function& fn, const RegInfo& ri, int32_t base,
                       const Allocation& al, std::string* err);

}  // namespace veclift

#endif
