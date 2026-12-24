// Compiling a Function to machine code for a Target.
#ifndef VECLIFT_CODEGEN_HPP
#define VECLIFT_CODEGEN_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "veclift/ir.hpp"
#include "veclift/target.hpp"

namespace veclift {

struct Code {
  Target target;
  std::vector<uint8_t> bytes;  // the function starts at offset 0
  // Win64: the UNWIND_INFO for the function (exec.hpp registers it with
  // RtlAddFunctionTable); prologue_bytes is its SizeOfProlog.
  std::vector<uint8_t> unwind;
  // Required entry alignment when packing multiple Code blobs into one slab
  // (max of 64 for literal pools and CompileOptions::loop_align).
  uint16_t entry_align = 64;
  // Statistics.
  int spills = 0;
  int frame_bytes = 0;
  // The register allocator's estimate of the memory accesses that values
  // live across calls cost (saves, reloads and stack slot accesses), each
  // weighted by 8^(loop depth) of its block and 1/64 in cold blocks.
  double call_cost = 0;
  // Its estimate of what spilled values cost: their uses and definitions,
  // weighted the same way, each a stack access.
  double spill_cost = 0;
  // The moves that pass block arguments to block parameters on
  // control-flow edges, and the same weighted by how often each edge runs:
  // the weight of the less frequent of its two blocks, as above. Each
  // register or stack copy counts once (a memory-to-memory copy twice, a
  // cycle broken through a scratch register once more); building a
  // constant counts once, however many instructions it takes.
  int edge_moves = 0;
  double edge_cost = 0;
};

// Loop passes of the optimizer (on by default; off to measure them).
struct OptOptions {
  // Loop-invariant loads and pure ops move to the preheader.
  bool hoist = true;
  bool promote = true;  // memory words live in registers across a loop
  // compile() only: values that a loop defines and later code reads leave
  // it through parameters of its exit blocks, so that the register
  // allocator's intervals end with the loop.
  bool exits = true;
  // The most words that promotion keeps in registers around one loop, per
  // register class (0: general purpose, 1: FP/vector), the most accessed
  // first. Negative: the default, which is half of the target's
  // allocatable registers in compile(), 64 in compile_wasm() (WebAssembly
  // locals are not registers), and 12 in optimize() alone.
  // Last, so that positional initializers such as {true, true, false}
  // keep their meaning.
  int promote_budget[2] = {-1, -1};
};

struct CompileOptions {
  bool optimize = true;
  OptOptions passes;
  // Testing aid: when nonzero, register allocation shuffles and shrinks
  // its register order and ignores hints at random (slower code that
  // reaches every operand-aliasing and spill path).
  uint64_t regalloc_stress = 0;
  // Testing aid: emit every conditional branch in the long form that
  // functions over 1 MB of a64 code need.
  bool far_branches = false;
  // Each hot loop header starts at a multiple of this many bytes (a power
  // of two; 0 or 1: no padding; -1: the target's default).
  int loop_align = -1;
  // Testing/verification aid: verify the IR after optimize(), legalize() and
  // close_loops(), and verify the register allocation after allocate().
  bool verify_each = false;
};

struct CompileTimes {  // microseconds per phase (filled when non-null)
  double verify = 0, opt = 0, regalloc = 0, emit = 0;
};

// Verifies, optimizes (a copy of) fn, allocates registers and emits code.
// False with err when fn fails verify() or the target cannot encode it.
bool compile(const Function& fn, const Target& t, Code& out, std::string* err,
             const CompileOptions& opt = {}, CompileTimes* times = nullptr);

// The optimizer alone (in place): constant folding, IEEE-exact algebraic
// identities, dominator-scoped value numbering, local store-to-load
// forwarding, loop-invariant code motion, scalar promotion, dead code and
// unreachable block removal.
void optimize(Function& fn, const OptOptions& opt = {});

}  // namespace veclift

#endif
