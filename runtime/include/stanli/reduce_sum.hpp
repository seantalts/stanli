#ifndef STANLI_REDUCE_SUM_HPP
#define STANLI_REDUCE_SUM_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/parallel_chunk.hpp>
#include <cstdint>
#include <memory>
#include <vector>

namespace stanli {
namespace ir {
class ParForTeam;
struct StanLirProgram;
}  // namespace ir
// One context per concurrently evaluated chain. The caller participates;
// threads is the total concurrency, not the number of helper threads.
// Reuse across evaluations and reductions, but never concurrently. Children
// execute without this context, so nested reductions remain serial.
class ReduceExecutionContext {
 public:
  explicit ReduceExecutionContext(int threads);
  // A context for spare cores that the sampler found for a chain whose
  // threads_per_chain was left on auto (parfor_loop.hpp,
  // auto_threads_per_chain). Only outlined parallel loops (OP_PAR_FOR) may
  // use its team, and only after their measured cost passes
  // kParallelDispatchMinNs. reduce_sum and row kernels see no team and run
  // their fixed chunks in order on the chain's thread. The team's threads start
  // on the first call of team(), so a chain that never passes the gate
  // starts none.
  struct ParForOnly {};
  ReduceExecutionContext(int threads, ParForOnly);
  ~ReduceExecutionContext();
  ReduceExecutionContext(const ReduceExecutionContext&) = delete;
  ReduceExecutionContext& operator=(const ReduceExecutionContext&) = delete;
  int threads() const;
  // Whether this is a ParForOnly context.
  bool parfor_only() const;
  // A number that no other context of this process has had. A loop site
  // keeps its auto choice (parfor_loop.hpp) only for the context that it
  // made the choice under, and a new context may reuse a freed address.
  uint64_t id() const;
  // Whether team() has started the threads of a ParForOnly context (always
  // true for the other kind). For tests.
  bool team_started() const;
  // ParForTeam::run: every index once, the lowest failing index's exception.
  void run(size_t count, void* state, void (*work)(void*, size_t));
  // The chain's team, for the deterministic loops of stanlir_parfor.hpp.
  // On a ParForOnly context the first call starts the team; like every
  // other use of a context, it must come from the one thread that
  // evaluates the chain.
  ir::ParForTeam& team();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Immutable child programs. Bindings name operands, never parent buffers
// or mutable arena pointers. The kernel state owns all saved forward state.
struct ReduceSumSpec {
  // A window of operand `input` that a StanLIR child reads: `len` values
  // from `offset`, copied to position `at` of the child's flat input. An
  // active window takes the child's gradient. Each child has its own
  // windows, so they are whole windows (rows == false).
  using Window = ChildWindow;
  // A child: a StanLIR program whose one output is the partial sum, and
  // the windows of the operands that it reads.
  // Dynamic operand window marshalled into a child runner private buffers.
  // Parent adjoints are never written directly from worker threads; per-child
  // dyn_grads are accumulated in deterministic chunk order after ParFor joins.
  struct DynWindow {
    int input = -1;
    int dyn_slot = -1;
    int64_t offset = 0;
    int64_t len = 0;
    bool active = false;
  };
  struct Child {
    std::shared_ptr<const ir::StanLirProgram> program;
    std::vector<Window> windows;
    std::vector<DynWindow> dyn_windows;
  };
  std::vector<Child> children;
};

void register_reduce_sum_kernel();
}  // namespace stanli
#endif
