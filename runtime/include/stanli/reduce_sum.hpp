#ifndef STANLI_REDUCE_SUM_HPP
#define STANLI_REDUCE_SUM_HPP

#include <stanli/kernel_types.hpp>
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
  ~ReduceExecutionContext();
  ReduceExecutionContext(const ReduceExecutionContext&) = delete;
  ReduceExecutionContext& operator=(const ReduceExecutionContext&) = delete;
  int threads() const;
  // ParForTeam::run: every index once, the lowest failing index's exception.
  void run(size_t count, void* state, void (*work)(void*, size_t));
  // The chain's team, for the deterministic loops of stanlir_parfor.hpp.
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
  // active window takes the child's gradient.
  struct Window {
    int input = -1;
    int64_t offset = 0;
    int64_t len = 0;
    int64_t at = 0;
    bool active = false;
  };
  // A child: a StanLIR program whose one output is the partial sum, and
  // the windows of the operands that it reads.
  struct Child {
    std::shared_ptr<const ir::StanLirProgram> program;
    std::vector<Window> windows;
  };
  std::vector<Child> children;
};

void register_reduce_sum_kernel();
}  // namespace stanli
#endif
