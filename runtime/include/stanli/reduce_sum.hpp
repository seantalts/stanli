#ifndef STANLI_REDUCE_SUM_HPP
#define STANLI_REDUCE_SUM_HPP

#include <stanli/graph.hpp>
#include <memory>
#include <mutex>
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

// Immutable child programs. Bindings name operands, never parent graph slots
// or mutable arena pointers. The kernel state owns all saved forward state.
struct ReduceSumSpec {
  struct Import {
    int slot = -1;
    int input = -1;
    int64_t offset = 0;
  };
  struct Shared {
    int slot = -1;
    int block = -1;
    int64_t offset = 0;
  };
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
  // A child is a graph (imports, shared) or, when `program` is set, a
  // StanLIR program whose one output is the partial sum (windows).
  struct Child {
    Graph graph;
    std::vector<std::pair<int, std::vector<double>>> fills;
    std::vector<Import> imports;
    std::vector<Shared> shared;
    std::shared_ptr<const ir::StanLirProgram> program;
    std::vector<Window> windows;
  };
  std::vector<Child> children;
  std::vector<std::vector<double>> blocks;
  // Each child bound once into an executor, which every chain's reduction
  // state copies. The copies share the child's program, index tables and
  // data, as chain clones of the outer graph do; each owns its values and
  // adjoints. The first reduction state builds them.
  mutable std::once_flag prototypes_built;
  mutable std::vector<std::unique_ptr<Executor>> prototypes;
};

void register_reduce_sum_kernel();
}  // namespace stanli
#endif
