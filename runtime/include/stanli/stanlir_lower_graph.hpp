// The outer graph as one StanLIR program (StanLIR milestone 4, part 1).
//
// lower_graph turns a prepared top-level Graph (log_prob with its gradient,
// or a forward-only write_array graph) into a ProgramKind::Graph program:
//
// - a Fwd function (WriteArray for a forward-only graph) that runs the graph
//   ops in order, and a Bwd function that runs their pullbacks in reverse;
// - one StanLIR value per graph slot. A slot that the graph writes in place
//   or that a forward-only graph reuses keeps one value and one storage
//   offset, so the program is in the executor's storage form, not SSA, and
//   no StanLIR pass runs on it;
// - native ops (Binary, Unary, Cmp, Select) for the scalar graph ops whose
//   value and pullback StanLIR computes exactly as the graph kernel does:
//   add, subtract, multiply, negate, the scalar unary table, comparisons
//   and select (native_op_of in the .cpp gives the proof); every other op is
//   a prebound CallKernel leaf on its registered kernel, including OP_LOOP,
//   OP_ISLAND (which runs its own StanLIR region in its own runner) and
//   OP_REDUCE_SUM.
//
// The layout is the graph executor's, unchanged: parameters first in the
// value arena, written slots after them (reused by liveness in a
// forward-only graph), unwritten slots in one data buffer that copies can
// share, packed adjoints with parameters first, and per-op scratch that
// keeps each op's 64-byte phase. A GraphRunner binds one KernelCtx per site
// to those buffers once; kernels then read and write slots in place, and no
// tensor is copied between the graph and StanLIR.
//
// A GraphRunner is one activation of the program: its own values, adjoints,
// scratch, contexts and KernelStates. Executor copies share the program and
// own a runner each. The runner runs the program's regions either through
// the StanLIR interpreter (interpret) or, by default, through a dispatch
// plan that it compiles from the same regions at bind time: a list of bound
// kernel calls and runs of scalar micro-ops, the straight-line form of the
// interpreter. The two compute the same bits; tests check that.
#ifndef STANLI_STANLIR_LOWER_GRAPH_HPP
#define STANLI_STANLIR_LOWER_GRAPH_HPP

#include <stanli/graph.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stanli {
namespace ir {

struct GraphLowerOptions {
  // Lower the scalar ops that StanLIR computes exactly to native ops. Off
  // makes every op a CallKernel leaf (STANLI_STANLIR_GRAPH_NATIVE=0 also
  // turns it off), which tests use as the reference.
  bool native_ops = true;
};

// The graph with its bound layout, and how each site of the module binds.
struct GraphProgram {
  Graph graph;  // slot offsets are final
  bool forward_only = false;
  int64_t n_params = 0;
  int64_t n_values = 0;    // the executor's value arena
  int64_t n_temps = 0;     // interpreter temporaries after it (adjoint reads)
  int64_t n_data = 0;      // shared, unwritten slots
  int64_t n_adjoints = 0;  // packed, parameters first
  int64_t n_scratch = 0;
  std::vector<int64_t> data_offsets;     // per slot; -1 unless shared data
  std::vector<int64_t> adjoint_offsets;  // per slot; -1 when it has none
  std::vector<uint8_t> written;          // per slot
  std::vector<uint8_t> borrowed;         // per slot; empty when none
  int64_t result_adjoint_offset = -1;
  // An op at or above OP_GEMM_BLAS runs under a ParallelBlasScope.
  bool accelerated_ops = false;
  // Module::sites[k] binds graph op site_op[k] with its scratch at
  // site_scratch[k].
  std::vector<uint32_t> site_op;
  std::vector<int64_t> site_scratch;
  // Per native op of the module (by module op index, kNone otherwise): the
  // graph op it came from. Forward natives and their pullbacks both map.
  std::vector<uint32_t> native_op;
  size_t n_native = 0;
  uint32_t fwd_fn = kNone;
  uint32_t bwd_fn = kNone;  // kNone for a forward-only graph
};

// Lowers `g` (after compact_idata). `borrowed` marks, per slot, an unwritten
// slot whose storage the caller supplies; empty means none. Throws what the
// executor threw for an invalid graph: std::invalid_argument for a bad
// result slot or borrow, std::runtime_error naming an unregistered opcode,
// std::length_error for an arena that overflows, std::logic_error for a
// cached primal before its source.
std::shared_ptr<const StanLirProgram> lower_graph(
    Graph g, std::vector<uint8_t> borrowed = {}, GraphLowerOptions opt = {});

// The interpreter backend of a ProgramKind::Graph program.
std::unique_ptr<RunnerBackend> make_graph_backend(
    std::shared_ptr<const StanLirProgram> program);

class GraphRunner final : public RunnerBackend {
 public:
  // One dispatch step of the forward plan: a bound kernel call, or (fn
  // null) the next run of forward micro-ops.
  struct FwdStep {
    void (*fn)(KernelCtx&);
    KernelCtx* ctx;
  };
  // One step of the reverse plan: a bound pullback, or (fn null) the next
  // run of backward micro-ops.
  struct BwdStep {
    void (*fn)(KernelCtx&);
    KernelCtx* ctx;
    const double* out2_adj;  // null when the op has no second output
  };
  // Bytes a runner keeps per graph op for its program, beside its arenas:
  // one context, one forward step and, unless the graph only runs forward,
  // one backward step. Executor::program_bytes uses it.
  static int64_t bytes_per_op(bool forward_only) {
    return (int64_t)(sizeof(KernelCtx) + sizeof(FwdStep)) +
           (forward_only ? 0 : (int64_t)sizeof(BwdStep));
  }

  explicit GraphRunner(std::shared_ptr<const StanLirProgram> program);
  GraphRunner(const GraphRunner&) = delete;
  GraphRunner& operator=(const GraphRunner&) = delete;

  const GraphProgram& graph_program() const { return *g_; }

  // Binds every context to the runner's arenas, `data` (the shared
  // unwritten slots) and `borrowed` (per slot; empty for none), creates the
  // kernel states and compiles the plans. Call once, before anything runs.
  void bind(const double* data, const std::vector<const double*>& borrowed);
  // Points every input that reads shared data at `data` instead.
  void rebind_data(const double* data);
  // Points every input that reads `slot` (unwritten) at `data`.
  void rebind_input(int slot, const double* data);
  // A copy's state: the values and each kernel state of `src`.
  void copy_state_from(const GraphRunner& src);

  double* values() { return values_.data(); }
  double* slot_data(int slot) const;
  // Runs the forward function with `state` as the evaluation state.
  void run_forward(const EvalState& state);
  // Runs the reverse function seeded with `seed` on the result; writes the
  // parameter gradient. Needs a successful run_forward; the caller gates it.
  void run_reverse(double seed, double* grad, ReduceExecutionContext* reduce);
  // run_forward(state), then run_reverse(1, grad, state.reduce): one call
  // for the gradient's two sweeps. Returns the scalar result.
  double run_gradient(const EvalState& state, double* grad);

  // Interpret the regions instead of running the compiled plans (tests,
  // and STANLI_STANLIR_GRAPH_INTERP=1).
  void set_interpret(bool on) { interpret_ = on; }
  bool interpreting() const { return interpret_; }

  // Profiling: per opcode calls, forward and backward nanoseconds and
  // output elements. Off by default.
  void set_profile(bool on);
  std::string profile_report() const;

  size_t fused_backward_ops() const { return fused_.size(); }
  // The executor's value arena; the interpreter's temporaries after it are
  // counted only by storage_bytes.
  int64_t value_storage_size() const { return g_->n_values; }
  int64_t adjoint_storage_size() const { return (int64_t)adjoints_.size(); }
  int64_t scratch_storage_size() const { return (int64_t)scratch_.size(); }
  int64_t storage_bytes() const;

  // RunnerBackend. The graph executor drives the runner directly; these
  // give the generic interface the same meaning: `in` is the parameter
  // vector (copied unless it is values()), the result is the result slot.
  Engine engine() const override { return Engine::Interp; }
  double forward(const double* in, double* out) override;
  void reverse(const double* out_adj, double lp_adj, double* in_adj) override;
  int64_t n_inputs() const override { return g_->n_params; }
  double forward_values(const double* in, double* out) override;
  void write_array(const double* in, double* out, WaRng* rng) override;
  void set_print_sink(std::string*) override {}
  GraphRunner* as_graph() override { return this; }

 private:
  struct ProfEntry {
    int64_t calls = 0;
    int64_t fwd_ns = 0;
    int64_t bwd_ns = 0;
    int64_t elems = 0;
  };
  // A pullback that runs as micro-ops: its context and how to rebuild them.
  struct FusedOp {
    const KernelCtx* ctx;
    CachedMicroFn fn;
    uint16_t opcode;
  };
  struct MicroRun {
    uint32_t begin, end;
    uint32_t at;  // the run's step in its plan
  };
  struct FwdMicroRange {
    const FwdMicro* begin;
    const FwdMicro* end;
  };
  // The forward step of a run of micro-ops; its context's udata is the
  // run's FwdMicroRange.
  static void run_fwd_micro_step(KernelCtx& ctx);

  KernelCtx make_ctx(const stanli::Op& op, int64_t scratch_offset) const;
  KernelCtx native_ctx(const stanli::Op& op) const;
  void compile_plans();
  void refresh_micros();
  void load_params(const double* in);
  double result() const;
  int32_t interpret_fn(uint32_t fn);
  void run_forward_plan();
  void run_forward_profiled();
  void run_reverse_plan();
  void run_reverse_profiled();
  void reverse_sweep();

  std::shared_ptr<const StanLirProgram> program_;
  const GraphProgram* g_;
  const Module* m_;
  std::vector<double> values_;  // n_values, then n_temps
  std::vector<double> adjoints_;
  std::vector<double> scratch_;
  const double* data_ = nullptr;
  std::vector<const double*> borrowed_;
  // One per module site, then one per native op (indexed by native_ctx_of_).
  std::vector<KernelCtx> ctxs_;
  std::vector<uint32_t> native_ctx_of_;  // module op -> ctxs_ index
  std::vector<std::unique_ptr<KernelState>> states_;
  std::vector<KernelState*> state_ptrs_;  // per site
  std::vector<const void*> site_fns_;
  EvalState eval_;
  IrFrame frame_;
  bool interpret_ = false;

  std::vector<FwdStep> fwd_;
  std::vector<FwdMicro> fwd_micro_;
  std::vector<MicroRun> fwd_runs_;
  std::vector<FwdMicroRange> run_ranges_;
  std::vector<KernelCtx> run_ctxs_;
  std::vector<uint16_t> fwd_opcode_;  // parallel to fwd_; profiling
  std::vector<BwdStep> bwd_;
  std::vector<BwdMicro> micro_;
  std::vector<MicroRun> micro_runs_;
  std::vector<FusedOp> fused_;
  std::vector<uint16_t> bwd_opcode_;  // parallel to bwd_; profiling
  bool profile_ = false;
  std::vector<ProfEntry> prof_;
};

}  // namespace ir
}  // namespace stanli

#endif
