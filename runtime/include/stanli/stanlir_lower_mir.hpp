// MIR -> StanLIR.
//
// One lowerer serves every place that runs MIR: a whole model's log_prob and
// write_array (lower_mir_model), statement regions (lower_mir_island),
// solver callbacks (ODE right-hand sides, DAE residuals, algebra systems, 1D
// integrands) and standalone functions. It writes structured StanLIR through
// ir::Builder, runs reverse AD on it, and returns an immutable
// StanLirProgram (stanlir_runner.hpp).
//
// What the lowerer keeps from the register-program compiler that it
// replaced:
// - Static extents. Loops with bounds known at compile time unroll, so a
//   declaration sized by the loop variable gets a fixed size in each copy;
//   loops whose bounds are runtime values become a StanLIR For (or a While,
//   when the bound may change in the body or the body can leave early).
// - Kernel bindings. A call that is not a native scalar op calls its
//   registered kernel through the shared registries (builtin, density,
//   function), with the kernel's variant, idata and scratch sizing.
// - Static types. Overload-dependent rules come from the MIR, never from
//   dataflow: fmax/fmin and pow take their laws from the operands' adlevels,
//   densities their variant from density_call_plan with CmdStan's
//   instantiated types (mir::instantiated_autodiff). A live-in's kStaticVar
//   is the caller's OuterValue::static_var; it is independent of whether the
//   live-in receives an adjoint.
// - Deferred errors. A compile-time integer that raises (division by zero)
//   compiles to a Reject at that point, because the statement may never run.
//
// Control flow is structured: break, continue and return set carried flags,
// and the statements after one that may set a flag at run time run inside an
// If on the flags. A loop that can exit early is a While whose condition
// tests the flags (Fable A1.2).
//
// Anything outside the covered language returns ok == false with the reason,
// and compile_model refuses the model with it.
#ifndef STANLI_STANLIR_LOWER_MIR_HPP
#define STANLI_STANLIR_LOWER_MIR_HPP

#include <stanli/function_view_shape.hpp>
#include <stanli/mir.hpp>
#include <stanli/rhs_arg.hpp>
#include <stanli/stanlir_runner.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace stanli {
namespace ir {

// The view of a value the caller supplies: its logical shape, storage
// length, and how CmdStan types it. Arrays are stored outer-major with
// column-major matrix leaves, as graph slots are.
struct OuterValue {
  ViewKind kind = ViewKind::Flat;
  ViewKind leaf = ViewKind::Flat;
  int64_t len = 1;
  // A matrix's (or a matrix leaf's) rows and columns.
  int64_t rows = 0, cols = 0;
  // An array's extents, outer first, followed by its leaf's (a vector's
  // length, or a matrix's rows and columns).
  std::vector<int64_t> dims;
  bool is_int = false;
  // A derivative may reach the caller's value.
  bool active = true;
  // CmdStan holds it as a var.
  bool static_var = true;
};

// One CSV column of write_array (an FnWriteParam), in emission order: the
// variable the write names (empty when the optimizer replaced it), the
// literal index path of an element write (outermost first), how CmdStan
// names the columns of the written value's type, and its shape. The host
// names the column.
struct WriteColumn {
  enum class Naming { Scalar, Container, Matrix };
  std::string base;
  std::vector<int64_t> index;
  Naming naming = Naming::Container;
  OuterValue view;
  std::string raw;
};

struct LowerResult {
  bool ok = false;
  std::string why;  // when !ok
  std::shared_ptr<const StanLirProgram> program;
  // Islands: the view of each live-out, parallel to program->outs. A
  // live-out named kEmptyStatusPrefix + name is that local's empty status.
  std::vector<OuterValue> out_views;
  // Islands: outer integers (named in MirIslandOptions::known_ints) that
  // the region assigns and that hold one known value on every path. They
  // leave folded, as compile-time values, and not as live-outs.
  std::map<std::string, long> folded_ints;
  // Islands: parallel to program->ins. A live-in that the region reads only
  // at known positions takes just the window it reads: ins[k].len values
  // from this offset in the caller's value.
  std::vector<int64_t> in_offsets;
  // Parallel to program->ins: whether the live-in is such a window.
  std::vector<bool> in_windowed;
  // Whole-model write_array programs: each column, parallel to the outputs.
  std::vector<WriteColumn> columns;
  // Whole-model log_prob programs (ReduceSumPolicy): why each reduce_sum
  // that could run its chunks in parallel stays one serial call, the number
  // of chunks of each that does not, and a note for a serial compile.
  std::vector<std::string> reduce_sum_fallbacks;
  std::vector<int64_t> reduce_sum_chunks;
  std::string reduce_sum_notice;
  // Whole-model log_prob programs: whether the model has a Jacobian term
  // (a constrained parameter, `jacobian +=` or a `_jacobian` transform),
  // whether or not MirIslandOptions::include_jacobian added it. Without
  // one, the programs for both settings are the same.
  bool jacobian_terms = false;
  int restarts = 0;
};

// How a whole-model log_prob program lowers reduce_sum. Nothing here
// changes the program with the thread count: `threads` only selects which
// notes the caller gets, so a chain's draws do not depend on it.
struct ReduceSumPolicy {
  // Split a reduce_sum into chunk programs that one OP_REDUCE_SUM kernel
  // runs on the chain's team (reduce_sum.hpp). Off: one serial call.
  bool enabled = false;
  // The build can run workers within a chain (thread_safe_build).
  bool thread_safe = false;
  int threads = 1;
  // A chunk must have at least this much estimated work (0: no minimum).
  int64_t min_chunk_ns = 30000;
  int64_t max_chunks = 1024;
};

using FunMap = std::map<std::string, const mir::FunDef*>;

// The live-in name for the target accumulated before a region.
inline const std::string kTargetPrefix =
    "\x01"
    "target_prefix";

// The prefix of a live-in or live-out that carries a zero-size local's
// empty status (1.0 where no path so far assigned it, else 0.0): stanli
// gives such a local one size when it compiles, so a read where a branch on
// parameters left it unassigned stops the evaluation.
inline const std::string kEmptyStatusPrefix =
    "\x01"
    "empty:";

// A region value as a higher-order hook sees it: a StanLIR value, or a
// compile-time constant (kv, in graph order), and its shape.
struct RegionValue {
  ValueId v;
  OuterValue view;
  bool known = false;
  std::vector<double> kv;
};

// What the region lowerer offers the hook that retains a higher-order call
// (an ODE, DAE, algebra or quadrature solver) as a kernel call.
class RegionCalls {
 public:
  virtual ~RegionCalls() = default;
  // Lowers an argument of the call in the region.
  virtual RegionValue value(const mir::Expr& e) = 0;
  // Whether CmdStan instantiates the argument as a var here
  // (mir::instantiated_autodiff). Inside an inlined function a formal has
  // the type of the call's actual argument, so a formal that receives data,
  // transformed data or a literal is data, whatever its declaration.
  virtual bool autodiff(const mir::Expr& e) = 0;
  // The value as a StanLIR value; a known one becomes a constant.
  virtual ValueId materialize(const RegionValue& v) = 0;
  virtual Builder& builder() = 0;
  // A CallKernel on the kernel `opcode`, bound with these argument lengths,
  // `udata` as its payload.
  virtual RegionValue kernel(uint16_t opcode,
                             const std::vector<RegionValue>& args,
                             const OuterValue& out, uint8_t variant,
                             uint8_t adjoint_mask, std::vector<int32_t> idata,
                             std::shared_ptr<const void> udata,
                             const std::string& name) = 0;
  // `e` with each read of a known integer local of the region replaced by
  // its literal, so that the host can evaluate it: false when `e` reads
  // any other name that the region binds (an inlined function's formal, a
  // region local), whose value the host does not have.
  virtual bool literal(const mir::Expr& e, mir::Expr* out) = 0;
  // Abandons the region with this reason.
  [[noreturn]] virtual void refuse(const std::string& why) = 0;
  // Whether an error that the region always throws first precedes the
  // call: the call never runs, so it needs only a stand-in value.
  virtual bool unreachable() const = 0;
  // Whether no derivative leaves the call even when an argument is active:
  // it is inside a @vjp primal or pullback, or a @grad function's vg, whose
  // own derivative replaces it. A solver callback then runs a @vjp
  // function's primal alone (compile_ode_callback's values_only).
  virtual bool values_only() const = 0;
};

// The live-in that holds a whole-model program's unconstrained parameters
// (MirIslandOptions::params_len).
inline const std::string kParamsIn =
    "\x01"
    "params";

// One parameter read (a declaration with a read transform) in a whole-model
// program, as the host lays it out: the free values at `offset` in the
// parameter live-in, and the graph's constrain kernel (OP_CONSTRAIN_*) with
// its variant and idata. `opcode` 0 is the identity. The kernel's inputs
// are the free values, then `args` in order: a non-null expression is
// lowered in the program, a null one is the constant at the same position
// of `constants` (offset 0, multiplier 1).
struct ParamRead {
  int64_t offset = 0;
  int64_t raw_len = 0;
  // When not empty, the free values are not one window: their positions in
  // the parameter live-in, in order (a leaf of an array of tuples).
  std::vector<int32_t> gather;
  OuterValue con;
  uint16_t opcode = 0;
  uint8_t variant = 0;
  std::vector<int32_t> idata;
  std::vector<const mir::Expr*> args;
  std::vector<double> constants;
};

// What a lowering needs from the surrounding compiler: hooks into the MIR
// host and the options of one lowering.
struct MirIslandOptions {
  const FunMap* funs = nullptr;
  bool in_write_array = false;
  // CmdStan's jacobian__: whether log_prob adds the log Jacobian of each
  // parameter's change of variables, `jacobian +=` terms and the `_jacobian`
  // transforms' terms. False gives the density that CmdStan's optimize
  // maximizes by default. write_array never adds them.
  bool include_jacobian = true;
  // The caller's propto__, which `_lupdf` calls inherit.
  bool propto = true;
  // Inside a user function body that the caller is lowering: whether each
  // formal is a var, and whether locals are (ProgramCompiler::CallTypes).
  std::optional<std::map<std::string, bool>> formal_autodiff;
  bool locals_autodiff = true;
  // Compile-time integers the caller already knows.
  std::map<std::string, long> known_ints;
  // Real scalars the caller already knows and the region does not assign.
  std::map<std::string, double> known_reals;
  // A name the region reads that it did not declare: its value becomes a
  // live-in. Return false for an unknown name. A region that reads
  // target() asks for kTargetPrefix: the caller's target before the
  // region.
  std::function<bool(const std::string&, OuterValue*)> bind_extern;
  // A data-only integer read whose indices the region already resolved.
  std::function<bool(const mir::Expr&, long*)> extern_int;
  std::function<bool(const mir::Expr&, std::vector<long>*,
                     std::vector<int64_t>*)>
      extern_ints;
  // A data-only real scalar: a caller's variable, or a complete UDF call
  // (which handles recursion without inlining a call tree), evaluated once
  // by the host's data interpreter. The region substitutes its known
  // integer locals first; it does not call the hook for an expression that
  // reads any other local.
  std::function<bool(const mir::Expr&, double*)> extern_real;
  // A data-only call (real, or an integer array) that the lowerer has no
  // rule for, such as csr_extract_w of data: its values in graph order and
  // its view, evaluated once by the host's data interpreter. The same
  // substitution of known integer locals applies as for extern_real.
  std::function<bool(const mir::Expr&, OuterValue*, std::vector<double>*)>
      extern_value;
  // Outer locals that the region assigns but that have no value yet; the
  // region declares them (NaN, or INT_MIN for integers) as Stan does.
  std::map<std::string, OuterValue> undeclared_outer;
  // Those of them whose size is not known yet (an unsized declaration, such
  // as an inlined function's return value): the region's first whole
  // assignment decides it.
  std::set<std::string> deferred_outer;
  // Outer locals that enter the region empty and take a size from it: their
  // empty status starts at 1.
  std::set<std::string> entered_empty;
  // Outer locals whose empty status an earlier region left: the region reads
  // it as the live-in kEmptyStatusPrefix + name.
  std::set<std::string> empty_status_in;
  // The outer names that leave the region, in order. Empty: every outer
  // name the statement assigns, in the order it first assigns them.
  std::vector<std::string> live_out_names;
  // Region maps: keep loops with known bounds rolled (one For), rather than
  // unrolling them. A body that needs the loop variable as a compile-time
  // integer is then refused.
  bool roll_loops = false;
  // Keep only the statement's own loop rolled; loops inside it unroll as
  // usual. A region map takes this form when roll_loops refuses its body.
  bool roll_outer_loop = false;
  // Region maps that the program budget chooses: the loop adds each
  // iteration's target terms in order into one term, and the terms of all
  // iterations with CompensatedSum's grouping (pairwise_sum.hpp), as a sum
  // of more than kPlainSumMax terms is everywhere else.
  bool compensate_terms = false;
  // Refuses a program whose plain function has more ops than this before
  // reverse-mode AD runs, so an oversized body costs no adjoint (0: no
  // limit).
  size_t max_plain_ops = 0;
  // Refuses a program whose frame holds more value cells than this, counted
  // after container versions share storage, plus its largest adjoint array
  // (0: no limit): a backstop against a pathological unroll or a huge
  // local.
  int64_t max_plain_cells = 0;
  // Retains a higher-order call as a kernel call. Returns false for a call
  // that it does not handle, which the lowerer then refuses.
  std::function<bool(const mir::Expr&, RegionCalls&, RegionValue*)>
      higher_order;

  // --- whole-model programs (lower_mir_model)
  // When at least 0: the program's first live-in, kParamsIn, holds this
  // many unconstrained parameter values, and parameter reads lower through
  // read_param.
  int64_t params_len = -1;
  std::function<bool(const mir::Stmt&, ParamRead*)> read_param;
  // A caller's data variable: its view and its values in graph order. The
  // program reads it from Module::data_pool (an Arg), so the passes see the
  // values. False for a name that is not data.
  std::function<bool(const std::string&, OuterValue*, std::vector<double>*)>
      bind_data;
  // write_array: each FnWriteParam is a column, returned as the next
  // result and described in LowerResult::columns.
  bool write_columns = false;
  // A multiple assignment from a library call whose arguments are all data
  // (csr_extract, svd of data): the host evaluates it while it compiles and
  // returns each result's values in graph order, given the targets' views.
  std::function<bool(const mir::Stmt&, const std::vector<OuterValue>&,
                     std::vector<std::vector<double>>*)>
      fold_results;
  ReduceSumPolicy reduce_sum;
};

// The StanLIR passes that a whole-model program runs before reverse AD
// (lower_mir_model), in order: per-trip data tables, run_stanlir_passes,
// GLM gather fusion, and the interpreter's loop vectorization.
struct UniqueRowStats;

struct ModelPasses {
  bool enabled = true;
  bool vectorize_for_interp = false;
  // pass_unique_rows (stanlir_unique_row.hpp), and where it counts its
  // rewrites (may be null).
  bool unique_rows = true;
  UniqueRowStats* unique_row_stats = nullptr;
  // STANLI_DUMP_PASSES-style hook: called with each stage's name after it
  // runs (may be empty).
  std::function<void(const char*, const Module&, uint32_t)> after_stage;
};

// A whole model block as one program: log_prob (parameter reads with their
// Jacobians, transformed parameters and the model block) with a gradient,
// or write_array (parameter reads without Jacobians, transformed
// parameters and generated quantities) forward only. `outs` of a log_prob
// program are the constrained parameters in read order; of a write_array
// program, the columns in emission order. Jacobian terms are summed in read
// order into one term that is added to the target last, as CmdStan adds
// lp__ to its accumulator.
LowerResult lower_mir_model(const std::vector<mir::Stmt>& body,
                            const MirIslandOptions& options,
                            const ModelPasses& passes);

// A statement region (s) or a single value (e).
LowerResult lower_mir_island(const mir::Stmt* s, const mir::Expr* e,
                             const MirIslandOptions& options);

// One argument of a callback after its leading formals (rhs_arg.hpp)
// RhsArg. Real arguments pack in source order into theta (is_param) or x_r
// (data); integer arguments bind as compile-time constants unless is_param.
using CallbackArg = RhsArg;

// `values_only` says that no derivative of the solve leaves it
// (write_array, data, no active input, or inside a @vjp primal). A user
// @vjp callback, or a user @vjp function that the callback calls, then
// runs its primal alone, which the solver differentiates as the C++ backend
// does; otherwise it is refused, because a solver differentiates its
// callback itself. Stdlib pullbacks in the callback stay either way.
//
// f(t, y, args...) -> vector[n_y]: inputs t, y, theta, x_r. The program is
// multi-sweep: one forward, then a reverse sweep per output row.
LowerResult compile_ode_callback(const mir::FunDef& f, const FunMap& funs,
                                 int n_y, const std::vector<CallbackArg>& args,
                                 bool values_only = false);
// f(t, y, y', args...) -> vector[n_y]: inputs t, y, y', theta, x_r.
LowerResult compile_dae_callback(const mir::FunDef& f, const FunMap& funs,
                                 int n_y, const std::vector<CallbackArg>& args,
                                 bool values_only = false);
// f(x, args...) -> vector[n_x], called through the ODE convention on a
// definition with a leading time formal (algebra.hpp's
// with_leading_time). `f` must already have that formal.
LowerResult compile_algebra_callback(const mir::FunDef& f_with_time,
                                     const FunMap& funs, int n_x,
                                     const std::vector<CallbackArg>& args,
                                     bool values_only = false);
// integrand(x, xc, args...) -> real: inputs x (as t), xc (as y, length 1),
// theta, x_r.
LowerResult compile_quadrature_callback(const mir::FunDef& f,
                                        const FunMap& funs,
                                        const std::vector<CallbackArg>& args,
                                        bool values_only = false);

// Wraps function `fn` of `m` as a program: runs reverse AD on it when
// `gradient` is set, and otherwise only lays out its values. The caller
// fills in kind, ins and outs.
std::shared_ptr<StanLirProgram> make_program(std::shared_ptr<Module> m,
                                             uint32_t fn, bool gradient,
                                             bool multi_sweep);

// A standalone Stan function called with fixed integer arguments and fixed
// shapes. Real arguments become inactive live-ins, in graph order, named
// after their formals; integer arguments are compile-time constants. The
// one output, "result", holds the return value in graph order, and
// out_views[0] describes its shape.
LowerResult compile_standalone_function(const mir::FunDef& f,
                                        const FunMap& funs,
                                        const std::vector<CallbackArg>& args);

// Whether a callback program may take the solvers' direct RK adjoint path,
// which replays the double forward against a var evaluation and so needs
// every op to round exactly as the var overload does: no kernel calls (a
// kernel's double and var overloads may group differently), no Table unary
// outside the core list, no fmax/fmin, and in-order reductions only. Fails
// closed; `why` names the first op refused.
bool exact_direct_callback(const StanLirProgram& program, std::string* why);

// A part of a stdlib density (stdlib_mir.hpp: StdlibDensity) that a pass
// or a tool lowers into a function that it is building: the arguments, and
// what the stdlib intrinsics give.
struct StdlibPartCall {
  // The functions that the part's calls name (StdlibDensity::funs).
  const std::map<std::string, const mir::FunDef*>* funs = nullptr;
  // One value per formal: an I32 for an int, an F64 for a real.
  std::vector<ValueId> args;
  // The arguments that are autodiff, as bits (for Stage::Data propto pruning).
  uint32_t autodiff = 0;
  bool propto = false;
  // stanli_idx(): an I32 value, or invalid for 0.
  ValueId idx;
};

// Lowers the body of `f`, a stdlib function or a part of one, into the
// current region of `b`, in function `fn`, and returns its result (invalid
// for a void function). What the lowering refuses is a defect of the
// stdlib function, which throws std::logic_error.
ValueId lower_stdlib_part(Builder& b, uint32_t fn, const mir::FunDef& f,
                          const StdlibPartCall& call);

enum class AdditivePruneMode : uint8_t {
  DropIfDisjoint = 0,
  DropIfTouches = 1,
};

// Prunes top-level additive sub-expressions from scalar F64 `result` over the
// ops emitted in `b.current_region()` from `start_op` onward.
// - DropIfDisjoint: drops finite terms with (dep & mask) == 0.
// - DropIfTouches: drops terms with (dep & mask) != 0.
// Returns invalid ValueId{} if all additive terms were pruned (meaning 0.0).
ValueId prune_additive_terms(
    Module& m, Builder& b, size_t start_op, ValueId result,
    const std::vector<std::pair<ValueId, uint32_t>>& seed_deps, uint32_t mask,
    AdditivePruneMode mode);

}  // namespace ir
}  // namespace stanli

#endif
