// MIR -> StanLIR.
//
// One lowerer serves every place that runs MIR: a whole model's log_prob and
// write_array (lower_mir_model), solver callbacks (ODE right-hand sides, DAE
// residuals, algebra systems, 1D integrands) and standalone functions. It
// writes structured StanLIR through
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

#include <stanli/data.hpp>
#include <stanli/function_view_shape.hpp>
#include <stanli/callback.hpp>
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
  // Dynamic container metadata (valid when is_dyn is true).
  bool is_dyn = false;
  uint8_t dyn_rank = 0;
  bool matrix_leaf = false;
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
  // View of each program output, parallel to the outputs.
  std::vector<OuterValue> out_views;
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
  // whether or not ModelLowerOptions::include_jacobian added it. Without
  // one, the programs for both settings are the same.
  bool jacobian_terms = false;
  // Whether any OP_RNG draw site was emitted during lowering.
  bool used_rng = false;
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
// (ModelLowerOptions::params_len).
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
struct ModelLowerOptions {
  const FunMap* funs = nullptr;
  bool in_write_array = false;
  // Permit `_rng` calls outside write_array (e.g., transformed data).
  bool allow_rng = false;
  // Suppress FnPrint statements (e.g., data-extent probes).
  bool suppress_print = false;
  // Bind concrete data values (including real containers) as known constants
  // so data-dependent control flow, indexing, and sizes fold at compile time.
  bool fold_reals = false;
  // CmdStan's jacobian__: whether log_prob adds the log Jacobian of each
  // parameter's change of variables, `jacobian +=` terms and the `_jacobian`
  // transforms' terms. False gives the density that CmdStan's optimize
  // maximizes by default. write_array never adds them.
  bool include_jacobian = true;
  // The caller's propto__, which `_lupdf` calls inherit.
  bool propto = true;
  // Refuse propto density calls whose dropped terms depend on autodiff types
  // unavailable during compile-time evaluation.
  bool refuse_propto = false;
  // A data-only integer read whose indices the region already resolved.
  std::function<bool(const mir::Expr&, long*)> extern_int;
  std::function<bool(const mir::Expr&, std::vector<long>*,
                     std::vector<int64_t>*)>
      extern_ints;
  // A data-only real scalar: a caller's variable, or a complete UDF call
  // (which handles recursion without inlining a call tree), evaluated once
  // by the host's compile-time evaluator. The region substitutes its known
  // integer locals first; it does not call the hook for an expression that
  // reads any other local.
  std::function<bool(const mir::Expr&, double*)> extern_real;
  // Refuses a program whose plain function has more ops than this before
  // reverse-mode AD runs, so an oversized body costs no adjoint (0: no
  // limit).
  size_t max_plain_ops = 0;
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
  // Raw DataMap lookup for FnReadData(dst, context__, "key") in prepare_data.
  std::function<bool(const std::string&, DataMap::Entry*)> read_data;
  // write_array: each FnWriteParam is a column, returned as the next
  // result and described in LowerResult::columns.
  bool write_columns = false;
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
  // Outline eligible loops into OP_PAR_FOR (both plain and data-segmented).
  // False skips outlining so loops execute inline when threads_per_chain == 1
  // is explicitly pinned.
  bool outline_parfor = true;
  // Bitmask of stanli::AblatePass flags to skip during compilation (0 = none).
  uint32_t ablate_passes = 0;
  UniqueRowStats* unique_row_stats = nullptr;
  // STANLI_DUMP_PASSES-style hook: called with each stage's name after it
  // runs (may be empty).
  std::function<void(const char*, const Module&, uint32_t)> after_stage;
  // Optional test/fuzzing hook: called on the lowered High-IR module before
  // optimization passes run (ignored for write_array).
  std::function<void(Module&, uint32_t)> pre_opt_hook;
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
                            const ModelLowerOptions& options,
                            const ModelPasses& passes);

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
using HigherOrderFn =
    std::function<bool(const mir::Expr&, RegionCalls&, RegionValue*)>;

LowerResult compile_callback(CallbackFamily family, const mir::FunDef& f,
                             const FunMap& funs, int n_y,
                             const std::vector<CallbackArg>& args,
                             bool values_only = false,
                             const HigherOrderFn& higher_order = {});

inline LowerResult compile_ode_callback(
    const mir::FunDef& f, const FunMap& funs, int n_y,
    const std::vector<CallbackArg>& args, bool values_only = false,
    const HigherOrderFn& higher_order = {}) {
  return compile_callback(CallbackFamily::Ode, f, funs, n_y, args, values_only,
                          higher_order);
}
// f(t, y, y', args...) -> vector[n_y]: inputs t, y, y', theta, x_r.
inline LowerResult compile_dae_callback(
    const mir::FunDef& f, const FunMap& funs, int n_y,
    const std::vector<CallbackArg>& args, bool values_only = false,
    const HigherOrderFn& higher_order = {}) {
  return compile_callback(CallbackFamily::Dae, f, funs, n_y, args, values_only,
                          higher_order);
}
// f(x, args...) -> vector[n_x]: solver ABI leads with dummy scalar t, then y
// (x), theta, x_r.
inline LowerResult compile_algebra_callback(
    const mir::FunDef& f, const FunMap& funs, int n_x,
    const std::vector<CallbackArg>& args, bool values_only = false,
    const HigherOrderFn& higher_order = {}) {
  return compile_callback(CallbackFamily::Algebra, f, funs, n_x, args,
                          values_only, higher_order);
}
// integrand(x, xc, args...) -> real: inputs x (as t), xc (as y, length 1),
// theta, x_r.
inline LowerResult compile_quadrature_callback(
    const mir::FunDef& f, const FunMap& funs,
    const std::vector<CallbackArg>& args, bool values_only = false,
    const HigherOrderFn& higher_order = {}) {
  return compile_callback(CallbackFamily::Quadrature, f, funs, 1, args,
                          values_only, higher_order);
}
// K_fun(args...) -> matrix[n, n]: dummy leading t, y (length 1 each),
// followed by theta, x_r.
inline LowerResult compile_covariance_callback(
    const mir::FunDef& f, const FunMap& funs, int n_theta,
    const std::vector<CallbackArg>& args, bool values_only = false,
    const HigherOrderFn& higher_order = {}) {
  return compile_callback(CallbackFamily::Covariance, f, funs, n_theta, args,
                          values_only, higher_order);
}

// Compiles a general user-defined Laplace likelihood ll_fun(theta, args...) ->
// real into preserved High-stage primal, JVP (RoF), and 2nd-order tangent
// (RoFoF) StanLIR programs without stan/math/rev.
struct LaplaceLlResult {
  bool ok = false;
  std::shared_ptr<const StanLirProgram> primal;
  std::shared_ptr<const StanLirProgram> jvp;
  std::shared_ptr<const StanLirProgram> h2;
  int64_t n_theta = 0;
  int64_t n_eta = 0;
  int64_t n_xr = 0;
  std::vector<double> x_r;
  int64_t theta_off = 0;
  int64_t eta_off = -1;
  int64_t xr_off = -1;
  int64_t jvp_v1_off = -1;
  int64_t h2_v1_off = -1;
  int64_t h2_v2_off = -1;
  int64_t primal_in_len = 0;
  int64_t jvp_in_len = 0;
  int64_t h2_in_len = 0;
  std::string why;
};

LaplaceLlResult compile_laplace_ll_programs(
    const mir::FunDef& f, const FunMap& funs, int n_theta,
    const std::vector<CallbackArg>& args, const std::vector<double>& x_r_in,
    bool need_h2, const HigherOrderFn& higher_order = {});

// Wraps function `fn` of `m` as a program: runs reverse AD on it when
// `gradient` is set, and otherwise only lays out its values. The caller
// fills in kind, ins and outs.
std::shared_ptr<StanLirProgram> make_program(std::shared_ptr<Module> m,
                                             uint32_t fn, bool gradient,
                                             bool multi_sweep);

// A standalone Stan function called with fixed integer arguments and fixed
// shapes. Real arguments become inactive live-ins, in graph order, named
// after their formals; integer arguments are compile-time constants. When
// `fold_reals` is true, concrete scalar/container argument values in
// `CallbackArg::reals` (in graph order) are bound as known constants instead
// of live-ins, enabling data-dependent return shapes and noncanonical integer
// mirrors to lower. Outputs match `f.results` (0 for void, 1 for ordinary,
// N for tuple-returning functions) in `out_views`; zero-length outputs are
// omitted from `program->outs`.
LowerResult compile_standalone_function(const mir::FunDef& f,
                                        const FunMap& funs,
                                        const std::vector<CallbackArg>& args,
                                        bool fold_reals = false,
                                        bool allow_rng = false,
                                        const HigherOrderFn& higher_order = {});

// One parameter leaf as transform_inits reads and writes it.
struct TransformInitsParam {
  std::string name;
  std::string key;
  std::vector<int64_t> dims;
  int64_t constrained_len = 1;
  int64_t free_len = 0;
  int leaf_rank = 0;
  // Offset into the supplied_in LiveIn when !omitted && constrained_len > 0.
  int64_t supplied_offset = 0;
  bool omitted = false;
};

struct TransformInitsOptions {
  const FunMap* funs = nullptr;
  std::vector<TransformInitsParam> params;
  int64_t total_supplied = 0;
  int64_t total_free = 0;
  bool partial = false;
  // A base_env (data / transformed data) variable: its view and values in
  // graph order. False for a name not in base_env.
  std::function<bool(const std::string&, OuterValue*, std::vector<double>*)>
      bind_data;
  // Unconstrained leaf size for a transform kind and leaf dimensions.
  std::function<int64_t(mir::Transform::Kind, const std::vector<int64_t>&)>
      free_leaf_size;
};

// Lowers stanc3's `transform_inits` section into a forward-only StanLIR
// program. Inputs are a single flat LiveIn of all supplied constrained
// parameters in graph order (when total_supplied > 0), followed by
// fallback_q (when partial && total_free > 0). Outputs are the free
// unconstrained slices in declaration / write order. Omitted parameters copy
// their fallback_q slice directly to outputs and materialize lazily via
// OP_INIT_CONSTRAIN only on a live read.
LowerResult lower_mir_transform_inits(const std::vector<mir::Stmt>& body,
                                      const TransformInitsOptions& options);

// Options for lowering a slice [start, end) of `prepare_data` statements
// (transformed data + data checks/loads) into a forward-only VM program.
struct PrepareDataOptions {
  const FunMap* funs = nullptr;
  bool allow_rng = true;
  bool suppress_print = false;
  bool fold_reals = false;
  bool propto = true;
  bool refuse_propto = true;
  std::function<bool(const std::string&, OuterValue*, std::vector<double>*)>
      bind_data;
  std::function<bool(const std::string&, DataMap::Entry*)> read_data;
  std::function<bool(const mir::Expr&, RegionCalls&, RegionValue*)>
      higher_order;
  // Optional: input variable names whose top-level Decl and direct FnReadData
  // statements are skipped (prebound fast path).
  const std::set<std::string>* skip_prebound_inputs = nullptr;
  // Optional: input variable names that may hydrate from read_data on an
  // uninitialized top-level Decl.
  const std::set<std::string>* input_names = nullptr;
  // Optional: compile-time integer evaluator used only during single-statement
  // recovery when an extent/index expression calls a non-folding op.
  std::function<bool(const mir::Expr&, long*)> fallback_int;
  WaRng* rng = nullptr;
};

struct PrepareDataOutput {
  std::string name;
  OuterValue view;
  bool known = false;
  std::vector<double> known_values;  // graph order, when known
  int output_index = -1;             // index into program->outs when !known
};

struct PrepareDataResult {
  bool ok = false;
  std::string why;
  // When !ok: absolute index in `body` of the statement that refused.
  size_t refused_stmt_index = 0;
  // True when !ok is a recoverable Lowerer refusal (eligible for chunk split
  // or compound-statement stepping) rather than a hard semantic error.
  bool recoverable_refusal = false;
  std::shared_ptr<const StanLirProgram> program;
  std::vector<PrepareDataOutput> outputs;
  bool used_rng = false;
  bool needs_run = false;
};

PrepareDataResult lower_mir_prepare_data(const std::vector<mir::Stmt>& body,
                                         size_t start, size_t end,
                                         const PrepareDataOptions& options);

// Options for evaluating a single MIR expression against host data/int
// bindings via StanLIR (with an O(1) constant-fold fast path that skips
// building a StanLirProgram/StanLirRunner when the expression folds cleanly).
struct EvalExprOptions {
  const FunMap* funs = nullptr;
  bool suppress_print = false;
  bool fold_reals = false;
  bool propto = true;
  bool refuse_propto = true;
  bool allow_rng = false;
  std::function<bool(const std::string&, OuterValue*, std::vector<double>*)>
      bind_data;
  std::function<bool(const mir::Expr&, RegionCalls&, RegionValue*)>
      higher_order;
  WaRng* rng = nullptr;
};

struct EvalExprResult {
  bool ok = false;
  std::string why;
  OuterValue view;
  std::vector<double> values;  // graph order
  bool used_rng = false;
};

EvalExprResult eval_mir_expr(const mir::Expr& e,
                             const EvalExprOptions& options);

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
