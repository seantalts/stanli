// The model compiler: portable or legacy transformed-MIR text -> one StanLIR
// program for log_prob and one for write_array, sized against a concrete
// dataset. Unsupported constructs raise CompileError naming the construct.
//
// Generated lower/upper checks keep their source phase: prepare_data checks
// run at construction, while log_prob/write_array checks stay ordered
// effects of the programs.
#ifndef STANLI_COMPILE_HPP
#define STANLI_COMPILE_HPP

#include <stanli/data.hpp>
#include <stanli/init_interp.hpp>
#include <stanli/message.hpp>
#include <stanli/mir.hpp>
#include <functional>

#include <stanli/stanlir_model_runner.hpp>

#include <optional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <memory>

namespace stanli {

namespace ir {
struct UniqueRowStats;
}

struct CompileError : std::runtime_error {
  explicit CompileError(const std::string& what) : std::runtime_error(what) {}
};

// Stan Math rejecting the model's values, found while compiling: an index
// out of range or a size mismatch that CmdStan reports at run time. `error`
// is the class Stan Math's check throws. A CompileError, so every fallback
// that catches one still does.
struct StanMathCompileError : CompileError {
  StanMathCompileError(MessageError error, const std::string& what)
      : CompileError(what), error(error) {}
  MessageError error;
};

struct CompiledModel {
  ModelProgram program;
  std::vector<std::string> param_names;  // declaration order (flat)
  // Output variables that carry declaration annotations, by name, in
  // declaration order; unannotated variables are absent.
  std::vector<std::pair<std::string, std::vector<std::string>>> annotations;
  // Constrained value of each parameter, readable from the executor after a
  // forward pass (slot of the post-transform value).
  struct ParamView {
    // How CmdStan spells this variable's CSV columns. A scalar is written
    // bare; a container is always indexed, even at length one (`vector[1] v`
    // is v.1, not v); a matrix carries row and column indices in the
    // column-major order its storage already has -- m.1.1, m.2.1, m.1.2.
    enum class Naming { Auto, Scalar, Container, Matrix };

    std::string name;
    int slot;
    int64_t len;
    Naming naming = Naming::Auto;  // Auto: bare at length 1, indexed above
    int64_t rows = 0;              // Matrix only
    // A declaration-level view carries its full logical shape. Stan writes
    // the first logical index fastest, while the arena keeps arrays
    // outer-major and an innermost matrix column-major. Write-array views are
    // already peeled to one emitted value and leave this empty.
    std::vector<int64_t> dims;
    bool matrix_storage = false;  // the final two dims form a matrix
    // A write-array view of one element of an array: the declared variable
    // and the element's 1-based index path, outermost first. Empty when the
    // view is a whole variable.
    std::string variable;
    std::vector<int64_t> index;
    // The variable holding the values, when it is not `name`: a tuple
    // parameter's leaf `tp.1` is named `tp:1`.
    std::string binding;
    const std::string& key() const { return binding.empty() ? name : binding; }
    // Empty means identity. Nonidentity permutations are prepared once while
    // compiling the concrete model, so serialization performs one indexed
    // copy per value with no per-draw division or allocation.
    std::vector<int64_t> storage_order;

    void set_serial_layout(std::vector<int64_t> logical_dims,
                           bool innermost_matrix) {
      dims = std::move(logical_dims);
      matrix_storage = innermost_matrix;
      storage_order.resize((size_t)len);
      bool identity = true;
      for (int64_t serial = 0; serial < len; ++serial) {
        int64_t q = serial;
        const size_t outer = matrix_storage ? dims.size() - 2 : dims.size();
        int64_t stride =
            matrix_storage ? len / (dims[outer] * dims[outer + 1]) : len;
        int64_t at = 0;
        for (size_t d = 0; d < outer; ++d) {
          stride /= dims[d];
          at += (q % dims[d]) * stride;
          q /= dims[d];
        }
        if (matrix_storage) at = at * dims[outer] * dims[outer + 1] + q;
        storage_order[(size_t)serial] = at;
        identity &= at == serial;
      }
      if (identity) storage_order.clear();
    }

    int64_t storage_index(int64_t serial) const {
      return storage_order.empty() ? serial : storage_order[(size_t)serial];
    }

    // The declared dimensions behind this view's columns, first index
    // fastest: none for a scalar.
    std::vector<int64_t> shape() const {
      if (!dims.empty()) return dims;
      if (naming == Naming::Matrix && rows > 0) return {rows, len / rows};
      if (naming == Naming::Scalar || (naming == Naming::Auto && len == 1))
        return {};
      return {len};
    }

    void append_names(std::vector<std::string>& out) const {
      const std::vector<int64_t> s = shape();
      if (s.empty()) {
        out.push_back(name);
        return;
      }
      for (int64_t f = 0; f < len; ++f) {
        std::string column = name;
        int64_t q = f;
        for (int64_t d : s) {
          column += "." + std::to_string(q % d + 1);
          q /= d;
        }
        out.push_back(std::move(column));
      }
    }
  };

  static std::vector<std::string> csv_names(
      const std::vector<ParamView>& cols) {
    std::vector<std::string> out;
    for (const auto& c : cols) c.append_names(out);
    return out;
  }
  std::vector<ParamView> views;

  // Materialize constrained declarations in the MIR interpreter's logical
  // first-index-fast layout. Hosts must use this boundary instead of handing
  // arena storage directly to an interpreter: arrays use different physical
  // order on the two sides.
  std::map<std::string, DataMap::Entry> constrained_env(
      const Executor& ex) const {
    std::map<std::string, DataMap::Entry> env;
    for (const ParamLeaf& leaf : param_leaves) {
      const ParamView& view = leaf_view(leaf);
      DataMap::Entry value;
      value.dims = view.dims;
      value.r.resize((size_t)view.len);
      const double* stored = ex.value_ptr(view.slot);
      for (int64_t i = 0; i < view.len; ++i)
        value.r[(size_t)i] = stored[view.storage_index(i)];
      env.emplace(view.key(), std::move(value));
    }
    return env;
  }

  int64_t n_unconstrained = 0;
  // Each declared parameter, in declaration order: what it is called, how
  // many UNCONSTRAINED values it contributes, its logical free dimensions,
  // and which constraint transform produced it. The unconstrained vector is
  // these lengths concatenated in declaration order.
  struct UncParam {
    std::string name;
    int64_t len = 0;  // unconstrained values
    // Exact public naming shape of the free values. Structured matrix leaves
    // are flat here; sum-to-zero matrices retain their two free dimensions.
    // Outer array dimensions are always preserved.
    std::vector<int64_t> dims;
    mir::Transform::Kind transform = mir::Transform::Identity;
    // A tuple parameter's leaves, depth first; `dims` is then empty. Its
    // free values are those of each element of the tuple array in turn,
    // the first index fastest, and within an element each component's,
    // nested tuple arrays the same way: the order stanc3 reads them.
    struct Leaf {
      // Negative component sentinels in `path` mark a complex value's
      // `.real` / `.imag` split (distinct from 1-based tuple slot indices).
      static constexpr int kComplexRealComponent = -1;
      static constexpr int kComplexImagComponent = -2;
      // Per tuple level: the array dimensions of `dims` before the level,
      // and the component it selects (1-based for tuples, or the negative
      // complex sentinels above).
      std::vector<std::pair<size_t, int>> path;
      // The enclosing tuple arrays' dimensions, then one element's free
      // dimensions, as `dims` above.
      std::vector<int64_t> dims;
      int64_t len = 0;
      mir::Transform::Kind transform = mir::Transform::Identity;
      // The number of elements of the enclosing tuple arrays.
      int64_t elements() const {
        int64_t n = 1;
        const size_t outer = path.empty() ? 0 : path.back().first;
        for (size_t d = 0; d < outer && d < dims.size(); ++d) n *= dims[d];
        return n;
      }
    };
    std::vector<Leaf> leaves;

    // Calls f(leaf, index) for each element of each leaf in the order the
    // free values hold them; `index` is the element's 0-based index in the
    // enclosing tuple arrays.
    template <typename F>
    void for_each_element(F&& f) const {
      walk(0, leaves.size(), 0, {}, f);
    }
    // The free values' names, as stanc3's unconstrained_param_names.
    void append_names(std::vector<std::string>& out) const;

   private:
    template <typename F>
    void walk(size_t lo, size_t hi, size_t level, std::vector<int64_t> outer,
              F& f) const {
      const size_t before = leaves[lo].path[level].first;
      const size_t from = outer.size();
      int64_t count = 1;
      for (size_t d = from; d < before; ++d) count *= leaves[lo].dims[d];
      outer.resize(before, 0);
      for (int64_t e = 0; e < count; ++e) {
        int64_t rest = e;
        for (size_t d = from; d < before; ++d) {
          outer[d] = rest % leaves[lo].dims[d];
          rest /= leaves[lo].dims[d];
        }
        for (size_t k = lo; k < hi;) {
          const int component = leaves[k].path[level].second;
          size_t end = k + 1;
          while (end < hi && leaves[end].path[level].second == component) ++end;
          if (end == k + 1 && leaves[k].path.size() == level + 1)
            f(k, outer);
          else
            walk(k, end, level + 1, outer, f);
          k = end;
        }
      }
    }
  };
  std::vector<UncParam> unc_params;
  // Each declared parameter whole, or each leaf of a tuple parameter whole:
  // the constrained variable the MIR interpreter reads by its view's key, its
  // free values, and the CmdStan key a starting value is given under. A
  // plain parameter's view is its entry in `views`, `column`; a tuple leaf,
  // whose columns `views` gives element by element, owns its view.
  struct ParamLeaf {
    int column = -1;
    ParamView own;
    int64_t free_len = 0;
    mir::Transform::Kind transform = mir::Transform::Identity;
    std::string init_key;
  };
  std::vector<ParamLeaf> param_leaves;
  const ParamView& leaf_view(const ParamLeaf& leaf) const {
    return leaf.column >= 0 ? views[(size_t)leaf.column] : leaf.own;
  }
  // CmdStan's write_array: a second, forward-only program over the same
  // unconstrained draw that produces every CSV column -- constrained
  // parameters, transformed parameters, generated quantities -- in CmdStan's
  // column order. The log_prob program deliberately does not compute these:
  // nothing in the target depends on a transformed parameter that the target
  // does not already read, and generated quantities never reach it at all.
  struct WriteArray {
    ModelProgram program;
    std::vector<ParamView> columns;  // CSV order
    // Index into `columns` where each section starts. Everything before
    // n_tp_start is a constrained parameter, [n_tp_start, n_gq_start) is a
    // transformed parameter, the rest is a generated quantity.
    size_t n_tp_start = 0;
    size_t n_gq_start = 0;
    int64_t n_unconstrained = 0;  // must agree with the log_prob program's
    // Why the section could not be lowered, when it could not. There is no
    // interpreted write_array, so `columns` is then empty and `program` holds
    // nothing; log_prob still runs. Anything that writes draws must call
    // require() first: a CSV without the transformed parameters and
    // generated quantities would be silently short.
    std::optional<std::string> truncated;
    // Throws the CompileError that names why the section could not be
    // lowered, when it could not.
    void require() const {
      if (truncated)
        throw CompileError("write_array cannot be compiled: " + *truncated);
    }
    // Lowered on a second thread, beside the log_prob lowering. For tests;
    // nothing branches on it.
    bool lowered_in_parallel = false;
  };
  std::optional<WriteArray> write_array;

  // Starting values on the constrained scale, when stanc3's inverse
  // parameter transforms reached this model. Absent for a MIR without a
  // transform_inits section; present with `truncated` set when the section
  // is there but cannot be run, so a caller reports why instead of starting
  // somewhere the user did not ask for.
  struct TransformInits {
    std::shared_ptr<InitInterp> interp;
    // Why the section cannot be run, when it cannot.
    std::optional<std::string> truncated;
  };
  std::optional<TransformInits> transform_inits;
  // Compiled with execution reporting on, so hosts report their selection.
  bool execution_report = false;
  // Reasons opt-in within-chain reduction sites kept ordinary lowering.
  std::vector<std::string> reduce_sum_fallbacks;
  // The number of chunks of each reduce_sum that runs as an OP_REDUCE_SUM
  // kernel over chunk programs, which a chain's team may run in parallel.
  std::vector<int64_t> reduce_sum_chunks;
  // The number of chunks of each row-separable kernel call (row_kernel.hpp)
  // that log_prob cuts into chunks, which a chain's team may run in
  // parallel.
  std::vector<int64_t> row_chunks;
  // The number of chunks of each auto-parallelized kParallelSafe For loop
  // (parfor_loop.hpp) outlined into OP_PAR_FOR.
  std::vector<int64_t> parfor_chunks;
  // Set when a serial compile has a reduce_sum that threads_per_chain > 1
  // might split.
  std::string reduce_sum_notice;
  // Transformed data drew from the construction seed, so this model is a
  // function of that seed as well as of its data. A host that runs with one
  // seed the way CmdStan does rebuilds under the run seed when this is set,
  // and leaves every other model alone.
  bool transformed_data_draws = false;
  // True if any expression in log_prob or user functions carries fn_propto
  // (a ~ statement, _lupdf/_lupmf call, or propto callback reference).
  bool has_propto = false;
};

// `seed` is the model-construction seed: transformed data's RNG calls draw
// from create_rng(seed, 0), exactly as CmdStan's generated constructor does.
// The section runs once here and its values are baked into both programs, so
// a different seed means a different compiled model. Generated-quantities
// draws are unrelated; those streams are the caller's (see rng_draw.hpp).
// The default matches the reference drivers and BridgeStan's convention.
// Native opt-in. Retained fixed-shape reductions reuse caller-owned teams;
// unsupported/small calls keep whole-slice lowering. See reduce_sum.hpp.
// Where write_array is lowered. Auto uses a second thread when the build has
// threads and both sides have enough to lower; Off always lowers the two one
// after the other; Force uses the second thread whenever the build has one.
enum class ParallelWriteArray { Auto, Off, Force };

struct CompileOptions {
  int reduce_sum_threads = 1;
  int64_t reduce_sum_min_chunk_ns = 30000;
  int reduce_sum_max_chunks = 1024;
  // Outline eligible loops into OP_PAR_FOR (both plain and data-segmented).
  // Enabled by default and for STANLI_THREADS_PER_CHAIN_AUTO /
  // threads_per_chain > 1; set false when threads_per_chain == 1 is explicitly
  // pinned so loops run inline without child-program compilation or chunk
  // copy/merge overhead.
  bool outline_parfor = true;
  // Lets the accelerated BLAS calls of this model use Accelerate's own
  // threads while the chains leave cores free; results can then differ by
  // rounding. Does nothing in a build without STANLI_ACCELERATE. See
  // stanli/dense_blas.hpp.
  bool parallel_blas = false;
  // Lowering stage dumps: a directory, or "-" for stdout. Empty leaves the
  // choice to STANLI_DUMP_PASSES. dump_stages narrows the stages as
  // STANLI_DUMP_STAGES does.
  std::string dump_passes;
  std::string dump_stages;
  // Emit the execution manifest (execution_report.hpp) through the
  // diagnostic sink, and let hosts emit their selection event. False leaves
  // the choice to STANLI_EXECUTION_REPORT.
  bool execution_report = false;
  // Auto leaves the choice to STANLI_PARALLEL_WA: 1 or force is Force, auto
  // or empty is Auto, anything else is Off.
  ParallelWriteArray parallel_write_array = ParallelWriteArray::Auto;
  // CmdStan's jacobian flag for log_prob (ir::ModelLowerOptions::
  // include_jacobian). False lowers log_prob alone: write_array does not
  // depend on it, so the model's other compile provides that program.
  bool include_jacobian = true;
  // Evaluate X * beta and the likelihood terms over it once per distinct
  // row of a data design (stanlir_unique_row.hpp). False keeps every row,
  // for tests that compare the two.
  bool unique_rows = true;
  // When set, counts the terms that the pass collapsed and the products
  // that it deduplicated, for tests.
  ir::UniqueRowStats* unique_row_stats = nullptr;
  // Bitmask of stanli::AblatePass flags to skip during compilation (0 = none).
  uint32_t ablate_passes = 0;
  // Test/fuzzing hook: override ModelPasses::enabled for unoptimized vs
  // optimized differential checks on real lowered models.
  bool optimize_ir = true;
  // Optional test/fuzzing hook: mutate lowered log_prob High-IR before
  // optimization passes run.
  std::function<void(ir::Module&, uint32_t)> pre_opt_hook;
};
CompiledModel compile_model(const std::string& mir_text, const DataMap& data,
                            unsigned seed = 1);
CompiledModel compile_model(const std::string& mir_text, const DataMap& data,
                            unsigned seed, const CompileOptions& options);

// The unconstrained point for constrained `inits` keyed by parameter name,
// written to `out` (n_unconstrained values). Throws std::runtime_error saying
// why when the model has no usable inverse transforms. The JSON form takes a
// null `json` as an empty document.
void unconstrain_inits(const CompiledModel& cm,
                       const std::map<std::string, DataMap::Entry>& inits,
                       double* out);
void unconstrain_inits_json(const CompiledModel& cm, const char* json,
                            double* out);
void unconstrain_inits_partial(
    const CompiledModel& cm, const std::map<std::string, DataMap::Entry>& inits,
    const double* fallback_q, size_t fallback_len, double* out, size_t out_len);
void unconstrain_inits_partial_json(const CompiledModel& cm, const char* json,
                                    const double* fallback_q,
                                    size_t fallback_len, double* out,
                                    size_t out_len);

}  // namespace stanli

#endif
