// The host of the direct lowering (lower_direct.cpp).
//
// compile_model lowers MIR straight to StanLIR (stanlir_lower_mir.hpp,
// lower_mir_model). The host prepares what that lowering asks of the
// model's data: it runs transformed data once in the MIR interpreter,
// evaluates sizes and data-only expressions, lays out the parameters, names
// the output columns and supplies the solver hooks (lower_solver_hooks.cpp).
// It emits no operations of its own.
#ifndef STANLI_LOWER_HOST_HPP
#define STANLI_LOWER_HOST_HPP

#include <stanli/algebra.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/callable_transform.hpp>
#include <stanli/callback.hpp>
#include <stanli/compile.hpp>
#include <stanli/dae.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/function_registry.hpp>
#include <stanli/function_view_shape.hpp>
#include <stanli/higher_order_eval.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/mir.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/mir_message.hpp>
#include <stanli/ode.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>
#include <stanli/quadrature.hpp>
#include <stanli/rng_draw.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/structured_check.hpp>
#include <stanli/unconstrain.hpp>

#include "lower_work.hpp"
#include "mir_tuples.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stanli {
namespace lower_detail {

using ShapeId = uint32_t;

// Opt-in lowering telemetry. Preparation is normally too short to justify
// putting clocks (or even formatting) on the path, so the disabled path of
// STANLI_PROFILE_PREP never calls the clock. Rows are buffered until every
// timed compile stage is done: stderr I/O must not become part of a later
// stage's timing.
struct PrepTrace {
  using Clock = std::chrono::steady_clock;
  using Time = Clock::time_point;

  enum class Extra {
    None,
    MirBytes,
  };

  struct Row {
    const char* graph = nullptr;
    const char* stage = nullptr;
    int64_t ns = 0;
    Extra extra = Extra::None;
    int64_t a = 0;
  };

  explicit PrepTrace(bool enabled) : enabled_(enabled) {
    if (enabled_) rows_.reserve(8);
  }

  bool enabled() const { return enabled_; }

  Time start() const { return enabled_ ? Clock::now() : Time{}; }

  void plain(const char* graph, const char* stage, Time from,
             Extra extra = Extra::None, int64_t a = 0) {
    if (!enabled_) return;
    rows_.emplace_back();
    Row& r = rows_.back();
    r.graph = graph;
    r.stage = stage;
    r.ns = elapsed(from);
    r.extra = extra;
    r.a = a;
  }

  void report() const {
    if (!enabled_) return;
    for (const Row& r : rows_) {
      std::string line = "stanli_prep graph=" + std::string(r.graph) +
                         " stage=" + r.stage + " ns=" + std::to_string(r.ns);
      if (r.extra == Extra::MirBytes)
        line += " mir_bytes=" + std::to_string(r.a);
      emit_diagnostic(line);
    }
  }

 private:
  bool enabled_ = false;
  std::vector<Row> rows_;

  int64_t elapsed(Time from) const {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                                from)
        .count();
  }
};

// STANLI_DUMP_PASSES=<dir>|-: one dump per lowering stage, to files or to
// stdout. STANLI_DUMP_STAGES selects stages by bare name or graph:stage.
struct PassDumper {
  PassDumper(const char* dir, const char* stages) : dir_(dir ? dir : "") {
    if (stages && *stages) {
      std::string_view rest(stages);
      while (!rest.empty()) {
        const size_t comma = rest.find(',');
        const std::string_view one = rest.substr(0, comma);
        if (!one.empty()) stages_.emplace_back(one);
        rest = comma == std::string_view::npos ? std::string_view()
                                               : rest.substr(comma + 1);
      }
    }
    if (stages_.size() == 1 && stages_[0] == "all") stages_.clear();
    if (dir_.empty() || to_stdout()) return;
    for (size_t i = 1; i <= dir_.size(); ++i) {
      if (i < dir_.size() && dir_[i] != '/' && dir_[i] != '\\') continue;
      const std::string part = dir_.substr(0, i);
#ifdef _WIN32
      _mkdir(part.c_str());
#else
      ::mkdir(part.c_str(), 0777);
#endif
    }
  }

  bool enabled() const { return !dir_.empty(); }

  bool selects(const std::string& label) const {
    if (stages_.empty()) return true;
    const size_t colon = label.find(':');
    const std::string stage =
        colon == std::string::npos ? label : label.substr(colon + 1);
    for (const std::string& want : stages_)
      if (want == label || want == stage) return true;
    return false;
  }

  // The sequence number advances for every stage the lowering reaches, so a
  // filtered run keeps the numbers an unfiltered one would have given.
  void write(const std::string& label, const std::string& name,
             const std::string& text, bool unfiltered = false) {
    const int n = n_++;
    if (!unfiltered && !selects(label)) return;
    if (to_stdout()) {
      std::string dump = ";; " + label + "\n" + text;
      if (!text.empty() && text.back() != '\n') dump += '\n';
      dump += ";; end " + label;
      emit_message(dump);
      return;
    }
    char prefix[8];
    std::snprintf(prefix, sizeof(prefix), "%02d-", n);
    const std::string path = dir_ + "/" + prefix + name;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
  }

 private:
  bool to_stdout() const { return dir_ == "-"; }

  std::string dir_;
  std::vector<std::string> stages_;
  int n_ = 0;
};

struct SlotInfo {
  int64_t rows = 0, cols = 0;  // set for matrices
  bool param_free = false;     // independent of every model parameter
  ViewKind kind = ViewKind::Flat;
  ShapeId shape = 0;  // nonzero exactly for Array values
};
static_assert(sizeof(SlotInfo) == 24);

inline bool is_matrix(const SlotInfo& si) {
  return si.kind == ViewKind::Matrix;
}
inline bool is_vector(const SlotInfo& si) {
  return si.kind == ViewKind::Vector;
}
inline bool is_row_vector(const SlotInfo& si) {
  return si.kind == ViewKind::RowVector;
}
inline bool is_array(const SlotInfo& si) { return si.kind == ViewKind::Array; }

inline int leaf_rank(ViewKind kind) {
  if (kind == ViewKind::Matrix) return 2;
  if (kind == ViewKind::Vector || kind == ViewKind::RowVector) return 1;
  return 0;
}

struct ArrayShape {
  std::vector<int64_t> dims;  // array extents followed by leaf extents
  ViewKind leaf = ViewKind::Flat;
};

struct ShapeInterner {
  std::vector<ArrayShape> shapes{{}};  // id 0 is reserved for non-arrays
  std::map<std::pair<std::vector<int64_t>, ViewKind>, ShapeId> ids;

  ShapeId intern(std::vector<int64_t> dims, ViewKind leaf) {
    if (leaf == ViewKind::Array)
      throw CompileError("array shape has an array leaf");
    if (dims.size() <= (size_t)leaf_rank(leaf))
      throw CompileError("incomplete logical array shape");
    int64_t n = 1;
    for (int64_t d : dims) {
      if (d < 0 || (d != 0 && n > std::numeric_limits<int64_t>::max() / d))
        throw CompileError("invalid or overflowing logical array extent");
      n *= d;
    }
    const auto key = std::make_pair(dims, leaf);
    auto it = ids.find(key);
    if (it != ids.end()) return it->second;
    const ShapeId id = static_cast<ShapeId>(shapes.size());
    shapes.push_back(ArrayShape{std::move(dims), leaf});
    ids.emplace(std::make_pair(shapes.back().dims, leaf), id);
    return id;
  }

  const ArrayShape& at(ShapeId id) const {
    if (id == 0 || id >= shapes.size())
      throw CompileError("invalid array shape id");
    return shapes[id];
  }
};

// Where an index path lands in a flat buffer. `stride` is 1 unless the path
// stops on a matrix row, which is not contiguous in column-major storage.
struct Addr {
  int64_t off = 0, len = 1, stride = 1;
};

// The one place that knows how a declared value is laid out.
//
// Dims are outer-to-inner, `mat` says the last two are a matrix's rows and
// columns. Array dims are array-major (outer slowest, each element
// contiguous); a matrix element is column-major inside. Those two rules
// disagree about the last two indices, which is exactly the mistake that
// transposed every array of matrices in the CSV while leaving the log
// density right, so the read path, the write path and the data repack all
// come here rather than each walking the strides themselves.
inline Addr flat_addr(const std::vector<int64_t>& D, bool mat,
                      const int64_t* ix, size_t n_ix) {
  const size_t n_arr = D.size() - (mat ? 2 : 0);
  const int64_t rows = mat ? D[n_arr] : 0;
  const int64_t elem = mat ? rows * D[n_arr + 1] : 1;
  Addr a;
  int64_t stride = elem;
  for (size_t d = n_arr; d-- > 0;) {
    if (d < n_ix) a.off += ix[d] * stride;
    stride *= D[d];
  }
  if (n_ix <= n_arr) {  // whole elements, contiguous
    a.len = elem;
    for (size_t d = n_ix; d < n_arr; ++d) a.len *= D[d];
    return a;
  }
  if (n_ix == n_arr + 1) {  // one row of an element
    a.off += ix[n_arr];
    a.len = D[n_arr + 1];
    a.stride = rows;
    return a;
  }
  a.off += ix[n_arr + 1] * rows + ix[n_arr];  // one cell
  return a;
}

inline Addr flat_addr(const std::vector<int64_t>& D, bool mat,
                      const std::vector<int64_t>& ix) {
  return flat_addr(D, mat, ix.data(), ix.size());
}

inline std::vector<double> graph_order(const DataMap::Entry& en,
                                       bool standalone_matrix,
                                       bool innermost_matrix) {
  if (standalone_matrix || en.dims.size() <= 1) return en.r;
  const size_t outer_rank = en.dims.size() - (innermost_matrix ? 2u : 0u);
  return graph_container_order(en.r, en.dims, outer_rank);
}

struct DeclView {
  int64_t len = 0;
  bool autodiff = false;
  SlotInfo si;
  bool int_array = false;
  bool deferred_shape = false;
  std::vector<int> runtime_dims;
  // A runtime-control region chose this local's size, which may come from
  // a branch that did not run.
  bool sized_by_region = false;
  // The declared kind of a deferred_shape local.
  mir::UnsizedView unsized;
  // Declared with a real type: a value that holds integral numbers, such as
  // a literal of integers, is still real.
  bool real_typed = false;
};

// Runs `restore` when the enclosing scope ends, by return or by exception.
template <class F>
struct ScopeExit {
  F restore;
  ~ScopeExit() { restore(); }
};
template <class F>
ScopeExit(F) -> ScopeExit<F>;

struct Lowering {
  const DataMap& data;
  // Data variables bound with their declared dims in place of the value
  // supplied. One whose declared size is zero gets its empty value: CmdStan
  // reads no elements for it, so it may be left out or given any value with
  // no elements. A value whose dims differ from the declared ones only by
  // extents of 1 gets the declared dims, and a leaf of an array of tuples
  // gets its values in array order. Only bind_data writes this map.
  std::shared_ptr<DataMap> reshaped_data = std::make_shared<DataMap>();
  const DataMap::Entry* data_entry(const std::string& name) const {
    if (reshaped_data->has(name)) return &reshaped_data->at(name);
    if (data.has(name)) return &data.at(name);
    return nullptr;
  }
  std::shared_ptr<ShapeInterner> shape_pool;
  PrepTrace& prep;
  PassDumper& dumper;
  const char* prep_graph;
  // Transformed data's RNG stream. CmdStan's generated constructor seeds it
  // with the run seed and chain 0 and runs the section once per model, so
  // every chain sees the same draws; stanli evaluates the section once at
  // load and bakes it into both programs, which makes the seed a compile
  // input like the data.
  WaRng td_rng;
  std::map<std::string, const mir::FunDef*> fun_defs;
  // The MIR interpreter instance for everything DataOnly: prepare_data,
  // data-only conditions, size expressions. Its environment doubles as the
  // host's view of transformed data. Hooks route FnReadData to the
  // DataMap, unknown variables to int_env, and RNG draws to td_rng.
  // Compile-time folding of model and generated-quantities expressions
  // goes through try_eval_interpreter, which refuses anything
  // expr_effectful (every `_rng`), so those draws cannot reach this stream.
  MirInterp<double> td{
      fun_defs, "prepare_data",
      MirHooks{[this](const std::string& n) -> const DataMap::Entry* {
                 return data_entry(n);
               },
               [this](const std::string& n, long* value) {
                 auto it = int_env.find(n);
                 if (it == int_env.end()) return false;
                 *value = it->second;
                 return true;
               },
               [this](MirInterp<double>& in, const mir::Expr& e,
                      DataMap::Entry* result) {
                 if (interpreted_rng_call(in, e, result, td_rng)) {
                   out.transformed_data_draws = true;
                   return true;
                 }
                 return evaluate_retained_higher_order(
                     fun_defs, e,
                     [&in](const mir::Expr& arg) { return in.eval(arg); },
                     result);
               },
               [this](const mir::Stmt& st) {
                 return data_extent_scope && st.kind == mir::Stmt::NRFunApp &&
                        message_action(st.fn_name) == MessageAction::Print;
               }}};
  // The parameter views, tuple parameter leaves and transformed data's
  // draws that the host records for the compiled model.
  CompiledModel out;
  // Known integers: transformed data's scalars, and while write_array
  // lowers, its emit flags.
  std::map<std::string, long> int_env;
  // int_env as bind_data left it.
  std::map<std::string, long> int_env_data;
  // The program's tuple input and output variables, or null.
  const mir::detail::TupleInterface* tuples = nullptr;
  // The tuple leaf a variable is, or null.
  const mir::detail::TupleLeaf* tuple_leaf(const std::string& name) const {
    return tuples ? tuples->leaf(name) : nullptr;
  }
  // A parameter's name as CmdStan writes it.
  std::string parameter_name(const std::string& decl_id) const {
    const mir::detail::TupleLeaf* leaf = tuple_leaf(decl_id);
    return leaf ? mir::detail::output_name(leaf->base, leaf, {})->name
                : decl_id;
  }
  std::map<std::string, unsigned> effectful_cache;
  // Evaluating the size of a data variable: a print in prepare_data is not
  // an effect that stops it.
  bool data_extent_scope = false;
  CompileOptions compile_options;
  // The names that prepare_data declares at its top level.
  std::set<std::string> prepared_names;
  // Generated quantities lower now: the solver hooks take runtime solver
  // controls and double callbacks.
  bool in_write_array = false;

  explicit Lowering(
      const DataMap& d, PrepTrace& p, PassDumper& dump_to,
      const char* graph_name, WaRng stream,
      std::shared_ptr<ShapeInterner> pool = std::make_shared<ShapeInterner>());
  // A copy of the prepared host that write_array lowers in on a second
  // thread (lower_direct.cpp).
  Lowering fork_region_trial();

  // A solver callback that StanLIR cannot express is a compile error.
  [[noreturn]] void refuse_callback(const std::string& what,
                                    const std::string& why) {
    fail(what + " cannot be lowered to StanLIR (" + why + ")");
  }
  [[noreturn]] void fail(const std::string& msg, const std::string& raw = "") {
    throw CompileError(msg + (raw.empty() ? "" : " | in: " + raw));
  }
  // An error CmdStan would raise from Stan Math at run time, found here.
  [[noreturn]] void reject(MessageError error, const std::string& msg,
                           const std::string& raw = "") {
    throw StanMathCompileError(error,
                               msg + (raw.empty() ? "" : " | in: " + raw));
  }

  // The registered scalar shape queries, plus FnLength, the compiler
  // internal that the compile-time evaluators have always answered as size.
  static bool scalar_shape_query(const mir::Expr& e);
  long answer_shape_query(const mir::Expr& e, const SlotInfo& si, int64_t len);

  long eval_int(const mir::Expr& e);

  int64_t checked_product(const std::vector<int64_t>& dims,
                          const std::string& what) {
    int64_t n = 1;
    for (int64_t d : dims) {
      if (d < 0 || (d != 0 && n > std::numeric_limits<int64_t>::max() / d))
        fail(what + ": invalid or overflowing extent");
      n *= d;
    }
    return n;
  }
  int checked_immediate(int64_t value, const std::string& what) {
    if (value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max())
      fail(what + ": dimension exceeds the immediate range");
    return static_cast<int>(value);
  }
  static ViewKind leaf_kind(const std::string& base) {
    if (base == "SVector" || base == "UVector") return ViewKind::Vector;
    if (base == "SRowVector" || base == "URowVector")
      return ViewKind::RowVector;
    if (base == "SMatrix" || base == "UMatrix") return ViewKind::Matrix;
    return ViewKind::Flat;
  }
  std::vector<int64_t> sized_dims(const mir::SizedType& t) {
    std::vector<int64_t> dims;
    dims.reserve(t.dims.size());
    for (const auto& d : t.dims) dims.push_back(eval_int(d));
    return dims;
  }
  int64_t sized_len(const mir::SizedType& t, int64_t* rows = nullptr,
                    int64_t* cols = nullptr, const std::string& var = "");

  SlotInfo view_of(const mir::SizedType& t, bool param_free = false);
  static SlotInfo view_of(const mir::UnsizedView& type) {
    SlotInfo si;
    if (mir::is_unsized(type, mir::UnsizedLeaf::Vector))
      si.kind = ViewKind::Vector;
    else if (mir::is_unsized(type, mir::UnsizedLeaf::RowVector))
      si.kind = ViewKind::RowVector;
    return si;
  }
  static SlotInfo matrix_view(int64_t rows, int64_t cols,
                              bool param_free = false) {
    SlotInfo si;
    si.rows = rows;
    si.cols = cols;
    si.param_free = param_free;
    si.kind = ViewKind::Matrix;
    return si;
  }
  const ArrayShape& array_shape(const SlotInfo& si) const {
    return shape_pool->at(si.shape);
  }
  BuiltinArgumentShape view_argument_shape(const SlotInfo& si, int64_t len,
                                           BuiltinArgumentKind kind) const {
    std::vector<int64_t> array_dimensions;
    ViewKind leaf = ViewKind::Flat;
    if (si.kind == ViewKind::Array) {
      const ArrayShape& array = array_shape(si);
      array_dimensions = array.dims;
      leaf = array.leaf;
    }
    return make_view_function_shape(kind, si.kind, leaf,
                                    std::move(array_dimensions), len, si.rows,
                                    si.cols);
  }
  struct LogicalDims {
    int64_t rows;
    int64_t cols;
  };
  LogicalDims logical_dims(const SlotInfo& si, int64_t len,
                           const std::string& what);
  void validate_view(const SlotInfo& si, int64_t len, const std::string& what);
  void validate_view(const SlotInfo& si, int64_t len, const char* kind,
                     const std::string& name);

  void validate_data_dims(const std::string& name, const mir::SizedType& t);
  void bind_declared_shape(const std::string& key, const mir::SizedType& type,
                           const mir::detail::TupleLeaf* leaf);
  // The statement FnReadData(x, context__, "x"), with which stanc's
  // prepare_data reads the input x.
  static bool direct_input_load(const mir::Stmt& s,
                                const std::set<std::string>& inputs) {
    return mir::internal_name(s) == "FnReadData" && s.fn_args.size() == 3 &&
           s.fn_args[0].kind == mir::Expr::Var &&
           inputs.count(s.fn_args[0].name);
  }
  // Runs prepare_data once and records each data variable's view.
  void bind_data(const mir::Program& p);
  [[noreturn]] void report_missing_data(const mir::Program& p);

  static constexpr unsigned kMessageEffect = 1;
  static constexpr unsigned kStatefulEffect = 2;
  static constexpr unsigned kRngEffect = 4;
  bool expr_effectful(const mir::Expr& e) { return expr_effects(e) != 0; }
  unsigned expr_effects(const mir::Expr& e);
  bool fun_effectful(const std::string& name) { return fun_effects(name) != 0; }
  unsigned fun_effects(const std::string& name);
  bool reduce_sum_effectful(const mir::Expr& e) {
    if (e.args.empty() || e.args[0].kind != mir::Expr::Var) return true;
    const mir::FunDef* f = mir::find_function(fun_defs, e.args[0]);
    // A functor this cannot resolve is refused at lowering. Until it gets
    // there, assume the worst rather than fold away a call whose body has
    // never been examined.
    return f == nullptr || fun_effectful(mir::function_key(*f));
  }

  std::optional<DataMap::Entry> try_eval_interpreter(const mir::Expr& e);
  bool missing_input(const mir::Expr& e);

  enum class StaticProbeState : uint8_t { Unknown, Known, Invalid };
  template <typename T>
  struct StaticProbe {
    StaticProbeState state = StaticProbeState::Unknown;
    T value{};
    std::string error;
  };
  struct StaticView {
    int64_t len = 0;
    SlotInfo si;
  };
  struct StaticSelector {
    int64_t count = 0;
    bool drops_dimension = false;
  };
  static bool is_shape_query(const mir::Expr& e) {
    return e.kind == mir::Expr::FunApp && e.args.size() == 1 &&
           (e.name == "rows" || e.name == "cols" || e.name == "size" ||
            e.name == "num_elements" || e.name == "FnLength");
  }
  StaticProbe<long> try_static_int(const mir::Expr& e) {
    auto evaluated = try_eval_interpreter(e);
    if (!evaluated) return {};
    if (!evaluated->is_int || evaluated->i.size() != 1 ||
        evaluated->r.size() != 1)
      return {StaticProbeState::Invalid, 0,
              "static matrix index is not an integer scalar"};
    return {StaticProbeState::Known, evaluated->i[0], {}};
  }
  StaticProbe<StaticSelector> try_static_selector(const mir::Expr& index,
                                                  int64_t extent);
  StaticProbe<StaticView> try_static_broadcast_view(const mir::Expr& e);
  // Logical geometry only: this probe never materializes a data value.
  // Everything it does not recognize declines.
  StaticProbe<StaticView> try_static_view(const mir::Expr& e);
  StaticProbe<int64_t> try_static_shape_query(const mir::Expr& e);
  // Replace only shape queries proven from immutable logical geometry.  The
  // walk is lazy across Stan's short-circuit forms: an invalid subview in a
  // dead RHS/arm must not become a compile-time error merely because this
  // probe visited it.
  bool specialize_static_shapes(mir::Expr* e);

  std::optional<DataMap::Entry> try_eval_pure(const mir::Expr& e) {
    if (expr_effectful(e)) return std::nullopt;
    if (auto evaluated = try_eval_interpreter(e)) return evaluated;
    mir::Expr specialized = e;
    if (!specialize_static_shapes(&specialized)) return std::nullopt;
    return try_eval_interpreter(specialized);
  }
  // The value of a data-only expression at compile time.
  std::vector<double> const_values(const mir::Expr& e);
  std::vector<int> const_ints(const mir::Expr& e);

  // A higher-order call in the program, as the solver kernel's StanLIR
  // call (MirIslandOptions::higher_order).
  bool region_higher_order(const mir::Expr& e, ir::RegionCalls& c,
                           ir::RegionValue* out);
  bool region_variadic_algebra(const mir::Expr& e, ir::RegionCalls& c,
                               ir::RegionValue* out);
  bool region_quadrature(const mir::Expr& e, ir::RegionCalls& c,
                         ir::RegionValue* out);
  bool region_ode(const mir::Expr& e, ir::RegionCalls& c, ir::RegionValue* out);
  bool region_ode_adjoint(const mir::Expr& e, ir::RegionCalls& c,
                          ir::RegionValue* out);
  bool region_dae(const mir::Expr& e, ir::RegionCalls& c, ir::RegionValue* out);
  // Callback arguments [begin, end): data arguments fold into the spec,
  // active ones are packed into one vector, which the kernel receives as
  // theta.
  ir::RegionValue region_callback_theta(ir::RegionCalls& c, const mir::Expr& e,
                                        size_t begin, size_t end,
                                        RetainedCallback& spec,
                                        int* parameter_count);
  // A data argument of a call, evaluated by the host once the lowering has
  // substituted its known integer locals; nothing when the argument reads
  // another name that the lowering binds.
  std::optional<DataMap::Entry> region_eval(ir::RegionCalls& c,
                                            const mir::Expr& arg);
  double region_scalar_real(ir::RegionCalls& c, const mir::Expr& arg,
                            const std::string& role);
  long region_scalar_int(ir::RegionCalls& c, const mir::Expr& arg,
                         const std::string& role);
  std::vector<double> region_vector_real(ir::RegionCalls& c,
                                         const mir::Expr& arg,
                                         const std::string& role);

  static OdeSpec::Solver ode_solver(mir::OdeMethod method) {
    switch (method) {
      case mir::OdeMethod::Bdf:
        return OdeSpec::BDF;
      case mir::OdeMethod::Adams:
        return OdeSpec::ADAMS;
      case mir::OdeMethod::Ckrk:
        return OdeSpec::CKRK;
      default:
        return OdeSpec::RK45;
    }
  }
  // stan-math's own defaults differ per solver: rk45 1e-6/1e-6/1e6 (the
  // OdeSpec field initializers), BDF/Adams 1e-10/1e-10/1e8. Using one set
  // for both left one_comp_mm's gradients 2.9e-6 off CmdStan, so both
  // families stamp them from here.
  void stamp_ode_defaults(OdeSpec& spec) {
    if (!spec.stiff) return;
    spec.rtol = 1e-10;
    spec.atol = 1e-10;
    spec.max_steps = 100000000;
  }

  CompiledModel::ParamView parameter_view(const mir::Stmt& s, int slot,
                                          int64_t len);
  // A parameter read's free and constrained geometry.
  struct ParamShape {
    std::vector<int64_t> declared_dims, raw_dims;
    ViewKind leaf = ViewKind::Flat;
    int64_t n_batch = 0, con_len = 0, raw_len = 0, inner_raw = 0, inner_con = 0,
            matrix_rows = 0, matrix_cols = 0;
  };
  ParamShape param_shape(const mir::SizedType& type, const mir::Transform& tr,
                         const std::vector<mir::Expr>& read_dims,
                         const std::string& raw);
  // A tuple parameter: the constrained value of each leaf read so far, as
  // its output slot and shape, for the columns.
  struct TupleBlock {
    std::map<std::string, std::pair<int, ParamShape>> constrained;
  };
  std::map<std::string, TupleBlock> tuple_blocks;  // by tuple variable
  // A tuple parameter's columns once its last leaf is read: whole leaves for
  // the initial values, the CmdStan columns element by element.
  void tuple_parameter_views(const mir::detail::TupleLeaf& leaf);

  // Each data variable's declared view.
  std::map<std::string, DeclView> decls;

  // Drops a transformed-data value that the lowering has consumed.
  void td_erase(const std::string& name) { td.env().erase(name); }
};

// compile_model's lowering: one StanLIR program for log_prob and one for
// write_array.
CompiledModel lower_direct(Lowering& lo, const mir::Program& p,
                           const CompileOptions& options);

}  // namespace lower_detail
}  // namespace stanli

#endif
