#ifndef STANLI_LOWER_INTERNAL_HPP
#define STANLI_LOWER_INTERNAL_HPP

#include <stanli/algebra.hpp>
#include <stanli/callable_transform.hpp>
#include <stanli/compile.hpp>
#include <stanli/unconstrain.hpp>
#include <stanli/constfold.hpp>
#include <stanli/collapse.hpp>
#include <stanli/cse.hpp>
#include <stanli/dae.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/function_registry.hpp>
#include <stanli/function_view_shape.hpp>
#include <stanli/higher_order_eval.hpp>
#include <stanli/expression_layout.hpp>
#include <stanli/graph_print.hpp>
#include <stanli/inplace.hpp>
#include <stanli/mir_message.hpp>
#include <stanli/mir.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/ode.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>
#include <stanli/island.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/structured_loop.hpp>
#include <stanli/partition.hpp>
#include <stanli/quadrature.hpp>
#include <stanli/reroll.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/debug_switch.hpp>
#include "lower_work.hpp"
#include <stanli/structured_check.hpp>
#include <stanli/rng_draw.hpp>

#include "mir_tuples.hpp"
#include "reroll_profile.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif
#include <array>
#include <chrono>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stanli {
namespace lower_detail {

using ShapeId = uint32_t;

// Opt-in lowering telemetry.  Preparation is normally too short to justify
// putting clocks (or even formatting) on the path, so STANLI_PROFILE_PREP is
// deliberately separate from the executor's STANLI_PROFILE and the disabled
// path never calls the clock. Rows are buffered until every timed compile
// stage is done: stderr I/O must not become part of a later pass's timing.
struct PrepTrace {
  using Clock = std::chrono::steady_clock;
  using Time = Clock::time_point;

  enum class Extra {
    None,
    Rewrites,
    Removed,
    ConstFold,
    Reroll,
    Partition,
    Regions,
    Truncated,
    MirBytes,
    Work,
  };

  struct Row {
    const char* graph = nullptr;
    const char* stage = nullptr;
    int64_t ns = 0;
    int64_t ops = -1;
    int64_t slots = -1;
    int64_t fills = -1;
    int64_t terms = -1;
    int64_t views = -1;
    Extra extra = Extra::None;
    int64_t a = 0;
    int64_t b = 0;
    int64_t c = 0;
    int64_t d = 0;
    int64_t e = 0;
    int64_t loop_control_scans = 0;
    int64_t loop_name_sets = 0;
    int64_t island_inputs = 0;
    int64_t term_steps = 0;
    int64_t lane_steps = 0;
    int64_t packed_rows = 0;
    int64_t term_density = 0;
    int64_t element_density = 0;
    int64_t term_widen = 0;
    int64_t element_store = 0;
    bool deep = false;
    int64_t params = 0;
    int64_t slot_elems = 0;
    int64_t fill_elems = 0;
    int64_t idata_arrays = 0;
    int64_t idata_elems = 0;
    int64_t udata = 0;
  };

  explicit PrepTrace(bool enabled) : enabled_(enabled) {
    if (enabled_) rows_.reserve(32);
  }

  bool enabled() const { return enabled_; }

  // Counts of lowering work that do not depend on the clock, for tests that
  // check how preparation grows with the size of a model. Trial lowerings
  // share their parent's trace, so their work is counted too.
  int64_t lowered_statements = 0;
  int64_t copied_data_bytes = 0;
  // Adjoints generated for region-map bodies.
  int64_t region_map_adjoints = 0;
  // User function bodies that the write_array control scan entered, and
  // the statements that it visited.
  int64_t call_scans = 0;
  int64_t scan_statements = 0;
  // Loop trips scanned for a break or continue that a run-time condition
  // selects, and the name sets collected for an unrolled loop's rollback.
  int64_t loop_control_scans = 0;
  int64_t loop_name_sets = 0;
  // The elements that the islands emitted by lowering take in. Every
  // evaluation of the graph copies them.
  int64_t island_inputs = 0;
  void work(const char* graph) {
    if (!enabled_) return;
    Row& r = next();
    r.graph = graph;
    r.stage = "lower_work";
    r.extra = Extra::Work;
    r.a = lowered_statements;
    r.b = copied_data_bytes;
    r.c = region_map_adjoints;
    r.d = call_scans;
    r.e = scan_statements;
    r.loop_control_scans = loop_control_scans;
    r.loop_name_sets = loop_name_sets;
    r.island_inputs = island_inputs;
  }

  Time start() const { return enabled_ ? Clock::now() : Time{}; }

  void plain(const char* graph, const char* stage, Time from,
             Extra extra = Extra::None, int64_t a = 0) {
    if (!enabled_) return;
    Row& r = next();
    r.graph = graph;
    r.stage = stage;
    r.ns = elapsed(from);
    r.extra = extra;
    r.a = a;
  }

  void graph(const char* graph_name, const char* stage, Time from,
             const Graph& g,
             const std::vector<std::pair<int, std::vector<double>>>& fills,
             size_t terms, size_t views, Extra extra = Extra::None,
             int64_t a = 0, int64_t b = 0, bool deep = false,
             int64_t params = 0, int64_t c = 0, int64_t d = 0,
             const RerollStats* dispositions = nullptr,
             int64_t term_steps = 0) {
    if (!enabled_) return;
    Row& r = next();
    r.graph = graph_name;
    r.stage = stage;
    // Stop the timer before any diagnostic scan below.
    r.ns = elapsed(from);
    r.ops = static_cast<int64_t>(g.ops.size());
    r.slots = static_cast<int64_t>(g.slots.size());
    r.fills = static_cast<int64_t>(fills.size());
    r.terms = static_cast<int64_t>(terms);
    r.views = static_cast<int64_t>(views);
    r.extra = extra;
    r.a = a;
    r.b = b;
    r.c = c;
    r.d = d;
    r.term_steps = term_steps;
    if (dispositions) {
      r.lane_steps = dispositions->lane_steps;
      r.packed_rows = dispositions->packed_rows;
      r.term_density = dispositions->term_density;
      r.element_density = dispositions->element_density;
      r.term_widen = dispositions->term_widen;
      r.element_store = dispositions->element_store;
    }
    r.deep = deep;
    r.params = params;
    if (deep) {
      for (const Slot& s : g.slots) r.slot_elems += s.len;
      for (const auto& f : fills)
        r.fill_elems += static_cast<int64_t>(f.second.size());
      r.idata_arrays = static_cast<int64_t>(g.idata_array_count());
      r.idata_elems = static_cast<int64_t>(g.integer_storage_size());
      r.udata = static_cast<int64_t>(g.udata_pool.size());
    }
  }

  void append(PrepTrace&& later) {
    if (!enabled_) return;
    rows_.insert(rows_.end(), later.rows_.begin(), later.rows_.end());
  }

  void report() const {
    if (!enabled_) return;
    for (const Row& r : rows_) {
      std::string line = "stanli_prep graph=" + std::string(r.graph) +
                         " stage=" + r.stage + " ns=" + std::to_string(r.ns);
      const auto field = [&](const char* name, int64_t value) {
        line += " ";
        line += name;
        line += "=";
        line += std::to_string(value);
      };
      if (r.ops >= 0) {
        field("ops", r.ops);
        field("slots", r.slots);
        field("fills", r.fills);
        field("terms", r.terms);
        field("views", r.views);
      }
      switch (r.extra) {
        case Extra::Rewrites:
          field("rewrites", r.a);
          break;
        case Extra::Removed:
          field("removed", r.a);
          break;
        case Extra::ConstFold:
          field("ops_removed", r.a);
          field("slots_folded", r.b);
          break;
        case Extra::Reroll:
          field("regions", r.a);
          field("row_steps", r.d);
          field("list_steps", r.b);
          field("candidate_steps", r.c);
          field("lane_steps", r.lane_steps);
          field("term_steps", r.term_steps);
          field("packed_rows", r.packed_rows);
          field("term_density", r.term_density);
          field("element_density", r.element_density);
          field("term_widen", r.term_widen);
          field("element_store", r.element_store);
          break;
        case Extra::Partition:
          field("groups", r.a);
          field("lanes", r.b);
          field("declined", r.c);
          field("list_steps", r.d);
          field("term_steps", r.term_steps);
          break;
        case Extra::Regions:
          field("regions", r.a);
          break;
        case Extra::Truncated:
          field("truncated", r.a);
          break;
        case Extra::MirBytes:
          field("mir_bytes", r.a);
          break;
        case Extra::Work:
          field("statements", r.a);
          field("copied_data_bytes", r.b);
          field("region_map_adjoints", r.c);
          field("call_scans", r.d);
          field("scan_statements", r.e);
          field("loop_control_scans", r.loop_control_scans);
          field("loop_name_sets", r.loop_name_sets);
          field("island_inputs", r.island_inputs);
          break;
        case Extra::None:
          break;
      }
      if (r.deep) {
        field("params", r.params);
        field("slot_elems", r.slot_elems);
        field("fill_elems", r.fill_elems);
        field("idata_arrays", r.idata_arrays);
        field("idata_elems", r.idata_elems);
        field("udata", r.udata);
      }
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

  Row& next() {
    rows_.emplace_back();
    return rows_.back();
  }
};

// STANLI_DUMP_PASSES=<dir>|-: one graph dump per lowering stage, to files or
// to stdout. STANLI_DUMP_STAGES selects stages by bare name or graph:stage.
// Separate from PrepTrace, which selects a different reroll implementation
// when it is on.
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

// A proof that every definitely initialized value in a graph slot is an
// integral double in this closed interval.  Coverage is tracked separately;
// this is deliberately outside SlotInfo because logical shape and parameter
// provenance survive much more broadly than the narrow write_array grammar.
struct IntRange {
  int32_t lo = 0;
  int32_t hi = 0;
};

enum class StructuredMode { Off, Auto, Prefer, Force };

StructuredMode read_structured_mode();

// STANLI_REGION_MAP=0 and STANLI_REGION_MAP_DIAGNOSTICS.
struct RegionMapSwitches {
  bool off = false;
  // STANLI_REGION_MAP=all also maps loops without parameter-dependent control.
  bool all = false;
  bool diagnostics = false;
};
RegionMapSwitches read_region_map_switches();

struct RealRange {
  double lo = 0;
  double hi = 0;
  double positive_lo = std::numeric_limits<double>::infinity();

  RealRange() = default;
  RealRange(double lower, double upper)
      : lo(lower),
        hi(upper),
        positive_lo(lower > 0 ? lower
                              : std::numeric_limits<double>::infinity()) {}
};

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

// A lifetime-bound view of the prepared facts handed from the completed
// log-probability lowering to write_array. The integer map is the one snapshot
// bind_data retains; the other references preserve the established handoff
// timing without another O(data bytes) copy.
struct PreparedContext {
  const WaRng& rng;
  const std::shared_ptr<ShapeInterner>& shapes;
  const std::map<std::string, DataMap::Entry>& environment;
  const std::map<std::string, long>& integers;
  const std::map<std::string, DeclView>& declarations;
  const std::shared_ptr<DataMap>& reshaped_data;
  const std::set<std::string>& names;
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
  // A bounded alternative is built in its own Lowering. Refusal discards that
  // entire instance; no partially specialized graph is ever published.
  struct SpecializationRefused {};
  bool bounded_specialization = false;
  uint64_t specialization_steps = 0;
  int structured_unroll_depth = 0;
  uint64_t specialization_elements = 0;
  static constexpr uint64_t specialization_step_limit = 131072;
  static constexpr uint64_t specialization_slot_limit = 65536;
  static constexpr uint64_t specialization_element_limit = 1048576;
  struct Val {
    int slot;
    bool autodiff = false;  // instantiated C++ scalar type carries var
    SlotInfo si;
    ExpressionLayout layout;
    // Logical extents that are graph values rather than preparation-time
    // constants. Entries align with the logical view; -1 keeps that axis at
    // its capacity extent. Storage remains fixed and preallocated.
    std::vector<int> runtime_dims;

    Val() = default;
    Val(int slot_in, bool autodiff_in, SlotInfo si_in,
        ExpressionLayout layout_in = ExpressionLayout::scalar(),
        std::vector<int> runtime_dims_in = {})
        : slot(slot_in),
          autodiff(autodiff_in),
          si(std::move(si_in)),
          layout(std::move(layout_in)),
          runtime_dims(std::move(runtime_dims_in)) {}
    Val(int slot_in, bool autodiff_in, SlotInfo si_in,
        std::vector<int> runtime_dims_in)
        : Val(slot_in, autodiff_in, std::move(si_in),
              ExpressionLayout::scalar(), std::move(runtime_dims_in)) {}
  };
  // What a lowered statement asks of the statements around it: go on to the
  // next one, leave or restart the enclosing loop, or leave the function
  // with `return_value`.
  enum class [[nodiscard]] Flow { Next, Break, Continue, Return };
  Val return_value{-1, false, {}};
  // A function with several results returns these instead, one each.
  std::vector<Val> return_values;
  // A function argument starts as a MIR expression and becomes a graph value
  // only when a consumer asks for it.  Keeping the source expression here is
  // important: different function families need different representations,
  // and constructing this wrapper must not change evaluation order or cause
  // effects from an argument that the consumer never reads.
  struct LoweredArgument {
    struct Cache {
      std::optional<DataMap::Entry> owned_pure_value;
      // Observations live in Lowering::observations, whose entries
      // remain stable while a call is lowered. Do not duplicate their
      // vector-owned payload merely to memoize the lookup here.
      const DataMap::Entry* borrowed_pure_value = nullptr;
      std::optional<std::vector<int>> converted_ints;
      std::optional<long> constant_int;
    };

    Lowering* owner = nullptr;
    const mir::Expr* source = nullptr;
    std::optional<Val> lowered;
    // Most arguments are only lowered to a Val. Keep the less common,
    // potentially vector-owning compile-time caches off the inline argument
    // record so ordinary calls neither construct them nor make the call frame
    // large enough to offset CallArguments' inline storage win.
    std::unique_ptr<Cache> cached;
    bool pure_checked = false;

    Cache& cache() {
      if (!cached) cached = std::make_unique<Cache>();
      return *cached;
    }

    const DataMap::Entry* pure_value() const {
      if (!cached) return nullptr;
      if (cached->borrowed_pure_value) return cached->borrowed_pure_value;
      return cached->owned_pure_value ? &*cached->owned_pure_value : nullptr;
    }

    void borrow_pure_value(const DataMap::Entry& value) {
      Cache& c = cache();
      c.owned_pure_value.reset();
      c.borrowed_pure_value = &value;
    }

    void own_pure_value(DataMap::Entry value) {
      Cache& c = cache();
      c.borrowed_pure_value = nullptr;
      c.owned_pure_value = std::move(value);
    }

    const mir::Expr& expr() const { return *source; }

    const Val& value() {
      if (!lowered) lowered = owner->lower_expr(expr());
      return *lowered;
    }

    // Some irregular calls probe a data-only actual before deciding whether
    // they need a graph value. Cache a successful fold in the same slot as
    // value(), so the fallback path cannot lower the actual twice.
    std::optional<Val> try_fold() {
      if (lowered) return std::nullopt;
      auto folded = owner->fold_const(expr());
      if (folded) lowered = *folded;
      return folded;
    }

    const DataMap::Entry* observation() {
      if (!pure_checked) {
        pure_checked = true;
        const Val& v = value();
        if (const DataMap::Entry* en = owner->observation(v)) {
          borrow_pure_value(*en);
        } else if (auto evaluated = owner->try_eval_pure(expr())) {
          owner->observe(v, std::move(*evaluated));
          const DataMap::Entry* en = owner->observation(v);
          assert(en != nullptr);
          borrow_pure_value(*en);
        }
      }
      return pure_value();
    }

    const std::vector<double>& require_constant_reals(const char* role) {
      if (!pure_value()) {
        if (owner->expr_effectful(expr()))
          owner->fail("effectful expression cannot be demanded at compile time",
                      expr().raw);
        if (!pure_checked) {
          pure_checked = true;
          if (auto evaluated = owner->try_eval_pure(expr()))
            own_pure_value(std::move(*evaluated));
        }
        if (!pure_value()) {
          const Val& v = value();
          if (const DataMap::Entry* en = owner->observation(v)) {
            borrow_pure_value(*en);
          } else if (owner->g.slots[v.slot].len == 0) {
            own_pure_value(DataMap::Entry{});
          } else {
            owner->fail(std::string(role) + " must be known at compile time",
                        expr().raw);
          }
        }
      }
      return pure_value()->r;
    }

    const std::vector<int>& require_constant_ints(const char* role) {
      if (!pure_value()) {
        if (owner->expr_effectful(expr()))
          owner->fail(
              "effectful expression cannot be demanded as compile-time "
              "integers",
              expr().raw);
        if (!pure_checked) {
          pure_checked = true;
          if (auto evaluated = owner->try_eval_pure(expr()))
            own_pure_value(std::move(*evaluated));
        }
        if (!pure_value()) (void)require_constant_reals(role);
      }
      if (pure_value()->is_int) return pure_value()->i;
      Cache& c = cache();
      if (!c.converted_ints) {
        c.converted_ints.emplace();
        c.converted_ints->reserve(pure_value()->r.size());
        for (double d : pure_value()->r)
          c.converted_ints->push_back(static_cast<int>(d));
      }
      return *c.converted_ints;
    }

    long require_constant_int(const char* role) {
      if (expr().data_only && mir::is_unsized(expr(), mir::UnsizedLeaf::Int)) {
        Cache& c = cache();
        if (!c.constant_int) c.constant_int = owner->eval_int(expr());
        return *c.constant_int;
      }
      const std::vector<int>& values = require_constant_ints(role);
      if (values.size() != 1)
        owner->fail(std::string(role) + " must be one integer", expr().raw);
      return values[0];
    }
  };
  struct CallArguments {
    // Six is the graph kernel input boundary and covers ordinary Stan and
    // internal calls. UDFs and variadic solver calls can exceed it, so retain
    // an exact-size heap fallback without penalizing the common case.
    static constexpr size_t inline_capacity = 6;

    Lowering* owner;
    const mir::Expr* call;
    std::array<LoweredArgument, inline_capacity> inline_args{};
    std::unique_ptr<LoweredArgument[]> overflow_args;

    CallArguments(Lowering& lowering, const mir::Expr& expression)
        : owner(&lowering), call(&expression) {
      if (size() > inline_capacity)
        overflow_args = std::make_unique<LoweredArgument[]>(size());
      for (size_t i = 0; i < size(); ++i) {
        data()[i].owner = owner;
        data()[i].source = &expression.args[i];
      }
    }

    size_t size() const { return call->args.size(); }

    LoweredArgument* data() {
      return size() <= inline_capacity ? inline_args.data()
                                       : overflow_args.get();
    }

    LoweredArgument& at(size_t i) {
      if (i >= size())
        owner->fail(call->name + ": argument index out of range", call->raw);
      return data()[i];
    }

    void require_arity(size_t n) const {
      if (size() != n)
        owner->fail(call->name + ": expected " + std::to_string(n) +
                        " arguments, got " + std::to_string(size()),
                    call->raw);
    }

    void require_arity(size_t min, size_t max) const {
      if (size() < min || size() > max)
        owner->fail(call->name + ": expected between " + std::to_string(min) +
                        " and " + std::to_string(max) + " arguments, got " +
                        std::to_string(size()),
                    call->raw);
    }

    const mir::Expr& call_expr() const { return *call; }
  };
  enum class BuiltinFamily {
    MapRect,
    ReduceSum,
    MultiNormalRng,
    DirichletRng,
    CategoricalRng,
    ScalarRng,
    LibraryRng,
    Density,
    CallableTransform,
    Elementwise,
    AppendArray,
    Matrix,
    Algebra,
    Quadrature,
    Ode,
    Dae,
    ShapeQuery,
  };

  struct BuiltinDispatch {
    BuiltinFamily family = BuiltinFamily::Elementwise;
    const BuiltinSpec* builtin = nullptr;
    const BuiltinSpec* unique_builtin = nullptr;
    const DensitySpec* density = nullptr;
    std::optional<ScalarRng> scalar_rng;

    BuiltinDispatch() = default;
    BuiltinDispatch(BuiltinFamily selected,
                    const BuiltinSpec* builtin_call = nullptr,
                    const DensitySpec* density_call = nullptr,
                    std::optional<ScalarRng> rng = std::nullopt,
                    const BuiltinSpec* unique_call = nullptr)
        : family(selected),
          builtin(builtin_call),
          unique_builtin(unique_call),
          density(density_call),
          scalar_rng(rng) {}
  };

  static BuiltinDispatch rng_dispatch(ScalarRng family) {
    return {BuiltinFamily::ScalarRng, nullptr, nullptr, family};
  }

  static bool ends_with(std::string_view name, std::string_view suffix) {
    return name.size() >= suffix.size() &&
           name.substr(name.size() - suffix.size()) == suffix;
  }
  static BuiltinDispatch resolve_builtin(const mir::Expr& e);

  bool has_runtime_shape(const Val& v) const {
    return std::any_of(v.runtime_dims.begin(), v.runtime_dims.end(),
                       [](int slot) { return slot >= 0; });
  }
  int one_runtime_extent(const Val& v, const std::string& what) {
    if (v.runtime_dims.size() != 1 || v.runtime_dims[0] < 0)
      fail(what + ": needs one runtime logical extent");
    return v.runtime_dims[0];
  }
  // Vectors store one logical extent, regardless of orientation. A negative
  // axis denotes the other, singleton matrix dimension (rows of a row vector
  // or columns of a column vector).
  int runtime_shape_axis(const Val& v, const std::string& query) const {
    if (is_vector(v.si) || is_row_vector(v.si)) {
      if ((query == "rows" && is_row_vector(v.si)) ||
          (query == "cols" && is_vector(v.si)))
        return -1;
      return 0;
    }
    return query == "cols" ? 1 : 0;
  }
  const DataMap& data;
  // Data variables bound with their declared dims in place of the value
  // supplied. One whose declared size is zero gets its empty value: CmdStan
  // reads no elements for it, so it may be left out or given any value with
  // no elements. A value whose dims differ from the declared ones only by
  // extents of 1 gets the declared dims, and a leaf of an array of tuples
  // gets its values in array order. Every lowering of one model shares this
  // map, which only bind_data writes.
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
  const char* last_stage = "start";
  std::vector<int> last_roots;
  // Transformed data's RNG stream. CmdStan's generated constructor seeds it
  // with the run seed and chain 0 and runs the section once per model, so
  // every chain sees the same draws; stanli evaluates the section once at
  // load and bakes it into both graphs, which makes the seed a compile
  // input like the data. The write_array lowering never runs prepare_data
  // (it copies this lowering's environment), so its stream is never drawn.
  WaRng td_rng;
  // The MIR interpreter instance for everything DataOnly: prepare_data,
  // data-only conditions, size expressions. Its environment doubles as the
  // lowering's view of transformed data. Hooks route FnReadData to the
  // DataMap, unknown variables to the unrolled-loop int environment, and
  // RNG draws to td_rng through the same handler interpreted write_array
  // uses. Compile-time folding of model and generated-quantities
  // expressions goes through try_eval_interpreter, which refuses anything
  // expr_effectful (every `_rng`), so those draws cannot reach this stream.
  MirInterp<double> td{
      fun_defs, "prepare_data",
      MirHooks{[this](const std::string& n) -> const DataMap::Entry* {
                 return data_entry(n);
               },
               [this](const std::string& n, long* out) {
                 auto it = int_env.find(n);
                 if (it == int_env.end()) return false;
                 *out = it->second;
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
  Graph g;
  // slot_activity()'s sweep: one flag per slot, and how many of g.ops it
  // has visited.
  std::vector<char> swept_slot_active;
  size_t swept_activity_ops = 0;
  CompiledModel out;
  std::map<std::string, Val> scope;
  // var -> value and logical view
  std::map<std::string, long> int_env;
  // data int scalars
  std::map<int, IntRange> int_ranges;
  // runtime integral slot provenance
  std::map<int, RealRange> real_ranges;
  // finite runtime scalar bounds
  // Definite initialization proof for the target construction grammar.
  // Writes must extend one contiguous prefix; gaps/strides fail closed.
  // -1 means the entire runtime logical extent, excluding unused capacity.
  // Only bounded output reductions consume that stronger shape-aware proof.
  std::map<int, int64_t> int_initialized_prefix;
  // By bit pattern. An unrolled loop over data makes one constant per data
  // value, so this holds millions of entries for a large loop.
  std::unordered_map<uint64_t, int> const_cache;
  struct ObservationKey {
    int slot;
    SlotInfo si;
    bool operator==(const ObservationKey& b) const {
      return std::tie(slot, si.kind, si.shape, si.rows, si.cols) ==
             std::tie(b.slot, b.si.kind, b.si.shape, b.si.rows, b.si.cols);
    }
  };
  struct ObservationHash {
    size_t operator()(const ObservationKey& k) const {
      size_t h = std::hash<int>()(k.slot);
      for (const size_t part :
           {static_cast<size_t>(k.si.kind), static_cast<size_t>(k.si.shape),
            static_cast<size_t>(k.si.rows), static_cast<size_t>(k.si.cols)})
        h = h * 1000003u ^ part;
      return h;
    }
  };
  // Interpreter-native semantic values. Graph fills use a different physical
  // order for arrays, so compile-time observation must never reuse them.
  std::unordered_map<ObservationKey, DataMap::Entry, ObservationHash>
      observations;
  std::vector<KnownOutput> known_outputs;
  std::vector<int> target_terms;
  std::vector<int> jac_slots;
  std::vector<int> extra_roots;
  std::map<std::string, const mir::FunDef*> fun_defs;
  // A user function as one call sees it: a formal whose argument is data is
  // data in the body, as if it had the `data` qualifier, so the call lowers
  // as its inlined body would. Null when no formal changes. One copy per
  // function and set of data formals; lowering keeps each copy in the graph.
  std::shared_ptr<mir::FunDef> call_site_def(
      const mir::FunDef& f, const std::vector<mir::Expr>& args) const;
  mutable std::map<std::pair<const mir::FunDef*, std::vector<bool>>,
                   std::shared_ptr<mir::FunDef>>
      call_site_defs;
  std::set<const mir::FunDef*> pooled_call_site_defs;
  // The program's tuple input and output variables, or null.
  const mir::detail::TupleInterface* tuples = nullptr;
  // The tuple leaf a variable is, or null.
  const mir::detail::TupleLeaf* tuple_leaf(const std::string& name) const {
    return tuples ? tuples->leaf(name) : nullptr;
  }
  const mir::detail::TupleLeaf* tuple_leaf(const mir::Expr& e) const {
    return e.kind == mir::Expr::Var ? tuple_leaf(e.name) : nullptr;
  }
  // A parameter's name as CmdStan writes it.
  std::string parameter_name(const std::string& decl_id) const {
    const mir::detail::TupleLeaf* leaf = tuple_leaf(decl_id);
    return leaf ? mir::detail::output_name(leaf->base, leaf, {})->name
                : decl_id;
  }
  // A generic UDF keeps one scalar template type per formal. Locals and its
  // return use the promoted type, but a direct formal reference keeps its own.
  std::map<std::string, bool> udf_formal_autodiff;
  std::map<std::string, unsigned> effectful_cache;
  struct BuiltinCacheEntry {
    std::string name;
    std::array<uint16_t, 6> arg_views{};
    uint16_t result_view = 0;
    uint8_t arity = 0;
    uint8_t fn_lib = 0;
    uint8_t kind = 0;
    bool valid = false;
    BuiltinDispatch dispatch;
  };
  std::array<BuiltinCacheEntry, 8> builtin_dispatch_cache{};
  size_t builtin_dispatch_next = 0;
  BuiltinDispatch cached_resolve_builtin(const mir::Expr& e);
  // Set while bind_data computes the data block's sizes to check the input.
  // A size that prints prints when prepare_data reaches its declaration, as
  // in CmdStan, so these early evaluations skip print statements.
  bool data_extent_scope = false;
  std::set<std::string> int_locals;
  // SInt locals in log_prob (data-only)
  int udf_depth = 0;
  // Names the reduce_sum rewrite binds its lowered slice under, kept
  // distinct so nested calls do not share one.
  int reduce_sum_slices = 0;
  // Set while lowering one chunk of a retained reduce_sum. A reduction
  // inside it stays a whole-slice call: the chunk already runs on a worker.
  bool in_reduce_sum_child = false;
  // Scope entries bound under names no statement spells, in creation
  // order, so a write_array rollback can drop the ones made after its mark.
  std::vector<std::string> synthetic_names;
  void bind_synthetic(const std::string& name, const Val& value,
                      const DeclView& decl) {
    scope[name] = value;
    decls[name] = decl;
    synthetic_names.push_back(name);
  }
  CompileOptions compile_options;
  // int_env as bind_data left it, before either section's locals and loop
  // variables were folded in; the write_array lowering starts from this.
  std::map<std::string, long> int_env_data;
  // The data and transformed data names bind_data left in td and decls. The
  // log_prob lowering adds model-block locals to both; a write_array local
  // of the same name must not start from the model block's last value.
  std::set<std::string> prepared_names;
  // The prepared values of names that a log_prob local reuses, such as a
  // size `v_1dim__` that stanc emits both for a model-block local `v` and
  // for a generated quantity `v`. Lowering log_prob overwrites or drops
  // them; restore_shadowed_prepared puts them back for write_array.
  struct ShadowedPrepared {
    std::optional<DataMap::Entry> value;
    std::optional<DeclView> decl;
  };
  std::map<std::string, ShadowedPrepared> shadowed_prepared;
  void restore_shadowed_prepared();
  bool data_prepared = false;
  std::function<void()> after_data_prepared;
  // Lowering generate_quantities rather than log_prob: parameters are columns
  // to emit, not values to differentiate.
  bool in_write_array = false;
  bool write_array_known_static = false;
  // Set while try_lower_region considers a write_array loop that
  // write_array_loop_retained selected.
  bool retaining_write_array_loop = false;
  // Retained write_array loops that assign an integer declared outside them,
  // and the loops a retry of write_array lowering must unroll instead. A
  // retained loop produces its integers only at run time, so a later size
  // that reads one cannot be laid out (WriteArrayLowering::finish).
  std::set<const mir::Stmt*> write_array_int_loops;
  std::set<const mir::Stmt*> write_array_unrolled_loops;
  bool write_array_unroll_int_loops = false;
  // The program budget (compile_model). Each outermost loop that unrolled,
  // with the slots its unroll created, so the ops that survive the passes
  // can be charged to it. A retry lowers the loops in compact_loops in a
  // compact form: in log_prob the region map's lane form when one exists,
  // else OP_LOOP; in write_array OP_LOOP. Log_prob loops that branch on a
  // parameter are not recorded, so they keep their usual form.
  struct UnrolledLoop {
    const mir::Stmt* loop = nullptr;
    int first_slot = 0, end_slot = 0;
    // Whether the region map could take the loop's shape (region_map_shape).
    bool lane_shape = false;
  };
  std::vector<UnrolledLoop> unrolled_loops;
  std::set<const mir::Stmt*> compact_loops;
  // Whether a loop in compact_loops may become OP_LOOP when the lane form
  // refuses it. OP_LOOP is slower than unrolling on one chain, so the
  // budget allows it only for larger programs (compile_model).
  bool compact_op_loop = false;
  bool lowering_compact = false;
  // The most ops an outermost loop may unroll to. A loop that
  // passes it stops the lowering with UnrollCeiling, and compile_model
  // lowers again with that loop in compact_loops. Zero means no ceiling.
  struct UnrollCeiling {
    const mir::Stmt* loop;
  };
  // The loops of compact_loops that the budget chose. One that no compact
  // form takes stops the lowering with CompactRefused, so that compile_model
  // does not finish a graph it would throw away.
  std::set<const mir::Stmt*> required_compact;
  struct CompactRefused {
    const mir::Stmt* loop;
  };
  size_t unroll_ceiling = 0;
  bool loop_has_parameter_control(const mir::Stmt& s);
  // The names that a declared size in write_array reads. A loop that
  // assigns one of them is unrolled on the first attempt.
  std::set<std::string> write_array_size_names;
  // Which output variable each FnWriteParam writes, and which section of
  // write_array the statement being lowered belongs to.
  mir::OutputCursor output_cursor;
  mir::OutputVar::Block wa_section = mir::OutputVar::Block::Parameters;
  // Read once per lowering. The automatic parent path stays legacy until its
  // cheap outer-loop hazard gate fires, so ordinary expressions and loops pay
  // no repeated environment lookup or recursive scan.
  StructuredMode structured_policy = read_structured_mode();
  // Also read once: lowering tries a region map for every loop it unrolls,
  // and each environment lookup scans the whole environment.
  RegionMapSwitches region_map_switches = read_region_map_switches();
  // How many columns precede the first transformed parameter and the first
  // generated quantity. Unset until such a column is emitted (a section can
  // be empty), which run_write_array then reads as "at the end".
  std::optional<size_t> n_tp_start, n_gq_start;
  // A loop-invariant target-only body is lowered once under the product of
  // its collapsed trip counts. TargetPE consumes the product at the edge,
  // so nested invariant loops still emit one scale rather than a MUL chain.
  double target_scale = 1.0;
  // OR of the actual real/container scalar types for the current inlined
  // UDF. Generic AutoDiffable locals and returns instantiate to this type.
  bool udf_autodiff_ctx = false;
  bool scalar_autodiff() const {
    return udf_depth == 0 ? !in_write_array : udf_autodiff_ctx;
  }
  // CmdStan's propto__ template parameter lives in td, so that compile-time
  // evaluation sees the same one. lower_call_udf threads it: a density
  // inside an inlined user function is unnormalized only if the call that
  // reached it was.
  bool propto(const mir::Expr& e) const {
    return e.fn_propto && td.propto_context();
  }
  // Static C++ scalar type without lowering/evaluating the expression. This
  // is intentionally small: ordinary ops propagate Val::autodiff from their
  // lowered operands; only a data-condition ternary needs the unchosen arm.
  bool expression_autodiff(const mir::Expr& e) const;

  explicit Lowering(
      const DataMap& d, PrepTrace& p, PassDumper& dump_to,
      const char* graph_name, WaRng stream,
      std::shared_ptr<ShapeInterner> pool = std::make_shared<ShapeInterner>());
  Lowering(const DataMap& d, PrepTrace& p, PassDumper& dump_to,
           const char* graph_name, const PreparedContext& prepared_context);
  struct RegionTrialTag {};
  Lowering(Lowering& parent, RegionTrialTag,
           const std::set<std::string>* names);

  PreparedContext prepared_context();
  Lowering fork_region_trial(const std::set<std::string>* names = nullptr);

  void dump_named(const std::string& label, const std::string& name,
                  const std::vector<int>& roots, bool unfiltered);

  void dump(const char* stage, const std::vector<int>& roots) {
    if (!dumper.enabled()) return;
    dump_named(std::string(prep_graph) + ":" + stage,
               std::string(prep_graph) + "-" + stage + ".txt", roots, false);
    last_stage = stage;
    last_roots = roots;
  }

  struct DumpOnThrow {
    Lowering& lo;
    bool done = false;
    ~DumpOnThrow() {
      if (done || !lo.dumper.enabled()) return;
      try {
        lo.dump_named(
            std::string(lo.prep_graph) + ":FAILED-after-" + lo.last_stage,
            std::string(lo.prep_graph) + "-FAILED-after-" + lo.last_stage +
                ".txt",
            lo.last_roots, true);
      } catch (...) {
      }
    }
  };

  void observe(const Val& v, DataMap::Entry en) {
    const int64_t len = g.slots[v.slot].len;
    validate_view(v.si, len, "observed value");
    if ((int64_t)en.r.size() != len)
      fail("observed value length does not match logical storage");
    if (en.is_int && !en.i.empty() && (int64_t)en.i.size() != len)
      fail("observed integer length does not match logical storage");
    if (is_array(v.si))
      en.dims = array_shape(v.si).dims;
    else if (is_matrix(v.si))
      en.dims = {v.si.rows, v.si.cols};
    else if (is_vector(v.si) || is_row_vector(v.si))
      en.dims = {len};
    else
      en.dims.clear();
    if (!g.ops.empty() && g.ops.back().out == v.slot)
      known_outputs.push_back(
          {g.ops.back(), graph_order(en, is_matrix(v.si),
                                     is_array(v.si) && array_shape(v.si).leaf ==
                                                           ViewKind::Matrix)});
    observations[{v.slot, v.si}] = std::move(en);
  }
  const DataMap::Entry* observation(const Val& v) const {
    if (observations.empty()) return nullptr;
    auto it = observations.find({v.slot, v.si});
    return it == observations.end() ? nullptr : &it->second;
  }
  void forget_observation(const Val& v) {
    if (!observations.empty()) observations.erase({v.slot, v.si});
  }
  void check_slot_budget(int64_t len) {
    if (bounded_output) {
      if (len < 0 || g.slots.size() >= 256 ||
          uint64_t(len) > 8192 - bounded_output_elements ||
          uint64_t(len) > (65536 - bounded_output_weighted_elements) /
                              bounded_output_multiplier)
        fail("bounded output block exceeds storage budget");
    }
  }
  int add_slot(int64_t len, bool is_param) {
    if (bounded_output) {
      check_slot_budget(len);
      bounded_output_elements += uint64_t(len);
      bounded_output_weighted_elements +=
          uint64_t(len) * bounded_output_multiplier;
    }
    if (bounded_specialization) {
      if (len < 0 || g.slots.size() >= specialization_slot_limit ||
          uint64_t(len) >
              specialization_element_limit - specialization_elements)
        throw SpecializationRefused{};
      specialization_elements += uint64_t(len);
    }
    return g.add_slot(len, is_param);
  }
  // A solver callback that StanLIR cannot express is a compile error, not
  // an interpreted solver callback, in write_array as everywhere else.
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
  // A builtin resolver's error: Stan Math's own check, or stanli lacking
  // the overload.
  [[noreturn]] void fail_builtin(const std::string& function,
                                 const std::exception& error,
                                 const std::string& raw) {
    if (dynamic_cast<const StanMathError*>(&error))
      reject(MessageError::InvalidArgument,
             builtin_error_message(function, error), raw);
    fail(builtin_error_message(function, error), raw);
  }
  // Every index the graph lowering sees is a bind-time constant, so the
  // bounds CmdStan checks at runtime are checked here, before an op that
  // would silently read a neighboring arena slot can be emitted.
  // An index CmdStan checks at runtime: out of range, its check_range error
  // is emitted here and the first element stands in for the selection.
  int64_t stan_index(int64_t i, int64_t n, const char* function,
                     const std::string& raw) {
    if (i >= 1 && i <= n) return i;
    if (n < 1) check_index(i, n, function, raw);
    emit_error(MessageError::OutOfRange,
               index_out_of_range_message(function, n, i));
    return 1;
  }
  void check_index(int64_t i, int64_t n, const char* what,
                   const std::string& raw) {
    if (i < 1 || i > n)
      fail(std::string(what) + ": index " + std::to_string(i) +
               " out of bounds for size " + std::to_string(n),
           raw);
  }
  void check_uni_index(int64_t i, int64_t n, const char* stan_label,
                       const std::string& raw) {
    if (i < 1 || i > n)
      reject(MessageError::OutOfRange,
             index_out_of_range_message(stan_label, n, i), raw);
  }
  static bool is_range(const mir::Expr& ix) {
    return ix.kind == mir::Expr::IndexBetween ||
           ix.kind == mir::Expr::IndexUpfrom;
  }
  // A range selector (or `:`) over bind-time constants, resolved by Stan's
  // rule for its site, with Stan's error when the selection runs.
  RangeSelection range_selection(const mir::Expr& ix, int64_t extent,
                                 SelectorSite site, const std::string& raw,
                                 bool assign = false);
  // Every index the lowering sees is a bind-time constant, so what CmdStan
  // bounds-checks at runtime is checked here instead.
  std::vector<int64_t> index_positions(const mir::Expr& ix, int64_t extent,
                                       SelectorSite site, const char* what,
                                       const std::string& raw,
                                       bool assign = false);

  int const_slot(double v) {
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    auto it = const_cache.find(bits);
    if (it != const_cache.end()) return it->second;
    const int s = add_slot(1, false);
    out.fills.emplace_back(s, std::vector<double>{v});
    const_cache[bits] = s;
    return s;
  }
  Val constant(double v) {
    Val out{const_slot(v), false, SlotInfo{0, 0, true},
            ExpressionLayout::scalar()};
    DataMap::Entry en;
    en.r = {v};
    observe(out, std::move(en));
    return out;
  }
  // A value that a reject op always precedes: storage of the right shape,
  // which nothing reads, so later lowering of the statement can go on.
  Val unreachable_value(const SlotInfo& si, int64_t len) {
    const int slot = add_slot(len, false);
    out.fills.emplace_back(slot, std::vector<double>((size_t)len, 0.0));
    SlotInfo shaped = si;
    shaped.param_free = false;
    return Val{slot, false, shaped, owning_layout(shaped)};
  }
  void set_int_range(const Val& v, int64_t lo, int64_t hi) {
    int_initialized_prefix[v.slot] =
        bounded_output && has_runtime_shape(v) ? -1 : g.slots[v.slot].len;
    if (lo < std::numeric_limits<int32_t>::min() ||
        hi > std::numeric_limits<int32_t>::max() || lo > hi) {
      int_ranges.erase(v.slot);
      return;
    }
    int_ranges[v.slot] =
        IntRange{static_cast<int32_t>(lo), static_cast<int32_t>(hi)};
  }
  void set_int_initialized(const Val& v) {
    int_initialized_prefix[v.slot] = g.slots[v.slot].len;
    int_ranges.erase(v.slot);
  }
  void set_uninitialized_int_array(const Val& v) {
    int_ranges.erase(v.slot);
    int_initialized_prefix[v.slot] = 0;
  }
  // The fill is exactly the slot's runtime content; CmdStan seeds int
  // locals with INT_MIN the same way.
  void observe_fill(const Val& v, bool int_array, double initial, int64_t len) {
    DataMap::Entry en;
    en.r.assign((size_t)len, initial);
    if (int_array) {
      en.is_int = true;
      en.i.assign((size_t)len, std::numeric_limits<int>::min());
    }
    observe(v, std::move(en));
  }
  // Target models build int arrays in ascending contiguous writes.  Track the
  // initialized prefix in O(1) per immutable slot: overwrites inside it are
  // safe, an adjacent write extends it, and any gap/stride fails closed.  The
  // interval hull may retain overwritten values, conservatively widening the
  // later overflow proof.
  void propagate_int_update(const Val& out_v, const Val& base, const Val& rhs,
                            int64_t start, int64_t stride);
  std::optional<std::vector<int64_t>> observed_positions(const Val& v);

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
      fail(what + ": dimension exceeds the graph immediate range");
    return static_cast<int>(value);
  }
  static ViewKind leaf_kind(const std::string& base) {
    if (base == "SVector" || base == "UVector") return ViewKind::Vector;
    if (base == "SRowVector" || base == "URowVector")
      return ViewKind::RowVector;
    if (base == "SMatrix" || base == "UMatrix") return ViewKind::Matrix;
    return ViewKind::Flat;
  }
  static ViewKind leaf_kind(mir::UnsizedLeaf leaf) {
    if (leaf == mir::UnsizedLeaf::Vector) return ViewKind::Vector;
    if (leaf == mir::UnsizedLeaf::RowVector) return ViewKind::RowVector;
    if (leaf == mir::UnsizedLeaf::Matrix) return ViewKind::Matrix;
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

  static void stamp_kind(SlotInfo* si, const mir::UnsizedView& type) {
    if (mir::is_unsized(type, mir::UnsizedLeaf::Vector)) {
      si->kind = ViewKind::Vector;
      si->rows = si->cols = 0;
    } else if (mir::is_unsized(type, mir::UnsizedLeaf::RowVector)) {
      si->kind = ViewKind::RowVector;
      si->rows = si->cols = 0;
    }
  }
  static SlotInfo view_of(const mir::UnsizedView& type) {
    SlotInfo si;
    stamp_kind(&si, type);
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
  SlotInfo array_view(std::vector<int64_t> dims, ViewKind leaf,
                      bool param_free = false) {
    SlotInfo si;
    si.kind = ViewKind::Array;
    si.shape = shape_pool->intern(std::move(dims), leaf);
    si.param_free = param_free;
    return si;
  }
  const ArrayShape& array_shape(const SlotInfo& si) const {
    return shape_pool->at(si.shape);
  }
  // The row count an offset_multiplier check names matrix elements by.
  std::vector<int> offset_multiplier_rows(CallableTransformKind kind,
                                          const SlotInfo& si);
  CheckGeometry check_geometry(const SlotInfo& si, int64_t len) const {
    CheckGeometry geometry;
    if (is_array(si)) {
      const ArrayShape& shape = array_shape(si);
      geometry.dims = shape.dims;
      geometry.leaf_rank =
          std::max<size_t>(1, static_cast<size_t>(leaf_rank(shape.leaf)));
    } else if (is_matrix(si)) {
      geometry.dims = {si.rows, si.cols};
      geometry.leaf_rank = 2;
    } else if (is_vector(si) || is_row_vector(si)) {
      geometry.dims = {len};
      geometry.leaf_rank = 1;
    }
    return geometry;
  }
  SlotInfo indexed_view(const SlotInfo& base, size_t n_single, int64_t out_len,
                        const mir::UnsizedView& out_type);

  bool same_view(const SlotInfo& a, int64_t alen, const SlotInfo& b,
                 int64_t blen) const;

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

  BuiltinArgumentShape builtin_argument_shape(const mir::Expr& source,
                                              const Val& value) const {
    return view_argument_shape(value.si, g.slots[value.slot].len,
                               source.unsized.leaf == mir::UnsizedLeaf::Int
                                   ? BuiltinArgumentKind::Integer
                                   : BuiltinArgumentKind::Real);
  }

  BuiltinLayout resolved_builtin_layout(const mir::Expr& e,
                                        const BuiltinSpec& spec,
                                        const std::vector<Val>& values) {
    std::vector<BuiltinArgumentShape> shapes;
    shapes.reserve(values.size());
    try {
      for (size_t k = 0; k < values.size(); ++k)
        shapes.push_back(builtin_argument_shape(e.args[k], values[k]));
      return builtin_layout(spec, shapes, e.name,
                            !in_write_array && mir::any_argument_active(e));
    } catch (const std::invalid_argument& error) {
      fail_builtin(e.name, error, e.raw);
    }
  }

  bool is_scalar(const Val& v) const {
    return v.si.kind == ViewKind::Flat && v.si.shape == 0 &&
           g.slots[v.slot].len == 1;
  }
  static ExpressionLayout owning_layout(const SlotInfo& si) {
    return si.kind == ViewKind::Flat && si.shape == 0
               ? ExpressionLayout::scalar()
               : ExpressionLayout::direct();
  }
  Val with_layout(Val value, ExpressionLayout layout) const {
    value.layout = layout;
    return value;
  }
  ExpressionLayout contiguous_layout(const Val& source, int64_t offset,
                                     const std::string& what) const {
    if (offset < 0) throw CompileError("negative layout offset for " + what);
    const ExpressionLayout result =
        expression_layout::contiguous(source.layout, offset);
    if (source.layout.kind == ExpressionLayout::Kind::Direct && !result.known())
      throw CompileError("layout offset overflows for " + what);
    return result;
  }
  ExpressionLayout elementwise_layout(std::initializer_list<Val> inputs,
                                      bool packet_supported = true) const;

  enum class ReductionGrouping : uint8_t { Unknown, Packet, Scalar, Phased };
  // The active scalar type is an independent reason for scalar traversal:
  // Matrix<var> has no packet reducer even when its source layout is direct.
  // Otherwise the source layout describes the Eigen evaluator that Stan Math
  // reduced before graph materialization.
  ReductionGrouping reduction_grouping(const Val& value, bool active) const;

  std::vector<int> reduction_phase_idata(const Val& value,
                                         ReductionGrouping grouping,
                                         const std::string& what) {
    if (grouping != ReductionGrouping::Phased) return {};
    return {checked_immediate(value.layout.element_offset, what + " offset")};
  }
  // Reducing a slot is valid only when its logical view spans exactly the
  // container the MIR overload named. The layout controls grouping; these
  // checks only prevent a partial or padded slot from being mistaken for a
  // complete vector, matrix, or one-dimensional array.
  bool extrema_storage(mir::ExtremaSurface surface, const Val& value);

  IntRange prove_runtime_int_extrema(const mir::Expr& e, const Val& value,
                                     int64_t len);

  std::optional<IntRange> int_operand_range(const mir::Expr& e,
                                            const Val& value) const {
    if (e.kind == mir::Expr::LitInt &&
        e.lit_i >= std::numeric_limits<int32_t>::min() &&
        e.lit_i <= std::numeric_limits<int32_t>::max())
      return IntRange{static_cast<int32_t>(e.lit_i),
                      static_cast<int32_t>(e.lit_i)};
    const auto known = int_ranges.find(value.slot);
    if (known == int_ranges.end()) return std::nullopt;
    return known->second;
  }
  Val lower_extrema_reduction(const mir::Expr& e, CallArguments& actuals,
                              const mir::ExtremaCall& call);

  Val lower_extrema_pair(const mir::Expr& e, CallArguments& actuals,
                         mir::ExtremaKind kind);

  bool runtime_int_extrema_candidate(const mir::Expr& e) const {
    const mir::ExtremaCall call = mir::extrema_call(e);
    if (call.surface == mir::ExtremaSurface::IntArray) {
      if (e.args[0].kind != mir::Expr::Var) return false;
      const auto value = scope.find(e.args[0].name);
      return value != scope.end() && !value->second.si.param_free;
    }
    return call.surface == mir::ExtremaSurface::IntPair &&
           (runtime_int_value(e.args[0]) || runtime_int_value(e.args[1]));
  }
  struct LogicalDims {
    int64_t rows;
    int64_t cols;
  };
  LogicalDims logical_dims(const SlotInfo& si, int64_t len,
                           const std::string& what);

  std::vector<int64_t> logical_shape(const Val& v, const std::string& what) {
    const int64_t len = g.slots[v.slot].len;
    validate_view(v.si, len, what);
    if (is_array(v.si)) return array_shape(v.si).dims;
    if (is_matrix(v.si)) return {v.si.rows, v.si.cols};
    if (is_vector(v.si) || is_row_vector(v.si)) return {len};
    fail(what + ": dims is unsupported for a scalar value");
  }
  Val lower_dims(const mir::Expr& e, CallArguments& actuals);

  SlotInfo view_for_dims(const mir::UnsizedView& type, LogicalDims d,
                         bool param_free = false) {
    if (mir::is_unsized(type, mir::UnsizedLeaf::Matrix))
      return matrix_view(d.rows, d.cols, param_free);
    SlotInfo si = view_of(type);
    si.param_free = param_free;
    if (mir::is_unsized(type, mir::UnsizedLeaf::Vector) && d.cols == 1)
      return si;
    if (mir::is_unsized(type, mir::UnsizedLeaf::RowVector) && d.rows == 1)
      return si;
    if ((mir::is_unsized(type, mir::UnsizedLeaf::Real) ||
         mir::is_unsized(type, mir::UnsizedLeaf::Int) ||
         mir::is_unsized(type, mir::UnsizedLeaf::Complex)) &&
        d.rows == 1 && d.cols == 1)
      return si;
    fail("result type does not match logical rows/cols");
  }
  void validate_view(const SlotInfo& si, int64_t len, const std::string& what);
  // The same check for the value `kind` + `name`, a message built only if
  // it fails.
  void validate_view(const SlotInfo& si, int64_t len, const char* kind,
                     const std::string& name);

  void require_binding(const Val& v, int64_t len, const SlotInfo& expected,
                       const std::string& name, const std::string& raw = "") {
    validate_view(v.si, g.slots[v.slot].len, "binding ", name);
    validate_view(expected, len, "declaration ", name);
    if (g.slots[v.slot].len != len)
      fail("assignment width mismatch for " + name, raw);
    if (!same_view(v.si, g.slots[v.slot].len, expected, len))
      fail("assignment logical view mismatch for " + name, raw);
  }
  // The value a whole-variable assignment binds. When CmdStan's assign would
  // throw for the sizes, that throw is emitted here and a placeholder of the
  // declared shape is bound instead.
  Val checked_binding(const Val& v, int64_t len, const SlotInfo& expected,
                      const std::string& name, const std::string& raw);
  bool takes_value_shape(const Val& v, const SlotInfo& expected,
                         const std::string& name);
  std::optional<std::string> assign_size_error(const Val& v, int64_t len,
                                               const SlotInfo& expected,
                                               const std::string& name);
  void emit_error(MessageError error, const std::string& message);
  // Runs `check`, a Stan Math call on arguments whose shapes fail at every
  // evaluation, and emits what it throws as an ordered reject op: the error
  // CmdStan raises when the statement runs, after its arguments have been
  // evaluated. False when it does not throw.
  template <class F>
  bool emit_stan_math_check(F&& check) {
    try {
      check();
    } catch (const std::domain_error& error) {
      emit_error(MessageError::Domain, error.what());
      return true;
    } catch (const std::invalid_argument& error) {
      emit_error(MessageError::InvalidArgument, error.what());
      return true;
    } catch (const std::out_of_range& error) {
      emit_error(MessageError::OutOfRange, error.what());
      return true;
    } catch (const std::exception& error) {
      emit_error(MessageError::Runtime, error.what());
      return true;
    }
    return false;
  }
  MessageShape message_shape(const mir::Expr& e, const Val& v) {
    MessageShape shape;
    shape.integer = message_integer(e);
    if (message_scalar(e)) return shape;
    if (is_array(v.si)) {
      shape.dims = array_shape(v.si).dims;
      shape.matrix_leaf = array_shape(v.si).leaf == ViewKind::Matrix;
    } else if (is_matrix(v.si)) {
      shape.dims = {v.si.rows, v.si.cols};
      shape.matrix_leaf = true;
    } else {
      shape.dims = {g.slots[v.slot].len};
    }
    return shape;
  }
  // Stan Math's add/subtract check_matching_dims error for two vectors or
  // matrices of different shapes.
  std::optional<std::string> add_size_error(const mir::Expr& e, const Val& a,
                                            const Val& b) {
    const bool add = e.name == "Plus__" || e.name == "add";
    if (!add && e.name != "Minus__" && e.name != "subtract")
      return std::nullopt;
    const auto eigen = [](const SlotInfo& si) {
      return is_vector(si) || is_row_vector(si) || is_matrix(si);
    };
    if (!eigen(a.si) || !eigen(b.si)) return std::nullopt;
    if (same_view(a.si, g.slots[a.slot].len, b.si, g.slots[b.slot].len))
      return std::nullopt;
    const bool var = !in_write_array && (a.autodiff || b.autodiff);
    return matrix_dims_mismatch_message(
        add ? "add" : "subtract", var ? "a" : "m1",
        builtin_argument_shape(e.args[0], a), var ? "b" : "m2",
        builtin_argument_shape(e.args[1], b));
  }
  void sync_data_local(const std::string& name, const mir::Expr& rhs,
                       const Val& v);

  void assign_plain(const mir::Stmt& s);
  // Bind lhs to an already lowered right-hand side, checked against lhs's
  // declared view as an assignment is. Returns the binding.
  Val assign_value(const std::string& lhs, Val rhs, const std::string& raw);
  // a + b for two real scalars, the graph Plus__ builds for them.
  Val add_real_scalars(const Val& a, const Val& b) {
    SlotInfo si = a.si;
    si.param_free = a.si.param_free && b.si.param_free;
    return with_layout(emit_value(OP_ADD, {a, b}, 1, si),
                       elementwise_layout({a, b}));
  }

  void sync_indexed_data_local(const std::string& name, const Val& v) {
    td_erase(name);
    if (!v.si.param_free) return;
    if (const DataMap::Entry* en = observation(v)) td_assign(name, *en);
  }
  void observe_indexed_rhs(const mir::Expr& rhs, const Val& v);

  // CmdStan's var_context validates every declared dimension against the
  // supplied values before it reads one, and throws std::invalid_argument
  // naming the variable and both shapes. Without the same check the short
  // side is read past its end, and a host that tells bad data from a
  // broken model by the exception type sees the wrong answer. Only the
  // element count is compared: JSON carries a nested shape but stanc has
  // already flattened the read, and a declaration whose extents multiply
  // out to the supplied count is the shape the reader would produce.
  void validate_data_dims(const std::string& name, const mir::SizedType& t);

  // The statement FnReadData(x, context__, "x"), with which stanc's
  // prepare_data reads the input x.
  static bool direct_input_load(const mir::Stmt& s,
                                const std::set<std::string>& inputs) {
    return mir::internal_name(s) == "FnReadData" && s.fn_args.size() == 3 &&
           s.fn_args[0].kind == mir::Expr::Var &&
           inputs.count(s.fn_args[0].name);
  }

  void bind_data(const mir::Program& p);
  void report_missing_data(const mir::Program& p);
  void bind_declared_shape(const std::string& key, const mir::SizedType& type,
                           const mir::detail::TupleLeaf* leaf);

  // Lazily materialize an env value as a data slot when log_prob uses it.
  int env_slot(const std::string& name);

  // Materialize a declared local that has not received its first value yet.
  // Stan initializes real locals and containers to NaN (and integer arrays
  // to INT_MIN).  Both ordinary expression lowering and a runtime region's
  // live-in binder must see that same value: a name can be read inside a
  // parameter-dependent branch without being assigned by the branch, so it
  // will not appear in the region's live-out/assignment scan.
  int uninitialized_decl_slot(const std::string& name);

  // ---- expressions ----------------------------------------------------------
  Val lower_expr(const mir::Expr& e);

  Val lower_expr_impl(const mir::Expr& e);

  // ---- necessity islands ---------------------------------------------------
  // A region whose control flow is not known when the graph is built has no
  // op-graph form: `if (theta > 0)` picks its arm at evaluation time, while a
  // DataOnly graph-local predicate may be unavailable to the data interpreter.
  // Such a region lowers instead to a StanLIR program
  // (stanlir_lower_mir.hpp) that one OP_ISLAND runs, and whose reverse pass
  // differentiates the arm that actually ran, as CmdStan's autodiff does
  // for the same statement.
  //
  // Unlike the carver's islands (island.cpp) this is not an optimization
  // and STANLI_NO_ISLAND does not disable it: without it the model does
  // not compile at all.
  //
  // Names the region reads that live outside it bind as live-ins; names
  // it assigns become live-outs, extracted into fresh slots that later
  // statements refer to. An assigned name is usually both: the arm that
  // does not run has to leave the old value in place.
  struct IslandRegion {
    std::vector<int> in_slots;
    std::vector<std::string> out_names;
    // Scalar integer locals normally live only in int_env.  A structured
    // while mutates them in the register program, so they leave as ordinary
    // scalar slots and subsequent lowering must stop treating them as folded
    // compile-time values.
    std::vector<bool> out_is_int;
    // The view of each live-out as the region lowerer left it: the
    // authority on shape when the outside declaration was zero-size and the
    // region's assignment sized it.
    std::vector<ir::OuterValue> out_views;
    bool has_target = false;  // the region contributed to the target
    // A print or reject is observable even when every data live-out is empty,
    // so an emitter must not treat the region as having nothing to produce.
    bool has_effect = false;
    // Locals whose empty status (kEmptyStatusPrefix) leaves the region, one
    // live-out each after the values.
    std::vector<std::string> empty_status_names;
  };
  static bool expr_adds_to_target(const mir::Expr& e);

  // Does `s` increment the target, explicitly or through a call?
  static bool has_target_pe(const mir::Stmt& s);

  bool scan_block(const std::vector<mir::Stmt>& body,
                  const std::function<bool(const mir::Stmt&)>& stop,
                  bool skip_structured_wa_for = false);
  static bool while_sizes_from_loop_state(const mir::Stmt& s);
  std::optional<Flow> unroll_while(const mir::Stmt& s);
  // Runs `unroll`, which lowers `loop` trip by trip. A branch that this
  // finds to be decided at run time, and that holds a break or continue of
  // `loop`, cannot be a region of its own, because the jump's target is
  // outside it. Lowering then starts the loop again as one region.
  struct LoopControlInBranch : CompileError {
    LoopControlInBranch()
        : CompileError(
              "runtime-control region: break or continue outside a loop") {}
  };
  std::optional<Flow> unroll_or_region(
      const mir::Stmt& loop,
      const std::function<std::optional<Flow>()>& unroll);
  // In generated quantities every expression is data, including one that
  // reads a parameter, so region_runtime_control cannot tell that a branch
  // there is decided at run time. Lowering finds out per trip, and each
  // such trip becomes an island. An island that takes in a container the
  // loop fills copies it on every trip, which costs trips times its size on
  // every draw. So a long loop at the top of write_array is lowered trip by
  // trip until one would emit an island that takes in more than
  // kWideTripIsland elements, and then lowered again as one island.
  static constexpr int64_t kWideTripIsland = 64;
  // The most value cells that a runtime-control region's plain StanLIR
  // function may hold (MirIslandOptions::max_plain_cells): 8 MB of doubles,
  // the register cap of the island compiler that StanLIR replaced. A region
  // past it is refused, so its statements lower one at a time instead.
  static constexpr int64_t kMaxIslandPlainCells = int64_t{1} << 20;
  // Set while a write_array statement lowers as one region because the
  // graph cannot hold it. That region is the statement's last form, and it
  // runs values only, so the cap above does not apply to it.
  bool wa_last_region = false;
  struct WideTripIsland {};  // not a CompileError: no fallback may catch it
  const mir::Stmt* wa_trial_loop = nullptr;
  bool wa_trial_armed = false;
  std::optional<Flow> lower_wa_loop_or_region(const mir::Stmt& loop,
                                              int64_t trips);
  // The names that the rollback of an unrolled loop saves: every name the
  // loop spells, and every name it declares or assigns. Both depend on the
  // statement alone. A loop of the program outlives lowering, so its names
  // are collected once, however often an enclosing loop unrolls it.
  // Lowering also builds short-lived statements whose addresses can come
  // back with other contents, and their names are collected on each use.
  struct LoopNames {
    std::set<std::string> mentioned, written;
  };
  const LoopNames& loop_names(const mir::Stmt& loop, LoopNames* scratch);
  // STANLI_STRUCTURED_LOOP_DIAGNOSTICS, read once per lowering instead of
  // once per loop that it unrolls.
  std::optional<bool> structured_loop_diagnostics_;
  bool structured_loop_diagnostics() {
    if (!structured_loop_diagnostics_)
      structured_loop_diagnostics_ =
          debug_env("STANLI_STRUCTURED_LOOP_DIAGNOSTICS") != nullptr;
    return *structured_loop_diagnostics_;
  }
  void index_program_loops(const mir::Program& p);
  std::shared_ptr<const std::unordered_set<const mir::Stmt*>> program_loops;
  std::unordered_map<const mir::Stmt*, LoopNames> loop_names_cache;
  // A while inside a while being unrolled belongs to the same compile-time
  // execution: leaving it as a loop puts the outer counter in a register
  // and undoes the unroll around it.
  int while_unroll_depth = 0;
  bool needs_runtime_control(const mir::Stmt& s);
  bool call_needs_runtime_control(const mir::Expr& e);
  bool structured_wa_for(const mir::Stmt& s);
  std::set<const mir::FunDef*> scanned_calls;
  bool call_scan_partial = false;
  int scan_for_depth = 0;
  // Monotonic epoch bumped whenever any environment read by
  // needs_runtime_control changes, so repeated scans of the same statement
  // under an unchanged environment reuse the cached answer.
  uint64_t scan_env_epoch = 0;
  std::unordered_map<const mir::Stmt*, std::pair<uint64_t, bool>>
      stmt_scan_cache;
  // Statements of called functions that the scan of one write_array block
  // visits. The corpus needs at most 2,185; ctsem_ctsm_post4_100 needs over
  // a million, in a search loop nested in a function that a loop calls.
  static constexpr int64_t kControlScanSteps = int64_t{1} << 14;
  int64_t control_scan_steps = 0;
  std::unordered_map<std::string, bool> call_scan_answers;
  std::unordered_map<std::string, bool> udf_static_scan_cache;

  // A Break/Continue selected by a runtime condition cannot be lowered as a
  // standalone conditional island: its jump target belongs to the enclosing
  // loop. Promote that whole loop to the necessity island instead. Nested
  // loops own their own control statements and therefore stop this search.
  bool runtime_loop_control(const mir::Stmt& s, bool runtime_path = false);
  // Drop from int_env the integers `s` writes when the scan cannot work out
  // their value, so a later `if (flag) break` is not read as constant.
  void forget_runtime_ints(const mir::Stmt& s);
  bool decided_statically(const mir::Stmt& s);

  // The control scans change int_env through these two calls only. While an
  // IntEnvScope is open, each change is logged with the value it replaced,
  // and the scope puts those entries back when it closes. Copying the whole
  // map instead cost one allocation per entry for every loop iteration that
  // was scanned.
  using IntEnvLog = std::vector<std::pair<std::string, std::optional<long>>>;
  IntEnvLog* int_env_log = nullptr;
  void scan_set_int(const std::string& name, long value) {
    if (int_env_log) {
      const auto found = int_env.find(name);
      int_env_log->emplace_back(name, found == int_env.end()
                                          ? std::nullopt
                                          : std::optional<long>(found->second));
    }
    int_env[name] = value;
    ++scan_env_epoch;
  }
  void scan_erase_int(const std::string& name) {
    const auto found = int_env.find(name);
    if (found == int_env.end()) return;
    if (int_env_log) int_env_log->emplace_back(name, found->second);
    int_env.erase(found);
    ++scan_env_epoch;
  }
  struct IntEnvScope {
    Lowering& lowering;
    IntEnvLog* outer;
    IntEnvLog log;
    explicit IntEnvScope(Lowering& l) : lowering(l), outer(l.int_env_log) {
      lowering.int_env_log = &log;
    }
    IntEnvScope(const IntEnvScope&) = delete;
    IntEnvScope& operator=(const IntEnvScope&) = delete;
    ~IntEnvScope() {
      if (!log.empty()) {
        for (auto it = log.rbegin(); it != log.rend(); ++it) {
          if (it->second)
            lowering.int_env[it->first] = *it->second;
          else
            lowering.int_env.erase(it->first);
        }
        ++lowering.scan_env_epoch;
      }
      lowering.int_env_log = outer;
    }
  };

  static bool contains_multi_assign(const mir::Stmt& s) {
    if (s.kind == mir::Stmt::MultiAssign) return true;
    for (const auto& k : s.body)
      if (contains_multi_assign(k)) return true;
    return false;
  }
  // Every name an assignment targets anywhere in `s`, in first-seen order.
  void assigned_names(const mir::Stmt& s, std::vector<std::string>* out) {
    mir::for_each_assigned(s, [&](const std::string& name) {
      if (std::find(out->begin(), out->end(), name) == out->end())
        out->push_back(name);
    });
    for (const auto& k : s.body) assigned_names(k, out);
  }
  // Every name `s` can bind: its declarations, loop variables and
  // assignment targets.
  static void bound_names(const mir::Stmt& s, std::set<std::string>* out) {
    if (s.kind == mir::Stmt::Decl) out->insert(s.decl_id);
    if (s.kind == mir::Stmt::For) out->insert(s.loopvar);
    mir::for_each_assigned(s,
                           [&](const std::string& name) { out->insert(name); });
    for (const auto& k : s.body) bound_names(k, out);
  }
  // The subset of those that resolve outside `s`. Lowering's scope keeps a
  // block's locals after the block ends, so a name `s` declares for itself
  // can match a stale outer binding; within its declaration's block it is
  // `s`'s own local and does not leave the region.
  void outer_assigned_names(const mir::Stmt& s, std::vector<std::string>* out) {
    std::vector<std::string> local;
    const auto walk = [&](const auto& self, const mir::Stmt& t,
                          bool scoped) -> void {
      if (t.kind == mir::Stmt::Decl && scoped) local.push_back(t.decl_id);
      mir::for_each_assigned(t, [&](const std::string& name) {
        if (std::find(local.begin(), local.end(), name) == local.end() &&
            std::find(out->begin(), out->end(), name) == out->end())
          out->push_back(name);
      });
      const bool opens = t.kind != mir::Stmt::SList;
      const size_t scope = local.size();
      for (const auto& k : t.body) self(self, k, scoped || opens);
      if (opens) local.resize(scope);
    };
    walk(walk, s, false);
  }
  bool invariant_for_upper(const mir::Stmt& s) {
    if (expr_effectful(s.upper)) return false;
    mir::Expr upper = s.upper;
    specialize_static_shapes(&upper);
    std::vector<std::string> written;
    for (const auto& child : s.body) assigned_names(child, &written);
    for (const auto& name : written) {
      if (!expr_references(upper, name)) continue;
      const auto value = scope.find(name);
      if (value == scope.end() || !has_runtime_shape(value->second))
        return false;
      // Indexed writes change elements, not a local's declaration-time
      // extent snapshot. Such a shape query is invariant without being
      // compile-time constant. Whole assignments and redeclarations need
      // a separate proof and remain excluded here.
      const auto changes_shape = [&](const auto& self,
                                     const mir::Stmt& body) -> bool {
        bool whole = body.kind == mir::Stmt::Decl && body.decl_id == name;
        if (body.kind == mir::Stmt::Assignment ? body.lhs_idx.empty() : true)
          mir::for_each_assigned(body, [&](const std::string& assigned) {
            whole = whole || assigned == name;
          });
        if (whole) return true;
        for (const auto& child : body.body)
          if (self(self, child)) return true;
        return false;
      };
      if (changes_shape(changes_shape, s)) return false;
      const auto reads_elements = [&](const auto& self,
                                      const mir::Expr& e) -> bool {
        if (is_shape_query(e) && e.args[0].kind == mir::Expr::Var &&
            e.args[0].name == name)
          return false;
        if (e.kind == mir::Expr::Var && e.name == name) return true;
        for (const auto& arg : e.args)
          if (self(self, arg)) return true;
        return false;
      };
      if (reads_elements(reads_elements, upper)) return false;
    }
    return true;
  }
  // A higher-order call inside a StanLIR region, retained as the graph
  // kernel it would be outside one (MirIslandOptions::higher_order).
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
  // Data-only operands of a retained call fold at compile time, as their
  // graph counterparts do.
  // A data argument of a call in a StanLIR region, evaluated by the host
  // once the region has substituted its known integer locals; nothing when
  // the argument reads another name that the region binds.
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
  // Compile `s` (a statement region) or `e` (a ternary) into a StanLIR
  // program; fails the lowering when the region lowerer refuses it.
  void lower_island(const mir::Stmt* s, const mir::Expr* e, IslandRegion* reg,
                    ir::OuterValue* expr_out,
                    std::shared_ptr<SlrIsland>* prog_out);

  // The hooks that the StanLIR region lowerer (stanlir_lower_mir.hpp) needs
  // from this lowering: how outer names bind, which integers are known, and
  // the static types of the enclosing function. Each live-in that the
  // lowerer binds is recorded in *bound as (name, slot), in binding order.
  ir::MirIslandOptions island_options(
      const std::set<std::string>& names, const mir::Stmt* s,
      std::vector<std::pair<std::string, int>>* bound,
      const mir::Expr* e = nullptr);
  std::vector<int> pack_island_inputs(SlrIsland& island,
                                      std::vector<int> inputs);
  // Which graph slots a parameter reaches, found as the island carver and
  // the region map find it: forward from the parameter slots through every
  // op so far. Swept incrementally; wa_rollback discards the sweep, because
  // it removes ops whose slots later lowering reuses.
  const std::vector<char>& slot_activity();
  bool lower_region_map(const mir::Stmt& s, long lo, long hi);
  // Why the region map cannot take the loop, from its MIR alone, or empty.
  // Sets the real that collects the terms, if the body does not add to the
  // target directly.
  std::string region_map_shape(const mir::Stmt& s, std::string* accumulator,
                               const mir::Expr** accumulator_read);

  // The OP_ISLAND for a compiled region, plus one extraction per live-out.
  void emit_island(const std::shared_ptr<SlrIsland>& island,
                   const IslandRegion& reg, const std::vector<int>& out_lens,
                   std::vector<int>* out_slots, uint16_t opcode = OP_ISLAND);

  void push_target_term(int slot) {
    if (target_scale != 1.0)
      slot = emit_raw(OP_MUL, {slot, const_slot(target_scale)}, 1, {}).slot;
    target_terms.push_back(slot);
  }
  // Materialize the target visible at the current source position. The
  // reduction consumes a copy, leaving the individual terms available for
  // the final model target. This is shared by direct graph target() reads and
  // the lazy live-in used by runtime-control programs.
  int current_target_slot() {
    std::vector<int> prefix = target_terms;
    prefix.insert(prefix.end(), jac_slots.begin(), jac_slots.end());
    return reduce_terms(std::move(prefix));
  }
  // `if (<not known while building the graph>) ... else ...`
  void lower_runtime_ifelse(const mir::Stmt& s);
  // Emit a compiled region's island and bind its live-outs and target term.
  void commit_island_region(const std::shared_ptr<SlrIsland>& island,
                            const IslandRegion& reg);
  // The slot view of a value that a StanLIR region produced.
  SlotInfo outer_view_info(const ir::OuterValue& v);

  // `<not known while building the graph> ? a : b`
  Val lower_runtime_ternary(const mir::Expr& e);
  // `cond ? a : b` as OP_COMPARE and OP_SELECT, when the condition is one
  // scalar comparison and both arms lower only to ops that cannot throw and
  // whose adjoints never multiply by a value (is_pure_dce_op). Otherwise
  // nothing is emitted and the caller keeps the island.
  std::optional<Val> try_lower_select(const mir::Expr& e);

  // Use the runtime-control compiler as a graph producer for higher-order
  // families whose shared implementation already lives there. This keeps a
  // straight-line graph call and a call under dynamic control on one callback
  // binder and one kernel path instead of growing a second graph-only parser.
  Val lower_program_expression(const mir::Expr& e);
  Val lower_wiener_packed(const mir::Expr& e, CallArguments& actuals,
                          const WienerForm& form);

  Val finish_emit(Op op, int64_t out_len, SlotInfo out_si, IntSpan idata,
                  bool autodiff) {
    const int o = add_slot(out_len, false);
    op.out = o;
    if (!idata.empty()) {
      op.idata = g.push_idata(idata);
      op.n_idata = static_cast<int64_t>(idata.size);
    }
    g.ops.push_back(op);
    return {o, autodiff, out_si};
  }
  void check_fixed_input_count(size_t n, uint16_t opcode) {
    constexpr size_t kMaxInputs = sizeof(Op::in) / sizeof(Op::in[0]);
    if (n > kMaxInputs)
      fail("opcode " + std::to_string(opcode) + " has " + std::to_string(n) +
               " inputs, but Op::in holds only " + std::to_string(kMaxInputs),
           "");
  }
  // Low-level emission for dynamic slot lists and graph scaffolding whose
  // output dependency is explicit at the call site.
  Val emit_raw(uint16_t opcode, std::vector<int> ins, int64_t out_len,
               SlotInfo out_si, IntSpan idata = {}, int out2 = -1,
               bool autodiff = false);

  // The expression seam: a pure result is parameter-free exactly when all of
  // its inputs are. initializer_list avoids a temporary input-list allocation
  // and makes forgetting dependency propagation impossible.
  Val emit_value(uint16_t opcode, std::initializer_list<Val> ins,
                 int64_t out_len, SlotInfo out_si = {}, IntSpan idata = {},
                 int out2 = -1);

  // Fallback for expressions with no native lowering: a data-only subtree
  // is evaluated at compile time and materialized as a constant. Unsupported
  // expressions and Stan validation failures decline; the latter must stay
  // at model evaluation rather than move to construction. Propto densities
  // never fold because their value is instantiation-dependent.
  static constexpr unsigned kMessageEffect = 1;
  static constexpr unsigned kStatefulEffect = 2;
  static constexpr unsigned kRngEffect = 4;
  bool expr_effectful(const mir::Expr& e);
  unsigned expr_effects(const mir::Expr& e);
  unsigned fun_effects(const std::string& name);

  struct UdfBinding {
    bool is_int = false;
    long iv = 0;
    Val v{-1, false, {}};
    std::optional<DataMap::Entry> data;
    bool formal_data_only = false;
  };
  using UdfSpecialization =
      std::function<std::optional<Val>(const std::vector<UdfBinding>&)>;
  std::optional<Val> try_lower_parallel_reduce_sum(
      const mir::Expr& call, const std::vector<UdfBinding>& binds,
      int64_t count, int64_t grain, bool fixed_partition);
  bool reduce_sum_effectful(const mir::Expr& e) {
    if (e.args.empty() || e.args[0].kind != mir::Expr::Var) return true;
    const mir::FunDef* f = mir::find_function(fun_defs, e.args[0]);
    // A functor this cannot resolve is refused at lowering. Until it gets
    // there, assume the worst rather than fold away a call whose body has
    // never been examined.
    return f == nullptr || fun_effectful(mir::function_key(*f));
  }
  bool stmt_effectful(const mir::Stmt& s);
  unsigned stmt_effects(const mir::Stmt& s);

  static bool expr_references(const mir::Expr& e, const std::string& name) {
    if (e.kind == mir::Expr::Var && e.name == name) return true;
    for (const auto& a : e.args)
      if (expr_references(a, name)) return true;
    return false;
  }
  // Repeating an expression fewer times is observable for more than RNGs:
  // target() reads the accumulator, compiler-internal calls may validate or
  // emit, and the callback families can hide effects in another function.
  // Admit the ordinary Stan-library expression grammar and explicitly keep
  // those effect-capable seams out. User functions are refused wholesale;
  // proving a UDF repeatable needs its own interprocedural effect summary.
  bool repeatable_target_expr(const mir::Expr& e, const std::string& loopvar);

  static void collect_loop_locals(const mir::Stmt& s,
                                  std::set<std::string>* locals) {
    if (s.kind == mir::Stmt::Decl) locals->insert(s.decl_id);
    for (const auto& child : s.body) collect_loop_locals(child, locals);
  }
  // Conservative statement whitelist for a loop whose only externally
  // visible effect is adding iterator-independent terms to target. Locals
  // declared under the loop may be initialized and updated; any assignment
  // to a name from the enclosing scope refuses the rewrite.
  bool repeatable_target_stmt(const mir::Stmt& s, const std::string& loopvar,
                              const std::set<std::string>& locals,
                              bool* has_target);

  bool repeatable_target_body(const mir::Stmt& loop) {
    std::set<std::string> locals;
    for (const auto& child : loop.body) collect_loop_locals(child, &locals);
    bool has_target = false;
    for (const auto& child : loop.body)
      if (!repeatable_target_stmt(child, loop.loopvar, locals, &has_target))
        return false;
    return has_target;
  }
  bool fun_effectful(const std::string& name);

  // Ask only the MIR interpreter.  Static-shape specialization below uses
  // this for selector values and for path-sensitive short-circuit decisions;
  // keeping it separate from try_eval_pure prevents recursive specialization.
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

  // Logical geometry only: this probe must never materialize a data value or
  // emit a graph op.  Everything it does not recognize declines to the
  // existing runtime-control path.
  StaticProbe<StaticView> try_static_view(const mir::Expr& e);

  StaticProbe<int64_t> try_static_shape_query(const mir::Expr& e);

  // Replace only shape queries proven from immutable logical geometry.  The
  // walk is lazy across Stan's short-circuit forms: an invalid subview in a
  // dead RHS/arm must not become a bind-time error merely because this probe
  // visited it.
  bool specialize_static_shapes(mir::Expr* e);

  std::optional<DataMap::Entry> try_eval_pure(const mir::Expr& e) {
    if (expr_effectful(e)) return std::nullopt;
    if (auto evaluated = try_eval_interpreter(e)) return evaluated;
    mir::Expr specialized = e;
    if (!specialize_static_shapes(&specialized)) return std::nullopt;
    return try_eval_interpreter(specialized);
  }
  DataMap::Entry eval_pure(const mir::Expr& e, const std::string& use) {
    if (expr_effectful(e))
      fail("effectful expression cannot be used for " + use, e.raw);
    return td.eval(e);
  }
  std::optional<Val> fold_const(const mir::Expr& e);

  // Integer argument of a density/pmf: values must be known at compile
  // time (int data, loop variables, or compile-time expressions).
  std::vector<int> int_arg_values(LoweredArgument& actual);
  bool runtime_integer_arguments(const stanli::DensitySpec& spec,
                                 CallArguments& actuals);
  Val lower_runtime_int_density(const mir::Expr& e,
                                const stanli::DensitySpec& spec,
                                CallArguments& actuals);

  // Matrix shape of an elementwise result: whichever operand carries one
  // (both must agree when both do).
  SlotInfo shape_of(const Val& a, const Val& b);

  // Two-argument scalar math with one int argument
  // (STANLI_SCALAR_BINARY_INT_FIRST_LIST and its SECOND twin): elementwise
  // with scalar broadcast like the all-real binaries, but shape_of does not
  // apply. Those two sides may legitimately carry different views --
  // `ldexp(matrix, array[,] int)` is a matrix, `falling_factorial(real,
  // array[,] int)` is an array -- so the result takes the real side's view
  // when it has one and the int side's when the real side is a scalar,
  // which is what the signature list says in every case.
  Val lower_binary_int(const BuiltinSpec& spec, CallArguments& actuals);

  // Stan's bound transforms, callable as ordinary functions rather than
  // written on a declaration. `<t>_constrain(x, bounds...)` is the value
  // half of the declaration transform, `<t>_jacobian(...)` is the same
  // value and also adds the transform's log absolute jacobian determinant
  // to the target, and `<t>_unconstrain(y, bounds...)` is the inverse.
  //
  // stanc3 marks the jacobian direction with an FnJacobian suffix and emits
  // no separate target statement for it, so the increment has to come from
  // here -- and only in log_prob, because the generated model instantiates
  // write_array with `jacobian__ = false`, which drops it.
  //
  // Argument 0 always carries the result's shape: every signature in the
  // library pairs it either with scalar bounds or with bounds of exactly
  // its own type, and none of them widens a scalar first argument against a
  // container bound.
  std::optional<Val> lower_callable_transform(const mir::Expr& e,
                                              CallArguments& actuals);

  // The inverse transforms. stan-math has no rev overloads for these: its
  // `log(y - lb)` is ordinary var arithmetic, which is what these
  // elementwise ops emit, so the composition is the reference rather than an
  // approximation of it, and no new kernel is needed.
  Val free_transform(uint16_t opcode, const std::vector<Val>& a, SlotInfo si,
                     int64_t n);

  // Value of a data-only expression at compile time. The interpreter
  // handles most cases; a UDF-local constant lives only as a slot, so fall
  // back to that slot's recorded fill.
  std::vector<double> const_values(const mir::Expr& e);

  std::vector<int> const_ints(const mir::Expr& e);

  // Inline a user-defined function at its call site: arguments are lowered
  // in the caller's scope, bound under the parameter names in a shadowed
  // scope, and the body lowers like any other statements (loops unroll,
  // data-only conditions resolve). Return ends the body with the result.
  // A call of a function with several results leaves them in `results`
  // and returns no value.
  Val lower_call_udf(const mir::Expr& e,
                     const std::function<void()>& before_body = {},
                     const UdfSpecialization& specialize = {},
                     std::vector<Val>* results = nullptr);
  // `(a, b) = f(x)`.
  void lower_multi_assign(const mir::Stmt& s);

  Val lower_runtime_rows_matvec(const Val& a, const Val& b,
                                const BuiltinProductMap& map);
  Val lower_multi_normal_rng(const mir::Expr& e, CallArguments& actuals);

  Val lower_dirichlet_rng(const mir::Expr& e, CallArguments& actuals);

  Val lower_categorical_rng(const mir::Expr& e, CallArguments& actuals);

  Val lower_library_rng(const mir::Expr& e, CallArguments& actuals,
                        const LibraryRngSpec& spec);
  Val lower_scalar_rng(const mir::Expr& e, CallArguments& actuals,
                       ScalarRng family);

  static bool is_int_sum_surface(const mir::Expr& e,
                                 bool allow_promoted = false) {
    // Parsing folds a scalar int-to-real Promotion onto the call. Its
    // integer-array argument still selects Stan's integer sum overload.
    const bool scalar_result = mir::is_unsized(e, mir::UnsizedLeaf::Int) ||
                               (allow_promoted && e.promoted &&
                                mir::is_unsized(e, mir::UnsizedLeaf::Real) &&
                                e.unsized.leaf == mir::UnsizedLeaf::Real);
    return e.kind == mir::Expr::FunApp && e.fn_lib == mir::Expr::Lib::StanLib &&
           e.name == "sum" && e.args.size() == 1 && scalar_result &&
           e.unsized.depth == 0 &&
           e.args[0].unsized.leaf == mir::UnsizedLeaf::Int &&
           e.args[0].unsized.depth == 1;
  }
  // Scalar int declarations normally stay in int_env.  A sum over an array
  // assembled from runtime RNG draws must instead bind to a graph slot.  The
  // named-value probe is intentionally non-lowering so ordinary compile-time
  // sums retain the interpreter path they already had.  Range validity is
  // checked by the guarded lowering, so an unknown runtime source fails
  // closed instead of falling back through the legacy real-valued reduction.
  bool runtime_int_sum_candidate(const mir::Expr& e) const {
    if (!is_int_sum_surface(e) || e.args[0].kind != mir::Expr::Var)
      return false;
    const auto value = scope.find(e.args[0].name);
    return value != scope.end() && !value->second.si.param_free;
  }
  bool runtime_int_binding(const mir::Expr& e) {
    return expr_effectful(e) || runtime_int_sum_candidate(e) ||
           runtime_int_extrema_candidate(e);
  }
  // Availability is independent of both MIR's AD type and param_free. A
  // data-only loop result lives in a slot without a compile-time observation.
  // This probe does not lower or execute anything (in particular, no UDF loop).
  bool needs_runtime_value(const mir::Expr& e);
  bool static_int_bookkeeping(const std::vector<mir::Stmt>& body);

  bool runtime_int_value(const mir::Expr& e) const;

  Val lower_runtime_int_sum(const mir::Expr& e, CallArguments& actuals);

  // map_rect checks that the three job arrays have matching OUTER sizes and
  // returns an empty vector before touching the shared parameters or the UDF
  // when that size is zero.  This is the one map_rect case which needs no
  // runtime callback at all (and is exercised by stanc3's mother model).
  // Nonempty calls deliberately keep falling through to the unsupported
  // function diagnostic.
  std::optional<Val> lower_empty_map_rect(const mir::Expr& e,
                                          CallArguments& actuals);

  mir::Expr slice_bound_literal(int64_t value, const std::string& raw);

  // Default/refused calls inline one whole-slice callback, preserving the
  // ordinary binder's argument evaluation, propto and data-only rules.
  // Native opt-in retains compact children after fixed-shape/effect proofs.
  Val lower_reduce_sum(const mir::Expr& e, CallArguments& actuals);

  Val lower_append_array(const mir::Expr& e, CallArguments& actuals);

  Val lower_funapp(const mir::Expr& e);

  // Density calls: the registry-planned kernels.
  std::optional<Val> lower_density_fn(const mir::Expr& e,
                                      CallArguments& actuals,
                                      const DensitySpec* selected);

  // A registered matrix operation, `map_out` receiving its shapes.
  Val lower_matrix_op(const mir::Expr& e, CallArguments& actuals,
                      const BuiltinSpec& spec,
                      BuiltinMatrixMap* map_out = nullptr);
  // The values a library function returning a tuple gives a MultiAssign.
  std::vector<Val> lower_library_results(const mir::Stmt& s, bool folded);

  // Elementwise math, reductions, and dot products.
  std::optional<Val> lower_eltwise_fn(const mir::Expr& e,
                                      CallArguments& actuals,
                                      const BuiltinSpec* builtin,
                                      const BuiltinSpec* unique_builtin);

  // Matrix shape and algebra: transposes, reshapes, factorizations,
  // slices, and concatenations.
  std::optional<Val> lower_matrix_fn(const mir::Expr& e,
                                     CallArguments& actuals);

  // The deprecated algebra_solver interfaces (Powell and Newton):
  //
  //   algebra_solver(f, x, y, x_r, x_i[, rel_tol, f_tol, max_steps])
  //
  // x is an initial guess.  It influences which root is selected but legacy
  // Stan Math intentionally returns value_type_t<y>, so only y participates
  // in autodiff.  Keep x as a graph input for values while stamping the op's
  // activity and result scalar type from y alone.
  Val lower_quadrature_fn(const mir::Expr& e, CallArguments& actuals);

  Val lower_algebra_fn(const mir::Expr& e, CallArguments& actuals);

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
  // The op tail both ODE families share: report an interpreter fallback,
  // emit OP_ODE and hand the spec to the graph.
  Val emit_ode(std::shared_ptr<OdeSpec> spec, const Val& z0, const Val& theta,
               int64_t N, int64_t S, SlotInfo result_si,
               std::optional<Val> t0 = std::nullopt,
               std::optional<Val> ts = std::nullopt);

  SlotInfo ode_result_view(const mir::Expr& e, int64_t N, int64_t S);

  // The modern variadic family: ode_rk45 / ode_bdf / ode_adams / ode_ckrk
  // and their _tol forms.
  //
  //   ode_SOLVER(f, y0, t0, ts, ...args)
  //   ode_SOLVER_tol(f, y0, t0, ts, rtol, atol, max_steps, ...args)
  //
  // Everything after the fixed prefix is passed straight through to the
  // right-hand side, in any number and any type. They reduce to the same
  // calling convention integrate_ode_* has always used -- autodiff reals
  // packed in order, data reals packed in order, integers as compile-time
  // constants -- so the kernel and the register machine are unchanged;
  // only the packing at this end is new.
  std::optional<Val> lower_ode_variadic(const mir::Expr& e,
                                        CallArguments& actuals);

  // The integrate_ode_* family.
  std::optional<Val> lower_ode_fn(const mir::Expr& e, CallArguments& actuals);

  // ---- statements -----------------------------------------------------------
  CompiledModel::ParamView parameter_view(const mir::Stmt& s, int slot,
                                          int64_t len);

  void lower_read_param(const mir::Stmt& s);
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
  // A tuple parameter's one block of free values. Each leaf's read gathers
  // its free values from it, so the block holds them element by element in
  // stanc3's order while the leaf keeps the layout of an ordinary array.
  struct TupleBlock {
    bool laid_out = false;
    // -1 when the leaves hold the block one after another, as a tuple not
    // in an array does: each leaf is then its own parameter slot.
    int slot = -1;
    size_t next_leaf = 0;
    std::map<std::string, std::vector<int>> gather;  // by leaf variable
    // The constrained value of each leaf read so far, for the columns.
    std::map<std::string, std::pair<int, ParamShape>> constrained;
  };
  std::map<std::string, TupleBlock> tuple_blocks;  // by tuple variable
  // The free values of tuple leaf `leaf`, from its parameter's block.
  int tuple_leaf_free(const mir::detail::TupleLeaf& leaf, int64_t raw_len,
                      const std::string& raw);
  // A tuple parameter's columns once its last leaf is read: whole leaves for
  // the interpreter, the CmdStan columns element by element.
  void tuple_parameter_views(const mir::detail::TupleLeaf& leaf);

  // The only name-keyed declaration protocol. Runtime values carry the same
  // static scalar type and SlotInfo in `scope`; this registry is needed only
  // before first binding.
  std::map<std::string, DeclView> decls;
  // A container that a region gave its size in a branch that may not have
  // run. The StanLIR region lowerer refuses such a region, so no region
  // registers one; the map stays for the structured-loop lowering.
  std::map<std::string, int> empty_status_slots;
  // Raises an error at run time if `name` is still empty here (a no-op
  // while no region registers an empty status).
  void require_assigned(const std::string& name);

  void count_data_copy(const std::map<std::string, DataMap::Entry>& env) {
    if (prep.enabled())
      prep.copied_data_bytes += static_cast<int64_t>(data_payload_bytes(env));
  }
  std::vector<std::pair<std::string, std::optional<DataMap::Entry>>> td_journal;
  void td_erase(const std::string& name) {
    auto it = td.env().find(name);
    if (it == td.env().end()) return;
    if (in_write_array) td_journal.emplace_back(name, it->second);
    td.env().erase(it);
  }
  void td_assign(const std::string& name, DataMap::Entry value) {
    if (in_write_array) {
      auto it = td.env().find(name);
      td_journal.emplace_back(name,
                              it == td.env().end()
                                  ? std::nullopt
                                  : std::optional<DataMap::Entry>(it->second));
    }
    td.env()[name] = std::move(value);
  }
  void td_rollback(size_t mark) {
    while (td_journal.size() > mark) {
      auto& [name, prior] = td_journal.back();
      if (prior)
        td.env()[name] = std::move(*prior);
      else
        td.env().erase(name);
      td_journal.pop_back();
    }
  }

  // Fills only grow and are truncated back, the graph is untouched, and the
  // data environment is journaled, so none of them is copied. The vectors in
  // `out` and the lists of slots below only grow as well.
  struct WaMark {
    std::optional<size_t> n_tp_start, n_gq_start;
    mir::OutputCursor output_cursor;
    size_t n_fills = 0, n_ops = 0, n_slots = 0, n_udata = 0, td_mark = 0;
    Graph::IdataMark idata_mark;
    size_t n_known_outputs = 0, n_target_terms = 0, n_jac_slots = 0,
           n_extra_roots = 0;
    std::map<std::string, TupleBlock> tuple_blocks;
    size_t n_param_leaves = 0;
    size_t n_param_names = 0, n_views = 0, n_unc_params = 0,
           n_interpreter_fallbacks = 0, n_reduce_sum_fallbacks = 0,
           n_synthetic_names = 0;
    int64_t n_unconstrained = 0;
    std::string reduce_sum_notice;
    bool transformed_data_draws = false;
  };
  template <typename T>
  using NamedSaves = std::vector<std::pair<std::string, std::optional<T>>>;
  struct WaSnapshot : WaMark {
    NamedSaves<Val> scope;
    NamedSaves<DeclView> decls;
    NamedSaves<long> int_env;
    NamedSaves<DataMap::Entry> data_env;
    std::vector<std::pair<std::string, bool>> int_locals;
  };
  WaMark wa_mark() {
    WaMark m;
    m.n_tp_start = n_tp_start;
    m.n_gq_start = n_gq_start;
    m.output_cursor = output_cursor;
    m.n_fills = out.fills.size();
    m.n_ops = g.ops.size();
    m.n_synthetic_names = synthetic_names.size();
    m.n_slots = g.slots.size();
    m.n_known_outputs = known_outputs.size();
    m.n_target_terms = target_terms.size();
    m.n_jac_slots = jac_slots.size();
    m.n_extra_roots = extra_roots.size();
    m.idata_mark = g.idata_mark();
    m.n_udata = g.udata_pool.size();
    m.td_mark = td_journal.size();
    m.n_param_names = out.param_names.size();
    m.n_views = out.views.size();
    m.n_unc_params = out.unc_params.size();
    m.n_param_leaves = out.param_leaves.size();
    m.tuple_blocks = tuple_blocks;
    m.n_interpreter_fallbacks = out.interpreter_fallbacks.size();
    m.n_reduce_sum_fallbacks = out.reduce_sum_fallbacks.size();
    m.n_unconstrained = out.n_unconstrained;
    m.reduce_sum_notice = out.reduce_sum_notice;
    m.transformed_data_draws = out.transformed_data_draws;
    return m;
  }
  void wa_rollback(const WaMark& m) {
    n_tp_start = m.n_tp_start;
    n_gq_start = m.n_gq_start;
    output_cursor = m.output_cursor;
    const auto truncate = [](auto& v, size_t n) {
      v.erase(v.begin() + (std::ptrdiff_t)n, v.end());
    };
    truncate(out.fills, m.n_fills);
    truncate(out.param_names, m.n_param_names);
    truncate(out.views, m.n_views);
    truncate(out.unc_params, m.n_unc_params);
    truncate(out.param_leaves, m.n_param_leaves);
    tuple_blocks = m.tuple_blocks;
    truncate(out.interpreter_fallbacks, m.n_interpreter_fallbacks);
    truncate(out.reduce_sum_fallbacks, m.n_reduce_sum_fallbacks);
    out.n_unconstrained = m.n_unconstrained;
    out.reduce_sum_notice = m.reduce_sum_notice;
    out.transformed_data_draws = m.transformed_data_draws;
    g.ops.resize(m.n_ops);
    g.slots.resize(m.n_slots);
    swept_slot_active.clear();
    swept_activity_ops = 0;
    g.idata_rollback(m.idata_mark);
    g.udata_pool.resize(m.n_udata);
    // Later lowering reuses the removed slot numbers, so drop every entry
    // that names one. A stale cached constant would otherwise point at a
    // slot that no longer exists, or at whatever the next statement puts
    // there.
    truncate(known_outputs, m.n_known_outputs);
    truncate(target_terms, m.n_target_terms);
    truncate(jac_slots, m.n_jac_slots);
    truncate(extra_roots, m.n_extra_roots);
    const int first_removed = static_cast<int>(m.n_slots);
    for (auto it = const_cache.begin(); it != const_cache.end();)
      it = it->second >= first_removed ? const_cache.erase(it) : std::next(it);
    for (auto it = observations.begin(); it != observations.end();)
      it = it->first.slot >= first_removed ? observations.erase(it)
                                           : std::next(it);
    int_ranges.erase(int_ranges.lower_bound(first_removed), int_ranges.end());
    real_ranges.erase(real_ranges.lower_bound(first_removed),
                      real_ranges.end());
    int_initialized_prefix.erase(
        int_initialized_prefix.lower_bound(first_removed),
        int_initialized_prefix.end());
    td_rollback(m.td_mark);
    for (size_t i = m.n_synthetic_names; i < synthetic_names.size(); ++i) {
      scope.erase(synthetic_names[i]);
      decls.erase(synthetic_names[i]);
    }
    truncate(synthetic_names, m.n_synthetic_names);
  }
  template <typename Map>
  static NamedSaves<typename Map::mapped_type> save_named(
      const Map& map, const std::set<std::string>& names) {
    NamedSaves<typename Map::mapped_type> saves;
    saves.reserve(names.size());
    for (const std::string& name : names) {
      const auto found = map.find(name);
      saves.emplace_back(name, found == map.end()
                                   ? std::nullopt
                                   : std::optional(found->second));
    }
    return saves;
  }
  template <typename Map>
  static void restore_named(Map& map,
                            NamedSaves<typename Map::mapped_type>& saves) {
    for (auto& [name, value] : saves) {
      if (value)
        map.insert_or_assign(name, std::move(*value));
      else
        map.erase(name);
    }
  }
  // Restores only the given names, which must include every name the
  // rolled-back statement can declare or assign. log_prob does not journal
  // the data environment, so there the names in `data_written` keep their
  // data values too.
  WaSnapshot wa_snapshot(const std::set<std::string>& names,
                         const std::set<std::string>* data_written = nullptr) {
    WaSnapshot s;
    static_cast<WaMark&>(s) = wa_mark();
    s.scope = save_named(scope, names);
    s.decls = save_named(decls, names);
    s.int_env = save_named(int_env, names);
    if (data_written && !in_write_array)
      s.data_env = save_named(td.env(), *data_written);
    s.int_locals.reserve(names.size());
    for (const std::string& name : names)
      s.int_locals.emplace_back(name, int_locals.count(name) > 0);
    return s;
  }
  // Puts back the named values only; the graph keeps what was added since.
  void wa_restore_names(WaSnapshot& s) {
    restore_named(scope, s.scope);
    restore_named(decls, s.decls);
    restore_named(int_env, s.int_env);
    restore_named(td.env(), s.data_env);
    for (const auto& [name, present] : s.int_locals) {
      if (present)
        int_locals.insert(name);
      else
        int_locals.erase(name);
    }
  }
  void wa_restore(WaSnapshot& s) {
    wa_restore_names(s);
    wa_rollback(s);
  }
  // Isolated structured candidates reuse expression lowering, typed views and
  // the ordinary kernel vocabulary.
  using RegionNode = StructuredLoop::Node;
  RegionNode* region_current = nullptr;
  // Puts region_current back when a scope ends. A refused candidate throws out
  // of a child node that is a local of the frame being unwound, and lowering
  // can catch the refusal and go on.
  struct RegionRestore {
    RegionNode*& current;
    RegionNode* const saved = current;
    ~RegionRestore() { current = saved; }
  };
  size_t region_emitted = 0;
  std::map<std::string, Val> region_cells;
  std::map<std::string, IntRange> region_analysis_ints;
  int region_control_depth = 0;
  bool region_control_active = false;
  // Set once the region retains a branch or while loop whose condition depends
  // on a parameter. Replay checks each such decision and records again when one
  // changes between executions.
  bool region_parameter_control = false;
  unsigned structured_outer_depth = 0;
  bool region_unreachable = false;
  std::set<std::string> region_unsized_unagreed;
  // Where each local that the structured region declares is declared: its
  // statement list and its index there.
  std::map<std::string, std::pair<const std::vector<mir::Stmt>*, size_t>>
      region_decl_sites;
  std::map<std::pair<const mir::Expr*, std::string>, std::optional<RealRange>>
      region_enumerated_cache;

  // These limits govern only newly admitted output blocks. Existing retained
  // loops keep their selection policy. Weighted elements/visits bound work and
  // recording proxies; they are not a promise about total process RSS.
  bool bounded_output = false;
  uint64_t bounded_output_elements = 0, bounded_output_weighted_elements = 0;
  uint64_t bounded_output_visits = 0, bounded_output_multiplier = 1;
  bool bounded_output_dynamic = false;

  // A deliberately small, closed grammar: dynamic containers never escape or
  // reach a consumer whose logical-length behavior has not been audited here.
  // This scan mutates no lowering state and invokes no interpreter probes.
  bool bounded_output_candidate(const mir::Stmt& root,
                                std::set<std::string>* references);

  // A refusal-only check for a nested container's unavoidable update slot.
  // Follow straight-line integer definitions and declaration-time shapes, then
  // the same maximum trip counts used by bounded lowering. Unknown control or
  // ranges defer to the ordinary isolated trial; this never admits a program.
  bool bounded_nested_update_over_budget(const mir::Stmt& root);

  // Matches ostream's default floating-point formatting.
  static std::string fmt_g(double v);

  void region_flush();
  void region_append(RegionNode node);

  // A small data-only UDF can determine a shape exactly even though the
  // retained numerical region cannot fold the surrounding control. Probe it
  // under a hard statement budget so shape discovery cannot turn a compact
  // loop into an unbounded preparation-time replay.
  std::optional<DataMap::Entry> region_bounded_data_value(const mir::Expr& e);

  std::optional<int64_t> region_bounded_data_integer(const mir::Expr& e);

  void region_alias(int dst, int src);

  // Evaluate a data-only scalar over the finite integer ranges currently in
  // scope.  This keeps reusable loop analysis compact: it visits the data
  // points, but never emits or unrolls the numerical loop body.
  std::optional<RealRange> region_enumerated_data_range(const mir::Expr& e);

  std::optional<RealRange> region_real_range(const mir::Expr& e);

  // Number of scalar elements per outer entry for the bounded, rectangular
  // real-array contract. Inner extents are fixed; no padding occurs within an
  // entry. The outer logical extent remains distinct from total element count.
  std::optional<int64_t> bounded_outer_width(const Val& value);

  std::optional<IntRange> region_range(const mir::Expr& e);
  void region_forget(const std::string& name);
  Val region_cell(const std::string& name);
  void region_prepare_cells(const mir::Stmt& s);
  // A zero-size or unsized local takes its shape from its first whole
  // assignment; branch arms that assign it share one cell, sized from the
  // static shape they agree on. A nonzero size is refused unless every
  // path assigns the local before reading it or leaving.
  bool deferred_unsized(const std::string& name) const;
  bool region_size_deferred(const std::string& name, const mir::Stmt& s);
  // A reusable body must account for every iteration, not just the incoming
  // values. Compute a conservative fixed point over source dependencies before
  // selecting kernels, and discard first-iteration integer observations.
  bool region_depends(const mir::Expr& e, const std::set<std::string>& active);
  std::set<std::string> region_dependencies(const mir::Stmt& s);
  // A carried integer that a counted loop only ever increments, by amounts
  // that do not depend on anything the loop writes, stays within its range
  // on entry widened by the trip count times the largest steps. Each
  // increment counts as optional, which covers branches, break and continue.
  // Sets the range and returns true when that proof applies.
  bool region_counted_range(const mir::Stmt& loop, const std::string& name,
                            const std::vector<std::string>& writes);
  void region_widen_carried(const mir::Stmt& s,
                            const std::set<std::string>& active);
  void region_assign(const std::string& name, Val value,
                     std::optional<IntRange> range = {},
                     std::optional<RealRange> real_range = {});

  void region_refine_condition(const mir::Expr& e, bool truth);

  // Compile a fixed-shape indexed access; values of selectors stay runtime.
  Val region_index(const Val& base, const std::vector<mir::Expr>& selectors,
                   mir::UnsizedView result_view, const Val* rhs = nullptr);
  static bool region_nested_return(const mir::Stmt& s, bool control = false);
  // Resolve a pure boolean from any observed data subexpression.  The MIR
  // interpreter can only evaluate the complete expression, so an unknown
  // loop counter in `counter > 0 && disabled == 0` otherwise hides the
  // constant-false RHS and makes us compile an unreachable arm.
  std::optional<bool> region_static_truth(const mir::Expr& e);

  std::optional<Val> region_expr(const mir::Expr& e);

  static const std::map<std::string, int>& runtime_comparisons();
  static const std::map<std::string, int>& runtime_int_arithmetic();
  static bool runtime_scalar_form(const mir::Expr& e);

  bool write_array_unregioned() const;
  bool runtime_only(const mir::Expr& e);
  bool runtime_int_expression(const mir::Expr& e);
  bool runtime_selector(const mir::Expr& index);
  std::optional<long> static_int(const mir::Expr& e);
  void bind_runtime_int(const std::string& name, const mir::Expr& e,
                        const std::string& raw);

  // These kernels also serve consumers outside a retained region. Integer
  // identity and dependence do not imply that a value is known at prepare.
  std::optional<Val> lower_runtime_scalar(const mir::Expr& e);

  // An integer guard supplies an upper bound only when every non-exiting
  // iteration has an unconditional positive update and the endpoint is
  // invariant.
  std::optional<int64_t> region_while_capacity(const mir::Stmt& s,
                                               std::string* proven_counter);
  // A complete iteration must write a[i] on every path. Other writes may
  // overwrite those elements, but cannot escape the union of all written
  // ranges. This proves initialization of the live extent, without executing
  // the body during preparation or changing its runtime control/evaluation
  // order.
  void region_prove_bounded_int_fill(const mir::Stmt& loop, int64_t capacity);

  // A retained loop or branch stays open while its body lowers, so a return
  // has no way out through it.
  void lower_region_body(const std::vector<mir::Stmt>& body);

  Flow lower_region_stmt(const mir::Stmt& s);
  static bool region_condition_data(const mir::Expr& e);
  bool region_runtime_control(const mir::Stmt& root) const;

  static bool same_mir_expr(const mir::Expr& a, const mir::Expr& b);
  // Whether an iteration of `loop`, or of a loop inside it, can read what an
  // earlier iteration wrote: a name from outside the loop is assigned in the
  // body and read other than at an index, shared with every write of it,
  // that depends on the loop variable. Names in `scratch` count as local to
  // `loop` itself but not to the loops inside it. `inner_answers` holds what
  // was found for the loops inside, so a deep nest is not asked again at
  // every level.
  static bool loop_carries_value(
      const mir::Stmt& loop, const std::set<std::string>* scratch = nullptr,
      std::map<const mir::Stmt*, bool>* inner_answers = nullptr);
  // Names from outside `loop` that each iteration overwrites in full before it
  // reads them, so none holds a value from one iteration to the next. A full
  // write is a whole assignment, or a loop over 1..n whose only statement
  // assigns x[k] where x has n elements, as in a mixture's
  // `for (k in 1:K) ps[k] = ...; target += log_sum_exp(ps);`.
  std::set<std::string> loop_scratch_names(const mir::Stmt& loop);
  // loop_carries_value, except that scratch arrays carry nothing.
  bool loop_carries_dependence(const mir::Stmt& loop);
  // Unrolling pays when later passes fold the copies of the body into fewer,
  // wider operations. A value carried between iterations leaves a serial
  // chain they cannot fold, and once the write_array graph is this large each
  // unrolled operation costs several times more per draw than it does in a
  // small graph, while a retained loop replays at a flat cost per iteration.
  // covid19imperial's generated quantities unroll to 587k operations; with
  // them retained a draw is 2.6x faster.
  static constexpr size_t kRetainWriteArrayLoopOps = size_t{1} << 16;
  bool write_array_loop_retained(const mir::Stmt& s, int64_t lo, int64_t hi);
  // log_prob has the same problem on a much larger scale. Each unrolled
  // operation costs about 6 ns per gradient in a small graph and 15 ns once
  // the graph passes 1M operations, from cache pressure on the 336-byte
  // KernelCtx that each one carries, while a retained loop replays at about
  // 10 ns per instruction. The two break even between 384k and 576k raw
  // operations, and a loop is kept only when it is itself large.
  static constexpr size_t kRetainLoopGraphOps = size_t{1} << 17;
  static constexpr size_t kRetainLoopOps = size_t{1} << 14;
  static constexpr size_t kRetainLoopOpsPerTrip = 32;
  // A retained loop's integers exist only at run time, too late for a later
  // declaration that a count kept by the loop sizes.
  // With `among`, only an integer in that set counts.
  static bool loop_assigns_outer_int(
      const mir::Stmt& loop, const std::set<std::string>* among = nullptr);
  bool log_prob_loop_may_retain(const mir::Stmt& s, int64_t trips);
  bool log_prob_loop_retained(size_t loop_ops, int64_t trips) const;
  bool region_auto_profitable(
      const mir::Stmt& s,
      std::optional<std::pair<int64_t, int64_t>> exact_bounds) const;
  // Positive, deliberately narrow profitability evidence. Tiny scalar runs
  // avoid region dispatch/version bookkeeping and expose the existing scalar
  // fusion path, while duplicating only a bounded amount of compiler work.
  // Merely fitting the expansion limit is NOT evidence for unrolling.
  static bool region_scalar_expression(const mir::Expr& e);
  static bool region_scalar_body(const mir::Stmt& s);
  bool region_unroll_profitable(const mir::Stmt& s);
  uint64_t region_cost(const mir::Stmt& s, uint64_t limit, unsigned depth = 0);

  // `before_publish` runs once the candidate has passed every refusal, just
  // before the loop is added to the graph.
  bool try_lower_region(
      const mir::Stmt& s,
      std::optional<std::pair<int64_t, int64_t>> exact_bounds = std::nullopt,
      const std::set<std::string>* output_references = nullptr,
      const std::function<void()>& before_publish = {});

  Flow lower_stmt(const mir::Stmt& s) {
    ++prep.lowered_statements;
    if (bounded_specialization &&
        ++specialization_steps > specialization_step_limit)
      throw SpecializationRefused{};
    if (region_current) {
      const Flow flow = lower_region_stmt(s);
      if (flow == Flow::Next &&
          (s.kind == mir::Stmt::For || s.kind == mir::Stmt::While))
        region_unreachable = false;
      return flow;
    }
    const bool loop = s.kind == mir::Stmt::For || s.kind == mir::Stmt::While;
    structured_outer_depth += loop;
    const ScopeExit leave{[&] { structured_outer_depth -= loop; }};
    return lower_stmt_impl(s);
  }
  // An if whose condition only the run decides and that holds no break or
  // continue: lower_stmt_impl compiles it to an island.
  bool runtime_if(const mir::Stmt& s);
  // Lowers `body` in order up to the first statement that leaves it.
  // Consecutive runtime ifs become one island that runs them in order, so
  // the program enters one island instead of one per if.
  Flow lower_stmts(const std::vector<mir::Stmt>& body) {
    for (size_t i = 0; i < body.size();) {
      size_t j = i;
      if (!region_current)
        while (j < body.size() && runtime_if(body[j])) ++j;
      if (j - i > 1) {
        mir::Stmt run;
        run.kind = mir::Stmt::SList;
        run.body.assign(body.begin() + (std::ptrdiff_t)i,
                        body.begin() + (std::ptrdiff_t)j);
        prep.lowered_statements += (int64_t)(j - i);
        if (bounded_specialization &&
            (specialization_steps += j - i) > specialization_step_limit)
          throw SpecializationRefused{};
        lower_runtime_ifelse(run);
        i = j;
        continue;
      }
      if (const Flow flow = lower_stmt(body[i]); flow != Flow::Next)
        return flow;
      ++i;
    }
    return Flow::Next;
  }
  // A section's own statements: nothing encloses them to break out of or
  // return from.
  void lower_top_stmt(const mir::Stmt& s) {
    if (lower_stmt(s) != Flow::Next)
      fail("break, continue or return outside a loop or function", s.raw);
  }
  bool lower_wa_top_stmt(const mir::Stmt& s, std::string* why);
  // How deeply user functions inline into one another (lower_funapp).
  static constexpr int kMaxUdfDepth = 256;
  Flow lower_stmt_impl(const mir::Stmt& s);
  void lower_simple_stmt(const mir::Stmt& s);

  // Scalar terms reduce through chained ADD_N ops (6-input limit per op).
  int reduce_terms(std::vector<int> terms);

  // The write_array graph: same unconstrained draw in, every CSV column out.
  // Forward-only, so no target, no jacobian, no adjoints, and no per-lane
  // partitioning or islands -- reroll, constfold, and CSE still apply,
  // because generated quantities are unrolled over the data exactly like
  // the model block is.
  struct PassPlan {
    bool constfold;
    bool partition;
    bool elide_stores;
    bool cse;
    bool island;
    // share_symmetric_eigensolves; its proof covers the log-density graph.
    bool eigen_share;
  };
  // Every pass.
  static constexpr PassPlan kLogProbPasses{true, true, true, true, true, true};
  // Forward-only graph: no target terms to partition, no stores to elide, no
  // islands.
  static constexpr PassPlan kWriteArrayPasses{true, false, false,
                                              true, false, false};
  // Higher-order callback body: no constfold, because imported inactive
  // inputs are runtime bindings it would evaluate against zero storage; no
  // islands.
  static constexpr PassPlan kCallbackPasses{false, true,  true,
                                            true,  false, false};
  // Shared tail of both lowerings: inplace/store-forward/reroll always run;
  // the rest is gated by plan so write_array can skip the passes that assume
  // a scalar log-density result. Ordering constraints between the stages
  // that do run are noted where each stage starts.
  void run_passes(const std::vector<int>& roots, const PassPlan& plan);

  CompiledModel::WriteArray run_write_array(const mir::Program& p);

  CompiledModel run(const mir::Program& p);
};

// compile_model's direct path (lower_direct.cpp): `lo` prepares the data
// and hosts the hooks; log_prob and write_array lower straight from MIR to
// one StanLIR program each.
CompiledModel lower_direct(Lowering& lo, const mir::Program& p,
                           const CompileOptions& options);

}  // namespace lower_detail
}  // namespace stanli

#endif
