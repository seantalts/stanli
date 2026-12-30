// MIR -> StanLIR (stanlir_lower_mir.hpp).
//
// Values. Every MIR value lowers to one StanLIR value: a language scalar to
// a rank-0 value (I32 for an int, F64 for a real), and every container to a
// rank-1 F64 vector in graph storage order (arrays outer-major, matrix
// leaves column-major). Integer containers hold exact integers as F64, as
// graph slots do. A value can also be known at compile time; it then has no
// StanLIR value until an op needs one, and each use materializes its own
// constant in the current region, so a constant never escapes the region
// that defines it.
//
// Environment. Names live in a stack of scopes. Scope 0 holds the caller's
// names (live-ins, and outer locals that the region assigns); an inlined
// function starts a frame that sees only its own scopes. Control-flow flags
// (break, continue, return) are I32 pseudo-names in the same scopes, so the
// If and loop merges carry them like any other variable.
#include <stanli/ablate_pass.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/packet_unary.hpp>

#include <stanli/assign_size.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/callable_transform.hpp>
#include <stanli/callback.hpp>
#include <stanli/compile.hpp>
#include <stanli/container_shape.hpp>
#include <stanli/rejection.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/density_registry.hpp>
#include <tuple>
#include <stanli/function_ref.hpp>
#include <stanli/function_registry.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/large_stack.hpp>
#include <stanli/rng_family.hpp>
#include <stanli/message.hpp>
#include <stanli/mir_message.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/structured_check.hpp>
#include <stanli/unconstrain.hpp>
#include <stanli/stanlir_fuse_glm.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_small_matrix.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_parfor.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/stdlib_mir.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "mir_common.hpp"

namespace stanli {
namespace ir {
namespace {
using mir::Expr;
using mir::Stmt;
using mir::UnsizedLeaf;
using std::nullopt;
using std::optional;
using std::pair;
using std::string;
using std::string_view;
using std::to_string;
using std::vector;

// A construct outside what this lowerer covers. The caller keeps its other
// path; nothing about the model is wrong. Carries the innermost rolled loop,
// int-loop mark, and version statement captured at the throw site so refusal
// handling requires no thread-local side channels.
struct Refuse {
  string why;
  const Stmt* refused_loop = nullptr;
  size_t refused_mark = 0;
  const Stmt* version_stmt = nullptr;
};
#if defined(__GNUC__) || defined(__clang__)
#define STANLI_L_COLD __attribute__((noinline, cold))
#else
#define STANLI_L_COLD
#endif
[[noreturn]] STANLI_L_COLD void refuse(string why) {
  throw Refuse{std::move(why)};
}
[[noreturn]] STANLI_L_COLD void refuse(const char* why) { throw Refuse{why}; }
string join_sv(string_view a, string_view b, string_view c, string_view d,
               string_view e) {
  string s;
  s.reserve(a.size() + b.size() + c.size() + d.size() + e.size());
  return s.append(a).append(b).append(c).append(d).append(e);
}
[[noreturn]] STANLI_L_COLD void refuse_cat(string_view a, string_view b,
                                           string_view c = {},
                                           string_view d = {},
                                           string_view e = {}) {
  throw Refuse{join_sv(a, b, c, d, e)};
}

// The first whole assignment to a container whose size is not known yet:
// a local the region declares with size zero, as stanc3 declares an inlined
// function's return value. Slots do not resize, so the region is lowered
// again with the name declared at this shape, which then holds on every
// path, as the graph lowering adopts it.
struct AdoptShape {
  string name;
  OuterValue view;
  bool local = false;
};

// Runtime lowering paths that can yield to an enclosing unrollable rolled loop.
// Putting every decision behind should_prefer_unroll() prevents a new runtime
// fallback from silently preempting loop unrolling (or forcing unroll on
// operations with dedicated rolled ranged kernels like log_sum_exp / prod).
enum class UnrollSite {
  RangedReduction,        // sum / mean / sd / variance / min / max over range
  RangedLseOrProd,        // log_sum_exp / prod (dedicated rolled kernels)
  RuntimeSliceLoop,       // composed runtime-slice reductions and densities
  BoundedDeclare,         // dynamic container declaration with static cap
  BoundedSlice,           // 1D/2D runtime slice on non-bounded base
  BoundedLinalg,          // active-dimension OP_BOUNDED_* linalg and MVN
  RuntimeOutcomeDensity,  // non-scalar outcome or GLM layout density
};

struct UnrollContext {
  const Stmt* loop = nullptr;
  size_t mark = 0;
  bool can_unroll = false;
  bool in_rolled_loop() const { return loop != nullptr; }
};

struct RetryState {
  std::map<string, OuterValue> local_shapes;
  std::set<const Stmt*> unroll_loops;
  std::set<const Stmt*> version_stmts;
  int restarts = 0;
};

struct RefusalPlan {
  const Stmt* nested_loop = nullptr;
  const Stmt* version_stmt = nullptr;
  const Stmt* refused_loop = nullptr;
};

// Shared refusal priority rule used by both Lowerer::for_stmt's LoopSnapshot
// rollback and every outer lowering retry driver:
//   1. An inner rolled loop pushed after r.refused_mark that made a known int
//      unknown (cheaper to unroll than the outer refused loop).
//   2. A statement to version on a literal choice (when allow_version is true).
//   3. r.refused_loop itself.
//   4. Outside every rolled loop, the latest un-unrolled loop in int_loops.
RefusalPlan resolve_refusal(const Refuse& r,
                            const vector<const Stmt*>& int_loops,
                            const std::set<const Stmt*>& unroll_loops,
                            bool allow_version) {
  RefusalPlan plan;
  if (r.refused_loop) {
    for (size_t k = int_loops.size(); k-- > r.refused_mark;) {
      if (!unroll_loops.count(int_loops[k])) {
        plan.nested_loop = int_loops[k];
        plan.refused_loop = int_loops[k];
        break;
      }
    }
  }
  if (!plan.refused_loop && allow_version && r.version_stmt) {
    plan.version_stmt = r.version_stmt;
    return plan;
  }
  if (!plan.refused_loop) plan.refused_loop = r.refused_loop;
  for (size_t k = int_loops.size(); !plan.refused_loop && k-- > 0;) {
    if (!unroll_loops.count(int_loops[k])) plan.refused_loop = int_loops[k];
  }
  return plan;
}

bool apply_refusal_plan(RetryState* state, const RefusalPlan& plan) {
  if (plan.version_stmt &&
      state->version_stmts.insert(plan.version_stmt).second)
    return true;
  if (plan.refused_loop && state->unroll_loops.insert(plan.refused_loop).second)
    return true;
  return false;
}

bool apply_adopt_shape(RetryState* state, const AdoptShape& adopt,
                       string* why) {
  if (!adopt.local) {
    *why = "internal: outer " + adopt.name + " has no size";
    return false;
  }
  if (!state->local_shapes.emplace(adopt.name, adopt.view).second) {
    *why = "internal: " + adopt.name + " sized twice";
    return false;
  }
  return true;
}

struct ExportIntLoops {
  const vector<const Stmt*>& src;
  vector<const Stmt*>* dst;
  ~ExportIntLoops() {
    if (dst) *dst = src;
  }
};

template <typename AttemptFn, typename OnAdoptFailFn, typename OnRefuseFn>
auto run_with_restarts(RetryState* state, bool allow_unroll_retry,
                       bool allow_version, bool count_restarts,
                       AttemptFn&& attempt, OnAdoptFailFn&& on_adopt_fail,
                       OnRefuseFn&& on_refuse) {
  while (true) {
    vector<const Stmt*> int_loops;
    try {
      return attempt(&int_loops);
    } catch (const AdoptShape& adopt) {
      string why;
      if (!apply_adopt_shape(state, adopt, &why))
        return on_adopt_fail(std::move(why), state->restarts);
      if (count_restarts) ++state->restarts;
    } catch (const Refuse& r) {
      if (allow_unroll_retry) {
        const RefusalPlan plan =
            resolve_refusal(r, int_loops, state->unroll_loops, allow_version);
        if (apply_refusal_plan(state, plan)) {
          if (count_restarts) ++state->restarts;
          continue;
        }
      }
      return on_refuse(r, state->restarts);
    }
  }
}

struct DepthGuard {
  int& depth;
  bool active;
  DepthGuard(int& d, bool on = true) : depth(d), active(on) {
    if (active) ++depth;
  }
  ~DepthGuard() {
    if (active) --depth;
  }
};

template <typename T>
struct ScopeRestore {
  T& slot;
  T saved;
  ScopeRestore(T& target) : slot(target), saved(target) {}
  ~ScopeRestore() { slot = saved; }
};

template <typename LowererT>
struct TempBindingGuard {
  LowererT& L;
  size_t scope_idx;
  size_t frame_idx;
  vector<string> added;
  vector<pair<string, optional<bool>>> saved_formals;

  explicit TempBindingGuard(LowererT& lowerer)
      : L(lowerer),
        scope_idx(lowerer.scopes_.size() - 1),
        frame_idx(lowerer.frames_.size() - 1) {}
  TempBindingGuard(const TempBindingGuard&) = delete;
  TempBindingGuard& operator=(const TempBindingGuard&) = delete;

  template <typename BindingT>
  void bind(const string& nm, BindingT&& binding, bool ad) {
    L.scopes_[scope_idx][nm] = std::forward<BindingT>(binding);
    added.push_back(nm);
    auto& formals = L.frames_[frame_idx].formals;
    auto fit = formals.find(nm);
    saved_formals.emplace_back(
        nm, fit != formals.end() ? optional<bool>(fit->second) : nullopt);
    formals[nm] = ad;
  }

  ~TempBindingGuard() {
    if (scope_idx < L.scopes_.size()) {
      auto& scope = L.scopes_[scope_idx];
      for (const string& nm : added) scope.erase(nm);
    }
    if (frame_idx < L.frames_.size()) {
      auto& formals = L.frames_[frame_idx].formals;
      for (const auto& [nm, prev] : saved_formals) {
        if (prev)
          formals[nm] = *prev;
        else
          formals.erase(nm);
      }
    }
  }
};

template <typename LookupFn>
bool is_known_int_expr_pure(const Expr& ex, const LookupFn& lookup_fn) {
  if (ex.kind == Expr::LitInt) return true;
  if (ex.kind == Expr::Var) return lookup_fn(ex.name);
  if (ex.kind == Expr::FunApp && ex.fn_lib == Expr::Lib::StanLib &&
      !ex.args.empty() &&
      (ex.name == "Plus__" || ex.name == "Minus__" || ex.name == "Times__" ||
       ex.name == "PMinus__" || ex.name == "PPlus__")) {
    for (const Expr& sub : ex.args)
      if (!is_known_int_expr_pure(sub, lookup_fn)) return false;
    return true;
  }
  return false;
}

vector<size_t> collect_diff_args(const mir::FunDef& f, const vector<bool>& vars,
                                 bool* any_var) {
  vector<size_t> diff;
  *any_var = false;
  for (size_t k = 0; k < f.arg_views.size(); ++k) {
    if (f.arg_data_only[k] || f.arg_views[k].leaf == UnsizedLeaf::Int) continue;
    diff.push_back(k);
    *any_var = *any_var || vars[k];
  }
  return diff;
}

template <typename AttemptFn, typename OnAdoptFailFn, typename OnRefuseFn,
          typename OnExceptionFn>
auto run_with_restarts_catching(RetryState* state, bool allow_unroll_retry,
                                bool allow_version, bool count_restarts,
                                AttemptFn&& attempt,
                                OnAdoptFailFn&& on_adopt_fail,
                                OnRefuseFn&& on_refuse,
                                OnExceptionFn&& on_exception) {
  return run_with_restarts(
      state, allow_unroll_retry, allow_version, count_restarts,
      [&](vector<const Stmt*>* int_loops) -> decltype(attempt(int_loops)) {
        try {
          return attempt(int_loops);
        } catch (const AdoptShape&) {
          throw;
        } catch (const Refuse&) {
          throw;
        } catch (const std::bad_alloc&) {
          throw;
        } catch (const std::exception& error) {
          return on_exception(error, state->restarts);
        }
      },
      std::forward<OnAdoptFailFn>(on_adopt_fail),
      std::forward<OnRefuseFn>(on_refuse));
}

// The matrix axis that index argument `k` of a slice names a position on
// (1 the rows, 2 the columns), or 0 for an extent or another slice. Only
// these positions may be known at run time alone (Lowerer::slice_shift).
int slice_position_axis(BuiltinSlice slice, size_t k) {
  if (slice == BuiltinSlice::Col) return k == 0 ? 2 : 0;
  if (slice == BuiltinSlice::Segment || slice == BuiltinSlice::Row)
    return k == 0 ? 1 : 0;
  if (slice == BuiltinSlice::SubCol || slice == BuiltinSlice::SubRow ||
      slice == BuiltinSlice::Block)
    return k == 0 ? 1 : k == 1 ? 2 : 0;
  return 0;
}

// Loops with known bounds unroll up to this many trips (each copy then has
// static extents); longer loops become one StanLIR For.
constexpr int64_t kUnrollMax = 256;
// A region refused with that limit (most often because a rolled body needs
// the loop variable as a compile-time integer: an integer outcome, a size
// or a static index) is lowered again with loops unrolled up to this many
// trips, as the register programs that preceded StanLIR did.
constexpr int64_t kUnrollRetryMax = 1 << 16;
// A rolled loop keeps a density call with an integer outcome that only the
// trip knows, such as y[i] (runtime_outcome_density), in two cases. The
// first is a loop that no other loop encloses, whose body and the user
// functions that it calls do not branch (branches): vectorize_loops then
// packs the trips' outcomes into one vector call's idata, as
// pass_reroll_densities does for the copies of an unrolled loop, without
// making the copies. The second is a loop whose trips carry state from one
// to the next (carries_state), when unrolling it would copy at least this
// many MIR nodes (trips times the body's nodes): its density terms read the
// carried state, so no pass can make them one vector call, and the copies
// would cost preparation time and code size without a later gain. Any other
// loop unrolls, which makes its outcomes compile-time constants: a branch
// on an outcome (a hurdle model's y[i] == 0) then folds away, and equal
// terms merge.
constexpr int64_t kRolledOutcomeMin = int64_t(1) << 14;
// A loop whose body may break or return under runtime control unrolls only
// this far: every copy nests inside an If on the flags.
constexpr int64_t kUnrollFlagsMax = 32;
// Whole-model lowering keeps loops rolled first and unrolls only loops that
// refuse in rolled form.
// Inlining stops at this many levels of calls, the depth at which the MIR
// interpreter stops a recursion, unless the program has more functions: a
// call chain without recursion is at most that deep (inline_too_deep).
constexpr int kInlineDepthMax = 64;
// An indexed assignment of at least this many cells at static offsets is
// one gather (assign_value) rather than an insert per cell.
constexpr int64_t kSliceGatherMin = 8;
// A while loop whose condition is known runs at most this many trips while
// it is lowered (while_stmt).
constexpr int64_t kWhileFoldMax = 1 << 14;

size_t leaf_rank(ViewKind leaf) {
  if (leaf == ViewKind::Matrix) return 2;
  if (leaf == ViewKind::Vector || leaf == ViewKind::RowVector) return 1;
  return 0;
}

ViewKind leaf_of_base(const string& base) {
  if (base == "SVector") return ViewKind::Vector;
  if (base == "SRowVector") return ViewKind::RowVector;
  if (base == "SMatrix") return ViewKind::Matrix;
  return ViewKind::Flat;
}

ViewKind leaf_of_unsized(UnsizedLeaf leaf) {
  switch (leaf) {
    case UnsizedLeaf::Vector:
      return ViewKind::Vector;
    case UnsizedLeaf::RowVector:
      return ViewKind::RowVector;
    case UnsizedLeaf::Matrix:
      return ViewKind::Matrix;
    default:
      return ViewKind::Flat;
  }
}

inline constexpr int64_t kUnboundedLo = std::numeric_limits<int64_t>::min();
inline constexpr int64_t kUnboundedHi = std::numeric_limits<int64_t>::max();
inline constexpr int64_t kMaxBoundedCap = 65536;

struct ValMeta {
  bool has_int_range = false;
  int64_t int_lo = kUnboundedLo;
  int64_t int_hi = kUnboundedHi;
  ValueId rt_rows;
  ValueId rt_cols;
  // Non-zero (1..4) means v is a first-class kDyn DynBuf handle of this rank.
  uint8_t dyn_rank = 0;
};

template <typename T>
struct CopyBox {
  T* ptr = nullptr;
  CopyBox() = default;
  ~CopyBox() { delete ptr; }
  CopyBox(const CopyBox& o) : ptr(o.ptr ? new T(*o.ptr) : nullptr) {}
  CopyBox(CopyBox&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
  CopyBox& operator=(const CopyBox& o) {
    if (this == &o) return *this;
    if (o.ptr) {
      if (ptr)
        *ptr = *o.ptr;
      else
        ptr = new T(*o.ptr);
    } else {
      delete ptr;
      ptr = nullptr;
    }
    return *this;
  }
  CopyBox& operator=(CopyBox&& o) noexcept {
    if (this == &o) return *this;
    delete ptr;
    ptr = o.ptr;
    o.ptr = nullptr;
    return *this;
  }
  T& ensure() {
    if (!ptr) ptr = new T();
    return *ptr;
  }
  void reset() {
    delete ptr;
    ptr = nullptr;
  }
};

struct Val {
  ValueId v;
  ViewKind kind = ViewKind::Flat;
  ViewKind leaf = ViewKind::Flat;
  bool is_int = false;
  // The value is known at compile time: kv holds it in storage order.
  bool known = false;
  // Private backing extents; read via static_*() on unbounded-only paths or
  // explicit cap_*() in bounded-aware / layout code.
 private:
  int64_t len_ = 1;
  int64_t rows_ = 0, cols_ = 0;

 public:
  int64_t static_len() const {
    if (is_dyn()) refuse("dynamic container reached static-only lowering path");
    if (is_bounded())
      refuse("bounded container reached static-only lowering path");
    return len_;
  }
  int64_t static_rows() const {
    if (is_dyn()) refuse("dynamic container reached static-only lowering path");
    if (is_bounded())
      refuse("bounded container reached static-only lowering path");
    return rows_;
  }
  int64_t static_cols() const {
    if (is_dyn()) refuse("dynamic container reached static-only lowering path");
    if (is_bounded())
      refuse("bounded container reached static-only lowering path");
    return cols_;
  }
  int64_t cap_len() const { return len_; }
  int64_t cap_rows() const { return rows_; }
  int64_t cap_cols() const { return cols_; }
  void set_cap_len(int64_t n) { len_ = n; }
  void set_cap_rows(int64_t r) { rows_ = r; }
  void set_cap_cols(int64_t c) { cols_ = c; }
  // Arrays: the outer extents, then the leaf's (the register-program Range
  // convention).
 private:
  vector<int64_t> dims_;

 public:
  const vector<int64_t>& static_dims() const {
    if (is_dyn()) refuse("dynamic container reached static-only lowering path");
    if (is_bounded())
      refuse("bounded container reached static-only lowering path");
    return dims_;
  }
  const vector<int64_t>& cap_dims() const { return dims_; }
  vector<int64_t>& mut_cap_dims() { return dims_; }
  void set_cap_dims(vector<int64_t> d) { dims_ = std::move(d); }
  vector<double> kv;
  // Rare metadata (integer bounds and bounded-container runtime extents) kept
  // out-of-line so Val stays compact in deeply recursive lowering frames.
  CopyBox<ValMeta> meta;

  bool scalar() const { return kind == ViewKind::Flat; }
  bool is_dyn() const { return meta.ptr && meta.ptr->dyn_rank != 0; }
  uint8_t dyn_rank() const { return meta.ptr ? meta.ptr->dyn_rank : 0; }
  bool is_bounded() const {
    return !is_dyn() && meta.ptr &&
           (meta.ptr->rt_rows.valid() || meta.ptr->rt_cols.valid());
  }
  bool has_int_range() const { return meta.ptr && meta.ptr->has_int_range; }
  int64_t int_lo() const { return meta.ptr ? meta.ptr->int_lo : kUnboundedLo; }
  int64_t int_hi() const { return meta.ptr ? meta.ptr->int_hi : kUnboundedHi; }
  ValueId rt_rows() const { return meta.ptr ? meta.ptr->rt_rows : ValueId{}; }
  ValueId rt_cols() const { return meta.ptr ? meta.ptr->rt_cols : ValueId{}; }
  void maybe_reset_meta() {
    if (meta.ptr && !meta.ptr->has_int_range && !meta.ptr->rt_rows.valid() &&
        !meta.ptr->rt_cols.valid() && meta.ptr->dyn_rank == 0)
      meta.reset();
  }
  void set_dyn_rank(uint8_t r) {
    if (r != 0) {
      meta.ensure().dyn_rank = r;
    } else if (meta.ptr) {
      meta.ptr->dyn_rank = 0;
      maybe_reset_meta();
    }
  }
  void set_rt_dim(ValueId ValMeta::* slot, ValueId id) {
    if (id.valid())
      meta.ensure().*slot = id;
    else if (meta.ptr) {
      meta.ptr->*slot = ValueId{};
      maybe_reset_meta();
    }
  }
  void set_rt_rows(ValueId id) { set_rt_dim(&ValMeta::rt_rows, id); }
  void set_rt_cols(ValueId id) { set_rt_dim(&ValMeta::rt_cols, id); }
  void set_int_range(int64_t lo, int64_t hi) {
    ValMeta& m = meta.ensure();
    m.has_int_range = true;
    m.int_lo = lo;
    m.int_hi = hi;
  }
  void clear_int_range() {
    if (!meta.ptr) return;
    meta.ptr->has_int_range = false;
    meta.ptr->int_lo = kUnboundedLo;
    meta.ptr->int_hi = kUnboundedHi;
    maybe_reset_meta();
  }
  size_t array_depth() const {
    return kind == ViewKind::Array ? dims_.size() - leaf_rank(leaf) : 0;
  }
};

void set_int_bounds(Val* v, optional<int64_t> lo, optional<int64_t> hi) {
  if (!v->scalar() || !v->is_int || v->known) return;
  if (!lo && !hi) return;
  const int64_t nlo = lo ? *lo : kUnboundedLo;
  const int64_t nhi = hi ? *hi : kUnboundedHi;
  if (nlo != kUnboundedLo && nhi != kUnboundedHi && nlo > nhi) return;
  v->set_int_range(nlo, nhi);
}

void tighten_int_bound(Val* v, int64_t bound, bool is_lo) {
  if (!v->scalar() || !v->is_int || v->known) return;
  const int64_t cur_lo = v->has_int_range() ? v->int_lo() : kUnboundedLo;
  const int64_t cur_hi = v->has_int_range() ? v->int_hi() : kUnboundedHi;
  const int64_t nlo = is_lo ? std::max(cur_lo, bound) : cur_lo;
  const int64_t nhi = is_lo ? cur_hi : std::min(cur_hi, bound);
  if (nlo != kUnboundedLo && nhi != kUnboundedHi && nlo > nhi) return;
  v->set_int_range(nlo, nhi);
}
void tighten_int_lo(Val* v, int64_t lo) { tighten_int_bound(v, lo, true); }
void tighten_int_hi(Val* v, int64_t hi) { tighten_int_bound(v, hi, false); }

Val union_int_bounds(Val out, const Val& a, const Val& b) {
  if (!out.scalar() || !out.is_int || out.known) return out;
  auto bound_of = [](const Val& x, bool hi) -> int64_t {
    if (x.known) return (int64_t)x.kv[0];
    return x.has_int_range() ? (hi ? x.int_hi() : x.int_lo())
                             : (hi ? kUnboundedHi : kUnboundedLo);
  };
  const int64_t lo = std::min(bound_of(a, false), bound_of(b, false));
  const int64_t hi = std::max(bound_of(a, true), bound_of(b, true));
  if (lo != kUnboundedLo || hi != kUnboundedHi) {
    out.set_int_range(lo, hi);
  } else {
    out.clear_int_range();
  }
  return out;
}

// A Return reached inside a while or runtime-bound for loop before the
// enclosing function knew the shape of at least one container result slot.
// function_body catches it, rewinds to its entry snapshot, seeds those slots
// with the discovered shapes, and lowers the body again.
struct SeedResult {
  size_t scope_base = 0;
  vector<pair<size_t, Val>> seeds;
};

Val val_of(const OuterValue& ov) {
  Val v;
  v.kind = ov.kind;
  v.leaf = ov.leaf;
  v.set_cap_len(ov.len);
  v.set_cap_rows(ov.rows);
  v.set_cap_cols(ov.cols);
  v.set_cap_dims(ov.dims);
  if (v.kind == ViewKind::Array && v.cap_dims().empty())
    v.set_cap_dims({v.cap_len()});
  v.is_int = ov.is_int;
  return v;
}

// The shape of a value as the caller sees it.
OuterValue outer_of(const Val& v) {
  if (v.is_bounded())
    refuse("bounded container cannot cross static value boundary");
  OuterValue o;
  o.kind = v.kind;
  o.leaf = v.leaf;
  o.len = v.scalar() ? 1 : v.static_len();
  o.rows = v.static_rows();
  o.cols = v.static_cols();
  o.dims = v.static_dims();
  o.is_int = v.is_int;
  return o;
}

OuterValue non_active_outer(const Val& v) {
  OuterValue o = outer_of(v);
  o.active = o.static_var = false;
  return o;
}

Val known_scalar(double x, bool is_int) {
  Val r;
  r.is_int = is_int;
  r.known = true;
  r.kv = {x};
  return r;
}

// A declared variable before its first assignment: NaN, or INT_MIN for an
// int, as Stan initializes it.
Val filler(Val shape) {
  shape.v = ValueId{};
  shape.set_rt_rows(ValueId{});
  shape.set_rt_cols(ValueId{});
  shape.known = true;
  shape.kv.assign(shape.scalar() ? 1 : (size_t)shape.cap_len(),
                  shape.is_int ? (double)INT_MIN
                               : std::numeric_limits<double>::quiet_NaN());
  return shape;
}

// An array's extents; a caller may describe a one-dimensional array by its
// length alone.
vector<int64_t> array_dims(const Val& v) {
  if (v.kind == ViewKind::Array && v.static_dims().empty())
    return {v.static_len()};
  return v.static_dims();
}

// The extents stan::model::assign compares: the array extents, then the
// leaf's (none for a scalar, the length for a vector, rows and columns for a
// matrix).
vector<int64_t> assign_dims(const Val& v) {
  switch (v.kind) {
    case ViewKind::Array:
      return array_dims(v);
    case ViewKind::Matrix:
      return {v.cap_rows(), v.cap_cols()};
    case ViewKind::Vector:
    case ViewKind::RowVector:
      return {v.cap_len()};
    case ViewKind::Flat:
      break;
  }
  return {};
}

// `b / A` of a row vector or matrix b by a matrix A: Stan's mdivide_right,
// b * inverse(A). A scalar divided by a matrix is elementwise.
bool matrix_division(const Expr& e) {
  return e.name == "Divide__" && e.args.size() == 2 &&
         mir::is_unsized(e.args[1], UnsizedLeaf::Matrix) &&
         (mir::is_unsized(e.args[0], UnsizedLeaf::Matrix) ||
          mir::is_unsized(e.args[0], UnsizedLeaf::RowVector));
}

// CmdStan's message for a whole assignment of `src` to `dst`, or "" where
// the sizes agree or the message is not reproduced.
string whole_assign_message(const string& name, const Val& dst,
                            const Val& src) {
  const ViewKind leaf = dst.kind == ViewKind::Array ? dst.leaf : dst.kind;
  const AssignLeaf assign_leaf = leaf == ViewKind::Matrix   ? AssignLeaf::Matrix
                                 : leaf == ViewKind::Vector ? AssignLeaf::Vector
                                 : leaf == ViewKind::RowVector
                                     ? AssignLeaf::RowVector
                                     : AssignLeaf::Scalar;
  const size_t rank = leaf_rank(leaf);
  const vector<int64_t> dst_dims = assign_dims(dst);
  if (dst_dims.size() < rank) return "";
  return assign_size_mismatch(name, assign_leaf, dst_dims.size() - rank,
                              dst_dims, assign_dims(src));
}

vector<int64_t> cap_array_dims(const Val& v) {
  if (v.kind == ViewKind::Array && v.cap_dims().empty()) return {v.cap_len()};
  return v.cap_dims();
}

// Backing layout compatibility for control-flow merges / loop carry.
// Equal flattened capacity is NOT enough: matrix column stride (cap_rows) and
// array dims must match identically.
uint8_t natural_dyn_rank(const Val& v) {
  if (v.is_dyn()) return v.dyn_rank();
  if (v.kind == ViewKind::Matrix) return 2;
  if (v.kind == ViewKind::Array && v.leaf == ViewKind::Flat &&
      !v.cap_dims().empty())
    return (uint8_t)std::min<size_t>(4, v.cap_dims().size());
  return 1;
}

bool merge_shape_compatible(const Val& a, const Val& b) {
  if (a.is_dyn() || b.is_dyn()) {
    if (a.kind != b.kind || a.leaf != b.leaf) return false;
    const uint8_t ra = natural_dyn_rank(a);
    const uint8_t rb = natural_dyn_rank(b);
    return ra == rb;
  }
  if (a.kind != b.kind || a.leaf != b.leaf || a.cap_len() != b.cap_len())
    return false;
  if (a.kind == ViewKind::Array) return cap_array_dims(a) == cap_array_dims(b);
  return a.cap_rows() == b.cap_rows() && a.cap_cols() == b.cap_cols() &&
         cap_array_dims(a) == cap_array_dims(b);
}

bool same_shape(const Val& a, const Val& b) {
  if (a.is_dyn() != b.is_dyn()) return false;
  if (a.is_dyn())
    return a.kind == b.kind && a.leaf == b.leaf && a.dyn_rank() == b.dyn_rank();
  if (a.rt_rows() != b.rt_rows() || a.rt_cols() != b.rt_cols()) return false;
  return merge_shape_compatible(a, b);
}

struct RegionPackSpec {
  Val shape;
  bool carry_rt_rows = false;
  bool carry_rt_cols = false;
  bool carry_dyn = false;
  uint8_t dyn_rank = 0;
  bool init_known_int = false;
};

RegionPackSpec make_region_pack(const Val& a, const Val& b) {
  RegionPackSpec s;
  s.carry_dyn = a.is_dyn() || b.is_dyn();
  if (s.carry_dyn) {
    s.shape = a.is_dyn() ? a : b;
    s.dyn_rank = s.shape.dyn_rank();
    s.shape.known = false;
    s.shape.kv.clear();
    s.shape.clear_int_range();
    s.shape.set_rt_rows(ValueId{});
    s.shape.set_rt_cols(ValueId{});
    s.shape.set_dyn_rank(s.dyn_rank);
    return s;
  }
  s.shape = a;
  s.init_known_int = a.known && a.is_int;
  s.shape.known = false;
  s.shape.kv.clear();
  s.shape.clear_int_range();
  s.carry_rt_rows = a.rt_rows().valid() || b.rt_rows().valid();
  s.carry_rt_cols = a.rt_cols().valid() || b.rt_cols().valid();
  return s;
}

template <typename LowererT>
void append_region_pack_vals(LowererT& L, const RegionPackSpec& spec,
                             const Val& v, vector<ValueId>* out) {
  if (spec.carry_dyn) {
    const Val dv =
        L.to_dyn(v, spec.dyn_rank, spec.shape.is_int ? Elem::I32 : Elem::F64);
    out->push_back(dv.v);
    return;
  }
  out->push_back(L.materialize(v));
  if (spec.carry_rt_rows) out->push_back(L.active_rows(v));
  if (spec.carry_rt_cols) out->push_back(L.active_cols(v));
}

Val unpack_region_pack_val(const RegionPackSpec& spec,
                           const vector<ValueId>& outs, size_t* cursor) {
  Val v = spec.shape;
  v.v = outs[(*cursor)++];
  if (spec.carry_dyn) {
    v.set_rt_rows(ValueId{});
    v.set_rt_cols(ValueId{});
    v.set_dyn_rank(spec.dyn_rank);
    return v;
  }
  v.set_rt_rows(spec.carry_rt_rows ? outs[(*cursor)++] : ValueId{});
  v.set_rt_cols(spec.carry_rt_cols ? outs[(*cursor)++] : ValueId{});
  return v;
}

// Two bindings hold the same value: the same StanLIR value, or the same
// known contents.
bool same_value(const Val& a, const Val& b) {
  if (a.is_dyn() != b.is_dyn() || a.dyn_rank() != b.dyn_rank()) return false;
  if (a.rt_rows() != b.rt_rows() || a.rt_cols() != b.rt_cols()) return false;
  if (a.known && b.known)
    return a.is_int == b.is_int && a.kv.size() == b.kv.size() &&
           std::equal(a.kv.begin(), a.kv.end(), b.kv.begin(),
                      [](double x, double y) {
                        return std::memcmp(&x, &y, sizeof x) == 0;
                      });
  if (a.known != b.known) return false;
  return a.v == b.v;
}

FunctionArgumentShape shape_of(const Val& v, bool integer) {
  return make_view_function_shape(
      integer ? FunctionArgumentKind::Integer : FunctionArgumentKind::Real,
      v.kind, v.leaf, v.static_dims(), v.static_len(), v.static_rows(),
      v.static_cols());
}

FunctionArgumentShape cap_shape_of(const Val& v, bool integer) {
  return make_view_function_shape(
      integer ? FunctionArgumentKind::Integer : FunctionArgumentKind::Real,
      v.kind, v.leaf, v.cap_dims(), v.cap_len(), v.cap_rows(), v.cap_cols());
}

// The view of a result the registries describe.
Val shaped(Val out, const FunctionArgumentShape& shape) {
  out.kind = function_view_kind(shape.container);
  out.set_cap_rows(0);
  out.set_cap_cols(0);
  out.mut_cap_dims().clear();
  out.leaf = ViewKind::Flat;
  out.set_cap_len(shape.storage_size);
  if (out.kind == ViewKind::Matrix) {
    out.set_cap_rows(shape.dimensions[0]);
    out.set_cap_cols(shape.dimensions[1]);
  } else if (out.kind == ViewKind::Array) {
    out.set_cap_dims(shape.dimensions);
    out.leaf = function_view_kind(shape.array_leaf);
  }
  return out;
}

// Stan's serialized order (first index fastest) to graph order.
vector<double> serialized_to_graph(const vector<int>& values,
                                   const vector<int64_t>& dims) {
  vector<double> out;
  out.reserve(values.size());
  if (dims.size() <= 1) {
    for (int x : values) out.push_back((double)x);
    return out;
  }
  vector<int64_t> stride(dims.size(), 1);
  for (size_t d = 1; d < dims.size(); ++d)
    stride[d] = stride[d - 1] * dims[d - 1];
  auto walk = [&](auto&& self, size_t d, int64_t src) -> void {
    if (d == dims.size()) {
      out.push_back((double)values.at((size_t)src));
      return;
    }
    for (int64_t k = 0; k < dims[d]; ++k)
      self(self, d + 1, src + k * stride[d]);
  };
  walk(walk, 0, 0);
  return out;
}

MessageError message_error_of(const std::exception& e) {
  if (dynamic_cast<const std::out_of_range*>(&e))
    return MessageError::OutOfRange;
  if (dynamic_cast<const std::domain_error*>(&e)) return MessageError::Domain;
  if (dynamic_cast<const std::invalid_argument*>(&e))
    return MessageError::InvalidArgument;
  return MessageError::Runtime;
}

const string kBreak =
    "\x01"
    "break";
const string kContinue =
    "\x01"
    "continue";
const string kReturn =
    "\x01"
    "return";
const string kResult =
    "\x01"
    "result";
// The k-th result of a function with several (a tuple, which stanc splits
// into its leaves): kResult for the first.
string result_key(size_t k) {
  return k == 0 ? kResult : kResult + "#" + to_string(k);
}
// The target that the region has added so far, when the region reads
// target(): a hidden local of scope 0 that control flow carries.
const string kTargetDelta =
    "\x01"
    "target_delta";

Val make_csr_part_val(vector<double> kv, bool is_int) {
  Val out;
  out.kind = is_int ? ViewKind::Array : ViewKind::Vector;
  out.set_cap_len((int64_t)kv.size());
  if (is_int) out.set_cap_dims({out.cap_len()});
  out.is_int = is_int;
  out.known = true;
  out.kv = std::move(kv);
  return out;
}

template <typename StmtHit, typename ExprHit>
bool any_mir_expr(const Expr& e, const FunMap* funs, std::set<string>* seen,
                  bool follow_stmt_call, const StmtHit& sh, const ExprHit& eh);

template <typename StmtHit, typename ExprHit>
bool any_mir_stmt(const Stmt& s, const FunMap* funs, std::set<string>* seen,
                  bool follow_stmt_call, const StmtHit& sh, const ExprHit& eh) {
  if (sh(s)) return true;
  bool found = false;
  mir::for_each_expr(s, [&](const Expr& e) {
    found = found || any_mir_expr(e, funs, seen, follow_stmt_call, sh, eh);
  });
  if (follow_stmt_call)
    if (const auto call = mir::user_defined_statement_call(s))
      found =
          found || any_mir_expr(*call, funs, seen, follow_stmt_call, sh, eh);
  for (const Stmt& child : s.body)
    found = found || any_mir_stmt(child, funs, seen, follow_stmt_call, sh, eh);
  return found;
}

template <typename StmtHit, typename ExprHit>
bool any_mir_expr(const Expr& e, const FunMap* funs, std::set<string>* seen,
                  bool follow_stmt_call, const StmtHit& sh, const ExprHit& eh) {
  if (eh(e)) return true;
  if (e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::UserDefined && funs) {
    const string key = mir::function_key(e);
    const auto f = funs->find(key);
    if (f != funs->end() && seen->insert(key).second)
      for (const Stmt& st : f->second->body)
        if (any_mir_stmt(st, funs, seen, follow_stmt_call, sh, eh)) return true;
  }
  for (const Expr& a : e.args)
    if (any_mir_expr(a, funs, seen, follow_stmt_call, sh, eh)) return true;
  return false;
}

// Does the code read target(), directly or in a function it calls?
bool reads_target(const Stmt& s, const FunMap* funs, std::set<string>* seen) {
  return any_mir_stmt(
      s, funs, seen, true, [](const Stmt&) { return false; },
      [](const Expr& e) { return mir::stateful_intrinsic_kind(e); });
}

bool has_observable_effects(const mir::FunDef* root_fn, const Expr* root_expr,
                            const FunMap* funs, bool strict_user_calls) {
  std::set<string> seen;
  vector<const mir::FunDef*> todo;
  if (root_fn) {
    seen.insert(mir::function_key(root_fn->name, root_fn->overload));
    todo.push_back(root_fn);
  }
  bool found = false;
  auto visit_expr = [&](auto&& self, const Expr& e) -> void {
    if (found) return;
    if (mir::stateful_intrinsic_kind(e) ||
        (e.kind == Expr::FunApp && e.fn_suffix == mir::FnSuffix::Rng)) {
      found = true;
      return;
    }
    const bool user_call =
        e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::UserDefined;
    if (user_call || e.kind == Expr::Var) {
      if (user_call && strict_user_calls && !funs) {
        found = true;
        return;
      }
      if (funs) {
        const string key = mir::function_key(e);
        const auto g = funs->find(key);
        if (g == funs->end()) {
          if (user_call && strict_user_calls) {
            found = true;
            return;
          }
        } else if (seen.insert(key).second) {
          todo.push_back(g->second);
        }
      }
    }
    for (const Expr& a : e.args) self(self, a);
  };
  auto visit_stmt = [&](auto&& self, const Stmt& s) -> void {
    if (found) return;
    const string_view internal = mir::internal_name(s);
    if (s.kind == Stmt::TargetPE || message_action(internal) ||
        (strict_user_calls && internal == "FnCheck")) {
      found = true;
      return;
    }
    if (strict_user_calls)
      if (const auto call = mir::user_defined_statement_call(s))
        visit_expr(visit_expr, *call);
    mir::for_each_expr(s, [&](const Expr& e) { visit_expr(visit_expr, e); });
    for (const Stmt& child : s.body) self(self, child);
  };
  if (root_expr) visit_expr(visit_expr, *root_expr);
  while (!todo.empty() && !found) {
    const mir::FunDef* g = todo.back();
    todo.pop_back();
    for (const Stmt& st : g->body) visit_stmt(visit_stmt, st);
  }
  return found;
}

// Whether running `f` has an effect that a reduce_sum chunk must not repeat
// or reorder: a print, reject or fatal error, a random draw, or a read or
// change of the target, in `f` or in a function that it calls or passes on.
bool observable_effects(const mir::FunDef& f, const FunMap* funs) {
  return has_observable_effects(&f, nullptr, funs, false);
}

// Whether evaluating `e` may trigger observable effects (print, reject,
// fatal_error, FnCheck, RNG, or target/Jacobian state), directly or through
// any user function it calls.
bool expr_has_observable_effects(const Expr& root, const FunMap* funs) {
  return has_observable_effects(nullptr, &root, funs, true);
}

bool has_observable_ir_effect(const Module& m) {
  for (uint32_t oi = 0; oi < (uint32_t)m.num_ops(); ++oi) {
    const Op op = m.op(OpId{oi});
    if ((op.kind == OpKind::Print || op.kind == OpKind::Reject ||
         op.kind == OpKind::FatalError) &&
        (op.flags & kEffect))
      return true;
  }
  return false;
}

bool has_unsupported_check_op(const Module& m) {
  for (uint32_t oi = 0; oi < (uint32_t)m.num_ops(); ++oi) {
    const Op op = m.op(OpId{oi});
    if (op.kind == OpKind::Reject && !(op.flags & kEffect)) return true;
  }
  return false;
}

// The legacy graph lowering's estimate of the time that ops take: 0.3 ns
// per instruction and 0.8 ns per element that a kernel reads or writes.
constexpr double kNsPerInstruction = 0.3;
constexpr double kNsPerElement = 0.8;
// Of the ops [begin, end) of `m`, each counted once.
double ops_work_ns(const Module& m, size_t begin, size_t end) {
  double ns = 0;
  for (size_t k = begin; k < end; ++k) {
    const Op op = m.op(OpId{(uint32_t)k});
    if (op.kind == OpKind::Const || op.kind == OpKind::Yield) continue;
    ns += kNsPerInstruction;
    if (op.kind != OpKind::CallKernel || op.aux >= m.sites.size()) continue;
    const KernelSite& site = m.sites[op.aux];
    double elements = (double)site.out_len;
    for (uint8_t j = 0; j < site.n_in && j < site.in_len.size(); ++j)
      elements += (double)site.in_len[j];
    ns += kNsPerElement * elements;
  }
  return ns;
}
// Of one run of a program's plain function, loops counted per trip.
double program_work_ns(const StanLirProgram& p) {
  const WorkEstimate w = estimate_work(*p.module, &p.plain_fn, 1);
  return kNsPerInstruction * (double)w.ops + kNsPerElement * w.kernel_elements;
}

// A reduce_sum chunk: f(args...) as a program whose one output is the
// partial sum. Arguments with `live` set are its live-ins, in order (their
// Vals give only the shape); the others are known. Runs `passes` as the
// whole-model program does.
// `values_only`: no derivative leaves the call (it is inside a @vjp
// primal or a @grad function's vg), so a @vjp function runs its primal
// alone, as on the serial path.
LowerResult lower_reduce_chunk(const FunMap* funs, const mir::FunDef& f,
                               const vector<Val>& args,
                               const vector<bool>& live,
                               const vector<bool>& vars, bool propto,
                               bool values_only, const ModelPasses& passes,
                               const HigherOrderFn& higher_order = {});

// Does the expression print or draw random numbers, itself or in a function
// it calls? A for loop's upper bound runs again before every iteration, as
// in the C++ that stanc emits. Without these effects it gives the same
// value every time, so it can run once.
bool is_rng_expr(const Expr& e) {
  return e.kind == Expr::FunApp && e.name.size() > 4 &&
         e.name.compare(e.name.size() - 4, 4, "_rng") == 0;
}
bool has_effect(const Expr& e, const FunMap* funs, std::set<string>* seen) {
  return any_mir_expr(
      e, funs, seen, false,
      [](const Stmt& s) {
        return s.kind == Stmt::NRFunApp && s.fn_name == "FnPrint";
      },
      is_rng_expr);
}

// Whether a statement or any user function it calls contains a While loop.
// Unrolling a For around such a body duplicates the While loop (and its
// state, containers, and code size) without enabling loop vectorization.
bool has_while(const Stmt& s, const FunMap* funs, std::set<string>* seen) {
  return any_mir_stmt(
      s, funs, seen, false,
      [](const Stmt& st) { return st.kind == Stmt::While; },
      [](const Expr&) { return false; });
}

// Whether a statement, or a user function that it calls, branches: an If,
// a loop, a jump or a conditional expression. An unrolled copy of such a
// statement folds the branches that its known integers decide.
bool branches(const Stmt& s, const FunMap* funs, std::set<string>* seen) {
  return any_mir_stmt(
      s, funs, seen, true,
      [](const Stmt& st) {
        return st.kind == Stmt::For || st.kind == Stmt::IfElse ||
               st.kind == Stmt::While || st.kind == Stmt::Break ||
               st.kind == Stmt::Continue;
      },
      [](const Expr& e) { return e.kind == Expr::TernaryIf; });
}

#if defined(__GNUC__) || defined(__clang__)
#define STANLI_L_NOINLINE __attribute__((noinline))
#else
#define STANLI_L_NOINLINE
#endif

// Non-allocating 0-, 1-, and 2-result Builder helpers that avoid constructing,
// destroying, and unwinding std::vector<ValueId> inside every short lambda.
RegionId begin_region(Builder& b) {
  Module& m = b.module();
  const RegionId r{(uint32_t)m.regions.size()};
  m.regions.emplace_back();
  return r;
}

pair<RegionId, RegionId> begin_if_regions(Builder& b) {
  Module& m = b.module();
  const RegionId rt{(uint32_t)m.regions.size()};
  m.regions.emplace_back();
  m.regions.emplace_back();
  return {rt, RegionId{rt.v + 1}};
}

Type merge_if_type(const Module& m, ValueId a, ValueId b) {
  Type t = m.type(a);
  t.flags = (uint8_t)((t.flags | m.type(b).flags) & kStaticVar);
  return t;
}

STANLI_L_NOINLINE void if_void(Builder& b, ValueId c,
                               FunctionRef<void()> then_b,
                               FunctionRef<void()> else_b = nullptr) {
  const RegionId parent = b.current_region();
  const auto [rt, re] = begin_if_regions(b);
  b.set_region(rt);
  if (then_b) then_b();
  b.emit(OpKind::Yield, 0, {}, {});
  b.set_region(re);
  if (else_b) else_b();
  b.emit(OpKind::Yield, 0, {}, {});
  b.set_region(parent);
  b.emit(OpKind::If, 0, {c}, {}, 0, 0, 0, 2, rt);
}

STANLI_L_NOINLINE ValueId if_one(Builder& b, ValueId c,
                                 FunctionRef<ValueId()> then_b,
                                 FunctionRef<ValueId()> else_b) {
  Module& m = b.module();
  const RegionId parent = b.current_region();
  const auto [rt, re] = begin_if_regions(b);
  b.set_region(rt);
  const ValueId yt = then_b();
  b.emit(OpKind::Yield, 0, {yt}, {});
  b.set_region(re);
  const ValueId ye = else_b();
  b.emit(OpKind::Yield, 0, {ye}, {});
  b.set_region(parent);
  const ValueId out = b.new_value(merge_if_type(m, yt, ye));
  b.emit(OpKind::If, 0, {c}, {out}, 0, 0, 0, 2, rt);
  return out;
}

STANLI_L_NOINLINE pair<ValueId, ValueId> if_two(
    Builder& b, ValueId c, FunctionRef<pair<ValueId, ValueId>()> then_b,
    FunctionRef<pair<ValueId, ValueId>()> else_b) {
  Module& m = b.module();
  const RegionId parent = b.current_region();
  const auto [rt, re] = begin_if_regions(b);
  b.set_region(rt);
  const auto yt = then_b();
  b.emit(OpKind::Yield, 0, {yt.first, yt.second}, {});
  b.set_region(re);
  const auto ye = else_b();
  b.emit(OpKind::Yield, 0, {ye.first, ye.second}, {});
  b.set_region(parent);
  const ValueId o0 = b.new_value(merge_if_type(m, yt.first, ye.first));
  const ValueId o1 = b.new_value(merge_if_type(m, yt.second, ye.second));
  b.emit(OpKind::If, 0, {c}, {o0, o1}, 0, 0, 0, 2, rt);
  return {o0, o1};
}

STANLI_L_NOINLINE ValueId for_one(Builder& b, ValueId lo, ValueId hi,
                                  ValueId init,
                                  FunctionRef<ValueId(ValueId, ValueId)> body) {
  Module& m = b.module();
  const RegionId parent = b.current_region();
  const RegionId rb = begin_region(b);
  const ValueId i = b.new_value(Type::scalar(Elem::I32));
  const ValueId carried = b.new_value(m.type(init));
  m.region(rb).args = {i, carried};
  b.set_region(rb);
  const ValueId y = body(i, carried);
  b.emit(OpKind::Yield, 0, {y}, {});
  b.set_region(parent);
  const ValueId out = b.new_value(m.type(init));
  b.emit(OpKind::For, 0, {lo, hi, init}, {out}, 0, 0, 0, 1, rb);
  return out;
}

template <typename BodyFn>
ValueId bounded_1d_loop(Builder& b, ValueId init, ValueId rt_n, BodyFn&& body) {
  const ValueId zero_i = b.constant_i32(0);
  return if_one(
      b, b.cmp(CmpOp::Gt, rt_n, zero_i),
      [&] {
        const ValueId nm1 = b.binary(BinaryOp::ISub, rt_n, b.constant_i32(1));
        return for_one(b, zero_i, nm1, init, std::forward<BodyFn>(body));
      },
      [&] { return init; });
}

template <typename BodyFn>
ValueId bounded_mat_2d_loop(Builder& b, ValueId init, ValueId rt_r,
                            ValueId rt_c, BodyFn&& body) {
  const ValueId zero_i = b.constant_i32(0);
  const ValueId nonempty =
      b.binary(BinaryOp::And, b.cmp(CmpOp::Gt, rt_r, zero_i),
               b.cmp(CmpOp::Gt, rt_c, zero_i));
  return if_one(
      b, nonempty,
      [&] {
        const ValueId rm1 = b.binary(BinaryOp::ISub, rt_r, b.constant_i32(1));
        const ValueId cm1 = b.binary(BinaryOp::ISub, rt_c, b.constant_i32(1));
        return for_one(b, zero_i, cm1, init, [&](ValueId j, ValueId outer_c) {
          return for_one(
              b, zero_i, rm1, outer_c,
              [&](ValueId i, ValueId inner_c) { return body(i, j, inner_c); });
        });
      },
      [&] { return init; });
}

bool validate_csr_pattern(const string& name, bool matvec, int64_t rows,
                          int64_t cols, int64_t nnz, const Val& v, const Val& u,
                          MessageError* err_out, string* msg_out) {
  const auto fail_csr = [&](MessageError err, string msg) {
    *err_out = err;
    *msg_out = std::move(msg);
    return false;
  };
  const auto check_v = [&] {
    return (int64_t)v.kv.size() == nnz ||
           fail_csr(MessageError::InvalidArgument,
                    name + ": w (" + to_string(nnz) + ") and v (" +
                        to_string(v.kv.size()) + ") must match in size");
  };
  const auto check_u = [&] {
    return (int64_t)u.kv.size() == rows + 1 ||
           fail_csr(MessageError::InvalidArgument,
                    name + ": m (" + to_string(rows) + ") and u (" +
                        to_string((int64_t)u.kv.size() - 1) +
                        ") must match in size");
  };
  if (matvec ? (!check_v() || !check_u()) : (!check_u() || !check_v()))
    return false;
  if ((int64_t)u.kv.back() - 1 != nnz)
    return fail_csr(MessageError::InvalidArgument,
                    name + ": u/z (" + to_string((int64_t)u.kv.back() - 1) +
                        ") and v (" + to_string(v.kv.size()) +
                        ") must match in size");
  for (double c : v.kv)
    if (c < 1 || c > (double)cols)
      return fail_csr(
          MessageError::OutOfRange,
          index_out_of_range_message((name + ": v[]").c_str(), cols, (long)c));
  if (u.kv.front() != 1)
    return fail_csr(MessageError::InvalidArgument,
                    name + ": u does not describe the requested rows");
  return true;
}

ViewKind view_of_container_kind(FunctionContainerKind kind) {
  switch (kind) {
    case FunctionContainerKind::Vector:
      return ViewKind::Vector;
    case FunctionContainerKind::RowVector:
      return ViewKind::RowVector;
    case FunctionContainerKind::Matrix:
      return ViewKind::Matrix;
    default:
      return ViewKind::Array;
  }
}

Val empty_unsized_val(const mir::UnsizedView& unsized, bool is_int,
                      const FunctionContainerKind* fallback_ctor) {
  Val empty;
  empty.set_cap_len(0);
  empty.is_int = is_int;
  empty.known = true;
  const ViewKind leaf = leaf_of_unsized(unsized.leaf);
  if (unsized.depth > 0) {
    empty.kind = ViewKind::Array;
    empty.leaf = leaf;
    empty.mut_cap_dims().assign(unsized.depth + leaf_rank(leaf), 0);
  } else if (leaf != ViewKind::Flat) {
    empty.kind = leaf;
  } else if (fallback_ctor) {
    empty.kind = view_of_container_kind(*fallback_ctor);
    if (empty.kind == ViewKind::Array) empty.set_cap_dims({0});
  } else {
    return known_scalar(0, is_int);
  }
  return empty;
}

template <typename LowererT>
void unroll_for_scoped(LowererT& L, const Stmt& s, long first, long last) {
  L.push_scope();
  L.bind(kBreak, known_scalar(0, true), false);
  L.bind(kContinue, known_scalar(0, true), false);
  L.unroll(s, first, last);
  L.pop_scope();
}

ValueId bounded_mat_offset(Builder& b, ValueId c_ri, ValueId c_ci,
                           int64_t rows) {
  return b.binary(BinaryOp::IAdd,
                  b.binary(BinaryOp::IMul,
                           b.binary(BinaryOp::ISub, c_ci, b.constant_i32(1)),
                           b.constant_i32((int32_t)rows)),
                  b.binary(BinaryOp::ISub, c_ri, b.constant_i32(1)));
}

STANLI_L_NOINLINE void emit_reject(Builder& b, MessageError err,
                                   std::initializer_list<string_view> chunks,
                                   std::initializer_list<ValueId> args = {},
                                   bool is_int = false) {
  MessageSpec spec;
  spec.error = err;
  spec.chunks.reserve(chunks.size());
  for (string_view sv : chunks) spec.chunks.emplace_back(sv);
  MessageShape sh;
  sh.integer = is_int;
  spec.shapes.assign(args.size(), sh);
  b.message(OpKind::Reject, spec, args);
}

STANLI_L_NOINLINE void reject_if_args(Builder& b, ValueId cond,
                                      MessageError err,
                                      std::initializer_list<string_view> chunks,
                                      std::initializer_list<ValueId> args = {},
                                      bool is_int = false) {
  if_void(b, cond, [&] { emit_reject(b, err, chunks, args, is_int); });
}

STANLI_L_NOINLINE ValueId reject_if_args_pass(
    Builder& b, ValueId cond, ValueId pass, MessageError err,
    std::initializer_list<string_view> chunks,
    std::initializer_list<ValueId> args = {}, bool is_int = false) {
  return if_one(
      b, cond,
      [&] {
        emit_reject(b, err, chunks, args, is_int);
        return pass;
      },
      [&] { return pass; });
}

STANLI_L_NOINLINE pair<ValueId, ValueId> reject_if_args_pass2(
    Builder& b, ValueId cond, ValueId p0, ValueId p1, MessageError err,
    std::initializer_list<string_view> chunks,
    std::initializer_list<ValueId> args = {}, bool is_int = false) {
  return if_two(
      b, cond,
      [&] {
        emit_reject(b, err, chunks, args, is_int);
        return pair<ValueId, ValueId>{p0, p1};
      },
      [&] { return pair<ValueId, ValueId>{p0, p1}; });
}

STANLI_L_NOINLINE ValueId check_idx_1_to(Builder& b, ValueId idx, ValueId hi,
                                         string_view label) {
  const ValueId bad =
      b.binary(BinaryOp::Or, b.cmp(CmpOp::Lt, idx, b.constant_i32(1)),
               b.cmp(CmpOp::Gt, idx, hi));
  string head(label);
  head += ": index ";
  return reject_if_args_pass(b, bad, idx, MessageError::OutOfRange,
                             {head, " out of range"}, {idx}, true);
}

STANLI_L_NOINLINE pair<ValueId, ValueId> check_range_1_to(
    Builder& b, ValueId lo_raw, ValueId hi_raw, ValueId ext,
    string_view lbl_min, string_view lbl_max) {
  return if_two(
      b, b.cmp(CmpOp::Le, lo_raw, hi_raw),
      [&] {
        const ValueId c_lo = check_idx_1_to(b, lo_raw, ext, lbl_min);
        const ValueId c_hi = check_idx_1_to(b, hi_raw, ext, lbl_max);
        return pair<ValueId, ValueId>{c_lo, c_hi};
      },
      [&] { return pair<ValueId, ValueId>{lo_raw, hi_raw}; });
}

#undef STANLI_L_NOINLINE

Val make_matrix_val(int64_t rows, int64_t cols) {
  Val out;
  out.kind = ViewKind::Matrix;
  out.set_cap_rows(rows);
  out.set_cap_cols(cols);
  out.set_cap_len(rows * cols);
  return out;
}

Val make_vec_val(ViewKind kind, int64_t len) {
  Val out;
  out.kind = kind;
  out.set_cap_len(len);
  return out;
}

Val make_val(ValueId id, bool is_int = false) {
  Val r;
  r.is_int = is_int;
  r.v = id;
  return r;
}

bool is_int_scalar(const Val& v) { return v.scalar() && v.is_int; }
bool all_known_vals(const vector<Val>& vals) {
  for (const Val& v : vals)
    if (!v.known) return false;
  return true;
}
ValueId i32_k(Builder& b, int64_t x) { return b.constant_i32((int32_t)x); }
ValueId i32_sub1(Builder& b, ValueId x) {
  return b.binary(BinaryOp::ISub, x, b.constant_i32(1));
}
ValueId i32_add(Builder& b, ValueId x, ValueId y) {
  return b.binary(BinaryOp::IAdd, x, y);
}
ValueId to_f64(Builder& b, ValueId x) { return b.cast(CastOp::ToF64, x); }
ValueId to_i32(Builder& b, ValueId x) { return b.cast(CastOp::ToI32, x); }

ValueId i32_range_len(Builder& b, ValueId lo, ValueId hi) {
  const ValueId span =
      i32_add(b, b.binary(BinaryOp::ISub, hi, lo), b.constant_i32(1));
  return b.select(b.cmp(CmpOp::Le, lo, hi), span, b.constant_i32(0));
}

Val with_value(Val v, ValueId id) {
  v.known = false;
  v.kv.clear();
  v.v = id;
  return v;
}

Val as_known_empty(Val v) {
  v.known = true;
  v.kv.clear();
  v.v = ValueId{};
  return v;
}

bool is_vec_or_row(ViewKind k) {
  return k == ViewKind::Vector || k == ViewKind::RowVector;
}

bool is_1d_container(const Val& v) {
  return is_vec_or_row(v.kind) ||
         (v.kind == ViewKind::Array && v.cap_dims().size() == 1 &&
          v.leaf == ViewKind::Flat);
}

bool is_density_int_arg(const DensitySpec& spec, size_t k) {
  return spec.evaluation == DensityEvaluationPolicy::AllInteger ||
         k < (size_t)spec.integer_args;
}

const mir::FunDef* find_matching_fun(const FunMap& funs, string_view name,
                                     const vector<mir::UnsizedView>& views) {
  const mir::FunDef* found = nullptr;
  for (const auto& [key, def] : funs) {
    if (def->name != name || def->arg_views.size() != views.size()) continue;
    bool same = true;
    for (size_t k = 0; same && k < views.size(); ++k)
      same = def->arg_views[k].depth == views[k].depth &&
             def->arg_views[k].leaf == views[k].leaf;
    if (same) found = def;
  }
  return found;
}

Expr make_scalar_call_expr(const Expr& orig, vector<Expr> args,
                           bool force_real_leaf = true) {
  Expr call_e = orig;
  call_e.args = std::move(args);
  call_e.unsized.depth = 0;
  if (force_real_leaf) call_e.unsized.leaf = UnsizedLeaf::Real;
  bool all_data = true;
  for (const Expr& a : call_e.args) all_data = all_data && a.data_only;
  call_e.data_only = all_data;
  return call_e;
}

void clear_runtime_bounds(Val& v) {
  v.set_rt_rows(ValueId{});
  v.set_rt_cols(ValueId{});
  v.known = false;
  v.kv.clear();
}

void copy_view_shape(Val& dst, const Val& src) {
  dst.kind = src.kind;
  dst.leaf = src.leaf;
  if (src.is_dyn()) {
    dst.set_dyn_rank(src.dyn_rank());
    dst.set_cap_dims(src.cap_dims());
    dst.set_cap_rows(0);
    dst.set_cap_cols(0);
    dst.set_cap_len(0);
    return;
  }
  dst.set_cap_rows(src.cap_rows());
  dst.set_cap_cols(src.cap_cols());
  dst.set_cap_dims(src.static_dims());
}

void require_read_data_args(const Stmt& s) {
  if (s.fn_args.size() != 3 || s.fn_args[0].kind != Expr::Var ||
      s.fn_args[2].kind != Expr::LitStr)
    refuse("malformed FnReadData");
}

ValueId mat_offset_2d(Builder& b, ValueId r, ValueId c, ValueId ld) {
  return b.binary(BinaryOp::IAdd, b.binary(BinaryOp::IMul, c, ld), r);
}

Stmt make_slist(const vector<Stmt>& stmts) {
  Stmt body;
  body.kind = Stmt::SList;
  body.body = stmts;
  return body;
}

Expr make_temp_var_expr(const string& name, bool is_int,
                        bool as_empty_container, bool is_ad) {
  Expr v;
  v.kind = Expr::Var;
  v.name = name;
  v.unsized.depth = as_empty_container && is_int ? 1 : 0;
  v.unsized.leaf = as_empty_container
                       ? (is_int ? UnsizedLeaf::Int : UnsizedLeaf::Vector)
                       : (is_int ? UnsizedLeaf::Int : UnsizedLeaf::Real);
  v.data_only = !is_ad;
  return v;
}

vector<int64_t> dims_of_val_free(const Val& v) {
  if (v.kind == ViewKind::Array) return v.static_dims();
  if (v.kind == ViewKind::Matrix) return {v.static_rows(), v.static_cols()};
  if (v.kind == ViewKind::Vector || v.kind == ViewKind::RowVector)
    return {v.static_len()};
  return {};
}

Val make_empty_density_arg(bool is_int_arg) {
  Val empty;
  empty.known = true;
  empty.set_cap_len(0);
  empty.is_int = is_int_arg;
  empty.kind = is_int_arg ? ViewKind::Array : ViewKind::Vector;
  if (is_int_arg) empty.set_cap_dims({0});
  return empty;
}

template <typename LowererT, typename PredFn>
void prebind_stmt_names(LowererT& L, const vector<Stmt>& body, size_t start,
                        size_t end, PredFn&& pred) {
  std::set<string> names;
  for (size_t i = start; i < end; ++i) mir::collect_names(body[i], &names);
  prebind_data_names(L, names, std::forward<PredFn>(pred));
}

ValueId slice_vec(Builder& b, ValueId src, int64_t total, int64_t off,
                  int64_t len, bool scalar) {
  if (scalar) return b.extract(src, {b.constant_i32((int32_t)off)});
  if (off == 0 && len == total) return src;
  return b.gather_run(src, b.constant_i32((int32_t)off), (int32_t)len);
}

string shape_mismatch_msg(const string& op, const char* n1,
                          const pair<int64_t, int64_t>& a, const char* n2,
                          const pair<int64_t, int64_t>& b) {
  return op + ": " + n1 + " (" + to_string(a.first) + ", " +
         to_string(a.second) + ") and " + n2 + " (" + to_string(b.first) +
         ", " + to_string(b.second) + ") must match in size";
}

const Expr* unwrap_indexed(const Expr* cur, vector<const Expr*>* idxs,
                           bool refuse_empty = false) {
  vector<const Expr*> levels;
  while (cur && cur->kind == Expr::Indexed) {
    if (cur->args.empty()) {
      if (refuse_empty) refuse("malformed indexed MultiAssign target");
      break;
    }
    levels.push_back(cur);
    cur = &cur->args[0];
  }
  for (auto it = levels.rbegin(); it != levels.rend(); ++it)
    for (size_t k = 1; k < (*it)->args.size(); ++k)
      idxs->push_back(&(*it)->args[k]);
  return cur;
}

ValueId scaled_zero_based(Builder& b, ValueId checked, int64_t stride) {
  ValueId t = i32_sub1(b, checked);
  return stride != 1
             ? b.binary(BinaryOp::IMul, t, b.constant_i32((int32_t)stride))
             : t;
}

double minmax_empty_val(bool is_max) {
  return is_max ? -std::numeric_limits<double>::infinity()
                : std::numeric_limits<double>::infinity();
}

uint8_t ad_mask_of(const vector<bool>& ad) {
  uint8_t mask = 0;
  for (size_t k = 0; k < ad.size(); ++k)
    if (ad[k]) mask = (uint8_t)(mask | (1u << k));
  return mask;
}

Val extract_lane_val(Builder& b, const Val& cv, ValueId k) {
  Val elem;
  elem.is_int = cv.is_int;
  ValueId ev = b.extract(cv.v, {k});
  if (cv.is_int) ev = b.cast(CastOp::ToI32, ev);
  elem.v = ev;
  return elem;
}

template <typename RefuseFn>
vector<ValueId> emit_bound_kernel(
    Builder& b, uint16_t op, uint8_t var, const vector<ValueId>& ins,
    const vector<int64_t>& lens, int64_t out_len, vector<int32_t> idata,
    std::shared_ptr<void> udata, const string& err, bool is_rng,
    bool want_scalar, bool with_jac, bool zero_adjoint, RefuseFn&& on_fail) {
  KernelSite site;
  if (!bind_kernel_site(op, var, lens, out_len, std::move(idata),
                        std::move(udata), &site))
    on_fail(err);
  if (zero_adjoint) site.adjoint_mask = 0;
  const uint32_t at = b.add_site(std::move(site));
  const Type ot = want_scalar ? Type::scalar() : Type::vec((int32_t)out_len);
  if (is_rng) return b.rng(at, ins, {ot});
  return with_jac ? b.call_kernel(at, ins, {ot, Type::scalar()})
                  : b.call_kernel(at, ins, {ot});
}

struct StructuredLayout {
  ViewKind leaf = ViewKind::Flat;
  vector<int64_t> dims;
  size_t outer_rank = 0;
  int64_t batch = 1, rows = 0, cols = 0;
};

StructuredLayout structured_layout_of(const Val& raw) {
  StructuredLayout sl;
  sl.leaf = raw.kind == ViewKind::Array ? raw.leaf : raw.kind;
  sl.dims = dims_of_val_free(raw);
  const size_t rank = leaf_rank(sl.leaf);
  if (rank == 0 || sl.dims.size() < rank) return sl;
  sl.outer_rank = sl.dims.size() - rank;
  for (size_t i = 0; i < sl.outer_rank; ++i) sl.batch *= sl.dims[i];
  sl.rows = sl.dims[sl.outer_rank];
  sl.cols = sl.leaf == ViewKind::Matrix ? sl.dims.back() : 0;
  return sl;
}

Val build_structured_out_val(const vector<int64_t>& dims, size_t outer_rank,
                             ViewKind out_leaf, int64_t rows, int64_t cols,
                             int64_t batch) {
  Val out;
  out.set_cap_len(batch * (out_leaf == ViewKind::Matrix ? rows * cols : rows));
  if (outer_rank != 0) {
    out.kind = ViewKind::Array;
    out.leaf = out_leaf;
    out.mut_cap_dims().assign(dims.begin(), dims.begin() + (long)outer_rank);
    out.mut_cap_dims().push_back(rows);
    if (out_leaf == ViewKind::Matrix) out.mut_cap_dims().push_back(cols);
  } else {
    out.kind = out_leaf == ViewKind::Matrix      ? ViewKind::Matrix
               : out_leaf == ViewKind::RowVector ? ViewKind::RowVector
                                                 : ViewKind::Vector;
  }
  if (out_leaf == ViewKind::Matrix) {
    out.set_cap_rows(rows);
    out.set_cap_cols(cols);
  }
  return out;
}

enum class ReductionKind {
  None,
  Sum,
  Mean,
  Sd,
  Variance,
  Prod,
  LogSumExp,
  Min,
  Max,
  DotSelf,
  Dot,
  SqDist,
  Dist,
};

ReductionKind classify_reduction(string_view name) {
  static constexpr pair<string_view, ReductionKind> kMap[] = {
      {"sum", ReductionKind::Sum},
      {"mean", ReductionKind::Mean},
      {"sd", ReductionKind::Sd},
      {"variance", ReductionKind::Variance},
      {"prod", ReductionKind::Prod},
      {"log_sum_exp", ReductionKind::LogSumExp},
      {"min", ReductionKind::Min},
      {"max", ReductionKind::Max},
      {"dot_self", ReductionKind::DotSelf},
      {"dot_product", ReductionKind::Dot},
      {"squared_distance", ReductionKind::SqDist},
      {"distance", ReductionKind::Dist},
  };
  for (const auto& entry : kMap)
    if (name == entry.first) return entry.second;
  return ReductionKind::None;
}

bool is_binary_reduction(ReductionKind k) {
  return k == ReductionKind::Dot || k == ReductionKind::SqDist ||
         k == ReductionKind::Dist;
}

bool is_unary_reduction(ReductionKind k) {
  return k != ReductionKind::None && !is_binary_reduction(k);
}

const char* empty_moment_msg(ReductionKind kind) {
  return kind == ReductionKind::Mean
             ? "mean: m has size 0, but must have a non-zero size"
         : kind == ReductionKind::Sd
             ? "sd: x has size 0, but must have a non-zero size"
             : "variance: m has size 0, but must have a non-zero size";
}

ValueId emit_minmax_body(Builder& b, ValueId first_idx, ValueId step_lo,
                         ValueId hi_idx, bool is_max, bool prop_nan,
                         FunctionRef<ValueId(ValueId)> load_at) {
  const ValueId first = load_at(first_idx);
  return for_one(b, step_lo, hi_idx, first, [&](ValueId k, ValueId carried) {
    const ValueId xk = load_at(k);
    const ValueId better = b.cmp(is_max ? CmpOp::Gt : CmpOp::Lt, xk, carried);
    const ValueId take =
        prop_nan ? b.binary(BinaryOp::Or, b.cmp(CmpOp::Ne, xk, xk), better)
                 : better;
    return b.select(take, xk, carried);
  });
}

ValueId emit_lse_ir(Builder& b, ValueId is_nonempty, ValueId zero_i,
                    ValueId nm1, FunctionRef<ValueId(ValueId)> load_at) {
  return if_one(
      b, is_nonempty,
      [&] {
        const ValueId mx =
            emit_minmax_body(b, zero_i, b.constant_i32(1), nm1, /*is_max=*/true,
                             /*prop_nan=*/true, load_at);
        const ValueId mx_fin = b.binary(
            BinaryOp::And, b.cmp(CmpOp::Eq, mx, mx),
            b.cmp(CmpOp::Ne, b.unary(UnaryOp::Fabs, mx),
                  b.constant(std::numeric_limits<double>::infinity())));
        return if_one(
            b, mx_fin,
            [&] {
              const ValueId se = for_one(
                  b, zero_i, nm1, b.constant(0.0),
                  [&](ValueId k, ValueId carried) {
                    const ValueId term = b.unary(
                        UnaryOp::Exp, b.binary(BinaryOp::Sub, load_at(k), mx));
                    return b.binary(BinaryOp::Add, carried, term);
                  });
              return b.binary(BinaryOp::Add, mx, b.unary(UnaryOp::Log, se));
            },
            [&] { return mx; });
      },
      [&] { return b.constant(-std::numeric_limits<double>::infinity()); });
}

ValueId emit_moment_ir(Builder& b, const string& nm, ValueId n_val,
                       ValueId zero_i, ReductionKind kind,
                       FunctionRef<ValueId(ValueId)> load_at) {
  const bool is_sd = kind == ReductionKind::Sd;
  const ValueId checked_n = reject_if_args_pass(
      b, b.cmp(CmpOp::Le, n_val, zero_i), n_val, MessageError::InvalidArgument,
      {nm + ": " + string(is_sd ? "x" : "m") +
       " has size 0, but must have a non-zero size"});
  const ValueId c_nm1 = b.binary(BinaryOp::ISub, checked_n, b.constant_i32(1));
  if (kind == ReductionKind::Mean) {
    const ValueId tot = for_one(
        b, zero_i, c_nm1, b.constant(0.0), [&](ValueId k, ValueId carried) {
          return b.binary(BinaryOp::Add, carried, load_at(k));
        });
    return b.binary(BinaryOp::Div, tot, b.cast(CastOp::ToF64, checked_n));
  }
  return if_one(
      b, b.cmp(CmpOp::Eq, checked_n, b.constant_i32(1)),
      [&] {
        (void)load_at(zero_i);
        return b.constant(0.0);
      },
      [&] {
        const ValueId n_f = b.cast(CastOp::ToF64, checked_n);
        const ValueId x0 = load_at(zero_i);
        const ValueId st =
            for_one(b, b.constant_i32(1), c_nm1, b.constant(0.0),
                    [&](ValueId k, ValueId carried) {
                      return b.binary(BinaryOp::Add, carried,
                                      b.binary(BinaryOp::Sub, load_at(k), x0));
                    });
        const ValueId dmu = b.binary(BinaryOp::Div, st, n_f);
        const ValueId ss = for_one(
            b, zero_i, c_nm1, b.constant(0.0), [&](ValueId k, ValueId carried) {
              const ValueId d = b.binary(
                  BinaryOp::Sub, b.binary(BinaryOp::Sub, load_at(k), x0), dmu);
              return b.binary(BinaryOp::Add, carried,
                              b.binary(BinaryOp::Mul, d, d));
            });
        const ValueId var =
            b.binary(BinaryOp::Div, ss, b.cast(CastOp::ToF64, c_nm1));
        if (kind == ReductionKind::Variance) return var;
        const ValueId is_zero = b.cmp(CmpOp::Le, ss, b.constant(0.0));
        const ValueId safe_var = b.select(is_zero, b.constant(1.0), var);
        return b.select(is_zero, b.constant(0.0),
                        b.unary(UnaryOp::Sqrt, safe_var));
      });
}

ValueId emit_fold_step(Builder& b, ReductionKind kind, bool integer,
                       ValueId carried, FunctionRef<ValueId(size_t)> eval_arg) {
  const ValueId x = eval_arg(0);
  switch (kind) {
    case ReductionKind::Sum:
      return b.binary(integer ? BinaryOp::IAdd : BinaryOp::Add, carried, x);
    case ReductionKind::Prod:
      return b.binary(integer ? BinaryOp::IMul : BinaryOp::Mul, carried, x);
    case ReductionKind::Dot:
      return b.binary(BinaryOp::Add, carried,
                      b.binary(BinaryOp::Mul, x, eval_arg(1)));
    case ReductionKind::SqDist:
    case ReductionKind::Dist: {
      const ValueId d = b.binary(BinaryOp::Sub, x, eval_arg(1));
      return b.binary(BinaryOp::Add, carried, b.binary(BinaryOp::Mul, d, d));
    }
    default:  // DotSelf
      return b.binary(BinaryOp::Add, carried, b.binary(BinaryOp::Mul, x, x));
  }
}

pair<ValueId, ValueId> checked_range_bounds(Builder& b, ValueId lo_raw,
                                            ValueId hi_raw, int64_t len,
                                            const char* lo_lbl,
                                            const char* hi_lbl) {
  return if_two(
      b, b.cmp(CmpOp::Le, lo_raw, hi_raw),
      [&] {
        return pair<ValueId, ValueId>{b.check_index(lo_raw, len, lo_lbl),
                                      b.check_index(hi_raw, len, hi_lbl)};
      },
      [&] { return pair<ValueId, ValueId>{lo_raw, hi_raw}; });
}

ValueId emit_reduction_loop(Builder& b, ReductionKind kind, bool integer,
                            bool prop_nan, const string& nm, ValueId n_val,
                            ValueId zero_i, ValueId nm1, ValueId is_nonempty,
                            FunctionRef<ValueId(size_t, ValueId)> load_arg) {
  const auto load_0 = [&](ValueId k) { return load_arg(0, k); };
  switch (kind) {
    case ReductionKind::Sum:
    case ReductionKind::Prod:
    case ReductionKind::Dot:
    case ReductionKind::SqDist:
    case ReductionKind::Dist:
    case ReductionKind::DotSelf: {
      const bool is_prod = kind == ReductionKind::Prod;
      const ValueId init_v = integer ? b.constant_i32(is_prod ? 1 : 0)
                                     : b.constant(is_prod ? 1.0 : 0.0);
      const ValueId acc = if_one(
          b, is_nonempty,
          [&] {
            return for_one(b, zero_i, nm1, init_v,
                           [&](ValueId k, ValueId carried) {
                             return emit_fold_step(
                                 b, kind, integer, carried,
                                 [&](size_t idx) { return load_arg(idx, k); });
                           });
          },
          [&] { return init_v; });
      return kind == ReductionKind::Dist ? b.unary(UnaryOp::Sqrt, acc) : acc;
    }
    case ReductionKind::Min:
    case ReductionKind::Max: {
      const bool is_max = kind == ReductionKind::Max;
      const double empty_val = minmax_empty_val(is_max);
      return if_one(
          b, is_nonempty,
          [&] {
            return emit_minmax_body(b, zero_i, b.constant_i32(1), nm1, is_max,
                                    prop_nan, load_0);
          },
          [&] {
            if (integer) {
              emit_reject(b, MessageError::InvalidArgument,
                          {nm + ": x has size 0, but must have size > 0"});
              return zero_i;
            }
            return b.constant(empty_val);
          });
    }
    case ReductionKind::LogSumExp:
      return emit_lse_ir(b, is_nonempty, zero_i, nm1, load_0);
    default:  // Mean / Sd / Variance
      return emit_moment_ir(b, nm, n_val, zero_i, kind, load_0);
  }
}

ValueId emit_sum_loop_or_empty(Builder& b, ValueId is_nonempty, ValueId zero_i,
                               ValueId nm1, FunctionRef<ValueId(ValueId)> lane,
                               FunctionRef<ValueId()> empty_v) {
  return if_one(
      b, is_nonempty,
      [&] {
        return for_one(b, zero_i, nm1, b.constant(0.0),
                       [&](ValueId k, ValueId carried) {
                         return b.binary(BinaryOp::Add, carried, lane(k));
                       });
      },
      empty_v);
}

struct Binding {
  Val val;
  // CmdStan holds the variable as a var.
  bool var_type = false;
};

// The bindings that lowering changes while a runtime If or a LoopSnapshot
// may need the earlier ones back. Each entry holds a binding as it was
// before its first change since the latest mark (or absent), so returning
// to a mark costs as much as the names changed since, not a copy of every
// name in scope: a section of N statements that each branch or loop would
// otherwise take O(N^2) time to lower.
struct ScopeLog {
  struct Entry {
    size_t level;
    string name;
    optional<Binding> old;
    // bind_outer's caller value: an undo for a runtime If keeps it, as the
    // join sees the caller's value on both paths; a LoopSnapshot drops it
    // with the live-in it rolls back.
    bool outer = false;
  };
  vector<Entry> entries;
  // The names logged since the latest mark or undo.
  std::set<pair<size_t, string>> seen;
  // The scope depth of each open mark, innermost last. A scope at or past
  // the innermost depth is dropped whole when its mark is undone, so its
  // names are not logged.
  vector<size_t> depths;
  void note(size_t level, const string& name, const Binding* old) {
    if (depths.empty() || level >= depths.back()) return;
    if (!seen.emplace(level, name).second) return;
    entries.push_back(
        Entry{level, name, old ? optional<Binding>(*old) : nullopt, false});
  }
};

// One scope's names. Every access that can change a binding (a mutable
// find, operator[], erase) logs it in the lowerer's ScopeLog first.
class Scope {
 public:
  using Map = std::map<string, Binding>;
  Scope() = default;
  Scope(ScopeLog* log, size_t level) : log_(log), level_(level) {}
  Map::const_iterator find(const string& name) const { return map_.find(name); }
  Map::iterator find(const string& name) {
    const auto it = map_.find(name);
    if (it != map_.end()) note(name, &it->second);
    return it;
  }
  Map::const_iterator begin() const { return map_.begin(); }
  Map::const_iterator end() const { return map_.end(); }
  Map::iterator end() { return map_.end(); }
  size_t count(const string& name) const { return map_.count(name); }
  Binding& operator[](const string& name) {
    const auto it = map_.find(name);
    if (it != map_.end()) {
      note(name, &it->second);
      return it->second;
    }
    note(name, nullptr);
    return map_[name];
  }
  void erase(const string& name) {
    const auto it = map_.find(name);
    if (it == map_.end()) return;
    note(name, &it->second);
    map_.erase(it);
  }
  // bind_outer: logged as ScopeLog::Entry::outer, whatever was logged before.
  void bind_outer(const string& name, Binding b) {
    if (log_ && !log_->depths.empty()) {
      const auto it = map_.find(name);
      log_->entries.push_back(ScopeLog::Entry{
          level_, name,
          it == map_.end() ? nullopt : optional<Binding>(it->second), true});
    }
    map_[name] = std::move(b);
  }
  void restore(const string& name, optional<Binding> old) {
    if (old)
      map_[name] = std::move(*old);
    else
      map_.erase(name);
  }

 private:
  void note(const string& name, const Binding* old) {
    if (log_) log_->note(level_, name, old);
  }
  Map map_;
  ScopeLog* log_ = nullptr;
  size_t level_ = 0;
};
using Scopes = vector<Scope>;

// One inlined function body (or a callback's).
struct Frame {
  size_t scope_base = 0;
  bool has_return = false;  // the frame declared kReturn
  // Whether each formal is a var, and whether locals are.
  std::map<string, bool> formals;
  bool locals = true;
  bool propto = true;
  // The formals map is authoritative (a function body, or a caller that
  // passed CallTypes); otherwise every variable counts as a var.
  bool typed = false;
  // A non-void function's declared result.
  optional<mir::UnsizedView> result_view;
  // Every declared result, in order: one, or a tuple's leaves.
  vector<mir::UnsizedView> result_views;
  // A data argument's expression at the call site, with the caller's known
  // integers as literals and only data names left (literalize_locals). Stan
  // never assigns a formal, so the formal stands for it throughout.
  std::map<string, Expr> formal_exprs;
  // The region where function_body bound kResult to a stand-in of the
  // shape that the caller expects, until the first return. A return there
  // replaces the stand-in, whatever its shape: the caller (a solver)
  // checks the size at run time, as Stan Math does.
  RegionId seeded_region;
  // True while lowering a loop body whose enclosing function has not yet
  // learned the shape of at least one container result slot.
  bool probing_results = false;
};

class Lowerer {
 public:
  Lowerer(Module& m, const FunMap* funs) : m_(m), b_(m), funs_(funs) {}

  // --- set up
  Builder& builder() { return b_; }
  Module& module() { return m_; }
  void reset_state() {
    scopes_.clear();
    scopes_.emplace_back(&scope_log_, 0);
    frames_.assign(1, Frame{});
    zero_decls_.clear();
    adopted_.clear();
  }
  void begin(FunctionRole role) {
    fn_ = b_.begin_function(role);
    reset_state();
  }
  // Lowers into region `r` of the function `fn` that another builder is
  // building (lower_stdlib_part).
  void adopt(uint32_t fn, RegionId r) {
    fn_ = fn;
    b_.set_region(r);
    reset_state();
  }
  ValueId stdlib_part(const mir::FunDef& f, const StdlibPartCall& call);
  ValueId param(const Val& shape, bool static_var, bool active) {
    Type t = shape.scalar() ? Type::scalar(shape.is_int ? Elem::I32 : Elem::F64)
                            : Type::vec((int32_t)shape.static_len());
    return b_.param(t, static_var, active);
  }
  void bind(const string& name, Val v, bool var_type) {
    scopes_.back()[name] = Binding{std::move(v), var_type};
  }
  void bind_outer(const string& name, const Val& v, bool var_type) {
    // Both paths of an enclosing runtime If see the new caller value too.
    scopes_.front().bind_outer(name, Binding{v, var_type});
  }
  Frame& frame() { return frames_.back(); }

  ModelLowerOptions opts;
  vector<string> assigned_outer;
  // Every name that the region's statement assigns anywhere. A loop may
  // assign a name after the statement that reads it, so only a name outside
  // this set certainly holds the caller's value throughout.
  std::set<string> region_assigned_;
  int64_t unroll_max = kUnrollMax;
  // Zero-size local declarations and the shapes that an earlier pass
  // learned for them (AdoptShape).
  std::map<string, OuterValue> local_shapes;
  // A zero-size local's key in local_shapes: its name and how many
  // declarations of that name came before it in this pass. Lowering is
  // deterministic, so the key names the same declaration in every pass.
  struct ZeroDecl {
    string key;
    RegionId region;
    size_t scope_level = 0;
    size_t frame_depth = 0;
    int runtime_ifs = 0;
    bool read = false;
  };
  // Keyed by (scope_level, name) so an inner block or inlined UDF declaring a
  // homonymous temporary (e.g. stanc3's tuple.tmp1.1) cannot clobber the
  // enclosing scope's zero-size or adopted declaration state.
  using ScopedName = pair<size_t, string>;
  std::map<ScopedName, ZeroDecl> zero_decls_;
  // Locals whose size came from local_shapes, not their declaration.
  std::set<ScopedName> adopted_;
  std::map<string, int> decl_count_;
  void trim_scope_decls(size_t depth) {
    if (!zero_decls_.empty())
      zero_decls_.erase(zero_decls_.lower_bound({depth, {}}),
                        zero_decls_.end());
    if (!adopted_.empty())
      adopted_.erase(adopted_.lower_bound({depth, {}}), adopted_.end());
  }
  // The region reads target(): target_add also updates kTargetDelta.
  bool track_target_ = false;
  // Whole models: every for loop with known bounds stays rolled except
  // those in unroll_loops_, which a refusal inside their rolled form named.
  bool roll_first_ = false;
  // The innermost rolled loop with known trips keeps a density call whose
  // integer outcome only the trip knows (runtime_outcome_density).
  bool rolled_outcomes_ = false;
  // for_stmt adds a loop that it unrolls after a refusal (LoopSnapshot).
  std::set<const Stmt*>* unroll_loops_ = nullptr;
  // Whole models: the statements that version_stmt splits, which a refusal
  // for an integer that is not known named. for_stmt adds one locally when
  // retrying a rolled loop from a LoopSnapshot.
  std::set<const Stmt*>* version_stmts_ = nullptr;
  // The innermost rolled loop currently being lowered (for_stmt), the size of
  // int_loops_ when it began (loops pushed after mark are nested in it and ran
  // to completion before a refusal), and whether for_stmt can retry unrolled.
  UnrollContext unroll_;
  bool should_prefer_unroll(UnrollSite site) const {
    if (!unroll_.in_rolled_loop() || !unroll_.can_unroll) return false;
    switch (site) {
      case UnrollSite::RangedLseOrProd:
        return false;
      case UnrollSite::RangedReduction:
      case UnrollSite::RuntimeSliceLoop:
      case UnrollSite::BoundedDeclare:
      case UnrollSite::BoundedSlice:
      case UnrollSite::BoundedLinalg:
      case UnrollSite::RuntimeOutcomeDensity:
        return true;
    }
    return false;
  }
  // Rolled loops, in lowering order, after which a previously known integer
  // became unknown: a refusal may come from such an integer used as an extent
  // or index.
  vector<const Stmt*> int_loops_;
  // Statements currently being lowered, outermost first (as origin(&s)).
  // `stable` is false inside temporary MIR copies (e.g. check-only function
  // prefixes) whose Stmt* pointers are destroyed on unwind.
  struct StmtFrame {
    const Stmt* stmt = nullptr;
    bool stable = true;
  };
  vector<StmtFrame> stmt_stack_;
  int temp_mir_depth_ = 0;
  // Original statements lowered so far, used to check whether a statement
  // chosen for versioning was already lowered before a LoopSnapshot.
  vector<const Stmt*> seen_stmts_;
  [[noreturn]] STANLI_L_COLD void refuse(string why,
                                         const Stmt* version = nullptr) const {
    throw Refuse{std::move(why), unroll_.loop, unroll_.mark, version};
  }
  [[noreturn]] STANLI_L_COLD void refuse(const char* why,
                                         const Stmt* version = nullptr) const {
    throw Refuse{why, unroll_.loop, unroll_.mark, version};
  }
  [[noreturn]] STANLI_L_COLD void refuse_cat(string_view a, string_view b,
                                             string_view c = {},
                                             string_view d = {},
                                             string_view e = {}) const {
    refuse(join_sv(a, b, c, d, e));
  }
#undef STANLI_L_COLD
  // The body of the user-defined function that `call` names.
  const mir::FunDef& user_function(const Expr& call) const {
    if (!funs_) refuse_cat("user function ", call.name, " without bodies");
    const mir::FunDef* f = mir::find_function(*funs_, call);
    if (!f) refuse_cat("unknown function ", call.name);
    return *f;
  }
  // The statement that each lowered copy of a statement (version_extent,
  // version_stmt) was made from, so that a retry names the same statement
  // whichever copy refused.
  struct StmtOriginMap {
    static const Stmt* tomb() {
      return reinterpret_cast<const Stmt*>(uintptr_t{1});
    }
    static size_t hash_ptr(const Stmt* p) {
      uintptr_t x = reinterpret_cast<uintptr_t>(p);
      x ^= x >> 30;
      x *= 0xbf58476d1ce4e5b9ULL;
      x ^= x >> 27;
      x *= 0x94d049bb133111ebULL;
      x ^= x >> 31;
      return static_cast<size_t>(x);
    }
    vector<pair<const Stmt*, const Stmt*>> slots;
    size_t live = 0;
    size_t tombs = 0;

#if defined(__GNUC__) || defined(__clang__)
#define STANLI_LM_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define STANLI_LM_NOINLINE __declspec(noinline)
#else
#define STANLI_LM_NOINLINE
#endif
    STANLI_LM_NOINLINE void rehash(size_t new_cap) {
      vector<pair<const Stmt*, const Stmt*>> next(new_cap, {nullptr, nullptr});
      const size_t mask = new_cap - 1;
      const Stmt* const t = tomb();
      for (const auto& kv : slots) {
        if (kv.first == nullptr || kv.first == t) continue;
        size_t i = hash_ptr(kv.first) & mask;
        while (next[i].first != nullptr) i = (i + 1) & mask;
        next[i] = kv;
      }
      slots.swap(next);
      tombs = 0;
    }

    size_t find_slot(const Stmt* k) const {
      const size_t mask = slots.size() - 1;
      size_t i = hash_ptr(k) & mask;
      while (slots[i].first != nullptr && slots[i].first != k)
        i = (i + 1) & mask;
      return i;
    }

    STANLI_LM_NOINLINE const Stmt* get(const Stmt* k) const {
      if (slots.empty() || k == nullptr) return nullptr;
      const size_t i = find_slot(k);
      return slots[i].first == k ? slots[i].second : nullptr;
    }

    STANLI_LM_NOINLINE bool insert(const Stmt* k, const Stmt* v) {
      if (slots.empty())
        rehash(16);
      else if ((live + tombs + 1) * 2 > slots.size())
        rehash((live + 1) * 4 > slots.size() ? slots.size() * 2 : slots.size());
      const size_t mask = slots.size() - 1;
      const Stmt* const t = tomb();
      size_t i = hash_ptr(k) & mask;
      size_t first_tomb = slots.size();
      while (slots[i].first != nullptr) {
        if (slots[i].first == k) return false;
        if (slots[i].first == t && first_tomb == slots.size()) first_tomb = i;
        i = (i + 1) & mask;
      }
      if (first_tomb != slots.size()) {
        i = first_tomb;
        --tombs;
      }
      slots[i] = {k, v};
      ++live;
      return true;
    }

    STANLI_LM_NOINLINE void erase(const Stmt* k) {
      if (slots.empty()) return;
      const size_t i = find_slot(k);
      if (slots[i].first == k) {
        slots[i] = {tomb(), nullptr};
        --live;
        ++tombs;
      }
    }
#undef STANLI_LM_NOINLINE
  };
  StmtOriginMap origin_;
  const Stmt* origin(const Stmt* s) const {
    const Stmt* found = origin_.get(s);
    return found ? found : s;
  }
  vector<const Stmt*> origin_log_;
  void map_origin(const Stmt& copy, const Stmt& from) {
    if (origin_.insert(&copy, origin(&from))) origin_log_.push_back(&copy);
    for (size_t k = 0; k < copy.body.size() && k < from.body.size(); ++k)
      map_origin(copy.body[k], from.body[k]);
  }
  std::deque<Stmt> versioned_stmts_;
  // A statement with a literal choice `c ? i : j` on a plain integer
  // condition c (stmt_choice) that version_stmts_ names, and c not known:
  // lowers the statement once with each arm in place of every choice on c,
  // inside an If on c, so that each copy sees a known integer. c cannot
  // throw or have an effect, so evaluating it first keeps the statement's
  // order of evaluation and its errors. False when that does not apply.
  bool version_stmt(const Stmt& s);
  // Refuses an integer that is not known at compile time, naming the
  // innermost statement being lowered that version_stmt could split and
  // has not yet.
  [[noreturn]] void refuse_unknown_int(string why);

  // --- values
  ValueId concat_real_vals(const vector<Val>& parts, bool single_raw);
  ValueId materialize(const Val& x);
  ValueId as_real(const Val& x);
  ValueId as_i1(const Val& x);
  Val to_real(Val x);
  Val expr(const Expr& e);

  // --- statements
  void stmts(const vector<Stmt>& list, size_t from = 0,
             FunctionRef<void()> after_clear = nullptr,
             bool* continued = nullptr);
  // Whether the ops that `region` gained from position `from` on include a
  // Reject, which always throws, in a function body whose results all have
  // values. The rest of the statement list never runs, and lowering it
  // could refuse shapes that the reject names (a stdlib density's size
  // check, then its terms).
  bool rejected_since(RegionId region, size_t from) {
    if (frames_.size() < 2 || b_.current_region() != region) return false;
    const vector<OpId>& ops = m_.region(region).ops;
    bool rejected = false;
    for (size_t k = from; k < ops.size() && !rejected; ++k)
      rejected = m_.op(ops[k]).kind == OpKind::Reject ||
                 m_.op(ops[k]).kind == OpKind::FatalError;
    if (!rejected) return false;
    // A frame without result views (a callback's) has one result.
    const size_t n = std::max<size_t>(1, frame().result_views.size());
    for (size_t k = 0; k < n; ++k)
      if (find_local(result_key(k)) == nullptr) return false;
    return true;
  }
  // A declaration whose extent is known only at run time but takes one of
  // a few values that the expression shows: lowers list[k..] once per
  // value, inside an If on the extent, so each version has static shapes.
  // False when list[k] is not such a declaration.
  bool version_extent(const vector<Stmt>& list, size_t k,
                      size_t limit = SIZE_MAX);
  // The values an integer expression can take, from its literals, known
  // integer names and conditional arms, or false.
  bool small_int_values(const Expr& e, std::set<long>* out);
  // Adds the values that a scalar integer can take: its own when known,
  // or those value_sets_ records for it. False when neither applies.
  bool int_values(const Val& v, std::set<long>* out) const;
  // The values that an unknown scalar integer SSA value can take: every
  // value it can hold where it is read without an earlier exception. A
  // rolled loop records its index's bounds; a conditional expression the
  // values of its arms; a read of known integer data at indexes with
  // recorded values the elements there (int_read_domain). The sets may hold
  // more values than the run takes; an SSA value never changes, so the
  // record stays true wherever it is read.
  // The sets are shared and never change once recorded, so that a
  // snapshot's log and a read keep a pointer rather than a copy.
  using IntSet = std::shared_ptr<const std::set<long>>;
  vector<IntSet> value_sets_;
  // The recorded values of an unknown scalar integer, or null.
  const std::set<long>* recorded_values(const Val& v) const {
    if (!v.is_int || !v.scalar() || v.known || !v.v.valid()) return nullptr;
    return v.v.v < value_sets_.size() ? value_sets_[v.v.v].get() : nullptr;
  }
  // Records `values` as value_sets_[key]; the earlier state is logged while
  // a LoopSnapshot is open.
  void set_value_set(uint32_t key, std::set<long> values) {
    if (key >= value_sets_.size()) value_sets_.resize(key + 1);
    IntSet& at = value_sets_[key];
    if (open_snapshots_ > 0) value_set_log_.emplace_back(key, at);
    at = std::make_shared<const std::set<long>>(std::move(values));
  }
  vector<pair<uint32_t, IntSet>> value_set_log_;
  static constexpr size_t kMaxExtentVersions = 8;
  // The largest set recorded, and the most index combinations that
  // int_read_domain visits.
  static constexpr size_t kMaxIntDomain = size_t{1} << 16;
  static constexpr size_t kMaxDomainVisits = size_t{1} << 20;
  // Records the values of `read`, a scalar read of the known integer array
  // `base` at the Single indexes `index` (one per axis), when every index is
  // known or has recorded values.
  void int_read_domain(const Val& base, const vector<Val>& index,
                       const Val& read);
  // Records [lo, hi] as the values of a rolled loop's index `i`.
  void loop_index_domain(ValueId i, const Val& lo, const Val& hi);
  // Lowered copies of statement lists that version_extent made; a deque
  // keeps their addresses for the rest of the lowering.
  std::deque<vector<Stmt>> versioned_lists_;
  size_t extent_versions_ = 1;
  void stmt(const Stmt& s);
  // The body of a function frame; the result (kResult) if it has one.
  // `result`, when given, is the shape that the caller knows the result
  // has, so that a return inside a loop can carry it.
  optional<Val> function_body(const mir::FunDef& f, const vector<Val>& args,
                              const vector<bool>& arg_var, bool propto,
                              const Val* result = nullptr);
#if defined(_MSC_VER)
  __declspec(noinline)
#else
  __attribute__((noinline))
#endif
  void lower_body_with_seeding(const mir::FunDef& f, size_t scope_base);
  // The body of a user function that a higher-order call names (reduce_sum's
  // partial sum, map_rect's job, a solver's callback, a standalone call),
  // lowered as a direct call of it would be: a @vjp function takes its
  // pullback and a @grad function its partials from vg (custom_vjp_call),
  // with the same refusals, such as a @vjp in a solver callback. Calling
  // function_body here instead would differentiate f's body and ignore the
  // annotation. `result` is function_body's, for a plain f.
  optional<Val> callee_body(const mir::FunDef& f, const vector<Val>& args,
                            const vector<bool>& arg_var, bool propto,
                            const Val* result = nullptr) {
    // No caller's formal expressions reach f here.
    pending_formal_exprs_.clear();
    if (optional<Val> out = custom_vjp_call(f, args, arg_var, propto))
      return out;
    return function_body(f, args, arg_var, propto, result);
  }
  Binding* lookup(const string& name);

  // --- integer upper-bound tracking and bounded containers
  optional<int64_t> int_bound_of(const Val& v, bool hi) const;
  optional<int64_t> int_lo_of(const Val& v) const {
    return int_bound_of(v, false);
  }
  optional<int64_t> int_hi_of(const Val& v) const {
    return int_bound_of(v, true);
  }
  void refine_int_bounds(const Expr& cond, bool negate);
  ValueId check_bounded_dim(ValueId d, int64_t cap, const char* label);
  ValueId active_rows(const Val& v);
  ValueId active_cols(const Val& v);
  ValueId active_len(const Val& v);
  Val bounded_zero_container(ViewKind kind, ViewKind leaf, int64_t max_r,
                             int64_t max_c, int64_t max_len,
                             vector<int64_t> dims, bool is_int, ValueId rt_r,
                             ValueId rt_c);
  Val make_bounded_1d(const Val& base, ValueId lo0, ValueId len, int64_t cap,
                      ViewKind kind, bool is_int);
  Val make_bounded_matrix(const Val& base, ValueId r0, ValueId c0, ValueId rt_r,
                          ValueId rt_c, int64_t max_r, int64_t max_c);
  Val bounded_fill_scalar(ViewKind kind, int64_t max_r, int64_t max_c,
                          ValueId rt_r, ValueId rt_c, bool is_int,
                          const Val& fill_val);
#if defined(_MSC_VER)
#define STANLI_LOWER_NOINLINE __declspec(noinline)
#else
#define STANLI_LOWER_NOINLINE __attribute__((noinline))
#endif
  optional<pair<int64_t, ValueId>> eval_bounded_ext(const Expr& d,
                                                    const char* label,
                                                    bool refuse_on_fail,
                                                    const Val* pre = nullptr);
  ValueId require_bounded_idx(const Expr& ix, ValueId ext, const char* label);
  STANLI_LOWER_NOINLINE bool try_bounded_declare(const Stmt& s);
  STANLI_LOWER_NOINLINE optional<Val> try_bounded_indexed(
      const Val& base, const vector<Expr>& idx);
  STANLI_LOWER_NOINLINE bool try_bounded_assign(const Stmt& s, Binding* target,
                                                const Val& base,
                                                const Val& rhs);
  struct Selection;
  STANLI_LOWER_NOINLINE optional<Val> narrow_bounded_rhs(const string& lhs,
                                                         const Selection& sel,
                                                         const Val& rhs);
  STANLI_LOWER_NOINLINE optional<Val> try_bounded_shape_query(
      const Expr& e, const BuiltinSpec& q, const Val& v);
  STANLI_LOWER_NOINLINE optional<Val> try_bounded_reduction(
      const Expr& e, bool include_1d_slices = false);
  STANLI_LOWER_NOINLINE optional<Val> try_bounded_elementwise(const Expr& e);
  STANLI_LOWER_NOINLINE optional<Val> try_bounded_linalg(const Expr& e);
#undef STANLI_LOWER_NOINLINE
  // One-shot memo for operands already evaluated by a conservative
  // may_contain_bounded() peek so fallthrough lowering never re-evaluates them.
  std::map<const Expr*, Val> pre_eval_;
  const Expr* skip_bounded_expr_ = nullptr;
  Val fallthrough_with_pre_eval(const Expr& e, vector<Val> args);
  EvalExprOptions base_eval_opts(bool allow_rng, WaRng* rng) const;
  bool any_arg_may_contain_bounded(const Expr& e,
                                   bool include_1d_slices = false);
  bool may_contain_bounded(const Expr& a, bool include_1d_slices = false,
                           int depth = 0);

  // --- First-class kDyn container lowering (Option 2 Phase 3) ---
  ValueId dyn_dim(const Val& v, uint32_t axis);
  ValueId dyn_len(const Val& v);
  ValueId dyn_check_nonneg_dim(ValueId d, const char* label);
  Val make_dyn_val(ValueId v, ViewKind kind, ViewKind leaf, uint8_t rank,
                   bool is_int, size_t n_array_dims = 0);
  Val dyn_alloc_val(ViewKind kind, ViewKind leaf, const vector<ValueId>& dims,
                    bool is_int, DynInitKind init,
                    ValueId fill_scalar = ValueId{}, size_t n_array_dims = 0);
  Val to_dyn(const Val& x, uint8_t target_rank = 0,
             optional<Elem> target_elem = nullopt);
  Val dyn_convert_elem(const Val& x, bool want_int);
  Val dyn_narrow_to_static(const Val& src, const Val& target_shape,
                           const string& lhs);
  void check_dyn_shape_eq(const Val& a, const Val& b, const string& msg);
  Val assign_dyn_whole(const Val& base, const Val& rhs, const string& lhs);
  Val dyn_range_idx0_buf(ValueId lo0, ValueId len);
  Val dyn_eval_idx_vec0(const Val& idx_val, ValueId ext, const char* label);
  Val dyn_eval_axis_idx0(const Expr& ax, ValueId ext, const char* lbl_single,
                         const char* lbl_min, const char* lbl_max);
  bool any_arg_may_contain_dyn(const Expr& e, bool include_1d_slices = false);
  bool may_contain_dyn(const Expr& a, bool include_1d_slices = false,
                       int depth = 0);
  vector<Val> eval_args_checked_dyn(const Expr& e, bool* any_dyn);
  bool try_dyn_declare(const Stmt& s);
  optional<Val> try_dyn_indexed(const Val& base, const vector<Expr>& idx);
  bool try_dyn_assign(const Stmt& s, Binding* target, const Val& base,
                      const Val& rhs);
  optional<Val> try_dyn_shape_query(const Expr& e, const BuiltinSpec& q,
                                    const Val& v);
  optional<Val> try_dyn_reduction(const Expr& e,
                                  bool include_1d_slices = false);
  optional<Val> try_dyn_linalg(const Expr& e);
  optional<Val> try_dyn_elementwise(const Expr& e);
  optional<Val> try_dyn_density(const Expr& e, const DensitySpec* spec,
                                const vector<Val>& evaluated);
  optional<Val> try_dyn_rep_append(const Expr& e, const BuiltinSpec& slice,
                                   const Val& a);
  optional<Val> try_dyn_matrix_fn(const Expr& e);

  // --- scopes and flags
  void push_scope() { scopes_.emplace_back(&scope_log_, scopes_.size()); }
  void pop_scope() {
    scopes_.pop_back();
    trim_scope_decls(scopes_.size());
  }
  Binding* find_local(const string& name, size_t* level = nullptr,
                      bool mark_read = true);
  // Replaces each read of a known integer local with its literal. False
  // when the expression reads any other local.
  bool literalize_locals(Expr* e);
  // `v[lo:hi]` of a vector whose bounds are runtime integers: the base
  // vector and the bounds, after Stan's checks of a non-empty range.
  struct RuntimeRange {
    Val base;
    ValueId lo, hi;
  };
  // `v[lo:hi]` of a vector, v and its bounds evaluated once, in order.
  // When v is a variable and the bounds turn out known, `literal` is a copy
  // of the argument with the bounds as literals, which reads v again but
  // no bound; otherwise `range` holds v and the bounds after Stan's checks.
  struct RangeArgument {
    const Expr* literal = nullptr;
    RuntimeRange range;
  };
  // nullopt, having evaluated nothing, unless `arg` is a range of a vector
  // with a bound that is not a literal.
  optional<RangeArgument> runtime_range(const Expr& arg);
  // A copy of `e` whose argument k is `arg`, kept alive with the lowering.
  const Expr& with_argument(const Expr& e, size_t k, const Expr& arg);
  std::deque<Expr> rewritten_exprs_;
  // A kernel call with 1 or 2 runtime ranges (OP_LOG_SUM_EXP, OP_PROD_VEC,
  // OP_SUM_VEC, OP_MEAN, OP_SD, OP_VARIANCE, OP_DOT), for at most two ranges.
  Val ranged_kernel(uint16_t opcode, const vector<RuntimeRange>& rs, Val out,
                    uint8_t variant, uint8_t adjoint_mask, const string& name);
  // Generic rolled For(k = 0..N-1) lowering for reductions over composed
  // elementwise expressions containing runtime 1D slices, and for
  // scalar-vectorizable densities called on runtime 1D slice(s).
  struct RuntimeSliceCtx;
  optional<Val> runtime_slice_loop(const Expr& e);
  // dot_product with an argument that is a range with runtime bounds.
  optional<Val> dot_product_of_runtime_ranges(const Expr& e);
  // A paired reduction (dot_product, dot_self, squared_distance) of its
  // lowered arguments a and b (b is a for one argument).
  Val paired_reduction(const Expr& e, const BuiltinSpec& paired, const Val& a,
                       const Val& b);
  // `read`: the region needs the caller's value. An outer name that the
  // region first overwrites whole, unconditionally, needs only its view.
  Binding* extern_binding(const string& name, bool read = true);
  enum class FlagState { Clear, Set, Runtime };
  FlagState flags();
  ValueId flags_clear();
  void set_flag(const string& name, int value);
  void set_only_flag();
  // Inside the If on flags_clear(): every flag is known to be 0 there, so
  // later statements nest no deeper.
  void clear_flags();

  // --- control flow
  void runtime_if(ValueId c, FunctionRef<void()> then_branch,
                  FunctionRef<void()> else_branch);
  Val stdlib_select(ValueId cond, const Val& r);
  Val value_if(ValueId c, FunctionRef<Val()> then_value,
               FunctionRef<Val()> else_value);
#if defined(__EMSCRIPTEN__)
  __attribute__((noinline))
#endif
  void for_stmt(const Stmt& s);
  void while_stmt(const Stmt& s);
  // The trips of a while loop that may break, continue or return, from
  // `trip` on, while its condition is known; then the rest of the loop.
  // `nested` counts the Ifs on run-time flags that enclose this trip.
  void fold_exiting_while(const Stmt& s, int64_t trip, int64_t nested);
  void unroll(const Stmt& s, long k, long hi);
  void rolled_for(const Stmt& s, const Val& lo, const Val& hi);
  void while_loop(const Stmt* for_stmt, const Stmt& body,
                  const vector<Stmt>& source_body, const Expr* cond,
                  const Val* lo);
  vector<string> carried_names(const Stmt& body);

  // --- zero-size locals that a branch on parameters sizes
  // The binding of `name`'s empty status, or null when nothing tracks it.
  // An outer local's status binds on first use.
  Binding* empty_status(const string& name);
  // A read of `name`: stops the evaluation where no path assigned it.
  void require_assigned(const string& name);
  // A whole assignment of `name`: it is assigned on this path.
  void note_assigned(const string& name);

  // --- statements
  void declare(const Stmt& s);
  void assign(const Stmt& s);
  // `s` with `rhs` as its value, already lowered.
  void assign_value(const Stmt& s, Val rhs);
  // `(a, b, ...) = f(...)`: each result of f to one variable, whole.
  void multi_assign(const Stmt& s);
  // The results of the last function_body of a function with several.
  vector<Val> results_;
  void target_add(const Stmt& s);
  void add_to_target(const Val& v);
  void message(const Stmt& s, MessageAction action);
  // A constraint check of a transformed parameter or generated quantity
  // (FnCheck): the graph's check kernel, in statement order.
  void check(const Stmt& s);
  void check_matching_dims(const Stmt& s);
  void deferred_error(MessageError error, const string& text);
  void defer_invalid(const string& text) {
    deferred_error(MessageError::InvalidArgument, text);
  }
  void defer_domain(const string& text) {
    deferred_error(MessageError::Domain, text);
  }
  ValueId c0() { return b_.constant_i32(0); }
  ValueId c1() { return b_.constant_i32(1); }
  [[noreturn]] void refuse_fn(string_view fn, string_view msg,
                              string_view extra = {}) const {
    refuse_cat(fn, ": ", msg, extra);
  }
  void validate_size(const Stmt& s);
  void validate_size_positive(const Stmt& s);
  void validate_size_unit_vector(const Stmt& s);
  void check_greater_or_equal(const Stmt& s);
  struct CsrTriple {
    vector<double> w;
    vector<double> v;
    vector<double> u;
  };
  optional<CsrTriple> extract_csr(const Val& raw, const string& name) const;
  optional<CsrTriple> extract_csr_expr(const Expr& mat_expr,
                                       const string& name);
  void track_target_delta(const Val& v, ValueId x);

  // --- expressions
  Val var(const Expr& e);
  Val indexed(const Expr& e);
  Val call(const Expr& e);
  Val call_constructor(const Expr& e, const BuiltinSpec& ctor);
  Val call_linspaced_runtime(const Expr& e, const BuiltinSpec& ctor, int64_t n,
                             const vector<Val>& arg_vals, bool integer_result);
  Val call_slice_view(const Expr& e, const BuiltinSpec& slice);
  Val call_builtin(const Expr& e, const BuiltinSpec& builtin);
  Val call_solve(const Expr& e, const BuiltinSpec& solve);
  Val call_binary_op(const Expr& e);
  Val call_unary_op(const Expr& e);
  Val user_call(const Expr& e, const mir::FunDef& f, bool void_call);
  // A call of a function with `@vjp(g)`: the primal's values, and a
  // CustomVjp whose pullback is g's body. Null when f has no pullback here
  // (no differentiable argument is a var, or write_array).
  optional<Val> custom_vjp_call(const mir::FunDef& f, const vector<Val>& args,
                                const vector<bool>& vars, bool propto);
  // A call of a function with `@grad(vg)`: vg's body, inline and once.
  // Its first result is f's value. With an active argument outside
  // write_array, a CustomVjp carries that value, and the pullback scales
  // the incoming adjoint by the partials that vg computed; otherwise the
  // value alone. The partials that nothing reads go to grad_values_.
  Val grad_call(const mir::FunDef& f, const string& vg_name,
                const vector<Val>& args, const vector<bool>& vars, bool propto);
  // How many @vjp primals and pullbacks enclose the lowering: a @vjp call
  // inside one runs its primal alone. A reduce_sum chunk program from which
  // no derivative leaves starts at 1 (lower_reduce_chunk).
  int pullback_depth_ = 0;
  // A solver callback whose solve needs no derivative (lower_callback's
  // values_only): a user @vjp function runs its primal alone instead of
  // being refused. Stdlib pullbacks stay, because the solver still
  // differentiates the callback for its own Jacobians.
  bool callback_values_only_ = false;
  // The values and partials of the @grad calls lowered so far, for
  // mark_unread_ops.
  GradValues grad_values_;
  bool autodiff(const Expr& e) const;
  // Whether any argument of the call is autodiff.
  bool any_autodiff(const Expr& call) const;
  // Whether a choice that follows the operand's C++ type takes the var
  // form: autodiff in log_prob, the MIR adlevel in write_array.
  bool var_operand(const Expr& e) const;
  Val eval_extent_int(const Expr& e);
  long int_of(const Expr& e);
  optional<long> eval_concrete_int(
      const Expr& e, bool had_prior_effect, bool* ev_used_rng,
      optional<pair<MessageError, string>>* deferred_err);
  bool try_int(const Expr& e, long* out);
  // An integer expression as c + sum(k_v * v) over unknown integer SSA
  // values v, from literals, known integers, unknown integer names, +, -
  // and products by a known factor. False for any other expression.
  struct Affine {
    long c = 0;
    std::map<uint32_t, long> terms;
  };
  bool affine_int(const Expr& e, Affine* out);
  bool affine_int_pure(const Expr& e, Affine* out);
  bool int32_range_pure(const Expr& e, int64_t* lo_out, int64_t* hi_out);
  bool is_fixed_width_affine_bounds_pure(const Expr& lo_e, const Expr& hi_e,
                                         int64_t len);
  bool is_fixed_width_affine_slice_pure(const Expr& slice_e);

  // Index resolution: a flat 0-based offset per selected cell, and the view
  // of the selection.
  struct Selection {
    vector<int64_t> offsets;  // static part, one per cell
    ValueId shift;            // runtime I32 added to every offset
    // Runtime I32 vector, one per cell, added to the offsets: the part of
    // a multi-index whose values are known only at run time.
    ValueId cell_shift;
    Val shape;                   // view of the result (no value)
    bool collapsed = false;      // a single cell selected by Single indices
    bool size_rejected = false;  // leading array assign size check rejected
    // The value of each axis's index, while every index is Single.
    vector<Val> single_index;
  };
  Selection select(const Val& base, const vector<Expr>& idx, bool assign,
                   const string* assign_name = nullptr,
                   const Val* assign_rhs = nullptr);
  // CmdStan's message for an indexed assignment whose selection and value
  // differ in size.
  string slice_assign_message(const string& name, const Val& base,
                              const vector<Expr>& idx, const Selection& sel,
                              const Val& rhs);
  ValueId offset_vector(const Selection& sel);
  Val gather(const Val& base, const Selection& sel);
  // The runtime offset of a matrix slice (col, row, sub_col, block) whose
  // positions runtime[k] are known only at run time; indexes holds 1 for
  // them and the known arguments. Emits Stan Math's out_of_range checks of
  // those positions in its order.
  ValueId slice_position_shift(const string& name, BuiltinSlice slice,
                               const Val& matrix,
                               const vector<int64_t>& indexes,
                               const vector<Val>& runtime);

  // --- calls
  Val kernel(uint16_t opcode, const vector<Val>& args, Val out, uint8_t variant,
             uint8_t adjoint_mask, vector<int32_t> idata, const string& name,
             std::shared_ptr<const void> udata = nullptr,
             bool allow_bounded = false);
  // A random number generator call in generated quantities (OP_RNG).
  Val rng(const Expr& e);
  // map_rect, with its callback inlined once per job.
  Val map_rect(const Expr& e);
  Val reduce_sum(const Expr& e);
  // reduce_sum as an OP_REDUCE_SUM kernel over chunk programs
  // (ModelLowerOptions::reduce_sum), or nothing with a note of why not.
  optional<Val> parallel_reduce_sum(const Expr& e, const mir::FunDef& f,
                                    const vector<Val>& args,
                                    const vector<bool>& vars, int64_t n,
                                    const Val& grainsize, bool propto);
  void reduce_sum_note(const Expr& e, const string& why);
  // An argument as a chunk program sees it: its known value, when it has
  // one (data included), or the parent's value.
  Val chunk_view(const Val& v) const;
  // `len` values of `base` from storage offset `at`, viewed as `shape`.
  Val sub_range(const Val& base, int64_t at, int64_t len, Val shape);
  // Reductions (sum, mean, sd, variance, min, max, prod, log_sum_exp) over a
  // vector's runtime slice bounds (v[lo:hi], head(v, n), tail(v, n)).
  optional<Val> ranged_reduction(const Expr& e);
  Val elementwise_unary(UnaryOp op, uint32_t aux, const Val& a, bool integer);
  Val elementwise_binary(BinaryOp op, const Val& a, const Val& b, uint8_t law,
                         bool integer);
  // pow(a, b) for a var base `a` and a constant exponent that Stan Math
  // special-cases; nullopt otherwise.
  optional<Val> var_pow(const Val& a, const Val& b);
  Val compare(CmpOp op, const Val& a, const Val& b);
  Val density(const Expr& e, const DensitySpec& spec);
  Val bounded_density(const Expr& e, const DensitySpec& spec,
                      const vector<Val>& evaluated);
  // A call of a Stan function that runtime/stdlib defines (stdlib_mir.hpp):
  // the stdlib function `f`, inlined, through its pullback when it has
  // one. With `flat`, f is the vector form of an elementwise function, and
  // each container argument goes in as a vector of its elements.
  optional<Val> stdlib_call(const Expr& e, const mir::FunDef& f,
                            bool elementwise);
  // A stdlib intrinsic (include_summand, any_empty, stanli_idx, fixed6,
  // ldlt_d) called inside a stdlib function.
  Val stdlib_intrinsic_call(const Expr& e);
  // What any_empty() and stanli_idx() give inside the stdlib call being
  // lowered: whether any of its container arguments is empty, and the
  // element that a vectorized check reads (0: a scalar argument).
  struct StdlibContext {
    bool any_empty = false;
    Val idx;
  };
  vector<StdlibContext> stdlib_context_;
  // A density whose integer arguments write_array computes as it runs
  // (OP_RUNTIME_INT_DENSITY, density_registry.hpp). `evaluated` holds the
  // leading arguments already lowered by density() so effects are not repeated.
  void pack_runtime_density_args(const Expr& e, const DensitySpec& spec,
                                 const vector<Val>& evaluated,
                                 RuntimeIntDensity* call, vector<Val>* args,
                                 vector<ValueId>* integers, int64_t* offset,
                                 vector<DensityCallArgument>* plan_args,
                                 bool planned);
  Val runtime_int_density(const Expr& e, const DensitySpec& spec,
                          const vector<Val>& evaluated);
  // A density in log_prob whose scalar integer arguments are only known as
  // the program runs (a planned RuntimeIntDensity). It keeps a loop over
  // observed outcomes rolled; the refusal it answers otherwise unrolls the
  // loop. `evaluated` holds the leading arguments already lowered by density().
  Val runtime_outcome_density(const Expr& e, const DensitySpec& spec,
                              const vector<Val>& evaluated);
  // `lowered`, when given, holds the arguments that the caller has
  // already lowered: lowering one again would repeat its ops and its
  // effects, and double the work for each level of a recursive call.
  Val builtin_kernel(const Expr& e, const BuiltinSpec& spec,
                     const vector<Val>* lowered = nullptr);
  // A MatrixOp builtin. A function that returns a tuple (qr, svd, ...)
  // needs `parts`, which receives each result.
  Val matrix_builtin(const Expr& e, const BuiltinSpec& spec,
                     vector<Val>* parts);
  Val fold_or_defer(FunctionRef<double()> f, bool is_int);
  // An integer operation of integer operands, at least one a container,
  // element by element: `f` takes scalar operands (`b` null for a unary
  // operation). Known elements stay known.
  Val int_elementwise(const Val& a, const Val* b,
                      FunctionRef<Val(const Val&, const Val*)> f);
  Val make_array(const Expr& e);
  Val complex_scalar(const Expr& e);
  // Two container operands of a binary operator differ in shape. Where
  // the operator has one, Stan Math's check_matching_dims message is raised
  // when the statement runs, and the result stands in for the operator's;
  // other mismatches refuse.
  Val view_mismatch(const Expr& e, const Val& a, const Val& b);
  // How many deferred errors lowering has emitted, and the region of the
  // last one: code that follows it in that region never runs.
  size_t rejects_ = 0;
  // The text of the last deferred_error, which a refusal can name.
  string last_deferred_;
  RegionId reject_region_;
  // Whether a deferred error earlier in the current region always throws
  // before the code that is lowered now runs.
  bool unreachable() const {
    return rejects_ != 0 && reject_region_ == b_.current_region();
  }
  Val transform(const Expr& e, const CallableTransformSpec& spec);
  // A structured inverse transform (`simplex_unconstrain`, ...) through
  // OP_FREE_STRUCTURED.
  Val free_structured(const Expr& e, const CallableTransformSpec& spec);
  // lower_bound_unconstrain and the other one-value-per-element inverses,
  // composed from elementwise operations as Stan Math writes them.
  Val free_bound(const Expr& e, const CallableTransformSpec& spec);
  Val extrema(const Expr& e, const mir::ExtremaCall& call);
  // The sum of a's values; `grouping` is SumGrouping::Compensated for
  // values without autodiff.
  Val sum(const Val& a, bool integer,
          SumGrouping grouping = SumGrouping::InOrder);
  // Matrix library functions that the graph lowering builds from several
  // kernels (tcrossprod, quad_form_diag, the GP covariances,
  // csr_matrix_times_vector, gaussian_dlm_obs_lpdf), with the same kernels.
  optional<Val> matrix_function(const Expr& e);

  // --- whole-model programs (lower_mir_model)
  // A parameter read: the free values from the kParamsIn live-in through
  // the host's constrain kernel; the Jacobian joins jac_sum_.
  void read_param(const Stmt& s);
  // An FnWriteParam: the value written becomes the next column.
  void write_param(const Stmt& s);
  ValueId params_in_;
  bool whole_model_ = false;
  // The driver binds data before the statements: not integer data, which
  // extern_ints keeps known.
  bool prebinding_ = false;
  // Binds a data variable from Module::data_pool; null when it is not data.
  Binding* data_binding(const string& name);
  // The data variable that each data_binding value holds, by value id.
  vector<string> data_names_;
  // And where its values start in Module::data_pool (-1 if absent).
  vector<int64_t> data_at_;
  // A scalar read of data at a compile-time offset, by value id: its value.
  // Data never changes, so a comparison of such reads folds (a loop that
  // counts observations then gives its counters values at compile time).
  // The read itself stays an op, so arithmetic still reads the data.
  vector<optional<double>> data_scalars_;
  void set_data_binding(uint32_t vid, const string& name, int64_t at) {
    if (vid >= data_names_.size()) data_names_.resize(vid + 1);
    data_names_[vid] = name;
    if (vid >= data_at_.size()) data_at_.resize(vid + 1, -1);
    data_at_[vid] = at;
  }
  int64_t data_at_of(uint32_t vid) const {
    return vid < data_at_.size() ? data_at_[vid] : -1;
  }
  bool has_data_name(uint32_t vid) const {
    return vid < data_names_.size() && !data_names_[vid].empty();
  }
  // A scalar's value at compile time: known, or a data read.
  optional<double> fixed_scalar(const Val& v) const;
  // The passes that the program runs, which reduce_sum's chunk programs run
  // too (null outside lower_mir_model).
  const ModelPasses* passes_ = nullptr;
  // LowerResult::reduce_sum_fallbacks, reduce_sum_chunks, reduce_sum_notice.
  vector<string> reduce_sum_fallbacks_;
  vector<int64_t> reduce_sum_chunks_;
  string reduce_sum_notice_;
  // user_call's formal_exprs for the next function_body.
  std::map<string, Expr> pending_formal_exprs_;
  // The constrained parameters in read order (log_prob's results).
  vector<Val> param_vals_;
  // The sum of the Jacobian terms so far, in read order (CmdStan's lp__).
  optional<Val> jac_sum_;
  // LowerResult::jacobian_terms.
  bool jacobian_terms_ = false;
  // LowerResult::used_rng.
  bool used_rng_ = false;
  // write_array's columns in emission order.
  vector<Val> columns_;
  vector<WriteColumn> column_info_;

  // Whether `e`'s propto normalization is active in the current frame.
  // Refuses when `opts.refuse_propto` is set (compile-time evaluation without
  // autodiff types).
  bool propto_active(const Expr& e) const {
    const bool on = e.fn_propto && frames_.back().propto;
    if (on && opts.refuse_propto)
      refuse_cat(e.name,
                 ": the terms propto drops depend on autodiff types that "
                 "compile-time evaluation does not know");
    return on;
  }
  bool in_prepare_data_ = false;
  const std::set<string>* prepare_input_names_ = nullptr;
  WaRng* prepare_rng_ = nullptr;
  vector<CsrTriple>* csr_memo_ = nullptr;
  size_t csr_memo_cursor_ = 0;
  vector<long>* int_memo_ = nullptr;
  size_t int_memo_cursor_ = 0;
  std::function<bool(const Expr&, long*)> fallback_int_;
  bool bind_read_data_value(const string& name, const string& key,
                            const DataMap::Entry& entry, Val* v, bool strict);
  void prepare_read_data(const Stmt& s);

  // --- transform_inits programs (lower_mir_transform_inits)
  struct DeferredInitSlice {
    TransformInitsParam p;
    const TransformInitsParam* whole = nullptr;
    const mir::Transform* transform = nullptr;
    vector<int64_t> indices;
    ValueId fallback_slice;
    int64_t batches = 0;
    int64_t inner_con = 0;
    int64_t inner_free = 0;
  };
  struct DeferredInit {
    size_t scope_level = 0;
    Val shape;
    vector<DeferredInitSlice> slices;
    bool materializing = false;
  };
  bool in_transform_inits_ = false;
  bool init_partial_ = false;
  int64_t init_total_supplied_ = 0;
  int64_t init_total_free_ = 0;
  int64_t init_free_cursor_ = 0;
  ValueId init_supplied_in_;
  ValueId init_fallback_in_;
  std::map<string, const TransformInitsParam*> init_params_by_name_;
  std::map<string, const TransformInitsParam*> init_params_by_key_;
  std::map<string, DeferredInit> deferred_inits_;
  std::map<string, Val> extern_int_arrays_;
  const Val* lookup_extern_int_array(const Expr& e, Binding* b);
  std::map<pair<RegionId, string>, Val> deferred_region_cache_;
  vector<pair<ValueId, int64_t>> init_outputs_;
  std::function<int64_t(mir::Transform::Kind, const vector<int64_t>&)>
      init_free_leaf_size_;

  auto init_leaf_metrics(const TransformInitsParam& p,
                         mir::Transform::Kind kind) const {
    vector<int64_t> leaf_dims(p.dims.end() - p.leaf_rank, p.dims.end());
    int64_t inner_con = 1;
    for (int64_t d : leaf_dims) inner_con *= d;
    const int64_t inner_free = init_free_leaf_size_(kind, leaf_dims);
    const int64_t batches = inner_con == 0 ? 0 : p.constrained_len / inner_con;
    return std::tuple{std::move(leaf_dims), inner_con, inner_free, batches};
  }
  std::shared_ptr<InitTransformSpec> make_init_spec(
      mir::Transform::Kind kind, vector<int64_t> leaf_dims, int64_t batches,
      int64_t inner_con, int64_t inner_free, const string& name) const {
    auto spec = std::make_shared<InitTransformSpec>();
    spec->kind = kind;
    spec->leaf_dims = std::move(leaf_dims);
    spec->batches = batches;
    spec->inner_con = inner_con;
    spec->inner_free = inner_free;
    spec->name = name;
    return spec;
  }
  ValueId bounded_mat_idx_off(const Val& base, const Val& rv, const Val& cv,
                              const char* rlbl, const char* clbl) {
    const ValueId ri = materialize(rv), ci = materialize(cv);
    const ValueId c_ri = check_idx_1_to(b_, ri, active_rows(base), rlbl);
    const ValueId c_ci = check_idx_1_to(b_, ci, active_cols(base), clbl);
    return bounded_mat_offset(b_, c_ri, c_ci, base.cap_rows());
  }
  std::shared_ptr<RuntimeIntDensity> make_rt_density_call(
      const Expr& e, const DensitySpec& spec) const {
    auto call = std::make_shared<RuntimeIntDensity>();
    call->spec = &spec;
    call->name = e.name;
    call->propto = propto_active(e);
    return call;
  }
  void init_read_data(const Stmt& s);
  void validate_size_min(const Stmt& s, int min_val, const char* bad_msg,
                         const char* int_msg, const char* head_prefix);
  template <typename Fn>
  bool guard_flags(bool stop_if_rt, const Fn& rest) {
    const FlagState state = flags();
    if (state == FlagState::Set) return true;
    if (state == FlagState::Runtime) {
      if (!stop_if_rt)
        runtime_if(
            flags_clear(),
            [&] {
              clear_flags();
              rest();
            },
            [&] { set_only_flag(); });
      return true;
    }
    return false;
  }
  void init_write_param(const Stmt& s);
  void init_deferred_entry(const string& name, size_t level, const Val& shape);
  optional<Val> eval_function_with_vjp(const mir::FunDef& f,
                                       const vector<Val>& args,
                                       const vector<bool>& vars, bool propto,
                                       const optional<mir::FunDef>& check_only,
                                       bool* used_custom = nullptr);
  Val materialize_deferred_init(const string& name);
  bool at_top_region() const {
    return b_.current_region() == m_.functions[fn_].body;
  }
  vector<Val> eval_args_checked_bounded(const Expr& e, bool* any_bounded) {
    vector<Val> args;
    args.reserve(e.args.size());
    *any_bounded = false;
    for (const Expr& a : e.args) {
      Val v = expr(a);
      if (v.is_bounded()) *any_bounded = true;
      args.push_back(std::move(v));
    }
    return args;
  }
  void check_unbounded(const string& name, const Val& v) const {
    if (v.is_bounded())
      refuse_cat(name, ": bounded container is not supported");
  }
  vector<Val> eval_real_args(const Expr& e) {
    vector<Val> out;
    out.reserve(e.args.size());
    for (const Expr& a : e.args) {
      Val v = to_real(expr(a));
      check_unbounded(e.name, v);
      out.push_back(std::move(v));
    }
    return out;
  }
  void pack_ins_lens(const vector<Val>& args, vector<ValueId>& ins,
                     vector<int64_t>& lens, bool check_nonempty = false,
                     const string& err_name = {}, bool allow_bounded = false) {
    for (const Val& a : args) {
      const int64_t n = allow_bounded ? a.cap_len() : a.static_len();
      if (check_nonempty && !a.scalar() && n == 0)
        refuse_cat("a bound of ", err_name, " evaluated to nothing");
      ins.push_back(materialize(a));
      lens.push_back(a.scalar() ? 1 : n);
    }
  }
  const mir::FunDef& lookup_callback_fn(const Expr& e, const char* op,
                                        const char* role) const {
    if (!funs_) refuse_cat(op, " without function bodies");
    const auto found = funs_->find(mir::function_key(e.args[0]));
    if (found == funs_->end())
      refuse_cat(op, ": unknown ", role, " function ", e.args[0].name);
    return *found->second;
  }
  static pair<int64_t, int64_t> val_extents(const Val& v) {
    if (v.kind == ViewKind::Matrix) return {v.static_rows(), v.static_cols()};
    if (v.kind == ViewKind::RowVector) return {1, v.static_len()};
    return {v.static_len(), 1};
  }
  static vector<int64_t> dims_of_val(const Val& v) {
    return dims_of_val_free(v);
  }
  Val fill_bounded_mat_2d(int64_t max_r, int64_t max_c, ValueId rt_r,
                          ValueId rt_c, bool is_int,
                          FunctionRef<ValueId(ValueId, ValueId)> val_at) {
    Val out =
        bounded_zero_container(ViewKind::Matrix, ViewKind::Flat, max_r, max_c,
                               max_r * max_c, {}, is_int, rt_r, rt_c);
    if (max_r * max_c == 0) return out;
    const ValueId ld = i32_k(b_, max_r);
    out.v = bounded_mat_2d_loop(
        b_, out.v, rt_r, rt_c, [&](ValueId i, ValueId j, ValueId inner_c) {
          return b_.insert(inner_c, {mat_offset_2d(b_, i, j, ld)},
                           val_at(i, j));
        });
    return out;
  }
  void reject_bounded_shape_mismatch(const Val& a, const Val& b, bool is_mat,
                                     string msg) {
    const ValueId ar = active_rows(a), br = active_rows(b);
    const ValueId mismatch =
        is_mat ? b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Ne, ar, br),
                           b_.cmp(CmpOp::Ne, active_cols(a), active_cols(b)))
               : b_.cmp(CmpOp::Ne, ar, br);
    reject_if_args(b_, mismatch, MessageError::InvalidArgument,
                   {std::move(msg)});
  }
  uint8_t var_operand_pair_mask(const Expr& e) const {
    return (uint8_t)((var_operand(e.args[0]) ? 1 : 0) |
                     (var_operand(e.args[1]) ? 2 : 0));
  }
  template <typename Fn>
  auto try_map_fn(const string& name, bool wrap, Fn&& fn) -> decltype(fn()) {
    try {
      return fn();
    } catch (const std::invalid_argument& error) {
      if (wrap) refuse(builtin_error_message(name, error));
      refuse_fn(name, error.what());
    }
  }
  Val assign_bounded_whole(const Val& base, const Val& rhs,
                           const string& label) {
    const bool is_mat = base.kind == ViewKind::Matrix;
    reject_bounded_shape_mismatch(base, rhs, is_mat,
                                  "assign: " + label + " size mismatch");
    const ValueId dr = active_rows(base), dc = active_cols(base);
    Val out = is_mat ? make_bounded_matrix(rhs, c0(), c0(), dr, dc,
                                           base.cap_rows(), base.cap_cols())
                     : make_bounded_1d(rhs, c0(), dr, base.cap_len(), base.kind,
                                       base.is_int);
    // Preserve static extents: the shape check above guarantees rhs matches
    // base's fixed dimensions, so do not mark them dynamic on the target.
    if (!base.rt_rows().valid()) out.set_rt_rows(ValueId{});
    if (!base.rt_cols().valid()) out.set_rt_cols(ValueId{});
    return out;
  }

  Module& m_;
  Builder b_;
  const FunMap* funs_;
  vector<LiveIn> ins_;
  // An expression island's value, for its view.
  Val expr_view_;
  uint32_t fn_ = kNone;
  ScopeLog scope_log_;
  Scopes scopes_;
  vector<Frame> frames_;
  // A point in scope_log_ that undo_scopes returns scopes_ to.
  struct ScopeMark {
    size_t entries = 0, depth = 0;
  };
  ScopeMark mark_scopes() {
    scope_log_.depths.push_back(scopes_.size());
    scope_log_.seen.clear();
    return ScopeMark{scope_log_.entries.size(), scopes_.size()};
  }
  // Returns scopes_ to `at`, which stays open. With keep_outer, the caller
  // values that bind_outer added since stay bound, and logged for the
  // marks outside this one.
  void undo_scopes(const ScopeMark& at, bool keep_outer);
  void release_scopes() {
    scope_log_.depths.pop_back();
    if (scope_log_.depths.empty()) {
      scope_log_.entries.clear();
      scope_log_.seen.clear();
    }
  }
  // Runtime Ifs being lowered.
  int runtime_ifs_ = 0;
  // The user functions whose bodies are being inlined, outermost first.
  // function_body pushes and pops it (ActiveUdfGuard), so its size is the
  // inlining depth, and a refusal that a try_int catches cannot leave it
  // deeper. A FunDef's address names one overload: funs_ and the callback
  // entry points hold them for the whole lowering.
  vector<const mir::FunDef*> active_udfs_;
  // Inside a runtime/stdlib function: fatal_error() there is Stan Math's
  // std::invalid_argument, and the stdlib intrinsics are defined.
  void prune_propto_scalar(size_t start_op, const vector<Val>& args,
                           const vector<bool>& vars, Val* val) {
    if (!val || !val->scalar() || val->is_int) return;
    if (val->known) {
      if (!val->kv.empty() && std::isfinite(val->kv[0]))
        *val = known_scalar(0.0, false);
    } else if (val->v.valid()) {
      vector<pair<ValueId, uint32_t>> seed_deps;
      uint32_t active_mask = 0u;
      for (size_t k = 0; k < args.size() && k < 32; ++k) {
        if (args[k].v.valid()) seed_deps.push_back({args[k].v, 1u << k});
        if (vars[k]) active_mask |= 1u << k;
      }
      const ValueId pruned =
          prune_additive_terms(m_, b_, start_op, val->v, seed_deps, active_mask,
                               AdditivePruneMode::DropIfDisjoint);
      if (!pruned.valid())
        *val = known_scalar(0.0, false);
      else
        val->v = pruned;
    }
  }
  int stdlib_depth_ = 0;
  // Whether one more inlined call would recurse past kInlineDepthMax or
  // need more stack than this thread has (nesting_limit: each level holds
  // tens of kilobytes until its body is lowered).
  bool inline_too_deep() const {
    const size_t functions = funs_ ? funs_->size() : 0;
    return active_udfs_.size() >=
               std::max(functions, (size_t)kInlineDepthMax) ||
           active_udfs_.size() >= nesting_limit();
  }
  // Refuses a call that would inline one level too deep. When a function
  // is on the stack more than once, the call is in a recursion, whichever
  // function the call itself names, and the message names the function
  // whose second frame is outermost (b, not a, in a -> b -> c -> b). Two
  // overloads of one name are different functions. Recursion that ends at
  // a known bound unrolls below the limit and never gets here.
  void check_inline_depth() const {
    if (!inline_too_deep()) return;
    std::set<const mir::FunDef*> seen;
    const mir::FunDef* recurring = nullptr;
    for (const mir::FunDef* g : active_udfs_)
      if (!seen.insert(g).second) {
        recurring = g;
        break;
      }
    if (recurring)
      refuse_cat("recursive user-defined function '", recurring->name,
                 "' is not supported beyond inlining depth ",
                 to_string(active_udfs_.size()), " (recursion too deep)");
    refuse("function inlining too deep (recursion too deep)");
  }

  // A rolled loop of a whole model whose body refuses is unrolled where it
  // stands: for_stmt returns the module and this lowerer to their state
  // before the loop and unrolls it, as lower_model would after lowering
  // the whole model again with the loop in unroll_loops_. Only state that
  // the loop's lowering can change is kept. The module grows only by
  // appends (Builder::Mark); value_sets_ is restored from value_set_log_,
  // and data_names_, data_at_ and data_scalars_ lose the values made since.
  struct LoopSnapshot {
    Builder::Mark module;
    ScopeMark scopes;
    vector<Frame> frames;
    vector<Val> results;
    vector<string> assigned_outer;
    std::map<ScopedName, ZeroDecl> zero_decls;
    std::set<ScopedName> adopted;
    std::map<string, int> decl_count;
    std::map<string, Expr> pending_formal_exprs;
    optional<Val> jac_sum;
    Val expr_view;
    string reduce_sum_notice;
    ValueId params_in;
    size_t rejects = 0, extent_versions = 0, value_set_log = 0;
    size_t reduce_sum_fallbacks = 0, reduce_sum_chunks = 0, param_vals = 0;
    size_t columns = 0, column_info = 0, ins = 0, rolled = 0;
    size_t grad_values = 0, grad_partials = 0, grad_bodies = 0;
    RegionId reject_region;
    bool track_target = false, prebinding = false;
    // Lowerer loop/statement/versioning logs and deferred/Jacobian state.
    size_t int_loops = 0, seen_stmts = 0;
    size_t versioned_stmts = 0, versioned_lists = 0, origin_log = 0;
    string last_deferred;
    bool jacobian_terms = false;
    bool used_rng = false;
    size_t csr_memo_cursor = 0;
    size_t int_memo_cursor = 0;
    int64_t init_free_cursor = 0;
    size_t init_outputs = 0;
    std::map<string, DeferredInit> deferred_inits;
    std::map<pair<RegionId, string>, Val> deferred_region_cache;
  };
  void sync_snapshot(LoopSnapshot& at, bool restore);
  LoopSnapshot take_snapshot();
  void restore_snapshot(const LoopSnapshot& at);
  struct OpenSnapshot {
    Lowerer& L;
    std::unique_ptr<LoopSnapshot> at;
    ~OpenSnapshot() {
      if (!at) return;
      L.release_scopes();
      if (--L.open_snapshots_ == 0) L.value_set_log_.clear();
    }
  };
  // LoopSnapshots taken and not yet released.
  int open_snapshots_ = 0;
  // The loops that stayed rolled, in order: a loop that refuses after
  // another lowering of it stayed rolled goes back to lower_model, which
  // unrolls every lowering of it.
  vector<const Stmt*> rolled_;
  // try_int calls that catch a refusal: one inside them must reach them.
  int refusal_catchers_ = 0;
};

// ---------------------------------------------------------------------------
// Names

Binding* Lowerer::find_local(const string& name, size_t* level,
                             bool mark_read) {
  for (size_t k = scopes_.size(); k-- > frame().scope_base;) {
    auto it = scopes_[k].find(name);
    if (it != scopes_[k].end()) {
      if (level) *level = k;
      if (mark_read && !zero_decls_.empty()) {
        auto zd = zero_decls_.find({k, name});
        if (zd != zero_decls_.end() && zd->second.frame_depth == frames_.size())
          zd->second.read = true;
      }
      return &it->second;
    }
  }
  return nullptr;
}

Binding* Lowerer::lookup(const string& name) {
  if (name == kTargetDelta) {
    auto it = scopes_.front().find(name);
    return it == scopes_.front().end() ? nullptr : &it->second;
  }
  if (Binding* b = find_local(name)) return b;
  if (frames_.size() == 1) return extern_binding(name);
  return nullptr;
}

// A caller's data name, bound when the program first reads it.
Binding* Lowerer::extern_binding(const string& name, bool /*read*/) {
  if (name.empty() || (name[0] == '\x01' && name != kTargetPrefix &&
                       name.rfind(kEmptyStatusPrefix, 0) != 0))
    return nullptr;
  return data_binding(name);
}

Binding* Lowerer::data_binding(const string& name) {
  if (!opts.bind_data) return nullptr;
  OuterValue ov;
  vector<double> values;
  if (!opts.bind_data(name, &ov, &values)) return nullptr;
  Val v = val_of(ov);
  // During prebinding with extern_ints, skip integer data arrays that have no
  // container view or mismatched shape so extern_ints-only reads stay clean;
  // valid container int arrays prebind at the top of the entry region before
  // any speculative LoopSnapshot (and line 4982 still forwards integer reads
  // to extern_ints).
  if (prebinding_ && ov.is_int && opts.extern_ints &&
      ((v.kind == ViewKind::Flat && v.static_len() != 1) ||
       (int64_t)values.size() != (v.scalar() ? 1 : v.static_len())))
    return nullptr;
  if (v.kind == ViewKind::Flat && v.static_len() != 1)
    refuse_cat("data ", name, " has no container view");
  if ((int64_t)values.size() != (v.scalar() ? 1 : v.static_len()))
    refuse_cat("data ", name, " does not match its view");
  if (values.empty()) {
    v.known = true;
  } else if (v.scalar() || (v.is_int && !opts.extern_ints) || opts.fold_reals) {
    // Data never changes: a scalar (or any data when fold_reals is set, or
    // integer arrays when extern_ints is absent) folds.
    v.known = true;
    v.kv = values;
  } else {
    if (!at_top_region())
      refuse_cat("data ", name, " first read under control flow");
    const int64_t at = (int64_t)m_.data_pool.size();
    m_.data_pool.insert(m_.data_pool.end(), values.begin(), values.end());
    v.v = b_.data(Type::vec((int32_t)v.static_len()), at);
    set_data_binding(v.v.v, name, at);
  }
  bind_outer(name, v, false);
  return &scopes_.front()[name];
}

Lowerer::FlagState Lowerer::flags() {
  FlagState state = FlagState::Clear;
  for (const string* name : {&kBreak, &kContinue, &kReturn}) {
    const Binding* b = find_local(*name);
    if (!b) continue;
    if (b->val.known) {
      if (b->val.kv[0] != 0.0) return FlagState::Set;
    } else {
      state = FlagState::Runtime;
    }
  }
  return state;
}

// I1: no flag of the current frame is set.
ValueId Lowerer::flags_clear() {
  ValueId all;
  for (const string* name : {&kBreak, &kContinue, &kReturn}) {
    const Binding* b = find_local(*name);
    if (!b || b->val.known) continue;
    const ValueId clear = b_.cmp(CmpOp::Eq, b->val.v, c0());
    all = all.valid() ? b_.binary(BinaryOp::And, all, clear) : clear;
  }
  return all;
}

void Lowerer::clear_flags() {
  for (const string* name : {&kBreak, &kContinue, &kReturn})
    if (Binding* b = find_local(*name))
      if (!b->val.known) b->val = known_scalar(0, true);
}

// Where flags_clear() is false and only one flag is not known to be clear,
// that flag is set: it holds 0 or 1. Code after a return that every path
// reaches then folds away.
void Lowerer::set_only_flag() {
  Binding* only = nullptr;
  for (const string* name : {&kBreak, &kContinue, &kReturn}) {
    Binding* b = find_local(*name);
    if (!b || (b->val.known && b->val.kv[0] == 0.0)) continue;
    if (only) return;
    only = b;
  }
  if (only) only->val = known_scalar(1, true);
}

void Lowerer::set_flag(const string& name, int value) {
  Binding* b = find_local(name);
  if (!b)
    refuse(name == kReturn ? "return outside a function"
                           : "break or continue outside a loop");
  b->val = known_scalar(value, true);
}

// ---------------------------------------------------------------------------
// Values

ValueId Lowerer::materialize(const Val& x) {
  if (!x.known) {
    if (!x.v.valid()) refuse("internal: a value has no definition");
    return x.v;
  }
  if (x.scalar())
    return x.is_int ? b_.constant_i32((int32_t)x.kv.at(0))
                    : b_.constant(x.kv.at(0));
  // A container stays rank 1 even with one element.
  const uint32_t at = b_.pool_offset(x.kv);
  Type t = Type::vec((int32_t)x.kv.size());
  t.flags = kData;
  return b_.emit1(OpKind::Const, 0, {}, t, at);
}

Val Lowerer::to_real(Val x) {
  if (!x.is_int) return x;
  if (x.is_dyn()) return dyn_convert_elem(x, false);
  x.is_int = false;
  if (x.scalar() && !x.known) x.v = to_f64(b_, x.v);
  return x;
}

ValueId Lowerer::as_real(const Val& x) { return materialize(to_real(x)); }

ValueId Lowerer::as_i1(const Val& x) {
  if (!x.scalar()) refuse("a condition must be a scalar");
  const ValueId v = materialize(x);
  // A comparison's integer (compare: ToI32 of the I1) defined in this region
  // is its I1: x != 0 is the comparison itself. Scan backward in the current
  // region so intervening ops (such as lowering the RHS of &&/||) never depend
  // on compiler argument-evaluation order.
  if (x.is_int) {
    const auto& ops = m_.region(b_.current_region()).ops;
    const size_t limit = ops.size() > 64 ? ops.size() - 64 : 0;
    for (size_t k = ops.size(); k-- > limit;) {
      const Op def = m_.op(ops[k]);
      if (def.n_out == 1 && m_.out(def, 0) == v) {
        if (def.kind == OpKind::Cast && (CastOp)def.sub == CastOp::ToI32 &&
            m_.type(m_.in(def, 0)).elem == Elem::I1 &&
            m_.type(m_.in(def, 0)).size() == 1)
          return m_.in(def, 0);
        break;
      }
    }
  }
  const ValueId zero = x.is_int ? c0() : b_.constant(0.0);
  return b_.cmp(CmpOp::Ne, v, zero);
}

// ---------------------------------------------------------------------------
// Structured control flow

namespace {
struct RuntimeIfGuard {
  int& depth;
  explicit RuntimeIfGuard(int& d) : depth(d) { ++depth; }
  ~RuntimeIfGuard() { --depth; }
};

struct ActiveUdfGuard {
  vector<const mir::FunDef*>& stack;
  ActiveUdfGuard(vector<const mir::FunDef*>& s, const mir::FunDef& f)
      : stack(s) {
    stack.push_back(&f);
  }
  ~ActiveUdfGuard() { stack.pop_back(); }
};
}  // namespace

void Lowerer::undo_scopes(const ScopeMark& at, bool keep_outer) {
  if (scopes_.size() > at.depth) {
    scopes_.erase(scopes_.begin() + (std::ptrdiff_t)at.depth, scopes_.end());
    trim_scope_decls(scopes_.size());
  }
  vector<ScopeLog::Entry>& log = scope_log_.entries;
  vector<ScopeLog::Entry> kept;
  for (size_t k = log.size(); k-- > at.entries;) {
    ScopeLog::Entry& entry = log[k];
    if (keep_outer && entry.outer) {
      kept.push_back(std::move(entry));
      continue;
    }
    if (entry.level < scopes_.size())
      scopes_[entry.level].restore(entry.name, std::move(entry.old));
  }
  log.resize(at.entries);
  // In their order, for the marks outside this one.
  log.insert(log.end(), std::make_move_iterator(kept.rbegin()),
             std::make_move_iterator(kept.rend()));
  scope_log_.seen.clear();
}

// Both branches compile against the same environment; every name of an
// enclosing scope whose binding a branch changes becomes an output of the
// If. A function result that only one branch defines takes a NaN (or
// INT_MIN) placeholder on the other: the return flag that the same branch
// sets keeps it from being read. scope_log_ records the names that each
// branch changes, and returns the scopes to their state before the If.
void Lowerer::runtime_if(ValueId c, FunctionRef<void()> then_branch,
                         FunctionRef<void()> else_branch) {
  const RegionId parent = b_.current_region();
  const auto [rt, re] = begin_if_regions(b_);
  RuntimeIfGuard in_if(runtime_ifs_);
  struct Release {
    Lowerer& L;
    ~Release() { L.release_scopes(); }
  };
  const ScopeMark at = mark_scopes();
  Release release{*this};
  // The binding that a branch leaves for each name it changed, or none
  // where it erased the name.
  using Key = pair<size_t, string>;
  using Changes = std::map<Key, optional<Binding>>;
  const auto changes = [&] {
    Changes out;
    for (size_t k = at.entries; k < scope_log_.entries.size(); ++k) {
      const ScopeLog::Entry& entry = scope_log_.entries[k];
      if (entry.outer || entry.level >= at.depth) continue;
      const Scope& scope = scopes_[entry.level];
      const auto it = scope.find(entry.name);
      out.emplace(Key{entry.level, entry.name},
                  it == scope.end() ? nullopt : optional<Binding>(it->second));
    }
    return out;
  };
  b_.set_region(rt);
  push_scope();
  then_branch();
  pop_scope();
  const Changes env1 = changes();
  undo_scopes(at, true);
  b_.set_region(re);
  push_scope();
  else_branch();
  pop_scope();
  const Changes env2 = changes();
  undo_scopes(at, true);

  struct Merge {
    size_t scope;
    string name;
    Val a, b;
    bool merge_rt_r = false;
    bool merge_rt_c = false;
  };
  vector<Merge> merges, known_merges;
  // The names either branch changed, by scope and then name: the order in
  // which the If yields them.
  std::set<Key> changed;
  for (const auto& entry : env1) changed.insert(entry.first);
  for (const auto& entry : env2) changed.insert(entry.first);
  const auto branch_binding = [](const Changes& env,
                                 const Key& key) -> const Binding* {
    const auto it = env.find(key);
    return it == env.end() || !it->second ? nullptr : &*it->second;
  };
  auto next = changed.begin();
  for (size_t si = 0; si < at.depth; ++si) {
    const Scope& scope0 = scopes_[si];
    for (; next != changed.end() && next->first == si; ++next) {
      const auto found = scope0.find(next->second);
      if (found == scope0.end()) continue;
      const Binding* b1 = branch_binding(env1, *next);
      const Binding* b2 = branch_binding(env2, *next);
      const Val& v0 = found->second.val;
      const Val& v1 = b1 ? b1->val : v0;
      const Val& v2 = b2 ? b2->val : v0;
      if (same_value(v1, v0) && same_value(v2, v0)) continue;
      if (v1.known && v2.known && same_value(v1, v2) &&
          v1.is_int == v2.is_int && same_shape(v1, v2)) {
        // Both branches leave the same known value: no yield.
        known_merges.push_back(Merge{si, next->second, v1, v2});
        continue;
      }
      const bool mr = v1.rt_rows().valid() || v2.rt_rows().valid();
      const bool mc = v1.rt_cols().valid() || v2.rt_cols().valid();
      merges.push_back(Merge{si, next->second, v1, v2, mr, mc});
    }
    if (si < frame().scope_base) continue;
    const size_t n_results = std::max<size_t>(1, frame().result_views.size());
    for (size_t k = 0; k < n_results; ++k) {
      const string key = result_key(k);
      const Binding* r1 = branch_binding(env1, Key{si, key});
      const Binding* r2 = branch_binding(env2, Key{si, key});
      if (!scope0.count(key) && (r1 || r2)) {
        const Val v1 = r1 ? r1->val : filler(r2->val);
        const Val v2 = r2 ? r2->val : filler(r1->val);
        const bool mr = v1.rt_rows().valid() || v2.rt_rows().valid();
        const bool mc = v1.rt_cols().valid() || v2.rt_cols().valid();
        merges.push_back(Merge{si, key, v1, v2, mr, mc});
      }
    }
  }
  vector<RegionPackSpec> specs;
  specs.reserve(merges.size());
  for (const Merge& mg : merges) specs.push_back(make_region_pack(mg.a, mg.b));
  const auto pack_yield = [&](bool first) {
    vector<ValueId> y;
    for (size_t k = 0; k < merges.size(); ++k) {
      const Merge& mg = merges[k];
      if (first &&
          (!merge_shape_compatible(mg.a, mg.b) || mg.a.is_int != mg.b.is_int))
        refuse_cat("the branches leave ", mg.name, " with different types");
      append_region_pack_vals(*this, specs[k], first ? mg.a : mg.b, &y);
    }
    b_.emit(OpKind::Yield, 0, y, {});
    return y;
  };
  const size_t n_vals = merges.size();
  b_.set_region(rt);
  const vector<ValueId> y1 = pack_yield(true);
  b_.set_region(re);
  const vector<ValueId> y2 = pack_yield(false);
  b_.set_region(parent);
  vector<ValueId> outs;
  for (size_t k = 0; k < y1.size(); ++k)
    outs.push_back(b_.new_value(merge_if_type(m_, y1[k], y2[k])));
  b_.emit(OpKind::If, 0, {c}, outs, 0, 0, 0, 2, rt);
  size_t cursor = 0;
  for (size_t k = 0; k < n_vals; ++k) {
    Val v = unpack_region_pack_val(specs[k], outs, &cursor);
    if (is_int_scalar(v)) v = union_int_bounds(v, merges[k].a, merges[k].b);
    Scope& scope = scopes_[merges[k].scope];
    auto it = scope.find(merges[k].name);
    if (it != scope.end())
      it->second.val = v;
    else
      scope[merges[k].name] = Binding{v, false};
  }
  for (const Merge& mg : known_merges) scopes_[mg.scope][mg.name].val = mg.a;
}

// An expression whose two arms must not both run (?:, && and ||).
Val Lowerer::value_if(ValueId c, FunctionRef<Val()> then_value,
                      FunctionRef<Val()> else_value) {
  const RegionId parent = b_.current_region();
  const auto [rt, re] = begin_if_regions(b_);
  // Arms may lower a rolled loop (e.g. inside an inlined UDF call) or _lp
  // update that rebinds kTargetDelta. Snapshot/restore it across the two arms
  // and yield it from the If whenever either arm updates it so a branch-local
  // ValueId never escapes into enclosing scopes.
  const auto read_td = [&]() -> Val {
    const Scope& root = scopes_.front();
    const auto it = root.find(kTargetDelta);
    return it == root.end() ? Val{} : it->second.val;
  };
  const bool td_active = track_target_ && scopes_.front().count(kTargetDelta);
  const Val td_pre = td_active ? read_td() : Val{};
  b_.set_region(rt);
  const size_t rejects = rejects_;
  Val a = then_value();
  const Val td_then = td_active ? read_td() : Val{};
  if (td_active && !same_value(td_then, td_pre))
    scopes_.front()[kTargetDelta].val = td_pre;
  const bool a_has_r = a.rt_rows().valid();
  const bool a_has_c = a.rt_cols().valid();
  vector<ValueId> y1;
  y1.push_back(materialize(a));
  if (a_has_r) y1.push_back(active_rows(a));
  if (a_has_c) y1.push_back(active_cols(a));
  b_.emit(OpKind::Yield, 0, y1, {});
  const bool then_rejects = rejects_ != rejects;
  // The arm's own region holds the error, so the arm always throws.
  const bool then_always = then_rejects && reject_region_ == rt;
  const string then_error = last_deferred_;
  const size_t else_rejects = rejects_;
  b_.set_region(re);
  Val e = else_value();
  const Val td_else = td_active ? read_td() : Val{};
  if (td_active && !same_value(td_else, td_pre))
    scopes_.front()[kTargetDelta].val = td_pre;
  const bool else_always = rejects_ != else_rejects && reject_region_ == re;
  bool re_emit_rt = false;
  // An arm that always throws yields nothing that a run reads, so it takes
  // the other arm's shape (a structured transform's refused size gives an
  // empty placeholder): the program then rejects only when that arm runs.
  if ((!merge_shape_compatible(a, e) || a.is_int != e.is_int) &&
      then_always != else_always) {
    if (then_always) {
      a = filler(e);
      re_emit_rt = true;
    } else {
      e = filler(a);
    }
  }
  if (!merge_shape_compatible(a, e) || a.is_int != e.is_int) {
    // An arm whose own error (such as add's size check) gave it the wrong
    // view: name that error, which Stan throws when the arm runs.
    if (then_rejects && !then_error.empty()) refuse(then_error);
    if (rejects_ != rejects && !last_deferred_.empty()) refuse(last_deferred_);
    refuse("conditional arms of different logical views");
  }
  const bool carry_td = td_active && (!same_value(td_then, td_pre) ||
                                      !same_value(td_else, td_pre));
  const RegionPackSpec spec = make_region_pack(a, e);
  if (re_emit_rt || carry_td || spec.carry_dyn != a.is_dyn() ||
      spec.carry_rt_rows != a_has_r || spec.carry_rt_cols != a_has_c) {
    b_.set_region(rt);
    m_.region(rt).ops.pop_back();  // the Yield
    y1.clear();
    append_region_pack_vals(*this, spec, a, &y1);
    if (carry_td) y1.push_back(materialize(td_then));
    b_.emit(OpKind::Yield, 0, y1, {});
    b_.set_region(re);
  }
  vector<ValueId> y2;
  append_region_pack_vals(*this, spec, e, &y2);
  if (carry_td) y2.push_back(materialize(td_else));
  b_.emit(OpKind::Yield, 0, y2, {});
  b_.set_region(parent);
  // Both arms give the same known value and do nothing else (`c && 0`):
  // the value is known, and the If, which nothing reads, is left out.
  if (a.known && e.known && a.is_int == e.is_int && same_value(a, e) &&
      !carry_td && !spec.carry_dyn && !spec.carry_rt_rows &&
      !spec.carry_rt_cols) {
    bool work = false;
    for (RegionId r : {rt, re})
      for (OpId oi : m_.region(r).ops)
        work = work || (m_.op(oi).kind != OpKind::Const &&
                        m_.op(oi).kind != OpKind::Yield);
    if (!work) {
      m_.region(rt).ops.clear();
      m_.region(re).ops.clear();
      return a;
    }
  }
  vector<ValueId> outs;
  outs.reserve(y1.size());
  for (size_t k = 0; k < y1.size(); ++k)
    outs.push_back(b_.new_value(merge_if_type(m_, y1[k], y2[k])));
  b_.emit(OpKind::If, 0, {c}, outs, 0, 0, 0, 2, rt);
  size_t cursor = 0;
  Val out = unpack_region_pack_val(spec, outs, &cursor);
  if (carry_td)
    scopes_.front()[kTargetDelta].val =
        with_value(known_scalar(0.0, false), outs[cursor++]);
  return out;
}

// A stdlib function's `c ? a : b` evaluates both arms and selects when
// neither arm can throw or have an effect: the stdlib writes each arm to be
// safe to evaluate (runtime/stdlib/README.md), as Stan Math's own code
// does, and a select keeps a density's terms straight-line, which a
// vectorized call needs. A model's ternary keeps its branch: the untaken
// arm's pullback may form 0 * inf.
Val Lowerer::stdlib_select(ValueId cond, const Val& r) {
  const RegionId parent = b_.current_region();
  vector<OpId>& ops = m_.region(parent).ops;
  if (r.known || !r.scalar() || ops.empty()) return r;
  const OpId at = ops.back();
  const Op op = m_.op(at);
  if (op.kind != OpKind::If || op.n_out != 1 || m_.out(op, 0) != r.v) return r;
  ValueId arm[2];
  for (int k = 0; k < 2; ++k) {
    const vector<OpId>& body = m_.region(op.region_id(k)).ops;
    for (size_t j = 0; j < body.size(); ++j) {
      const Op& x = m_.op(body[j]);
      if (j + 1 == body.size()) {
        if (x.kind != OpKind::Yield || x.n_in != 1) return r;
        arm[k] = m_.in(x, 0);
        continue;
      }
      const bool pure = x.kind == OpKind::Const || x.kind == OpKind::Unary ||
                        x.kind == OpKind::Binary || x.kind == OpKind::Ternary ||
                        x.kind == OpKind::Cmp || x.kind == OpKind::Select ||
                        x.kind == OpKind::Cast;
      if (!pure || x.n_regions != 0 || (x.flags & kMayThrow) != 0) return r;
    }
  }
  ops.pop_back();
  for (int k = 0; k < 2; ++k) {
    vector<OpId>& body = m_.region(op.region_id(k)).ops;
    ops.insert(ops.end(), body.begin(), body.end() - 1);
    body.clear();
  }
  Val out = r;
  out.v = b_.select(cond, arm[0], arm[1]);
  return out;
}

namespace {
void assigned_in(const Stmt& s, vector<string>* names,
                 std::set<string>* declared) {
  if (s.kind == Stmt::Decl) declared->insert(s.decl_id);
  if (s.kind == Stmt::For) declared->insert(s.loopvar);
  mir::for_each_assigned(s, [&](const string& name) {
    if (std::find(names->begin(), names->end(), name) == names->end())
      names->push_back(name);
  });
  for (const Stmt& child : s.body) assigned_in(child, names, declared);
}

bool contains(const Stmt& s, Stmt::Kind kind, bool into_loops) {
  if (s.kind == kind) return true;
  if (!into_loops && (s.kind == Stmt::For || s.kind == Stmt::While))
    return false;
  for (const Stmt& child : s.body)
    if (contains(child, kind, into_loops)) return true;
  return false;
}

bool contains(const vector<Stmt>& body, Stmt::Kind kind, bool into_loops) {
  for (const Stmt& s : body)
    if (contains(s, kind, into_loops)) return true;
  return false;
}

// The number of statements and expression nodes in `s`.
int64_t mir_nodes(const Expr& e) {
  int64_t n = 1;
  for (const Expr& a : e.args) n += mir_nodes(a);
  return n;
}

// The expressions that statement `s` itself evaluates, not its children's.
template <class F>
void each_expr(const Stmt& s, F f) {
  f(s.init);
  for (const Expr& e : s.lhs_idx) f(e);
  f(s.rhs);
  f(s.target);
  for (const Expr& e : s.fn_args) f(e);
  for (const Expr& e : s.read_dims) f(e);
  f(s.cond);
  f(s.lower);
  f(s.upper);
}

int64_t mir_nodes(const Stmt& s) {
  int64_t n = 1;
  each_expr(s, [&](const Expr& e) { n += mir_nodes(e); });
  for (const Stmt& child : s.body) n += mir_nodes(child);
  return n;
}

// Whether a trip of loop `s` may read what an earlier trip wrote: the body
// reads a variable declared outside it, which the body also assigns, before
// a statement at its top level has assigned all of it. An indexed
// assignment `x[i] = v` writes part of x and reads none of it; once a
// statement at the top level has written x[t], with t the loop variable,
// the trip's reads of x[t] read its own value.
bool carries_state(const Stmt& s) {
  vector<string> names;
  std::set<string> declared;
  for (const Stmt& st : s.body) assigned_in(st, &names, &declared);
  vector<string> unwritten;
  for (const string& name : names)
    if (!declared.count(name)) unwritten.push_back(name);
  if (unwritten.empty()) return false;
  std::set<string> own;  // x whose x[t] this trip wrote
  const auto at_trip = [&](const Expr* first, const Expr* last) {
    return last - first == 1 && first->kind == Expr::IndexSingle &&
           first->args.size() == 1 && first->args[0].kind == Expr::Var &&
           first->args[0].name == s.loopvar;
  };
  auto reads = [&](auto&& self, const Expr& e) -> bool {
    if (e.kind == Expr::Indexed && !e.args.empty() &&
        e.args[0].kind == Expr::Var && own.count(e.args[0].name) &&
        at_trip(e.args.data() + 1, e.args.data() + e.args.size()))
      return false;
    if (e.kind == Expr::Var && std::find(unwritten.begin(), unwritten.end(),
                                         e.name) != unwritten.end())
      return true;
    for (const Expr& a : e.args)
      if (self(self, a)) return true;
    return false;
  };
  bool carried = false;
  auto visit = [&](auto&& self, const Stmt& st, bool top) -> void {
    if (carried) return;
    each_expr(st, [&](const Expr& e) { carried = carried || reads(reads, e); });
    if (carried) return;
    for (const Stmt& child : st.body) self(self, child, false);
    if (!top || st.kind != Stmt::Assignment) return;
    if (st.lhs_idx.empty())
      unwritten.erase(std::remove(unwritten.begin(), unwritten.end(), st.lhs),
                      unwritten.end());
    else if (at_trip(st.lhs_idx.data(), st.lhs_idx.data() + st.lhs_idx.size()))
      own.insert(st.lhs);
  };
  for (const Stmt& st : s.body) {
    // A block at the top level runs in full on every trip.
    if (st.kind == Stmt::Block || st.kind == Stmt::SList) {
      for (const Stmt& inner : st.body) visit(visit, inner, true);
    } else {
      visit(visit, st, true);
    }
  }
  return carried;
}

// A data-only integer condition that cannot throw or have an effect:
// names, integer literals, comparisons and logical operators.
bool plain_int_condition(const Expr& e) {
  if (!e.data_only || e.unsized.leaf != UnsizedLeaf::Int ||
      e.unsized.depth != 0)
    return false;
  switch (e.kind) {
    case Expr::Var:
      return !e.fn_type;
    case Expr::LitInt:
      return true;
    case Expr::EAnd:
    case Expr::EOr:
      break;
    case Expr::FunApp:
      if (e.fn_lib != Expr::Lib::StanLib ||
          (e.name != "Equals__" && e.name != "NEquals__" &&
           e.name != "Less__" && e.name != "Leq__" && e.name != "Greater__" &&
           e.name != "Geq__" && e.name != "PNot__"))
        return false;
      break;
    default:
      return false;
  }
  for (const Expr& a : e.args)
    if (!plain_int_condition(a)) return false;
  return true;
}

// A scalar expression that cannot throw or have an effect, so that `a || b`
// and `a && b` may evaluate b whatever a is: names, literals, constants such
// as negative_infinity(), comparisons, logical operators, is_inf, is_nan,
// abs, and real +, - and *.
bool total_scalar(const Expr& e) {
  if (e.unsized.depth != 0) return false;
  switch (e.kind) {
    case Expr::Var:
      return !e.fn_type;
    case Expr::LitInt:
    case Expr::LitReal:
      return true;
    case Expr::EAnd:
    case Expr::EOr:
      break;
    case Expr::FunApp: {
      if (e.fn_lib != Expr::Lib::StanLib) return false;
      static const std::set<string> total = {
          "Equals__", "NEquals__", "Less__", "Leq__", "Greater__", "Geq__",
          "PNot__",   "is_inf",    "is_nan", "abs",   "fabs"};
      static const std::set<string> constants = {"positive_infinity",
                                                 "negative_infinity",
                                                 "not_a_number",
                                                 "machine_precision",
                                                 "pi",
                                                 "e",
                                                 "sqrt2",
                                                 "log2",
                                                 "log10"};
      if (e.args.empty() && constants.count(e.name)) return true;
      static const std::set<string> real_arith = {"Plus__", "Minus__",
                                                  "Times__", "PMinus__"};
      if (total.count(e.name)) break;
      // Integer + - * may overflow, which Stan Math does not check either,
      // but keep them out: a real operation is the case that matters.
      if (real_arith.count(e.name) && e.unsized.leaf == UnsizedLeaf::Real)
        break;
      return false;
    }
    default:
      return false;
  }
  for (const Expr& a : e.args)
    if (!total_scalar(a)) return false;
  return true;
}

// `v[lo:hi]` of a vector or row vector v with a bound that is not a
// literal, from the syntax alone (Lowerer::runtime_range).
bool vector_range(const Expr& a) {
  if (a.kind != Expr::Indexed || a.args.size() != 2 ||
      !(mir::is_unsized(a.args[0], UnsizedLeaf::Vector) ||
        mir::is_unsized(a.args[0], UnsizedLeaf::RowVector)) ||
      a.args[1].kind != Expr::IndexBetween || a.args[1].args.size() != 2)
    return false;
  return a.args[1].args[0].kind != Expr::LitInt ||
         a.args[1].args[1].kind != Expr::LitInt;
}

// `c ? i : j` with integer literals i and j and a plain condition c.
bool literal_choice(const Expr& e) {
  return e.kind == Expr::TernaryIf && e.args.size() == 3 &&
         e.args[1].kind == Expr::LitInt && e.args[2].kind == Expr::LitInt &&
         plain_int_condition(e.args[0]);
}

bool same_expr(const Expr& a, const Expr& b) {
  if (a.kind != b.kind || a.name != b.name || a.lit_i != b.lit_i ||
      a.fn_lib != b.fn_lib || a.args.size() != b.args.size())
    return false;
  for (size_t k = 0; k < a.args.size(); ++k)
    if (!same_expr(a.args[k], b.args[k])) return false;
  return true;
}

const Expr* find_choice(const Expr& e) {
  if (literal_choice(e)) return &e;
  for (const Expr& a : e.args)
    if (const Expr* c = find_choice(a)) return c;
  return nullptr;
}

// The expressions of a statement that version_stmt may rewrite: an
// assignment, a target increment or a call statement, whose effects stay
// in names that both versions share.
vector<Expr*> own_exprs(Stmt& s) {
  vector<Expr*> out;
  switch (s.kind) {
    case Stmt::Assignment:
      for (Expr& i : s.lhs_idx) out.push_back(&i);
      out.push_back(&s.rhs);
      break;
    case Stmt::TargetPE:
      out.push_back(&s.target);
      break;
    case Stmt::NRFunApp:
      for (Expr& a : s.fn_args) out.push_back(&a);
      break;
    default:
      break;
  }
  return out;
}

// The first literal choice among a statement's own expressions.
const Expr* stmt_choice(const Stmt& s) {
  if (s.read_transform) return nullptr;
  for (Expr* e : own_exprs(const_cast<Stmt&>(s)))
    if (const Expr* c = find_choice(*e)) return c;
  return nullptr;
}

// Replaces every literal choice on `cond` with its `then` or `else` arm.
void take_arm(Expr* e, const Expr& cond, bool then_arm) {
  if (literal_choice(*e) && same_expr(e->args[0], cond)) {
    Expr arm = e->args[then_arm ? 1 : 2];
    arm.unsized = e->unsized;
    arm.data_only = true;
    *e = std::move(arm);
    return;
  }
  for (Expr& a : e->args) take_arm(&a, cond, then_arm);
}
}  // namespace

// The names of enclosing scopes that the loop body assigns, bound now (an
// outer name that the region has not read yet becomes a live-in here).
vector<string> Lowerer::carried_names(const Stmt& body) {
  vector<string> names;
  std::set<string> declared;
  assigned_in(body, &names, &declared);
  vector<string> carried;
  for (const string& name : names) {
    if (declared.count(name)) continue;
    if (!lookup(name)) refuse_cat("assignment to unknown variable ", name);
    carried.push_back(name);
  }
  for (const string& name : names) {
    if (declared.count(name)) continue;
    if (empty_status(name)) carried.push_back(kEmptyStatusPrefix + name);
  }
  if (track_target_) carried.push_back(kTargetDelta);
  return carried;
}

void Lowerer::for_stmt(const Stmt& s) {
  const Val lo = expr(s.lower);
  if (!is_int_scalar(lo)) refuse("loop bounds must be integers");
  // A bound that prints or draws is first evaluated by the loop's own test.
  std::set<string> seen;
  const bool effect_bound = has_effect(s.upper, funs_, &seen);
  const Val hi = effect_bound ? known_scalar(0, true) : expr(s.upper);
  if (!is_int_scalar(hi)) refuse("loop bounds must be integers");
  Stmt body = make_slist(s.body);
  vector<string> assigned;
  std::set<string> declared;
  assigned_in(body, &assigned, &declared);
  const bool exits = contains(s.body, Stmt::Break, false) ||
                     contains(s.body, Stmt::Return, true);
  // A shape query of a container that the body assigns does not move the
  // bound: Stan checks that an assignment keeps a container's sizes, and
  // only a zero-size container (a function's result) may take a new shape.
  auto moves = [&](auto&& self, const Expr& e) -> bool {
    if (e.kind == Expr::FunApp && e.args.size() == 1 &&
        e.args[0].kind == Expr::Var &&
        (e.name == "FnLength" || e.name == "size" || e.name == "rows" ||
         e.name == "cols" || e.name == "num_elements")) {
      size_t level = 0;
      if (const Binding* b = find_local(e.args[0].name, &level, false))
        if (!b->val.is_dyn() && !b->val.is_bounded() && !b->val.scalar() &&
            b->val.static_len() > 0 &&
            !zero_decls_.count({level, e.args[0].name}) &&
            !adopted_.count({level, e.args[0].name}))
          return false;
    }
    if (e.kind == Expr::Var &&
        std::find(assigned.begin(), assigned.end(), e.name) != assigned.end())
      return true;
    for (const Expr& a : e.args)
      if (self(self, a)) return true;
    return false;
  };
  const bool moving_bound = moves(moves, s.upper) || effect_bound;
  const bool must_unroll =
      roll_first_ && unroll_loops_ && unroll_loops_->count(origin(&s)) != 0;
  const bool roll = roll_first_ && !must_unroll;
  if (lo.known && hi.known && !roll && !moving_bound) {
    const long first = (long)lo.kv[0], last = (long)hi.kv[0];
    if (last < first) return;
    const int64_t trips = (int64_t)last - first + 1;
    const int64_t most = must_unroll ? kUnrollRetryMax : unroll_max;
    const int64_t most_exits = must_unroll ? kUnrollMax : kUnrollFlagsMax;
    if (trips <= most && (!exits || trips <= most_exits)) {
      unroll_for_scoped(*this, s, first, last);
      return;
    }
  }
  // A refusal inside the rolled form that lower_model would answer by
  // unrolling this loop is answered here (LoopSnapshot): when the loop
  // would unroll within the limits of a retry, and has not stayed rolled
  // elsewhere, and no enclosing runtime If or try_int could see the
  // refusal or the restored scopes.
  const Stmt* const self = origin(&s);
  const bool stable_loop = temp_mir_depth_ == 0;
  const bool known_trips =
      roll_first_ && stable_loop && lo.known && hi.known && !moving_bound;
  OpenSnapshot open{*this, nullptr};
  const auto on_stmt_stack = [&](const Stmt* target, size_t end_trim = 0) {
    return std::any_of(
        stmt_stack_.begin(), stmt_stack_.end() - (ptrdiff_t)end_trim,
        [target](const StmtFrame& f) { return f.stmt == target; });
  };
  const int64_t known_trips_n =
      known_trips
          ? std::max<int64_t>(0, (int64_t)hi.kv[0] - (int64_t)lo.kv[0] + 1)
          : 0;
  if (known_trips && unroll_loops_ && runtime_ifs_ == 0 &&
      refusal_catchers_ == 0 &&
      !(stmt_stack_.size() > 1 && on_stmt_stack(self, 1)) &&
      std::find(rolled_.begin(), rolled_.end(), self) == rolled_.end()) {
    if (known_trips_n <= kUnrollRetryMax &&
        (!exits || known_trips_n <= kUnrollMax)) {
      open.at = std::make_unique<LoopSnapshot>(take_snapshot());
      ++open_snapshots_;
    }
  }
  ScopeRestore<UnrollContext> restore(unroll_);
  ScopeRestore<bool> keep_outcomes(rolled_outcomes_);
  bool outcomes_for_self = rolled_outcomes_;
  if (known_trips) {
    std::set<string> seen_while;
    const bool body_while = has_while(body, funs_, &seen_while);
    // No loop, rolled or unrolled, encloses this one: each unrolled copy
    // of an outer loop would vectorize its own short loop, where unrolling
    // both lets pass_reroll_densities make one call of all their trips.
    bool outermost = true;
    for (size_t k = 0; k + 1 < stmt_stack_.size(); ++k)
      outermost = outermost && stmt_stack_[k].stmt->kind != Stmt::For &&
                  stmt_stack_[k].stmt->kind != Stmt::While;
    std::set<string> seen_branch;
    const bool straight =
        outermost && !exits && !branches(body, funs_, &seen_branch);
    const bool can_unroll_self =
        (bool)open.at || (unroll_loops_ && unroll_loops_->count(self) != 0);
    outcomes_for_self = !opts.in_write_array &&
                        (!can_unroll_self || straight || body_while ||
                         (carries_state(s) &&
                          known_trips_n * mir_nodes(s) >= kRolledOutcomeMin));
  }
  while (true) {
    if (known_trips) {
      rolled_outcomes_ = outcomes_for_self;
      unroll_.loop = self;
      unroll_.mark = int_loops_.size();
      unroll_.can_unroll =
          (bool)open.at || (unroll_loops_ && refusal_catchers_ == 0 &&
                            unroll_loops_->count(self) == 0 &&
                            known_trips_n <= kUnrollRetryMax &&
                            (!exits || known_trips_n <= kUnrollMax));
      // A loop that may exit early leaves its flags and results unknown
      // after it; unrolled, known values keep them known.
      if (exits) int_loops_.push_back(self);
    }
    optional<Refuse> caught;
    try {
      if (exits || moving_bound)
        while_loop(&s, body, s.body, nullptr, &lo);
      else
        rolled_for(s, lo, hi);
    } catch (const Refuse& r) {
      caught.emplace(r);
      if (!caught->refused_loop && unroll_.loop && unroll_.can_unroll) {
        caught->refused_loop = unroll_.loop;
        caught->refused_mark = unroll_.mark;
      }
    }
    if (!caught) break;
    if (!open.at || caught->refused_loop != self) {
      throw std::move(*caught);
    }
    // Shared priority rule with every outer lowering retry driver.
    const RefusalPlan plan = resolve_refusal(
        *caught, int_loops_, *unroll_loops_, version_stmts_ != nullptr);
    const Stmt* nested = plan.nested_loop;
    if (nested && nested != self) {
      // Handle locally only if `nested` neither stayed rolled before open.at
      // nor is still active on stmt_stack_ (e.g. a recursive outer call);
      // otherwise lower_model must restart so earlier uses unroll it too.
      if (std::find(rolled_.begin(), rolled_.begin() + open.at->rolled,
                    nested) != rolled_.begin() + open.at->rolled ||
          on_stmt_stack(nested)) {
        throw std::move(*caught);
      }
      restore_snapshot(*open.at);
      unroll_loops_->insert(nested);
      continue;
    }
    if (!nested && plan.version_stmt) {
      const Stmt* v = plan.version_stmt;
      // Handle locally only if `v` is strictly inside `self` and was never
      // lowered before open.at.
      if (!version_stmts_ || version_stmts_->count(v) || on_stmt_stack(v) ||
          std::find(seen_stmts_.begin(),
                    seen_stmts_.begin() + open.at->seen_stmts,
                    v) != seen_stmts_.begin() + open.at->seen_stmts) {
        throw std::move(*caught);
      }
      restore_snapshot(*open.at);
      version_stmts_->insert(v);
      continue;
    }
    restore_snapshot(*open.at);
    unroll_loops_->insert(self);
    unroll_ = restore.saved;
    rolled_outcomes_ = keep_outcomes.saved;
    // The unrolled form that a lowering with this loop in unroll_loops_
    // takes (must_unroll above).
    const long first = (long)lo.kv[0], last = (long)hi.kv[0];
    if (last < first) return;
    unroll_for_scoped(*this, s, first, last);
    return;
  }
  if (known_trips) rolled_.push_back(self);
}

void Lowerer::sync_snapshot(LoopSnapshot& at, bool restore) {
  auto cp = [&](auto& mem, auto& snap) {
    if (restore)
      mem = snap;
    else
      snap = mem;
  };
  auto sz = [&](auto& vec, size_t& snap) {
    if (restore)
      vec.resize(snap);
    else
      snap = vec.size();
  };
  cp(frames_, at.frames);
  cp(results_, at.results);
  cp(assigned_outer, at.assigned_outer);
  cp(zero_decls_, at.zero_decls);
  cp(adopted_, at.adopted);
  cp(decl_count_, at.decl_count);
  cp(pending_formal_exprs_, at.pending_formal_exprs);
  cp(jac_sum_, at.jac_sum);
  cp(expr_view_, at.expr_view);
  cp(reduce_sum_notice_, at.reduce_sum_notice);
  cp(params_in_, at.params_in);
  cp(rejects_, at.rejects);
  cp(extent_versions_, at.extent_versions);
  cp(reject_region_, at.reject_region);
  cp(track_target_, at.track_target);
  cp(prebinding_, at.prebinding);
  cp(last_deferred_, at.last_deferred);
  cp(jacobian_terms_, at.jacobian_terms);
  cp(used_rng_, at.used_rng);
  cp(csr_memo_cursor_, at.csr_memo_cursor);
  cp(int_memo_cursor_, at.int_memo_cursor);
  cp(init_free_cursor_, at.init_free_cursor);
  cp(deferred_inits_, at.deferred_inits);
  cp(deferred_region_cache_, at.deferred_region_cache);
  sz(reduce_sum_fallbacks_, at.reduce_sum_fallbacks);
  sz(reduce_sum_chunks_, at.reduce_sum_chunks);
  sz(param_vals_, at.param_vals);
  sz(columns_, at.columns);
  sz(column_info_, at.column_info);
  sz(ins_, at.ins);
  sz(rolled_, at.rolled);
  sz(grad_values_.values, at.grad_values);
  sz(grad_values_.partials, at.grad_partials);
  sz(grad_values_.bodies, at.grad_bodies);
  sz(int_loops_, at.int_loops);
  sz(seen_stmts_, at.seen_stmts);
  sz(versioned_stmts_, at.versioned_stmts);
  sz(versioned_lists_, at.versioned_lists);
  sz(init_outputs_, at.init_outputs);
}

Lowerer::LoopSnapshot Lowerer::take_snapshot() {
  LoopSnapshot at;
  at.module = b_.mark();
  at.scopes = mark_scopes();
  at.value_set_log = value_set_log_.size();
  at.origin_log = origin_log_.size();
  sync_snapshot(at, false);
  return at;
}

void Lowerer::restore_snapshot(const LoopSnapshot& at) {
  b_.rollback(at.module);
  const uint32_t first_value = (uint32_t)at.module.types;
  for (size_t k = value_set_log_.size(); k-- > at.value_set_log;) {
    auto& entry = value_set_log_[k];
    if (entry.first >= value_sets_.size()) value_sets_.resize(entry.first + 1);
    value_sets_[entry.first] = std::move(entry.second);
  }
  value_set_log_.resize(at.value_set_log);
  if (first_value < data_names_.size()) data_names_.resize(first_value);
  if (first_value < data_at_.size()) data_at_.resize(first_value);
  if (first_value < data_scalars_.size()) data_scalars_.resize(first_value);
  undo_scopes(at.scopes, false);
  for (size_t k = origin_log_.size(); k-- > at.origin_log;)
    origin_.erase(origin_log_[k]);
  origin_log_.resize(at.origin_log);
  sync_snapshot(const_cast<LoopSnapshot&>(at), true);
}

void Lowerer::unroll(const Stmt& s, long k, long hi) {
  for (; k <= hi; ++k) {
    push_scope();
    bind(s.loopvar, known_scalar((double)k, true), false);
    stmts(s.body);
    pop_scope();
    set_flag(kContinue, 0);
    if (guard_flags(k == hi, [&] { unroll(s, k + 1, hi); })) return;
  }
}

template <typename LowererT>
void collect_carried_vals(LowererT& L, const vector<string>& names,
                          vector<RegionPackSpec>* specs,
                          vector<ValueId>* init) {
  specs->reserve(names.size());
  init->reserve(names.size());
  for (const string& name : names) {
    const Val& cur = L.lookup(name)->val;
    RegionPackSpec spec = make_region_pack(cur, cur);
    append_region_pack_vals(L, spec, cur, init);
    specs->push_back(std::move(spec));
  }
}

template <typename LowererT>
void rebind_carried_vals(LowererT& L, const vector<string>& names,
                         const vector<RegionPackSpec>& specs,
                         const vector<ValueId>& values) {
  size_t cursor = 0;
  for (size_t k = 0; k < names.size(); ++k)
    L.lookup(names[k])->val = unpack_region_pack_val(specs[k], values, &cursor);
}

template <typename LowererT>
vector<ValueId> yield_carried_vals(LowererT& L, const vector<string>& names,
                                   const vector<RegionPackSpec>& specs) {
  vector<ValueId> ys;
  ys.reserve(names.size());
  for (size_t k = 0; k < names.size(); ++k) {
    const Val cur = L.lookup(names[k])->val;
    if (!merge_shape_compatible(cur, specs[k].shape) ||
        cur.is_int != specs[k].shape.is_int)
      L.refuse_cat("loop changes the type of ", names[k]);
    if (!specs[k].carry_dyn &&
        ((cur.rt_rows().valid() && !specs[k].carry_rt_rows) ||
         (cur.rt_cols().valid() && !specs[k].carry_rt_cols)))
      L.refuse_cat("loop changes boundedness of ", names[k]);
    append_region_pack_vals(L, specs[k], cur, &ys);
  }
  return ys;
}

template <typename LowererT>
void configure_retry_lowerer(LowererT& L, RetryState* state,
                             int64_t unroll_max) {
  L.roll_first_ = true;
  L.unroll_loops_ = &state->unroll_loops;
  L.version_stmts_ = &state->version_stmts;
  L.unroll_max = unroll_max;
  L.local_shapes = state->local_shapes;
}

template <typename LowererT, typename OptsT>
void configure_eval_lowerer_opts(LowererT& L, const OptsT& options) {
  L.opts.funs = options.funs;
  L.opts.in_write_array = true;
  L.opts.allow_rng = options.allow_rng;
  L.opts.suppress_print = options.suppress_print;
  L.opts.fold_reals = options.fold_reals;
  L.opts.include_jacobian = false;
  L.opts.propto = options.propto;
  L.opts.refuse_propto = options.refuse_propto;
  L.opts.bind_data = options.bind_data;
  L.opts.higher_order = options.higher_order;
  L.in_prepare_data_ = true;
}

template <typename LowererT, typename SkipFn>
void record_assigned_names(LowererT& L, const vector<Stmt>& body, size_t start,
                           size_t end, const SkipFn& skip) {
  for (size_t i = start; i < end; ++i) {
    if (skip(body[i])) continue;
    vector<string> names;
    std::set<string> declared;
    assigned_in(body[i], &names, &declared);
    L.region_assigned_.insert(names.begin(), names.end());
  }
}

template <typename LowererT, typename AllowFn>
void prebind_data_names(LowererT& L, const std::set<string>& names,
                        const AllowFn& allow) {
  L.prebinding_ = true;
  for (const string& name : names)
    if (allow(name)) L.data_binding(name);
  L.prebinding_ = false;
}

void Lowerer::rolled_for(const Stmt& s, const Val& lo, const Val& hi) {
  Stmt body = make_slist(s.body);
  const vector<string> names = carried_names(body);
  vector<RegionPackSpec> shapes;
  vector<ValueId> init;
  collect_carried_vals(*this, names, &shapes, &init);
  const ValueId lo_v = materialize(lo), hi_v = materialize(hi);
  const vector<ValueId> outs = b_.for_loop(
      lo_v, hi_v, init, [&](ValueId i, const vector<ValueId>& carried) {
        rebind_carried_vals(*this, names, shapes, carried);
        push_scope();
        bind(kBreak, known_scalar(0, true), false);
        bind(kContinue, known_scalar(0, true), false);
        Val iv = make_val(i, true);
        set_int_bounds(&iv, int_lo_of(lo), int_hi_of(hi));
        loop_index_domain(i, lo, hi);
        bind(s.loopvar, iv, false);
        stmts(s.body);
        pop_scope();
        return yield_carried_vals(*this, names, shapes);
      });
  rebind_carried_vals(*this, names, shapes, outs);
  if (temp_mir_depth_ == 0)
    for (const RegionPackSpec& before : shapes)
      if (before.init_known_int) {
        int_loops_.push_back(origin(&s));
        break;
      }
}

// A While for `while (cond)`, and for a for loop that may exit early or
// whose bound may change: the condition re-reads the bound, as the C++ that
// stanc emits does, and tests the break and return flags (Fable A1.2).
void Lowerer::while_loop(const Stmt* loop, const Stmt& body,
                         const vector<Stmt>& source_body, const Expr* cond,
                         const Val* lo) {
  push_scope();
  bind(kBreak, known_scalar(0, true), false);
  vector<string> names = carried_names(body);
  names.push_back(kBreak);
  const string counter =
      "\x01"
      "i" +
      to_string(scopes_.size());
  if (loop) {
    bind(counter, *lo, false);
    names.push_back(counter);
  }
  bool missing_result = false;
  if (contains(body, Stmt::Return, true)) {
    if (!find_local(kReturn)) refuse("return outside a function");
    names.push_back(kReturn);
    // A void function's return carries only the flag.
    const size_t n_results = frame().result_views.size();
    for (size_t k = 0; k < n_results; ++k) {
      if (find_local(result_key(k)))
        names.push_back(result_key(k));
      else
        missing_result = true;
    }
  }
  vector<RegionPackSpec> shapes;
  vector<ValueId> init;
  collect_carried_vals(*this, names, &shapes, &init);
  const vector<ValueId> outs = b_.while_loop(
      init,
      [&](const vector<ValueId>& carried) {
        rebind_carried_vals(*this, names, shapes, carried);
        ValueId c;
        if (loop) {
          const Val hi = expr(loop->upper);
          if (!is_int_scalar(hi)) refuse("loop bound must be an int");
          c = b_.cmp(CmpOp::Le, lookup(counter)->val.v, materialize(hi));
        } else {
          c = as_i1(expr(*cond));
        }
        const ValueId clear = flags_clear();
        if (clear.valid()) c = b_.binary(BinaryOp::And, c, clear);
        return std::make_pair(c, carried);
      },
      [&](const vector<ValueId>& forwarded) {
        rebind_carried_vals(*this, names, shapes, forwarded);
        push_scope();
        bind(kContinue, known_scalar(0, true), false);
        if (loop) {
          Val iv = make_val(lookup(counter)->val.v, true);
          set_int_bounds(&iv, int_lo_of(*lo), nullopt);
          bind(loop->loopvar, iv, false);
        } else if (cond) {
          refine_int_bounds(*cond, false);
        }
        struct ProbeGuard {
          vector<Frame>& frames;
          size_t idx;
          bool saved;
          ~ProbeGuard() {
            if (idx < frames.size()) frames[idx].probing_results = saved;
          }
        } probe{frames_, frames_.size() - 1, frame().probing_results};
        if (missing_result) frame().probing_results = true;
        stmts(source_body);
        pop_scope();
        if (loop) {
          Binding* i = lookup(counter);
          i->val.v = i32_add(b_, i->val.v, c1());
        }
        return yield_carried_vals(*this, names, shapes);
      });
  rebind_carried_vals(*this, names, shapes, outs);
  pop_scope();
}

void Lowerer::while_stmt(const Stmt& s) {
  // A condition that is known runs the loop here, one trip at a time, for
  // as long as it stays known: a while over data integers computes a size
  // or an index that later code needs as a compile-time integer.
  if (!contains(s.body, Stmt::Break, false) &&
      !contains(s.body, Stmt::Continue, false) &&
      !contains(s.body, Stmt::Return, true)) {
    for (int64_t trip = 0; trip < kWhileFoldMax; ++trip) {
      const Val c = expr(s.cond);
      if (!c.scalar() || !c.known) break;
      if (c.kv[0] == 0.0) return;
      push_scope();
      stmts(s.body);
      pop_scope();
    }
  } else {
    // The flags that the trips set decide whether the next one runs, as an
    // unrolled for loop's do (unroll).
    push_scope();
    bind(kBreak, known_scalar(0, true), false);
    bind(kContinue, known_scalar(0, true), false);
    fold_exiting_while(s, 0, 0);
    pop_scope();
    return;
  }
  while_loop(nullptr, make_slist(s.body), s.body, &s.cond, nullptr);
}

void Lowerer::fold_exiting_while(const Stmt& s, int64_t trip, int64_t nested) {
  const bool has_continue = contains(s.body, Stmt::Continue, false);
  // Each trip after a flag that is only known at run time nests in an If,
  // so they unroll only as far as an exiting for loop does.
  for (; trip < kWhileFoldMax && nested < kUnrollFlagsMax; ++trip) {
    const Val c = expr(s.cond);
    if (!c.scalar() || !c.known) break;
    if (c.kv[0] == 0.0) return;
    push_scope();
    bool continued = false;
    const auto next_trip = [&] {
      Scope body_scope = std::move(scopes_.back());
      scopes_.pop_back();
      fold_exiting_while(s, trip + 1, nested + 1);
      scopes_.push_back(std::move(body_scope));
    };
    stmts(s.body, 0,
          has_continue ? FunctionRef<void()>{} : FunctionRef<void()>(next_trip),
          &continued);
    pop_scope();
    if (continued) return;
    set_flag(kContinue, 0);
    if (guard_flags(false,
                    [&] { fold_exiting_while(s, trip + 1, nested + 1); }))
      return;
  }
  // Every flag is clear here: the loop goes on as it would from the start.
  while_loop(nullptr, make_slist(s.body), s.body, &s.cond, nullptr);
}

// ---------------------------------------------------------------------------
// Statements

// After a statement that may set a flag at run time, the rest of the list
// runs inside an If on the flags; after one that sets a flag for certain, it
// does not run at all.
bool Lowerer::int_values(const Val& v, std::set<long>* out) const {
  if (!v.is_int || !v.scalar()) return false;
  if (v.known) {
    out->insert((long)v.kv[0]);
    return true;
  }
  if (!v.v.valid() || v.v.v >= value_sets_.size() || !value_sets_[v.v.v])
    return false;
  out->insert(value_sets_[v.v.v]->begin(), value_sets_[v.v.v]->end());
  return true;
}

bool Lowerer::small_int_values(const Expr& e, std::set<long>* out) {
  switch (e.kind) {
    case Expr::LitInt:
      out->insert(e.lit_i);
      return true;
    case Expr::Var: {
      const Binding* b = lookup(e.name);
      return b && int_values(b->val, out);
    }
    case Expr::TernaryIf:
      return e.args.size() == 3 && small_int_values(e.args[1], out) &&
             small_int_values(e.args[2], out);
    default:
      return false;
  }
}

bool Lowerer::version_extent(const vector<Stmt>& list, size_t k, size_t limit) {
  const size_t end = std::min(list.size(), limit);
  const Stmt& s = list[k];
  if (s.kind != Stmt::Decl || s.read_transform || s.decl_type.base.empty())
    return false;
  const vector<Expr>& dims = s.decl_type.dims;
  for (size_t j = 0; j < dims.size(); ++j) {
    std::set<long> values;
    if (!small_int_values(dims[j], &values) || values.size() < 2 ||
        extent_versions_ * values.size() > kMaxExtentVersions)
      continue;
    // Stan evaluates the extent once, where the declaration is.
    const Val n = expr(dims[j]);
    if (n.known || !n.is_int || !n.scalar()) return false;
    const vector<long> ordered(values.begin(), values.end());
    const size_t saved = extent_versions_;
    extent_versions_ *= ordered.size();
    auto version = [&](auto&& self, size_t i) -> void {
      const auto lower = [&] {
        vector<Stmt>& copy =
            versioned_lists_.emplace_back(list.begin() + (std::ptrdiff_t)k,
                                          list.begin() + (std::ptrdiff_t)end);
        for (size_t c = 0; c < copy.size(); ++c)
          map_origin(copy[c], list[k + c]);
        Expr& extent = copy.front().decl_type.dims[j];
        Expr literal;
        literal.kind = Expr::LitInt;
        literal.lit_i = ordered[i];
        literal.unsized = extent.unsized;
        literal.data_only = true;
        extent = std::move(literal);
        // Every name that holds the extent's SSA value (stanc3's hoisted
        // temporary and the name it copies) holds this value on this path:
        // say so, as an assignment of the value it has would, so that the
        // initializer and later indexes see a known integer. runtime_if
        // merges each changed name at the join.
        for (Scope& scope : scopes_) {
          vector<string> holders;
          for (const auto& entry : std::as_const(scope)) {
            const Val& held = entry.second.val;
            if (!held.known && held.is_int && held.scalar() &&
                held.v.v == n.v.v)
              holders.push_back(entry.first);
          }
          for (const string& name : holders)
            scope[name].val = known_scalar((double)ordered[i], true);
        }
        push_scope();
        stmts(copy, 0);
        pop_scope();
      };
      // The set holds every value the extent can take, so the last one
      // needs no test.
      if (i + 1 == ordered.size()) return lower();
      runtime_if(
          as_i1(compare(CmpOp::Eq, n, known_scalar((double)ordered[i], true))),
          lower, [&] { self(self, i + 1); });
    };
    version(version, 0);
    extent_versions_ = saved;
    return true;
  }
  return false;
}

void Lowerer::stmts(const vector<Stmt>& list, size_t from,
                    FunctionRef<void()> after_clear, bool* continued) {
  for (size_t k = from; k < list.size(); ++k) {
    if (version_extent(list, k)) return;
    const RegionId region = b_.current_region();
    const size_t before = m_.region(region).ops.size();
    stmt(list[k]);
    if (rejected_since(region, before)) return;
    if (guard_flags(k + 1 == list.size() && !after_clear, [&] {
          if (after_clear && continued) *continued = true;
          if (k + 1 < list.size())
            stmts(list, k + 1, after_clear, nullptr);
          else
            after_clear();
        }))
      return;
  }
  if (after_clear && from > 0) after_clear();
}

void Lowerer::stmt(const Stmt& s) {
  const Stmt* const orig = origin(&s);
  const bool stable = temp_mir_depth_ == 0;
  stmt_stack_.push_back(StmtFrame{orig, stable});
  if (stable) seen_stmts_.push_back(orig);
  struct PopStmt {
    vector<StmtFrame>& stack;
    ~PopStmt() { stack.pop_back(); }
  } pop_stmt{stmt_stack_};
  if (version_stmts_ && version_stmts_->count(origin(&s)) && version_stmt(s))
    return;
  switch (s.kind) {
    case Stmt::Decl:
      declare(s);
      return;
    case Stmt::Assignment:
      assign(s);
      return;
    case Stmt::TargetPE:
      target_add(s);
      return;
    case Stmt::Block:
      push_scope();
      stmts(s.body);
      pop_scope();
      return;
    case Stmt::SList:
      stmts(s.body);
      return;
    case Stmt::For:
      for_stmt(s);
      return;
    case Stmt::While:
      while_stmt(s);
      return;
    case Stmt::IfElse: {
      if (s.body.empty()) return;
      const Val c = expr(s.cond);
      if (!c.scalar()) refuse("an if condition must be a scalar");
      const auto branch = [&](size_t k) {
        if (k >= s.body.size()) return;
        push_scope();
        stmt(s.body[k]);
        pop_scope();
      };
      if (c.known) {
        branch(c.kv[0] != 0.0 ? 0 : 1);
        return;
      }
      runtime_if(
          as_i1(c),
          [&] {
            refine_int_bounds(s.cond, false);
            branch(0);
          },
          [&] {
            refine_int_bounds(s.cond, true);
            branch(1);
          });
      return;
    }
    case Stmt::NRFunApp: {
      const string_view iname = mir::internal_name(s);
      if (iname == "FnValidateSize") return validate_size(s);
      if (iname == "FnValidateSizePositive") return validate_size_positive(s);
      if (iname == "FnValidateSizeUnitVector")
        return validate_size_unit_vector(s);
      if (iname == "FnReadData" && in_transform_inits_)
        return init_read_data(s);
      if (iname == "FnReadData" && in_prepare_data_)
        return prepare_read_data(s);
      if (iname == "FnWriteParam" && in_transform_inits_ && s.write_transform)
        return init_write_param(s);
      if (iname == "FnWriteParam" && opts.write_columns) return write_param(s);
      if (iname == "FnCheck") return check(s);
      const string_view lname = mir::library_name(s);
      if (lname == "check_matching_dims") return check_matching_dims(s);
      if (lname == "check_greater_or_equal") return check_greater_or_equal(s);
      if (const auto action = message_action(iname)) return message(s, *action);
      if (const auto call = mir::user_defined_statement_call(s)) {
        (void)user_call(*call, user_function(*call), true);
        return;
      }
      refuse_cat("statement function ", s.fn_name);
    }
    case Stmt::Return: {
      if (frames_.size() == 1 || !find_local(kReturn))
        refuse("return outside a function");
      const auto store_return = [&](const string& key, const Binding* prior,
                                    const Val& v, bool check_type) {
        if (check_type && prior &&
            (!merge_shape_compatible(prior->val, v) ||
             prior->val.is_int != v.is_int))
          refuse("function returns values of different types");
        scopes_[frame().scope_base][key] = Binding{v, false};
      };
      if (!s.fn_args.empty()) {
        // A tuple's leaves, each to its own result.
        if (s.fn_args.size() != frame().result_views.size())
          refuse("a return of the wrong number of values");
        vector<Val> values;
        values.reserve(s.fn_args.size());
        for (size_t k = 0; k < s.fn_args.size(); ++k) {
          Val v = expr(s.fn_args[k]);
          if (frame().result_views[k].leaf != UnsizedLeaf::Int) v = to_real(v);
          values.push_back(std::move(v));
        }
        if (frame().probing_results) {
          vector<pair<size_t, Val>> missing;
          for (size_t k = 0; k < values.size(); ++k)
            if (!find_local(result_key(k))) missing.emplace_back(k, values[k]);
          if (!missing.empty())
            throw SeedResult{frame().scope_base, std::move(missing)};
        }
        for (size_t k = 0; k < values.size(); ++k) {
          Val v = values[k];
          const string key = result_key(k);
          const Binding* prior = find_local(key);
          // Empty arrays of the same rank and leaf carry no elements, though
          // an early return copied from a parameter (e.g. array[0] vector[2])
          // and a fallback `size(av) > 0 ? rows(av[1]) : 0` can disagree on
          // unobservable inner extents strictly after a matching 0 dimension.
          // Do not reconcile differing outer extents before the first 0
          // (e.g. array[2, 0] vs array[3, 0]), which are observable via size().
          if (prior && !same_shape(prior->val, v) &&
              prior->val.kind == ViewKind::Array && v.kind == ViewKind::Array &&
              prior->val.leaf == v.leaf && prior->val.static_len() == 0 &&
              v.static_len() == 0 &&
              prior->val.static_dims().size() == v.static_dims().size() &&
              prior->val.is_int == v.is_int) {
            bool after_matching_zero = false;
            for (size_t d = 0; d < prior->val.static_dims().size(); ++d) {
              if (prior->val.static_dims()[d] != v.static_dims()[d]) break;
              if (prior->val.static_dims()[d] == 0) {
                after_matching_zero = true;
                break;
              }
            }
            if (after_matching_zero) v = prior->val;
          }
          store_return(key, prior, v, true);
        }
        set_flag(kReturn, 1);
        return;
      }
      if (s.has_init) {
        Val v = expr(s.rhs);
        const Binding* prior = find_local(kResult);
        if (frame().result_view &&
            frame().result_view->leaf != UnsizedLeaf::Int)
          v = to_real(v);
        if (!prior && frame().probing_results)
          throw SeedResult{frame().scope_base, {{0, v}}};
        store_return(kResult, prior, v,
                     frame().seeded_region != b_.current_region());
      }
      frame().seeded_region = RegionId{};
      set_flag(kReturn, 1);
      return;
    }
    case Stmt::Break:
      set_flag(kBreak, 1);
      return;
    case Stmt::Continue:
      set_flag(kContinue, 1);
      return;
    case Stmt::Skip:
      return;
    case Stmt::MultiAssign:
      multi_assign(s);
      return;
    default:
      refuse_cat("statement ", s.raw);
  }
}

void Lowerer::declare(const Stmt& s) {
  if (s.read_transform) {
    if (!opts.read_param || !params_in_.valid())
      refuse("parameter read in a region");
    read_param(s);
    return;
  }
  const mir::SizedType& type = s.decl_type;
  Val v;
  // Lowering has no complex values; refusing keeps them from being written
  // as reals.
  if (mir::is_complex(type) ||
      (type.base.empty() && mir::is_complex_leaf(type.unsized.leaf)))
    refuse_cat("complex numbers are not supported yet (in variable ", s.decl_id,
               ")");
  if (type.base.empty() && type.unsized.leaf != UnsizedLeaf::Unknown) {
    // An unsized declaration (stanc3's temporaries): the initializer, or
    // else the first whole assignment, gives the shape. The reader
    // normalizes scalars to SInt/SReal.
    const mir::UnsizedView view = type.unsized;
    const ViewKind leaf = leaf_of_unsized(view.leaf);
    if (view.depth == 0 && leaf == ViewKind::Flat)
      refuse_cat("scalar unsized declaration ", s.decl_id);
    v.kind = view.depth == 0 ? leaf : ViewKind::Array;
    v.leaf = view.depth == 0 ? ViewKind::Flat : leaf;
    v.is_int = view.leaf == UnsizedLeaf::Int;
    v.set_cap_len(0);
    if (v.kind == ViewKind::Array)
      v.mut_cap_dims().assign(view.depth + leaf_rank(leaf), 0);
    if (s.has_init && s.init.kind != Expr::Unsupported) {
      Val init = expr(s.init);
      if (!v.is_int) init = to_real(init);
      if (init.is_int != v.is_int || init.kind != v.kind ||
          init.leaf != v.leaf ||
          (v.kind == ViewKind::Array && init.array_depth() != view.depth))
        refuse_cat("initializer of ", s.decl_id, " does not match its type");
      zero_decls_.erase({scopes_.size() - 1, s.decl_id});
      adopted_.erase({scopes_.size() - 1, s.decl_id});
      bind(s.decl_id, init,
           !s.decl_data_only && frame().locals && !opts.in_write_array &&
               !v.is_int);
      return;
    }
  } else if (type.base == "SInt") {
    v.is_int = true;
  } else if (type.base == "SReal") {
  } else if (type.base == "SVector" || type.base == "SRowVector") {
    if (type.dims.size() != 1) refuse("vector declaration without a size");
    if (try_dyn_declare(s)) return;
    if (try_bounded_declare(s)) return;
    v.kind = leaf_of_base(type.base);
    v.set_cap_len(int_of(type.dims[0]));
  } else if (type.base == "SMatrix") {
    if (type.dims.size() != 2) refuse("matrix declaration without a size");
    if (try_dyn_declare(s)) return;
    if (try_bounded_declare(s)) return;
    v.kind = ViewKind::Matrix;
    v.set_cap_rows(int_of(type.dims[0]));
    v.set_cap_cols(int_of(type.dims[1]));
    v.set_cap_len(v.static_rows() * v.static_cols());
  } else if (type.base == "SArray") {
    const ViewKind leaf = leaf_of_base(type.elem_base);
    if (type.elem_base != "SReal" && type.elem_base != "SInt" &&
        leaf == ViewKind::Flat)
      refuse_cat("declaration of an array of ", type.elem_base);
    if (try_dyn_declare(s)) return;
    if (try_bounded_declare(s)) return;
    v.kind = ViewKind::Array;
    v.leaf = leaf;
    v.is_int = type.elem_base == "SInt";
    v.set_cap_len(1);
    for (const Expr& d : type.dims) {
      const long n = int_of(d);
      v.mut_cap_dims().push_back(n < 0 ? 0 : n);
      v.set_cap_len(v.static_len() * (n < 0 ? 0 : n));
    }
    if (v.cap_dims().size() <= leaf_rank(leaf))
      refuse("array declaration without its leaf extents");
    if (leaf == ViewKind::Matrix) {
      v.set_cap_rows(v.cap_dims()[v.cap_dims().size() - 2]);
      v.set_cap_cols(v.cap_dims().back());
    }
  } else {
    refuse_cat("declaration of type ", type.base);
  }
  if (v.static_len() < 0) v.set_cap_len(0);
  if (v.kind == ViewKind::Matrix) {
    if (v.static_rows() < 0) v.set_cap_rows(0);
    if (v.static_cols() < 0) v.set_cap_cols(0);
    v.set_cap_len(v.static_rows() * v.static_cols());
  }
  const ScopedName decl_key{scopes_.size() - 1, s.decl_id};
  zero_decls_.erase(decl_key);
  adopted_.erase(decl_key);
  if (v.static_len() == 0 && !v.scalar()) {
    const string key = s.decl_id + "#" + to_string(decl_count_[s.decl_id]++);
    const auto learned = local_shapes.find(key);
    if (learned != local_shapes.end() && learned->second.kind == v.kind &&
        learned->second.leaf == v.leaf) {
      const bool is_int = v.is_int;
      v = val_of(learned->second);
      v.is_int = is_int;
      adopted_.insert(decl_key);
      if (v.static_len() != 0)
        bind(kEmptyStatusPrefix + s.decl_id, known_scalar(1.0, false), false);
    } else {
      zero_decls_[decl_key] = ZeroDecl{key,
                                       b_.current_region(),
                                       scopes_.size() - 1,
                                       frames_.size(),
                                       runtime_ifs_,
                                       false};
    }
  }
  const bool var_type =
      !s.decl_data_only && frame().locals && !opts.in_write_array && !v.is_int;
  if (s.has_init && s.init.kind != Expr::Unsupported) {
    Val init = expr(s.init);
    if (!v.is_int) init = to_real(init);
    if (init.scalar() != v.scalar() || init.static_len() != v.static_len() ||
        init.is_int != v.is_int)
      refuse_cat("initializer of ", s.decl_id, " does not match its type");
    copy_view_shape(init, v);
    bind(s.decl_id, init, var_type);
    return;
  }
  if (in_prepare_data_ && frames_.size() == 1 && !s.has_init &&
      prepare_input_names_ && prepare_input_names_->count(s.decl_id) &&
      opts.read_data) {
    DataMap::Entry entry;
    if (opts.read_data(s.decl_id, &entry)) {
      Val hydrated = v;
      if (bind_read_data_value(s.decl_id, s.decl_id, entry, &hydrated, false)) {
        bind(s.decl_id, std::move(hydrated), var_type);
        return;
      }
    }
  }
  bind(s.decl_id, filler(v), var_type);
}

void Lowerer::assign(const Stmt& s) {
  if (s.read_transform) refuse("parameter read in a region");
  // The right-hand side first: it may read the caller's value of the name.
  assign_value(s, expr(s.rhs));
}

// The sparsity of csr_extract's results is their size, which must be known
// when the program compiles.
string csr_values_message(const string& name) {
  return name +
         ": the number of nonzero entries depends on the values, so the "
         "matrix must be data";
}

// Scans a known or data-pool matrix in row-major order, matching
// stan::math::csr_extract (x != 0.0, 1-based v and u).
optional<Lowerer::CsrTriple> Lowerer::extract_csr(const Val& raw,
                                                  const string& name) const {
  const Val a = chunk_view(raw);
  if (a.kind != ViewKind::Matrix)
    refuse_cat(name, ": argument must be a matrix");
  if (!a.known && a.static_len() != 0) return nullopt;
  if ((int64_t)a.kv.size() != a.static_len()) return nullopt;
  CsrTriple out;
  out.u.reserve((size_t)a.static_rows() + 1);
  for (int64_t r = 0; r < a.static_rows(); ++r) {
    out.u.push_back((double)(out.w.size() + 1));
    for (int64_t c = 0; c < a.static_cols(); ++c) {
      const double x = a.kv[(size_t)(c * a.static_rows() + r)];
      if (x != 0.0) {
        out.w.push_back(x);
        out.v.push_back((double)(c + 1));
      }
    }
  }
  out.u.push_back((double)(out.w.size() + 1));
  return out;
}

EvalExprOptions Lowerer::base_eval_opts(bool allow_rng, WaRng* rng) const {
  EvalExprOptions ev_opts;
  ev_opts.funs = opts.funs;
  ev_opts.suppress_print = opts.suppress_print;
  ev_opts.propto = frames_.back().propto;
  ev_opts.refuse_propto = true;
  ev_opts.allow_rng = allow_rng;
  ev_opts.rng = rng;
  ev_opts.bind_data = opts.bind_data;
  ev_opts.higher_order = opts.higher_order;
  return ev_opts;
}

bool Lowerer::any_arg_may_contain_bounded(const Expr& e,
                                          bool include_1d_slices) {
  for (const Expr& a : e.args)
    if (may_contain_bounded(a, include_1d_slices)) return true;
  return false;
}

optional<Lowerer::CsrTriple> Lowerer::extract_csr_expr(const Expr& mat_expr,
                                                       const string& name) {
  // Bare variables emit no IR ops; scan directly from known/data_pool values.
  if (mat_expr.kind == Expr::Var) {
    const Val arg = expr(mat_expr);
    return extract_csr(arg, name);
  }
  const bool effectful = expr_has_observable_effects(mat_expr, opts.funs);
  const auto eval_csr = [&](bool allow_rng, decltype(prepare_rng_) rng,
                            bool* used_rng_out) -> optional<CsrTriple> {
    Expr literal = mat_expr;
    if (!literalize_locals(&literal)) return nullopt;
    EvalExprResult ev = eval_mir_expr(literal, base_eval_opts(allow_rng, rng));
    if (used_rng_out && ev.used_rng) *used_rng_out = true;
    if (!ev.ok || ev.view.kind != ViewKind::Matrix) return nullopt;
    Val evaluated = val_of(ev.view);
    evaluated.known = true;
    evaluated.kv = std::move(ev.values);
    return extract_csr(evaluated, name);
  };
  if (!effectful && mat_expr.data_only) {
    const bool defer_error_to_split =
        in_prepare_data_ && !opts.fold_reals &&
        (used_rng_ || has_observable_ir_effect(m_));
    try {
      if (optional<CsrTriple> csr = eval_csr(false, nullptr, nullptr))
        return csr;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception&) {
      if (defer_error_to_split) return nullopt;
      throw;
    }
  }
  if (effectful && in_prepare_data_) {
    // In prepare_data, evaluate an effectful CSR matrix expression only once
    // preceding statements have flushed (the single-statement fold_reals retry
    // at top level with no earlier unexecuted effects in this statement),
    // memoizing across lowering restarts so effects execute at most once.
    // Outside prepare_data, never execute effects speculatively at compile
    // time.
    if (!opts.fold_reals || !mat_expr.data_only || !at_top_region() ||
        used_rng_ || has_observable_ir_effect(m_))
      return nullopt;
    if (csr_memo_ && csr_memo_cursor_ < csr_memo_->size())
      return (*csr_memo_)[csr_memo_cursor_++];
    optional<CsrTriple> csr = eval_csr(
        opts.allow_rng && prepare_rng_ != nullptr, prepare_rng_, &used_rng_);
    if (csr && csr_memo_) {
      csr_memo_->push_back(*csr);
      ++csr_memo_cursor_;
    }
    return csr;
  }
  const Val arg = expr(mat_expr);
  return extract_csr(arg, name);
}

void Lowerer::multi_assign(const Stmt& s) {
  const Expr& call = s.rhs;
  if (call.kind != Expr::FunApp)
    refuse_cat("assignment of several results from ", call.name);
  vector<Val> values;
  if (call.name == "csr_extract" && call.fn_lib == Expr::Lib::StanLib &&
      call.args.size() == 1) {
    if (s.fn_args.size() != 3)
      refuse("csr_extract returned the wrong number of values");
    if (optional<CsrTriple> csr = extract_csr_expr(call.args[0], call.name)) {
      values = {make_csr_part_val(std::move(csr->w), false),
                make_csr_part_val(std::move(csr->v), true),
                make_csr_part_val(std::move(csr->u), true)};
    }
  }
  if (!values.empty()) {
  } else if (call.name == "csr_extract" && call.fn_lib == Expr::Lib::StanLib) {
    refuse(csr_values_message(call.name));
  } else if (call.fn_lib != Expr::Lib::UserDefined) {
    const BuiltinSpec* matrix = shaped_builtin_spec(
        call.name, call.args.size(), BuiltinShapePolicy::MatrixOp);
    if (!matrix) refuse_cat("assignment of several results from ", call.name);
    (void)matrix_builtin(call, *matrix, &values);
  } else {
    const mir::FunDef& f = user_function(call);
    if (f.results.size() != s.fn_args.size())
      refuse_cat("assignment of ", to_string(f.results.size()), " results to ",
                 to_string(s.fn_args.size()), " variables");
    (void)user_call(call, f, true);
    values = results_;
  }
  if (values.size() != s.fn_args.size())
    refuse_cat(call.name, " returned the wrong number of values");
  // Stan evaluates the call, then assigns each result left to right.
  for (size_t k = 0; k < values.size(); ++k) {
    const Expr& target = s.fn_args[k];
    Stmt one;
    one.kind = Stmt::Assignment;
    one.raw = s.raw;
    if (target.kind == Expr::Var) {
      one.lhs = target.name;
    } else if (target.kind == Expr::Indexed) {
      vector<const Expr*> idxs;
      const Expr* base = unwrap_indexed(&target, &idxs, true);
      if (!base || base->kind != Expr::Var || base->name.empty())
        refuse("assignment of several results to a non-variable target");
      one.lhs = base->name;
      for (const Expr* ix : idxs) one.lhs_idx.push_back(*ix);
    } else {
      refuse("assignment of several results to a non-variable target");
    }
    assign_value(one, values[k]);
  }
}

void Lowerer::assign_value(const Stmt& s, Val rhs) {
  // A whole assignment in the region's straight-line code does not read the
  // caller's value, so the name need not be a live-in.
  const bool straight =
      frames_.size() == 1 && runtime_ifs_ == 0 && at_top_region();
  // stanc's C++ drops the indexes of `x[:] = y` and `x[:, :] = y` when every
  // one is `:`, so stan::model::assign assigns x whole: an empty x takes
  // y's size (Lower_stmt.ml, Index.every_index_is_all).
  const bool whole =
      std::all_of(s.lhs_idx.begin(), s.lhs_idx.end(),
                  [](const Expr& i) { return i.kind == Expr::IndexAll; });
  size_t target_level = 0;
  Binding* target = find_local(s.lhs, &target_level, /*mark_read=*/!whole);
  if (!target && frames_.size() == 1)
    target = extern_binding(s.lhs, !(whole && straight));
  if (!target) refuse_cat("assignment to unknown variable ", s.lhs);
  bool outer = frames_.size() == 1 && scopes_.front().count(s.lhs) != 0;
  for (size_t k = 1; outer && k < scopes_.size(); ++k)
    if (scopes_[k].count(s.lhs)) outer = false;
  if (outer && std::find(assigned_outer.begin(), assigned_outer.end(), s.lhs) ==
                   assigned_outer.end())
    assigned_outer.push_back(s.lhs);
  const Val base = target->val;
  if (!base.is_int) rhs = to_real(rhs);
  if (rhs.is_int != base.is_int)
    refuse_cat("assignment of a real to the integer ", s.lhs);
  if (try_dyn_assign(s, target, base, rhs)) return;
  if (try_bounded_assign(s, target, base, rhs)) return;
  if (whole) {
    // A vector replaces a vector and a row vector a row vector; the MIR is
    // malformed otherwise (stanc rejects the program).
    if (is_vec_or_row(base.kind) && is_vec_or_row(rhs.kind) &&
        rhs.kind != base.kind)
      refuse_cat("assignment logical view mismatch for ", s.lhs);
    if (base.static_len() == 0 && !base.scalar() && rhs.static_len() != 0) {
      const auto zd =
          outer ? zero_decls_.end() : zero_decls_.find({target_level, s.lhs});
      const bool local = zd != zero_decls_.end();
      // stan::model::assign checks the extents that the destination has
      // before it takes the value's: an array[2] of empty matrices still
      // needs two.
      const string message = whole_assign_message(s.lhs, base, rhs);
      if (local && !message.empty()) {
        defer_invalid(message);
        return;
      }
      if (local) {
        if (rhs.kind != base.kind || rhs.leaf != base.leaf ||
            (base.kind == ViewKind::Array &&
             rhs.static_dims().size() != base.static_dims().size()))
          refuse_cat("assignment to ", s.lhs, " changes its type");
        if (local && !zd->second.read &&
            zd->second.scope_level == target_level &&
            zd->second.frame_depth == frames_.size() &&
            zd->second.region == b_.current_region() &&
            zd->second.runtime_ifs == runtime_ifs_) {
          target->val = rhs;
          zero_decls_.erase(zd);
          note_assigned(s.lhs);
          return;
        }
        OuterValue view = outer_of(rhs);
        view.static_var = target->var_type;
        throw AdoptShape{local ? zd->second.key : s.lhs, view, local};
      }
    }
    if (rhs.scalar() != base.scalar())
      refuse_cat("assignment to ", s.lhs, " changes its size");
    if (rhs.static_len() != base.static_len() || !same_shape(rhs, base)) {
      // A size that an earlier assignment chose (AdoptShape) is not Stan's:
      // Stan resizes an empty container, so this one takes two sizes.
      // Once an assignment of the adopted size has run on every path to
      // this one (its empty status is known 0), the container holds that
      // size here as in Stan, and Stan's check below applies.
      const bool adopted = !outer && adopted_.count({target_level, s.lhs}) != 0;
      const Binding* status = adopted ? empty_status(s.lhs) : nullptr;
      const bool sized = status && status->val.known && status->val.scalar() &&
                         status->val.kv[0] == 0.0;
      if (adopted && !sized)
        refuse_cat(s.lhs, " is given containers of different sizes");
      // stan::model::assign rejects this when the statement runs, which in
      // a region may be never.
      const string message = whole_assign_message(s.lhs, base, rhs);
      if (!message.empty()) {
        defer_invalid(message);
        return;
      }
      if (rhs.static_len() != base.static_len() ||
          (base.static_len() != 0 && assign_dims(rhs) != assign_dims(base)))
        refuse_cat("assignment to ", s.lhs, " changes its size");
    }
    Val v = rhs;
    // stan::model::assign copies the value once its checks pass, so a
    // destination with no cells takes the extents of a value with none
    // (`array[2] matrix[0, 0] x = ...` holding two 0 x 3 matrices). Cells
    // keep the destination's view.
    if (base.static_len() != 0 || rhs.kind != base.kind ||
        rhs.leaf != base.leaf)
      copy_view_shape(v, base);
    target->val = v;
    note_assigned(s.lhs);
    return;
  }
  require_assigned(s.lhs);
  const bool narrow_rhs =
      !base.is_bounded() && rhs.is_bounded() && !rhs.scalar();
  const Selection sel =
      select(base, s.lhs_idx, true, &s.lhs, narrow_rhs ? nullptr : &rhs);
  if (sel.size_rejected) return;
  target = lookup(s.lhs);
  if (narrow_rhs) {
    optional<Val> narrowed = narrow_bounded_rhs(s.lhs, sel, rhs);
    if (!narrowed) return;
    rhs = std::move(*narrowed);
  }
  const int64_t cells = (int64_t)sel.offsets.size();
  // Single indexes into an array's axes select one element, which
  // stan::model::assign then assigns whole, or with `:` for each of a
  // vector or matrix leaf's remaining axes (its index_omni overloads): the
  // sizes are compared axis by axis, not only their number of cells.
  if (base.kind == ViewKind::Array && !sel.collapsed && !rhs.scalar()) {
    const size_t depth = array_dims(base).size() - leaf_rank(base.leaf);
    size_t singles = 0;
    while (singles < s.lhs_idx.size() &&
           s.lhs_idx[singles].kind == Expr::IndexSingle)
      ++singles;
    bool omni_rest = singles > 0 && singles <= depth;
    for (size_t k = singles; k < s.lhs_idx.size(); ++k)
      omni_rest = omni_rest && s.lhs_idx[k].kind == Expr::IndexAll;
    string message;
    if (omni_rest && singles == s.lhs_idx.size()) {
      message = whole_assign_message(s.lhs, sel.shape, rhs);
    } else if (omni_rest && singles == depth &&
               s.lhs_idx.size() - singles <= leaf_rank(base.leaf)) {
      const AssignLeaf leaf = base.leaf == ViewKind::Matrix ? AssignLeaf::Matrix
                              : base.leaf == ViewKind::RowVector
                                  ? AssignLeaf::RowVector
                                  : AssignLeaf::Vector;
      const vector<int64_t> src =
          rhs.kind == ViewKind::Matrix
              ? vector<int64_t>{rhs.static_rows(), rhs.static_cols()}
          : leaf == AssignLeaf::Matrix ? vector<int64_t>{}
                                       : vector<int64_t>{rhs.static_len()};
      message =
          omni_assign_size_mismatch(s.lhs, leaf, assign_dims(sel.shape), src);
    }
    if (!message.empty()) {
      defer_invalid(message);
      return;
    }
  }
  if (sel.collapsed) {
    if (!rhs.scalar()) refuse("assignment of a container to one element");
  } else if (rhs.scalar()) {
    refuse_cat("assignment of a scalar to a slice of ", s.lhs);
  } else if (rhs.static_len() != cells) {
    defer_invalid(slice_assign_message(s.lhs, base, s.lhs_idx, sel, rhs));
    return;
  }
  if (cells == 0) return;
  // Fold an assignment of known values into a known container.
  if (base.known && rhs.known && !sel.shift.valid() &&
      !sel.cell_shift.valid()) {
    Val v = base;
    for (int64_t k = 0; k < cells; ++k)
      v.kv[(size_t)sel.offsets[(size_t)k]] =
          rhs.kv[sel.collapsed ? 0 : (size_t)k];
    target->val = v;
    return;
  }
  if (base.scalar()) refuse("indexed assignment to a scalar");
  ValueId x = materialize(base);
  const ValueId r = sel.collapsed ? ValueId{} : materialize(rhs);
  // A slice of many cells at static or uniformly-shifted offsets: one op
  // instead of an insert per cell.
  if (!sel.collapsed && !sel.cell_shift.valid() && cells >= 2 &&
      m_.type(r).size() == cells && cells <= m_.type(x).size()) {
    bool run = true;
    for (int64_t k = 1; run && k < cells; ++k)
      run = sel.offsets[(size_t)k] == sel.offsets[0] + k;
    if (run && !sel.shift.valid() && cells == base.static_len() &&
        sel.offsets[0] == 0) {
      target->val = with_value(base, r);
      return;
    }
    if (run &&
        (sel.shift.valid() || (!base.is_int && cells >= kSliceGatherMin))) {
      const ValueId off0 = i32_k(b_, sel.offsets[0]);
      const ValueId start = !sel.shift.valid() ? off0
                            : sel.offsets[0] == 0
                                ? sel.shift
                                : i32_add(b_, off0, sel.shift);
      target->val = with_value(base, b_.insert_run(x, start, r));
      return;
    }
  }
  // A slice of many cells at static or uniformly-shifted offsets: one op
  // instead of an insert per cell. Repeated static offsets take a gather from
  // the old values followed by the new ones, where a later cell wins over an
  // earlier one at the same offset, as it does when the inserts run in order.
  if (!sel.collapsed && !sel.cell_shift.valid() && !base.is_int &&
      cells >= kSliceGatherMin) {
    bool distinct = true;
    {
      vector<int64_t> at = sel.offsets;
      std::sort(at.begin(), at.end());
      distinct = std::adjacent_find(at.begin(), at.end()) == at.end();
    }
    if (sel.shift.valid()) {
      if (distinct) {
        target->val = with_value(base, b_.insert(x, {offset_vector(sel)}, r));
        return;
      }
    } else {
      const int64_t len = base.static_len();
      vector<int32_t> from((size_t)len);
      for (int64_t j = 0; j < len; ++j) from[(size_t)j] = (int32_t)j;
      bool whole = cells == len, identity = whole;
      for (int64_t k = 0; k < cells; ++k) {
        const int64_t at = sel.offsets[(size_t)k];
        if (at < 0 || at >= len) refuse("internal: slice offset out of range");
        from[(size_t)at] = (int32_t)(len + k);
      }
      for (int64_t j = 0; whole && j < len; ++j) {
        whole = from[(size_t)j] >= len;
        identity = identity && from[(size_t)j] == len + j;
      }
      // Distinct offsets: one multi-index Insert writes the cells, and
      // coalesce_versions lets it update x in place, so the cost follows the
      // slice, not the container.
      ValueId y;
      if (identity) {
        y = r;
      } else if (whole) {
        for (int32_t& f : from) f -= (int32_t)len;
        y = b_.gather(r, b_.constant_ivec(from));
      } else if (distinct) {
        vector<int32_t> at;
        at.reserve((size_t)cells);
        for (int64_t k = 0; k < cells; ++k)
          at.push_back((int32_t)sel.offsets[(size_t)k]);
        y = b_.insert(x, {b_.constant_ivec(at)}, r);
      } else {
        y = b_.gather(b_.concat({x, r}), b_.constant_ivec(from));
      }
      target->val = with_value(base, y);
      return;
    }
  }
  for (int64_t k = 0; k < cells; ++k) {
    ValueId at = b_.constant_i32((int32_t)sel.offsets[(size_t)k]);
    if (sel.shift.valid()) at = i32_add(b_, at, sel.shift);
    if (sel.cell_shift.valid())
      at = i32_add(b_, at, b_.extract(sel.cell_shift, {i32_k(b_, k)}));
    ValueId value;
    if (sel.collapsed) {
      value = materialize(rhs);
      if (rhs.is_int) value = to_f64(b_, value);
    } else {
      value = b_.extract(r, {i32_k(b_, k)});
    }
    x = b_.insert(x, {at}, value);
  }
  target->val = with_value(base, x);
}

void Lowerer::target_add(const Stmt& s) {
  if (m_.functions[fn_].role == FunctionRole::Callback)
    refuse("target += in a callback");
  // CmdStan's write_array runs with jacobian__ = false, as does log_prob
  // without the Jacobian, and skips `jacobian +=` without evaluating the
  // term.
  if (s.jacobian) {
    if (!opts.in_write_array) jacobian_terms_ = true;
    if (opts.in_write_array || !opts.include_jacobian) return;
  }
  const Val v = to_real(expr(s.target));
  if (!v.scalar() && v.static_len() == 0) return;
  // write_array runs an _lp function's `target +=` against a local
  // accumulator, which target() reads and which is then discarded; the
  // term is still evaluated, so that its errors are raised.
  const auto add_term = [&](const Val& term) {
    if (opts.in_write_array) {
      if (track_target_) track_target_delta(term, materialize(term));
      return;
    }
    add_to_target(term);
  };
  if (v.scalar()) return add_term(v);
  // Stan's accumulator adds a vector, row vector or matrix as one term,
  // its sum, and an array of containers as one sum per element. log_prob's
  // (rev/fun/accumulator.hpp) also adds an array of reals as its sum;
  // write_array's (prim) adds its elements one at a time. Each sum adds its
  // values as the sum builtin does: compensated without autodiff.
  const bool doubles = opts.in_write_array || s.target.data_only;
  const SumGrouping grouping =
      doubles ? SumGrouping::Compensated : SumGrouping::InOrder;
  if (v.kind != ViewKind::Array) return add_term(sum(v, false, grouping));
  const size_t rank = leaf_rank(v.leaf);
  if (rank == 0)
    return add_term(opts.in_write_array ? v : sum(v, false, grouping));
  int64_t unit = 1;
  for (size_t d =
           v.static_dims().size() - std::min(rank, v.static_dims().size());
       d < v.static_dims().size(); ++d)
    unit *= v.static_dims()[d];
  if (unit <= 0 || v.static_len() % unit != 0)
    refuse("target +=: array of containers with a ragged layout");
  // write_array evaluated the term above; when nothing reads target(),
  // the per-element sums have no observable effect.
  if (opts.in_write_array && !track_target_) return;
  if (!doubles && unit <= kPlainSumMax) {
    // A var sum of at most kPlainSumMax values adds them in order, as
    // OP_SEGMENT_SUM adds each segment; TargetAdd then adds the sums one
    // term at a time. One kernel instead of a sum per element keeps the
    // program small for a long array.
    vector<int32_t> offsets;
    offsets.reserve((size_t)(v.static_len() / unit) + 1);
    for (int64_t at = 0; at <= v.static_len(); at += unit)
      offsets.push_back((int32_t)at);
    Val sums;
    sums.kind = ViewKind::Vector;
    sums.leaf = ViewKind::Vector;
    sums.set_cap_len(v.static_len() / unit);
    sums.set_cap_rows(sums.static_len());
    sums.set_cap_cols(1);
    return add_term(kernel(OP_SEGMENT_SUM, {v}, sums, 0, 0x1,
                           std::move(offsets), "target"));
  }
  const ValueId x = materialize(v);
  for (int64_t at = 0; at < v.static_len(); at += unit) {
    Val part;
    part.kind = ViewKind::Vector;
    part.leaf = ViewKind::Vector;
    part.set_cap_len(unit);
    part.set_cap_rows(unit);
    part.set_cap_cols(1);
    part.v = b_.gather_run(x, i32_k(b_, at), (int32_t)unit);
    add_term(sum(part, false, grouping));
  }
}

void Lowerer::add_to_target(const Val& v) {
  const ValueId x = materialize(v);
  b_.target_add(x);
  if (track_target_) track_target_delta(v, x);
}

// The target so far, for target(): TargetAdd adds the elements one at a
// time, in order.
void Lowerer::track_target_delta(const Val& v, ValueId x) {
  Binding& delta = scopes_.front()[kTargetDelta];
  ValueId acc = materialize(delta.val);
  if (v.scalar()) {
    acc = b_.binary(BinaryOp::Add, acc, x);
  } else {
    for (int64_t k = 0; k < v.static_len(); ++k)
      acc = b_.binary(BinaryOp::Add, acc, b_.extract(x, {i32_k(b_, k)}));
  }
  delta.val = with_value(known_scalar(0.0, false), acc);
}

void Lowerer::read_param(const Stmt& s) {
  ParamRead pr;
  if (!opts.read_param(s, &pr))
    refuse_cat("parameter ", s.decl_id, " has no free values");
  if (!pr.gather.empty()) {
    if ((int64_t)pr.gather.size() != pr.raw_len)
      refuse_cat("parameter ", s.decl_id, ": gather does not match its length");
    for (int32_t at : pr.gather)
      if (at < 0 || at >= opts.params_len)
        refuse_cat("parameter ", s.decl_id, " reads past the free values");
  } else if (pr.offset < 0 || pr.raw_len < 0 ||
             pr.offset + pr.raw_len > opts.params_len) {
    refuse_cat("parameter ", s.decl_id, " reads past the free values");
  }
  if (!at_top_region()) refuse("parameter read under control flow");
  // The free values: a window of the parameter live-in.
  Val raw;
  raw.set_cap_len(pr.raw_len);
  if (pr.raw_len == 0) {
    raw.kind = ViewKind::Vector;
    raw.known = true;
  } else if (!pr.gather.empty()) {
    if (pr.raw_len == 1 && pr.con.kind == ViewKind::Flat) {
      raw.v = b_.extract(params_in_, {b_.constant_i32(pr.gather[0])});
    } else {
      raw.kind = ViewKind::Vector;
      bool run = pr.raw_len > 1;
      for (int64_t k = 1; run && k < pr.raw_len; ++k)
        run = pr.gather[(size_t)k] == pr.gather[0] + (int32_t)k;
      if (run) {
        raw.v = b_.gather_run(params_in_, b_.constant_i32(pr.gather[0]),
                              (int32_t)pr.raw_len);
      } else {
        raw.v = b_.gather(params_in_, b_.constant_ivec(pr.gather));
      }
    }
  } else if (opts.params_len == 1) {
    raw.v = params_in_;
  } else {
    const bool scalar = pr.raw_len == 1 && pr.con.kind == ViewKind::Flat;
    if (!scalar) raw.kind = ViewKind::Vector;
    raw.v = slice_vec(b_, params_in_, opts.params_len, pr.offset, pr.raw_len,
                      scalar);
  }
  Val con = val_of(pr.con);
  const bool var_type = !opts.in_write_array;
  if (pr.opcode == 0) {
    if (pr.raw_len != (con.scalar() ? 1 : con.static_len()))
      refuse_cat("parameter ", s.decl_id, ": identity read changes its length");
    con.v = raw.v;
    con.known = raw.known;
    con.kv = raw.kv;
  } else if (con.static_len() == 0 && !con.scalar() && pr.args.empty()) {
    con.known = true;
    con.kv.clear();
  } else {
    vector<ValueId> ins{materialize(raw)};
    vector<int64_t> lens{pr.raw_len};
    vector<Val> bounds;
    for (size_t k = 0; k < pr.args.size(); ++k) {
      const Val a = pr.args[k] ? to_real(expr(*pr.args[k]))
                               : known_scalar(pr.constants.at(k), false);
      ins.push_back(materialize(a));
      lens.push_back(a.scalar() ? 1 : a.static_len());
      bounds.push_back(chunk_view(a));
    }
    const int64_t out_len = con.scalar() ? 1 : con.static_len();
    // Data and literal bounds are the same on every gradient: check them
    // and take log(ub - lb) once, here. chunk_view reads data vectors.
    vector<double> log_diff;
    if (pr.opcode == OP_CONSTRAIN_LU && bounds.size() == 2 && bounds[0].known &&
        bounds[1].known &&
        constant_lub_log_diff(bounds[0].kv.data(), (int64_t)bounds[0].kv.size(),
                              bounds[1].kv.data(), (int64_t)bounds[1].kv.size(),
                              out_len, &log_diff)) {
      Val ld = known_scalar(log_diff[0], false);
      if (log_diff.size() > 1) {
        ld.kind = ViewKind::Vector;
        ld.set_cap_len((int64_t)log_diff.size());
        ld.kv = std::move(log_diff);
      }
      ins.push_back(materialize(ld));
      lens.push_back(ld.scalar() ? 1 : ld.static_len());
    }
    const vector<ValueId> ys = emit_bound_kernel(
        b_, pr.opcode, pr.variant, ins, lens, out_len, pr.idata, nullptr,
        "parameter " + s.decl_id + ": constrain kernel is unavailable", false,
        con.scalar(), true, false, [&](const string& msg) { refuse(msg); });
    con.v = ys[0];
    con.known = false;
    con.kv.clear();
    if (!opts.in_write_array) jacobian_terms_ = true;
    if (!opts.in_write_array && opts.include_jacobian) {
      const ValueId jv =
          jac_sum_ ? b_.binary(BinaryOp::Add, materialize(*jac_sum_), ys[1])
                   : ys[1];
      jac_sum_ = with_value(known_scalar(0.0, false), jv);
    }
  }
  con.is_int = false;
  bind(s.decl_id, con, var_type);
  param_vals_.push_back(con);
}

void Lowerer::write_param(const Stmt& s) {
  if (s.fn_args.size() != 1) refuse("FnWriteParam arity");
  if (!at_top_region()) refuse("an output column written under control flow");
  WriteColumn col;
  col.raw = s.raw;
  vector<int64_t> ixs;
  vector<const Expr*> raw_ixs;
  const Expr* base = unwrap_indexed(&s.fn_args[0], &raw_ixs);
  // Preserve the outermost/rightmost-first evaluation and error order.
  for (auto it = raw_ixs.rbegin(); it != raw_ixs.rend(); ++it) {
    if ((*it)->kind != Expr::IndexSingle)
      refuse("FnWriteParam under a non-scalar index");
    ixs.push_back(int_of((*it)->args[0]));
  }
  if (base->kind == Expr::Var) col.base = base->name;
  col.index.assign(ixs.rbegin(), ixs.rend());
  const Expr& t = s.fn_args[0];
  col.naming =
      mir::language_scalar(t) || mir::is_unsized(t, UnsizedLeaf::Complex)
          ? WriteColumn::Naming::Scalar
      : mir::is_unsized(t, UnsizedLeaf::Matrix)
          ? WriteColumn::Naming::Matrix
          : WriteColumn::Naming::Container;
  const Val v = expr(s.fn_args[0]);
  col.view = outer_of(v);
  columns_.push_back(v);
  column_info_.push_back(std::move(col));
}

bool Lowerer::bind_read_data_value(const string& name, const string& key,
                                   const DataMap::Entry& entry, Val* v,
                                   bool strict) {
  const int64_t expected_len = v->scalar() ? 1 : v->static_len();
  vector<double> vals;
  if (v->is_int) {
    if (!entry.i.empty()) {
      vals.assign(entry.i.begin(), entry.i.end());
    } else if (!entry.r.empty()) {
      if (strict)
        refuse_cat("integer data variable ", key, " has non-integer values");
      return false;
    }
  } else {
    if (!entry.r.empty())
      vals = entry.r;
    else if (!entry.i.empty())
      vals.assign(entry.i.begin(), entry.i.end());
  }
  if ((int64_t)vals.size() != expected_len) {
    if (strict)
      refuse("data variable " + key + " has " + to_string(vals.size()) +
             " values, expected " + to_string(expected_len));
    return false;
  }
  if (v->kind == ViewKind::Array && v->static_dims().size() > 1 &&
      !vals.empty()) {
    const size_t outer_rank =
        v->static_dims().size() - (v->leaf == ViewKind::Matrix ? 2u : 0u);
    vals = graph_container_order(vals, v->static_dims(), outer_rank);
  }
  if (vals.empty() || v->scalar() || v->is_int || opts.fold_reals) {
    v->known = true;
    v->kv = std::move(vals);
    v->v = ValueId{};
    return true;
  }
  if (!at_top_region()) {
    if (strict) refuse("FnReadData under control flow");
    return false;
  }
  const int64_t at = (int64_t)m_.data_pool.size();
  m_.data_pool.insert(m_.data_pool.end(), vals.begin(), vals.end());
  v->v = b_.data(Type::vec((int32_t)v->static_len()), at);
  v->known = false;
  v->kv.clear();
  set_data_binding(v->v.v, name, at);
  return true;
}

void Lowerer::prepare_read_data(const Stmt& s) {
  require_read_data_args(s);
  const string& name = s.fn_args[0].name;
  const string& key = s.fn_args[2].lit_s;
  if (!opts.read_data) refuse("FnReadData unavailable");
  DataMap::Entry entry;
  if (!opts.read_data(key, &entry)) refuse_cat("unknown data variable ", key);
  size_t level = 0;
  Binding* b = find_local(name, &level);
  if (!b) refuse_cat("no variable was declared for ", name);
  zero_decls_.erase({level, name});
  bind_read_data_value(name, key, entry, &b->val, true);
}

void Lowerer::init_read_data(const Stmt& s) {
  require_read_data_args(s);
  const string& name = s.fn_args[0].name;
  const string& key = s.fn_args[2].lit_s;
  const auto found = init_params_by_name_.find(name);
  const TransformInitsParam* param =
      found != init_params_by_name_.end() ? found->second : nullptr;
  if (!param) {
    const auto by_key = init_params_by_key_.find(key);
    if (by_key != init_params_by_key_.end()) param = by_key->second;
  }
  if (!param) refuse_cat("unknown data variable ", key);
  size_t level = 0;
  Binding* b = find_local(name, &level);
  if (!b) refuse_cat("no constrained variable was declared for ", name);
  Val& v = b->val;
  v.is_int = false;
  zero_decls_.erase({level, name});
  if (param->omitted) {
    // Keep declared shape in scopes_ (for size/rows/cols queries) and defer
    // constraining until a live read.
    v.known = true;
    v.kv.assign((size_t)(v.scalar() ? 1 : v.static_len()), 0.0);
    v.v = ValueId{};
    init_deferred_entry(name, level, v);
    return;
  }
  const int64_t expected_len = v.scalar() ? 1 : v.static_len();
  if (expected_len != param->constrained_len)
    refuse_cat(name, " declared ", to_string(expected_len),
               " constrained values, expected ",
               to_string(param->constrained_len));
  if (param->constrained_len == 0) {
    v.known = true;
    v.kv.clear();
    v.v = ValueId{};
    return;
  }
  v.v = slice_vec(b_, init_supplied_in_, init_total_supplied_,
                  param->supplied_offset, param->constrained_len, v.scalar());
  v.known = false;
  v.kv.clear();
}

void Lowerer::init_write_param(const Stmt& s) {
  if (!at_top_region()) refuse("a free write under control flow");
  const Expr* written = s.fn_args.empty() ? nullptr : &s.fn_args[0];
  while (written && written->kind == Expr::Indexed && !written->args.empty())
    written = &written->args[0];
  if (written == nullptr || written->kind != Expr::Var)
    refuse("a free write does not name its parameter");
  const string& name = written->name;
  const auto found = init_params_by_name_.find(name);
  if (found == init_params_by_name_.end())
    refuse_cat("the init section writes unknown parameter ", name);
  const TransformInitsParam& whole = *found->second;
  const auto dims_product = [](const vector<int64_t>& dims) {
    int64_t n = 1;
    for (int64_t d : dims) n *= d;
    return n;
  };

  if (whole.omitted) {
    TransformInitsParam p = whole;
    vector<int64_t> indices;
    if (written != &s.fn_args[0]) {
      vector<const Expr*> raw_ixs;
      (void)unwrap_indexed(&s.fn_args[0], &raw_ixs);
      for (const Expr* idx : raw_ixs) {
        if (idx->kind != Expr::IndexSingle || idx->args.empty())
          refuse_cat("unexpected index kind in free write for ", name);
        indices.push_back(int_of(idx->args[0]));
      }
      if (indices.size() > whole.dims.size())
        refuse_cat("too many indices in free write for ", name);
      p.dims.assign(whole.dims.begin() + (ptrdiff_t)indices.size(),
                    whole.dims.end());
      p.constrained_len = dims_product(p.dims);
      p.leaf_rank = std::min<int>(whole.leaf_rank, (int)p.dims.size());
    }
    const auto [leaf_dims, inner_con, inner_free, batches] =
        init_leaf_metrics(p, s.write_transform->kind);
    const int64_t base = init_free_cursor_;
    const int64_t n_free = batches * inner_free;
    if (base + n_free > init_total_free_)
      refuse_cat("fallback_q exhausted while initializing ", name);
    init_free_cursor_ += n_free;
    ValueId slice;
    if (n_free > 0) {
      slice = slice_vec(b_, init_fallback_in_, init_total_free_, base, n_free,
                        false);
      init_outputs_.push_back({slice, n_free});
    }
    auto dit = deferred_inits_.find(name);
    if (dit == deferred_inits_.end()) {
      size_t level = 0;
      Binding* b = find_local(name, &level);
      if (!b) refuse_cat("no constrained variable was declared for ", name);
      init_deferred_entry(name, level, b->val);
      dit = deferred_inits_.find(name);
    }
    dit->second.slices.push_back(DeferredInitSlice{
        std::move(p), &whole, &*s.write_transform, std::move(indices), slice,
        batches, inner_con, inner_free});
    return;
  }

  TransformInitsParam p = whole;
  Val val;
  if (written == &s.fn_args[0]) {
    Binding* b = find_local(name);
    if (!b) refuse_cat("no constrained value was built for ", name);
    val = b->val;
  } else {
    val = expr(s.fn_args[0]);
    p.dims = dims_of_val(val);
    p.constrained_len = val.scalar() ? 1 : val.static_len();
    p.leaf_rank = std::min<int>(whole.leaf_rank, (int)p.dims.size());
  }
  const int64_t got_len = val.scalar() ? 1 : val.static_len();
  if (got_len != p.constrained_len)
    refuse_cat(name, " built ", to_string(got_len),
               " constrained values, expected ", to_string(p.constrained_len));

  vector<Val> bounds;
  bounds.reserve(s.write_transform->args.size());
  for (const Expr& e : s.write_transform->args)
    bounds.push_back(to_real(expr(e)));

  const auto [leaf_dims, inner_con, inner_free, batches] =
      init_leaf_metrics(p, s.write_transform->kind);
  const int64_t n_free = batches * inner_free;
  if (init_free_cursor_ + n_free > init_total_free_)
    refuse_cat("the init section exceeded expected free values while writing ",
               name);
  init_free_cursor_ += n_free;
  if (batches == 0 || inner_con == 0) return;

  auto spec = make_init_spec(s.write_transform->kind, leaf_dims, batches,
                             inner_con, inner_free, name);

  vector<ValueId> ins{materialize(val)};
  vector<int64_t> lens{p.constrained_len};
  pack_ins_lens(bounds, ins, lens, true, name);
  const int64_t out_len = n_free > 0 ? n_free : 1;
  const ValueId y = emit_bound_kernel(
      b_, OP_INIT_UNCONSTRAIN, 0, ins, lens, out_len, {}, std::move(spec),
      "init unconstrain kernel is unavailable", false, n_free <= 0, false, true,
      [&](const string& msg) { refuse(msg); })[0];
  if (n_free > 0) init_outputs_.push_back({y, n_free});
}

void Lowerer::init_deferred_entry(const string& name, size_t level,
                                  const Val& shape) {
  DeferredInit& di = deferred_inits_[name];
  di.scope_level = level;
  di.shape = shape;
  di.shape.known = false;
  di.shape.kv.clear();
  di.slices.clear();
  di.materializing = false;
}

Val Lowerer::materialize_deferred_init(const string& name) {
  const bool at_top = at_top_region();
  if (!at_top) {
    const auto cached =
        deferred_region_cache_.find({b_.current_region(), name});
    if (cached != deferred_region_cache_.end()) return cached->second;
  }
  auto dit = deferred_inits_.find(name);
  if (dit == deferred_inits_.end())
    refuse_cat("no constrained variable was declared for ", name);
  if (dit->second.materializing)
    refuse_cat("cyclic parameter bound dependency involving ", name);
  const size_t scope_level = dit->second.scope_level;
  const Val shape = dit->second.shape;
  vector<DeferredInitSlice> slices;
  if (at_top) {
    slices = std::move(dit->second.slices);
    dit->second.slices.clear();
  } else {
    slices = dit->second.slices;
  }
  struct Guard {
    std::map<string, DeferredInit>& map;
    const string& key;
    ~Guard() {
      auto it = map.find(key);
      if (it != map.end()) it->second.materializing = false;
    }
  } guard{deferred_inits_, name};
  dit->second.materializing = true;

  const auto constrain_slice = [&](const DeferredInitSlice& sl,
                                   bool want_scalar) -> ValueId {
    vector<Val> bounds;
    bounds.reserve(sl.transform->args.size());
    for (const Expr& e : sl.transform->args) bounds.push_back(to_real(expr(e)));
    vector<int64_t> leaf_dims(sl.p.dims.end() - sl.p.leaf_rank,
                              sl.p.dims.end());
    auto spec = make_init_spec(sl.transform->kind, std::move(leaf_dims),
                               sl.batches, sl.inner_con, sl.inner_free, name);
    const int64_t n_free = sl.batches * sl.inner_free;
    vector<ValueId> ins{n_free > 0 ? sl.fallback_slice : b_.constant(0.0)};
    vector<int64_t> lens{n_free > 0 ? n_free : 1};
    pack_ins_lens(bounds, ins, lens, true, name);
    return emit_bound_kernel(
        b_, OP_INIT_CONSTRAIN, 0, ins, lens, sl.p.constrained_len, {},
        std::move(spec), "init constrain kernel is unavailable", false,
        want_scalar, false, true, [&](const string& msg) { refuse(msg); })[0];
  };

  Val result = shape;
  result.is_int = false;
  if (!shape.scalar() && shape.static_len() == 0) {
    result = as_known_empty(result);
  } else if (slices.size() == 1 && slices[0].indices.empty()) {
    const DeferredInitSlice& sl = slices[0];
    result = (sl.p.constrained_len == 0 || sl.batches == 0)
                 ? as_known_empty(result)
                 : with_value(result, constrain_slice(sl, shape.scalar()));
  } else {
    const int64_t total_len = shape.scalar() ? 1 : shape.static_len();
    ValueId acc;
    const Binding& cur_b = scopes_[scope_level][name];
    if (!cur_b.val.known && cur_b.val.v.valid())
      acc = cur_b.val.v;
    else
      acc = shape.scalar()
                ? b_.constant(0.0)
                : b_.broadcast(b_.constant(0.0), Type::vec((int32_t)total_len));
    for (const DeferredInitSlice& sl : slices) {
      if (sl.p.constrained_len == 0 || sl.batches == 0) continue;
      if (sl.indices.empty()) {
        acc = constrain_slice(sl, shape.scalar());
        continue;
      }
      int64_t outer_idx = 0;
      for (size_t m = 0; m < sl.indices.size(); ++m) {
        const int64_t d = sl.whole->dims[m];
        if (sl.indices[m] < 1 || sl.indices[m] > d)
          refuse_cat("index out of bounds in free write for ", name);
        outer_idx = outer_idx * d + (sl.indices[m] - 1);
      }
      const int64_t slice_offset = outer_idx * sl.p.constrained_len;
      const ValueId slice_v = constrain_slice(sl, false);
      acc = b_.insert_run(acc, i32_k(b_, slice_offset), slice_v);
    }
    result = with_value(result, acc);
  }

  if (at_top) {
    scopes_[scope_level][name].val = result;
  } else {
    deferred_region_cache_[{b_.current_region(), name}] = result;
  }
  return result;
}

Binding* Lowerer::empty_status(const string& name) {
  if (name.empty() || name[0] == '\x01') return nullptr;
  for (size_t k = scopes_.size(); k-- > frame().scope_base;) {
    const Scope& sc = scopes_[k];
    if (sc.find(name) != sc.end()) {
      auto it = scopes_[k].find(kEmptyStatusPrefix + name);
      return it == scopes_[k].end() ? nullptr : &it->second;
    }
  }
  return nullptr;
}

void Lowerer::require_assigned(const string& name) {
  Binding* status = empty_status(name);
  if (!status) return;
  const Val st = status->val;
  if (st.known && st.kv[0] == 0.0) return;
  const string text =
      "stanli does not support a local whose size depends on a branch on "
      "parameters: " +
      name + " was not assigned on this path";
  // stanli's limit, not a Stan error: the check is not an effect of the
  // program, so a region map can still take a loop whose status lowering
  // cannot decide (an inlined function's return through a break).
  MessageSpec spec;
  spec.chunks = {text};
  spec.error = MessageError::Runtime;
  if (st.known) {
    b_.unsupported_check(spec);
  } else {
    const ValueId unassigned =
        b_.cmp(CmpOp::Ne, materialize(st), b_.constant(0.0));
    runtime_if(unassigned, [&] { b_.unsupported_check(spec); }, [] {});
  }
  // The paths that continue past the check have it assigned.
  note_assigned(name);
}

void Lowerer::note_assigned(const string& name) {
  if (Binding* status = empty_status(name))
    status->val = known_scalar(0.0, false);
}

namespace {

CheckGeometry check_geometry_of(const Val& v) {
  const StructuredLayout sl = structured_layout_of(v);
  if (sl.dims.empty()) return CheckGeometry{};
  return CheckGeometry{sl.dims, std::max<size_t>(1, leaf_rank(sl.leaf))};
}

}  // namespace

void Lowerer::check(const Stmt& s) {
  if (!s.check_transform) refuse("malformed FnCheck");
  const string name =
      s.check_var_name.empty() ? s.fn_args.at(0).name : s.check_var_name;
  Val out;
  if (mir::is_structured_check(s.check_transform->kind)) {
    if (!s.check_transform->args.empty() || s.fn_args.size() != 1)
      refuse("malformed structured FnCheck");
    const Val value = to_real(expr(s.fn_args[0]));
    auto spec = std::make_shared<StructuredCheckSpec>();
    spec->kind = s.check_transform->kind;
    spec->name = name;
    const ViewKind leaf =
        value.kind == ViewKind::Array ? value.leaf : value.kind;
    if (leaf != ViewKind::Vector && leaf != ViewKind::Matrix)
      refuse(value.kind == ViewKind::Array
                 ? "structured FnCheck requires vector or matrix leaves"
                 : "structured FnCheck requires a vector or matrix");
    spec->dims =
        value.kind == ViewKind::Array
            ? value.static_dims()
            : (value.kind == ViewKind::Vector
                   ? vector<int64_t>{value.static_len()}
                   : vector<int64_t>{value.static_rows(), value.static_cols()});
    spec->leaf = leaf == ViewKind::Vector ? StructuredLeaf::Vector
                                          : StructuredLeaf::Matrix;
    const bool matrix_only = mir::is_matrix_only_check(spec->kind);
    const bool vector_only =
        spec->kind != mir::Transform::SumToZero && !matrix_only;
    if ((matrix_only && spec->leaf != StructuredLeaf::Matrix) ||
        (vector_only && spec->leaf != StructuredLeaf::Vector))
      refuse("structured FnCheck transform and leaf disagree");
    (void)kernel(OP_CHECK_STRUCTURED, {value}, out, 0, 0, {}, "FnCheck",
                 std::move(spec));
    return;
  }
  if (s.check_transform->args.size() != 1 || s.fn_args.size() != 2)
    refuse("malformed FnCheck");
  const uint16_t opcode =
      s.check_transform->kind == mir::Transform::Lower   ? OP_CHECK_LOWER
      : s.check_transform->kind == mir::Transform::Upper ? OP_CHECK_UPPER
                                                         : 0;
  if (opcode == 0) refuse("this constraint check is not supported yet");
  const Val value = to_real(expr(s.fn_args[0]));
  const Val bound = to_real(expr(s.fn_args[1]));
  auto spec = std::make_shared<BoundCheckSpec>();
  spec->name = name;
  spec->bound_is_scalar = bound.scalar();
  spec->shapes_match = value.scalar()
                           ? bound.scalar()
                           : bound.scalar() || same_shape(value, bound);
  spec->geometry = check_geometry_of(value);
  (void)kernel(opcode, {value, bound}, out, 0, 0, {}, "FnCheck",
               std::move(spec));
  if (s.fn_args[0].kind == Expr::Var &&
      s.fn_args[0].unsized.leaf == UnsizedLeaf::Int &&
      s.fn_args[0].unsized.depth == 0) {
    if (Binding* b = find_local(s.fn_args[0].name);
        b && b->val.scalar() && b->val.is_int && !b->val.known) {
      const bool is_lo = opcode == OP_CHECK_LOWER;
      long bv = 0;
      if (try_int(s.check_transform->args[0], &bv)) {
        tighten_int_bound(&b->val, bv, is_lo);
      } else if (const Val raw_b = expr(s.check_transform->args[0]);
                 raw_b.is_int && raw_b.scalar()) {
        if (auto lim = is_lo ? int_lo_of(raw_b) : int_hi_of(raw_b))
          tighten_int_bound(&b->val, *lim, is_lo);
      }
    }
  }
}

void Lowerer::check_matching_dims(const Stmt& s) {
  if (!mir_common::matching_dims_args(s))
    refuse("malformed check_matching_dims");
  const Val value = to_real(expr(s.fn_args[2]));
  const Val bound = to_real(expr(s.fn_args[4]));
  auto spec = std::make_shared<BoundCheckSpec>();
  spec->name = s.fn_args[1].lit_s;
  spec->shapes_match = same_shape(value, bound);
  Val out;
  (void)kernel(OP_CHECK_MATCHING_DIMS, {value, bound}, out, 0, 0, {},
               "check_matching_dims", std::move(spec));
}

// Stan's validate_non_negative_index, run where the declaration runs: an
// extent known now that is negative rejects there, and one known only at
// run time is tested there.
void Lowerer::validate_size_min(const Stmt& s, int min_val, const char* bad_msg,
                                const char* int_msg, const char* head_prefix) {
  if (!mir_common::named_check_args(s, 3)) refuse(bad_msg);
  const Val n = expr(s.fn_args[2]);
  if (!is_int_scalar(n)) refuse(int_msg);
  const string head = string(head_prefix) + s.fn_args[0].lit_s +
                      "; dimension size expression=" + s.fn_args[1].lit_s +
                      "; expression value=";
  if (n.known) {
    if (n.kv[0] < min_val) defer_invalid(head + to_string((long)n.kv[0]));
    return;
  }
  const ValueId v = materialize(n);
  reject_if_args(b_, b_.cmp(CmpOp::Lt, v, b_.constant_i32(min_val)),
                 MessageError::InvalidArgument, {head, ""}, {v}, true);
}

void Lowerer::validate_size(const Stmt& s) {
  validate_size_min(
      s, 0, "malformed FnValidateSize", "FnValidateSize of a non-integer",
      "Found negative dimension size in variable declaration; variable=");
}

void Lowerer::validate_size_positive(const Stmt& s) {
  validate_size_min(
      s, 1, "malformed FnValidateSizePositive",
      "FnValidateSizePositive of a non-integer",
      "Found dimension size less than one in constrained type declaration "
      "(simplex, sum_to_zero_vector, etc.); variable=");
}

void Lowerer::validate_size_unit_vector(const Stmt& s) {
  if (!mir_common::named_check_args(s, 3))
    refuse("malformed FnValidateSizeUnitVector");
  const Val n = expr(s.fn_args[2]);
  if (!is_int_scalar(n)) refuse("FnValidateSizeUnitVector of a non-integer");
  const string head = "; variable=" + s.fn_args[0].lit_s +
                      "; dimension size expression=" + s.fn_args[1].lit_s;
  const string eq1 =
      "Found dimension size one in unit vector declaration. "
      "One-dimensional unit vector is discrete "
      "but the target distribution must be continuous. "
      "variable=" +
      s.fn_args[0].lit_s + "; dimension size expression=" + s.fn_args[1].lit_s;
  const string lt1_head =
      "Found dimension size less than one in unit vector declaration" + head +
      "; expression value=";
  if (n.known) {
    if (n.kv[0] == 1)
      defer_invalid(eq1);
    else if (n.kv[0] < 1)
      defer_invalid(lt1_head + to_string((long)n.kv[0]));
    return;
  }
  const ValueId v = materialize(n);
  if_void(b_, b_.cmp(CmpOp::Le, v, c1()), [&] {
    if_void(
        b_, b_.cmp(CmpOp::Eq, v, c1()),
        [&] { emit_reject(b_, MessageError::InvalidArgument, {eq1}); },
        [&] {
          emit_reject(b_, MessageError::InvalidArgument, {lt1_head, ""}, {v},
                      true);
        });
  });
}

void Lowerer::check_greater_or_equal(const Stmt& s) {
  if (!mir_common::named_check_args(s, 4))
    refuse("malformed check_greater_or_equal");
  const Val y = expr(s.fn_args[2]);
  const Val low = expr(s.fn_args[3]);
  if (!is_int_scalar(y) || !is_int_scalar(low))
    refuse("check_greater_or_equal of a non-integer");
  const string prefix = s.fn_args[0].lit_s + ": " + s.fn_args[1].lit_s + " is ";
  const string mid = ", but must be greater than or equal to ";
  if (y.known && low.known) {
    if (!(y.kv[0] >= low.kv[0]))
      defer_domain(prefix + to_string((long)y.kv[0]) + mid +
                   to_string((long)low.kv[0]));
    return;
  }
  const ValueId yv = materialize(y);
  const ValueId lv = materialize(low);
  reject_if_args(b_, b_.cmp(CmpOp::Lt, yv, lv), MessageError::Domain,
                 {prefix, mid, ""}, {yv, lv}, true);
}

void Lowerer::deferred_error(MessageError error, const string& text) {
  MessageSpec spec;
  spec.chunks = {text};
  spec.error = error;
  b_.message(OpKind::Reject, spec, {});
  ++rejects_;
  reject_region_ = b_.current_region();
  last_deferred_ = text;
}

void Lowerer::message(const Stmt& s, MessageAction action) {
  if (action == MessageAction::Print && opts.suppress_print) return;
  vector<ValueId> values;
  vector<MessageShape> shapes;
  MessageSpec spec = lower_message_arguments(
      s.fn_args, s.print_layout, [&](const Expr& message_argument) {
        // A stdlib message prints fixed6(x) as std::to_string(x).
        const bool fixed6 =
            stdlib_depth_ > 0 && mir_common::fixed6_argument(message_argument);
        const Expr& argument =
            fixed6 ? message_argument.args[0] : message_argument;
        const Val v = fixed6 ? to_real(expr(argument)) : expr(argument);
        values.push_back(materialize(v));
        MessageShape shape;
        shape.fixed6 = fixed6;
        shape.integer = message_integer(argument);
        if (!v.scalar()) {
          shape.dims = dims_of_val(v);
          shape.matrix_leaf =
              (v.kind == ViewKind::Array ? v.leaf : v.kind) == ViewKind::Matrix;
        }
        shapes.push_back(std::move(shape));
      });
  spec.error = message_error(action);
  spec.shapes = std::move(shapes);
  OpKind kind = action == MessageAction::Print    ? OpKind::Print
                : action == MessageAction::Reject ? OpKind::Reject
                                                  : OpKind::FatalError;
  // A stdlib function's fatal_error() is Stan Math's std::invalid_argument
  // (stdlib_mir.hpp), which deferred_error raises the same way.
  if (stdlib_depth_ > 0 && action == MessageAction::Fatal) {
    spec.error = MessageError::InvalidArgument;
    kind = OpKind::Reject;
  }
  b_.message(kind, spec, values);
}

// ---------------------------------------------------------------------------
// Expressions

namespace {
Val known_int_array(const vector<long>& values, vector<int64_t> dims) {
  if (dims.empty()) dims = {(int64_t)values.size()};
  vector<int> narrow;
  narrow.reserve(values.size());
  for (long x : values) {
    if (x < INT_MIN || x > INT_MAX) refuse("integer array value out of range");
    narrow.push_back((int)x);
  }
  Val r;
  r.kind = ViewKind::Array;
  r.set_cap_dims(dims);
  r.set_cap_len((int64_t)values.size());
  r.is_int = true;
  r.known = true;
  r.kv = serialized_to_graph(narrow, dims);
  return r;
}
}  // namespace

// Cache immutable host integer data arrays (avoiding repeated full-array
// copies in known_int_array inside unrolled loops).
const Val* Lowerer::lookup_extern_int_array(const Expr& e, Binding* b) {
  if (frames_.size() != 1 || e.kind != Expr::Var || !e.data_only ||
      e.unsized.leaf != UnsizedLeaf::Int || e.unsized.depth <= 0 ||
      !opts.extern_ints)
    return nullptr;
  if (b && !(!b->val.known && b->val.v.valid() && has_data_name(b->val.v.v)))
    return nullptr;
  const auto it = extern_int_arrays_.find(e.name);
  if (it != extern_int_arrays_.end()) return &it->second;
  vector<long> values;
  vector<int64_t> dims;
  if (!opts.extern_ints(e, &values, &dims)) return nullptr;
  return &extern_int_arrays_.emplace(e.name, known_int_array(values, dims))
              .first->second;
}

Val Lowerer::expr(const Expr& e) {
  if (mir::is_complex_leaf(e.unsized.leaf))
    refuse("complex numbers are not supported yet");
  if (!pre_eval_.empty()) {
    if (const auto it = pre_eval_.find(&e); it != pre_eval_.end()) {
      Val cached = std::move(it->second);
      pre_eval_.erase(it);
      return cached;
    }
  }
  Val r;
  switch (e.kind) {
    case Expr::LitInt:
      if (e.lit_i < INT_MIN || e.lit_i > INT_MAX)
        refuse("integer literal out of range");
      r = known_scalar((double)e.lit_i, true);
      break;
    case Expr::LitReal:
      r = known_scalar(e.lit, false);
      break;
    case Expr::Var:
      r = var(e);
      break;
    case Expr::FunApp:
      r = call(e);
      break;
    case Expr::Indexed:
      r = indexed(e);
      break;
    case Expr::TernaryIf: {
      if (e.args.size() != 3) refuse("malformed conditional expression");
      const bool real = e.unsized.leaf != UnsizedLeaf::Int;
      const auto arm = [&](const Expr& x) {
        Val v = expr(x);
        return real ? to_real(v) : v;
      };
      const Val c = expr(e.args[0]);
      if (!c.scalar()) refuse("a condition must be a scalar");
      if (c.known) {
        r = arm(e.args[c.kv[0] != 0.0 ? 1 : 2]);
        break;
      }
      std::set<long> values;
      bool bounded = !real;
      Val arm1, arm2;
      bool first_arm = true;
      const auto counted_arm = [&](const Expr& x) {
        Val v = arm(x);
        if (first_arm) {
          arm1 = v;
          first_arm = false;
        } else {
          arm2 = v;
        }
        bounded = bounded && int_values(v, &values);
        return v;
      };
      const ValueId cond = as_i1(c);
      r = value_if(
          cond, [&] { return counted_arm(e.args[1]); },
          [&] { return counted_arm(e.args[2]); });
      if (stdlib_depth_ > 0) r = stdlib_select(cond, r);
      if (!real && is_int_scalar(r)) r = union_int_bounds(r, arm1, arm2);
      if (bounded && !r.known && is_int_scalar(r) &&
          values.size() <= kMaxIntDomain)
        set_value_set(r.v.v, std::move(values));
      break;
    }
    case Expr::EAnd:
    case Expr::EOr: {
      if (e.args.size() != 2) refuse("malformed logical expression");
      const bool is_and = e.kind == Expr::EAnd;
      const auto rhs = [&] {
        return compare(CmpOp::Ne, expr(e.args[1]), known_scalar(0, true));
      };
      const Val a = expr(e.args[0]);
      if (!a.scalar()) refuse("a condition must be a scalar");
      if (a.known) {
        const bool set = a.kv[0] != 0.0;
        if (is_and && !set) {
          r = known_scalar(0, true);
        } else if (!is_and && set) {
          r = known_scalar(1, true);
        } else {
          r = rhs();
        }
        break;
      }
      // A right side that cannot throw or have an effect runs whatever the
      // left side is: one straight-line op instead of a branch.
      if (total_scalar(e.args[1])) {
        const Val c = rhs();
        if (c.known) {
          const bool set = c.kv[0] != 0.0;
          r = is_and == set ? compare(CmpOp::Ne, a, known_scalar(0, a.is_int))
                            : known_scalar(set ? 1 : 0, true);
          break;
        }
        r = Val{};
        r.is_int = true;
        const ValueId ai = as_i1(a);
        const ValueId ci = as_i1(c);
        r.v = to_i32(b_,
                     b_.binary(is_and ? BinaryOp::And : BinaryOp::Or, ai, ci));
        break;
      }
      if (is_and)
        r = value_if(as_i1(a), rhs, [] { return known_scalar(0, true); });
      else
        r = value_if(as_i1(a), [] { return known_scalar(1, true); }, rhs);
      break;
    }
    default:
      refuse_cat("expression ", e.raw);
  }
  // An integer that takes one value wherever it is read is that value; the
  // ops that compute it, and their index checks, stay.
  if (!r.known && r.is_int && r.scalar()) {
    if (r.v.valid() && r.v.v < value_sets_.size() && value_sets_[r.v.v] &&
        value_sets_[r.v.v]->size() == 1)
      r = known_scalar((double)*value_sets_[r.v.v]->begin(), true);
  }
  if (r.is_int && e.unsized.leaf != UnsizedLeaf::Int &&
      e.unsized.leaf != UnsizedLeaf::Unknown)
    r = to_real(r);
  return r;
}

Val Lowerer::var(const Expr& e) {
  if (e.fn_type) refuse("a function used as a value");
  require_assigned(e.name);
  size_t level = 0;
  if (Binding* b = find_local(e.name, &level)) {
    if (frames_.size() == 1 && !deferred_inits_.empty()) {
      const auto dit = deferred_inits_.find(e.name);
      if (dit != deferred_inits_.end() && dit->second.scope_level == level &&
          !dit->second.slices.empty()) {
        return materialize_deferred_init(e.name);
      }
    }
    // An integer data array that a promoted (real) read has bound as pool
    // data (data_binding) is still known: an integer read takes its values,
    // as it does when nothing has bound the name yet.
    if (const Val* cached = lookup_extern_int_array(e, b)) return *cached;
    return b->val;
  }
  if (frames_.size() == 1) {
    if (e.data_only && e.unsized.leaf == UnsizedLeaf::Int) {
      if (e.unsized.depth == 0 && opts.extern_int) {
        long v;
        if (opts.extern_int(e, &v)) return known_scalar((double)v, true);
      }
      if (const Val* cached = lookup_extern_int_array(e, nullptr))
        return *cached;
    }
    // A data-only real scalar that the host can evaluate folds, so that a
    // branch on it compiles only the arm it takes.
    if (e.data_only && mir::is_unsized(e, UnsizedLeaf::Real) &&
        opts.extern_real) {
      double value = 0;
      if (opts.extern_real(e, &value)) {
        bind_outer(e.name, known_scalar(value, false), false);
        return scopes_.front()[e.name].val;
      }
    }
    if (Binding* b = extern_binding(e.name)) return b->val;
  }
  refuse_cat("unknown name ", e.name);
}

namespace {
// A short rendering of an expression for refusal messages.
string brief(const Expr& e, int depth = 0) {
  if (depth == 0) return ": " + brief(e, 1);
  switch (e.kind) {
    case Expr::Var:
      return e.name;
    case Expr::LitInt:
      return to_string(e.lit_i);
    case Expr::LitReal:
      return to_string(e.lit);
    default:
      break;
  }
  if (depth > 4) return "..";
  string out = e.kind == Expr::FunApp ? e.name : "#" + to_string((int)e.kind);
  out += "(";
  for (size_t k = 0; k < e.args.size(); ++k)
    out += (k ? ", " : "") + brief(e.args[k], depth + 1);
  return out + ")";
}
}  // namespace

void Lowerer::refuse_unknown_int(string why) {
  const Stmt* version = nullptr;
  if (roll_first_ && version_stmts_)
    for (size_t k = stmt_stack_.size(); !version && k-- > 0;) {
      if (!stmt_stack_[k].stable) continue;
      const Stmt* s = stmt_stack_[k].stmt;
      if (!version_stmts_->count(s) && stmt_choice(*s)) version = s;
    }
  refuse(std::move(why), version);
}

bool Lowerer::version_stmt(const Stmt& s) {
  const Expr* choice = stmt_choice(s);
  if (!choice) return false;
  const Val c = expr(choice->args[0]);
  if (!c.scalar()) refuse("a condition must be a scalar");
  if (c.known) return false;
  if (extent_versions_ * 2 > kMaxExtentVersions)
    refuse_unknown_int("too many versions of a statement");
  const Expr cond = choice->args[0];
  Stmt& then_copy = versioned_stmts_.emplace_back(s);
  Stmt& else_copy = versioned_stmts_.emplace_back(s);
  for (Expr* e : own_exprs(then_copy)) take_arm(e, cond, true);
  for (Expr* e : own_exprs(else_copy)) take_arm(e, cond, false);
  map_origin(then_copy, s);
  map_origin(else_copy, s);
  const size_t saved = extent_versions_;
  extent_versions_ *= 2;
  runtime_if(as_i1(c), [&] { stmt(then_copy); }, [&] { stmt(else_copy); });
  extent_versions_ = saved;
  return true;
}

template <bool Pure, typename LowererT, typename AffineT>
bool affine_int_impl(LowererT& L, const Expr& e, AffineT* out) {
  const auto add_terms = [](AffineT* into, const AffineT& a, long sign) {
    const auto add_scaled = [sign](long* dst, long v) {
      if constexpr (Pure) {
        if (sign < 0 && v == std::numeric_limits<long>::min()) return false;
        const long sv = sign * v;
        if ((sv > 0 && *dst > std::numeric_limits<long>::max() - sv) ||
            (sv < 0 && *dst < std::numeric_limits<long>::min() - sv))
          return false;
        *dst += sv;
      } else {
        *dst += sign * v;
      }
      return true;
    };
    if (!add_scaled(&into->c, a.c)) return false;
    for (const auto& t : a.terms) {
      long& k = into->terms[t.first];
      if (!add_scaled(&k, t.second)) return false;
      if (k == 0) into->terms.erase(t.first);
    }
    return true;
  };
  if (e.unsized.leaf != UnsizedLeaf::Int || e.unsized.depth != 0) return false;
  switch (e.kind) {
    case Expr::LitInt:
      out->c = e.lit_i;
      if constexpr (Pure) out->terms.clear();
      return true;
    case Expr::Var: {
      optional<Val> v;
      if constexpr (Pure) {
        if (const Binding* b = L.lookup(e.name)) v = b->val;
        out->terms.clear();
      } else {
        v = L.expr(e);
      }
      if (!v || !v->is_int || !v->scalar()) return false;
      if (v->known) {
        out->c = (long)v->kv[0];
      } else {
        if constexpr (Pure) out->c = 0;
        out->terms[v->v.v] = 1;
      }
      return true;
    }
    case Expr::FunApp:
      break;
    default:
      return false;
  }
  if (e.fn_lib != Expr::Lib::StanLib) return false;
  if ((e.name == "PMinus__" || e.name == "PPlus__") && e.args.size() == 1) {
    AffineT a;
    if (!affine_int_impl<Pure>(L, e.args[0], &a)) return false;
    if constexpr (Pure) {
      out->c = 0;
      out->terms.clear();
    }
    return add_terms(out, a, e.name == "PMinus__" ? -1 : 1);
  }
  if (e.args.size() != 2) return false;
  AffineT a, b;
  if (!affine_int_impl<Pure>(L, e.args[0], &a) ||
      !affine_int_impl<Pure>(L, e.args[1], &b))
    return false;
  if (e.name == "Plus__" || e.name == "Minus__") {
    if constexpr (Pure) {
      *out = std::move(a);
      return add_terms(out, b, e.name == "Plus__" ? 1 : -1);
    } else {
      add_terms(out, a, 1);
      add_terms(out, b, e.name == "Plus__" ? 1 : -1);
      return true;
    }
  }
  if (e.name == "Times__" && (a.terms.empty() || b.terms.empty())) {
    const AffineT& x = a.terms.empty() ? b : a;
    const long k = a.terms.empty() ? a.c : b.c;
    if constexpr (Pure) {
      if (k == 0) {
        out->c = 0;
        out->terms.clear();
        return true;
      }
      const auto mul_ok = [k](long v, long* r) {
        if (v > 0 && k > 0 && v > std::numeric_limits<long>::max() / k)
          return false;
        if (v > 0 && k < 0 && k < std::numeric_limits<long>::min() / v)
          return false;
        if (v < 0 && k > 0 && v < std::numeric_limits<long>::min() / k)
          return false;
        if (v < 0 && k < 0 && v < std::numeric_limits<long>::max() / k)
          return false;
        *r = v * k;
        return true;
      };
      out->terms.clear();
      if (!mul_ok(x.c, &out->c)) return false;
      for (const auto& t : x.terms) {
        long r = 0;
        if (!mul_ok(t.second, &r)) return false;
        if (r != 0) out->terms[t.first] = r;
      }
    } else {
      out->c = x.c * k;
      for (const auto& t : x.terms)
        if (t.second * k != 0) out->terms[t.first] = t.second * k;
    }
    return true;
  }
  return false;
}

bool Lowerer::affine_int(const Expr& e, Affine* out) {
  return affine_int_impl<false>(*this, e, out);
}

bool Lowerer::affine_int_pure(const Expr& e, Affine* out) {
  return affine_int_impl<true>(*this, e, out);
}

bool Lowerer::int32_range_pure(const Expr& e, int64_t* lo_out,
                               int64_t* hi_out) {
  constexpr int64_t kI32Min = std::numeric_limits<int32_t>::min();
  constexpr int64_t kI32Max = std::numeric_limits<int32_t>::max();
  auto in_i32 = [&](int64_t v) { return v >= kI32Min && v <= kI32Max; };
  auto set_range = [&](int64_t lo, int64_t hi) {
    if (!in_i32(lo) || !in_i32(hi) || lo > hi) return false;
    *lo_out = lo;
    *hi_out = hi;
    return true;
  };
  if (e.unsized.leaf != UnsizedLeaf::Int || e.unsized.depth != 0) return false;
  switch (e.kind) {
    case Expr::LitInt:
      return set_range(e.lit_i, e.lit_i);
    case Expr::Var: {
      const Binding* b = lookup(e.name);
      if (!b || !is_int_scalar(b->val)) return false;
      if (b->val.known) {
        const double kv = b->val.kv[0];
        if (!std::isfinite(kv) || kv < (double)kI32Min || kv > (double)kI32Max)
          return false;
        *lo_out = *hi_out = (int64_t)kv;
        return true;
      }
      return b->val.has_int_range() &&
             set_range(b->val.int_lo(), b->val.int_hi());
    }
    case Expr::FunApp:
      break;
    default:
      return false;
  }
  if (e.fn_lib != Expr::Lib::StanLib) return false;
  if ((e.name == "PMinus__" || e.name == "PPlus__") && e.args.size() == 1) {
    int64_t lo = 0, hi = 0;
    if (!int32_range_pure(e.args[0], &lo, &hi)) return false;
    return e.name == "PMinus__" ? set_range(-hi, -lo) : set_range(lo, hi);
  }
  if (e.args.size() != 2) return false;
  int64_t alo = 0, ahi = 0, blo = 0, bhi = 0;
  if (!int32_range_pure(e.args[0], &alo, &ahi) ||
      !int32_range_pure(e.args[1], &blo, &bhi))
    return false;
  int64_t rlo = 0, rhi = 0;
  if (e.name == "Plus__") {
    rlo = alo + blo;
    rhi = ahi + bhi;
  } else if (e.name == "Minus__") {
    rlo = alo - bhi;
    rhi = ahi - blo;
  } else if (e.name == "Times__") {
    const int64_t p0 = alo * blo, p1 = alo * bhi, p2 = ahi * blo,
                  p3 = ahi * bhi;
    rlo = std::min({p0, p1, p2, p3});
    rhi = std::max({p0, p1, p2, p3});
  } else {
    return false;
  }
  return set_range(rlo, rhi);
}

bool Lowerer::is_fixed_width_affine_bounds_pure(const Expr& lo_e,
                                                const Expr& hi_e, int64_t len) {
  int64_t dummy_lo = 0, dummy_hi = 0;
  if (!int32_range_pure(lo_e, &dummy_lo, &dummy_hi) ||
      !int32_range_pure(hi_e, &dummy_lo, &dummy_hi))
    return false;
  Affine a, z;
  if (!affine_int_pure(lo_e, &a) || !affine_int_pure(hi_e, &z) ||
      a.terms != z.terms)
    return false;
  if (z.c < a.c) return true;
  const uint64_t span = (uint64_t)z.c - (uint64_t)a.c;
  return len > 0 && span < (uint64_t)len;
}

bool Lowerer::is_fixed_width_affine_slice_pure(const Expr& slice_e) {
  if (slice_e.kind != Expr::Indexed || slice_e.args.size() != 2 ||
      slice_e.args[1].kind != Expr::IndexBetween ||
      slice_e.args[1].args.size() != 2 || slice_e.args[0].kind != Expr::Var)
    return false;
  const Binding* b = lookup(slice_e.args[0].name);
  if (!b || b->val.scalar() || b->val.is_bounded()) return false;
  const Val& v = b->val;
  const bool is_1d = v.kind == ViewKind::Vector ||
                     v.kind == ViewKind::RowVector ||
                     (v.kind == ViewKind::Array && v.array_depth() == 1);
  if (!is_1d) return false;
  return is_fixed_width_affine_bounds_pure(
      slice_e.args[1].args[0], slice_e.args[1].args[1], v.static_len());
}

optional<long> Lowerer::eval_concrete_int(
    const Expr& e, bool had_prior_effect, bool* ev_used_rng,
    optional<pair<MessageError, string>>* deferred_err) {
  const bool effectful = expr_has_observable_effects(e, opts.funs);
  if (effectful) {
    // Only evaluate an effectful extent expression inside prepare_data once
    // preceding statements have flushed (the single-statement fold_reals retry
    // at top level with no earlier unexecuted effects), memoized across
    // lowering restarts so side effects never repeat.
    if (!in_prepare_data_ || !opts.fold_reals || !at_top_region() ||
        had_prior_effect)
      return nullopt;
    if (int_memo_ && int_memo_cursor_ < int_memo_->size())
      return (*int_memo_)[int_memo_cursor_++];
  }
  const bool allow_rng = effectful && in_prepare_data_ && opts.allow_rng &&
                         prepare_rng_ != nullptr;
  EvalExprOptions ev_opts =
      base_eval_opts(allow_rng, allow_rng ? prepare_rng_ : nullptr);
  ev_opts.fold_reals = true;
  ev_opts.bind_data = [&](const string& name, OuterValue* ov,
                          vector<double>* values) -> bool {
    if (const Binding* b = find_local(name)) {
      const Val v = chunk_view(b->val);
      if (!v.known && (v.scalar() || v.static_len() != 0)) return false;
      *ov = outer_of(v);
      ov->active = false;
      ov->static_var = false;
      *values = v.kv;
      return true;
    }
    if (frames_.size() == 1 && opts.bind_data)
      return opts.bind_data(name, ov, values);
    return false;
  };
  try {
    EvalExprResult ev = eval_mir_expr(e, ev_opts);
    if (ev.used_rng && ev_used_rng) *ev_used_rng = true;
    if (!ev.ok || !ev.view.is_int || ev.view.kind != ViewKind::Flat ||
        ev.values.size() != 1)
      return nullopt;
    const long out = static_cast<long>(ev.values[0]);
    if (effectful && int_memo_) {
      int_memo_->push_back(out);
      ++int_memo_cursor_;
    }
    return out;
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const std::logic_error& err) {
    if (!dynamic_cast<const std::domain_error*>(&err) &&
        !dynamic_cast<const std::invalid_argument*>(&err) &&
        !dynamic_cast<const std::out_of_range*>(&err))
      throw;
    if (!effectful && in_prepare_data_ && !opts.fold_reals && had_prior_effect)
      return nullopt;
    if (!effectful && deferred_err) {
      deferred_err->emplace(message_error_of(err), err.what());
      return 0;
    }
    throw;
  }
}

Val Lowerer::eval_extent_int(const Expr& e) {
  if (e.kind == Expr::LitInt) return known_scalar((double)e.lit_i, true);
  const bool had_prior_effect = used_rng_ || has_observable_ir_effect(m_);
  const bool may_fallback =
      e.kind != Expr::Var && (opts.fold_reals || in_prepare_data_ ||
                              fallback_int_ != nullptr || e.data_only);
  struct SnapshotGuard {
    Lowerer& L;
    optional<LoopSnapshot> at;
    SnapshotGuard(Lowerer& lowerer, bool enable) : L(lowerer) {
      if (enable) {
        ++L.open_snapshots_;
        at = L.take_snapshot();
      }
    }
    ~SnapshotGuard() {
      if (at) --L.open_snapshots_;
    }
  } snap(*this, may_fallback);
  const Val v = expr(e);
  if (v.known && v.is_int && v.scalar()) return v;
  if (may_fallback) {
    bool ev_used_rng = false;
    optional<pair<MessageError, string>> deferred_err;
    if (optional<long> out = eval_concrete_int(e, had_prior_effect,
                                               &ev_used_rng, &deferred_err)) {
      const size_t saved_int_cursor = int_memo_cursor_;
      if (snap.at) restore_snapshot(*snap.at);
      int_memo_cursor_ = saved_int_cursor;
      if (ev_used_rng) used_rng_ = true;
      if (deferred_err)
        deferred_error(deferred_err->first, deferred_err->second);
      return known_scalar((double)*out, true);
    }
    if (fallback_int_ && frames_.size() == 1 && at_top_region() &&
        !expr_has_observable_effects(e, opts.funs)) {
      Expr literal = e;
      long out = 0;
      if (literalize_locals(&literal) && fallback_int_(literal, &out)) {
        if (snap.at) restore_snapshot(*snap.at);
        return known_scalar((double)out, true);
      }
    }
  }
  return v;
}

long Lowerer::int_of(const Expr& e) {
  const Val v = eval_extent_int(e);
  if (v.known && v.is_int && v.scalar()) return (long)v.kv[0];
  refuse_unknown_int(
      "an extent or index is not an integer known at compile time" + brief(e));
}

bool Lowerer::try_int(const Expr& e, long* out) {
  struct Catching {
    int& n;
    explicit Catching(int& count) : n(count) { ++n; }
    ~Catching() { --n; }
  } catching(refusal_catchers_);
  try {
    const Val v = expr(e);
    if (!v.known || !v.is_int || !v.scalar()) return false;
    *out = (long)v.kv[0];
    return true;
  } catch (const Refuse&) {
    return false;
  }
}

Val Lowerer::indexed(const Expr& e) {
  if (e.args.empty()) refuse("malformed index expression");
  // x[i][j] where x[i] takes array axes with single indices reads what
  // x[i, j] reads, checking the same indices in the same order with the
  // same messages (each label depends only on the axis it checks): one
  // element, not a copy of the row x[i] whose backward scatters its unread
  // cells' zero adjoints back into x.
  const Expr& inner = e.args[0];
  if (inner.kind == Expr::Indexed && !inner.args.empty() &&
      inner.args.size() - 1 <= (size_t)inner.args[0].unsized.depth &&
      std::all_of(inner.args.begin() + 1, inner.args.end(), [](const Expr& ix) {
        return ix.kind == Expr::IndexSingle;
      })) {
    Expr merged = inner;
    merged.args.insert(merged.args.end(), e.args.begin() + 1, e.args.end());
    merged.unsized = e.unsized;
    merged.data_only = e.data_only;
    return indexed(merged);
  }
  const Expr& base_e = e.args[0];
  // The host evaluates the read only once the region has resolved its
  // indices: an index that reads a local the region assigns (a loop
  // counter) does not have the host's value.
  Expr resolved;
  if (frames_.size() == 1 && e.data_only &&
      e.unsized.leaf == UnsizedLeaf::Int && base_e.kind == Expr::Var &&
      !find_local(base_e.name) &&
      (resolved = e, literalize_locals(&resolved))) {
    if (e.unsized.depth == 0 && opts.extern_int) {
      long v;
      if (opts.extern_int(resolved, &v)) return known_scalar((double)v, true);
    }
    if (e.unsized.depth > 0 && opts.extern_ints) {
      vector<long> values;
      vector<int64_t> dims;
      if (opts.extern_ints(resolved, &values, &dims))
        return known_int_array(values, dims);
    }
  }
  const Val* cached_base = nullptr;
  if (frames_.size() == 1 && base_e.kind == Expr::Var && !base_e.fn_type &&
      base_e.data_only && base_e.unsized.leaf == UnsizedLeaf::Int &&
      base_e.unsized.depth > 0 && opts.extern_ints) {
    require_assigned(base_e.name);
    size_t level = 0;
    Binding* b = find_local(base_e.name, &level);
    bool deferred = false;
    if (b && !deferred_inits_.empty()) {
      const auto dit = deferred_inits_.find(base_e.name);
      deferred = dit != deferred_inits_.end() &&
                 dit->second.scope_level == level &&
                 !dit->second.slices.empty();
    }
    if (!deferred) cached_base = lookup_extern_int_array(base_e, b);
  }
  Val owned_base;
  const Val& base = cached_base ? *cached_base : (owned_base = expr(base_e));
  const vector<Expr> idx(e.args.begin() + 1, e.args.end());
  if (optional<Val> dv = try_dyn_indexed(base, idx)) return *dv;
  if (optional<Val> bv = try_bounded_indexed(base, idx)) return *bv;
  const Selection sel = select(base, idx, false);
  Val r = gather(base, sel);
  if (!r.known && r.is_int && r.scalar() && base.known && base.is_int &&
      base.kind == ViewKind::Array && base.leaf == ViewKind::Flat &&
      sel.single_index.size() == array_dims(base).size())
    int_read_domain(base, sel.single_index, r);
  return r;
}

void Lowerer::int_read_domain(const Val& base, const vector<Val>& index,
                              const Val& read) {
  const vector<int64_t> dims = array_dims(base);
  vector<vector<int64_t>> axes(dims.size());
  size_t visits = 1;
  for (size_t k = 0; k < dims.size(); ++k) {
    std::set<long> one;
    const std::set<long>* values = recorded_values(index[k]);
    if (!values) {
      if (!int_values(index[k], &one)) return;
      values = &one;
    }
    // An index out of range throws (its CheckIndex stays), so the read
    // has no value there.
    for (long i : *values)
      if (i >= 1 && i <= dims[k]) axes[k].push_back(i - 1);
    if (axes[k].empty()) return;
    visits *= axes[k].size();
    if (visits > kMaxDomainVisits) return;
  }
  std::set<long> out;
  vector<size_t> at(dims.size(), 0);
  while (true) {
    int64_t offset = 0;
    for (size_t k = 0; k < dims.size(); ++k)
      offset = offset * dims[k] + axes[k][at[k]];
    out.insert((long)base.kv[(size_t)offset]);
    if (out.size() > kMaxIntDomain) return;
    size_t k = dims.size();
    while (k > 0 && ++at[k - 1] == axes[k - 1].size()) at[--k] = 0;
    if (k == 0) break;
  }
  set_value_set(read.v.v, std::move(out));
}

void Lowerer::loop_index_domain(ValueId i, const Val& lo, const Val& hi) {
  if (!lo.known || !hi.known || hi.kv[0] < lo.kv[0] ||
      hi.kv[0] - lo.kv[0] >= (double)kMaxIntDomain)
    return;
  std::set<long> trips;
  for (long t = (long)lo.kv[0]; t <= (long)hi.kv[0]; ++t)
    trips.insert(trips.end(), t);
  set_value_set(i.v, std::move(trips));
}

// Stan's indexing over graph storage: array axes outer-major, then the
// leaf's axes (a matrix column-major). Each Single index either is known
// (a fixed position, with a CheckIndex that always throws when it is out of
// range, since Stan only throws when the statement runs) or adds a runtime
// shift after its own CheckIndex.
string Lowerer::slice_assign_message(const string& name, const Val& base,
                                     const vector<Expr>& idx,
                                     const Selection& sel, const Val& rhs) {
  const int64_t cells = (int64_t)sel.offsets.size();
  const Expr::Kind first = idx.at(0).kind;
  const bool between = first == Expr::IndexBetween;
  const bool upfrom = first == Expr::IndexUpfrom;
  if (base.kind == ViewKind::Array) {
    const int64_t want =
        sel.shape.kind == ViewKind::Array ? array_dims(sel.shape).at(0) : cells;
    const int64_t got =
        rhs.kind == ViewKind::Array ? array_dims(rhs).at(0) : rhs.static_len();
    if (first != Expr::IndexSingle && want != got)
      return selected_assign_size_message(name, between, upfrom, true, want,
                                          got);
    return "array assignment width mismatch for " + name + ": " +
           to_string(cells) + " selected, " + to_string(rhs.static_len()) +
           " assigned";
  }
  if (base.kind == ViewKind::Matrix) {
    // stan::model::assign of one column hands the selected rows to the
    // vector overload for the row index; one row checks the columns itself.
    const auto kind = [&](size_t k) {
      return k < idx.size() ? idx[k].kind : Expr::IndexAll;
    };
    const Expr::Kind row = kind(0), column = kind(1);
    const auto assign_sz = [&](const char* prefix, const char* rhs_lbl) {
      return string(prefix) + name + " (" + to_string(cells) + ") and " +
             rhs_lbl + " (" + to_string(rhs.static_len()) +
             ") must match in size";
    };
    if (column == Expr::IndexSingle && row == Expr::IndexAll)
      return assign_sz("vector[omni] assign: assigning variable ",
                       "right hand side");
    if (column == Expr::IndexSingle &&
        (row == Expr::IndexMulti || between || upfrom))
      return selected_assign_size_message(name, between, upfrom, false, cells,
                                          rhs.static_len());
    if (row == Expr::IndexSingle && column == Expr::IndexAll)
      return assign_sz("matrix[uni] assign columns: assigning variable ",
                       "right hand side size");
    if (row == Expr::IndexSingle && column == Expr::IndexMulti)
      return assign_sz("matrix[uni, multi] assign: assigning variable ",
                       "right hand side");
    return "matrix assignment width mismatch for " + name + ": " +
           to_string(cells) + " selected, " + to_string(rhs.static_len()) +
           " assigned";
  }
  return selected_assign_size_message(name, between, upfrom, false, cells,
                                      rhs.static_len());
}

Lowerer::Selection Lowerer::select(const Val& base, const vector<Expr>& idx,
                                   bool assign, const string* assign_name,
                                   const Val* assign_rhs) {
  vector<int64_t> ext;
  size_t depth = 0;
  ViewKind leaf = ViewKind::Flat;
  if (base.kind == ViewKind::Array) {
    ext = base.static_dims();
    leaf = base.leaf;
    depth = ext.size() - leaf_rank(leaf);
  } else if (base.kind == ViewKind::Matrix) {
    ext = {base.static_rows(), base.static_cols()};
    leaf = ViewKind::Matrix;
  } else if (base.kind == ViewKind::Vector ||
             base.kind == ViewKind::RowVector) {
    ext = {base.static_len()};
    leaf = base.kind;
  } else {
    refuse("indexing a scalar");
  }
  if (idx.size() > ext.size()) refuse("too many indexes");
  const size_t n_axes = ext.size();
  vector<int64_t> stride(n_axes, 1);
  int64_t leaf_size = 1;
  for (size_t a = depth; a < n_axes; ++a) leaf_size *= ext[a];
  int64_t st = leaf_size;
  for (size_t a = depth; a-- > 0;) {
    stride[a] = st;
    st *= ext[a];
  }
  if (leaf == ViewKind::Matrix) stride[depth + 1] = ext[depth];

  Selection sel;
  vector<vector<int64_t>> pos(n_axes);
  // The axes of multi-indexes with runtime values: pos lists positions in
  // dyn_values[dyn_slot[axis]] there, not cells.
  vector<int> dyn_slot(n_axes, -1);
  vector<ValueId> dyn_values;
  vector<bool> collapse(n_axes, false);
  const auto add_shift = [&](ValueId term) {
    sel.shift = sel.shift.valid() ? i32_add(b_, sel.shift, term) : term;
  };
  // Stan Math's name for a single or multi index into axis k
  // (stan/model/indexing/rvalue.hpp and assign.hpp). Empty where its message
  // is not reproduced.
  const auto label = [&](size_t k, bool multi) -> string {
    if (k < depth) {
      if (multi)
        return assign ? "array[multi, ...] assign" : "array[..., ...] index";
      return assign ? "array[uni,...] assign" : "array[uni, ...] index";
    }
    if (is_vec_or_row(leaf)) {
      if (multi) return assign ? "" : "vector[multi] indexing";
      return assign ? "vector[uni] assign" : "vector[uni] indexing";
    }
    // The other axis's index decides a matrix's label.
    const auto kind_of = [&](size_t a) {
      return a < idx.size() ? idx[a].kind : Expr::IndexAll;
    };
    if (leaf == ViewKind::Matrix && !multi) {
      if (k == depth) {
        const auto col = kind_of(depth + 1);
        if (col == Expr::IndexAll)
          return assign ? "matrix[uni] assign row" : "matrix[uni] indexing";
        if (col == Expr::IndexSingle)
          return assign ? "matrix[uni,uni] assign row"
                        : "matrix[uni,uni] row indexing";
        return assign && col == Expr::IndexMulti
                   ? "matrix[uni, multi] assign row"
                   : "";
      }
      const auto row = kind_of(depth);
      if (row == Expr::IndexSingle)
        return assign ? "matrix[uni,uni] assign column"
                      : "matrix[uni,uni] column indexing";
      if (assign || row != Expr::IndexMulti)
        return assign ? "matrix[..., uni] assign column"
                      : "matrix[..., uni] column indexing";
    }
    return "";
  };
  const auto known_position = [&](long i, int64_t extent, size_t k,
                                  bool multi) -> int64_t {
    if (i < 1 || i > extent) {
      b_.check_index(
          b_.constant_i32((int32_t)std::clamp<long>(i, INT_MIN, INT_MAX)),
          extent, label(k, multi));
      return 0;
    }
    return i - 1;
  };
  const auto check_leading_assign_size =
      [&](size_t k, int64_t want, bool between, bool upfrom, bool multi) {
        if (!assign || k != 0 || k >= depth || !assign_name || !assign_rhs ||
            assign_rhs->scalar())
          return false;
        const int64_t given = assign_rhs->kind == ViewKind::Array
                                  ? array_dims(*assign_rhs).at(0)
                                  : assign_rhs->static_len();
        if (want == given) return false;
        defer_invalid(selected_assign_size_message(*assign_name, between,
                                                   upfrom, multi, want, given));
        sel.size_rejected = true;
        return true;
      };
  for (size_t k = 0; k < n_axes; ++k) {
    if (k >= idx.size() || idx[k].kind == Expr::IndexAll) {
      for (int64_t p = 0; p < ext[k]; ++p) pos[k].push_back(p);
      continue;
    }
    const Expr& ix = idx[k];
    switch (ix.kind) {
      case Expr::IndexSingle: {
        if (ix.args.size() != 1) refuse("malformed index");
        const Val iv = expr(ix.args[0]);
        if (!is_int_scalar(iv)) refuse("an index must be an int");
        collapse[k] = true;
        if (sel.single_index.size() == k) sel.single_index.push_back(iv);
        if (iv.known) {
          pos[k] = {known_position((long)iv.kv[0], ext[k], k, false)};
          break;
        }
        add_shift(scaled_zero_based(
            b_, b_.check_index(iv.v, ext[k], label(k, false)), stride[k]));
        pos[k] = {0};
        break;
      }
      case Expr::IndexUpfrom:
      case Expr::IndexBetween: {
        const bool upfrom = ix.kind == Expr::IndexUpfrom;
        if (ix.args.size() != (upfrom ? 1u : 2u)) refuse("malformed range");
        long lo, hi = 0;
        const SelectorSite site =
            selector_site(k, depth, leaf == ViewKind::Matrix);
        if (!try_int(ix.args[0], &lo) ||
            (!upfrom && !try_int(ix.args[1], &hi))) {
          // `lo:hi` whose bounds differ by a known amount (`(i - 1) * n + 1
          // : i * n`): a known count of positions from a runtime start,
          // with Stan's checks of the bounds in its order.
          Affine a, z;
          if (upfrom || !affine_int(ix.args[0], &a) ||
              !affine_int(ix.args[1], &z) || a.terms != z.terms ||
              z.c - a.c + 1 > ext[k])
            refuse_unknown_int("a range index with runtime bounds" + brief(ix));
          const int64_t diff = z.c - a.c + 1;
          const int64_t count = diff > 0 ? diff : 0;
          const Val lo_v = expr(ix.args[0]);
          const Val hi_v = expr(ix.args[1]);
          if (count == 0) {
            if (!lo_v.scalar() || !hi_v.scalar())
              refuse("internal: a range bound must be scalar");
            const ValueId lo_id = materialize(lo_v);
            const ValueId hi_id = materialize(hi_v);
            // Guard against int32 wraparound making hi >= lo at runtime
            // (e.g. i = INT_MIN + 1 in v[i : i - 3]).
            (void)if_one(
                b_, b_.cmp(CmpOp::Ge, hi_id, lo_id),
                [&] {
                  const ValueId lo_c = b_.check_index(
                      lo_id, ext[k],
                      range_selector_label(site, false, false, assign));
                  (void)b_.check_index(
                      hi_id, ext[k],
                      range_selector_label(
                          site, false, site != SelectorSite::Array, assign));
                  return lo_c;
                },
                [&] { return lo_id; });
            break;
          }
          if (lo_v.known || hi_v.known || !lo_v.scalar() || !hi_v.scalar())
            refuse("internal: a range with one known bound");
          ValueId checked_lo = lo_v.v;
          if (site == SelectorSite::Array) {
            // An array checks each position in order.
            const char* label =
                range_selector_label(site, false, false, assign);
            for (int64_t c = 0; c < count; ++c) {
              const ValueId chk = b_.check_index(
                  c == 0 ? lo_v.v : i32_add(b_, checked_lo, i32_k(b_, c)),
                  ext[k], label);
              if (c == 0) checked_lo = chk;
            }
          } else {
            checked_lo = b_.check_index(
                lo_v.v, ext[k],
                range_selector_label(site, false, false, assign));
            (void)b_.check_index(
                hi_v.v, ext[k],
                range_selector_label(site, false, true, assign));
          }
          add_shift(scaled_zero_based(b_, checked_lo, stride[k]));
          for (int64_t c = 0; c < count; ++c) pos[k].push_back(c);
          break;
        }
        const RangeSelection rs = resolve_range_selector(
            site, ext[k], lo,
            upfrom ? optional<int64_t>() : optional<int64_t>(hi));
        // For leading array assignment, Stan Math checks the outer size match
        // before checking element/range bounds.
        if (check_leading_assign_size(k, rs.count, !upfrom, upfrom, true))
          return sel;
        if (!rs.ok()) {
          if (assign && rs.count < 0)
            refuse("a range assignment of negative size");
          const RangeSelectorError err =
              range_selector_error(rs, site, upfrom, assign, ext[k]);
          deferred_error(err.out_of_range ? MessageError::OutOfRange
                                          : MessageError::Domain,
                         err.message);
          break;
        }
        for (int64_t c = 0; c < rs.count; ++c)
          pos[k].push_back(rs.first - 1 + c);
        break;
      }
      case Expr::IndexMulti: {
        if (ix.args.size() != 1) refuse("malformed multi-index");
        const Val iv = expr(ix.args[0]);
        if (!iv.is_int) refuse("a multi-index of reals");
        if (check_leading_assign_size(k, iv.static_len(), false, false, true))
          return sel;
        if (iv.known) {
          for (double x : iv.kv)
            pos[k].push_back(known_position((long)x, ext[k], k, true));
          break;
        }
        // Values known only at run time: each is checked in order, as
        // Stan does, and contributes (value - 1) * stride to its cells.
        if (iv.kind != ViewKind::Array || array_dims(iv).size() != 1)
          refuse("a multi-index that is not a one-dimensional array");
        dyn_slot[k] = (int)dyn_values.size();
        const ValueId values = materialize(iv);
        vector<ValueId> checked_elems;
        checked_elems.reserve((size_t)iv.static_len());
        for (int64_t j = 0; j < iv.static_len(); ++j) {
          checked_elems.push_back(
              b_.check_index(to_i32(b_, b_.extract(values, {i32_k(b_, j)})),
                             ext[k], label(k, true)));
          pos[k].push_back(j);
        }
        dyn_values.push_back(iv.static_len() > 0 ? b_.concat(checked_elems)
                                                 : values);
        break;
      }
      default:
        refuse("index kind");
    }
  }
  // Cells in storage order: array axes outer-major, a matrix column-major.
  vector<size_t> order;
  for (size_t a = 0; a < depth; ++a) order.push_back(a);
  if (leaf == ViewKind::Matrix) {
    order.push_back(depth + 1);
    order.push_back(depth);
  } else if (leaf_rank(leaf) == 1) {
    order.push_back(depth);
  }
  // Each cell's position in each runtime multi-index.
  vector<vector<int32_t>> dyn_of_cell(dyn_values.size());
  vector<int64_t> at(dyn_values.size(), 0);
  auto walk = [&](auto&& self, size_t d, int64_t off) -> void {
    if (d == order.size()) {
      sel.offsets.push_back(off);
      for (size_t q = 0; q < at.size(); ++q)
        dyn_of_cell[q].push_back((int32_t)at[q]);
      return;
    }
    const size_t a = order[d];
    for (int64_t p : pos[a]) {
      if (dyn_slot[a] >= 0) {
        at[(size_t)dyn_slot[a]] = p;
        self(self, d + 1, off);
      } else {
        self(self, d + 1, off + p * stride[a]);
      }
    }
  };
  walk(walk, 0, 0);
  if (!sel.offsets.empty())
    for (size_t a = 0; a < n_axes; ++a) {
      if (dyn_slot[a] < 0) continue;
      const size_t q = (size_t)dyn_slot[a];
      // (values[j] - 1) * stride for each cell's position j.
      ValueId t = b_.gather(dyn_values[q], b_.constant_ivec(dyn_of_cell[q]));
      if (m_.type(t).elem == Elem::I32) {
        t = b_.binary(BinaryOp::ISub, t, c1());
        if (stride[a] != 1)
          t = b_.binary(BinaryOp::IMul, t, b_.constant_i32((int32_t)stride[a]));
      } else {
        t = b_.binary(BinaryOp::Sub, t, b_.constant(1.0));
        if (stride[a] != 1)
          t = b_.binary(BinaryOp::Mul, t, b_.constant((double)stride[a]));
        t = to_i32(b_, t);
      }
      sel.cell_shift =
          sel.cell_shift.valid() ? i32_add(b_, sel.cell_shift, t) : t;
    }

  Val shape;
  shape.is_int = base.is_int;
  vector<int64_t> kept;
  for (size_t a = 0; a < depth; ++a)
    if (!collapse[a]) kept.push_back((int64_t)pos[a].size());
  ViewKind rleaf = ViewKind::Flat;
  vector<int64_t> leaf_dims;
  int64_t rows = 0, cols = 0;
  if (leaf == ViewKind::Matrix) {
    const bool rk = !collapse[depth], ck = !collapse[depth + 1];
    rows = (int64_t)pos[depth].size();
    cols = (int64_t)pos[depth + 1].size();
    if (rk && ck) {
      rleaf = ViewKind::Matrix;
      leaf_dims = {rows, cols};
    } else if (rk) {
      rleaf = ViewKind::Vector;
      leaf_dims = {rows};
    } else if (ck) {
      rleaf = ViewKind::RowVector;
      leaf_dims = {cols};
    }
  } else if (leaf_rank(leaf) == 1 && !collapse[depth]) {
    rleaf = leaf;
    leaf_dims = {(int64_t)pos[depth].size()};
  }
  shape.set_cap_len((int64_t)sel.offsets.size());
  if (!kept.empty()) {
    shape.kind = ViewKind::Array;
    shape.leaf = rleaf;
    shape.set_cap_dims(kept);
    shape.mut_cap_dims().insert(shape.mut_cap_dims().end(), leaf_dims.begin(),
                                leaf_dims.end());
  } else {
    shape.kind = rleaf;
  }
  if (rleaf == ViewKind::Matrix) {
    shape.set_cap_rows(rows);
    shape.set_cap_cols(cols);
  }
  sel.collapsed = shape.kind == ViewKind::Flat;
  if (sel.collapsed && sel.offsets.size() != 1)
    refuse("internal: scalar index");
  if (sel.collapsed) shape.set_cap_len(1);
  sel.shape = shape;
  return sel;
}

ValueId Lowerer::offset_vector(const Selection& sel) {
  vector<int32_t> offsets;
  offsets.reserve(sel.offsets.size());
  for (int64_t o : sel.offsets) offsets.push_back((int32_t)o);
  ValueId idx = b_.constant_ivec(offsets);
  if (sel.shift.valid()) idx = i32_add(b_, idx, sel.shift);
  if (sel.cell_shift.valid()) idx = i32_add(b_, idx, sel.cell_shift);
  return idx;
}

ValueId Lowerer::slice_position_shift(const string& name, BuiltinSlice slice,
                                      const Val& matrix,
                                      const vector<int64_t>& indexes,
                                      const vector<Val>& runtime) {
  const int64_t rows = matrix.static_rows(), cols = matrix.static_cols();
  // check_slice_index of position k plus `extra`, against the extent of
  // its axis, when the position is known only at run time.
  vector<ValueId> checked(runtime.size());
  const auto check = [&](size_t k, int64_t extra, const char* suffix) {
    if (!runtime[k].v.valid()) return;
    ValueId at = extra != 0 && checked[k].valid() ? checked[k] : runtime[k].v;
    if (extra != 0) at = i32_add(b_, at, i32_k(b_, extra));
    const ValueId res =
        b_.check_index(at, slice_position_axis(slice, k) == 1 ? rows : cols,
                       index_check_label(name.c_str(), suffix));
    if (extra == 0) checked[k] = res;
  };
  if (slice == BuiltinSlice::Segment) {
    const bool array = matrix.kind == ViewKind::Array;
    const int64_t outer =
        array ? matrix.static_dims().front() : matrix.static_len();
    const int64_t width = (array && matrix.static_len() > 0 && outer > 0)
                              ? matrix.static_len() / outer
                              : 1;
    const auto check_seg = [&](ValueId val, const char* arg_name) {
      const string head = "segment: " + string(arg_name) + " is ";
      val = reject_if_args_pass(
          b_, b_.cmp(CmpOp::Le, val, c0()), val, MessageError::Domain,
          {head, ", but must be greater than 0"}, {val}, true);
      const string hi_tail =
          ", but must be less than or equal to " + to_string(outer);
      return reject_if_args_pass(b_, b_.cmp(CmpOp::Gt, val, i32_k(b_, outer)),
                                 val, MessageError::Domain, {head, hi_tail},
                                 {val}, true);
    };
    const ValueId from = check_seg(runtime[0].v, array ? "i" : "n");
    if (indexes[1] != 0)
      (void)check_seg(
          i32_add(b_, from, b_.constant_i32((int32_t)(indexes[1] - 1))),
          array ? "i+n-1" : "n");
    return scaled_zero_based(b_, from, width);
  }
  switch (slice) {
    case BuiltinSlice::Col:
      check(0, 0, " for columns of j");
      break;
    case BuiltinSlice::Row:
      check(0, 0, " for rows of i");
      break;
    case BuiltinSlice::SubCol:
      check(0, 0, " for rows of i");
      if (indexes[2] > 0) check(0, indexes[2] - 1, " for rows of i+nrows-1");
      check(1, 0, " for columns of j");
      break;
    case BuiltinSlice::SubRow:
      check(0, 0, " for rows of i");
      check(1, 0, " for columns of j");
      if (indexes[2] > 0) check(1, indexes[2] - 1, " for columns of j+ncols-1");
      break;
    case BuiltinSlice::Block:
      check(0, 0, " for rows of i");
      check(0, indexes[2] - 1, " for rows of i+nrows-1");
      check(1, 0, " for columns of j");
      check(1, indexes[3] - 1, " for columns of j+ncols-1");
      break;
    default:
      refuse_cat("internal: ", name, " has no runtime position");
  }
  ValueId shift;
  for (size_t k = 0; k < runtime.size(); ++k) {
    if (!runtime[k].v.valid()) continue;
    const ValueId idx_v = checked[k].valid() ? checked[k] : runtime[k].v;
    ValueId term = b_.binary(BinaryOp::ISub, idx_v, c1());
    if (slice_position_axis(slice, k) == 2 && rows != 1)
      term = b_.binary(BinaryOp::IMul, term, i32_k(b_, rows));
    shift = shift.valid() ? i32_add(b_, shift, term) : term;
  }
  return shift;
}

Val Lowerer::gather(const Val& base, const Selection& sel) {
  Val r = sel.shape;
  const bool static_offsets = !sel.shift.valid() && !sel.cell_shift.valid();
  bool in_bounds = true;
  for (int64_t o : sel.offsets)
    if (o < 0 || o >= base.static_len()) in_bounds = false;
  if (sel.collapsed) {
    if (base.known && static_offsets) {
      // A failed CheckIndex runs first; the placeholder is never read.
      r.known = true;
      r.kv = {in_bounds ? base.kv[(size_t)sel.offsets[0]]
                        : std::numeric_limits<double>::quiet_NaN()};
      if (r.is_int && !in_bounds) r.kv = {0.0};
      return r;
    }
    if (in_prepare_data_ && static_offsets && base.v.valid()) {
      const int64_t data_pos = data_at_of(base.v.v);
      if (data_pos >= 0) {
        r.known = true;
        r.kv = {in_bounds ? m_.data_pool[(size_t)(data_pos + sel.offsets[0])]
                          : std::numeric_limits<double>::quiet_NaN()};
        if (r.is_int && !in_bounds) r.kv = {0.0};
        return r;
      }
    }
    ValueId at = i32_k(b_, sel.offsets[0]);
    if (sel.shift.valid()) at = i32_add(b_, at, sel.shift);
    ValueId v = b_.extract(materialize(base), {at});
    if (base.is_int) v = to_i32(b_, v);
    r.v = v;
    if (static_offsets && in_bounds && base.v.valid()) {
      const int64_t data_pos = data_at_of(base.v.v);
      if (data_pos >= 0) {
        if (v.v >= data_scalars_.size()) data_scalars_.resize(v.v + 1);
        data_scalars_[v.v] = m_.data_pool[(size_t)(data_pos + sel.offsets[0])];
      }
    }
    return r;
  }
  if (sel.offsets.empty()) {
    r.known = true;
    r.kv.clear();
    return r;
  }
  if (base.known && static_offsets && in_bounds) {
    r.known = true;
    for (int64_t o : sel.offsets) r.kv.push_back(base.kv[(size_t)o]);
    return r;
  }
  bool identity =
      static_offsets && (int64_t)sel.offsets.size() == base.static_len();
  for (size_t k = 0; identity && k < sel.offsets.size(); ++k)
    identity = sel.offsets[k] == (int64_t)k;
  if (identity) {
    r.known = base.known;
    r.kv = base.kv;
    r.v = base.v;
    return r;
  }
  // Consecutive cells from a runtime start: one run, not an index each.
  bool run =
      sel.shift.valid() && !sel.cell_shift.valid() && sel.offsets.size() > 1;
  for (size_t k = 1; run && k < sel.offsets.size(); ++k)
    run = sel.offsets[k] == sel.offsets[0] + (int64_t)k;
  if (run) {
    ValueId start = sel.shift;
    if (sel.offsets[0] != 0)
      start = i32_add(b_, i32_k(b_, sel.offsets[0]), sel.shift);
    r.v = b_.gather_run(materialize(base), start, (int32_t)sel.offsets.size());
    return r;
  }
  r.v = b_.gather(materialize(base), offset_vector(sel));
  return r;
}

// ---------------------------------------------------------------------------
// Calls

bool Lowerer::autodiff(const Expr& e) const {
  if (opts.in_write_array) return false;
  const Frame& f = frames_.back();
  return mir::instantiated_autodiff(e, f.locals, [&](const Expr& v) {
    if (!f.typed) return true;
    const auto it = f.formals.find(v.name);
    return it != f.formals.end() ? it->second : f.locals;
  });
}

bool Lowerer::var_operand(const Expr& e) const {
  return opts.in_write_array ? !e.data_only : autodiff(e);
}

bool Lowerer::any_autodiff(const Expr& call) const {
  for (const Expr& a : call.args)
    if (autodiff(a)) return true;
  return false;
}

// A CallKernel on the graph kernel `opcode`, bound exactly as the graph
// executor binds an op with these slot lengths.
Val Lowerer::kernel(uint16_t opcode, const vector<Val>& args, Val out,
                    uint8_t variant, uint8_t adjoint_mask,
                    vector<int32_t> idata, const string& name,
                    std::shared_ptr<const void> udata, bool allow_bounded) {
  if (args.size() > 6) refuse_cat(name, ": too many kernel arguments");
  const bool integer = out.is_int;
  const int64_t out_len =
      out.scalar() ? 1 : (allow_bounded ? out.cap_len() : out.static_len());
  if (!out.scalar() && out_len == 0) {
    out.known = true;
    out.kv.clear();
    return out;
  }
  vector<ValueId> ins;
  vector<int64_t> lens;
  pack_ins_lens(args, ins, lens, false, {}, allow_bounded);
  KernelSite site;
  if (!bind_kernel_site(opcode, variant, lens, out_len, std::move(idata),
                        std::move(udata), &site))
    refuse_cat(name, ": graph kernel is unavailable");
  site.adjoint_mask = adjoint_mask;
  const uint32_t at = b_.add_site(std::move(site));
  const Type t = out.scalar() ? Type::scalar() : Type::vec((int32_t)out_len);
  ValueId y = b_.call_kernel(at, ins, {t})[0];
  if (integer && out.scalar()) y = to_i32(b_, y);
  out.v = y;
  out.known = false;
  out.kv.clear();
  return out;
}

Val Lowerer::sub_range(const Val& base, int64_t at, int64_t len, Val shape) {
  shape.set_cap_len(len);
  shape.is_int = base.is_int;
  if (len == 0) {
    shape.known = true;
    return shape;
  }
  if (base.known) {
    shape.known = true;
    shape.kv.assign(base.kv.begin() + at, base.kv.begin() + at + len);
    return shape;
  }
  vector<int32_t> idx;
  for (int64_t k = 0; k < len; ++k) idx.push_back((int32_t)(at + k));
  shape.v = b_.gather(materialize(base), b_.constant_ivec(idx));
  return shape;
}

// Serial reduce_sum: one call of the partial sum over the whole slice, with
// bounds 1 and size(slice), as CmdStan's serial path does.
Val Lowerer::reduce_sum(const Expr& e) {
  if (e.args.size() < 3)
    refuse(
        "reduce_sum: expected a partial-sum function, a sliced argument, "
        "and a grainsize");
  if (e.args[0].kind != Expr::Var)
    refuse("reduce_sum: the partial-sum argument is not a function name");
  if (e.unsized.depth != 0 || e.unsized.leaf != UnsizedLeaf::Real)
    refuse("reduce_sum: result is not a real");
  const mir::FunDef& f = lookup_callback_fn(e, "reduce_sum", "partial-sum");
  if (f.arg_names.size() != e.args.size())
    refuse("reduce_sum: partial-sum arity does not match the call");

  const Val slice = expr(e.args[1]);
  if (slice.kind != ViewKind::Array || slice.static_dims().empty())
    refuse("reduce_sum: the sliced argument is not an array");
  const Val grainsize = expr(e.args[2]);
  if (!is_int_scalar(grainsize))
    refuse("reduce_sum: grainsize is not an integer scalar");
  // The shared arguments are evaluated before the empty-slice return, as
  // in C++.
  vector<Val> args{slice, Val{}, Val{}};
  vector<bool> vars{autodiff(e.args[1]), false, false};
  for (size_t k = 3; k < e.args.size(); ++k) {
    args.push_back(expr(e.args[k]));
    check_unbounded(e.name, args.back());
    vars.push_back(!args.back().is_int && autodiff(e.args[k]));
  }
  check_unbounded(e.name, slice);
  const string positive = "reduce_sum grainsize must be positive";
  if (grainsize.known) {
    if (grainsize.kv[0] < 1) defer_domain(positive);
  } else {
    runtime_if(
        b_.cmp(CmpOp::Lt, materialize(grainsize), c1()),
        [&] { defer_domain(positive); }, [] {});
  }
  const int64_t n = slice.static_dims().front();
  const ReduceSumPolicy& policy = opts.reduce_sum;
  if (n == 0) {
    if (policy.enabled && policy.thread_safe)
      reduce_sum_fallbacks_.push_back("reduce_sum: empty slice");
    return known_scalar(0.0, false);
  }
  if (n > std::numeric_limits<int32_t>::max())
    refuse("reduce_sum: slice bound exceeds the Stan integer range");
  // An _lupdf functor inherits the caller's normalization; an _lpdf one
  // forces the normalized density.
  const bool propto = frame().propto && e.args[0].fn_propto;
  if (propto && opts.refuse_propto)
    refuse_cat(e.name,
               ": the terms propto drops depend on autodiff types that "
               "compile-time evaluation does not know");
  if (optional<Val> chunked =
          parallel_reduce_sum(e, f, args, vars, n, grainsize, propto))
    return *chunked;
  args[1] = known_scalar(1, true);
  args[2] = known_scalar((double)n, true);
  check_inline_depth();
  const size_t first_op = m_.num_ops();
  const optional<Val> out = callee_body(f, args, vars, propto);
  if (!out || !out->scalar() || out->is_int)
    refuse("reduce_sum: partial sum is not a real");
  // A serial compile of a call that has work enough for two chunks says
  // that threads would split it.
  if (policy.enabled && policy.thread_safe && policy.threads <= 1 &&
      reduce_sum_notice_.empty() && at_top_region() &&
      !observable_effects(f, funs_) &&
      ops_work_ns(m_, first_op, m_.num_ops()) >=
          2.0 * double(policy.min_chunk_ns))
    reduce_sum_notice_ = "reduce_sum over " + to_string(n) +
                         " elements runs on one thread; threads_per_chain "
                         "above 1 may split it across cores";
  return *out;
}

// The note names the partial-sum function, as the graph lowering's did.
void Lowerer::reduce_sum_note(const Expr& e, const string& why) {
  const string note = e.args[0].name + ": " + why;
  if (std::find(reduce_sum_fallbacks_.begin(), reduce_sum_fallbacks_.end(),
                note) == reduce_sum_fallbacks_.end())
    reduce_sum_fallbacks_.push_back(note);
}

Val Lowerer::chunk_view(const Val& v) const {
  if (v.known || v.static_len() == 0 || !v.v.valid()) return v;
  const int64_t at = data_at_of(v.v.v);
  if (at < 0) return v;
  Val known = v;
  known.known = true;
  known.v = ValueId{};
  const int64_t len = v.scalar() ? 1 : v.static_len();
  known.kv.assign(m_.data_pool.begin() + at, m_.data_pool.begin() + at + len);
  return known;
}

// The legacy graph lowering's partition and work rule
// (try_lower_parallel_reduce_sum): reduce_sum_static cuts chunks of exactly
// the grainsize; reduce_sum cuts parfor_partition's chunks, fewer when the
// estimated work of a chunk is below policy.min_chunk_ns. Nothing reads the
// thread count, so every threads_per_chain lowers the same program, and
// one thread runs the same chunks in order (stanlir_parfor.hpp).
optional<Val> Lowerer::parallel_reduce_sum(const Expr& e, const mir::FunDef& f,
                                           const vector<Val>& args,
                                           const vector<bool>& vars, int64_t n,
                                           const Val& grainsize, bool propto) {
  const ReduceSumPolicy& policy = opts.reduce_sum;
  if (!policy.enabled) return nullopt;
  const auto decline = [&](const string& why) -> optional<Val> {
    reduce_sum_note(e, why);
    return nullopt;
  };
  if (!policy.thread_safe) {
    // Such a build only ever runs one thread per chain.
    if (policy.threads <= 1) return nullopt;
    return decline("within-chain workers require a TLS-safe native build");
  }
  if (opts.in_write_array || !passes_ || !at_top_region())
    return decline("retained control-flow or write-array context");
  if (n <= 1) return decline("slice has at most one element");
  if (!grainsize.known || grainsize.kv[0] < 1 ||
      grainsize.kv[0] > std::numeric_limits<int32_t>::max())
    return decline("grainsize is not a known positive integer");
  const int64_t grain = (int64_t)grainsize.kv[0];
  if (observable_effects(f, funs_))
    return decline("callback has observable effects");

  // The chunk programs' arguments: known values (data included) become
  // constants of each chunk; the others are kernel operands, of which each
  // chunk reads a window.
  vector<Val> view(args.size());
  vector<ValueId> operands;
  vector<Val> inputs;
  vector<int> operand_of(args.size(), -1);
  for (size_t k = 0; k < args.size(); ++k) {
    if (k == 1 || k == 2) continue;
    view[k] = chunk_view(args[k]);
    if (view[k].known || (!view[k].scalar() && view[k].static_len() == 0))
      continue;
    if (view[k].is_int)
      return decline("an integer argument is not known at compile time");
    if (!view[k].v.valid()) return decline("argument has no value");
    const auto same = std::find(operands.begin(), operands.end(), view[k].v);
    operand_of[k] = (int)(same - operands.begin());
    if (same == operands.end()) {
      operands.push_back(view[k].v);
      inputs.push_back(view[k]);
    }
  }
  const Val& slice = view[0];
  const int64_t elem = slice.static_len() / n;

  const bool fixed = e.name == "reduce_sum_static";
  const auto dynamic_chunks = [&](int64_t cap) {
    return std::min<int64_t>(parfor_partition(n, grain, cap).chunks,
                             policy.max_chunks);
  };
  int64_t chunks =
      fixed ? 1 + (n - 1) / grain : dynamic_chunks(kParForMaxChunks);
  if (chunks <= 1) return decline("grainsize selects one chunk");
  if (chunks > policy.max_chunks)
    return decline("partition exceeds reduce_sum_max_chunks");

  struct Chunk {
    LowerResult r;
    vector<ReduceSumSpec::Window> windows;
  };
  string why;
  const auto lower_chunk = [&](int64_t c, int64_t total) -> optional<Chunk> {
    const ParForPartition partition{n, total};
    const int64_t first = fixed ? c * grain : partition.begin(c);
    const int64_t last = fixed ? std::min(n, first + grain) : partition.end(c);
    vector<Val> chunk_args = view;
    vector<bool> live(args.size(), false);
    Val& part = chunk_args[0];
    part.mut_cap_dims()[0] = last - first;
    part.set_cap_len((last - first) * elem);
    if (slice.known)
      part.kv.assign(slice.kv.begin() + first * elem,
                     slice.kv.begin() + last * elem);
    chunk_args[1] = known_scalar((double)(first + 1), true);
    chunk_args[2] = known_scalar((double)last, true);
    Chunk out;
    int64_t at = 0;
    for (size_t k = 0; k < args.size(); ++k) {
      if (operand_of[k] < 0) continue;
      const Val& a = chunk_args[k];
      const int64_t len = a.scalar() ? 1 : a.static_len();
      if (len == 0) continue;
      live[k] = true;
      out.windows.push_back(
          {operand_of[k], k == 0 ? first * elem : 0, len, at, (bool)vars[k]});
      at += len;
    }
    out.r =
        lower_reduce_chunk(funs_, f, chunk_args, live, vars, propto,
                           pullback_depth_ > 0, *passes_, opts.higher_order);
    if (!out.r.ok) {
      why = out.r.why;
      return nullopt;
    }
    return out;
  };
  optional<Chunk> first_chunk = lower_chunk(0, chunks);
  if (!first_chunk) return decline("child lowering: " + why);
  if (policy.min_chunk_ns > 0) {
    const double min_ns = double(policy.min_chunk_ns);
    const double chunk_ns = program_work_ns(*first_chunk->r.program);
    const int64_t affordable =
        fixed ? (chunk_ns >= min_ns ? chunks : 0)
              : std::min<int64_t>(chunks, int64_t(chunk_ns * chunks / min_ns));
    if (affordable < 2)
      return decline("estimated work is below the dispatch cost (" +
                     to_string(int64_t(chunk_ns * chunks / 1000)) +
                     " us for the slice)");
    // Fewer, longer chunks for cheap work, but none longer than
    // kParForMaxChunkLen.
    const int64_t affordable_chunks =
        fixed ? chunks : dynamic_chunks(affordable);
    if (affordable_chunks != chunks) {
      chunks = affordable_chunks;
      first_chunk = lower_chunk(0, chunks);
      if (!first_chunk) return decline("child lowering: " + why);
    }
  }
  auto spec = std::make_shared<ReduceSumSpec>();
  vector<bool> active(operands.size(), false);
  const auto add_child = [&](Chunk& chunk) {
    ReduceSumSpec::Child child;
    child.program = chunk.r.program;
    for (const auto& w : chunk.windows) {
      if (w.active) active[(size_t)w.input] = true;
      child.windows.push_back(w);
    }
    spec->children.push_back(std::move(child));
  };
  add_child(*first_chunk);
  for (int64_t c = 1; c < chunks; ++c) {
    optional<Chunk> chunk = lower_chunk(c, chunks);
    if (!chunk) return decline("child lowering: " + why);
    add_child(*chunk);
  }

  // At most six operands: the first ones pack into one vector.
  if (inputs.size() > 6) {
    const size_t packed = inputs.size() - 5;
    vector<int64_t> offset(packed, 0);
    vector<ValueId> parts;
    int64_t len = 0;
    bool any = false;
    for (size_t k = 0; k < packed; ++k) {
      offset[k] = len;
      len += inputs[k].scalar() ? 1 : inputs[k].static_len();
      parts.push_back(inputs[k].v);
      any = any || active[k];
    }
    Val joined = make_vec_val(ViewKind::Vector, len);
    joined.v = b_.concat(parts);
    for (auto& child : spec->children)
      for (auto& w : child.windows) {
        if ((size_t)w.input < packed) {
          w.offset += offset[(size_t)w.input];
          w.input = 0;
        } else {
          w.input -= (int)packed - 1;
        }
      }
    inputs.erase(inputs.begin(), inputs.begin() + (ptrdiff_t)packed);
    inputs.insert(inputs.begin(), joined);
    vector<bool> kept{any};
    kept.insert(kept.end(), active.begin() + (ptrdiff_t)packed, active.end());
    active = std::move(kept);
  }
  uint8_t mask = ad_mask_of(active);
  reduce_sum_chunks_.push_back(chunks);
  if (policy.threads <= 1 && reduce_sum_notice_.empty())
    reduce_sum_notice_ =
        "reduce_sum over " + to_string(n) + " elements runs its " +
        to_string(chunks) +
        " chunks on one thread; threads_per_chain above 1 may run them "
        "across cores with the same results";
  return kernel(OP_REDUCE_SUM, inputs, known_scalar(0.0, false), 0, mask, {},
                e.name, std::move(spec));
}

Val Lowerer::map_rect(const Expr& e) {
  if (e.args.size() != 5)
    refuse(
        "map_rect: expected function, shared parameters, job parameters, "
        "real data, and integer data");
  if (e.args[0].kind != Expr::Var)
    refuse("map_rect: callback argument is not a function name");
  if (e.unsized.depth != 0 || e.unsized.leaf != UnsizedLeaf::Vector)
    refuse("map_rect: result is not a vector");
  const mir::FunDef& f = lookup_callback_fn(e, "map_rect", "callback");
  if (f.arg_names.size() != 4)
    refuse("map_rect: callback arity does not match the call");

  const Val shared = expr(e.args[1]);
  const Val jobs = expr(e.args[2]);
  const Val real_data = expr(e.args[3]);
  const Val ints = expr(e.args[4]);
  check_unbounded("map_rect", shared);
  check_unbounded("map_rect", jobs);
  check_unbounded("map_rect", real_data);
  check_unbounded("map_rect", ints);
  if (shared.kind != ViewKind::Vector)
    refuse("map_rect: shared parameters are not a vector");
  const vector<int64_t> job_dims = array_dims(jobs);
  const vector<int64_t> real_dims = array_dims(real_data);
  if (jobs.kind != ViewKind::Array || jobs.leaf != ViewKind::Vector ||
      job_dims.size() != 2)
    refuse("map_rect: job parameters are not an array of vectors");
  if (real_data.kind != ViewKind::Array || real_data.leaf != ViewKind::Flat ||
      real_dims.size() != 2)
    refuse("map_rect: real data are not a two-dimensional array");
  if (!ints.is_int || ints.kind != ViewKind::Array ||
      e.args[4].unsized.depth != 2)
    refuse("map_rect: integer data are not a two-dimensional array");
  const vector<int64_t> int_dims = array_dims(ints);
  const int64_t n = job_dims[0];
  // A stored integer array may omit a trailing singleton dimension; the
  // value count recovers it.
  const int64_t int_width =
      int_dims.size() == 2
          ? int_dims[1]
          : (ints.known && n != 0 ? (int64_t)ints.kv.size() / n : 0);
  if (n != real_dims[0] || (int_dims.size() == 2 && n != int_dims[0]) ||
      (ints.known && (int64_t)ints.kv.size() != n * int_width))
    refuse("map_rect: job parameters and job data sizes do not match");
  const int64_t job_width = job_dims[1];
  const int64_t real_width = real_dims[1];

  const bool shared_var = autodiff(e.args[1]);
  const bool jobs_var = autodiff(e.args[2]);
  vector<ValueId> parts;
  int64_t total = 0;
  for (int64_t job = 0; job < n; ++job) {
    Val job_shape;
    job_shape.kind = ViewKind::Vector;
    Val real_shape;
    real_shape.kind = ViewKind::Array;
    real_shape.set_cap_dims({real_width});
    vector<Val> args{
        shared, sub_range(jobs, job * job_width, job_width, job_shape),
        sub_range(real_data, job * real_width, real_width, real_shape)};
    // Arrays are stored outer-major, so one job's integers are contiguous.
    if (ints.known) {
      vector<long> row(ints.kv.begin() + job * int_width,
                       ints.kv.begin() + (job + 1) * int_width);
      args.push_back(known_int_array(row, {int_width}));
    } else {
      Val int_shape;
      int_shape.kind = ViewKind::Array;
      int_shape.set_cap_dims({int_width});
      int_shape.is_int = true;
      args.push_back(sub_range(ints, job * int_width, int_width, int_shape));
    }
    check_inline_depth();
    const optional<Val> out = callee_body(
        f, args, {shared_var, jobs_var, false, false}, frame().propto);
    if (!out || out->kind != ViewKind::Vector)
      refuse("map_rect: callback result is not a vector");
    if (out->static_len() == 0) continue;
    parts.push_back(as_real(*out));
    total += out->static_len();
  }
  Val r = make_vec_val(ViewKind::Vector, total);
  if (total == 0) {
    r.known = true;
    return r;
  }
  r.v = parts.size() == 1 ? parts[0] : b_.concat(parts);
  return r;
}

optional<Val> Lowerer::ranged_reduction(const Expr& e) {
  if (e.fn_lib != Expr::Lib::StanLib || e.args.size() != 1) return nullopt;
  const string& name = e.name;
  const ReductionKind kind = classify_reduction(name);
  if (kind == ReductionKind::None || kind == ReductionKind::DotSelf ||
      is_binary_reduction(kind))
    return nullopt;
  const Expr& arg = e.args[0];
  if (mir::is_unsized(e, UnsizedLeaf::Int)) return nullopt;

  if (is_fixed_width_affine_slice_pure(arg)) return nullopt;
  if (should_prefer_unroll(
          (kind == ReductionKind::LogSumExp || kind == ReductionKind::Prod)
              ? UnrollSite::RangedLseOrProd
              : UnrollSite::RangedReduction))
    return nullopt;

  RuntimeRange range;
  bool ad = false;
  if (const optional<RangeArgument> r = runtime_range(arg)) {
    if (r->literal) return call(with_argument(e, 0, *r->literal));
    range = r->range;
    ad = autodiff(arg.args[0]);
  } else if (arg.kind == Expr::FunApp && arg.fn_lib == Expr::Lib::StanLib &&
             (arg.name == "head" || arg.name == "tail") &&
             arg.args.size() == 2 && arg.args[0].unsized.depth == 0 &&
             (mir::is_unsized(arg.args[0], UnsizedLeaf::Vector) ||
              mir::is_unsized(arg.args[0], UnsizedLeaf::RowVector)) &&
             arg.args[1].kind != Expr::LitInt) {
    if (arg.args[1].kind == Expr::Var) {
      if (const Binding* b = lookup(arg.args[1].name);
          b && b->val.scalar() && b->val.is_int && b->val.known)
        return nullopt;
    }
    const bool is_head = arg.name == "head";
    const Val base = expr(arg.args[0]);
    const Val nv = expr(arg.args[1]);
    if (!is_int_scalar(nv)) refuse_cat(arg.name, ": size must be an integer");
    if (nv.known && arg.args[0].kind == Expr::Var) {
      Expr literal = arg;
      const long v = (long)nv.kv[0];
      literal.args[1].kind = Expr::LitInt;
      literal.args[1].lit_i = v;
      literal.args[1].raw = to_string(v);
      literal.args[1].args.clear();
      return call(with_argument(
          e, 0, rewritten_exprs_.emplace_back(std::move(literal))));
    }
    range.base = to_real(base);
    const ValueId n_raw = materialize(nv);
    const ValueId n_checked = if_one(
        b_, b_.cmp(CmpOp::Ne, n_raw, c0()),
        [&] {
          return b_.check_index(
              n_raw, range.base.static_len(),
              is_head ? "head for size of n" : "tail for size of n");
        },
        [&] { return n_raw; });
    if (is_head) {
      range.lo = c1();
      range.hi = n_checked;
    } else {
      range.hi = i32_k(b_, range.base.static_len());
      range.lo =
          i32_add(b_, b_.binary(BinaryOp::ISub, range.hi, n_checked), c1());
    }
    ad = autodiff(arg.args[0]);
  } else {
    return nullopt;
  }

  const uint8_t ad_mask = ad ? 0x1 : 0x0;
  const uint8_t grouping =
      (uint8_t)(ad ? SumGrouping::InOrder : SumGrouping::Compensated);
  const auto empty_err = [&](const char* msg) {
    defer_invalid(msg);
    return known_scalar(0.0, false);
  };
  if (kind != ReductionKind::Min && kind != ReductionKind::Max) {
    if (range.base.static_len() == 0) {
      if (kind == ReductionKind::Sum) return known_scalar(0.0, false);
      if (kind == ReductionKind::Prod) return known_scalar(1.0, false);
      if (kind == ReductionKind::LogSumExp)
        return known_scalar(minmax_empty_val(true), false);
      return empty_err(empty_moment_msg(kind));
    }
    const uint16_t op = kind == ReductionKind::Sum         ? OP_SUM_VEC
                        : kind == ReductionKind::Prod      ? OP_PROD_VEC
                        : kind == ReductionKind::LogSumExp ? OP_LOG_SUM_EXP
                        : kind == ReductionKind::Mean      ? OP_MEAN
                        : kind == ReductionKind::Sd        ? OP_SD
                                                           : OP_VARIANCE;
    const uint8_t grp =
        (kind == ReductionKind::Sum || kind == ReductionKind::Mean) ? grouping
                                                                    : 0;
    return ranged_kernel(op, {range}, Val{}, grp, ad_mask, name);
  }
  // min / max on a runtime range: Stan returns +/-inf for an empty range,
  // first wins on ties, and non-AD propagates NaN.
  const bool is_max = kind == ReductionKind::Max;
  const double empty_val = minmax_empty_val(is_max);
  if (range.base.static_len() == 0) return known_scalar(empty_val, false);
  const ValueId bv = materialize(range.base);
  Val out;
  out.v = if_one(
      b_, b_.cmp(CmpOp::Le, range.lo, range.hi),
      [&] {
        const ValueId lo0 = i32_sub1(b_, range.lo);
        const ValueId hi0 = i32_sub1(b_, range.hi);
        return emit_minmax_body(b_, lo0, range.lo, hi0, is_max,
                                /*prop_nan=*/!ad,
                                [&](ValueId i) { return b_.extract(bv, {i}); });
      },
      [&] { return b_.constant(empty_val); });
  return out;
}

Val Lowerer::rng(const Expr& e) {
  // Only generated quantities (or blocks with allow_rng, such as transformed
  // data or opt-in standalone compilations) draw. A callback has no generator
  // bound.
  if (!opts.in_write_array && !opts.allow_rng)
    refuse_cat("random number generator ", e.name,
               " outside generated quantities");
  const ScalarRng* const scalar_fam = scalar_rng_family(e.name);
  const bool cat_like = e.name == "categorical_rng" ||
                        e.name == "categorical_logit_rng" ||
                        e.name == "poisson_binomial_rng";
  const LibraryRngSpec* lib_spec = library_rng_spec(e.name);
  const bool is_dirichlet = e.name == "dirichlet_rng";
  const bool is_mvn =
      e.name == "multi_normal_cholesky_rng" || e.name == "multi_normal_rng";
  if (!scalar_fam && !cat_like && !lib_spec && !is_dirichlet && !is_mvn)
    refuse_cat("random number generator ", e.name);
  vector<Val> args;
  args.reserve(e.args.size());
  for (const Expr& a : e.args) args.push_back(expr(a));

  uint8_t variant = 0;
  Val out;
  vector<int32_t> idata;
  const auto is_loc_array = [](const Val& v, bool require_nonempty) {
    return v.kind == ViewKind::Array && v.array_depth() == 1 &&
           is_vec_or_row(v.leaf) &&
           (!require_nonempty ||
            (!v.static_dims().empty() && v.static_dims()[0] > 0));
  };
  const auto emit_rng = [&](uint8_t var, const vector<ValueId>& k_ins,
                            const vector<int64_t>& k_lens, int64_t out_len,
                            vector<int32_t> k_idata, bool scalar) {
    used_rng_ = true;
    return emit_bound_kernel(
        b_, OP_RNG, var, k_ins, k_lens, out_len, std::move(k_idata), nullptr,
        e.name + ": graph kernel is unavailable", true, scalar, false, true,
        [&](const string& msg) { refuse(msg); })[0];
  };
  const auto set_arr_out = [&](int64_t n, bool is_int) {
    out.kind = ViewKind::Array;
    out.is_int = is_int;
    out.set_cap_len(n);
    out.set_cap_dims({n});
  };
  if (scalar_fam) {
    // Draws stay runtime values: nothing folds them, and an integer draw
    // used as a size or index is refused like any other runtime integer.
    const bool int_family = scalar_rng_is_int(*scalar_fam);
    const auto leaf = int_family ? UnsizedLeaf::Int : UnsizedLeaf::Real;
    const bool promoted_int =
        int_family && e.promoted && e.unsized.leaf == UnsizedLeaf::Real;
    if (e.unsized.depth > 1 || (e.unsized.leaf != leaf && !promoted_int))
      refuse_cat(e.name, ": result type does not match scalar RNG family");
    if (args.size() != scalar_rng_arity(*scalar_fam))
      refuse_cat(e.name, ": wrong number of arguments");
    if ((*scalar_fam == ScalarRng::Binomial ||
         *scalar_fam == ScalarRng::BetaBinomial) &&
        e.args[0].unsized.leaf != UnsizedLeaf::Int)
      refuse_cat(e.name, ": first argument must be int");
    int container_mask = 0;
    int64_t out_len = 1;
    for (size_t k = 0; k < args.size(); ++k) {
      const auto& type = e.args[k].unsized;
      const bool num =
          type.leaf == UnsizedLeaf::Real || type.leaf == UnsizedLeaf::Int;
      if (type.depth == 0 && num) {
        if (!args[k].scalar()) refuse_cat(e.name, ": expected scalar storage");
      } else {
        if (!(type.depth == 1 && num) &&
            !(type.depth == 0 && (type.leaf == UnsizedLeaf::Vector ||
                                  type.leaf == UnsizedLeaf::RowVector)))
          refuse_cat(e.name, ": expected scalar or one-dimensional arguments");
        // Containers whose lengths disagree still lower: the kernel calls
        // Stan Math with each argument's own length, and Stan Math rejects
        // the call before it draws, as CmdStan does at run time. The output
        // takes the first container's length.
        if (container_mask == 0) out_len = args[k].static_len();
        container_mask |= 1 << k;
      }
    }
    if ((e.unsized.depth == 1) != (container_mask != 0))
      refuse_cat(e.name, ": result shape does not match RNG arguments");
    if (container_mask != 0) {
      idata.push_back(container_mask);
      set_arr_out(out_len, int_family && !promoted_int);
    } else {
      out.is_int = int_family && !promoted_int;
    }
    variant = static_cast<uint8_t>(*scalar_fam);
  } else if (cat_like) {
    const bool promoted_int = e.promoted && e.unsized.leaf == UnsizedLeaf::Real;
    // poisson_binomial_rng also takes a row_vector or an array[] real,
    // which the kernel reads as the same flat probabilities.
    const bool probabilities =
        args.size() == 1 &&
        (args[0].kind == ViewKind::Vector ||
         (e.name == "poisson_binomial_rng" &&
          (args[0].kind == ViewKind::RowVector ||
           (args[0].kind == ViewKind::Array && args[0].array_depth() == 1 &&
            leaf_rank(args[0].leaf) == 0 && !args[0].is_int))));
    if (e.unsized.depth != 0 ||
        (e.unsized.leaf != UnsizedLeaf::Int && !promoted_int) || !probabilities)
      refuse_cat(e.name,
                 ": expected a vector argument and scalar integer result");
    variant = e.name == "categorical_logit_rng"  ? kCategoricalLogitRngVariant
              : e.name == "poisson_binomial_rng" ? kPoissonBinomialRngVariant
                                                 : kCategoricalRngVariant;
    out.is_int = !promoted_int;
  } else if (lib_spec) {
    const LibraryRngSpec* spec = lib_spec;
    // OP_RNG's library families (rng_draw.cpp): idata holds each
    // argument's rows and columns, zero for a non-matrix.
    if (args.size() != spec->arity)
      refuse_cat(e.name, ": expected ", to_string(spec->arity), " arguments");
    // bernoulli_logit_glm_rng accepts both vector and scalar (real/int)
    // intercepts; dispatch scalar intercepts to the dedicated kernel.
    if (spec->family == LibraryRng::BernoulliLogitGlm &&
        e.args[1].unsized.depth == 0 &&
        (e.args[1].unsized.leaf == UnsizedLeaf::Real ||
         e.args[1].unsized.leaf == UnsizedLeaf::Int) &&
        args[1].scalar()) {
      spec = library_rng_spec(
          static_cast<uint8_t>(LibraryRng::BernoulliLogitGlmScalar));
      if (!spec) refuse_cat(e.name, ": scalar intercept kernel is unavailable");
    }
    // multi_student_t_rng and multi_normal_prec_rng also take an array of
    // locations, which Stan Math draws in one call. idata gives the location
    // argument the number of locations and their length.
    const bool student_t = spec->family == LibraryRng::MultiStudentT ||
                           spec->family == LibraryRng::MultiStudentTCholesky;
    const bool locations =
        student_t && args.size() > 1 && is_loc_array(args[1], true);
    if (spec->family == LibraryRng::MultiNormalPrec && args.size() == 2 &&
        is_loc_array(args[0], false) && args[0].static_len() == 0 &&
        args[1].kind == ViewKind::Matrix) {
      if (args[1].static_rows() <= 0)
        defer_domain("multi_normal_prec_rng: Precision matrix rows is " +
                     to_string(args[1].static_rows()) +
                     ", but must be positive!");
      else
        defer_domain(
            "multi_normal_prec_rng: number of location parameter "
            "vectors is 0, but must be positive!");
      Val empty = as_known_empty(args[0]);
      empty.leaf = ViewKind::Vector;
      return empty;
    }
    const bool prec_locations = spec->family == LibraryRng::MultiNormalPrec &&
                                !args.empty() && is_loc_array(args[0], true);
    const bool row_design = spec->family == LibraryRng::BernoulliLogitGlm ||
                            spec->family == LibraryRng::BernoulliLogitGlmScalar;
    for (size_t k = 0; k < spec->arity; ++k) {
      const mir::UnsizedView& type = e.args[k].unsized;
      const bool scalar_type =
          type.leaf == UnsizedLeaf::Real || type.leaf == UnsizedLeaf::Int;
      const bool location_array =
          (locations && k == 1) || (prec_locations && k == 0);
      bool matches = type.depth == (location_array ? 1u : 0u);
      switch (spec->args[k]) {
        case RngArgumentKind::Real:
          matches = matches && scalar_type && args[k].scalar();
          break;
        case RngArgumentKind::Int:
          matches =
              matches && type.leaf == UnsizedLeaf::Int && args[k].scalar();
          break;
        case RngArgumentKind::Vector:
          matches = matches && (type.leaf == UnsizedLeaf::Vector ||
                                type.leaf == UnsizedLeaf::RowVector);
          break;
        case RngArgumentKind::Matrix:
          // Stan Math's GLM RNG also takes a row vector design matrix, which
          // it reads as one row.
          matches = matches && ((type.leaf == UnsizedLeaf::Matrix &&
                                 args[k].kind == ViewKind::Matrix) ||
                                (row_design && k == 0 &&
                                 type.leaf == UnsizedLeaf::RowVector &&
                                 args[k].kind == ViewKind::RowVector));
          break;
      }
      if (!matches) refuse_cat(e.name, ": unsupported argument types");
      const bool matrix = spec->args[k] == RngArgumentKind::Matrix;
      const auto push_pair = [&](int32_t a, int32_t b) {
        idata.push_back(a);
        idata.push_back(b);
      };
      if (matrix && args[k].kind == ViewKind::RowVector)
        push_pair(1, (int32_t)args[k].static_len());
      else if (location_array)
        push_pair((int32_t)args[k].static_dims()[0],
                  (int32_t)(args[k].static_len() / args[k].static_dims()[0]));
      else
        push_pair(matrix ? (int32_t)args[k].static_rows() : 0,
                  matrix ? (int32_t)args[k].static_cols() : 0);
    }
    int64_t rows = 1, cols = 1;
    switch (spec->family) {
      case LibraryRng::Multinomial:
      case LibraryRng::MultinomialLogit:
      case LibraryRng::DirichletMultinomial:
      case LibraryRng::MultiNormalPrec:
        rows = args[0].static_len();
        break;
      case LibraryRng::MultiStudentT:
      case LibraryRng::MultiStudentTCholesky:
        rows = args[1].static_len();
        break;
      case LibraryRng::LkjCorr:
      case LibraryRng::LkjCorrCholesky:
        rows = cols = int_of(e.args[0]);
        if (rows < 0) refuse_cat(e.name, ": negative dimension");
        break;
      case LibraryRng::Wishart:
      case LibraryRng::WishartCholesky:
      case LibraryRng::InvWishart:
      case LibraryRng::InvWishartCholesky:
        rows = idata[2];
        cols = idata[3];
        break;
      case LibraryRng::HmmLatent:
        rows = idata[1];
        break;
      case LibraryRng::BernoulliLogitGlm:
      case LibraryRng::BernoulliLogitGlmScalar:
        rows = idata[0];
        break;
      case LibraryRng::MatrixNormalPrec:
        rows = idata[0];
        cols = idata[1];
        break;
      case LibraryRng::OrderedLogistic:
      case LibraryRng::OrderedProbit:
      case LibraryRng::Hypergeometric:
        break;
    }
    switch (spec->result) {
      case RngResultKind::Int:
        if (e.unsized.depth != 0) refuse_cat(e.name, ": result shape");
        out.is_int = !(e.promoted && e.unsized.leaf == UnsizedLeaf::Real);
        break;
      case RngResultKind::IntArray:
        set_arr_out(rows, true);
        break;
      case RngResultKind::Vector:
        out.kind = e.unsized.leaf == UnsizedLeaf::RowVector
                       ? ViewKind::RowVector
                       : ViewKind::Vector;
        out.set_cap_len(rows);
        if (locations || prec_locations) {
          out.kind = ViewKind::Array;
          out.leaf = ViewKind::Vector;
          out.set_cap_dims(locations ? vector<int64_t>{idata[2], idata[3]}
                                     : vector<int64_t>{idata[0], idata[1]});
        }
        break;
      case RngResultKind::Matrix:
        out = make_matrix_val(rows, cols);
        break;
    }
    variant = static_cast<uint8_t>(spec->family);
  } else if (is_dirichlet) {
    if (args.size() != 1 || args[0].kind != ViewKind::Vector)
      refuse("dirichlet_rng: expected one concentration vector");
    if (args[0].static_len() == 0) {
      // Stan Math reads the first element of an empty vector; the draw
      // checks its size first (dirichlet_rng_draw).
      defer_invalid(
          "dirichlet_rng: prior sample sizes has size 0, but must "
          "have a non-zero size");
      return as_known_empty(args[0]);
    }
    variant = kDirichletRngVariant;
    out.kind = ViewKind::Vector;
    out.set_cap_len(args[0].static_len());
  } else {
    // An empty array of locations: Stan Math reads the first of them, and
    // the draw compares the size of the (flattened, empty) locations with
    // the covariance first (multi_normal_rng_draw).
    if (args.size() == 2 && args[0].kind == ViewKind::Array &&
        args[0].leaf == ViewKind::Vector && args[0].static_len() == 0 &&
        args[1].kind == ViewKind::Matrix &&
        args[1].static_rows() == args[1].static_cols()) {
      defer_invalid(e.name +
                    ": Size of location parameter (0) and rows of "
                    "covariance parameter (" +
                    to_string(args[1].static_rows()) + ") must match in size");
      return as_known_empty(args[0]);
    }
    // A location is a vector or a row_vector (the draw is a vector either
    // way), or an array of them.
    const bool located =
        args.size() == 2 && args[1].kind == ViewKind::Matrix &&
        (is_vec_or_row(args[0].kind) || is_loc_array(args[0], false));
    if (!located)
      refuse(
          "multi_normal_rng: expected a location vector and a covariance "
          "matrix");
    variant = e.name == "multi_normal_cholesky_rng"
                  ? kMultiNormalCholeskyRngVariant
                  : kMultiNormalRngVariant;
    if (args[0].kind == ViewKind::Array) {
      // Stan Math checks every location, factors the covariance once and
      // then draws each location's normals in order: the same values as
      // one draw per location.
      const int64_t k_locations = args[0].static_dims().at(0);
      const int64_t n =
          k_locations > 0 ? args[0].static_len() / k_locations : 0;
      if (n <= 0 || args[1].static_rows() != n || args[1].static_cols() != n)
        refuse("multi_normal_rng: covariance shape must match the location");
      const ValueId mu = materialize(args[0]);
      const ValueId sigma = materialize(args[1]);
      vector<ValueId> draws;
      for (int64_t k = 0; k < k_locations; ++k) {
        const ValueId loc =
            b_.gather_run(mu, b_.constant_i32((int32_t)(k * n)), (int32_t)n);
        draws.push_back(emit_rng(variant, {loc, sigma}, {n, n * n}, n,
                                 {(int32_t)n}, false));
      }
      Val drawn =
          with_value(args[0], draws.size() == 1 ? draws[0] : b_.concat(draws));
      drawn.leaf = ViewKind::Vector;
      drawn.is_int = false;
      return drawn;
    }
    if (args[1].static_rows() != args[0].static_len() ||
        args[1].static_cols() != args[0].static_len())
      refuse("multi_normal_rng: covariance shape must match the location");
    out.kind = ViewKind::Vector;
    out.set_cap_len(args[0].static_len());
    idata.push_back((int32_t)out.static_len());
  }

  if (args.size() > 6) refuse_cat(e.name, ": too many kernel arguments");
  vector<ValueId> ins;
  vector<int64_t> lens;
  for (const Val& a : args) {
    ValueId x = materialize(a);
    // The kernel reads doubles; integer arguments widen exactly.
    if (is_int_scalar(a)) x = to_f64(b_, x);
    ins.push_back(x);
    lens.push_back(a.scalar() ? 1 : a.static_len());
  }
  ValueId y = emit_rng(variant, ins, lens, out.scalar() ? 1 : out.static_len(),
                       std::move(idata), out.scalar());
  if (out.is_int && out.scalar()) y = to_i32(b_, y);
  out.v = y;
  return out;
}

Val Lowerer::int_elementwise(const Val& a, const Val* b,
                             FunctionRef<Val(const Val&, const Val*)> f) {
  const Val& shape = a.scalar() && b ? *b : a;
  if (b && !a.scalar() && !b->scalar() && a.static_len() != b->static_len())
    refuse("elementwise operands of different sizes");
  const auto element = [&](const Val& x, int64_t k) {
    if (x.scalar()) return x;
    if (x.known) return known_scalar(x.kv[(size_t)k], true);
    return make_val(to_i32(b_, b_.extract(x.v, {i32_k(b_, k)})), true);
  };
  vector<Val> parts;
  bool all_known = true;
  for (int64_t k = 0; k < shape.static_len(); ++k) {
    const Val y = b ? element(*b, k) : Val{};
    parts.push_back(f(element(a, k), b ? &y : nullptr));
    all_known = all_known && parts.back().known;
  }
  Val out = shape;
  out.is_int = true;
  out.kv.clear();
  if (all_known) {
    out.known = true;
    out.v = ValueId{};
    for (const Val& p : parts) out.kv.push_back(p.kv[0]);
    return out;
  }
  vector<ValueId> cells;
  for (const Val& p : parts) cells.push_back(to_f64(b_, materialize(p)));
  out.known = false;
  out.v = b_.concat(cells);
  return out;
}

Val Lowerer::fold_or_defer(FunctionRef<double()> f, bool is_int) {
  optional<pair<MessageError, string>> deferred;
  try {
    return known_scalar(f(), is_int);
  } catch (const std::domain_error& e) {
    deferred.emplace(message_error_of(e), e.what());
  } catch (const std::out_of_range& e) {
    deferred.emplace(message_error_of(e), e.what());
  } catch (const std::invalid_argument& e) {
    deferred.emplace(message_error_of(e), e.what());
  } catch (const std::logic_error&) {
    throw;
  } catch (const std::exception& e) {
    deferred.emplace(message_error_of(e), e.what());
  }
  // Stan throws when the expression runs, which may be never.
  deferred_error(deferred->first, deferred->second);
  return known_scalar(0, is_int);
}

Val Lowerer::elementwise_unary(UnaryOp op, uint32_t aux, const Val& a,
                               bool integer) {
  Val r = a;
  r.known = false;
  r.kv.clear();
  if (integer && !a.scalar() && a.is_int)
    return int_elementwise(a, nullptr, [&](const Val& x, const Val*) {
      return elementwise_unary(op, aux, x, true);
    });
  // Negation is exact, so a known value negates now: a literal such as
  // -0.05 stays a compile-time constant.
  if (!integer && op == UnaryOp::Neg && a.known && !a.is_int) {
    for (double& x : r.kv = a.kv) x = -x;
    r.known = true;
    return r;
  }
  if (integer) {
    if (!is_int_scalar(a)) refuse("integer operation on containers");
    if (a.known) {
      const int x = (int)a.kv[0];
      if (op == UnaryOp::INeg)
        return fold_or_defer([&] { return (double)int_negate(x); }, true);
      if (op == UnaryOp::IAbs) return known_scalar((double)int_abs(x), true);
    }
    r.v = b_.emit1(OpKind::Unary, (uint16_t)op, {materialize(a)},
                   Type::scalar(Elem::I32), aux);
    r.is_int = true;
    return r;
  }
  const ValueId x = as_real(a);
  Type t = m_.type(x);
  t.flags &= kStaticVar;
  const uint8_t fl =
      ((op == UnaryOp::Log1p && aux == kLog1pChecked) || op == UnaryOp::Log1m)
          ? kMayThrow
          : 0;
  r.v = b_.emit1(OpKind::Unary, (uint16_t)op, {x}, t, aux, 0, fl);
  r.is_int = false;
  return r;
}

// Stan Math's pow of a var and a constant exponent returns sqrt, the base,
// square or inv for 0.5, 1, 2 and -1 (rev/fun/pow.hpp), so these take that
// function's value and derivative rather than std::pow's. A data base keeps
// std::pow, which differs from sqrt at -0 and -inf.
// Stan Math's pow of a var base and a constant exponent (the callers check
// both types; a double base takes std::pow), for a scalar and
// for every container (the Eigen overload directly, std::vector through
// apply_scalar_binary), hands the exponents 0.5, 1, 2, -2, -1 and -0.5 to
// sqrt, the identity, square, inv_square, inv and inv_sqrt, whose
// pullbacks are not pow's. inv_square of a var is its own function, but of
// an Eigen container of vars it is inv(square(x)), which chains two
// pullbacks; an array reaches the scalar function element by element.
optional<Val> Lowerer::var_pow(const Val& a, const Val& b) {
  if (!b.known || !b.scalar() || a.known || a.is_int) return nullopt;
  const double e = b.kv[0];
  if (e == 1.0) return to_real(a);
  if (e == -2.0) {
    const ViewKind leaf = a.kind == ViewKind::Array ? a.leaf : a.kind;
    if (!a.scalar() && leaf != ViewKind::Flat)
      return elementwise_unary(UnaryOp::Inv, 0,
                               elementwise_unary(UnaryOp::Square, 0, a, false),
                               false);
    return elementwise_unary(UnaryOp::Table, OP_INV_SQUARE, a, false);
  }
  if (e == -0.5)
    return elementwise_unary(UnaryOp::Table, OP_INV_SQRT, a, false);
  const UnaryOp u = e == 0.5    ? UnaryOp::Sqrt
                    : e == 2.0  ? UnaryOp::Square
                    : e == -1.0 ? UnaryOp::Inv
                                : UnaryOp::Count_;
  if (u == UnaryOp::Count_) return nullopt;
  return elementwise_unary(u, 0, a, false);
}

Val Lowerer::elementwise_binary(BinaryOp op, const Val& a, const Val& b,
                                uint8_t law, bool integer) {
  if (!a.scalar() && !b.scalar() && a.static_len() != b.static_len())
    refuse("elementwise operands of different sizes");
  Val r = a.scalar() ? b : a;
  r.known = false;
  r.kv.clear();
  if (integer && (!a.scalar() || !b.scalar()) && a.is_int && b.is_int)
    return int_elementwise(a, &b, [&](const Val& x, const Val* y) {
      return elementwise_binary(op, x, *y, law, true);
    });
  if (integer) {
    if (!a.scalar() || !b.scalar() || !a.is_int || !b.is_int)
      refuse("integer operation on containers");
    if (a.known && b.known) {
      const int x = (int)a.kv[0], y = (int)b.kv[0];
      const IntOp iop = op == BinaryOp::IAdd   ? IntOp::Add
                        : op == BinaryOp::ISub ? IntOp::Sub
                        : op == BinaryOp::IMul ? IntOp::Mul
                        : op == BinaryOp::IDiv ? IntOp::Div
                                               : IntOp::Mod;
      return fold_or_defer([&] { return (double)int_arith(iop, x, y); }, true);
    }
    r.v = b_.binary(op, materialize(a), materialize(b));
    r.is_int = true;
    const auto fits_i32 = [](int64_t x) {
      return x >= INT32_MIN && x <= INT32_MAX;
    };
    if (op == BinaryOp::IAdd || op == BinaryOp::ISub) {
      const bool add = op == BinaryOp::IAdd;
      const auto alo = int_lo_of(a), ahi = int_hi_of(a);
      const auto blo = add ? int_lo_of(b) : int_hi_of(b);
      const auto bhi = add ? int_hi_of(b) : int_lo_of(b);
      optional<int64_t> nlo, nhi;
      if (alo && blo && fits_i32(add ? *alo + *blo : *alo - *blo))
        nlo = add ? *alo + *blo : *alo - *blo;
      if (ahi && bhi && fits_i32(add ? *ahi + *bhi : *ahi - *bhi))
        nhi = add ? *ahi + *bhi : *ahi - *bhi;
      set_int_bounds(&r, nlo, nhi);
    }
    return r;
  }
  // An empty container (`mu + sigma` with mu a vector[0]) has no cells to
  // compute; the op's value type would otherwise be the scalar operand's.
  if (!r.scalar() && r.static_len() == 0) {
    r.known = true;
    r.is_int = false;
    r.v = ValueId{};
    return r;
  }
  // Known real scalars fold: one IEEE operation gives the same bits now as
  // at run time, and a branch on the result then lowers only its arm (a
  // recursive function of a known argument ends).
  if (a.known && b.known && a.scalar() && b.scalar() &&
      (op == BinaryOp::Add || op == BinaryOp::Sub || op == BinaryOp::Mul ||
       op == BinaryOp::Div)) {
    const double x = a.kv[0], y = b.kv[0];
    const double z = op == BinaryOp::Add   ? x + y
                     : op == BinaryOp::Sub ? x - y
                     : op == BinaryOp::Mul ? x * y
                                           : x / y;
    return known_scalar(z, false);
  }
  // Only the IEEE-754 signed-zero identities preserve the sign of zero under
  // round-to-nearest-even: x + (-0.0), (-0.0) + x and x - (+0.0) are x, while
  // x + (+0.0), (+0.0) + x and x - (-0.0) turn -0.0 into +0.0.
  const auto is_signed_zero = [](const Val& v, bool neg) {
    return v.known && v.scalar() && v.kv[0] == 0.0 &&
           std::signbit(v.kv[0]) == neg;
  };
  if (op == BinaryOp::Add) {
    if (is_signed_zero(b, true)) return to_real(a);
    if (is_signed_zero(a, true)) return to_real(b);
  } else if (op == BinaryOp::Sub && is_signed_zero(b, false)) {
    return to_real(a);
  }
  // A square var matrix plus its own transpose (`a + a'`): Stan Math's
  // add callback updates the shared vars of both views coefficient by
  // coefficient, so a's adjoint takes the two contributions interleaved.
  // OP_ADD's transpose variant adds them in that order into a alone.
  if (op == BinaryOp::Add && !integer && !opts.in_write_array &&
      a.kind == ViewKind::Matrix && b.kind == ViewKind::Matrix &&
      a.static_rows() == a.static_cols() &&
      b.static_rows() == a.static_rows() &&
      b.static_cols() == a.static_cols() && a.static_rows() > 1 && !a.known &&
      !b.known && a.v.valid() && b.v.valid() && m_.type(a.v).has(kStaticVar) &&
      m_.num_ops() > 0) {
    const Op last = m_.op(OpId{(uint32_t)m_.num_ops() - 1});
    const bool right = last.kind == OpKind::Gather && last.n_out == 1 &&
                       m_.out(last, 0) == b.v && m_.in(last, 0) == a.v;
    const bool left = last.kind == OpKind::Gather && last.n_out == 1 &&
                      m_.out(last, 0) == a.v && m_.in(last, 0) == b.v;
    const auto transposes = [&](const Op& g) {
      const ValueId idx = m_.in(g, 1);
      OpId def;
      for (size_t k = m_.num_ops(); k-- > 0;) {
        const Op cand = m_.op(OpId{(uint32_t)k});
        if (cand.n_out == 1 && m_.out(cand, 0) == idx) {
          def = OpId{(uint32_t)k};
          break;
        }
      }
      const int64_t n = a.static_rows();
      if (!def.valid()) return false;
      const Op d = m_.op(def);
      if (d.kind != OpKind::Const || m_.type(idx).size() != n * n ||
          static_cast<uint64_t>(d.aux + n * n) > m_.pool.size())
        return false;
      for (int64_t k = 0; k < n * n; ++k)
        if (m_.pool[d.aux + (size_t)k] != (double)((k % n) * n + k / n))
          return false;
      return true;
    };
    if ((right || left) && transposes(last)) {
      Val out = r;
      out.is_int = false;
      return kernel(OP_ADD, {a, b}, out,
                    right ? kAddTransposeRight : kAddTransposeLeft,
                    right ? 0x1 : 0x2, {(int32_t)a.static_rows()}, "add");
    }
  }
  const ValueId x = as_real(a), y = as_real(b);
  Type t = m_.type(x).size() >= m_.type(y).size() ? m_.type(x) : m_.type(y);
  t.elem = Elem::F64;
  t.flags = (uint8_t)((m_.type(x).flags | m_.type(y).flags) & kStaticVar);
  r.v = b_.emit1(OpKind::Binary, (uint16_t)op, {x, y}, t, 0, law);
  r.is_int = false;
  return r;
}

optional<double> Lowerer::fixed_scalar(const Val& v) const {
  if (v.known) return v.kv[0];
  if (!v.v.valid()) return nullopt;
  if (v.v.v >= data_scalars_.size()) return nullopt;
  return data_scalars_[v.v.v];
}

Val Lowerer::compare(CmpOp op, const Val& a, const Val& b) {
  if (!a.scalar() || !b.scalar()) refuse("comparison of containers");
  const optional<double> fixed_a = fixed_scalar(a);
  const optional<double> fixed_b = fixed_scalar(b);
  if (fixed_a && fixed_b) {
    const double x = *fixed_a, y = *fixed_b;
    const bool c = op == CmpOp::Lt   ? x < y
                   : op == CmpOp::Le ? x <= y
                   : op == CmpOp::Gt ? x > y
                   : op == CmpOp::Ge ? x >= y
                   : op == CmpOp::Eq ? x == y
                                     : x != y;
    return known_scalar(c ? 1 : 0, true);
  }
  const bool ints = a.is_int && b.is_int;
  const ValueId x = ints ? materialize(a) : as_real(a);
  const ValueId y = ints ? materialize(b) : as_real(b);
  return make_val(to_i32(b_, b_.cmp(op, x, y)), true);
}

Val Lowerer::sum(const Val& a, bool integer, SumGrouping grouping) {
  if (a.scalar()) return a;
  if (a.known) {
    if (integer) {
      int acc = 0;
      for (double x : a.kv) acc = int_arith(IntOp::Add, acc, (int)x);
      return known_scalar(acc, true);
    }
    if (opts.fold_reals)
      return known_scalar(reduce_row_value(ReduceOp::Sum, (uint8_t)grouping, 0,
                                           a.kv.data(), (int64_t)a.kv.size()),
                          false);
  }
  if (a.static_len() == 0) return known_scalar(0, integer);
  Val r;
  r.is_int = integer;
  if (a.static_len() == 1) {
    // One element is its own sum, -0.0 included.
    Val cv = a;
    cv.v = materialize(a);
    return extract_lane_val(b_, cv, c0());
  }
  if (integer) {
    r.v = to_i32(
        b_, b_.reduce(ReduceOp::Sum, materialize(a), SumGrouping::InOrder));
    return r;
  }
  if (a.static_len() > kPlainSumMax)
    return kernel(OP_SUM_VEC, {a}, Val{}, (uint8_t)grouping, 0x1, {}, "sum");
  r.v = b_.reduce(ReduceOp::Sum, materialize(a), grouping);
  return r;
}

Val Lowerer::make_array(const Expr& e) {
  vector<Val> parts;
  for (const Expr& a : e.args) parts.push_back(expr(a));
  const bool row_vec = e.name == "FnMakeRowVec";
  const bool real = e.unsized.leaf != UnsizedLeaf::Int;
  if (real)
    for (Val& p : parts) p = to_real(p);
  Val out;
  out.is_int = !real;
  // A matrix literal: row vectors, column-major once built. FnMakeArray with
  // a matrix type follows the same layout.
  if (mir::is_unsized(e, UnsizedLeaf::Matrix)) {
    if (parts.empty()) refuse("matrix literal has no rows");
    for (const Val& q : parts)
      if (q.kind != ViewKind::RowVector ||
          q.static_len() != parts.front().static_len())
        refuse("matrix literal rows differ");
    const int64_t rows = (int64_t)parts.size(),
                  cols = parts.front().static_len();
    out = make_matrix_val(rows, cols);
    out.is_int = !real;
    vector<int64_t> offsets;
    for (int64_t j = 0; j < cols; ++j)
      for (int64_t i = 0; i < rows; ++i) offsets.push_back(i * cols + j);
    vector<ValueId> runs;
    if (all_known_vals(parts)) {
      out.known = true;
      for (int64_t o : offsets)
        out.kv.push_back(parts[(size_t)(o / cols)].kv[(size_t)(o % cols)]);
      return out;
    }
    for (const Val& q : parts) runs.push_back(materialize(q));
    const ValueId flat = b_.concat(runs);
    vector<int32_t> idx(offsets.begin(), offsets.end());
    out.v = b_.gather(flat, b_.constant_ivec(idx));
    return out;
  }
  out.kind = row_vec ? ViewKind::RowVector : ViewKind::Array;
  int64_t total = 0;
  for (const Val& q : parts) total += q.scalar() ? 1 : q.static_len();
  out.set_cap_len(total);
  if (!row_vec) {
    out.set_cap_dims({(int64_t)parts.size()});
    if (!parts.empty() && !parts.front().scalar()) {
      const Val& f = parts.front();
      for (const Val& q : parts)
        if (!same_shape(q, f)) refuse("array literal elements differ");
      out.leaf = f.kind == ViewKind::Array ? f.leaf : f.kind;
      if (f.kind == ViewKind::Array) {
        out.mut_cap_dims().insert(out.mut_cap_dims().end(),
                                  f.static_dims().begin(),
                                  f.static_dims().end());
      } else if (f.kind == ViewKind::Matrix) {
        out.set_cap_rows(f.static_rows());
        out.set_cap_cols(f.static_cols());
        out.mut_cap_dims().insert(out.mut_cap_dims().end(),
                                  {f.static_rows(), f.static_cols()});
      } else {
        out.mut_cap_dims().push_back(f.static_len());
      }
    } else {
      for (const Val& q : parts)
        if (!q.scalar()) refuse("array literal mixes scalars and containers");
    }
  }
  if (parts.empty() || total == 0) {
    out.known = true;
    return out;
  }
  if (all_known_vals(parts)) {
    out.known = true;
    for (const Val& q : parts)
      out.kv.insert(out.kv.end(), q.kv.begin(), q.kv.end());
    return out;
  }
  out.v = concat_real_vals(parts, !parts.front().scalar());
  return out;
}

ValueId Lowerer::concat_real_vals(const vector<Val>& parts, bool single_raw) {
  vector<ValueId> runs;
  for (const Val& q : parts) {
    if (!q.scalar() && q.static_len() == 0) continue;
    ValueId v = materialize(q);
    if (is_int_scalar(q)) v = to_f64(b_, v);
    runs.push_back(v);
  }
  return runs.size() == 1 && single_raw ? runs.front() : b_.concat(runs);
}

Val Lowerer::matrix_builtin(const Expr& e, const BuiltinSpec& spec,
                            vector<Val>* parts) {
  vector<Val> args;
  vector<FunctionArgumentShape> shapes;
  for (const Expr& a : e.args) {
    args.push_back(to_real(expr(a)));
    shapes.push_back(shape_of(args.back(), false));
  }
  const BuiltinMatrixMap map = try_map_fn(
      e.name, false, [&] { return builtin_matrix_map(spec, shapes); });
  const bool returns_tuple = !map.parts.empty() && map.select_part < 0;
  if (returns_tuple != (parts != nullptr))
    refuse(returns_tuple ? e.name + " returns a tuple"
                         : e.name + " does not return a tuple");
  bool active = false;
  for (const Expr& a : e.args)
    if (autodiff(a)) active = true;
  Val out = shaped(Val{}, map.result);
  if (out.scalar()) out.set_cap_len(1);
  vector<int32_t> idata(map.idata.begin(), map.idata.end());
  out = kernel(spec.opcode, args, out,
               (uint8_t)(map.variant | (active ? map.active_variant : 0u)),
               spec.activity_mask, std::move(idata), e.name);
  int64_t at = 0;
  if (map.select_part >= 0) {
    for (int8_t i = 0; i < map.select_part; ++i)
      at += map.parts[(size_t)i].storage_size;
    const BuiltinArgumentShape& part = map.parts[(size_t)map.select_part];
    return sub_range(out, at, part.storage_size, shaped(Val{}, part));
  }
  if (parts)
    // The kernel writes each result after the one before it.
    for (const BuiltinArgumentShape& part : map.parts) {
      parts->push_back(
          sub_range(out, at, part.storage_size, shaped(Val{}, part)));
      at += part.storage_size;
    }
  return out;
}

Val Lowerer::builtin_kernel(const Expr& e, const BuiltinSpec& spec,
                            const vector<Val>* lowered) {
  if (e.args.size() != spec.arity) refuse_cat(e.name, ": wrong arity");
  vector<Val> args;
  vector<FunctionArgumentShape> shapes;
  for (size_t k = 0; k < e.args.size(); ++k) {
    const Expr& a = e.args[k];
    args.push_back(lowered ? lowered->at(k) : expr(a));
    shapes.push_back(shape_of(args.back(), a.unsized.leaf == UnsizedLeaf::Int));
  }
  // An elementwise result is one-dimensional when its lanes come from a
  // vector, a row vector or an array of scalars; stanc's type then names the
  // view (e.g. student_t_qf returns a vector even for row-vector inputs).
  const auto apply_1d_view = [&](Val& v) {
    if (spec.shape == BuiltinShapePolicy::Elementwise && is_1d_container(v) &&
        e.unsized.depth == 0 &&
        is_vec_or_row(leaf_of_unsized(e.unsized.leaf))) {
      v.kind = leaf_of_unsized(e.unsized.leaf);
      v.leaf = ViewKind::Flat;
      v.mut_cap_dims().clear();
      v.set_cap_rows(0);
      v.set_cap_cols(0);
    }
  };
  BuiltinLayout layout;
  try {
    layout = builtin_layout(spec, shapes, e.name, any_autodiff(e));
  } catch (const StanMathError& error) {
    if (spec.shape == BuiltinShapePolicy::Elementwise && !args.empty()) {
      defer_invalid(error.what());
      Val standin = args[0];
      for (const Val& a : args) {
        if (!a.scalar()) {
          standin = a;
          break;
        }
      }
      standin.is_int = spec.result == FunctionArgumentKind::Integer;
      if (standin.scalar()) standin.set_cap_len(1);
      apply_1d_view(standin);
      return filler(standin);
    }
    refuse(builtin_error_message(e.name, error));
  } catch (const std::invalid_argument& error) {
    refuse(builtin_error_message(e.name, error));
  }
  Val out = args[layout.result_argument];
  out.known = false;
  out.kv.clear();
  if (spec.shape == BuiltinShapePolicy::Ordering) {
    out.kind = ViewKind::Flat;
    out.set_cap_rows(0);
    out.set_cap_cols(0);
    out.mut_cap_dims().clear();
    out.leaf = ViewKind::Flat;
    if (spec.ordering != BuiltinOrdering::Rank) {
      out.kind = ViewKind::Array;
      out.set_cap_dims({out.static_len()});
    } else {
      out.set_cap_len(1);
    }
  }
  out.is_int = spec.result == FunctionArgumentKind::Integer;
  if (out.scalar()) out.set_cap_len(1);
  apply_1d_view(out);
  vector<int32_t> idata;
  if (layout.groups >= 0)
    idata = {(int32_t)layout.groups, (int32_t)layout.group_width, 0};
  if (layout.integer_matrix_rows != 0)
    idata = {(int32_t)layout.integer_matrix_rows,
             (int32_t)layout.integer_matrix_cols};
  uint8_t activity = spec.activity_mask;
  for (size_t k = 0; k < args.size(); ++k)
    if (!var_operand(e.args[k]) || args[k].is_int)
      activity &= (uint8_t)~(1u << k);
  uint8_t variant = 0;
  if (spec.opcode == OP_ORDERING) {
    variant = (uint8_t)spec.ordering;
    activity = 0;
  }
  return kernel(spec.opcode, args, out, variant, activity, std::move(idata),
                e.name);
}

Val Lowerer::density(const Expr& e, const DensitySpec& spec) {
  if ((int)e.args.size() != spec.arity) refuse_cat(e.name, ": wrong arity");
  // Fast zero-effect check: if any argument may contain a bounded container,
  // evaluate all arguments left-to-right first so a bounded Val NEVER hits
  // static density_call_plan (which would treat padding as observations).
  const bool maybe_dyn = any_arg_may_contain_dyn(e, true);
  const bool maybe_bounded = !maybe_dyn && any_arg_may_contain_bounded(e, true);
  vector<Val> args, evaluated;
  evaluated.reserve(e.args.size());
  if (maybe_dyn) {
    bool any_dyn = false;
    evaluated = eval_args_checked_dyn(e, &any_dyn);
    if (any_dyn) {
      if (optional<Val> dd = try_dyn_density(e, &spec, evaluated)) return *dd;
    }
    bool any_bounded = false;
    for (const Val& v : evaluated)
      if (v.is_bounded()) any_bounded = true;
    if (any_bounded) return bounded_density(e, spec, evaluated);
  } else if (maybe_bounded) {
    bool any_bounded = false;
    evaluated = eval_args_checked_bounded(e, &any_bounded);
    if (any_bounded) return bounded_density(e, spec, evaluated);
  }
  vector<DensityCallArgument> plan_arguments;
  try {
    for (size_t k = 0; k < e.args.size(); ++k) {
      const Expr& source = e.args[k];
      DensityCallArgument argument;
      if (is_density_int_arg(spec, k)) {
        const Val v =
            (maybe_dyn || maybe_bounded) ? evaluated[k] : expr(source);
        if (!maybe_dyn && !maybe_bounded) evaluated.push_back(v);
        if (!v.known && v.is_int && opts.in_write_array &&
            spec.shape != DensityShape::Categorical)
          return runtime_int_density(e, spec, evaluated);
        if (!v.known && v.is_int && !opts.in_write_array &&
            (rolled_outcomes_ || !unroll_.in_rolled_loop()))
          return spec.evaluation == DensityEvaluationPolicy::AllInteger
                     ? runtime_int_density(e, spec, evaluated)
                     : runtime_outcome_density(e, spec, evaluated);
        if (!v.known || !v.is_int)
          refuse_cat(e.name, ": integer outcomes must be known");
        vector<int> values;
        for (double x : v.kv) values.push_back((int)x);
        // The MIR type decides, as in lower_funapp.cpp: a known integer
        // array can be held flat.
        argument = integer_density_argument(values, source.unsized.depth == 0,
                                            source.data_only);
      } else {
        // Same rule as lower_funapp.cpp.
        argument.scalar = source.unsized.depth == 0;
        argument.data_only = source.data_only;
        argument.active = autodiff(source);
        // An integer outcome (categorical) reaches the kernel as reals but
        // keeps its integer type for validation.
        const Val raw = maybe_bounded ? evaluated[k] : expr(source);
        if (!maybe_bounded) evaluated.push_back(raw);
        args.push_back(to_real(raw));
        // The plan binds a data-only argument without an adjoint, so a
        // parameter's value marked data-only would lose its gradient.
        if (source.data_only && !opts.in_write_array && !args.back().known &&
            args.back().v.valid() && m_.type(args.back().v).has(kStaticVar))
          refuse_cat(e.name, ": a data-only argument depends on a parameter");
        argument.shape =
            shape_of(args.back(), source.unsized.leaf == UnsizedLeaf::Int);
      }
      plan_arguments.push_back(std::move(argument));
    }
    const DensityCallPlan plan =
        density_call_plan(spec, plan_arguments, propto_active(e));
    if (plan.empty_result) return known_scalar(0.0, false);
    vector<int32_t> idata(plan.idata.begin(), plan.idata.end());
    return kernel(spec.opcode, args, Val{}, plan.variant, plan.activity_mask,
                  std::move(idata), e.name);
  } catch (const DensitySizeError& error) {
    defer_invalid(e.name + ": " + error.what());
    return known_scalar(0.0, false);
  } catch (const StanMathError& error) {
    defer_invalid(error.what());
    return known_scalar(0.0, false);
  } catch (const Refuse&) {
    throw;
  } catch (const std::invalid_argument& error) {
    refuse(builtin_error_message(e.name, error));
  }
}

namespace {
bool is_slice_loop_density(const DensitySpec& spec, const Expr& e);
}

Val Lowerer::bounded_density(const Expr& e, const DensitySpec& spec,
                             const vector<Val>& evaluated) {
  if (!is_slice_loop_density(spec, e))
    refuse_cat(e.name,
               ": bounded runtime-sized argument is not supported for this "
               "density");
  // Validate shapes and confirm all container arguments share one active
  // length.
  ValueId rt_len;
  vector<bool> is_container(evaluated.size(), false);
  vector<bool> orig_ad(evaluated.size(), false);
  for (size_t j = 0; j < evaluated.size(); ++j) {
    orig_ad[j] = autodiff(e.args[j]);
    const Val& v = evaluated[j];
    if (v.scalar()) continue;
    if (!is_1d_container(v))
      refuse_cat(e.name, ": bounded density only supports 1D containers");
    is_container[j] = true;
    const ValueId len = active_len(v);
    if (!rt_len.valid()) {
      rt_len = len;
    } else {
      reject_if_args(b_, b_.cmp(CmpOp::Ne, rt_len, len),
                     MessageError::InvalidArgument,
                     {e.name + ": bounded container sizes do not match"});
    }
  }
  if (!rt_len.valid())
    refuse_cat(e.name, ": bounded density missing container argument");

  const auto run_with_temps = [&](const vector<Val>& lane_vals,
                                  const vector<bool>& as_empty) -> ValueId {
    TempBindingGuard guard(*this);
    vector<Expr> call_args;
    call_args.reserve(lane_vals.size());
    for (size_t j = 0; j < lane_vals.size(); ++j) {
      const string nm =
          "\x01"
          "bd_" +
          to_string(j);
      const bool ad = orig_ad[j];
      guard.bind(nm, Binding{lane_vals[j], ad}, ad);
      call_args.push_back(
          make_temp_var_expr(nm, is_density_int_arg(spec, j), as_empty[j], ad));
    }
    return materialize(
        to_real(density(make_scalar_call_expr(e, std::move(call_args)), spec)));
  };

  auto build_lane_call = [&](auto&& make_arg) {
    vector<Val> lane_vals;
    vector<bool> as_empty(evaluated.size(), false);
    lane_vals.reserve(evaluated.size());
    for (size_t j = 0; j < evaluated.size(); ++j)
      lane_vals.push_back(is_container[j] ? make_arg(j, as_empty)
                                          : evaluated[j]);
    return run_with_temps(lane_vals, as_empty);
  };
  const ValueId zero_i = c0();
  const ValueId is_nonempty = b_.cmp(CmpOp::Gt, rt_len, zero_i);
  const ValueId nm1 = i32_sub1(b_, rt_len);
  Val out;
  out.v = emit_sum_loop_or_empty(
      b_, is_nonempty, zero_i, nm1,
      [&](ValueId k) {
        return build_lane_call([&](size_t j, vector<bool>&) {
          Val cv = evaluated[j];
          cv.v = materialize(cv);
          return extract_lane_val(b_, cv, k);
        });
      },
      [&] {
        return build_lane_call([&](size_t j, vector<bool>& as_empty) {
          as_empty[j] = true;
          return make_empty_density_arg(is_density_int_arg(spec, j));
        });
      });
  return out;
}

void Lowerer::pack_runtime_density_args(
    const Expr& e, const DensitySpec& spec, const vector<Val>& evaluated,
    RuntimeIntDensity* call, vector<Val>* args, vector<ValueId>* integers,
    int64_t* offset, vector<DensityCallArgument>* plan_args, bool planned) {
  for (size_t k = 0; k < e.args.size(); ++k) {
    const Expr& source = e.args[k];
    RuntimeIntDensity::Argument argument;
    argument.scalar = source.unsized.depth == 0;
    argument.data_only = source.data_only;
    const Val v = k < evaluated.size() ? evaluated[k] : expr(source);
    const bool is_int =
        planned ? k < (size_t)spec.integer_args : is_density_int_arg(spec, k);
    if (is_int) {
      if (!v.is_int || v.array_depth() > 1 ||
          (planned && should_prefer_unroll(UnrollSite::RuntimeOutcomeDensity) &&
           (!v.scalar() || spec.glm_layout)))
        refuse_cat(e.name, planned
                               ? ": integer outcomes must be known"
                               : ": expected an int or array[] int argument");
      const int64_t n = v.scalar() ? 1 : v.static_len();
      argument.integer = true;
      argument.offset = *offset;
      argument.len = n;
      *offset += n;
      if (!planned || n > 0) integers->push_back(materialize(to_real(v)));
      if (plan_args)
        plan_args->push_back(integer_density_argument(
            vector<int>((size_t)n, 0), argument.scalar, source.data_only));
    } else {
      DensityCallArgument& plan = argument.plan;
      plan.scalar = argument.scalar;
      plan.data_only = source.data_only;
      if (planned) plan.active = autodiff(source);
      args->push_back(to_real(v));
      plan.shape =
          shape_of(args->back(), source.unsized.leaf == UnsizedLeaf::Int);
      if (plan_args) plan_args->push_back(plan);
    }
    call->arguments.push_back(std::move(argument));
  }
}

Val Lowerer::runtime_int_density(const Expr& e, const DensitySpec& spec,
                                 const vector<Val>& evaluated) {
  auto call = make_rt_density_call(e, spec);
  vector<Val> args;
  vector<ValueId> integers;
  int64_t offset = 0;
  pack_runtime_density_args(e, spec, evaluated, call.get(), &args, &integers,
                            &offset, nullptr, false);
  Val packed = make_vec_val(ViewKind::Vector, offset);
  packed.v = b_.concat(integers);
  args.insert(args.begin(), packed);
  return kernel(OP_RUNTIME_INT_DENSITY, args, Val{}, 0, 0, {}, e.name,
                std::move(call));
}

Val Lowerer::runtime_outcome_density(const Expr& e, const DensitySpec& spec,
                                     const vector<Val>& evaluated) {
  if (spec.evaluation != DensityEvaluationPolicy::GraphKernel)
    refuse_cat(e.name, ": integer outcomes must be known");
  // The call is planned once with each integer as 0; the plan's
  // integer_slots say where each evaluation writes the integers that it
  // reads.
  auto call = make_rt_density_call(e, spec);
  vector<Val> args;
  vector<ValueId> integers;
  int64_t int_offset = 0;
  vector<DensityCallArgument> plan_arguments;
  pack_runtime_density_args(e, spec, evaluated, call.get(), &args, &integers,
                            &int_offset, &plan_arguments, true);
  const int count = (int)int_offset;
  const DensityCallPlan plan =
      density_call_plan(spec, plan_arguments, call->propto);
  if (plan.empty_result) return known_scalar(0.0, false);
  if (args.size() > 5) refuse_cat(e.name, ": integer outcomes must be known");
  call->variant = plan.variant;
  call->idata = plan.idata;
  call->slots = plan.integer_slots;
  // The density's own site for these shapes, bound again with other
  // integers: its scratch must not depend on them.
  vector<int64_t> lens;
  for (const Val& x : args) lens.push_back(x.scalar() ? 1 : x.static_len());
  vector<int32_t> other(plan.idata.begin(), plan.idata.end());
  for (const auto& [at, from] : plan.integer_slots) other[(size_t)at] = 1;
  KernelSite inner, check;
  if (!bind_kernel_site(spec.opcode, plan.variant, lens, 1,
                        vector<int32_t>(plan.idata.begin(), plan.idata.end()),
                        nullptr, &inner) ||
      !bind_kernel_site(spec.opcode, plan.variant, lens, 1, std::move(other),
                        nullptr, &check))
    refuse_cat(e.name, ": graph kernel is unavailable");
  if (inner.scratch_len != check.scratch_len || inner.stateful ||
      (plan.activity_mask != 0 && inner.backward == nullptr))
    refuse_cat(e.name, ": integer outcomes must be known");
  call->kernel = find_kernel(spec.opcode);
  call->is_planned = true;
  BackwardPrimalReads reads{(uint8_t)(inner.primal_read_mask & 0x3Fu),
                            (uint8_t)(inner.primal_read_mask >> 6)};
  if (inner.primal_reads)
    reads = inner.primal_reads(plan.variant, plan.activity_mask,
                               static_cast<int>(lens.size()));

  KernelSite site;
  site.opcode = OP_RUNTIME_INT_DENSITY;
  site.n_in = (uint8_t)(args.size() + 1);
  site.forward = find_kernel(OP_RUNTIME_INT_DENSITY)->forward;
  site.backward = inner.backward ? runtime_int_density_bwd : nullptr;
  site.scratch_len = inner.scratch_len;
  site.in_len[0] = count;
  for (size_t k = 0; k < lens.size(); ++k) site.in_len[k + 1] = lens[k];
  site.out_len = 1;
  // Input 0 holds the integers, which the backward reads to rebuild idata
  // and which never take an adjoint.
  site.primal_read_mask = (uint8_t)(1u | ((reads.input_mask << 1) & 0x3Eu) |
                                    ((reads.output_mask & 0x3u) << 6));
  site.adjoint_mask = (uint8_t)((plan.activity_mask << 1) & 0x3Eu);
  site.udata = std::move(call);
  vector<ValueId> ins;
  Val packed = make_vec_val(ViewKind::Vector, count);
  packed.v = integers.size() == 1 ? integers[0] : b_.concat(integers);
  ins.push_back(packed.v);
  for (const Val& x : args) ins.push_back(materialize(x));
  const uint32_t at = b_.add_site(std::move(site));
  return make_val(b_.call_kernel(at, ins, {Type::scalar()})[0]);
}

}  // namespace

// Prunes top-level additive sub-expressions from scalar F64 `result` over the
// ops emitted in `b.current_region()` from `start_op` onward: drops the
// finite pure terms with (dep & mask) == 0, for Stage::Data propto pruning
// (mask = the active formals' bits). Returns invalid ValueId{} if all
// additive terms were pruned (meaning 0.0).
ValueId prune_additive_terms(Module& m, Builder& b, size_t start_op,
                             ValueId result,
                             const vector<pair<ValueId, uint32_t>>& seed_deps,
                             uint32_t mask, AdditivePruneMode mode) {
  if (!result.valid()) return result;
  const RegionId root_r = b.current_region();

  // Map only the local ValueIds touched by this prune call into dense indices
  // 0..K-1 so per-call memory and runtime stay O(local_ops log local_ops)
  // regardless of m.types.size().
  vector<uint32_t> local_ids;
  for (const auto& entry : seed_deps)
    if (entry.first.valid()) local_ids.push_back(entry.first.v);
  local_ids.push_back(result.v);
  auto for_each_op = [&](auto&& self, RegionId r, size_t from,
                         auto&& fn) -> void {
    const auto& ops = m.region(r).ops;
    for (size_t i = from; i < ops.size(); ++i) {
      const OpId oi = ops[i];
      const Op op = m.op(oi);
      fn(r, oi, op);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k), 0, fn);
    }
  };
  auto collect_ids = [&](RegionId r, size_t from) {
    for (ValueId a : m.region(r).args) local_ids.push_back(a.v);
    for_each_op(for_each_op, r, from, [&](RegionId, OpId, const Op& op) {
      for (int k = 0; k < op.n_in; ++k) local_ids.push_back(m.in(op, k).v);
      for (int j = 0; j < op.n_out; ++j) local_ids.push_back(m.out(op, j).v);
      for (int k = 0; k < op.n_regions; ++k)
        for (ValueId a : m.region(op.region_id(k)).args)
          local_ids.push_back(a.v);
    });
  };
  collect_ids(root_r, start_op);
  std::sort(local_ids.begin(), local_ids.end());
  local_ids.erase(std::unique(local_ids.begin(), local_ids.end()),
                  local_ids.end());
  const size_t n_local = local_ids.size();
  auto idx_of = [&](ValueId v) -> size_t {
    const auto it = std::lower_bound(local_ids.begin(), local_ids.end(), v.v);
    return (it != local_ids.end() && *it == v.v)
               ? static_cast<size_t>(it - local_ids.begin())
               : n_local;
  };

  vector<uint32_t> dep(n_local, 0u), use_count(n_local, 0u);
  vector<uint8_t> nonfinite(n_local, 0);
  vector<OpId> def_op(n_local);
  vector<RegionId> def_reg(n_local);
  vector<int> def_out(n_local, -1);

  for (const auto& [v, bits] : seed_deps)
    if (v.valid())
      if (const size_t idx = idx_of(v); idx < n_local) dep[idx] |= bits;

  auto get_at = [&](const auto& vec, ValueId v) {
    const size_t idx = idx_of(v);
    return idx < n_local ? vec[idx] : 0u;
  };
  auto dep_of = [&](ValueId v) -> uint32_t { return get_at(dep, v); };
  auto nf_of = [&](ValueId v) -> bool { return get_at(nonfinite, v) != 0; };
  auto uses_of = [&](ValueId v) -> uint32_t { return get_at(use_count, v); };
  auto join_val = [&](ValueId to, uint32_t d, bool nf, bool& changed) {
    const size_t idx = idx_of(to);
    if (idx >= n_local) return;
    if ((dep[idx] | d) != dep[idx]) {
      dep[idx] |= d;
      changed = true;
    }
    if (nf && !nonfinite[idx]) {
      nonfinite[idx] = 1;
      changed = true;
    }
  };
  auto join_pair = [&](ValueId to, ValueId from, bool& changed) {
    join_val(to, dep_of(from), nf_of(from), changed);
  };
  auto join_args = [&](const Region& reg, size_t dst_off, const Op& src,
                       int src_off, bool& changed) {
    for (size_t k = dst_off;
         k < reg.args.size() && (int)(k - dst_off) + src_off < src.n_in; ++k)
      join_pair(reg.args[k], m.in(src, (int)(k - dst_off) + src_off), changed);
  };
  auto acc_dn = [&](uint32_t& d, bool& nf, ValueId v) {
    d |= dep_of(v);
    nf = nf || nf_of(v);
  };

  // First pass: record def_op, def_reg, def_out, use_count.
  for_each_op(for_each_op, root_r, start_op,
              [&](RegionId r, OpId oi, const Op& op) {
                for (int k = 0; k < op.n_in; ++k)
                  if (const size_t idx = idx_of(m.in(op, k)); idx < n_local)
                    ++use_count[idx];
                for (int j = 0; j < op.n_out; ++j)
                  if (const size_t idx = idx_of(m.out(op, j)); idx < n_local) {
                    def_op[idx] = oi;
                    def_reg[idx] = r;
                    def_out[idx] = j;
                  }
              });
  // Count the returned value itself as one use so a value that is both
  // returned and read by another op (e.g. square(z)) is never treated as
  // single-use.
  if (const size_t ridx = idx_of(result); ridx < n_local) ++use_count[ridx];

  // Second pass: propagate dep and nonfinite (with fixpoint on For/While).
  auto analyze_region = [&](auto&& self, RegionId r, size_t from,
                            bool& changed) -> void {
    const auto& ops = m.region(r).ops;
    for (size_t i = from; i < ops.size(); ++i) {
      const OpId oi = ops[i];
      const Op op = m.op(oi);
      switch (op.kind) {
        case OpKind::Const:
          join_val(m.out(op, 0), 0u,
                   op.aux < m.pool.size() && !std::isfinite(m.pool[op.aux]),
                   changed);
          break;
        case OpKind::Rng:
          for (int j = 0; j < op.n_out; ++j)
            join_val(m.out(op, j), ~0u, false, changed);
          break;
        case OpKind::If: {
          for (int k = 0; k < op.n_regions; ++k)
            self(self, op.region_id(k), 0, changed);
          const uint32_t cd = dep_of(m.in(op, 0));
          const bool cnf = nf_of(m.in(op, 0));
          for (int j = 0; j < op.n_out; ++j) {
            uint32_t d = cd;
            bool nf = cnf;
            for (int k = 0; k < op.n_regions; ++k) {
              const Region& arm = m.region(op.region_id(k));
              if (!arm.ops.empty()) {
                const Op y = m.op(arm.ops.back());
                if (y.kind == OpKind::Yield && j < y.n_in)
                  acc_dn(d, nf, m.in(y, j));
              }
            }
            join_val(m.out(op, j), d, nf, changed);
          }
          break;
        }
        case OpKind::For: {
          const Region& body = m.region(op.region_id(0));
          const uint32_t bd = dep_of(m.in(op, 0)) | dep_of(m.in(op, 1));
          const bool bnf = nf_of(m.in(op, 0)) || nf_of(m.in(op, 1));
          if (!body.args.empty()) join_val(body.args[0], bd, bnf, changed);
          for (size_t k = 1; k < body.args.size(); ++k)
            join_pair(body.args[k], m.in(op, 2 + (int)(k - 1)), changed);
          for (;;) {
            bool loop_changed = false;
            self(self, op.region_id(0), 0, loop_changed);
            if (!body.ops.empty()) {
              const Op y = m.op(body.ops.back());
              if (y.kind == OpKind::Yield)
                join_args(body, 1, y, 0, loop_changed);
            }
            if (!loop_changed) break;
            changed = true;
          }
          for (int j = 0; j < op.n_out; ++j) {
            join_val(m.out(op, j), bd, bnf, changed);
            join_pair(m.out(op, j), m.in(op, 2 + j), changed);
            if ((size_t)(j + 1) < body.args.size())
              join_pair(m.out(op, j), body.args[(size_t)j + 1], changed);
          }
          break;
        }
        case OpKind::While: {
          const Region& r0 = m.region(op.region_id(0));
          const Region& r1 = m.region(op.region_id(1));
          join_args(r0, 0, op, 0, changed);
          for (;;) {
            bool loop_changed = false;
            self(self, op.region_id(0), 0, loop_changed);
            self(self, op.region_id(1), 0, loop_changed);
            join_args(r1, 0, m.op(r0.ops.back()), 1, loop_changed);
            join_args(r0, 0, m.op(r1.ops.back()), 0, loop_changed);
            if (!loop_changed) break;
            changed = true;
          }
          const Op yb = m.op(r0.ops.back());
          const uint32_t cd = yb.n_in > 0 ? dep_of(m.in(yb, 0)) : 0u;
          const bool cnf = yb.n_in > 0 && nf_of(m.in(yb, 0));
          for (int j = 0; j < op.n_out; ++j) {
            join_val(m.out(op, j), cd, cnf, changed);
            if (j + 1 < yb.n_in)
              join_pair(m.out(op, j), m.in(yb, j + 1), changed);
          }
          break;
        }
        default: {
          uint32_t d = 0u;
          bool nf = false;
          for (int k = 0; k < op.n_in; ++k) acc_dn(d, nf, m.in(op, k));
          for (int j = 0; j < op.n_out; ++j)
            join_val(m.out(op, j), d, nf, changed);
          break;
        }
      }
    }
  };
  bool dummy_changed = false;
  analyze_region(analyze_region, root_r, start_op, dummy_changed);

  // Exact complement partition between DropIfDisjoint (loop / propto) and
  // DropIfTouches (once): a leaf term belongs to `once` iff it is finite and
  // disjoint from `mask`; everything else (non-finite or touching `mask`)
  // belongs to `loop`.
  auto is_once_leaf = [&](ValueId v) -> bool {
    return !nf_of(v) && (dep_of(v) & mask) == 0u;
  };
  auto is_drop = [&](ValueId v) -> bool {
    return mode == AdditivePruneMode::DropIfDisjoint ? is_once_leaf(v)
                                                     : !is_once_leaf(v);
  };
  auto cond_allows = [&](ValueId c) -> bool {
    return (dep_of(c) & mask) == 0u;
  };

  // Emit an op in `ins_r` directly before or directly after `anchor`.
  auto insert_op_at = [&](RegionId ins_r, OpId anchor, bool after,
                          auto&& emit_fn) -> ValueId {
    const RegionId saved = b.current_region();
    b.set_region(ins_r);
    const size_t before_sz = m.region(ins_r).ops.size();
    const ValueId out = emit_fn();
    const size_t after_sz = m.region(ins_r).ops.size();
    b.set_region(saved);
    if (after_sz > before_sz) {
      auto& rops = m.region(ins_r).ops;
      vector<OpId> added(rops.begin() + (ptrdiff_t)before_sz, rops.end());
      rops.resize(before_sz);
      const auto pos = std::find(rops.begin(), rops.end(), anchor);
      assert(pos != rops.end());
      rops.insert(after ? std::next(pos) : pos, added.begin(), added.end());
    }
    return out;
  };

  // Each rebuilt op is placed directly after the op that defined the original
  // value in its own region, preserving SSA dominance across all uses.
  // Memo key pairs (value id, can_mutate) so a read-only visit through a
  // shared ancestor never interferes with a single-use visit.
  struct MemoEntry {
    ValueId v{};
    bool set = false;
  };
  vector<MemoEntry> memo_ro(n_local), memo_rw(n_local);
  const uint32_t new_vid_base = static_cast<uint32_t>(m.types.size());

  const auto is_scalar_f64 = [&](ValueId id) {
    const Type t = m.type(id);
    return t.size() == 1 && t.elem == Elem::F64;
  };
  const auto const_zero_at = [&](RegionId r, OpId anchor, ValueId id) {
    return id.valid() ? id : insert_op_at(r, anchor, /*after=*/false, [&] {
      return b.constant(0.0);
    });
  };
  // Propagate `can_mutate` down the recursion: pure ops (Add/Sub/Neg/Select)
  // emit fresh SSA values and may still simplify through shared ancestors
  // (e.g. hoisting shared subexpressions), while in-place region rewrites
  // (If/For) require `cur_mutate` (every ancestor from `result`, plus `v`
  // itself, has use_count <= 1) so no nonlinear/shared consumer is corrupted.
  const auto is_add_sub = [](const Op& op) {
    return op.kind == OpKind::Binary && ((BinaryOp)op.sub == BinaryOp::Add ||
                                         (BinaryOp)op.sub == BinaryOp::Sub);
  };
  auto prune = [&](auto&& self, ValueId v, bool can_mutate) -> ValueId {
    if (!v.valid()) return ValueId{};
    if (mode == AdditivePruneMode::DropIfDisjoint && is_drop(v))
      return ValueId{};
    const size_t vidx = idx_of(v);
    const OpId oi = vidx < n_local ? def_op[vidx] : OpId{};
    if (!oi.valid()) return is_drop(v) ? ValueId{} : v;
    const bool cur_mutate = can_mutate && use_count[vidx] <= 1;
    vector<MemoEntry>& memo_vec = cur_mutate ? memo_rw : memo_ro;
    if (memo_vec[vidx].set) return memo_vec[vidx].v;

    const RegionId vr = def_reg[vidx];
    const Op op = m.op(oi);
    const auto emit_after = [&](auto&& fn) {
      return insert_op_at(vr, oi, /*after=*/true, fn);
    };
    ValueId res = v;
    bool handled = false;

    if (!is_scalar_f64(v)) {
      // Only scalar F64 ops participate in additive pruning.
    } else if (is_add_sub(op)) {
      handled = true;
      const ValueId lhs = m.in(op, 0), rhs = m.in(op, 1);
      const ValueId pl = self(self, lhs, cur_mutate);
      const ValueId pr = self(self, rhs, cur_mutate);
      const bool is_sub = (BinaryOp)op.sub == BinaryOp::Sub;
      if (!pl.valid() && !pr.valid())
        res = ValueId{};
      else if (!pr.valid())
        res = pl;
      else if (!pl.valid())
        res =
            is_sub ? emit_after([&] { return b.unary(UnaryOp::Neg, pr); }) : pr;
      else if (pl == lhs && pr == rhs)
        res = v;
      else
        res = emit_after([&] { return b.binary((BinaryOp)op.sub, pl, pr); });
    } else if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Neg) {
      handled = true;
      const ValueId arg = m.in(op, 0);
      const ValueId pa = self(self, arg, cur_mutate);
      res = !pa.valid() ? ValueId{}
            : pa == arg ? v
                        : emit_after([&] { return b.unary(UnaryOp::Neg, pa); });
    } else if (op.kind == OpKind::Select && cond_allows(m.in(op, 0))) {
      handled = true;
      const ValueId cond = m.in(op, 0), tv = m.in(op, 1), fv = m.in(op, 2);
      const ValueId pt = self(self, tv, cur_mutate);
      const ValueId pf = self(self, fv, cur_mutate);
      if (!pt.valid() && !pf.valid())
        res = ValueId{};
      else if (pt == tv && pf == fv)
        res = v;
      else
        res = emit_after([&] {
          const ValueId z = b.constant(0.0);
          return b.select(cond, pt.valid() ? pt : z, pf.valid() ? pf : z);
        });
    } else if (op.kind == OpKind::If && op.n_regions == 2 && cur_mutate &&
               cond_allows(m.in(op, 0))) {
      const int j = def_out[vidx];
      const RegionId r0 = op.region_id(0), r1 = op.region_id(1);
      const OpId y0_oi = m.region(r0).ops.back();
      const OpId y1_oi = m.region(r1).ops.back();
      const ValueId yt = m.in(m.op(y0_oi), j), yf = m.in(m.op(y1_oi), j);
      const ValueId pt = self(self, yt, cur_mutate);
      const ValueId pf = self(self, yf, cur_mutate);
      handled = true;
      if (!pt.valid() && !pf.valid()) {
        res = ValueId{};
      } else if (pt == pf) {
        res = pt;
      } else if (pt != yt || pf != yf) {
        m.operands[m.op(y0_oi).first_in + (uint32_t)j] =
            const_zero_at(r0, y0_oi, pt);
        m.operands[m.op(y1_oi).first_in + (uint32_t)j] =
            const_zero_at(r1, y1_oi, pf);
      }
    } else if (op.kind == OpKind::For && op.n_regions == 1 && cur_mutate &&
               cond_allows(m.in(op, 0)) && cond_allows(m.in(op, 1))) {
      const int j = def_out[vidx];
      const RegionId r_body = op.region_id(0);
      const ValueId init = m.in(op, 2 + j);
      const ValueId acc = m.region(r_body).args[(size_t)j + 1];
      const OpId y_oi = m.region(r_body).ops.back();
      const ValueId next = m.in(m.op(y_oi), j);
      // Check if `next` is `acc +/- delta` with `acc` used only once.
      const size_t nidx = idx_of(next);
      const OpId nit = nidx < n_local ? def_op[nidx] : OpId{};
      if (uses_of(acc) == 1 && nit.valid()) {
        const Op nop = m.op(nit);
        if (is_add_sub(nop)) {
          const bool is_sub = (BinaryOp)nop.sub == BinaryOp::Sub;
          const ValueId n0 = m.in(nop, 0), n1 = m.in(nop, 1);
          const ValueId delta = n0 == acc                ? n1
                                : (!is_sub && n1 == acc) ? n0
                                                         : ValueId{};
          if (delta.valid()) {
            handled = true;
            // `next` must also be single-use: otherwise mutating `delta` in
            // place would corrupt other consumers of `next` (e.g. square(next)
            // or a pinned check inside the loop body).
            const ValueId p_init = self(self, init, cur_mutate);
            const ValueId p_delta =
                self(self, delta, cur_mutate && uses_of(next) <= 1);
            if (!p_init.valid() && !p_delta.valid()) {
              res = ValueId{};
            } else if (!p_delta.valid()) {
              res = p_init;
            } else {
              if (p_init != init)
                m.operands[op.first_in + (uint32_t)(2 + j)] =
                    const_zero_at(vr, oi, p_init);
              if (p_delta != delta)
                m.operands[m.op(y_oi).first_in + (uint32_t)j] =
                    insert_op_at(r_body, y_oi, /*after=*/false, [&] {
                      return b.binary(is_sub ? BinaryOp::Sub : BinaryOp::Add,
                                      acc, p_delta);
                    });
            }
          }
        }
      }
    }

    if (!handled && is_drop(v)) res = ValueId{};
    memo_vec[vidx] = {res, true};
    return res;
  };

  const ValueId final_res = prune(prune, result, uses_of(result) <= 1);

  // Sweep pure dead math ops in root_r[start_op..) after additive pruning.
  // Never remove any op with kEffect, kKeepUnread, kMayThrow,
  // kTraitSideEffect, or kTraitMayThrow; proven-safe normalizing-constant math
  // (e.g. OP_LCHOOSE, BinaryOp::Lbeta under dominating domain guards) is
  // cleared by prove_no_throw and removed by DCE.
  auto has_side_effect = [&](OpId root_oi) -> bool {
    bool eff = false;
    auto check_op = [&](auto&& self, OpId oi) -> void {
      if (eff) return;
      const Op op = m.op(oi);
      if ((op.flags & (kEffect | kKeepUnread | kMayThrow)) != 0 ||
          (op_traits(op.kind).traits & (kTraitSideEffect | kTraitMayThrow)) !=
              0) {
        eff = true;
        return;
      }
      for (int k = 0; k < op.n_regions; ++k)
        for (OpId sub : m.region(op.region_id(k)).ops) self(self, sub);
    };
    check_op(check_op, root_oi);
    return eff;
  };
  vector<uint8_t> live(n_local, 0), live_new;
  auto live_slot = [&](ValueId lv, bool create) -> uint8_t* {
    if (lv.v >= new_vid_base) {
      const size_t ni = static_cast<size_t>(lv.v - new_vid_base);
      if (create && ni >= live_new.size()) live_new.resize(ni + 1, 0);
      return ni < live_new.size() ? &live_new[ni] : nullptr;
    }
    const size_t idx = idx_of(lv);
    return idx < n_local ? &live[idx] : nullptr;
  };
  auto mark_live = [&](ValueId lv) {
    if (uint8_t* p = live_slot(lv, true)) *p = 1;
  };
  auto is_live = [&](ValueId lv) -> bool {
    const uint8_t* p = live_slot(lv, false);
    return p && *p != 0;
  };
  if (final_res.valid()) mark_live(final_res);
  auto mark_inputs = [&](auto&& self, OpId oi) -> void {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k) mark_live(m.in(op, k));
    for (int k = 0; k < op.n_regions; ++k)
      for (OpId sub : m.region(op.region_id(k)).ops) self(self, sub);
  };
  auto& rops = m.region(root_r).ops;
  vector<uint8_t> keep_op(rops.size() - start_op, 0);
  for (size_t i = rops.size(); i > start_op; --i) {
    const OpId oi = rops[i - 1];
    const Op op = m.op(oi);
    bool needed = has_side_effect(oi);
    for (int j = 0; !needed && j < op.n_out; ++j)
      needed = is_live(m.out(op, j));
    if (needed) {
      keep_op[i - 1 - start_op] = 1;
      mark_inputs(mark_inputs, oi);
    }
  }
  size_t w = start_op;
  for (size_t i = start_op; i < rops.size(); ++i) {
    if (keep_op[i - start_op]) rops[w++] = rops[i];
  }
  rops.resize(w);

  return final_res;
}

namespace {

optional<Val> Lowerer::stdlib_call(const Expr& e, const mir::FunDef& f,
                                   bool elementwise) {
  if (f.arg_names.size() != e.args.size())
    refuse_cat("call of ", f.name, " with the wrong number of arguments");
  check_inline_depth();
  StdlibContext context;
  context.idx = known_scalar(0, true);
  vector<Val> args;
  vector<bool> vars;
  // For an elementwise call, the containers' shape, which the result takes.
  optional<Val> shape;
  bool any_dyn = false;
  for (size_t k = 0; k < e.args.size(); ++k) {
    Val v = expr(e.args[k]);
    if (v.is_dyn()) {
      any_dyn = true;
      args.push_back(std::move(v));
      vars.push_back(autodiff(e.args[k]));
      continue;
    }
    if (!v.scalar()) {
      context.any_empty = context.any_empty || v.static_len() == 0;
      if (elementwise) {
        // Containers of different extents: Stan Math's size check rejects
        // the call (stdlib_overload).
        if (shape && (shape->static_len() != v.static_len() ||
                      shape->static_rows() != v.static_rows() ||
                      shape->static_cols() != v.static_cols() ||
                      shape->static_dims() != v.static_dims()))
          return nullopt;
        if (!shape) shape = v;
        v.kind = ViewKind::Vector;
        v.leaf = ViewKind::Flat;
        v.mut_cap_dims().clear();
        v.set_cap_rows(0);
        v.set_cap_cols(0);
      }
    }
    if (v.is_int && f.arg_views[k].leaf != UnsizedLeaf::Int) v = to_real(v);
    vars.push_back(!v.is_int && autodiff(e.args[k]));
    args.push_back(std::move(v));
  }
  if (any_dyn) {
    if (optional<Val> dd = try_dyn_density(e, nullptr, args)) return *dd;
    refuse_cat(e.name, ": dynamic container unsupported in stdlib call");
  }
  const bool propto = propto_active(e);
  // The stdlib's functions call each other, not the model's.
  struct Scope {
    Lowerer& l;
    const FunMap* funs;
    Scope(Lowerer& lowerer, StdlibContext c, const string& name)
        : l(lowerer), funs(lowerer.funs_) {
      l.funs_ = &stdlib_functions(name);
      ++l.stdlib_depth_;
      l.stdlib_context_.push_back(std::move(c));
    }
    ~Scope() {
      l.funs_ = funs;
      --l.stdlib_depth_;
      l.stdlib_context_.pop_back();
    }
  } scope(*this, std::move(context), f.name);
  pending_formal_exprs_.clear();
  const size_t start_op = m_.region(b_.current_region()).ops.size();
  const bool any_var =
      std::any_of(vars.begin(), vars.end(), [](bool v) { return v; });
  optional<mir::FunDef> check_only;
  // A @grad function's checks are in vg, which its body only calls.
  if (propto && !any_var && !shape && !f.grad_fn())
    check_only = mir::density_check_only_prefix(f);
  optional<Val> out = eval_function_with_vjp(f, args, vars, propto, check_only);
  if (!out) refuse_cat(f.name, " returned no value");
  if (propto && !shape) prune_propto_scalar(start_op, args, vars, &*out);
  if (!shape) return *out;
  Val r = *shape;
  r.v = out->v;
  r.is_int = false;
  r.known = out->known;
  r.kv = out->kv;
  return r;
}

optional<Val> Lowerer::eval_function_with_vjp(
    const mir::FunDef& f, const vector<Val>& args, const vector<bool>& vars,
    bool propto, const optional<mir::FunDef>& check_only, bool* used_custom) {
  optional<Val> out =
      check_only ? nullopt : custom_vjp_call(f, args, vars, propto);
  if (used_custom) *used_custom = out.has_value();
  if (!out) {
    DepthGuard temp_guard(temp_mir_depth_, check_only.has_value());
    out = function_body(check_only ? *check_only : f, args, vars, propto);
  }
  return out;
}

ValueId Lowerer::stdlib_part(const mir::FunDef& f, const StdlibPartCall& call) {
  if (call.args.size() != f.arg_names.size())
    refuse_cat(f.name, " with the wrong number of arguments");
  StdlibContext context;
  context.idx = known_scalar(0, true);
  if (call.idx.valid()) {
    context.idx = Val{};
    context.idx.is_int = true;
    context.idx.v = call.idx;
  }
  vector<Val> args;
  vector<bool> vars;
  for (size_t k = 0; k < call.args.size(); ++k) {
    const bool int_formal = f.arg_views[k].leaf == UnsizedLeaf::Int;
    if (!call.args[k].valid()) {
      // An argument that the part does not read.
      args.push_back(known_scalar(0, int_formal));
      vars.push_back(false);
      continue;
    }
    Val v;
    v.v = call.args[k];
    v.is_int = m_.type(v.v).elem == Elem::I32;
    if (v.is_int && !int_formal) v = to_real(v);
    vars.push_back(!v.is_int && ((call.autodiff >> k) & 1u) != 0);
    args.push_back(std::move(v));
  }
  funs_ = call.funs;
  ++stdlib_depth_;
  stdlib_context_.push_back(std::move(context));
  pending_formal_exprs_.clear();
  const size_t start_op = m_.region(b_.current_region()).ops.size();
  const optional<Val> out = function_body(f, args, vars, call.propto);
  stdlib_context_.pop_back();
  --stdlib_depth_;
  if (f.results.empty()) return ValueId{};
  if (!out) refuse_cat(f.name, " returned no value");
  ValueId res = materialize(*out);
  if (call.propto && m_.type(res).size() == 1 &&
      m_.type(res).elem == Elem::F64) {
    vector<pair<ValueId, uint32_t>> seed_deps;
    for (size_t k = 0; k < args.size() && k < 32; ++k) {
      if (args[k].v.valid()) seed_deps.push_back({args[k].v, 1u << k});
      if (call.args[k].valid()) seed_deps.push_back({call.args[k], 1u << k});
    }
    res = prune_additive_terms(m_, b_, start_op, res, seed_deps, call.autodiff,
                               AdditivePruneMode::DropIfDisjoint);
    if (!res.valid()) return b_.constant(0.0);
  }
  return res;
}

Val Lowerer::stdlib_intrinsic_call(const Expr& e) {
  const StdlibContext* context =
      stdlib_context_.empty() ? nullptr : &stdlib_context_.back();
  if (e.name == "any_empty")
    return known_scalar(context && context->any_empty ? 1 : 0, true);
  if (e.name == "stanli_idx")
    return context ? context->idx : known_scalar(0, true);
  // fixed6 formats its argument in a message (message()); elsewhere it is
  // the value.
  if (e.name == "fixed6" && e.args.size() == 1) return to_real(expr(e.args[0]));
  if (e.name == "ldlt_d" && e.args.size() == 1) {
    const Val a = to_real(expr(e.args[0]));
    if (a.kind != ViewKind::Matrix || a.static_rows() != a.static_cols())
      refuse("ldlt_d of a matrix that is not square");
    Val out = make_vec_val(ViewKind::Vector, a.static_rows());
    if (a.known) {
      out.kv.resize(static_cast<size_t>(a.static_rows()));
      stdlib_ldlt_d(a.kv.data(), a.static_rows(), out.kv.data());
      out.known = true;
      return out;
    }
    // A check reads it: no derivative.
    return kernel(OP_LDLT_D, {a}, out, 0, 0, {(int32_t)a.static_rows()},
                  e.name);
  }
  refuse_cat("stdlib intrinsic ", e.name, " with ", to_string(e.args.size()),
             " arguments");
}

Val Lowerer::complex_scalar(const Expr& e) {
  if (e.args.size() != 3 && e.args.size() != 5)
    refuse("FnComplexScalar: expected 3 or 5 arguments");
  const int32_t sub_op = static_cast<int32_t>(e.args[0].lit_i);
  vector<Val> ins;
  ins.reserve(e.args.size() - 1);
  uint8_t adj_mask = 0;
  for (size_t k = 1; k < e.args.size(); ++k) {
    ins.push_back(to_real(expr(e.args[k])));
    if (autodiff(e.args[k])) adj_mask |= static_cast<uint8_t>(1u << (k - 1));
  }
  Val out;
  out.kind = ViewKind::Vector;
  out.set_cap_len(2);
  return kernel(OP_COMPLEX_SCALAR, ins, out, 0, adj_mask, {sub_op}, e.name);
}

Val Lowerer::user_call(const Expr& e, const mir::FunDef& f, bool void_call) {
  if (f.arg_names.size() != e.args.size())
    refuse_cat("call of ", f.name, " with the wrong number of arguments");
  check_inline_depth();
  vector<Val> args;
  vector<bool> vars;
  std::map<string, Expr> formal_exprs;
  for (size_t k = 0; k < e.args.size(); ++k) {
    const Expr& a = e.args[k];
    args.push_back(expr(a));
    vars.push_back(!args.back().is_int && autodiff(a));
    // A data actual: a data name, or an expression of the caller's data
    // formals (`2 * c` where c is one), which literalize_locals rewrites
    // into data names.
    if (a.data_only || !autodiff(a)) {
      Expr literal = a;
      if (literalize_locals(&literal))
        formal_exprs.emplace(f.arg_names[k], std::move(literal));
    }
  }
  pending_formal_exprs_ = std::move(formal_exprs);
  const bool propto = frame().propto && mir::inherits_propto(e);
  const bool any_var =
      std::any_of(vars.begin(), vars.end(), [](bool v) { return v; });
  optional<mir::FunDef> check_only;
  if (stdlib_depth_ > 0 && propto && !any_var && !void_call && !f.grad_fn())
    check_only = mir::density_check_only_prefix(f);
  // A @vectorize density with propto runs its lowered SSA body through
  // prune_additive_terms to drop additive terms that read no autodiff argument
  // while preserving non-finite support guards and throwing/side-effect checks.
  const bool prune_user = !check_only && propto && e.fn_propto &&
                          stdlib_depth_ == 0 && mir::propto_user_density(f) &&
                          vars.size() <= 32;
  const size_t start_op = m_.region(b_.current_region()).ops.size();
  bool used_custom = false;
  optional<Val> out =
      eval_function_with_vjp(f, args, vars, propto, check_only, &used_custom);
  if (!used_custom && prune_user && !void_call && out)
    prune_propto_scalar(start_op, args, vars, &*out);
  if (void_call) return known_scalar(0, true);
  if (!out) refuse_cat(f.name, " returned no value");
  return *out;
}

Val Lowerer::grad_call(const mir::FunDef& f, const string& vg_name,
                       const vector<Val>& args, const vector<bool>& vars,
                       bool propto) {
  // stanc3's rule: the arguments that are neither data nor integers take a
  // partial, and vg returns the value and then one partial per such
  // argument, in order.
  bool any_var = false;
  const vector<size_t> diff = collect_diff_args(f, vars, &any_var);
  const mir::FunDef* vg = find_matching_fun(*funs_, vg_name, f.arg_views);
  if (vg == nullptr || vg->results.size() != 1 + diff.size())
    refuse_cat(f.name, ": no definition of its @grad function ", vg_name,
               " takes these argument types");
  // The derivative leaves through the CustomVjp. write_array, a call inside
  // a @vjp primal or pullback (pullback_depth_), and a call with no active
  // argument need only the value. So does a user function in a solver
  // callback, whose reverse sweeps then differentiate vg's value, as
  // CmdStan does (a user @vjp is refused there).
  const bool pullback =
      any_var && !opts.in_write_array && pullback_depth_ == 0 &&
      !(m_.functions[fn_].role == FunctionRole::Callback && stdlib_depth_ == 0);
  // vg's formals may have other names than f's.
  std::map<string, Expr> formal_exprs;
  for (size_t k = 0; k < f.arg_names.size(); ++k) {
    auto it = pending_formal_exprs_.find(f.arg_names[k]);
    if (it != pending_formal_exprs_.end())
      formal_exprs.emplace(vg->arg_names[k], std::move(it->second));
  }
  pending_formal_exprs_ = std::move(formal_exprs);
  {
    const DepthGuard depth(pullback_depth_, pullback);
    const uint32_t first = (uint32_t)m_.num_ops();
    function_body(*vg, args, vars, propto);
    grad_values_.bodies.emplace_back(first, (uint32_t)m_.num_ops());
  }
  vector<Val> out = results_;
  if (out.size() != 1 + diff.size())
    refuse_cat(vg_name, ", the @grad function of ", f.name,
               ", returned no tuple");
  if (out[0].is_int) refuse_cat(f.name, ": @grad of an integer result");
  const auto lowered = [](const Val& v) { return !v.known && v.v.valid(); };
  if (lowered(out[0])) grad_values_.values.push_back(out[0].v);
  for (size_t j = 1; j < out.size(); ++j)
    if (lowered(out[j])) grad_values_.partials.push_back(out[j].v);
  if (!pullback) return out[0];

  // The CustomVjp takes only the active arguments, and its pullback
  // captures only their partials. An inactive argument gets no adjoint, and
  // the CustomVjp does not read it: an argument that nothing else reads is
  // then unread, and its checks still run (mark_unread_ops).
  const ValueId z = materialize(out[0]);
  vector<ValueId> ins, partial;
  for (size_t j = 0; j < diff.size(); ++j) {
    if (!vars[diff[j]]) continue;
    ValueId x = materialize(args[diff[j]]);
    if (m_.type(x).elem != Elem::F64) x = to_f64(b_, x);
    ins.push_back(x);
    partial.push_back(materialize(out[1 + j]));
  }
  const RegionId parent = b_.current_region();
  const RegionId pr = begin_region(b_);
  Type t = m_.type(z);
  t.flags = 0;
  const ValueId dy = b_.new_value(t);
  m_.region(pr).args.push_back(dy);
  b_.set_region(pr);
  // Each adjoint is dy * p, except that dy = 0 gives 0 whatever p is (no
  // NaN from 0 * inf): the gradient does not depend on whether the passes
  // removed a call whose value nothing reads.
  vector<ValueId> dx;
  const ValueId zero = b_.constant(0.0);
  for (const ValueId p : partial) {
    // A 0-element container partial keeps its empty shape (wider() would
    // otherwise widen an empty tensor against the scalar 0.0 / dy).
    if (m_.type(p).size() == 0) {
      dx.push_back(m_.type(p).elem == Elem::F64 ? p : to_f64(b_, p));
      continue;
    }
    const ValueId product = b_.binary(BinaryOp::Mul, dy, p);
    const ValueId dy_zero = b_.cmp(CmpOp::Eq, dy, zero);
    dx.push_back(b_.select(dy_zero, zero, product));
  }
  b_.emit(OpKind::Yield, 0, dx, {});
  b_.set_region(parent);
  const uint32_t n_active = (uint32_t)ins.size();
  ins.push_back(z);
  t.flags = kStaticVar;
  const ValueId y = b_.new_value(t);
  b_.emit(OpKind::CustomVjp, 0, ins, {y}, n_active, 0, 0, 1, pr);
  return with_value(out[0], y);
}

optional<Val> Lowerer::custom_vjp_call(const mir::FunDef& f,
                                       const vector<Val>& args,
                                       const vector<bool>& vars, bool propto) {
  if (const string* vg_name = f.grad_fn())
    return grad_call(f, *vg_name, args, vars, propto);
  const string* g_name = f.vjp_fn();
  // write_array and a pullback take no derivative, so the primal alone
  // serves; so does a primal that another primal calls, whose results no
  // derivative leaves.
  if (g_name == nullptr || opts.in_write_array || pullback_depth_ > 0 ||
      f.results.empty())
    return nullopt;
  // A primal that adds to target or to the Jacobian would have those terms
  // differentiated through its body, while its result takes the pullback.
  const auto ends_with = [&](string_view suffix) {
    return f.name.size() >= suffix.size() &&
           string_view(f.name).substr(f.name.size() - suffix.size()) == suffix;
  };
  if (ends_with("_lp") || ends_with("_jacobian"))
    refuse_cat("@vjp function '", f.name,
               "' adds to target or to the Jacobian, which a pullback cannot "
               "differentiate");
  // stanc3's rule: the arguments that are neither data nor integers take
  // an adjoint, and g returns one per such argument, in order.
  bool any_var = false;
  const vector<size_t> diff = collect_diff_args(f, vars, &any_var);
  if (!any_var) return nullopt;
  // A user @vjp stays refused in a solver callback. A stdlib density that
  // reaches @vjp (normal_lcdf, std_normal_lcdf) is inlined there like any
  // other call, and the callback's reverse sweeps run its pullback, so it
  // keeps Stan Math's derivative (test_stdlib_custom_vjp's ODE case).
  if (m_.functions[fn_].role == FunctionRole::Callback && stdlib_depth_ == 0 &&
      callback_values_only_)
    return nullopt;
  vector<mir::UnsizedView> g_views = f.arg_views;
  g_views.insert(g_views.end(), f.results.begin(), f.results.end());
  g_views.insert(g_views.end(), f.results.begin(), f.results.end());
  const mir::FunDef* g = find_matching_fun(*funs_, *g_name, g_views);
  if (g == nullptr || g->results.size() != diff.size())
    refuse_cat(f.name, ": no definition of its @vjp function ", *g_name,
               " takes these argument types");

  // The primal, inline: its values, which the model reads, and no
  // derivative (the CustomVjp's activity starts at its arguments). It keeps
  // the formal expressions that user_call found, as a plain call would.
  // A @vjp call inside it takes no pullback: no derivative leaves z.
  const auto collect_fn_results = [&](const mir::FunDef& fn,
                                      const optional<Val>& ret) {
    if (fn.results.size() > 1) return results_;
    if (!ret) refuse_cat(fn.name, " returned no value");
    return vector<Val>{*ret};
  };
  optional<Val> primal;
  {
    const DepthGuard depth(pullback_depth_);
    primal = function_body(f, args, vars, propto);
  }
  const vector<Val> z = collect_fn_results(f, primal);
  vector<ValueId> zv;
  for (const Val& v : z) {
    if (v.is_int) refuse_cat(f.name, ": @vjp of an integer result");
    zv.push_back(materialize(v));
  }

  // The pullback: g(args..., z..., dy...) over the outputs' adjoints, as
  // plain values.
  const RegionId parent = b_.current_region();
  const RegionId pr = begin_region(b_);
  vector<Val> g_args = args;
  for (const Val& v : z) g_args.push_back(with_value(v, materialize(v)));
  for (size_t k = 0; k < z.size(); ++k) {
    Type t = m_.type(zv[k]);
    t.flags = 0;
    const ValueId dy = b_.new_value(t);
    m_.region(pr).args.push_back(dy);
    g_args.push_back(with_value(z[k], dy));
  }
  b_.set_region(pr);
  optional<Val> g_out;
  {
    const DepthGuard depth(pullback_depth_);
    pending_formal_exprs_.clear();
    g_out =
        function_body(*g, g_args, vector<bool>(g_args.size(), false), false);
  }
  const vector<Val> dx = collect_fn_results(*g, g_out);
  vector<ValueId> dxv;
  for (const Val& v : dx) dxv.push_back(materialize(v));
  b_.emit(OpKind::Yield, 0, dxv, {});
  b_.set_region(parent);
  // The reverse sweep runs the pullback once for each gradient: it may
  // compute, and nothing else.
  vector<RegionId> stack{pr};
  while (!stack.empty()) {
    const RegionId cur = stack.back();
    stack.pop_back();
    for (OpId oi : m_.region(cur).ops) {
      const Op op = m_.op(oi);
      if (op_traits(op.kind).traits & kTraitSideEffect)
        refuse(*g_name + ", the @vjp function of " + f.name + ", may " +
               (op.kind == OpKind::Print ? "print" : "raise an error") +
               " for this model's data, and a pullback cannot");
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
    }
  }

  // An int actual of a real formal (`f(2, theta)`, an int array for a real
  // array) takes its adjoint as a real.
  vector<ValueId> ins;
  for (size_t k : diff) {
    ValueId x = materialize(args[k]);
    if (m_.type(x).elem != Elem::F64) x = to_f64(b_, x);
    ins.push_back(x);
  }
  ins.insert(ins.end(), zv.begin(), zv.end());
  vector<ValueId> outs;
  vector<Val> ys;
  for (size_t k = 0; k < z.size(); ++k) {
    Type t = m_.type(zv[k]);
    t.flags = kStaticVar;
    outs.push_back(b_.new_value(t));
    ys.push_back(with_value(z[k], outs.back()));
  }
  b_.emit(OpKind::CustomVjp, 0, ins, outs, (uint32_t)diff.size(), 0, 0, 1, pr);
  if (f.results.size() > 1) results_ = ys;
  return ys.front();
}

void Lowerer::lower_body_with_seeding(const mir::FunDef& f, size_t scope_base) {
  OpenSnapshot snap{*this, std::make_unique<LoopSnapshot>(take_snapshot())};
  ++open_snapshots_;
  vector<optional<Val>> seeded(f.results.size());
  while (true) {
    for (size_t k = 0; k < seeded.size(); ++k)
      if (seeded[k]) bind(result_key(k), filler(*seeded[k]), false);
    try {
      stmts(f.body);
      break;
    } catch (const SeedResult& sr) {
      if (!snap.at || sr.scope_base != scope_base) throw;
      bool progressed = false;
      for (const auto& [slot, shape] : sr.seeds) {
        if (slot >= seeded.size() || seeded[slot].has_value())
          refuse_cat("could not determine return shape of ", f.name);
        seeded[slot] = shape;
        progressed = true;
      }
      if (!progressed)
        refuse_cat("could not determine return shape of ", f.name);
      restore_snapshot(*snap.at);
    }
  }
}

optional<Val> Lowerer::function_body(const mir::FunDef& f,
                                     const vector<Val>& args,
                                     const vector<bool>& arg_var, bool propto,
                                     const Val* result) {
  ActiveUdfGuard active_udf(active_udfs_, f);
  Frame fr;
  fr.scope_base = scopes_.size();
  fr.typed = true;
  fr.locals = false;
  fr.formal_exprs = std::move(pending_formal_exprs_);
  pending_formal_exprs_.clear();
  for (size_t k = 0; k < f.arg_names.size(); ++k) {
    fr.formals[f.arg_names[k]] = arg_var[k];
    fr.locals = fr.locals || arg_var[k];
  }
  fr.propto = propto;
  if (!f.results.empty()) fr.result_view = f.results[0];
  fr.result_views = f.results;
  frames_.push_back(fr);
  push_scope();
  for (size_t k = 0; k < f.arg_names.size(); ++k)
    bind(f.arg_names[k], args[k], arg_var[k]);
  bind(kReturn, known_scalar(0, true), false);
  for (size_t k = 0; k < f.results.size(); ++k) {
    const mir::UnsizedView& view = f.results[k];
    if (view.depth == 0 &&
        (view.leaf == UnsizedLeaf::Real || view.leaf == UnsizedLeaf::Int))
      bind(result_key(k),
           filler(known_scalar(0, view.leaf == UnsizedLeaf::Int)), false);
    else if (k == 0 && result && f.results.size() == 1) {
      bind(kResult, filler(*result), false);
      frames_.back().seeded_region = b_.current_region();
    }
  }
  bool need_seed_snap = false;
  for (size_t k = 0; k < f.results.size(); ++k)
    if (!find_local(result_key(k))) need_seed_snap = true;
  if (!need_seed_snap)
    stmts(f.body);
  else
    lower_body_with_seeding(f, fr.scope_base);
  optional<Val> out;
  if (const Binding* r = find_local(kResult)) out = r->val;
  results_.clear();
  for (size_t k = 0; f.results.size() > 1 && k < f.results.size(); ++k) {
    const Binding* r = find_local(result_key(k));
    if (!r) refuse_cat(f.name, " returned no value");
    results_.push_back(r->val);
  }
  scopes_.resize(fr.scope_base);
  trim_scope_decls(scopes_.size());
  frames_.pop_back();
  return out;
}

// min and max. An int pair selects; a container reduces as extremum_value
// does: the first extremum wins, and a NaN element of values without
// autodiff gives NaN (kExtremaPropagateNan), where a Matrix<var> counts a
// NaN only as its first value. The reverse rule sends the adjoint to the
// element selected. Known values fold the same way.
Val Lowerer::extrema(const Expr& e, const mir::ExtremaCall& call) {
  const bool maximum = call.kind == mir::ExtremaKind::Max;
  if (call.surface == mir::ExtremaSurface::IntPair) {
    const Val a = expr(e.args[0]), b = expr(e.args[1]);
    if (!a.scalar() || !b.scalar()) refuse_cat(e.name, " of an int pair");
    if (a.known && b.known)
      return known_scalar(
          maximum ? std::max(a.kv[0], b.kv[0]) : std::min(a.kv[0], b.kv[0]),
          true);
    const ValueId x = materialize(a), y = materialize(b);
    const ValueId lt = b_.cmp(CmpOp::Lt, x, y);
    Val r = make_val(maximum ? b_.select(lt, y, x) : b_.select(lt, x, y), true);
    const auto alo = int_lo_of(a), ahi = int_hi_of(a);
    const auto blo = int_lo_of(b), bhi = int_hi_of(b);
    const auto opt_ext = [&](optional<int64_t> x,
                             optional<int64_t> y) -> optional<int64_t> {
      if (x && y) return maximum ? std::max(*x, *y) : std::min(*x, *y);
      return x ? x : y;
    };
    const auto nlo =
        maximum
            ? opt_ext(alo, blo)
            : (alo && blo ? optional<int64_t>(std::min(*alo, *blo)) : nullopt);
    const auto nhi =
        maximum
            ? (ahi && bhi ? optional<int64_t>(std::max(*ahi, *bhi)) : nullopt)
            : opt_ext(ahi, bhi);
    set_int_bounds(&r, nlo, nhi);
    return r;
  }
  const bool integer = call.surface == mir::ExtremaSurface::IntArray;
  const Val a = expr(e.args[0]);
  if (a.scalar()) refuse_cat(e.name, " of a scalar");
  if (a.static_len() == 0) {
    if (integer) {
      // stan::math::max/min's check_nonzero_size.
      defer_invalid(e.name +
                    ": int vector has size 0, but must have a "
                    "non-zero size");
      return known_scalar(0, true);
    }
    return known_scalar(maximum ? -std::numeric_limits<double>::infinity()
                                : std::numeric_limits<double>::infinity(),
                        false);
  }
  const ReduceOp op = maximum ? ReduceOp::Max : ReduceOp::Min;
  const uint8_t law = integer || autodiff(e.args[0]) ? 0 : kExtremaPropagateNan;
  if (a.known)
    return known_scalar(
        reduce_row_value(op, law, 0, a.kv.data(), (int64_t)a.kv.size()),
        integer);
  // Two-element real extrema with law == 0 match extremum_value and its
  // pullback bitwise via ordered Cmp + Select (first wins on ties or NaN),
  // avoiding a CallKernel and keeping callbacks eligible for direct_rk.
  if (!integer && law == 0 && a.static_len() == 2) {
    const ValueId av = materialize(a);
    const ValueId x0 = b_.extract(av, {c0()});
    const ValueId x1 = b_.extract(av, {c1()});
    const ValueId cond = b_.cmp(maximum ? CmpOp::Gt : CmpOp::Lt, x1, x0);
    return make_val(b_.select(cond, x1, x0));
  }
  Val r;
  r.is_int = integer;
  r.v = b_.reduce_extremum(op, materialize(a), law);
  if (integer) r.v = to_i32(b_, r.v);
  return r;
}

// The transforms that Stan exposes as functions (`lower_bound_jacobian`,
// `simplex_constrain`, ...): the graph's declaration kernels, with the log
// Jacobian as their second output. `_jacobian` adds it to the target.
Val Lowerer::view_mismatch(const Expr& e, const Val& a, const Val& b) {
  const char* matrix_operator =
      e.name == "Plus__" || e.name == "add"                ? "add"
      : e.name == "Minus__" || e.name == "subtract"        ? "subtract"
      : e.name == "EltTimes__" || e.name == "elt_multiply" ? "elt_multiply"
      : e.name == "EltDivide__" || e.name == "elt_divide"  ? "elt_divide"
                                                           : nullptr;
  if (e.args.size() == 2 && a.kind != ViewKind::Array &&
      b.kind != ViewKind::Array && !a.scalar() && !b.scalar()) {
    // The rev overloads of add and subtract name their arguments a and b;
    // matrix operators use m1/m2; vectorized binary functions use
    // "Binary function: x (...) and y (...)".
    const string op = matrix_operator ? matrix_operator : "Binary function";
    const bool rev = matrix_operator &&
                     (var_operand(e.args[0]) || var_operand(e.args[1])) &&
                     (op == "add" || op == "subtract");
    const char* n1 = !matrix_operator ? "x" : rev ? "a" : "m1";
    const char* n2 = !matrix_operator ? "y" : rev ? "b" : "m2";
    deferred_error(
        MessageError::InvalidArgument,
        shape_mismatch_msg(op, n1, val_extents(a), n2, val_extents(b)));
    return a;
  }
  refuse_cat(e.name, " on different logical views");
}

// Stan Math has no reverse-mode overloads for lb_free, ub_free, lub_free
// and offset_multiplier_free: their `log(y - lb)` is ordinary var
// arithmetic, so the elementwise composition is the reference. Each runs
// its argument check first. An infinite bound that is known now makes the
// one-sided transforms the identity and turns lub_free into the other
// one-sided form, as in Stan Math.
template <typename LowererT>
void broadcast_bound_args(LowererT& L, const string& name, vector<Val>& a) {
  size_t shape_src = 0;
  if (a[0].scalar())
    for (size_t k = 1; k < a.size(); ++k)
      if (!a[k].scalar()) {
        shape_src = k;
        break;
      }
  const int64_t n = a[shape_src].scalar() ? 1 : a[shape_src].static_len();
  for (const Val& x : a)
    if ((x.scalar() ? 1 : x.static_len()) != 1 &&
        (x.scalar() ? 1 : x.static_len()) != n)
      L.refuse_cat(name, ": bound is neither one value nor one per element");
  if (a[0].scalar() && !a[shape_src].scalar()) {
    Val y = a[shape_src];
    y.is_int = false;
    if (n == 0) {
      y = as_known_empty(std::move(y));
    } else if (a[0].known) {
      y.known = true;
      y.kv.assign((size_t)n, a[0].kv[0]);
      y.v = ValueId{};
    } else {
      y = with_value(
          std::move(y),
          L.builder().broadcast(L.materialize(a[0]), Type::vec((int32_t)n)));
    }
    a[0] = std::move(y);
  }
}

Val Lowerer::free_bound(const Expr& e, const CallableTransformSpec& tr) {
  vector<Val> a;
  for (const Expr& x : e.args) a.push_back(to_real(expr(x)));
  broadcast_bound_args(*this, e.name, a);
  const int64_t n = a[0].scalar() ? 1 : a[0].static_len();
  constexpr double inf = std::numeric_limits<double>::infinity();
  // True or false when the bound is known to be infinite everywhere or
  // nowhere; nullopt when only some elements are or the bound is unknown.
  const auto infinite = [&](size_t k, double value) -> optional<bool> {
    if (!a[k].known) return nullopt;
    const auto hits = std::count(a[k].kv.begin(), a[k].kv.end(), value);
    if (hits == 0) return false;
    if (hits == (long)a[k].kv.size()) return true;
    return nullopt;
  };
  uint16_t opcode = tr.opcode;
  optional<bool> lb_inf = false, ub_inf = false;
  if (opcode == OP_CONSTRAIN_LOWER) lb_inf = infinite(1, -inf);
  if (opcode == OP_CONSTRAIN_UPPER) ub_inf = infinite(1, inf);
  if (opcode == OP_CONSTRAIN_LU) {
    lb_inf = infinite(1, -inf);
    ub_inf = infinite(2, inf);
  }
  const auto sub = [&](const Val& x, const Val& y) {
    return elementwise_binary(BinaryOp::Sub, x, y, 0, false);
  };
  const auto check_val = [&](uint16_t op, const char* name, const Val& val,
                             const Val& bound) {
    auto spec = std::make_shared<BoundCheckSpec>();
    spec->name = name;
    spec->bound_is_scalar = bound.scalar() || bound.static_len() == 1;
    spec->shapes_match = true;
    // Stan Math checks an Eigen value against a scalar bound as a whole,
    // which names the failing element, and an array leaf by leaf. A
    // container bound and a scalar value go element by element through the
    // scalar overload, which names none.
    const ViewKind leaf = val.kind == ViewKind::Array ? val.leaf : val.kind;
    if (bound.scalar() && leaf_rank(leaf) > 0) {
      spec->geometry = check_geometry_of(val);
      spec->geometry.name_outer = false;
    }
    (void)kernel(op, {val, bound}, Val{}, 0, 0, {}, e.name, std::move(spec));
  };
  const auto check = [&](uint16_t op, const char* name) {
    check_val(op, name, a[0], a[1]);
  };
  if (!lb_inf || !ub_inf) {
    if (!a[0].scalar() && a[0].static_len() == 0) return a[0];
    const bool is_scalar = a[0].scalar();
    const Type vt = is_scalar ? Type::scalar() : Type::vec((int32_t)n);
    const auto make_val = [&](ValueId v) {
      Val out = with_value(a[0], v);
      out.is_int = false;
      return out;
    };
    const auto const_v = [&](double c) {
      return is_scalar ? b_.constant(c) : b_.broadcast(b_.constant(c), vt);
    };
    const ValueId yv = materialize(a[0]);
    const ValueId zero_v = const_v(0.0);
    const ValueId neg_one_v = const_v(-1.0);
    const ValueId pos_one_v = const_v(1.0);
    const auto log_diff = [&](ValueId y, ValueId fallback_b, bool upper) {
      const Val d = upper ? sub(make_val(fallback_b), make_val(y))
                          : sub(make_val(y), make_val(fallback_b));
      return elementwise_unary(UnaryOp::Log, 0, d, false);
    };
    const auto single_bound = [&](bool upper) {
      const ValueId bv = materialize(a[1]);
      const ValueId is_inf =
          b_.cmp(CmpOp::Eq, bv, b_.constant(upper ? inf : -inf));
      const ValueId safe_y = b_.select(is_inf, zero_v, yv);
      check_val(upper ? OP_CHECK_UPPER : OP_CHECK_LOWER,
                upper ? "ub_free: Upper bounded variable"
                      : "lb_free: Lower bounded variable",
                make_val(safe_y), a[1]);
      const ValueId safe_b =
          b_.select(is_inf, upper ? pos_one_v : neg_one_v, bv);
      const Val fin = log_diff(safe_y, safe_b, upper);
      return make_val(b_.select(is_inf, yv, materialize(fin)));
    };
    if (opcode == OP_CONSTRAIN_LOWER || opcode == OP_CONSTRAIN_UPPER)
      return single_bound(opcode == OP_CONSTRAIN_UPPER);
    {  // OP_CONSTRAIN_LU
      const ValueId lbv = materialize(a[1]), ubv = materialize(a[2]);
      const ValueId li = b_.cmp(CmpOp::Eq, lbv, b_.constant(-inf));
      const ValueId ui = b_.cmp(CmpOp::Eq, ubv, b_.constant(inf));
      const ValueId safe_y_chk = b_.select(li, b_.select(ui, zero_v, yv), yv);
      (void)kernel(OP_CHECK_LUB_FREE, {make_val(safe_y_chk), a[1], a[2]}, Val{},
                   0, 0, {}, e.name);
      const auto sel_pair = [&](ValueId c, ValueId a_v, ValueId b_v) {
        return b_.select(li, a_v, b_.select(ui, b_v, c));
      };
      const Val lo_term = log_diff(
          b_.select(li, zero_v, b_.select(ui, yv, zero_v)),
          b_.select(li, neg_one_v, b_.select(ui, lbv, neg_one_v)), false);
      const Val hi_term = log_diff(
          b_.select(li, b_.select(ui, zero_v, yv), zero_v),
          b_.select(li, b_.select(ui, pos_one_v, ubv), pos_one_v), true);
      const ValueId y_lu = sel_pair(yv, zero_v, zero_v);
      const ValueId lb_lu = sel_pair(lbv, neg_one_v, neg_one_v);
      const ValueId ub_lu = sel_pair(ubv, pos_one_v, pos_one_v);
      const Val lu_term = elementwise_unary(
          UnaryOp::Logit, 0,
          elementwise_binary(BinaryOp::Div,
                             sub(make_val(y_lu), make_val(lb_lu)),
                             sub(make_val(ub_lu), make_val(lb_lu)), 0, false),
          false);
      return make_val(
          b_.select(li, b_.select(ui, yv, materialize(hi_term)),
                    b_.select(ui, materialize(lo_term), materialize(lu_term))));
    }
  }
  if (opcode == OP_CONSTRAIN_LU && *lb_inf != *ub_inf) {
    if (*lb_inf)
      a.erase(a.begin() + 1);
    else
      a.pop_back();
    opcode = *lb_inf ? OP_CONSTRAIN_UPPER : OP_CONSTRAIN_LOWER;
  } else if (*lb_inf || *ub_inf) {
    return a[0];
  }
  switch (opcode) {
    case OP_CONSTRAIN_LOWER:  // lb_free: log(y - lb)
      check(OP_CHECK_LOWER, "lb_free: Lower bounded variable");
      return elementwise_unary(UnaryOp::Log, 0, sub(a[0], a[1]), false);
    case OP_CONSTRAIN_UPPER:  // ub_free: log(ub - y)
      check(OP_CHECK_UPPER, "ub_free: Upper bounded variable");
      return elementwise_unary(UnaryOp::Log, 0, sub(a[1], a[0]), false);
    case OP_CONSTRAIN_LU:  // lub_free: logit((y - lb) / (ub - lb))
      (void)kernel(OP_CHECK_LUB_FREE, {a[0], a[1], a[2]}, Val{}, 0, 0, {},
                   e.name);
      return elementwise_unary(
          UnaryOp::Logit, 0,
          elementwise_binary(BinaryOp::Div, sub(a[0], a[1]), sub(a[2], a[1]), 0,
                             false),
          false);
    default: {  // offset_multiplier_free: (y - mu) / sigma
      vector<int32_t> rows;
      if (a[0].kind == ViewKind::Matrix) rows = {(int32_t)a[0].static_rows()};
      (void)kernel(OP_CHECK_OFFSET_MULTIPLIER, {a[1], a[2]}, Val{}, 0, 0, rows,
                   e.name);
      return elementwise_binary(BinaryOp::Div, sub(a[0], a[1]), a[2], 0, false);
    }
  }
}

Val Lowerer::free_structured(const Expr& e, const CallableTransformSpec& tr) {
  const Val raw = to_real(expr(e.args[0]));
  const StructuredLayout sl = structured_layout_of(raw);
  const ViewKind leaf = sl.leaf;
  if (leaf != ViewKind::Vector && leaf != ViewKind::Matrix)
    refuse_cat(e.name, ": expected a vector or matrix");
  const bool in_matrix = leaf == ViewKind::Matrix;
  const int64_t in_rows = sl.rows, in_cols = sl.cols, batch = sl.batch;
  if (!free_leaf_takes(tr.kind, in_matrix))
    refuse_cat(e.name, ": invalid input container");
  int64_t rows = 0, cols = 0;
  bool out_matrix = false;
  const char* why = "";
  // A refused size is Stan Math's argument error, raised where the call
  // runs, as CmdStan raises it: the sizes are data, and the call may sit in
  // a branch that never runs. The result is then an empty placeholder that
  // no run reaches. An empty array has no leaf to check.
  const bool refused = !free_leaf_shape(tr.kind, in_rows, in_cols, in_matrix,
                                        &rows, &cols, &out_matrix, &why) &&
                       batch > 0;
  // Stan Math's cov_matrix_free and cholesky_factor_free refuse zero-sized
  // leaves at runtime; free_leaf_shape accepts them for parameter declarations,
  // and Lowerer::kernel skips zero-length outputs.
  const bool math_refused =
      !refused && batch > 0 &&
      ((tr.kind == CallableTransformKind::CovMatrix && in_rows == 0) ||
       (tr.kind == CallableTransformKind::CholeskyFactorCov && in_cols == 0));
  if (refused)
    defer_invalid(e.name + ": " + why);
  else if (math_refused)
    deferred_error(
        MessageError::Domain,
        tr.kind == CallableTransformKind::CovMatrix
            ? "cov_matrix_free: y rows must be positive, but is 0"
            : "cholesky_factor_free: columns of Cholesky factor must be "
              "positive, but is 0");
  Val out = build_structured_out_val(
      sl.dims, sl.outer_rank, out_matrix ? ViewKind::Matrix : ViewKind::Vector,
      rows, cols, batch);
  if (refused || math_refused) {
    out.known = true;
    return out;
  }
  return kernel(
      OP_FREE_STRUCTURED, {raw}, out, 0, 0x1,
      {(int32_t)tr.kind, (int32_t)in_rows, (int32_t)in_cols, (int32_t)batch,
       (int32_t)rows, (int32_t)cols, (int32_t)in_matrix},
      e.name);
}

Val Lowerer::transform(const Expr& e, const CallableTransformSpec& tr) {
  if (e.args.size() != tr.arity)
    refuse_cat(e.name, ": wrong number of arguments");
  if (tr.direction == TransformDirection::Unconstrain)
    return tr.structured ? free_structured(e, tr) : free_bound(e, tr);
  vector<Val> args;
  Val out;
  vector<int32_t> idata;
  uint16_t opcode = tr.opcode;
  uint8_t variant = 0;
  if (!tr.structured) {
    args = eval_real_args(e);
    broadcast_bound_args(*this, e.name, args);
    out = args[0];
    if (tr.kind == CallableTransformKind::OffsetMultiplier &&
        out.kind == ViewKind::Matrix)
      idata = {(int32_t)out.static_rows()};
  } else {
    const Val raw = to_real(expr(e.args[0]));
    check_unbounded(e.name, raw);
    args.push_back(raw);
    const StructuredLayout sl = structured_layout_of(raw);
    const ViewKind leaf = sl.leaf;
    const vector<int64_t>& dims = sl.dims;
    const size_t rank = leaf_rank(leaf);
    if (rank == 0 || dims.size() < rank)
      refuse_cat(e.name, ": first argument has an invalid container type");
    const size_t outer_rank = sl.outer_rank;
    const int64_t batch = sl.batch;
    const int64_t raw_rows = leaf == ViewKind::Matrix ? sl.rows : 0;
    const int64_t raw_cols = leaf == ViewKind::Matrix ? sl.cols : 0;
    int64_t rows = 0, cols = 0;
    ViewKind out_leaf = leaf;
    const auto require_leaf = [&](ViewKind want, const char* msg) {
      if (leaf != want) refuse_cat(e.name, msg);
    };
    switch (tr.kind) {
      case CallableTransformKind::Ordered:
      case CallableTransformKind::PositiveOrdered:
      case CallableTransformKind::UnitVector:
        require_leaf(ViewKind::Vector, ": expected vector");
        rows = dims.back();
        break;
      case CallableTransformKind::Simplex:
        require_leaf(ViewKind::Vector, ": expected vector");
        rows = dims.back() + 1;
        break;
      case CallableTransformKind::SumToZero:
        if (leaf == ViewKind::Vector) {
          rows = dims.back() + 1;
        } else if (leaf == ViewKind::Matrix) {
          rows = raw_rows + 1;
          cols = raw_cols + 1;
          opcode = OP_CONSTRAIN_SUM_TO_ZERO_MAT;
        } else {
          refuse_cat(e.name, ": expected vector or matrix");
        }
        break;
      case CallableTransformKind::StochasticColumn:
      case CallableTransformKind::StochasticRow:
        require_leaf(ViewKind::Matrix, ": expected matrix");
        rows = raw_rows + (tr.kind == CallableTransformKind::StochasticColumn);
        cols = raw_cols + (tr.kind == CallableTransformKind::StochasticRow);
        break;
      case CallableTransformKind::CholeskyFactorCorr:
      case CallableTransformKind::CorrMatrix:
      case CallableTransformKind::CovMatrix:
        require_leaf(ViewKind::Vector, ": expected vector");
        out_leaf = ViewKind::Matrix;
        rows = cols = int_of(e.args[1]);
        break;
      case CallableTransformKind::CholeskyFactorCov:
        require_leaf(ViewKind::Vector, ": expected vector");
        out_leaf = ViewKind::Matrix;
        rows = int_of(e.args[1]);
        cols = int_of(e.args[2]);
        break;
      default:
        refuse_cat(e.name, ": invalid structured transform");
    }
    if (rows < 0 || cols < 0) refuse_cat(e.name, ": negative result dimension");
    const int64_t inner_raw =
        leaf == ViewKind::Matrix ? raw_rows * raw_cols : dims.back();
    const int64_t inner_con = out_leaf == ViewKind::Matrix ? rows * cols : rows;
    out =
        build_structured_out_val(dims, outer_rank, out_leaf, rows, cols, batch);
    idata = {(int32_t)batch, (int32_t)inner_raw,
             (int32_t)(out_leaf == ViewKind::Matrix ? rows : inner_con)};
    if (out_leaf == ViewKind::Matrix) idata.push_back((int32_t)cols);
    if (opcode == OP_CONSTRAIN_UNIT_VECTOR && !autodiff(e.args[0]))
      variant = kUnitVectorChecksNorm;
  }
  out.known = false;
  out.kv.clear();
  out.is_int = false;
  vector<ValueId> ins;
  vector<int64_t> lens;
  pack_ins_lens(args, ins, lens);
  const int64_t out_len = out.scalar() ? 1 : out.static_len();
  const vector<ValueId> ys = emit_bound_kernel(
      b_, opcode, variant, ins, lens, out_len, std::move(idata), nullptr,
      e.name + ": graph kernel is unavailable", false, out.scalar(), true,
      false, [&](const string& msg) { refuse(msg); });
  if (tr.direction == TransformDirection::Jacobian && !opts.in_write_array) {
    if (m_.functions[fn_].role == FunctionRole::Callback)
      refuse_cat(e.name, ": a Jacobian term in a callback");
    jacobian_terms_ = true;
  }
  if (tr.direction == TransformDirection::Jacobian && !opts.in_write_array &&
      opts.include_jacobian)
    add_to_target(with_value(known_scalar(0.0, false), ys[1]));
  out.v = ys[0];
  return out;
}

namespace {
Val from_region(const RegionValue& r) {
  Val v = val_of(r.view);
  v.v = r.v;
  v.known = r.known;
  v.kv = r.kv;
  return v;
}

RegionValue region_value(const Val& v) {
  RegionValue r;
  r.v = v.v;
  r.view = outer_of(v);
  r.known = v.known;
  r.kv = v.kv;
  return r;
}

// The lowerer as a higher-order hook sees it.
class LowererCalls final : public RegionCalls {
 public:
  explicit LowererCalls(Lowerer& L) : L_(L) {}
  RegionValue value(const Expr& e) override { return region_value(L_.expr(e)); }
  bool autodiff(const Expr& e) override { return L_.autodiff(e); }
  ValueId materialize(const RegionValue& v) override {
    return L_.materialize(from_region(v));
  }
  Builder& builder() override { return L_.builder(); }
  RegionValue kernel(uint16_t opcode, const vector<RegionValue>& args,
                     const OuterValue& out, uint8_t variant,
                     uint8_t adjoint_mask, vector<int32_t> idata,
                     std::shared_ptr<const void> udata,
                     const string& name) override {
    vector<Val> vals;
    for (const RegionValue& a : args) vals.push_back(from_region(a));
    return region_value(L_.kernel(opcode, vals, val_of(out), variant,
                                  adjoint_mask, std::move(idata), name,
                                  std::move(udata)));
  }
  bool literal(const Expr& e, Expr* out) override {
    *out = e;
    return L_.literalize_locals(out);
  }
  [[noreturn]] void refuse(const string& why) override { L_.refuse(why); }
  bool unreachable() const override { return L_.unreachable(); }
  bool values_only() const override { return L_.pullback_depth_ > 0; }

 private:
  Lowerer& L_;
};
}  // namespace

optional<int64_t> Lowerer::int_bound_of(const Val& v, bool hi) const {
  if (!is_int_scalar(v)) return nullopt;
  if (v.known) return (int64_t)v.kv[0];
  if (v.has_int_range()) {
    const int64_t b = hi ? v.int_hi() : v.int_lo();
    if (b != (hi ? kUnboundedHi : kUnboundedLo)) return b;
  }
  if (v.v.valid() && v.v.v < value_sets_.size() && value_sets_[v.v.v] &&
      !value_sets_[v.v.v]->empty())
    return (int64_t)(hi ? *value_sets_[v.v.v]->rbegin()
                        : *value_sets_[v.v.v]->begin());
  return nullopt;
}

void Lowerer::refine_int_bounds(const Expr& cond, bool negate) {
  if (cond.kind == Expr::EAnd && cond.args.size() == 2 && !negate) {
    refine_int_bounds(cond.args[0], false);
    refine_int_bounds(cond.args[1], false);
    return;
  }
  if (cond.kind == Expr::EOr && cond.args.size() == 2 && negate) {
    refine_int_bounds(cond.args[0], true);
    refine_int_bounds(cond.args[1], true);
    return;
  }
  if (cond.kind != Expr::FunApp || cond.fn_lib != Expr::Lib::StanLib) return;
  if (cond.name == "PNot__" && cond.args.size() == 1) {
    refine_int_bounds(cond.args[0], !negate);
    return;
  }
  if (cond.args.size() != 2) return;
  enum class Rel { Lt, Le, Gt, Ge, Eq, Ne };
  static constexpr pair<string_view, Rel> kRels[] = {
      {"Less__", Rel::Lt}, {"Leq__", Rel::Le},    {"Greater__", Rel::Gt},
      {"Geq__", Rel::Ge},  {"Equals__", Rel::Eq}, {"NEquals__", Rel::Ne},
  };
  optional<Rel> rel;
  for (const auto& [name, r] : kRels)
    if (cond.name == name) {
      rel = r;
      break;
    }
  if (!rel) return;
  static constexpr Rel kNeg[6] = {Rel::Ge, Rel::Gt, Rel::Le,
                                  Rel::Lt, Rel::Ne, Rel::Eq};
  static constexpr Rel kFlip[6] = {Rel::Gt, Rel::Ge, Rel::Lt,
                                   Rel::Le, Rel::Eq, Rel::Ne};
  if (negate) rel = kNeg[(int)*rel];
  auto const_bound = [&](const Expr& e, bool lo) -> optional<int64_t> {
    long v = 0;
    if (try_int(e, &v)) return (int64_t)v;
    if (e.kind == Expr::Var)
      if (const Binding* b = lookup(e.name))
        return lo ? int_lo_of(b->val) : int_hi_of(b->val);
    return nullopt;
  };
  auto apply = [&](const string& nm, Rel r, const Expr& other) {
    Binding* b = find_local(nm);
    if (!b || !b->val.scalar() || !b->val.is_int || b->val.known) return;
    if (r == Rel::Lt || r == Rel::Le || r == Rel::Eq)
      if (auto hi = const_bound(other, false);
          hi && (r != Rel::Lt || *hi > INT64_MIN))
        tighten_int_hi(&b->val, *hi - (r == Rel::Lt));
    if (r == Rel::Gt || r == Rel::Ge || r == Rel::Eq)
      if (auto lo = const_bound(other, true);
          lo && (r != Rel::Gt || *lo < INT64_MAX))
        tighten_int_lo(&b->val, *lo + (r == Rel::Gt));
  };
  if (cond.args[0].kind == Expr::Var)
    apply(cond.args[0].name, *rel, cond.args[1]);
  if (cond.args[1].kind == Expr::Var)
    apply(cond.args[1].name, kFlip[(int)*rel], cond.args[0]);
}

// ============================================================================
namespace {
bool is_slice_loop_density(const DensitySpec& spec, const Expr& e);
bool is_elementwise_slice_funapp(const Expr& e);
}  // namespace

// First-class kDyn container lowering (Option 2 Phase 3)
// ============================================================================

ValueId Lowerer::dyn_dim(const Val& v, uint32_t axis) {
  if (!v.is_dyn()) return axis == 0 ? active_rows(v) : active_cols(v);
  return b_.dyn_dim(v.v, axis);
}

ValueId Lowerer::dyn_len(const Val& v) {
  if (!v.is_dyn()) return active_len(v);
  ValueId n = b_.dyn_dim(v.v, 0);
  for (uint32_t k = 1; k < v.dyn_rank(); ++k)
    n = b_.binary(BinaryOp::IMul, n, b_.dyn_dim(v.v, k));
  return n;
}

ValueId Lowerer::dyn_check_nonneg_dim(ValueId d, const char* label) {
  return reject_if_args_pass(
      b_, b_.cmp(CmpOp::Lt, d, c0()), d, MessageError::Domain,
      {string(label) + " is ", ", but must be >= 0"}, {d}, true);
}

Val Lowerer::make_dyn_val(ValueId v, ViewKind kind, ViewKind leaf, uint8_t rank,
                          bool is_int, size_t n_array_dims) {
  Val out;
  out.v = v;
  out.kind = kind;
  out.leaf = leaf;
  out.is_int = is_int;
  out.set_dyn_rank(rank);
  if (kind == ViewKind::Array)
    out.set_cap_dims(vector<int64_t>(n_array_dims ? n_array_dims : rank, 0));
  return out;
}

Val Lowerer::dyn_alloc_val(ViewKind kind, ViewKind leaf,
                           const vector<ValueId>& dims, bool is_int,
                           DynInitKind init, ValueId fill_scalar,
                           size_t n_array_dims) {
  vector<ValueId> checked;
  checked.reserve(dims.size());
  for (ValueId d : dims)
    checked.push_back(dyn_check_nonneg_dim(d, "container size"));
  const Elem elem = is_int ? Elem::I32 : Elem::F64;
  ValueId fv = fill_scalar;
  if (init == DynInitKind::ScalarFill) {
    if (is_int && m_.type(fv).elem != Elem::I32) fv = to_i32(b_, fv);
    if (!is_int && m_.type(fv).elem != Elem::F64) fv = to_f64(b_, fv);
  }
  const ValueId buf = b_.dyn_alloc(checked, elem, init, fv);
  return make_dyn_val(buf, kind, leaf, (uint8_t)checked.size(), is_int,
                      n_array_dims ? n_array_dims : checked.size());
}

Val Lowerer::dyn_convert_elem(const Val& x, bool want_int) {
  if (!x.is_dyn()) {
    Val out = x;
    out.is_int = want_int;
    if (out.scalar() && !out.known)
      out.v = want_int ? to_i32(b_, out.v) : to_f64(b_, out.v);
    return out;
  }
  if (x.is_int == want_int) return x;
  const uint8_t rank = x.dyn_rank();
  vector<ValueId> dims;
  dims.reserve(rank);
  for (uint32_t k = 0; k < rank; ++k) dims.push_back(b_.dyn_dim(x.v, k));
  Val out = dyn_alloc_val(x.kind, x.leaf, dims, want_int, DynInitKind::Zero,
                          ValueId{}, x.cap_dims().size());
  if (rank == 1) {
    out.v = bounded_1d_loop(b_, out.v, dims[0], [&](ValueId i, ValueId acc) {
      const ValueId e = b_.dyn_load(x.v, {i});
      return b_.dyn_store(acc, {i}, want_int ? to_i32(b_, e) : to_f64(b_, e));
    });
  } else if (rank == 2) {
    out.v = bounded_mat_2d_loop(
        b_, out.v, dims[0], dims[1], [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId e = b_.dyn_load(x.v, {i, j});
          return b_.dyn_store(acc, {i, j},
                              want_int ? to_i32(b_, e) : to_f64(b_, e));
        });
  } else {
    refuse("dynamic element conversion unsupported for rank > 2");
  }
  return out;
}

Val Lowerer::to_dyn(const Val& x, uint8_t target_rank,
                    optional<Elem> target_elem) {
  const bool want_int = target_elem ? (*target_elem == Elem::I32) : x.is_int;
  if (x.is_dyn()) {
    if (target_rank == 0 || x.dyn_rank() == target_rank)
      return dyn_convert_elem(x, want_int);
    refuse("dynamic rank mismatch during conversion");
  }
  if (x.scalar()) refuse("internal: scalar passed to to_dyn");
  if (x.is_bounded()) {
    const uint8_t r = x.kind == ViewKind::Matrix ? 2 : 1;
    if (target_rank != 0 && target_rank != r)
      refuse("bounded->dyn rank mismatch");
    const ValueId xv = materialize(x);
    if (r == 1) {
      const ValueId n = active_len(x);
      Val out = dyn_alloc_val(x.kind, x.leaf, {n}, want_int, DynInitKind::Zero,
                              ValueId{}, x.kind == ViewKind::Array ? 1 : 0);
      out.v = bounded_1d_loop(b_, out.v, n, [&](ValueId i, ValueId acc) {
        const ValueId e = b_.extract(xv, {i});
        return b_.dyn_store(acc, {i}, want_int ? to_i32(b_, e) : e);
      });
      return out;
    }
    const ValueId rr = active_rows(x), cc = active_cols(x);
    const ValueId ld = i32_k(b_, x.cap_rows());
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {rr, cc},
                            want_int, DynInitKind::Zero);
    out.v = bounded_mat_2d_loop(
        b_, out.v, rr, cc, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId e = b_.extract(xv, {mat_offset_2d(b_, i, j, ld)});
          return b_.dyn_store(acc, {i, j}, want_int ? to_i32(b_, e) : e);
        });
    return out;
  }
  // Static container -> kDyn container.
  const uint8_t r = target_rank ? target_rank : natural_dyn_rank(x);
  if (r == 1) {
    const int64_t n = x.static_len();
    const ValueId xv = materialize(x);
    if (!want_int && m_.type(xv).elem == Elem::F64 && m_.type(xv).rank == 1 &&
        n >= 0) {
      const ValueId dv = b_.dyn_materialize(xv, Elem::F64);
      return make_dyn_val(dv, x.kind, x.leaf, 1, false,
                          x.kind == ViewKind::Array ? 1 : 0);
    }
    const ValueId nv = i32_k(b_, n);
    Val out = dyn_alloc_val(x.kind, x.leaf, {nv}, want_int, DynInitKind::Zero,
                            ValueId{}, x.kind == ViewKind::Array ? 1 : 0);
    out.v = bounded_1d_loop(b_, out.v, nv, [&](ValueId i, ValueId acc) {
      const ValueId e = b_.extract(xv, {i});
      return b_.dyn_store(acc, {i}, want_int ? to_i32(b_, e) : e);
    });
    return out;
  }
  if (r == 2 && x.kind == ViewKind::Matrix) {
    const int64_t rr = x.static_rows(), cc = x.static_cols();
    const ValueId xv = materialize(x);
    if (!want_int && m_.type(xv).elem == Elem::F64) {
      const ValueId m2 =
          m_.type(xv).rank == 2
              ? xv
              : b_.reshape(xv, Type::mat((int32_t)rr, (int32_t)cc));
      return make_dyn_val(b_.dyn_materialize(m2, Elem::F64), ViewKind::Matrix,
                          ViewKind::Flat, 2, false);
    }
    const ValueId rv = i32_k(b_, rr), cv = i32_k(b_, cc), ld = rv;
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {rv, cv},
                            want_int, DynInitKind::Zero);
    out.v = bounded_mat_2d_loop(
        b_, out.v, rv, cv, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId e = b_.extract(xv, {mat_offset_2d(b_, i, j, ld)});
          return b_.dyn_store(acc, {i, j}, want_int ? to_i32(b_, e) : e);
        });
    return out;
  }
  if (x.kind == ViewKind::Array && r >= 2 && r <= 4) {
    const vector<int64_t>& ds = x.static_dims();
    if (ds.size() != r) refuse("static->dyn array rank mismatch");
    vector<ValueId> dv;
    dv.reserve(r);
    for (int64_t d : ds) dv.push_back(i32_k(b_, d));
    const ValueId xv = materialize(x);
    Val out = dyn_alloc_val(ViewKind::Array, x.leaf, dv, want_int,
                            DynInitKind::Zero, ValueId{}, r);
    // For rank 2 arrays, dyn_linear_index0 uses column-major; copy elementwise
    // using outer-major source offset.
    if (r == 2) {
      const ValueId d1 = dv[1];
      out.v = bounded_mat_2d_loop(
          b_, out.v, dv[0], dv[1], [&](ValueId i, ValueId j, ValueId acc) {
            const ValueId off =
                i32_add(b_, b_.binary(BinaryOp::IMul, i, d1), j);
            const ValueId e = b_.extract(xv, {off});
            return b_.dyn_store(acc, {i, j}, want_int ? to_i32(b_, e) : e);
          });
      return out;
    }
    const ValueId d0 = dv[0], d1 = dv[1], d2 = dv[2];
    const ValueId d3 = r == 4 ? dv[3] : c1();
    out.v = bounded_1d_loop(b_, out.v, d0, [&](ValueId i0, ValueId a0) {
      return bounded_1d_loop(b_, a0, d1, [&](ValueId i1, ValueId a1) {
        return bounded_1d_loop(b_, a1, d2, [&](ValueId i2, ValueId a2) {
          if (r == 3) {
            const ValueId off = i32_add(
                b_,
                b_.binary(BinaryOp::IMul,
                          i32_add(b_, b_.binary(BinaryOp::IMul, i0, d1), i1),
                          d2),
                i2);
            const ValueId e = b_.extract(xv, {off});
            return b_.dyn_store(a2, {i0, i1, i2}, want_int ? to_i32(b_, e) : e);
          }
          return bounded_1d_loop(b_, a2, d3, [&](ValueId i3, ValueId a3) {
            const ValueId o01 =
                i32_add(b_, b_.binary(BinaryOp::IMul, i0, d1), i1);
            const ValueId o012 =
                i32_add(b_, b_.binary(BinaryOp::IMul, o01, d2), i2);
            const ValueId off =
                i32_add(b_, b_.binary(BinaryOp::IMul, o012, d3), i3);
            const ValueId e = b_.extract(xv, {off});
            return b_.dyn_store(a3, {i0, i1, i2, i3},
                                want_int ? to_i32(b_, e) : e);
          });
        });
      });
    });
    return out;
  }
  refuse("unsupported static->dyn conversion");
}

void Lowerer::check_dyn_shape_eq(const Val& a, const Val& b,
                                 const string& msg) {
  auto logical_dims = [&](const Val& v) -> vector<ValueId> {
    if (v.is_dyn()) {
      vector<ValueId> ds;
      const uint8_t rk = v.dyn_rank();
      ds.reserve(rk);
      for (uint32_t k = 0; k < rk; ++k) ds.push_back(b_.dyn_dim(v.v, k));
      return ds;
    }
    if (v.kind == ViewKind::Matrix) return {active_rows(v), active_cols(v)};
    if (v.kind == ViewKind::Array && !v.is_bounded() &&
        v.static_dims().size() >= 2) {
      vector<ValueId> ds;
      for (int64_t d : v.static_dims()) ds.push_back(i32_k(b_, d));
      return ds;
    }
    return {active_len(v)};
  };
  const vector<ValueId> da = logical_dims(a);
  const vector<ValueId> db = logical_dims(b);
  if (da.size() != db.size()) {
    emit_reject(b_, MessageError::InvalidArgument, {msg});
    return;
  }
  for (size_t k = 0; k < da.size(); ++k) {
    reject_if_args(b_, b_.cmp(CmpOp::Ne, da[k], db[k]),
                   MessageError::InvalidArgument, {msg});
  }
}

Val Lowerer::dyn_narrow_to_static(const Val& src, const Val& target_shape,
                                  const string& lhs) {
  if (!src.is_dyn()) return src;
  const string msg = "assign: " + lhs + " size mismatch";
  if (target_shape.kind == ViewKind::Matrix) {
    if (src.kind != ViewKind::Matrix || src.dyn_rank() != 2) {
      emit_reject(b_, MessageError::InvalidArgument, {msg});
      return target_shape;
    }
    const int64_t r = target_shape.static_rows(),
                  c = target_shape.static_cols();
    reject_if_args(
        b_,
        b_.binary(BinaryOp::Or,
                  b_.cmp(CmpOp::Ne, b_.dyn_dim(src.v, 0), i32_k(b_, r)),
                  b_.cmp(CmpOp::Ne, b_.dyn_dim(src.v, 1), i32_k(b_, c))),
        MessageError::InvalidArgument, {msg});
    if (r * c == 0) return as_known_empty(target_shape);
    const ValueId m2 =
        b_.dyn_narrow_to_static(src.v, Type::mat((int32_t)r, (int32_t)c));
    return with_value(target_shape,
                      b_.reshape(m2, Type::vec((int32_t)(r * c))));
  }
  if (target_shape.kind == ViewKind::Array &&
      target_shape.static_dims().size() >= 2) {
    const vector<int64_t>& ds = target_shape.static_dims();
    if (src.dyn_rank() != ds.size()) {
      emit_reject(b_, MessageError::InvalidArgument, {msg});
      return target_shape;
    }
    for (size_t k = 0; k < ds.size(); ++k)
      reject_if_args(
          b_,
          b_.cmp(CmpOp::Ne, b_.dyn_dim(src.v, (uint32_t)k), i32_k(b_, ds[k])),
          MessageError::InvalidArgument, {msg});
    const int64_t total = target_shape.static_len();
    if (total == 0) return as_known_empty(target_shape);
    ValueId acc = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)total));
    const ValueId d0 = i32_k(b_, ds[0]), d1 = i32_k(b_, ds[1]);
    if (ds.size() == 2) {
      acc = bounded_mat_2d_loop(
          b_, acc, d0, d1, [&](ValueId i, ValueId j, ValueId cur) {
            const ValueId off =
                i32_add(b_, b_.binary(BinaryOp::IMul, i, d1), j);
            ValueId e = b_.dyn_load(src.v, {i, j});
            if (src.is_int) e = to_f64(b_, e);
            return b_.insert(cur, {off}, e);
          });
      return with_value(target_shape, acc);
    }
    const ValueId d2 = i32_k(b_, ds[2]);
    const ValueId d3 = ds.size() == 4 ? i32_k(b_, ds[3]) : c1();
    acc = bounded_1d_loop(b_, acc, d0, [&](ValueId i0, ValueId a0) {
      return bounded_1d_loop(b_, a0, d1, [&](ValueId i1, ValueId a1) {
        return bounded_1d_loop(b_, a1, d2, [&](ValueId i2, ValueId a2) {
          if (ds.size() == 3) {
            const ValueId off = i32_add(
                b_,
                b_.binary(BinaryOp::IMul,
                          i32_add(b_, b_.binary(BinaryOp::IMul, i0, d1), i1),
                          d2),
                i2);
            ValueId e = b_.dyn_load(src.v, {i0, i1, i2});
            if (src.is_int) e = to_f64(b_, e);
            return b_.insert(a2, {off}, e);
          }
          return bounded_1d_loop(b_, a2, d3, [&](ValueId i3, ValueId a3) {
            const ValueId o01 =
                i32_add(b_, b_.binary(BinaryOp::IMul, i0, d1), i1);
            const ValueId o012 =
                i32_add(b_, b_.binary(BinaryOp::IMul, o01, d2), i2);
            const ValueId off =
                i32_add(b_, b_.binary(BinaryOp::IMul, o012, d3), i3);
            ValueId e = b_.dyn_load(src.v, {i0, i1, i2, i3});
            if (src.is_int) e = to_f64(b_, e);
            return b_.insert(a3, {off}, e);
          });
        });
      });
    });
    return with_value(target_shape, acc);
  }
  const int64_t len = target_shape.static_len();
  reject_if_args(b_, b_.cmp(CmpOp::Ne, b_.dyn_dim(src.v, 0), i32_k(b_, len)),
                 MessageError::InvalidArgument, {msg});
  if (len == 0) return as_known_empty(target_shape);
  if (!src.is_int && !target_shape.is_int) {
    return with_value(target_shape,
                      b_.dyn_narrow_to_static(src.v, Type::vec((int32_t)len)));
  }
  ValueId acc = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)len));
  const ValueId n = i32_k(b_, len);
  acc = bounded_1d_loop(b_, acc, n, [&](ValueId i, ValueId cur) {
    ValueId e = b_.dyn_load(src.v, {i});
    if (m_.type(e).elem == Elem::I32) e = to_f64(b_, e);
    return b_.insert(cur, {i}, e);
  });
  return with_value(target_shape, acc);
}

Val Lowerer::assign_dyn_whole(const Val& base, const Val& rhs,
                              const string& lhs) {
  const string msg = "assign: " + lhs + " size mismatch";
  check_dyn_shape_eq(base, rhs, msg);
  Val out = to_dyn(rhs, base.dyn_rank(), base.is_int ? Elem::I32 : Elem::F64);
  out.kind = base.kind;
  out.leaf = base.leaf;
  out.is_int = base.is_int;
  out.set_dyn_rank(base.dyn_rank());
  if (base.kind == ViewKind::Array) out.set_cap_dims(base.cap_dims());
  return out;
}

Val Lowerer::dyn_range_idx0_buf(ValueId lo0, ValueId len) {
  Val idx = dyn_alloc_val(ViewKind::Array, ViewKind::Flat, {len}, true,
                          DynInitKind::Zero, ValueId{}, 1);
  idx.v = bounded_1d_loop(b_, idx.v, len, [&](ValueId k, ValueId acc) {
    return b_.dyn_store(acc, {k}, i32_add(b_, lo0, k));
  });
  return idx;
}

Val Lowerer::dyn_eval_idx_vec0(const Val& idx_val, ValueId ext,
                               const char* label) {
  if (!idx_val.is_int || idx_val.kind != ViewKind::Array ||
      idx_val.array_depth() != 1)
    refuse("multi-index must be a 1D integer array");
  const ValueId n = active_len(idx_val);
  Val out = dyn_alloc_val(ViewKind::Array, ViewKind::Flat, {n}, true,
                          DynInitKind::Zero, ValueId{}, 1);
  const ValueId iv = idx_val.is_dyn() ? idx_val.v : materialize(idx_val);
  out.v = bounded_1d_loop(b_, out.v, n, [&](ValueId k, ValueId acc) {
    const ValueId raw = idx_val.is_dyn() ? b_.dyn_load(iv, {k})
                                         : to_i32(b_, b_.extract(iv, {k}));
    const ValueId checked1 = check_idx_1_to(b_, raw, ext, label);
    return b_.dyn_store(acc, {k}, i32_sub1(b_, checked1));
  });
  return out;
}

Val Lowerer::dyn_eval_axis_idx0(const Expr& ax, ValueId ext,
                                const char* lbl_single, const char* lbl_min,
                                const char* lbl_max) {
  if (ax.kind == Expr::IndexAll) return dyn_range_idx0_buf(c0(), ext);
  if (ax.kind == Expr::IndexBetween && ax.args.size() == 2) {
    const Val lo_v = expr(ax.args[0]);
    const Val hi_v = expr(ax.args[1]);
    if (!is_int_scalar(lo_v) || !is_int_scalar(hi_v))
      refuse("range bounds must be integers");
    const auto [lo_c, hi_c] = check_range_1_to(
        b_, materialize(lo_v), materialize(hi_v), ext, lbl_min, lbl_max);
    const ValueId len = i32_range_len(b_, lo_c, hi_c);
    const ValueId lo0 =
        b_.select(b_.cmp(CmpOp::Gt, len, c0()), i32_sub1(b_, lo_c), c0());
    return dyn_range_idx0_buf(lo0, len);
  }
  if (ax.kind == Expr::IndexUpfrom && ax.args.size() == 1) {
    const Val lo_v = expr(ax.args[0]);
    if (!is_int_scalar(lo_v)) refuse("range bound must be an integer");
    const auto [lo_c, hi_c] =
        check_range_1_to(b_, materialize(lo_v), ext, ext, lbl_min, lbl_max);
    const ValueId len = i32_range_len(b_, lo_c, hi_c);
    const ValueId lo0 =
        b_.select(b_.cmp(CmpOp::Gt, len, c0()), i32_sub1(b_, lo_c), c0());
    return dyn_range_idx0_buf(lo0, len);
  }
  if (ax.kind == Expr::IndexMulti && ax.args.size() == 1) {
    const Val iv = expr(ax.args[0]);
    return dyn_eval_idx_vec0(iv, ext, lbl_single);
  }
  refuse("unsupported dynamic index expression");
}

bool Lowerer::any_arg_may_contain_dyn(const Expr& e, bool include_1d_slices) {
  for (const Expr& a : e.args)
    if (may_contain_dyn(a, include_1d_slices)) return true;
  return false;
}

bool Lowerer::may_contain_dyn(const Expr& a, bool include_1d_slices,
                              int depth) {
  if (depth > 8 || mir::language_scalar(a)) return false;
  const auto known_int_var = [&](const string& nm) {
    const Binding* b = lookup(nm);
    return b && b->val.scalar() && b->val.is_int && b->val.known;
  };
  auto is_known_int_rec = [&](auto&& self, const Expr& ex, int d) -> bool {
    if (d > 4) return false;
    if (is_known_int_expr_pure(ex, known_int_var)) return true;
    if (ex.kind == Expr::Indexed && !ex.args.empty() &&
        ex.args[0].kind == Expr::Var) {
      Binding* b = find_local(ex.args[0].name);
      const Val* ev = (b && b->val.known && b->val.is_int)
                          ? &b->val
                          : lookup_extern_int_array(ex.args[0], b);
      if (!ev || !ev->known || !ev->is_int) return false;
      for (size_t k = 1; k < ex.args.size(); ++k)
        if (ex.args[k].kind != Expr::IndexSingle ||
            ex.args[k].args.size() != 1 ||
            !self(self, ex.args[k].args[0], d + 1))
          return false;
      return true;
    }
    return false;
  };
  const auto is_known_int = [&](const Expr& ex) {
    return is_known_int_rec(is_known_int_rec, ex, 0);
  };
  if (a.kind == Expr::Var)
    if (const Binding* b = lookup(a.name)) return b->val.is_dyn();
  if (a.kind == Expr::Indexed && !a.args.empty()) {
    if (a.args[0].kind == Expr::Var)
      if (const Binding* b = lookup(a.args[0].name); b && b->val.is_dyn())
        return true;
    for (size_t k = 1; k < a.args.size(); ++k) {
      const Expr& ix = a.args[k];
      if (ix.kind == Expr::IndexMulti) return true;
      if (include_1d_slices ||
          (a.args.size() == 3 &&
           a.args[0].unsized.leaf == UnsizedLeaf::Matrix)) {
        if (ix.kind == Expr::IndexBetween && ix.args.size() == 2) {
          if (!is_known_int(ix.args[0]) || !is_known_int(ix.args[1]))
            return true;
        } else if (ix.kind == Expr::IndexUpfrom && ix.args.size() == 1 &&
                   !is_known_int(ix.args[0])) {
          return true;
        }
      }
    }
    return may_contain_dyn(a.args[0], include_1d_slices, depth + 1);
  }
  if (a.kind == Expr::FunApp || a.kind == Expr::TernaryIf) {
    if (a.kind == Expr::FunApp && a.fn_lib == Expr::Lib::StanLib &&
        !a.args.empty()) {
      if (const BuiltinSpec* sl = shaped_builtin_spec(
              a.name, a.args.size(), BuiltinShapePolicy::SliceView)) {
        if (sl->slice == BuiltinSlice::RepVector ||
            sl->slice == BuiltinSlice::RepRowVector ||
            sl->slice == BuiltinSlice::RepMatrix ||
            sl->slice == BuiltinSlice::RepArray) {
          for (size_t k = 1; k < a.args.size(); ++k)
            if (!is_known_int(a.args[k])) return true;
        }
      }
    }
    if (a.kind == Expr::FunApp && a.fn_lib == Expr::Lib::UserDefined &&
        !mir::language_scalar(a))
      return true;
    for (const Expr& sub : a.args)
      if (may_contain_dyn(sub, include_1d_slices, depth + 1)) return true;
  }
  return false;
}

vector<Val> Lowerer::eval_args_checked_dyn(const Expr& e, bool* any_dyn) {
  vector<Val> args;
  args.reserve(e.args.size());
  *any_dyn = false;
  for (const Expr& a : e.args) {
    Val v = expr(a);
    if (v.is_dyn()) *any_dyn = true;
    args.push_back(std::move(v));
  }
  return args;
}

bool Lowerer::try_dyn_declare(const Stmt& s) {
  if (in_prepare_data_) return false;
  if (should_prefer_unroll(UnrollSite::BoundedDeclare)) return false;
  const mir::SizedType& type = s.decl_type;
  const bool is_vec = type.base == "SVector" || type.base == "SRowVector";
  const bool is_mat = type.base == "SMatrix";
  const bool is_arr = type.base == "SArray";
  if (!is_vec && !is_mat && !is_arr) return false;
  const ViewKind leaf = is_arr ? leaf_of_base(type.elem_base) : ViewKind::Flat;
  if (is_arr && leaf != ViewKind::Flat) return false;
  if (type.dims.empty() || type.dims.size() > 4) return false;
  long sv = 0;
  if (std::all_of(type.dims.begin(), type.dims.end(),
                  [&](const Expr& d) { return try_int(d, &sv); }))
    return false;
  vector<ValueId> dims;
  dims.reserve(type.dims.size());
  bool any_runtime = false;
  for (const Expr& d : type.dims) {
    if (try_int(d, &sv)) {
      dims.push_back(i32_k(b_, std::max<int64_t>(0, sv)));
      continue;
    }
    const Val dv = eval_extent_int(d);
    if (!is_int_scalar(dv)) return false;
    if (dv.known) {
      const int64_t kv = (int64_t)dv.kv[0];
      if (kv < 0)
        emit_reject(b_, MessageError::Domain,
                    {"container size is ", ", but must be >= 0"});
      dims.push_back(i32_k(b_, std::max<int64_t>(0, kv)));
    } else {
      dims.push_back(materialize(dv));
      any_runtime = true;
    }
  }
  if (!any_runtime) return false;
  const ViewKind kind = is_mat   ? ViewKind::Matrix
                        : is_arr ? ViewKind::Array
                                 : leaf_of_base(type.base);
  const bool is_int = is_arr && type.elem_base == "SInt";
  // If a compile-time upper bound exists and the caller requested unrolling
  // via legacy switch, still emit first-class kDyn with exact sentinels.
  const DynInitKind init =
      is_int ? DynInitKind::SentinelIntMin : DynInitKind::SentinelNaN;
  Val v = dyn_alloc_val(kind, ViewKind::Flat, dims, is_int, init, ValueId{},
                        is_arr ? dims.size() : 0);
  const bool var_type =
      !s.decl_data_only && frame().locals && !opts.in_write_array && !v.is_int;
  if (s.has_init && s.init.kind != Expr::Unsupported) {
    Val init_v = expr(s.init);
    if (!is_int) init_v = to_real(init_v);
    if (init_v.scalar() || init_v.is_int != is_int)
      refuse_cat("initializer of ", s.decl_id, " does not match its type");
    v = assign_dyn_whole(v, init_v, s.decl_id);
  }
  bind(s.decl_id, v, var_type);
  return true;
}

optional<Val> Lowerer::try_dyn_indexed(const Val& base,
                                       const vector<Expr>& idx) {
  if (base.scalar() || idx.empty()) return nullopt;
  const bool is_1d = is_1d_container(base);
  const bool is_mat = base.kind == ViewKind::Matrix;
  const bool is_nd_arr = base.kind == ViewKind::Array &&
                         base.leaf == ViewKind::Flat &&
                         ((base.is_dyn() && base.dyn_rank() >= 2) ||
                          (!base.is_dyn() && base.cap_dims().size() >= 2));

  auto is_static_known_int = [&](auto&& self, const Expr& ex,
                                 int depth) -> bool {
    if (depth > 4) return false;
    long v = 0;
    if (try_int(ex, &v)) return true;
    if (ex.kind == Expr::Var) {
      const Binding* b = lookup(ex.name);
      return b && b->val.scalar() && b->val.is_int && b->val.known;
    }
    if (ex.kind == Expr::Indexed && !ex.args.empty() &&
        ex.args[0].kind == Expr::Var) {
      Binding* b = find_local(ex.args[0].name);
      const Val* ev = (b && b->val.known && b->val.is_int)
                          ? &b->val
                          : lookup_extern_int_array(ex.args[0], b);
      if (!ev || !ev->known || !ev->is_int) return false;
      for (size_t k = 1; k < ex.args.size(); ++k) {
        if (ex.args[k].kind != Expr::IndexSingle ||
            ex.args[k].args.size() != 1 ||
            !self(self, ex.args[k].args[0], depth + 1))
          return false;
      }
      return true;
    }
    return false;
  };
  bool has_multi = false;
  bool has_rt_range = false;
  for (const Expr& ix : idx) {
    if (ix.kind == Expr::IndexMulti) {
      has_multi = true;
    } else if (ix.kind == Expr::IndexBetween && ix.args.size() == 2) {
      if (!is_static_known_int(is_static_known_int, ix.args[0], 0) ||
          !is_static_known_int(is_static_known_int, ix.args[1], 0))
        has_rt_range = true;
    } else if (ix.kind == Expr::IndexUpfrom && ix.args.size() == 1) {
      if (!is_static_known_int(is_static_known_int, ix.args[0], 0))
        has_rt_range = true;
    }
  }
  if (!base.is_dyn() && !has_multi && !has_rt_range) return nullopt;
  if (in_prepare_data_ && !base.is_dyn()) return nullopt;
  if (!base.is_dyn() && should_prefer_unroll(UnrollSite::BoundedSlice))
    return nullopt;
  // Static base with multi-index where index itself is statically known:
  // still fine to route through DynGather ONLY if the index is dynamic/bounded;
  // keep pure static multi-index on static path for zero regression.
  if (!base.is_dyn() && has_multi && !has_rt_range) {
    bool idx_dyn = false;
    for (const Expr& ix : idx) {
      if (ix.kind == Expr::IndexMulti && !ix.args.empty() &&
          may_contain_dyn(ix.args[0], true))
        idx_dyn = true;
      if (ix.kind == Expr::IndexMulti && !ix.args.empty() &&
          may_contain_bounded(ix.args[0], true))
        idx_dyn = true;
    }
    if (!idx_dyn) return nullopt;
  }

  // Array-of-container with leading IndexSingle (e.g. xs[g][keep[1:nk]]):
  // peel one outer dimension via a zero-padding DynView slice, then recurse.
  if (base.kind == ViewKind::Array && base.leaf != ViewKind::Flat &&
      idx.size() >= 2 && idx[0].kind == Expr::IndexSingle && !base.is_dyn() &&
      !base.is_bounded()) {
    const vector<int64_t>& ds = base.static_dims();
    const size_t ad = base.array_depth();
    if (ad >= 1 && ds.size() > ad) {
      const Val iv = expr(idx[0].args[0]);
      if (!is_int_scalar(iv)) refuse("array index must be an integer");
      const ValueId c_i = check_idx_1_to(b_, materialize(iv), i32_k(b_, ds[0]),
                                         "array[uni] indexing");
      int64_t stride = 1;
      for (size_t k = 1; k < ds.size(); ++k) stride *= ds[k];
      const ValueId lo0 =
          b_.binary(BinaryOp::IMul, i32_sub1(b_, c_i), i32_k(b_, stride));
      const ValueId len0 = i32_k(b_, stride);
      const Elem elem = base.is_int ? Elem::I32 : Elem::F64;
      Val elem_v;
      if (ad == 1 && base.leaf == ViewKind::Matrix) {
        const ValueId nr = i32_k(b_, ds[1]), nc = i32_k(b_, ds[2]);
        const ValueId bv = materialize(base);
        Val mv = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {nr, nc},
                               base.is_int, DynInitKind::Zero);
        mv.v = bounded_mat_2d_loop(
            b_, mv.v, nr, nc, [&](ValueId i, ValueId j, ValueId acc) {
              const ValueId off = i32_add(b_, lo0, mat_offset_2d(b_, i, j, nr));
              ValueId e0 = b_.extract(bv, {off});
              if (base.is_int && m_.type(e0).elem != Elem::I32)
                e0 = to_i32(b_, e0);
              return b_.dyn_store(acc, {i, j}, e0);
            });
        elem_v = mv;
      } else if (ad == 1) {
        const ValueId vv = b_.dyn_view(materialize(base), lo0, len0, elem);
        elem_v = make_dyn_val(vv, base.leaf, ViewKind::Flat, 1, base.is_int);
      } else {
        const ValueId vv = b_.dyn_view(materialize(base), lo0, len0, elem);
        elem_v = make_dyn_val(vv, ViewKind::Array, base.leaf, 1, base.is_int,
                              ds.size() - 1);
      }
      const vector<Expr> rest(idx.begin() + 1, idx.end());
      if (optional<Val> sub = try_dyn_indexed(elem_v, rest)) return *sub;
      return elem_v;
    }
  }
  // 1D container (vector / row_vector / 1D array)
  if (is_1d && idx.size() == 1) {
    const ValueId ext = active_len(base);
    if (idx[0].kind == Expr::IndexAll) return to_dyn(base, 1);
    if (idx[0].kind == Expr::IndexSingle) {
      const Val iv = expr(idx[0].args[0]);
      if (!is_int_scalar(iv)) refuse("index must be an integer");
      const ValueId c_i =
          check_idx_1_to(b_, materialize(iv), ext, "vector[uni] indexing");
      const ValueId i0 = i32_sub1(b_, c_i);
      const Val db = to_dyn(base, 1);
      Val out;
      out.is_int = base.is_int;
      out.v = b_.dyn_load(db.v, {i0});
      return out;
    }
    if (idx[0].kind == Expr::IndexBetween && idx[0].args.size() == 2) {
      if (!base.is_dyn() && !base.is_bounded() &&
          is_fixed_width_affine_bounds_pure(idx[0].args[0], idx[0].args[1],
                                            base.static_len()))
        return nullopt;
      const Val lo_v = expr(idx[0].args[0]);
      const Val hi_v = expr(idx[0].args[1]);
      if (!is_int_scalar(lo_v) || !is_int_scalar(hi_v))
        refuse("range bounds must be integers");
      const auto [lo_c, hi_c] = check_range_1_to(
          b_, materialize(lo_v), materialize(hi_v), ext,
          "vector[min_max] min indexing", "vector[min_max] max indexing");
      const ValueId len = i32_range_len(b_, lo_c, hi_c);
      const ValueId lo0 =
          b_.select(b_.cmp(CmpOp::Gt, len, c0()), i32_sub1(b_, lo_c), c0());
      const ValueId bv = base.is_dyn() ? base.v : materialize(base);
      const Elem elem = base.is_int ? Elem::I32 : Elem::F64;
      if (base.is_int && !base.is_dyn()) {
        const Val db = to_dyn(base, 1, Elem::I32);
        return make_dyn_val(b_.dyn_view(db.v, lo0, len, Elem::I32), base.kind,
                            ViewKind::Flat, 1, true,
                            base.kind == ViewKind::Array ? 1 : 0);
      }
      return make_dyn_val(b_.dyn_view(bv, lo0, len, elem), base.kind,
                          ViewKind::Flat, 1, base.is_int,
                          base.kind == ViewKind::Array ? 1 : 0);
    }
    if (idx[0].kind == Expr::IndexUpfrom && idx[0].args.size() == 1) {
      const Val lo_v = expr(idx[0].args[0]);
      if (!is_int_scalar(lo_v)) refuse("range bound must be an integer");
      const auto [lo_c, hi_c] = check_range_1_to(
          b_, materialize(lo_v), ext, ext, "vector[min_max] min indexing",
          "vector[min_max] max indexing");
      const ValueId len = i32_range_len(b_, lo_c, hi_c);
      const ValueId lo0 =
          b_.select(b_.cmp(CmpOp::Gt, len, c0()), i32_sub1(b_, lo_c), c0());
      const Elem elem = base.is_int ? Elem::I32 : Elem::F64;
      const ValueId bv = (base.is_int && !base.is_dyn())
                             ? to_dyn(base, 1, Elem::I32).v
                             : (base.is_dyn() ? base.v : materialize(base));
      return make_dyn_val(b_.dyn_view(bv, lo0, len, elem), base.kind,
                          ViewKind::Flat, 1, base.is_int,
                          base.kind == ViewKind::Array ? 1 : 0);
    }
    if (idx[0].kind == Expr::IndexMulti && idx[0].args.size() == 1) {
      const Val iv = expr(idx[0].args[0]);
      if (!base.is_dyn() && !base.is_bounded() && !iv.is_dyn() &&
          !iv.is_bounded() && idx[0].args[0].data_only)
        return nullopt;
      const Val idx0 = dyn_eval_idx_vec0(iv, ext, "vector[multi] indexing");
      ValueId bv = (base.is_int && !base.is_dyn())
                       ? to_dyn(base, 1, Elem::I32).v
                       : (base.is_dyn() ? base.v : materialize(base));
      if (m_.type(bv).rank < 1)
        bv = to_dyn(base, 1, base.is_int ? Elem::I32 : Elem::F64).v;
      return make_dyn_val(b_.dyn_gather(bv, idx0.v), base.kind, ViewKind::Flat,
                          1, base.is_int, base.kind == ViewKind::Array ? 1 : 0);
    }
  }

  // 2D Matrix indexing
  if (is_mat && idx.size() <= 2) {
    const Val db = to_dyn(base, 2, Elem::F64);
    const ValueId rr = b_.dyn_dim(db.v, 0);
    const ValueId cc = b_.dyn_dim(db.v, 1);
    if (idx.size() == 2 && idx[0].kind == Expr::IndexSingle &&
        idx[1].kind == Expr::IndexSingle) {
      const Val rv = expr(idx[0].args[0]), cv = expr(idx[1].args[0]);
      if (!is_int_scalar(rv) || !is_int_scalar(cv))
        refuse("matrix indices must be integers");
      const ValueId ri =
          i32_sub1(b_, check_idx_1_to(b_, materialize(rv), rr,
                                      "matrix[uni,uni] row indexing"));
      const ValueId ci =
          i32_sub1(b_, check_idx_1_to(b_, materialize(cv), cc,
                                      "matrix[uni,uni] column indexing"));
      return make_val(b_.dyn_load(db.v, {ri, ci}));
    }
    if (idx[0].kind == Expr::IndexSingle &&
        (idx.size() == 1 || idx[1].kind != Expr::IndexSingle)) {
      const Val rv = expr(idx[0].args[0]);
      if (!is_int_scalar(rv)) refuse("matrix row index must be integer");
      const ValueId ri =
          i32_sub1(b_, check_idx_1_to(b_, materialize(rv), rr,
                                      "matrix[uni,...] row indexing"));
      const Val col_idx =
          idx.size() == 1
              ? dyn_range_idx0_buf(c0(), cc)
              : dyn_eval_axis_idx0(idx[1], cc,
                                   "matrix[uni, multi] column indexing",
                                   "matrix[uni, min_max] min column indexing",
                                   "matrix[uni, min_max] max column indexing");
      const ValueId nc = b_.dyn_dim(col_idx.v, 0);
      Val out = dyn_alloc_val(ViewKind::RowVector, ViewKind::Flat, {nc}, false,
                              DynInitKind::Zero);
      out.v = bounded_1d_loop(b_, out.v, nc, [&](ValueId k, ValueId acc) {
        const ValueId ci = b_.dyn_load(col_idx.v, {k});
        return b_.dyn_store(acc, {k}, b_.dyn_load(db.v, {ri, ci}));
      });
      return out;
    }
    if (idx.size() == 2 && idx[1].kind == Expr::IndexSingle) {
      const Val cv = expr(idx[1].args[0]);
      if (!is_int_scalar(cv)) refuse("matrix column index must be integer");
      const ValueId ci =
          i32_sub1(b_, check_idx_1_to(b_, materialize(cv), cc,
                                      "matrix[...,uni] column indexing"));
      const Val row_idx =
          dyn_eval_axis_idx0(idx[0], rr, "matrix[multi, uni] row indexing",
                             "matrix[min_max, uni] min row indexing",
                             "matrix[min_max, uni] max row indexing");
      const ValueId nr = b_.dyn_dim(row_idx.v, 0);
      Val out = dyn_alloc_val(ViewKind::Vector, ViewKind::Flat, {nr}, false,
                              DynInitKind::Zero);
      out.v = bounded_1d_loop(b_, out.v, nr, [&](ValueId k, ValueId acc) {
        const ValueId ri = b_.dyn_load(row_idx.v, {k});
        return b_.dyn_store(acc, {k}, b_.dyn_load(db.v, {ri, ci}));
      });
      return out;
    }
    const Val row_idx = dyn_eval_axis_idx0(
        idx[0], rr, "matrix[multi,...] row indexing",
        "matrix[min_max] min row indexing", "matrix[min_max] max row indexing");
    const Val col_idx =
        idx.size() < 2 ? dyn_range_idx0_buf(c0(), cc)
                       : dyn_eval_axis_idx0(
                             idx[1], cc, "matrix[...,multi] column indexing",
                             "matrix[..., min_max] min column indexing",
                             "matrix[..., min_max] max column indexing");
    const ValueId nr = b_.dyn_dim(row_idx.v, 0);
    const ValueId nc = b_.dyn_dim(col_idx.v, 0);
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {nr, nc}, false,
                            DynInitKind::Zero);
    out.v = bounded_mat_2d_loop(
        b_, out.v, nr, nc, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId ri = b_.dyn_load(row_idx.v, {i});
          const ValueId ci = b_.dyn_load(col_idx.v, {j});
          return b_.dyn_store(acc, {i, j}, b_.dyn_load(db.v, {ri, ci}));
        });
    return out;
  }

  // ND array single-element read (rank 2..4)
  if (is_nd_arr && idx.size() == (size_t)natural_dyn_rank(base)) {
    bool all_single = true;
    for (const Expr& ix : idx)
      if (ix.kind != Expr::IndexSingle) all_single = false;
    if (all_single) {
      const Val db = to_dyn(base, natural_dyn_rank(base),
                            base.is_int ? Elem::I32 : Elem::F64);
      vector<ValueId> i0s;
      i0s.reserve(idx.size());
      for (size_t k = 0; k < idx.size(); ++k) {
        const Val iv = expr(idx[k].args[0]);
        if (!is_int_scalar(iv)) refuse("array index must be an integer");
        const ValueId c =
            check_idx_1_to(b_, materialize(iv), b_.dyn_dim(db.v, (uint32_t)k),
                           "array[uni] indexing");
        i0s.push_back(i32_sub1(b_, c));
      }
      Val out;
      out.is_int = base.is_int;
      out.v = b_.dyn_load(db.v, i0s);
      return out;
    }
  }
  if (base.is_dyn()) refuse("unsupported indexing on dynamic container");
  return nullopt;
}

bool Lowerer::try_dyn_assign(const Stmt& s, Binding* target, const Val& base,
                             const Val& rhs) {
  const bool whole =
      std::all_of(s.lhs_idx.begin(), s.lhs_idx.end(),
                  [](const Expr& i) { return i.kind == Expr::IndexAll; });
  auto is_static_known_int = [&](auto&& self, const Expr& ex,
                                 int depth) -> bool {
    if (depth > 4) return false;
    long v = 0;
    if (try_int(ex, &v)) return true;
    if (ex.kind == Expr::Var) {
      const Binding* b = lookup(ex.name);
      return b && b->val.scalar() && b->val.is_int && b->val.known;
    }
    if (ex.kind == Expr::Indexed && !ex.args.empty() &&
        ex.args[0].kind == Expr::Var) {
      Binding* b = find_local(ex.args[0].name);
      const Val* ev = (b && b->val.known && b->val.is_int)
                          ? &b->val
                          : lookup_extern_int_array(ex.args[0], b);
      if (!ev || !ev->known || !ev->is_int) return false;
      for (size_t k = 1; k < ex.args.size(); ++k) {
        if (ex.args[k].kind != Expr::IndexSingle ||
            ex.args[k].args.size() != 1 ||
            !self(self, ex.args[k].args[0], depth + 1))
          return false;
      }
      return true;
    }
    return false;
  };
  bool has_multi = false, has_rt_range = false;
  for (const Expr& ix : s.lhs_idx) {
    if (ix.kind == Expr::IndexMulti) has_multi = true;
    if (ix.kind == Expr::IndexBetween && ix.args.size() == 2) {
      if (!is_static_known_int(is_static_known_int, ix.args[0], 0) ||
          !is_static_known_int(is_static_known_int, ix.args[1], 0))
        has_rt_range = true;
    }
    if (ix.kind == Expr::IndexUpfrom && ix.args.size() == 1) {
      if (!is_static_known_int(is_static_known_int, ix.args[0], 0))
        has_rt_range = true;
    }
  }
  if (!base.is_dyn() && !rhs.is_dyn() && !has_multi && !has_rt_range)
    return false;
  if (!base.is_dyn() && !rhs.is_dyn() &&
      should_prefer_unroll(UnrollSite::BoundedSlice))
    return false;
  if (!base.is_dyn() && !rhs.is_dyn() && has_multi && !has_rt_range) {
    bool idx_dyn = false;
    for (const Expr& ix : s.lhs_idx)
      if (ix.kind == Expr::IndexMulti && !ix.args.empty() &&
          (may_contain_dyn(ix.args[0], true) ||
           may_contain_bounded(ix.args[0], true)))
        idx_dyn = true;
    if (!idx_dyn) return false;
  }

  if (whole) {
    if (base.is_dyn()) {
      if (rhs.scalar()) refuse_cat("assignment of scalar to ", s.lhs);
      target->val = assign_dyn_whole(base, rhs, s.lhs);
      note_assigned(s.lhs);
      return true;
    }
    // Static LHS <- dynamic RHS: adopt for unread zero-size placeholder
    // declarations (e.g. tuple return temps / range-for array temps),
    // otherwise narrow with exact runtime shape check!
    if (rhs.is_dyn()) {
      if (base.scalar()) refuse_cat("assignment of container to ", s.lhs);
      if (base.static_len() == 0) {
        bool outer_var =
            frames_.size() == 1 && scopes_.front().count(s.lhs) != 0;
        for (size_t k = 1; outer_var && k < scopes_.size(); ++k)
          if (scopes_[k].count(s.lhs)) outer_var = false;
        size_t lvl = 0;
        (void)find_local(s.lhs, &lvl, false);
        const auto zd =
            outer_var ? zero_decls_.end() : zero_decls_.find({lvl, s.lhs});
        if (zd != zero_decls_.end() && !zd->second.read &&
            rhs.kind == base.kind && rhs.leaf == base.leaf &&
            rhs.is_int == base.is_int) {
          target->val = rhs;
          zero_decls_.erase(zd);
          note_assigned(s.lhs);
          return true;
        }
      }
      target->val = dyn_narrow_to_static(rhs, base, s.lhs);
      note_assigned(s.lhs);
      return true;
    }
    return false;
  }

  require_assigned(s.lhs);
  const bool was_static = !base.is_dyn() && !base.is_bounded();
  const Elem elem = base.is_int ? Elem::I32 : Elem::F64;
  const uint8_t rank = natural_dyn_rank(base);
  Val db = to_dyn(base, rank, elem);

  // 1D indexed assignment
  if (is_1d_container(base) && s.lhs_idx.size() == 1) {
    const ValueId ext = b_.dyn_dim(db.v, 0);
    const Expr& ix = s.lhs_idx[0];
    if (ix.kind == Expr::IndexSingle && rhs.scalar()) {
      const Val iv = expr(ix.args[0]);
      if (!is_int_scalar(iv)) refuse("index must be an integer");
      const ValueId c =
          check_idx_1_to(b_, materialize(iv), ext, "vector[uni] assign");
      ValueId rv = materialize(rhs);
      if (base.is_int && m_.type(rv).elem != Elem::I32) rv = to_i32(b_, rv);
      if (!base.is_int && m_.type(rv).elem != Elem::F64) rv = to_f64(b_, rv);
      db.v = b_.dyn_store(db.v, {i32_sub1(b_, c)}, rv);
      target->val = was_static ? dyn_narrow_to_static(db, base, s.lhs) : db;
      return true;
    }
    if (ix.kind == Expr::IndexBetween || ix.kind == Expr::IndexUpfrom ||
        ix.kind == Expr::IndexMulti) {
      const Val idx0 = dyn_eval_axis_idx0(ix, ext, "vector[multi] assign",
                                          "vector[min_max] min assign",
                                          "vector[min_max] max assign");
      const ValueId n_idx = b_.dyn_dim(idx0.v, 0);
      if (rhs.scalar()) {
        const Val rv =
            dyn_alloc_val(ViewKind::Array, ViewKind::Flat, {c1()}, base.is_int,
                          DynInitKind::ScalarFill, materialize(rhs), 1);
        db.v = b_.dyn_scatter_assign(db.v, idx0.v, rv.v);
      } else {
        const Val rv = to_dyn(rhs, 1, elem);
        reject_if_args(b_, b_.cmp(CmpOp::Ne, b_.dyn_dim(rv.v, 0), n_idx),
                       MessageError::InvalidArgument,
                       {"assign: " + s.lhs + " size mismatch"});
        db.v = b_.dyn_scatter_assign(db.v, idx0.v, rv.v);
      }
      target->val = was_static ? dyn_narrow_to_static(db, base, s.lhs) : db;
      return true;
    }
  }

  // 2D Matrix / ND array single-element write
  if ((base.kind == ViewKind::Matrix ||
       (base.kind == ViewKind::Array && rank >= 2)) &&
      s.lhs_idx.size() == (size_t)rank && rhs.scalar()) {
    bool all_single = true;
    for (const Expr& ix : s.lhs_idx)
      if (ix.kind != Expr::IndexSingle) all_single = false;
    if (all_single) {
      vector<ValueId> i0s;
      i0s.reserve(s.lhs_idx.size());
      for (size_t k = 0; k < s.lhs_idx.size(); ++k) {
        const Val iv = expr(s.lhs_idx[k].args[0]);
        if (!is_int_scalar(iv)) refuse("index must be an integer");
        const ValueId c =
            check_idx_1_to(b_, materialize(iv), b_.dyn_dim(db.v, (uint32_t)k),
                           "container[uni] assign");
        i0s.push_back(i32_sub1(b_, c));
      }
      ValueId rv = materialize(rhs);
      if (base.is_int && m_.type(rv).elem != Elem::I32) rv = to_i32(b_, rv);
      if (!base.is_int && m_.type(rv).elem != Elem::F64) rv = to_f64(b_, rv);
      db.v = b_.dyn_store(db.v, i0s, rv);
      target->val = was_static ? dyn_narrow_to_static(db, base, s.lhs) : db;
      return true;
    }
  }

  if (base.is_dyn())
    refuse_cat("unsupported indexed assignment on dynamic container ", s.lhs);
  return false;
}

optional<Val> Lowerer::try_dyn_shape_query(const Expr&, const BuiltinSpec& q,
                                           const Val& v) {
  if (!v.is_dyn()) return nullopt;
  switch (q.shape_query) {
    case BuiltinShapeQueryKind::Rows:
      if (v.kind == ViewKind::RowVector) return known_scalar(1, true);
      return make_val(b_.dyn_dim(v.v, 0), true);
    case BuiltinShapeQueryKind::Cols:
      if (v.kind == ViewKind::Vector) return known_scalar(1, true);
      return make_val(
          v.kind == ViewKind::Matrix ? b_.dyn_dim(v.v, 1) : b_.dyn_dim(v.v, 0),
          true);
    case BuiltinShapeQueryKind::Size:
      if (v.kind == ViewKind::Array) return make_val(b_.dyn_dim(v.v, 0), true);
      return make_val(dyn_len(v), true);
    case BuiltinShapeQueryKind::NumElements:
      return make_val(dyn_len(v), true);
    case BuiltinShapeQueryKind::Dims: {
      vector<ValueId> fds;
      if (v.kind == ViewKind::Matrix) {
        fds = {to_f64(b_, b_.dyn_dim(v.v, 0)), to_f64(b_, b_.dyn_dim(v.v, 1))};
      } else if (v.kind == ViewKind::Vector) {
        fds = {to_f64(b_, b_.dyn_dim(v.v, 0)), b_.constant(1.0)};
      } else if (v.kind == ViewKind::RowVector) {
        fds = {b_.constant(1.0), to_f64(b_, b_.dyn_dim(v.v, 0))};
      } else {
        for (uint32_t k = 0; k < v.dyn_rank(); ++k)
          fds.push_back(to_f64(b_, b_.dyn_dim(v.v, k)));
      }
      Val out;
      out.kind = ViewKind::Array;
      out.leaf = ViewKind::Flat;
      out.is_int = true;
      out.set_cap_len((int64_t)fds.size());
      out.set_cap_dims({out.cap_len()});
      out.v =
          fds.size() == 1 ? b_.broadcast(fds[0], Type::vec(1)) : b_.concat(fds);
      return out;
    }
    default:
      refuse("unsupported shape query on dynamic container");
  }
}

optional<Val> Lowerer::try_dyn_reduction(const Expr& e,
                                         bool include_1d_slices) {
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty()) return nullopt;
  const string& nm = e.name;
  const ReductionKind kind = classify_reduction(nm);
  const bool r1 = is_unary_reduction(kind);
  const bool r2 = is_binary_reduction(kind);
  if (!r1 && !r2) return nullopt;
  if (e.args.size() != (r2 ? 2u : 1u)) return nullopt;
  if (r1 && include_1d_slices && is_fixed_width_affine_slice_pure(e.args[0]))
    return nullopt;
  if (include_1d_slices && should_prefer_unroll(UnrollSite::RangedReduction))
    return nullopt;
  if (!any_arg_may_contain_dyn(e, include_1d_slices)) return nullopt;

  bool any_dyn = false;
  vector<Val> args = eval_args_checked_dyn(e, &any_dyn);
  if (!any_dyn) return fallthrough_with_pre_eval(e, std::move(args));
  const Val& a = args[0];
  const bool integer = mir::is_unsized(e, UnsizedLeaf::Int);

  // Fast path: whitelisted native F64 CallKernels on dynamic buffers!
  if (!integer && !a.is_int && (!r2 || !args[1].is_int)) {
    uint16_t k_op = 0;
    uint8_t variant = 0;
    if (r1 && a.is_dyn()) {
      if (kind == ReductionKind::Sum)
        k_op = OP_SUM_VEC;
      else if (kind == ReductionKind::Prod)
        k_op = OP_PROD_VEC;
      else if (kind == ReductionKind::LogSumExp)
        k_op = OP_LOG_SUM_EXP;
      else if (kind == ReductionKind::Mean)
        k_op = OP_MEAN;
      else if (kind == ReductionKind::Sd)
        k_op = OP_SD;
      else if (kind == ReductionKind::Variance)
        k_op = OP_VARIANCE;
      else if (kind == ReductionKind::DotSelf) {
        k_op = OP_DOT;
        variant = 1;
      }
    } else if (r2 && nm == "dot_product") {
      k_op = OP_DOT;
      variant = 0;
    }
    if (k_op != 0 && (!r2 || (a.is_dyn() || args[1].is_dyn()))) {
      vector<ValueId> ins;
      vector<int64_t> lens;
      for (const Val& av : args) {
        const Val dv =
            av.is_dyn() ? av : to_dyn(av, natural_dyn_rank(av), Elem::F64);
        ins.push_back(dv.v);
        lens.push_back(1);
      }
      if (r2) check_dyn_shape_eq(args[0], args[1], nm + ": sizes must match");
      KernelSite site;
      if (bind_kernel_site(k_op, variant, lens, 1, {}, nullptr, &site)) {
        site.adjoint_mask = (uint8_t)((autodiff(e.args[0]) ? 1u : 0u) |
                                      ((r2 && autodiff(e.args[1])) ? 2u : 0u));
        const uint32_t sid = b_.add_site(std::move(site));
        return make_val(b_.call_kernel(sid, ins, {Type::scalar(Elem::F64)})[0]);
      }
    }
  }

  // General fallback: rolled loop with DynLoad (supports I32, min, max, ND).
  const auto load_flat = [&](const Val& v, ValueId k) -> ValueId {
    ValueId elem;
    if (v.is_dyn()) {
      const uint8_t rk = v.dyn_rank();
      if (rk == 1) {
        elem = b_.dyn_load(v.v, {k});
      } else if (rk == 2) {
        const ValueId rr = b_.dyn_dim(v.v, 0);
        elem = b_.dyn_load(v.v, {b_.binary(BinaryOp::IMod, k, rr),
                                 b_.binary(BinaryOp::IDiv, k, rr)});
      } else {
        refuse("dynamic reduction unsupported for rank > 2");
      }
    } else {
      elem = b_.extract(materialize(v), {k});
    }
    if (m_.type(elem).elem == Elem::I32 && !integer) return to_f64(b_, elem);
    if (m_.type(elem).elem == Elem::F64 && integer) return to_i32(b_, elem);
    return elem;
  };
  ValueId n_val = active_len(a);
  if (r2) {
    const ValueId nb = active_len(args[1]);
    n_val = reject_if_args_pass(
        b_, b_.cmp(CmpOp::Ne, n_val, nb), n_val, MessageError::InvalidArgument,
        {nm + ": size ", " and ", " must match"}, {n_val, nb}, true);
  }
  const ValueId zero_i = c0();
  const ValueId nm1 = i32_sub1(b_, n_val);
  const ValueId is_nonempty = b_.cmp(CmpOp::Gt, n_val, zero_i);
  Val out;
  out.is_int = integer;
  out.v = emit_reduction_loop(
      b_, kind, integer, !integer && !autodiff(e.args[0]), nm, n_val, zero_i,
      nm1, is_nonempty,
      [&](size_t idx, ValueId k) { return load_flat(args[idx], k); });
  return out;
}

optional<Val> Lowerer::try_dyn_linalg(const Expr& e) {
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty()) return nullopt;
  const string& nm = e.name;
  const size_t arity = e.args.size();
  enum class DL {
    None,
    Chol,
    Tri,
    Spd,
    InvSpd,
    LogDet,
    Det,
    Qf,
    QfSym,
    MnChol,
    Mn,
    MatMul
  };
  DL kind = DL::None;
  if (nm == "cholesky_decompose" && arity == 1)
    kind = DL::Chol;
  else if (nm == "mdivide_left_tri_low" && arity == 2)
    kind = DL::Tri;
  else if (nm == "mdivide_left_spd" && arity == 2)
    kind = DL::Spd;
  else if (nm == "inverse_spd" && arity == 1)
    kind = DL::InvSpd;
  else if (nm == "log_determinant_spd" && arity == 1)
    kind = DL::LogDet;
  else if (nm == "determinant" && arity == 1)
    kind = DL::Det;
  else if (nm == "quad_form" && arity == 2)
    kind = DL::Qf;
  else if (nm == "quad_form_sym" && arity == 2)
    kind = DL::QfSym;
  else if ((nm == "multi_normal_cholesky_lpdf" ||
            nm == "multi_normal_cholesky_log") &&
           arity == 3)
    kind = DL::MnChol;
  else if ((nm == "multi_normal_lpdf" || nm == "multi_normal_log") &&
           arity == 3)
    kind = DL::Mn;
  else if ((nm == "multiply" || nm == "Times__") && arity == 2 &&
           !mir::language_scalar(e.args[0]) && !mir::language_scalar(e.args[1]))
    kind = DL::MatMul;
  if (kind == DL::None) return nullopt;
  if (should_prefer_unroll(UnrollSite::BoundedLinalg) &&
      !any_arg_may_contain_dyn(e, false))
    return nullopt;
  if (!any_arg_may_contain_dyn(e, true)) return nullopt;

  bool any_dyn = false;
  vector<Val> args = eval_args_checked_dyn(e, &any_dyn);
  if (!any_dyn) return fallthrough_with_pre_eval(e, std::move(args));
  for (Val& v : args) v = to_real(v);
  vector<bool> ad;
  for (const Expr& a : e.args) ad.push_back(autodiff(a));

  if (kind == DL::Chol) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    KernelSite site;
    if (!bind_kernel_site(OP_CHOLESKY, 0, {1}, 1, {1}, nullptr, &site))
      refuse("cholesky_decompose kernel unavailable");
    site.adjoint_mask = ad_mask_of(ad);
    const uint32_t sid = b_.add_site(std::move(site));
    return make_dyn_val(
        b_.call_kernel(sid, {A.v}, {Type::dyn_mat(Elem::F64)})[0],
        ViewKind::Matrix, ViewKind::Flat, 2, false);
  }
  if (kind == DL::Tri) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const bool b_vec = args[1].kind != ViewKind::Matrix;
    const Val B = to_dyn(args[1], b_vec ? 1 : 2, Elem::F64);
    KernelSite site;
    if (!bind_kernel_site(OP_MDIVIDE_LEFT_TRI_LOW, 0, {1, 1}, 1, {1, 1},
                          nullptr, &site))
      refuse("mdivide_left_tri_low kernel unavailable");
    site.adjoint_mask = ad_mask_of(ad);
    const uint32_t sid = b_.add_site(std::move(site));
    const Type ot = b_vec ? Type::dyn_vec(Elem::F64) : Type::dyn_mat(Elem::F64);
    return make_dyn_val(b_.call_kernel(sid, {A.v, B.v}, {ot})[0],
                        b_vec ? ViewKind::Vector : ViewKind::Matrix,
                        ViewKind::Flat, b_vec ? 1 : 2, false);
  }
  if (kind == DL::Qf || kind == DL::QfSym) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const bool b_vec = args[1].kind != ViewKind::Matrix;
    const Val B = to_dyn(args[1], b_vec ? 1 : 2, Elem::F64);
    const uint8_t var = b_vec ? 1 : 0;
    KernelSite site;
    const uint16_t op = kind == DL::Qf ? OP_QUAD_FORM : OP_QUAD_FORM_SYM;
    if (!bind_kernel_site(op, var, {1, 1}, 1, {1, 1}, nullptr, &site))
      refuse_cat(nm, " kernel unavailable");
    site.adjoint_mask = ad_mask_of(ad);
    const uint32_t sid = b_.add_site(std::move(site));
    if (b_vec)
      return make_val(
          b_.call_kernel(sid, {A.v, B.v}, {Type::scalar(Elem::F64)})[0]);
    return make_dyn_val(
        b_.call_kernel(sid, {A.v, B.v}, {Type::dyn_mat(Elem::F64)})[0],
        ViewKind::Matrix, ViewKind::Flat, 2, false);
  }
  // Helpers for SPD / determinant decompositions composed on whitelisted kDyn
  // ops.
  const auto emit_chol = [&](const Val& A, uint8_t mask) -> Val {
    KernelSite site;
    if (!bind_kernel_site(OP_CHOLESKY, 0, {1}, 1, {1}, nullptr, &site))
      refuse("cholesky_decompose kernel unavailable");
    site.adjoint_mask = mask;
    const uint32_t sid = b_.add_site(std::move(site));
    return make_dyn_val(
        b_.call_kernel(sid, {A.v}, {Type::dyn_mat(Elem::F64)})[0],
        ViewKind::Matrix, ViewKind::Flat, 2, false);
  };
  const auto emit_tri_low = [&](const Val& L, const Val& B, bool b_vec,
                                uint8_t mask) -> Val {
    KernelSite site;
    if (!bind_kernel_site(OP_MDIVIDE_LEFT_TRI_LOW, 0, {1, 1}, 1, {1, 1},
                          nullptr, &site))
      refuse("mdivide_left_tri_low kernel unavailable");
    site.adjoint_mask = mask;
    const uint32_t sid = b_.add_site(std::move(site));
    const Type ot = b_vec ? Type::dyn_vec(Elem::F64) : Type::dyn_mat(Elem::F64);
    return make_dyn_val(b_.call_kernel(sid, {L.v, B.v}, {ot})[0],
                        b_vec ? ViewKind::Vector : ViewKind::Matrix,
                        ViewKind::Flat, b_vec ? 1 : 2, false);
  };
  if (kind == DL::Spd) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const bool b_vec = args[1].kind != ViewKind::Matrix;
    const Val B = to_dyn(args[1], b_vec ? 1 : 2, Elem::F64);
    const ValueId n = b_.dyn_dim(A.v, 0);
    const ValueId m = b_vec ? c1() : b_.dyn_dim(B.v, 1);
    const Val L = emit_chol(A, ad[0] ? 1 : 0);
    const Val Z = emit_tri_low(L, B, b_vec, ad_mask_of(ad));
    // Backward substitution solving L^T * X = Z for each column j in [0..m).
    Val X = b_vec ? dyn_alloc_val(ViewKind::Vector, ViewKind::Flat, {n}, false,
                                  DynInitKind::Zero)
                  : dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, m},
                                  false, DynInitKind::Zero);
    const ValueId nm1 = i32_sub1(b_, n);
    X.v = bounded_1d_loop(b_, X.v, m, [&](ValueId j, ValueId x_col) {
      return bounded_1d_loop(b_, x_col, n, [&](ValueId step, ValueId cur) {
        const ValueId i = b_.binary(BinaryOp::ISub, nm1, step);
        const ValueId rhs_ij =
            b_vec ? b_.dyn_load(Z.v, {i}) : b_.dyn_load(Z.v, {i, j});
        const ValueId sum = bounded_1d_loop(
            b_, b_.constant(0.0), step, [&](ValueId s_idx, ValueId acc) {
              const ValueId k = i32_add(b_, i32_add(b_, i, c1()), s_idx);
              const ValueId xv =
                  b_vec ? b_.dyn_load(cur, {k}) : b_.dyn_load(cur, {k, j});
              return b_.binary(
                  BinaryOp::Add, acc,
                  b_.binary(BinaryOp::Mul, b_.dyn_load(L.v, {k, i}), xv));
            });
        const ValueId val =
            b_.binary(BinaryOp::Div, b_.binary(BinaryOp::Sub, rhs_ij, sum),
                      b_.dyn_load(L.v, {i, i}));
        return b_vec ? b_.dyn_store(cur, {i}, val)
                     : b_.dyn_store(cur, {i, j}, val);
      });
    });
    return X;
  }
  if (kind == DL::InvSpd) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const ValueId n = b_.dyn_dim(A.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(A.v, 1)),
                   MessageError::InvalidArgument,
                   {"inverse_spd: matrix must be square"});
    const Val L = emit_chol(A, ad[0] ? 1 : 0);
    Val I = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, n}, false,
                          DynInitKind::Zero);
    I.v = bounded_1d_loop(b_, I.v, n, [&](ValueId i, ValueId cur) {
      return b_.dyn_store(cur, {i, i}, b_.constant(1.0));
    });
    const Val Linv = emit_tri_low(L, I, false, ad[0] ? 1 : 0);
    // Return Linv^T * Linv.
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, n}, false,
                            DynInitKind::Zero);
    out.v = bounded_mat_2d_loop(
        b_, out.v, n, n, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId s = bounded_1d_loop(
              b_, b_.constant(0.0), n, [&](ValueId k, ValueId sum) {
                return b_.binary(
                    BinaryOp::Add, sum,
                    b_.binary(BinaryOp::Mul, b_.dyn_load(Linv.v, {k, i}),
                              b_.dyn_load(Linv.v, {k, j})));
              });
          return b_.dyn_store(acc, {i, j}, s);
        });
    return out;
  }
  if (kind == DL::LogDet) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const ValueId n = b_.dyn_dim(A.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(A.v, 1)),
                   MessageError::InvalidArgument,
                   {"log_determinant_spd: matrix must be square"});
    const Val L = emit_chol(A, ad[0] ? 1 : 0);
    const ValueId s =
        bounded_1d_loop(b_, b_.constant(0.0), n, [&](ValueId i, ValueId sum) {
          return b_.binary(BinaryOp::Add, sum,
                           b_.unary(UnaryOp::Log, b_.dyn_load(L.v, {i, i})));
        });
    return make_val(b_.binary(BinaryOp::Mul, b_.constant(2.0), s));
  }
  if (kind == DL::Det) {
    // Gaussian elimination with partial pivoting on a copied dynamic matrix.
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const ValueId n = b_.dyn_dim(A.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(A.v, 1)),
                   MessageError::InvalidArgument,
                   {"determinant: matrix must be square"});
    Val U = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, n}, false,
                          DynInitKind::Zero);
    U.v = bounded_mat_2d_loop(
        b_, U.v, n, n, [&](ValueId i, ValueId j, ValueId acc) {
          return b_.dyn_store(acc, {i, j}, b_.dyn_load(A.v, {i, j}));
        });
    const ValueId init_det = b_.constant(1.0);
    const auto lu = if_two(
        b_, b_.cmp(CmpOp::Gt, n, c0()),
        [&]() -> pair<ValueId, ValueId> {
          const auto res = b_.for_loop(
              c0(), i32_sub1(b_, n), {U.v, init_det},
              [&](ValueId k, const vector<ValueId>& st) -> vector<ValueId> {
                const ValueId cur_u = st[0], cur_det = st[1];
                // Find pivot row p in [k, n) with maximum |U[r, k]|.
                const ValueId rem = b_.binary(BinaryOp::ISub, n, k);
                const auto piv = b_.for_loop(
                    c0(), i32_sub1(b_, rem),
                    {k, b_.unary(UnaryOp::Fabs, b_.dyn_load(cur_u, {k, k}))},
                    [&](ValueId off,
                        const vector<ValueId>& ps) -> vector<ValueId> {
                      const ValueId r = i32_add(b_, k, off);
                      const ValueId av =
                          b_.unary(UnaryOp::Fabs, b_.dyn_load(cur_u, {r, k}));
                      const ValueId better = b_.cmp(CmpOp::Gt, av, ps[1]);
                      return {b_.select(better, r, ps[0]),
                              b_.select(better, av, ps[1])};
                    });
                const ValueId p = piv[0];
                const ValueId need_swap = b_.cmp(CmpOp::Ne, p, k);
                const auto sw = if_two(
                    b_, need_swap,
                    [&]() -> pair<ValueId, ValueId> {
                      ValueId su = bounded_1d_loop(
                          b_, cur_u, n, [&](ValueId j, ValueId acc) {
                            const ValueId vk = b_.dyn_load(acc, {k, j});
                            const ValueId vp = b_.dyn_load(acc, {p, j});
                            acc = b_.dyn_store(acc, {k, j}, vp);
                            return b_.dyn_store(acc, {p, j}, vk);
                          });
                      return {su, b_.unary(UnaryOp::Neg, cur_det)};
                    },
                    [&]() -> pair<ValueId, ValueId> {
                      return {cur_u, cur_det};
                    });
                const ValueId diag = b_.dyn_load(sw.first, {k, k});
                const ValueId next_det =
                    b_.binary(BinaryOp::Mul, sw.second, diag);
                const ValueId is_zero =
                    b_.cmp(CmpOp::Eq, diag, b_.constant(0.0));
                const ValueId next_u = if_one(
                    b_, is_zero, [&] { return sw.first; },
                    [&] {
                      const ValueId tail =
                          b_.binary(BinaryOp::ISub, i32_sub1(b_, n), k);
                      return bounded_1d_loop(
                          b_, sw.first, tail, [&](ValueId off, ValueId acc) {
                            const ValueId r =
                                i32_add(b_, i32_add(b_, k, c1()), off);
                            const ValueId fac = b_.binary(
                                BinaryOp::Div, b_.dyn_load(acc, {r, k}), diag);
                            return bounded_1d_loop(
                                b_, acc, tail, [&](ValueId coff, ValueId a2) {
                                  const ValueId c =
                                      i32_add(b_, i32_add(b_, k, c1()), coff);
                                  const ValueId nv = b_.binary(
                                      BinaryOp::Sub, b_.dyn_load(a2, {r, c}),
                                      b_.binary(BinaryOp::Mul, fac,
                                                b_.dyn_load(a2, {k, c})));
                                  return b_.dyn_store(a2, {r, c}, nv);
                                });
                          });
                    });
                return {next_u, next_det};
              });
          return {res[0], res[1]};
        },
        [&]() -> pair<ValueId, ValueId> { return {U.v, init_det}; });
    return make_val(lu.second);
  }
  if (kind == DL::Mn) {
    const Val y = to_dyn(args[0], 1, Elem::F64);
    const Val mu = to_dyn(args[1], 1, Elem::F64);
    const Val S = to_dyn(args[2], 2, Elem::F64);
    const ValueId n = b_.dyn_dim(y.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Eq, n, c0()),
                   MessageError::InvalidArgument,
                   {nm + ": size must be positive"});
    const Val L = emit_chol(S, ad[2] ? 1 : 0);
    const uint8_t active = ad_mask_of(ad);
    const uint8_t variant = DensityMode{active, false, propto_active(e)}.byte();
    KernelSite site;
    if (!bind_kernel_site(OP_MULTI_NORMAL_CHOL_LPDF, variant, {1, 1, 1}, 1,
                          {1, 1, 1, 0}, nullptr, &site))
      refuse("multi_normal_cholesky_lpdf kernel unavailable");
    site.adjoint_mask = active;
    const uint32_t sid = b_.add_site(std::move(site));
    return make_val(
        b_.call_kernel(sid, {y.v, mu.v, L.v}, {Type::scalar(Elem::F64)})[0]);
  }
  if (kind == DL::MnChol) {
    const Val y = to_dyn(args[0], 1, Elem::F64);
    const Val mu = to_dyn(args[1], 1, Elem::F64);
    const Val L = to_dyn(args[2], 2, Elem::F64);
    const uint8_t active = ad_mask_of(ad);
    const uint8_t variant = DensityMode{active, false, propto_active(e)}.byte();
    KernelSite site;
    if (!bind_kernel_site(OP_MULTI_NORMAL_CHOL_LPDF, variant, {1, 1, 1}, 1,
                          {1, 1, 1, 0}, nullptr, &site))
      refuse("multi_normal_cholesky_lpdf kernel unavailable");
    site.adjoint_mask = active;
    const uint32_t sid = b_.add_site(std::move(site));
    return make_val(
        b_.call_kernel(sid, {y.v, mu.v, L.v}, {Type::scalar(Elem::F64)})[0]);
  }
  // DL::MatMul: rolled exact matrix/vector multiply on dynamic buffers.
  const Val& A = args[0];
  const Val& B = args[1];
  const bool a_mat = A.kind == ViewKind::Matrix;
  const bool b_mat = B.kind == ViewKind::Matrix;
  const bool outer =
      A.kind == ViewKind::Vector && B.kind == ViewKind::RowVector;
  const Val dA = to_dyn(A, a_mat ? 2 : 1, Elem::F64);
  const Val dB = to_dyn(B, b_mat ? 2 : 1, Elem::F64);
  const ValueId ra =
      a_mat ? b_.dyn_dim(dA.v, 0) : (outer ? b_.dyn_dim(dA.v, 0) : c1());
  const ValueId ka =
      a_mat ? b_.dyn_dim(dA.v, 1) : (outer ? c1() : b_.dyn_dim(dA.v, 0));
  const ValueId kb =
      b_mat ? b_.dyn_dim(dB.v, 0) : (outer ? c1() : b_.dyn_dim(dB.v, 0));
  const ValueId cb =
      b_mat ? b_.dyn_dim(dB.v, 1) : (outer ? b_.dyn_dim(dB.v, 0) : c1());
  if (!outer)
    reject_if_args(b_, b_.cmp(CmpOp::Ne, ka, kb), MessageError::InvalidArgument,
                   {nm + ": inner dimensions must match"});
  const auto read_a = [&](ValueId i, ValueId k) {
    return a_mat ? b_.dyn_load(dA.v, {i, k})
                 : b_.dyn_load(dA.v, {outer ? i : k});
  };
  const auto read_b = [&](ValueId k, ValueId j) {
    return b_mat ? b_.dyn_load(dB.v, {k, j})
                 : b_.dyn_load(dB.v, {outer ? j : k});
  };
  if (a_mat || outer) {
    if (b_mat || outer) {
      Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {ra, cb}, false,
                              DynInitKind::Zero);
      out.v = bounded_mat_2d_loop(
          b_, out.v, ra, cb, [&](ValueId i, ValueId j, ValueId acc) {
            const ValueId s = bounded_1d_loop(
                b_, b_.constant(0.0), ka, [&](ValueId k, ValueId sum) {
                  return b_.binary(
                      BinaryOp::Add, sum,
                      b_.binary(BinaryOp::Mul, read_a(i, k), read_b(k, j)));
                });
            return b_.dyn_store(acc, {i, j}, s);
          });
      return out;
    }
    Val out = dyn_alloc_val(ViewKind::Vector, ViewKind::Flat, {ra}, false,
                            DynInitKind::Zero);
    out.v = bounded_1d_loop(b_, out.v, ra, [&](ValueId i, ValueId acc) {
      const ValueId s = bounded_1d_loop(
          b_, b_.constant(0.0), ka, [&](ValueId k, ValueId sum) {
            return b_.binary(
                BinaryOp::Add, sum,
                b_.binary(BinaryOp::Mul, read_a(i, k), read_b(k, c0())));
          });
      return b_.dyn_store(acc, {i}, s);
    });
    return out;
  }
  if (b_mat) {
    Val out = dyn_alloc_val(ViewKind::RowVector, ViewKind::Flat, {cb}, false,
                            DynInitKind::Zero);
    out.v = bounded_1d_loop(b_, out.v, cb, [&](ValueId j, ValueId acc) {
      const ValueId s = bounded_1d_loop(
          b_, b_.constant(0.0), ka, [&](ValueId k, ValueId sum) {
            return b_.binary(
                BinaryOp::Add, sum,
                b_.binary(BinaryOp::Mul, read_a(c0(), k), read_b(k, j)));
          });
      return b_.dyn_store(acc, {j}, s);
    });
    return out;
  }
  // row_vector * vector -> scalar dot product
  const ValueId s =
      bounded_1d_loop(b_, b_.constant(0.0), ka, [&](ValueId k, ValueId sum) {
        return b_.binary(
            BinaryOp::Add, sum,
            b_.binary(BinaryOp::Mul, read_a(c0(), k), read_b(k, c0())));
      });
  return make_val(s);
}

optional<Val> Lowerer::try_dyn_elementwise(const Expr& e) {
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty() || e.args.size() > 3)
    return nullopt;
  if (!is_elementwise_slice_funapp(e)) return nullopt;
  if (should_prefer_unroll(UnrollSite::BoundedSlice) &&
      !any_arg_may_contain_dyn(e, false))
    return nullopt;
  if (!any_arg_may_contain_dyn(e, true)) return nullopt;

  bool any_dyn = false;
  vector<Val> args = eval_args_checked_dyn(e, &any_dyn);
  if (!any_dyn) return fallthrough_with_pre_eval(e, std::move(args));
  size_t shape_idx = 0;
  for (size_t k = 0; k < args.size(); ++k)
    if (args[k].is_dyn()) shape_idx = k;
  const Val& shape = args[shape_idx];
  const bool out_int = e.unsized.leaf == UnsizedLeaf::Int;
  for (size_t k = 0; k < args.size(); ++k) {
    if (!args[k].scalar())
      check_dyn_shape_eq(args[k], shape,
                         e.name + ": dynamic operands differ in size");
    if (!args[k].is_int) args[k] = to_real(args[k]);
    if (!args[k].scalar() && !args[k].is_dyn())
      args[k] = to_dyn(args[k], natural_dyn_rank(args[k]),
                       args[k].is_int ? Elem::I32 : Elem::F64);
  }
  const uint8_t rk = shape.dyn_rank();
  vector<ValueId> dims;
  dims.reserve(rk);
  for (uint32_t d = 0; d < rk; ++d) dims.push_back(b_.dyn_dim(shape.v, d));
  Val out =
      dyn_alloc_val(shape.kind, shape.leaf, dims, out_int, DynInitKind::Zero,
                    ValueId{}, shape.cap_dims().size());

  const auto emit_scalar_op = [&](const vector<Val>& s_args) -> ValueId {
    TempBindingGuard guard(*this);
    vector<Expr> call_args;
    call_args.reserve(s_args.size());
    for (size_t k = 0; k < s_args.size(); ++k) {
      const string tnm =
          "__d_" + to_string(k) + "_" + to_string((uintptr_t)this & 0xFFFFu);
      const bool ad = autodiff(e.args[k]);
      guard.bind(tnm, Binding{s_args[k], ad}, ad);
      call_args.push_back(make_temp_var_expr(tnm, s_args[k].is_int, false, ad));
    }
    Val r = call(make_scalar_call_expr(e, std::move(call_args), false));
    ValueId rv = materialize(out_int ? r : to_real(r));
    if (out_int && m_.type(rv).elem != Elem::I32) rv = to_i32(b_, rv);
    if (!out_int && m_.type(rv).elem != Elem::F64) rv = to_f64(b_, rv);
    return rv;
  };
  const auto load_arg = [&](const Val& v, const vector<ValueId>& idx) -> Val {
    if (v.scalar()) return v;
    if (v.is_dyn()) {
      Val sv;
      sv.is_int = v.is_int;
      sv.v = b_.dyn_load(v.v, idx);
      return sv;
    }
    const ValueId off =
        idx.size() == 1
            ? idx[0]
            : mat_offset_2d(b_, idx[0], idx[1], i32_k(b_, v.static_rows()));
    Val sv;
    sv.is_int = v.is_int;
    ValueId e0 = b_.extract(materialize(v), {off});
    sv.v = v.is_int ? to_i32(b_, e0) : e0;
    return sv;
  };
  if (rk == 1) {
    out.v = bounded_1d_loop(b_, out.v, dims[0], [&](ValueId i, ValueId acc) {
      vector<Val> sa;
      sa.reserve(args.size());
      for (const Val& a : args) sa.push_back(load_arg(a, {i}));
      return b_.dyn_store(acc, {i}, emit_scalar_op(sa));
    });
    return out;
  }
  if (rk == 2) {
    out.v = bounded_mat_2d_loop(
        b_, out.v, dims[0], dims[1], [&](ValueId i, ValueId j, ValueId acc) {
          vector<Val> sa;
          sa.reserve(args.size());
          for (const Val& a : args) sa.push_back(load_arg(a, {i, j}));
          return b_.dyn_store(acc, {i, j}, emit_scalar_op(sa));
        });
    return out;
  }
  refuse("dynamic elementwise op unsupported for rank > 2");
}

optional<Val> Lowerer::try_dyn_density(const Expr& e, const DensitySpec* spec,
                                       const vector<Val>& evaluated) {
  const string& dnm = e.name;
  const bool propto = propto_active(e);
  // Dynamic dirichlet_lpdf/lupdf/log(theta | alpha)
  if ((dnm == "dirichlet_lpdf" || dnm == "dirichlet_lupdf" ||
       dnm == "dirichlet_log") &&
      evaluated.size() == 2) {
    const Val theta = to_dyn(to_real(evaluated[0]), 1, Elem::F64);
    const Val alpha = to_dyn(to_real(evaluated[1]), 1, Elem::F64);
    const ValueId n = b_.dyn_dim(theta.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(alpha.v, 0)),
                   MessageError::InvalidArgument,
                   {dnm + ": dimensions must match"});
    reject_if_args(b_, b_.cmp(CmpOp::Eq, n, c0()),
                   MessageError::InvalidArgument,
                   {dnm + ": size must be positive"});
    const bool inc_alpha = !propto || autodiff(e.args[1]);
    const bool inc_theta =
        !propto || autodiff(e.args[0]) || autodiff(e.args[1]);
    const ValueId sum_th =
        bounded_1d_loop(b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
          const ValueId tk = b_.dyn_load(theta.v, {k});
          reject_if_args(
              b_,
              b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Ge, tk, b_.constant(0.0))),
              MessageError::Domain,
              {dnm + ": theta element is ", ", but must be >= 0"}, {tk});
          return b_.binary(BinaryOp::Add, acc, tk);
        });
    const ValueId simplex_bad = b_.unary(
        UnaryOp::Not,
        b_.cmp(CmpOp::Le,
               b_.unary(UnaryOp::Fabs,
                        b_.binary(BinaryOp::Sub, sum_th, b_.constant(1.0))),
               b_.constant(1e-8)));
    reject_if_args(b_, simplex_bad, MessageError::Domain,
                   {dnm + ": theta is not a valid simplex"});
    const ValueId sum_a =
        bounded_1d_loop(b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
          const ValueId ak = b_.dyn_load(alpha.v, {k});
          const ValueId ak_bad = b_.binary(
              BinaryOp::Or,
              b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Gt, ak, b_.constant(0.0))),
              b_.cmp(CmpOp::Eq, ak, b_.constant(INFINITY)));
          reject_if_args(
              b_, ak_bad, MessageError::Domain,
              {dnm + ": alpha element is ", ", but must be positive finite"},
              {ak});
          return b_.binary(BinaryOp::Add, acc, ak);
        });
    ValueId lp = b_.constant(0.0);
    if (inc_alpha) {
      const ValueId sum_lg_a =
          bounded_1d_loop(b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
            return b_.binary(
                BinaryOp::Add, acc,
                b_.unary(UnaryOp::Lgamma, b_.dyn_load(alpha.v, {k})));
          });
      lp = b_.binary(
          BinaryOp::Add, lp,
          b_.binary(BinaryOp::Sub, b_.unary(UnaryOp::Lgamma, sum_a), sum_lg_a));
    }
    if (inc_theta) {
      const ValueId th_term =
          bounded_1d_loop(b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
            const ValueId tk = b_.dyn_load(theta.v, {k});
            const ValueId ak = b_.dyn_load(alpha.v, {k});
            return b_.binary(
                BinaryOp::Add, acc,
                b_.binary(BinaryOp::Mul,
                          b_.binary(BinaryOp::Sub, ak, b_.constant(1.0)),
                          b_.unary(UnaryOp::Log, tk)));
          });
      lp = b_.binary(BinaryOp::Add, lp, th_term);
    }
    return make_val(lp);
  }
  // Dynamic multi_student_t_lpdf/lupdf/log(y | nu, mu, Sigma)
  if ((dnm == "multi_student_t_lpdf" || dnm == "multi_student_t_lupdf" ||
       dnm == "multi_student_t_log") &&
      evaluated.size() == 4) {
    const Val y = to_dyn(to_real(evaluated[0]), 1, Elem::F64);
    const ValueId nu = materialize(to_real(evaluated[1]));
    const Val mu = to_dyn(to_real(evaluated[2]), 1, Elem::F64);
    const Val S = to_dyn(to_real(evaluated[3]), 2, Elem::F64);
    const ValueId n = b_.dyn_dim(y.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(mu.v, 0)),
                   MessageError::InvalidArgument,
                   {dnm + ": y and mu dimensions must match"});
    reject_if_args(
        b_,
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(S.v, 0)),
                  b_.cmp(CmpOp::Ne, n, b_.dyn_dim(S.v, 1))),
        MessageError::InvalidArgument,
        {dnm + ": Sigma dimensions must match y"});
    const ValueId nu_bad = b_.binary(
        BinaryOp::Or,
        b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Gt, nu, b_.constant(0.0))),
        b_.cmp(CmpOp::Eq, nu, b_.constant(INFINITY)));
    reject_if_args(b_, nu_bad, MessageError::Domain,
                   {dnm + ": nu is ", ", but must be positive finite"}, {nu});
    const bool inc_quad = !propto || autodiff(e.args[0]) ||
                          autodiff(e.args[1]) || autodiff(e.args[2]) ||
                          autodiff(e.args[3]);
    const ValueId lp = if_one(
        b_, b_.cmp(CmpOp::Eq, n, c0()), [&]() { return b_.constant(0.0); },
        [&]() {
          // diff = y - mu (with finite mu and non-NaN y checks per Stan Math)
          Val diff = dyn_alloc_val(ViewKind::Vector, ViewKind::Flat, {n}, false,
                                   DynInitKind::Zero);
          diff.v = bounded_1d_loop(b_, diff.v, n, [&](ValueId k, ValueId acc) {
            const ValueId yk = b_.dyn_load(y.v, {k});
            const ValueId mk = b_.dyn_load(mu.v, {k});
            const ValueId mu_bad = b_.unary(
                UnaryOp::Not, b_.cmp(CmpOp::Lt, b_.unary(UnaryOp::Fabs, mk),
                                     b_.constant(INFINITY)));
            reject_if_args(
                b_, mu_bad, MessageError::Domain,
                {dnm + ": Location parameter is ", ", but must be finite"},
                {mk});
            const ValueId y_bad =
                b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Eq, yk, yk));
            reject_if_args(
                b_, y_bad, MessageError::Domain,
                {dnm + ": Random variable is ", ", but must not be nan"}, {yk});
            return b_.dyn_store(acc, {k}, b_.binary(BinaryOp::Sub, yk, mk));
          });
          // L = cholesky_decompose(S)
          KernelSite chol_site;
          if (!bind_kernel_site(OP_CHOLESKY, 0, {1}, 1, {1}, nullptr,
                                &chol_site))
            refuse("cholesky_decompose kernel unavailable");
          chol_site.adjoint_mask = autodiff(e.args[3]) ? 1 : 0;
          const uint32_t csid = b_.add_site(std::move(chol_site));
          const ValueId L_v =
              b_.call_kernel(csid, {S.v}, {Type::dyn_mat(Elem::F64)})[0];
          // z = mdivide_left_tri_low(L, diff)
          KernelSite tri_site;
          if (!bind_kernel_site(OP_MDIVIDE_LEFT_TRI_LOW, 0, {1, 1}, 1, {1, 1},
                                nullptr, &tri_site))
            refuse("mdivide_left_tri_low kernel unavailable");
          tri_site.adjoint_mask =
              (uint8_t)((autodiff(e.args[3]) ? 1u : 0u) |
                        ((autodiff(e.args[0]) || autodiff(e.args[2])) ? 2u
                                                                      : 0u));
          const uint32_t tsid = b_.add_site(std::move(tri_site));
          const ValueId z_v = b_.call_kernel(tsid, {L_v, diff.v},
                                             {Type::dyn_vec(Elem::F64)})[0];
          // log_det_S = 2 * sum_i log(L[i, i])
          const ValueId log_det_half = bounded_1d_loop(
              b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
                return b_.binary(
                    BinaryOp::Add, acc,
                    b_.unary(UnaryOp::Log, b_.dyn_load(L_v, {k, k})));
              });
          const ValueId kf = to_f64(b_, n);
          const ValueId half = b_.constant(0.5);
          const ValueId half_nu = b_.binary(BinaryOp::Mul, half, nu);
          const ValueId half_nu_k =
              b_.binary(BinaryOp::Mul, half, b_.binary(BinaryOp::Add, nu, kf));
          ValueId lp_in = b_.constant(0.0);
          if (!propto || autodiff(e.args[1])) {
            lp_in = b_.binary(
                BinaryOp::Add, lp_in,
                b_.binary(BinaryOp::Sub, b_.unary(UnaryOp::Lgamma, half_nu_k),
                          b_.unary(UnaryOp::Lgamma, half_nu)));
            lp_in = b_.binary(
                BinaryOp::Sub, lp_in,
                b_.binary(BinaryOp::Mul, b_.binary(BinaryOp::Mul, half, kf),
                          b_.unary(UnaryOp::Log, nu)));
          }
          if (!propto) {
            lp_in = b_.binary(
                BinaryOp::Sub, lp_in,
                b_.binary(BinaryOp::Mul, b_.binary(BinaryOp::Mul, half, kf),
                          b_.constant(std::log(M_PI))));
          }
          if (!propto || autodiff(e.args[3]))
            lp_in = b_.binary(BinaryOp::Sub, lp_in, log_det_half);
          if (inc_quad) {
            const ValueId quad = bounded_1d_loop(
                b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
                  const ValueId zk = b_.dyn_load(z_v, {k});
                  return b_.binary(BinaryOp::Add, acc,
                                   b_.binary(BinaryOp::Mul, zk, zk));
                });
            lp_in = b_.binary(
                BinaryOp::Sub, lp_in,
                b_.binary(BinaryOp::Mul, half_nu_k,
                          b_.unary(UnaryOp::Log1p,
                                   b_.binary(BinaryOp::Div, quad, nu))));
          }
          return lp_in;
        });
    return make_val(lp);
  }
  if (!spec || !is_slice_loop_density(*spec, e)) return nullopt;
  ValueId rt_len;
  vector<bool> is_container(evaluated.size(), false);
  vector<bool> orig_ad(evaluated.size(), false);
  for (size_t j = 0; j < evaluated.size(); ++j) {
    orig_ad[j] = autodiff(e.args[j]);
    const Val& v = evaluated[j];
    if (v.scalar()) continue;
    if (!is_1d_container(v)) return nullopt;
    is_container[j] = true;
    const ValueId len = active_len(v);
    if (!rt_len.valid()) {
      rt_len = len;
    } else {
      reject_if_args(b_, b_.cmp(CmpOp::Ne, rt_len, len),
                     MessageError::InvalidArgument,
                     {e.name + ": dynamic container sizes do not match"});
    }
  }
  if (!rt_len.valid()) return nullopt;
  const auto run_with_temps = [&](const vector<Val>& lane_vals,
                                  const vector<bool>& as_empty) -> ValueId {
    TempBindingGuard guard(*this);
    vector<Expr> call_args;
    call_args.reserve(lane_vals.size());
    for (size_t j = 0; j < lane_vals.size(); ++j) {
      const string nm =
          "\x01"
          "dd_" +
          to_string(j);
      const bool ad = orig_ad[j];
      guard.bind(nm, Binding{lane_vals[j], ad}, ad);
      call_args.push_back(make_temp_var_expr(nm, is_density_int_arg(*spec, j),
                                             as_empty[j], ad));
    }
    return materialize(to_real(
        density(make_scalar_call_expr(e, std::move(call_args)), *spec)));
  };
  const auto load_lane = [&](size_t j, ValueId k) -> Val {
    const Val& v = evaluated[j];
    if (v.is_dyn()) {
      Val sv;
      sv.is_int = is_density_int_arg(*spec, j);
      ValueId el = b_.dyn_load(v.v, {k});
      if (sv.is_int && m_.type(el).elem != Elem::I32) el = to_i32(b_, el);
      if (!sv.is_int && m_.type(el).elem != Elem::F64) el = to_f64(b_, el);
      sv.v = el;
      return sv;
    }
    Val sv;
    sv.is_int = is_density_int_arg(*spec, j);
    ValueId el = b_.extract(materialize(v), {k});
    if (sv.is_int && m_.type(el).elem != Elem::I32) el = to_i32(b_, el);
    sv.v = el;
    return sv;
  };
  const ValueId is_nonempty = b_.cmp(CmpOp::Gt, rt_len, c0());
  const ValueId nm1 = i32_sub1(b_, rt_len);
  const ValueId total = emit_sum_loop_or_empty(
      b_, is_nonempty, c0(), nm1,
      [&](ValueId k) {
        vector<Val> lv;
        vector<bool> ae(evaluated.size(), false);
        lv.reserve(evaluated.size());
        for (size_t j = 0; j < evaluated.size(); ++j)
          lv.push_back(is_container[j] ? load_lane(j, k) : evaluated[j]);
        return run_with_temps(lv, ae);
      },
      [&] {
        vector<Val> lv;
        vector<bool> ae(evaluated.size(), false);
        lv.reserve(evaluated.size());
        for (size_t j = 0; j < evaluated.size(); ++j) {
          if (is_container[j]) {
            ae[j] = true;
            lv.push_back(make_empty_density_arg(is_density_int_arg(*spec, j)));
          } else {
            lv.push_back(evaluated[j]);
          }
        }
        return run_with_temps(lv, ae);
      });
  return make_val(total);
}

optional<Val> Lowerer::try_dyn_rep_append(const Expr& e,
                                          const BuiltinSpec& slice,
                                          const Val& a) {
  if (in_prepare_data_) return nullopt;
  const bool integer = e.unsized.leaf == UnsizedLeaf::Int;
  const auto is_rep = slice.slice == BuiltinSlice::RepVector ||
                      slice.slice == BuiltinSlice::RepRowVector ||
                      slice.slice == BuiltinSlice::RepMatrix ||
                      slice.slice == BuiltinSlice::RepArray;
  const bool append = builtin_slice_is_append(slice.slice);
  if (is_rep) {
    bool any_rt_ext = false;
    vector<Val> exts;
    for (size_t k = 1; k < e.args.size(); ++k) {
      Val ev = eval_extent_int(e.args[k]);
      if (!is_int_scalar(ev)) return nullopt;
      if (!ev.known) any_rt_ext = true;
      exts.push_back(ev);
    }
    if (!any_rt_ext && !a.is_dyn()) return nullopt;
    if (slice.slice == BuiltinSlice::RepVector ||
        slice.slice == BuiltinSlice::RepRowVector ||
        (slice.slice == BuiltinSlice::RepArray && e.args.size() == 2)) {
      if (!a.scalar()) return nullopt;
      const bool is_arr = slice.slice == BuiltinSlice::RepArray;
      const ViewKind kind = is_arr ? ViewKind::Array
                            : slice.slice == BuiltinSlice::RepVector
                                ? ViewKind::Vector
                                : ViewKind::RowVector;
      const bool out_int = is_arr && integer;
      return dyn_alloc_val(kind, ViewKind::Flat, {materialize(exts[0])},
                           out_int, DynInitKind::ScalarFill,
                           materialize(out_int ? a : to_real(a)),
                           is_arr ? 1 : 0);
    }
    if (slice.slice == BuiltinSlice::RepMatrix && e.args.size() == 3 &&
        a.scalar()) {
      return dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat,
                           {materialize(exts[0]), materialize(exts[1])}, false,
                           DynInitKind::ScalarFill, materialize(to_real(a)));
    }
    if (slice.slice == BuiltinSlice::RepMatrix && e.args.size() == 2 &&
        is_vec_or_row(a.kind)) {
      const bool by_rows = a.kind == ViewKind::RowVector;
      const Val da = to_dyn(a, 1, Elem::F64);
      const ValueId cnt =
          dyn_check_nonneg_dim(materialize(exts[0]), "rep_matrix");
      const ValueId rr = by_rows ? cnt : b_.dyn_dim(da.v, 0);
      const ValueId cc = by_rows ? b_.dyn_dim(da.v, 0) : cnt;
      Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {rr, cc}, false,
                              DynInitKind::Zero);
      out.v = bounded_mat_2d_loop(
          b_, out.v, rr, cc, [&](ValueId i, ValueId j, ValueId acc) {
            return b_.dyn_store(acc, {i, j},
                                b_.dyn_load(da.v, {by_rows ? j : i}));
          });
      return out;
    }
    return nullopt;
  }
  if (append) {
    if (!a.is_dyn() && !may_contain_dyn(e.args[1], true)) return nullopt;
    const Val b = expr(e.args[1]);
    if (!a.is_dyn() && !b.is_dyn()) return nullopt;
    const bool is_arr_app = slice.slice == BuiltinSlice::AppendArray;
    const bool by_row = slice.slice == BuiltinSlice::AppendRow;
    const bool out_int = is_arr_app && integer;
    const Elem elem = out_int ? Elem::I32 : Elem::F64;
    const auto elem_1d = [&](const Val& v, ValueId k) -> ValueId {
      if (v.scalar()) {
        ValueId sv = materialize(out_int ? v : to_real(v));
        return out_int && m_.type(sv).elem != Elem::I32 ? to_i32(b_, sv) : sv;
      }
      ValueId el =
          v.is_dyn() ? b_.dyn_load(v.v, {k}) : b_.extract(materialize(v), {k});
      if (out_int && m_.type(el).elem != Elem::I32) el = to_i32(b_, el);
      if (!out_int && m_.type(el).elem != Elem::F64) el = to_f64(b_, el);
      return el;
    };
    const bool both_1d_or_s =
        (a.scalar() || is_1d_container(a)) &&
        (b.scalar() || is_1d_container(b)) &&
        (is_arr_app ||
         (by_row ? (!a.scalar() && a.kind == ViewKind::Vector) ||
                       (!b.scalar() && b.kind == ViewKind::Vector)
                 : (!a.scalar() && a.kind == ViewKind::RowVector) ||
                       (!b.scalar() && b.kind == ViewKind::RowVector)));
    if (both_1d_or_s) {
      const ValueId na = a.scalar() ? c1() : active_len(a);
      const ValueId nb = b.scalar() ? c1() : active_len(b);
      const ViewKind ok = is_arr_app ? ViewKind::Array
                          : by_row   ? ViewKind::Vector
                                     : ViewKind::RowVector;
      Val out =
          dyn_alloc_val(ok, ViewKind::Flat, {i32_add(b_, na, nb)}, out_int,
                        DynInitKind::Zero, ValueId{}, is_arr_app ? 1 : 0);
      out.v = bounded_1d_loop(b_, out.v, na, [&](ValueId k, ValueId acc) {
        return b_.dyn_store(acc, {k}, elem_1d(a, k));
      });
      out.v = bounded_1d_loop(b_, out.v, nb, [&](ValueId k, ValueId acc) {
        return b_.dyn_store(acc, {i32_add(b_, na, k)}, elem_1d(b, k));
      });
      return out;
    }
    if (!is_arr_app) {
      const auto mat_rc = [&](const Val& v) -> pair<ValueId, ValueId> {
        if (v.kind == ViewKind::Matrix) return {active_rows(v), active_cols(v)};
        if (v.kind == ViewKind::RowVector) return {c1(), active_len(v)};
        if (v.scalar()) return {c1(), c1()};
        return {active_len(v), c1()};
      };
      const auto [ra, ca] = mat_rc(a);
      const auto [rb, cb] = mat_rc(b);
      if (by_row)
        reject_if_args(b_, b_.cmp(CmpOp::Ne, ca, cb),
                       MessageError::InvalidArgument,
                       {e.name + ": columns must match"});
      else
        reject_if_args(b_, b_.cmp(CmpOp::Ne, ra, rb),
                       MessageError::InvalidArgument,
                       {e.name + ": rows must match"});
      const ValueId rr = by_row ? i32_add(b_, ra, rb) : ra;
      const ValueId cc = by_row ? ca : i32_add(b_, ca, cb);
      const auto rd = [&](const Val& v, ValueId i, ValueId j) {
        if (v.scalar()) return materialize(to_real(v));
        const Val dv = to_dyn(v, v.kind == ViewKind::Matrix ? 2 : 1, elem);
        if (v.kind == ViewKind::Matrix) return b_.dyn_load(dv.v, {i, j});
        return b_.dyn_load(dv.v, {v.kind == ViewKind::RowVector ? j : i});
      };
      Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {rr, cc}, false,
                              DynInitKind::Zero);
      out.v = bounded_mat_2d_loop(
          b_, out.v, ra, ca, [&](ValueId i, ValueId j, ValueId acc) {
            return b_.dyn_store(acc, {i, j}, rd(a, i, j));
          });
      out.v = bounded_mat_2d_loop(
          b_, out.v, rb, cb, [&](ValueId i, ValueId j, ValueId acc) {
            return b_.dyn_store(acc,
                                {by_row ? i32_add(b_, ra, i) : i,
                                 by_row ? j : i32_add(b_, ca, j)},
                                rd(b, i, j));
          });
      return out;
    }
    return nullopt;
  }
  // Unary dynamic transforms: transpose, reverse, to_vector, to_row_vector,
  // to_array_1d, head, tail, segment.
  if (!a.is_dyn()) return nullopt;
  if (slice.slice == BuiltinSlice::Transpose) {
    if (is_vec_or_row(a.kind)) {
      Val out = a;
      out.kind =
          a.kind == ViewKind::Vector ? ViewKind::RowVector : ViewKind::Vector;
      return out;
    }
    if (a.kind == ViewKind::Matrix) {
      const ValueId rr = b_.dyn_dim(a.v, 0), cc = b_.dyn_dim(a.v, 1);
      Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {cc, rr},
                              a.is_int, DynInitKind::Zero);
      out.v = bounded_mat_2d_loop(
          b_, out.v, rr, cc, [&](ValueId i, ValueId j, ValueId acc) {
            return b_.dyn_store(acc, {j, i}, b_.dyn_load(a.v, {i, j}));
          });
      return out;
    }
  }
  if (e.name == "to_vector" || e.name == "to_row_vector" ||
      e.name == "to_array_1d") {
    const ViewKind ok = e.name == "to_vector"       ? ViewKind::Vector
                        : e.name == "to_row_vector" ? ViewKind::RowVector
                                                    : ViewKind::Array;
    if (a.dyn_rank() == 1) {
      Val out = a;
      out.kind = ok;
      out.set_cap_dims(ok == ViewKind::Array ? vector<int64_t>{0}
                                             : vector<int64_t>{});
      return out;
    }
    if (a.dyn_rank() == 2 && a.kind == ViewKind::Matrix) {
      const ValueId rr = b_.dyn_dim(a.v, 0), cc = b_.dyn_dim(a.v, 1);
      const ValueId tot = b_.binary(BinaryOp::IMul, rr, cc);
      Val out =
          dyn_alloc_val(ok, ViewKind::Flat, {tot}, integer, DynInitKind::Zero,
                        ValueId{}, ok == ViewKind::Array ? 1 : 0);
      out.v = bounded_mat_2d_loop(
          b_, out.v, rr, cc, [&](ValueId i, ValueId j, ValueId acc) {
            const ValueId off =
                i32_add(b_, b_.binary(BinaryOp::IMul, j, rr), i);
            return b_.dyn_store(acc, {off}, b_.dyn_load(a.v, {i, j}));
          });
      return out;
    }
  }
  if (e.name == "head" && e.args.size() == 2 && a.dyn_rank() == 1) {
    const ValueId n = materialize(eval_extent_int(e.args[1]));
    return make_dyn_val(
        b_.dyn_view(a.v, c0(), n, a.is_int ? Elem::I32 : Elem::F64), a.kind,
        ViewKind::Flat, 1, a.is_int, a.kind == ViewKind::Array ? 1 : 0);
  }
  if (e.name == "tail" && e.args.size() == 2 && a.dyn_rank() == 1) {
    const ValueId n = materialize(eval_extent_int(e.args[1]));
    const ValueId lo0 = b_.binary(BinaryOp::ISub, b_.dyn_dim(a.v, 0), n);
    return make_dyn_val(
        b_.dyn_view(a.v, lo0, n, a.is_int ? Elem::I32 : Elem::F64), a.kind,
        ViewKind::Flat, 1, a.is_int, a.kind == ViewKind::Array ? 1 : 0);
  }
  if (e.name == "segment" && e.args.size() == 3 && a.dyn_rank() == 1) {
    const ValueId pos = materialize(eval_extent_int(e.args[1]));
    const ValueId n = materialize(eval_extent_int(e.args[2]));
    const ValueId lo0 = i32_sub1(b_, pos);
    return make_dyn_val(
        b_.dyn_view(a.v, lo0, n, a.is_int ? Elem::I32 : Elem::F64), a.kind,
        ViewKind::Flat, 1, a.is_int, a.kind == ViewKind::Array ? 1 : 0);
  }
  refuse_cat(e.name, ": unsupported operation on dynamic container");
}

optional<Val> Lowerer::try_dyn_matrix_fn(const Expr& e) {
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty()) return nullopt;
  if (!any_arg_may_contain_dyn(e, true)) return nullopt;
  if (e.name == "quad_form_diag" && e.args.size() == 2) {
    bool any_dyn = false;
    vector<Val> args = eval_args_checked_dyn(e, &any_dyn);
    if (!any_dyn) return fallthrough_with_pre_eval(e, std::move(args));
    const Val M = to_dyn(to_real(args[0]), 2, Elem::F64);
    const Val v = to_dyn(to_real(args[1]), 1, Elem::F64);
    const ValueId n = b_.dyn_dim(v.v, 0);
    reject_if_args(
        b_,
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Ne, b_.dyn_dim(M.v, 0), n),
                  b_.cmp(CmpOp::Ne, b_.dyn_dim(M.v, 1), n)),
        MessageError::InvalidArgument,
        {"quad_form_diag: matrix and vector dimensions must match"});
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, n}, false,
                            DynInitKind::Zero);
    out.v = bounded_mat_2d_loop(
        b_, out.v, n, n, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId val =
              b_.binary(BinaryOp::Mul,
                        b_.binary(BinaryOp::Mul, b_.dyn_load(v.v, {i}),
                                  b_.dyn_load(M.v, {i, j})),
                        b_.dyn_load(v.v, {j}));
          return b_.dyn_store(acc, {i, j}, val);
        });
    return out;
  }
  return nullopt;
}

ValueId Lowerer::check_bounded_dim(ValueId d, int64_t cap, const char* label) {
  const ValueId bad = b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, d, c0()),
                                b_.cmp(CmpOp::Gt, d, i32_k(b_, cap)));
  return reject_if_args_pass(
      b_, bad, d, MessageError::Domain,
      {string(label) + " is ", ", but must be between 0 and " + to_string(cap)},
      {d}, true);
}

ValueId Lowerer::active_rows(const Val& v) {
  if (v.is_dyn()) return dyn_dim(v, 0);
  if (v.rt_rows().valid()) return v.rt_rows();
  return b_.constant_i32(
      (int32_t)(v.kind == ViewKind::Matrix ? v.cap_rows() : v.cap_len()));
}

ValueId Lowerer::active_cols(const Val& v) {
  if (v.is_dyn())
    return v.kind == ViewKind::Matrix && v.dyn_rank() >= 2 ? dyn_dim(v, 1)
                                                           : c1();
  if (v.rt_cols().valid()) return v.rt_cols();
  return b_.constant_i32(
      (int32_t)(v.kind == ViewKind::Matrix ? v.cap_cols() : 1));
}

ValueId Lowerer::active_len(const Val& v) {
  if (v.is_dyn()) return dyn_len(v);
  if (v.kind == ViewKind::Matrix) {
    if (!v.is_bounded()) return i32_k(b_, v.cap_len());
    return b_.binary(BinaryOp::IMul, active_rows(v), active_cols(v));
  }
  return active_rows(v);
}

Val Lowerer::bounded_zero_container(ViewKind kind, ViewKind leaf, int64_t max_r,
                                    int64_t max_c, int64_t max_len,
                                    vector<int64_t> dims, bool is_int,
                                    ValueId rt_r, ValueId rt_c) {
  Val out;
  out.kind = kind;
  out.leaf = leaf;
  out.set_cap_rows(max_r);
  out.set_cap_cols(max_c);
  out.set_cap_len(max_len);
  out.set_cap_dims(std::move(dims));
  out.is_int = is_int;
  out.set_rt_rows(rt_r);
  out.set_rt_cols(rt_c);
  if (max_len == 0) {
    out.known = true;
    return out;
  }
  out.v = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)max_len));
  return out;
}

Val Lowerer::make_bounded_1d(const Val& base, ValueId lo0, ValueId len,
                             int64_t cap, ViewKind kind, bool is_int) {
  Val out = bounded_zero_container(
      kind, ViewKind::Flat, 0, 0, cap,
      kind == ViewKind::Array ? vector<int64_t>{cap} : vector<int64_t>{},
      is_int, len, ValueId{});
  if (cap == 0) return out;
  const ValueId bv = materialize(base);
  out.v = bounded_1d_loop(b_, out.v, len, [&](ValueId k, ValueId carried) {
    const ValueId src_i = i32_add(b_, lo0, k);
    return b_.insert(carried, {k}, b_.extract(bv, {src_i}));
  });
  return out;
}

Val Lowerer::make_bounded_matrix(const Val& base, ValueId r0, ValueId c0,
                                 ValueId rt_r, ValueId rt_c, int64_t max_r,
                                 int64_t max_c) {
  if (max_r * max_c == 0)
    return bounded_zero_container(ViewKind::Matrix, ViewKind::Flat, max_r,
                                  max_c, 0, {}, false, rt_r, rt_c);
  const ValueId bv = materialize(base);
  const ValueId src_ld = i32_k(b_, base.cap_rows());
  return fill_bounded_mat_2d(
      max_r, max_c, rt_r, rt_c, false, [&](ValueId i, ValueId j) {
        const ValueId sidx =
            mat_offset_2d(b_, i32_add(b_, r0, i), i32_add(b_, c0, j), src_ld);
        return b_.extract(bv, {sidx});
      });
}

Val Lowerer::bounded_fill_scalar(ViewKind kind, int64_t max_r, int64_t max_c,
                                 ValueId rt_r, ValueId rt_c, bool is_int,
                                 const Val& fill_val) {
  const bool is_mat = kind == ViewKind::Matrix;
  const int64_t max_len = is_mat ? max_r * max_c : max_r;
  const bool is_pos_zero =
      fill_val.known && fill_val.kv[0] == 0.0 && !std::signbit(fill_val.kv[0]);
  if (is_mat && max_len != 0 && !is_pos_zero) {
    const ValueId fv = materialize(to_real(fill_val));
    return fill_bounded_mat_2d(max_r, max_c, rt_r, rt_c, is_int,
                               [&](ValueId, ValueId) { return fv; });
  }
  vector<int64_t> dims;
  if (kind == ViewKind::Array) dims = {max_len};
  Val out = bounded_zero_container(kind, ViewKind::Flat, is_mat ? max_r : 0,
                                   is_mat ? max_c : 0, max_len, std::move(dims),
                                   is_int, rt_r, is_mat ? rt_c : ValueId{});
  if (max_len == 0 || is_pos_zero) return out;
  const ValueId fv = materialize(to_real(fill_val));
  out.v = bounded_1d_loop(b_, out.v, rt_r, [&](ValueId k, ValueId carried) {
    return b_.insert(carried, {k}, fv);
  });
  return out;
}

optional<pair<int64_t, ValueId>> Lowerer::eval_bounded_ext(const Expr& d,
                                                           const char* label,
                                                           bool refuse_on_fail,
                                                           const Val* pre) {
  const auto fail = [&]() -> optional<pair<int64_t, ValueId>> {
    if (refuse_on_fail)
      refuse_unknown_int(
          "an extent or index is not an integer known at compile time" +
          brief(d));
    return nullopt;
  };
  const Val dv = pre ? *pre : expr(d);
  if (!is_int_scalar(dv)) return fail();
  if (dv.known) {
    const int64_t kv = (int64_t)dv.kv[0];
    if (refuse_on_fail && (kv < 0 || kv > kMaxBoundedCap)) return fail();
    return std::make_pair(std::max<int64_t>(0, kv), ValueId{});
  }
  const auto hi = int_hi_of(dv);
  if (!hi || *hi < 0 || *hi > kMaxBoundedCap) return fail();
  return std::make_pair(*hi, check_bounded_dim(materialize(dv), *hi, label));
}

ValueId Lowerer::require_bounded_idx(const Expr& ix, ValueId ext,
                                     const char* label) {
  const Val iv = expr(ix.args[0]);
  if (!is_int_scalar(iv)) refuse("an index must be an int");
  return check_idx_1_to(b_, materialize(iv), ext, label);
}

bool Lowerer::try_bounded_declare(const Stmt& s) {
  // Transformed data (including user functions called from it) must keep
  // exact sizes for DataMap export and static-offset reads; never widen
  // declarations to a bounded capacity during prepare_data.
  if (in_prepare_data_) return false;
  const mir::SizedType& type = s.decl_type;
  const bool is_vec = type.base == "SVector" || type.base == "SRowVector";
  const bool is_mat = type.base == "SMatrix";
  const bool is_arr = type.base == "SArray";
  if ((!is_vec && !is_mat && !is_arr) || (is_arr && type.dims.size() != 1))
    return false;
  // Check whether every extent is statically known; if so, leave static path.
  long sv = 0;
  if (std::all_of(type.dims.begin(), type.dims.end(),
                  [&](const Expr& d) { return try_int(d, &sv); }))
    return false;
  if (should_prefer_unroll(UnrollSite::BoundedDeclare)) return false;
  // Evaluate dims and confirm every dynamic dim has a compile-time upper bound.
  vector<int64_t> caps;
  vector<ValueId> rts;
  bool any_dyn = false;
  for (const Expr& d : type.dims) {
    if (try_int(d, &sv)) {
      caps.push_back(std::max<int64_t>(0, sv));
      rts.push_back(ValueId{});
      continue;
    }
    const auto ext = eval_bounded_ext(d, "container size", false);
    if (!ext) return false;
    caps.push_back(ext->first);
    rts.push_back(ext->second);
    any_dyn = any_dyn || ext->second.valid();
  }
  if (!any_dyn) return false;
  const int64_t max_r = is_mat ? caps[0] : 0;
  const int64_t max_c = is_mat ? caps[1] : 0;
  const int64_t max_len = is_mat ? max_r * max_c : caps[0];
  if (max_len > kMaxBoundedCap) return false;
  const ViewKind kind = is_mat   ? ViewKind::Matrix
                        : is_arr ? ViewKind::Array
                                 : leaf_of_base(type.base);
  const bool is_int = is_arr && type.elem_base == "SInt";
  vector<int64_t> dims = is_arr ? vector<int64_t>{max_len} : vector<int64_t>{};
  Val v =
      bounded_zero_container(kind, ViewKind::Flat, max_r, max_c, max_len, dims,
                             is_int, rts[0], is_mat ? rts[1] : ValueId{});
  const bool var_type =
      !s.decl_data_only && frame().locals && !opts.in_write_array && !v.is_int;
  if (s.has_init && s.init.kind != Expr::Unsupported) {
    Val init = expr(s.init);
    if (!is_int) init = to_real(init);
    if (init.scalar() || init.is_int != is_int)
      refuse_cat("initializer of ", s.decl_id, " does not match its type");
    v = assign_bounded_whole(v, init, s.decl_id);
  }
  bind(s.decl_id, v, var_type);
  return true;
}

optional<Val> Lowerer::try_bounded_indexed(const Val& base,
                                           const vector<Expr>& idx) {
  if (base.scalar() || idx.empty()) return nullopt;
  if (in_prepare_data_ && !base.is_bounded()) return nullopt;
  const bool is_1d = is_1d_container(base);
  const bool is_mat = base.kind == ViewKind::Matrix;

  const auto resolve_mat_slice =
      [&](const Expr& ax, ValueId ext, const char* lbl_min,
          const char* lbl_max) -> pair<ValueId, ValueId> {
    if (ax.kind == Expr::IndexAll) return {c0(), ext};
    const Val lo_v = expr(ax.args[0]);
    const Val hi_v = expr(ax.args[1]);
    if (!is_int_scalar(lo_v) || !is_int_scalar(hi_v))
      refuse("matrix range bounds must be integers");
    const auto [lo_c, hi_c] = check_range_1_to(
        b_, materialize(lo_v), materialize(hi_v), ext, lbl_min, lbl_max);
    const ValueId lo0 = i32_sub1(b_, lo_c);
    return {lo0, i32_range_len(b_, lo_c, hi_c)};
  };
  // Bounded 1D single index v[i] checked against runtime active length.
  if (is_1d && base.is_bounded() && idx.size() == 1 &&
      idx[0].kind == Expr::IndexSingle) {
    const ValueId checked =
        require_bounded_idx(idx[0], active_len(base), "vector[uni] indexing");
    Val r;
    r.is_int = base.is_int;
    ValueId elem = b_.extract(materialize(base),
                              {b_.binary(BinaryOp::ISub, checked, c1())});
    r.v = base.is_int ? to_i32(b_, elem) : elem;
    return r;
  }

  // Bounded 1D runtime range slice v[lo:hi].
  if (is_1d && idx.size() == 1 && idx[0].kind == Expr::IndexBetween &&
      idx[0].args.size() == 2) {
    if (!base.is_bounded()) {
      if (should_prefer_unroll(UnrollSite::BoundedSlice)) return nullopt;
      if (is_fixed_width_affine_bounds_pure(idx[0].args[0], idx[0].args[1],
                                            base.cap_len()))
        return nullopt;
    }
    long l = 0, h = 0;
    const bool lit_bounds =
        try_int(idx[0].args[0], &l) && try_int(idx[0].args[1], &h);
    if (!base.is_bounded() && lit_bounds) return nullopt;
    const auto [lo0, len] = resolve_mat_slice(idx[0], active_len(base),
                                              "vector[min_max] min indexing",
                                              "vector[min_max] max indexing");
    return make_bounded_1d(base, lo0, len, base.cap_len(), base.kind,
                           base.is_int);
  }

  // Bounded matrix single index M[i, j].
  if (is_mat && base.is_bounded() && idx.size() == 2 &&
      idx[0].kind == Expr::IndexSingle && idx[1].kind == Expr::IndexSingle) {
    const Val rv = expr(idx[0].args[0]);
    const Val cv = expr(idx[1].args[0]);
    if (!is_int_scalar(rv) || !is_int_scalar(cv))
      refuse("matrix indices must be integers");
    const ValueId off =
        bounded_mat_idx_off(base, rv, cv, "matrix[uni,uni] row indexing",
                            "matrix[uni,uni] column indexing");
    return make_val(b_.extract(materialize(base), {off}));
  }

  // Bounded matrix single-row / single-column slice:
  //   A[i], A[i, :], A[i, c1:c2]  -> RowVector (cap base.cols)
  //   A[:, j], A[r1:r2, j]        -> Vector (cap base.rows)
  if (is_mat && base.is_bounded() &&
      ((idx.size() == 1 && idx[0].kind == Expr::IndexSingle) ||
       (idx.size() == 2 && ((idx[0].kind == Expr::IndexSingle &&
                             (idx[1].kind == Expr::IndexAll ||
                              idx[1].kind == Expr::IndexBetween)) ||
                            (idx[1].kind == Expr::IndexSingle &&
                             (idx[0].kind == Expr::IndexAll ||
                              idx[0].kind == Expr::IndexBetween)))))) {
    const bool single_row = idx[0].kind == Expr::IndexSingle;
    const ValueId fixed_ext =
        single_row ? active_rows(base) : active_cols(base);
    const ValueId fixed1 =
        require_bounded_idx(idx[single_row ? 0 : 1], fixed_ext,
                            single_row ? "matrix[uni,...] row indexing"
                                       : "matrix[...,uni] column indexing");
    const ValueId fixed0 = i32_sub1(b_, fixed1);
    const ValueId span_ext = single_row ? active_cols(base) : active_rows(base);
    const auto span =
        (single_row && idx.size() == 1)
            ? pair<ValueId, ValueId>{c0(), span_ext}
            : resolve_mat_slice(
                  idx[single_row ? 1 : 0], span_ext,
                  single_row ? "matrix[uni, min_max] min column indexing"
                             : "matrix[min_max, uni] min row indexing",
                  single_row ? "matrix[uni, min_max] max column indexing"
                             : "matrix[min_max, uni] max row indexing");
    const ValueId s0 = span.first, cnt = span.second;
    const int64_t cap = single_row ? base.cap_cols() : base.cap_rows();
    Val out = bounded_zero_container(
        single_row ? ViewKind::RowVector : ViewKind::Vector, ViewKind::Flat, 0,
        0, cap, {}, false, cnt, ValueId{});
    if (cap == 0) return out;
    const ValueId bv = materialize(base);
    const ValueId ld = i32_k(b_, base.cap_rows());
    out.v = bounded_1d_loop(b_, out.v, cnt, [&](ValueId k, ValueId carried) {
      const ValueId pos = i32_add(b_, s0, k);
      const ValueId off = single_row ? mat_offset_2d(b_, fixed0, pos, ld)
                                     : mat_offset_2d(b_, pos, fixed0, ld);
      return b_.insert(carried, {k}, b_.extract(bv, {off}));
    });
    return out;
  }

  // Bounded matrix submatrix slice M[r1:r2, c1:c2] (including `:` axes).
  if (is_mat && idx.size() <= 2) {
    bool has_rt_between = false;
    for (const Expr& ax : idx) {
      if (ax.kind == Expr::IndexBetween && ax.args.size() == 2) {
        long l = 0, h = 0;
        if (!try_int(ax.args[0], &l) || !try_int(ax.args[1], &h))
          has_rt_between = true;
      } else if (ax.kind != Expr::IndexAll) {
        if (base.is_bounded()) refuse("unsupported indexing on bounded matrix");
        return nullopt;
      }
    }
    if (!has_rt_between && !base.is_bounded()) return nullopt;
    if (!base.is_bounded() && should_prefer_unroll(UnrollSite::BoundedSlice))
      return nullopt;
    const auto resolve_axis = [&](size_t a, ValueId ext, const char* lbl_min,
                                  const char* lbl_max) {
      if (a >= idx.size()) return pair<ValueId, ValueId>{c0(), ext};
      return resolve_mat_slice(idx[a], ext, lbl_min, lbl_max);
    };
    const auto [r0, rt_r] =
        resolve_axis(0, active_rows(base), "matrix[min_max] min row indexing",
                     "matrix[min_max] max row indexing");
    const auto [c0, rt_c] = resolve_axis(
        1, active_cols(base), "matrix[..., min_max] min column indexing",
        "matrix[..., min_max] max column indexing");
    return make_bounded_matrix(base, r0, c0, rt_r, rt_c, base.cap_rows(),
                               base.cap_cols());
  }
  if (base.is_bounded()) refuse("unsupported indexing on bounded container");
  return nullopt;
}

bool Lowerer::try_bounded_assign(const Stmt& s, Binding* target,
                                 const Val& base, const Val& rhs) {
  if (!base.is_bounded() && !rhs.is_bounded()) return false;
  const bool whole =
      std::all_of(s.lhs_idx.begin(), s.lhs_idx.end(),
                  [](const Expr& i) { return i.kind == Expr::IndexAll; });
  if (whole) {
    if (base.scalar() || rhs.scalar() || base.kind != rhs.kind) return false;
    target->val = assign_bounded_whole(base, rhs, s.lhs);
    note_assigned(s.lhs);
    return true;
  }
  if (!base.is_bounded()) return false;
  const bool is_1d = is_1d_container(base);
  if (is_1d && s.lhs_idx.size() == 1 &&
      s.lhs_idx[0].kind == Expr::IndexSingle && rhs.scalar()) {
    const ValueId c_i = require_bounded_idx(s.lhs_idx[0], active_len(base),
                                            "vector[uni] assign");
    const ValueId idx0 = i32_sub1(b_, c_i);
    ValueId rv = materialize(rhs);
    if (base.is_int) rv = to_f64(b_, rv);
    target->val = with_value(base, b_.insert(materialize(base), {idx0}, rv));
    return true;
  }
  if (base.kind == ViewKind::Matrix && s.lhs_idx.size() == 2 &&
      s.lhs_idx[0].kind == Expr::IndexSingle &&
      s.lhs_idx[1].kind == Expr::IndexSingle && rhs.scalar()) {
    const Val rv_i = expr(s.lhs_idx[0].args[0]);
    const Val cv_i = expr(s.lhs_idx[1].args[0]);
    if (!is_int_scalar(rv_i) || !is_int_scalar(cv_i))
      refuse("matrix indices must be integers");
    const ValueId off =
        bounded_mat_idx_off(base, rv_i, cv_i, "matrix[uni,uni] assign row",
                            "matrix[uni,uni] assign column");
    target->val =
        with_value(base, b_.insert(materialize(base), {off}, materialize(rhs)));
    return true;
  }
  if (base.is_bounded())
    refuse_cat("unsupported indexed assignment on bounded container ", s.lhs);
  return false;
}

optional<Val> Lowerer::narrow_bounded_rhs(const string& lhs,
                                          const Selection& sel,
                                          const Val& rhs) {
  if (sel.collapsed) refuse("assignment of a container to one element");
  const auto reject_mismatch = [&](ValueId cond) {
    reject_if_args(b_, cond, MessageError::InvalidArgument,
                   {"assign: " + lhs + " size mismatch"});
  };
  const int64_t cells = (int64_t)sel.offsets.size();
  if (rhs.kind == ViewKind::Matrix) {
    if (sel.shape.kind != ViewKind::Matrix ||
        sel.shape.cap_rows() > rhs.cap_rows() ||
        sel.shape.cap_cols() > rhs.cap_cols()) {
      emit_reject(b_, MessageError::InvalidArgument,
                  {"assign: " + lhs + " size mismatch"});
      return nullopt;
    }
    const int64_t dst_r = sel.shape.cap_rows(), dst_c = sel.shape.cap_cols();
    reject_mismatch(b_.binary(
        BinaryOp::Or, b_.cmp(CmpOp::Ne, active_rows(rhs), i32_k(b_, dst_r)),
        b_.cmp(CmpOp::Ne, active_cols(rhs), i32_k(b_, dst_c))));
    if (cells == 0) return nullopt;
    Val out = rhs;
    out.set_cap_rows(dst_r);
    out.set_cap_cols(dst_c);
    out.set_cap_len(dst_r * dst_c);
    clear_runtime_bounds(out);
    if (dst_r != rhs.cap_rows() || dst_c != rhs.cap_cols()) {
      vector<int32_t> idxs;
      idxs.reserve((size_t)out.cap_len());
      for (int64_t c = 0; c < dst_c; ++c)
        for (int64_t r = 0; r < dst_r; ++r)
          idxs.push_back((int32_t)(c * rhs.cap_rows() + r));
      out.v = b_.gather(materialize(rhs), b_.constant_ivec(idxs));
    }
    return out;
  }
  if (!is_1d_container(rhs))
    refuse_cat("unsupported assignment from bounded container to ", lhs);
  if (cells == 0) {
    reject_mismatch(b_.cmp(CmpOp::Ne, active_len(rhs), c0()));
    return nullopt;
  }
  if (rhs.cap_len() < cells) {
    defer_invalid("assign: " + lhs + " size mismatch");
    return nullopt;
  }
  reject_mismatch(b_.cmp(CmpOp::Ne, active_len(rhs), i32_k(b_, cells)));
  Val out = rhs;
  out.set_cap_len(cells);
  if (out.kind == ViewKind::Array) out.set_cap_dims({cells});
  clear_runtime_bounds(out);
  if (cells != rhs.cap_len())
    out.v = b_.gather_run(materialize(rhs), c0(), (int32_t)cells);
  return out;
}

optional<Val> Lowerer::try_bounded_shape_query(const Expr&,
                                               const BuiltinSpec& q,
                                               const Val& v) {
  if (!v.is_bounded()) return nullopt;
  const auto bounded_int = [](ValueId id, int64_t hi) {
    Val r = make_val(id, true);
    set_int_bounds(&r, 0, hi);
    return r;
  };
  switch (q.shape_query) {
    case BuiltinShapeQueryKind::Rows:
      if (v.kind == ViewKind::RowVector) return known_scalar(1, true);
      return bounded_int(active_rows(v), v.kind == ViewKind::Matrix
                                             ? v.cap_rows()
                                             : v.cap_len());
    case BuiltinShapeQueryKind::Cols:
      if (v.kind == ViewKind::Vector) return known_scalar(1, true);
      return bounded_int(
          v.kind == ViewKind::Matrix ? active_cols(v) : active_rows(v),
          v.kind == ViewKind::Matrix ? v.cap_cols() : v.cap_len());
    case BuiltinShapeQueryKind::Size:
      if (v.kind == ViewKind::Array)
        return bounded_int(active_rows(v), v.cap_dims().empty()
                                               ? v.cap_len()
                                               : v.cap_dims().front());
      return bounded_int(active_len(v), v.cap_len());
    case BuiltinShapeQueryKind::NumElements:
      return bounded_int(active_len(v), v.cap_len());
    case BuiltinShapeQueryKind::Dims: {
      // Match Stan Math's dims(): vector -> {n, 1}, row_vector -> {1, n},
      // matrix -> {r, c}, 1D array -> {n}.
      vector<ValueId> ds;
      if (v.kind == ViewKind::Matrix) {
        ds = {active_rows(v), active_cols(v)};
      } else if (v.kind == ViewKind::Vector) {
        ds = {active_len(v), c1()};
      } else if (v.kind == ViewKind::RowVector) {
        ds = {c1(), active_len(v)};
      } else if (v.kind == ViewKind::Array && v.array_depth() == 1 &&
                 v.leaf == ViewKind::Flat) {
        ds = {active_len(v)};
      } else {
        refuse("dims: unsupported bounded container shape");
      }
      Val out;
      out.kind = ViewKind::Array;
      out.leaf = ViewKind::Flat;
      out.is_int = true;
      out.set_cap_len((int64_t)ds.size());
      out.set_cap_dims({out.cap_len()});
      vector<ValueId> fds;
      fds.reserve(ds.size());
      for (ValueId d : ds) fds.push_back(to_f64(b_, d));
      out.v =
          fds.size() == 1 ? b_.broadcast(fds[0], Type::vec(1)) : b_.concat(fds);
      return out;
    }
    default:
      refuse("unsupported shape query on bounded container");
  }
}

Val Lowerer::fallthrough_with_pre_eval(const Expr& e, vector<Val> args) {
  struct Guard {
    Lowerer& L;
    const Expr* prev_skip;
    vector<const Expr*> keys;
    ~Guard() {
      L.skip_bounded_expr_ = prev_skip;
      for (const Expr* k : keys) L.pre_eval_.erase(k);
    }
  } guard{*this, skip_bounded_expr_, {}};
  skip_bounded_expr_ = &e;
  const size_t n = std::min(e.args.size(), args.size());
  guard.keys.reserve(n);
  for (size_t k = 0; k < n; ++k) {
    const Expr* key = &e.args[k];
    pre_eval_[key] = std::move(args[k]);
    guard.keys.push_back(key);
  }
  return call(e);
}

bool Lowerer::may_contain_bounded(const Expr& a, bool include_1d_slices,
                                  int depth) {
  if (depth > 8 || mir::language_scalar(a)) return false;
  const auto known_int_var = [&](const string& nm) {
    const Binding* b = lookup(nm);
    return b && b->val.scalar() && b->val.is_int && b->val.known;
  };
  auto is_known_int_rec = [&](auto&& self, const Expr& ex, int d) -> bool {
    if (d > 4) return false;
    if (is_known_int_expr_pure(ex, known_int_var)) return true;
    if (ex.kind == Expr::Indexed && !ex.args.empty() &&
        ex.args[0].kind == Expr::Var) {
      Binding* b = find_local(ex.args[0].name);
      const Val* ev = (b && b->val.known && b->val.is_int)
                          ? &b->val
                          : lookup_extern_int_array(ex.args[0], b);
      if (!ev || !ev->known || !ev->is_int) return false;
      for (size_t k = 1; k < ex.args.size(); ++k)
        if (ex.args[k].kind != Expr::IndexSingle ||
            ex.args[k].args.size() != 1 ||
            !self(self, ex.args[k].args[0], d + 1))
          return false;
      return true;
    }
    return false;
  };
  const auto is_known_int = [&](const Expr& ex) {
    return is_known_int_rec(is_known_int_rec, ex, 0);
  };
  if (a.kind == Expr::Var)
    if (const Binding* b = lookup(a.name)) return b->val.is_bounded();
  if (a.kind == Expr::Indexed && !a.args.empty()) {
    if (a.args[0].kind == Expr::Var)
      if (const Binding* b = lookup(a.args[0].name); b && b->val.is_bounded())
        return true;
    const bool check_rt_slice =
        include_1d_slices ||
        (a.args.size() == 3 && a.args[0].unsized.leaf == UnsizedLeaf::Matrix);
    if (check_rt_slice) {
      for (size_t k = 1; k < a.args.size(); ++k) {
        const Expr& ix = a.args[k];
        if (ix.kind == Expr::IndexBetween && ix.args.size() == 2) {
          if (!is_known_int(ix.args[0]) || !is_known_int(ix.args[1]))
            return true;
        } else if (ix.kind == Expr::IndexUpfrom && ix.args.size() == 1 &&
                   !is_known_int(ix.args[0])) {
          return true;
        }
      }
    }
    return may_contain_bounded(a.args[0], include_1d_slices, depth + 1);
  }
  if (a.kind == Expr::FunApp || a.kind == Expr::TernaryIf) {
    if (a.kind == Expr::FunApp && a.fn_lib == Expr::Lib::StanLib &&
        !a.args.empty()) {
      if (const BuiltinSpec* ctor = shaped_builtin_spec(
              a.name, a.args.size(), BuiltinShapePolicy::Constructor)) {
        if ((ctor->constructor == BuiltinConstructor::Zeros ||
             ctor->constructor == BuiltinConstructor::Ones) &&
            a.args.size() == 1 && !is_known_int(a.args[0]))
          return true;
      }
      if (const BuiltinSpec* sl = shaped_builtin_spec(
              a.name, a.args.size(), BuiltinShapePolicy::SliceView)) {
        if (sl->slice == BuiltinSlice::RepVector ||
            sl->slice == BuiltinSlice::RepRowVector ||
            sl->slice == BuiltinSlice::RepMatrix ||
            sl->slice == BuiltinSlice::RepArray) {
          for (size_t k = 1; k < a.args.size(); ++k)
            if (!is_known_int(a.args[k])) return true;
        }
      }
    }
    if (a.kind == Expr::FunApp && a.fn_lib == Expr::Lib::UserDefined &&
        !mir::language_scalar(a))
      return true;
    for (const Expr& sub : a.args)
      if (may_contain_bounded(sub, include_1d_slices, depth + 1)) return true;
  }
  return false;
}

optional<Val> Lowerer::try_bounded_reduction(const Expr& e,
                                             bool include_1d_slices) {
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty()) return nullopt;
  const string& nm = e.name;
  const ReductionKind kind = classify_reduction(nm);
  const bool r1 = is_unary_reduction(kind);
  const bool r2 = is_binary_reduction(kind);
  if (!r1 && !r2) return nullopt;
  if (e.args.size() != (r2 ? 2u : 1u)) return nullopt;
  // Zero-effect check: only intercept if at least one arg may contain a bounded
  // container (otherwise let static/U3/U3b paths run untouched).
  if (!any_arg_may_contain_bounded(e, include_1d_slices)) return nullopt;

  const Val a = expr(e.args[0]);
  Val b;
  if (r2) b = expr(e.args[1]);
  if (!a.is_bounded() && !(r2 && b.is_bounded())) {
    // Route conservatively flagged static operands back through normal lowering
    // (preserving compensated reductions and exact kernel dispatch) without
    // re-evaluating any argument.
    vector<Val> pre;
    pre.push_back(std::move(a));
    if (r2) pre.push_back(std::move(b));
    return fallthrough_with_pre_eval(e, std::move(pre));
  }
  const bool integer = mir::is_unsized(e, UnsizedLeaf::Int);
  const ValueId zero_i = c0();
  // Map flat active index k in [0..rt_len) to storage offset in v.
  const auto load_at = [&](const Val& v, ValueId k) -> ValueId {
    ValueId off = k;
    if (v.kind == ViewKind::Matrix) {
      const ValueId rr = active_rows(v);
      off = mat_offset_2d(b_, b_.binary(BinaryOp::IMod, k, rr),
                          b_.binary(BinaryOp::IDiv, k, rr),
                          i32_k(b_, v.cap_rows()));
    }
    const ValueId elem = b_.extract(materialize(v), {off});
    return (v.is_int && !integer)  ? to_f64(b_, elem)
           : (v.is_int && integer) ? to_i32(b_, elem)
                                   : elem;
  };
  ValueId n_val = active_len(a);
  if (r2) {
    const ValueId nb = active_len(b);
    n_val = reject_if_args_pass(
        b_, b_.cmp(CmpOp::Ne, n_val, nb), n_val, MessageError::InvalidArgument,
        {nm + ": size ", " and ", " must match"}, {n_val, nb}, true);
  }
  const ValueId nm1 = i32_sub1(b_, n_val);
  const ValueId is_nonempty = b_.cmp(CmpOp::Gt, n_val, zero_i);
  Val out;
  out.is_int = integer;
  out.v = emit_reduction_loop(
      b_, kind, integer, !integer && !autodiff(e.args[0]), nm, n_val, zero_i,
      nm1, is_nonempty,
      [&](size_t idx, ValueId k) { return load_at(idx ? b : a, k); });
  return out;
}

optional<Val> Lowerer::try_bounded_linalg(const Expr& e) {
  if (should_prefer_unroll(UnrollSite::BoundedLinalg)) return nullopt;
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty()) return nullopt;
  const string& nm = e.name;
  const size_t arity = e.args.size();
  enum class BL {
    None,
    Chol,
    Tri,
    Spd,
    InvSpd,
    LogDet,
    Det,
    MnChol,
    Mn,
    Qf,
    QfDiag,
    MatMul
  };
  static constexpr struct {
    string_view name;
    uint8_t arity;
    BL kind;
  } kBlOps[] = {
      {"cholesky_decompose", 1, BL::Chol},
      {"mdivide_left_tri_low", 2, BL::Tri},
      {"mdivide_left_spd", 2, BL::Spd},
      {"inverse_spd", 1, BL::InvSpd},
      {"log_determinant_spd", 1, BL::LogDet},
      {"determinant", 1, BL::Det},
      {"multi_normal_cholesky_lpdf", 3, BL::MnChol},
      {"multi_normal_cholesky_log", 3, BL::MnChol},
      {"multi_normal_lpdf", 3, BL::Mn},
      {"multi_normal_log", 3, BL::Mn},
      {"quad_form", 2, BL::Qf},
      {"quad_form_diag", 2, BL::QfDiag},
      {"multiply", 2, BL::MatMul},
      {"Times__", 2, BL::MatMul},
  };
  BL kind = BL::None;
  for (const auto& entry : kBlOps)
    if (nm == entry.name && arity == entry.arity) {
      kind = entry.kind;
      break;
    }
  if (kind == BL::None) return nullopt;
  if (kind == BL::MatMul &&
      (mir::language_scalar(e.args[0]) || mir::language_scalar(e.args[1])))
    return nullopt;

  // Zero-effect peek: only intercept if an operand is (or contains) a bounded
  // Var or a runtime-bounded 1D/2D slice (keeps static calls 100% untouched).
  if (!any_arg_may_contain_bounded(e, true)) return nullopt;

  bool any_bounded = false;
  vector<Val> args = eval_args_checked_bounded(e, &any_bounded);
  if (!any_bounded) return fallthrough_with_pre_eval(e, std::move(args));
  vector<bool> ad;
  ad.reserve(e.args.size());
  for (const Expr& a : e.args) ad.push_back(autodiff(a));
  for (Val& v : args) v = to_real(v);

  auto dim_val = [&](ValueId i32) { return make_val(to_f64(b_, i32)); };
  auto check_dim_eq = [&](ValueId a, ValueId b, const char* msg) -> ValueId {
    return reject_if_args_pass(b_, b_.cmp(CmpOp::Ne, a, b), a,
                               MessageError::InvalidArgument,
                               {nm + ": " + string(msg)});
  };
  auto repack_1d = [&](const Val& v, int64_t cap) -> Val {
    if (v.kind != ViewKind::Matrix && v.cap_len() == cap) return v;
    return make_bounded_1d(v, c0(), active_len(v), cap, v.kind, false);
  };
  auto repack_mat = [&](const Val& v, int64_t max_r, int64_t max_c) -> Val {
    if (v.kind == ViewKind::Matrix && v.cap_rows() == max_r &&
        v.cap_cols() == max_c)
      return v;
    return make_bounded_matrix(v, c0(), c0(), active_rows(v), active_cols(v),
                               max_r, max_c);
  };
  auto out_mat = [&](int64_t max_r, int64_t max_c, ValueId rt_r,
                     ValueId rt_c) -> Val {
    Val o = make_matrix_val(max_r, max_c);
    o.set_rt_rows(rt_r);
    o.set_rt_cols(rt_c);
    return o;
  };
  auto out_vec = [&](int64_t max_n, ViewKind kind, ValueId rt_n) -> Val {
    Val o = make_vec_val(kind, max_n);
    o.set_rt_rows(rt_n);
    return o;
  };

  if (kind == BL::Chol || kind == BL::InvSpd || kind == BL::LogDet ||
      kind == BL::Det) {
    const Val& A = args[0];
    if (A.kind != ViewKind::Matrix)
      refuse_cat(nm, ": argument must be a matrix");
    const ValueId k =
        check_dim_eq(active_rows(A), active_cols(A), "matrix must be square");
    const int64_t max_n = std::max(A.cap_rows(), A.cap_cols());
    const Val Ap = repack_mat(A, max_n, max_n);
    const uint16_t op = kind == BL::Chol     ? OP_BOUNDED_CHOLESKY
                        : kind == BL::InvSpd ? OP_BOUNDED_INVERSE_SPD
                        : kind == BL::LogDet ? OP_BOUNDED_LOG_DET_SPD
                                             : OP_BOUNDED_DETERMINANT;
    const Val out = (kind == BL::Chol || kind == BL::InvSpd)
                        ? out_mat(max_n, max_n, k, k)
                        : Val{};
    return kernel(op, {Ap, dim_val(k)}, out, 0, ad[0] ? 0x1 : 0x0,
                  {(int32_t)max_n}, nm, {}, /*allow_bounded=*/true);
  }

  if (kind == BL::Tri || kind == BL::Spd || kind == BL::Qf) {
    const Val& A = args[0];
    const Val& B = args[1];
    if (A.kind != ViewKind::Matrix)
      refuse_cat(nm, ": first argument must be a matrix");
    const bool b_vec = B.kind == ViewKind::Vector;
    if (!b_vec && B.kind != ViewKind::Matrix)
      refuse_cat(nm, ": second argument must be a vector or matrix");
    const ValueId k_sq = check_dim_eq(active_rows(A), active_cols(A),
                                      "first matrix must be square");
    const ValueId k =
        check_dim_eq(k_sq, active_rows(B), "dimensions must match");
    const int64_t max_n = std::max(
        {A.cap_rows(), A.cap_cols(), b_vec ? B.cap_len() : B.cap_rows()});
    const int64_t max_m = b_vec ? 1 : B.cap_cols();
    const ValueId m = b_vec ? c1() : active_cols(B);
    const Val Ap = repack_mat(A, max_n, max_n);
    const Val Bp = b_vec ? repack_1d(B, max_n) : repack_mat(B, max_n, max_m);
    const uint16_t op = kind == BL::Tri   ? OP_BOUNDED_MDIVIDE_LEFT_TRI_LOW
                        : kind == BL::Spd ? OP_BOUNDED_MDIVIDE_LEFT_SPD
                                          : OP_BOUNDED_QUAD_FORM;
    const uint8_t mask = ad_mask_of(ad);
    const Val out = kind == BL::Qf
                        ? (b_vec ? Val{} : out_mat(max_m, max_m, m, m))
                        : (b_vec ? out_vec(max_n, ViewKind::Vector, k)
                                 : out_mat(max_n, max_m, k, m));
    return kernel(op, {Ap, Bp, dim_val(k), dim_val(m)}, out, 0, mask,
                  {(int32_t)max_n, (int32_t)max_m}, nm, {},
                  /*allow_bounded=*/true);
  }

  if (kind == BL::QfDiag) {
    const Val& M = args[0];
    const Val& v = args[1];
    if (M.kind != ViewKind::Matrix || !is_vec_or_row(v.kind))
      refuse_cat(nm, ": expected (matrix, vector|row_vector)");
    const ValueId k_sq =
        check_dim_eq(active_rows(M), active_cols(M), "matrix must be square");
    const ValueId k =
        check_dim_eq(k_sq, active_len(v), "dimensions must match");
    const int64_t max_n = std::max({M.cap_rows(), M.cap_cols(), v.cap_len()});
    return kernel(
        OP_BOUNDED_QUAD_FORM_DIAG,
        {repack_mat(M, max_n, max_n), repack_1d(v, max_n), dim_val(k)},
        out_mat(max_n, max_n, k, k), 0, ad_mask_of(ad), {(int32_t)max_n}, nm,
        {}, /*allow_bounded=*/true);
  }

  if (kind == BL::MnChol || kind == BL::Mn) {
    const Val& y = args[0];
    const Val& mu = args[1];
    const Val& S = args[2];
    if (!is_vec_or_row(y.kind) || !is_vec_or_row(mu.kind) ||
        S.kind != ViewKind::Matrix)
      refuse_cat(nm, ": expected (vector, vector, matrix)");
    const ValueId k0 =
        check_dim_eq(active_len(y), active_len(mu), "y and mu size mismatch");
    const ValueId k1 =
        check_dim_eq(active_rows(S), active_cols(S), "matrix must be square");
    const ValueId k =
        check_dim_eq(k0, k1, "vector and matrix dimensions must match");
    const int64_t max_n =
        std::max({y.cap_len(), mu.cap_len(), S.cap_rows(), S.cap_cols()});
    const uint8_t active = ad_mask_of(ad);
    const uint8_t variant = DensityMode{active, false, propto_active(e)}.byte();
    const uint16_t op = kind == BL::MnChol ? OP_BOUNDED_MULTI_NORMAL_CHOLESKY
                                           : OP_BOUNDED_MULTI_NORMAL;
    return kernel(op,
                  {repack_1d(y, max_n), repack_1d(mu, max_n),
                   repack_mat(S, max_n, max_n), dim_val(k)},
                  Val{}, variant, active, {(int32_t)max_n}, nm, {},
                  /*allow_bounded=*/true);
  }

  // OP_BOUNDED_MATMUL: Matrix*Matrix, Matrix*Vector, RowVector*Matrix,
  // RowVector*Vector, Vector*RowVector.
  const Val& A = args[0];
  const Val& B = args[1];
  const bool a_mat = A.kind == ViewKind::Matrix;
  const bool b_mat = B.kind == ViewKind::Matrix;
  const bool outer =
      A.kind == ViewKind::Vector && B.kind == ViewKind::RowVector;
  if (!outer && ((!a_mat && A.kind != ViewKind::RowVector) ||
                 (!b_mat && B.kind != ViewKind::Vector)))
    refuse_cat(nm, ": unsupported bounded multiplication shapes");
  const ValueId r = a_mat ? active_rows(A) : outer ? active_len(A) : c1();
  const ValueId k = outer ? c1()
                          : check_dim_eq(a_mat ? active_cols(A) : active_len(A),
                                         b_mat ? active_rows(B) : active_len(B),
                                         "inner dimensions must match");
  const ValueId c = b_mat ? active_cols(B) : outer ? active_len(B) : c1();
  const int64_t max_r = a_mat ? A.cap_rows() : (outer ? A.cap_len() : 1);
  const int64_t max_k = outer ? 1
                              : std::max(a_mat ? A.cap_cols() : A.cap_len(),
                                         b_mat ? B.cap_rows() : B.cap_len());
  const int64_t max_c = b_mat ? B.cap_cols() : (outer ? B.cap_len() : 1);
  const Val Ap =
      a_mat ? repack_mat(A, max_r, max_k) : repack_1d(A, outer ? max_r : max_k);
  const Val Bp =
      b_mat ? repack_mat(B, max_k, max_c) : repack_1d(B, outer ? max_c : max_k);
  const Val out = ((a_mat && b_mat) || outer) ? out_mat(max_r, max_c, r, c)
                  : a_mat ? out_vec(max_r, ViewKind::Vector, r)
                  : b_mat ? out_vec(max_c, ViewKind::RowVector, c)
                          : Val{};
  return kernel(OP_BOUNDED_MATMUL, {Ap, Bp, dim_val(r), dim_val(k), dim_val(c)},
                out, 0, ad_mask_of(ad),
                {(int32_t)max_r, (int32_t)max_k, (int32_t)max_c}, nm, {},
                /*allow_bounded=*/true);
}

namespace {
bool is_elementwise_slice_funapp(const Expr& e);
}

optional<Val> Lowerer::try_bounded_elementwise(const Expr& e) {
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty() || e.args.size() > 3)
    return nullopt;
  if (!is_elementwise_slice_funapp(e)) return nullopt;
  // Zero-effect peek: intercept when an operand may contain a bounded
  // container or a runtime 1D/2D slice (elementwise ops have no ranged-kernel
  // fallback below, so missing a runtime 1D slice drops its bounds).
  if (!any_arg_may_contain_bounded(e, true)) return nullopt;

  bool any_bounded = false;
  vector<Val> args = eval_args_checked_bounded(e, &any_bounded);
  if (!any_bounded) return fallthrough_with_pre_eval(e, std::move(args));
  size_t shape_idx = 0;
  for (size_t k = 0; k < args.size(); ++k)
    if (args[k].is_bounded()) shape_idx = k;
  for (Val& v : args)
    if (!v.is_int) v = to_real(v);
  const Val& shape = args[shape_idx];
  const bool is_mat = shape.kind == ViewKind::Matrix;
  const ValueId rt_r = active_rows(shape);
  const ValueId rt_c = active_cols(shape);
  if (args.size() >= 2 && !shape.scalar()) {
    for (size_t k = 0; k < args.size(); ++k) {
      if (k != shape_idx && !args[k].scalar())
        reject_bounded_shape_mismatch(
            args[k], shape, is_mat,
            e.name + ": bounded operands differ in size");
    }
  }
  Val out = bounded_zero_container(
      shape.kind, shape.leaf, shape.cap_rows(), shape.cap_cols(),
      shape.cap_len(), shape.cap_dims(), e.unsized.leaf == UnsizedLeaf::Int,
      rt_r, is_mat ? rt_c : ValueId{});
  const ValueId zero_i = c0();
  const auto emit_scalar_op = [&](const vector<Val>& s_args) -> ValueId {
    TempBindingGuard guard(*this);
    vector<Expr> call_args;
    call_args.reserve(s_args.size());
    for (size_t k = 0; k < s_args.size(); ++k) {
      const string tnm =
          "__b_" + to_string(k) + "_" + to_string((uintptr_t)this & 0xFFFFu);
      const bool ad = autodiff(e.args[k]);
      guard.bind(tnm, Binding{s_args[k], ad}, ad);
      call_args.push_back(make_temp_var_expr(tnm, s_args[k].is_int, false, ad));
    }
    Val r = call(make_scalar_call_expr(e, std::move(call_args), false));
    ValueId rv = materialize(out.is_int ? r : to_real(r));
    if (out.is_int) rv = to_f64(b_, rv);
    return rv;
  };
  const auto load_arg = [&](const Val& v, ValueId off) -> Val {
    if (v.scalar()) return v;
    Val cv = v;
    cv.v = materialize(v);
    return extract_lane_val(b_, cv, off);
  };
  if (is_mat) {
    const ValueId ld_v = i32_k(b_, shape.cap_rows());
    out.v = bounded_mat_2d_loop(
        b_, out.v, rt_r, rt_c, [&](ValueId i, ValueId j, ValueId inner_c) {
          const ValueId out_off = mat_offset_2d(b_, i, j, ld_v);
          vector<Val> sa;
          sa.reserve(args.size());
          for (const Val& a : args) {
            const ValueId a_off =
                a.scalar() ? zero_i
                           : mat_offset_2d(b_, i, j, i32_k(b_, a.cap_rows()));
            sa.push_back(load_arg(a, a_off));
          }
          return b_.insert(inner_c, {out_off}, emit_scalar_op(sa));
        });
    return out;
  }
  out.v = bounded_1d_loop(b_, out.v, rt_r, [&](ValueId k, ValueId carried) {
    vector<Val> sa;
    sa.reserve(args.size());
    for (const Val& a : args) sa.push_back(load_arg(a, k));
    return b_.insert(carried, {k}, emit_scalar_op(sa));
  });
  return out;
}

optional<Lowerer::RangeArgument> Lowerer::runtime_range(const Expr& arg) {
  // Matched on the syntax alone, so a call that is not ranged evaluates
  // nothing here.
  if (!vector_range(arg)) return nullopt;
  const Expr& lo_e = arg.args[1].args[0];
  const Expr& hi_e = arg.args[1].args[1];
  if (arg.args[0].kind == Expr::Var) {
    if (const Binding* b = lookup(arg.args[0].name);
        b && (b->val.is_bounded() || b->val.is_dyn()))
      return nullopt;
  }
  // Stan evaluates v, then lo, then hi, each once, and then checks the
  // bounds. A bound can have an effect (a _lp function) or throw, so
  // neither is evaluated again, whatever it turns out to be.
  RangeArgument out;
  const Val base = expr(arg.args[0]);
  const Val lo = expr(lo_e);
  const Val hi = expr(hi_e);
  if (!is_int_scalar(lo) || !is_int_scalar(hi))
    refuse("a range bound must be an int");
  // Known bounds of a variable: the static slice, from a copy of the
  // argument with the bounds as literals, which reads the variable again
  // but no bound. Another v keeps its one evaluation as a range.
  if (lo.known && hi.known && arg.args[0].kind == Expr::Var) {
    Expr literal = arg;
    for (int k = 0; k < 2; ++k) {
      Expr& bound = literal.args[1].args[(size_t)k];
      const long v = (long)(k == 0 ? lo : hi).kv[0];
      bound.kind = Expr::LitInt;
      bound.lit_i = v;
      bound.raw = to_string(v);
      bound.args.clear();
    }
    out.literal = &rewritten_exprs_.emplace_back(std::move(literal));
    return out;
  }
  RuntimeRange& r = out.range;
  r.base = to_real(base);
  if (r.base.scalar()) refuse("a range of a scalar");
  r.lo = materialize(lo);
  r.hi = materialize(hi);
  // Stan checks both bounds of a non-empty range; chain the checked bounds
  // out of the If so downstream ranged kernels depend on the bounds checks.
  // Against an empty v, a non-empty range always throws.
  const auto [lo_c, hi_c] = checked_range_bounds(
      b_, r.lo, r.hi, r.base.static_len(), "vector[min_max] min indexing",
      "vector[min_max] max indexing");
  r.lo = lo_c;
  r.hi = hi_c;
  return out;
}

const Expr& Lowerer::with_argument(const Expr& e, size_t k, const Expr& arg) {
  Expr copy = e;
  copy.args.at(k) = arg;
  return rewritten_exprs_.emplace_back(std::move(copy));
}

Val Lowerer::ranged_kernel(uint16_t opcode, const vector<RuntimeRange>& rs,
                           Val out, uint8_t variant, uint8_t adjoint_mask,
                           const string& name) {
  // The kernel reads elements lo..hi of input k as a slice of input k; the
  // bounds of range k are inputs n + 2k and n + 2k + 1, read again by the
  // backward to place the adjoint.
  const int n = (int)rs.size();
  if (n < 1 || n > 2) refuse_cat(name, ": a kernel takes one or two ranges");
  vector<int64_t> lens;
  for (const RuntimeRange& r : rs) lens.push_back(r.base.static_len());
  lens.insert(lens.end(), (size_t)(2 * n), 1);
  KernelSite site;
  if (!bind_kernel_site(opcode, variant, lens, 1, {}, nullptr, &site))
    refuse_cat(name, ": graph kernel is unavailable");
  const uint8_t ranged = (uint8_t)((1u << n) - 1u);
  const uint8_t bounds = (uint8_t)(((1u << (2 * n)) - 1u) << n);
  uint8_t reads = site.primal_read_mask;
  if (site.primal_reads) {
    const BackwardPrimalReads pr =
        site.primal_reads(variant, adjoint_mask & ranged, n);
    reads = (uint8_t)((pr.input_mask & 0x3Fu) | (pr.output_mask << 6));
    site.primal_reads = nullptr;
  }
  site.primal_read_mask = (uint8_t)(reads | bounds);
  site.adjoint_mask = adjoint_mask & ranged;
  const uint32_t at = b_.add_site(std::move(site));
  vector<ValueId> bound_ins;
  for (const RuntimeRange& r : rs) {
    bound_ins.push_back(to_f64(b_, r.lo));
    bound_ins.push_back(to_f64(b_, r.hi));
  }
  vector<ValueId> ins;
  for (const RuntimeRange& r : rs) ins.push_back(materialize(r.base));
  ins.insert(ins.end(), bound_ins.begin(), bound_ins.end());
  out.v = b_.call_kernel(at, ins, {Type::scalar()})[0];
  out.known = false;
  out.kv.clear();
  return out;
}

namespace {

bool is_1d_container_expr(const Expr& e) {
  if (e.unsized.depth == 0)
    return e.unsized.leaf == UnsizedLeaf::Vector ||
           e.unsized.leaf == UnsizedLeaf::RowVector;
  if (e.unsized.depth == 1)
    return e.unsized.leaf == UnsizedLeaf::Real ||
           e.unsized.leaf == UnsizedLeaf::Int;
  return false;
}

bool is_scalar_expr(const Expr& e) {
  return e.unsized.depth == 0 && (e.unsized.leaf == UnsizedLeaf::Real ||
                                  e.unsized.leaf == UnsizedLeaf::Int);
}

bool is_1d_slice_expr(const Expr& e) {
  return e.kind == Expr::Indexed && e.args.size() == 2 &&
         is_1d_container_expr(e.args[0]) &&
         e.args[1].kind == Expr::IndexBetween && e.args[1].args.size() == 2;
}

bool is_runtime_1d_slice_expr(const Expr& e) {
  return is_1d_slice_expr(e) && (e.args[1].args[0].kind != Expr::LitInt ||
                                 e.args[1].args[1].kind != Expr::LitInt);
}

bool is_elementwise_slice_funapp(const Expr& e) {
  if (e.kind != Expr::FunApp || e.fn_lib != Expr::Lib::StanLib) return false;
  if (e.args.size() == 1 && (e.name == "PMinus__" || e.name == "PPlus__"))
    return true;
  if (e.args.size() == 2) {
    if (e.name == "Plus__" || e.name == "add" || e.name == "Minus__" ||
        e.name == "subtract" || e.name == "EltTimes__" ||
        e.name == "elt_multiply" || e.name == "EltDivide__" ||
        e.name == "elt_divide" || e.name == "EltPow__" || e.name == "pow" ||
        e.name == "fmin" || e.name == "fmax")
      return true;
    if (e.name == "Times__" || e.name == "multiply")
      return is_scalar_expr(e.args[0]) || is_scalar_expr(e.args[1]);
    if (e.name == "Divide__" || e.name == "divide")
      return is_scalar_expr(e.args[0]) || is_scalar_expr(e.args[1]);
  }
  if (e.args.size() == 3 && e.name == "fma") return true;
  return shaped_builtin_spec(e.name, e.args.size(),
                             BuiltinShapePolicy::Elementwise) != nullptr;
}

// Pure syntax match: returns true iff `e` is a scalar or a 1D elementwise
// expression over scalars, 1D containers, and/or runtime 1D slices.
// Sets `*has_runtime_slice` when at least one runtime slice is seen.
bool match_slice_expr(const Expr& e, bool* has_runtime_slice) {
  if (is_scalar_expr(e)) return true;
  if (is_1d_slice_expr(e)) {
    if (is_runtime_1d_slice_expr(e)) *has_runtime_slice = true;
    return true;
  }
  if (e.kind == Expr::Promotion && e.args.size() == 1)
    return match_slice_expr(e.args[0], has_runtime_slice);
  if (is_elementwise_slice_funapp(e)) {
    for (const Expr& a : e.args)
      if (!match_slice_expr(a, has_runtime_slice)) return false;
    return true;
  }
  if (is_1d_container_expr(e) && e.kind != Expr::Indexed) return true;
  return false;
}

bool is_slice_loop_density(const DensitySpec& spec, const Expr& e) {
  if (spec.shape != DensityShape::Plain || spec.glm_layout ||
      spec.vectorized_vector_args != 0)
    return false;
  if (spec.opcode == OP_ORDERED_LOGISTIC_LPMF ||
      spec.opcode == OP_ORDERED_PROBIT_LPMF || spec.opcode == OP_CATEGORICAL ||
      spec.opcode == OP_MULTI_NORMAL_LPDF ||
      spec.opcode == OP_MULTI_NORMAL_CHOL_LPDF ||
      spec.opcode == OP_WIENER_LPDF || spec.opcode == OP_WIENER_PACKED_LPDF)
    return false;
  if (spec.integer_args > 0 && !spec.lane_outcome &&
      spec.evaluation != DensityEvaluationPolicy::AllInteger)
    return false;
  // Only aggregate additive log-densities (not multiplicative *_cdf/*_ccdf).
  const auto ends_with = [&](string_view suffix) {
    return e.name.size() >= suffix.size() &&
           e.name.compare(e.name.size() - suffix.size(), suffix.size(),
                          suffix) == 0;
  };
  if (!ends_with("_lpdf") && !ends_with("_lpmf") && !ends_with("_lcdf") &&
      !ends_with("_lccdf") && !ends_with("_log"))
    return false;
  return (int)e.args.size() == spec.arity;
}

}  // namespace

optional<Val> Lowerer::dot_product_of_runtime_ranges(const Expr& e) {
  // dot_product(x[a:b], y[c:d]) where a bound is a runtime integer (a
  // convolution's window): one dot over the two ranges in place, so a loop
  // of them stays rolled. An argument that is not a range is the range of
  // all its elements. Stan evaluates x's argument and checks its range,
  // then y's, then checks that the two sizes match; each argument is
  // evaluated once.
  if (e.fn_lib != Expr::Lib::StanLib || e.name != "dot_product" ||
      e.args.size() != 2)
    return nullopt;
  const BuiltinSpec* paired =
      shaped_builtin_spec(e.name, 2, BuiltinShapePolicy::PairedReduction);
  if (!paired) return nullopt;
  const auto vector_like = [](const Expr& a) {
    return mir::is_unsized(a, UnsizedLeaf::Vector) ||
           mir::is_unsized(a, UnsizedLeaf::RowVector);
  };
  // Whether each argument is a range with a bound that is not a literal,
  // from the syntax alone: nothing is evaluated before the call is known
  // to lower here.
  const bool is_range[2] = {vector_range(e.args[0]), vector_range(e.args[1])};
  if (!is_range[0] && !is_range[1]) return nullopt;
  for (int k = 0; k < 2; ++k) {
    if (is_range[k]) continue;
    bool nested_rt_slice = false;
    if (match_slice_expr(e.args[k], &nested_rt_slice) && nested_rt_slice)
      return nullopt;
    if (!vector_like(e.args[k])) return nullopt;
  }
  // Each argument in order: a range with runtime bounds, or a value (a
  // whole vector, or a range whose bounds turned out known).
  optional<RuntimeRange> rs[2];
  Val whole[2];
  for (int k = 0; k < 2; ++k) {
    const Expr& a = e.args[(size_t)k];
    if (!is_range[k]) {
      whole[k] = to_real(expr(a));
      continue;
    }
    const optional<RangeArgument> got = runtime_range(a);
    if (!got) refuse("internal: dot_product range did not match");
    if (got->literal)
      whole[k] = to_real(expr(*got->literal));
    else
      rs[k] = got->range;
  }
  // Every bound known: the ordinary dot of the two values.
  if (!rs[0] && !rs[1]) return paired_reduction(e, *paired, whole[0], whole[1]);
  vector<ValueId> sizes;
  bool empty = false;
  for (int k = 0; k < 2; ++k) {
    if (!rs[k]) {
      if (whole[k].scalar()) refuse("dot_product of a scalar");
      RuntimeRange r;
      r.base = whole[k];
      r.lo = c1();
      r.hi = i32_k(b_, r.base.static_len());
      rs[k] = r;
    }
    const RuntimeRange& r = *rs[k];
    empty = empty || r.base.static_len() == 0;
    // The range's size: hi - lo + 1, or 0 when hi < lo.
    sizes.push_back(i32_range_len(b_, r.lo, r.hi));
  }
  // Stan Math's check_matching_sizes. The second range's bounds come out of
  // the If, so the dot cannot run before the check.
  RuntimeRange& y = *rs[1];
  const auto [y_lo, y_hi] =
      reject_if_args_pass2(b_, b_.cmp(CmpOp::Ne, sizes[0], sizes[1]), y.lo,
                           y.hi, MessageError::InvalidArgument,
                           {"dot_product: size of v1 (", ") and size of v2 (",
                            ") must match in size"},
                           {sizes[0], sizes[1]}, true);
  y.lo = y_lo;
  y.hi = y_hi;
  // An empty vector's range that passed its checks is empty, and so is the
  // other one once the sizes match: the dot of nothing.
  if (empty) return known_scalar(0.0, false);
  // As the paired reduction: a double dot is Eigen's dot() (kDotEigen).
  const bool active[2] = {autodiff(e.args[0]), autodiff(e.args[1])};
  const uint8_t variant = active[0] || active[1] ? 0 : kDotEigen;
  return ranged_kernel(OP_DOT, {*rs[0], *rs[1]}, Val{}, variant,
                       (uint8_t)((active[0] ? 1u : 0u) | (active[1] ? 2u : 0u)),
                       e.name);
}

struct Lowerer::RuntimeSliceCtx {
  struct SliceLeaf {
    bool is_scalar = false;
    bool is_int = false;
    bool is_ad = false;
    Val scalar;
    Val base;
    ValueId lo0;
    ValueId len;
    string temp_name;
    bool has_zero_base = false;
  };

  Lowerer& L;
  const Expr& e;
  const string& name;
  ReductionKind kind = ReductionKind::None;
  bool is_density = false;
  const FunctionSpec* registered = nullptr;
  const DensitySpec* dspec = nullptr;

  vector<SliceLeaf> leaves;
  vector<size_t> container_leaves;
  vector<bool> arg_has_container;
  vector<Expr> lane_args;
  size_t next_leaf = 0;

  RuntimeSliceCtx(Lowerer& lowerer, const Expr& expr_in)
      : L(lowerer), e(expr_in), name(expr_in.name) {}

  bool is_known_int_pure(const Expr& ex) const {
    return is_known_int_expr_pure(ex, [&](const string& nm) {
      const Binding* b = L.lookup(nm);
      return b && b->val.scalar() && b->val.is_int && b->val.known;
    });
  }

  bool has_unknown_slice(const Expr& n) const {
    if (is_1d_slice_expr(n)) {
      if (is_known_int_pure(n.args[1].args[0]) &&
          is_known_int_pure(n.args[1].args[1]))
        return false;
      if (L.is_fixed_width_affine_slice_pure(n)) return false;
      return true;
    }
    for (const Expr& sub : n.args)
      if (has_unknown_slice(sub)) return true;
    return false;
  }

  bool match_and_classify() {
    if (e.fn_lib != Expr::Lib::StanLib || e.args.empty()) return false;
    kind = classify_reduction(name);
    const bool is_red1 = is_unary_reduction(kind);
    const bool is_red2 = is_binary_reduction(kind);
    if (is_red1 || is_red2) {
      if (e.args.size() != (is_red2 ? 2u : 1u) ||
          mir::is_unsized(e, UnsizedLeaf::Int))
        return false;
    } else {
      registered = function_spec(e);
      dspec = registered != nullptr ? registered->density() : nullptr;
      if (dspec == nullptr || !is_slice_loop_density(*dspec, e)) return false;
      is_density = true;
    }

    // Pure syntax check before evaluating anything.
    bool has_rt_slice = false;
    for (const Expr& a : e.args) {
      if (!match_slice_expr(a, &has_rt_slice)) return false;
    }
    if (!has_rt_slice) return false;
    if (L.should_prefer_unroll(UnrollSite::RuntimeSliceLoop)) return false;
    // Verify at least one slice bound is genuinely unknown at lowering time
    // (not merely a non-literal data variable like `y[1:N]`, which belongs on
    // the vectorized static kernel path). Pure syntax/scope check only — NEVER
    // call try_int()/expr() here, or effectful bounds like lo_lp(x) run twice!
    bool any_unknown = false;
    for (const Expr& a : e.args)
      if (has_unknown_slice(a)) any_unknown = true;
    return any_unknown;
  }

  size_t push_leaf(SliceLeaf lf) {
    leaves.push_back(std::move(lf));
    const size_t id = leaves.size() - 1;
    container_leaves.push_back(id);
    return id;
  }
  size_t eval_slice_node(const Expr& node, bool promote_to_real) {
    if (node.kind == Expr::Promotion && node.args.size() == 1)
      return eval_slice_node(node.args[0], true);
    if (is_scalar_expr(node)) {
      SliceLeaf lf;
      lf.is_scalar = true;
      const Val v = L.expr(node);
      if (!v.scalar()) L.refuse_cat(name, ": expected a scalar leaf");
      lf.is_ad = L.autodiff(node);
      lf.scalar = (promote_to_real && !v.is_int) ? v
                  : promote_to_real              ? L.to_real(v)
                                                 : v;
      lf.is_int = lf.scalar.is_int;
      leaves.push_back(std::move(lf));
      return leaves.size() - 1;
    }
    const auto make_leaf = [&](const Expr& src, const Val& base) {
      SliceLeaf lf;
      lf.is_ad = L.autodiff(src);
      lf.is_int = !promote_to_real && base.is_int;
      lf.base = promote_to_real ? L.to_real(base) : base;
      lf.has_zero_base = lf.base.static_len() == 0;
      return lf;
    };
    if (is_1d_slice_expr(node)) {
      const bool is_arr = node.args[0].unsized.depth == 1;
      const Val base = L.expr(node.args[0]);
      const Val lo_v = L.expr(node.args[1].args[0]);
      const Val hi_v = L.expr(node.args[1].args[1]);
      if (!is_int_scalar(lo_v) || !is_int_scalar(hi_v))
        L.refuse_cat(name, ": range bounds must be integers");
      SliceLeaf lf = make_leaf(node.args[0], base);
      const ValueId lo_raw = L.materialize(lo_v);
      const ValueId hi_raw = L.materialize(hi_v);
      const char* lo_lbl =
          is_arr ? "array[..., ...] index" : "vector[min_max] min indexing";
      const char* hi_lbl =
          is_arr ? "array[..., ...] index" : "vector[min_max] max indexing";
      const auto [lo_c, hi_c] = checked_range_bounds(
          L.b_, lo_raw, hi_raw, lf.base.static_len(), lo_lbl, hi_lbl);
      lf.lo0 = i32_sub1(L.b_, lo_c);
      lf.len = i32_range_len(L.b_, lo_c, hi_c);
      return push_leaf(std::move(lf));
    }
    if (is_elementwise_slice_funapp(node)) {
      for (const Expr& a : node.args) (void)eval_slice_node(a, false);
      return SIZE_MAX;
    }
    // Whole 1D container leaf.
    const Val base = L.expr(node);
    if (base.scalar()) L.refuse_cat(name, ": expected a 1D container leaf");
    SliceLeaf lf = make_leaf(node, base);
    lf.lo0 = L.c0();
    lf.len = i32_k(L.b_, lf.base.static_len());
    return push_leaf(std::move(lf));
  }

  Expr rewrite_lane_expr(const Expr& node, bool promote_to_real) {
    if (node.kind == Expr::Promotion && node.args.size() == 1)
      return rewrite_lane_expr(node.args[0], true);
    if (!is_scalar_expr(node) && !is_1d_slice_expr(node) &&
        is_elementwise_slice_funapp(node)) {
      Expr c = node;
      c.unsized.depth = 0;
      c.args.clear();
      bool all_data = true;
      for (const Expr& a : node.args) {
        Expr ra = rewrite_lane_expr(a, false);
        all_data = all_data && ra.data_only;
        c.args.push_back(std::move(ra));
      }
      c.data_only = all_data;
      return c;
    }
    SliceLeaf& lf = leaves.at(next_leaf++);
    lf.temp_name = "__sl_" + to_string(next_leaf - 1) + "_" +
                   to_string((uintptr_t)&L & 0xFFFFu);
    return make_temp_var_expr(lf.temp_name, !promote_to_real && lf.is_int,
                              false, lf.is_ad);
  }

  void eval_and_rewrite() {
    // Each leaf in the argument trees is evaluated ONCE in source order,
    // tracking which top-level args contain a slice/container (for empty-slice
    // density parameter validation).
    arg_has_container.assign(e.args.size(), false);
    for (size_t i = 0; i < e.args.size(); ++i) {
      const size_t before = container_leaves.size();
      (void)eval_slice_node(e.args[i], false);
      arg_has_container[i] = container_leaves.size() > before;
    }
    if (container_leaves.empty())
      L.refuse_cat(name, ": internal missing slice");
    lane_args.reserve(e.args.size());
    for (const Expr& a : e.args)
      lane_args.push_back(rewrite_lane_expr(a, false));
  }

  pair<ValueId, bool> check_lengths() {
    ValueId n_val = leaves[container_leaves[0]].len;
    bool any_zero_base = leaves[container_leaves[0]].has_zero_base;
    for (size_t m = 1; m < container_leaves.size(); ++m) {
      const SliceLeaf& other = leaves[container_leaves[m]];
      any_zero_base = any_zero_base || other.has_zero_base;
      n_val = reject_if_args_pass(
          L.b_, L.b_.cmp(CmpOp::Ne, n_val, other.len), n_val,
          MessageError::InvalidArgument,
          {name + ": slice length ", " does not match ", ""},
          {n_val, other.len}, true);
    }
    return {n_val, any_zero_base};
  }

  Val emit_empty_error(const string& msg) {
    L.defer_invalid(msg);
    return known_scalar(0.0, false);
  }

  ValueId emit_empty_density() {
    TempBindingGuard guard(L);
    vector<Expr> call_args;
    call_args.reserve(e.args.size());
    for (const SliceLeaf& lf : leaves)
      if (lf.is_scalar)
        guard.bind(lf.temp_name, Binding{lf.scalar, lf.is_ad}, lf.is_ad);
    for (size_t i = 0; i < e.args.size(); ++i) {
      if (!arg_has_container[i]) {
        call_args.push_back(lane_args[i]);
        continue;
      }
      const bool is_int_arg = is_density_int_arg(*dspec, i);
      const string enm = "__sl_empty_" + to_string(i) + "_" +
                         to_string((uintptr_t)&L & 0xFFFFu);
      guard.bind(enm, Binding{make_empty_density_arg(is_int_arg), false},
                 false);
      call_args.push_back(make_temp_var_expr(enm, is_int_arg, true, false));
    }
    return L.materialize(L.to_real(
        L.density(make_scalar_call_expr(e, std::move(call_args)), *dspec)));
  }

  Val emit_empty_result() {
    if (is_density) return with_value(Val{}, emit_empty_density());
    if (kind == ReductionKind::Sum || kind == ReductionKind::Dot ||
        kind == ReductionKind::SqDist || kind == ReductionKind::Dist ||
        kind == ReductionKind::DotSelf)
      return known_scalar(0.0, false);
    if (kind == ReductionKind::Prod) return known_scalar(1.0, false);
    if (kind == ReductionKind::LogSumExp || kind == ReductionKind::Max ||
        kind == ReductionKind::Min)
      return known_scalar(minmax_empty_val(kind != ReductionKind::Min), false);
    return emit_empty_error(empty_moment_msg(kind));
  }

  template <typename Fn>
  Val with_lane(ValueId k, const Fn& fn) {
    ScopeRestore<bool> save_ro(L.rolled_outcomes_);
    ScopeRestore<UnrollContext> save_unroll(L.unroll_);
    TempBindingGuard guard(L);
    for (const SliceLeaf& lf : leaves) {
      Val lv;
      if (lf.is_scalar) {
        lv = lf.scalar;
      } else {
        Val cv = lf.base;
        cv.v = L.materialize(lf.base);
        lv = extract_lane_val(L.b_, cv, i32_add(L.b_, lf.lo0, k));
      }
      guard.bind(lf.temp_name, Binding{lv, lf.is_ad}, lf.is_ad);
    }
    if (is_density &&
        (dspec->integer_args > 0 ||
         dspec->evaluation == DensityEvaluationPolicy::AllInteger))
      L.rolled_outcomes_ = true;
    return fn();
  }

  ValueId eval_lane_arg(size_t idx, ValueId k, bool as_real) {
    const Val v = with_lane(k, [&] { return L.expr(lane_args[idx]); });
    return L.materialize(as_real ? L.to_real(v) : v);
  }

  ValueId emit_density_lane(ValueId k) {
    const Expr call_e = make_scalar_call_expr(e, lane_args);
    const Val r = with_lane(k, [&] { return L.density(call_e, *dspec); });
    return L.materialize(L.to_real(r));
  }

  optional<Val> run() {
    if (!match_and_classify()) return nullopt;
    eval_and_rewrite();
    const auto [n_val, any_zero_base] = check_lengths();
    if (any_zero_base) return emit_empty_result();
    const ValueId zero_i = L.c0();
    const ValueId nm1 = L.b_.binary(BinaryOp::ISub, n_val, L.c1());
    const ValueId is_nonempty = L.b_.cmp(CmpOp::Gt, n_val, zero_i);
    Val out;
    out.v = is_density ? emit_sum_loop_or_empty(
                             L.b_, is_nonempty, zero_i, nm1,
                             [&](ValueId k) { return emit_density_lane(k); },
                             [&] { return emit_empty_density(); })
                       : emit_reduction_loop(
                             L.b_, kind, /*integer=*/false,
                             !L.autodiff(e.args[0]), name, n_val, zero_i, nm1,
                             is_nonempty, [&](size_t idx, ValueId k) {
                               return eval_lane_arg(idx, k, true);
                             });
    return out;
  }
};

optional<Val> Lowerer::runtime_slice_loop(const Expr& e) {
  RuntimeSliceCtx ctx(*this, e);
  return ctx.run();
}

Val Lowerer::paired_reduction(const Expr& e, const BuiltinSpec& paired,
                              const Val& a, const Val& b) {
  try {
    vector<FunctionArgumentShape> shapes{shape_of(a, false)};
    if (paired.arity == 2) shapes.push_back(shape_of(b, false));
    (void)builtin_layout(paired, shapes, e.name, any_autodiff(e));
  } catch (const StanMathError& error) {
    defer_invalid(error.what());
    return known_scalar(0.0, false);
  } catch (const std::invalid_argument& error) {
    refuse(builtin_error_message(e.name, error));
  }
  if (paired.difference) {
    const Val d = elementwise_binary(BinaryOp::Sub, a, b, 0, false);
    return kernel(OP_DOT, {d, d}, Val{}, 0, 0x3, {}, e.name);
  }
  // The Matrix<var> dot_self overload sums squares in source order and
  // contributes (2 * seed) * x once, unlike a two-input dot product, so it
  // takes variant 1.
  // A double dot_product is Eigen's dot() (kDotEigen); Eigen 5 folds it
  // with four fused multiply-add packet accumulators.
  const bool active = any_autodiff(e);
  const uint8_t variant =
      paired.arity == 1 && active && mir::eigen_leaf(e.args[0]) ? 1
      : paired.arity == 2 && !active                            ? kDotEigen
                                                                : 0;
  return kernel(OP_DOT, {a, b}, Val{}, variant, variant == 1 ? 0x1 : 0x3, {},
                e.name);
}

bool Lowerer::literalize_locals(Expr* e) {
  if (e->kind == Expr::Var) {
    if (frames_.size() > 1) {
      const auto formal = frame().formal_exprs.find(e->name);
      if (formal != frame().formal_exprs.end()) {
        *e = formal->second;
        return true;
      }
    }
    // A caller's name that the region reads but has not assigned still
    // holds the caller's value, which the host evaluates itself.
    const bool caller_value =
        frames_.size() == 1 && scopes_.front().count(e->name) != 0 &&
        !region_assigned_.count(e->name) &&
        std::find(assigned_outer.begin(), assigned_outer.end(), e->name) ==
            assigned_outer.end();
    bool shadowed = false;
    for (size_t k = 1; caller_value && k < scopes_.size(); ++k)
      shadowed |= scopes_[k].count(e->name) != 0;
    if (const Binding* b = find_local(e->name)) {
      const Val& v = b->val;
      // A local that holds a data variable (an inlined function's
      // argument): the host evaluates the data by its own name.
      if (!v.known && v.v.valid() && has_data_name(v.v.v)) {
        e->name = data_names_[v.v.v];
        return true;
      }
      if (v.known && v.scalar() && (v.is_int || !caller_value)) {
        const bool is_int = v.is_int;
        const double raw = v.kv[0];
        *e = Expr{};
        e->kind = is_int ? Expr::LitInt : Expr::LitReal;
        if (is_int)
          e->lit_i = (long)raw;
        else
          e->lit = raw;
        e->unsized = {0, is_int ? UnsizedLeaf::Int : UnsizedLeaf::Real};
        e->data_only = true;
        return true;
      }
      return caller_value && !shadowed;
    }
  }
  for (Expr& arg : e->args)
    if (!literalize_locals(&arg)) return false;
  return true;
}

optional<Val> Lowerer::matrix_function(const Expr& e) {
  if (optional<Val> dm = try_dyn_matrix_fn(e)) return *dm;
  const auto vec_val = [](int64_t len) {
    return make_vec_val(ViewKind::Vector, len);
  };
  if (e.name == "tcrossprod" && e.args.size() == 1) {
    const Val a = to_real(expr(e.args[0]));
    if (a.is_bounded())
      refuse("tcrossprod: bounded container is not supported");
    if (a.kind != ViewKind::Matrix) refuse("tcrossprod: needs a matrix");
    const Val t = kernel(
        OP_TRANSPOSE, {a}, make_matrix_val(a.static_cols(), a.static_rows()), 0,
        0x1, {(int32_t)a.static_rows(), (int32_t)a.static_cols()}, e.name);
    return kernel(OP_GEMM, {a, t},
                  make_matrix_val(a.static_rows(), a.static_rows()), 0, 0x3,
                  {(int32_t)a.static_rows(), (int32_t)a.static_cols(),
                   (int32_t)a.static_rows()},
                  e.name);
  }
  if (e.name == "quad_form_diag" && e.args.size() == 2) {
    // diag(v) * M * diag(v), as the graph lowering builds it.
    const Val m = to_real(expr(e.args[0]));
    const Val v = to_real(expr(e.args[1]));
    if (m.kind != ViewKind::Matrix) refuse("quad_form_diag: needs a matrix");
    if (v.scalar() || v.kind == ViewKind::Array || v.kind == ViewKind::Matrix)
      refuse("quad_form_diag: needs a vector");
    const int64_t n = v.static_len();
    if (m.static_rows() != n || m.static_cols() != n)
      refuse("quad_form_diag: the matrix and the vector do not conform");
    if (n >= 1 && n <= kSmallMatrixMaxDim) {
      // Stan Math's v.asDiagonal() * M * v.asDiagonal(), which multiplies
      // no structural zero: (v(i) * M(i,j)) * v(j), the products of
      // diag_pre_multiply and then diag_post_multiply. Variant bit 1 tells
      // the small-matrix pass that Stan Math computes these entries as var
      // products, so the pass may inline both under its budget.
      const Val pre = kernel(OP_DIAG_MULTIPLY, {v, m}, make_matrix_val(n, n), 2,
                             0x3, {(int32_t)n, (int32_t)n}, e.name);
      return kernel(OP_DIAG_MULTIPLY, {pre, v}, make_matrix_val(n, n), 3, 0x3,
                    {(int32_t)n, (int32_t)n}, e.name);
    }
    const Val d =
        kernel(OP_DIAG_MATRIX, {v}, make_matrix_val(n, n), 0, 0x1, {}, e.name);
    const Val left = kernel(OP_GEMM, {d, m}, make_matrix_val(n, n), 0, 0x3,
                            {(int32_t)n, (int32_t)n, (int32_t)n}, e.name);
    return kernel(OP_GEMM, {left, d}, make_matrix_val(n, n), 0, 0x3,
                  {(int32_t)n, (int32_t)n, (int32_t)n}, e.name);
  }
  if (const optional<GpCov> gp = gp_cov_family(e.name);
      gp && *gp != kGpPeriodic &&
      (int)e.args.size() == 1 + gp_cov_hyperparameters(*gp)) {
    vector<Val> args;
    for (const Expr& a : e.args) args.push_back(to_real(expr(a)));
    const auto points = [](const Val& v) -> pair<int64_t, int64_t> {
      if (v.kind == ViewKind::Array && v.static_dims().size() == 2)
        return {v.static_dims()[0], v.static_dims()[1]};
      return {v.scalar() ? 1 : v.static_len(), 1};
    };
    const auto [N, D] = points(args[0]);
    const vector<int32_t> idata = {(int32_t)N, (int32_t)D};
    const Val& rho = args[2];
    const bool per_dimension =
        e.args[2].unsized.depth == 1 || rho.static_len() != 1;
    return kernel(OP_GP_COV, args, make_matrix_val(N, N),
                  GpCovMode{*gp, per_dimension, false}.byte(),
                  (uint8_t)((1u << args.size()) - 1), idata, e.name);
  }
  if ((e.name == "csr_matrix_times_vector" && e.args.size() == 6) ||
      (e.name == "csr_to_dense_matrix" && e.args.size() == 5)) {
    const bool matvec = e.name == "csr_matrix_times_vector";
    const Val rows_v = expr(e.args[0]), cols_v = expr(e.args[1]);
    if (!rows_v.known || !cols_v.known) refuse_cat(e.name, ": unknown extents");
    const int64_t rows = (int64_t)rows_v.kv[0], cols = (int64_t)cols_v.kv[0];
    const auto zero_val = [&](int64_t rr, int64_t cc) {
      Val z = matvec ? vec_val(rr) : make_matrix_val(rr, cc);
      z.known = true;
      z.kv.assign((size_t)z.static_len(), 0.0);
      return z;
    };
    const auto defer_zero = [&](MessageError err, const string& msg) {
      deferred_error(err, msg);
      return zero_val(std::max<int64_t>(rows, 0), std::max<int64_t>(cols, 0));
    };
    const auto check_pos = [&](int64_t v, const char* lbl) {
      return defer_zero(MessageError::Domain, e.name + ": " + lbl + " is " +
                                                  to_string(v) +
                                                  ", but must be positive!");
    };
    if (rows <= 0) return check_pos(rows, "m");
    if (cols <= 0) return check_pos(cols, "n");
    const Val w = to_real(expr(e.args[2]));
    const Val b = matvec ? to_real(expr(e.args[5])) : Val{};
    const Val v = expr(e.args[3]), u = expr(e.args[4]);
    if (!v.known || !u.known) refuse_cat(e.name, ": unknown sparsity pattern");
    if (w.kind != ViewKind::Vector || (matvec && b.kind != ViewKind::Vector))
      refuse_cat(e.name,
                 matvec ? ": w and b must be vectors" : ": w must be a vector");
    if (matvec && b.static_len() != cols)
      return defer_zero(MessageError::InvalidArgument,
                        e.name + ": n (" + to_string(cols) + ") and b (" +
                            to_string(b.static_len()) + ") must match in size");
    const int64_t nnz = w.static_len();
    MessageError csr_err;
    string csr_msg;
    if (!validate_csr_pattern(e.name, matvec, rows, cols, nnz, v, u, &csr_err,
                              &csr_msg))
      return defer_zero(csr_err, csr_msg);
    if (nnz > 0 && !matvec && nnz > std::numeric_limits<int32_t>::max() - 1)
      refuse_cat(e.name, ": too many entries");
    vector<int32_t> offsets,
        gather((matvec || nnz == 0) ? 0 : (size_t)(rows * cols), (int32_t)nnz);
    for (int64_t row = 0; row < rows; ++row) {
      const int64_t begin = (int64_t)u.kv[(size_t)row] - 1;
      const int64_t end = (int64_t)u.kv[(size_t)row + 1] - 1;
      if (begin < 0 || end < begin || end > nnz)
        return defer_zero(MessageError::OutOfRange,
                          e.name + ": u is not monotone or is out of range");
      if (matvec) {
        offsets.push_back((int32_t)begin);
      } else if (nnz > 0) {
        for (int64_t k = begin; k < end; ++k)
          gather[(size_t)(((int64_t)v.kv[(size_t)k] - 1) * rows + row)] =
              (int32_t)k;
      }
    }
    if (nnz == 0) return zero_val(rows, cols);
    if (matvec) {
      offsets.push_back((int32_t)nnz);
      for (double c : v.kv) gather.push_back((int32_t)c - 1);
      Val picked = with_value(
          vec_val(nnz), b_.gather(materialize(b), b_.constant_ivec(gather)));
      return kernel(OP_SEGMENT_SUM,
                    {elementwise_binary(BinaryOp::Mul, w, picked, 0, false)},
                    vec_val(rows), 0, 0x1, std::move(offsets), e.name);
    }
    Val zero = known_scalar(0.0, false);
    zero.kind = ViewKind::Vector;
    return with_value(make_matrix_val(rows, cols),
                      b_.gather(b_.concat({materialize(w), materialize(zero)}),
                                b_.constant_ivec(gather)));
  }
  return nullopt;
}

Val Lowerer::call(const Expr& e) {
  if (mir::stateful_intrinsic_kind(e)) {
    if (!track_target_) refuse("target() in this context");
    ValueId base_v;
    if (whole_model_) {
      // CmdStan's get_lp: lp__ (the Jacobians so far) plus the
      // accumulator's sum.
      base_v = jac_sum_ ? materialize(*jac_sum_) : b_.constant(0.0);
    } else {
      // The caller's target before the region, plus the region's own terms.
      Binding* prefix = scopes_.front().count(kTargetPrefix)
                            ? &scopes_.front()[kTargetPrefix]
                            : extern_binding(kTargetPrefix, true);
      if (!prefix || !prefix->val.scalar() || prefix->val.is_int)
        refuse("target() is unavailable in this context");
      base_v = materialize(prefix->val);
    }
    return with_value(
        known_scalar(0.0, false),
        b_.binary(BinaryOp::Add, base_v,
                  materialize(scopes_.front()[kTargetDelta].val)));
  }
  if (const auto c = mir::nullary_constant(e)) return known_scalar(*c, false);
  if (const auto ho = mir::higher_order_call(e)) {
    if (ho->family == mir::HigherOrderFamily::MapRect) return map_rect(e);
    if (ho->family == mir::HigherOrderFamily::ReduceSum) return reduce_sum(e);
    if (opts.higher_order) {
      LowererCalls calls(*this);
      RegionValue out;
      if (opts.higher_order(e, calls, &out)) return from_region(out);
    }
    refuse_cat("higher-order call ", e.name);
  }
  if (e.fn_lib == Expr::Lib::StanLib) {
    if (stdlib_depth_ > 0 && stdlib_intrinsic(e.name))
      return stdlib_intrinsic_call(e);
    // A stdlib density stays its kernel call until
    // pass_inline_stdlib_densities, after the passes that match density
    // calls (stdlib_mir.hpp). Square non-periodic GP covariance kernels stay
    // on OP_GP_COV (matrix_function) without decoding the stdlib GP program.
    const optional<GpCov> gp = gp_cov_family(e.name);
    const bool native_gp =
        gp && *gp != kGpPeriodic &&
        (int)e.args.size() == 1 + gp_cov_hyperparameters(*gp);
    if (!stdlib_density_name(e.name) && !native_gp) {
      vector<mir::UnsizedView> views;
      for (const Expr& a : e.args) views.push_back(a.unsized);
      bool elementwise = false;
      const mir::FunDef* f = stdlib_overload(e.name, views, &elementwise);
      // A solver callback differentiates what it calls, so a function that
      // reaches @vjp would lose its pullback there (std_normal_lcdf's is
      // Stan Math's approximate dncdf, which its primal's derivative misses
      // by up to 6e-5). It calls Stan Math's function, as CmdStan does.
      if (f && m_.functions[fn_].role == FunctionRole::Callback &&
          stdlib_reaches_vjp(e.name))
        f = nullptr;
      if (f)
        if (optional<Val> out = stdlib_call(e, *f, elementwise))
          return std::move(*out);
    }
  }
  if (e.fn_lib == Expr::Lib::UserDefined) {
    const mir::FunDef& udf = user_function(e);
    if (opts.extern_real && e.data_only &&
        mir::is_unsized(e, UnsizedLeaf::Real)) {
      Expr literal = e;
      double value = 0;
      if (literalize_locals(&literal) && opts.extern_real(literal, &value))
        return known_scalar(value, false);
    }
    return user_call(e, udf, false);
  }
  // A shape query reads the local's size, which a zero-size local takes
  // from the path that assigned it.
  const auto arg_shape = [&](const Expr& a) {
    if (a.kind == Expr::Var) {
      require_assigned(a.name);
      if (const Binding* b = find_local(a.name)) return b->val;
    }
    return expr(a);
  };
  const auto eval_shape_query = [&](const BuiltinSpec& q, const Expr& arg) {
    const Val v = arg_shape(arg);
    if (optional<Val> dq = try_dyn_shape_query(e, q, v)) return *dq;
    if (optional<Val> bq = try_bounded_shape_query(e, q, v)) return *bq;
    const vector<int64_t> extents = try_map_fn(e.name, false, [&] {
      return builtin_shape_query(
          q, shape_of(v, arg.unsized.leaf == UnsizedLeaf::Int));
    });
    if (q.shape_query != BuiltinShapeQueryKind::Dims)
      return known_scalar((double)extents.front(), true);
    return known_int_array(vector<long>(extents.begin(), extents.end()), {});
  };
  if (e.fn_lib == Expr::Lib::Internal) {
    if (e.name == "FnMakeArray" || e.name == "FnMakeRowVec")
      return make_array(e);
    if (e.name == "FnComplexScalar") return complex_scalar(e);
    if (e.name == "FnLength" && e.args.size() == 1)
      return eval_shape_query(
          *shaped_builtin_spec("size", 1, BuiltinShapePolicy::ShapeQuery),
          e.args[0]);
    refuse_cat("internal function ", e.name);
  }
  if (e.fn_suffix == mir::FnSuffix::Rng) return rng(e);
  if (skip_bounded_expr_ == &e) {
    skip_bounded_expr_ = nullptr;
  } else {
    if (optional<Val> dr = try_dyn_reduction(e)) return *dr;
    if (optional<Val> dl = try_dyn_linalg(e)) return *dl;
    if (optional<Val> de = try_dyn_elementwise(e)) return *de;
    if (optional<Val> br = try_bounded_reduction(e)) return *br;
    if (optional<Val> bl = try_bounded_linalg(e)) return *bl;
    if (optional<Val> be = try_bounded_elementwise(e)) return *be;
    if (optional<Val> red = ranged_reduction(e)) return *red;
    if (optional<Val> dot = dot_product_of_runtime_ranges(e)) return *dot;
    if (optional<Val> sl = runtime_slice_loop(e)) return *sl;
    // Catch reductions over mixed expressions containing runtime 1D slices
    // (e.g. sum(mu[2:] + z[idx+1:idx+n])) that ranged/slice loops declined.
    if (optional<Val> dr = try_dyn_reduction(e, true)) return *dr;
    if (optional<Val> br = try_bounded_reduction(e, true)) return *br;
  }
  CallableTransformSpec transform_spec;
  if (callable_transform(e.name, &transform_spec))
    return transform(e, transform_spec);
  if (e.args.size() == 1)
    if (const BuiltinSpec* q =
            shaped_builtin_spec(e.name, 1, BuiltinShapePolicy::ShapeQuery))
      return eval_shape_query(*q, e.args[0]);
  if (e.name == "eval" && e.args.size() == 1) return expr(e.args[0]);

  if (optional<Val> m = matrix_function(e)) return *m;
  const FunctionSpec* registered = function_spec(e);
  const BuiltinSpec* builtin =
      registered != nullptr ? registered->builtin() : nullptr;

  if (const BuiltinSpec* ctor = shaped_builtin_spec(
          e.name, e.args.size(), BuiltinShapePolicy::Constructor))
    return call_constructor(e, *ctor);

  if (const BuiltinSpec* slice = shaped_builtin_spec(
          e.name, e.args.size(), BuiltinShapePolicy::SliceView))
    return call_slice_view(e, *slice);

  const auto is_paired = shaped_builtin_spec(
      e.name, e.args.size(), BuiltinShapePolicy::PairedReduction);
  const auto is_grouped =
      is_paired ? nullptr
                : shaped_builtin_spec(e.name, e.args.size(),
                                      BuiltinShapePolicy::GroupedReduction);
  if (const BuiltinSpec* spec = is_paired ? is_paired : is_grouped) {
    const Val a = to_real(expr(e.args[0]));
    const Val b = spec->arity == 2 ? to_real(expr(e.args[1])) : a;
    check_unbounded(e.name, a);
    check_unbounded(e.name, b);
    if (is_paired) return paired_reduction(e, *spec, a, b);
    const BuiltinGroupedDotMap map = try_map_fn(e.name, false, [&] {
      return builtin_grouped_dot_map(*spec, shape_of(a, false),
                                     shape_of(b, false));
    });
    Val out;
    out.kind = function_view_kind(map.result.container);
    out.set_cap_len(map.groups);
    if (out.scalar() && out.static_len() != 1) out.kind = ViewKind::Vector;
    return kernel(OP_GROUP_DOT, {a, b}, out, 0, 0x3,
                  {(int32_t)map.groups, (int32_t)map.width,
                   (int32_t)map.group_stride, (int32_t)map.cell_stride},
                  e.name);
  }

  if (const BuiltinSpec* matrix = shaped_builtin_spec(
          e.name, e.args.size(), BuiltinShapePolicy::MatrixOp))
    return matrix_builtin(e, *matrix, nullptr);

  if (const BuiltinSpec* reduction =
          reduction_builtin_spec(e.name, e.args.size())) {
    builtin = nullptr;
    if (reduction->opcode != OP_SUM_VEC &&
        reduction->opcode != OP_LOG_SUM_EXP) {
      const Val a = to_real(expr(e.args[0]));
      check_unbounded(e.name, a);
      try_map_fn(e.name, true, [&] {
        (void)builtin_layout(*reduction, {shape_of(a, false)}, e.name,
                             any_autodiff(e));
      });
      const bool var_array = reduction->opcode == OP_VARIANCE &&
                             e.args[0].unsized.depth == 1 &&
                             autodiff(e.args[0]);
      // The mean of values without autodiff is compensated, so that
      // cancelling terms keep their remainder.
      const uint8_t variant =
          var_array ? kVarianceOfVarArray
          : reduction->opcode == OP_MEAN && !autodiff(e.args[0])
              ? (uint8_t)SumGrouping::Compensated
              : (uint8_t)SumGrouping::InOrder;
      if (opts.fold_reals && reduction->opcode == OP_MEAN && a.known &&
          a.static_len() > 0 && (int64_t)a.kv.size() == a.static_len())
        return known_scalar(reduce_row_value(ReduceOp::Sum, variant, 0,
                                             a.kv.data(), a.static_len()) /
                                static_cast<double>(a.static_len()),
                            false);
      return kernel(reduction->opcode, {a}, Val{}, variant,
                    reduction->activity_mask, {}, e.name);
    }
  }

  if (builtin != nullptr && builtin->shape != BuiltinShapePolicy::Predicate &&
      builtin->shape != BuiltinShapePolicy::Product &&
      builtin->shape != BuiltinShapePolicy::Solve && !matrix_division(e))
    return call_builtin(e, *builtin);

  if (const auto wiener = wiener_form(e.name, e.args.size())) {
    // As lower_funapp.cpp packs it: the real arguments, each either an actual
    // scalar or a container of one shared length (rejecting mismatched
    // non-scalar containers, including length-1 containers beside length N > 1,
    // matching Stan Math's check_consistent_sizes), then the precision.
    const int nargs = wiener->reals;
    vector<Val> args;
    for (int k = 0; k < nargs; ++k) args.push_back(to_real(expr(e.args[k])));
    int64_t lanes = 1;
    bool has_container = false;
    for (const Val& a : args) {
      if (!a.scalar()) {
        if (!has_container) {
          lanes = a.static_len();
          has_container = true;
        } else if (a.static_len() != lanes) {
          refuse_cat(e.name, ": arguments differ in length");
        }
      }
    }
    if (has_container && lanes == 0)
      for (const Val& a : args)
        if (a.scalar()) refuse_cat(e.name, ": arguments differ in length");
    int active = 0;
    vector<ValueId> parts;
    for (int k = 0; k < nargs; ++k) {
      if (autodiff(e.args[k])) active |= 1 << k;
      const ValueId mv = materialize(args[k]);
      parts.push_back(args[k].scalar() && lanes > 1
                          ? b_.broadcast(mv, Type::vec((int32_t)lanes))
                          : mv);
    }
    Val packed = make_vec_val(ViewKind::Vector, nargs * lanes);
    packed.v = b_.concat(parts);
    const Val precision = wiener->has_precision
                              ? to_real(expr(e.args[nargs]))
                              : known_scalar(wiener->default_precision, false);
    const bool propto_density =
        wiener->kind == WienerKind::Lpdf && propto_active(e);
    return kernel(OP_WIENER_PACKED_LPDF, {packed, precision}, Val{}, 0,
                  active ? 0x1 : 0,
                  {nargs, (int32_t)lanes, active, propto_density ? 1 : 0,
                   (int32_t)wiener->kind},
                  e.name);
  }
  if (registered != nullptr && registered->density() != nullptr)
    return density(e, *registered->density());

  {
    const BuiltinSpec* solve =
        shaped_builtin_spec(e.name, e.args.size(), BuiltinShapePolicy::Solve);
    if (solve == nullptr && matrix_division(e))
      solve =
          shaped_builtin_spec("mdivide_right", 2, BuiltinShapePolicy::Solve);
    if (solve != nullptr) return call_solve(e, *solve);
  }

  const mir::ExtremaCall extremum = mir::extrema_call(e);
  if (extremum.kind != mir::ExtremaKind::Legacy) return extrema(e, extremum);
  // stanc types an int min or max that it promotes (`real hi = max(d, 7);`)
  // as real; the call selects among the integers, and the promotion comes
  // after.
  if (e.promoted && e.fn_lib == Expr::Lib::StanLib &&
      (e.name == "min" || e.name == "max") &&
      mir::is_unsized(e, UnsizedLeaf::Real)) {
    mir::ExtremaCall integer;
    integer.kind =
        e.name == "max" ? mir::ExtremaKind::Max : mir::ExtremaKind::Min;
    if (e.args.size() == 2 && mir::is_unsized(e.args[0], UnsizedLeaf::Int) &&
        mir::is_unsized(e.args[1], UnsizedLeaf::Int))
      integer.surface = mir::ExtremaSurface::IntPair;
    else if (e.args.size() == 1 &&
             mir::extrema_container(e.args[0]) == mir::ExtremaSurface::IntArray)
      integer.surface = mir::ExtremaSurface::IntArray;
    if (integer.surface != mir::ExtremaSurface::Legacy)
      return to_real(extrema(e, integer));
  }

  if (e.name == "fma" && e.args.size() == 3) {
    const Val a = to_real(expr(e.args[0])), b = to_real(expr(e.args[1])),
              c = to_real(expr(e.args[2]));
    const Val* args[3] = {&a, &b, &c};
    Val shape = a;
    size_t first = 0;
    bool have_container = !a.scalar();
    for (size_t k = 0; k < 3; ++k) {
      const Val* x = args[k];
      check_unbounded(e.name, *x);
      if (x->kind == ViewKind::Array)
        refuse_cat("array arithmetic in ", e.name);
      if (x->scalar()) continue;
      if (have_container &&
          (shape.kind != x->kind || shape.static_len() != x->static_len() ||
           (shape.kind == ViewKind::Matrix &&
            (shape.static_rows() != x->static_rows() ||
             shape.static_cols() != x->static_cols())))) {
        const char n1[2] = {"xyz"[first], '\0'};
        const char n2[2] = {"xyz"[k], '\0'};
        defer_invalid(shape_mismatch_msg("fma", n1, val_extents(shape), n2,
                                         val_extents(*x)));
        return shape;
      }
      if (!have_container) first = k;
      have_container = true;
      shape = *x;
    }
    return with_value(shape,
                      b_.fma(materialize(a), materialize(b), materialize(c)));
  }
  if (e.name == "log_mix" && e.args.size() == 3) {
    const Val t = to_real(expr(e.args[0])), a = to_real(expr(e.args[1])),
              b = to_real(expr(e.args[2]));
    if (!t.scalar() || !a.scalar() || !b.scalar())
      refuse("log_mix on containers");
    const ValueId x = materialize(t), y = materialize(a), z = materialize(b);
    Type ty = Type::scalar();
    ty.flags =
        (uint8_t)((m_.type(x).flags | m_.type(y).flags | m_.type(z).flags) &
                  kStaticVar);
    return make_val(
        b_.emit1(OpKind::Ternary, (uint16_t)TernaryOp::LogMix, {x, y, z}, ty));
  }

  if (e.name == "zip_index" && e.args.size() == 3) {
    const Val mat = to_real(expr(e.args[0]));
    const Val ri = expr(e.args[1]);
    const Val ci = expr(e.args[2]);
    if (mat.kind != ViewKind::Matrix || ri.kind != ViewKind::Array ||
        ri.static_dims().size() != 1 || !ri.is_int ||
        ci.kind != ViewKind::Array || ci.static_dims().size() != 1 ||
        !ci.is_int)
      refuse_cat("zip_index", ": expected (matrix, array[] int, array[] int)");
    if (ri.static_len() != ci.static_len())
      defer_domain("zip_index: row and column index arrays must match in size");
    const int64_t n = std::min(ri.static_len(), ci.static_len());
    if (n == 0) return as_known_empty(make_vec_val(ViewKind::Vector, 0));
    const ValueId mv = materialize(mat);
    const ValueId rv = materialize(ri);
    const ValueId cv = materialize(ci);
    const ValueId one = b_.constant_i32(1);
    const ValueId rows_v = b_.constant_i32((int32_t)mat.static_rows());
    const vector<ValueId> loop_out = b_.for_loop(
        b_.constant_i32(0), b_.constant_i32((int32_t)(n - 1)),
        {b_.constant_vec(vector<double>((size_t)n, 0.0))},
        [&](ValueId k, const vector<ValueId>& cur) {
          const ValueId r1 = b_.check_index(
              b_.extract(rv, {k}), mat.static_rows(), "zip_index row index");
          const ValueId c1 = b_.check_index(
              b_.extract(cv, {k}), mat.static_cols(), "zip_index col index");
          const ValueId r0 = b_.binary(BinaryOp::ISub, r1, one);
          const ValueId c0 = b_.binary(BinaryOp::ISub, c1, one);
          const ValueId flat = b_.binary(
              BinaryOp::IAdd, b_.binary(BinaryOp::IMul, c0, rows_v), r0);
          const ValueId elem = b_.extract(mv, {flat});
          return vector<ValueId>{b_.insert(cur[0], {k}, elem)};
        });
    Val res = make_vec_val(ViewKind::Vector, n);
    res.v = loop_out[0];
    return res;
  }

  if (e.args.size() == 2) return call_binary_op(e);

  if ((e.name == "csr_extract_w" || e.name == "csr_extract_v" ||
       e.name == "csr_extract_u") &&
      e.args.size() == 1) {
    if (optional<CsrTriple> csr = extract_csr_expr(e.args[0], e.name))
      return e.name == "csr_extract_w"
                 ? make_csr_part_val(std::move(csr->w), false)
                 : make_csr_part_val(
                       std::move(e.name == "csr_extract_v" ? csr->v : csr->u),
                       true);
    refuse(csr_values_message(e.name));
  }

  if (e.args.size() == 1) return call_unary_op(e);
  refuse_cat("function ", e.name);
}

Val make_ctor_shape(FunctionContainerKind kind, int64_t len, bool is_int,
                    const vector<int64_t>& dims = {}) {
  Val out;
  out.set_cap_len(len);
  out.is_int = is_int;
  out.kind = view_of_container_kind(kind);
  if (out.kind == ViewKind::Matrix) {
    out.set_cap_rows(dims.size() >= 2 ? dims[0] : len);
    out.set_cap_cols(dims.size() >= 2 ? dims[1] : len);
  } else if (out.kind == ViewKind::Array) {
    out.set_cap_dims(dims.empty() ? vector<int64_t>{len} : dims);
  }
  return out;
}

Val Lowerer::call_linspaced_runtime(const Expr& e, const BuiltinSpec& ctor,
                                    int64_t n, const vector<Val>& arg_vals,
                                    bool integer_result) {
  const bool int_ctor = ctor.result == FunctionArgumentKind::Integer;
  const auto check_hi_ge_lo = [&](ValueId lo, ValueId hi) {
    return reject_if_args_pass(
        b_, b_.cmp(CmpOp::Lt, hi, lo), hi, MessageError::Domain,
        {e.name + ": high is ", ", but must be greater than or equal to ", ""},
        {hi, lo}, int_ctor);
  };
  ValueId low_v, high_v;
  if (int_ctor) {
    if (!arg_vals[1].is_int || !arg_vals[2].is_int)
      refuse_cat(e.name, ": bounds must be integers");
    low_v = materialize(arg_vals[1]);
    high_v = check_hi_ge_lo(low_v, materialize(arg_vals[2]));
  } else {
    const double inf = std::numeric_limits<double>::infinity();
    const auto check_fin = [&](ValueId v, const char* label) {
      const ValueId nonfin = b_.binary(
          BinaryOp::Or, b_.cmp(CmpOp::Ne, v, v),
          b_.cmp(CmpOp::Eq, b_.unary(UnaryOp::Fabs, v), b_.constant(inf)));
      return reject_if_args_pass(
          b_, nonfin, v, MessageError::Domain,
          {e.name + ": " + string(label) + " is ", ", but must be finite"}, {v},
          false);
    };
    low_v = check_fin(materialize(to_real(arg_vals[1])), "low");
    high_v = check_hi_ge_lo(
        low_v, check_fin(materialize(to_real(arg_vals[2])), "high"));
  }
  Val out = make_ctor_shape(ctor.constructor_container, n,
                            int_ctor ? integer_result : false);
  if (n == 0) {
    out.known = true;
    return out;
  }
  if (n == 1) {
    const ValueId v1 = int_ctor ? to_f64(b_, high_v) : high_v;
    out.v = b_.broadcast(v1, Type::vec(1));
    return out;
  }
  const ValueId nm1 = b_.constant_i32((int32_t)(n - 1));
  const ValueId zeros = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)n));
  if (int_ctor) {
    // Exact match with Eigen::VectorXi::LinSpaced(n, low, high).
    const ValueId nv = i32_k(b_, n);
    const ValueId diff = b_.binary(BinaryOp::ISub, high_v, low_v);
    const ValueId multiplier = b_.binary(BinaryOp::IDiv, diff, nm1);
    const ValueId abs_p1 =
        b_.binary(BinaryOp::IAdd, b_.unary(UnaryOp::IAbs, diff), c1());
    const ValueId denom =
        b_.select(b_.cmp(CmpOp::Eq, abs_p1, c0()), c1(), abs_p1);
    const ValueId signed_n = b_.select(b_.cmp(CmpOp::Ge, high_v, low_v), nv,
                                       b_.unary(UnaryOp::INeg, nv));
    const ValueId raw_divisor =
        b_.binary(BinaryOp::IDiv, i32_add(b_, signed_n, diff), denom);
    const ValueId use_divisor = b_.cmp(CmpOp::Lt, abs_p1, nv);
    const ValueId safe_divisor =
        b_.select(b_.cmp(CmpOp::Eq, raw_divisor, c0()), c1(), raw_divisor);
    out.v = for_one(b_, c0(), nm1, zeros, [&](ValueId k, ValueId carried) {
      const ValueId v_div =
          i32_add(b_, low_v, b_.binary(BinaryOp::IDiv, k, safe_divisor));
      const ValueId v_mul = b_.binary(BinaryOp::IAdd, low_v,
                                      b_.binary(BinaryOp::IMul, k, multiplier));
      return b_.insert(carried, {k},
                       to_f64(b_, b_.select(use_divisor, v_div, v_mul)));
    });
    return out;
  }
  // Exact match with Eigen::VectorXd::LinSpaced(n, low, high) + full AD.
  const ValueId step =
      b_.binary(BinaryOp::Div, b_.binary(BinaryOp::Sub, high_v, low_v),
                b_.constant((double)(n - 1)));
  const ValueId flip = b_.cmp(CmpOp::Lt, b_.unary(UnaryOp::Fabs, high_v),
                              b_.unary(UnaryOp::Fabs, low_v));
  out.v = for_one(b_, c0(), nm1, zeros, [&](ValueId k, ValueId carried) {
    const ValueId kf = to_f64(b_, k);
    const ValueId rem = to_f64(b_, b_.binary(BinaryOp::ISub, nm1, k));
    const ValueId v_flip = b_.select(
        b_.cmp(CmpOp::Eq, k, c0()), low_v,
        b_.binary(BinaryOp::Sub, high_v, b_.binary(BinaryOp::Mul, rem, step)));
    const ValueId v_norm = b_.select(
        b_.cmp(CmpOp::Eq, k, nm1), high_v,
        b_.binary(BinaryOp::Add, low_v, b_.binary(BinaryOp::Mul, kf, step)));
    return b_.insert(carried, {k}, b_.select(flip, v_flip, v_norm));
  });
  return out;
}

Val Lowerer::call_constructor(const Expr& e, const BuiltinSpec& ctor) {
  const auto make_ctor_shape = [&](int64_t len, bool is_int) {
    return ::stanli::ir::make_ctor_shape(ctor.constructor_container, len,
                                         is_int);
  };
  const auto defer_ctor_error = [&](const std::exception& error) -> Val {
    string msg = error.what();
    if (msg.rfind(e.name + ":", 0) != 0) msg = e.name + ": " + msg;
    deferred_error(message_error_of(error), msg);
    return empty_unsized_val(e.unsized, e.unsized.leaf == UnsizedLeaf::Int,
                             &ctor.constructor_container);
  };
  const bool integer_result = e.unsized.leaf == UnsizedLeaf::Int;
  const bool runtime_value_ctor =
      ctor.constructor == BuiltinConstructor::LinSpaced ||
      ctor.constructor == BuiltinConstructor::OneHot;
  const bool bounded_fill_ctor =
      (ctor.constructor == BuiltinConstructor::Zeros ||
       ctor.constructor == BuiltinConstructor::Ones) &&
      e.args.size() == 1 &&
      (ctor.constructor_container == FunctionContainerKind::Vector ||
       ctor.constructor_container == FunctionContainerKind::RowVector ||
       ctor.constructor_container == FunctionContainerKind::Array);
  vector<double> values;
  vector<Val> arg_vals;
  bool all_known = true;
  for (size_t k = 0; k < e.args.size(); ++k) {
    if (bounded_fill_ctor && !in_prepare_data_ &&
        !should_prefer_unroll(UnrollSite::BoundedDeclare)) {
      const Val nv = eval_extent_int(e.args[k]);
      if (!is_int_scalar(nv)) refuse_cat(e.name, ": extent must be an integer");
      if (!nv.known) {
        const optional<int64_t> hi = int_hi_of(nv);
        if (!hi || *hi < 0 || *hi > kMaxBoundedCap)
          refuse_unknown_int(
              "an extent or index is not an integer known at compile time" +
              brief(e.args[k]));
        const ValueId n_checked =
            check_bounded_dim(materialize(nv), *hi, (e.name + ": n").c_str());
        const ViewKind kind =
            view_of_container_kind(ctor.constructor_container);
        const double fv =
            ctor.constructor == BuiltinConstructor::Ones ? 1.0 : 0.0;
        return bounded_fill_scalar(kind, *hi, 0, n_checked, ValueId{},
                                   integer_result,
                                   known_scalar(fv, integer_result));
      }
      values.push_back(nv.kv[0]);
      arg_vals.push_back(nv);
      continue;
    }
    if (k == 0 || !runtime_value_ctor) {
      if (e.args[k].unsized.leaf == UnsizedLeaf::Int &&
          e.args[k].unsized.depth == 0) {
        const int64_t iv = int_of(e.args[k]);
        values.push_back((double)iv);
        arg_vals.push_back(known_scalar((double)iv, true));
        continue;
      }
      const Val v = expr(e.args[k]);
      if (!v.known || !v.scalar())
        refuse_cat(e.name, ": arguments must be known");
      values.push_back(v.kv[0]);
      arg_vals.push_back(v);
      continue;
    }
    const Val v = expr(e.args[k]);
    if (!v.scalar()) refuse_cat(e.name, ": arguments must be scalar");
    arg_vals.push_back(v);
    if (v.known) {
      values.push_back(v.kv[0]);
    } else {
      all_known = false;
      values.push_back(0.0);
    }
  }
  const auto check_ctor_domain = [&](const vector<double>& probe) {
    try {
      (void)evaluate_constructor_builtin(ctor, probe);
    } catch (const std::domain_error& error) {
      return optional<Val>(defer_ctor_error(error));
    }
    return optional<Val>();
  };
  if (!all_known && ctor.constructor == BuiltinConstructor::OneHot) {
    const int64_t n = (int64_t)values[0];
    if (n <= 0)
      if (auto err = check_ctor_domain({values[0], 1.0})) return *err;
    if (!arg_vals[1].is_int) refuse_cat(e.name, ": k must be an integer");
    const ValueId kv = materialize(arg_vals[1]);
    const ValueId checked_k = reject_if_args_pass(
        b_,
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, kv, c1()),
                  b_.cmp(CmpOp::Gt, kv, i32_k(b_, n))),
        kv, MessageError::Domain,
        {e.name + ": k is ",
         ", but must be in the interval [1, " + to_string(n) + "]"},
        {kv}, true);
    Val out = make_ctor_shape(n, integer_result);
    const ValueId zeros = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)n));
    const ValueId idx0 = i32_sub1(b_, checked_k);
    out.v = b_.insert(zeros, {idx0}, b_.constant(1.0));
    return out;
  }
  if (!all_known && ctor.constructor == BuiltinConstructor::LinSpaced) {
    const int64_t n = (int64_t)values[0];
    if (n < 0)
      if (auto err = check_ctor_domain({values[0], 0.0, 0.0})) return *err;
    return call_linspaced_runtime(e, ctor, n, arg_vals, integer_result);
  }
  ConstructorValue built;
  try {
    built = evaluate_constructor_builtin(ctor, values);
  } catch (const std::domain_error& error) {
    return defer_ctor_error(error);
  } catch (const std::invalid_argument& error) {
    return defer_ctor_error(error);
  }
  vector<double> vals = std::move(built.values);
  if (integer_result && vals.empty())
    for (int x : built.integers) vals.push_back(x);
  Val out =
      ir::make_ctor_shape(ctor.constructor_container, (int64_t)vals.size(),
                          integer_result, built.dimensions);
  out.known = true;
  out.kv = std::move(vals);
  return out;
}

Val Lowerer::call_slice_view(const Expr& e, const BuiltinSpec& slice) {
  const auto refuse_unknown_ext = [&](const Expr& ex) -> void {
    refuse_unknown_int(
        "an extent or index is not an integer known at compile time" +
        brief(ex));
  };
  const auto alias_val = [](Val dst, const Val& src, bool bounded) {
    dst.v = src.v;
    dst.known = src.known;
    dst.kv = src.kv;
    if (bounded) {
      dst.set_rt_rows(src.rt_rows());
      dst.set_rt_cols(ValueId{});
    }
    return dst;
  };
  const bool integer = e.unsized.leaf == UnsizedLeaf::Int;
  const Val a = expr(e.args[0]);
  Val b;
  BuiltinSliceMap map;
  const bool append = builtin_slice_is_append(slice.slice);
  if (optional<Val> ds = try_dyn_rep_append(e, slice, a)) return *ds;
  // A matrix slice whose row or column position is known only at run
  // time and whose extents are known: the static map at position 1,
  // shifted at run time, after Stan Math's checks of the positions.
  ValueId shift;
  try {
    if (append) {
      b = expr(e.args[1]);
      if (a.is_bounded() || b.is_bounded()) {
        const bool is_arr_app = slice.slice == BuiltinSlice::AppendArray;
        const bool by_row = slice.slice == BuiltinSlice::AppendRow;
        const auto is_s_or = [](const Val& v, ViewKind k) {
          return v.scalar() || v.kind == k;
        };
        const bool is_eigen_1d = !is_arr_app && !(a.scalar() && b.scalar()) &&
                                 (by_row ? (is_s_or(a, ViewKind::Vector) &&
                                            is_s_or(b, ViewKind::Vector))
                                         : (is_s_or(a, ViewKind::RowVector) &&
                                            is_s_or(b, ViewKind::RowVector)));
        const bool is_mat_app =
            !is_arr_app && !is_eigen_1d && !(a.scalar() && b.scalar()) &&
            (a.scalar() || is_vec_or_row(a.kind) ||
             a.kind == ViewKind::Matrix) &&
            (b.scalar() || is_vec_or_row(b.kind) || b.kind == ViewKind::Matrix);
        const auto elem_of = [&](const Val& v, ValueId off) {
          if (v.scalar()) {
            ValueId sv = materialize(integer ? v : to_real(v));
            return (v.is_int && integer) ? to_f64(b_, sv) : sv;
          }
          ValueId cv = materialize(integer ? v : to_real(v));
          return b_.extract(cv, {off});
        };
        if (is_eigen_1d || (is_arr_app && a.kind == ViewKind::Array &&
                            b.kind == ViewKind::Array && a.array_depth() == 1 &&
                            b.array_depth() == 1)) {
          const int64_t cap_a = a.scalar() ? 1 : a.cap_len();
          const int64_t cap_b = b.scalar() ? 1 : b.cap_len();
          const ValueId rt_a = a.scalar() ? c1() : active_len(a);
          const ValueId rt_b = b.scalar() ? c1() : active_len(b);
          const ValueId rt_tot = i32_add(b_, rt_a, rt_b);
          const ViewKind out_kind = is_arr_app ? ViewKind::Array
                                    : slice.slice == BuiltinSlice::AppendRow
                                        ? ViewKind::Vector
                                        : ViewKind::RowVector;
          const bool out_int = is_arr_app && integer;
          Val res = bounded_zero_container(out_kind, ViewKind::Flat, 0, 0,
                                           cap_a + cap_b, {}, out_int, rt_tot,
                                           ValueId{});
          res.v =
              bounded_1d_loop(b_, res.v, rt_a, [&](ValueId k, ValueId carried) {
                return b_.insert(carried, {k}, elem_of(a, k));
              });
          res.v =
              bounded_1d_loop(b_, res.v, rt_b, [&](ValueId k, ValueId carried) {
                return b_.insert(carried, {i32_add(b_, rt_a, k)},
                                 elem_of(b, k));
              });
          return res;
        }
        if (is_mat_app) {
          const auto mat_rc = [&](const Val& v) -> pair<ValueId, ValueId> {
            if (v.kind == ViewKind::Matrix)
              return {active_rows(v), active_cols(v)};
            if (v.kind == ViewKind::RowVector) return {c1(), active_len(v)};
            if (v.scalar()) return {c1(), c1()};
            return {active_len(v), c1()};
          };
          const pair<ValueId, ValueId> rca = mat_rc(a);
          const pair<ValueId, ValueId> rcb = mat_rc(b);
          const ValueId ra = rca.first, ca = rca.second;
          const ValueId rb = rcb.first, cb = rcb.second;
          const ValueId match_ext =
              by_row ? reject_if_args_pass(
                           b_, b_.cmp(CmpOp::Ne, ca, cb), ca,
                           MessageError::InvalidArgument,
                           {e.name + ": columns of A (", ") and columns of B (",
                            ") must match in size"},
                           {ca, cb}, true)
                     : reject_if_args_pass(
                           b_, b_.cmp(CmpOp::Ne, ra, rb), ra,
                           MessageError::InvalidArgument,
                           {e.name + ": rows of A (", ") and rows of B (",
                            ") must match in size"},
                           {ra, rb}, true);
          const int64_t a_r = a.kind == ViewKind::Matrix   ? a.cap_rows()
                              : a.kind == ViewKind::Vector ? a.cap_len()
                                                           : 1;
          const int64_t a_c = a.kind == ViewKind::Matrix      ? a.cap_cols()
                              : a.kind == ViewKind::RowVector ? a.cap_len()
                                                              : 1;
          const int64_t b_r = b.kind == ViewKind::Matrix   ? b.cap_rows()
                              : b.kind == ViewKind::Vector ? b.cap_len()
                                                           : 1;
          const int64_t b_c = b.kind == ViewKind::Matrix      ? b.cap_cols()
                              : b.kind == ViewKind::RowVector ? b.cap_len()
                                                              : 1;
          const int64_t max_r = by_row ? a_r + b_r : std::max(a_r, b_r);
          const int64_t max_c = by_row ? std::max(a_c, b_c) : a_c + b_c;
          const ValueId rt_r = by_row ? i32_add(b_, ra, rb) : match_ext;
          const ValueId rt_c = by_row ? match_ext : i32_add(b_, ca, cb);
          Val res = bounded_zero_container(ViewKind::Matrix, ViewKind::Flat,
                                           max_r, max_c, max_r * max_c, {},
                                           false, rt_r, rt_c);
          const ValueId out_ld = i32_k(b_, max_r);
          const ValueId a_ld = i32_k(b_, a_r);
          const ValueId b_ld = i32_k(b_, b_r);
          res.v = bounded_mat_2d_loop(
              b_, res.v, ra, ca, [&](ValueId i, ValueId j, ValueId inner_c) {
                return b_.insert(inner_c, {mat_offset_2d(b_, i, j, out_ld)},
                                 elem_of(a, mat_offset_2d(b_, i, j, a_ld)));
              });
          res.v = bounded_mat_2d_loop(
              b_, res.v, rb, cb, [&](ValueId i, ValueId j, ValueId inner_c) {
                const ValueId oi = by_row ? i32_add(b_, ra, i) : i;
                const ValueId oj = by_row ? j : i32_add(b_, ca, j);
                return b_.insert(inner_c, {mat_offset_2d(b_, oi, oj, out_ld)},
                                 elem_of(b, mat_offset_2d(b_, i, j, b_ld)));
              });
          return res;
        }
        refuse_cat(e.name, ": unsupported operation on bounded container");
      }
      map =
          builtin_append_map(slice, shape_of(a, integer), shape_of(b, integer));
    } else {
      const bool is_rep_ctor = slice.slice == BuiltinSlice::RepVector ||
                               slice.slice == BuiltinSlice::RepRowVector ||
                               slice.slice == BuiltinSlice::RepMatrix ||
                               slice.slice == BuiltinSlice::RepArray;
      const bool try_bounded_rep =
          is_rep_ctor && !in_prepare_data_ &&
          !should_prefer_unroll(UnrollSite::BoundedDeclare);
      vector<int64_t> indexes;
      vector<Val> runtime(e.args.size() - 1);
      bool all_known = true;
      if (try_bounded_rep) {
        vector<Val> ext_vals;
        bool any_dyn =
            slice.slice == BuiltinSlice::RepMatrix && e.args.size() == 2 &&
            a.is_bounded() &&
            (a.kind == ViewKind::Vector || a.kind == ViewKind::RowVector);
        for (size_t k = 1; k < e.args.size(); ++k) {
          const Val v = eval_extent_int(e.args[k]);
          if (!is_int_scalar(v)) refuse_unknown_ext(e.args[k]);
          ext_vals.push_back(v);
          if (!v.known) any_dyn = true;
        }
        if (!any_dyn) {
          for (const Val& v : ext_vals) indexes.push_back((long)v.kv[0]);
        } else {
          const auto checked_ext =
              [&](size_t arg_i, const char* lbl) -> pair<int64_t, ValueId> {
            const auto ext = eval_bounded_ext(e.args[arg_i], lbl, true,
                                              &ext_vals[arg_i - 1]);
            return {ext->first,
                    ext->second.valid() ? ext->second : i32_k(b_, ext->first)};
          };
          const auto check_mat_cap = [&](int64_t r, int64_t c) {
            if (r > 0 && c > kMaxBoundedCap / r)
              refuse_unknown_int("bounded matrix capacity exceeds limit");
          };
          if ((slice.slice == BuiltinSlice::RepVector ||
               slice.slice == BuiltinSlice::RepRowVector ||
               slice.slice == BuiltinSlice::RepArray) &&
              e.args.size() == 2 && a.scalar()) {
            const bool is_arr = slice.slice == BuiltinSlice::RepArray;
            const ViewKind kind = slice.slice == BuiltinSlice::RepVector
                                      ? ViewKind::Vector
                                  : slice.slice == BuiltinSlice::RepRowVector
                                      ? ViewKind::RowVector
                                      : ViewKind::Array;
            const auto [cap, n_c] =
                checked_ext(1, is_arr ? "rep_array: n" : "rep_vector: n");
            return bounded_fill_scalar(kind, cap, 0, n_c, ValueId{},
                                       is_arr && integer, a);
          }
          if (slice.slice == BuiltinSlice::RepMatrix && e.args.size() == 3 &&
              a.scalar()) {
            const auto [cap_r, r_c] = checked_ext(1, "rep_matrix: rows");
            const auto [cap_c, c_c] = checked_ext(2, "rep_matrix: cols");
            check_mat_cap(cap_r, cap_c);
            return bounded_fill_scalar(ViewKind::Matrix, cap_r, cap_c, r_c, c_c,
                                       false, a);
          }
          if (slice.slice == BuiltinSlice::RepMatrix && e.args.size() == 2 &&
              is_vec_or_row(a.kind)) {
            const bool by_rows = a.kind == ViewKind::RowVector;
            const auto [cap_cnt, cnt_c] = checked_ext(
                1, by_rows ? "rep_matrix: rows" : "rep_matrix: cols");
            const int64_t max_r = by_rows ? cap_cnt : a.cap_len();
            const int64_t max_c = by_rows ? a.cap_len() : cap_cnt;
            check_mat_cap(max_r, max_c);
            const ValueId rt_r = by_rows ? cnt_c : active_len(a);
            const ValueId rt_c = by_rows ? active_len(a) : cnt_c;
            const ValueId av = materialize(to_real(a));
            return fill_bounded_mat_2d(
                max_r, max_c, rt_r, rt_c, false, [&](ValueId i, ValueId j) {
                  return b_.extract(av, {by_rows ? j : i});
                });
          }
          refuse_unknown_ext(e);
        }
      } else {
        for (size_t k = 1; k < e.args.size(); ++k) {
          if (!slice_position_axis(slice.slice, k - 1)) {
            indexes.push_back(int_of(e.args[k]));
            continue;
          }
          const Val v = expr(e.args[k]);
          if (v.known && v.is_int && v.scalar()) {
            indexes.push_back((long)v.kv[0]);
            continue;
          }
          if (!is_int_scalar(v)) refuse_unknown_ext(e.args[k]);
          runtime[k - 1] = v;
          indexes.push_back(1);
          all_known = false;
        }
      }
      const FunctionArgumentShape in_shape =
          a.is_bounded() ? cap_shape_of(a, integer) : shape_of(a, integer);
      if (all_known) {
        map = builtin_slice_map(slice, in_shape, indexes);
      } else {
        // The known positions join the runtime ones, so that Stan Math's
        // checks of all of them run in its order and the static map at
        // position 1 checks only the extents.
        for (size_t k = 0; k < runtime.size(); ++k) {
          if (runtime[k].v.valid() || !slice_position_axis(slice.slice, k))
            continue;
          runtime[k].v = i32_k(b_, indexes[k]);
          indexes[k] = 1;
        }
        try {
          map = builtin_slice_map(slice, in_shape, indexes);
        } catch (const std::exception&) {
          // An extent fails a check that a position check might
          // precede.
          refuse_unknown_int(e.name + ": extents with a runtime position");
        }
        shift = slice_position_shift(e.name, slice.slice, a, indexes, runtime);
      }
    }
  } catch (const Refuse&) {
    throw;
  } catch (const std::logic_error& error) {
    if (!dynamic_cast<const std::domain_error*>(&error) &&
        !dynamic_cast<const std::out_of_range*>(&error) &&
        !dynamic_cast<const std::invalid_argument*>(&error))
      refuse_fn(e.name, error.what());
    // Stan Math throws when the call runs, which in a region may be never;
    // until then the value is an empty container of the declared type.
    deferred_error(message_error_of(error), error.what());
    return empty_unsized_val(e.unsized, integer, nullptr);
  } catch (const std::exception& error) {
    refuse_fn(e.name, error.what());
  }
  Val out = shaped(Val{}, map.result);
  out.is_int = integer;
  if (out.scalar()) out.set_cap_len(1);
  if (a.is_bounded() || (append && b.is_bounded())) {
    if (map.kind == BuiltinSliceMap::Kind::Transpose) {
      if (is_vec_or_row(a.kind)) return alias_val(out, a, true);
      if (a.kind == ViewKind::Matrix && out.kind == ViewKind::Matrix) {
        const ValueId rt_r = active_rows(a), rt_c = active_cols(a);
        Val t = bounded_zero_container(
            ViewKind::Matrix, ViewKind::Flat, a.cap_cols(), a.cap_rows(),
            a.cap_cols() * a.cap_rows(), {}, a.is_int, rt_c, rt_r);
        if (a.cap_len() == 0) return t;
        const ValueId av = materialize(a);
        const ValueId src_ld = i32_k(b_, a.cap_rows());
        const ValueId dst_ld = i32_k(b_, a.cap_cols());
        t.v = bounded_mat_2d_loop(
            b_, t.v, rt_r, rt_c, [&](ValueId i, ValueId j, ValueId inner_c) {
              return b_.insert(
                  inner_c, {mat_offset_2d(b_, j, i, dst_ld)},
                  b_.extract(av, {mat_offset_2d(b_, i, j, src_ld)}));
            });
        return t;
      }
    }
    if (builtin_slice_is_reshape(slice.slice) &&
        map.kind == BuiltinSliceMap::Kind::Contiguous &&
        map.count == a.cap_len() && a.kind != ViewKind::Matrix &&
        out.kind != ViewKind::Matrix)
      return alias_val(out, a, true);
    refuse_cat(e.name, ": unsupported operation on bounded container");
  }
  if (builtin_slice_is_reshape(slice.slice) &&
      map.kind == BuiltinSliceMap::Kind::Contiguous &&
      map.count == a.static_len())
    return alias_val(out, a, false);
  const auto source_cell = [&](int64_t k) -> int64_t {
    switch (map.kind) {
      case BuiltinSliceMap::Kind::Contiguous:
        return map.offset + k;
      case BuiltinSliceMap::Kind::Strided:
        return map.offset + k * map.stride;
      case BuiltinSliceMap::Kind::Transpose: {
        const int64_t rows = map.result.dimensions[0];
        const int64_t cols = map.result.dimensions[1];
        return k / rows + cols * (k % rows);
      }
      case BuiltinSliceMap::Kind::Gather:
        break;
    }
    return map.gather[(size_t)k];
  };
  Val src = a;
  if (append) {
    src.kind = ViewKind::Vector;
    src.set_cap_len(a.static_len() + b.static_len());
    if (a.known && b.known) {
      src.kv.insert(src.kv.end(), b.kv.begin(), b.kv.end());
    } else {
      src = with_value(src, concat_real_vals({a, b}, true));
    }
  }
  Selection sel;
  for (int64_t k = 0; k < map.count; ++k) sel.offsets.push_back(source_cell(k));
  sel.shift = shift;
  sel.shape = out;
  sel.collapsed = out.scalar();
  if (src.scalar()) {
    // A one-cell source (a scalar argument): every cell repeats it.
    if (src.known) {
      out.known = true;
      out.kv.assign((size_t)map.count, src.kv[0]);
      if (out.scalar()) out.kv.resize(1);
      return out;
    }
    if (out.scalar()) {
      out.v = src.v;
      return out;
    }
    ValueId x = materialize(to_real(src));
    out.v = b_.broadcast(x, Type::vec((int32_t)map.count));
    return out;
  }
  return gather(src, sel);
}

Val Lowerer::call_builtin(const Expr& e, const BuiltinSpec& builtin) {
  if (builtin.shape == BuiltinShapePolicy::Ordering)
    return builtin_kernel(e, builtin);
  const bool integer = builtin.result == FunctionArgumentKind::Integer;
  const uint16_t op = builtin.opcode;
  // sort_asc and sort_desc of integers: the ordering kernel.
  if (integer && op == OP_ORDERING) return builtin_kernel(e, builtin);
  // The arguments that the branches below lower, for builtin_kernel.
  vector<Val> lowered;
  if (e.args.size() == 1) {
    const Val a = expr(e.args[0]);
    lowered = {a};
    if (op == OP_TO_INT) {
      if (a.is_int) return a;
      if (a.known && a.scalar())
        return fold_or_defer(
            [&] {
              return (double)evaluate_real_to_integer_builtin(builtin, a.kv[0]);
            },
            true);
      // The graph's kernel: stan::math::to_int, with its message.
      Val out = with_value(a, ValueId{});
      out.is_int = true;
      return kernel(OP_TO_INT, {a}, out, 0, 0x0, {}, "to_int");
    }
    if (integer) {
      if (op == OP_NEG) return elementwise_unary(UnaryOp::INeg, 0, a, true);
      if (op == OP_ABS) return elementwise_unary(UnaryOp::IAbs, 0, a, true);
      refuse_cat("integer function ", e.name);
    }
    // A double container's log is Eigen's packet log in Stan Math
    // (packet_unary.hpp); a var's is libm's, element by element.
    if (op == OP_LOGV && !a.scalar() && a.static_len() > 1 &&
        !autodiff(e.args[0])) {
      int64_t unit = a.static_len();
      if (a.kind == ViewKind::Array && !a.static_dims().empty()) {
        const size_t rank = leaf_rank(a.leaf);
        const size_t from = rank == 0 ? a.static_dims().size() - 1
                                      : (a.static_dims().size() >= rank
                                             ? a.static_dims().size() - rank
                                             : 0);
        unit = 1;
        for (size_t d = from; d < a.static_dims().size(); ++d)
          unit *= a.static_dims()[d];
        if (unit <= 0 || a.static_len() % unit != 0) unit = a.static_len();
      }
      return kernel(op, {to_real(a)}, with_value(to_real(a), ValueId{}),
                    kPacketUnaryVariant, 0x0, {(int32_t)unit}, e.name);
    }
    static constexpr struct {
      uint16_t op;
      UnaryOp u;
      uint16_t aux;
    } kUnaryMap[] = {
        {OP_NEG, UnaryOp::Neg, 0},
        {OP_EXPV, UnaryOp::Exp, 0},
        {OP_LOGV, UnaryOp::Log, 0},
        {OP_SQRT, UnaryOp::Sqrt, 0},
        {OP_SQUARE, UnaryOp::Square, 0},
        {OP_INV, UnaryOp::Inv, 0},
        {OP_ABS, UnaryOp::Fabs, 0},
        {OP_INV_LOGIT, UnaryOp::InvLogit, 0},
        {OP_LOG1M, UnaryOp::Log1m, 0},
        {OP_TANHV, UnaryOp::Tanh, 0},
        // Table rows whose value and pullback are a native op's, bit for bit.
        // log1p keeps Stan Math's domain check (aux kLog1pChecked).
        {OP_LOG1P, UnaryOp::Log1p, kLog1pChecked},
        {OP_EXPM1, UnaryOp::Expm1, 0},
        {OP_SIN, UnaryOp::Sin, 0},
        {OP_COS, UnaryOp::Cos, 0},
        {OP_TAN, UnaryOp::Tan, 0},
        {OP_ASIN, UnaryOp::Asin, 0},
        {OP_ACOS, UnaryOp::Acos, 0},
        {OP_ATAN, UnaryOp::Atan, 0},
        {OP_SINH, UnaryOp::Sinh, 0},
        {OP_COSH, UnaryOp::Cosh, 0},
        {OP_ERF, UnaryOp::Erf, 0},
        {OP_ERFC, UnaryOp::Erfc, 0},
        {OP_LGAMMA, UnaryOp::Lgamma, 0},
        {OP_DIGAMMA, UnaryOp::Digamma, 0},
        {OP_LOG1P_EXP, UnaryOp::Log1pExp, 0},
        {OP_PHI, UnaryOp::Phi, 0},
        {OP_INV_PHI, UnaryOp::InvPhi, 0},
    };
    for (const auto& entry : kUnaryMap)
      if (op == entry.op)
        return elementwise_unary(entry.u, entry.aux, a, false);
    if (is_table_unary(op))
      return elementwise_unary(UnaryOp::Table, op, a, false);
  } else if (e.args.size() == 2) {
    const Val a = expr(e.args[0]), b = expr(e.args[1]);
    lowered = {a, b};
    optional<BinaryOp> bop;
    uint8_t law = 0;
    static constexpr struct {
      uint16_t op;
      BinaryOp real_op;
      BinaryOp int_op;
    } kBinMap[] = {
        {OP_ADD, BinaryOp::Add, BinaryOp::IAdd},
        {OP_SUB, BinaryOp::Sub, BinaryOp::ISub},
        {OP_MUL, BinaryOp::Mul, BinaryOp::IMul},
        {OP_DIV, BinaryOp::Div, BinaryOp::IDiv},
        {OP_LSE2, BinaryOp::LogSumExp, BinaryOp::LogSumExp},
        {OP_LOG_DIFF_EXP, BinaryOp::LogDiffExp, BinaryOp::LogDiffExp},
        {OP_LMULTIPLY, BinaryOp::MultiplyLog, BinaryOp::MultiplyLog},
        {OP_ATAN2, BinaryOp::Atan2, BinaryOp::Atan2},
        {OP_HYPOT, BinaryOp::Hypot, BinaryOp::Hypot},
    };
    if (op == OP_POW) {
      if (autodiff(e.args[0]) && !autodiff(e.args[1]))
        if (optional<Val> r = var_pow(a, b)) return *r;
      bop = BinaryOp::Pow;
      law =
          mir::pow_zero_base_law(e.args[0], e.args[1], var_operand(e.args[1]));
    } else if (op == OP_FMAX || op == OP_FMIN) {
      bop = op == OP_FMAX ? BinaryOp::Fmax : BinaryOp::Fmin;
      law = var_operand_pair_mask(e);
    } else {
      for (const auto& entry : kBinMap)
        if (op == entry.op) {
          bop = integer ? entry.int_op : entry.real_op;
          break;
        }
    }
    // Scalar lbeta is one op. Stan Math's lbeta checks that both
    // arguments are nonnegative, so it may throw until prove_no_throw
    // shows that they are.
    if (op == OP_LBETA && a.scalar() && b.scalar() && !(a.known && b.known)) {
      const ValueId x = materialize(to_real(a)), y = materialize(to_real(b));
      Type out = Type::scalar(Elem::F64);
      out.flags = (uint8_t)((m_.type(x).flags | m_.type(y).flags) & kStaticVar);
      return with_value(to_real(a),
                        b_.emit1(OpKind::Binary, (uint16_t)BinaryOp::Lbeta,
                                 {x, y}, out, 0, 0, kMayThrow));
    }
    if (bop) {
      // A vectorized binary builtin of arrays (pow, fmin, log_sum_exp,
      // ...) is elementwise over the flat values, as for a vector: both
      // operands have one shape, or one is a scalar.
      if (!a.scalar() && !b.scalar() && !same_shape(a, b))
        return view_mismatch(e, a, b);
      if (integer && a.known && b.known && a.scalar() && b.scalar() &&
          (op == OP_DIV || op == OP_ADD || op == OP_SUB || op == OP_MUL))
        return fold_or_defer(
            [&] {
              return (double)evaluate_integer_binary_builtin(op, (int)a.kv[0],
                                                             (int)b.kv[0]);
            },
            true);
      return elementwise_binary(*bop, a, b, law, integer);
    }
    if (integer && a.known && b.known)
      return int_elementwise(a, &b, [&](const Val& x, const Val* y) {
        return fold_or_defer(
            [&] {
              return (double)evaluate_integer_binary_builtin(
                  builtin, (int)x.kv[0], (int)y->kv[0]);
            },
            true);
      });
  }
  return builtin_kernel(e, builtin, lowered.empty() ? nullptr : &lowered);
}

Val Lowerer::call_solve(const Expr& e, const BuiltinSpec& solve) {
  vector<Val> args = eval_real_args(e);
  BuiltinSolveMap map;
  try {
    map = builtin_solve_map(solve, shape_of(args[0], false),
                            shape_of(args[1], false));
  } catch (const std::invalid_argument& error) {
    // Every overload of Stan Math's mdivide_left_tri_low runs
    // check_square(A) first, so the error comes when the call runs,
    // which may be never; the dividend stands in for the result. The
    // other solves name their arguments differently across overloads
    // and still refuse.
    const Val& a = args[0];
    if (e.name == "mdivide_left_tri_low" && a.kind == ViewKind::Matrix &&
        a.static_rows() != a.static_cols()) {
      defer_invalid(
          "mdivide_left_tri_low: Expecting a square matrix; "
          "rows of A (" +
          to_string(a.static_rows()) + ") and columns of A (" +
          to_string(a.static_cols()) + ") must match in size");
      return args[1];
    }
    refuse_fn(e.name, error.what());
  }
  const size_t dividend = solve.solve_left ? 1 : 0;
  const bool divisor_active = var_operand(e.args[1 - dividend]);
  const bool dividend_active = var_operand(e.args[dividend]);
  const bool dm = args[dividend].kind == ViewKind::Matrix;
  Val out = shaped(Val{}, map.result);
  const uint8_t variant =
      (uint8_t)(((divisor_active || dividend_active) ? 1u : 0u) |
                (dm ? 0u : 2u) | (divisor_active ? 4u : 0u) |
                (dividend_active ? 8u : 0u));
  return kernel(solve.opcode, args, out, variant, solve.activity_mask,
                {(int32_t)map.order, (int32_t)map.columns}, e.name);
}

Val Lowerer::call_binary_op(const Expr& e) {
  const bool integer = mir::is_unsized(e, UnsizedLeaf::Int);
  if ((e.name == "Times__" || e.name == "multiply") &&
      !mir::language_scalar(e.args[0]) && !mir::language_scalar(e.args[1])) {
    const Val a = to_real(expr(e.args[0])), b = to_real(expr(e.args[1]));
    check_unbounded(e.name, a);
    check_unbounded(e.name, b);
    BuiltinProductMap map;
    try {
      map = builtin_product_map(shape_of(a, false), shape_of(b, false));
    } catch (const std::invalid_argument& error) {
      // After an error that this region always throws first (an earlier
      // size mismatch, whose stand-in result can give this product the
      // wrong shape), the product never runs, as in Stan: it takes a
      // stand-in of the shape that its operands' kinds give. Outside a
      // whole-model log_prob/write_array (standalone functions and
      // prepare_data), defer StanMathError to runtime so preceding prints
      // flush first.
      if (!unreachable()) {
        if (!whole_model_ && dynamic_cast<const StanMathError*>(&error))
          defer_invalid(error.what());
        else
          refuse(builtin_error_message(e.name, error));
      }
      const int64_t rows =
          a.kind == ViewKind::Matrix ? a.static_rows() : a.static_len();
      const int64_t cols =
          b.kind == ViewKind::Matrix ? b.static_cols() : b.static_len();
      Val out = a.kind == ViewKind::RowVector && b.kind == ViewKind::Vector
                    ? known_scalar(0.0, false)
                : b.kind == ViewKind::Vector
                    ? make_vec_val(ViewKind::Vector, rows)
                : a.kind == ViewKind::RowVector
                    ? make_vec_val(ViewKind::RowVector, cols)
                    : make_matrix_val(rows, cols);
      return filler(out);
    }
    Val out = shaped(Val{}, map.result);
    if (out.scalar()) out.set_cap_len(1);
    if (map.kind == BuiltinProductMap::Kind::Inner)
      return kernel(OP_DOT, {a, b}, out, !any_autodiff(e) ? kDotEigen : 0, 0x3,
                    {}, e.name);
    if (map.kind == BuiltinProductMap::Kind::MatVec &&
        !var_operand(e.args[0]) && b.kind == ViewKind::Vector)
      return kernel(OP_MATVEC, {a, b}, out, 0, 0x2,
                    {(int32_t)map.m, (int32_t)map.k}, e.name);
    return kernel(OP_GEMM, {a, b}, out, 0, 0x3,
                  {(int32_t)map.m, (int32_t)map.k, (int32_t)map.n}, e.name);
  }
  if (e.name == "diag_pre_multiply" || e.name == "diag_post_multiply") {
    // Stan Math's own expressions (OP_DIAG_MULTIPLY), which keep its
    // grouping of the reverse-mode row or column sums.
    const bool pre = e.name == "diag_pre_multiply";
    const Val a = to_real(expr(e.args[0])), b = to_real(expr(e.args[1]));
    const Val& v = pre ? a : b;
    const Val& m = pre ? b : a;
    if (v.scalar() || v.kind == ViewKind::Array || v.kind == ViewKind::Matrix ||
        m.kind != ViewKind::Matrix)
      refuse_cat(e.name, " of these types");
    if ((pre ? m.static_rows() : m.static_cols()) != v.static_len())
      refuse_cat(e.name, ": the vector and the matrix do not conform");
    Val out = make_matrix_val(m.static_rows(), m.static_cols());
    const uint8_t mask = (uint8_t)((autodiff(e.args[0]) ? 1 : 0) |
                                   (autodiff(e.args[1]) ? 2 : 0));
    return kernel(OP_DIAG_MULTIPLY, {a, b}, out, pre ? 0 : 1, mask,
                  {(int32_t)m.static_rows(), (int32_t)m.static_cols()}, e.name);
  }
  const Val a = expr(e.args[0]), b = expr(e.args[1]);
  if (const BuiltinSpec* pred =
          shaped_builtin_spec(e.name, 2, BuiltinShapePolicy::Predicate)) {
    static constexpr pair<BuiltinPredicate, CmpOp> kPredCmp[] = {
        {BuiltinPredicate::Gt, CmpOp::Gt}, {BuiltinPredicate::Gte, CmpOp::Ge},
        {BuiltinPredicate::Lt, CmpOp::Lt}, {BuiltinPredicate::Lte, CmpOp::Le},
        {BuiltinPredicate::Eq, CmpOp::Eq}, {BuiltinPredicate::Neq, CmpOp::Ne},
    };
    for (const auto& entry : kPredCmp)
      if (pred->predicate == entry.first) return compare(entry.second, a, b);
    if (pred->predicate == BuiltinPredicate::And ||
        pred->predicate == BuiltinPredicate::Or) {
      const bool is_and = pred->predicate == BuiltinPredicate::And;
      const Val x = compare(CmpOp::Ne, a, known_scalar(0, true));
      const Val y = compare(CmpOp::Ne, b, known_scalar(0, true));
      if (x.known && y.known)
        return known_scalar((is_and ? (x.kv[0] != 0 && y.kv[0] != 0)
                                    : (x.kv[0] != 0 || y.kv[0] != 0))
                                ? 1
                                : 0,
                            true);
      return make_val(
          to_i32(b_, b_.binary(is_and ? BinaryOp::And : BinaryOp::Or, as_i1(x),
                               as_i1(y))),
          true);
    }
  }
  if (a.kind == ViewKind::Array || b.kind == ViewKind::Array)
    refuse_cat("array arithmetic in ", e.name);
  if (!a.scalar() && !b.scalar() && !same_shape(a, b))
    return view_mismatch(e, a, b);
  optional<BinaryOp> op;
  uint8_t law = 0;
  static constexpr struct {
    string_view name;
    BinaryOp real_op;
    BinaryOp int_op;
  } kBinOps[] = {
      {"Plus__", BinaryOp::Add, BinaryOp::IAdd},
      {"add", BinaryOp::Add, BinaryOp::IAdd},
      {"Minus__", BinaryOp::Sub, BinaryOp::ISub},
      {"subtract", BinaryOp::Sub, BinaryOp::ISub},
      {"Times__", BinaryOp::Mul, BinaryOp::IMul},
      {"EltTimes__", BinaryOp::Mul, BinaryOp::IMul},
      {"multiply", BinaryOp::Mul, BinaryOp::IMul},
      {"elt_multiply", BinaryOp::Mul, BinaryOp::IMul},
      {"Divide__", BinaryOp::Div, BinaryOp::IDiv},
      {"EltDivide__", BinaryOp::Div, BinaryOp::IDiv},
      {"divide", BinaryOp::Div, BinaryOp::IDiv},
      {"elt_divide", BinaryOp::Div, BinaryOp::IDiv},
      {"log_sum_exp", BinaryOp::LogSumExp, BinaryOp::LogSumExp},
      {"log_diff_exp", BinaryOp::LogDiffExp, BinaryOp::LogDiffExp},
  };
  if (e.name == "IntDivide__" || e.name == "Modulo__" || e.name == "modulus" ||
      (e.name == "Divide__" && a.is_int && b.is_int && a.scalar() &&
       b.scalar())) {
    // Integer operators: stanc types a promoted result as real, but the
    // operation is on the integers, and the promotion comes after.
    if (!a.is_int || !b.is_int) refuse_cat(e.name, " of a real operand");
    const bool is_mod = e.name == "Modulo__" || e.name == "modulus";
    const Val r = elementwise_binary(is_mod ? BinaryOp::IMod : BinaryOp::IDiv,
                                     a, b, 0, true);
    return integer ? r : to_real(r);
  }
  if (e.name == "Pow__" || e.name == "pow") {
    op = BinaryOp::Pow;
    law = mir::pow_zero_base_law(e.args[0], e.args[1], var_operand(e.args[1]));
  } else if (e.name == "fmax" || e.name == "fmin") {
    op = e.name == "fmax" ? BinaryOp::Fmax : BinaryOp::Fmin;
    law = var_operand_pair_mask(e);
  } else {
    for (const auto& entry : kBinOps)
      if (e.name == entry.name) {
        op = integer ? entry.int_op : entry.real_op;
        break;
      }
  }
  if (op) {
    const bool int_op = *op == BinaryOp::IAdd || *op == BinaryOp::ISub ||
                        *op == BinaryOp::IMul || *op == BinaryOp::IDiv ||
                        *op == BinaryOp::IMod;
    if (int_op && !integer) refuse("integer operator on reals");
    if (*op == BinaryOp::Pow && autodiff(e.args[0]) && !autodiff(e.args[1]))
      if (optional<Val> r = var_pow(a, b)) return *r;
    return elementwise_binary(*op, a, b, law, int_op);
  }
  refuse_cat("function ", e.name);
}

Val Lowerer::call_unary_op(const Expr& e) {
  const bool integer = mir::is_unsized(e, UnsizedLeaf::Int);
  const Val a = expr(e.args[0]);
  if (e.name == "sum")
    return sum(
        integer ? a : to_real(a), integer,
        autodiff(e.args[0]) ? SumGrouping::InOrder : SumGrouping::Compensated);
  if (e.name == "prod" && integer) {
    if (a.scalar()) return a;
    if (a.static_len() == 0) return known_scalar(1, true);
    if (a.known && (int64_t)a.kv.size() == a.static_len()) {
      int acc = 1;
      for (double x : a.kv) acc = int_arith(IntOp::Mul, acc, (int)x);
      return known_scalar(acc, true);
    }
    Val r;
    r.is_int = true;
    const ValueId av = materialize(a);
    if (a.static_len() == 1) {
      r.v = to_i32(b_, b_.extract(av, {c0()}));
      return r;
    }
    r.v = for_one(b_, c0(), b_.constant_i32((int32_t)(a.static_len() - 1)),
                  c1(), [&](ValueId i, ValueId carried) {
                    const ValueId xi = to_i32(b_, b_.extract(av, {i}));
                    return b_.binary(BinaryOp::IMul, carried, xi);
                  });
    return r;
  }
  // OP_PROD_VEC multiplies a vector, row vector or real array in
  // ascending order.
  if (e.name == "prod" && !integer && !a.scalar() &&
      (e.args[0].unsized.depth == 0 ||
       (e.args[0].unsized.depth == 1 &&
        e.args[0].unsized.leaf == UnsizedLeaf::Real))) {
    const Val x = to_real(a);
    if (x.static_len() == 0) return known_scalar(1.0, false);
    return kernel(OP_PROD_VEC, {x}, Val{}, 0, 0x1, {}, "prod");
  }
  if (e.name == "log_sum_exp") {
    if (a.scalar()) return to_real(a);
    if (a.static_len() == 0)
      return known_scalar(-std::numeric_limits<double>::infinity(), false);
    return make_val(b_.reduce(ReduceOp::LogSumExp, as_real(a)));
  }
  if (const BuiltinSpec* pred =
          shaped_builtin_spec(e.name, 1, BuiltinShapePolicy::Predicate)) {
    if (!a.scalar()) refuse_cat(e.name, " of a container");
    switch (pred->predicate) {
      case BuiltinPredicate::Negation:
        return compare(CmpOp::Eq, a, known_scalar(0, true));
      case BuiltinPredicate::IntStep:
        return compare(CmpOp::Gt, a, known_scalar(0, true));
      case BuiltinPredicate::IsNan:
      case BuiltinPredicate::IsInf: {
        const bool is_nan = pred->predicate == BuiltinPredicate::IsNan;
        if (a.known)
          return known_scalar(
              (is_nan ? std::isnan(a.kv[0]) : std::isinf(a.kv[0])) ? 1 : 0,
              true);
        const ValueId x = as_real(a);
        const ValueId cond =
            is_nan
                ? b_.cmp(CmpOp::Ne, x, x)
                : b_.cmp(CmpOp::Eq, b_.unary(UnaryOp::Fabs, x),
                         b_.constant(std::numeric_limits<double>::infinity()));
        return make_val(to_i32(b_, cond), true);
      }
      default:
        break;
    }
  }
  if (e.name == "PMinus__")
    return elementwise_unary(integer ? UnaryOp::INeg : UnaryOp::Neg, 0, a,
                             integer);
  // plus, and its operator spelling, are the identity on every shape.
  if (e.name == "PPlus__" || e.name == "plus") return a;
  static const pair<const char*, UnaryOp> kUnary[] = {
      {"exp", UnaryOp::Exp},    {"log", UnaryOp::Log},
      {"sqrt", UnaryOp::Sqrt},  {"square", UnaryOp::Square},
      {"inv", UnaryOp::Inv},    {"fabs", UnaryOp::Fabs},
      {"abs", UnaryOp::Fabs},   {"inv_logit", UnaryOp::InvLogit},
      {"log1m", UnaryOp::Log1m}};
  for (const auto& entry : kUnary)
    if (e.name == entry.first) {
      if (integer && entry.second == UnaryOp::Fabs)
        return elementwise_unary(UnaryOp::IAbs, 0, a, true);
      return elementwise_unary(entry.second, 0, a, false);
    }
  refuse_cat("function ", e.name);
}

// ---------------------------------------------------------------------------
// Programs

bool has_op(const Module& m, std::initializer_list<OpKind> kinds) {
  for (uint32_t oi = 0; oi < (uint32_t)m.num_ops(); ++oi) {
    const ir::Op op = m.op(OpId{oi});
    for (OpKind k : kinds)
      if (op.kind == k) return true;
  }
  return false;
}

// Runs AD (unless the program only evaluates values) and wraps the module.
std::shared_ptr<StanLirProgram> finish_program(
    std::shared_ptr<Module> m, uint32_t fn, bool gradient, bool multi_sweep,
    bool fma = true, bool joint = false, bool strip_block_loops = false,
    bool enable_remat = true) {
  // A stdlib density has no kernel: every program inlines its calls,
  // including the programs (solver callbacks, islands) that run no model
  // pipeline. For a model's programs the pipeline has inlined them already.
  pass_inline_stdlib_densities(*m, fn, PassOptions{});
  auto p = std::make_shared<StanLirProgram>();
  p->plain_fn = fn;
  p->multi_sweep = multi_sweep;
  if (gradient) {
    AdOptions opt;
    opt.multi_sweep = multi_sweep;
    opt.contract_fma = fma;
    opt.joint = joint;
    opt.enable_remat = enable_remat;
    p->ad = build_reverse_ad(*m, fn, opt);
  } else {
    note_strict_env_ignored();
    if (fma) contract_fma(*m);
    // A forward-only function lets dead container versions share storage
    // too, as build_reverse_ad does for the Fwd/Bwd pair.
    coalesce_versions(*m, fn);
    layout_values(*m);
    mark_chunk_reduce_loops(*m, fn);
  }
  // Developer switch: run every loop one trip at a time, to compare the
  // block engines with the scalar loop on the same program.
  if (strip_block_loops || debug_env("STANLI_NO_BLOCK_LOOPS"))
    for (uint32_t i = 0; i < m->num_ops(); ++i) {
      const OpId oi{i};
      if (m->op(oi).kind == OpKind::For)
        m->set_op_law(
            oi, (uint8_t)(m->op(oi).law & ~(kForBlock | kForChunkReduce)));
    }
  lower_to_core(*m);
  compact_pool(*m);
  assert_module_valid(*m, IrStage::Core, "finish_program");
  p->has_target = has_op(*m, {OpKind::TargetAdd});
  // A Reject without kEffect is an unsupported-program check
  // (Builder::unsupported_check), which may throw but is not an effect.
  p->has_effect = false;
  for (uint32_t oi = 0; oi < (uint32_t)m->num_ops(); ++oi) {
    const ir::Op op = m->op(OpId{oi});
    if ((op.kind == OpKind::Print || op.kind == OpKind::Reject ||
         op.kind == OpKind::FatalError) &&
        (op.flags & kEffect))
      p->has_effect = true;
  }
  p->module = std::move(m);
  return p;
}

LowerResult refused(string why) {
  LowerResult r;
  r.why = std::move(why);
  return r;
}

struct LowerSession {
  std::shared_ptr<Module> m;
  Lowerer L;
  ExportIntLoops export_loops;
  LowerSession(const FunMap* funs, vector<const Stmt*>* int_loops)
      : m(std::make_shared<Module>()),
        L(*m, funs),
        export_loops{L.int_loops_, int_loops} {}
};

template <typename ResultFn>
LowerResult with_lower_restarts(RetryState* state, bool allow_unroll,
                                bool allow_version, ResultFn&& fn) {
  return lower_result_with_restarts(state, allow_unroll, allow_version,
                                    /*count_restarts=*/true,
                                    [&](vector<const Stmt*>* int_loops) {
                                      LowerResult r = fn(int_loops);
                                      r.restarts = state->restarts;
                                      return r;
                                    });
}

LowerResult make_lower_ok(std::shared_ptr<StanLirProgram> program,
                          int restarts = 0) {
  LowerResult r;
  r.ok = true;
  r.program = std::move(program);
  r.restarts = restarts;
  return r;
}

template <typename AttemptFn>
LowerResult lower_result_with_restarts(RetryState* state,
                                       bool allow_unroll_retry,
                                       bool allow_version, bool count_restarts,
                                       AttemptFn&& attempt) {
  auto make_err = [](string why, int restarts) {
    LowerResult r = refused(std::move(why));
    r.restarts = restarts;
    return r;
  };
  return run_with_restarts_catching(
      state, allow_unroll_retry, allow_version, count_restarts,
      std::forward<AttemptFn>(attempt), make_err,
      [&](const Refuse& r, int restarts) { return make_err(r.why, restarts); },
      [&](const std::exception& error, int restarts) {
        return make_err(error.what(), restarts);
      });
}

bool supported_callback_view(const mir::UnsizedView& view) {
  return view.leaf == UnsizedLeaf::Real || view.leaf == UnsizedLeaf::Int ||
         view.leaf == UnsizedLeaf::Vector ||
         view.leaf == UnsizedLeaf::RowVector ||
         view.leaf == UnsizedLeaf::Matrix;
}

// The view of a formal bound to `len` packed values.
Val callback_view(const mir::UnsizedView& view, int64_t len,
                  const CallbackArg* argument) {
  Val v;
  v.set_cap_len(len);
  if (view.depth) {
    CallbackArg inferred;
    inferred.len = (int)len;
    v.kind = ViewKind::Array;
    v.leaf = leaf_of_unsized(view.leaf);
    v.set_cap_dims(
        callback_array_dimensions(argument ? *argument : inferred, view));
    if (v.leaf == ViewKind::Matrix) {
      v.set_cap_rows(v.cap_dims()[v.cap_dims().size() - 2]);
      v.set_cap_cols(v.cap_dims().back());
    }
  } else if (view.leaf == UnsizedLeaf::Vector) {
    v.kind = ViewKind::Vector;
  } else if (view.leaf == UnsizedLeaf::RowVector) {
    v.kind = ViewKind::RowVector;
  } else if (view.leaf == UnsizedLeaf::Matrix) {
    if (!argument) refuse("matrix callback state has no logical dimensions");
    const vector<int64_t> dims = callback_matrix_dimensions(*argument);
    v.kind = ViewKind::Matrix;
    v.set_cap_rows(dims[0]);
    v.set_cap_cols(dims[1]);
  } else if (len != 1) {
    refuse("a scalar formal bound to several values");
  }
  return v;
}

enum class CallbackFamily { Ode, Dae, Algebra, Quadrature };

Val make_known_callback_int(const CallbackArg& a, const mir::UnsizedView& view,
                            bool use_reals) {
  const size_t n_vals = use_reals ? a.reals.size() : a.ints.size();
  if (view.depth) {
    if (use_reals) {
      if ((int64_t)n_vals != a.len)
        refuse("integer array values do not match its length");
      Val v;
      v.kind = ViewKind::Array;
      v.set_cap_dims(callback_array_dimensions(a, view));
      v.set_cap_len(a.len);
      v.is_int = true;
      v.known = true;
      v.kv = a.reals;
      return v;
    }
    return known_int_array(vector<long>(a.ints.begin(), a.ints.end()),
                           callback_array_dimensions(a, view));
  }
  if (n_vals != 1) refuse("an integer formal with several values");
  return known_scalar(use_reals ? a.reals[0] : a.ints[0], true);
}

void append_live_out(Lowerer& L, const Val& v, const string& name,
                     vector<ValueId>* results, vector<LiveOut>* outs) {
  if (!v.scalar() && v.static_len() == 0) return;
  results->push_back(L.as_real(v));
  outs->push_back(LiveOut{name, v.scalar() ? 1 : v.static_len(), v.is_int});
}

// `values_only`: no derivative of the solve leaves it (write_array, data,
// no active input, or inside a @vjp primal), so a user @vjp callback, or a
// user @vjp function that it calls, runs its primal alone, and the solver
// differentiates that as the C++ backend does. Otherwise custom_vjp_call
// refuses it: a solver differentiates its callback itself and has no use
// for a pullback. Nothing else changes: stdlib pullbacks stay either way.
LowerResult lower_callback(const mir::FunDef& f, const FunMap& funs, int n_y,
                           const vector<CallbackArg>& args,
                           CallbackFamily family, bool values_only,
                           const HigherOrderFn& higher_order = {}) {
  const bool dae = family == CallbackFamily::Dae;
  const bool quadrature = family == CallbackFamily::Quadrature;
  const char* what = dae                                 ? "DAE residual"
                     : quadrature                        ? "integrand"
                     : family == CallbackFamily::Algebra ? "algebra system"
                                                         : "right-hand side";
  const size_t lead = dae ? 3 : 2;
  if (f.arg_names.size() != args.size() + lead)
    return refused(string(what) + " takes " + to_string(f.arg_names.size()) +
                   " arguments, the call passes " +
                   to_string(args.size() + lead));
  if (f.arg_views.size() != f.arg_names.size())
    return refused(string(what) + " has incomplete argument metadata");
  for (size_t i = 0; i < f.arg_views.size(); ++i)
    if (!supported_callback_view(f.arg_views[i]))
      return refused(string(what) + " argument " + to_string(i + 1) +
                     " has an unsupported logical view");
  RetryState retry;
  return with_lower_restarts(
      &retry, /*allow_unroll=*/false, /*allow_version=*/false,
      [&](vector<const Stmt*>*) -> LowerResult {
        LowerSession S(&funs, nullptr);
        auto& m = S.m;
        Lowerer& L = S.L;
        L.opts.funs = &funs;
        L.opts.higher_order = higher_order;
        L.callback_values_only_ = values_only;
        L.local_shapes = retry.local_shapes;
        L.begin(FunctionRole::Callback);
        int64_t n_th = 0, n_xr = 0;
        // Data with known, finite values binds as constants
        // (binds_as_constant), so that what the callback computes from data
        // alone folds when it is lowered.
        for (const CallbackArg& a : args) {
          if ((a.is_int && !a.is_param) || binds_as_constant(a)) continue;
          (a.is_param ? n_th : n_xr) += a.len;
        }
        Builder& b = L.builder();
        vector<LiveIn> ins;
        const auto add_in = [&](const char* name, int64_t len, bool active,
                                bool scalar) {
          const ValueId v =
              b.param(scalar ? Type::scalar() : Type::vec((int32_t)len), active,
                      active);
          ins.push_back(LiveIn{name, len, active, active});
          return v;
        };
        // t: the solvers never need its derivative.
        const ValueId t = add_in("t", 1, false, true);
        const int64_t y_len = quadrature ? 1 : n_y;
        const ValueId y = add_in("y", y_len, true, quadrature);
        const ValueId yp =
            dae ? add_in("yp", y_len, true, quadrature) : ValueId{};
        const ValueId th =
            n_th ? add_in("theta", n_th, true, false) : ValueId{};
        const ValueId xr = n_xr ? add_in("x_r", n_xr, false, false) : ValueId{};

        vector<Val> vals;
        vector<bool> vars;
        const auto push_arg = [&](Val v, bool is_var) {
          vals.push_back(std::move(v));
          vars.push_back(is_var);
        };
        push_arg(make_val(t), false);
        Val yv =
            quadrature ? Val{} : callback_view(f.arg_views[1], n_y, nullptr);
        yv.v = y;
        push_arg(yv, true);
        if (dae) {
          Val ypv = callback_view(f.arg_views[2], n_y, nullptr);
          ypv.v = yp;
          push_arg(ypv, true);
        }
        int64_t th_at = 0, xr_at = 0;
        for (size_t k = 0; k < args.size(); ++k) {
          const CallbackArg& a = args[k];
          const mir::UnsizedView& view = f.arg_views[k + lead];
          if (a.is_int && !a.is_param) {
            push_arg(make_known_callback_int(a, view, false), false);
            continue;
          }
          if (binds_as_constant(a)) {
            Val v = callback_view(view, a.len, &a);
            if (v.scalar()) v = known_scalar(a.reals[0], false);
            v.known = true;
            v.kv = a.reals;
            push_arg(std::move(v), false);
            continue;
          }
          const ValueId src = a.is_param ? th : xr;
          int64_t& at = a.is_param ? th_at : xr_at;
          Val v = callback_view(view, a.len, &a);
          v.is_int = a.is_int;
          ValueId x;
          if (v.scalar()) {
            x = b.extract(src, {b.constant_i32((int32_t)at)});
          } else if (a.len == 0) {
            v.known = true;
          } else if (at == 0 && a.len == (a.is_param ? n_th : n_xr)) {
            x = src;
          } else {
            x = b.gather_run(src, b.constant_i32((int32_t)at), (int32_t)a.len);
          }
          if (x.valid()) v.v = a.is_int ? b.cast(CastOp::ToI32, x) : x;
          at += a.len;
          push_arg(std::move(v), a.is_param && !a.is_int);
        }
        if (quadrature) vals[1].v = y;
        // f returns n_y values, as its state does: a vector, or an array of
        // reals in the integrate_ode_* interface (an integrand returns a real).
        optional<Val> shape;
        if (!quadrature && f.results.size() == 1 &&
            (mir::is_unsized(f.results[0], UnsizedLeaf::Vector) ||
             (f.results[0].depth == 1 &&
              f.results[0].leaf == UnsizedLeaf::Real)))
          shape = callback_view(f.results[0], n_y, nullptr);
        optional<Val> out;
        if (family == CallbackFamily::Algebra && !f.arg_names.empty() &&
            f.arg_names[0] == "__stanli_unused_time") {
          // Strip the synthetic leading time formal before lowering so @vjp /
          // @grad lookup sees the original algebraic system signature.
          mir::FunDef orig = f;
          orig.arg_names.erase(orig.arg_names.begin());
          if (!orig.arg_views.empty())
            orig.arg_views.erase(orig.arg_views.begin());
          if (!orig.arg_data_only.empty())
            orig.arg_data_only.erase(orig.arg_data_only.begin());
          vector<Val> orig_vals(vals.begin() + 1, vals.end());
          vector<bool> orig_vars(vars.begin() + 1, vars.end());
          out = L.callee_body(orig, orig_vals, orig_vars, false,
                              shape ? &*shape : nullptr);
        } else {
          out = L.callee_body(f, vals, vars, false, shape ? &*shape : nullptr);
        }
        if (!out) refuse_cat(string(what), " returns no value");
        const int64_t n_out = out->scalar() ? 1 : out->static_len();
        const int64_t want = quadrature ? 1 : n_y;
        // An ODE right-hand side or an algebraic system of the wrong size
        // compiles: the solver, as Stan Math's, rejects the size when it runs.
        const bool solver_checks =
            family == CallbackFamily::Ode || family == CallbackFamily::Algebra;
        if (n_out != want && !solver_checks)
          refuse(string(what) + " returns " + to_string(n_out) +
                 " values for " + to_string(want) + " states");
        b.set_results({L.as_real(*out)});
        // A solver callback keeps CmdStan's order of evaluation: CmdStan's
        // right-hand side is a var function, which contracts nothing.
        auto p = finish_program(m, L.fn_, true, true, false);
        p->kind = ProgramKind::Callback;
        p->ins = std::move(ins);
        p->outs = {LiveOut{"f", n_out, false}};
        p->callback.n_y = quadrature ? 1 : n_y;
        p->callback.n_yp = dae ? n_y : 0;
        p->callback.n_theta = n_th;
        p->callback.n_xr = n_xr;
        p->callback.dae = dae;
        return make_lower_ok(std::move(p), retry.restarts);
      });
}

}  // namespace

ValueId lower_stdlib_part(Builder& b, uint32_t fn, const mir::FunDef& f,
                          const StdlibPartCall& call) {
  Lowerer lowerer(b.module(), call.funs);
  lowerer.adopt(fn, b.current_region());
  lowerer.frame().propto = call.propto;
  try {
    const ValueId out = lowerer.stdlib_part(f, call);
    b.set_region(lowerer.builder().current_region());
    return out;
  } catch (const Refuse& r) {
    throw std::logic_error("runtime/stdlib: " + f.name + ": " + r.why);
  }
}

namespace {
using mir::Expr;
using mir::Stmt;
using std::optional;
using std::string;
using std::to_string;
using std::vector;

std::shared_ptr<StanLirProgram> make_fn_program(std::shared_ptr<Module> m,
                                                uint32_t fn, vector<LiveIn> ins,
                                                vector<LiveOut> outs,
                                                bool gradient = false) {
  auto p = finish_program(std::move(m), fn, gradient, /*multi_sweep=*/false);
  p->kind = ProgramKind::Function;
  p->ins = std::move(ins);
  p->outs = std::move(outs);
  return p;
}

LowerResult lower_reduce_chunk(const FunMap* funs, const mir::FunDef& f,
                               const vector<Val>& args,
                               const vector<bool>& live,
                               const vector<bool>& vars, bool propto,
                               bool values_only, const ModelPasses& passes,
                               const HigherOrderFn& higher_order) {
  ModelPasses chunk_passes = passes;
  chunk_passes.after_stage = nullptr;
  // As lower_model: loops stay rolled, and a loop whose rolled body refuses
  // unrolls on the next attempt.
  RetryState state;
  return lower_result_with_restarts(
      &state, /*allow_unroll_retry=*/true, /*allow_version=*/false,
      /*count_restarts=*/false,
      [&](vector<const Stmt*>* int_loops) -> LowerResult {
        LowerSession S(funs, int_loops);
        auto& m = S.m;
        Lowerer& L = S.L;
        L.opts.funs = funs;
        L.opts.higher_order = higher_order;
        // ModelLowerOptions::include_jacobian does not matter here: a partial
        // sum function is an _lpdf or _lpmf function, and Stan allows
        // `jacobian +=` and calls of `_jacobian` functions only in transformed
        // parameters and in other `_jacobian` functions.
        L.roll_first_ = true;
        L.unroll_loops_ = &state.unroll_loops;
        L.local_shapes = state.local_shapes;
        L.pullback_depth_ = values_only ? 1 : 0;
        L.begin(FunctionRole::LogProb);
        L.frame().propto = propto;
        vector<Val> vals = args;
        vector<LiveIn> ins;
        for (size_t k = 0; k < vals.size(); ++k) {
          if (!live[k]) continue;
          Val& v = vals[k];
          v = with_value(v, L.param(v, vars[k], vars[k]));
          ins.push_back(LiveIn{"(reduce_sum argument " + to_string(k) + ")",
                               v.scalar() ? 1 : v.static_len(), (bool)vars[k],
                               (bool)vars[k]});
        }
        const optional<Val> out = L.callee_body(f, vals, vars, propto);
        if (!out || !out->scalar() || out->is_int)
          refuse("reduce_sum: partial sum is not a real");
        if (has_op(*m, {OpKind::TargetAdd}))
          refuse("callback changes target/Jacobian state");
        L.builder().set_results({L.materialize(*out)});
        mark_unread_ops(*m, L.fn_, false, &L.grad_values_);
        run_model_pipeline(*m, L.fn_, chunk_passes, false, false);
        return make_lower_ok(make_fn_program(m, L.fn_, std::move(ins),
                                             {LiveOut{"value", 1, false}},
                                             /*gradient=*/true));
      });
}

LowerResult lower_model_once(const vector<Stmt>& body,
                             const ModelLowerOptions& options,
                             const ModelPasses& passes, int64_t unroll_max,
                             RetryState* state,
                             vector<const Stmt*>* int_loops) {
  LowerSession S(options.funs, int_loops);
  auto& m = S.m;
  Lowerer& L = S.L;
  L.opts = options;
  configure_retry_lowerer(L, state, unroll_max);
  L.whole_model_ = true;
  L.passes_ = &passes;
  record_assigned_names(L, body, 0, body.size(),
                        [](const Stmt&) { return false; });
  L.begin(FunctionRole::LogProb);
  Builder& b = L.builder();
  Frame& top = L.frame();
  top.propto = options.propto;
  const bool wa = options.in_write_array;
  if (options.params_len >= 0) {
    const Type t = options.params_len == 1
                       ? Type::scalar()
                       : Type::vec((int32_t)options.params_len);
    if (options.params_len == 0) {
      // Nothing to read; reads of zero values take known empties.
      L.params_in_ = b.constant(0.0);
    } else {
      L.params_in_ = b.param(t, !wa, !wa);
      L.ins_.push_back(LiveIn{kParamsIn, options.params_len, !wa, !wa});
    }
  }
  // Real data containers bind at the top of the function, so that a
  // first read inside a loop or a branch does not define them there.
  // Integer data stays on extern_ints, which keeps it known.
  prebind_stmt_names(L, body, 0, body.size(),
                     [](const string&) { return true; });
  // write_array keeps a target of its own, as CmdStan's does: no
  // Jacobian, only the increments of _lp functions that it calls.
  {
    std::set<string> seen;
    for (const Stmt& st : body)
      if (reads_target(st, options.funs, &seen)) {
        L.track_target_ = true;
        L.scopes_.front()[kTargetDelta] =
            Binding{known_scalar(0.0, false), true};
        break;
      }
  }
  L.push_scope();
  L.stmts(body);
  L.pop_scope();
  if (L.jac_sum_) L.add_to_target(*L.jac_sum_);
  vector<ValueId> results;
  vector<LiveOut> outs;
  vector<OuterValue> views;
  const vector<Val>& values = wa ? L.columns_ : L.param_vals_;
  for (size_t k = 0; k < values.size(); ++k) {
    views.push_back(outer_of(values[k]));
    append_live_out(L, values[k], result_key(k), &results, &outs);
  }
  b.set_results(results);
  if (options.max_plain_ops != 0 && m->num_ops() > options.max_plain_ops)
    return refused("body program too large: " + to_string(m->num_ops()) +
                   " ops");
  // Before any pass: the ops that nothing reads now are the model's own,
  // which Stan evaluates; a pass may later leave its own ops unread.
  mark_unread_ops(*m, L.fn_, wa, &L.grad_values_);
  if (!wa && passes.pre_opt_hook) passes.pre_opt_hook(*m, L.fn_);
  run_model_pipeline(*m, L.fn_, passes, wa, !wa && passes.outline_parfor);
  const uint32_t ablate_mask = passes.ablate_passes | ablate_passes_from_env();
  auto p = finish_program(m, L.fn_, !wa, false, true, !wa,
                          ablate_enabled(ablate_mask, AblatePass::BlockLoops),
                          !ablate_enabled(ablate_mask, AblatePass::RematTape));
  if (wa) p->wa_fn = L.fn_;
  p->kind = ProgramKind::Model;
  p->ins = L.ins_;
  p->outs = std::move(outs);
  LowerResult r = make_lower_ok(std::move(p), state->restarts);
  r.out_views = std::move(views);
  if (wa) r.columns = std::move(L.column_info_);
  r.reduce_sum_fallbacks = std::move(L.reduce_sum_fallbacks_);
  r.reduce_sum_chunks = std::move(L.reduce_sum_chunks_);
  r.reduce_sum_notice = std::move(L.reduce_sum_notice_);
  r.jacobian_terms = L.jacobian_terms_;
  r.used_rng = L.used_rng_;
  return r;
}

LowerResult lower_model(const vector<Stmt>& body,
                        const ModelLowerOptions& options,
                        const ModelPasses& passes, int64_t unroll_max) {
  RetryState state;
  return with_lower_restarts(
      &state, /*allow_unroll=*/true, /*allow_version=*/true,
      [&](vector<const Stmt*>* int_loops) {
        return lower_model_once(body, options, passes, unroll_max, &state,
                                int_loops);
      });
}

}  // namespace

LowerResult lower_mir_model(const std::vector<mir::Stmt>& body,
                            const ModelLowerOptions& options,
                            const ModelPasses& passes) {
  // Loops stay rolled; lower_model unrolls the ones whose bodies refuse
  // in rolled form, one at a time.
  return lower_model(body, options, passes, kUnrollMax);
}

LowerResult compile_ode_callback(const mir::FunDef& f, const FunMap& funs,
                                 int n_y, const std::vector<CallbackArg>& args,
                                 bool values_only,
                                 const HigherOrderFn& higher_order) {
  return lower_callback(f, funs, n_y, args, CallbackFamily::Ode, values_only,
                        higher_order);
}

LowerResult compile_dae_callback(const mir::FunDef& f, const FunMap& funs,
                                 int n_y, const std::vector<CallbackArg>& args,
                                 bool values_only,
                                 const HigherOrderFn& higher_order) {
  return lower_callback(f, funs, n_y, args, CallbackFamily::Dae, values_only,
                        higher_order);
}

LowerResult compile_algebra_callback(const mir::FunDef& f_with_time,
                                     const FunMap& funs, int n_x,
                                     const std::vector<CallbackArg>& args,
                                     bool values_only,
                                     const HigherOrderFn& higher_order) {
  return lower_callback(f_with_time, funs, n_x, args, CallbackFamily::Algebra,
                        values_only, higher_order);
}

LowerResult compile_quadrature_callback(const mir::FunDef& f,
                                        const FunMap& funs,
                                        const std::vector<CallbackArg>& args,
                                        bool values_only,
                                        const HigherOrderFn& higher_order) {
  return lower_callback(f, funs, 1, args, CallbackFamily::Quadrature,
                        values_only, higher_order);
}

std::shared_ptr<StanLirProgram> make_program(std::shared_ptr<Module> m,
                                             uint32_t fn, bool gradient,
                                             bool multi_sweep) {
  return finish_program(std::move(m), fn, gradient, multi_sweep);
}

LowerResult compile_standalone_function(const mir::FunDef& f,
                                        const FunMap& funs,
                                        const std::vector<CallbackArg>& args,
                                        bool fold_reals, bool allow_rng,
                                        const HigherOrderFn& higher_order) {
  if (f.arg_names.size() != args.size() ||
      f.arg_views.size() != f.arg_names.size())
    return refused("standalone function arguments do not match its formals");
  for (const mir::UnsizedView& view : f.arg_views)
    if (!supported_callback_view(view))
      return refused("standalone argument has unsupported type metadata");
  RetryState state;
  return with_lower_restarts(
      &state, /*allow_unroll=*/true, /*allow_version=*/true,
      [&](std::vector<const mir::Stmt*>* int_loops) -> LowerResult {
        LowerSession S(&funs, int_loops);
        auto& m = S.m;
        Lowerer& L = S.L;
        L.opts.funs = &funs;
        L.opts.fold_reals = fold_reals;
        L.opts.allow_rng = allow_rng;
        L.opts.higher_order = higher_order;
        configure_retry_lowerer(L, &state, kUnrollMax);
        L.begin(FunctionRole::Callback);
        Builder& b = L.builder();
        std::vector<LiveIn> ins;
        std::vector<Val> vals;
        std::vector<bool> vars;
        for (size_t k = 0; k < args.size(); ++k) {
          const CallbackArg& a = args[k];
          const mir::UnsizedView& view = f.arg_views[k];
          vars.push_back(false);
          if (a.is_int) {
            vals.push_back(make_known_callback_int(
                a, view, fold_reals && !a.reals.empty()));
            continue;
          }
          Val v = callback_view(view, a.len, &a);
          if (fold_reals && !a.reals.empty()) {
            const int64_t expected = v.scalar() ? 1 : a.len;
            if ((int64_t)a.reals.size() != expected)
              refuse("concrete real argument values do not match its length");
            v.known = true;
            v.kv = a.reals;
          } else if (v.scalar()) {
            v.v = b.param(Type::scalar(), false, false);
            ins.push_back(LiveIn{f.arg_names[k], 1, false, false});
          } else if (a.len == 0) {
            v.known = true;
          } else {
            v.v = b.param(Type::vec((int32_t)a.len), false, false);
            ins.push_back(LiveIn{f.arg_names[k], a.len, false, false});
          }
          vals.push_back(v);
        }
        const std::optional<Val> out = L.callee_body(f, vals, vars, false);
        if (!fold_reals && has_unsupported_check_op(*m))
          refuse(
              "standalone function requires concrete specialization for "
              "dynamic "
              "local size");
        std::vector<Val> leaves;
        if (f.results.empty()) {
          // Void function: no outputs.
        } else if (f.results.size() == 1) {
          if (!out) refuse("standalone function returns no value");
          leaves.push_back(*out);
        } else {
          if (L.results_.size() != f.results.size())
            refuse("standalone function returned the wrong number of values");
          leaves = L.results_;
        }
        std::vector<ValueId> results;
        std::vector<LiveOut> outs;
        std::vector<OuterValue> views;
        views.reserve(leaves.size());
        for (size_t k = 0; k < leaves.size(); ++k) {
          views.push_back(non_active_outer(leaves[k]));
          const std::string out_name =
              leaves.size() == 1 ? "result" : "result." + std::to_string(k + 1);
          append_live_out(L, leaves[k], out_name, &results, &outs);
        }
        b.set_results(results);
        LowerResult r = make_lower_ok(
            make_fn_program(m, L.fn_, std::move(ins), std::move(outs)),
            state.restarts);
        r.out_views = std::move(views);
        r.used_rng = L.used_rng_;
        return r;
      });
}

namespace {

LowerResult lower_transform_inits_once(const vector<Stmt>& body,
                                       const TransformInitsOptions& options,
                                       int64_t unroll_max, RetryState* state,
                                       vector<const Stmt*>* int_loops) {
  LowerSession S(options.funs, int_loops);
  auto& m = S.m;
  Lowerer& L = S.L;
  L.opts.funs = options.funs;
  L.opts.in_write_array = true;
  L.opts.include_jacobian = false;
  L.opts.bind_data = options.bind_data;
  configure_retry_lowerer(L, state, unroll_max);
  L.in_transform_inits_ = true;
  L.init_partial_ = options.partial;
  L.init_total_supplied_ = options.total_supplied;
  L.init_total_free_ = options.total_free;
  L.init_free_leaf_size_ = options.free_leaf_size;
  if (!L.init_free_leaf_size_)
    return refused("transform_inits: missing free_leaf_size callback");
  for (const TransformInitsParam& p : options.params) {
    L.init_params_by_name_[p.name] = &p;
    L.init_params_by_key_[p.key] = &p;
  }
  record_assigned_names(L, body, 0, body.size(),
                        [](const Stmt&) { return false; });
  L.begin(FunctionRole::Callback);
  Builder& b = L.builder();
  vector<LiveIn> ins;
  if (options.total_supplied > 0) {
    L.init_supplied_in_ =
        b.param(Type::vec((int32_t)options.total_supplied), false, false);
    ins.push_back(
        LiveIn{"\x01"
               "supplied",
               options.total_supplied, false, false});
  }
  if (options.partial && options.total_free > 0) {
    L.init_fallback_in_ =
        b.param(Type::vec((int32_t)options.total_free), false, false);
    ins.push_back(
        LiveIn{"\x01"
               "fallback_q",
               options.total_free, false, false});
  }
  // Prebind base_env (data + transformed data) at function top so real
  // containers live in data_pool and scalars/int arrays fold before control
  // flow.
  prebind_stmt_names(L, body, 0, body.size(), [&](const string& name) {
    return L.init_params_by_name_.count(name) == 0;
  });
  L.push_scope();
  L.stmts(body);
  L.pop_scope();
  if (L.init_free_cursor_ != options.total_free)
    L.refuse_cat("the init section produced ", to_string(L.init_free_cursor_),
                 " free values, expected ", to_string(options.total_free));
  vector<ValueId> results;
  vector<LiveOut> outs;
  results.reserve(L.init_outputs_.size());
  outs.reserve(L.init_outputs_.size());
  for (size_t k = 0; k < L.init_outputs_.size(); ++k) {
    results.push_back(L.init_outputs_[k].first);
    outs.push_back(
        LiveOut{"free." + to_string(k), L.init_outputs_[k].second, false});
  }
  b.set_results(results);
  return make_lower_ok(
      make_fn_program(m, L.fn_, std::move(ins), std::move(outs)),
      state->restarts);
}

}  // namespace

LowerResult lower_mir_transform_inits(const std::vector<mir::Stmt>& body,
                                      const TransformInitsOptions& options) {
  RetryState state;
  return with_lower_restarts(
      &state, /*allow_unroll=*/true, /*allow_version=*/true,
      [&](std::vector<const mir::Stmt*>* int_loops) {
        return lower_transform_inits_once(body, options, kUnrollMax, &state,
                                          int_loops);
      });
}

namespace {

bool has_runtime_effect(const Module& m) {
  for (const Region& reg : m.regions) {
    for (OpId oi : reg.ops) {
      const OpKind kind = m.op(oi).kind;
      if (kind != OpKind::Const && kind != OpKind::Arg &&
          kind != OpKind::Copy && kind != OpKind::Yield)
        return true;
    }
  }
  return false;
}

bool is_prebound_input_stmt(const Stmt& s, const std::set<string>& inputs) {
  if (s.kind == Stmt::Decl && inputs.count(s.decl_id) != 0) return true;
  return mir::internal_name(s) == "FnReadData" && s.fn_args.size() == 3 &&
         s.fn_args[0].kind == Expr::Var && inputs.count(s.fn_args[0].name) != 0;
}

void collect_top_decls(const Stmt& st, std::set<string>* out) {
  if (st.kind == Stmt::Decl && !st.decl_id.empty()) {
    out->insert(st.decl_id);
  } else if (st.kind == Stmt::SList) {
    for (const Stmt& child : st.body) collect_top_decls(child, out);
  }
}

void collect_expr_names(const Expr& e, std::set<string>* out) {
  if (e.kind == Expr::Var && !e.name.empty()) out->insert(e.name);
  for (const Expr& a : e.args) collect_expr_names(a, out);
}

bool extract_const_values(const Lowerer& L, const Module& m, const Val& v,
                          vector<double>* out) {
  if (v.known) {
    *out = v.kv;
    return true;
  }
  if (!v.scalar() && v.static_len() == 0) {
    out->clear();
    return true;
  }
  if (v.v.valid() && L.data_at_of(v.v.v) >= 0) {
    const int64_t at = L.data_at_of(v.v.v);
    out->assign(m.data_pool.begin() + at,
                m.data_pool.begin() + at + v.static_len());
    return true;
  }
  return false;
}

PrepareDataResult lower_prepare_data_once(
    const vector<Stmt>& body, size_t start, size_t end,
    const PrepareDataOptions& options, int64_t unroll_max, RetryState* state,
    vector<Lowerer::CsrTriple>& csr_memo, vector<long>& int_memo,
    size_t* current_stmt_out, vector<const Stmt*>* int_loops) {
  LowerSession S(options.funs, int_loops);
  auto& m = S.m;
  Lowerer& L = S.L;
  configure_eval_lowerer_opts(L, options);
  L.opts.read_data = options.read_data;
  L.prepare_input_names_ = options.input_names;
  L.prepare_rng_ = options.rng;
  L.csr_memo_ = &csr_memo;
  L.csr_memo_cursor_ = 0;
  L.int_memo_ = &int_memo;
  L.int_memo_cursor_ = 0;
  L.fallback_int_ = options.fallback_int;
  configure_retry_lowerer(L, state, unroll_max);
  record_assigned_names(L, body, start, end, [&](const Stmt& st) {
    return options.skip_prebound_inputs &&
           is_prebound_input_stmt(st, *options.skip_prebound_inputs);
  });
  size_t& current_stmt = *current_stmt_out;
  current_stmt = start;
  try {
    L.begin(FunctionRole::LogProb);
    Builder& b = L.builder();
    L.frame().propto = options.propto;
    // Prebind existing data / transformed-data variables referenced in this
    // slice (excluding names declared at top level of this slice) so real
    // containers live in Module::data_pool before any control flow.
    {
      std::set<string> top_decls;
      std::set<string> names;
      for (size_t i = start; i < end; ++i) {
        if (options.skip_prebound_inputs &&
            is_prebound_input_stmt(body[i], *options.skip_prebound_inputs))
          continue;
        collect_top_decls(body[i], &top_decls);
        mir::collect_names(body[i], &names);
      }
      prebind_data_names(
          L, names, [&](const string& name) { return !top_decls.count(name); });
    }
    L.push_scope();
    for (size_t i = start; i < end; ++i) {
      current_stmt = i;
      const Stmt& st = body[i];
      if (options.skip_prebound_inputs &&
          is_prebound_input_stmt(st, *options.skip_prebound_inputs))
        continue;
      if (L.version_extent(body, i, end)) break;
      const RegionId region = b.current_region();
      const size_t before = m->region(region).ops.size();
      L.stmt(st);
      if (L.rejected_since(region, before)) break;
      if (L.flags() != Lowerer::FlagState::Clear) break;
    }

    // Export all top-level declarations (scope 1) and any outer td_env
    // variables modified during this slice (assigned_outer in scope 0).
    vector<PrepareDataOutput> outputs;
    vector<ValueId> results;
    vector<LiveOut> outs;
    std::set<string> exported;
    const auto export_var = [&](const string& name, const Val& v) {
      if (name.empty() || name[0] == '\x01') return;
      if (!exported.insert(name).second) return;
      PrepareDataOutput out;
      out.name = name;
      out.view = non_active_outer(v);
      if (extract_const_values(L, *m, v, &out.known_values)) {
        out.known = true;
      } else {
        out.known = false;
        out.output_index = static_cast<int>(results.size());
        results.push_back(L.as_real(v));
        outs.push_back(
            LiveOut{name, v.scalar() ? 1 : v.static_len(), v.is_int});
      }
      outputs.push_back(std::move(out));
    };
    for (const auto& [name, binding] : std::as_const(L.scopes_[1]))
      export_var(name, binding.val);
    for (const string& name : L.assigned_outer) {
      if (exported.count(name)) continue;
      auto it = L.scopes_.front().find(name);
      if (it != L.scopes_.front().end()) export_var(name, it->second.val);
    }
    L.pop_scope();

    const bool needs_run = !results.empty() || has_runtime_effect(*m);
    PrepareDataResult r;
    r.ok = true;
    r.outputs = std::move(outputs);
    r.used_rng = L.used_rng_;
    r.needs_run = needs_run;
    if (needs_run) {
      b.set_results(results);
      r.program = make_fn_program(m, L.fn_, {}, std::move(outs));
    }
    return r;
  } catch (const Refuse&) {
    throw;
  } catch (const AdoptShape&) {
    throw;
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const StanMathCompileError&) {
    throw;
  } catch (const FatalError&) {
    throw;
  } catch (const std::domain_error&) {
    throw;
  } catch (const std::invalid_argument&) {
    throw;
  } catch (const std::out_of_range&) {
    throw;
  } catch (const std::exception& error) {
    PrepareDataResult out;
    out.ok = false;
    out.why = error.what();
    out.refused_stmt_index = current_stmt;
    out.recoverable_refusal = false;
    return out;
  }
}

}  // namespace

PrepareDataResult lower_mir_prepare_data(const std::vector<mir::Stmt>& body,
                                         size_t start, size_t end,
                                         const PrepareDataOptions& options) {
  RetryState state;
  std::vector<Lowerer::CsrTriple> csr_memo;
  std::vector<long> int_memo;
  size_t current_stmt = start;
  const auto make_prepare_err = [](std::string why, size_t at) {
    PrepareDataResult r;
    r.ok = false;
    r.why = std::move(why);
    r.refused_stmt_index = at;
    r.recoverable_refusal = true;
    return r;
  };
  return run_with_restarts(
      &state, /*allow_unroll_retry=*/true, /*allow_version=*/true,
      /*count_restarts=*/false,
      [&](std::vector<const mir::Stmt*>* int_loops) {
        return lower_prepare_data_once(body, start, end, options, kUnrollMax,
                                       &state, csr_memo, int_memo,
                                       &current_stmt, int_loops);
      },
      [&](std::string why, int) {
        return make_prepare_err(std::move(why), start);
      },
      [&](const Refuse& r, int) {
        return make_prepare_err(r.why, current_stmt);
      });
}

EvalExprResult eval_mir_expr(const mir::Expr& e,
                             const EvalExprOptions& options) {
  RetryState state;
  const auto make_eval_err = [](std::string why) {
    EvalExprResult r;
    r.ok = false;
    r.why = std::move(why);
    return r;
  };
  return run_with_restarts(
      &state, /*allow_unroll_retry=*/true, /*allow_version=*/true,
      /*count_restarts=*/false,
      [&](std::vector<const mir::Stmt*>* int_loops) -> EvalExprResult {
        LowerSession S(options.funs, int_loops);
        auto& m = S.m;
        Lowerer& L = S.L;
        configure_eval_lowerer_opts(L, options);
        configure_retry_lowerer(L, &state, kUnrollMax);
        L.begin(FunctionRole::LogProb);
        Builder& b = L.builder();
        L.frame().propto = options.propto;
        {
          std::set<std::string> names;
          collect_expr_names(e, &names);
          prebind_data_names(L, names, [](const std::string&) { return true; });
        }
        const Val v = L.expr(e);
        OuterValue view = non_active_outer(v);
        const auto make_ok = [&](std::vector<double> values) {
          EvalExprResult r;
          r.ok = true;
          r.view = std::move(view);
          r.values = std::move(values);
          r.used_rng = L.used_rng_;
          return r;
        };
        const bool effects = has_runtime_effect(*m);
        // O(1) fast path: constant-folded expression with no runtime effects
        // skips StanLirProgram and StanLirRunner construction completely.
        if (!effects) {
          std::vector<double> folded;
          if (extract_const_values(L, *m, v, &folded))
            return make_ok(std::move(folded));
        }
        const int64_t len = v.scalar() ? 1 : v.static_len();
        std::vector<ValueId> results;
        std::vector<LiveOut> outs;
        append_live_out(L, v, "result", &results, &outs);
        b.set_results(results);
        auto p = make_fn_program(m, L.fn_, {}, std::move(outs));
        std::vector<double> out(static_cast<size_t>(len));
        StanLirRunner runner(p, /*allow_native=*/false);
        runner.forward_values(nullptr, out.empty() ? nullptr : out.data(),
                              options.rng);
        return make_ok(std::move(out));
      },
      [&](std::string why, int) { return make_eval_err(std::move(why)); },
      [&](const Refuse& r, int) { return make_eval_err(r.why); });
}

bool exact_direct_callback(const StanLirProgram& program, std::string* why) {
  const auto no = [&](const std::string& reason) {
    if (why) *why = reason;
    return false;
  };
  if (why) why->clear();
  if (!program.module || program.plain_fn == kNone)
    return no("no plain function");
  const Module& m = *program.module;
  std::vector<RegionId> stack{m.functions[program.plain_fn].body};
  const auto in_list = [](const auto& arr, auto x) {
    return std::find(std::begin(arr), std::end(arr), x) != std::end(arr);
  };
  while (!stack.empty()) {
    const Region& r = m.region(stack.back());
    stack.pop_back();
    for (OpId oi : r.ops) {
      const ir::Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
      switch (op.kind) {
        case OpKind::Unary: {
          static constexpr UnaryOp kOk[] = {
              UnaryOp::Neg,      UnaryOp::Exp,      UnaryOp::Log,
              UnaryOp::Sqrt,     UnaryOp::Square,   UnaryOp::Inv,
              UnaryOp::Fabs,     UnaryOp::InvLogit, UnaryOp::Log1m,
              UnaryOp::Log1pExp, UnaryOp::Tanh,     UnaryOp::INeg,
              UnaryOp::IAbs,     UnaryOp::Not};
          const UnaryOp u = (UnaryOp)op.sub;
          if (in_list(kOk, u) ||
              (u == UnaryOp::Table && op.aux == OP_LOG1P_EXP))
            break;
          return no(u == UnaryOp::Table
                        ? "unary table row " + std::to_string(op.aux)
                        : "unary op " + std::to_string(op.sub));
        }
        case OpKind::Binary: {
          static constexpr BinaryOp kBad[] = {
              BinaryOp::Fmax,  BinaryOp::Fmin,       BinaryOp::Atan2,
              BinaryOp::Hypot, BinaryOp::LogDiffExp, BinaryOp::MultiplyLog};
          if (in_list(kBad, (BinaryOp)op.sub))
            return no("binary op " + std::to_string(op.sub));
          break;
        }
        case OpKind::Reduce:
          if ((ReduceOp)op.sub == ReduceOp::Sum &&
              (SumGrouping)op.law == SumGrouping::Pairwise)
            return no("a grouped reduction");
          break;
        default: {
          static constexpr OpKind kOk[] = {
              OpKind::Const,   OpKind::Arg,       OpKind::Copy,
              OpKind::Cmp,     OpKind::Select,    OpKind::Cast,
              OpKind::Extract, OpKind::Insert,    OpKind::Gather,
              OpKind::Concat,  OpKind::Broadcast, OpKind::Reshape,
              OpKind::For,     OpKind::While,     OpKind::If,
              OpKind::Yield,   OpKind::Print,     OpKind::CheckIndex,
              OpKind::Ternary};
          if (in_list(kOk, op.kind)) break;
          return no("op kind " + std::to_string((int)op.kind));
        }
      }
    }
  }
  return true;
}

}  // namespace ir
}  // namespace stanli
