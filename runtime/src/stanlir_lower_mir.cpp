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

// A construct outside what this lowerer covers. The caller keeps its other
// path; nothing about the model is wrong. Carries the innermost rolled loop,
// int-loop mark, and version statement captured at the throw site so refusal
// handling requires no thread-local side channels.
struct Refuse {
  std::string why;
  const mir::Stmt* refused_loop = nullptr;
  size_t refused_mark = 0;
  const mir::Stmt* version_stmt = nullptr;
};
[[noreturn]] void refuse(std::string why) { throw Refuse{std::move(why)}; }

// The first whole assignment to a container whose size is not known yet:
// a local the region declares with size zero, as stanc3 declares an inlined
// function's return value. Slots do not resize, so the region is lowered
// again with the name declared at this shape, which then holds on every
// path, as the graph lowering adopts it.
struct AdoptShape {
  std::string name;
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
  const mir::Stmt* loop = nullptr;
  size_t mark = 0;
  bool can_unroll = false;
  bool in_rolled_loop() const { return loop != nullptr; }
};

struct RetryState {
  std::map<std::string, OuterValue> local_shapes;
  std::set<const mir::Stmt*> unroll_loops;
  std::set<const mir::Stmt*> version_stmts;
  int restarts = 0;
};

struct RefusalPlan {
  const mir::Stmt* nested_loop = nullptr;
  const mir::Stmt* version_stmt = nullptr;
  const mir::Stmt* refused_loop = nullptr;
};

// Shared refusal priority rule used by both Lowerer::for_stmt's LoopSnapshot
// rollback and every outer lowering retry driver:
//   1. An inner rolled loop pushed after r.refused_mark that made a known int
//      unknown (cheaper to unroll than the outer refused loop).
//   2. A statement to version on a literal choice (when allow_version is true).
//   3. r.refused_loop itself.
//   4. Outside every rolled loop, the latest un-unrolled loop in int_loops.
RefusalPlan resolve_refusal(const Refuse& r,
                            const std::vector<const mir::Stmt*>& int_loops,
                            const std::set<const mir::Stmt*>& unroll_loops,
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
                       std::string* why) {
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
  const std::vector<const mir::Stmt*>& src;
  std::vector<const mir::Stmt*>* dst;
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
    std::vector<const mir::Stmt*> int_loops;
    try {
      return attempt(&int_loops);
    } catch (const AdoptShape& adopt) {
      std::string why;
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
      [&](std::vector<const mir::Stmt*>* int_loops) -> decltype(attempt(
                                                        int_loops)) {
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
  switch (slice) {
    case BuiltinSlice::Segment:
      return k == 0 ? 1 : 0;
    case BuiltinSlice::Col:
      return k == 0 ? 2 : 0;
    case BuiltinSlice::Row:
      return k == 0 ? 1 : 0;
    case BuiltinSlice::SubCol:
    case BuiltinSlice::SubRow:
    case BuiltinSlice::Block:
      return k == 0 ? 1 : k == 1 ? 2 : 0;
    default:
      return 0;
  }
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

ViewKind leaf_of_base(const std::string& base) {
  if (base == "SVector") return ViewKind::Vector;
  if (base == "SRowVector") return ViewKind::RowVector;
  if (base == "SMatrix") return ViewKind::Matrix;
  return ViewKind::Flat;
}

ViewKind leaf_of_unsized(mir::UnsizedLeaf leaf) {
  switch (leaf) {
    case mir::UnsizedLeaf::Vector:
      return ViewKind::Vector;
    case mir::UnsizedLeaf::RowVector:
      return ViewKind::RowVector;
    case mir::UnsizedLeaf::Matrix:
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
  int64_t len = 1;
  int64_t rows = 0, cols = 0;
  // Arrays: the outer extents, then the leaf's (the register-program Range
  // convention).
  std::vector<int64_t> dims;
  std::vector<double> kv;
  // Rare metadata (integer bounds and bounded-container runtime extents) kept
  // out-of-line so Val stays compact in deeply recursive lowering frames.
  CopyBox<ValMeta> meta;

  bool scalar() const { return kind == ViewKind::Flat; }
  bool is_bounded() const {
    return meta.ptr && (meta.ptr->rt_rows.valid() || meta.ptr->rt_cols.valid());
  }
  bool has_int_range() const { return meta.ptr && meta.ptr->has_int_range; }
  int64_t int_lo() const { return meta.ptr ? meta.ptr->int_lo : kUnboundedLo; }
  int64_t int_hi() const { return meta.ptr ? meta.ptr->int_hi : kUnboundedHi; }
  ValueId rt_rows() const { return meta.ptr ? meta.ptr->rt_rows : ValueId{}; }
  ValueId rt_cols() const { return meta.ptr ? meta.ptr->rt_cols : ValueId{}; }
  void set_rt_rows(ValueId id) {
    if (id.valid())
      meta.ensure().rt_rows = id;
    else if (meta.ptr) {
      meta.ptr->rt_rows = ValueId{};
      if (!meta.ptr->has_int_range && !meta.ptr->rt_cols.valid()) meta.reset();
    }
  }
  void set_rt_cols(ValueId id) {
    if (id.valid())
      meta.ensure().rt_cols = id;
    else if (meta.ptr) {
      meta.ptr->rt_cols = ValueId{};
      if (!meta.ptr->has_int_range && !meta.ptr->rt_rows.valid()) meta.reset();
    }
  }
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
    if (!meta.ptr->rt_rows.valid() && !meta.ptr->rt_cols.valid()) meta.reset();
  }
  size_t array_depth() const {
    return kind == ViewKind::Array ? dims.size() - leaf_rank(leaf) : 0;
  }
};

void set_int_bounds(Val* v, std::optional<int64_t> lo,
                    std::optional<int64_t> hi) {
  if (!v->scalar() || !v->is_int || v->known) return;
  if (!lo && !hi) return;
  const int64_t nlo = lo ? *lo : kUnboundedLo;
  const int64_t nhi = hi ? *hi : kUnboundedHi;
  if (nlo != kUnboundedLo && nhi != kUnboundedHi && nlo > nhi) return;
  v->set_int_range(nlo, nhi);
}

void tighten_int_lo(Val* v, int64_t lo) {
  if (!v->scalar() || !v->is_int || v->known) return;
  const int64_t cur_lo = v->has_int_range() ? v->int_lo() : kUnboundedLo;
  const int64_t cur_hi = v->has_int_range() ? v->int_hi() : kUnboundedHi;
  const int64_t nlo = std::max(cur_lo, lo);
  if (cur_hi != kUnboundedHi && nlo > cur_hi) return;
  v->set_int_range(nlo, cur_hi);
}

void tighten_int_hi(Val* v, int64_t hi) {
  if (!v->scalar() || !v->is_int || v->known) return;
  const int64_t cur_lo = v->has_int_range() ? v->int_lo() : kUnboundedLo;
  const int64_t cur_hi = v->has_int_range() ? v->int_hi() : kUnboundedHi;
  const int64_t nhi = std::min(cur_hi, hi);
  if (cur_lo != kUnboundedLo && cur_lo > nhi) return;
  v->set_int_range(cur_lo, nhi);
}

Val union_int_bounds(Val out, const Val& a, const Val& b) {
  if (!out.scalar() || !out.is_int || out.known) return out;
  auto lo_of = [](const Val& x) -> int64_t {
    if (x.known) return (int64_t)x.kv[0];
    return x.has_int_range() ? x.int_lo() : kUnboundedLo;
  };
  auto hi_of = [](const Val& x) -> int64_t {
    if (x.known) return (int64_t)x.kv[0];
    return x.has_int_range() ? x.int_hi() : kUnboundedHi;
  };
  const int64_t lo = std::min(lo_of(a), lo_of(b));
  const int64_t hi = std::max(hi_of(a), hi_of(b));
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
  std::vector<std::pair<size_t, Val>> seeds;
};

Val val_of(const OuterValue& ov) {
  Val v;
  v.kind = ov.kind;
  v.leaf = ov.leaf;
  v.len = ov.len;
  v.rows = ov.rows;
  v.cols = ov.cols;
  v.dims = ov.dims;
  if (v.kind == ViewKind::Array && v.dims.empty()) v.dims = {v.len};
  v.is_int = ov.is_int;
  return v;
}

// The shape of a value as the caller sees it.
OuterValue outer_of(const Val& v) {
  OuterValue o;
  o.kind = v.kind;
  o.leaf = v.leaf;
  o.len = v.scalar() ? 1 : v.len;
  o.rows = v.rows;
  o.cols = v.cols;
  o.dims = v.dims;
  o.is_int = v.is_int;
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
  shape.known = true;
  shape.kv.assign(shape.scalar() ? 1 : (size_t)shape.len,
                  shape.is_int ? (double)INT_MIN
                               : std::numeric_limits<double>::quiet_NaN());
  return shape;
}

// An array's extents; a caller may describe a one-dimensional array by its
// length alone.
std::vector<int64_t> array_dims(const Val& v) {
  if (v.kind == ViewKind::Array && v.dims.empty()) return {v.len};
  return v.dims;
}

// The extents stan::model::assign compares: the array extents, then the
// leaf's (none for a scalar, the length for a vector, rows and columns for a
// matrix).
std::vector<int64_t> assign_dims(const Val& v) {
  switch (v.kind) {
    case ViewKind::Array:
      return array_dims(v);
    case ViewKind::Matrix:
      return {v.rows, v.cols};
    case ViewKind::Vector:
    case ViewKind::RowVector:
      return {v.len};
    case ViewKind::Flat:
      break;
  }
  return {};
}

// `b / A` of a row vector or matrix b by a matrix A: Stan's mdivide_right,
// b * inverse(A). A scalar divided by a matrix is elementwise.
bool matrix_division(const mir::Expr& e) {
  return e.name == "Divide__" && e.args.size() == 2 &&
         mir::is_unsized(e.args[1], mir::UnsizedLeaf::Matrix) &&
         (mir::is_unsized(e.args[0], mir::UnsizedLeaf::Matrix) ||
          mir::is_unsized(e.args[0], mir::UnsizedLeaf::RowVector));
}

// CmdStan's message for a whole assignment of `src` to `dst`, or "" where
// the sizes agree or the message is not reproduced.
std::string whole_assign_message(const std::string& name, const Val& dst,
                                 const Val& src) {
  const ViewKind leaf = dst.kind == ViewKind::Array ? dst.leaf : dst.kind;
  const AssignLeaf assign_leaf = leaf == ViewKind::Matrix   ? AssignLeaf::Matrix
                                 : leaf == ViewKind::Vector ? AssignLeaf::Vector
                                 : leaf == ViewKind::RowVector
                                     ? AssignLeaf::RowVector
                                     : AssignLeaf::Scalar;
  const size_t rank = leaf_rank(leaf);
  const std::vector<int64_t> dst_dims = assign_dims(dst);
  if (dst_dims.size() < rank) return "";
  return assign_size_mismatch(name, assign_leaf, dst_dims.size() - rank,
                              dst_dims, assign_dims(src));
}

bool same_shape(const Val& a, const Val& b) {
  if (a.kind != b.kind || a.leaf != b.leaf || a.len != b.len) return false;
  // An array's dims hold its leaf's extents too; a literal of matrices
  // also records rows and cols, and a declared array does not.
  if (a.kind == ViewKind::Array) return array_dims(a) == array_dims(b);
  return a.rows == b.rows && a.cols == b.cols && array_dims(a) == array_dims(b);
}

// Two bindings hold the same value: the same StanLIR value, or the same
// known contents.
bool same_value(const Val& a, const Val& b) {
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
      v.kind, v.leaf, v.dims, v.len, v.rows, v.cols);
}

// The view of a result the registries describe.
Val shaped(Val out, const FunctionArgumentShape& shape) {
  out.kind = function_view_kind(shape.container);
  out.rows = out.cols = 0;
  out.dims.clear();
  out.leaf = ViewKind::Flat;
  out.len = shape.storage_size;
  if (out.kind == ViewKind::Matrix) {
    out.rows = shape.dimensions[0];
    out.cols = shape.dimensions[1];
  } else if (out.kind == ViewKind::Array) {
    out.dims = shape.dimensions;
    out.leaf = function_view_kind(shape.array_leaf);
  }
  return out;
}

// Stan's serialized order (first index fastest) to graph order.
std::vector<double> serialized_to_graph(const std::vector<int>& values,
                                        const std::vector<int64_t>& dims) {
  std::vector<double> out;
  out.reserve(values.size());
  if (dims.size() <= 1) {
    for (int x : values) out.push_back((double)x);
    return out;
  }
  std::vector<int64_t> stride(dims.size(), 1);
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

const std::string kBreak =
    "\x01"
    "break";
const std::string kContinue =
    "\x01"
    "continue";
const std::string kReturn =
    "\x01"
    "return";
const std::string kResult =
    "\x01"
    "result";
// The k-th result of a function with several (a tuple, which stanc splits
// into its leaves): kResult for the first.
std::string result_key(size_t k) {
  return k == 0 ? kResult : kResult + "#" + std::to_string(k);
}
// The target that the region has added so far, when the region reads
// target(): a hidden local of scope 0 that control flow carries.
const std::string kTargetDelta =
    "\x01"
    "target_delta";

// Does the code read target(), directly or in a function it calls?
bool reads_target(const mir::Expr& e, const FunMap* funs,
                  std::set<std::string>* seen);
bool reads_target(const mir::Stmt& s, const FunMap* funs,
                  std::set<std::string>* seen) {
  bool found = false;
  mir::for_each_expr(s, [&](const mir::Expr& e) {
    found = found || reads_target(e, funs, seen);
  });
  // A call statement (foo_lp(...);): for_each_expr sees only its
  // arguments, not the function that it calls.
  if (const auto call = mir::user_defined_statement_call(s))
    found = found || reads_target(*call, funs, seen);
  for (const mir::Stmt& child : s.body)
    found = found || reads_target(child, funs, seen);
  return found;
}
bool reads_target(const mir::Expr& e, const FunMap* funs,
                  std::set<std::string>* seen) {
  if (mir::stateful_intrinsic_kind(e)) return true;
  if (e.kind == mir::Expr::FunApp && e.fn_lib == mir::Expr::Lib::UserDefined &&
      funs) {
    const std::string key = mir::function_key(e);
    const auto f = funs->find(key);
    if (f != funs->end() && seen->insert(key).second)
      for (const mir::Stmt& st : f->second->body)
        if (reads_target(st, funs, seen)) return true;
  }
  for (const mir::Expr& a : e.args)
    if (reads_target(a, funs, seen)) return true;
  return false;
}

// Whether running `f` has an effect that a reduce_sum chunk must not repeat
// or reorder: a print, reject or fatal error, a random draw, or a read or
// change of the target, in `f` or in a function that it calls or passes on.
bool observable_effects(const mir::FunDef& f, const FunMap* funs) {
  std::set<std::string> seen{mir::function_key(f.name, f.overload)};
  std::vector<const mir::FunDef*> todo{&f};
  bool found = false;
  auto visit_expr = [&](auto&& self, const mir::Expr& e) -> void {
    if (found) return;
    if (mir::stateful_intrinsic_kind(e) ||
        (e.kind == mir::Expr::FunApp && e.fn_suffix == mir::FnSuffix::Rng)) {
      found = true;
      return;
    }
    if (funs && (e.kind == mir::Expr::Var ||
                 (e.kind == mir::Expr::FunApp &&
                  e.fn_lib == mir::Expr::Lib::UserDefined))) {
      const std::string key = mir::function_key(e);
      const auto g = funs->find(key);
      if (g != funs->end() && seen.insert(key).second)
        todo.push_back(g->second);
    }
    for (const mir::Expr& a : e.args) self(self, a);
  };
  auto visit_stmt = [&](auto&& self, const mir::Stmt& s) -> void {
    if (found) return;
    if (s.kind == mir::Stmt::TargetPE ||
        message_action(mir::internal_name(s))) {
      found = true;
      return;
    }
    mir::for_each_expr(s,
                       [&](const mir::Expr& e) { visit_expr(visit_expr, e); });
    for (const mir::Stmt& child : s.body) self(self, child);
  };
  while (!todo.empty() && !found) {
    const mir::FunDef* g = todo.back();
    todo.pop_back();
    for (const mir::Stmt& st : g->body) visit_stmt(visit_stmt, st);
  }
  return found;
}

// Whether evaluating `e` may trigger observable effects (print, reject,
// fatal_error, FnCheck, RNG, or target/Jacobian state), directly or through
// any user function it calls.
bool expr_has_observable_effects(const mir::Expr& root, const FunMap* funs) {
  std::set<std::string> seen;
  std::vector<const mir::FunDef*> todo;
  bool found = false;
  auto visit_expr = [&](auto&& self, const mir::Expr& e) -> void {
    if (found) return;
    if (mir::stateful_intrinsic_kind(e) ||
        (e.kind == mir::Expr::FunApp && e.fn_suffix == mir::FnSuffix::Rng)) {
      found = true;
      return;
    }
    if (e.kind == mir::Expr::FunApp &&
        e.fn_lib == mir::Expr::Lib::UserDefined) {
      if (!funs) {
        found = true;
        return;
      }
      const std::string key = mir::function_key(e);
      const auto g = funs->find(key);
      if (g == funs->end()) {
        found = true;
        return;
      }
      if (seen.insert(key).second) todo.push_back(g->second);
    } else if (funs && e.kind == mir::Expr::Var) {
      const std::string key = mir::function_key(e);
      const auto g = funs->find(key);
      if (g != funs->end() && seen.insert(key).second)
        todo.push_back(g->second);
    }
    for (const mir::Expr& a : e.args) self(self, a);
  };
  auto visit_stmt = [&](auto&& self, const mir::Stmt& s) -> void {
    if (found) return;
    const std::string_view internal = mir::internal_name(s);
    if (s.kind == mir::Stmt::TargetPE || message_action(internal) ||
        internal == "FnCheck") {
      found = true;
      return;
    }
    if (const auto call = mir::user_defined_statement_call(s))
      visit_expr(visit_expr, *call);
    mir::for_each_expr(s,
                       [&](const mir::Expr& e) { visit_expr(visit_expr, e); });
    for (const mir::Stmt& child : s.body) self(self, child);
  };
  visit_expr(visit_expr, root);
  while (!todo.empty() && !found) {
    const mir::FunDef* g = todo.back();
    todo.pop_back();
    for (const mir::Stmt& st : g->body) visit_stmt(visit_stmt, st);
  }
  return found;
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
                               const std::vector<Val>& args,
                               const std::vector<bool>& live,
                               const std::vector<bool>& vars, bool propto,
                               bool values_only, const ModelPasses& passes,
                               const HigherOrderFn& higher_order = {});

// Does the expression print or draw random numbers, itself or in a function
// it calls? A for loop's upper bound runs again before every iteration, as
// in the C++ that stanc emits. Without these effects it gives the same
// value every time, so it can run once.
bool has_effect(const mir::Expr& e, const FunMap* funs,
                std::set<std::string>* seen);
bool has_effect(const mir::Stmt& s, const FunMap* funs,
                std::set<std::string>* seen) {
  if (s.kind == mir::Stmt::NRFunApp && s.fn_name == "FnPrint") return true;
  bool found = false;
  mir::for_each_expr(s, [&](const mir::Expr& e) {
    found = found || has_effect(e, funs, seen);
  });
  for (const mir::Stmt& child : s.body)
    found = found || has_effect(child, funs, seen);
  return found;
}
bool has_effect(const mir::Expr& e, const FunMap* funs,
                std::set<std::string>* seen) {
  if (e.kind == mir::Expr::FunApp && e.name.size() > 4 &&
      e.name.compare(e.name.size() - 4, 4, "_rng") == 0)
    return true;
  if (e.kind == mir::Expr::FunApp && e.fn_lib == mir::Expr::Lib::UserDefined &&
      funs) {
    const std::string key = mir::function_key(e);
    const auto f = funs->find(key);
    if (f != funs->end() && seen->insert(key).second)
      for (const mir::Stmt& st : f->second->body)
        if (has_effect(st, funs, seen)) return true;
  }
  for (const mir::Expr& a : e.args)
    if (has_effect(a, funs, seen)) return true;
  return false;
}

// Whether a statement or any user function it calls contains a While loop.
// Unrolling a For around such a body duplicates the While loop (and its
// state, containers, and code size) without enabling loop vectorization.
bool has_while(const mir::Expr& e, const FunMap* funs,
               std::set<std::string>* seen);
bool has_while(const mir::Stmt& s, const FunMap* funs,
               std::set<std::string>* seen) {
  if (s.kind == mir::Stmt::While) return true;
  bool found = false;
  mir::for_each_expr(s, [&](const mir::Expr& e) {
    found = found || has_while(e, funs, seen);
  });
  for (const mir::Stmt& child : s.body)
    found = found || has_while(child, funs, seen);
  return found;
}
bool has_while(const mir::Expr& e, const FunMap* funs,
               std::set<std::string>* seen) {
  if (e.kind == mir::Expr::FunApp && e.fn_lib == mir::Expr::Lib::UserDefined &&
      funs) {
    const std::string key = mir::function_key(e);
    const auto f = funs->find(key);
    if (f != funs->end() && seen->insert(key).second)
      for (const mir::Stmt& st : f->second->body)
        if (has_while(st, funs, seen)) return true;
  }
  for (const mir::Expr& a : e.args)
    if (has_while(a, funs, seen)) return true;
  return false;
}

// Whether a statement, or a user function that it calls, branches: an If,
// a loop, a jump or a conditional expression. An unrolled copy of such a
// statement folds the branches that its known integers decide.
bool branches(const mir::Expr& e, const FunMap* funs,
              std::set<std::string>* seen);
bool branches(const mir::Stmt& s, const FunMap* funs,
              std::set<std::string>* seen) {
  if (s.kind == mir::Stmt::For || s.kind == mir::Stmt::IfElse ||
      s.kind == mir::Stmt::While || s.kind == mir::Stmt::Break ||
      s.kind == mir::Stmt::Continue)
    return true;
  bool found = false;
  mir::for_each_expr(
      s, [&](const mir::Expr& e) { found = found || branches(e, funs, seen); });
  // A call statement (foo_lp(...);): for_each_expr sees only its
  // arguments, not the function that it calls.
  if (const auto call = mir::user_defined_statement_call(s))
    found = found || branches(*call, funs, seen);
  for (const mir::Stmt& child : s.body)
    found = found || branches(child, funs, seen);
  return found;
}
bool branches(const mir::Expr& e, const FunMap* funs,
              std::set<std::string>* seen) {
  if (e.kind == mir::Expr::TernaryIf) return true;
  if (e.kind == mir::Expr::FunApp && e.fn_lib == mir::Expr::Lib::UserDefined &&
      funs) {
    const std::string key = mir::function_key(e);
    const auto f = funs->find(key);
    if (f != funs->end() && seen->insert(key).second)
      for (const mir::Stmt& st : f->second->body)
        if (branches(st, funs, seen)) return true;
  }
  for (const mir::Expr& a : e.args)
    if (branches(a, funs, seen)) return true;
  return false;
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
    std::string name;
    std::optional<Binding> old;
    // bind_outer's caller value: an undo for a runtime If keeps it, as the
    // join sees the caller's value on both paths; a LoopSnapshot drops it
    // with the live-in it rolls back.
    bool outer = false;
  };
  std::vector<Entry> entries;
  // The names logged since the latest mark or undo.
  std::set<std::pair<size_t, std::string>> seen;
  // The scope depth of each open mark, innermost last. A scope at or past
  // the innermost depth is dropped whole when its mark is undone, so its
  // names are not logged.
  std::vector<size_t> depths;
  void note(size_t level, const std::string& name, const Binding* old) {
    if (depths.empty() || level >= depths.back()) return;
    if (!seen.emplace(level, name).second) return;
    entries.push_back(Entry{
        level, name, old ? std::optional<Binding>(*old) : std::nullopt, false});
  }
};

// One scope's names. Every access that can change a binding (a mutable
// find, operator[], erase) logs it in the lowerer's ScopeLog first.
class Scope {
 public:
  using Map = std::map<std::string, Binding>;
  Scope() = default;
  Scope(ScopeLog* log, size_t level) : log_(log), level_(level) {}
  Map::const_iterator find(const std::string& name) const {
    return map_.find(name);
  }
  Map::iterator find(const std::string& name) {
    const auto it = map_.find(name);
    if (it != map_.end()) note(name, &it->second);
    return it;
  }
  Map::const_iterator begin() const { return map_.begin(); }
  Map::const_iterator end() const { return map_.end(); }
  Map::iterator end() { return map_.end(); }
  size_t count(const std::string& name) const { return map_.count(name); }
  Binding& operator[](const std::string& name) {
    const auto it = map_.find(name);
    if (it != map_.end()) {
      note(name, &it->second);
      return it->second;
    }
    note(name, nullptr);
    return map_[name];
  }
  void erase(const std::string& name) {
    const auto it = map_.find(name);
    if (it == map_.end()) return;
    note(name, &it->second);
    map_.erase(it);
  }
  // bind_outer: logged as ScopeLog::Entry::outer, whatever was logged before.
  void bind_outer(const std::string& name, Binding b) {
    if (log_ && !log_->depths.empty()) {
      const auto it = map_.find(name);
      log_->entries.push_back(ScopeLog::Entry{
          level_, name,
          it == map_.end() ? std::nullopt : std::optional<Binding>(it->second),
          true});
    }
    map_[name] = std::move(b);
  }
  void restore(const std::string& name, std::optional<Binding> old) {
    if (old)
      map_[name] = std::move(*old);
    else
      map_.erase(name);
  }

 private:
  void note(const std::string& name, const Binding* old) {
    if (log_) log_->note(level_, name, old);
  }
  Map map_;
  ScopeLog* log_ = nullptr;
  size_t level_ = 0;
};
using Scopes = std::vector<Scope>;

// One inlined function body (or a callback's).
struct Frame {
  size_t scope_base = 0;
  bool has_return = false;  // the frame declared kReturn
  // Whether each formal is a var, and whether locals are.
  std::map<std::string, bool> formals;
  bool locals = true;
  bool propto = true;
  // The formals map is authoritative (a function body, or a caller that
  // passed CallTypes); otherwise every variable counts as a var.
  bool typed = false;
  // A non-void function's declared result.
  std::optional<mir::UnsizedView> result_view;
  // Every declared result, in order: one, or a tuple's leaves.
  std::vector<mir::UnsizedView> result_views;
  // A data argument's expression at the call site, with the caller's known
  // integers as literals and only data names left (literalize_locals). Stan
  // never assigns a formal, so the formal stands for it throughout.
  std::map<std::string, mir::Expr> formal_exprs;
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
  void begin(FunctionRole role) {
    fn_ = b_.begin_function(role);
    scopes_.clear();
    scopes_.emplace_back(&scope_log_, 0);
    frames_.assign(1, Frame{});
  }
  // Lowers into region `r` of the function `fn` that another builder is
  // building (lower_stdlib_part).
  void adopt(uint32_t fn, RegionId r) {
    fn_ = fn;
    b_.set_region(r);
    scopes_.clear();
    scopes_.emplace_back(&scope_log_, 0);
    frames_.assign(1, Frame{});
  }
  ValueId stdlib_part(const mir::FunDef& f, const StdlibPartCall& call);
  ValueId param(const Val& shape, bool static_var, bool active) {
    Type t = shape.scalar() ? Type::scalar(shape.is_int ? Elem::I32 : Elem::F64)
                            : Type::vec((int32_t)shape.len);
    return b_.param(t, static_var, active);
  }
  void bind(const std::string& name, Val v, bool var_type) {
    scopes_.back()[name] = Binding{std::move(v), var_type};
  }
  void bind_outer(const std::string& name, const Val& v, bool var_type) {
    // Both paths of an enclosing runtime If see the new caller value too.
    scopes_.front().bind_outer(name, Binding{v, var_type});
  }
  Frame& frame() { return frames_.back(); }

  ModelLowerOptions opts;
  std::vector<std::string> assigned_outer;
  // Every name that the region's statement assigns anywhere. A loop may
  // assign a name after the statement that reads it, so only a name outside
  // this set certainly holds the caller's value throughout.
  std::set<std::string> region_assigned_;
  int64_t unroll_max = kUnrollMax;
  // Zero-size local declarations and the shapes that an earlier pass
  // learned for them (AdoptShape).
  std::map<std::string, OuterValue> local_shapes;
  // A zero-size local's key in local_shapes: its name and how many
  // declarations of that name came before it in this pass. Lowering is
  // deterministic, so the key names the same declaration in every pass.
  struct ZeroDecl {
    std::string key;
    RegionId region;
    size_t scope_level = 0;
    size_t frame_depth = 0;
    int runtime_ifs = 0;
    bool read = false;
  };
  std::map<std::string, ZeroDecl> zero_decls_;
  // Locals whose size came from local_shapes, not their declaration.
  std::set<std::string> adopted_;
  std::map<std::string, int> decl_count_;
  // The region reads target(): target_add also updates kTargetDelta.
  bool track_target_ = false;
  // Whole models: every for loop with known bounds stays rolled except
  // those in unroll_loops_, which a refusal inside their rolled form named.
  bool roll_first_ = false;
  // The innermost rolled loop with known trips keeps a density call whose
  // integer outcome only the trip knows (runtime_outcome_density).
  bool rolled_outcomes_ = false;
  // for_stmt adds a loop that it unrolls after a refusal (LoopSnapshot).
  std::set<const mir::Stmt*>* unroll_loops_ = nullptr;
  // Whole models: the statements that version_stmt splits, which a refusal
  // for an integer that is not known named. for_stmt adds one locally when
  // retrying a rolled loop from a LoopSnapshot.
  std::set<const mir::Stmt*>* version_stmts_ = nullptr;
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
  std::vector<const mir::Stmt*> int_loops_;
  // Statements currently being lowered, outermost first (as origin(&s)).
  // `stable` is false inside temporary MIR copies (e.g. check-only function
  // prefixes) whose Stmt* pointers are destroyed on unwind.
  struct StmtFrame {
    const mir::Stmt* stmt = nullptr;
    bool stable = true;
  };
  std::vector<StmtFrame> stmt_stack_;
  int temp_mir_depth_ = 0;
  // Original statements lowered so far, used to check whether a statement
  // chosen for versioning was already lowered before a LoopSnapshot.
  std::vector<const mir::Stmt*> seen_stmts_;
  [[noreturn]] void refuse(std::string why,
                           const mir::Stmt* version = nullptr) const {
    throw Refuse{std::move(why), unroll_.loop, unroll_.mark, version};
  }
  // The body of the user-defined function that `call` names.
  const mir::FunDef& user_function(const mir::Expr& call) const {
    if (!funs_) refuse("user function " + call.name + " without bodies");
    const mir::FunDef* f = mir::find_function(*funs_, call);
    if (!f) refuse("unknown function " + call.name);
    return *f;
  }
  // The statement that each lowered copy of a statement (version_extent,
  // version_stmt) was made from, so that a retry names the same statement
  // whichever copy refused.
  struct StmtOriginMap {
    static const mir::Stmt* tomb() {
      return reinterpret_cast<const mir::Stmt*>(uintptr_t{1});
    }
    static size_t hash_ptr(const mir::Stmt* p) {
      uintptr_t x = reinterpret_cast<uintptr_t>(p);
      x ^= x >> 30;
      x *= 0xbf58476d1ce4e5b9ULL;
      x ^= x >> 27;
      x *= 0x94d049bb133111ebULL;
      x ^= x >> 31;
      return static_cast<size_t>(x);
    }
    std::vector<std::pair<const mir::Stmt*, const mir::Stmt*>> slots;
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
      std::vector<std::pair<const mir::Stmt*, const mir::Stmt*>> next(
          new_cap, {nullptr, nullptr});
      const size_t mask = new_cap - 1;
      const mir::Stmt* const t = tomb();
      for (const auto& kv : slots) {
        if (kv.first == nullptr || kv.first == t) continue;
        size_t i = hash_ptr(kv.first) & mask;
        while (next[i].first != nullptr) i = (i + 1) & mask;
        next[i] = kv;
      }
      slots.swap(next);
      tombs = 0;
    }

    STANLI_LM_NOINLINE const mir::Stmt* get(const mir::Stmt* k) const {
      if (slots.empty() || k == nullptr) return nullptr;
      const size_t mask = slots.size() - 1;
      size_t i = hash_ptr(k) & mask;
      while (slots[i].first != nullptr) {
        if (slots[i].first == k) return slots[i].second;
        i = (i + 1) & mask;
      }
      return nullptr;
    }

    STANLI_LM_NOINLINE bool insert(const mir::Stmt* k, const mir::Stmt* v) {
      if (slots.empty())
        rehash(16);
      else if ((live + tombs + 1) * 2 > slots.size())
        rehash((live + 1) * 4 > slots.size() ? slots.size() * 2 : slots.size());
      const size_t mask = slots.size() - 1;
      const mir::Stmt* const t = tomb();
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

    STANLI_LM_NOINLINE void erase(const mir::Stmt* k) {
      if (slots.empty()) return;
      const size_t mask = slots.size() - 1;
      size_t i = hash_ptr(k) & mask;
      while (slots[i].first != nullptr) {
        if (slots[i].first == k) {
          slots[i] = {tomb(), nullptr};
          --live;
          ++tombs;
          return;
        }
        i = (i + 1) & mask;
      }
    }
#undef STANLI_LM_NOINLINE
  };
  StmtOriginMap origin_;
  const mir::Stmt* origin(const mir::Stmt* s) const {
    const mir::Stmt* found = origin_.get(s);
    return found ? found : s;
  }
  std::vector<const mir::Stmt*> origin_log_;
  void map_origin(const mir::Stmt& copy, const mir::Stmt& from) {
    if (origin_.insert(&copy, origin(&from))) origin_log_.push_back(&copy);
    for (size_t k = 0; k < copy.body.size() && k < from.body.size(); ++k)
      map_origin(copy.body[k], from.body[k]);
  }
  std::deque<mir::Stmt> versioned_stmts_;
  // A statement with a literal choice `c ? i : j` on a plain integer
  // condition c (stmt_choice) that version_stmts_ names, and c not known:
  // lowers the statement once with each arm in place of every choice on c,
  // inside an If on c, so that each copy sees a known integer. c cannot
  // throw or have an effect, so evaluating it first keeps the statement's
  // order of evaluation and its errors. False when that does not apply.
  bool version_stmt(const mir::Stmt& s);
  // Refuses an integer that is not known at compile time, naming the
  // innermost statement being lowered that version_stmt could split and
  // has not yet.
  [[noreturn]] void refuse_unknown_int(std::string why);

  // --- values
  ValueId materialize(const Val& x);
  ValueId as_real(const Val& x);
  ValueId as_i1(const Val& x);
  Val to_real(Val x);
  Val expr(const mir::Expr& e);

  // --- statements
  void stmts(const std::vector<mir::Stmt>& list, size_t from = 0,
             FunctionRef<void()> after_clear = nullptr,
             bool* continued = nullptr);
  // Whether the ops that `region` gained from position `from` on include a
  // Reject, which always throws, in a function body whose results all have
  // values. The rest of the statement list never runs, and lowering it
  // could refuse shapes that the reject names (a stdlib density's size
  // check, then its terms).
  bool rejected_since(RegionId region, size_t from) {
    if (frames_.size() < 2 || b_.current_region() != region) return false;
    const std::vector<OpId>& ops = m_.region(region).ops;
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
  bool version_extent(const std::vector<mir::Stmt>& list, size_t k,
                      size_t limit = SIZE_MAX);
  // The values an integer expression can take, from its literals, known
  // integer names and conditional arms, or false.
  bool small_int_values(const mir::Expr& e, std::set<long>* out);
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
  std::vector<IntSet> value_sets_;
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
  std::vector<std::pair<uint32_t, IntSet>> value_set_log_;
  static constexpr size_t kMaxExtentVersions = 8;
  // The largest set recorded, and the most index combinations that
  // int_read_domain visits.
  static constexpr size_t kMaxIntDomain = size_t{1} << 16;
  static constexpr size_t kMaxDomainVisits = size_t{1} << 20;
  // Records the values of `read`, a scalar read of the known integer array
  // `base` at the Single indexes `index` (one per axis), when every index is
  // known or has recorded values.
  void int_read_domain(const Val& base, const std::vector<Val>& index,
                       const Val& read);
  // Records [lo, hi] as the values of a rolled loop's index `i`.
  void loop_index_domain(ValueId i, const Val& lo, const Val& hi);
  // Lowered copies of statement lists that version_extent made; a deque
  // keeps their addresses for the rest of the lowering.
  std::deque<std::vector<mir::Stmt>> versioned_lists_;
  size_t extent_versions_ = 1;
  void stmt(const mir::Stmt& s);
  // The body of a function frame; the result (kResult) if it has one.
  // `result`, when given, is the shape that the caller knows the result
  // has, so that a return inside a loop can carry it.
  std::optional<Val> function_body(const mir::FunDef& f,
                                   const std::vector<Val>& args,
                                   const std::vector<bool>& arg_var,
                                   bool propto, const Val* result = nullptr);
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
  std::optional<Val> callee_body(const mir::FunDef& f,
                                 const std::vector<Val>& args,
                                 const std::vector<bool>& arg_var, bool propto,
                                 const Val* result = nullptr) {
    // No caller's formal expressions reach f here.
    pending_formal_exprs_.clear();
    if (std::optional<Val> out = custom_vjp_call(f, args, arg_var, propto))
      return out;
    return function_body(f, args, arg_var, propto, result);
  }
  Binding* lookup(const std::string& name);

  // --- integer upper-bound tracking and bounded containers
  std::optional<int64_t> int_lo_of(const Val& v) const;
  std::optional<int64_t> int_hi_of(const Val& v) const;
  void refine_int_bounds(const mir::Expr& cond, bool negate);
  ValueId check_bounded_dim(ValueId d, int64_t cap, const char* label);
  ValueId active_rows(const Val& v);
  ValueId active_cols(const Val& v);
  ValueId active_len(const Val& v);
  Val bounded_zero_container(ViewKind kind, ViewKind leaf, int64_t max_r,
                             int64_t max_c, int64_t max_len,
                             std::vector<int64_t> dims, bool is_int,
                             ValueId rt_r, ValueId rt_c);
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
  STANLI_LOWER_NOINLINE bool try_bounded_declare(const mir::Stmt& s);
  STANLI_LOWER_NOINLINE std::optional<Val> try_bounded_indexed(
      const Val& base, const std::vector<mir::Expr>& idx);
  STANLI_LOWER_NOINLINE bool try_bounded_assign(const mir::Stmt& s,
                                                Binding* target,
                                                const Val& base,
                                                const Val& rhs);
  struct Selection;
  STANLI_LOWER_NOINLINE std::optional<Val> narrow_bounded_rhs(
      const std::string& lhs, const Selection& sel, const Val& rhs);
  STANLI_LOWER_NOINLINE std::optional<Val> try_bounded_shape_query(
      const mir::Expr& e, const BuiltinSpec& q, const Val& v);
  STANLI_LOWER_NOINLINE std::optional<Val> try_bounded_reduction(
      const mir::Expr& e);
  STANLI_LOWER_NOINLINE std::optional<Val> try_bounded_elementwise(
      const mir::Expr& e);
  STANLI_LOWER_NOINLINE std::optional<Val> try_bounded_linalg(
      const mir::Expr& e);
#undef STANLI_LOWER_NOINLINE
  // One-shot memo for operands already evaluated by a conservative
  // may_contain_bounded() peek so fallthrough lowering never re-evaluates them.
  std::map<const mir::Expr*, Val> pre_eval_;
  const mir::Expr* skip_bounded_expr_ = nullptr;
  Val fallthrough_with_pre_eval(const mir::Expr& e, std::vector<Val> args);
  bool may_contain_bounded(const mir::Expr& a, bool include_1d_slices = false,
                           int depth = 0);

  // --- scopes and flags
  void push_scope() { scopes_.emplace_back(&scope_log_, scopes_.size()); }
  void pop_scope() { scopes_.pop_back(); }
  Binding* find_local(const std::string& name, size_t* level = nullptr,
                      bool mark_read = true);
  // Replaces each read of a known integer local with its literal. False
  // when the expression reads any other local.
  bool literalize_locals(mir::Expr* e);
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
    const mir::Expr* literal = nullptr;
    RuntimeRange range;
  };
  // nullopt, having evaluated nothing, unless `arg` is a range of a vector
  // with a bound that is not a literal.
  std::optional<RangeArgument> runtime_range(const mir::Expr& arg);
  // A copy of `e` whose argument k is `arg`, kept alive with the lowering.
  const mir::Expr& with_argument(const mir::Expr& e, size_t k,
                                 const mir::Expr& arg);
  std::deque<mir::Expr> rewritten_exprs_;
  // A kernel call with 1 or 2 runtime ranges (OP_LOG_SUM_EXP, OP_PROD_VEC,
  // OP_SUM_VEC, OP_MEAN, OP_SD, OP_VARIANCE, OP_DOT), for at most two ranges.
  Val ranged_kernel(uint16_t opcode, const std::vector<RuntimeRange>& rs,
                    Val out, uint8_t variant, uint8_t adjoint_mask,
                    const std::string& name);
  // Generic rolled For(k = 0..N-1) lowering for reductions over composed
  // elementwise expressions containing runtime 1D slices, and for
  // scalar-vectorizable densities called on runtime 1D slice(s).
  struct RuntimeSliceCtx;
  std::optional<Val> runtime_slice_loop(const mir::Expr& e);
  // dot_product with an argument that is a range with runtime bounds.
  std::optional<Val> dot_product_of_runtime_ranges(const mir::Expr& e);
  // A paired reduction (dot_product, dot_self, squared_distance) of its
  // lowered arguments a and b (b is a for one argument).
  Val paired_reduction(const mir::Expr& e, const BuiltinSpec& paired,
                       const Val& a, const Val& b);
  // `read`: the region needs the caller's value. An outer name that the
  // region first overwrites whole, unconditionally, needs only its view.
  Binding* extern_binding(const std::string& name, bool read = true);
  enum class FlagState { Clear, Set, Runtime };
  FlagState flags();
  ValueId flags_clear();
  void set_flag(const std::string& name, int value);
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
  void for_stmt(const mir::Stmt& s);
  void while_stmt(const mir::Stmt& s);
  // The trips of a while loop that may break, continue or return, from
  // `trip` on, while its condition is known; then the rest of the loop.
  // `nested` counts the Ifs on run-time flags that enclose this trip.
  void fold_exiting_while(const mir::Stmt& s, int64_t trip, int64_t nested);
  void unroll(const mir::Stmt& s, long k, long hi);
  void rolled_for(const mir::Stmt& s, const Val& lo, const Val& hi);
  void while_loop(const mir::Stmt* for_stmt, const mir::Stmt& body,
                  const std::vector<mir::Stmt>& source_body,
                  const mir::Expr* cond, const Val* lo);
  std::vector<std::string> carried_names(const mir::Stmt& body);

  // --- zero-size locals that a branch on parameters sizes
  // The binding of `name`'s empty status, or null when nothing tracks it.
  // An outer local's status binds on first use.
  Binding* empty_status(const std::string& name);
  // A read of `name`: stops the evaluation where no path assigned it.
  void require_assigned(const std::string& name);
  // A whole assignment of `name`: it is assigned on this path.
  void note_assigned(const std::string& name);

  // --- statements
  void declare(const mir::Stmt& s);
  void assign(const mir::Stmt& s);
  // `s` with `rhs` as its value, already lowered.
  void assign_value(const mir::Stmt& s, Val rhs);
  // `(a, b, ...) = f(...)`: each result of f to one variable, whole.
  void multi_assign(const mir::Stmt& s);
  // The results of the last function_body of a function with several.
  std::vector<Val> results_;
  void target_add(const mir::Stmt& s);
  void add_to_target(const Val& v);
  void message(const mir::Stmt& s, MessageAction action);
  // A constraint check of a transformed parameter or generated quantity
  // (FnCheck): the graph's check kernel, in statement order.
  void check(const mir::Stmt& s);
  void check_matching_dims(const mir::Stmt& s);
  void deferred_error(MessageError error, const std::string& text);
  void validate_size(const mir::Stmt& s);
  void validate_size_positive(const mir::Stmt& s);
  void validate_size_unit_vector(const mir::Stmt& s);
  void check_greater_or_equal(const mir::Stmt& s);
  struct CsrTriple {
    std::vector<double> w;
    std::vector<double> v;
    std::vector<double> u;
  };
  std::optional<CsrTriple> extract_csr(const Val& raw,
                                       const std::string& name) const;
  std::optional<CsrTriple> extract_csr_expr(const mir::Expr& mat_expr,
                                            const std::string& name);
  void track_target_delta(const Val& v, ValueId x);

  // --- expressions
  Val var(const mir::Expr& e);
  Val indexed(const mir::Expr& e);
  Val call(const mir::Expr& e);
  Val call_constructor(const mir::Expr& e, const BuiltinSpec& ctor);
  Val call_linspaced_runtime(const mir::Expr& e, const BuiltinSpec& ctor,
                             int64_t n, const std::vector<Val>& arg_vals,
                             bool integer_result);
  Val call_slice_view(const mir::Expr& e, const BuiltinSpec& slice);
  Val call_builtin(const mir::Expr& e, const BuiltinSpec& builtin);
  Val call_solve(const mir::Expr& e, const BuiltinSpec& solve);
  Val call_binary_op(const mir::Expr& e);
  Val call_unary_op(const mir::Expr& e);
  Val user_call(const mir::Expr& e, const mir::FunDef& f, bool void_call);
  // A call of a function with `@vjp(g)`: the primal's values, and a
  // CustomVjp whose pullback is g's body. Null when f has no pullback here
  // (no differentiable argument is a var, or write_array).
  std::optional<Val> custom_vjp_call(const mir::FunDef& f,
                                     const std::vector<Val>& args,
                                     const std::vector<bool>& vars,
                                     bool propto);
  // A call of a function with `@grad(vg)`: vg's body, inline and once.
  // Its first result is f's value. With an active argument outside
  // write_array, a CustomVjp carries that value, and the pullback scales
  // the incoming adjoint by the partials that vg computed; otherwise the
  // value alone. The partials that nothing reads go to grad_values_.
  Val grad_call(const mir::FunDef& f, const std::string& vg_name,
                const std::vector<Val>& args, const std::vector<bool>& vars,
                bool propto);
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
  bool autodiff(const mir::Expr& e) const;
  // Whether any argument of the call is autodiff.
  bool any_autodiff(const mir::Expr& call) const;
  // Whether a choice that follows the operand's C++ type takes the var
  // form: autodiff in log_prob, the MIR adlevel in write_array.
  bool var_operand(const mir::Expr& e) const;
  Val eval_extent_int(const mir::Expr& e);
  long int_of(const mir::Expr& e);
  std::optional<long> eval_concrete_int(
      const mir::Expr& e, bool had_prior_effect, bool* ev_used_rng,
      std::optional<std::pair<MessageError, std::string>>* deferred_err);
  bool try_int(const mir::Expr& e, long* out);
  // An integer expression as c + sum(k_v * v) over unknown integer SSA
  // values v, from literals, known integers, unknown integer names, +, -
  // and products by a known factor. False for any other expression.
  struct Affine {
    long c = 0;
    std::map<uint32_t, long> terms;
  };
  bool affine_int(const mir::Expr& e, Affine* out);
  bool affine_int_pure(const mir::Expr& e, Affine* out);
  bool int32_range_pure(const mir::Expr& e, int64_t* lo_out, int64_t* hi_out);
  bool is_fixed_width_affine_bounds_pure(const mir::Expr& lo_e,
                                         const mir::Expr& hi_e, int64_t len);
  bool is_fixed_width_affine_slice_pure(const mir::Expr& slice_e);

  // Index resolution: a flat 0-based offset per selected cell, and the view
  // of the selection.
  struct Selection {
    std::vector<int64_t> offsets;  // static part, one per cell
    ValueId shift;                 // runtime I32 added to every offset
    // Runtime I32 vector, one per cell, added to the offsets: the part of
    // a multi-index whose values are known only at run time.
    ValueId cell_shift;
    Val shape;                   // view of the result (no value)
    bool collapsed = false;      // a single cell selected by Single indices
    bool size_rejected = false;  // leading array assign size check rejected
    // The value of each axis's index, while every index is Single.
    std::vector<Val> single_index;
  };
  Selection select(const Val& base, const std::vector<mir::Expr>& idx,
                   bool assign, const std::string* assign_name = nullptr,
                   const Val* assign_rhs = nullptr);
  // CmdStan's message for an indexed assignment whose selection and value
  // differ in size.
  std::string slice_assign_message(const std::string& name, const Val& base,
                                   const std::vector<mir::Expr>& idx,
                                   const Selection& sel, const Val& rhs);
  ValueId offset_vector(const Selection& sel);
  Val gather(const Val& base, const Selection& sel);
  // The runtime offset of a matrix slice (col, row, sub_col, block) whose
  // positions runtime[k] are known only at run time; indexes holds 1 for
  // them and the known arguments. Emits Stan Math's out_of_range checks of
  // those positions in its order.
  ValueId slice_position_shift(const std::string& name, BuiltinSlice slice,
                               const Val& matrix,
                               const std::vector<int64_t>& indexes,
                               const std::vector<Val>& runtime);

  // --- calls
  Val kernel(uint16_t opcode, const std::vector<Val>& args, Val out,
             uint8_t variant, uint8_t adjoint_mask, std::vector<int32_t> idata,
             const std::string& name,
             std::shared_ptr<const void> udata = nullptr);
  // A random number generator call in generated quantities (OP_RNG).
  Val rng(const mir::Expr& e);
  // map_rect, with its callback inlined once per job.
  Val map_rect(const mir::Expr& e);
  Val reduce_sum(const mir::Expr& e);
  // reduce_sum as an OP_REDUCE_SUM kernel over chunk programs
  // (ModelLowerOptions::reduce_sum), or nothing with a note of why not.
  std::optional<Val> parallel_reduce_sum(const mir::Expr& e,
                                         const mir::FunDef& f,
                                         const std::vector<Val>& args,
                                         const std::vector<bool>& vars,
                                         int64_t n, const Val& grainsize,
                                         bool propto);
  void reduce_sum_note(const mir::Expr& e, const std::string& why);
  // An argument as a chunk program sees it: its known value, when it has
  // one (data included), or the parent's value.
  Val chunk_view(const Val& v) const;
  // `len` values of `base` from storage offset `at`, viewed as `shape`.
  Val sub_range(const Val& base, int64_t at, int64_t len, Val shape);
  // Reductions (sum, mean, sd, variance, min, max, prod, log_sum_exp) over a
  // vector's runtime slice bounds (v[lo:hi], head(v, n), tail(v, n)).
  std::optional<Val> ranged_reduction(const mir::Expr& e);
  Val elementwise_unary(UnaryOp op, uint32_t aux, const Val& a, bool integer);
  Val elementwise_binary(BinaryOp op, const Val& a, const Val& b, uint8_t law,
                         bool integer);
  // pow(a, b) for a var base `a` and a constant exponent that Stan Math
  // special-cases; nullopt otherwise.
  std::optional<Val> var_pow(const Val& a, const Val& b);
  Val compare(CmpOp op, const Val& a, const Val& b);
  Val density(const mir::Expr& e, const DensitySpec& spec);
  Val bounded_density(const mir::Expr& e, const DensitySpec& spec,
                      const std::vector<Val>& evaluated);
  // A call of a Stan function that runtime/stdlib defines (stdlib_mir.hpp):
  // the stdlib function `f`, inlined, through its pullback when it has
  // one. With `flat`, f is the vector form of an elementwise function, and
  // each container argument goes in as a vector of its elements.
  std::optional<Val> stdlib_call(const mir::Expr& e, const mir::FunDef& f,
                                 bool elementwise);
  // A stdlib intrinsic (include_summand, any_empty, stanli_idx, fixed6,
  // ldlt_d) called inside a stdlib function.
  Val stdlib_intrinsic_call(const mir::Expr& e);
  // What any_empty() and stanli_idx() give inside the stdlib call being
  // lowered: whether any of its container arguments is empty, and the
  // element that a vectorized check reads (0: a scalar argument).
  struct StdlibContext {
    bool any_empty = false;
    Val idx;
  };
  std::vector<StdlibContext> stdlib_context_;
  // A density whose integer arguments write_array computes as it runs
  // (OP_RUNTIME_INT_DENSITY, density_registry.hpp). `evaluated` holds the
  // leading arguments already lowered by density() so effects are not repeated.
  Val runtime_int_density(const mir::Expr& e, const DensitySpec& spec,
                          const std::vector<Val>& evaluated);
  // A density in log_prob whose scalar integer arguments are only known as
  // the program runs (a planned RuntimeIntDensity). It keeps a loop over
  // observed outcomes rolled; the refusal it answers otherwise unrolls the
  // loop. `evaluated` holds the leading arguments already lowered by density().
  Val runtime_outcome_density(const mir::Expr& e, const DensitySpec& spec,
                              const std::vector<Val>& evaluated);
  // `lowered`, when given, holds the arguments that the caller has
  // already lowered: lowering one again would repeat its ops and its
  // effects, and double the work for each level of a recursive call.
  Val builtin_kernel(const mir::Expr& e, const BuiltinSpec& spec,
                     const std::vector<Val>* lowered = nullptr);
  // A MatrixOp builtin. A function that returns a tuple (qr, svd, ...)
  // needs `parts`, which receives each result.
  Val matrix_builtin(const mir::Expr& e, const BuiltinSpec& spec,
                     std::vector<Val>* parts);
  Val fold_or_defer(FunctionRef<double()> f, bool is_int);
  // An integer operation of integer operands, at least one a container,
  // element by element: `f` takes scalar operands (`b` null for a unary
  // operation). Known elements stay known.
  Val int_elementwise(const Val& a, const Val* b,
                      FunctionRef<Val(const Val&, const Val*)> f);
  Val make_array(const mir::Expr& e);
  // Two container operands of a binary operator differ in shape. Where
  // the operator has one, Stan Math's check_matching_dims message is raised
  // when the statement runs, and the result stands in for the operator's;
  // other mismatches refuse.
  Val view_mismatch(const mir::Expr& e, const Val& a, const Val& b);
  // How many deferred errors lowering has emitted, and the region of the
  // last one: code that follows it in that region never runs.
  size_t rejects_ = 0;
  // The text of the last deferred_error, which a refusal can name.
  std::string last_deferred_;
  RegionId reject_region_;
  // Whether a deferred error earlier in the current region always throws
  // before the code that is lowered now runs.
  bool unreachable() const {
    return rejects_ != 0 && reject_region_ == b_.current_region();
  }
  Val transform(const mir::Expr& e, const CallableTransformSpec& spec);
  // A structured inverse transform (`simplex_unconstrain`, ...) through
  // OP_FREE_STRUCTURED.
  Val free_structured(const mir::Expr& e, const CallableTransformSpec& spec);
  // lower_bound_unconstrain and the other one-value-per-element inverses,
  // composed from elementwise operations as Stan Math writes them.
  Val free_bound(const mir::Expr& e, const CallableTransformSpec& spec);
  Val extrema(const mir::Expr& e, const mir::ExtremaCall& call);
  // The sum of a's values; `grouping` is SumGrouping::Compensated for
  // values without autodiff.
  Val sum(const Val& a, bool integer,
          SumGrouping grouping = SumGrouping::InOrder);
  // Matrix library functions that the graph lowering builds from several
  // kernels (tcrossprod, quad_form_diag, the GP covariances,
  // csr_matrix_times_vector, gaussian_dlm_obs_lpdf), with the same kernels.
  std::optional<Val> matrix_function(const mir::Expr& e);

  // --- whole-model programs (lower_mir_model)
  // A parameter read: the free values from the kParamsIn live-in through
  // the host's constrain kernel; the Jacobian joins jac_sum_.
  void read_param(const mir::Stmt& s);
  // An FnWriteParam: the value written becomes the next column.
  void write_param(const mir::Stmt& s);
  ValueId params_in_;
  bool whole_model_ = false;
  // The driver binds data before the statements: not integer data, which
  // extern_ints keeps known.
  bool prebinding_ = false;
  // Binds a data variable from Module::data_pool; null when it is not data.
  Binding* data_binding(const std::string& name);
  // The data variable that each data_binding value holds, by value id.
  std::vector<std::string> data_names_;
  // And where its values start in Module::data_pool (-1 if absent).
  std::vector<int64_t> data_at_;
  // A scalar read of data at a compile-time offset, by value id: its value.
  // Data never changes, so a comparison of such reads folds (a loop that
  // counts observations then gives its counters values at compile time).
  // The read itself stays an op, so arithmetic still reads the data.
  std::vector<std::optional<double>> data_scalars_;
  void set_data_binding(uint32_t vid, const std::string& name, int64_t at) {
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
  std::optional<double> fixed_scalar(const Val& v) const;
  // The passes that the program runs, which reduce_sum's chunk programs run
  // too (null outside lower_mir_model).
  const ModelPasses* passes_ = nullptr;
  // LowerResult::reduce_sum_fallbacks, reduce_sum_chunks, reduce_sum_notice.
  std::vector<std::string> reduce_sum_fallbacks_;
  std::vector<int64_t> reduce_sum_chunks_;
  std::string reduce_sum_notice_;
  // user_call's formal_exprs for the next function_body.
  std::map<std::string, mir::Expr> pending_formal_exprs_;
  // The constrained parameters in read order (log_prob's results).
  std::vector<Val> param_vals_;
  // The sum of the Jacobian terms so far, in read order (CmdStan's lp__).
  std::optional<Val> jac_sum_;
  // LowerResult::jacobian_terms.
  bool jacobian_terms_ = false;
  // LowerResult::used_rng.
  bool used_rng_ = false;
  // write_array's columns in emission order.
  std::vector<Val> columns_;
  std::vector<WriteColumn> column_info_;

  // Whether `e`'s propto normalization is active in the current frame.
  // Refuses when `opts.refuse_propto` is set (compile-time evaluation without
  // autodiff types).
  bool propto_active(const mir::Expr& e) const {
    const bool on = e.fn_propto && frames_.back().propto;
    if (on && opts.refuse_propto)
      refuse(e.name +
             ": the terms propto drops depend on autodiff types that "
             "compile-time evaluation does not know");
    return on;
  }
  bool in_prepare_data_ = false;
  const std::set<std::string>* prepare_input_names_ = nullptr;
  WaRng* prepare_rng_ = nullptr;
  std::vector<CsrTriple>* csr_memo_ = nullptr;
  size_t csr_memo_cursor_ = 0;
  std::vector<long>* int_memo_ = nullptr;
  size_t int_memo_cursor_ = 0;
  std::function<bool(const mir::Expr&, long*)> fallback_int_;
  bool bind_read_data_value(const std::string& name, const std::string& key,
                            const DataMap::Entry& entry, Val* v, bool strict);
  void prepare_read_data(const mir::Stmt& s);

  // --- transform_inits programs (lower_mir_transform_inits)
  struct DeferredInitSlice {
    TransformInitsParam p;
    const TransformInitsParam* whole = nullptr;
    const mir::Transform* transform = nullptr;
    std::vector<int64_t> indices;
    ValueId fallback_slice;
    int64_t batches = 0;
    int64_t inner_con = 0;
    int64_t inner_free = 0;
  };
  struct DeferredInit {
    size_t scope_level = 0;
    Val shape;
    std::vector<DeferredInitSlice> slices;
    bool materializing = false;
  };
  bool in_transform_inits_ = false;
  bool init_partial_ = false;
  int64_t init_total_supplied_ = 0;
  int64_t init_total_free_ = 0;
  int64_t init_free_cursor_ = 0;
  ValueId init_supplied_in_;
  ValueId init_fallback_in_;
  std::map<std::string, const TransformInitsParam*> init_params_by_name_;
  std::map<std::string, const TransformInitsParam*> init_params_by_key_;
  std::map<std::string, DeferredInit> deferred_inits_;
  std::map<std::pair<RegionId, std::string>, Val> deferred_region_cache_;
  std::vector<std::pair<ValueId, int64_t>> init_outputs_;
  std::function<int64_t(mir::Transform::Kind, const std::vector<int64_t>&)>
      init_free_leaf_size_;

  void init_read_data(const mir::Stmt& s);
  void init_write_param(const mir::Stmt& s);
  Val materialize_deferred_init(const std::string& name);

  Module& m_;
  Builder b_;
  const FunMap* funs_;
  std::vector<LiveIn> ins_;
  // An expression island's value, for its view.
  Val expr_view_;
  uint32_t fn_ = kNone;
  ScopeLog scope_log_;
  Scopes scopes_;
  std::vector<Frame> frames_;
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
  std::vector<const mir::FunDef*> active_udfs_;
  // Inside a runtime/stdlib function: fatal_error() there is Stan Math's
  // std::invalid_argument, and the stdlib intrinsics are defined.
  void prune_propto_scalar(size_t start_op, const std::vector<Val>& args,
                           const std::vector<bool>& vars, Val* val) {
    if (!val || !val->scalar() || val->is_int) return;
    if (val->known) {
      if (!val->kv.empty() && std::isfinite(val->kv[0]))
        *val = known_scalar(0.0, false);
    } else if (val->v.valid()) {
      std::vector<std::pair<ValueId, uint32_t>> seed_deps;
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
      refuse("recursive user-defined function '" + recurring->name +
             "' is not supported beyond inlining depth " +
             std::to_string(active_udfs_.size()) + " (recursion too deep)");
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
    std::vector<Frame> frames;
    std::vector<Val> results;
    std::vector<std::string> assigned_outer;
    std::map<std::string, ZeroDecl> zero_decls;
    std::set<std::string> adopted;
    std::map<std::string, int> decl_count;
    std::map<std::string, mir::Expr> pending_formal_exprs;
    std::optional<Val> jac_sum;
    Val expr_view;
    std::string reduce_sum_notice;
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
    std::string last_deferred;
    bool jacobian_terms = false;
    bool used_rng = false;
    size_t csr_memo_cursor = 0;
    size_t int_memo_cursor = 0;
    int64_t init_free_cursor = 0;
    size_t init_outputs = 0;
    std::map<std::string, DeferredInit> deferred_inits;
    std::map<std::pair<RegionId, std::string>, Val> deferred_region_cache;
  };
  LoopSnapshot take_snapshot();
  void restore_snapshot(const LoopSnapshot& at);
  // LoopSnapshots taken and not yet released.
  int open_snapshots_ = 0;
  // The loops that stayed rolled, in order: a loop that refuses after
  // another lowering of it stayed rolled goes back to lower_model, which
  // unrolls every lowering of it.
  std::vector<const mir::Stmt*> rolled_;
  // try_int calls that catch a refusal: one inside them must reach them.
  int refusal_catchers_ = 0;
};

// ---------------------------------------------------------------------------
// Names

Binding* Lowerer::find_local(const std::string& name, size_t* level,
                             bool mark_read) {
  for (size_t k = scopes_.size(); k-- > frame().scope_base;) {
    auto it = scopes_[k].find(name);
    if (it != scopes_[k].end()) {
      if (level) *level = k;
      if (mark_read && !zero_decls_.empty()) {
        auto zd = zero_decls_.find(name);
        if (zd != zero_decls_.end() && zd->second.scope_level == k &&
            zd->second.frame_depth == frames_.size())
          zd->second.read = true;
      }
      return &it->second;
    }
  }
  return nullptr;
}

Binding* Lowerer::lookup(const std::string& name) {
  if (name == kTargetDelta) {
    auto it = scopes_.front().find(name);
    return it == scopes_.front().end() ? nullptr : &it->second;
  }
  if (Binding* b = find_local(name)) return b;
  if (frames_.size() == 1) return extern_binding(name);
  return nullptr;
}

// A caller's data name, bound when the program first reads it.
Binding* Lowerer::extern_binding(const std::string& name, bool /*read*/) {
  if (name.empty() || (name[0] == '\x01' && name != kTargetPrefix &&
                       name.rfind(kEmptyStatusPrefix, 0) != 0))
    return nullptr;
  return data_binding(name);
}

Binding* Lowerer::data_binding(const std::string& name) {
  if (!opts.bind_data) return nullptr;
  OuterValue ov;
  std::vector<double> values;
  if (!opts.bind_data(name, &ov, &values)) return nullptr;
  Val v = val_of(ov);
  // During prebinding with extern_ints, skip integer data arrays that have no
  // container view or mismatched shape so extern_ints-only reads stay clean;
  // valid container int arrays prebind at the top of the entry region before
  // any speculative LoopSnapshot (and line 4982 still forwards integer reads
  // to extern_ints).
  if (prebinding_ && ov.is_int && opts.extern_ints &&
      ((v.kind == ViewKind::Flat && v.len != 1) ||
       (int64_t)values.size() != (v.scalar() ? 1 : v.len)))
    return nullptr;
  if (v.kind == ViewKind::Flat && v.len != 1)
    refuse("data " + name + " has no container view");
  if ((int64_t)values.size() != (v.scalar() ? 1 : v.len))
    refuse("data " + name + " does not match its view");
  if (values.empty()) {
    v.known = true;
  } else if (v.scalar() || (v.is_int && !opts.extern_ints) || opts.fold_reals) {
    // Data never changes: a scalar (or any data when fold_reals is set, or
    // integer arrays when extern_ints is absent) folds.
    v.known = true;
    v.kv = values;
  } else {
    if (b_.current_region() != m_.functions[fn_].body)
      refuse("data " + name + " first read under control flow");
    const int64_t at = (int64_t)m_.data_pool.size();
    m_.data_pool.insert(m_.data_pool.end(), values.begin(), values.end());
    v.v = b_.data(Type::vec((int32_t)v.len), at);
    set_data_binding(v.v.v, name, at);
  }
  bind_outer(name, v, false);
  return &scopes_.front()[name];
}

Lowerer::FlagState Lowerer::flags() {
  FlagState state = FlagState::Clear;
  for (const std::string* name : {&kBreak, &kContinue, &kReturn}) {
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
  for (const std::string* name : {&kBreak, &kContinue, &kReturn}) {
    const Binding* b = find_local(*name);
    if (!b || b->val.known) continue;
    const ValueId clear = b_.cmp(CmpOp::Eq, b->val.v, b_.constant_i32(0));
    all = all.valid() ? b_.binary(BinaryOp::And, all, clear) : clear;
  }
  return all;
}

void Lowerer::clear_flags() {
  for (const std::string* name : {&kBreak, &kContinue, &kReturn})
    if (Binding* b = find_local(*name))
      if (!b->val.known) b->val = known_scalar(0, true);
}

// Where flags_clear() is false and only one flag is not known to be clear,
// that flag is set: it holds 0 or 1. Code after a return that every path
// reaches then folds away.
void Lowerer::set_only_flag() {
  Binding* only = nullptr;
  for (const std::string* name : {&kBreak, &kContinue, &kReturn}) {
    Binding* b = find_local(*name);
    if (!b || (b->val.known && b->val.kv[0] == 0.0)) continue;
    if (only) return;
    only = b;
  }
  if (only) only->val = known_scalar(1, true);
}

void Lowerer::set_flag(const std::string& name, int value) {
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
  x.is_int = false;
  if (x.scalar() && !x.known) x.v = b_.cast(CastOp::ToF64, x.v);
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
  const ValueId zero = x.is_int ? b_.constant_i32(0) : b_.constant(0.0);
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
  std::vector<const mir::FunDef*>& stack;
  ActiveUdfGuard(std::vector<const mir::FunDef*>& s, const mir::FunDef& f)
      : stack(s) {
    stack.push_back(&f);
  }
  ~ActiveUdfGuard() { stack.pop_back(); }
};
}  // namespace

void Lowerer::undo_scopes(const ScopeMark& at, bool keep_outer) {
  if (scopes_.size() > at.depth)
    scopes_.erase(scopes_.begin() + (std::ptrdiff_t)at.depth, scopes_.end());
  std::vector<ScopeLog::Entry>& log = scope_log_.entries;
  std::vector<ScopeLog::Entry> kept;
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
  const RegionId rt{(uint32_t)m_.regions.size()};
  const RegionId re{rt.v + 1};
  m_.regions.emplace_back();
  m_.regions.emplace_back();
  RuntimeIfGuard in_if(runtime_ifs_);
  struct Release {
    Lowerer& L;
    ~Release() { L.release_scopes(); }
  };
  const ScopeMark at = mark_scopes();
  Release release{*this};
  // The binding that a branch leaves for each name it changed, or none
  // where it erased the name.
  using Key = std::pair<size_t, std::string>;
  using Changes = std::map<Key, std::optional<Binding>>;
  const auto changes = [&] {
    Changes out;
    for (size_t k = at.entries; k < scope_log_.entries.size(); ++k) {
      const ScopeLog::Entry& entry = scope_log_.entries[k];
      if (entry.outer || entry.level >= at.depth) continue;
      const Scope& scope = scopes_[entry.level];
      const auto it = scope.find(entry.name);
      out.emplace(Key{entry.level, entry.name},
                  it == scope.end() ? std::nullopt
                                    : std::optional<Binding>(it->second));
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
    std::string name;
    Val a, b;
    bool merge_rt_r = false;
    bool merge_rt_c = false;
  };
  std::vector<Merge> merges, known_merges;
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
      const std::string key = result_key(k);
      const Binding* r1 = branch_binding(env1, Key{si, key});
      const Binding* r2 = branch_binding(env2, Key{si, key});
      if (!scope0.count(key) && (r1 || r2))
        merges.push_back(Merge{si, key, r1 ? r1->val : filler(r2->val),
                               r2 ? r2->val : filler(r1->val)});
    }
  }
  std::vector<ValueId> y1, y2;
  b_.set_region(rt);
  for (Merge& mg : merges) {
    if (!same_shape(mg.a, mg.b) || mg.a.is_int != mg.b.is_int)
      refuse("the branches leave " + mg.name + " with different types");
    y1.push_back(materialize(mg.a));
  }
  const size_t n_vals = merges.size();
  for (Merge& mg : merges) {
    if (mg.merge_rt_r) y1.push_back(active_rows(mg.a));
    if (mg.merge_rt_c) y1.push_back(active_cols(mg.a));
  }
  b_.emit(OpKind::Yield, 0, y1, {});
  b_.set_region(re);
  for (Merge& mg : merges) y2.push_back(materialize(mg.b));
  for (Merge& mg : merges) {
    if (mg.merge_rt_r) y2.push_back(active_rows(mg.b));
    if (mg.merge_rt_c) y2.push_back(active_cols(mg.b));
  }
  b_.emit(OpKind::Yield, 0, y2, {});
  b_.set_region(parent);
  std::vector<ValueId> outs;
  for (size_t k = 0; k < y1.size(); ++k) {
    Type t = m_.type(y1[k]);
    t.flags = (uint8_t)((t.flags | m_.type(y2[k]).flags) & kStaticVar);
    outs.push_back(b_.new_value(t));
  }
  b_.emit(OpKind::If, 0, {c}, outs, 0, 0, 0, 2, rt);
  size_t rt_cursor = n_vals;
  for (size_t k = 0; k < n_vals; ++k) {
    Val v = merges[k].a;
    v.known = false;
    v.kv.clear();
    v.v = outs[k];
    if (v.scalar() && v.is_int)
      v = union_int_bounds(v, merges[k].a, merges[k].b);
    if (merges[k].merge_rt_r) v.set_rt_rows(outs[rt_cursor++]);
    if (merges[k].merge_rt_c) v.set_rt_cols(outs[rt_cursor++]);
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
  const RegionId rt{(uint32_t)m_.regions.size()};
  const RegionId re{rt.v + 1};
  m_.regions.emplace_back();
  m_.regions.emplace_back();
  b_.set_region(rt);
  const size_t rejects = rejects_;
  Val a = then_value();
  ValueId ya = materialize(a);
  b_.emit(OpKind::Yield, 0, {ya}, {});
  const bool then_rejects = rejects_ != rejects;
  // The arm's own region holds the error, so the arm always throws.
  const bool then_always = then_rejects && reject_region_ == rt;
  const std::string then_error = last_deferred_;
  const size_t else_rejects = rejects_;
  b_.set_region(re);
  Val e = else_value();
  const bool else_always = rejects_ != else_rejects && reject_region_ == re;
  // An arm that always throws yields nothing that a run reads, so it takes
  // the other arm's shape (a structured transform's refused size gives an
  // empty placeholder): the program then rejects only when that arm runs.
  if ((!same_shape(a, e) || a.is_int != e.is_int) &&
      then_always != else_always) {
    if (then_always) {
      a = filler(e);
      b_.set_region(rt);
      m_.region(rt).ops.pop_back();  // the Yield
      ya = materialize(a);
      b_.emit(OpKind::Yield, 0, {ya}, {});
      b_.set_region(re);
    } else {
      e = filler(a);
    }
  }
  if (!same_shape(a, e) || a.is_int != e.is_int) {
    // An arm whose own error (such as add's size check) gave it the wrong
    // view: name that error, which Stan throws when the arm runs.
    if (then_rejects && !then_error.empty()) refuse(then_error);
    if (rejects_ != rejects && !last_deferred_.empty()) refuse(last_deferred_);
    refuse("conditional arms of different logical views");
  }
  const ValueId ye = materialize(e);
  b_.emit(OpKind::Yield, 0, {ye}, {});
  b_.set_region(parent);
  // Both arms give the same known value and do nothing else (`c && 0`):
  // the value is known, and the If, which nothing reads, is left out.
  if (a.known && e.known && a.is_int == e.is_int && same_value(a, e)) {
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
  Type t = m_.type(ya);
  t.flags = (uint8_t)((t.flags | m_.type(ye).flags) & kStaticVar);
  const ValueId out = b_.new_value(t);
  b_.emit(OpKind::If, 0, {c}, {out}, 0, 0, 0, 2, rt);
  Val r = a;
  r.known = false;
  r.kv.clear();
  r.v = out;
  return r;
}

// A stdlib function's `c ? a : b` evaluates both arms and selects when
// neither arm can throw or have an effect: the stdlib writes each arm to be
// safe to evaluate (runtime/stdlib/README.md), as Stan Math's own code
// does, and a select keeps a density's terms straight-line, which a
// vectorized call needs. A model's ternary keeps its branch: the untaken
// arm's pullback may form 0 * inf.
Val Lowerer::stdlib_select(ValueId cond, const Val& r) {
  const RegionId parent = b_.current_region();
  std::vector<OpId>& ops = m_.region(parent).ops;
  if (r.known || !r.scalar() || ops.empty()) return r;
  const OpId at = ops.back();
  const Op op = m_.op(at);
  if (op.kind != OpKind::If || op.n_out != 1 || m_.out(op, 0) != r.v) return r;
  ValueId arm[2];
  for (int k = 0; k < 2; ++k) {
    const std::vector<OpId>& body = m_.region(op.region_id(k)).ops;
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
    std::vector<OpId>& body = m_.region(op.region_id(k)).ops;
    ops.insert(ops.end(), body.begin(), body.end() - 1);
    body.clear();
  }
  Val out = r;
  out.v = b_.select(cond, arm[0], arm[1]);
  return out;
}

namespace {
void assigned_in(const mir::Stmt& s, std::vector<std::string>* names,
                 std::set<std::string>* declared) {
  if (s.kind == mir::Stmt::Decl) declared->insert(s.decl_id);
  if (s.kind == mir::Stmt::For) declared->insert(s.loopvar);
  mir::for_each_assigned(s, [&](const std::string& name) {
    if (std::find(names->begin(), names->end(), name) == names->end())
      names->push_back(name);
  });
  for (const mir::Stmt& child : s.body) assigned_in(child, names, declared);
}

bool contains(const mir::Stmt& s, mir::Stmt::Kind kind, bool into_loops) {
  if (s.kind == kind) return true;
  if (!into_loops && (s.kind == mir::Stmt::For || s.kind == mir::Stmt::While))
    return false;
  for (const mir::Stmt& child : s.body)
    if (contains(child, kind, into_loops)) return true;
  return false;
}

bool contains(const std::vector<mir::Stmt>& body, mir::Stmt::Kind kind,
              bool into_loops) {
  for (const mir::Stmt& s : body)
    if (contains(s, kind, into_loops)) return true;
  return false;
}

// The number of statements and expression nodes in `s`.
int64_t mir_nodes(const mir::Expr& e) {
  int64_t n = 1;
  for (const mir::Expr& a : e.args) n += mir_nodes(a);
  return n;
}

// The expressions that statement `s` itself evaluates, not its children's.
template <class F>
void each_expr(const mir::Stmt& s, F f) {
  f(s.init);
  for (const mir::Expr& e : s.lhs_idx) f(e);
  f(s.rhs);
  f(s.target);
  for (const mir::Expr& e : s.fn_args) f(e);
  for (const mir::Expr& e : s.read_dims) f(e);
  f(s.cond);
  f(s.lower);
  f(s.upper);
}

int64_t mir_nodes(const mir::Stmt& s) {
  int64_t n = 1;
  each_expr(s, [&](const mir::Expr& e) { n += mir_nodes(e); });
  for (const mir::Stmt& child : s.body) n += mir_nodes(child);
  return n;
}

// Whether a trip of loop `s` may read what an earlier trip wrote: the body
// reads a variable declared outside it, which the body also assigns, before
// a statement at its top level has assigned all of it. An indexed
// assignment `x[i] = v` writes part of x and reads none of it; once a
// statement at the top level has written x[t], with t the loop variable,
// the trip's reads of x[t] read its own value.
bool carries_state(const mir::Stmt& s) {
  std::vector<std::string> names;
  std::set<std::string> declared;
  for (const mir::Stmt& st : s.body) assigned_in(st, &names, &declared);
  std::vector<std::string> unwritten;
  for (const std::string& name : names)
    if (!declared.count(name)) unwritten.push_back(name);
  if (unwritten.empty()) return false;
  std::set<std::string> own;  // x whose x[t] this trip wrote
  const auto at_trip = [&](const mir::Expr* first, const mir::Expr* last) {
    return last - first == 1 && first->kind == mir::Expr::IndexSingle &&
           first->args.size() == 1 && first->args[0].kind == mir::Expr::Var &&
           first->args[0].name == s.loopvar;
  };
  auto reads = [&](auto&& self, const mir::Expr& e) -> bool {
    if (e.kind == mir::Expr::Indexed && !e.args.empty() &&
        e.args[0].kind == mir::Expr::Var && own.count(e.args[0].name) &&
        at_trip(e.args.data() + 1, e.args.data() + e.args.size()))
      return false;
    if (e.kind == mir::Expr::Var &&
        std::find(unwritten.begin(), unwritten.end(), e.name) !=
            unwritten.end())
      return true;
    for (const mir::Expr& a : e.args)
      if (self(self, a)) return true;
    return false;
  };
  bool carried = false;
  auto visit = [&](auto&& self, const mir::Stmt& st, bool top) -> void {
    if (carried) return;
    each_expr(
        st, [&](const mir::Expr& e) { carried = carried || reads(reads, e); });
    if (carried) return;
    for (const mir::Stmt& child : st.body) self(self, child, false);
    if (!top || st.kind != mir::Stmt::Assignment) return;
    if (st.lhs_idx.empty())
      unwritten.erase(std::remove(unwritten.begin(), unwritten.end(), st.lhs),
                      unwritten.end());
    else if (at_trip(st.lhs_idx.data(), st.lhs_idx.data() + st.lhs_idx.size()))
      own.insert(st.lhs);
  };
  for (const mir::Stmt& st : s.body) {
    // A block at the top level runs in full on every trip.
    if (st.kind == mir::Stmt::Block || st.kind == mir::Stmt::SList) {
      for (const mir::Stmt& inner : st.body) visit(visit, inner, true);
    } else {
      visit(visit, st, true);
    }
  }
  return carried;
}

// A data-only integer condition that cannot throw or have an effect:
// names, integer literals, comparisons and logical operators.
bool plain_int_condition(const mir::Expr& e) {
  if (!e.data_only || e.unsized.leaf != mir::UnsizedLeaf::Int ||
      e.unsized.depth != 0)
    return false;
  switch (e.kind) {
    case mir::Expr::Var:
      return !e.fn_type;
    case mir::Expr::LitInt:
      return true;
    case mir::Expr::EAnd:
    case mir::Expr::EOr:
      break;
    case mir::Expr::FunApp:
      if (e.fn_lib != mir::Expr::Lib::StanLib ||
          (e.name != "Equals__" && e.name != "NEquals__" &&
           e.name != "Less__" && e.name != "Leq__" && e.name != "Greater__" &&
           e.name != "Geq__" && e.name != "PNot__"))
        return false;
      break;
    default:
      return false;
  }
  for (const mir::Expr& a : e.args)
    if (!plain_int_condition(a)) return false;
  return true;
}

// A scalar expression that cannot throw or have an effect, so that `a || b`
// and `a && b` may evaluate b whatever a is: names, literals, constants such
// as negative_infinity(), comparisons, logical operators, is_inf, is_nan,
// abs, and real +, - and *.
bool total_scalar(const mir::Expr& e) {
  if (e.unsized.depth != 0) return false;
  switch (e.kind) {
    case mir::Expr::Var:
      return !e.fn_type;
    case mir::Expr::LitInt:
    case mir::Expr::LitReal:
      return true;
    case mir::Expr::EAnd:
    case mir::Expr::EOr:
      break;
    case mir::Expr::FunApp: {
      if (e.fn_lib != mir::Expr::Lib::StanLib) return false;
      static const std::set<std::string> total = {
          "Equals__", "NEquals__", "Less__", "Leq__", "Greater__", "Geq__",
          "PNot__",   "is_inf",    "is_nan", "abs",   "fabs"};
      static const std::set<std::string> constants = {"positive_infinity",
                                                      "negative_infinity",
                                                      "not_a_number",
                                                      "machine_precision",
                                                      "pi",
                                                      "e",
                                                      "sqrt2",
                                                      "log2",
                                                      "log10"};
      if (e.args.empty() && constants.count(e.name)) return true;
      static const std::set<std::string> real_arith = {"Plus__", "Minus__",
                                                       "Times__", "PMinus__"};
      if (total.count(e.name)) break;
      // Integer + - * may overflow, which Stan Math does not check either,
      // but keep them out: a real operation is the case that matters.
      if (real_arith.count(e.name) && e.unsized.leaf == mir::UnsizedLeaf::Real)
        break;
      return false;
    }
    default:
      return false;
  }
  for (const mir::Expr& a : e.args)
    if (!total_scalar(a)) return false;
  return true;
}

// `v[lo:hi]` of a vector or row vector v with a bound that is not a
// literal, from the syntax alone (Lowerer::runtime_range).
bool vector_range(const mir::Expr& a) {
  if (a.kind != mir::Expr::Indexed || a.args.size() != 2 ||
      !(mir::is_unsized(a.args[0], mir::UnsizedLeaf::Vector) ||
        mir::is_unsized(a.args[0], mir::UnsizedLeaf::RowVector)) ||
      a.args[1].kind != mir::Expr::IndexBetween || a.args[1].args.size() != 2)
    return false;
  return a.args[1].args[0].kind != mir::Expr::LitInt ||
         a.args[1].args[1].kind != mir::Expr::LitInt;
}

// `c ? i : j` with integer literals i and j and a plain condition c.
bool literal_choice(const mir::Expr& e) {
  return e.kind == mir::Expr::TernaryIf && e.args.size() == 3 &&
         e.args[1].kind == mir::Expr::LitInt &&
         e.args[2].kind == mir::Expr::LitInt && plain_int_condition(e.args[0]);
}

bool same_expr(const mir::Expr& a, const mir::Expr& b) {
  if (a.kind != b.kind || a.name != b.name || a.lit_i != b.lit_i ||
      a.fn_lib != b.fn_lib || a.args.size() != b.args.size())
    return false;
  for (size_t k = 0; k < a.args.size(); ++k)
    if (!same_expr(a.args[k], b.args[k])) return false;
  return true;
}

const mir::Expr* find_choice(const mir::Expr& e) {
  if (literal_choice(e)) return &e;
  for (const mir::Expr& a : e.args)
    if (const mir::Expr* c = find_choice(a)) return c;
  return nullptr;
}

// The expressions of a statement that version_stmt may rewrite: an
// assignment, a target increment or a call statement, whose effects stay
// in names that both versions share.
std::vector<mir::Expr*> own_exprs(mir::Stmt& s) {
  std::vector<mir::Expr*> out;
  switch (s.kind) {
    case mir::Stmt::Assignment:
      for (mir::Expr& i : s.lhs_idx) out.push_back(&i);
      out.push_back(&s.rhs);
      break;
    case mir::Stmt::TargetPE:
      out.push_back(&s.target);
      break;
    case mir::Stmt::NRFunApp:
      for (mir::Expr& a : s.fn_args) out.push_back(&a);
      break;
    default:
      break;
  }
  return out;
}

// The first literal choice among a statement's own expressions.
const mir::Expr* stmt_choice(const mir::Stmt& s) {
  if (s.read_transform) return nullptr;
  for (mir::Expr* e : own_exprs(const_cast<mir::Stmt&>(s)))
    if (const mir::Expr* c = find_choice(*e)) return c;
  return nullptr;
}

// Replaces every literal choice on `cond` with its `then` or `else` arm.
void take_arm(mir::Expr* e, const mir::Expr& cond, bool then_arm) {
  if (literal_choice(*e) && same_expr(e->args[0], cond)) {
    mir::Expr arm = e->args[then_arm ? 1 : 2];
    arm.unsized = e->unsized;
    arm.data_only = true;
    *e = std::move(arm);
    return;
  }
  for (mir::Expr& a : e->args) take_arm(&a, cond, then_arm);
}
}  // namespace

// The names of enclosing scopes that the loop body assigns, bound now (an
// outer name that the region has not read yet becomes a live-in here).
std::vector<std::string> Lowerer::carried_names(const mir::Stmt& body) {
  std::vector<std::string> names;
  std::set<std::string> declared;
  assigned_in(body, &names, &declared);
  std::vector<std::string> carried;
  for (const std::string& name : names) {
    if (declared.count(name)) continue;
    if (!lookup(name)) refuse("assignment to unknown variable " + name);
    carried.push_back(name);
  }
  for (const std::string& name : names) {
    if (declared.count(name)) continue;
    if (empty_status(name)) carried.push_back(kEmptyStatusPrefix + name);
  }
  if (track_target_) carried.push_back(kTargetDelta);
  return carried;
}

void Lowerer::for_stmt(const mir::Stmt& s) {
  const Val lo = expr(s.lower);
  if (!lo.scalar() || !lo.is_int) refuse("loop bounds must be integers");
  // A bound that prints or draws is first evaluated by the loop's own test.
  std::set<std::string> seen;
  const bool effect_bound = has_effect(s.upper, funs_, &seen);
  const Val hi = effect_bound ? known_scalar(0, true) : expr(s.upper);
  if (!hi.scalar() || !hi.is_int) refuse("loop bounds must be integers");
  mir::Stmt body;
  body.kind = mir::Stmt::SList;
  body.body = s.body;
  std::vector<std::string> assigned;
  std::set<std::string> declared;
  assigned_in(body, &assigned, &declared);
  const bool exits = contains(s.body, mir::Stmt::Break, false) ||
                     contains(s.body, mir::Stmt::Return, true);
  // A shape query of a container that the body assigns does not move the
  // bound: Stan checks that an assignment keeps a container's sizes, and
  // only a zero-size container (a function's result) may take a new shape.
  auto moves = [&](auto&& self, const mir::Expr& e) -> bool {
    if (e.kind == mir::Expr::FunApp && e.args.size() == 1 &&
        e.args[0].kind == mir::Expr::Var &&
        (e.name == "FnLength" || e.name == "size" || e.name == "rows" ||
         e.name == "cols" || e.name == "num_elements"))
      if (const Binding* b = find_local(e.args[0].name))
        if (!b->val.scalar() && b->val.len > 0 &&
            !zero_decls_.count(e.args[0].name) &&
            !adopted_.count(e.args[0].name))
          return false;
    if (e.kind == mir::Expr::Var &&
        std::find(assigned.begin(), assigned.end(), e.name) != assigned.end())
      return true;
    for (const mir::Expr& a : e.args)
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
      push_scope();
      bind(kBreak, known_scalar(0, true), false);
      bind(kContinue, known_scalar(0, true), false);
      unroll(s, first, last);
      pop_scope();
      return;
    }
  }
  // A refusal inside the rolled form that lower_model would answer by
  // unrolling this loop is answered here (LoopSnapshot): when the loop
  // would unroll within the limits of a retry, and has not stayed rolled
  // elsewhere, and no enclosing runtime If or try_int could see the
  // refusal or the restored scopes.
  const mir::Stmt* const self = origin(&s);
  const bool stable_loop = temp_mir_depth_ == 0;
  const bool known_trips =
      roll_first_ && stable_loop && lo.known && hi.known && !moving_bound;
  struct Open {
    Lowerer& L;
    std::optional<LoopSnapshot> at;
    ~Open() {
      if (!at) return;
      L.release_scopes();
      if (--L.open_snapshots_ == 0) L.value_set_log_.clear();
    }
  } open{*this, std::nullopt};
  const bool self_active_earlier =
      stmt_stack_.size() > 1 &&
      std::any_of(stmt_stack_.begin(), stmt_stack_.end() - 1,
                  [self](const StmtFrame& f) { return f.stmt == self; });
  if (known_trips && unroll_loops_ && runtime_ifs_ == 0 &&
      refusal_catchers_ == 0 && !self_active_earlier &&
      std::find(rolled_.begin(), rolled_.end(), self) == rolled_.end()) {
    const int64_t trips =
        std::max<int64_t>(0, (int64_t)hi.kv[0] - (int64_t)lo.kv[0] + 1);
    if (trips <= kUnrollRetryMax && (!exits || trips <= kUnrollMax)) {
      open.at.emplace(take_snapshot());
      ++open_snapshots_;
    }
  }
  struct Restore {
    Lowerer& L;
    UnrollContext saved;
    ~Restore() { L.unroll_ = saved; }
  } restore{*this, unroll_};
  struct KeepOutcomes {
    bool& flag;
    bool saved;
    ~KeepOutcomes() { flag = saved; }
  } keep_outcomes{rolled_outcomes_, rolled_outcomes_};
  bool outcomes_for_self = rolled_outcomes_;
  if (known_trips) {
    const int64_t trips =
        std::max<int64_t>(0, (int64_t)hi.kv[0] - (int64_t)lo.kv[0] + 1);
    std::set<std::string> seen_while;
    const bool body_while = has_while(body, funs_, &seen_while);
    // No loop, rolled or unrolled, encloses this one: each unrolled copy
    // of an outer loop would vectorize its own short loop, where unrolling
    // both lets pass_reroll_densities make one call of all their trips.
    bool outermost = true;
    for (size_t k = 0; k + 1 < stmt_stack_.size(); ++k)
      outermost = outermost && stmt_stack_[k].stmt->kind != mir::Stmt::For &&
                  stmt_stack_[k].stmt->kind != mir::Stmt::While;
    std::set<std::string> seen_branch;
    const bool straight =
        outermost && !exits && !branches(body, funs_, &seen_branch);
    const bool can_unroll_self =
        open.at.has_value() ||
        (unroll_loops_ && unroll_loops_->count(self) != 0);
    outcomes_for_self =
        !opts.in_write_array &&
        (!can_unroll_self || straight || body_while ||
         (carries_state(s) && trips * mir_nodes(s) >= kRolledOutcomeMin));
  }
  while (true) {
    if (known_trips) {
      const int64_t self_trips =
          std::max<int64_t>(0, (int64_t)hi.kv[0] - (int64_t)lo.kv[0] + 1);
      rolled_outcomes_ = outcomes_for_self;
      unroll_.loop = self;
      unroll_.mark = int_loops_.size();
      unroll_.can_unroll =
          open.at.has_value() ||
          (unroll_loops_ && refusal_catchers_ == 0 &&
           unroll_loops_->count(self) == 0 && self_trips <= kUnrollRetryMax &&
           (!exits || self_trips <= kUnrollMax));
      // A loop that may exit early leaves its flags and results unknown
      // after it; unrolled, known values keep them known.
      if (exits) int_loops_.push_back(self);
    }
    std::optional<Refuse> caught;
    try {
      if (exits || moving_bound)
        while_loop(&s, body, s.body, nullptr, &lo);
      else
        rolled_for(s, lo, hi);
    } catch (const Refuse& r) {
      caught.emplace(r);
    }
    if (!caught) break;
    if (!open.at || caught->refused_loop != self) {
      throw std::move(*caught);
    }
    // Shared priority rule with every outer lowering retry driver.
    const RefusalPlan plan = resolve_refusal(
        *caught, int_loops_, *unroll_loops_, version_stmts_ != nullptr);
    const mir::Stmt* nested = plan.nested_loop;
    auto on_stmt_stack = [&](const mir::Stmt* target) {
      return std::any_of(
          stmt_stack_.begin(), stmt_stack_.end(),
          [target](const StmtFrame& f) { return f.stmt == target; });
    };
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
      const mir::Stmt* v = plan.version_stmt;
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
    push_scope();
    bind(kBreak, known_scalar(0, true), false);
    bind(kContinue, known_scalar(0, true), false);
    unroll(s, first, last);
    pop_scope();
    return;
  }
  if (known_trips) rolled_.push_back(self);
}

Lowerer::LoopSnapshot Lowerer::take_snapshot() {
  LoopSnapshot at;
  at.module = b_.mark();
  at.scopes = mark_scopes();
  at.frames = frames_;
  at.results = results_;
  at.assigned_outer = assigned_outer;
  at.zero_decls = zero_decls_;
  at.adopted = adopted_;
  at.decl_count = decl_count_;
  at.pending_formal_exprs = pending_formal_exprs_;
  at.jac_sum = jac_sum_;
  at.expr_view = expr_view_;
  at.reduce_sum_notice = reduce_sum_notice_;
  at.params_in = params_in_;
  at.rejects = rejects_;
  at.extent_versions = extent_versions_;
  at.value_set_log = value_set_log_.size();
  at.reduce_sum_fallbacks = reduce_sum_fallbacks_.size();
  at.reduce_sum_chunks = reduce_sum_chunks_.size();
  at.param_vals = param_vals_.size();
  at.columns = columns_.size();
  at.column_info = column_info_.size();
  at.ins = ins_.size();
  at.rolled = rolled_.size();
  at.grad_values = grad_values_.values.size();
  at.grad_partials = grad_values_.partials.size();
  at.grad_bodies = grad_values_.bodies.size();
  at.reject_region = reject_region_;
  at.track_target = track_target_;
  at.prebinding = prebinding_;
  at.int_loops = int_loops_.size();
  at.seen_stmts = seen_stmts_.size();
  at.versioned_stmts = versioned_stmts_.size();
  at.versioned_lists = versioned_lists_.size();
  at.origin_log = origin_log_.size();
  at.last_deferred = last_deferred_;
  at.jacobian_terms = jacobian_terms_;
  at.used_rng = used_rng_;
  at.csr_memo_cursor = csr_memo_cursor_;
  at.int_memo_cursor = int_memo_cursor_;
  at.init_free_cursor = init_free_cursor_;
  at.init_outputs = init_outputs_.size();
  at.deferred_inits = deferred_inits_;
  at.deferred_region_cache = deferred_region_cache_;
  return at;
}

void Lowerer::restore_snapshot(const LoopSnapshot& at) {
  b_.rollback(at.module);
  const uint32_t first_value = (uint32_t)at.module.types;
  for (size_t k = value_set_log_.size(); k-- > at.value_set_log;) {
    auto& entry = value_set_log_[k];
    if (entry.first >= value_sets_.size()) value_sets_.resize(entry.first + 1);
    if (entry.second)
      value_sets_[entry.first] = std::move(entry.second);
    else
      value_sets_[entry.first].reset();
  }
  value_set_log_.resize(at.value_set_log);
  if (first_value < data_names_.size()) data_names_.resize(first_value);
  if (first_value < data_at_.size()) data_at_.resize(first_value);
  if (first_value < data_scalars_.size()) data_scalars_.resize(first_value);
  undo_scopes(at.scopes, false);
  frames_ = at.frames;
  results_ = at.results;
  assigned_outer = at.assigned_outer;
  zero_decls_ = at.zero_decls;
  adopted_ = at.adopted;
  decl_count_ = at.decl_count;
  pending_formal_exprs_ = at.pending_formal_exprs;
  jac_sum_ = at.jac_sum;
  expr_view_ = at.expr_view;
  reduce_sum_notice_ = at.reduce_sum_notice;
  params_in_ = at.params_in;
  rejects_ = at.rejects;
  extent_versions_ = at.extent_versions;
  reduce_sum_fallbacks_.resize(at.reduce_sum_fallbacks);
  reduce_sum_chunks_.resize(at.reduce_sum_chunks);
  param_vals_.resize(at.param_vals);
  columns_.resize(at.columns);
  column_info_.resize(at.column_info);
  ins_.resize(at.ins);
  rolled_.resize(at.rolled);
  reject_region_ = at.reject_region;
  track_target_ = at.track_target;
  prebinding_ = at.prebinding;
  int_loops_.resize(at.int_loops);
  grad_values_.values.resize(at.grad_values);
  grad_values_.partials.resize(at.grad_partials);
  grad_values_.bodies.resize(at.grad_bodies);
  seen_stmts_.resize(at.seen_stmts);
  for (size_t k = origin_log_.size(); k-- > at.origin_log;)
    origin_.erase(origin_log_[k]);
  origin_log_.resize(at.origin_log);
  versioned_stmts_.resize(at.versioned_stmts);
  versioned_lists_.resize(at.versioned_lists);
  last_deferred_ = at.last_deferred;
  jacobian_terms_ = at.jacobian_terms;
  used_rng_ = at.used_rng;
  csr_memo_cursor_ = at.csr_memo_cursor;
  int_memo_cursor_ = at.int_memo_cursor;
  init_free_cursor_ = at.init_free_cursor;
  init_outputs_.resize(at.init_outputs);
  deferred_inits_ = at.deferred_inits;
  deferred_region_cache_ = at.deferred_region_cache;
}

void Lowerer::unroll(const mir::Stmt& s, long k, long hi) {
  for (; k <= hi; ++k) {
    push_scope();
    bind(s.loopvar, known_scalar((double)k, true), false);
    stmts(s.body);
    pop_scope();
    set_flag(kContinue, 0);
    const FlagState state = flags();
    if (state == FlagState::Set) return;
    if (state == FlagState::Runtime) {
      if (k == hi) return;
      const long next = k + 1;
      runtime_if(
          flags_clear(),
          [&] {
            clear_flags();
            unroll(s, next, hi);
          },
          [&] { set_only_flag(); });
      return;
    }
  }
}

void Lowerer::rolled_for(const mir::Stmt& s, const Val& lo, const Val& hi) {
  mir::Stmt body;
  body.kind = mir::Stmt::SList;
  body.body = s.body;
  const std::vector<std::string> names = carried_names(body);
  std::vector<Val> shapes;
  std::vector<ValueId> init;
  for (const std::string& name : names) {
    shapes.push_back(lookup(name)->val);
    init.push_back(materialize(shapes.back()));
  }
  const ValueId lo_v = materialize(lo), hi_v = materialize(hi);
  const auto rebind = [&](const std::vector<ValueId>& values) {
    for (size_t k = 0; k < names.size(); ++k) {
      Val v = shapes[k];
      v.known = false;
      v.kv.clear();
      v.clear_int_range();
      v.v = values[k];
      lookup(names[k])->val = v;
    }
  };
  const std::vector<ValueId> outs = b_.for_loop(
      lo_v, hi_v, init, [&](ValueId i, const std::vector<ValueId>& carried) {
        rebind(carried);
        push_scope();
        bind(kBreak, known_scalar(0, true), false);
        bind(kContinue, known_scalar(0, true), false);
        Val iv;
        iv.is_int = true;
        iv.v = i;
        set_int_bounds(&iv, int_lo_of(lo), int_hi_of(hi));
        loop_index_domain(i, lo, hi);
        bind(s.loopvar, iv, false);
        stmts(s.body);
        pop_scope();
        std::vector<ValueId> ys;
        for (size_t k = 0; k < names.size(); ++k) {
          const Val cur = lookup(names[k])->val;
          if (!same_shape(cur, shapes[k]) || cur.is_int != shapes[k].is_int)
            refuse("loop changes the type of " + names[k]);
          ys.push_back(materialize(cur));
        }
        return ys;
      });
  rebind(outs);
  if (temp_mir_depth_ == 0)
    for (const Val& before : shapes)
      if (before.known && before.is_int) {
        int_loops_.push_back(origin(&s));
        break;
      }
}

// A While for `while (cond)`, and for a for loop that may exit early or
// whose bound may change: the condition re-reads the bound, as the C++ that
// stanc emits does, and tests the break and return flags (Fable A1.2).
void Lowerer::while_loop(const mir::Stmt* loop, const mir::Stmt& body,
                         const std::vector<mir::Stmt>& source_body,
                         const mir::Expr* cond, const Val* lo) {
  push_scope();
  bind(kBreak, known_scalar(0, true), false);
  std::vector<std::string> names = carried_names(body);
  names.push_back(kBreak);
  const std::string counter =
      "\x01"
      "i" +
      std::to_string(scopes_.size());
  if (loop) {
    bind(counter, *lo, false);
    names.push_back(counter);
  }
  bool missing_result = false;
  if (contains(body, mir::Stmt::Return, true)) {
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
  std::vector<Val> shapes;
  std::vector<ValueId> init;
  for (const std::string& name : names) {
    shapes.push_back(lookup(name)->val);
    init.push_back(materialize(shapes.back()));
  }
  const auto rebind = [&](const std::vector<ValueId>& values) {
    for (size_t k = 0; k < names.size(); ++k) {
      Val v = shapes[k];
      v.known = false;
      v.kv.clear();
      v.clear_int_range();
      v.v = values[k];
      lookup(names[k])->val = v;
    }
  };
  const std::vector<ValueId> outs = b_.while_loop(
      init,
      [&](const std::vector<ValueId>& carried) {
        rebind(carried);
        ValueId c;
        if (loop) {
          const Val hi = expr(loop->upper);
          if (!hi.scalar() || !hi.is_int) refuse("loop bound must be an int");
          c = b_.cmp(CmpOp::Le, lookup(counter)->val.v, materialize(hi));
        } else {
          c = as_i1(expr(*cond));
        }
        const ValueId clear = flags_clear();
        if (clear.valid()) c = b_.binary(BinaryOp::And, c, clear);
        return std::make_pair(c, carried);
      },
      [&](const std::vector<ValueId>& forwarded) {
        rebind(forwarded);
        push_scope();
        bind(kContinue, known_scalar(0, true), false);
        if (loop) {
          Val iv;
          iv.is_int = true;
          iv.v = lookup(counter)->val.v;
          set_int_bounds(&iv, int_lo_of(*lo), std::nullopt);
          bind(loop->loopvar, iv, false);
        } else if (cond) {
          refine_int_bounds(*cond, false);
        }
        struct ProbeGuard {
          std::vector<Frame>& frames;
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
          i->val.v = b_.binary(BinaryOp::IAdd, i->val.v, b_.constant_i32(1));
        }
        std::vector<ValueId> ys;
        for (size_t k = 0; k < names.size(); ++k) {
          const Val cur = lookup(names[k])->val;
          if (!same_shape(cur, shapes[k]) || cur.is_int != shapes[k].is_int)
            refuse("loop changes the type of " + names[k]);
          ys.push_back(materialize(cur));
        }
        return ys;
      });
  rebind(outs);
  pop_scope();
}

void Lowerer::while_stmt(const mir::Stmt& s) {
  // A condition that is known runs the loop here, one trip at a time, for
  // as long as it stays known: a while over data integers computes a size
  // or an index that later code needs as a compile-time integer.
  if (!contains(s.body, mir::Stmt::Break, false) &&
      !contains(s.body, mir::Stmt::Continue, false) &&
      !contains(s.body, mir::Stmt::Return, true)) {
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
  mir::Stmt body;
  body.kind = mir::Stmt::SList;
  body.body = s.body;
  while_loop(nullptr, body, s.body, &s.cond, nullptr);
}

void Lowerer::fold_exiting_while(const mir::Stmt& s, int64_t trip,
                                 int64_t nested) {
  const bool has_continue = contains(s.body, mir::Stmt::Continue, false);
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
    const FlagState state = flags();
    if (state == FlagState::Set) return;
    if (state == FlagState::Runtime) {
      const int64_t next = trip + 1;
      runtime_if(
          flags_clear(),
          [&] {
            clear_flags();
            fold_exiting_while(s, next, nested + 1);
          },
          [&] { set_only_flag(); });
      return;
    }
  }
  // Every flag is clear here: the loop goes on as it would from the start.
  mir::Stmt body;
  body.kind = mir::Stmt::SList;
  body.body = s.body;
  while_loop(nullptr, body, s.body, &s.cond, nullptr);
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

bool Lowerer::small_int_values(const mir::Expr& e, std::set<long>* out) {
  switch (e.kind) {
    case mir::Expr::LitInt:
      out->insert(e.lit_i);
      return true;
    case mir::Expr::Var: {
      const Binding* b = lookup(e.name);
      return b && int_values(b->val, out);
    }
    case mir::Expr::TernaryIf:
      return e.args.size() == 3 && small_int_values(e.args[1], out) &&
             small_int_values(e.args[2], out);
    default:
      return false;
  }
}

bool Lowerer::version_extent(const std::vector<mir::Stmt>& list, size_t k,
                             size_t limit) {
  const size_t end = std::min(list.size(), limit);
  const mir::Stmt& s = list[k];
  if (s.kind != mir::Stmt::Decl || s.read_transform || s.decl_type.base.empty())
    return false;
  const std::vector<mir::Expr>& dims = s.decl_type.dims;
  for (size_t j = 0; j < dims.size(); ++j) {
    std::set<long> values;
    if (!small_int_values(dims[j], &values) || values.size() < 2 ||
        extent_versions_ * values.size() > kMaxExtentVersions)
      continue;
    // Stan evaluates the extent once, where the declaration is.
    const Val n = expr(dims[j]);
    if (n.known || !n.is_int || !n.scalar()) return false;
    const std::vector<long> ordered(values.begin(), values.end());
    const size_t saved = extent_versions_;
    extent_versions_ *= ordered.size();
    auto version = [&](auto&& self, size_t i) -> void {
      const auto lower = [&] {
        std::vector<mir::Stmt>& copy =
            versioned_lists_.emplace_back(list.begin() + (std::ptrdiff_t)k,
                                          list.begin() + (std::ptrdiff_t)end);
        for (size_t c = 0; c < copy.size(); ++c)
          map_origin(copy[c], list[k + c]);
        mir::Expr& extent = copy.front().decl_type.dims[j];
        mir::Expr literal;
        literal.kind = mir::Expr::LitInt;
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
          std::vector<std::string> holders;
          for (const auto& entry : std::as_const(scope)) {
            const Val& held = entry.second.val;
            if (!held.known && held.is_int && held.scalar() &&
                held.v.v == n.v.v)
              holders.push_back(entry.first);
          }
          for (const std::string& name : holders)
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

void Lowerer::stmts(const std::vector<mir::Stmt>& list, size_t from,
                    FunctionRef<void()> after_clear, bool* continued) {
  for (size_t k = from; k < list.size(); ++k) {
    if (version_extent(list, k)) return;
    const RegionId region = b_.current_region();
    const size_t before = m_.region(region).ops.size();
    stmt(list[k]);
    if (rejected_since(region, before)) return;
    const FlagState state = flags();
    if (state == FlagState::Set) return;
    if (state == FlagState::Runtime) {
      if (k + 1 == list.size() && !after_clear) return;
      if (after_clear && continued) *continued = true;
      runtime_if(
          flags_clear(),
          [&] {
            clear_flags();
            if (k + 1 < list.size())
              stmts(list, k + 1, after_clear, nullptr);
            else
              after_clear();
          },
          [&] { set_only_flag(); });
      return;
    }
  }
  if (after_clear && from > 0) after_clear();
}

void Lowerer::stmt(const mir::Stmt& s) {
  const mir::Stmt* const orig = origin(&s);
  const bool stable = temp_mir_depth_ == 0;
  stmt_stack_.push_back(StmtFrame{orig, stable});
  if (stable) seen_stmts_.push_back(orig);
  struct PopStmt {
    std::vector<StmtFrame>& stack;
    ~PopStmt() { stack.pop_back(); }
  } pop_stmt{stmt_stack_};
  if (version_stmts_ && version_stmts_->count(origin(&s)) && version_stmt(s))
    return;
  switch (s.kind) {
    case mir::Stmt::Decl:
      declare(s);
      return;
    case mir::Stmt::Assignment:
      assign(s);
      return;
    case mir::Stmt::TargetPE:
      target_add(s);
      return;
    case mir::Stmt::Block:
      push_scope();
      stmts(s.body);
      pop_scope();
      return;
    case mir::Stmt::SList:
      stmts(s.body);
      return;
    case mir::Stmt::For:
      for_stmt(s);
      return;
    case mir::Stmt::While:
      while_stmt(s);
      return;
    case mir::Stmt::IfElse: {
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
    case mir::Stmt::NRFunApp: {
      if (mir::internal_name(s) == "FnValidateSize") {
        validate_size(s);
        return;
      }
      if (mir::internal_name(s) == "FnValidateSizePositive") {
        validate_size_positive(s);
        return;
      }
      if (mir::internal_name(s) == "FnValidateSizeUnitVector") {
        validate_size_unit_vector(s);
        return;
      }
      if (mir::internal_name(s) == "FnReadData" && in_transform_inits_) {
        init_read_data(s);
        return;
      }
      if (mir::internal_name(s) == "FnReadData" && in_prepare_data_) {
        prepare_read_data(s);
        return;
      }
      if (mir::internal_name(s) == "FnWriteParam" && in_transform_inits_ &&
          s.write_transform) {
        init_write_param(s);
        return;
      }
      if (mir::internal_name(s) == "FnWriteParam" && opts.write_columns) {
        write_param(s);
        return;
      }
      if (mir::internal_name(s) == "FnCheck") {
        check(s);
        return;
      }
      if (mir::library_name(s) == "check_matching_dims") {
        check_matching_dims(s);
        return;
      }
      if (mir::library_name(s) == "check_greater_or_equal") {
        check_greater_or_equal(s);
        return;
      }
      if (const auto action = message_action(mir::internal_name(s))) {
        message(s, *action);
        return;
      }
      if (const auto call = mir::user_defined_statement_call(s)) {
        (void)user_call(*call, user_function(*call), true);
        return;
      }
      refuse("statement function " + s.fn_name);
    }
    case mir::Stmt::Return: {
      if (frames_.size() == 1 || !find_local(kReturn))
        refuse("return outside a function");
      if (!s.fn_args.empty()) {
        // A tuple's leaves, each to its own result.
        if (s.fn_args.size() != frame().result_views.size())
          refuse("a return of the wrong number of values");
        std::vector<Val> values;
        for (const mir::Expr& value : s.fn_args) values.push_back(expr(value));
        if (frame().probing_results) {
          std::vector<std::pair<size_t, Val>> missing;
          for (size_t k = 0; k < values.size(); ++k) {
            Val v = values[k];
            if (frame().result_views[k].leaf != mir::UnsizedLeaf::Int)
              v = to_real(v);
            if (!find_local(result_key(k))) missing.emplace_back(k, v);
          }
          if (!missing.empty())
            throw SeedResult{frame().scope_base, std::move(missing)};
        }
        for (size_t k = 0; k < values.size(); ++k) {
          Val v = values[k];
          if (frame().result_views[k].leaf != mir::UnsizedLeaf::Int)
            v = to_real(v);
          const std::string key = result_key(k);
          const Binding* prior = find_local(key);
          // Empty arrays of the same rank and leaf carry no elements, though
          // an early return copied from a parameter (e.g. array[0] vector[2])
          // and a fallback `size(av) > 0 ? rows(av[1]) : 0` can disagree on
          // unobservable inner extents strictly after a matching 0 dimension.
          // Do not reconcile differing outer extents before the first 0
          // (e.g. array[2, 0] vs array[3, 0]), which are observable via size().
          if (prior && !same_shape(prior->val, v) &&
              prior->val.kind == ViewKind::Array && v.kind == ViewKind::Array &&
              prior->val.leaf == v.leaf && prior->val.len == 0 && v.len == 0 &&
              prior->val.dims.size() == v.dims.size() &&
              prior->val.is_int == v.is_int) {
            bool after_matching_zero = false;
            for (size_t d = 0; d < prior->val.dims.size(); ++d) {
              if (prior->val.dims[d] != v.dims[d]) break;
              if (prior->val.dims[d] == 0) {
                after_matching_zero = true;
                break;
              }
            }
            if (after_matching_zero) v = prior->val;
          }
          if (prior &&
              (!same_shape(prior->val, v) || prior->val.is_int != v.is_int))
            refuse("function returns values of different types");
          scopes_[frame().scope_base][key] = Binding{v, false};
        }
        set_flag(kReturn, 1);
        return;
      }
      if (s.has_init) {
        Val v = expr(s.rhs);
        const Binding* prior = find_local(kResult);
        if (frame().result_view &&
            frame().result_view->leaf != mir::UnsizedLeaf::Int)
          v = to_real(v);
        if (!prior && frame().probing_results)
          throw SeedResult{frame().scope_base, {{0, v}}};
        const bool replaces_seed = frame().seeded_region == b_.current_region();
        if (prior && !replaces_seed &&
            (!same_shape(prior->val, v) || prior->val.is_int != v.is_int))
          refuse("function returns values of different types");
        scopes_[frame().scope_base][kResult] = Binding{v, false};
      }
      frame().seeded_region = RegionId{};
      set_flag(kReturn, 1);
      return;
    }
    case mir::Stmt::Break:
      set_flag(kBreak, 1);
      return;
    case mir::Stmt::Continue:
      set_flag(kContinue, 1);
      return;
    case mir::Stmt::Skip:
      return;
    case mir::Stmt::MultiAssign:
      multi_assign(s);
      return;
    default:
      refuse("statement " + s.raw);
  }
}

void Lowerer::declare(const mir::Stmt& s) {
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
      (type.base.empty() && type.unsized.leaf == mir::UnsizedLeaf::Complex))
    refuse("complex numbers are not supported yet (in variable " + s.decl_id +
           ")");
  if (type.base.empty() && type.unsized.leaf != mir::UnsizedLeaf::Unknown) {
    // An unsized declaration (stanc3's temporaries): the initializer, or
    // else the first whole assignment, gives the shape. The reader
    // normalizes scalars to SInt/SReal.
    const mir::UnsizedView view = type.unsized;
    const ViewKind leaf = leaf_of_unsized(view.leaf);
    if (view.depth == 0 && leaf == ViewKind::Flat)
      refuse("scalar unsized declaration " + s.decl_id);
    v.kind = view.depth == 0 ? leaf : ViewKind::Array;
    v.leaf = view.depth == 0 ? ViewKind::Flat : leaf;
    v.is_int = view.leaf == mir::UnsizedLeaf::Int;
    v.len = 0;
    if (v.kind == ViewKind::Array)
      v.dims.assign(view.depth + leaf_rank(leaf), 0);
    if (s.has_init && s.init.kind != mir::Expr::Unsupported) {
      Val init = expr(s.init);
      if (!v.is_int) init = to_real(init);
      if (init.is_int != v.is_int || init.kind != v.kind ||
          init.leaf != v.leaf ||
          (v.kind == ViewKind::Array && init.array_depth() != view.depth))
        refuse("initializer of " + s.decl_id + " does not match its type");
      zero_decls_.erase(s.decl_id);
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
    if (try_bounded_declare(s)) return;
    v.kind = leaf_of_base(type.base);
    v.len = int_of(type.dims[0]);
  } else if (type.base == "SMatrix") {
    if (type.dims.size() != 2) refuse("matrix declaration without a size");
    if (try_bounded_declare(s)) return;
    v.kind = ViewKind::Matrix;
    v.rows = int_of(type.dims[0]);
    v.cols = int_of(type.dims[1]);
    v.len = v.rows * v.cols;
  } else if (type.base == "SArray") {
    const ViewKind leaf = leaf_of_base(type.elem_base);
    if (type.elem_base != "SReal" && type.elem_base != "SInt" &&
        leaf == ViewKind::Flat)
      refuse("declaration of an array of " + type.elem_base);
    if (try_bounded_declare(s)) return;
    v.kind = ViewKind::Array;
    v.leaf = leaf;
    v.is_int = type.elem_base == "SInt";
    v.len = 1;
    for (const mir::Expr& d : type.dims) {
      const long n = int_of(d);
      v.dims.push_back(n < 0 ? 0 : n);
      v.len *= n < 0 ? 0 : n;
    }
    if (v.dims.size() <= leaf_rank(leaf))
      refuse("array declaration without its leaf extents");
    if (leaf == ViewKind::Matrix) {
      v.rows = v.dims[v.dims.size() - 2];
      v.cols = v.dims.back();
    }
  } else {
    refuse("declaration of type " + type.base);
  }
  if (v.len < 0) v.len = 0;
  if (v.kind == ViewKind::Matrix) {
    if (v.rows < 0) v.rows = 0;
    if (v.cols < 0) v.cols = 0;
    v.len = v.rows * v.cols;
  }
  zero_decls_.erase(s.decl_id);
  adopted_.erase(s.decl_id);
  if (v.len == 0 && !v.scalar()) {
    const std::string key =
        s.decl_id + "#" + std::to_string(decl_count_[s.decl_id]++);
    const auto learned = local_shapes.find(key);
    if (learned != local_shapes.end() && learned->second.kind == v.kind &&
        learned->second.leaf == v.leaf) {
      const bool is_int = v.is_int;
      v = val_of(learned->second);
      v.is_int = is_int;
      adopted_.insert(s.decl_id);
      if (v.len != 0)
        bind(kEmptyStatusPrefix + s.decl_id, known_scalar(1.0, false), false);
    } else {
      zero_decls_[s.decl_id] = ZeroDecl{key,
                                        b_.current_region(),
                                        scopes_.size() - 1,
                                        frames_.size(),
                                        runtime_ifs_,
                                        false};
    }
  }
  const bool var_type =
      !s.decl_data_only && frame().locals && !opts.in_write_array && !v.is_int;
  if (s.has_init && s.init.kind != mir::Expr::Unsupported) {
    Val init = expr(s.init);
    if (!v.is_int) init = to_real(init);
    if (init.scalar() != v.scalar() || init.len != v.len ||
        init.is_int != v.is_int)
      refuse("initializer of " + s.decl_id + " does not match its type");
    init.kind = v.kind;
    init.leaf = v.leaf;
    init.rows = v.rows;
    init.cols = v.cols;
    init.dims = v.dims;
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

void Lowerer::assign(const mir::Stmt& s) {
  if (s.read_transform) refuse("parameter read in a region");
  // The right-hand side first: it may read the caller's value of the name.
  assign_value(s, expr(s.rhs));
}

// The sparsity of csr_extract's results is their size, which must be known
// when the program compiles.
std::string csr_values_message(const std::string& name) {
  return name +
         ": the number of nonzero entries depends on the values, so the "
         "matrix must be data";
}

// Scans a known or data-pool matrix in row-major order, matching
// stan::math::csr_extract (x != 0.0, 1-based v and u).
std::optional<Lowerer::CsrTriple> Lowerer::extract_csr(
    const Val& raw, const std::string& name) const {
  const Val a = chunk_view(raw);
  if (a.kind != ViewKind::Matrix) refuse(name + ": argument must be a matrix");
  if (!a.known && a.len != 0) return std::nullopt;
  if ((int64_t)a.kv.size() != a.len) return std::nullopt;
  CsrTriple out;
  out.u.reserve((size_t)a.rows + 1);
  for (int64_t r = 0; r < a.rows; ++r) {
    out.u.push_back((double)(out.w.size() + 1));
    for (int64_t c = 0; c < a.cols; ++c) {
      const double x = a.kv[(size_t)(c * a.rows + r)];
      if (x != 0.0) {
        out.w.push_back(x);
        out.v.push_back((double)(c + 1));
      }
    }
  }
  out.u.push_back((double)(out.w.size() + 1));
  return out;
}

std::optional<Lowerer::CsrTriple> Lowerer::extract_csr_expr(
    const mir::Expr& mat_expr, const std::string& name) {
  // Bare variables emit no IR ops; scan directly from known/data_pool values.
  if (mat_expr.kind == mir::Expr::Var) {
    const Val arg = expr(mat_expr);
    return extract_csr(arg, name);
  }
  const bool effectful = expr_has_observable_effects(mat_expr, opts.funs);
  if (!effectful && mat_expr.data_only) {
    mir::Expr literal = mat_expr;
    if (literalize_locals(&literal)) {
      EvalExprOptions ev_opts;
      ev_opts.funs = opts.funs;
      ev_opts.suppress_print = opts.suppress_print;
      ev_opts.propto = frames_.back().propto;
      ev_opts.refuse_propto = true;
      ev_opts.allow_rng = false;
      ev_opts.bind_data = opts.bind_data;
      ev_opts.higher_order = opts.higher_order;
      const bool defer_error_to_split =
          in_prepare_data_ && !opts.fold_reals &&
          (used_rng_ || has_observable_ir_effect(m_));
      try {
        EvalExprResult ev = eval_mir_expr(literal, ev_opts);
        if (ev.ok && ev.view.kind == ViewKind::Matrix) {
          Val evaluated = val_of(ev.view);
          evaluated.known = true;
          evaluated.kv = std::move(ev.values);
          if (std::optional<CsrTriple> csr = extract_csr(evaluated, name))
            return csr;
        }
      } catch (const std::bad_alloc&) {
        throw;
      } catch (const std::exception&) {
        if (defer_error_to_split) return std::nullopt;
        throw;
      }
    }
  }
  if (effectful) {
    // In prepare_data, evaluate an effectful CSR matrix expression only once
    // preceding statements have flushed (the single-statement fold_reals retry
    // at top level with no earlier unexecuted effects in this statement),
    // memoizing across lowering restarts so effects execute at most once.
    // Outside prepare_data, never execute effects speculatively at compile
    // time.
    if (in_prepare_data_) {
      if (!opts.fold_reals || !mat_expr.data_only ||
          b_.current_region() != m_.functions[fn_].body || used_rng_ ||
          has_observable_ir_effect(m_))
        return std::nullopt;
      if (csr_memo_ && csr_memo_cursor_ < csr_memo_->size())
        return (*csr_memo_)[csr_memo_cursor_++];
      mir::Expr literal = mat_expr;
      if (!literalize_locals(&literal)) return std::nullopt;
      EvalExprOptions ev_opts;
      ev_opts.funs = opts.funs;
      ev_opts.suppress_print = opts.suppress_print;
      ev_opts.propto = frames_.back().propto;
      ev_opts.refuse_propto = true;
      ev_opts.allow_rng = opts.allow_rng && prepare_rng_ != nullptr;
      ev_opts.rng = prepare_rng_;
      ev_opts.bind_data = opts.bind_data;
      ev_opts.higher_order = opts.higher_order;
      EvalExprResult ev = eval_mir_expr(literal, ev_opts);
      if (ev.used_rng) used_rng_ = true;
      if (!ev.ok || ev.view.kind != ViewKind::Matrix) return std::nullopt;
      Val evaluated = val_of(ev.view);
      evaluated.known = true;
      evaluated.kv = std::move(ev.values);
      std::optional<CsrTriple> csr = extract_csr(evaluated, name);
      if (csr && csr_memo_) {
        csr_memo_->push_back(*csr);
        ++csr_memo_cursor_;
      }
      return csr;
    }
    const Val arg = expr(mat_expr);
    return extract_csr(arg, name);
  }
  const Val arg = expr(mat_expr);
  return extract_csr(arg, name);
}

void Lowerer::multi_assign(const mir::Stmt& s) {
  const mir::Expr& call = s.rhs;
  if (call.kind != mir::Expr::FunApp)
    refuse("assignment of several results from " + call.name);
  std::vector<Val> values;
  if (call.name == "csr_extract" && call.fn_lib == mir::Expr::Lib::StanLib &&
      call.args.size() == 1) {
    if (s.fn_args.size() != 3)
      refuse("csr_extract returned the wrong number of values");
    if (std::optional<CsrTriple> csr =
            extract_csr_expr(call.args[0], call.name)) {
      Val w;
      w.kind = ViewKind::Vector;
      w.len = (int64_t)csr->w.size();
      w.known = true;
      w.kv = std::move(csr->w);
      Val v;
      v.kind = ViewKind::Array;
      v.len = (int64_t)csr->v.size();
      v.dims = {v.len};
      v.is_int = true;
      v.known = true;
      v.kv = std::move(csr->v);
      Val u;
      u.kind = ViewKind::Array;
      u.len = (int64_t)csr->u.size();
      u.dims = {u.len};
      u.is_int = true;
      u.known = true;
      u.kv = std::move(csr->u);
      values = {std::move(w), std::move(v), std::move(u)};
    }
  }
  if (!values.empty()) {
  } else if (call.name == "csr_extract" &&
             call.fn_lib == mir::Expr::Lib::StanLib) {
    refuse(csr_values_message(call.name));
  } else if (call.fn_lib != mir::Expr::Lib::UserDefined) {
    const BuiltinSpec* matrix = shaped_builtin_spec(
        call.name, call.args.size(), BuiltinShapePolicy::MatrixOp);
    if (!matrix) refuse("assignment of several results from " + call.name);
    (void)matrix_builtin(call, *matrix, &values);
  } else {
    const mir::FunDef& f = user_function(call);
    if (f.results.size() != s.fn_args.size())
      refuse("assignment of " + std::to_string(f.results.size()) +
             " results to " + std::to_string(s.fn_args.size()) + " variables");
    (void)user_call(call, f, true);
    values = results_;
  }
  if (values.size() != s.fn_args.size())
    refuse(call.name + " returned the wrong number of values");
  // Stan evaluates the call, then assigns each result left to right.
  for (size_t k = 0; k < values.size(); ++k) {
    const mir::Expr& target = s.fn_args[k];
    mir::Stmt one;
    one.kind = mir::Stmt::Assignment;
    one.raw = s.raw;
    if (target.kind == mir::Expr::Var) {
      one.lhs = target.name;
    } else if (target.kind == mir::Expr::Indexed) {
      std::vector<const mir::Expr*> levels;
      const mir::Expr* base = &target;
      while (base->kind == mir::Expr::Indexed) {
        if (base->args.empty()) refuse("malformed indexed MultiAssign target");
        levels.push_back(base);
        base = &base->args[0];
      }
      if (base->kind != mir::Expr::Var || base->name.empty())
        refuse("assignment of several results to a non-variable target");
      one.lhs = base->name;
      for (auto it = levels.rbegin(); it != levels.rend(); ++it)
        for (size_t j = 1; j < (*it)->args.size(); ++j)
          one.lhs_idx.push_back((*it)->args[j]);
    } else {
      refuse("assignment of several results to a non-variable target");
    }
    assign_value(one, values[k]);
  }
}

void Lowerer::assign_value(const mir::Stmt& s, Val rhs) {
  // A whole assignment in the region's straight-line code does not read the
  // caller's value, so the name need not be a live-in.
  const bool straight = frames_.size() == 1 && runtime_ifs_ == 0 &&
                        b_.current_region() == m_.functions[fn_].body;
  // stanc's C++ drops the indexes of `x[:] = y` and `x[:, :] = y` when every
  // one is `:`, so stan::model::assign assigns x whole: an empty x takes
  // y's size (Lower_stmt.ml, Index.every_index_is_all).
  const bool whole = std::all_of(
      s.lhs_idx.begin(), s.lhs_idx.end(),
      [](const mir::Expr& i) { return i.kind == mir::Expr::IndexAll; });
  size_t target_level = 0;
  Binding* target = find_local(s.lhs, &target_level, /*mark_read=*/!whole);
  if (!target && frames_.size() == 1)
    target = extern_binding(s.lhs, !(whole && straight));
  if (!target) refuse("assignment to unknown variable " + s.lhs);
  bool outer = frames_.size() == 1 && scopes_.front().count(s.lhs) != 0;
  for (size_t k = 1; outer && k < scopes_.size(); ++k)
    if (scopes_[k].count(s.lhs)) outer = false;
  if (outer && std::find(assigned_outer.begin(), assigned_outer.end(), s.lhs) ==
                   assigned_outer.end())
    assigned_outer.push_back(s.lhs);
  const Val base = target->val;
  if (!base.is_int) rhs = to_real(rhs);
  if (rhs.is_int != base.is_int)
    refuse("assignment of a real to the integer " + s.lhs);
  if (try_bounded_assign(s, target, base, rhs)) return;
  if (whole) {
    // A vector replaces a vector and a row vector a row vector; the MIR is
    // malformed otherwise (stanc rejects the program).
    const auto oriented = [](ViewKind k) {
      return k == ViewKind::Vector || k == ViewKind::RowVector;
    };
    if (oriented(base.kind) && oriented(rhs.kind) && rhs.kind != base.kind)
      refuse("assignment logical view mismatch for " + s.lhs);
    if (base.len == 0 && !base.scalar() && rhs.len != 0) {
      const auto zd = outer ? zero_decls_.end() : zero_decls_.find(s.lhs);
      const bool local = zd != zero_decls_.end();
      // stan::model::assign checks the extents that the destination has
      // before it takes the value's: an array[2] of empty matrices still
      // needs two.
      const std::string message = whole_assign_message(s.lhs, base, rhs);
      if (local && !message.empty()) {
        deferred_error(MessageError::InvalidArgument, message);
        return;
      }
      if (local) {
        if (rhs.kind != base.kind || rhs.leaf != base.leaf ||
            (base.kind == ViewKind::Array &&
             rhs.dims.size() != base.dims.size()))
          refuse("assignment to " + s.lhs + " changes its type");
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
      refuse("assignment to " + s.lhs + " changes its size");
    if (rhs.len != base.len || !same_shape(rhs, base)) {
      // A size that an earlier assignment chose (AdoptShape) is not Stan's:
      // Stan resizes an empty container, so this one takes two sizes.
      // Once an assignment of the adopted size has run on every path to
      // this one (its empty status is known 0), the container holds that
      // size here as in Stan, and Stan's check below applies.
      const bool adopted = !outer && adopted_.count(s.lhs) != 0;
      const Binding* status = adopted ? empty_status(s.lhs) : nullptr;
      const bool sized = status && status->val.known && status->val.scalar() &&
                         status->val.kv[0] == 0.0;
      if (adopted && !sized)
        refuse(s.lhs + " is given containers of different sizes");
      // stan::model::assign rejects this when the statement runs, which in
      // a region may be never.
      const std::string message = whole_assign_message(s.lhs, base, rhs);
      if (!message.empty()) {
        deferred_error(MessageError::InvalidArgument, message);
        return;
      }
      if (rhs.len != base.len ||
          (base.len != 0 && assign_dims(rhs) != assign_dims(base)))
        refuse("assignment to " + s.lhs + " changes its size");
    }
    Val v = rhs;
    // stan::model::assign copies the value once its checks pass, so a
    // destination with no cells takes the extents of a value with none
    // (`array[2] matrix[0, 0] x = ...` holding two 0 x 3 matrices). Cells
    // keep the destination's view.
    if (base.len != 0 || rhs.kind != base.kind || rhs.leaf != base.leaf) {
      v.kind = base.kind;
      v.leaf = base.leaf;
      v.rows = base.rows;
      v.cols = base.cols;
      v.dims = base.dims;
    }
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
    std::optional<Val> narrowed = narrow_bounded_rhs(s.lhs, sel, rhs);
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
           s.lhs_idx[singles].kind == mir::Expr::IndexSingle)
      ++singles;
    bool omni_rest = singles > 0 && singles <= depth;
    for (size_t k = singles; k < s.lhs_idx.size(); ++k)
      omni_rest = omni_rest && s.lhs_idx[k].kind == mir::Expr::IndexAll;
    std::string message;
    if (omni_rest && singles == s.lhs_idx.size()) {
      message = whole_assign_message(s.lhs, sel.shape, rhs);
    } else if (omni_rest && singles == depth &&
               s.lhs_idx.size() - singles <= leaf_rank(base.leaf)) {
      const AssignLeaf leaf = base.leaf == ViewKind::Matrix ? AssignLeaf::Matrix
                              : base.leaf == ViewKind::RowVector
                                  ? AssignLeaf::RowVector
                                  : AssignLeaf::Vector;
      const std::vector<int64_t> src =
          rhs.kind == ViewKind::Matrix
              ? std::vector<int64_t>{rhs.rows, rhs.cols}
          : leaf == AssignLeaf::Matrix ? std::vector<int64_t>{}
                                       : std::vector<int64_t>{rhs.len};
      message =
          omni_assign_size_mismatch(s.lhs, leaf, assign_dims(sel.shape), src);
    }
    if (!message.empty()) {
      deferred_error(MessageError::InvalidArgument, message);
      return;
    }
  }
  if (sel.collapsed) {
    if (!rhs.scalar()) refuse("assignment of a container to one element");
  } else if (rhs.scalar()) {
    refuse("assignment of a scalar to a slice of " + s.lhs);
  } else if (rhs.len != cells) {
    deferred_error(MessageError::InvalidArgument,
                   slice_assign_message(s.lhs, base, s.lhs_idx, sel, rhs));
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
  // Consecutive cells from a static or runtime start: one run Insert instead
  // of an insert per cell (and no index vector).
  if (!sel.collapsed && !sel.cell_shift.valid() && cells >= 2 &&
      m_.type(r).size() == cells && cells <= m_.type(x).size()) {
    bool run = true;
    for (int64_t k = 1; run && k < cells; ++k)
      run = sel.offsets[(size_t)k] == sel.offsets[0] + k;
    if (run && !sel.shift.valid() && cells == base.len && sel.offsets[0] == 0) {
      Val v = base;
      v.known = false;
      v.kv.clear();
      v.v = r;
      target->val = v;
      return;
    }
    if (run &&
        (sel.shift.valid() || (!base.is_int && cells >= kSliceGatherMin))) {
      ValueId start;
      if (!sel.shift.valid()) {
        start = b_.constant_i32((int32_t)sel.offsets[0]);
      } else if (sel.offsets[0] == 0) {
        start = sel.shift;
      } else {
        start = b_.binary(BinaryOp::IAdd,
                          b_.constant_i32((int32_t)sel.offsets[0]), sel.shift);
      }
      Val v = base;
      v.known = false;
      v.kv.clear();
      v.v = b_.insert_run(x, start, r);
      target->val = v;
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
      std::vector<int64_t> at = sel.offsets;
      std::sort(at.begin(), at.end());
      distinct = std::adjacent_find(at.begin(), at.end()) == at.end();
    }
    if (sel.shift.valid()) {
      if (distinct) {
        Val v = base;
        v.known = false;
        v.kv.clear();
        v.v = b_.insert(x, {offset_vector(sel)}, r);
        target->val = v;
        return;
      }
    } else {
      const int64_t len = base.len;
      std::vector<int32_t> from((size_t)len);
      for (int64_t j = 0; j < len; ++j) from[(size_t)j] = (int32_t)j;
      bool whole = cells == len;
      for (int64_t k = 0; k < cells; ++k) {
        const int64_t at = sel.offsets[(size_t)k];
        if (at < 0 || at >= len) refuse("internal: slice offset out of range");
        from[(size_t)at] = (int32_t)(len + k);
      }
      for (int64_t j = 0; whole && j < len; ++j)
        if (from[(size_t)j] < len) whole = false;
      bool identity = whole;
      for (int64_t j = 0; identity && j < len; ++j)
        if (from[(size_t)j] != len + j) identity = false;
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
        std::vector<int32_t> at;
        at.reserve((size_t)cells);
        for (int64_t k = 0; k < cells; ++k)
          at.push_back((int32_t)sel.offsets[(size_t)k]);
        y = b_.insert(x, {b_.constant_ivec(at)}, r);
      } else {
        y = b_.gather(b_.concat({x, r}), b_.constant_ivec(from));
      }
      Val v = base;
      v.known = false;
      v.kv.clear();
      v.v = y;
      target->val = v;
      return;
    }
  }
  for (int64_t k = 0; k < cells; ++k) {
    ValueId at = b_.constant_i32((int32_t)sel.offsets[(size_t)k]);
    if (sel.shift.valid()) at = b_.binary(BinaryOp::IAdd, at, sel.shift);
    if (sel.cell_shift.valid())
      at = b_.binary(BinaryOp::IAdd, at,
                     b_.extract(sel.cell_shift, {b_.constant_i32((int32_t)k)}));
    ValueId value;
    if (sel.collapsed) {
      value = materialize(rhs);
      if (rhs.is_int) value = b_.cast(CastOp::ToF64, value);
    } else {
      value = b_.extract(r, {b_.constant_i32((int32_t)k)});
    }
    x = b_.insert(x, {at}, value);
  }
  Val v = base;
  v.known = false;
  v.kv.clear();
  v.v = x;
  target->val = v;
}

void Lowerer::target_add(const mir::Stmt& s) {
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
  if (!v.scalar() && v.len == 0) return;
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
  for (size_t d = v.dims.size() - std::min(rank, v.dims.size());
       d < v.dims.size(); ++d)
    unit *= v.dims[d];
  if (unit <= 0 || v.len % unit != 0)
    refuse("target +=: array of containers with a ragged layout");
  // write_array evaluated the term above; when nothing reads target(),
  // the per-element sums have no observable effect.
  if (opts.in_write_array && !track_target_) return;
  if (!doubles && unit <= kPlainSumMax) {
    // A var sum of at most kPlainSumMax values adds them in order, as
    // OP_SEGMENT_SUM adds each segment; TargetAdd then adds the sums one
    // term at a time. One kernel instead of a sum per element keeps the
    // program small for a long array.
    std::vector<int32_t> offsets;
    offsets.reserve((size_t)(v.len / unit) + 1);
    for (int64_t at = 0; at <= v.len; at += unit)
      offsets.push_back((int32_t)at);
    Val sums;
    sums.kind = ViewKind::Vector;
    sums.leaf = ViewKind::Vector;
    sums.len = v.len / unit;
    sums.rows = sums.len;
    sums.cols = 1;
    return add_term(kernel(OP_SEGMENT_SUM, {v}, sums, 0, 0x1,
                           std::move(offsets), "target"));
  }
  const ValueId x = materialize(v);
  for (int64_t at = 0; at < v.len; at += unit) {
    Val part;
    part.kind = ViewKind::Vector;
    part.leaf = ViewKind::Vector;
    part.len = unit;
    part.rows = unit;
    part.cols = 1;
    part.v = b_.gather_run(x, b_.constant_i32((int32_t)at), (int32_t)unit);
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
    for (int64_t k = 0; k < v.len; ++k)
      acc = b_.binary(BinaryOp::Add, acc,
                      b_.extract(x, {b_.constant_i32((int32_t)k)}));
  }
  Val next = known_scalar(0.0, false);
  next.known = false;
  next.kv.clear();
  next.v = acc;
  delta.val = next;
}

void Lowerer::read_param(const mir::Stmt& s) {
  ParamRead pr;
  if (!opts.read_param(s, &pr))
    refuse("parameter " + s.decl_id + " has no free values");
  if (!pr.gather.empty()) {
    if ((int64_t)pr.gather.size() != pr.raw_len)
      refuse("parameter " + s.decl_id + ": gather does not match its length");
    for (int32_t at : pr.gather)
      if (at < 0 || at >= opts.params_len)
        refuse("parameter " + s.decl_id + " reads past the free values");
  } else if (pr.offset < 0 || pr.raw_len < 0 ||
             pr.offset + pr.raw_len > opts.params_len) {
    refuse("parameter " + s.decl_id + " reads past the free values");
  }
  if (b_.current_region() != m_.functions[fn_].body)
    refuse("parameter read under control flow");
  // The free values: a window of the parameter live-in.
  Val raw;
  raw.len = pr.raw_len;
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
  } else if (pr.raw_len == 1 && pr.con.kind == ViewKind::Flat) {
    raw.v = b_.extract(params_in_, {b_.constant_i32((int32_t)pr.offset)});
  } else if (pr.offset == 0 && pr.raw_len == opts.params_len) {
    raw.kind = ViewKind::Vector;
    raw.v = params_in_;
  } else {
    raw.kind = ViewKind::Vector;
    raw.v = b_.gather_run(params_in_, b_.constant_i32((int32_t)pr.offset),
                          (int32_t)pr.raw_len);
  }
  Val con = val_of(pr.con);
  const bool var_type = !opts.in_write_array;
  if (pr.opcode == 0) {
    if (pr.raw_len != (con.scalar() ? 1 : con.len))
      refuse("parameter " + s.decl_id + ": identity read changes its length");
    con.v = raw.v;
    con.known = raw.known;
    con.kv = raw.kv;
  } else if (con.len == 0 && !con.scalar() && pr.args.empty()) {
    con.known = true;
    con.kv.clear();
  } else {
    std::vector<ValueId> ins{materialize(raw)};
    std::vector<int64_t> lens{pr.raw_len};
    std::vector<Val> bounds;
    for (size_t k = 0; k < pr.args.size(); ++k) {
      const Val a = pr.args[k] ? to_real(expr(*pr.args[k]))
                               : known_scalar(pr.constants.at(k), false);
      ins.push_back(materialize(a));
      lens.push_back(a.scalar() ? 1 : a.len);
      bounds.push_back(chunk_view(a));
    }
    const int64_t out_len = con.scalar() ? 1 : con.len;
    // Data and literal bounds are the same on every gradient: check them
    // and take log(ub - lb) once, here. chunk_view reads data vectors.
    std::vector<double> log_diff;
    if (pr.opcode == OP_CONSTRAIN_LU && bounds.size() == 2 && bounds[0].known &&
        bounds[1].known &&
        constant_lub_log_diff(bounds[0].kv.data(), (int64_t)bounds[0].kv.size(),
                              bounds[1].kv.data(), (int64_t)bounds[1].kv.size(),
                              out_len, &log_diff)) {
      Val ld = known_scalar(log_diff[0], false);
      if (log_diff.size() > 1) {
        ld.kind = ViewKind::Vector;
        ld.len = (int64_t)log_diff.size();
        ld.kv = std::move(log_diff);
      }
      ins.push_back(materialize(ld));
      lens.push_back(ld.scalar() ? 1 : ld.len);
    }
    KernelSite site;
    if (!bind_kernel_site(pr.opcode, pr.variant, lens, out_len, pr.idata,
                          nullptr, &site))
      refuse("parameter " + s.decl_id + ": constrain kernel is unavailable");
    const uint32_t at = b_.add_site(std::move(site));
    const Type t = con.scalar() ? Type::scalar() : Type::vec((int32_t)out_len);
    const std::vector<ValueId> ys =
        b_.call_kernel(at, ins, {t, Type::scalar()});
    con.v = ys[0];
    con.known = false;
    con.kv.clear();
    if (!opts.in_write_array) jacobian_terms_ = true;
    if (!opts.in_write_array && opts.include_jacobian) {
      Val jac = known_scalar(0.0, false);
      jac.known = false;
      jac.kv.clear();
      jac.v = ys[1];
      if (jac_sum_) {
        jac.v = b_.binary(BinaryOp::Add, materialize(*jac_sum_), ys[1]);
      }
      jac_sum_ = jac;
    }
  }
  con.is_int = false;
  bind(s.decl_id, con, var_type);
  param_vals_.push_back(con);
}

void Lowerer::write_param(const mir::Stmt& s) {
  if (s.fn_args.size() != 1) refuse("FnWriteParam arity");
  if (b_.current_region() != m_.functions[fn_].body)
    refuse("an output column written under control flow");
  WriteColumn col;
  col.raw = s.raw;
  std::vector<int64_t> ixs;
  const mir::Expr* base = &s.fn_args[0];
  while (base->kind == mir::Expr::Indexed) {
    for (size_t k = base->args.size(); k-- > 1;) {
      if (base->args[k].kind != mir::Expr::IndexSingle)
        refuse("FnWriteParam under a non-scalar index");
      ixs.push_back(int_of(base->args[k].args[0]));
    }
    base = &base->args[0];
  }
  if (base->kind == mir::Expr::Var) col.base = base->name;
  col.index.assign(ixs.rbegin(), ixs.rend());
  const mir::Expr& t = s.fn_args[0];
  col.naming =
      mir::language_scalar(t) || mir::is_unsized(t, mir::UnsizedLeaf::Complex)
          ? WriteColumn::Naming::Scalar
      : mir::is_unsized(t, mir::UnsizedLeaf::Matrix)
          ? WriteColumn::Naming::Matrix
          : WriteColumn::Naming::Container;
  const Val v = expr(s.fn_args[0]);
  col.view = outer_of(v);
  columns_.push_back(v);
  column_info_.push_back(std::move(col));
}

bool Lowerer::bind_read_data_value(const std::string& name,
                                   const std::string& key,
                                   const DataMap::Entry& entry, Val* v,
                                   bool strict) {
  const int64_t expected_len = v->scalar() ? 1 : v->len;
  std::vector<double> vals;
  if (v->is_int) {
    if (!entry.i.empty()) {
      vals.assign(entry.i.begin(), entry.i.end());
    } else if (!entry.r.empty()) {
      if (strict)
        refuse("integer data variable " + key + " has non-integer values");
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
      refuse("data variable " + key + " has " + std::to_string(vals.size()) +
             " values, expected " + std::to_string(expected_len));
    return false;
  }
  if (v->kind == ViewKind::Array && v->dims.size() > 1 && !vals.empty()) {
    const size_t outer_rank =
        v->dims.size() - (v->leaf == ViewKind::Matrix ? 2u : 0u);
    vals = graph_container_order(vals, v->dims, outer_rank);
  }
  if (vals.empty() || v->scalar() || v->is_int || opts.fold_reals) {
    v->known = true;
    v->kv = std::move(vals);
    v->v = ValueId{};
    return true;
  }
  if (b_.current_region() != m_.functions[fn_].body) {
    if (strict) refuse("FnReadData under control flow");
    return false;
  }
  const int64_t at = (int64_t)m_.data_pool.size();
  m_.data_pool.insert(m_.data_pool.end(), vals.begin(), vals.end());
  v->v = b_.data(Type::vec((int32_t)v->len), at);
  v->known = false;
  v->kv.clear();
  set_data_binding(v->v.v, name, at);
  return true;
}

void Lowerer::prepare_read_data(const mir::Stmt& s) {
  if (s.fn_args.size() != 3 || s.fn_args[0].kind != mir::Expr::Var ||
      s.fn_args[2].kind != mir::Expr::LitStr)
    refuse("malformed FnReadData");
  const std::string& name = s.fn_args[0].name;
  const std::string& key = s.fn_args[2].lit_s;
  if (!opts.read_data) refuse("FnReadData unavailable");
  DataMap::Entry entry;
  if (!opts.read_data(key, &entry)) refuse("unknown data variable " + key);
  Binding* b = find_local(name);
  if (!b) refuse("no variable was declared for " + name);
  zero_decls_.erase(name);
  bind_read_data_value(name, key, entry, &b->val, true);
}

void Lowerer::init_read_data(const mir::Stmt& s) {
  if (s.fn_args.size() != 3 || s.fn_args[0].kind != mir::Expr::Var ||
      s.fn_args[2].kind != mir::Expr::LitStr)
    refuse("malformed FnReadData");
  const std::string& name = s.fn_args[0].name;
  const std::string& key = s.fn_args[2].lit_s;
  const auto found = init_params_by_name_.find(name);
  const TransformInitsParam* param =
      found != init_params_by_name_.end() ? found->second : nullptr;
  if (!param) {
    const auto by_key = init_params_by_key_.find(key);
    if (by_key != init_params_by_key_.end()) param = by_key->second;
  }
  if (!param) refuse("unknown data variable " + key);
  size_t level = 0;
  Binding* b = find_local(name, &level);
  if (!b) refuse("no constrained variable was declared for " + name);
  Val& v = b->val;
  v.is_int = false;
  zero_decls_.erase(name);
  if (param->omitted) {
    // Keep declared shape in scopes_ (for size/rows/cols queries) and defer
    // constraining until a live read.
    v.known = true;
    v.kv.assign((size_t)(v.scalar() ? 1 : v.len), 0.0);
    v.v = ValueId{};
    DeferredInit& di = deferred_inits_[name];
    di.scope_level = level;
    di.shape = v;
    di.shape.known = false;
    di.shape.kv.clear();
    di.slices.clear();
    di.materializing = false;
    return;
  }
  const int64_t expected_len = v.scalar() ? 1 : v.len;
  if (expected_len != param->constrained_len)
    refuse(name + " declared " + std::to_string(expected_len) +
           " constrained values, expected " +
           std::to_string(param->constrained_len));
  if (param->constrained_len == 0) {
    v.known = true;
    v.kv.clear();
    v.v = ValueId{};
    return;
  }
  if (v.scalar()) {
    v.v = b_.extract(init_supplied_in_,
                     {b_.constant_i32((int32_t)param->supplied_offset)});
  } else if (param->supplied_offset == 0 &&
             param->constrained_len == init_total_supplied_) {
    v.v = init_supplied_in_;
  } else {
    v.v = b_.gather_run(init_supplied_in_,
                        b_.constant_i32((int32_t)param->supplied_offset),
                        (int32_t)param->constrained_len);
  }
  v.known = false;
  v.kv.clear();
}

void Lowerer::init_write_param(const mir::Stmt& s) {
  if (b_.current_region() != m_.functions[fn_].body)
    refuse("a free write under control flow");
  const mir::Expr* written = s.fn_args.empty() ? nullptr : &s.fn_args[0];
  while (written && written->kind == mir::Expr::Indexed &&
         !written->args.empty())
    written = &written->args[0];
  if (written == nullptr || written->kind != mir::Expr::Var)
    refuse("a free write does not name its parameter");
  const std::string& name = written->name;
  const auto found = init_params_by_name_.find(name);
  if (found == init_params_by_name_.end())
    refuse("the init section writes unknown parameter " + name);
  const TransformInitsParam& whole = *found->second;
  const auto dims_product = [](const std::vector<int64_t>& dims) {
    int64_t n = 1;
    for (int64_t d : dims) n *= d;
    return n;
  };

  if (whole.omitted) {
    TransformInitsParam p = whole;
    std::vector<int64_t> indices;
    if (written != &s.fn_args[0]) {
      std::vector<const mir::Expr*> chain;
      for (const mir::Expr* e = &s.fn_args[0]; e != written; e = &e->args[0])
        chain.push_back(e);
      for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        for (size_t k = 1; k < (*it)->args.size(); ++k) {
          const mir::Expr& idx = (*it)->args[k];
          if (idx.kind != mir::Expr::IndexSingle || idx.args.empty())
            refuse("unexpected index kind in free write for " + name);
          indices.push_back(int_of(idx.args[0]));
        }
      }
      if (indices.size() > whole.dims.size())
        refuse("too many indices in free write for " + name);
      p.dims.assign(whole.dims.begin() + (ptrdiff_t)indices.size(),
                    whole.dims.end());
      p.constrained_len = dims_product(p.dims);
      p.leaf_rank = std::min<int>(whole.leaf_rank, (int)p.dims.size());
    }
    const std::vector<int64_t> leaf_dims(p.dims.end() - p.leaf_rank,
                                         p.dims.end());
    const int64_t inner_con = dims_product(leaf_dims);
    const int64_t inner_free =
        init_free_leaf_size_(s.write_transform->kind, leaf_dims);
    const int64_t batches = inner_con == 0 ? 0 : p.constrained_len / inner_con;
    const int64_t base = init_free_cursor_;
    const int64_t n_free = batches * inner_free;
    if (base + n_free > init_total_free_)
      refuse("fallback_q exhausted while initializing " + name);
    init_free_cursor_ += n_free;
    ValueId slice;
    if (n_free > 0) {
      if (base == 0 && n_free == init_total_free_) {
        slice = init_fallback_in_;
      } else {
        slice = b_.gather_run(init_fallback_in_, b_.constant_i32((int32_t)base),
                              (int32_t)n_free);
      }
      init_outputs_.push_back({slice, n_free});
    }
    auto dit = deferred_inits_.find(name);
    if (dit == deferred_inits_.end()) {
      size_t level = 0;
      Binding* b = find_local(name, &level);
      if (!b) refuse("no constrained variable was declared for " + name);
      DeferredInit& di = deferred_inits_[name];
      di.scope_level = level;
      di.shape = b->val;
      di.shape.known = false;
      di.shape.kv.clear();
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
    if (!b) refuse("no constrained value was built for " + name);
    val = b->val;
  } else {
    val = expr(s.fn_args[0]);
    if (val.kind == ViewKind::Array)
      p.dims = val.dims;
    else if (val.kind == ViewKind::Matrix)
      p.dims = {val.rows, val.cols};
    else if (val.kind == ViewKind::Vector || val.kind == ViewKind::RowVector)
      p.dims = {val.len};
    else
      p.dims.clear();
    p.constrained_len = val.scalar() ? 1 : val.len;
    p.leaf_rank = std::min<int>(whole.leaf_rank, (int)p.dims.size());
  }
  const int64_t got_len = val.scalar() ? 1 : val.len;
  if (got_len != p.constrained_len)
    refuse(name + " built " + std::to_string(got_len) +
           " constrained values, expected " +
           std::to_string(p.constrained_len));

  std::vector<Val> bounds;
  bounds.reserve(s.write_transform->args.size());
  for (const mir::Expr& e : s.write_transform->args)
    bounds.push_back(to_real(expr(e)));

  const std::vector<int64_t> leaf_dims(p.dims.end() - p.leaf_rank,
                                       p.dims.end());
  const int64_t inner_con = dims_product(leaf_dims);
  const int64_t inner_free =
      init_free_leaf_size_(s.write_transform->kind, leaf_dims);
  const int64_t batches = inner_con == 0 ? 0 : p.constrained_len / inner_con;
  const int64_t n_free = batches * inner_free;
  if (init_free_cursor_ + n_free > init_total_free_)
    refuse("the init section exceeded expected free values while writing " +
           name);
  init_free_cursor_ += n_free;
  if (batches == 0 || inner_con == 0) return;

  auto spec = std::make_shared<InitTransformSpec>();
  spec->kind = s.write_transform->kind;
  spec->leaf_dims = leaf_dims;
  spec->batches = batches;
  spec->inner_con = inner_con;
  spec->inner_free = inner_free;
  spec->name = name;

  std::vector<ValueId> ins{materialize(val)};
  std::vector<int64_t> lens{p.constrained_len};
  for (const Val& bnd : bounds) {
    if (!bnd.scalar() && bnd.len == 0)
      refuse("a bound of " + name + " evaluated to nothing");
    ins.push_back(materialize(bnd));
    lens.push_back(bnd.scalar() ? 1 : bnd.len);
  }
  const int64_t out_len = n_free > 0 ? n_free : 1;
  KernelSite site;
  if (!bind_kernel_site(OP_INIT_UNCONSTRAIN, 0, lens, out_len, {},
                        std::move(spec), &site))
    refuse("init unconstrain kernel is unavailable");
  site.adjoint_mask = 0;
  const uint32_t at = b_.add_site(std::move(site));
  const Type out_t = n_free > 0 ? Type::vec((int32_t)n_free) : Type::scalar();
  const ValueId y = b_.call_kernel(at, ins, {out_t})[0];
  if (n_free > 0) init_outputs_.push_back({y, n_free});
}

Val Lowerer::materialize_deferred_init(const std::string& name) {
  const bool at_top = b_.current_region() == m_.functions[fn_].body;
  if (!at_top) {
    const auto cached =
        deferred_region_cache_.find({b_.current_region(), name});
    if (cached != deferred_region_cache_.end()) return cached->second;
  }
  auto dit = deferred_inits_.find(name);
  if (dit == deferred_inits_.end())
    refuse("no constrained variable was declared for " + name);
  if (dit->second.materializing)
    refuse("cyclic parameter bound dependency involving " + name);
  const size_t scope_level = dit->second.scope_level;
  const Val shape = dit->second.shape;
  std::vector<DeferredInitSlice> slices;
  if (at_top) {
    slices = std::move(dit->second.slices);
    dit->second.slices.clear();
  } else {
    slices = dit->second.slices;
  }
  struct Guard {
    std::map<std::string, DeferredInit>& map;
    const std::string& key;
    ~Guard() {
      auto it = map.find(key);
      if (it != map.end()) it->second.materializing = false;
    }
  } guard{deferred_inits_, name};
  dit->second.materializing = true;

  const auto constrain_slice = [&](const DeferredInitSlice& sl,
                                   bool want_scalar) -> ValueId {
    std::vector<Val> bounds;
    bounds.reserve(sl.transform->args.size());
    for (const mir::Expr& e : sl.transform->args)
      bounds.push_back(to_real(expr(e)));
    std::vector<int64_t> leaf_dims(sl.p.dims.end() - sl.p.leaf_rank,
                                   sl.p.dims.end());
    auto spec = std::make_shared<InitTransformSpec>();
    spec->kind = sl.transform->kind;
    spec->leaf_dims = std::move(leaf_dims);
    spec->batches = sl.batches;
    spec->inner_con = sl.inner_con;
    spec->inner_free = sl.inner_free;
    spec->name = name;
    std::vector<ValueId> ins;
    std::vector<int64_t> lens;
    const int64_t n_free = sl.batches * sl.inner_free;
    if (n_free > 0) {
      ins.push_back(sl.fallback_slice);
      lens.push_back(n_free);
    } else {
      ins.push_back(b_.constant(0.0));
      lens.push_back(1);
    }
    for (const Val& bnd : bounds) {
      if (!bnd.scalar() && bnd.len == 0)
        refuse("a bound of " + name + " evaluated to nothing");
      ins.push_back(materialize(bnd));
      lens.push_back(bnd.scalar() ? 1 : bnd.len);
    }
    KernelSite site;
    if (!bind_kernel_site(OP_INIT_CONSTRAIN, 0, lens, sl.p.constrained_len, {},
                          std::move(spec), &site))
      refuse("init constrain kernel is unavailable");
    site.adjoint_mask = 0;
    const uint32_t at = b_.add_site(std::move(site));
    const Type out_t =
        want_scalar ? Type::scalar() : Type::vec((int32_t)sl.p.constrained_len);
    return b_.call_kernel(at, ins, {out_t})[0];
  };

  Val result = shape;
  result.is_int = false;
  if (!shape.scalar() && shape.len == 0) {
    result.known = true;
    result.kv.clear();
    result.v = ValueId{};
  } else if (slices.size() == 1 && slices[0].indices.empty()) {
    const DeferredInitSlice& sl = slices[0];
    if (sl.p.constrained_len == 0 || sl.batches == 0) {
      result.known = true;
      result.kv.clear();
      result.v = ValueId{};
    } else {
      result.v = constrain_slice(sl, shape.scalar());
      result.known = false;
      result.kv.clear();
    }
  } else {
    const int64_t total_len = shape.scalar() ? 1 : shape.len;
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
          refuse("index out of bounds in free write for " + name);
        outer_idx = outer_idx * d + (sl.indices[m] - 1);
      }
      const int64_t slice_offset = outer_idx * sl.p.constrained_len;
      const ValueId slice_v = constrain_slice(sl, false);
      acc = b_.insert_run(acc, b_.constant_i32((int32_t)slice_offset), slice_v);
    }
    result.v = acc;
    result.known = false;
    result.kv.clear();
  }

  if (at_top) {
    scopes_[scope_level][name].val = result;
  } else {
    deferred_region_cache_[{b_.current_region(), name}] = result;
  }
  return result;
}

Binding* Lowerer::empty_status(const std::string& name) {
  if (name.empty() || name[0] == '\x01') return nullptr;
  const std::string key = kEmptyStatusPrefix + name;
  if (Binding* b = find_local(key)) return b;
  // A local of the region (or an inlined body) that shadows the outer name
  // has no outer status.
  if (frames_.size() != 1) return nullptr;
  for (size_t k = 1; k < scopes_.size(); ++k)
    if (scopes_[k].count(name)) return nullptr;
  return nullptr;
}

void Lowerer::require_assigned(const std::string& name) {
  Binding* status = empty_status(name);
  if (!status) return;
  const Val st = status->val;
  if (st.known && st.kv[0] == 0.0) return;
  const std::string text =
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

void Lowerer::note_assigned(const std::string& name) {
  if (Binding* status = empty_status(name))
    status->val = known_scalar(0.0, false);
}

namespace {

CheckGeometry check_geometry_of(const Val& v) {
  CheckGeometry geometry;
  if (v.kind == ViewKind::Array) {
    geometry.dims = v.dims;
    geometry.leaf_rank = std::max<size_t>(1, leaf_rank(v.leaf));
  } else if (v.kind == ViewKind::Matrix) {
    geometry.dims = {v.rows, v.cols};
    geometry.leaf_rank = 2;
  } else if (v.kind == ViewKind::Vector || v.kind == ViewKind::RowVector) {
    geometry.dims = {v.len};
    geometry.leaf_rank = 1;
  }
  return geometry;
}

}  // namespace

void Lowerer::check(const mir::Stmt& s) {
  if (!s.check_transform) refuse("malformed FnCheck");
  const std::string name =
      s.check_var_name.empty() ? s.fn_args.at(0).name : s.check_var_name;
  Val out;
  if (mir::is_structured_check(s.check_transform->kind)) {
    if (!s.check_transform->args.empty() || s.fn_args.size() != 1)
      refuse("malformed structured FnCheck");
    const Val value = to_real(expr(s.fn_args[0]));
    auto spec = std::make_shared<StructuredCheckSpec>();
    spec->kind = s.check_transform->kind;
    spec->name = name;
    if (value.kind == ViewKind::Array) {
      spec->dims = value.dims;
      if (value.leaf == ViewKind::Vector)
        spec->leaf = StructuredLeaf::Vector;
      else if (value.leaf == ViewKind::Matrix)
        spec->leaf = StructuredLeaf::Matrix;
      else
        refuse("structured FnCheck requires vector or matrix leaves");
    } else if (value.kind == ViewKind::Vector) {
      spec->dims = {value.len};
      spec->leaf = StructuredLeaf::Vector;
    } else if (value.kind == ViewKind::Matrix) {
      spec->dims = {value.rows, value.cols};
      spec->leaf = StructuredLeaf::Matrix;
    } else {
      refuse("structured FnCheck requires a vector or matrix");
    }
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
  if (s.fn_args[0].kind == mir::Expr::Var &&
      s.fn_args[0].unsized.leaf == mir::UnsizedLeaf::Int &&
      s.fn_args[0].unsized.depth == 0) {
    if (Binding* b = find_local(s.fn_args[0].name)) {
      if (b->val.scalar() && b->val.is_int && !b->val.known) {
        long bv = 0;
        if (try_int(s.check_transform->args[0], &bv)) {
          if (opcode == OP_CHECK_LOWER)
            tighten_int_lo(&b->val, bv);
          else
            tighten_int_hi(&b->val, bv);
        } else if (const Val raw_b = expr(s.check_transform->args[0]);
                   raw_b.is_int && raw_b.scalar()) {
          if (opcode == OP_CHECK_LOWER) {
            if (auto lo = int_lo_of(raw_b)) tighten_int_lo(&b->val, *lo);
          } else {
            if (auto hi = int_hi_of(raw_b)) tighten_int_hi(&b->val, *hi);
          }
        }
      }
    }
  }
}

void Lowerer::check_matching_dims(const mir::Stmt& s) {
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
void Lowerer::validate_size(const mir::Stmt& s) {
  if (!mir_common::named_check_args(s, 3)) refuse("malformed FnValidateSize");
  const Val n = expr(s.fn_args[2]);
  if (!n.scalar() || !n.is_int) refuse("FnValidateSize of a non-integer");
  const std::string head =
      "Found negative dimension size in variable declaration; variable=" +
      s.fn_args[0].lit_s + "; dimension size expression=" + s.fn_args[1].lit_s +
      "; expression value=";
  if (n.known) {
    if (n.kv[0] < 0)
      deferred_error(MessageError::InvalidArgument,
                     head + std::to_string((long)n.kv[0]));
    return;
  }
  const ValueId v = materialize(n);
  runtime_if(
      b_.cmp(CmpOp::Lt, v, b_.constant_i32(0)),
      [&] {
        MessageSpec spec;
        spec.chunks = {head, ""};
        spec.error = MessageError::InvalidArgument;
        MessageShape shape;
        shape.integer = true;
        spec.shapes = {shape};
        b_.message(OpKind::Reject, spec, {v});
      },
      [] {});
}

void Lowerer::validate_size_positive(const mir::Stmt& s) {
  if (!mir_common::named_check_args(s, 3))
    refuse("malformed FnValidateSizePositive");
  const Val n = expr(s.fn_args[2]);
  if (!n.scalar() || !n.is_int)
    refuse("FnValidateSizePositive of a non-integer");
  const std::string head =
      "Found dimension size less than one in constrained type declaration "
      "(simplex, sum_to_zero_vector, etc.); variable=" +
      s.fn_args[0].lit_s + "; dimension size expression=" + s.fn_args[1].lit_s +
      "; expression value=";
  if (n.known) {
    if (n.kv[0] < 1)
      deferred_error(MessageError::InvalidArgument,
                     head + std::to_string((long)n.kv[0]));
    return;
  }
  const ValueId v = materialize(n);
  runtime_if(
      b_.cmp(CmpOp::Lt, v, b_.constant_i32(1)),
      [&] {
        MessageSpec spec;
        spec.chunks = {head, ""};
        spec.error = MessageError::InvalidArgument;
        MessageShape shape;
        shape.integer = true;
        spec.shapes = {shape};
        b_.message(OpKind::Reject, spec, {v});
      },
      [] {});
}

void Lowerer::validate_size_unit_vector(const mir::Stmt& s) {
  if (!mir_common::named_check_args(s, 3))
    refuse("malformed FnValidateSizeUnitVector");
  const Val n = expr(s.fn_args[2]);
  if (!n.scalar() || !n.is_int)
    refuse("FnValidateSizeUnitVector of a non-integer");
  const std::string eq1 =
      "Found dimension size one in unit vector declaration. "
      "One-dimensional unit vector is discrete "
      "but the target distribution must be continuous. "
      "variable=" +
      s.fn_args[0].lit_s + "; dimension size expression=" + s.fn_args[1].lit_s;
  const std::string lt1_head =
      "Found dimension size less than one in unit vector declaration; "
      "variable=" +
      s.fn_args[0].lit_s + "; dimension size expression=" + s.fn_args[1].lit_s +
      "; expression value=";
  if (n.known) {
    if (n.kv[0] == 1)
      deferred_error(MessageError::InvalidArgument, eq1);
    else if (n.kv[0] < 1)
      deferred_error(MessageError::InvalidArgument,
                     lt1_head + std::to_string((long)n.kv[0]));
    return;
  }
  const ValueId v = materialize(n);
  runtime_if(
      b_.cmp(CmpOp::Le, v, b_.constant_i32(1)),
      [&] {
        runtime_if(
            b_.cmp(CmpOp::Eq, v, b_.constant_i32(1)),
            [&] {
              MessageSpec spec;
              spec.chunks = {eq1};
              spec.error = MessageError::InvalidArgument;
              b_.message(OpKind::Reject, spec, {});
            },
            [&] {
              MessageSpec spec;
              spec.chunks = {lt1_head, ""};
              spec.error = MessageError::InvalidArgument;
              MessageShape shape;
              shape.integer = true;
              spec.shapes = {shape};
              b_.message(OpKind::Reject, spec, {v});
            });
      },
      [] {});
}

void Lowerer::check_greater_or_equal(const mir::Stmt& s) {
  if (!mir_common::named_check_args(s, 4))
    refuse("malformed check_greater_or_equal");
  const Val y = expr(s.fn_args[2]);
  const Val low = expr(s.fn_args[3]);
  if (!y.scalar() || !y.is_int || !low.scalar() || !low.is_int)
    refuse("check_greater_or_equal of a non-integer");
  const std::string prefix =
      s.fn_args[0].lit_s + ": " + s.fn_args[1].lit_s + " is ";
  const std::string mid = ", but must be greater than or equal to ";
  if (y.known && low.known) {
    if (!(y.kv[0] >= low.kv[0]))
      deferred_error(MessageError::Domain,
                     prefix + std::to_string((long)y.kv[0]) + mid +
                         std::to_string((long)low.kv[0]));
    return;
  }
  const ValueId yv = materialize(y);
  const ValueId lv = materialize(low);
  runtime_if(
      b_.cmp(CmpOp::Lt, yv, lv),
      [&] {
        MessageSpec spec;
        spec.chunks = {prefix, mid, ""};
        spec.error = MessageError::Domain;
        MessageShape shape;
        shape.integer = true;
        spec.shapes = {shape, shape};
        b_.message(OpKind::Reject, spec, {yv, lv});
      },
      [] {});
}

void Lowerer::deferred_error(MessageError error, const std::string& text) {
  MessageSpec spec;
  spec.chunks = {text};
  spec.error = error;
  b_.message(OpKind::Reject, spec, {});
  ++rejects_;
  reject_region_ = b_.current_region();
  last_deferred_ = text;
}

void Lowerer::message(const mir::Stmt& s, MessageAction action) {
  if (action == MessageAction::Print && opts.suppress_print) return;
  std::vector<ValueId> values;
  std::vector<MessageShape> shapes;
  MessageSpec spec = lower_message_arguments(
      s.fn_args, s.print_layout, [&](const mir::Expr& message_argument) {
        // A stdlib message prints fixed6(x) as std::to_string(x).
        const bool fixed6 =
            stdlib_depth_ > 0 && mir_common::fixed6_argument(message_argument);
        const mir::Expr& argument =
            fixed6 ? message_argument.args[0] : message_argument;
        const Val v = fixed6 ? to_real(expr(argument)) : expr(argument);
        values.push_back(materialize(v));
        MessageShape shape;
        shape.fixed6 = fixed6;
        shape.integer = message_integer(argument);
        if (v.kind == ViewKind::Array) {
          shape.dims = v.dims;
          shape.matrix_leaf = v.leaf == ViewKind::Matrix;
        } else if (v.kind == ViewKind::Matrix) {
          shape.dims = {v.rows, v.cols};
          shape.matrix_leaf = true;
        } else if (!v.scalar()) {
          shape.dims = {v.len};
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
Val known_int_array(const std::vector<long>& values,
                    std::vector<int64_t> dims) {
  if (dims.empty()) dims = {(int64_t)values.size()};
  std::vector<int> narrow;
  narrow.reserve(values.size());
  for (long x : values) {
    if (x < INT_MIN || x > INT_MAX) refuse("integer array value out of range");
    narrow.push_back((int)x);
  }
  Val r;
  r.kind = ViewKind::Array;
  r.dims = dims;
  r.len = (int64_t)values.size();
  r.is_int = true;
  r.known = true;
  r.kv = serialized_to_graph(narrow, dims);
  return r;
}
}  // namespace

Val Lowerer::expr(const mir::Expr& e) {
  if (e.unsized.leaf == mir::UnsizedLeaf::Complex)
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
    case mir::Expr::LitInt:
      if (e.lit_i < INT_MIN || e.lit_i > INT_MAX)
        refuse("integer literal out of range");
      r = known_scalar((double)e.lit_i, true);
      break;
    case mir::Expr::LitReal:
      r = known_scalar(e.lit, false);
      break;
    case mir::Expr::Var:
      r = var(e);
      break;
    case mir::Expr::FunApp:
      r = call(e);
      break;
    case mir::Expr::Indexed:
      r = indexed(e);
      break;
    case mir::Expr::TernaryIf: {
      if (e.args.size() != 3) refuse("malformed conditional expression");
      const bool real = e.unsized.leaf != mir::UnsizedLeaf::Int;
      const auto arm = [&](const mir::Expr& x) {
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
      const auto counted_arm = [&](const mir::Expr& x) {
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
      if (!real && r.scalar() && r.is_int) r = union_int_bounds(r, arm1, arm2);
      if (bounded && !r.known && r.scalar() && r.is_int &&
          values.size() <= kMaxIntDomain)
        set_value_set(r.v.v, std::move(values));
      break;
    }
    case mir::Expr::EAnd:
    case mir::Expr::EOr: {
      if (e.args.size() != 2) refuse("malformed logical expression");
      const bool is_and = e.kind == mir::Expr::EAnd;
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
        r.v = b_.cast(CastOp::ToI32,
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
      refuse("expression " + e.raw);
  }
  // An integer that takes one value wherever it is read is that value; the
  // ops that compute it, and their index checks, stay.
  if (!r.known && r.is_int && r.scalar()) {
    if (r.v.valid() && r.v.v < value_sets_.size() && value_sets_[r.v.v] &&
        value_sets_[r.v.v]->size() == 1)
      r = known_scalar((double)*value_sets_[r.v.v]->begin(), true);
  }
  if (r.is_int && e.unsized.leaf != mir::UnsizedLeaf::Int &&
      e.unsized.leaf != mir::UnsizedLeaf::Unknown)
    r = to_real(r);
  return r;
}

Val Lowerer::var(const mir::Expr& e) {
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
    if (frames_.size() == 1 && !b->val.known && b->val.v.valid() &&
        has_data_name(b->val.v.v) && e.data_only &&
        e.unsized.leaf == mir::UnsizedLeaf::Int && e.unsized.depth > 0 &&
        opts.extern_ints) {
      std::vector<long> values;
      std::vector<int64_t> dims;
      if (opts.extern_ints(e, &values, &dims))
        return known_int_array(values, dims);
    }
    return b->val;
  }
  if (frames_.size() == 1) {
    if (e.data_only && e.unsized.leaf == mir::UnsizedLeaf::Int) {
      if (e.unsized.depth == 0 && opts.extern_int) {
        long v;
        if (opts.extern_int(e, &v)) return known_scalar((double)v, true);
      }
      if (e.unsized.depth > 0 && opts.extern_ints) {
        std::vector<long> values;
        std::vector<int64_t> dims;
        if (opts.extern_ints(e, &values, &dims))
          return known_int_array(values, dims);
      }
    }
    // A data-only real scalar that the host can evaluate folds, so that a
    // branch on it compiles only the arm it takes.
    if (e.data_only && mir::is_unsized(e, mir::UnsizedLeaf::Real) &&
        opts.extern_real) {
      double value = 0;
      if (opts.extern_real(e, &value)) {
        bind_outer(e.name, known_scalar(value, false), false);
        return scopes_.front()[e.name].val;
      }
    }
    if (Binding* b = extern_binding(e.name)) return b->val;
  }
  refuse("unknown name " + e.name);
}

namespace {
// A short rendering of an expression for refusal messages.
std::string brief(const mir::Expr& e, int depth = 0) {
  if (depth == 0) return ": " + brief(e, 1);
  switch (e.kind) {
    case mir::Expr::Var:
      return e.name;
    case mir::Expr::LitInt:
      return std::to_string(e.lit_i);
    case mir::Expr::LitReal:
      return std::to_string(e.lit);
    default:
      break;
  }
  if (depth > 4) return "..";
  std::string out =
      e.kind == mir::Expr::FunApp ? e.name : "#" + std::to_string((int)e.kind);
  out += "(";
  for (size_t k = 0; k < e.args.size(); ++k)
    out += (k ? ", " : "") + brief(e.args[k], depth + 1);
  return out + ")";
}
}  // namespace

void Lowerer::refuse_unknown_int(std::string why) {
  const mir::Stmt* version = nullptr;
  if (roll_first_ && version_stmts_)
    for (size_t k = stmt_stack_.size(); !version && k-- > 0;) {
      if (!stmt_stack_[k].stable) continue;
      const mir::Stmt* s = stmt_stack_[k].stmt;
      if (!version_stmts_->count(s) && stmt_choice(*s)) version = s;
    }
  refuse(std::move(why), version);
}

bool Lowerer::version_stmt(const mir::Stmt& s) {
  const mir::Expr* choice = stmt_choice(s);
  if (!choice) return false;
  const Val c = expr(choice->args[0]);
  if (!c.scalar()) refuse("a condition must be a scalar");
  if (c.known) return false;
  if (extent_versions_ * 2 > kMaxExtentVersions)
    refuse_unknown_int("too many versions of a statement");
  const mir::Expr cond = choice->args[0];
  mir::Stmt& then_copy = versioned_stmts_.emplace_back(s);
  mir::Stmt& else_copy = versioned_stmts_.emplace_back(s);
  for (mir::Expr* e : own_exprs(then_copy)) take_arm(e, cond, true);
  for (mir::Expr* e : own_exprs(else_copy)) take_arm(e, cond, false);
  map_origin(then_copy, s);
  map_origin(else_copy, s);
  const size_t saved = extent_versions_;
  extent_versions_ *= 2;
  runtime_if(as_i1(c), [&] { stmt(then_copy); }, [&] { stmt(else_copy); });
  extent_versions_ = saved;
  return true;
}

bool Lowerer::affine_int(const mir::Expr& e, Affine* out) {
  const auto add = [](Affine* into, const Affine& a, long sign) {
    into->c += sign * a.c;
    for (const auto& t : a.terms) {
      long& k = into->terms[t.first];
      k += sign * t.second;
      if (k == 0) into->terms.erase(t.first);
    }
  };
  if (e.unsized.leaf != mir::UnsizedLeaf::Int || e.unsized.depth != 0)
    return false;
  switch (e.kind) {
    case mir::Expr::LitInt:
      out->c = e.lit_i;
      return true;
    case mir::Expr::Var: {
      const Val v = expr(e);
      if (!v.is_int || !v.scalar()) return false;
      if (v.known) {
        out->c = (long)v.kv[0];
      } else {
        out->terms[v.v.v] = 1;
      }
      return true;
    }
    case mir::Expr::FunApp:
      break;
    default:
      return false;
  }
  if (e.fn_lib != mir::Expr::Lib::StanLib) return false;
  if ((e.name == "PMinus__" || e.name == "PPlus__") && e.args.size() == 1) {
    Affine a;
    if (!affine_int(e.args[0], &a)) return false;
    add(out, a, e.name == "PMinus__" ? -1 : 1);
    return true;
  }
  if (e.args.size() != 2) return false;
  Affine a, b;
  if (!affine_int(e.args[0], &a) || !affine_int(e.args[1], &b)) return false;
  if (e.name == "Plus__" || e.name == "Minus__") {
    add(out, a, 1);
    add(out, b, e.name == "Plus__" ? 1 : -1);
    return true;
  }
  if (e.name == "Times__" && (a.terms.empty() || b.terms.empty())) {
    const Affine& x = a.terms.empty() ? b : a;
    const long k = a.terms.empty() ? a.c : b.c;
    out->c = x.c * k;
    for (const auto& t : x.terms)
      if (t.second * k != 0) out->terms[t.first] = t.second * k;
    return true;
  }
  return false;
}

bool Lowerer::affine_int_pure(const mir::Expr& e, Affine* out) {
  const auto add_checked = [](Affine* into, const Affine& a, long sign) {
    if (sign < 0 && a.c == std::numeric_limits<long>::min()) return false;
    const long sc = sign * a.c;
    if ((sc > 0 && into->c > std::numeric_limits<long>::max() - sc) ||
        (sc < 0 && into->c < std::numeric_limits<long>::min() - sc))
      return false;
    into->c += sc;
    for (const auto& t : a.terms) {
      if (sign < 0 && t.second == std::numeric_limits<long>::min())
        return false;
      const long st = sign * t.second;
      long& k = into->terms[t.first];
      if ((st > 0 && k > std::numeric_limits<long>::max() - st) ||
          (st < 0 && k < std::numeric_limits<long>::min() - st))
        return false;
      k += st;
      if (k == 0) into->terms.erase(t.first);
    }
    return true;
  };
  if (e.unsized.leaf != mir::UnsizedLeaf::Int || e.unsized.depth != 0)
    return false;
  switch (e.kind) {
    case mir::Expr::LitInt:
      out->c = e.lit_i;
      out->terms.clear();
      return true;
    case mir::Expr::Var: {
      const Binding* b = lookup(e.name);
      if (!b || !b->val.is_int || !b->val.scalar()) return false;
      out->terms.clear();
      if (b->val.known) {
        out->c = (long)b->val.kv[0];
      } else {
        out->c = 0;
        out->terms[b->val.v.v] = 1;
      }
      return true;
    }
    case mir::Expr::FunApp:
      break;
    default:
      return false;
  }
  if (e.fn_lib != mir::Expr::Lib::StanLib) return false;
  if ((e.name == "PMinus__" || e.name == "PPlus__") && e.args.size() == 1) {
    Affine a;
    if (!affine_int_pure(e.args[0], &a)) return false;
    out->c = 0;
    out->terms.clear();
    return add_checked(out, a, e.name == "PMinus__" ? -1 : 1);
  }
  if (e.args.size() != 2) return false;
  Affine a, b;
  if (!affine_int_pure(e.args[0], &a) || !affine_int_pure(e.args[1], &b))
    return false;
  if (e.name == "Plus__" || e.name == "Minus__") {
    *out = std::move(a);
    return add_checked(out, b, e.name == "Plus__" ? 1 : -1);
  }
  if (e.name == "Times__" && (a.terms.empty() || b.terms.empty())) {
    const Affine& x = a.terms.empty() ? b : a;
    const long k = a.terms.empty() ? a.c : b.c;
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
    return true;
  }
  return false;
}

bool Lowerer::int32_range_pure(const mir::Expr& e, int64_t* lo_out,
                               int64_t* hi_out) {
  constexpr int64_t kI32Min = std::numeric_limits<int32_t>::min();
  constexpr int64_t kI32Max = std::numeric_limits<int32_t>::max();
  auto in_i32 = [&](int64_t v) { return v >= kI32Min && v <= kI32Max; };
  if (e.unsized.leaf != mir::UnsizedLeaf::Int || e.unsized.depth != 0)
    return false;
  switch (e.kind) {
    case mir::Expr::LitInt:
      if (!in_i32(e.lit_i)) return false;
      *lo_out = *hi_out = e.lit_i;
      return true;
    case mir::Expr::Var: {
      const Binding* b = lookup(e.name);
      if (!b || !b->val.is_int || !b->val.scalar()) return false;
      if (b->val.known) {
        const double kv = b->val.kv[0];
        if (!std::isfinite(kv) || kv < (double)kI32Min || kv > (double)kI32Max)
          return false;
        *lo_out = *hi_out = (int64_t)kv;
        return true;
      }
      if (!b->val.has_int_range()) return false;
      const int64_t lo = b->val.int_lo(), hi = b->val.int_hi();
      if (!in_i32(lo) || !in_i32(hi) || lo > hi) return false;
      *lo_out = lo;
      *hi_out = hi;
      return true;
    }
    case mir::Expr::FunApp:
      break;
    default:
      return false;
  }
  if (e.fn_lib != mir::Expr::Lib::StanLib) return false;
  if ((e.name == "PMinus__" || e.name == "PPlus__") && e.args.size() == 1) {
    int64_t lo = 0, hi = 0;
    if (!int32_range_pure(e.args[0], &lo, &hi)) return false;
    const int64_t rlo = e.name == "PMinus__" ? -hi : lo;
    const int64_t rhi = e.name == "PMinus__" ? -lo : hi;
    if (!in_i32(rlo) || !in_i32(rhi)) return false;
    *lo_out = rlo;
    *hi_out = rhi;
    return true;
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
  if (!in_i32(rlo) || !in_i32(rhi)) return false;
  *lo_out = rlo;
  *hi_out = rhi;
  return true;
}

bool Lowerer::is_fixed_width_affine_bounds_pure(const mir::Expr& lo_e,
                                                const mir::Expr& hi_e,
                                                int64_t len) {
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

bool Lowerer::is_fixed_width_affine_slice_pure(const mir::Expr& slice_e) {
  if (slice_e.kind != mir::Expr::Indexed || slice_e.args.size() != 2 ||
      slice_e.args[1].kind != mir::Expr::IndexBetween ||
      slice_e.args[1].args.size() != 2 ||
      slice_e.args[0].kind != mir::Expr::Var)
    return false;
  const Binding* b = lookup(slice_e.args[0].name);
  if (!b || b->val.scalar() || b->val.is_bounded()) return false;
  const Val& v = b->val;
  const bool is_1d = v.kind == ViewKind::Vector ||
                     v.kind == ViewKind::RowVector ||
                     (v.kind == ViewKind::Array && v.array_depth() == 1);
  if (!is_1d) return false;
  return is_fixed_width_affine_bounds_pure(slice_e.args[1].args[0],
                                           slice_e.args[1].args[1], v.len);
}

std::optional<long> Lowerer::eval_concrete_int(
    const mir::Expr& e, bool had_prior_effect, bool* ev_used_rng,
    std::optional<std::pair<MessageError, std::string>>* deferred_err) {
  const bool effectful = expr_has_observable_effects(e, opts.funs);
  if (effectful) {
    // Only evaluate an effectful extent expression inside prepare_data once
    // preceding statements have flushed (the single-statement fold_reals retry
    // at top level with no earlier unexecuted effects), memoized across
    // lowering restarts so side effects never repeat.
    if (!in_prepare_data_ || !opts.fold_reals ||
        b_.current_region() != m_.functions[fn_].body || had_prior_effect)
      return std::nullopt;
    if (int_memo_ && int_memo_cursor_ < int_memo_->size())
      return (*int_memo_)[int_memo_cursor_++];
  }
  EvalExprOptions ev_opts;
  ev_opts.funs = opts.funs;
  ev_opts.suppress_print = opts.suppress_print;
  ev_opts.fold_reals = true;
  ev_opts.propto = frames_.back().propto;
  ev_opts.refuse_propto = true;
  ev_opts.allow_rng = effectful && in_prepare_data_ && opts.allow_rng &&
                      prepare_rng_ != nullptr;
  ev_opts.rng = ev_opts.allow_rng ? prepare_rng_ : nullptr;
  ev_opts.higher_order = opts.higher_order;
  ev_opts.bind_data = [&](const std::string& name, OuterValue* ov,
                          std::vector<double>* values) -> bool {
    if (const Binding* b = find_local(name)) {
      const Val v = chunk_view(b->val);
      if (!v.known && (v.scalar() || v.len != 0)) return false;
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
      return std::nullopt;
    const long out = static_cast<long>(ev.values[0]);
    if (effectful && int_memo_) {
      int_memo_->push_back(out);
      ++int_memo_cursor_;
    }
    return out;
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const std::domain_error& err) {
    if (!effectful && in_prepare_data_ && !opts.fold_reals && had_prior_effect)
      return std::nullopt;
    if (!effectful && deferred_err) {
      deferred_err->emplace(message_error_of(err), err.what());
      return 0;
    }
    throw;
  } catch (const std::invalid_argument& err) {
    if (!effectful && in_prepare_data_ && !opts.fold_reals && had_prior_effect)
      return std::nullopt;
    if (!effectful && deferred_err) {
      deferred_err->emplace(message_error_of(err), err.what());
      return 0;
    }
    throw;
  } catch (const std::out_of_range& err) {
    if (!effectful && in_prepare_data_ && !opts.fold_reals && had_prior_effect)
      return std::nullopt;
    if (!effectful && deferred_err) {
      deferred_err->emplace(message_error_of(err), err.what());
      return 0;
    }
    throw;
  }
}

Val Lowerer::eval_extent_int(const mir::Expr& e) {
  if (e.kind == mir::Expr::LitInt) return known_scalar((double)e.lit_i, true);
  const bool had_prior_effect = used_rng_ || has_observable_ir_effect(m_);
  const bool may_fallback =
      e.kind != mir::Expr::Var && (opts.fold_reals || in_prepare_data_ ||
                                   fallback_int_ != nullptr || e.data_only);
  struct SnapshotGuard {
    Lowerer& L;
    std::optional<LoopSnapshot> at;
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
    std::optional<std::pair<MessageError, std::string>> deferred_err;
    if (std::optional<long> out = eval_concrete_int(
            e, had_prior_effect, &ev_used_rng, &deferred_err)) {
      const size_t saved_int_cursor = int_memo_cursor_;
      if (snap.at) restore_snapshot(*snap.at);
      int_memo_cursor_ = saved_int_cursor;
      if (ev_used_rng) used_rng_ = true;
      if (deferred_err)
        deferred_error(deferred_err->first, deferred_err->second);
      return known_scalar((double)*out, true);
    }
    if (fallback_int_ && frames_.size() == 1 &&
        b_.current_region() == m_.functions[fn_].body &&
        !expr_has_observable_effects(e, opts.funs)) {
      mir::Expr literal = e;
      long out = 0;
      if (literalize_locals(&literal) && fallback_int_(literal, &out)) {
        if (snap.at) restore_snapshot(*snap.at);
        return known_scalar((double)out, true);
      }
    }
  }
  return v;
}

long Lowerer::int_of(const mir::Expr& e) {
  const Val v = eval_extent_int(e);
  if (v.known && v.is_int && v.scalar()) return (long)v.kv[0];
  refuse_unknown_int(
      "an extent or index is not an integer known at compile time" + brief(e));
}

bool Lowerer::try_int(const mir::Expr& e, long* out) {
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

Val Lowerer::indexed(const mir::Expr& e) {
  if (e.args.empty()) refuse("malformed index expression");
  // x[i][j] where x[i] takes array axes with single indices reads what
  // x[i, j] reads, checking the same indices in the same order with the
  // same messages (each label depends only on the axis it checks): one
  // element, not a copy of the row x[i] whose backward scatters its unread
  // cells' zero adjoints back into x.
  const mir::Expr& inner = e.args[0];
  if (inner.kind == mir::Expr::Indexed && !inner.args.empty() &&
      inner.args.size() - 1 <= (size_t)inner.args[0].unsized.depth &&
      std::all_of(inner.args.begin() + 1, inner.args.end(),
                  [](const mir::Expr& ix) {
                    return ix.kind == mir::Expr::IndexSingle;
                  })) {
    mir::Expr merged = inner;
    merged.args.insert(merged.args.end(), e.args.begin() + 1, e.args.end());
    merged.unsized = e.unsized;
    merged.data_only = e.data_only;
    return indexed(merged);
  }
  const mir::Expr& base_e = e.args[0];
  // The host evaluates the read only once the region has resolved its
  // indices: an index that reads a local the region assigns (a loop
  // counter) does not have the host's value.
  mir::Expr resolved;
  if (frames_.size() == 1 && e.data_only &&
      e.unsized.leaf == mir::UnsizedLeaf::Int &&
      base_e.kind == mir::Expr::Var && !find_local(base_e.name) &&
      (resolved = e, literalize_locals(&resolved))) {
    if (e.unsized.depth == 0 && opts.extern_int) {
      long v;
      if (opts.extern_int(resolved, &v)) return known_scalar((double)v, true);
    }
    if (e.unsized.depth > 0 && opts.extern_ints) {
      std::vector<long> values;
      std::vector<int64_t> dims;
      if (opts.extern_ints(resolved, &values, &dims))
        return known_int_array(values, dims);
    }
  }
  const Val base = expr(base_e);
  const std::vector<mir::Expr> idx(e.args.begin() + 1, e.args.end());
  if (std::optional<Val> bv = try_bounded_indexed(base, idx)) return *bv;
  const Selection sel = select(base, idx, false);
  Val r = gather(base, sel);
  if (!r.known && r.is_int && r.scalar() && base.known && base.is_int &&
      base.kind == ViewKind::Array && base.leaf == ViewKind::Flat &&
      sel.single_index.size() == array_dims(base).size())
    int_read_domain(base, sel.single_index, r);
  return r;
}

void Lowerer::int_read_domain(const Val& base, const std::vector<Val>& index,
                              const Val& read) {
  const std::vector<int64_t> dims = array_dims(base);
  std::vector<std::vector<int64_t>> axes(dims.size());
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
  std::vector<size_t> at(dims.size(), 0);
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
std::string Lowerer::slice_assign_message(const std::string& name,
                                          const Val& base,
                                          const std::vector<mir::Expr>& idx,
                                          const Selection& sel,
                                          const Val& rhs) {
  const int64_t cells = (int64_t)sel.offsets.size();
  const mir::Expr::Kind first = idx.at(0).kind;
  const bool between = first == mir::Expr::IndexBetween;
  const bool upfrom = first == mir::Expr::IndexUpfrom;
  if (base.kind == ViewKind::Array) {
    const int64_t want =
        sel.shape.kind == ViewKind::Array ? array_dims(sel.shape).at(0) : cells;
    const int64_t got =
        rhs.kind == ViewKind::Array ? array_dims(rhs).at(0) : rhs.len;
    if (first != mir::Expr::IndexSingle && want != got)
      return selected_assign_size_message(name, between, upfrom, true, want,
                                          got);
    return "array assignment width mismatch for " + name + ": " +
           std::to_string(cells) + " selected, " + std::to_string(rhs.len) +
           " assigned";
  }
  if (base.kind == ViewKind::Matrix) {
    // stan::model::assign of one column hands the selected rows to the
    // vector overload for the row index; one row checks the columns itself.
    const auto kind = [&](size_t k) {
      return k < idx.size() ? idx[k].kind : mir::Expr::IndexAll;
    };
    const mir::Expr::Kind row = kind(0), column = kind(1);
    if (column == mir::Expr::IndexSingle && row == mir::Expr::IndexAll)
      return "vector[omni] assign: assigning variable " + name + " (" +
             std::to_string(cells) + ") and right hand side (" +
             std::to_string(rhs.len) + ") must match in size";
    if (column == mir::Expr::IndexSingle &&
        (row == mir::Expr::IndexMulti || between || upfrom))
      return selected_assign_size_message(name, between, upfrom, false, cells,
                                          rhs.len);
    if (row == mir::Expr::IndexSingle && column == mir::Expr::IndexAll)
      return "matrix[uni] assign columns: assigning variable " + name + " (" +
             std::to_string(cells) + ") and right hand side size (" +
             std::to_string(rhs.len) + ") must match in size";
    if (row == mir::Expr::IndexSingle && column == mir::Expr::IndexMulti)
      return "matrix[uni, multi] assign: assigning variable " + name + " (" +
             std::to_string(cells) + ") and right hand side (" +
             std::to_string(rhs.len) + ") must match in size";
    return "matrix assignment width mismatch for " + name + ": " +
           std::to_string(cells) + " selected, " + std::to_string(rhs.len) +
           " assigned";
  }
  return selected_assign_size_message(name, between, upfrom, false, cells,
                                      rhs.len);
}

Lowerer::Selection Lowerer::select(const Val& base,
                                   const std::vector<mir::Expr>& idx,
                                   bool assign, const std::string* assign_name,
                                   const Val* assign_rhs) {
  std::vector<int64_t> ext;
  size_t depth = 0;
  ViewKind leaf = ViewKind::Flat;
  if (base.kind == ViewKind::Array) {
    ext = base.dims;
    leaf = base.leaf;
    depth = ext.size() - leaf_rank(leaf);
  } else if (base.kind == ViewKind::Matrix) {
    ext = {base.rows, base.cols};
    leaf = ViewKind::Matrix;
  } else if (base.kind == ViewKind::Vector ||
             base.kind == ViewKind::RowVector) {
    ext = {base.len};
    leaf = base.kind;
  } else {
    refuse("indexing a scalar");
  }
  if (idx.size() > ext.size()) refuse("too many indexes");
  const size_t n_axes = ext.size();
  std::vector<int64_t> stride(n_axes, 1);
  int64_t leaf_size = 1;
  for (size_t a = depth; a < n_axes; ++a) leaf_size *= ext[a];
  int64_t st = leaf_size;
  for (size_t a = depth; a-- > 0;) {
    stride[a] = st;
    st *= ext[a];
  }
  if (leaf == ViewKind::Matrix) stride[depth + 1] = ext[depth];

  Selection sel;
  std::vector<std::vector<int64_t>> pos(n_axes);
  // The axes of multi-indexes with runtime values: pos lists positions in
  // dyn_values[dyn_slot[axis]] there, not cells.
  std::vector<int> dyn_slot(n_axes, -1);
  std::vector<ValueId> dyn_values;
  std::vector<bool> collapse(n_axes, false);
  const auto add_shift = [&](ValueId term) {
    sel.shift =
        sel.shift.valid() ? b_.binary(BinaryOp::IAdd, sel.shift, term) : term;
  };
  // Stan Math's name for a single or multi index into axis k
  // (stan/model/indexing/rvalue.hpp and assign.hpp). Empty where its message
  // is not reproduced.
  const auto label = [&](size_t k, bool multi) -> std::string {
    if (k < depth) {
      if (multi)
        return assign ? "array[multi, ...] assign" : "array[..., ...] index";
      return assign ? "array[uni,...] assign" : "array[uni, ...] index";
    }
    if (leaf == ViewKind::Vector || leaf == ViewKind::RowVector) {
      if (multi) return assign ? "" : "vector[multi] indexing";
      return assign ? "vector[uni] assign" : "vector[uni] indexing";
    }
    // The other axis's index decides a matrix's label.
    const auto kind_of = [&](size_t a) {
      return a < idx.size() ? idx[a].kind : mir::Expr::IndexAll;
    };
    if (leaf == ViewKind::Matrix && assign && !multi) {
      if (k == depth) {
        const auto column = kind_of(depth + 1);
        if (column == mir::Expr::IndexAll) return "matrix[uni] assign row";
        if (column == mir::Expr::IndexSingle)
          return "matrix[uni,uni] assign row";
        if (column == mir::Expr::IndexMulti)
          return "matrix[uni, multi] assign row";
        return "";
      }
      if (kind_of(depth) == mir::Expr::IndexSingle)
        return "matrix[uni,uni] assign column";
      return "matrix[..., uni] assign column";
    }
    if (leaf == ViewKind::Matrix && !assign && !multi) {
      if (k == depth) {
        const auto column = kind_of(depth + 1);
        if (column == mir::Expr::IndexAll) return "matrix[uni] indexing";
        if (column == mir::Expr::IndexSingle)
          return "matrix[uni,uni] row indexing";
        return "";
      }
      const auto row = kind_of(depth);
      if (row == mir::Expr::IndexSingle)
        return "matrix[uni,uni] column indexing";
      if (row != mir::Expr::IndexMulti)
        return "matrix[..., uni] column indexing";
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
  for (size_t k = 0; k < n_axes; ++k) {
    if (k >= idx.size() || idx[k].kind == mir::Expr::IndexAll) {
      for (int64_t p = 0; p < ext[k]; ++p) pos[k].push_back(p);
      continue;
    }
    const mir::Expr& ix = idx[k];
    switch (ix.kind) {
      case mir::Expr::IndexSingle: {
        if (ix.args.size() != 1) refuse("malformed index");
        const Val iv = expr(ix.args[0]);
        if (!iv.scalar() || !iv.is_int) refuse("an index must be an int");
        collapse[k] = true;
        if (sel.single_index.size() == k) sel.single_index.push_back(iv);
        if (iv.known) {
          pos[k] = {known_position((long)iv.kv[0], ext[k], k, false)};
          break;
        }
        const ValueId checked = b_.check_index(iv.v, ext[k], label(k, false));
        ValueId term = b_.binary(BinaryOp::ISub, checked, b_.constant_i32(1));
        if (stride[k] != 1)
          term = b_.binary(BinaryOp::IMul, term,
                           b_.constant_i32((int32_t)stride[k]));
        add_shift(term);
        pos[k] = {0};
        break;
      }
      case mir::Expr::IndexUpfrom:
      case mir::Expr::IndexBetween: {
        const bool upfrom = ix.kind == mir::Expr::IndexUpfrom;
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
            b_.if_else(
                b_.cmp(CmpOp::Ge, hi_id, lo_id),
                [&] {
                  const ValueId lo_c = b_.check_index(
                      lo_id, ext[k],
                      range_selector_label(site, false, false, assign));
                  (void)b_.check_index(
                      hi_id, ext[k],
                      range_selector_label(
                          site, false, site != SelectorSite::Array, assign));
                  return std::vector<ValueId>{lo_c};
                },
                [&] { return std::vector<ValueId>{lo_id}; });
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
                  c == 0 ? lo_v.v
                         : b_.binary(BinaryOp::IAdd, checked_lo,
                                     b_.constant_i32((int32_t)c)),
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
          ValueId term =
              b_.binary(BinaryOp::ISub, checked_lo, b_.constant_i32(1));
          if (stride[k] != 1)
            term = b_.binary(BinaryOp::IMul, term,
                             b_.constant_i32((int32_t)stride[k]));
          add_shift(term);
          for (int64_t c = 0; c < count; ++c) pos[k].push_back(c);
          break;
        }
        const RangeSelection rs = resolve_range_selector(
            site, ext[k], lo,
            upfrom ? std::optional<int64_t>() : std::optional<int64_t>(hi));
        // For leading array assignment, Stan Math checks the outer size match
        // before checking element/range bounds.
        if (assign && k == 0 && k < depth && assign_name && assign_rhs &&
            !assign_rhs->scalar()) {
          const int64_t given = assign_rhs->kind == ViewKind::Array
                                    ? array_dims(*assign_rhs).at(0)
                                    : assign_rhs->len;
          if (rs.count != given) {
            deferred_error(
                MessageError::InvalidArgument,
                selected_assign_size_message(*assign_name, !upfrom, upfrom,
                                             true, rs.count, given));
            sel.size_rejected = true;
            return sel;
          }
        }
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
      case mir::Expr::IndexMulti: {
        if (ix.args.size() != 1) refuse("malformed multi-index");
        const Val iv = expr(ix.args[0]);
        if (!iv.is_int) refuse("a multi-index of reals");
        if (assign && k == 0 && k < depth && assign_name && assign_rhs &&
            !assign_rhs->scalar()) {
          const int64_t given = assign_rhs->kind == ViewKind::Array
                                    ? array_dims(*assign_rhs).at(0)
                                    : assign_rhs->len;
          if (iv.len != given) {
            deferred_error(
                MessageError::InvalidArgument,
                selected_assign_size_message(*assign_name, false, false, true,
                                             iv.len, given));
            sel.size_rejected = true;
            return sel;
          }
        }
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
        std::vector<ValueId> checked_elems;
        checked_elems.reserve((size_t)iv.len);
        for (int64_t j = 0; j < iv.len; ++j) {
          checked_elems.push_back(b_.check_index(
              b_.cast(CastOp::ToI32,
                      b_.extract(values, {b_.constant_i32((int32_t)j)})),
              ext[k], label(k, true)));
          pos[k].push_back(j);
        }
        dyn_values.push_back(iv.len > 0 ? b_.concat(checked_elems) : values);
        break;
      }
      default:
        refuse("index kind");
    }
  }
  // Cells in storage order: array axes outer-major, a matrix column-major.
  std::vector<size_t> order;
  for (size_t a = 0; a < depth; ++a) order.push_back(a);
  if (leaf == ViewKind::Matrix) {
    order.push_back(depth + 1);
    order.push_back(depth);
  } else if (leaf_rank(leaf) == 1) {
    order.push_back(depth);
  }
  // Each cell's position in each runtime multi-index.
  std::vector<std::vector<int32_t>> dyn_of_cell(dyn_values.size());
  std::vector<int64_t> at(dyn_values.size(), 0);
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
      t = b_.binary(BinaryOp::Sub, t, b_.constant(1.0));
      if (stride[a] != 1)
        t = b_.binary(BinaryOp::Mul, t, b_.constant((double)stride[a]));
      t = b_.cast(CastOp::ToI32, t);
      sel.cell_shift = sel.cell_shift.valid()
                           ? b_.binary(BinaryOp::IAdd, sel.cell_shift, t)
                           : t;
    }

  Val shape;
  shape.is_int = base.is_int;
  std::vector<int64_t> kept;
  for (size_t a = 0; a < depth; ++a)
    if (!collapse[a]) kept.push_back((int64_t)pos[a].size());
  ViewKind rleaf = ViewKind::Flat;
  std::vector<int64_t> leaf_dims;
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
  shape.len = (int64_t)sel.offsets.size();
  if (!kept.empty()) {
    shape.kind = ViewKind::Array;
    shape.leaf = rleaf;
    shape.dims = kept;
    shape.dims.insert(shape.dims.end(), leaf_dims.begin(), leaf_dims.end());
    if (rleaf == ViewKind::Matrix) {
      shape.rows = rows;
      shape.cols = cols;
    }
  } else {
    shape.kind = rleaf;
    if (rleaf == ViewKind::Matrix) {
      shape.rows = rows;
      shape.cols = cols;
    }
  }
  sel.collapsed = shape.kind == ViewKind::Flat;
  if (sel.collapsed && sel.offsets.size() != 1)
    refuse("internal: scalar index");
  if (sel.collapsed) shape.len = 1;
  sel.shape = shape;
  return sel;
}

ValueId Lowerer::offset_vector(const Selection& sel) {
  std::vector<int32_t> offsets;
  offsets.reserve(sel.offsets.size());
  for (int64_t o : sel.offsets) offsets.push_back((int32_t)o);
  ValueId idx = b_.constant_ivec(offsets);
  if (sel.shift.valid()) idx = b_.binary(BinaryOp::IAdd, idx, sel.shift);
  if (sel.cell_shift.valid())
    idx = b_.binary(BinaryOp::IAdd, idx, sel.cell_shift);
  return idx;
}

ValueId Lowerer::slice_position_shift(const std::string& name,
                                      BuiltinSlice slice, const Val& matrix,
                                      const std::vector<int64_t>& indexes,
                                      const std::vector<Val>& runtime) {
  const int64_t rows = matrix.rows, cols = matrix.cols;
  // check_slice_index of position k plus `extra`, against the extent of
  // its axis, when the position is known only at run time.
  std::vector<ValueId> checked(runtime.size());
  const auto check = [&](size_t k, int64_t extra, const char* suffix) {
    if (!runtime[k].v.valid()) return;
    ValueId at = extra != 0 && checked[k].valid() ? checked[k] : runtime[k].v;
    if (extra != 0)
      at = b_.binary(BinaryOp::IAdd, at, b_.constant_i32((int32_t)extra));
    const ValueId res =
        b_.check_index(at, slice_position_axis(slice, k) == 1 ? rows : cols,
                       index_check_label(name.c_str(), suffix));
    if (extra == 0) checked[k] = res;
  };
  if (slice == BuiltinSlice::Segment) {
    const bool array = matrix.kind == ViewKind::Array;
    const int64_t outer = array ? matrix.dims.front() : matrix.len;
    const int64_t width =
        (array && matrix.len > 0 && outer > 0) ? matrix.len / outer : 1;
    const auto check_seg = [&](ValueId val, const char* arg_name) {
      val = b_.if_else(
          b_.cmp(CmpOp::Le, val, b_.constant_i32(0)),
          [&] {
            MessageSpec spec;
            spec.error = MessageError::Domain;
            spec.chunks = {"segment: " + std::string(arg_name) + " is ",
                           ", but must be greater than 0"};
            MessageShape sh;
            sh.integer = true;
            spec.shapes = {sh};
            b_.message(OpKind::Reject, spec, {val});
            return std::vector<ValueId>{val};
          },
          [&] { return std::vector<ValueId>{val}; })[0];
      return b_.if_else(
          b_.cmp(CmpOp::Gt, val, b_.constant_i32((int32_t)outer)),
          [&] {
            MessageSpec spec;
            spec.error = MessageError::Domain;
            spec.chunks = {
                "segment: " + std::string(arg_name) + " is ",
                ", but must be less than or equal to " + std::to_string(outer)};
            MessageShape sh;
            sh.integer = true;
            spec.shapes = {sh};
            b_.message(OpKind::Reject, spec, {val});
            return std::vector<ValueId>{val};
          },
          [&] { return std::vector<ValueId>{val}; })[0];
    };
    const ValueId from = check_seg(runtime[0].v, array ? "i" : "n");
    if (indexes[1] != 0)
      (void)check_seg(b_.binary(BinaryOp::IAdd, from,
                                b_.constant_i32((int32_t)(indexes[1] - 1))),
                      array ? "i+n-1" : "n");
    ValueId shift = b_.binary(BinaryOp::ISub, from, b_.constant_i32(1));
    if (width != 1)
      shift = b_.binary(BinaryOp::IMul, shift, b_.constant_i32((int32_t)width));
    return shift;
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
      refuse("internal: " + name + " has no runtime position");
  }
  ValueId shift;
  for (size_t k = 0; k < runtime.size(); ++k) {
    if (!runtime[k].v.valid()) continue;
    const ValueId idx_v = checked[k].valid() ? checked[k] : runtime[k].v;
    ValueId term = b_.binary(BinaryOp::ISub, idx_v, b_.constant_i32(1));
    if (slice_position_axis(slice, k) == 2 && rows != 1)
      term = b_.binary(BinaryOp::IMul, term, b_.constant_i32((int32_t)rows));
    shift = shift.valid() ? b_.binary(BinaryOp::IAdd, shift, term) : term;
  }
  return shift;
}

Val Lowerer::gather(const Val& base, const Selection& sel) {
  Val r = sel.shape;
  const bool static_offsets = !sel.shift.valid() && !sel.cell_shift.valid();
  bool in_bounds = true;
  for (int64_t o : sel.offsets)
    if (o < 0 || o >= base.len) in_bounds = false;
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
    ValueId at = b_.constant_i32((int32_t)sel.offsets[0]);
    if (sel.shift.valid()) at = b_.binary(BinaryOp::IAdd, at, sel.shift);
    ValueId v = b_.extract(materialize(base), {at});
    if (base.is_int) v = b_.cast(CastOp::ToI32, v);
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
  bool identity = static_offsets && (int64_t)sel.offsets.size() == base.len;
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
      start = b_.binary(BinaryOp::IAdd,
                        b_.constant_i32((int32_t)sel.offsets[0]), sel.shift);
    r.v = b_.gather_run(materialize(base), start, (int32_t)sel.offsets.size());
    return r;
  }
  r.v = b_.gather(materialize(base), offset_vector(sel));
  return r;
}

// ---------------------------------------------------------------------------
// Calls

bool Lowerer::autodiff(const mir::Expr& e) const {
  if (opts.in_write_array) return false;
  const Frame& f = frames_.back();
  return mir::instantiated_autodiff(e, f.locals, [&](const mir::Expr& v) {
    if (!f.typed) return true;
    const auto it = f.formals.find(v.name);
    return it != f.formals.end() ? it->second : f.locals;
  });
}

bool Lowerer::var_operand(const mir::Expr& e) const {
  return opts.in_write_array ? !e.data_only : autodiff(e);
}

bool Lowerer::any_autodiff(const mir::Expr& call) const {
  for (const mir::Expr& a : call.args)
    if (autodiff(a)) return true;
  return false;
}

// A CallKernel on the graph kernel `opcode`, bound exactly as the graph
// executor binds an op with these slot lengths.
Val Lowerer::kernel(uint16_t opcode, const std::vector<Val>& args, Val out,
                    uint8_t variant, uint8_t adjoint_mask,
                    std::vector<int32_t> idata, const std::string& name,
                    std::shared_ptr<const void> udata) {
  if (args.size() > 6) refuse(name + ": too many kernel arguments");
  const bool integer = out.is_int;
  if (!out.scalar() && out.len == 0) {
    out.known = true;
    out.kv.clear();
    return out;
  }
  std::vector<ValueId> ins;
  std::vector<int64_t> lens;
  for (const Val& a : args) {
    ins.push_back(materialize(a));
    lens.push_back(a.scalar() ? 1 : a.len);
  }
  KernelSite site;
  if (!bind_kernel_site(opcode, variant, lens, out.scalar() ? 1 : out.len,
                        std::move(idata), std::move(udata), &site))
    refuse(name + ": graph kernel is unavailable");
  site.adjoint_mask = adjoint_mask;
  const uint32_t at = b_.add_site(std::move(site));
  const Type t = out.scalar() ? Type::scalar() : Type::vec((int32_t)out.len);
  ValueId y = b_.call_kernel(at, ins, {t})[0];
  if (integer && out.scalar()) y = b_.cast(CastOp::ToI32, y);
  out.v = y;
  out.known = false;
  out.kv.clear();
  return out;
}

Val Lowerer::sub_range(const Val& base, int64_t at, int64_t len, Val shape) {
  shape.len = len;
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
  std::vector<int32_t> idx;
  for (int64_t k = 0; k < len; ++k) idx.push_back((int32_t)(at + k));
  shape.v = b_.gather(materialize(base), b_.constant_ivec(idx));
  return shape;
}

// Serial reduce_sum: one call of the partial sum over the whole slice, with
// bounds 1 and size(slice), as CmdStan's serial path does.
Val Lowerer::reduce_sum(const mir::Expr& e) {
  if (e.args.size() < 3)
    refuse(
        "reduce_sum: expected a partial-sum function, a sliced argument, "
        "and a grainsize");
  if (e.args[0].kind != mir::Expr::Var)
    refuse("reduce_sum: the partial-sum argument is not a function name");
  if (e.unsized.depth != 0 || e.unsized.leaf != mir::UnsizedLeaf::Real)
    refuse("reduce_sum: result is not a real");
  if (!funs_) refuse("reduce_sum without function bodies");
  const auto found = funs_->find(mir::function_key(e.args[0]));
  if (found == funs_->end())
    refuse("reduce_sum: unknown partial-sum function " + e.args[0].name);
  const mir::FunDef& f = *found->second;
  if (f.arg_names.size() != e.args.size())
    refuse("reduce_sum: partial-sum arity does not match the call");

  const Val slice = expr(e.args[1]);
  if (slice.kind != ViewKind::Array || slice.dims.empty())
    refuse("reduce_sum: the sliced argument is not an array");
  const Val grainsize = expr(e.args[2]);
  if (!grainsize.scalar() || !grainsize.is_int)
    refuse("reduce_sum: grainsize is not an integer scalar");
  // The shared arguments are evaluated before the empty-slice return, as
  // in C++.
  std::vector<Val> args{slice, Val{}, Val{}};
  std::vector<bool> vars{autodiff(e.args[1]), false, false};
  for (size_t k = 3; k < e.args.size(); ++k) {
    args.push_back(expr(e.args[k]));
    vars.push_back(!args.back().is_int && autodiff(e.args[k]));
  }
  const std::string positive = "reduce_sum grainsize must be positive";
  if (grainsize.known) {
    if (grainsize.kv[0] < 1) deferred_error(MessageError::Domain, positive);
  } else {
    runtime_if(
        b_.cmp(CmpOp::Lt, materialize(grainsize), b_.constant_i32(1)),
        [&] { deferred_error(MessageError::Domain, positive); }, [] {});
  }
  const int64_t n = slice.dims.front();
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
    refuse(e.name +
           ": the terms propto drops depend on autodiff types that "
           "compile-time evaluation does not know");
  if (std::optional<Val> chunked =
          parallel_reduce_sum(e, f, args, vars, n, grainsize, propto))
    return *chunked;
  args[1] = known_scalar(1, true);
  args[2] = known_scalar((double)n, true);
  check_inline_depth();
  const size_t first_op = m_.num_ops();
  const std::optional<Val> out = callee_body(f, args, vars, propto);
  if (!out || !out->scalar() || out->is_int)
    refuse("reduce_sum: partial sum is not a real");
  // A serial compile of a call that has work enough for two chunks says
  // that threads would split it.
  if (policy.enabled && policy.thread_safe && policy.threads <= 1 &&
      reduce_sum_notice_.empty() &&
      b_.current_region() == m_.functions[fn_].body &&
      !observable_effects(f, funs_) &&
      ops_work_ns(m_, first_op, m_.num_ops()) >=
          2.0 * double(policy.min_chunk_ns))
    reduce_sum_notice_ = "reduce_sum over " + std::to_string(n) +
                         " elements runs on one thread; threads_per_chain "
                         "above 1 may split it across cores";
  return *out;
}

// The note names the partial-sum function, as the graph lowering's did.
void Lowerer::reduce_sum_note(const mir::Expr& e, const std::string& why) {
  const std::string note = e.args[0].name + ": " + why;
  if (std::find(reduce_sum_fallbacks_.begin(), reduce_sum_fallbacks_.end(),
                note) == reduce_sum_fallbacks_.end())
    reduce_sum_fallbacks_.push_back(note);
}

Val Lowerer::chunk_view(const Val& v) const {
  if (v.known || v.len == 0 || !v.v.valid()) return v;
  const int64_t at = data_at_of(v.v.v);
  if (at < 0) return v;
  Val known = v;
  known.known = true;
  known.v = ValueId{};
  const int64_t len = v.scalar() ? 1 : v.len;
  known.kv.assign(m_.data_pool.begin() + at, m_.data_pool.begin() + at + len);
  return known;
}

// The legacy graph lowering's partition and work rule
// (try_lower_parallel_reduce_sum): reduce_sum_static cuts chunks of exactly
// the grainsize; reduce_sum cuts parfor_partition's chunks, fewer when the
// estimated work of a chunk is below policy.min_chunk_ns. Nothing reads the
// thread count, so every threads_per_chain lowers the same program, and
// one thread runs the same chunks in order (stanlir_parfor.hpp).
std::optional<Val> Lowerer::parallel_reduce_sum(const mir::Expr& e,
                                                const mir::FunDef& f,
                                                const std::vector<Val>& args,
                                                const std::vector<bool>& vars,
                                                int64_t n, const Val& grainsize,
                                                bool propto) {
  const ReduceSumPolicy& policy = opts.reduce_sum;
  if (!policy.enabled) return std::nullopt;
  const auto decline = [&](const std::string& why) -> std::optional<Val> {
    reduce_sum_note(e, why);
    return std::nullopt;
  };
  if (!policy.thread_safe) {
    // Such a build only ever runs one thread per chain.
    if (policy.threads <= 1) return std::nullopt;
    return decline("within-chain workers require a TLS-safe native build");
  }
  if (opts.in_write_array || !passes_ ||
      b_.current_region() != m_.functions[fn_].body)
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
  std::vector<Val> view(args.size());
  std::vector<ValueId> operands;
  std::vector<Val> inputs;
  std::vector<int> operand_of(args.size(), -1);
  for (size_t k = 0; k < args.size(); ++k) {
    if (k == 1 || k == 2) continue;
    view[k] = chunk_view(args[k]);
    if (view[k].known || (!view[k].scalar() && view[k].len == 0)) continue;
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
  const int64_t elem = slice.len / n;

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
    std::vector<ReduceSumSpec::Window> windows;
  };
  std::string why;
  const auto lower_chunk = [&](int64_t c,
                               int64_t total) -> std::optional<Chunk> {
    const ParForPartition partition{n, total};
    const int64_t first = fixed ? c * grain : partition.begin(c);
    const int64_t last = fixed ? std::min(n, first + grain) : partition.end(c);
    std::vector<Val> chunk_args = view;
    std::vector<bool> live(args.size(), false);
    Val& part = chunk_args[0];
    part.dims[0] = last - first;
    part.len = (last - first) * elem;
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
      const int64_t len = a.scalar() ? 1 : a.len;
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
      return std::nullopt;
    }
    return out;
  };
  std::optional<Chunk> first_chunk = lower_chunk(0, chunks);
  if (!first_chunk) return decline("child lowering: " + why);
  if (policy.min_chunk_ns > 0) {
    const double min_ns = double(policy.min_chunk_ns);
    const double chunk_ns = program_work_ns(*first_chunk->r.program);
    const int64_t affordable =
        fixed ? (chunk_ns >= min_ns ? chunks : 0)
              : std::min<int64_t>(chunks, int64_t(chunk_ns * chunks / min_ns));
    if (affordable < 2)
      return decline("estimated work is below the dispatch cost (" +
                     std::to_string(int64_t(chunk_ns * chunks / 1000)) +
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
  std::vector<bool> active(operands.size(), false);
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
    std::optional<Chunk> chunk = lower_chunk(c, chunks);
    if (!chunk) return decline("child lowering: " + why);
    add_child(*chunk);
  }

  // At most six operands: the first ones pack into one vector.
  if (inputs.size() > 6) {
    const size_t packed = inputs.size() - 5;
    std::vector<int64_t> offset(packed, 0);
    std::vector<ValueId> parts;
    int64_t len = 0;
    bool any = false;
    for (size_t k = 0; k < packed; ++k) {
      offset[k] = len;
      len += inputs[k].scalar() ? 1 : inputs[k].len;
      parts.push_back(inputs[k].v);
      any = any || active[k];
    }
    Val joined;
    joined.kind = ViewKind::Vector;
    joined.len = len;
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
    std::vector<bool> kept{any};
    kept.insert(kept.end(), active.begin() + (ptrdiff_t)packed, active.end());
    active = std::move(kept);
  }
  uint8_t mask = 0;
  for (size_t k = 0; k < active.size(); ++k)
    if (active[k]) mask |= (uint8_t)(1u << k);
  reduce_sum_chunks_.push_back(chunks);
  if (policy.threads <= 1 && reduce_sum_notice_.empty())
    reduce_sum_notice_ =
        "reduce_sum over " + std::to_string(n) + " elements runs its " +
        std::to_string(chunks) +
        " chunks on one thread; threads_per_chain above 1 may run them "
        "across cores with the same results";
  return kernel(OP_REDUCE_SUM, inputs, known_scalar(0.0, false), 0, mask, {},
                e.name, std::move(spec));
}

Val Lowerer::map_rect(const mir::Expr& e) {
  if (e.args.size() != 5)
    refuse(
        "map_rect: expected function, shared parameters, job parameters, "
        "real data, and integer data");
  if (e.args[0].kind != mir::Expr::Var)
    refuse("map_rect: callback argument is not a function name");
  if (e.unsized.depth != 0 || e.unsized.leaf != mir::UnsizedLeaf::Vector)
    refuse("map_rect: result is not a vector");
  if (!funs_) refuse("map_rect without function bodies");
  const auto found = funs_->find(mir::function_key(e.args[0]));
  if (found == funs_->end())
    refuse("map_rect: unknown callback function " + e.args[0].name);
  const mir::FunDef& f = *found->second;
  if (f.arg_names.size() != 4)
    refuse("map_rect: callback arity does not match the call");

  const Val shared = expr(e.args[1]);
  const Val jobs = expr(e.args[2]);
  const Val real_data = expr(e.args[3]);
  const Val ints = expr(e.args[4]);
  if (shared.kind != ViewKind::Vector)
    refuse("map_rect: shared parameters are not a vector");
  const std::vector<int64_t> job_dims = array_dims(jobs);
  const std::vector<int64_t> real_dims = array_dims(real_data);
  if (jobs.kind != ViewKind::Array || jobs.leaf != ViewKind::Vector ||
      job_dims.size() != 2)
    refuse("map_rect: job parameters are not an array of vectors");
  if (real_data.kind != ViewKind::Array || real_data.leaf != ViewKind::Flat ||
      real_dims.size() != 2)
    refuse("map_rect: real data are not a two-dimensional array");
  if (!ints.is_int || ints.kind != ViewKind::Array ||
      e.args[4].unsized.depth != 2)
    refuse("map_rect: integer data are not a two-dimensional array");
  const std::vector<int64_t> int_dims = array_dims(ints);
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
  std::vector<ValueId> parts;
  int64_t total = 0;
  for (int64_t job = 0; job < n; ++job) {
    Val job_shape;
    job_shape.kind = ViewKind::Vector;
    Val real_shape;
    real_shape.kind = ViewKind::Array;
    real_shape.dims = {real_width};
    std::vector<Val> args{
        shared, sub_range(jobs, job * job_width, job_width, job_shape),
        sub_range(real_data, job * real_width, real_width, real_shape)};
    // Arrays are stored outer-major, so one job's integers are contiguous.
    if (ints.known) {
      std::vector<long> row(ints.kv.begin() + job * int_width,
                            ints.kv.begin() + (job + 1) * int_width);
      args.push_back(known_int_array(row, {int_width}));
    } else {
      Val int_shape;
      int_shape.kind = ViewKind::Array;
      int_shape.dims = {int_width};
      int_shape.is_int = true;
      args.push_back(sub_range(ints, job * int_width, int_width, int_shape));
    }
    check_inline_depth();
    const std::optional<Val> out = callee_body(
        f, args, {shared_var, jobs_var, false, false}, frame().propto);
    if (!out || out->kind != ViewKind::Vector)
      refuse("map_rect: callback result is not a vector");
    if (out->len == 0) continue;
    parts.push_back(as_real(*out));
    total += out->len;
  }
  Val r;
  r.kind = ViewKind::Vector;
  r.len = total;
  if (total == 0) {
    r.known = true;
    return r;
  }
  r.v = parts.size() == 1 ? parts[0] : b_.concat(parts);
  return r;
}

std::optional<Val> Lowerer::ranged_reduction(const mir::Expr& e) {
  if (e.fn_lib != mir::Expr::Lib::StanLib || e.args.size() != 1)
    return std::nullopt;
  const std::string& name = e.name;
  const bool is_sum = name == "sum";
  const bool is_mean = name == "mean";
  const bool is_sd = name == "sd";
  const bool is_var = name == "variance";
  const bool is_prod = name == "prod";
  const bool is_lse = name == "log_sum_exp";
  const bool is_min = name == "min";
  const bool is_max = name == "max";
  if (!is_sum && !is_mean && !is_sd && !is_var && !is_prod && !is_lse &&
      !is_min && !is_max)
    return std::nullopt;
  const mir::Expr& arg = e.args[0];
  if (mir::is_unsized(e, mir::UnsizedLeaf::Int)) return std::nullopt;

  if (is_fixed_width_affine_slice_pure(arg)) return std::nullopt;
  if (should_prefer_unroll((is_lse || is_prod) ? UnrollSite::RangedLseOrProd
                                               : UnrollSite::RangedReduction))
    return std::nullopt;

  RuntimeRange range;
  bool ad = false;
  if (const std::optional<RangeArgument> r = runtime_range(arg)) {
    if (r->literal) return call(with_argument(e, 0, *r->literal));
    range = r->range;
    ad = autodiff(arg.args[0]);
  } else if (arg.kind == mir::Expr::FunApp &&
             arg.fn_lib == mir::Expr::Lib::StanLib &&
             (arg.name == "head" || arg.name == "tail") &&
             arg.args.size() == 2 && arg.args[0].unsized.depth == 0 &&
             (mir::is_unsized(arg.args[0], mir::UnsizedLeaf::Vector) ||
              mir::is_unsized(arg.args[0], mir::UnsizedLeaf::RowVector)) &&
             arg.args[1].kind != mir::Expr::LitInt) {
    if (arg.args[1].kind == mir::Expr::Var) {
      if (const Binding* b = lookup(arg.args[1].name);
          b && b->val.scalar() && b->val.is_int && b->val.known)
        return std::nullopt;
    }
    const bool is_head = arg.name == "head";
    const Val base = expr(arg.args[0]);
    const Val nv = expr(arg.args[1]);
    if (!nv.scalar() || !nv.is_int)
      refuse(arg.name + ": size must be an integer");
    if (nv.known && arg.args[0].kind == mir::Expr::Var) {
      mir::Expr literal = arg;
      const long v = (long)nv.kv[0];
      literal.args[1].kind = mir::Expr::LitInt;
      literal.args[1].lit_i = v;
      literal.args[1].raw = std::to_string(v);
      literal.args[1].args.clear();
      return call(with_argument(
          e, 0, rewritten_exprs_.emplace_back(std::move(literal))));
    }
    range.base = to_real(base);
    const ValueId n_raw = materialize(nv);
    const ValueId n_checked = b_.if_else(
        b_.cmp(CmpOp::Ne, n_raw, b_.constant_i32(0)),
        [&] {
          return std::vector<ValueId>{b_.check_index(
              n_raw, range.base.len,
              is_head ? "head for size of n" : "tail for size of n")};
        },
        [&] { return std::vector<ValueId>{n_raw}; })[0];
    if (is_head) {
      range.lo = b_.constant_i32(1);
      range.hi = n_checked;
    } else {
      range.hi = b_.constant_i32((int32_t)range.base.len);
      range.lo = b_.binary(BinaryOp::IAdd,
                           b_.binary(BinaryOp::ISub, range.hi, n_checked),
                           b_.constant_i32(1));
    }
    ad = autodiff(arg.args[0]);
  } else {
    return std::nullopt;
  }

  const uint8_t ad_mask = ad ? 0x1 : 0x0;
  if (is_sum) {
    if (range.base.len == 0) return known_scalar(0.0, false);
    const uint8_t grouping =
        (uint8_t)(ad ? SumGrouping::InOrder : SumGrouping::Compensated);
    return ranged_kernel(OP_SUM_VEC, {range}, Val{}, grouping, ad_mask, name);
  }
  if (is_prod) {
    if (range.base.len == 0) return known_scalar(1.0, false);
    return ranged_kernel(OP_PROD_VEC, {range}, Val{}, 0, ad_mask, name);
  }
  if (is_lse) {
    if (range.base.len == 0)
      return known_scalar(-std::numeric_limits<double>::infinity(), false);
    return ranged_kernel(OP_LOG_SUM_EXP, {range}, Val{}, 0, ad_mask, name);
  }
  if (is_mean) {
    if (range.base.len == 0) {
      deferred_error(MessageError::InvalidArgument,
                     "mean: m has size 0, but must have a non-zero size");
      return known_scalar(0.0, false);
    }
    const uint8_t grouping =
        (uint8_t)(ad ? SumGrouping::InOrder : SumGrouping::Compensated);
    return ranged_kernel(OP_MEAN, {range}, Val{}, grouping, ad_mask, name);
  }
  if (is_sd) {
    if (range.base.len == 0) {
      deferred_error(MessageError::InvalidArgument,
                     "sd: x has size 0, but must have a non-zero size");
      return known_scalar(0.0, false);
    }
    return ranged_kernel(OP_SD, {range}, Val{}, 0, ad_mask, name);
  }
  if (is_var) {
    if (range.base.len == 0) {
      deferred_error(MessageError::InvalidArgument,
                     "variance: m has size 0, but must have a non-zero size");
      return known_scalar(0.0, false);
    }
    return ranged_kernel(OP_VARIANCE, {range}, Val{}, 0, ad_mask, name);
  }
  // min / max on a runtime range: Stan returns +/-inf for an empty range,
  // first wins on ties, and non-AD propagates NaN.
  const double empty_val = is_max ? -std::numeric_limits<double>::infinity()
                                  : std::numeric_limits<double>::infinity();
  if (range.base.len == 0) return known_scalar(empty_val, false);
  const ValueId bv = materialize(range.base);
  const bool prop_nan = !ad;
  Val out;
  out.v = b_.if_else(
      b_.cmp(CmpOp::Le, range.lo, range.hi),
      [&] {
        const ValueId lo0 =
            b_.binary(BinaryOp::ISub, range.lo, b_.constant_i32(1));
        const ValueId hi0 =
            b_.binary(BinaryOp::ISub, range.hi, b_.constant_i32(1));
        const ValueId first = b_.extract(bv, {lo0});
        const ValueId res = b_.for_loop(
            range.lo, hi0, {first},
            [&](ValueId i, const std::vector<ValueId>& carried) {
              const ValueId xi = b_.extract(bv, {i});
              const ValueId better =
                  b_.cmp(is_max ? CmpOp::Gt : CmpOp::Lt, xi, carried[0]);
              const ValueId take =
                  prop_nan ? b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Ne, xi, xi),
                                       better)
                           : better;
              return std::vector<ValueId>{b_.select(take, xi, carried[0])};
            })[0];
        return std::vector<ValueId>{res};
      },
      [&] { return std::vector<ValueId>{b_.constant(empty_val)}; })[0];
  return out;
}

Val Lowerer::rng(const mir::Expr& e) {
  // Only generated quantities (or blocks with allow_rng, such as transformed
  // data or opt-in standalone compilations) draw. A callback has no generator
  // bound.
  if (!opts.in_write_array && !opts.allow_rng)
    refuse("random number generator " + e.name +
           " outside generated "
           "quantities");
  const bool known_family =
      scalar_rng_family(e.name) != nullptr || e.name == "categorical_rng" ||
      e.name == "categorical_logit_rng" || e.name == "poisson_binomial_rng" ||
      e.name == "multi_normal_cholesky_rng" || e.name == "multi_normal_rng" ||
      e.name == "dirichlet_rng" || library_rng_spec(e.name) != nullptr;
  if (!known_family) refuse("random number generator " + e.name);
  std::vector<Val> args;
  for (const mir::Expr& a : e.args) args.push_back(expr(a));
  const auto vector_of = [](const Val& v) {
    return v.kind == ViewKind::Vector;
  };

  uint8_t variant = 0;
  Val out;
  std::vector<int32_t> idata;
  if (const ScalarRng* family = scalar_rng_family(e.name)) {
    // Draws stay runtime values: nothing folds them, and an integer draw
    // used as a size or index is refused like any other runtime integer.
    const bool int_family = scalar_rng_is_int(*family);
    const auto leaf =
        int_family ? mir::UnsizedLeaf::Int : mir::UnsizedLeaf::Real;
    const bool promoted_int =
        int_family && e.promoted && e.unsized.leaf == mir::UnsizedLeaf::Real;
    if (e.unsized.depth > 1 || (e.unsized.leaf != leaf && !promoted_int))
      refuse(e.name + ": result type does not match scalar RNG family");
    if (args.size() != scalar_rng_arity(*family))
      refuse(e.name + ": wrong number of arguments");
    if ((*family == ScalarRng::Binomial ||
         *family == ScalarRng::BetaBinomial) &&
        e.args[0].unsized.leaf != mir::UnsizedLeaf::Int)
      refuse(e.name + ": first argument must be int");
    int container_mask = 0;
    int64_t out_len = 1;
    for (size_t k = 0; k < args.size(); ++k) {
      const auto& type = e.args[k].unsized;
      const bool scalar =
          type.depth == 0 && (type.leaf == mir::UnsizedLeaf::Real ||
                              type.leaf == mir::UnsizedLeaf::Int);
      const bool array =
          type.depth == 1 && (type.leaf == mir::UnsizedLeaf::Real ||
                              type.leaf == mir::UnsizedLeaf::Int);
      if (scalar) {
        if (!args[k].scalar()) refuse(e.name + ": expected scalar storage");
      } else {
        if (!array &&
            !(type.depth == 0 && (type.leaf == mir::UnsizedLeaf::Vector ||
                                  type.leaf == mir::UnsizedLeaf::RowVector)))
          refuse(e.name + ": expected scalar or one-dimensional arguments");
        // Containers whose lengths disagree still lower: the kernel calls
        // Stan Math with each argument's own length, and Stan Math rejects
        // the call before it draws, as CmdStan does at run time. The output
        // takes the first container's length.
        if (container_mask == 0) out_len = args[k].len;
        container_mask |= 1 << k;
      }
    }
    if ((e.unsized.depth == 1) != (container_mask != 0))
      refuse(e.name + ": result shape does not match RNG arguments");
    if (container_mask != 0) {
      idata.push_back(container_mask);
      out.kind = ViewKind::Array;
      out.len = out_len;
      out.dims = {out_len};
    }
    out.is_int = int_family && !promoted_int;
    variant = static_cast<uint8_t>(*family);
  } else if (e.name == "categorical_rng" || e.name == "categorical_logit_rng" ||
             e.name == "poisson_binomial_rng") {
    const bool promoted_int =
        e.promoted && e.unsized.leaf == mir::UnsizedLeaf::Real;
    // poisson_binomial_rng also takes a row_vector or an array[] real,
    // which the kernel reads as the same flat probabilities.
    const bool probabilities =
        args.size() == 1 &&
        (vector_of(args[0]) ||
         (e.name == "poisson_binomial_rng" &&
          (args[0].kind == ViewKind::RowVector ||
           (args[0].kind == ViewKind::Array && args[0].array_depth() == 1 &&
            leaf_rank(args[0].leaf) == 0 && !args[0].is_int))));
    if (e.unsized.depth != 0 ||
        (e.unsized.leaf != mir::UnsizedLeaf::Int && !promoted_int) ||
        !probabilities)
      refuse(e.name + ": expected a vector argument and scalar integer result");
    variant = e.name == "categorical_logit_rng"  ? kCategoricalLogitRngVariant
              : e.name == "poisson_binomial_rng" ? kPoissonBinomialRngVariant
                                                 : kCategoricalRngVariant;
    out.is_int = !promoted_int;
  } else if (const LibraryRngSpec* spec = library_rng_spec(e.name)) {
    // OP_RNG's library families (rng_draw.cpp): idata holds each
    // argument's rows and columns, zero for a non-matrix.
    if (args.size() != spec->arity)
      refuse(e.name + ": expected " + std::to_string(spec->arity) +
             " arguments");
    // bernoulli_logit_glm_rng accepts both vector and scalar (real/int)
    // intercepts; dispatch scalar intercepts to the dedicated kernel.
    if (spec->family == LibraryRng::BernoulliLogitGlm &&
        e.args[1].unsized.depth == 0 &&
        (e.args[1].unsized.leaf == mir::UnsizedLeaf::Real ||
         e.args[1].unsized.leaf == mir::UnsizedLeaf::Int) &&
        args[1].scalar()) {
      spec = library_rng_spec(
          static_cast<uint8_t>(LibraryRng::BernoulliLogitGlmScalar));
      if (!spec) refuse(e.name + ": scalar intercept kernel is unavailable");
    }
    // multi_student_t_rng and multi_normal_prec_rng also take an array of
    // locations, which Stan Math draws in one call. idata gives the location
    // argument the number of locations and their length.
    const bool student_t = spec->family == LibraryRng::MultiStudentT ||
                           spec->family == LibraryRng::MultiStudentTCholesky;
    const bool locations = student_t && args.size() > 1 &&
                           args[1].kind == ViewKind::Array &&
                           args[1].array_depth() == 1 &&
                           (args[1].leaf == ViewKind::Vector ||
                            args[1].leaf == ViewKind::RowVector) &&
                           !args[1].dims.empty() && args[1].dims[0] > 0;
    if (spec->family == LibraryRng::MultiNormalPrec && args.size() == 2 &&
        args[0].kind == ViewKind::Array && args[0].array_depth() == 1 &&
        (args[0].leaf == ViewKind::Vector ||
         args[0].leaf == ViewKind::RowVector) &&
        args[0].len == 0 && args[1].kind == ViewKind::Matrix) {
      if (args[1].rows <= 0)
        deferred_error(MessageError::Domain,
                       "multi_normal_prec_rng: Precision matrix rows is " +
                           std::to_string(args[1].rows) +
                           ", but must be positive!");
      else
        deferred_error(MessageError::Domain,
                       "multi_normal_prec_rng: number of location parameter "
                       "vectors is 0, but must be positive!");
      Val empty = args[0];
      empty.leaf = ViewKind::Vector;
      empty.known = true;
      empty.kv.clear();
      empty.v = ValueId{};
      return empty;
    }
    const bool prec_locations =
        spec->family == LibraryRng::MultiNormalPrec && !args.empty() &&
        args[0].kind == ViewKind::Array && args[0].array_depth() == 1 &&
        (args[0].leaf == ViewKind::Vector ||
         args[0].leaf == ViewKind::RowVector) &&
        !args[0].dims.empty() && args[0].dims[0] > 0;
    const bool row_design = spec->family == LibraryRng::BernoulliLogitGlm ||
                            spec->family == LibraryRng::BernoulliLogitGlmScalar;
    for (size_t k = 0; k < spec->arity; ++k) {
      const mir::UnsizedView& type = e.args[k].unsized;
      const bool scalar_type = type.leaf == mir::UnsizedLeaf::Real ||
                               type.leaf == mir::UnsizedLeaf::Int;
      const bool location_array =
          (locations && k == 1) || (prec_locations && k == 0);
      bool matches = type.depth == (location_array ? 1u : 0u);
      switch (spec->args[k]) {
        case RngArgumentKind::Real:
          matches = matches && scalar_type && args[k].scalar();
          break;
        case RngArgumentKind::Int:
          matches =
              matches && type.leaf == mir::UnsizedLeaf::Int && args[k].scalar();
          break;
        case RngArgumentKind::Vector:
          matches = matches && (type.leaf == mir::UnsizedLeaf::Vector ||
                                type.leaf == mir::UnsizedLeaf::RowVector);
          break;
        case RngArgumentKind::Matrix:
          // Stan Math's GLM RNG also takes a row vector design matrix, which
          // it reads as one row.
          matches = matches && ((type.leaf == mir::UnsizedLeaf::Matrix &&
                                 args[k].kind == ViewKind::Matrix) ||
                                (row_design && k == 0 &&
                                 type.leaf == mir::UnsizedLeaf::RowVector &&
                                 args[k].kind == ViewKind::RowVector));
          break;
      }
      if (!matches) refuse(e.name + ": unsupported argument types");
      const bool matrix = spec->args[k] == RngArgumentKind::Matrix;
      if (matrix && args[k].kind == ViewKind::RowVector) {
        idata.push_back(1);
        idata.push_back((int32_t)args[k].len);
        continue;
      }
      if (location_array) {
        idata.push_back((int32_t)args[k].dims[0]);
        idata.push_back((int32_t)(args[k].len / args[k].dims[0]));
        continue;
      }
      idata.push_back(matrix ? (int32_t)args[k].rows : 0);
      idata.push_back(matrix ? (int32_t)args[k].cols : 0);
    }
    int64_t rows = 1, cols = 1;
    switch (spec->family) {
      case LibraryRng::Multinomial:
      case LibraryRng::MultinomialLogit:
      case LibraryRng::DirichletMultinomial:
        rows = args[0].len;
        break;
      case LibraryRng::HmmLatent:
        rows = idata[1];
        break;
      case LibraryRng::MultiStudentT:
      case LibraryRng::MultiStudentTCholesky:
        rows = args[1].len;
        break;
      case LibraryRng::OrderedLogistic:
      case LibraryRng::OrderedProbit:
      case LibraryRng::Hypergeometric:
        break;
      case LibraryRng::LkjCorr:
      case LibraryRng::LkjCorrCholesky:
        rows = cols = int_of(e.args[0]);
        if (rows < 0) refuse(e.name + ": negative dimension");
        break;
      case LibraryRng::Wishart:
      case LibraryRng::WishartCholesky:
      case LibraryRng::InvWishart:
      case LibraryRng::InvWishartCholesky:
        rows = idata[2];
        cols = idata[3];
        break;
      case LibraryRng::BernoulliLogitGlm:
      case LibraryRng::BernoulliLogitGlmScalar:
        rows = idata[0];
        break;
      case LibraryRng::MultiNormalPrec:
        rows = args[0].len;
        break;
      case LibraryRng::MatrixNormalPrec:
        rows = idata[0];
        cols = idata[1];
        break;
    }
    switch (spec->result) {
      case RngResultKind::Int:
        if (e.unsized.depth != 0) refuse(e.name + ": result shape");
        out.is_int = !(e.promoted && e.unsized.leaf == mir::UnsizedLeaf::Real);
        break;
      case RngResultKind::IntArray:
        out.kind = ViewKind::Array;
        out.is_int = true;
        out.len = rows;
        out.dims = {rows};
        break;
      case RngResultKind::Vector:
        out.kind = e.unsized.leaf == mir::UnsizedLeaf::RowVector
                       ? ViewKind::RowVector
                       : ViewKind::Vector;
        out.len = rows;
        if (locations) {
          out.kind = ViewKind::Array;
          out.leaf = ViewKind::Vector;
          out.dims = {idata[2], idata[3]};
        } else if (prec_locations) {
          out.kind = ViewKind::Array;
          out.leaf = ViewKind::Vector;
          out.dims = {idata[0], idata[1]};
        }
        break;
      case RngResultKind::Matrix:
        out.kind = ViewKind::Matrix;
        out.rows = rows;
        out.cols = cols;
        out.len = rows * cols;
        break;
    }
    variant = static_cast<uint8_t>(spec->family);
  } else if (e.name == "dirichlet_rng") {
    if (args.size() != 1 || !vector_of(args[0]))
      refuse("dirichlet_rng: expected one concentration vector");
    if (args[0].len == 0) {
      // Stan Math reads the first element of an empty vector; the draw
      // checks its size first (dirichlet_rng_draw).
      deferred_error(MessageError::InvalidArgument,
                     "dirichlet_rng: prior sample sizes has size 0, but must "
                     "have a non-zero size");
      Val empty = args[0];
      empty.known = true;
      empty.kv.clear();
      empty.v = ValueId{};
      return empty;
    }
    variant = kDirichletRngVariant;
    out.kind = ViewKind::Vector;
    out.len = args[0].len;
  } else {
    // An empty array of locations: Stan Math reads the first of them, and
    // the draw compares the size of the (flattened, empty) locations with
    // the covariance first (multi_normal_rng_draw).
    if (args.size() == 2 && args[0].kind == ViewKind::Array &&
        args[0].leaf == ViewKind::Vector && args[0].len == 0 &&
        args[1].kind == ViewKind::Matrix && args[1].rows == args[1].cols) {
      deferred_error(MessageError::InvalidArgument,
                     e.name +
                         ": Size of location parameter (0) and rows of "
                         "covariance parameter (" +
                         std::to_string(args[1].rows) + ") must match in size");
      Val empty = args[0];
      empty.known = true;
      empty.kv.clear();
      empty.v = ValueId{};
      return empty;
    }
    // A location is a vector or a row_vector (the draw is a vector either
    // way), or an array of them.
    const auto location = [](ViewKind k) {
      return k == ViewKind::Vector || k == ViewKind::RowVector;
    };
    const bool located =
        args.size() == 2 && args[1].kind == ViewKind::Matrix &&
        (location(args[0].kind) ||
         (args[0].kind == ViewKind::Array && args[0].array_depth() == 1 &&
          location(args[0].leaf)));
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
      const int64_t k_locations = args[0].dims.at(0);
      const int64_t n = k_locations > 0 ? args[0].len / k_locations : 0;
      if (n <= 0 || args[1].rows != n || args[1].cols != n)
        refuse("multi_normal_rng: covariance shape must match the location");
      const ValueId mu = materialize(args[0]);
      const ValueId sigma = materialize(args[1]);
      std::vector<ValueId> draws;
      for (int64_t k = 0; k < k_locations; ++k) {
        KernelSite site;
        if (!bind_kernel_site(OP_RNG, variant, {n, n * n}, n, {(int32_t)n},
                              nullptr, &site))
          refuse(e.name + ": graph kernel is unavailable");
        site.adjoint_mask = 0;
        const uint32_t at = b_.add_site(std::move(site));
        const ValueId loc =
            b_.gather_run(mu, b_.constant_i32((int32_t)(k * n)), (int32_t)n);
        draws.push_back(b_.rng(at, {loc, sigma}, {Type::vec((int32_t)n)})[0]);
        used_rng_ = true;
      }
      Val drawn = args[0];
      drawn.leaf = ViewKind::Vector;
      drawn.known = false;
      drawn.kv.clear();
      drawn.is_int = false;
      drawn.v = draws.size() == 1 ? draws[0] : b_.concat(draws);
      return drawn;
    }
    if (args[1].rows != args[0].len || args[1].cols != args[0].len)
      refuse("multi_normal_rng: covariance shape must match the location");
    out.kind = ViewKind::Vector;
    out.len = args[0].len;
    idata.push_back((int32_t)out.len);
  }

  if (args.size() > 6) refuse(e.name + ": too many kernel arguments");
  std::vector<ValueId> ins;
  std::vector<int64_t> lens;
  for (const Val& a : args) {
    ValueId x = materialize(a);
    // The kernel reads doubles; integer arguments widen exactly.
    if (a.scalar() && a.is_int) x = b_.cast(CastOp::ToF64, x);
    ins.push_back(x);
    lens.push_back(a.scalar() ? 1 : a.len);
  }
  const int64_t out_len = out.scalar() ? 1 : out.len;
  KernelSite site;
  if (!bind_kernel_site(OP_RNG, variant, lens, out_len, std::move(idata),
                        nullptr, &site))
    refuse(e.name + ": graph kernel is unavailable");
  site.adjoint_mask = 0;
  const uint32_t at = b_.add_site(std::move(site));
  const Type t = out.scalar() ? Type::scalar() : Type::vec((int32_t)out_len);
  ValueId y = b_.rng(at, ins, {t})[0];
  used_rng_ = true;
  if (out.is_int && out.scalar()) y = b_.cast(CastOp::ToI32, y);
  out.v = y;
  return out;
}

Val Lowerer::int_elementwise(const Val& a, const Val* b,
                             FunctionRef<Val(const Val&, const Val*)> f) {
  const Val& shape = a.scalar() && b ? *b : a;
  if (b && !a.scalar() && !b->scalar() && a.len != b->len)
    refuse("elementwise operands of different sizes");
  const auto element = [&](const Val& x, int64_t k) {
    if (x.scalar()) return x;
    if (x.known) return known_scalar(x.kv[(size_t)k], true);
    Val e;
    e.is_int = true;
    e.v =
        b_.cast(CastOp::ToI32, b_.extract(x.v, {b_.constant_i32((int32_t)k)}));
    return e;
  };
  std::vector<Val> parts;
  bool all_known = true;
  for (int64_t k = 0; k < shape.len; ++k) {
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
  std::vector<ValueId> cells;
  for (const Val& p : parts)
    cells.push_back(b_.cast(CastOp::ToF64, materialize(p)));
  out.known = false;
  out.v = b_.concat(cells);
  return out;
}

Val Lowerer::fold_or_defer(FunctionRef<double()> f, bool is_int) {
  std::optional<std::pair<MessageError, std::string>> deferred;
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
    if (!a.scalar() || !a.is_int) refuse("integer operation on containers");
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
std::optional<Val> Lowerer::var_pow(const Val& a, const Val& b) {
  if (!b.known || !b.scalar() || a.known || a.is_int) return std::nullopt;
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
  if (u == UnaryOp::Count_) return std::nullopt;
  return elementwise_unary(u, 0, a, false);
}

Val Lowerer::elementwise_binary(BinaryOp op, const Val& a, const Val& b,
                                uint8_t law, bool integer) {
  if (!a.scalar() && !b.scalar() && a.len != b.len)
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
      IntOp iop;
      switch (op) {
        case BinaryOp::IAdd:
          iop = IntOp::Add;
          break;
        case BinaryOp::ISub:
          iop = IntOp::Sub;
          break;
        case BinaryOp::IMul:
          iop = IntOp::Mul;
          break;
        case BinaryOp::IDiv:
          iop = IntOp::Div;
          break;
        default:
          iop = IntOp::Mod;
          break;
      }
      return fold_or_defer([&] { return (double)int_arith(iop, x, y); }, true);
    }
    r.v = b_.binary(op, materialize(a), materialize(b));
    r.is_int = true;
    const auto alo = int_lo_of(a), ahi = int_hi_of(a);
    const auto blo = int_lo_of(b), bhi = int_hi_of(b);
    auto fits_i32 = [](int64_t x) { return x >= INT32_MIN && x <= INT32_MAX; };
    if (op == BinaryOp::IAdd) {
      std::optional<int64_t> nlo, nhi;
      if (alo && blo && fits_i32(*alo + *blo)) nlo = *alo + *blo;
      if (ahi && bhi && fits_i32(*ahi + *bhi)) nhi = *ahi + *bhi;
      set_int_bounds(&r, nlo, nhi);
    } else if (op == BinaryOp::ISub) {
      std::optional<int64_t> nlo, nhi;
      if (alo && bhi && fits_i32(*alo - *bhi)) nlo = *alo - *bhi;
      if (ahi && blo && fits_i32(*ahi - *blo)) nhi = *ahi - *blo;
      set_int_bounds(&r, nlo, nhi);
    }
    return r;
  }
  // An empty container (`mu + sigma` with mu a vector[0]) has no cells to
  // compute; the op's value type would otherwise be the scalar operand's.
  if (!r.scalar() && r.len == 0) {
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
  const auto neg_zero = [](const Val& v) {
    return v.known && v.scalar() && v.kv[0] == 0.0 && std::signbit(v.kv[0]);
  };
  const auto pos_zero = [](const Val& v) {
    return v.known && v.scalar() && v.kv[0] == 0.0 && !std::signbit(v.kv[0]);
  };
  if (op == BinaryOp::Add) {
    if (neg_zero(b)) return to_real(a);
    if (neg_zero(a)) return to_real(b);
  } else if (op == BinaryOp::Sub) {
    if (pos_zero(b)) return to_real(a);
  }
  // A square var matrix plus its own transpose (`a + a'`): Stan Math's
  // add callback updates the shared vars of both views coefficient by
  // coefficient, so a's adjoint takes the two contributions interleaved.
  // OP_ADD's transpose variant adds them in that order into a alone.
  if (op == BinaryOp::Add && !integer && !opts.in_write_array &&
      a.kind == ViewKind::Matrix && b.kind == ViewKind::Matrix &&
      a.rows == a.cols && b.rows == a.rows && b.cols == a.cols && a.rows > 1 &&
      !a.known && !b.known && a.v.valid() && b.v.valid() &&
      m_.type(a.v).has(kStaticVar) && m_.num_ops() > 0) {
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
      const int64_t n = a.rows;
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
                    right ? 0x1 : 0x2, {(int32_t)a.rows}, "add");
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

std::optional<double> Lowerer::fixed_scalar(const Val& v) const {
  if (v.known) return v.kv[0];
  if (!v.v.valid()) return std::nullopt;
  if (v.v.v >= data_scalars_.size()) return std::nullopt;
  return data_scalars_[v.v.v];
}

Val Lowerer::compare(CmpOp op, const Val& a, const Val& b) {
  if (!a.scalar() || !b.scalar()) refuse("comparison of containers");
  const std::optional<double> fixed_a = fixed_scalar(a);
  const std::optional<double> fixed_b = fixed_scalar(b);
  if (fixed_a && fixed_b) {
    const double x = *fixed_a, y = *fixed_b;
    bool c = false;
    switch (op) {
      case CmpOp::Lt:
        c = x < y;
        break;
      case CmpOp::Le:
        c = x <= y;
        break;
      case CmpOp::Gt:
        c = x > y;
        break;
      case CmpOp::Ge:
        c = x >= y;
        break;
      case CmpOp::Eq:
        c = x == y;
        break;
      default:
        c = x != y;
        break;
    }
    return known_scalar(c ? 1 : 0, true);
  }
  const bool ints = a.is_int && b.is_int;
  const ValueId x = ints ? materialize(a) : as_real(a);
  const ValueId y = ints ? materialize(b) : as_real(b);
  Val r;
  r.is_int = true;
  r.v = b_.cast(CastOp::ToI32, b_.cmp(op, x, y));
  return r;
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
  if (a.len == 0) return known_scalar(0, integer);
  if (a.len == 1) {
    // One element is its own sum, -0.0 included.
    Val r;
    r.is_int = integer;
    r.v = b_.extract(materialize(a), {b_.constant_i32(0)});
    if (integer) r.v = b_.cast(CastOp::ToI32, r.v);
    return r;
  }
  if (integer) {
    Val r;
    r.is_int = true;
    r.v = b_.cast(CastOp::ToI32, b_.reduce(ReduceOp::Sum, materialize(a),
                                           SumGrouping::InOrder));
    return r;
  }
  if (a.len > kPlainSumMax)
    return kernel(OP_SUM_VEC, {a}, Val{}, (uint8_t)grouping, 0x1, {}, "sum");
  Val r;
  r.v = b_.reduce(ReduceOp::Sum, materialize(a), grouping);
  return r;
}

Val Lowerer::make_array(const mir::Expr& e) {
  std::vector<Val> parts;
  for (const mir::Expr& a : e.args) parts.push_back(expr(a));
  const bool row_vec = e.name == "FnMakeRowVec";
  const bool real = e.unsized.leaf != mir::UnsizedLeaf::Int;
  if (real)
    for (Val& p : parts) p = to_real(p);
  Val out;
  out.is_int = !real;
  // A matrix literal: row vectors, column-major once built. FnMakeArray with
  // a matrix type follows the same layout.
  if (mir::is_unsized(e, mir::UnsizedLeaf::Matrix)) {
    if (parts.empty()) refuse("matrix literal has no rows");
    for (const Val& q : parts)
      if (q.kind != ViewKind::RowVector || q.len != parts.front().len)
        refuse("matrix literal rows differ");
    const int64_t rows = (int64_t)parts.size(), cols = parts.front().len;
    out.kind = ViewKind::Matrix;
    out.rows = rows;
    out.cols = cols;
    out.len = rows * cols;
    std::vector<int64_t> offsets;
    for (int64_t j = 0; j < cols; ++j)
      for (int64_t i = 0; i < rows; ++i) offsets.push_back(i * cols + j);
    std::vector<ValueId> runs;
    bool all_known = true;
    for (const Val& q : parts) all_known = all_known && q.known;
    if (all_known) {
      out.known = true;
      for (int64_t o : offsets)
        out.kv.push_back(parts[(size_t)(o / cols)].kv[(size_t)(o % cols)]);
      return out;
    }
    for (const Val& q : parts) runs.push_back(materialize(q));
    const ValueId flat = b_.concat(runs);
    std::vector<int32_t> idx(offsets.begin(), offsets.end());
    out.v = b_.gather(flat, b_.constant_ivec(idx));
    return out;
  }
  out.kind = row_vec ? ViewKind::RowVector : ViewKind::Array;
  int64_t total = 0;
  for (const Val& q : parts) total += q.scalar() ? 1 : q.len;
  out.len = total;
  if (!row_vec) {
    out.dims = {(int64_t)parts.size()};
    if (!parts.empty() && !parts.front().scalar()) {
      const Val& f = parts.front();
      for (const Val& q : parts)
        if (!same_shape(q, f)) refuse("array literal elements differ");
      if (f.kind == ViewKind::Array) {
        out.leaf = f.leaf;
        out.dims.insert(out.dims.end(), f.dims.begin(), f.dims.end());
      } else if (f.kind == ViewKind::Matrix) {
        out.leaf = ViewKind::Matrix;
        out.rows = f.rows;
        out.cols = f.cols;
        out.dims.push_back(f.rows);
        out.dims.push_back(f.cols);
      } else {
        out.leaf = f.kind;
        out.dims.push_back(f.len);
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
  bool all_known = true;
  for (const Val& q : parts) all_known = all_known && q.known;
  if (all_known) {
    out.known = true;
    for (const Val& q : parts)
      out.kv.insert(out.kv.end(), q.kv.begin(), q.kv.end());
    return out;
  }
  std::vector<ValueId> runs;
  for (const Val& q : parts) {
    if (!q.scalar() && q.len == 0) continue;
    ValueId v = materialize(q);
    if (q.scalar() && q.is_int) v = b_.cast(CastOp::ToF64, v);
    runs.push_back(v);
  }
  out.v = runs.size() == 1 && !parts.front().scalar() ? runs.front()
                                                      : b_.concat(runs);
  return out;
}

Val Lowerer::matrix_builtin(const mir::Expr& e, const BuiltinSpec& spec,
                            std::vector<Val>* parts) {
  std::vector<Val> args;
  std::vector<FunctionArgumentShape> shapes;
  for (const mir::Expr& a : e.args) {
    args.push_back(to_real(expr(a)));
    shapes.push_back(shape_of(args.back(), false));
  }
  BuiltinMatrixMap map;
  try {
    map = builtin_matrix_map(spec, shapes);
  } catch (const std::invalid_argument& error) {
    refuse(e.name + ": " + error.what());
  }
  if (map.parts.empty() != (parts == nullptr))
    refuse(map.parts.empty() ? e.name + " does not return a tuple"
                             : e.name + " returns a tuple");
  bool active = false;
  for (const mir::Expr& a : e.args)
    if (autodiff(a)) active = true;
  Val out = shaped(Val{}, map.result);
  if (out.scalar()) out.len = 1;
  std::vector<int32_t> idata(map.idata.begin(), map.idata.end());
  out = kernel(spec.opcode, args, out,
               (uint8_t)(map.variant | (active ? map.active_variant : 0u)),
               spec.activity_mask, std::move(idata), e.name);
  if (!parts) return out;
  // The kernel writes each result after the one before it.
  int64_t at = 0;
  for (const BuiltinArgumentShape& part : map.parts) {
    parts->push_back(
        sub_range(out, at, part.storage_size, shaped(Val{}, part)));
    at += part.storage_size;
  }
  return out;
}

Val Lowerer::builtin_kernel(const mir::Expr& e, const BuiltinSpec& spec,
                            const std::vector<Val>* lowered) {
  if (e.args.size() != spec.arity) refuse(e.name + ": wrong arity");
  std::vector<Val> args;
  std::vector<FunctionArgumentShape> shapes;
  for (size_t k = 0; k < e.args.size(); ++k) {
    const mir::Expr& a = e.args[k];
    args.push_back(lowered ? lowered->at(k) : expr(a));
    shapes.push_back(
        shape_of(args.back(), a.unsized.leaf == mir::UnsizedLeaf::Int));
  }
  BuiltinLayout layout;
  try {
    layout = builtin_layout(spec, shapes, e.name, any_autodiff(e));
  } catch (const StanMathError& error) {
    if (spec.shape == BuiltinShapePolicy::Elementwise && !args.empty()) {
      deferred_error(MessageError::InvalidArgument, error.what());
      Val standin = args[0];
      for (const Val& a : args) {
        if (!a.scalar()) {
          standin = a;
          break;
        }
      }
      standin.is_int = spec.result == FunctionArgumentKind::Integer;
      if (standin.scalar()) standin.len = 1;
      const bool one_dimensional =
          standin.kind == ViewKind::Vector ||
          standin.kind == ViewKind::RowVector ||
          (standin.kind == ViewKind::Array && standin.dims.size() == 1 &&
           standin.leaf == ViewKind::Flat);
      if (one_dimensional && e.unsized.depth == 0 &&
          (e.unsized.leaf == mir::UnsizedLeaf::Vector ||
           e.unsized.leaf == mir::UnsizedLeaf::RowVector)) {
        standin.kind = leaf_of_unsized(e.unsized.leaf);
        standin.leaf = ViewKind::Flat;
        standin.dims.clear();
        standin.rows = standin.cols = 0;
      }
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
    out.rows = out.cols = 0;
    out.dims.clear();
    out.leaf = ViewKind::Flat;
    if (spec.ordering != BuiltinOrdering::Rank) {
      out.kind = ViewKind::Array;
      out.dims = {out.len};
    } else {
      out.len = 1;
    }
  }
  out.is_int = spec.result == FunctionArgumentKind::Integer;
  if (out.scalar()) out.len = 1;
  // An elementwise result is one-dimensional when its lanes come from a
  // vector, a row vector or an array of scalars; stanc's type then names the
  // view. student_t_qf returns a vector even for array or row-vector
  // arguments, so the view of the argument that sets the lanes can be wrong.
  const bool one_dimensional =
      out.kind == ViewKind::Vector || out.kind == ViewKind::RowVector ||
      (out.kind == ViewKind::Array && out.dims.size() == 1 &&
       out.leaf == ViewKind::Flat);
  if (spec.shape == BuiltinShapePolicy::Elementwise && one_dimensional &&
      e.unsized.depth == 0 &&
      (e.unsized.leaf == mir::UnsizedLeaf::Vector ||
       e.unsized.leaf == mir::UnsizedLeaf::RowVector)) {
    out.kind = leaf_of_unsized(e.unsized.leaf);
    out.leaf = ViewKind::Flat;
    out.dims.clear();
    out.rows = out.cols = 0;
  }
  std::vector<int32_t> idata;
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

Val Lowerer::density(const mir::Expr& e, const DensitySpec& spec) {
  if ((int)e.args.size() != spec.arity) refuse(e.name + ": wrong arity");
  // Fast zero-effect check: if any argument may contain a bounded container,
  // evaluate all arguments left-to-right first so a bounded Val NEVER hits
  // static density_call_plan (which would treat padding as observations).
  bool maybe_bounded = false;
  for (const mir::Expr& source : e.args)
    if (may_contain_bounded(source, /*include_1d_slices=*/true))
      maybe_bounded = true;
  std::vector<Val> args;
  std::vector<Val> evaluated;
  evaluated.reserve(e.args.size());
  if (maybe_bounded) {
    bool any_bounded = false;
    for (const mir::Expr& source : e.args) {
      Val v = expr(source);
      if (v.is_bounded()) any_bounded = true;
      evaluated.push_back(std::move(v));
    }
    if (any_bounded) return bounded_density(e, spec, evaluated);
  }
  std::vector<DensityCallArgument> plan_arguments;
  try {
    for (size_t k = 0; k < e.args.size(); ++k) {
      const mir::Expr& source = e.args[k];
      DensityCallArgument argument;
      if (spec.evaluation == DensityEvaluationPolicy::AllInteger ||
          k < (size_t)spec.integer_args) {
        const Val v = maybe_bounded ? evaluated[k] : expr(source);
        if (!maybe_bounded) evaluated.push_back(v);
        if (!v.known && v.is_int && opts.in_write_array &&
            spec.shape != DensityShape::Categorical)
          return runtime_int_density(e, spec, evaluated);
        if (!v.known && v.is_int && !opts.in_write_array &&
            (rolled_outcomes_ || !unroll_.in_rolled_loop()))
          return spec.evaluation == DensityEvaluationPolicy::AllInteger
                     ? runtime_int_density(e, spec, evaluated)
                     : runtime_outcome_density(e, spec, evaluated);
        if (!v.known || !v.is_int)
          refuse(e.name + ": integer outcomes must be known");
        std::vector<int> values;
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
          refuse(e.name + ": a data-only argument depends on a parameter");
        argument.shape =
            shape_of(args.back(), source.unsized.leaf == mir::UnsizedLeaf::Int);
      }
      plan_arguments.push_back(std::move(argument));
    }
    const DensityCallPlan plan =
        density_call_plan(spec, plan_arguments, propto_active(e));
    if (plan.empty_result) return known_scalar(0.0, false);
    std::vector<int32_t> idata(plan.idata.begin(), plan.idata.end());
    return kernel(spec.opcode, args, Val{}, plan.variant, plan.activity_mask,
                  std::move(idata), e.name);
  } catch (const DensitySizeError& error) {
    deferred_error(MessageError::InvalidArgument, e.name + ": " + error.what());
    return known_scalar(0.0, false);
  } catch (const StanMathError& error) {
    deferred_error(MessageError::InvalidArgument, error.what());
    return known_scalar(0.0, false);
  } catch (const Refuse&) {
    throw;
  } catch (const std::invalid_argument& error) {
    refuse(builtin_error_message(e.name, error));
  }
}

namespace {
bool is_slice_loop_density(const DensitySpec& spec, const mir::Expr& e);
}

Val Lowerer::bounded_density(const mir::Expr& e, const DensitySpec& spec,
                             const std::vector<Val>& evaluated) {
  if (!is_slice_loop_density(spec, e))
    refuse(e.name +
           ": bounded runtime-sized argument is not supported for this "
           "density");
  // Validate shapes and confirm all container arguments share one active
  // length.
  ValueId rt_len;
  std::vector<bool> is_container(evaluated.size(), false);
  std::vector<bool> orig_ad(evaluated.size(), false);
  for (size_t j = 0; j < evaluated.size(); ++j) {
    orig_ad[j] = autodiff(e.args[j]);
    const Val& v = evaluated[j];
    if (v.scalar()) continue;
    if (v.kind != ViewKind::Vector && v.kind != ViewKind::RowVector &&
        !(v.kind == ViewKind::Array && v.array_depth() == 1 &&
          v.leaf == ViewKind::Flat))
      refuse(e.name + ": bounded density only supports 1D containers");
    is_container[j] = true;
    const ValueId len = active_len(v);
    if (!rt_len.valid()) {
      rt_len = len;
    } else {
      b_.if_else(
          b_.cmp(CmpOp::Ne, rt_len, len),
          [&] {
            MessageSpec ms;
            ms.error = MessageError::InvalidArgument;
            ms.chunks = {e.name + ": bounded container sizes do not match"};
            b_.message(OpKind::Reject, ms, {});
            return std::vector<ValueId>{};
          },
          [] { return std::vector<ValueId>{}; });
    }
  }
  if (!rt_len.valid())
    refuse(e.name + ": bounded density missing container argument");

  const auto run_with_temps =
      [&](const std::vector<Val>& lane_vals,
          const std::vector<bool>& as_empty) -> ValueId {
    std::vector<std::string> added;
    std::vector<std::pair<std::string, std::optional<bool>>> saved_formals;
    mir::Expr call_e = e;
    call_e.args.clear();
    call_e.unsized.depth = 0;
    call_e.unsized.leaf = mir::UnsizedLeaf::Real;
    bool all_data = true;
    for (size_t j = 0; j < lane_vals.size(); ++j) {
      const std::string nm =
          "\x01"
          "bd_" +
          std::to_string(j);
      const bool ad = orig_ad[j];
      scopes_.back()[nm] = Binding{lane_vals[j], ad};
      added.push_back(nm);
      auto fit = frame().formals.find(nm);
      if (fit != frame().formals.end())
        saved_formals.emplace_back(nm, fit->second);
      else
        saved_formals.emplace_back(nm, std::nullopt);
      frame().formals[nm] = ad;
      mir::Expr ev;
      ev.kind = mir::Expr::Var;
      ev.name = nm;
      const bool is_int_arg =
          spec.evaluation == DensityEvaluationPolicy::AllInteger ||
          j < (size_t)spec.integer_args;
      if (as_empty[j]) {
        ev.unsized.depth = is_int_arg ? 1 : 0;
        ev.unsized.leaf =
            is_int_arg ? mir::UnsizedLeaf::Int : mir::UnsizedLeaf::Vector;
      } else {
        ev.unsized.depth = 0;
        ev.unsized.leaf =
            is_int_arg ? mir::UnsizedLeaf::Int : mir::UnsizedLeaf::Real;
      }
      ev.data_only = !ad;
      all_data = all_data && ev.data_only;
      call_e.args.push_back(std::move(ev));
    }
    call_e.data_only = all_data;
    auto cleanup = [&] {
      for (const std::string& nm : added) scopes_.back().erase(nm);
      for (const auto& entry : saved_formals) {
        if (entry.second)
          frame().formals[entry.first] = *entry.second;
        else
          frame().formals.erase(entry.first);
      }
    };
    try {
      const Val r = density(call_e, spec);
      cleanup();
      return materialize(to_real(r));
    } catch (...) {
      cleanup();
      throw;
    }
  };

  const ValueId zero_i = b_.constant_i32(0);
  const ValueId is_nonempty = b_.cmp(CmpOp::Gt, rt_len, zero_i);
  Val out;
  out.v = b_.if_else(
      is_nonempty,
      [&] {
        const ValueId nm1 =
            b_.binary(BinaryOp::ISub, rt_len, b_.constant_i32(1));
        const ValueId acc =
            b_.for_loop(zero_i, nm1, {b_.constant(0.0)},
                        [&](ValueId k, const std::vector<ValueId>& carried) {
                          std::vector<Val> lane_vals;
                          std::vector<bool> as_empty(evaluated.size(), false);
                          lane_vals.reserve(evaluated.size());
                          for (size_t j = 0; j < evaluated.size(); ++j) {
                            if (!is_container[j]) {
                              lane_vals.push_back(evaluated[j]);
                              continue;
                            }
                            const Val& cv = evaluated[j];
                            Val elem;
                            elem.is_int = cv.is_int;
                            ValueId ev = b_.extract(materialize(cv), {k});
                            if (cv.is_int) ev = b_.cast(CastOp::ToI32, ev);
                            elem.v = ev;
                            lane_vals.push_back(elem);
                          }
                          const ValueId next =
                              b_.binary(BinaryOp::Add, carried[0],
                                        run_with_temps(lane_vals, as_empty));
                          return std::vector<ValueId>{next};
                        })[0];
        return std::vector<ValueId>{acc};
      },
      [&] {
        std::vector<Val> empty_vals;
        std::vector<bool> as_empty(evaluated.size(), false);
        empty_vals.reserve(evaluated.size());
        for (size_t j = 0; j < evaluated.size(); ++j) {
          if (!is_container[j]) {
            empty_vals.push_back(evaluated[j]);
            continue;
          }
          as_empty[j] = true;
          const bool is_int_arg =
              spec.evaluation == DensityEvaluationPolicy::AllInteger ||
              j < (size_t)spec.integer_args;
          Val ev;
          ev.kind = is_int_arg ? ViewKind::Array : ViewKind::Vector;
          if (is_int_arg) ev.dims = {0};
          ev.is_int = is_int_arg;
          ev.len = 0;
          ev.known = true;
          empty_vals.push_back(ev);
        }
        return std::vector<ValueId>{run_with_temps(empty_vals, as_empty)};
      })[0];
  return out;
}

Val Lowerer::runtime_int_density(const mir::Expr& e, const DensitySpec& spec,
                                 const std::vector<Val>& evaluated) {
  auto call = std::make_shared<RuntimeIntDensity>();
  call->spec = &spec;
  call->name = e.name;
  call->propto = propto_active(e);
  std::vector<Val> args;
  std::vector<ValueId> integers;
  int64_t offset = 0;
  for (size_t k = 0; k < e.args.size(); ++k) {
    const mir::Expr& source = e.args[k];
    RuntimeIntDensity::Argument argument;
    argument.scalar = source.unsized.depth == 0;
    argument.data_only = source.data_only;
    const Val v = k < evaluated.size() ? evaluated[k] : expr(source);
    if (spec.evaluation == DensityEvaluationPolicy::AllInteger ||
        k < (size_t)spec.integer_args) {
      if (!v.is_int || v.array_depth() > 1)
        refuse(e.name + ": expected an int or array[] int argument");
      argument.integer = true;
      argument.offset = offset;
      argument.len = v.scalar() ? 1 : v.len;
      offset += argument.len;
      integers.push_back(materialize(to_real(v)));
    } else {
      args.push_back(to_real(v));
      argument.plan.scalar = argument.scalar;
      argument.plan.data_only = source.data_only;
      argument.plan.shape =
          shape_of(args.back(), source.unsized.leaf == mir::UnsizedLeaf::Int);
    }
    call->arguments.push_back(std::move(argument));
  }
  Val packed;
  packed.kind = ViewKind::Vector;
  packed.len = offset;
  packed.v = b_.concat(integers);
  args.insert(args.begin(), packed);
  return kernel(OP_RUNTIME_INT_DENSITY, args, Val{}, 0, 0, {}, e.name,
                std::move(call));
}

Val Lowerer::runtime_outcome_density(const mir::Expr& e,
                                     const DensitySpec& spec,
                                     const std::vector<Val>& evaluated) {
  if (spec.evaluation != DensityEvaluationPolicy::GraphKernel)
    refuse(e.name + ": integer outcomes must be known");
  // The call is planned once with each integer as 0; the plan's
  // integer_slots say where each evaluation writes the integers that it
  // reads.
  auto call = std::make_shared<RuntimeIntDensity>();
  call->spec = &spec;
  call->name = e.name;
  call->propto = propto_active(e);
  std::vector<Val> args;
  std::vector<ValueId> integers;
  int64_t int_offset = 0;
  std::vector<DensityCallArgument> plan_arguments;
  for (size_t k = 0; k < e.args.size(); ++k) {
    const mir::Expr& source = e.args[k];
    RuntimeIntDensity::Argument argument;
    argument.scalar = source.unsized.depth == 0;
    argument.data_only = source.data_only;
    const Val v = k < evaluated.size() ? evaluated[k] : expr(source);
    if (k < (size_t)spec.integer_args) {
      if (!v.is_int || v.array_depth() > 1)
        refuse(e.name + ": integer outcomes must be known");
      if (should_prefer_unroll(UnrollSite::RuntimeOutcomeDensity) &&
          (!v.scalar() || spec.glm_layout))
        refuse(e.name + ": integer outcomes must be known");
      const int64_t n = v.scalar() ? 1 : v.len;
      argument.integer = true;
      argument.offset = int_offset;
      argument.len = n;
      int_offset += n;
      if (n > 0) integers.push_back(materialize(to_real(v)));
      plan_arguments.push_back(integer_density_argument(
          std::vector<int>((size_t)n, 0), argument.scalar, source.data_only));
    } else {
      DensityCallArgument& plan = argument.plan;
      plan.scalar = argument.scalar;
      plan.data_only = source.data_only;
      plan.active = autodiff(source);
      args.push_back(to_real(v));
      plan.shape =
          shape_of(args.back(), source.unsized.leaf == mir::UnsizedLeaf::Int);
      plan_arguments.push_back(plan);
    }
    call->arguments.push_back(std::move(argument));
  }
  const int count = (int)int_offset;
  const DensityCallPlan plan =
      density_call_plan(spec, plan_arguments, call->propto);
  if (plan.empty_result) return known_scalar(0.0, false);
  if (args.size() > 5) refuse(e.name + ": integer outcomes must be known");
  call->variant = plan.variant;
  call->idata = plan.idata;
  call->slots = plan.integer_slots;
  // The density's own site for these shapes, bound again with other
  // integers: its scratch must not depend on them.
  std::vector<int64_t> lens;
  for (const Val& x : args) lens.push_back(x.scalar() ? 1 : x.len);
  std::vector<int32_t> other(plan.idata.begin(), plan.idata.end());
  for (const auto& [at, from] : plan.integer_slots) other[(size_t)at] = 1;
  KernelSite inner, check;
  if (!bind_kernel_site(
          spec.opcode, plan.variant, lens, 1,
          std::vector<int32_t>(plan.idata.begin(), plan.idata.end()), nullptr,
          &inner) ||
      !bind_kernel_site(spec.opcode, plan.variant, lens, 1, std::move(other),
                        nullptr, &check))
    refuse(e.name + ": graph kernel is unavailable");
  if (inner.scratch_len != check.scratch_len || inner.stateful ||
      (plan.activity_mask != 0 && inner.backward == nullptr))
    refuse(e.name + ": integer outcomes must be known");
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
  std::vector<ValueId> ins;
  Val packed;
  packed.kind = ViewKind::Vector;
  packed.len = count;
  packed.v = integers.size() == 1 ? integers[0] : b_.concat(integers);
  ins.push_back(packed.v);
  for (const Val& x : args) ins.push_back(materialize(x));
  const uint32_t at = b_.add_site(std::move(site));
  Val out;
  out.v = b_.call_kernel(at, ins, {Type::scalar()})[0];
  return out;
}

}  // namespace

// Prunes top-level additive sub-expressions from scalar F64 `result` over the
// ops emitted in `b.current_region()` from `start_op` onward: drops the
// finite pure terms with (dep & mask) == 0, for Stage::Data propto pruning
// (mask = the active formals' bits). Returns invalid ValueId{} if all
// additive terms were pruned (meaning 0.0).
ValueId prune_additive_terms(
    Module& m, Builder& b, size_t start_op, ValueId result,
    const std::vector<std::pair<ValueId, uint32_t>>& seed_deps, uint32_t mask,
    AdditivePruneMode mode) {
  if (!result.valid()) return result;
  const RegionId root_r = b.current_region();

  // Map only the local ValueIds touched by this prune call into dense indices
  // 0..K-1 so per-call memory and runtime stay O(local_ops log local_ops)
  // regardless of m.types.size().
  std::vector<uint32_t> local_ids;
  for (const auto& [v, bits] : seed_deps) {
    (void)bits;
    if (v.valid()) local_ids.push_back(v.v);
  }
  local_ids.push_back(result.v);
  auto collect_ids = [&](auto&& self, RegionId r, size_t from) -> void {
    const auto& reg = m.region(r);
    if (from == 0) {
      for (ValueId a : reg.args) local_ids.push_back(a.v);
    }
    const auto& ops = reg.ops;
    for (size_t i = from; i < ops.size(); ++i) {
      const Op op = m.op(ops[i]);
      for (int k = 0; k < op.n_in; ++k) local_ids.push_back(m.in(op, k).v);
      for (int j = 0; j < op.n_out; ++j) local_ids.push_back(m.out(op, j).v);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k), 0);
    }
  };
  collect_ids(collect_ids, root_r, start_op);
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

  std::vector<uint32_t> dep(n_local, 0u);
  std::vector<uint8_t> nonfinite(n_local, 0);
  std::vector<OpId> def_op(n_local);
  std::vector<RegionId> def_reg(n_local);
  std::vector<int> def_out(n_local, -1);
  std::vector<uint32_t> use_count(n_local, 0u);

  for (const auto& [v, bits] : seed_deps) {
    if (v.valid()) {
      const size_t idx = idx_of(v);
      if (idx < n_local) dep[idx] |= bits;
    }
  }

  auto dep_of = [&](ValueId v) -> uint32_t {
    const size_t idx = idx_of(v);
    return idx < n_local ? dep[idx] : 0u;
  };
  auto nf_of = [&](ValueId v) -> bool {
    const size_t idx = idx_of(v);
    return idx < n_local && nonfinite[idx] != 0;
  };
  auto uses_of = [&](ValueId v) -> uint32_t {
    const size_t idx = idx_of(v);
    return idx < n_local ? use_count[idx] : 0u;
  };
  auto join_val = [&](ValueId to, uint32_t d, bool nf, bool& changed) {
    const size_t idx = idx_of(to);
    if (idx >= n_local) return;
    uint32_t& td = dep[idx];
    if ((td | d) != td) {
      td |= d;
      changed = true;
    }
    if (nf && !nonfinite[idx]) {
      nonfinite[idx] = 1;
      changed = true;
    }
  };

  // First pass: record def_op, def_reg, def_out, use_count.
  auto index_region = [&](auto&& self, RegionId r, size_t from) -> void {
    const auto& ops = m.region(r).ops;
    for (size_t i = from; i < ops.size(); ++i) {
      const OpId oi = ops[i];
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        const size_t idx = idx_of(m.in(op, k));
        if (idx < n_local) ++use_count[idx];
      }
      for (int j = 0; j < op.n_out; ++j) {
        const size_t idx = idx_of(m.out(op, j));
        if (idx < n_local) {
          def_op[idx] = oi;
          def_reg[idx] = r;
          def_out[idx] = j;
        }
      }
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k), 0);
    }
  };
  index_region(index_region, root_r, start_op);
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
        case OpKind::Const: {
          const ValueId out = m.out(op, 0);
          const bool nf =
              op.aux < m.pool.size() && !std::isfinite(m.pool[op.aux]);
          join_val(out, 0u, nf, changed);
          break;
        }
        case OpKind::Rng: {
          for (int j = 0; j < op.n_out; ++j)
            join_val(m.out(op, j), ~0u, false, changed);
          break;
        }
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
                if (y.kind == OpKind::Yield && j < y.n_in) {
                  d |= dep_of(m.in(y, j));
                  nf = nf || nf_of(m.in(y, j));
                }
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
          for (size_t k = 1; k < body.args.size(); ++k) {
            const ValueId init = m.in(op, 2 + (int)(k - 1));
            join_val(body.args[k], dep_of(init), nf_of(init), changed);
          }
          for (;;) {
            bool loop_changed = false;
            self(self, op.region_id(0), 0, loop_changed);
            if (!body.ops.empty()) {
              const Op y = m.op(body.ops.back());
              if (y.kind == OpKind::Yield) {
                for (size_t k = 1; k < body.args.size(); ++k) {
                  if ((int)(k - 1) < y.n_in) {
                    const ValueId w = m.in(y, (int)(k - 1));
                    join_val(body.args[k], dep_of(w), nf_of(w), loop_changed);
                  }
                }
              }
            }
            if (!loop_changed) break;
            changed = true;
          }
          for (int j = 0; j < op.n_out; ++j) {
            const ValueId init = m.in(op, 2 + j);
            uint32_t d = bd | dep_of(init);
            bool nf = bnf || nf_of(init);
            if ((size_t)(j + 1) < body.args.size()) {
              d |= dep_of(body.args[(size_t)j + 1]);
              nf = nf || nf_of(body.args[(size_t)j + 1]);
            }
            join_val(m.out(op, j), d, nf, changed);
          }
          break;
        }
        case OpKind::While: {
          const Region& r0 = m.region(op.region_id(0));
          const Region& r1 = m.region(op.region_id(1));
          for (size_t k = 0; k < r0.args.size() && (int)k < op.n_in; ++k) {
            const ValueId init = m.in(op, (int)k);
            join_val(r0.args[k], dep_of(init), nf_of(init), changed);
          }
          for (;;) {
            bool loop_changed = false;
            self(self, op.region_id(0), 0, loop_changed);
            self(self, op.region_id(1), 0, loop_changed);
            const Op yb = m.op(r0.ops.back());
            const Op ya = m.op(r1.ops.back());
            for (size_t k = 0; k < r1.args.size(); ++k) {
              if ((int)(k + 1) < yb.n_in) {
                const ValueId w = m.in(yb, (int)(k + 1));
                join_val(r1.args[k], dep_of(w), nf_of(w), loop_changed);
              }
            }
            for (size_t k = 0; k < r0.args.size(); ++k) {
              if ((int)k < ya.n_in) {
                const ValueId w = m.in(ya, (int)k);
                join_val(r0.args[k], dep_of(w), nf_of(w), loop_changed);
              }
            }
            if (!loop_changed) break;
            changed = true;
          }
          const Op yb = m.op(r0.ops.back());
          const uint32_t cd = yb.n_in > 0 ? dep_of(m.in(yb, 0)) : 0u;
          const bool cnf = yb.n_in > 0 && nf_of(m.in(yb, 0));
          for (int j = 0; j < op.n_out; ++j) {
            uint32_t d = cd;
            bool nf = cnf;
            if (j + 1 < yb.n_in) {
              d |= dep_of(m.in(yb, j + 1));
              nf = nf || nf_of(m.in(yb, j + 1));
            }
            join_val(m.out(op, j), d, nf, changed);
          }
          break;
        }
        default: {
          uint32_t d = 0u;
          bool nf = false;
          for (int k = 0; k < op.n_in; ++k) {
            d |= dep_of(m.in(op, k));
            nf = nf || nf_of(m.in(op, k));
          }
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
      std::vector<OpId> added(rops.begin() + (ptrdiff_t)before_sz, rops.end());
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
  std::vector<MemoEntry> memo_ro(n_local), memo_rw(n_local);
  const uint32_t new_vid_base = static_cast<uint32_t>(m.types.size());

  // Propagate `can_mutate` down the recursion: pure ops (Add/Sub/Neg/Select)
  // emit fresh SSA values and may still simplify through shared ancestors
  // (e.g. hoisting shared subexpressions), while in-place region rewrites
  // (If/For) require `cur_mutate` (every ancestor from `result`, plus `v`
  // itself, has use_count <= 1) so no nonlinear/shared consumer is corrupted.
  auto prune = [&](auto&& self, ValueId v, bool can_mutate) -> ValueId {
    if (!v.valid()) return ValueId{};
    if (mode == AdditivePruneMode::DropIfDisjoint && is_drop(v))
      return ValueId{};
    const size_t vidx = idx_of(v);
    const OpId oi = vidx < n_local ? def_op[vidx] : OpId{};
    if (!oi.valid()) return is_drop(v) ? ValueId{} : v;
    const bool cur_mutate = can_mutate && use_count[vidx] <= 1;
    std::vector<MemoEntry>& memo_vec = cur_mutate ? memo_rw : memo_ro;
    if (memo_vec[vidx].set) return memo_vec[vidx].v;

    const RegionId vr = def_reg[vidx];
    const Op op = m.op(oi);
    ValueId res = v;
    bool handled = false;

    if (op.kind == OpKind::Binary &&
        ((BinaryOp)op.sub == BinaryOp::Add ||
         (BinaryOp)op.sub == BinaryOp::Sub) &&
        m.type(v).size() == 1 && m.type(v).elem == Elem::F64) {
      handled = true;
      const ValueId lhs = m.in(op, 0);
      const ValueId rhs = m.in(op, 1);
      const ValueId pl = self(self, lhs, cur_mutate);
      const ValueId pr = self(self, rhs, cur_mutate);
      if ((BinaryOp)op.sub == BinaryOp::Add) {
        if (!pl.valid() && !pr.valid())
          res = ValueId{};
        else if (!pl.valid())
          res = pr;
        else if (!pr.valid())
          res = pl;
        else if (pl == lhs && pr == rhs)
          res = v;
        else
          res = insert_op_at(vr, oi, /*after=*/true,
                             [&] { return b.binary(BinaryOp::Add, pl, pr); });
      } else {
        if (!pl.valid() && !pr.valid())
          res = ValueId{};
        else if (!pr.valid())
          res = pl;
        else if (!pl.valid())
          res = insert_op_at(vr, oi, /*after=*/true,
                             [&] { return b.unary(UnaryOp::Neg, pr); });
        else if (pl == lhs && pr == rhs)
          res = v;
        else
          res = insert_op_at(vr, oi, /*after=*/true,
                             [&] { return b.binary(BinaryOp::Sub, pl, pr); });
      }
    } else if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Neg &&
               m.type(v).size() == 1 && m.type(v).elem == Elem::F64) {
      handled = true;
      const ValueId arg = m.in(op, 0);
      const ValueId pa = self(self, arg, cur_mutate);
      if (!pa.valid())
        res = ValueId{};
      else if (pa == arg)
        res = v;
      else
        res = insert_op_at(vr, oi, /*after=*/true,
                           [&] { return b.unary(UnaryOp::Neg, pa); });
    } else if (op.kind == OpKind::Select && m.type(v).size() == 1 &&
               m.type(v).elem == Elem::F64) {
      const ValueId cond = m.in(op, 0);
      if (cond_allows(cond)) {
        handled = true;
        const ValueId tv = m.in(op, 1);
        const ValueId fv = m.in(op, 2);
        const ValueId pt = self(self, tv, cur_mutate);
        const ValueId pf = self(self, fv, cur_mutate);
        if (!pt.valid() && !pf.valid())
          res = ValueId{};
        else if (pt == tv && pf == fv)
          res = v;
        else
          res = insert_op_at(vr, oi, /*after=*/true, [&] {
            const ValueId z = b.constant(0.0);
            return b.select(cond, pt.valid() ? pt : z, pf.valid() ? pf : z);
          });
      }
    } else if (op.kind == OpKind::If && op.n_regions == 2 &&
               m.type(v).size() == 1 && m.type(v).elem == Elem::F64 &&
               cur_mutate) {
      const ValueId cond = m.in(op, 0);
      if (cond_allows(cond)) {
        const int j = def_out[vidx];
        const RegionId r0 = op.region_id(0);
        const RegionId r1 = op.region_id(1);
        const OpId y0_oi = m.region(r0).ops.back();
        const OpId y1_oi = m.region(r1).ops.back();
        const ValueId yt = m.in(m.op(y0_oi), j);
        const ValueId yf = m.in(m.op(y1_oi), j);
        const ValueId pt = self(self, yt, cur_mutate);
        const ValueId pf = self(self, yf, cur_mutate);
        handled = true;
        if (!pt.valid() && !pf.valid()) {
          res = ValueId{};
        } else if (pt == pf) {
          res = pt;
        } else if (pt == yt && pf == yf) {
          res = v;
        } else {
          const ValueId nt =
              pt.valid() ? pt : insert_op_at(r0, y0_oi, /*after=*/false, [&] {
                return b.constant(0.0);
              });
          const ValueId nf =
              pf.valid() ? pf : insert_op_at(r1, y1_oi, /*after=*/false, [&] {
                return b.constant(0.0);
              });
          m.operands[m.op(y0_oi).first_in + (uint32_t)j] = nt;
          m.operands[m.op(y1_oi).first_in + (uint32_t)j] = nf;
          res = v;
        }
      }
    } else if (op.kind == OpKind::For && op.n_regions == 1 &&
               m.type(v).size() == 1 && m.type(v).elem == Elem::F64 &&
               cur_mutate && cond_allows(m.in(op, 0)) &&
               cond_allows(m.in(op, 1))) {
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
        if (nop.kind == OpKind::Binary &&
            ((BinaryOp)nop.sub == BinaryOp::Add ||
             (BinaryOp)nop.sub == BinaryOp::Sub)) {
          const bool is_sub = (BinaryOp)nop.sub == BinaryOp::Sub;
          const ValueId n0 = m.in(nop, 0), n1 = m.in(nop, 1);
          ValueId delta{};
          if (n0 == acc)
            delta = n1;
          else if (!is_sub && n1 == acc)
            delta = n0;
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
              if (p_init != init) {
                const ValueId ni =
                    p_init.valid() ? p_init
                                   : insert_op_at(vr, oi, /*after=*/false, [&] {
                                       return b.constant(0.0);
                                     });
                m.operands[op.first_in + (uint32_t)(2 + j)] = ni;
              }
              if (p_delta != delta) {
                const ValueId new_next =
                    insert_op_at(r_body, y_oi, /*after=*/false, [&] {
                      return b.binary(is_sub ? BinaryOp::Sub : BinaryOp::Add,
                                      acc, p_delta);
                    });
                m.operands[m.op(y_oi).first_in + (uint32_t)j] = new_next;
              }
              res = v;
            }
          }
        }
      }
    }

    if (!handled && is_drop(v)) {
      res = ValueId{};
    }

    memo_vec[vidx] = {res, true};
    return res;
  };

  const ValueId final_res = prune(prune, result, uses_of(result) <= 1);

  // Sweep pure dead math ops in root_r[start_op..) after additive pruning.
  // Never remove any op with kEffect, kKeepUnread, kMayThrow,
  // kTraitSideEffect, or kTraitMayThrow; proven-safe normalizing-constant math
  // (e.g. OP_LCHOOSE, BinaryOp::Lbeta under dominating domain guards) is
  // cleared by prove_no_throw and removed by DCE.
  auto has_side_effect = [&](auto&& self, OpId oi) -> bool {
    const Op op = m.op(oi);
    if ((op.flags & (kEffect | kKeepUnread | kMayThrow)) != 0 ||
        (op_traits(op.kind).traits & (kTraitSideEffect | kTraitMayThrow)) != 0)
      return true;
    for (int k = 0; k < op.n_regions; ++k) {
      for (OpId sub : m.region(op.region_id(k)).ops) {
        if (self(self, sub)) return true;
      }
    }
    return false;
  };
  std::vector<uint8_t> live(n_local, 0);
  std::vector<uint8_t> live_new;
  auto mark_live = [&](ValueId lv) {
    if (lv.v >= new_vid_base) {
      const size_t ni = static_cast<size_t>(lv.v - new_vid_base);
      if (ni >= live_new.size()) live_new.resize(ni + 1, 0);
      live_new[ni] = 1;
      return;
    }
    const size_t idx = idx_of(lv);
    if (idx < n_local) live[idx] = 1;
  };
  auto is_live = [&](ValueId lv) -> bool {
    if (lv.v >= new_vid_base) {
      const size_t ni = static_cast<size_t>(lv.v - new_vid_base);
      return ni < live_new.size() && live_new[ni] != 0;
    }
    const size_t idx = idx_of(lv);
    return idx < n_local && live[idx] != 0;
  };
  if (final_res.valid()) mark_live(final_res);
  auto mark_inputs = [&](auto&& self, OpId oi) -> void {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k) mark_live(m.in(op, k));
    for (int k = 0; k < op.n_regions; ++k) {
      for (OpId sub : m.region(op.region_id(k)).ops) self(self, sub);
    }
  };
  auto& rops = m.region(root_r).ops;
  std::vector<uint8_t> keep_op(rops.size() - start_op, 0);
  for (size_t i = rops.size(); i > start_op; --i) {
    const OpId oi = rops[i - 1];
    const Op op = m.op(oi);
    bool needed = has_side_effect(has_side_effect, oi);
    for (int j = 0; !needed && j < op.n_out; ++j) {
      if (is_live(m.out(op, j))) needed = true;
    }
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

std::optional<Val> Lowerer::stdlib_call(const mir::Expr& e,
                                        const mir::FunDef& f,
                                        bool elementwise) {
  if (f.arg_names.size() != e.args.size())
    refuse("call of " + f.name + " with the wrong number of arguments");
  check_inline_depth();
  StdlibContext context;
  context.idx = known_scalar(0, true);
  std::vector<Val> args;
  std::vector<bool> vars;
  // For an elementwise call, the containers' shape, which the result takes.
  std::optional<Val> shape;
  for (size_t k = 0; k < e.args.size(); ++k) {
    Val v = expr(e.args[k]);
    if (!v.scalar()) {
      context.any_empty = context.any_empty || v.len == 0;
      if (elementwise) {
        // Containers of different extents: Stan Math's size check rejects
        // the call (stdlib_overload).
        if (shape && (shape->len != v.len || shape->rows != v.rows ||
                      shape->cols != v.cols || shape->dims != v.dims))
          return std::nullopt;
        if (!shape) shape = v;
        v.kind = ViewKind::Vector;
        v.leaf = ViewKind::Flat;
        v.dims.clear();
        v.rows = v.cols = 0;
      }
    }
    if (v.is_int && f.arg_views[k].leaf != mir::UnsizedLeaf::Int)
      v = to_real(v);
    vars.push_back(!v.is_int && autodiff(e.args[k]));
    args.push_back(std::move(v));
  }
  const bool propto = propto_active(e);
  // The stdlib's functions call each other, not the model's.
  struct Scope {
    Lowerer& l;
    const FunMap* funs;
    Scope(Lowerer& lowerer, StdlibContext c, const std::string& name)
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
  std::optional<mir::FunDef> check_only;
  // A @grad function's checks are in vg, which its body only calls.
  if (propto && !any_var && !shape && !f.grad_fn())
    check_only = mir::density_check_only_prefix(f);
  const mir::FunDef& target_f = check_only ? *check_only : f;
  std::optional<Val> out =
      check_only ? std::nullopt : custom_vjp_call(f, args, vars, propto);
  if (!out) {
    struct TempMirGuard {
      int& depth;
      bool active;
      TempMirGuard(int& d, bool on) : depth(d), active(on) {
        if (active) ++depth;
      }
      ~TempMirGuard() {
        if (active) --depth;
      }
    } temp_guard(temp_mir_depth_, check_only.has_value());
    out = function_body(target_f, args, vars, propto);
  }
  if (!out) refuse(f.name + " returned no value");
  if (propto && !shape) prune_propto_scalar(start_op, args, vars, &*out);
  if (!shape) return *out;
  Val r = *shape;
  r.v = out->v;
  r.is_int = false;
  r.known = out->known;
  r.kv = out->kv;
  return r;
}

ValueId Lowerer::stdlib_part(const mir::FunDef& f, const StdlibPartCall& call) {
  if (call.args.size() != f.arg_names.size())
    refuse(f.name + " with the wrong number of arguments");
  StdlibContext context;
  context.idx = known_scalar(0, true);
  if (call.idx.valid()) {
    context.idx = Val{};
    context.idx.is_int = true;
    context.idx.v = call.idx;
  }
  std::vector<Val> args;
  std::vector<bool> vars;
  for (size_t k = 0; k < call.args.size(); ++k) {
    const bool int_formal = f.arg_views[k].leaf == mir::UnsizedLeaf::Int;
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
  const std::optional<Val> out = function_body(f, args, vars, call.propto);
  stdlib_context_.pop_back();
  --stdlib_depth_;
  if (f.results.empty()) return ValueId{};
  if (!out) refuse(f.name + " returned no value");
  ValueId res = materialize(*out);
  if (call.propto && m_.type(res).size() == 1 &&
      m_.type(res).elem == Elem::F64) {
    std::vector<std::pair<ValueId, uint32_t>> seed_deps;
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

Val Lowerer::stdlib_intrinsic_call(const mir::Expr& e) {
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
    if (a.kind != ViewKind::Matrix || a.rows != a.cols)
      refuse("ldlt_d of a matrix that is not square");
    Val out;
    out.kind = ViewKind::Vector;
    out.len = a.rows;
    if (a.known) {
      out.kv.resize(static_cast<size_t>(a.rows));
      stdlib_ldlt_d(a.kv.data(), a.rows, out.kv.data());
      out.known = true;
      return out;
    }
    // A check reads it: no derivative.
    return kernel(OP_LDLT_D, {a}, out, 0, 0, {(int32_t)a.rows}, e.name);
  }
  refuse("stdlib intrinsic " + e.name + " with " +
         std::to_string(e.args.size()) + " arguments");
}

Val Lowerer::user_call(const mir::Expr& e, const mir::FunDef& f,
                       bool void_call) {
  if (f.arg_names.size() != e.args.size())
    refuse("call of " + f.name + " with the wrong number of arguments");
  check_inline_depth();
  std::vector<Val> args;
  std::vector<bool> vars;
  std::map<std::string, mir::Expr> formal_exprs;
  for (size_t k = 0; k < e.args.size(); ++k) {
    const mir::Expr& a = e.args[k];
    args.push_back(expr(a));
    vars.push_back(!args.back().is_int && autodiff(a));
    // A data actual: a data name, or an expression of the caller's data
    // formals (`2 * c` where c is one), which literalize_locals rewrites
    // into data names.
    if (a.data_only || !autodiff(a)) {
      mir::Expr literal = a;
      if (literalize_locals(&literal))
        formal_exprs.emplace(f.arg_names[k], std::move(literal));
    }
  }
  pending_formal_exprs_ = std::move(formal_exprs);
  const bool propto = frame().propto && mir::inherits_propto(e);
  const bool any_var =
      std::any_of(vars.begin(), vars.end(), [](bool v) { return v; });
  std::optional<mir::FunDef> check_only;
  if (stdlib_depth_ > 0 && propto && !any_var && !void_call && !f.grad_fn())
    check_only = mir::density_check_only_prefix(f);
  // A @vectorize density with propto runs its lowered SSA body through
  // prune_additive_terms to drop additive terms that read no autodiff argument
  // while preserving non-finite support guards and throwing/side-effect checks.
  const bool prune_user = !check_only && propto && e.fn_propto &&
                          stdlib_depth_ == 0 && mir::propto_user_density(f) &&
                          vars.size() <= 32;
  const mir::FunDef& target_f = check_only ? *check_only : f;
  const size_t start_op = m_.region(b_.current_region()).ops.size();
  std::optional<Val> out =
      check_only ? std::nullopt : custom_vjp_call(f, args, vars, propto);
  if (!out) {
    struct TempMirGuard {
      int& depth;
      bool active;
      TempMirGuard(int& d, bool on) : depth(d), active(on) {
        if (active) ++depth;
      }
      ~TempMirGuard() {
        if (active) --depth;
      }
    } temp_guard(temp_mir_depth_, check_only.has_value());
    out = function_body(target_f, args, vars, propto);
    if (prune_user && !void_call && out)
      prune_propto_scalar(start_op, args, vars, &*out);
  }
  if (void_call) return known_scalar(0, true);
  if (!out) refuse(f.name + " returned no value");
  return *out;
}

Val Lowerer::grad_call(const mir::FunDef& f, const std::string& vg_name,
                       const std::vector<Val>& args,
                       const std::vector<bool>& vars, bool propto) {
  // stanc3's rule: the arguments that are neither data nor integers take a
  // partial, and vg returns the value and then one partial per such
  // argument, in order.
  std::vector<size_t> diff;
  bool any_var = false;
  for (size_t k = 0; k < f.arg_views.size(); ++k) {
    if (f.arg_data_only[k] || f.arg_views[k].leaf == mir::UnsizedLeaf::Int)
      continue;
    diff.push_back(k);
    any_var = any_var || vars[k];
  }
  const mir::FunDef* vg = nullptr;
  for (const auto& [key, def] : *funs_) {
    if (def->name != vg_name || def->arg_views.size() != f.arg_views.size())
      continue;
    bool same = true;
    for (size_t k = 0; same && k < f.arg_views.size(); ++k)
      same = def->arg_views[k].depth == f.arg_views[k].depth &&
             def->arg_views[k].leaf == f.arg_views[k].leaf;
    if (same) vg = def;
  }
  if (vg == nullptr || vg->results.size() != 1 + diff.size())
    refuse(f.name + ": no definition of its @grad function " + vg_name +
           " takes these argument types");
  // The derivative leaves through the CustomVjp. write_array, a call inside
  // a @vjp primal or pullback (pullback_depth_), and a call with no active
  // argument need only the value. So does a user function in a solver
  // callback, whose reverse sweeps then differentiate vg's value, as
  // CmdStan does (a user @vjp is refused there).
  const bool pullback =
      any_var && !opts.in_write_array && pullback_depth_ == 0 &&
      !(m_.functions[fn_].role == FunctionRole::Callback && stdlib_depth_ == 0);
  struct Depth {
    int& d;
    bool on;
    Depth(int& depth, bool active) : d(depth), on(active) {
      if (on) ++d;
    }
    ~Depth() {
      if (on) --d;
    }
  };
  // vg's formals may have other names than f's.
  std::map<std::string, mir::Expr> formal_exprs;
  for (size_t k = 0; k < f.arg_names.size(); ++k) {
    auto it = pending_formal_exprs_.find(f.arg_names[k]);
    if (it != pending_formal_exprs_.end())
      formal_exprs.emplace(vg->arg_names[k], std::move(it->second));
  }
  pending_formal_exprs_ = std::move(formal_exprs);
  {
    const Depth depth(pullback_depth_, pullback);
    const uint32_t first = (uint32_t)m_.num_ops();
    function_body(*vg, args, vars, propto);
    grad_values_.bodies.emplace_back(first, (uint32_t)m_.num_ops());
  }
  std::vector<Val> out = results_;
  if (out.size() != 1 + diff.size())
    refuse(vg_name + ", the @grad function of " + f.name +
           ", returned no tuple");
  if (out[0].is_int) refuse(f.name + ": @grad of an integer result");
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
  std::vector<ValueId> ins, partial;
  for (size_t j = 0; j < diff.size(); ++j) {
    if (!vars[diff[j]]) continue;
    ValueId x = materialize(args[diff[j]]);
    if (m_.type(x).elem != Elem::F64) x = b_.cast(CastOp::ToF64, x);
    ins.push_back(x);
    partial.push_back(materialize(out[1 + j]));
  }
  const RegionId parent = b_.current_region();
  const RegionId pr{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  Type t = m_.type(z);
  t.flags = 0;
  const ValueId dy = b_.new_value(t);
  m_.region(pr).args.push_back(dy);
  b_.set_region(pr);
  // Each adjoint is dy * p, except that dy = 0 gives 0 whatever p is (no
  // NaN from 0 * inf): the gradient does not depend on whether the passes
  // removed a call whose value nothing reads.
  std::vector<ValueId> dx;
  const ValueId zero = b_.constant(0.0);
  for (const ValueId p : partial) {
    // A 0-element container partial keeps its empty shape (wider() would
    // otherwise widen an empty tensor against the scalar 0.0 / dy).
    if (m_.type(p).size() == 0) {
      dx.push_back(m_.type(p).elem == Elem::F64 ? p
                                                : b_.cast(CastOp::ToF64, p));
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
  Val v = out[0];
  v.known = false;
  v.kv.clear();
  v.v = y;
  return v;
}

std::optional<Val> Lowerer::custom_vjp_call(const mir::FunDef& f,
                                            const std::vector<Val>& args,
                                            const std::vector<bool>& vars,
                                            bool propto) {
  if (const std::string* vg_name = f.grad_fn())
    return grad_call(f, *vg_name, args, vars, propto);
  const std::string* g_name = f.vjp_fn();
  // write_array and a pullback take no derivative, so the primal alone
  // serves; so does a primal that another primal calls, whose results no
  // derivative leaves.
  if (g_name == nullptr || opts.in_write_array || pullback_depth_ > 0 ||
      f.results.empty())
    return std::nullopt;
  // A primal that adds to target or to the Jacobian would have those terms
  // differentiated through its body, while its result takes the pullback.
  const auto ends_with = [&](std::string_view suffix) {
    return f.name.size() >= suffix.size() &&
           std::string_view(f.name).substr(f.name.size() - suffix.size()) ==
               suffix;
  };
  if (ends_with("_lp") || ends_with("_jacobian"))
    refuse("@vjp function '" + f.name +
           "' adds to target or to the Jacobian, which a pullback cannot "
           "differentiate");
  // stanc3's rule: the arguments that are neither data nor integers take
  // an adjoint, and g returns one per such argument, in order.
  std::vector<size_t> diff;
  bool any_var = false;
  for (size_t k = 0; k < f.arg_views.size(); ++k) {
    if (f.arg_data_only[k] || f.arg_views[k].leaf == mir::UnsizedLeaf::Int)
      continue;
    diff.push_back(k);
    any_var = any_var || vars[k];
  }
  if (!any_var) return std::nullopt;
  // A user @vjp stays refused in a solver callback. A stdlib density that
  // reaches @vjp (normal_lcdf, std_normal_lcdf) is inlined there like any
  // other call, and the callback's reverse sweeps run its pullback, so it
  // keeps Stan Math's derivative (test_stdlib_custom_vjp's ODE case).
  if (m_.functions[fn_].role == FunctionRole::Callback && stdlib_depth_ == 0 &&
      callback_values_only_)
    return std::nullopt;
  std::vector<mir::UnsizedView> g_views = f.arg_views;
  g_views.insert(g_views.end(), f.results.begin(), f.results.end());
  g_views.insert(g_views.end(), f.results.begin(), f.results.end());
  const mir::FunDef* g = nullptr;
  for (const auto& [key, def] : *funs_) {
    if (def->name != *g_name || def->arg_views.size() != g_views.size())
      continue;
    bool same = true;
    for (size_t k = 0; same && k < g_views.size(); ++k)
      same = def->arg_views[k].depth == g_views[k].depth &&
             def->arg_views[k].leaf == g_views[k].leaf;
    if (same) g = def;
  }
  if (g == nullptr || g->results.size() != diff.size())
    refuse(f.name + ": no definition of its @vjp function " + *g_name +
           " takes these argument types");

  // The primal, inline: its values, which the model reads, and no
  // derivative (the CustomVjp's activity starts at its arguments). It keeps
  // the formal expressions that user_call found, as a plain call would.
  // A @vjp call inside it takes no pullback: no derivative leaves z.
  struct Depth {
    int& d;
    explicit Depth(int& depth) : d(depth) { ++d; }
    ~Depth() { --d; }
  };
  std::optional<Val> primal;
  {
    const Depth depth(pullback_depth_);
    primal = function_body(f, args, vars, propto);
  }
  std::vector<Val> z = f.results.size() > 1 ? results_ : std::vector<Val>{};
  if (f.results.size() == 1) {
    if (!primal) refuse(f.name + " returned no value");
    z.push_back(*primal);
  }
  std::vector<ValueId> zv;
  for (const Val& v : z) {
    if (v.is_int) refuse(f.name + ": @vjp of an integer result");
    zv.push_back(materialize(v));
  }

  // The pullback: g(args..., z..., dy...) over the outputs' adjoints, as
  // plain values.
  const RegionId parent = b_.current_region();
  const RegionId pr{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  std::vector<Val> g_args = args;
  for (const Val& v : z) {
    Val c = v;
    c.known = false;
    c.kv.clear();
    c.v = materialize(v);
    g_args.push_back(c);
  }
  for (size_t k = 0; k < z.size(); ++k) {
    Type t = m_.type(zv[k]);
    t.flags = 0;
    const ValueId dy = b_.new_value(t);
    m_.region(pr).args.push_back(dy);
    Val d = z[k];
    d.known = false;
    d.kv.clear();
    d.v = dy;
    g_args.push_back(d);
  }
  b_.set_region(pr);
  std::optional<Val> g_out;
  {
    const Depth depth(pullback_depth_);
    pending_formal_exprs_.clear();
    g_out = function_body(*g, g_args, std::vector<bool>(g_args.size(), false),
                          false);
  }
  std::vector<Val> dx = g->results.size() > 1 ? results_ : std::vector<Val>{};
  if (g->results.size() == 1) {
    if (!g_out) refuse(*g_name + " returned no value");
    dx.push_back(*g_out);
  }
  std::vector<ValueId> dxv;
  for (const Val& v : dx) dxv.push_back(materialize(v));
  b_.emit(OpKind::Yield, 0, dxv, {});
  b_.set_region(parent);
  // The reverse sweep runs the pullback once for each gradient: it may
  // compute, and nothing else.
  std::vector<RegionId> stack{pr};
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
  std::vector<ValueId> ins;
  for (size_t k : diff) {
    ValueId x = materialize(args[k]);
    if (m_.type(x).elem != Elem::F64) x = b_.cast(CastOp::ToF64, x);
    ins.push_back(x);
  }
  ins.insert(ins.end(), zv.begin(), zv.end());
  std::vector<ValueId> outs;
  std::vector<Val> ys;
  for (size_t k = 0; k < z.size(); ++k) {
    Type t = m_.type(zv[k]);
    t.flags = kStaticVar;
    outs.push_back(b_.new_value(t));
    Val y = z[k];
    y.known = false;
    y.kv.clear();
    y.v = outs.back();
    ys.push_back(y);
  }
  b_.emit(OpKind::CustomVjp, 0, ins, outs, (uint32_t)diff.size(), 0, 0, 1, pr);
  if (f.results.size() > 1) results_ = ys;
  return ys.front();
}

void Lowerer::lower_body_with_seeding(const mir::FunDef& f, size_t scope_base) {
  struct OpenSnap {
    Lowerer& L;
    std::unique_ptr<LoopSnapshot> at;
    ~OpenSnap() {
      if (!at) return;
      L.release_scopes();
      if (--L.open_snapshots_ == 0) L.value_set_log_.clear();
    }
  } snap{*this, std::make_unique<LoopSnapshot>(take_snapshot())};
  ++open_snapshots_;
  std::vector<std::optional<Val>> seeded(f.results.size());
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
          refuse("could not determine return shape of " + f.name);
        seeded[slot] = shape;
        progressed = true;
      }
      if (!progressed) refuse("could not determine return shape of " + f.name);
      restore_snapshot(*snap.at);
    }
  }
}

std::optional<Val> Lowerer::function_body(const mir::FunDef& f,
                                          const std::vector<Val>& args,
                                          const std::vector<bool>& arg_var,
                                          bool propto, const Val* result) {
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
    if (view.depth == 0 && (view.leaf == mir::UnsizedLeaf::Real ||
                            view.leaf == mir::UnsizedLeaf::Int))
      bind(result_key(k),
           filler(known_scalar(0, view.leaf == mir::UnsizedLeaf::Int)), false);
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
  std::optional<Val> out;
  if (const Binding* r = find_local(kResult)) out = r->val;
  results_.clear();
  for (size_t k = 0; f.results.size() > 1 && k < f.results.size(); ++k) {
    const Binding* r = find_local(result_key(k));
    if (!r) refuse(f.name + " returned no value");
    results_.push_back(r->val);
  }
  scopes_.resize(fr.scope_base);
  frames_.pop_back();
  return out;
}

// min and max. An int pair selects; a container reduces as extremum_value
// does: the first extremum wins, and a NaN element of values without
// autodiff gives NaN (kExtremaPropagateNan), where a Matrix<var> counts a
// NaN only as its first value. The reverse rule sends the adjoint to the
// element selected. Known values fold the same way.
Val Lowerer::extrema(const mir::Expr& e, const mir::ExtremaCall& call) {
  const bool maximum = call.kind == mir::ExtremaKind::Max;
  if (call.surface == mir::ExtremaSurface::IntPair) {
    const Val a = expr(e.args[0]), b = expr(e.args[1]);
    if (!a.scalar() || !b.scalar()) refuse(e.name + " of an int pair");
    if (a.known && b.known)
      return known_scalar(
          maximum ? std::max(a.kv[0], b.kv[0]) : std::min(a.kv[0], b.kv[0]),
          true);
    const ValueId x = materialize(a), y = materialize(b);
    const ValueId lt = b_.cmp(CmpOp::Lt, x, y);
    Val r;
    r.is_int = true;
    r.v = maximum ? b_.select(lt, y, x) : b_.select(lt, x, y);
    const auto alo = int_lo_of(a), ahi = int_hi_of(a);
    const auto blo = int_lo_of(b), bhi = int_hi_of(b);
    if (maximum) {
      std::optional<int64_t> nlo, nhi;
      if (alo && blo)
        nlo = std::max(*alo, *blo);
      else if (alo)
        nlo = *alo;
      else if (blo)
        nlo = *blo;
      if (ahi && bhi) nhi = std::max(*ahi, *bhi);
      set_int_bounds(&r, nlo, nhi);
    } else {
      std::optional<int64_t> nlo, nhi;
      if (alo && blo) nlo = std::min(*alo, *blo);
      if (ahi && bhi)
        nhi = std::min(*ahi, *bhi);
      else if (ahi)
        nhi = *ahi;
      else if (bhi)
        nhi = *bhi;
      set_int_bounds(&r, nlo, nhi);
    }
    return r;
  }
  const bool integer = call.surface == mir::ExtremaSurface::IntArray;
  const Val a = expr(e.args[0]);
  if (a.scalar()) refuse(e.name + " of a scalar");
  if (a.len == 0) {
    if (integer) {
      // stan::math::max/min's check_nonzero_size.
      deferred_error(MessageError::InvalidArgument,
                     e.name +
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
  if (!integer && law == 0 && a.len == 2) {
    const ValueId av = materialize(a);
    const ValueId x0 = b_.extract(av, {b_.constant_i32(0)});
    const ValueId x1 = b_.extract(av, {b_.constant_i32(1)});
    const ValueId cond = b_.cmp(maximum ? CmpOp::Gt : CmpOp::Lt, x1, x0);
    Val r;
    r.v = b_.select(cond, x1, x0);
    return r;
  }
  Val r;
  r.is_int = integer;
  r.v = b_.reduce_extremum(op, materialize(a), law);
  if (integer) r.v = b_.cast(CastOp::ToI32, r.v);
  return r;
}

// The transforms that Stan exposes as functions (`lower_bound_jacobian`,
// `simplex_constrain`, ...): the graph's declaration kernels, with the log
// Jacobian as their second output. `_jacobian` adds it to the target.
Val Lowerer::view_mismatch(const mir::Expr& e, const Val& a, const Val& b) {
  const char* matrix_operator =
      e.name == "Plus__" || e.name == "add"                ? "add"
      : e.name == "Minus__" || e.name == "subtract"        ? "subtract"
      : e.name == "EltTimes__" || e.name == "elt_multiply" ? "elt_multiply"
      : e.name == "EltDivide__" || e.name == "elt_divide"  ? "elt_divide"
                                                           : nullptr;
  const auto extents = [](const Val& v) -> std::pair<int64_t, int64_t> {
    if (v.kind == ViewKind::Matrix) return {v.rows, v.cols};
    if (v.kind == ViewKind::RowVector) return {1, v.len};
    return {v.len, 1};
  };
  if (e.args.size() == 2 && a.kind != ViewKind::Array &&
      b.kind != ViewKind::Array && !a.scalar() && !b.scalar()) {
    // The rev overloads of add and subtract name their arguments a and b;
    // matrix operators use m1/m2; vectorized binary functions use
    // "Binary function: x (...) and y (...)".
    const auto [ra, ca] = extents(a);
    const auto [rb, cb] = extents(b);
    if (matrix_operator) {
      const std::string op = matrix_operator;
      const bool rev = (var_operand(e.args[0]) || var_operand(e.args[1])) &&
                       (op == "add" || op == "subtract");
      deferred_error(MessageError::InvalidArgument,
                     op + ": " + (rev ? "a" : "m1") + " (" +
                         std::to_string(ra) + ", " + std::to_string(ca) +
                         ") and " + (rev ? "b" : "m2") + " (" +
                         std::to_string(rb) + ", " + std::to_string(cb) +
                         ") must match in size");
      return a;
    }
    deferred_error(MessageError::InvalidArgument,
                   "Binary function: x (" + std::to_string(ra) + ", " +
                       std::to_string(ca) + ") and y (" + std::to_string(rb) +
                       ", " + std::to_string(cb) + ") must match in size");
    return a;
  }
  refuse(e.name + " on different logical views");
}

// Stan Math has no reverse-mode overloads for lb_free, ub_free, lub_free
// and offset_multiplier_free: their `log(y - lb)` is ordinary var
// arithmetic, so the elementwise composition is the reference. Each runs
// its argument check first. An infinite bound that is known now makes the
// one-sided transforms the identity and turns lub_free into the other
// one-sided form, as in Stan Math.
Val Lowerer::free_bound(const mir::Expr& e, const CallableTransformSpec& tr) {
  std::vector<Val> a;
  for (const mir::Expr& x : e.args) a.push_back(to_real(expr(x)));
  size_t shape_src = 0;
  if (a[0].scalar())
    for (size_t k = 1; k < a.size(); ++k)
      if (!a[k].scalar()) {
        shape_src = k;
        break;
      }
  const int64_t n = a[shape_src].scalar() ? 1 : a[shape_src].len;
  for (const Val& x : a)
    if ((x.scalar() ? 1 : x.len) != 1 && (x.scalar() ? 1 : x.len) != n)
      refuse(e.name + ": bound is neither one value nor one per element");
  if (a[0].scalar() && !a[shape_src].scalar()) {
    Val y = a[shape_src];
    y.is_int = false;
    y.known = a[0].known;
    if (n == 0) {
      y.kv.clear();
      y.v = ValueId{};
      y.known = true;
    } else if (y.known) {
      y.kv.assign((size_t)n, a[0].kv[0]);
      y.v = ValueId{};
    } else {
      y.kv.clear();
      y.v = b_.broadcast(materialize(a[0]), Type::vec((int32_t)n));
    }
    a[0] = std::move(y);
  }
  constexpr double inf = std::numeric_limits<double>::infinity();
  // True or false when the bound is known to be infinite everywhere or
  // nowhere; nullopt when only some elements are or the bound is unknown.
  const auto infinite = [&](size_t k, double value) -> std::optional<bool> {
    if (!a[k].known) return std::nullopt;
    const auto hits = std::count(a[k].kv.begin(), a[k].kv.end(), value);
    if (hits == 0) return false;
    if (hits == (long)a[k].kv.size()) return true;
    return std::nullopt;
  };
  uint16_t opcode = tr.opcode;
  std::optional<bool> lb_inf = false, ub_inf = false;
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
    spec->bound_is_scalar = bound.scalar() || bound.len == 1;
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
    if (!a[0].scalar() && a[0].len == 0) return a[0];
    const bool is_scalar = a[0].scalar();
    const Type vt = is_scalar ? Type::scalar() : Type::vec((int32_t)n);
    const auto make_val = [&](ValueId v) {
      Val out = a[0];
      out.known = false;
      out.kv.clear();
      out.is_int = false;
      out.v = v;
      return out;
    };
    const auto const_v = [&](double c) {
      return is_scalar ? b_.constant(c) : b_.broadcast(b_.constant(c), vt);
    };
    const ValueId yv = materialize(a[0]);
    const ValueId zero_v = const_v(0.0);
    const ValueId neg_one_v = const_v(-1.0);
    const ValueId pos_one_v = const_v(1.0);
    switch (opcode) {
      case OP_CONSTRAIN_LOWER: {
        const ValueId lbv = materialize(a[1]);
        const ValueId li = b_.cmp(CmpOp::Eq, lbv, b_.constant(-inf));
        const ValueId safe_y = b_.select(li, zero_v, yv);
        check_val(OP_CHECK_LOWER, "lb_free: Lower bounded variable",
                  make_val(safe_y), a[1]);
        const ValueId safe_lb = b_.select(li, neg_one_v, lbv);
        const Val fin = elementwise_unary(
            UnaryOp::Log, 0, sub(make_val(safe_y), make_val(safe_lb)), false);
        return make_val(b_.select(li, yv, materialize(fin)));
      }
      case OP_CONSTRAIN_UPPER: {
        const ValueId ubv = materialize(a[1]);
        const ValueId ui = b_.cmp(CmpOp::Eq, ubv, b_.constant(inf));
        const ValueId safe_y = b_.select(ui, zero_v, yv);
        check_val(OP_CHECK_UPPER, "ub_free: Upper bounded variable",
                  make_val(safe_y), a[1]);
        const ValueId safe_ub = b_.select(ui, pos_one_v, ubv);
        const Val fin = elementwise_unary(
            UnaryOp::Log, 0, sub(make_val(safe_ub), make_val(safe_y)), false);
        return make_val(b_.select(ui, yv, materialize(fin)));
      }
      default: {  // OP_CONSTRAIN_LU
        const ValueId lbv = materialize(a[1]);
        const ValueId ubv = materialize(a[2]);
        const ValueId li = b_.cmp(CmpOp::Eq, lbv, b_.constant(-inf));
        const ValueId ui = b_.cmp(CmpOp::Eq, ubv, b_.constant(inf));
        const ValueId safe_y_chk = b_.select(li, b_.select(ui, zero_v, yv), yv);
        (void)kernel(OP_CHECK_LUB_FREE, {make_val(safe_y_chk), a[1], a[2]},
                     Val{}, 0, 0, {}, e.name);
        const ValueId y_lo = b_.select(li, zero_v, b_.select(ui, yv, zero_v));
        const ValueId lb_lo =
            b_.select(li, neg_one_v, b_.select(ui, lbv, neg_one_v));
        const Val lo_term = elementwise_unary(
            UnaryOp::Log, 0, sub(make_val(y_lo), make_val(lb_lo)), false);
        const ValueId y_hi = b_.select(li, b_.select(ui, zero_v, yv), zero_v);
        const ValueId ub_hi =
            b_.select(li, b_.select(ui, pos_one_v, ubv), pos_one_v);
        const Val hi_term = elementwise_unary(
            UnaryOp::Log, 0, sub(make_val(ub_hi), make_val(y_hi)), false);
        const ValueId y_lu = b_.select(li, zero_v, b_.select(ui, zero_v, yv));
        const ValueId lb_lu =
            b_.select(li, neg_one_v, b_.select(ui, neg_one_v, lbv));
        const ValueId ub_lu =
            b_.select(li, pos_one_v, b_.select(ui, pos_one_v, ubv));
        const Val lu_term = elementwise_unary(
            UnaryOp::Logit, 0,
            elementwise_binary(BinaryOp::Div,
                               sub(make_val(y_lu), make_val(lb_lu)),
                               sub(make_val(ub_lu), make_val(lb_lu)), 0, false),
            false);
        return make_val(b_.select(
            li, b_.select(ui, yv, materialize(hi_term)),
            b_.select(ui, materialize(lo_term), materialize(lu_term))));
      }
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
      std::vector<int32_t> rows;
      if (a[0].kind == ViewKind::Matrix) rows = {(int32_t)a[0].rows};
      (void)kernel(OP_CHECK_OFFSET_MULTIPLIER, {a[1], a[2]}, Val{}, 0, 0, rows,
                   e.name);
      return elementwise_binary(BinaryOp::Div, sub(a[0], a[1]), a[2], 0, false);
    }
  }
}

Val Lowerer::free_structured(const mir::Expr& e,
                             const CallableTransformSpec& tr) {
  const Val raw = to_real(expr(e.args[0]));
  ViewKind leaf = raw.kind;
  std::vector<int64_t> dims;
  if (raw.kind == ViewKind::Array) {
    dims = array_dims(raw);
    leaf = raw.leaf;
  } else if (raw.kind == ViewKind::Matrix) {
    dims = {raw.rows, raw.cols};
  } else if (raw.kind == ViewKind::Vector || raw.kind == ViewKind::RowVector) {
    dims = {raw.len};
  }
  if (leaf != ViewKind::Vector && leaf != ViewKind::Matrix)
    refuse(e.name + ": expected a vector or matrix");
  const size_t outer_rank = dims.size() - leaf_rank(leaf);
  int64_t batch = 1;
  for (size_t i = 0; i < outer_rank; ++i) batch *= dims[i];
  const bool in_matrix = leaf == ViewKind::Matrix;
  const int64_t in_rows = dims[outer_rank];
  const int64_t in_cols = in_matrix ? dims.back() : 0;
  if (!free_leaf_takes(tr.kind, in_matrix))
    refuse(e.name + ": invalid input container");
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
    deferred_error(MessageError::InvalidArgument, e.name + ": " + why);
  else if (math_refused)
    deferred_error(
        MessageError::Domain,
        tr.kind == CallableTransformKind::CovMatrix
            ? "cov_matrix_free: y rows must be positive, but is 0"
            : "cholesky_factor_free: columns of Cholesky factor must be "
              "positive, but is 0");
  Val out;
  out.len = batch * (out_matrix ? rows * cols : rows);
  if (outer_rank) {
    out.kind = ViewKind::Array;
    out.leaf = out_matrix ? ViewKind::Matrix : ViewKind::Vector;
    out.dims.assign(dims.begin(), dims.begin() + (long)outer_rank);
    out.dims.push_back(rows);
    if (out_matrix) {
      out.dims.push_back(cols);
      out.rows = rows;
      out.cols = cols;
    }
  } else if (out_matrix) {
    out.kind = ViewKind::Matrix;
    out.rows = rows;
    out.cols = cols;
  } else {
    out.kind = ViewKind::Vector;
  }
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

Val Lowerer::transform(const mir::Expr& e, const CallableTransformSpec& tr) {
  if (e.args.size() != tr.arity) refuse(e.name + ": wrong number of arguments");
  if (tr.direction == TransformDirection::Unconstrain)
    return tr.structured ? free_structured(e, tr) : free_bound(e, tr);
  std::vector<Val> args;
  Val out;
  std::vector<int32_t> idata;
  uint16_t opcode = tr.opcode;
  uint8_t variant = 0;
  if (!tr.structured) {
    for (const mir::Expr& a : e.args) {
      Val v = to_real(expr(a));
      if (v.is_bounded())
        refuse(e.name + ": bounded container is not supported");
      args.push_back(std::move(v));
    }
    size_t shape_src = 0;
    if (args[0].scalar())
      for (size_t k = 1; k < args.size(); ++k)
        if (!args[k].scalar()) {
          shape_src = k;
          break;
        }
    const int64_t n = args[shape_src].scalar() ? 1 : args[shape_src].len;
    for (const Val& a : args)
      if ((a.scalar() ? 1 : a.len) != 1 && (a.scalar() ? 1 : a.len) != n)
        refuse(e.name + ": bound is neither one value nor one per element");
    if (args[0].scalar() && !args[shape_src].scalar()) {
      Val x = args[shape_src];
      x.is_int = false;
      x.known = args[0].known;
      if (n == 0) {
        x.kv.clear();
        x.v = ValueId{};
        x.known = true;
      } else if (x.known) {
        x.kv.assign((size_t)n, args[0].kv[0]);
        x.v = ValueId{};
      } else {
        x.kv.clear();
        x.v = b_.broadcast(materialize(args[0]), Type::vec((int32_t)n));
      }
      args[0] = std::move(x);
    }
    out = args[0];
    if (tr.kind == CallableTransformKind::OffsetMultiplier &&
        out.kind == ViewKind::Matrix)
      idata = {(int32_t)out.rows};
  } else {
    const Val raw = to_real(expr(e.args[0]));
    if (raw.is_bounded())
      refuse(e.name + ": bounded container is not supported");
    args.push_back(raw);
    ViewKind leaf = raw.kind;
    std::vector<int64_t> dims;
    if (raw.kind == ViewKind::Array) {
      dims = raw.dims;
      leaf = raw.leaf;
    } else if (raw.kind == ViewKind::Matrix) {
      dims = {raw.rows, raw.cols};
    } else if (raw.kind == ViewKind::Vector ||
               raw.kind == ViewKind::RowVector) {
      dims = {raw.len};
    }
    const size_t rank = leaf_rank(leaf);
    if (rank == 0 || dims.size() < rank)
      refuse(e.name + ": first argument has an invalid container type");
    const size_t outer_rank = dims.size() - rank;
    int64_t batch = 1;
    for (size_t i = 0; i < outer_rank; ++i) batch *= dims[i];
    const int64_t raw_rows =
        leaf == ViewKind::Matrix ? dims[dims.size() - 2] : 0;
    const int64_t raw_cols = leaf == ViewKind::Matrix ? dims.back() : 0;
    int64_t rows = 0, cols = 0;
    ViewKind out_leaf = leaf;
    switch (tr.kind) {
      case CallableTransformKind::Ordered:
      case CallableTransformKind::PositiveOrdered:
      case CallableTransformKind::UnitVector:
        if (leaf != ViewKind::Vector) refuse(e.name + ": expected vector");
        rows = dims.back();
        break;
      case CallableTransformKind::Simplex:
        if (leaf != ViewKind::Vector) refuse(e.name + ": expected vector");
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
          refuse(e.name + ": expected vector or matrix");
        }
        break;
      case CallableTransformKind::StochasticColumn:
      case CallableTransformKind::StochasticRow:
        if (leaf != ViewKind::Matrix) refuse(e.name + ": expected matrix");
        rows = raw_rows + (tr.kind == CallableTransformKind::StochasticColumn);
        cols = raw_cols + (tr.kind == CallableTransformKind::StochasticRow);
        break;
      case CallableTransformKind::CholeskyFactorCorr:
      case CallableTransformKind::CorrMatrix:
      case CallableTransformKind::CovMatrix:
        if (leaf != ViewKind::Vector) refuse(e.name + ": expected vector");
        out_leaf = ViewKind::Matrix;
        rows = cols = int_of(e.args[1]);
        break;
      case CallableTransformKind::CholeskyFactorCov:
        if (leaf != ViewKind::Vector) refuse(e.name + ": expected vector");
        out_leaf = ViewKind::Matrix;
        rows = int_of(e.args[1]);
        cols = int_of(e.args[2]);
        break;
      default:
        refuse(e.name + ": invalid structured transform");
    }
    if (rows < 0 || cols < 0) refuse(e.name + ": negative result dimension");
    const int64_t inner_raw =
        leaf == ViewKind::Matrix ? raw_rows * raw_cols : dims.back();
    const int64_t inner_con = out_leaf == ViewKind::Matrix ? rows * cols : rows;
    out = Val{};
    out.len = batch * inner_con;
    if (outer_rank != 0) {
      out.kind = ViewKind::Array;
      out.leaf = out_leaf;
      out.dims.assign(dims.begin(), dims.begin() + (long)outer_rank);
      out.dims.push_back(rows);
      if (out_leaf == ViewKind::Matrix) {
        out.dims.push_back(cols);
        out.rows = rows;
        out.cols = cols;
      }
    } else if (out_leaf == ViewKind::Matrix) {
      out.kind = ViewKind::Matrix;
      out.rows = rows;
      out.cols = cols;
    } else {
      out.kind = out_leaf == ViewKind::RowVector ? ViewKind::RowVector
                                                 : ViewKind::Vector;
    }
    idata = {(int32_t)batch, (int32_t)inner_raw,
             (int32_t)(out_leaf == ViewKind::Matrix ? rows : inner_con)};
    if (out_leaf == ViewKind::Matrix) idata.push_back((int32_t)cols);
    if (opcode == OP_CONSTRAIN_UNIT_VECTOR && !autodiff(e.args[0]))
      variant = kUnitVectorChecksNorm;
  }
  out.known = false;
  out.kv.clear();
  out.is_int = false;
  std::vector<ValueId> ins;
  std::vector<int64_t> lens;
  for (const Val& a : args) {
    ins.push_back(materialize(a));
    lens.push_back(a.scalar() ? 1 : a.len);
  }
  const int64_t out_len = out.scalar() ? 1 : out.len;
  KernelSite site;
  if (!bind_kernel_site(opcode, variant, lens, out_len, std::move(idata),
                        nullptr, &site))
    refuse(e.name + ": graph kernel is unavailable");
  const uint32_t at = b_.add_site(std::move(site));
  const Type t = out.scalar() ? Type::scalar() : Type::vec((int32_t)out_len);
  const std::vector<ValueId> ys = b_.call_kernel(at, ins, {t, Type::scalar()});
  if (tr.direction == TransformDirection::Jacobian && !opts.in_write_array) {
    if (m_.functions[fn_].role == FunctionRole::Callback)
      refuse(e.name + ": a Jacobian term in a callback");
    jacobian_terms_ = true;
  }
  if (tr.direction == TransformDirection::Jacobian && !opts.in_write_array &&
      opts.include_jacobian) {
    Val jac = known_scalar(0.0, false);
    jac.known = false;
    jac.kv.clear();
    jac.v = ys[1];
    add_to_target(jac);
  }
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
  RegionValue value(const mir::Expr& e) override {
    return region_value(L_.expr(e));
  }
  bool autodiff(const mir::Expr& e) override { return L_.autodiff(e); }
  ValueId materialize(const RegionValue& v) override {
    return L_.materialize(from_region(v));
  }
  Builder& builder() override { return L_.builder(); }
  RegionValue kernel(uint16_t opcode, const std::vector<RegionValue>& args,
                     const OuterValue& out, uint8_t variant,
                     uint8_t adjoint_mask, std::vector<int32_t> idata,
                     std::shared_ptr<const void> udata,
                     const std::string& name) override {
    std::vector<Val> vals;
    for (const RegionValue& a : args) vals.push_back(from_region(a));
    return region_value(L_.kernel(opcode, vals, val_of(out), variant,
                                  adjoint_mask, std::move(idata), name,
                                  std::move(udata)));
  }
  bool literal(const mir::Expr& e, mir::Expr* out) override {
    *out = e;
    return L_.literalize_locals(out);
  }
  [[noreturn]] void refuse(const std::string& why) override { L_.refuse(why); }
  bool unreachable() const override { return L_.unreachable(); }
  bool values_only() const override { return L_.pullback_depth_ > 0; }

 private:
  Lowerer& L_;
};
}  // namespace

std::optional<int64_t> Lowerer::int_lo_of(const Val& v) const {
  if (!v.scalar() || !v.is_int) return std::nullopt;
  if (v.known) return (int64_t)v.kv[0];
  if (v.has_int_range() && v.int_lo() != kUnboundedLo) return v.int_lo();
  if (v.v.valid()) {
    if (v.v.v < value_sets_.size() && value_sets_[v.v.v] &&
        !value_sets_[v.v.v]->empty())
      return (int64_t)*value_sets_[v.v.v]->begin();
  }
  return std::nullopt;
}

std::optional<int64_t> Lowerer::int_hi_of(const Val& v) const {
  if (!v.scalar() || !v.is_int) return std::nullopt;
  if (v.known) return (int64_t)v.kv[0];
  if (v.has_int_range() && v.int_hi() != kUnboundedHi) return v.int_hi();
  if (v.v.valid()) {
    if (v.v.v < value_sets_.size() && value_sets_[v.v.v] &&
        !value_sets_[v.v.v]->empty())
      return (int64_t)*value_sets_[v.v.v]->rbegin();
  }
  return std::nullopt;
}

void Lowerer::refine_int_bounds(const mir::Expr& cond, bool negate) {
  if (cond.kind == mir::Expr::EAnd && cond.args.size() == 2 && !negate) {
    refine_int_bounds(cond.args[0], false);
    refine_int_bounds(cond.args[1], false);
    return;
  }
  if (cond.kind == mir::Expr::EOr && cond.args.size() == 2 && negate) {
    refine_int_bounds(cond.args[0], true);
    refine_int_bounds(cond.args[1], true);
    return;
  }
  if (cond.kind != mir::Expr::FunApp || cond.fn_lib != mir::Expr::Lib::StanLib)
    return;
  if (cond.name == "PNot__" && cond.args.size() == 1) {
    refine_int_bounds(cond.args[0], !negate);
    return;
  }
  if (cond.args.size() != 2) return;
  enum class Rel { Lt, Le, Gt, Ge, Eq, Ne };
  std::optional<Rel> rel;
  if (cond.name == "Less__")
    rel = Rel::Lt;
  else if (cond.name == "Leq__")
    rel = Rel::Le;
  else if (cond.name == "Greater__")
    rel = Rel::Gt;
  else if (cond.name == "Geq__")
    rel = Rel::Ge;
  else if (cond.name == "Equals__")
    rel = Rel::Eq;
  else if (cond.name == "NEquals__")
    rel = Rel::Ne;
  if (!rel) return;
  if (negate) {
    switch (*rel) {
      case Rel::Lt:
        rel = Rel::Ge;
        break;
      case Rel::Le:
        rel = Rel::Gt;
        break;
      case Rel::Gt:
        rel = Rel::Le;
        break;
      case Rel::Ge:
        rel = Rel::Lt;
        break;
      case Rel::Eq:
        rel = Rel::Ne;
        break;
      case Rel::Ne:
        rel = Rel::Eq;
        break;
    }
  }
  auto const_bound_lo = [&](const mir::Expr& e) -> std::optional<int64_t> {
    long v = 0;
    if (try_int(e, &v)) return (int64_t)v;
    if (e.kind == mir::Expr::Var)
      if (const Binding* b = lookup(e.name)) return int_lo_of(b->val);
    return std::nullopt;
  };
  auto const_bound_hi = [&](const mir::Expr& e) -> std::optional<int64_t> {
    long v = 0;
    if (try_int(e, &v)) return (int64_t)v;
    if (e.kind == mir::Expr::Var)
      if (const Binding* b = lookup(e.name)) return int_hi_of(b->val);
    return std::nullopt;
  };
  auto apply = [&](const std::string& nm, Rel r, const mir::Expr& other) {
    Binding* b = find_local(nm);
    if (!b || !b->val.scalar() || !b->val.is_int || b->val.known) return;
    switch (r) {
      case Rel::Lt:
        if (auto hi = const_bound_hi(other); hi && *hi > INT64_MIN)
          tighten_int_hi(&b->val, *hi - 1);
        break;
      case Rel::Le:
        if (auto hi = const_bound_hi(other)) tighten_int_hi(&b->val, *hi);
        break;
      case Rel::Gt:
        if (auto lo = const_bound_lo(other); lo && *lo < INT64_MAX)
          tighten_int_lo(&b->val, *lo + 1);
        break;
      case Rel::Ge:
        if (auto lo = const_bound_lo(other)) tighten_int_lo(&b->val, *lo);
        break;
      case Rel::Eq:
        if (auto lo = const_bound_lo(other)) tighten_int_lo(&b->val, *lo);
        if (auto hi = const_bound_hi(other)) tighten_int_hi(&b->val, *hi);
        break;
      case Rel::Ne:
        break;
    }
  };
  auto flip = [](Rel r) {
    switch (r) {
      case Rel::Lt:
        return Rel::Gt;
      case Rel::Le:
        return Rel::Ge;
      case Rel::Gt:
        return Rel::Lt;
      case Rel::Ge:
        return Rel::Le;
      default:
        return r;
    }
  };
  if (cond.args[0].kind == mir::Expr::Var)
    apply(cond.args[0].name, *rel, cond.args[1]);
  if (cond.args[1].kind == mir::Expr::Var)
    apply(cond.args[1].name, flip(*rel), cond.args[0]);
}

ValueId Lowerer::check_bounded_dim(ValueId d, int64_t cap, const char* label) {
  const ValueId bad =
      b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, d, b_.constant_i32(0)),
                b_.cmp(CmpOp::Gt, d, b_.constant_i32((int32_t)cap)));
  return b_.if_else(
      bad,
      [&] {
        MessageSpec spec;
        spec.error = MessageError::Domain;
        spec.chunks = {std::string(label) + " is ",
                       ", but must be between 0 and " + std::to_string(cap)};
        MessageShape sh;
        sh.integer = true;
        spec.shapes = {sh};
        b_.message(OpKind::Reject, spec, {d});
        return std::vector<ValueId>{d};
      },
      [&] { return std::vector<ValueId>{d}; })[0];
}

ValueId Lowerer::active_rows(const Val& v) {
  if (v.rt_rows().valid()) return v.rt_rows();
  return b_.constant_i32(
      (int32_t)(v.kind == ViewKind::Matrix ? v.rows : v.len));
}

ValueId Lowerer::active_cols(const Val& v) {
  if (v.rt_cols().valid()) return v.rt_cols();
  return b_.constant_i32((int32_t)(v.kind == ViewKind::Matrix ? v.cols : 1));
}

ValueId Lowerer::active_len(const Val& v) {
  if (v.kind == ViewKind::Matrix) {
    if (!v.is_bounded()) return b_.constant_i32((int32_t)v.len);
    return b_.binary(BinaryOp::IMul, active_rows(v), active_cols(v));
  }
  return active_rows(v);
}

Val Lowerer::bounded_zero_container(ViewKind kind, ViewKind leaf, int64_t max_r,
                                    int64_t max_c, int64_t max_len,
                                    std::vector<int64_t> dims, bool is_int,
                                    ValueId rt_r, ValueId rt_c) {
  Val out;
  out.kind = kind;
  out.leaf = leaf;
  out.rows = max_r;
  out.cols = max_c;
  out.len = max_len;
  out.dims = std::move(dims);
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
  Val out =
      bounded_zero_container(kind, ViewKind::Flat, 0, 0, cap,
                             kind == ViewKind::Array ? std::vector<int64_t>{cap}
                                                     : std::vector<int64_t>{},
                             is_int, len, ValueId{});
  if (cap == 0) return out;
  const ValueId bv = materialize(base);
  const ValueId is_nonempty = b_.cmp(CmpOp::Gt, len, b_.constant_i32(0));
  out.v = b_.if_else(
      is_nonempty,
      [&] {
        const ValueId nm1 = b_.binary(BinaryOp::ISub, len, b_.constant_i32(1));
        return std::vector<ValueId>{b_.for_loop(
            b_.constant_i32(0), nm1, {out.v},
            [&](ValueId k, const std::vector<ValueId>& carried) {
              const ValueId src_i = b_.binary(BinaryOp::IAdd, lo0, k);
              const ValueId elem = b_.extract(bv, {src_i});
              return std::vector<ValueId>{b_.insert(carried[0], {k}, elem)};
            })[0]};
      },
      [&] { return std::vector<ValueId>{out.v}; })[0];
  return out;
}

Val Lowerer::make_bounded_matrix(const Val& base, ValueId r0, ValueId c0,
                                 ValueId rt_r, ValueId rt_c, int64_t max_r,
                                 int64_t max_c) {
  const int64_t max_len = max_r * max_c;
  Val out = bounded_zero_container(ViewKind::Matrix, ViewKind::Flat, max_r,
                                   max_c, max_len, {}, false, rt_r, rt_c);
  if (max_len == 0) return out;
  const int64_t src_ld = base.rows;
  const ValueId bv = materialize(base);
  const ValueId nonempty =
      b_.binary(BinaryOp::And, b_.cmp(CmpOp::Gt, rt_r, b_.constant_i32(0)),
                b_.cmp(CmpOp::Gt, rt_c, b_.constant_i32(0)));
  out.v = b_.if_else(
      nonempty,
      [&] {
        const ValueId rm1 = b_.binary(BinaryOp::ISub, rt_r, b_.constant_i32(1));
        const ValueId cm1 = b_.binary(BinaryOp::ISub, rt_c, b_.constant_i32(1));
        const ValueId dst_ld = b_.constant_i32((int32_t)max_r);
        const ValueId src_ld_v = b_.constant_i32((int32_t)src_ld);
        return std::vector<ValueId>{b_.for_loop(
            b_.constant_i32(0), cm1, {out.v},
            [&](ValueId j, const std::vector<ValueId>& outer_c) {
              const ValueId dst_col = b_.binary(BinaryOp::IMul, j, dst_ld);
              const ValueId src_col = b_.binary(
                  BinaryOp::IMul, b_.binary(BinaryOp::IAdd, c0, j), src_ld_v);
              return std::vector<ValueId>{b_.for_loop(
                  b_.constant_i32(0), rm1, {outer_c[0]},
                  [&](ValueId i, const std::vector<ValueId>& inner_c) {
                    const ValueId sidx =
                        b_.binary(BinaryOp::IAdd, src_col,
                                  b_.binary(BinaryOp::IAdd, r0, i));
                    const ValueId didx = b_.binary(BinaryOp::IAdd, dst_col, i);
                    const ValueId elem = b_.extract(bv, {sidx});
                    return std::vector<ValueId>{
                        b_.insert(inner_c[0], {didx}, elem)};
                  })[0]};
            })[0]};
      },
      [&] { return std::vector<ValueId>{out.v}; })[0];
  return out;
}

Val Lowerer::bounded_fill_scalar(ViewKind kind, int64_t max_r, int64_t max_c,
                                 ValueId rt_r, ValueId rt_c, bool is_int,
                                 const Val& fill_val) {
  const bool is_mat = kind == ViewKind::Matrix;
  const int64_t max_len = is_mat ? max_r * max_c : max_r;
  std::vector<int64_t> dims;
  if (kind == ViewKind::Array) dims = {max_len};
  Val out = bounded_zero_container(kind, ViewKind::Flat, is_mat ? max_r : 0,
                                   is_mat ? max_c : 0, max_len, std::move(dims),
                                   is_int, rt_r, is_mat ? rt_c : ValueId{});
  if (max_len == 0) return out;
  if (fill_val.known && fill_val.kv[0] == 0.0 && !std::signbit(fill_val.kv[0]))
    return out;
  const ValueId fv = materialize(to_real(fill_val));
  const ValueId zero_i = b_.constant_i32(0);
  if (!is_mat) {
    out.v = b_.if_else(
        b_.cmp(CmpOp::Gt, rt_r, zero_i),
        [&] {
          const ValueId nm1 =
              b_.binary(BinaryOp::ISub, rt_r, b_.constant_i32(1));
          return std::vector<ValueId>{b_.for_loop(
              zero_i, nm1, {out.v},
              [&](ValueId k, const std::vector<ValueId>& carried) {
                return std::vector<ValueId>{b_.insert(carried[0], {k}, fv)};
              })[0]};
        },
        [&] { return std::vector<ValueId>{out.v}; })[0];
    return out;
  }
  const ValueId ld = b_.constant_i32((int32_t)max_r);
  const ValueId nonempty =
      b_.binary(BinaryOp::And, b_.cmp(CmpOp::Gt, rt_r, zero_i),
                b_.cmp(CmpOp::Gt, rt_c, zero_i));
  out.v = b_.if_else(
      nonempty,
      [&] {
        const ValueId rm1 = b_.binary(BinaryOp::ISub, rt_r, b_.constant_i32(1));
        const ValueId cm1 = b_.binary(BinaryOp::ISub, rt_c, b_.constant_i32(1));
        return std::vector<ValueId>{b_.for_loop(
            zero_i, cm1, {out.v},
            [&](ValueId j, const std::vector<ValueId>& outer_c) {
              const ValueId col_off = b_.binary(BinaryOp::IMul, j, ld);
              return std::vector<ValueId>{b_.for_loop(
                  zero_i, rm1, {outer_c[0]},
                  [&](ValueId i, const std::vector<ValueId>& inner_c) {
                    const ValueId didx = b_.binary(BinaryOp::IAdd, col_off, i);
                    return std::vector<ValueId>{
                        b_.insert(inner_c[0], {didx}, fv)};
                  })[0]};
            })[0]};
      },
      [&] { return std::vector<ValueId>{out.v}; })[0];
  return out;
}

bool Lowerer::try_bounded_declare(const mir::Stmt& s) {
  // Transformed data (including user functions called from it) must keep
  // exact sizes for DataMap export and static-offset reads; never widen
  // declarations to a bounded capacity during prepare_data.
  if (in_prepare_data_) return false;
  const mir::SizedType& type = s.decl_type;
  const bool is_vec = type.base == "SVector" || type.base == "SRowVector";
  const bool is_mat = type.base == "SMatrix";
  const bool is_arr = type.base == "SArray";
  if (!is_vec && !is_mat && !is_arr) return false;
  if (is_arr && type.dims.size() != 1) return false;
  // Check whether every extent is statically known; if so, leave static path.
  bool all_static = true;
  for (const mir::Expr& d : type.dims) {
    long sv = 0;
    if (!try_int(d, &sv)) {
      all_static = false;
      break;
    }
  }
  if (all_static) return false;
  if (should_prefer_unroll(UnrollSite::BoundedDeclare)) return false;
  // Evaluate dims and confirm every dynamic dim has a compile-time upper bound.
  std::vector<int64_t> caps;
  std::vector<ValueId> rts;
  std::vector<bool> is_dyn;
  for (const mir::Expr& d : type.dims) {
    long sv = 0;
    if (try_int(d, &sv)) {
      if (sv < 0) sv = 0;
      caps.push_back(sv);
      rts.push_back(ValueId{});
      is_dyn.push_back(false);
      continue;
    }
    const Val dv = expr(d);
    if (!dv.scalar() || !dv.is_int) return false;
    if (dv.known) {
      const int64_t kv = std::max<int64_t>(0, (int64_t)dv.kv[0]);
      caps.push_back(kv);
      rts.push_back(ValueId{});
      is_dyn.push_back(false);
      continue;
    }
    const auto hi = int_hi_of(dv);
    if (!hi || *hi < 0 || *hi > kMaxBoundedCap) return false;
    caps.push_back(*hi);
    rts.push_back(check_bounded_dim(materialize(dv), *hi, "container size"));
    is_dyn.push_back(true);
  }
  if (std::none_of(is_dyn.begin(), is_dyn.end(), [](bool x) { return x; }))
    return false;
  const int64_t max_r = is_mat ? caps[0] : 0;
  const int64_t max_c = is_mat ? caps[1] : 0;
  const int64_t max_len = is_mat ? max_r * max_c : caps[0];
  if (max_len > kMaxBoundedCap) return false;
  const ViewKind kind = is_mat   ? ViewKind::Matrix
                        : is_arr ? ViewKind::Array
                                 : leaf_of_base(type.base);
  const bool is_int = is_arr && type.elem_base == "SInt";
  std::vector<int64_t> dims =
      is_arr ? std::vector<int64_t>{max_len} : std::vector<int64_t>{};
  Val v =
      bounded_zero_container(kind, ViewKind::Flat, max_r, max_c, max_len, dims,
                             is_int, rts[0], is_mat ? rts[1] : ValueId{});
  const bool var_type =
      !s.decl_data_only && frame().locals && !opts.in_write_array && !v.is_int;
  if (s.has_init && s.init.kind != mir::Expr::Unsupported) {
    Val init = expr(s.init);
    if (!is_int) init = to_real(init);
    if (init.scalar() || init.is_int != is_int)
      refuse("initializer of " + s.decl_id + " does not match its type");
    const ValueId dr = active_rows(v), sr = active_rows(init);
    const ValueId dc = active_cols(v), sc = active_cols(init);
    const ValueId mismatch =
        is_mat ? b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Ne, dr, sr),
                           b_.cmp(CmpOp::Ne, dc, sc))
               : b_.cmp(CmpOp::Ne, dr, sr);
    b_.if_else(
        mismatch,
        [&] {
          MessageSpec spec;
          spec.error = MessageError::InvalidArgument;
          spec.chunks = {"assign: " + s.decl_id + " size mismatch"};
          b_.message(OpKind::Reject, spec, {});
          return std::vector<ValueId>{};
        },
        [] { return std::vector<ValueId>{}; });
    if (is_mat) {
      v = make_bounded_matrix(init, b_.constant_i32(0), b_.constant_i32(0), dr,
                              dc, max_r, max_c);
    } else {
      v = make_bounded_1d(init, b_.constant_i32(0), dr, max_len, kind, is_int);
    }
  }
  bind(s.decl_id, v, var_type);
  return true;
}

std::optional<Val> Lowerer::try_bounded_indexed(
    const Val& base, const std::vector<mir::Expr>& idx) {
  if (base.scalar() || idx.empty()) return std::nullopt;
  if (in_prepare_data_ && !base.is_bounded()) return std::nullopt;
  const bool is_1d = base.kind == ViewKind::Vector ||
                     base.kind == ViewKind::RowVector ||
                     (base.kind == ViewKind::Array && base.array_depth() == 1 &&
                      base.leaf == ViewKind::Flat);
  const bool is_mat = base.kind == ViewKind::Matrix;

  // Bounded 1D single index v[i] checked against runtime active length.
  if (is_1d && base.is_bounded() && idx.size() == 1 &&
      idx[0].kind == mir::Expr::IndexSingle) {
    const Val iv = expr(idx[0].args[0]);
    if (!iv.scalar() || !iv.is_int) refuse("an index must be an int");
    const ValueId ii = materialize(iv);
    const ValueId len = active_len(base);
    const ValueId checked = b_.if_else(
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, ii, b_.constant_i32(1)),
                  b_.cmp(CmpOp::Gt, ii, len)),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::OutOfRange;
          spec.chunks = {"vector[uni] indexing: index ", " out of range"};
          MessageShape sh;
          sh.integer = true;
          spec.shapes = {sh};
          b_.message(OpKind::Reject, spec, {ii});
          return std::vector<ValueId>{ii};
        },
        [&] { return std::vector<ValueId>{ii}; })[0];
    Val r;
    r.is_int = base.is_int;
    ValueId elem =
        b_.extract(materialize(base),
                   {b_.binary(BinaryOp::ISub, checked, b_.constant_i32(1))});
    if (base.is_int) elem = b_.cast(CastOp::ToI32, elem);
    r.v = elem;
    return r;
  }

  // Bounded 1D runtime range slice v[lo:hi].
  if (is_1d && idx.size() == 1 && idx[0].kind == mir::Expr::IndexBetween &&
      idx[0].args.size() == 2) {
    if (!base.is_bounded()) {
      if (should_prefer_unroll(UnrollSite::BoundedSlice)) return std::nullopt;
      if (is_fixed_width_affine_bounds_pure(idx[0].args[0], idx[0].args[1],
                                            base.len))
        return std::nullopt;
    }
    long l = 0, h = 0;
    const bool lit_bounds =
        try_int(idx[0].args[0], &l) && try_int(idx[0].args[1], &h);
    if (!base.is_bounded() && lit_bounds) return std::nullopt;
    const Val lo_v = expr(idx[0].args[0]);
    const Val hi_v = expr(idx[0].args[1]);
    if (!lo_v.scalar() || !lo_v.is_int || !hi_v.scalar() || !hi_v.is_int)
      refuse("range bounds must be integers");
    const ValueId lo_raw = materialize(lo_v);
    const ValueId hi_raw = materialize(hi_v);
    const ValueId max_act = active_len(base);
    const std::vector<ValueId> checked = b_.if_else(
        b_.cmp(CmpOp::Le, lo_raw, hi_raw),
        [&] {
          const ValueId bad_lo = b_.binary(
              BinaryOp::Or, b_.cmp(CmpOp::Lt, lo_raw, b_.constant_i32(1)),
              b_.cmp(CmpOp::Gt, lo_raw, max_act));
          const ValueId c_lo = b_.if_else(
              bad_lo,
              [&] {
                MessageSpec spec;
                spec.error = MessageError::OutOfRange;
                spec.chunks = {"vector[min_max] min indexing: index ",
                               " out of range"};
                MessageShape sh;
                sh.integer = true;
                spec.shapes = {sh};
                b_.message(OpKind::Reject, spec, {lo_raw});
                return std::vector<ValueId>{lo_raw};
              },
              [&] { return std::vector<ValueId>{lo_raw}; })[0];
          const ValueId bad_hi = b_.binary(
              BinaryOp::Or, b_.cmp(CmpOp::Lt, hi_raw, b_.constant_i32(1)),
              b_.cmp(CmpOp::Gt, hi_raw, max_act));
          const ValueId c_hi = b_.if_else(
              bad_hi,
              [&] {
                MessageSpec spec;
                spec.error = MessageError::OutOfRange;
                spec.chunks = {"vector[min_max] max indexing: index ",
                               " out of range"};
                MessageShape sh;
                sh.integer = true;
                spec.shapes = {sh};
                b_.message(OpKind::Reject, spec, {hi_raw});
                return std::vector<ValueId>{hi_raw};
              },
              [&] { return std::vector<ValueId>{hi_raw}; })[0];
          return std::vector<ValueId>{c_lo, c_hi};
        },
        [&] { return std::vector<ValueId>{lo_raw, hi_raw}; });
    const ValueId lo_c = checked[0], hi_c = checked[1];
    const ValueId lo0 = b_.binary(BinaryOp::ISub, lo_c, b_.constant_i32(1));
    const ValueId span =
        b_.binary(BinaryOp::IAdd, b_.binary(BinaryOp::ISub, hi_c, lo_c),
                  b_.constant_i32(1));
    const ValueId len =
        b_.select(b_.cmp(CmpOp::Le, lo_c, hi_c), span, b_.constant_i32(0));
    return make_bounded_1d(base, lo0, len, base.len, base.kind, base.is_int);
  }

  // Bounded matrix single index M[i, j].
  if (is_mat && base.is_bounded() && idx.size() == 2 &&
      idx[0].kind == mir::Expr::IndexSingle &&
      idx[1].kind == mir::Expr::IndexSingle) {
    const Val rv = expr(idx[0].args[0]);
    const Val cv = expr(idx[1].args[0]);
    if (!rv.scalar() || !rv.is_int || !cv.scalar() || !cv.is_int)
      refuse("matrix indices must be integers");
    const ValueId ri = materialize(rv), ci = materialize(cv);
    const ValueId max_r = active_rows(base), max_c = active_cols(base);
    const ValueId c_ri = b_.if_else(
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, ri, b_.constant_i32(1)),
                  b_.cmp(CmpOp::Gt, ri, max_r)),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::OutOfRange;
          spec.chunks = {"matrix[uni,uni] row indexing: index ",
                         " out of range"};
          MessageShape sh;
          sh.integer = true;
          spec.shapes = {sh};
          b_.message(OpKind::Reject, spec, {ri});
          return std::vector<ValueId>{ri};
        },
        [&] { return std::vector<ValueId>{ri}; })[0];
    const ValueId c_ci = b_.if_else(
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, ci, b_.constant_i32(1)),
                  b_.cmp(CmpOp::Gt, ci, max_c)),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::OutOfRange;
          spec.chunks = {"matrix[uni,uni] column indexing: index ",
                         " out of range"};
          MessageShape sh;
          sh.integer = true;
          spec.shapes = {sh};
          b_.message(OpKind::Reject, spec, {ci});
          return std::vector<ValueId>{ci};
        },
        [&] { return std::vector<ValueId>{ci}; })[0];
    const ValueId off =
        b_.binary(BinaryOp::IAdd,
                  b_.binary(BinaryOp::IMul,
                            b_.binary(BinaryOp::ISub, c_ci, b_.constant_i32(1)),
                            b_.constant_i32((int32_t)base.rows)),
                  b_.binary(BinaryOp::ISub, c_ri, b_.constant_i32(1)));
    Val r;
    r.v = b_.extract(materialize(base), {off});
    return r;
  }

  // Bounded matrix single-row / single-column slice:
  //   A[i], A[i, :], A[i, c1:c2]  -> RowVector (cap base.cols)
  //   A[:, j], A[r1:r2, j]        -> Vector (cap base.rows)
  if (is_mat && base.is_bounded() &&
      ((idx.size() == 1 && idx[0].kind == mir::Expr::IndexSingle) ||
       (idx.size() == 2 && ((idx[0].kind == mir::Expr::IndexSingle &&
                             (idx[1].kind == mir::Expr::IndexAll ||
                              idx[1].kind == mir::Expr::IndexBetween)) ||
                            (idx[1].kind == mir::Expr::IndexSingle &&
                             (idx[0].kind == mir::Expr::IndexAll ||
                              idx[0].kind == mir::Expr::IndexBetween)))))) {
    const auto check_single = [&](const mir::Expr& ix, ValueId ext,
                                  const char* lbl) -> ValueId {
      const Val iv = expr(ix.args[0]);
      if (!iv.scalar() || !iv.is_int) refuse("matrix index must be an integer");
      const ValueId ii = materialize(iv);
      return b_.if_else(
          b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, ii, b_.constant_i32(1)),
                    b_.cmp(CmpOp::Gt, ii, ext)),
          [&] {
            MessageSpec spec;
            spec.error = MessageError::OutOfRange;
            spec.chunks = {std::string(lbl) + ": index ", " out of range"};
            MessageShape sh;
            sh.integer = true;
            spec.shapes = {sh};
            b_.message(OpKind::Reject, spec, {ii});
            return std::vector<ValueId>{ii};
          },
          [&] { return std::vector<ValueId>{ii}; })[0];
    };
    const auto resolve_slice =
        [&](const mir::Expr& ax, ValueId ext, const char* lbl_min,
            const char* lbl_max) -> std::pair<ValueId, ValueId> {
      if (ax.kind == mir::Expr::IndexAll) return {b_.constant_i32(0), ext};
      const Val lo_v = expr(ax.args[0]);
      const Val hi_v = expr(ax.args[1]);
      if (!lo_v.scalar() || !lo_v.is_int || !hi_v.scalar() || !hi_v.is_int)
        refuse("matrix range bounds must be integers");
      const ValueId lo_raw = materialize(lo_v), hi_raw = materialize(hi_v);
      const std::vector<ValueId> checked = b_.if_else(
          b_.cmp(CmpOp::Le, lo_raw, hi_raw),
          [&] {
            const ValueId c_lo = b_.if_else(
                b_.binary(BinaryOp::Or,
                          b_.cmp(CmpOp::Lt, lo_raw, b_.constant_i32(1)),
                          b_.cmp(CmpOp::Gt, lo_raw, ext)),
                [&] {
                  MessageSpec spec;
                  spec.error = MessageError::OutOfRange;
                  spec.chunks = {std::string(lbl_min) + ": index ",
                                 " out of range"};
                  MessageShape sh;
                  sh.integer = true;
                  spec.shapes = {sh};
                  b_.message(OpKind::Reject, spec, {lo_raw});
                  return std::vector<ValueId>{lo_raw};
                },
                [&] { return std::vector<ValueId>{lo_raw}; })[0];
            const ValueId c_hi = b_.if_else(
                b_.binary(BinaryOp::Or,
                          b_.cmp(CmpOp::Lt, hi_raw, b_.constant_i32(1)),
                          b_.cmp(CmpOp::Gt, hi_raw, ext)),
                [&] {
                  MessageSpec spec;
                  spec.error = MessageError::OutOfRange;
                  spec.chunks = {std::string(lbl_max) + ": index ",
                                 " out of range"};
                  MessageShape sh;
                  sh.integer = true;
                  spec.shapes = {sh};
                  b_.message(OpKind::Reject, spec, {hi_raw});
                  return std::vector<ValueId>{hi_raw};
                },
                [&] { return std::vector<ValueId>{hi_raw}; })[0];
            return std::vector<ValueId>{c_lo, c_hi};
          },
          [&] { return std::vector<ValueId>{lo_raw, hi_raw}; });
      const ValueId lo0 =
          b_.binary(BinaryOp::ISub, checked[0], b_.constant_i32(1));
      const ValueId span = b_.binary(
          BinaryOp::IAdd, b_.binary(BinaryOp::ISub, checked[1], checked[0]),
          b_.constant_i32(1));
      const ValueId cnt = b_.select(b_.cmp(CmpOp::Le, checked[0], checked[1]),
                                    span, b_.constant_i32(0));
      return {lo0, cnt};
    };
    const bool single_row = idx[0].kind == mir::Expr::IndexSingle;
    if (single_row) {
      const ValueId r1 = check_single(idx[0], active_rows(base),
                                      "matrix[uni,...] row indexing");
      const ValueId r0 = b_.binary(BinaryOp::ISub, r1, b_.constant_i32(1));
      const std::pair<ValueId, ValueId> cols =
          idx.size() == 1
              ? std::pair<ValueId, ValueId>{b_.constant_i32(0),
                                            active_cols(base)}
              : resolve_slice(idx[1], active_cols(base),
                              "matrix[uni, min_max] min column indexing",
                              "matrix[uni, min_max] max column indexing");
      const ValueId c0 = cols.first, cnt = cols.second;
      Val out = bounded_zero_container(ViewKind::RowVector, ViewKind::Flat, 0,
                                       0, base.cols, {}, false, cnt, ValueId{});
      if (base.cols == 0) return out;
      const ValueId bv = materialize(base);
      const ValueId ld = b_.constant_i32((int32_t)base.rows);
      out.v = b_.if_else(
          b_.cmp(CmpOp::Gt, cnt, b_.constant_i32(0)),
          [&] {
            const ValueId nm1 =
                b_.binary(BinaryOp::ISub, cnt, b_.constant_i32(1));
            return std::vector<ValueId>{b_.for_loop(
                b_.constant_i32(0), nm1, {out.v},
                [&](ValueId k, const std::vector<ValueId>& carried) {
                  const ValueId cj = b_.binary(BinaryOp::IAdd, c0, k);
                  const ValueId off = b_.binary(
                      BinaryOp::IAdd, b_.binary(BinaryOp::IMul, cj, ld), r0);
                  return std::vector<ValueId>{
                      b_.insert(carried[0], {k}, b_.extract(bv, {off}))};
                })[0]};
          },
          [&] { return std::vector<ValueId>{out.v}; })[0];
      return out;
    }
    const ValueId c1 = check_single(idx[1], active_cols(base),
                                    "matrix[...,uni] column indexing");
    const ValueId c0 = b_.binary(BinaryOp::ISub, c1, b_.constant_i32(1));
    const std::pair<ValueId, ValueId> rows = resolve_slice(
        idx[0], active_rows(base), "matrix[min_max, uni] min row indexing",
        "matrix[min_max, uni] max row indexing");
    const ValueId r0 = rows.first, cnt = rows.second;
    Val out = bounded_zero_container(ViewKind::Vector, ViewKind::Flat, 0, 0,
                                     base.rows, {}, false, cnt, ValueId{});
    if (base.rows == 0) return out;
    const ValueId bv = materialize(base);
    const ValueId col_off =
        b_.binary(BinaryOp::IMul, c0, b_.constant_i32((int32_t)base.rows));
    out.v = b_.if_else(
        b_.cmp(CmpOp::Gt, cnt, b_.constant_i32(0)),
        [&] {
          const ValueId nm1 =
              b_.binary(BinaryOp::ISub, cnt, b_.constant_i32(1));
          return std::vector<ValueId>{b_.for_loop(
              b_.constant_i32(0), nm1, {out.v},
              [&](ValueId k, const std::vector<ValueId>& carried) {
                const ValueId ri = b_.binary(BinaryOp::IAdd, r0, k);
                const ValueId off = b_.binary(BinaryOp::IAdd, col_off, ri);
                return std::vector<ValueId>{
                    b_.insert(carried[0], {k}, b_.extract(bv, {off}))};
              })[0]};
        },
        [&] { return std::vector<ValueId>{out.v}; })[0];
    return out;
  }

  // Bounded matrix submatrix slice M[r1:r2, c1:c2] (including `:` axes).
  if (is_mat && idx.size() <= 2) {
    bool has_rt_between = false;
    for (const mir::Expr& ax : idx) {
      if (ax.kind == mir::Expr::IndexBetween && ax.args.size() == 2) {
        long l = 0, h = 0;
        if (!try_int(ax.args[0], &l) || !try_int(ax.args[1], &h))
          has_rt_between = true;
      } else if (ax.kind != mir::Expr::IndexAll) {
        if (base.is_bounded()) refuse("unsupported indexing on bounded matrix");
        return std::nullopt;
      }
    }
    if (!has_rt_between && !base.is_bounded()) return std::nullopt;
    if (!base.is_bounded() && should_prefer_unroll(UnrollSite::BoundedSlice))
      return std::nullopt;
    const auto resolve_axis =
        [&](size_t a, ValueId ext, const char* lbl_min,
            const char* lbl_max) -> std::pair<ValueId, ValueId> {
      if (a >= idx.size() || idx[a].kind == mir::Expr::IndexAll)
        return {b_.constant_i32(0), ext};
      const Val lo_v = expr(idx[a].args[0]);
      const Val hi_v = expr(idx[a].args[1]);
      if (!lo_v.scalar() || !lo_v.is_int || !hi_v.scalar() || !hi_v.is_int)
        refuse("matrix range bounds must be integers");
      const ValueId lo_raw = materialize(lo_v), hi_raw = materialize(hi_v);
      const std::vector<ValueId> checked = b_.if_else(
          b_.cmp(CmpOp::Le, lo_raw, hi_raw),
          [&] {
            const ValueId c_lo = b_.if_else(
                b_.binary(BinaryOp::Or,
                          b_.cmp(CmpOp::Lt, lo_raw, b_.constant_i32(1)),
                          b_.cmp(CmpOp::Gt, lo_raw, ext)),
                [&] {
                  MessageSpec spec;
                  spec.error = MessageError::OutOfRange;
                  spec.chunks = {std::string(lbl_min) + ": index ",
                                 " out of range"};
                  MessageShape sh;
                  sh.integer = true;
                  spec.shapes = {sh};
                  b_.message(OpKind::Reject, spec, {lo_raw});
                  return std::vector<ValueId>{lo_raw};
                },
                [&] { return std::vector<ValueId>{lo_raw}; })[0];
            const ValueId c_hi = b_.if_else(
                b_.binary(BinaryOp::Or,
                          b_.cmp(CmpOp::Lt, hi_raw, b_.constant_i32(1)),
                          b_.cmp(CmpOp::Gt, hi_raw, ext)),
                [&] {
                  MessageSpec spec;
                  spec.error = MessageError::OutOfRange;
                  spec.chunks = {std::string(lbl_max) + ": index ",
                                 " out of range"};
                  MessageShape sh;
                  sh.integer = true;
                  spec.shapes = {sh};
                  b_.message(OpKind::Reject, spec, {hi_raw});
                  return std::vector<ValueId>{hi_raw};
                },
                [&] { return std::vector<ValueId>{hi_raw}; })[0];
            return std::vector<ValueId>{c_lo, c_hi};
          },
          [&] { return std::vector<ValueId>{lo_raw, hi_raw}; });
      const ValueId r0 =
          b_.binary(BinaryOp::ISub, checked[0], b_.constant_i32(1));
      const ValueId span = b_.binary(
          BinaryOp::IAdd, b_.binary(BinaryOp::ISub, checked[1], checked[0]),
          b_.constant_i32(1));
      const ValueId cnt = b_.select(b_.cmp(CmpOp::Le, checked[0], checked[1]),
                                    span, b_.constant_i32(0));
      return {r0, cnt};
    };
    const auto [r0, rt_r] =
        resolve_axis(0, active_rows(base), "matrix[min_max] min row indexing",
                     "matrix[min_max] max row indexing");
    const auto [c0, rt_c] = resolve_axis(
        1, active_cols(base), "matrix[..., min_max] min column indexing",
        "matrix[..., min_max] max column indexing");
    return make_bounded_matrix(base, r0, c0, rt_r, rt_c, base.rows, base.cols);
  }
  if (base.is_bounded()) refuse("unsupported indexing on bounded container");
  return std::nullopt;
}

bool Lowerer::try_bounded_assign(const mir::Stmt& s, Binding* target,
                                 const Val& base, const Val& rhs) {
  if (!base.is_bounded() && !rhs.is_bounded()) return false;
  const bool whole = std::all_of(
      s.lhs_idx.begin(), s.lhs_idx.end(),
      [](const mir::Expr& i) { return i.kind == mir::Expr::IndexAll; });
  if (whole) {
    if (base.scalar() || rhs.scalar() || base.kind != rhs.kind) return false;
    const bool is_mat = base.kind == ViewKind::Matrix;
    const ValueId dr = active_rows(base), sr = active_rows(rhs);
    const ValueId dc = active_cols(base), sc = active_cols(rhs);
    const ValueId mismatch =
        is_mat ? b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Ne, dr, sr),
                           b_.cmp(CmpOp::Ne, dc, sc))
               : b_.cmp(CmpOp::Ne, dr, sr);
    b_.if_else(
        mismatch,
        [&] {
          MessageSpec spec;
          spec.error = MessageError::InvalidArgument;
          spec.chunks = {"assign: " + s.lhs + " size mismatch"};
          b_.message(OpKind::Reject, spec, {});
          return std::vector<ValueId>{};
        },
        [] { return std::vector<ValueId>{}; });
    if (is_mat) {
      target->val =
          make_bounded_matrix(rhs, b_.constant_i32(0), b_.constant_i32(0), dr,
                              dc, base.rows, base.cols);
    } else {
      target->val = make_bounded_1d(rhs, b_.constant_i32(0), dr, base.len,
                                    base.kind, base.is_int);
    }
    note_assigned(s.lhs);
    return true;
  }
  if (!base.is_bounded()) return false;
  const bool is_1d = base.kind == ViewKind::Vector ||
                     base.kind == ViewKind::RowVector ||
                     (base.kind == ViewKind::Array && base.array_depth() == 1 &&
                      base.leaf == ViewKind::Flat);
  if (is_1d && s.lhs_idx.size() == 1 &&
      s.lhs_idx[0].kind == mir::Expr::IndexSingle && rhs.scalar()) {
    const Val iv = expr(s.lhs_idx[0].args[0]);
    if (!iv.scalar() || !iv.is_int) refuse("an index must be an int");
    const ValueId ii = materialize(iv);
    const ValueId len = active_len(base);
    const ValueId c_i = b_.if_else(
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, ii, b_.constant_i32(1)),
                  b_.cmp(CmpOp::Gt, ii, len)),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::OutOfRange;
          spec.chunks = {"vector[uni] assign: index ", " out of range"};
          MessageShape sh;
          sh.integer = true;
          spec.shapes = {sh};
          b_.message(OpKind::Reject, spec, {ii});
          return std::vector<ValueId>{ii};
        },
        [&] { return std::vector<ValueId>{ii}; })[0];
    const ValueId idx0 = b_.binary(BinaryOp::ISub, c_i, b_.constant_i32(1));
    ValueId rv = materialize(rhs);
    if (base.is_int) rv = b_.cast(CastOp::ToF64, rv);
    Val updated = base;
    updated.known = false;
    updated.kv.clear();
    updated.v = b_.insert(materialize(base), {idx0}, rv);
    target->val = updated;
    return true;
  }
  if (base.kind == ViewKind::Matrix && s.lhs_idx.size() == 2 &&
      s.lhs_idx[0].kind == mir::Expr::IndexSingle &&
      s.lhs_idx[1].kind == mir::Expr::IndexSingle && rhs.scalar()) {
    const Val rv_i = expr(s.lhs_idx[0].args[0]);
    const Val cv_i = expr(s.lhs_idx[1].args[0]);
    if (!rv_i.scalar() || !rv_i.is_int || !cv_i.scalar() || !cv_i.is_int)
      refuse("matrix indices must be integers");
    const ValueId ri = materialize(rv_i), ci = materialize(cv_i);
    const ValueId max_r = active_rows(base), max_c = active_cols(base);
    const ValueId c_ri = b_.if_else(
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, ri, b_.constant_i32(1)),
                  b_.cmp(CmpOp::Gt, ri, max_r)),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::OutOfRange;
          spec.chunks = {"matrix[uni,uni] assign row: index ", " out of range"};
          MessageShape sh;
          sh.integer = true;
          spec.shapes = {sh};
          b_.message(OpKind::Reject, spec, {ri});
          return std::vector<ValueId>{ri};
        },
        [&] { return std::vector<ValueId>{ri}; })[0];
    const ValueId c_ci = b_.if_else(
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, ci, b_.constant_i32(1)),
                  b_.cmp(CmpOp::Gt, ci, max_c)),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::OutOfRange;
          spec.chunks = {"matrix[uni,uni] assign column: index ",
                         " out of range"};
          MessageShape sh;
          sh.integer = true;
          spec.shapes = {sh};
          b_.message(OpKind::Reject, spec, {ci});
          return std::vector<ValueId>{ci};
        },
        [&] { return std::vector<ValueId>{ci}; })[0];
    const ValueId off =
        b_.binary(BinaryOp::IAdd,
                  b_.binary(BinaryOp::IMul,
                            b_.binary(BinaryOp::ISub, c_ci, b_.constant_i32(1)),
                            b_.constant_i32((int32_t)base.rows)),
                  b_.binary(BinaryOp::ISub, c_ri, b_.constant_i32(1)));
    Val updated = base;
    updated.known = false;
    updated.kv.clear();
    updated.v = b_.insert(materialize(base), {off}, materialize(rhs));
    target->val = updated;
    return true;
  }
  if (base.is_bounded())
    refuse("unsupported indexed assignment on bounded container " + s.lhs);
  return false;
}

std::optional<Val> Lowerer::narrow_bounded_rhs(const std::string& lhs,
                                               const Selection& sel,
                                               const Val& rhs) {
  if (sel.collapsed) refuse("assignment of a container to one element");
  const auto reject_mismatch = [&](ValueId cond) {
    b_.if_else(
        cond,
        [&] {
          MessageSpec spec;
          spec.error = MessageError::InvalidArgument;
          spec.chunks = {"assign: " + lhs + " size mismatch"};
          b_.message(OpKind::Reject, spec, {});
          return std::vector<ValueId>{};
        },
        [] { return std::vector<ValueId>{}; });
  };
  const int64_t cells = (int64_t)sel.offsets.size();
  if (rhs.kind == ViewKind::Matrix) {
    if (sel.shape.kind != ViewKind::Matrix || sel.shape.rows > rhs.rows ||
        sel.shape.cols > rhs.cols) {
      MessageSpec spec;
      spec.error = MessageError::InvalidArgument;
      spec.chunks = {"assign: " + lhs + " size mismatch"};
      b_.message(OpKind::Reject, spec, {});
      return std::nullopt;
    }
    const int64_t dst_r = sel.shape.rows, dst_c = sel.shape.cols;
    reject_mismatch(b_.binary(
        BinaryOp::Or,
        b_.cmp(CmpOp::Ne, active_rows(rhs), b_.constant_i32((int32_t)dst_r)),
        b_.cmp(CmpOp::Ne, active_cols(rhs), b_.constant_i32((int32_t)dst_c))));
    if (cells == 0) return std::nullopt;
    Val out = rhs;
    out.rows = dst_r;
    out.cols = dst_c;
    out.len = dst_r * dst_c;
    out.set_rt_rows(ValueId{});
    out.set_rt_cols(ValueId{});
    out.known = false;
    out.kv.clear();
    if (dst_r != rhs.rows || dst_c != rhs.cols) {
      std::vector<int32_t> idxs;
      idxs.reserve((size_t)out.len);
      for (int64_t c = 0; c < dst_c; ++c)
        for (int64_t r = 0; r < dst_r; ++r)
          idxs.push_back((int32_t)(c * rhs.rows + r));
      out.v = b_.gather(materialize(rhs), b_.constant_ivec(idxs));
    }
    return out;
  }
  const bool rhs_1d = rhs.kind == ViewKind::Vector ||
                      rhs.kind == ViewKind::RowVector ||
                      (rhs.kind == ViewKind::Array && rhs.array_depth() == 1 &&
                       rhs.leaf == ViewKind::Flat);
  if (!rhs_1d)
    refuse("unsupported assignment from bounded container to " + lhs);
  if (cells == 0) {
    reject_mismatch(b_.cmp(CmpOp::Ne, active_len(rhs), b_.constant_i32(0)));
    return std::nullopt;
  }
  if (rhs.len < cells) {
    deferred_error(MessageError::InvalidArgument,
                   "assign: " + lhs + " size mismatch");
    return std::nullopt;
  }
  reject_mismatch(
      b_.cmp(CmpOp::Ne, active_len(rhs), b_.constant_i32((int32_t)cells)));
  Val out = rhs;
  out.len = cells;
  if (out.kind == ViewKind::Array) out.dims = {cells};
  out.set_rt_rows(ValueId{});
  out.set_rt_cols(ValueId{});
  out.known = false;
  out.kv.clear();
  if (cells != rhs.len)
    out.v = b_.gather_run(materialize(rhs), b_.constant_i32(0), (int32_t)cells);
  return out;
}

std::optional<Val> Lowerer::try_bounded_shape_query(const mir::Expr&,
                                                    const BuiltinSpec& q,
                                                    const Val& v) {
  if (!v.is_bounded()) return std::nullopt;
  Val r;
  r.is_int = true;
  switch (q.shape_query) {
    case BuiltinShapeQueryKind::Rows:
      if (v.kind == ViewKind::RowVector) return known_scalar(1, true);
      r.v = active_rows(v);
      set_int_bounds(&r, 0, v.kind == ViewKind::Matrix ? v.rows : v.len);
      return r;
    case BuiltinShapeQueryKind::Cols:
      if (v.kind == ViewKind::Vector) return known_scalar(1, true);
      r.v = v.kind == ViewKind::Matrix ? active_cols(v) : active_rows(v);
      set_int_bounds(&r, 0, v.kind == ViewKind::Matrix ? v.cols : v.len);
      return r;
    case BuiltinShapeQueryKind::Size:
      if (v.kind == ViewKind::Array) {
        r.v = active_rows(v);
        set_int_bounds(&r, 0, v.dims.empty() ? v.len : v.dims.front());
      } else {
        r.v = active_len(v);
        set_int_bounds(&r, 0, v.len);
      }
      return r;
    case BuiltinShapeQueryKind::NumElements:
      r.v = active_len(v);
      set_int_bounds(&r, 0, v.len);
      return r;
    case BuiltinShapeQueryKind::Dims: {
      // Match Stan Math's dims(): vector -> {n, 1}, row_vector -> {1, n},
      // matrix -> {r, c}, 1D array -> {n}.
      std::vector<ValueId> ds;
      if (v.kind == ViewKind::Matrix) {
        ds = {active_rows(v), active_cols(v)};
      } else if (v.kind == ViewKind::Vector) {
        ds = {active_len(v), b_.constant_i32(1)};
      } else if (v.kind == ViewKind::RowVector) {
        ds = {b_.constant_i32(1), active_len(v)};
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
      out.len = (int64_t)ds.size();
      out.dims = {out.len};
      std::vector<ValueId> fds;
      fds.reserve(ds.size());
      for (ValueId d : ds) fds.push_back(b_.cast(CastOp::ToF64, d));
      out.v =
          fds.size() == 1 ? b_.broadcast(fds[0], Type::vec(1)) : b_.concat(fds);
      return out;
    }
    default:
      refuse("unsupported shape query on bounded container");
  }
}

Val Lowerer::fallthrough_with_pre_eval(const mir::Expr& e,
                                       std::vector<Val> args) {
  struct Guard {
    Lowerer& L;
    const mir::Expr* prev_skip;
    std::vector<const mir::Expr*> keys;
    ~Guard() {
      L.skip_bounded_expr_ = prev_skip;
      for (const mir::Expr* k : keys) L.pre_eval_.erase(k);
    }
  } guard{*this, skip_bounded_expr_, {}};
  skip_bounded_expr_ = &e;
  const size_t n = std::min(e.args.size(), args.size());
  guard.keys.reserve(n);
  for (size_t k = 0; k < n; ++k) {
    const mir::Expr* key = &e.args[k];
    pre_eval_[key] = std::move(args[k]);
    guard.keys.push_back(key);
  }
  return call(e);
}

bool Lowerer::may_contain_bounded(const mir::Expr& a, bool include_1d_slices,
                                  int depth) {
  if (depth > 8 || mir::language_scalar(a)) return false;
  auto is_known_int_expr_pure = [&](auto&& self, const mir::Expr& ex) -> bool {
    if (ex.kind == mir::Expr::LitInt) return true;
    if (ex.kind == mir::Expr::Var) {
      if (const Binding* b = lookup(ex.name))
        return b->val.scalar() && b->val.is_int && b->val.known;
      return false;
    }
    if (ex.kind == mir::Expr::FunApp && ex.fn_lib == mir::Expr::Lib::StanLib &&
        !ex.args.empty() &&
        (ex.name == "Plus__" || ex.name == "Minus__" || ex.name == "Times__" ||
         ex.name == "PMinus__" || ex.name == "PPlus__")) {
      for (const mir::Expr& sub : ex.args)
        if (!self(self, sub)) return false;
      return true;
    }
    return false;
  };
  if (a.kind == mir::Expr::Var)
    if (const Binding* b = lookup(a.name)) return b->val.is_bounded();
  if (a.kind == mir::Expr::Indexed && !a.args.empty()) {
    if (a.args[0].kind == mir::Expr::Var)
      if (const Binding* b = lookup(a.args[0].name); b && b->val.is_bounded())
        return true;
    const bool check_rt_slice =
        include_1d_slices ||
        (a.args.size() == 3 &&
         a.args[0].unsized.leaf == mir::UnsizedLeaf::Matrix);
    if (check_rt_slice) {
      for (size_t k = 1; k < a.args.size(); ++k) {
        if (a.args[k].kind == mir::Expr::IndexBetween &&
            a.args[k].args.size() == 2) {
          if (!is_known_int_expr_pure(is_known_int_expr_pure,
                                      a.args[k].args[0]) ||
              !is_known_int_expr_pure(is_known_int_expr_pure,
                                      a.args[k].args[1]))
            return true;
        }
      }
    }
    return may_contain_bounded(a.args[0], include_1d_slices, depth + 1);
  }
  if (a.kind == mir::Expr::FunApp) {
    if (a.fn_lib == mir::Expr::Lib::StanLib && !a.args.empty()) {
      if (const BuiltinSpec* ctor = shaped_builtin_spec(
              a.name, a.args.size(), BuiltinShapePolicy::Constructor)) {
        if ((ctor->constructor == BuiltinConstructor::Zeros ||
             ctor->constructor == BuiltinConstructor::Ones) &&
            a.args.size() == 1 &&
            !is_known_int_expr_pure(is_known_int_expr_pure, a.args[0]))
          return true;
      }
      if (const BuiltinSpec* sl = shaped_builtin_spec(
              a.name, a.args.size(), BuiltinShapePolicy::SliceView)) {
        if (sl->slice == BuiltinSlice::RepVector ||
            sl->slice == BuiltinSlice::RepRowVector ||
            sl->slice == BuiltinSlice::RepMatrix ||
            sl->slice == BuiltinSlice::RepArray) {
          for (size_t k = 1; k < a.args.size(); ++k)
            if (!is_known_int_expr_pure(is_known_int_expr_pure, a.args[k]))
              return true;
        }
      }
    }
    for (const mir::Expr& sub : a.args)
      if (may_contain_bounded(sub, include_1d_slices, depth + 1)) return true;
  }
  if (a.kind == mir::Expr::TernaryIf) {
    for (const mir::Expr& sub : a.args)
      if (may_contain_bounded(sub, include_1d_slices, depth + 1)) return true;
  }
  return false;
}

std::optional<Val> Lowerer::try_bounded_reduction(const mir::Expr& e) {
  if (e.fn_lib != mir::Expr::Lib::StanLib || e.args.empty())
    return std::nullopt;
  const std::string& nm = e.name;
  const bool is_sum = nm == "sum";
  const bool is_mean = nm == "mean";
  const bool is_sd = nm == "sd";
  const bool is_var = nm == "variance";
  const bool is_prod = nm == "prod";
  const bool is_lse = nm == "log_sum_exp";
  const bool is_min = nm == "min";
  const bool is_max = nm == "max";
  const bool is_dotself = nm == "dot_self";
  const bool is_dot = nm == "dot_product";
  const bool is_sqdist = nm == "squared_distance";
  const bool r1 = is_sum || is_mean || is_sd || is_var || is_prod || is_lse ||
                  is_min || is_max || is_dotself;
  const bool r2 = is_dot || is_sqdist;
  if (!r1 && !r2) return std::nullopt;
  if (r1 && e.args.size() != 1) return std::nullopt;
  if (r2 && e.args.size() != 2) return std::nullopt;
  // Zero-effect check: only intercept if at least one arg may contain a bounded
  // container (otherwise let static/U3/U3b paths run untouched).
  bool any_maybe = false;
  for (const mir::Expr& a : e.args)
    if (may_contain_bounded(a)) any_maybe = true;
  if (!any_maybe) return std::nullopt;

  const Val a = expr(e.args[0]);
  Val b;
  if (r2) b = expr(e.args[1]);
  if (!a.is_bounded() && !(r2 && b.is_bounded())) {
    // Route conservatively flagged static operands back through normal lowering
    // (preserving compensated reductions and exact kernel dispatch) without
    // re-evaluating any argument.
    std::vector<Val> pre;
    pre.push_back(std::move(a));
    if (r2) pre.push_back(std::move(b));
    return fallthrough_with_pre_eval(e, std::move(pre));
  }
  const bool integer = mir::is_unsized(e, mir::UnsizedLeaf::Int);
  const ValueId zero_i = b_.constant_i32(0);
  // Map flat active index k in [0..rt_len) to storage offset in v.
  const auto storage_off = [&](const Val& v, ValueId k) -> ValueId {
    if (v.kind != ViewKind::Matrix) return k;
    const ValueId rr = active_rows(v);
    const ValueId row = b_.binary(BinaryOp::IMod, k, rr);
    const ValueId col = b_.binary(BinaryOp::IDiv, k, rr);
    return b_.binary(
        BinaryOp::IAdd,
        b_.binary(BinaryOp::IMul, col, b_.constant_i32((int32_t)v.rows)), row);
  };
  const auto load_at = [&](const Val& v, ValueId k) -> ValueId {
    const ValueId elem = b_.extract(materialize(v), {storage_off(v, k)});
    return (v.is_int && !integer)  ? b_.cast(CastOp::ToF64, elem)
           : (v.is_int && integer) ? b_.cast(CastOp::ToI32, elem)
                                   : elem;
  };
  ValueId n_val = active_len(a);
  if (r2) {
    const ValueId nb = active_len(b);
    n_val = b_.if_else(
        b_.cmp(CmpOp::Ne, n_val, nb),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::InvalidArgument;
          spec.chunks = {nm + ": size ", " and ", " must match"};
          MessageShape sh;
          sh.integer = true;
          spec.shapes = {sh, sh};
          b_.message(OpKind::Reject, spec, {n_val, nb});
          return std::vector<ValueId>{n_val};
        },
        [&] { return std::vector<ValueId>{n_val}; })[0];
  }
  const ValueId nm1 = b_.binary(BinaryOp::ISub, n_val, b_.constant_i32(1));
  const ValueId is_nonempty = b_.cmp(CmpOp::Gt, n_val, zero_i);
  Val out;
  out.is_int = integer;
  if (is_sum || is_prod || is_dot || is_sqdist || is_dotself) {
    const ValueId init_v = integer ? b_.constant_i32(is_prod ? 1 : 0)
                                   : b_.constant(is_prod ? 1.0 : 0.0);
    out.v = b_.if_else(
        is_nonempty,
        [&] {
          return std::vector<ValueId>{b_.for_loop(
              zero_i, nm1, {init_v},
              [&](ValueId k, const std::vector<ValueId>& carried) {
                ValueId next;
                if (is_sum) {
                  next = b_.binary(integer ? BinaryOp::IAdd : BinaryOp::Add,
                                   carried[0], load_at(a, k));
                } else if (is_prod) {
                  next = b_.binary(integer ? BinaryOp::IMul : BinaryOp::Mul,
                                   carried[0], load_at(a, k));
                } else if (is_dot) {
                  next = b_.binary(
                      BinaryOp::Add, carried[0],
                      b_.binary(BinaryOp::Mul, load_at(a, k), load_at(b, k)));
                } else if (is_sqdist) {
                  const ValueId d =
                      b_.binary(BinaryOp::Sub, load_at(a, k), load_at(b, k));
                  next = b_.binary(BinaryOp::Add, carried[0],
                                   b_.binary(BinaryOp::Mul, d, d));
                } else {
                  const ValueId x = load_at(a, k);
                  next = b_.binary(BinaryOp::Add, carried[0],
                                   b_.binary(BinaryOp::Mul, x, x));
                }
                return std::vector<ValueId>{next};
              })[0]};
        },
        [&] { return std::vector<ValueId>{init_v}; })[0];
    return out;
  }
  if (is_min || is_max) {
    const double empty_val = is_max ? -std::numeric_limits<double>::infinity()
                                    : std::numeric_limits<double>::infinity();
    const bool prop_nan = !integer && !autodiff(e.args[0]);
    out.v = b_.if_else(
        is_nonempty,
        [&] {
          const ValueId first = load_at(a, zero_i);
          return std::vector<ValueId>{b_.for_loop(
              b_.constant_i32(1), nm1, {first},
              [&](ValueId k, const std::vector<ValueId>& carried) {
                const ValueId xk = load_at(a, k);
                const ValueId better =
                    b_.cmp(is_max ? CmpOp::Gt : CmpOp::Lt, xk, carried[0]);
                const ValueId take =
                    prop_nan ? b_.binary(BinaryOp::Or,
                                         b_.cmp(CmpOp::Ne, xk, xk), better)
                             : better;
                return std::vector<ValueId>{b_.select(take, xk, carried[0])};
              })[0]};
        },
        [&] {
          if (integer) {
            MessageSpec spec;
            spec.error = MessageError::InvalidArgument;
            spec.chunks = {nm + ": x has size 0, but must have size > 0"};
            b_.message(OpKind::Reject, spec, {});
            return std::vector<ValueId>{b_.constant_i32(0)};
          }
          return std::vector<ValueId>{b_.constant(empty_val)};
        })[0];
    return out;
  }
  if (is_lse) {
    out.v = b_.if_else(
        is_nonempty,
        [&] {
          const ValueId first = load_at(a, zero_i);
          const ValueId mx = b_.for_loop(
              b_.constant_i32(1), nm1, {first},
              [&](ValueId k, const std::vector<ValueId>& carried) {
                const ValueId xk = load_at(a, k);
                const ValueId is_nan = b_.cmp(CmpOp::Ne, xk, xk);
                const ValueId better = b_.cmp(CmpOp::Gt, xk, carried[0]);
                return std::vector<ValueId>{b_.select(
                    b_.binary(BinaryOp::Or, is_nan, better), xk, carried[0])};
              })[0];
          const ValueId mx_fin = b_.binary(
              BinaryOp::And, b_.cmp(CmpOp::Eq, mx, mx),
              b_.cmp(CmpOp::Ne, b_.unary(UnaryOp::Fabs, mx),
                     b_.constant(std::numeric_limits<double>::infinity())));
          return b_.if_else(
              mx_fin,
              [&] {
                const ValueId se = b_.for_loop(
                    zero_i, nm1, {b_.constant(0.0)},
                    [&](ValueId k, const std::vector<ValueId>& carried) {
                      const ValueId term =
                          b_.unary(UnaryOp::Exp,
                                   b_.binary(BinaryOp::Sub, load_at(a, k), mx));
                      return std::vector<ValueId>{
                          b_.binary(BinaryOp::Add, carried[0], term)};
                    })[0];
                return std::vector<ValueId>{
                    b_.binary(BinaryOp::Add, mx, b_.unary(UnaryOp::Log, se))};
              },
              [&] { return std::vector<ValueId>{mx}; });
        },
        [&] {
          return std::vector<ValueId>{
              b_.constant(-std::numeric_limits<double>::infinity())};
        })[0];
    return out;
  }
  // mean / sd / variance: reject empty.
  const ValueId checked_n = b_.if_else(
      b_.cmp(CmpOp::Le, n_val, zero_i),
      [&] {
        MessageSpec spec;
        spec.error = MessageError::InvalidArgument;
        spec.chunks = {nm + ": " + std::string(is_sd ? "x" : "m") +
                       " has size 0, but must have a non-zero size"};
        b_.message(OpKind::Reject, spec, {});
        return std::vector<ValueId>{n_val};
      },
      [&] { return std::vector<ValueId>{n_val}; })[0];
  const ValueId c_nm1 =
      b_.binary(BinaryOp::ISub, checked_n, b_.constant_i32(1));
  if (is_mean) {
    const ValueId tot =
        b_.for_loop(zero_i, c_nm1, {b_.constant(0.0)},
                    [&](ValueId k, const std::vector<ValueId>& carried) {
                      return std::vector<ValueId>{
                          b_.binary(BinaryOp::Add, carried[0], load_at(a, k))};
                    })[0];
    out.v = b_.binary(BinaryOp::Div, tot, b_.cast(CastOp::ToF64, checked_n));
    return out;
  }
  out.v = b_.if_else(
      b_.cmp(CmpOp::Eq, checked_n, b_.constant_i32(1)),
      [&] {
        (void)load_at(a, zero_i);
        return std::vector<ValueId>{b_.constant(0.0)};
      },
      [&] {
        const ValueId n_f = b_.cast(CastOp::ToF64, checked_n);
        const ValueId x0 = load_at(a, zero_i);
        const ValueId st = b_.for_loop(
            b_.constant_i32(1), c_nm1, {b_.constant(0.0)},
            [&](ValueId k, const std::vector<ValueId>& carried) {
              const ValueId d = b_.binary(BinaryOp::Sub, load_at(a, k), x0);
              return std::vector<ValueId>{
                  b_.binary(BinaryOp::Add, carried[0], d)};
            })[0];
        const ValueId dmu = b_.binary(BinaryOp::Div, st, n_f);
        const ValueId ss = b_.for_loop(
            zero_i, c_nm1, {b_.constant(0.0)},
            [&](ValueId k, const std::vector<ValueId>& carried) {
              const ValueId dx = b_.binary(BinaryOp::Sub, load_at(a, k), x0);
              const ValueId d = b_.binary(BinaryOp::Sub, dx, dmu);
              return std::vector<ValueId>{b_.binary(
                  BinaryOp::Add, carried[0], b_.binary(BinaryOp::Mul, d, d))};
            })[0];
        const ValueId var =
            b_.binary(BinaryOp::Div, ss, b_.cast(CastOp::ToF64, c_nm1));
        if (is_var) return std::vector<ValueId>{var};
        const ValueId is_zero = b_.cmp(CmpOp::Le, ss, b_.constant(0.0));
        const ValueId safe_var = b_.select(is_zero, b_.constant(1.0), var);
        return std::vector<ValueId>{b_.select(
            is_zero, b_.constant(0.0), b_.unary(UnaryOp::Sqrt, safe_var))};
      })[0];
  return out;
}

std::optional<Val> Lowerer::try_bounded_linalg(const mir::Expr& e) {
  if (should_prefer_unroll(UnrollSite::BoundedLinalg)) return std::nullopt;
  if (e.fn_lib != mir::Expr::Lib::StanLib || e.args.empty())
    return std::nullopt;
  const std::string& nm = e.name;
  const bool is_chol = nm == "cholesky_decompose" && e.args.size() == 1;
  const bool is_tri = nm == "mdivide_left_tri_low" && e.args.size() == 2;
  const bool is_spd = nm == "mdivide_left_spd" && e.args.size() == 2;
  const bool is_inv_spd = nm == "inverse_spd" && e.args.size() == 1;
  const bool is_logdet = nm == "log_determinant_spd" && e.args.size() == 1;
  const bool is_det = nm == "determinant" && e.args.size() == 1;
  const bool is_mn_chol = (nm == "multi_normal_cholesky_lpdf" ||
                           nm == "multi_normal_cholesky_log") &&
                          e.args.size() == 3;
  const bool is_mn = (nm == "multi_normal_lpdf" || nm == "multi_normal_log") &&
                     e.args.size() == 3;
  const bool is_qf = nm == "quad_form" && e.args.size() == 2;
  const bool is_qf_diag = nm == "quad_form_diag" && e.args.size() == 2;
  const bool is_mm =
      (nm == "multiply" || nm == "Times__") && e.args.size() == 2;
  if (!is_chol && !is_tri && !is_spd && !is_inv_spd && !is_logdet && !is_det &&
      !is_mn_chol && !is_mn && !is_qf && !is_qf_diag && !is_mm)
    return std::nullopt;
  if (is_mm &&
      (mir::language_scalar(e.args[0]) || mir::language_scalar(e.args[1])))
    return std::nullopt;

  // Zero-effect peek: only intercept if an operand is (or contains) a bounded
  // Var or a runtime-bounded 1D/2D slice (keeps static calls 100% untouched).
  bool any_maybe = false;
  for (const mir::Expr& a : e.args)
    if (may_contain_bounded(a, /*include_1d_slices=*/true)) any_maybe = true;
  if (!any_maybe) return std::nullopt;

  std::vector<Val> args;
  std::vector<bool> ad;
  bool any_bounded = false;
  for (const mir::Expr& a : e.args) {
    Val v = expr(a);
    if (v.is_bounded()) any_bounded = true;
    args.push_back(std::move(v));
    ad.push_back(autodiff(a));
  }
  if (!any_bounded) return fallthrough_with_pre_eval(e, std::move(args));
  for (Val& v : args) v = to_real(v);

  auto dim_val = [&](ValueId i32) -> Val {
    Val d;
    d.v = b_.cast(CastOp::ToF64, i32);
    return d;
  };
  auto check_dim_eq = [&](ValueId a, ValueId b, const char* msg) -> ValueId {
    return b_.if_else(
        b_.cmp(CmpOp::Ne, a, b),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::InvalidArgument;
          spec.chunks = {nm + ": " + std::string(msg)};
          b_.message(OpKind::Reject, spec, {});
          return std::vector<ValueId>{a};
        },
        [&] { return std::vector<ValueId>{a}; })[0];
  };
  auto repack_1d = [&](const Val& v, int64_t cap) -> Val {
    if (v.kind != ViewKind::Matrix && v.len == cap) return v;
    return make_bounded_1d(v, b_.constant_i32(0), active_len(v), cap, v.kind,
                           false);
  };
  auto repack_mat = [&](const Val& v, int64_t max_r, int64_t max_c) -> Val {
    if (v.kind == ViewKind::Matrix && v.rows == max_r && v.cols == max_c)
      return v;
    return make_bounded_matrix(v, b_.constant_i32(0), b_.constant_i32(0),
                               active_rows(v), active_cols(v), max_r, max_c);
  };
  auto out_mat = [&](int64_t max_r, int64_t max_c, ValueId rt_r,
                     ValueId rt_c) -> Val {
    Val o;
    o.kind = ViewKind::Matrix;
    o.rows = max_r;
    o.cols = max_c;
    o.len = max_r * max_c;
    o.set_rt_rows(rt_r);
    o.set_rt_cols(rt_c);
    return o;
  };
  auto out_vec = [&](int64_t max_n, ViewKind kind, ValueId rt_n) -> Val {
    Val o;
    o.kind = kind;
    o.len = max_n;
    o.set_rt_rows(rt_n);
    return o;
  };

  if (is_chol || is_inv_spd || is_logdet || is_det) {
    const Val& A = args[0];
    if (A.kind != ViewKind::Matrix) refuse(nm + ": argument must be a matrix");
    const ValueId k =
        check_dim_eq(active_rows(A), active_cols(A), "matrix must be square");
    const int64_t max_n = std::max(A.rows, A.cols);
    const Val Ap = repack_mat(A, max_n, max_n);
    const uint16_t op = is_chol      ? OP_BOUNDED_CHOLESKY
                        : is_inv_spd ? OP_BOUNDED_INVERSE_SPD
                        : is_logdet  ? OP_BOUNDED_LOG_DET_SPD
                                     : OP_BOUNDED_DETERMINANT;
    const Val out =
        (is_chol || is_inv_spd) ? out_mat(max_n, max_n, k, k) : Val{};
    return kernel(op, {Ap, dim_val(k)}, out, 0, ad[0] ? 0x1 : 0x0,
                  {(int32_t)max_n}, nm);
  }

  if (is_tri || is_spd || is_qf) {
    const Val& A = args[0];
    const Val& B = args[1];
    if (A.kind != ViewKind::Matrix)
      refuse(nm + ": first argument must be a matrix");
    const bool b_vec = B.kind == ViewKind::Vector;
    if (!b_vec && B.kind != ViewKind::Matrix)
      refuse(nm + ": second argument must be a vector or matrix");
    const ValueId k_sq = check_dim_eq(active_rows(A), active_cols(A),
                                      "first matrix must be square");
    const ValueId k =
        check_dim_eq(k_sq, active_rows(B), "dimensions must match");
    const int64_t max_n = std::max({A.rows, A.cols, b_vec ? B.len : B.rows});
    const int64_t max_m = b_vec ? 1 : B.cols;
    const ValueId m = b_vec ? b_.constant_i32(1) : active_cols(B);
    const Val Ap = repack_mat(A, max_n, max_n);
    const Val Bp = b_vec ? repack_1d(B, max_n) : repack_mat(B, max_n, max_m);
    const uint16_t op = is_tri   ? OP_BOUNDED_MDIVIDE_LEFT_TRI_LOW
                        : is_spd ? OP_BOUNDED_MDIVIDE_LEFT_SPD
                                 : OP_BOUNDED_QUAD_FORM;
    const uint8_t mask = (uint8_t)((ad[0] ? 0x1 : 0x0) | (ad[1] ? 0x2 : 0x0));
    const Val out = is_qf ? (b_vec ? Val{} : out_mat(max_m, max_m, m, m))
                          : (b_vec ? out_vec(max_n, ViewKind::Vector, k)
                                   : out_mat(max_n, max_m, k, m));
    return kernel(op, {Ap, Bp, dim_val(k), dim_val(m)}, out, 0, mask,
                  {(int32_t)max_n, (int32_t)max_m}, nm);
  }

  if (is_qf_diag) {
    const Val& M = args[0];
    const Val& v = args[1];
    if (M.kind != ViewKind::Matrix ||
        (v.kind != ViewKind::Vector && v.kind != ViewKind::RowVector))
      refuse(nm + ": expected (matrix, vector|row_vector)");
    const ValueId k_sq =
        check_dim_eq(active_rows(M), active_cols(M), "matrix must be square");
    const ValueId k =
        check_dim_eq(k_sq, active_len(v), "dimensions must match");
    const int64_t max_n = std::max({M.rows, M.cols, v.len});
    const Val Mp = repack_mat(M, max_n, max_n);
    const Val vp = repack_1d(v, max_n);
    const uint8_t mask = (uint8_t)((ad[0] ? 0x1 : 0x0) | (ad[1] ? 0x2 : 0x0));
    return kernel(OP_BOUNDED_QUAD_FORM_DIAG, {Mp, vp, dim_val(k)},
                  out_mat(max_n, max_n, k, k), 0, mask, {(int32_t)max_n}, nm);
  }

  if (is_mn_chol || is_mn) {
    const Val& y = args[0];
    const Val& mu = args[1];
    const Val& S = args[2];
    if ((y.kind != ViewKind::Vector && y.kind != ViewKind::RowVector) ||
        (mu.kind != ViewKind::Vector && mu.kind != ViewKind::RowVector) ||
        S.kind != ViewKind::Matrix)
      refuse(nm + ": expected (vector, vector, matrix)");
    const ValueId k0 =
        check_dim_eq(active_len(y), active_len(mu), "y and mu size mismatch");
    const ValueId k1 =
        check_dim_eq(active_rows(S), active_cols(S), "matrix must be square");
    const ValueId k =
        check_dim_eq(k0, k1, "vector and matrix dimensions must match");
    const int64_t max_n = std::max({y.len, mu.len, S.rows, S.cols});
    const Val yp = repack_1d(y, max_n);
    const Val mup = repack_1d(mu, max_n);
    const Val Sp = repack_mat(S, max_n, max_n);
    const uint8_t active = (uint8_t)((ad[0] ? 0x1 : 0x0) | (ad[1] ? 0x2 : 0x0) |
                                     (ad[2] ? 0x4 : 0x0));
    const uint8_t variant = DensityMode{active, false, propto_active(e)}.byte();
    const uint16_t op =
        is_mn_chol ? OP_BOUNDED_MULTI_NORMAL_CHOLESKY : OP_BOUNDED_MULTI_NORMAL;
    return kernel(op, {yp, mup, Sp, dim_val(k)}, Val{}, variant, active,
                  {(int32_t)max_n}, nm);
  }

  // OP_BOUNDED_MATMUL: Matrix*Matrix, Matrix*Vector, RowVector*Matrix,
  // RowVector*Vector, Vector*RowVector.
  const Val& A = args[0];
  const Val& B = args[1];
  const bool a_mat = A.kind == ViewKind::Matrix;
  const bool a_rv = A.kind == ViewKind::RowVector;
  const bool a_vec = A.kind == ViewKind::Vector;
  const bool b_mat = B.kind == ViewKind::Matrix;
  const bool b_vec = B.kind == ViewKind::Vector;
  const bool b_rv = B.kind == ViewKind::RowVector;
  const bool outer = a_vec && b_rv;
  if (!outer && ((!a_mat && !a_rv) || (!b_mat && !b_vec)))
    refuse(nm + ": unsupported bounded multiplication shapes");
  const ValueId r = a_mat   ? active_rows(A)
                    : outer ? active_len(A)
                            : b_.constant_i32(1);
  const ValueId k = outer ? b_.constant_i32(1)
                          : check_dim_eq(a_mat ? active_cols(A) : active_len(A),
                                         b_mat ? active_rows(B) : active_len(B),
                                         "inner dimensions must match");
  const ValueId c = b_mat   ? active_cols(B)
                    : outer ? active_len(B)
                            : b_.constant_i32(1);
  const int64_t max_r = a_mat ? A.rows : (outer ? A.len : 1);
  const int64_t max_k =
      outer ? 1 : std::max(a_mat ? A.cols : A.len, b_mat ? B.rows : B.len);
  const int64_t max_c = b_mat ? B.cols : (outer ? B.len : 1);
  const Val Ap =
      a_mat ? repack_mat(A, max_r, max_k) : repack_1d(A, outer ? max_r : max_k);
  const Val Bp =
      b_mat ? repack_mat(B, max_k, max_c) : repack_1d(B, outer ? max_c : max_k);
  const uint8_t mask = (uint8_t)((ad[0] ? 0x1 : 0x0) | (ad[1] ? 0x2 : 0x0));
  Val out;
  if ((a_mat && b_mat) || outer)
    out = out_mat(max_r, max_c, r, c);
  else if (a_mat && b_vec)
    out = out_vec(max_r, ViewKind::Vector, r);
  else if (a_rv && b_mat)
    out = out_vec(max_c, ViewKind::RowVector, c);
  return kernel(OP_BOUNDED_MATMUL, {Ap, Bp, dim_val(r), dim_val(k), dim_val(c)},
                out, 0, mask, {(int32_t)max_r, (int32_t)max_k, (int32_t)max_c},
                nm);
}

namespace {
bool is_elementwise_slice_funapp(const mir::Expr& e);
}

std::optional<Val> Lowerer::try_bounded_elementwise(const mir::Expr& e) {
  if (e.fn_lib != mir::Expr::Lib::StanLib || e.args.empty() ||
      e.args.size() > 2)
    return std::nullopt;
  if (!is_elementwise_slice_funapp(e)) return std::nullopt;
  // Zero-effect peek: only intercept when an operand may contain a bounded
  // container so static models incur zero cost.
  bool any_maybe = false;
  for (const mir::Expr& a : e.args)
    if (may_contain_bounded(a)) any_maybe = true;
  if (!any_maybe) return std::nullopt;

  std::vector<Val> args;
  bool any_bounded = false;
  size_t shape_idx = 0;
  for (size_t k = 0; k < e.args.size(); ++k) {
    Val v = expr(e.args[k]);
    if (v.is_bounded()) {
      any_bounded = true;
      shape_idx = k;
    }
    args.push_back(std::move(v));
  }
  if (!any_bounded) return fallthrough_with_pre_eval(e, std::move(args));
  for (Val& v : args)
    if (!v.is_int) v = to_real(v);
  const Val& shape = args[shape_idx];
  const bool is_mat = shape.kind == ViewKind::Matrix;
  const ValueId rt_r = active_rows(shape);
  const ValueId rt_c = active_cols(shape);
  if (args.size() == 2 && !args[0].scalar() && !args[1].scalar()) {
    const ValueId ar = active_rows(args[0]), br = active_rows(args[1]);
    const ValueId ac = active_cols(args[0]), bc = active_cols(args[1]);
    const ValueId mismatch =
        is_mat ? b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Ne, ar, br),
                           b_.cmp(CmpOp::Ne, ac, bc))
               : b_.cmp(CmpOp::Ne, ar, br);
    b_.if_else(
        mismatch,
        [&] {
          MessageSpec spec;
          spec.error = MessageError::InvalidArgument;
          spec.chunks = {e.name + ": bounded operands differ in size"};
          b_.message(OpKind::Reject, spec, {});
          return std::vector<ValueId>{};
        },
        [] { return std::vector<ValueId>{}; });
  }
  Val out = bounded_zero_container(
      shape.kind, shape.leaf, shape.rows, shape.cols, shape.len, shape.dims,
      e.unsized.leaf == mir::UnsizedLeaf::Int, rt_r, is_mat ? rt_c : ValueId{});
  const ValueId zero_i = b_.constant_i32(0);
  const auto emit_scalar_op = [&](const std::vector<Val>& s_args) -> ValueId {
    std::vector<std::string> added;
    std::vector<std::pair<std::string, std::optional<bool>>> saved_formals;
    mir::Expr call_e = e;
    call_e.args.clear();
    call_e.unsized.depth = 0;
    bool all_data = true;
    for (size_t k = 0; k < s_args.size(); ++k) {
      const std::string tnm = "__b_" + std::to_string(k) + "_" +
                              std::to_string((uintptr_t)this & 0xFFFFu);
      const bool ad = autodiff(e.args[k]);
      scopes_.back()[tnm] = Binding{s_args[k], ad};
      added.push_back(tnm);
      auto fit = frame().formals.find(tnm);
      saved_formals.emplace_back(tnm, fit != frame().formals.end()
                                          ? std::optional<bool>(fit->second)
                                          : std::nullopt);
      frame().formals[tnm] = ad;
      mir::Expr v;
      v.kind = mir::Expr::Var;
      v.name = tnm;
      v.unsized.depth = 0;
      v.unsized.leaf =
          s_args[k].is_int ? mir::UnsizedLeaf::Int : mir::UnsizedLeaf::Real;
      v.data_only = !ad;
      all_data = all_data && v.data_only;
      call_e.args.push_back(std::move(v));
    }
    call_e.data_only = all_data;
    auto cleanup = [&] {
      for (const std::string& nm : added) scopes_.back().erase(nm);
      for (const auto& [nm, prev] : saved_formals) {
        if (prev)
          frame().formals[nm] = *prev;
        else
          frame().formals.erase(nm);
      }
    };
    try {
      Val r = call(call_e);
      cleanup();
      ValueId rv = materialize(out.is_int ? r : to_real(r));
      if (out.is_int) rv = b_.cast(CastOp::ToF64, rv);
      return rv;
    } catch (...) {
      cleanup();
      throw;
    }
  };
  const auto load_arg = [&](const Val& v, ValueId off) -> Val {
    if (v.scalar()) return v;
    Val s;
    s.is_int = v.is_int;
    ValueId elem = b_.extract(materialize(v), {off});
    if (v.is_int) elem = b_.cast(CastOp::ToI32, elem);
    s.v = elem;
    return s;
  };
  if (is_mat) {
    const ValueId nonempty =
        b_.binary(BinaryOp::And, b_.cmp(CmpOp::Gt, rt_r, zero_i),
                  b_.cmp(CmpOp::Gt, rt_c, zero_i));
    out.v = b_.if_else(
        nonempty,
        [&] {
          const ValueId rm1 =
              b_.binary(BinaryOp::ISub, rt_r, b_.constant_i32(1));
          const ValueId cm1 =
              b_.binary(BinaryOp::ISub, rt_c, b_.constant_i32(1));
          const ValueId ld_v = b_.constant_i32((int32_t)shape.rows);
          return std::vector<ValueId>{b_.for_loop(
              zero_i, cm1, {out.v},
              [&](ValueId j, const std::vector<ValueId>& outer_c) {
                const ValueId col_off = b_.binary(BinaryOp::IMul, j, ld_v);
                return std::vector<ValueId>{b_.for_loop(
                    zero_i, rm1, {outer_c[0]},
                    [&](ValueId i, const std::vector<ValueId>& inner_c) {
                      const ValueId out_off =
                          b_.binary(BinaryOp::IAdd, col_off, i);
                      std::vector<Val> sa;
                      sa.reserve(args.size());
                      for (const Val& a : args) {
                        const ValueId a_off =
                            a.scalar()
                                ? zero_i
                                : b_.binary(BinaryOp::IAdd,
                                            b_.binary(BinaryOp::IMul, j,
                                                      b_.constant_i32(
                                                          (int32_t)a.rows)),
                                            i);
                        sa.push_back(load_arg(a, a_off));
                      }
                      return std::vector<ValueId>{
                          b_.insert(inner_c[0], {out_off}, emit_scalar_op(sa))};
                    })[0]};
              })[0]};
        },
        [&] { return std::vector<ValueId>{out.v}; })[0];
    return out;
  }
  const ValueId nonempty = b_.cmp(CmpOp::Gt, rt_r, zero_i);
  out.v = b_.if_else(
      nonempty,
      [&] {
        const ValueId rm1 = b_.binary(BinaryOp::ISub, rt_r, b_.constant_i32(1));
        return std::vector<ValueId>{
            b_.for_loop(zero_i, rm1, {out.v},
                        [&](ValueId k, const std::vector<ValueId>& carried) {
                          std::vector<Val> sa;
                          sa.reserve(args.size());
                          for (const Val& a : args)
                            sa.push_back(load_arg(a, k));
                          return std::vector<ValueId>{
                              b_.insert(carried[0], {k}, emit_scalar_op(sa))};
                        })[0]};
      },
      [&] { return std::vector<ValueId>{out.v}; })[0];
  return out;
}

std::optional<Lowerer::RangeArgument> Lowerer::runtime_range(
    const mir::Expr& arg) {
  // Matched on the syntax alone, so a call that is not ranged evaluates
  // nothing here.
  if (!vector_range(arg)) return std::nullopt;
  const mir::Expr& lo_e = arg.args[1].args[0];
  const mir::Expr& hi_e = arg.args[1].args[1];
  if (arg.args[0].kind == mir::Expr::Var) {
    if (const Binding* b = lookup(arg.args[0].name); b && b->val.is_bounded())
      return std::nullopt;
  }
  // Stan evaluates v, then lo, then hi, each once, and then checks the
  // bounds. A bound can have an effect (a _lp function) or throw, so
  // neither is evaluated again, whatever it turns out to be.
  RangeArgument out;
  const Val base = expr(arg.args[0]);
  const Val lo = expr(lo_e);
  const Val hi = expr(hi_e);
  if (!lo.scalar() || !lo.is_int || !hi.scalar() || !hi.is_int)
    refuse("a range bound must be an int");
  // Known bounds of a variable: the static slice, from a copy of the
  // argument with the bounds as literals, which reads the variable again
  // but no bound. Another v keeps its one evaluation as a range.
  if (lo.known && hi.known && arg.args[0].kind == mir::Expr::Var) {
    mir::Expr literal = arg;
    for (int k = 0; k < 2; ++k) {
      mir::Expr& bound = literal.args[1].args[(size_t)k];
      const long v = (long)(k == 0 ? lo : hi).kv[0];
      bound.kind = mir::Expr::LitInt;
      bound.lit_i = v;
      bound.raw = std::to_string(v);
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
  const std::vector<ValueId> checked = b_.if_else(
      b_.cmp(CmpOp::Le, r.lo, r.hi),
      [&] {
        const ValueId lo_c =
            b_.check_index(r.lo, r.base.len, "vector[min_max] min indexing");
        const ValueId hi_c =
            b_.check_index(r.hi, r.base.len, "vector[min_max] max indexing");
        return std::vector<ValueId>{lo_c, hi_c};
      },
      [&] { return std::vector<ValueId>{r.lo, r.hi}; });
  r.lo = checked[0];
  r.hi = checked[1];
  return out;
}

const mir::Expr& Lowerer::with_argument(const mir::Expr& e, size_t k,
                                        const mir::Expr& arg) {
  mir::Expr copy = e;
  copy.args.at(k) = arg;
  return rewritten_exprs_.emplace_back(std::move(copy));
}

Val Lowerer::ranged_kernel(uint16_t opcode, const std::vector<RuntimeRange>& rs,
                           Val out, uint8_t variant, uint8_t adjoint_mask,
                           const std::string& name) {
  // The kernel reads elements lo..hi of input k as a slice of input k; the
  // bounds of range k are inputs n + 2k and n + 2k + 1, read again by the
  // backward to place the adjoint.
  const int n = (int)rs.size();
  if (n < 1 || n > 2) refuse(name + ": a kernel takes one or two ranges");
  std::vector<int64_t> lens;
  for (const RuntimeRange& r : rs) lens.push_back(r.base.len);
  lens.insert(lens.end(), (size_t)(2 * n), 1);
  KernelSite site;
  if (!bind_kernel_site(opcode, variant, lens, 1, {}, nullptr, &site))
    refuse(name + ": graph kernel is unavailable");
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
  std::vector<ValueId> bound_ins;
  for (const RuntimeRange& r : rs) {
    bound_ins.push_back(b_.cast(CastOp::ToF64, r.lo));
    bound_ins.push_back(b_.cast(CastOp::ToF64, r.hi));
  }
  std::vector<ValueId> ins;
  for (const RuntimeRange& r : rs) ins.push_back(materialize(r.base));
  ins.insert(ins.end(), bound_ins.begin(), bound_ins.end());
  out.v = b_.call_kernel(at, ins, {Type::scalar()})[0];
  out.known = false;
  out.kv.clear();
  return out;
}

namespace {

bool is_1d_container_expr(const mir::Expr& e) {
  if (e.unsized.depth == 0)
    return e.unsized.leaf == mir::UnsizedLeaf::Vector ||
           e.unsized.leaf == mir::UnsizedLeaf::RowVector;
  if (e.unsized.depth == 1)
    return e.unsized.leaf == mir::UnsizedLeaf::Real ||
           e.unsized.leaf == mir::UnsizedLeaf::Int;
  return false;
}

bool is_scalar_expr(const mir::Expr& e) {
  return e.unsized.depth == 0 && (e.unsized.leaf == mir::UnsizedLeaf::Real ||
                                  e.unsized.leaf == mir::UnsizedLeaf::Int);
}

bool is_1d_slice_expr(const mir::Expr& e) {
  return e.kind == mir::Expr::Indexed && e.args.size() == 2 &&
         is_1d_container_expr(e.args[0]) &&
         e.args[1].kind == mir::Expr::IndexBetween &&
         e.args[1].args.size() == 2;
}

bool is_runtime_1d_slice_expr(const mir::Expr& e) {
  return is_1d_slice_expr(e) && (e.args[1].args[0].kind != mir::Expr::LitInt ||
                                 e.args[1].args[1].kind != mir::Expr::LitInt);
}

bool is_elementwise_slice_funapp(const mir::Expr& e) {
  if (e.kind != mir::Expr::FunApp || e.fn_lib != mir::Expr::Lib::StanLib)
    return false;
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
      return is_scalar_expr(e.args[1]);
  }
  if (e.args.size() == 3 && e.name == "fma") return true;
  return shaped_builtin_spec(e.name, e.args.size(),
                             BuiltinShapePolicy::Elementwise) != nullptr;
}

// Pure syntax match: returns true iff `e` is a scalar or a 1D elementwise
// expression over scalars, 1D containers, and/or runtime 1D slices.
// Sets `*has_runtime_slice` when at least one runtime slice is seen.
bool match_slice_expr(const mir::Expr& e, bool* has_runtime_slice) {
  if (is_scalar_expr(e)) return true;
  if (is_1d_slice_expr(e)) {
    if (is_runtime_1d_slice_expr(e)) *has_runtime_slice = true;
    return true;
  }
  if (e.kind == mir::Expr::Promotion && e.args.size() == 1)
    return match_slice_expr(e.args[0], has_runtime_slice);
  if (is_elementwise_slice_funapp(e)) {
    for (const mir::Expr& a : e.args)
      if (!match_slice_expr(a, has_runtime_slice)) return false;
    return true;
  }
  if (is_1d_container_expr(e) && e.kind != mir::Expr::Indexed) return true;
  return false;
}

bool is_slice_loop_density(const DensitySpec& spec, const mir::Expr& e) {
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
  const auto ends_with = [&](std::string_view suffix) {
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

std::optional<Val> Lowerer::dot_product_of_runtime_ranges(const mir::Expr& e) {
  // dot_product(x[a:b], y[c:d]) where a bound is a runtime integer (a
  // convolution's window): one dot over the two ranges in place, so a loop
  // of them stays rolled. An argument that is not a range is the range of
  // all its elements. Stan evaluates x's argument and checks its range,
  // then y's, then checks that the two sizes match; each argument is
  // evaluated once.
  if (e.fn_lib != mir::Expr::Lib::StanLib || e.name != "dot_product" ||
      e.args.size() != 2)
    return std::nullopt;
  const BuiltinSpec* paired =
      shaped_builtin_spec(e.name, 2, BuiltinShapePolicy::PairedReduction);
  if (!paired) return std::nullopt;
  const auto vector_like = [](const mir::Expr& a) {
    return mir::is_unsized(a, mir::UnsizedLeaf::Vector) ||
           mir::is_unsized(a, mir::UnsizedLeaf::RowVector);
  };
  // Whether each argument is a range with a bound that is not a literal,
  // from the syntax alone: nothing is evaluated before the call is known
  // to lower here.
  const bool is_range[2] = {vector_range(e.args[0]), vector_range(e.args[1])};
  if (!is_range[0] && !is_range[1]) return std::nullopt;
  for (int k = 0; k < 2; ++k) {
    if (is_range[k]) continue;
    bool nested_rt_slice = false;
    if (match_slice_expr(e.args[k], &nested_rt_slice) && nested_rt_slice)
      return std::nullopt;
    if (!vector_like(e.args[k])) return std::nullopt;
  }
  // Each argument in order: a range with runtime bounds, or a value (a
  // whole vector, or a range whose bounds turned out known).
  std::optional<RuntimeRange> rs[2];
  Val whole[2];
  for (int k = 0; k < 2; ++k) {
    const mir::Expr& a = e.args[(size_t)k];
    if (!is_range[k]) {
      whole[k] = to_real(expr(a));
      continue;
    }
    const std::optional<RangeArgument> got = runtime_range(a);
    if (!got) refuse("internal: dot_product range did not match");
    if (got->literal)
      whole[k] = to_real(expr(*got->literal));
    else
      rs[k] = got->range;
  }
  // Every bound known: the ordinary dot of the two values.
  if (!rs[0] && !rs[1]) return paired_reduction(e, *paired, whole[0], whole[1]);
  std::vector<ValueId> sizes;
  bool empty = false;
  for (int k = 0; k < 2; ++k) {
    if (!rs[k]) {
      if (whole[k].scalar()) refuse("dot_product of a scalar");
      RuntimeRange r;
      r.base = whole[k];
      r.lo = b_.constant_i32(1);
      r.hi = b_.constant_i32((int32_t)r.base.len);
      rs[k] = r;
    }
    const RuntimeRange& r = *rs[k];
    empty = empty || r.base.len == 0;
    // The range's size: hi - lo + 1, or 0 when hi < lo.
    const ValueId span =
        b_.binary(BinaryOp::IAdd, b_.binary(BinaryOp::ISub, r.hi, r.lo),
                  b_.constant_i32(1));
    sizes.push_back(
        b_.select(b_.cmp(CmpOp::Le, r.lo, r.hi), span, b_.constant_i32(0)));
  }
  // Stan Math's check_matching_sizes. The second range's bounds come out of
  // the If, so the dot cannot run before the check.
  RuntimeRange& y = *rs[1];
  const std::vector<ValueId> checked = b_.if_else(
      b_.cmp(CmpOp::Ne, sizes[0], sizes[1]),
      [&] {
        MessageSpec spec;
        spec.chunks = {"dot_product: size of v1 (", ") and size of v2 (",
                       ") must match in size"};
        spec.error = MessageError::InvalidArgument;
        MessageShape shape;
        shape.integer = true;
        spec.shapes = {shape, shape};
        b_.message(OpKind::Reject, spec, {sizes[0], sizes[1]});
        return std::vector<ValueId>{y.lo, y.hi};
      },
      [&] { return std::vector<ValueId>{y.lo, y.hi}; });
  y.lo = checked[0];
  y.hi = checked[1];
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
    std::string temp_name;
    bool has_zero_base = false;
  };

  Lowerer& L;
  const mir::Expr& e;
  const std::string& name;
  bool is_sum = false;
  bool is_mean = false;
  bool is_sd = false;
  bool is_var = false;
  bool is_prod = false;
  bool is_lse = false;
  bool is_min = false;
  bool is_max = false;
  bool is_dot = false;
  bool is_sqdist = false;
  bool is_dotself = false;
  bool is_density = false;
  const FunctionSpec* registered = nullptr;
  const DensitySpec* dspec = nullptr;

  std::vector<SliceLeaf> leaves;
  std::vector<size_t> container_leaves;
  std::vector<bool> arg_has_container;
  std::vector<mir::Expr> lane_args;
  size_t next_leaf = 0;

  RuntimeSliceCtx(Lowerer& lowerer, const mir::Expr& expr_in)
      : L(lowerer), e(expr_in), name(expr_in.name) {}

  bool is_known_int_pure(const mir::Expr& ex) const {
    if (ex.kind == mir::Expr::LitInt) return true;
    if (ex.kind == mir::Expr::Var) {
      if (const Binding* b = L.lookup(ex.name))
        return b->val.scalar() && b->val.is_int && b->val.known;
      return false;
    }
    if (ex.kind == mir::Expr::FunApp && ex.fn_lib == mir::Expr::Lib::StanLib &&
        !ex.args.empty() &&
        (ex.name == "Plus__" || ex.name == "Minus__" || ex.name == "Times__" ||
         ex.name == "PMinus__" || ex.name == "PPlus__")) {
      for (const mir::Expr& sub : ex.args)
        if (!is_known_int_pure(sub)) return false;
      return true;
    }
    return false;
  }

  bool has_unknown_slice(const mir::Expr& n) const {
    if (is_1d_slice_expr(n)) {
      if (is_known_int_pure(n.args[1].args[0]) &&
          is_known_int_pure(n.args[1].args[1]))
        return false;
      if (L.is_fixed_width_affine_slice_pure(n)) return false;
      return true;
    }
    for (const mir::Expr& sub : n.args)
      if (has_unknown_slice(sub)) return true;
    return false;
  }

  bool match_and_classify() {
    if (e.fn_lib != mir::Expr::Lib::StanLib || e.args.empty()) return false;
    is_sum = name == "sum";
    is_mean = name == "mean";
    is_sd = name == "sd";
    is_var = name == "variance";
    is_prod = name == "prod";
    is_lse = name == "log_sum_exp";
    is_min = name == "min";
    is_max = name == "max";
    is_dot = name == "dot_product";
    is_sqdist = name == "squared_distance";
    is_dotself = name == "dot_self";
    const bool is_red1 = is_sum || is_mean || is_sd || is_var || is_prod ||
                         is_lse || is_min || is_max || is_dotself;
    const bool is_red2 = is_dot || is_sqdist;

    if (is_red1) {
      if (e.args.size() != 1 || mir::is_unsized(e, mir::UnsizedLeaf::Int))
        return false;
    } else if (is_red2) {
      if (e.args.size() != 2 || mir::is_unsized(e, mir::UnsizedLeaf::Int))
        return false;
    } else {
      registered = function_spec(e);
      dspec = registered != nullptr ? registered->density() : nullptr;
      if (dspec == nullptr || !is_slice_loop_density(*dspec, e)) return false;
      is_density = true;
    }

    // Pure syntax check before evaluating anything.
    bool has_rt_slice = false;
    for (const mir::Expr& a : e.args) {
      if (!match_slice_expr(a, &has_rt_slice)) return false;
    }
    if (!has_rt_slice) return false;
    if (L.should_prefer_unroll(UnrollSite::RuntimeSliceLoop)) return false;
    // Verify at least one slice bound is genuinely unknown at lowering time
    // (not merely a non-literal data variable like `y[1:N]`, which belongs on
    // the vectorized static kernel path). Pure syntax/scope check only — NEVER
    // call try_int()/expr() here, or effectful bounds like lo_lp(x) run twice!
    bool any_unknown = false;
    for (const mir::Expr& a : e.args)
      if (has_unknown_slice(a)) any_unknown = true;
    return any_unknown;
  }

  size_t eval_slice_node(const mir::Expr& node, bool promote_to_real) {
    if (node.kind == mir::Expr::Promotion && node.args.size() == 1)
      return eval_slice_node(node.args[0], true);
    if (is_scalar_expr(node)) {
      SliceLeaf lf;
      lf.is_scalar = true;
      const Val v = L.expr(node);
      if (!v.scalar()) L.refuse(name + ": expected a scalar leaf");
      lf.is_ad = L.autodiff(node);
      lf.scalar = (promote_to_real && !v.is_int) ? v
                  : promote_to_real              ? L.to_real(v)
                                                 : v;
      lf.is_int = lf.scalar.is_int;
      leaves.push_back(std::move(lf));
      return leaves.size() - 1;
    }
    if (is_1d_slice_expr(node)) {
      SliceLeaf lf;
      const bool is_arr = node.args[0].unsized.depth == 1;
      const Val base = L.expr(node.args[0]);
      const Val lo_v = L.expr(node.args[1].args[0]);
      const Val hi_v = L.expr(node.args[1].args[1]);
      if (!lo_v.scalar() || !lo_v.is_int || !hi_v.scalar() || !hi_v.is_int)
        L.refuse(name + ": range bounds must be integers");
      lf.is_ad = L.autodiff(node.args[0]);
      lf.is_int = !promote_to_real && base.is_int;
      lf.base = promote_to_real ? L.to_real(base) : base;
      lf.has_zero_base = lf.base.len == 0;
      const ValueId lo_raw = L.materialize(lo_v);
      const ValueId hi_raw = L.materialize(hi_v);
      const char* lo_lbl =
          is_arr ? "array[..., ...] index" : "vector[min_max] min indexing";
      const char* hi_lbl =
          is_arr ? "array[..., ...] index" : "vector[min_max] max indexing";
      const std::vector<ValueId> checked = L.b_.if_else(
          L.b_.cmp(CmpOp::Le, lo_raw, hi_raw),
          [&] {
            const ValueId lo_c = L.b_.check_index(lo_raw, lf.base.len, lo_lbl);
            const ValueId hi_c = L.b_.check_index(hi_raw, lf.base.len, hi_lbl);
            return std::vector<ValueId>{lo_c, hi_c};
          },
          [&] { return std::vector<ValueId>{lo_raw, hi_raw}; });
      const ValueId lo_c = checked[0];
      const ValueId hi_c = checked[1];
      lf.lo0 = L.b_.binary(BinaryOp::ISub, lo_c, L.b_.constant_i32(1));
      const ValueId span =
          L.b_.binary(BinaryOp::IAdd, L.b_.binary(BinaryOp::ISub, hi_c, lo_c),
                      L.b_.constant_i32(1));
      lf.len = L.b_.select(L.b_.cmp(CmpOp::Le, lo_c, hi_c), span,
                           L.b_.constant_i32(0));
      leaves.push_back(std::move(lf));
      const size_t id = leaves.size() - 1;
      container_leaves.push_back(id);
      return id;
    }
    if (is_elementwise_slice_funapp(node)) {
      for (const mir::Expr& a : node.args) (void)eval_slice_node(a, false);
      return SIZE_MAX;
    }
    // Whole 1D container leaf.
    SliceLeaf lf;
    const Val base = L.expr(node);
    if (base.scalar()) L.refuse(name + ": expected a 1D container leaf");
    lf.is_ad = L.autodiff(node);
    lf.is_int = !promote_to_real && base.is_int;
    lf.base = promote_to_real ? L.to_real(base) : base;
    lf.has_zero_base = lf.base.len == 0;
    lf.lo0 = L.b_.constant_i32(0);
    lf.len = L.b_.constant_i32((int32_t)lf.base.len);
    leaves.push_back(std::move(lf));
    const size_t id = leaves.size() - 1;
    container_leaves.push_back(id);
    return id;
  }

  mir::Expr rewrite_lane_expr(const mir::Expr& node, bool promote_to_real) {
    if (node.kind == mir::Expr::Promotion && node.args.size() == 1)
      return rewrite_lane_expr(node.args[0], true);
    if (!is_scalar_expr(node) && !is_1d_slice_expr(node) &&
        is_elementwise_slice_funapp(node)) {
      mir::Expr c = node;
      c.unsized.depth = 0;
      c.args.clear();
      bool all_data = true;
      for (const mir::Expr& a : node.args) {
        mir::Expr ra = rewrite_lane_expr(a, false);
        all_data = all_data && ra.data_only;
        c.args.push_back(std::move(ra));
      }
      c.data_only = all_data;
      return c;
    }
    SliceLeaf& lf = leaves.at(next_leaf++);
    lf.temp_name = "__sl_" + std::to_string(next_leaf - 1) + "_" +
                   std::to_string((uintptr_t)&L & 0xFFFFu);
    mir::Expr v;
    v.kind = mir::Expr::Var;
    v.name = lf.temp_name;
    v.unsized.depth = 0;
    v.unsized.leaf = (!promote_to_real && lf.is_int) ? mir::UnsizedLeaf::Int
                                                     : mir::UnsizedLeaf::Real;
    v.data_only = !lf.is_ad;
    return v;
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
    if (container_leaves.empty()) L.refuse(name + ": internal missing slice");
    lane_args.reserve(e.args.size());
    for (const mir::Expr& a : e.args)
      lane_args.push_back(rewrite_lane_expr(a, false));
  }

  std::pair<ValueId, bool> check_lengths() {
    ValueId n_val = leaves[container_leaves[0]].len;
    bool any_zero_base = leaves[container_leaves[0]].has_zero_base;
    for (size_t m = 1; m < container_leaves.size(); ++m) {
      const SliceLeaf& other = leaves[container_leaves[m]];
      any_zero_base = any_zero_base || other.has_zero_base;
      n_val = L.b_.if_else(
          L.b_.cmp(CmpOp::Ne, n_val, other.len),
          [&] {
            MessageSpec spec;
            spec.error = MessageError::InvalidArgument;
            spec.chunks = {name + ": slice length ", " does not match ", ""};
            MessageShape sh;
            sh.integer = true;
            spec.shapes = {sh, sh};
            L.b_.message(OpKind::Reject, spec, {n_val, other.len});
            return std::vector<ValueId>{n_val};
          },
          [&] { return std::vector<ValueId>{n_val}; })[0];
    }
    return {n_val, any_zero_base};
  }

  Val emit_empty_error(const std::string& msg) {
    L.deferred_error(MessageError::InvalidArgument, msg);
    return known_scalar(0.0, false);
  }

  ValueId emit_empty_density() {
    std::vector<std::string> added;
    std::vector<std::pair<std::string, std::optional<bool>>> saved_formals;
    mir::Expr call_e = e;
    call_e.args.clear();
    call_e.unsized.depth = 0;
    call_e.unsized.leaf = mir::UnsizedLeaf::Real;
    bool all_data = true;
    const auto bind_temp = [&](const std::string& nm, const Val& v, bool ad) {
      L.scopes_.back()[nm] = Binding{v, ad};
      added.push_back(nm);
      auto fit = L.frame().formals.find(nm);
      if (fit != L.frame().formals.end())
        saved_formals.emplace_back(nm, fit->second);
      else
        saved_formals.emplace_back(nm, std::nullopt);
      L.frame().formals[nm] = ad;
    };
    for (const SliceLeaf& lf : leaves)
      if (lf.is_scalar) bind_temp(lf.temp_name, lf.scalar, lf.is_ad);
    for (size_t i = 0; i < e.args.size(); ++i) {
      if (!arg_has_container[i]) {
        all_data = all_data && lane_args[i].data_only;
        call_e.args.push_back(lane_args[i]);
        continue;
      }
      const bool is_int_arg =
          dspec->evaluation == DensityEvaluationPolicy::AllInteger ||
          (int)i < dspec->integer_args;
      Val empty;
      empty.known = true;
      empty.len = 0;
      empty.is_int = is_int_arg;
      if (is_int_arg) {
        empty.kind = ViewKind::Array;
        empty.dims = {0};
      } else {
        empty.kind = ViewKind::Vector;
      }
      const std::string enm = "__sl_empty_" + std::to_string(i) + "_" +
                              std::to_string((uintptr_t)&L & 0xFFFFu);
      bind_temp(enm, empty, false);
      mir::Expr ev;
      ev.kind = mir::Expr::Var;
      ev.name = enm;
      ev.unsized.depth = is_int_arg ? 1 : 0;
      ev.unsized.leaf =
          is_int_arg ? mir::UnsizedLeaf::Int : mir::UnsizedLeaf::Vector;
      ev.data_only = true;
      call_e.args.push_back(std::move(ev));
    }
    call_e.data_only = all_data;
    auto cleanup = [&] {
      for (const std::string& nm : added) L.scopes_.back().erase(nm);
      for (const auto& [nm, prev] : saved_formals) {
        if (prev)
          L.frame().formals[nm] = *prev;
        else
          L.frame().formals.erase(nm);
      }
    };
    try {
      const Val r = L.density(call_e, *dspec);
      cleanup();
      return L.materialize(L.to_real(r));
    } catch (...) {
      cleanup();
      throw;
    }
  }

  Val emit_empty_result() {
    if (is_density) {
      Val res;
      res.v = emit_empty_density();
      return res;
    }
    if (is_sum || is_dot || is_sqdist || is_dotself)
      return known_scalar(0.0, false);
    if (is_prod) return known_scalar(1.0, false);
    if (is_lse || is_max)
      return known_scalar(-std::numeric_limits<double>::infinity(), false);
    if (is_min)
      return known_scalar(std::numeric_limits<double>::infinity(), false);
    if (is_mean)
      return emit_empty_error(
          "mean: m has size 0, but must have a non-zero size");
    if (is_sd)
      return emit_empty_error(
          "sd: x has size 0, but must have a non-zero size");
    return emit_empty_error(
        "variance: m has size 0, but must have a non-zero size");
  }

  template <typename Fn>
  Val with_lane(ValueId k, const Fn& fn) {
    std::vector<std::string> added;
    std::vector<std::pair<std::string, std::optional<bool>>> saved_formals;
    const bool saved_ro = L.rolled_outcomes_;
    const UnrollContext saved_unroll = L.unroll_;
    for (const SliceLeaf& lf : leaves) {
      Val lv;
      if (lf.is_scalar) {
        lv = lf.scalar;
      } else {
        lv.is_int = lf.is_int;
        const ValueId idx = L.b_.binary(BinaryOp::IAdd, lf.lo0, k);
        ValueId elem = L.b_.extract(L.materialize(lf.base), {idx});
        if (lf.is_int) elem = L.b_.cast(CastOp::ToI32, elem);
        lv.v = elem;
      }
      L.scopes_.back()[lf.temp_name] = Binding{lv, lf.is_ad};
      added.push_back(lf.temp_name);
      auto fit = L.frame().formals.find(lf.temp_name);
      if (fit != L.frame().formals.end())
        saved_formals.emplace_back(lf.temp_name, fit->second);
      else
        saved_formals.emplace_back(lf.temp_name, std::nullopt);
      L.frame().formals[lf.temp_name] = lf.is_ad;
    }
    if (is_density &&
        (dspec->integer_args > 0 ||
         dspec->evaluation == DensityEvaluationPolicy::AllInteger))
      L.rolled_outcomes_ = true;
    auto cleanup = [&] {
      for (const std::string& nm : added) L.scopes_.back().erase(nm);
      for (const auto& [nm, prev] : saved_formals) {
        if (prev)
          L.frame().formals[nm] = *prev;
        else
          L.frame().formals.erase(nm);
      }
      L.rolled_outcomes_ = saved_ro;
      L.unroll_ = saved_unroll;
    };
    try {
      Val r = fn();
      cleanup();
      return r;
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ValueId eval_lane_arg(size_t idx, ValueId k, bool as_real) {
    const Val v = with_lane(k, [&] { return L.expr(lane_args[idx]); });
    return L.materialize(as_real ? L.to_real(v) : v);
  }

  ValueId emit_density_lane(ValueId k) {
    mir::Expr call_e = e;
    call_e.args = lane_args;
    call_e.unsized.depth = 0;
    call_e.unsized.leaf = mir::UnsizedLeaf::Real;
    bool all_data = true;
    for (const mir::Expr& la : lane_args) all_data = all_data && la.data_only;
    call_e.data_only = all_data;
    const Val r = with_lane(k, [&] { return L.density(call_e, *dspec); });
    return L.materialize(L.to_real(r));
  }

  ValueId emit_fold_loop(ValueId nm1, ValueId is_nonempty, ValueId zero_i) {
    const double init_val = is_prod ? 1.0 : 0.0;
    return L.b_.if_else(
        is_nonempty,
        [&] {
          const ValueId acc = L.b_.for_loop(
              zero_i, nm1, {L.b_.constant(init_val)},
              [&](ValueId k, const std::vector<ValueId>& carried) {
                ValueId next;
                if (is_sum) {
                  next = L.b_.binary(BinaryOp::Add, carried[0],
                                     eval_lane_arg(0, k, true));
                } else if (is_prod) {
                  next = L.b_.binary(BinaryOp::Mul, carried[0],
                                     eval_lane_arg(0, k, true));
                } else if (is_dot) {
                  const ValueId a = eval_lane_arg(0, k, true);
                  const ValueId b = eval_lane_arg(1, k, true);
                  next = L.b_.binary(BinaryOp::Add, carried[0],
                                     L.b_.binary(BinaryOp::Mul, a, b));
                } else if (is_sqdist) {
                  const ValueId d =
                      L.b_.binary(BinaryOp::Sub, eval_lane_arg(0, k, true),
                                  eval_lane_arg(1, k, true));
                  next = L.b_.binary(BinaryOp::Add, carried[0],
                                     L.b_.binary(BinaryOp::Mul, d, d));
                } else if (is_dotself) {
                  const ValueId x = eval_lane_arg(0, k, true);
                  next = L.b_.binary(BinaryOp::Add, carried[0],
                                     L.b_.binary(BinaryOp::Mul, x, x));
                } else {
                  next = L.b_.binary(BinaryOp::Add, carried[0],
                                     emit_density_lane(k));
                }
                return std::vector<ValueId>{next};
              })[0];
          return std::vector<ValueId>{acc};
        },
        [&] {
          return std::vector<ValueId>{is_density ? emit_empty_density()
                                                 : L.b_.constant(init_val)};
        })[0];
  }

  ValueId emit_minmax_loop(ValueId nm1, ValueId is_nonempty, ValueId zero_i) {
    const double empty_val = is_max ? -std::numeric_limits<double>::infinity()
                                    : std::numeric_limits<double>::infinity();
    const bool prop_nan = !L.autodiff(e.args[0]);
    return L.b_.if_else(
        is_nonempty,
        [&] {
          const ValueId first = eval_lane_arg(0, zero_i, true);
          const ValueId best = L.b_.for_loop(
              L.b_.constant_i32(1), nm1, {first},
              [&](ValueId k, const std::vector<ValueId>& carried) {
                const ValueId xk = eval_lane_arg(0, k, true);
                const ValueId better =
                    L.b_.cmp(is_max ? CmpOp::Gt : CmpOp::Lt, xk, carried[0]);
                const ValueId take =
                    prop_nan ? L.b_.binary(BinaryOp::Or,
                                           L.b_.cmp(CmpOp::Ne, xk, xk), better)
                             : better;
                return std::vector<ValueId>{L.b_.select(take, xk, carried[0])};
              })[0];
          return std::vector<ValueId>{best};
        },
        [&] { return std::vector<ValueId>{L.b_.constant(empty_val)}; })[0];
  }

  ValueId emit_lse_loop(ValueId nm1, ValueId is_nonempty, ValueId zero_i) {
    return L.b_.if_else(
        is_nonempty,
        [&] {
          const ValueId first = eval_lane_arg(0, zero_i, true);
          const ValueId mx = L.b_.for_loop(
              L.b_.constant_i32(1), nm1, {first},
              [&](ValueId k, const std::vector<ValueId>& carried) {
                const ValueId xk = eval_lane_arg(0, k, true);
                const ValueId is_nan = L.b_.cmp(CmpOp::Ne, xk, xk);
                const ValueId better = L.b_.cmp(CmpOp::Gt, xk, carried[0]);
                return std::vector<ValueId>{L.b_.select(
                    L.b_.binary(BinaryOp::Or, is_nan, better), xk, carried[0])};
              })[0];
          const ValueId mx_is_fin = L.b_.binary(
              BinaryOp::And, L.b_.cmp(CmpOp::Eq, mx, mx),
              L.b_.cmp(CmpOp::Ne, L.b_.unary(UnaryOp::Fabs, mx),
                       L.b_.constant(std::numeric_limits<double>::infinity())));
          return L.b_.if_else(
              mx_is_fin,
              [&] {
                const ValueId se = L.b_.for_loop(
                    zero_i, nm1, {L.b_.constant(0.0)},
                    [&](ValueId k, const std::vector<ValueId>& carried) {
                      const ValueId xk = eval_lane_arg(0, k, true);
                      const ValueId term = L.b_.unary(
                          UnaryOp::Exp, L.b_.binary(BinaryOp::Sub, xk, mx));
                      return std::vector<ValueId>{
                          L.b_.binary(BinaryOp::Add, carried[0], term)};
                    })[0];
                return std::vector<ValueId>{L.b_.binary(
                    BinaryOp::Add, mx, L.b_.unary(UnaryOp::Log, se))};
              },
              [&] { return std::vector<ValueId>{mx}; });
        },
        [&] {
          return std::vector<ValueId>{
              L.b_.constant(-std::numeric_limits<double>::infinity())};
        })[0];
  }

  ValueId emit_moment_loop(ValueId n_val, ValueId zero_i) {
    // mean, sd, variance: reject N == 0.
    const ValueId checked_n = L.b_.if_else(
        L.b_.cmp(CmpOp::Le, n_val, zero_i),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::InvalidArgument;
          const std::string arg_nm = is_sd ? "x" : "m";
          spec.chunks = {name + ": " + arg_nm +
                         " has size 0, but must have a non-zero size"};
          L.b_.message(OpKind::Reject, spec, {});
          return std::vector<ValueId>{n_val};
        },
        [&] { return std::vector<ValueId>{n_val}; })[0];
    const ValueId checked_nm1 =
        L.b_.binary(BinaryOp::ISub, checked_n, L.b_.constant_i32(1));
    if (is_mean) {
      const ValueId total = L.b_.for_loop(
          zero_i, checked_nm1, {L.b_.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& carried) {
            return std::vector<ValueId>{L.b_.binary(BinaryOp::Add, carried[0],
                                                    eval_lane_arg(0, k, true))};
          })[0];
      return L.b_.binary(BinaryOp::Div, total,
                         L.b_.cast(CastOp::ToF64, checked_n));
    }
    // sd / variance: singleton evaluates its lane (preserving domain checks)
    // and returns a disconnected 0.0; N >= 2 uses centered two-pass variance.
    return L.b_.if_else(
        L.b_.cmp(CmpOp::Eq, checked_n, L.b_.constant_i32(1)),
        [&] {
          (void)eval_lane_arg(0, zero_i, true);
          return std::vector<ValueId>{L.b_.constant(0.0)};
        },
        [&] {
          const ValueId n_f = L.b_.cast(CastOp::ToF64, checked_n);
          const ValueId x0 = eval_lane_arg(0, zero_i, true);
          const ValueId shifted_total = L.b_.for_loop(
              L.b_.constant_i32(1), checked_nm1, {L.b_.constant(0.0)},
              [&](ValueId k, const std::vector<ValueId>& carried) {
                const ValueId d =
                    L.b_.binary(BinaryOp::Sub, eval_lane_arg(0, k, true), x0);
                return std::vector<ValueId>{
                    L.b_.binary(BinaryOp::Add, carried[0], d)};
              })[0];
          const ValueId dmu = L.b_.binary(BinaryOp::Div, shifted_total, n_f);
          const ValueId ss = L.b_.for_loop(
              zero_i, checked_nm1, {L.b_.constant(0.0)},
              [&](ValueId k, const std::vector<ValueId>& carried) {
                const ValueId dx =
                    L.b_.binary(BinaryOp::Sub, eval_lane_arg(0, k, true), x0);
                const ValueId d = L.b_.binary(BinaryOp::Sub, dx, dmu);
                return std::vector<ValueId>{
                    L.b_.binary(BinaryOp::Add, carried[0],
                                L.b_.binary(BinaryOp::Mul, d, d))};
              })[0];
          const ValueId denom = L.b_.cast(CastOp::ToF64, checked_nm1);
          const ValueId var = L.b_.binary(BinaryOp::Div, ss, denom);
          if (is_var) return std::vector<ValueId>{var};
          const ValueId is_zero = L.b_.cmp(CmpOp::Le, ss, L.b_.constant(0.0));
          const ValueId safe_var =
              L.b_.select(is_zero, L.b_.constant(1.0), var);
          return std::vector<ValueId>{
              L.b_.select(is_zero, L.b_.constant(0.0),
                          L.b_.unary(UnaryOp::Sqrt, safe_var))};
        })[0];
  }

  std::optional<Val> run() {
    if (!match_and_classify()) return std::nullopt;
    eval_and_rewrite();
    const auto [n_val, any_zero_base] = check_lengths();
    if (any_zero_base) return emit_empty_result();
    const ValueId zero_i = L.b_.constant_i32(0);
    const ValueId nm1 =
        L.b_.binary(BinaryOp::ISub, n_val, L.b_.constant_i32(1));
    const ValueId is_nonempty = L.b_.cmp(CmpOp::Gt, n_val, zero_i);
    Val out;
    if (is_sum || is_prod || is_dot || is_sqdist || is_dotself || is_density)
      out.v = emit_fold_loop(nm1, is_nonempty, zero_i);
    else if (is_min || is_max)
      out.v = emit_minmax_loop(nm1, is_nonempty, zero_i);
    else if (is_lse)
      out.v = emit_lse_loop(nm1, is_nonempty, zero_i);
    else
      out.v = emit_moment_loop(n_val, zero_i);
    return out;
  }
};

std::optional<Val> Lowerer::runtime_slice_loop(const mir::Expr& e) {
  RuntimeSliceCtx ctx(*this, e);
  return ctx.run();
}

Val Lowerer::paired_reduction(const mir::Expr& e, const BuiltinSpec& paired,
                              const Val& a, const Val& b) {
  try {
    std::vector<FunctionArgumentShape> shapes{shape_of(a, false)};
    if (paired.arity == 2) shapes.push_back(shape_of(b, false));
    (void)builtin_layout(paired, shapes, e.name, any_autodiff(e));
  } catch (const StanMathError& error) {
    deferred_error(MessageError::InvalidArgument, error.what());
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

bool Lowerer::literalize_locals(mir::Expr* e) {
  if (e->kind == mir::Expr::Var) {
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
      if (v.known && !v.is_int && v.scalar() && !caller_value) {
        const double value = v.kv[0];
        *e = mir::Expr{};
        e->kind = mir::Expr::LitReal;
        e->lit = value;
        e->unsized = {0, mir::UnsizedLeaf::Real};
        e->data_only = true;
        return true;
      }
      if (!v.known || !v.is_int || !v.scalar())
        return caller_value && !shadowed;
      const long value = (long)v.kv[0];
      *e = mir::Expr{};
      e->kind = mir::Expr::LitInt;
      e->lit_i = value;
      e->unsized = {0, mir::UnsizedLeaf::Int};
      e->data_only = true;
      return true;
    }
  }
  for (mir::Expr& arg : e->args)
    if (!literalize_locals(&arg)) return false;
  return true;
}

std::optional<Val> Lowerer::matrix_function(const mir::Expr& e) {
  const auto matrix = [](int64_t rows, int64_t cols) {
    Val v;
    v.kind = ViewKind::Matrix;
    v.rows = rows;
    v.cols = cols;
    v.len = rows * cols;
    return v;
  };
  const auto vector = [](int64_t len) {
    Val v;
    v.kind = ViewKind::Vector;
    v.len = len;
    return v;
  };
  if (e.name == "tcrossprod" && e.args.size() == 1) {
    const Val a = to_real(expr(e.args[0]));
    if (a.is_bounded())
      refuse("tcrossprod: bounded container is not supported");
    if (a.kind != ViewKind::Matrix) refuse("tcrossprod: needs a matrix");
    const Val t = kernel(OP_TRANSPOSE, {a}, matrix(a.cols, a.rows), 0, 0x1,
                         {(int32_t)a.rows, (int32_t)a.cols}, e.name);
    return kernel(OP_GEMM, {a, t}, matrix(a.rows, a.rows), 0, 0x3,
                  {(int32_t)a.rows, (int32_t)a.cols, (int32_t)a.rows}, e.name);
  }
  if (e.name == "quad_form_diag" && e.args.size() == 2) {
    // diag(v) * M * diag(v), as the graph lowering builds it.
    const Val m = to_real(expr(e.args[0]));
    const Val v = to_real(expr(e.args[1]));
    if (m.kind != ViewKind::Matrix) refuse("quad_form_diag: needs a matrix");
    if (v.scalar() || v.kind == ViewKind::Array || v.kind == ViewKind::Matrix)
      refuse("quad_form_diag: needs a vector");
    const int64_t n = v.len;
    if (m.rows != n || m.cols != n)
      refuse("quad_form_diag: the matrix and the vector do not conform");
    if (n >= 1 && n <= kSmallMatrixMaxDim) {
      // Stan Math's v.asDiagonal() * M * v.asDiagonal(), which multiplies
      // no structural zero: (v(i) * M(i,j)) * v(j), the products of
      // diag_pre_multiply and then diag_post_multiply. Variant bit 1 tells
      // the small-matrix pass that Stan Math computes these entries as var
      // products, so the pass may inline both under its budget.
      const Val pre = kernel(OP_DIAG_MULTIPLY, {v, m}, matrix(n, n), 2, 0x3,
                             {(int32_t)n, (int32_t)n}, e.name);
      return kernel(OP_DIAG_MULTIPLY, {pre, v}, matrix(n, n), 3, 0x3,
                    {(int32_t)n, (int32_t)n}, e.name);
    }
    const Val d = kernel(OP_DIAG_MATRIX, {v}, matrix(n, n), 0, 0x1, {}, e.name);
    const Val left = kernel(OP_GEMM, {d, m}, matrix(n, n), 0, 0x3,
                            {(int32_t)n, (int32_t)n, (int32_t)n}, e.name);
    return kernel(OP_GEMM, {left, d}, matrix(n, n), 0, 0x3,
                  {(int32_t)n, (int32_t)n, (int32_t)n}, e.name);
  }
  if (const std::optional<GpCov> gp = gp_cov_family(e.name);
      gp && *gp != kGpPeriodic &&
      (int)e.args.size() == 1 + gp_cov_hyperparameters(*gp)) {
    std::vector<Val> args;
    for (const mir::Expr& a : e.args) args.push_back(to_real(expr(a)));
    const auto points = [](const Val& v) -> std::pair<int64_t, int64_t> {
      if (v.kind == ViewKind::Array && v.dims.size() == 2)
        return {v.dims[0], v.dims[1]};
      return {v.scalar() ? 1 : v.len, 1};
    };
    const auto [N, D] = points(args[0]);
    const std::vector<int32_t> idata = {(int32_t)N, (int32_t)D};
    const Val& rho = args[2];
    const bool per_dimension = e.args[2].unsized.depth == 1 || rho.len != 1;
    return kernel(OP_GP_COV, args, matrix(N, N),
                  GpCovMode{*gp, per_dimension, false}.byte(),
                  (uint8_t)((1u << args.size()) - 1), idata, e.name);
  }
  if (e.name == "csr_matrix_times_vector" && e.args.size() == 6) {
    const Val rows_v = expr(e.args[0]), cols_v = expr(e.args[1]);
    if (!rows_v.known || !cols_v.known) refuse(e.name + ": unknown extents");
    const int64_t rows = (int64_t)rows_v.kv[0], cols = (int64_t)cols_v.kv[0];
    const auto defer_vec = [&](MessageError err, const std::string& msg) {
      deferred_error(err, msg);
      Val z = vector(std::max<int64_t>(rows, 0));
      z.known = true;
      z.kv.assign((size_t)z.len, 0.0);
      return z;
    };
    if (rows <= 0)
      return defer_vec(MessageError::Domain, e.name + ": m is " +
                                                 std::to_string(rows) +
                                                 ", but must be positive!");
    if (cols <= 0)
      return defer_vec(MessageError::Domain, e.name + ": n is " +
                                                 std::to_string(cols) +
                                                 ", but must be positive!");
    const Val w = to_real(expr(e.args[2]));
    const Val b = to_real(expr(e.args[5]));
    const Val v = expr(e.args[3]), u = expr(e.args[4]);
    if (!v.known || !u.known) refuse(e.name + ": unknown sparsity pattern");
    if (w.kind != ViewKind::Vector || b.kind != ViewKind::Vector)
      refuse(e.name + ": w and b must be vectors");
    if (b.len != cols)
      return defer_vec(MessageError::InvalidArgument,
                       e.name + ": n (" + std::to_string(cols) + ") and b (" +
                           std::to_string(b.len) + ") must match in size");
    const int64_t nnz = w.len;
    if ((int64_t)v.kv.size() != nnz)
      return defer_vec(MessageError::InvalidArgument,
                       e.name + ": w (" + std::to_string(nnz) + ") and v (" +
                           std::to_string(v.kv.size()) +
                           ") must match in size");
    if ((int64_t)u.kv.size() != rows + 1)
      return defer_vec(MessageError::InvalidArgument,
                       e.name + ": m (" + std::to_string(rows) + ") and u (" +
                           std::to_string((int64_t)u.kv.size() - 1) +
                           ") must match in size");
    if ((int64_t)u.kv.back() - 1 != nnz)
      return defer_vec(MessageError::InvalidArgument,
                       e.name + ": u/z (" +
                           std::to_string((int64_t)u.kv.back() - 1) +
                           ") and v (" + std::to_string(v.kv.size()) +
                           ") must match in size");
    for (double c : v.kv) {
      if (c < 1 || c > cols)
        return defer_vec(MessageError::OutOfRange,
                         index_out_of_range_message((e.name + ": v[]").c_str(),
                                                    cols, (long)c));
    }
    if (u.kv.front() != 1)
      return defer_vec(MessageError::InvalidArgument,
                       e.name + ": u does not describe the requested rows");
    std::vector<int32_t> offsets, gather;
    for (int64_t row = 0; row < rows; ++row) {
      const int64_t begin = (int64_t)u.kv[(size_t)row] - 1;
      const int64_t end = (int64_t)u.kv[(size_t)row + 1] - 1;
      if (begin < 0 || end < begin || end > nnz)
        return defer_vec(MessageError::OutOfRange,
                         e.name + ": u is not monotone or is out of range");
      offsets.push_back((int32_t)begin);
    }
    offsets.push_back((int32_t)nnz);
    for (double c : v.kv) gather.push_back((int32_t)c - 1);
    if (nnz == 0) {
      Val z = vector(rows);
      z.known = true;
      z.kv.assign((size_t)rows, 0.0);
      return z;
    }
    Val picked = vector(nnz);
    picked.v = b_.gather(materialize(b), b_.constant_ivec(gather));
    const Val products = elementwise_binary(BinaryOp::Mul, w, picked, 0, false);
    return kernel(OP_SEGMENT_SUM, {products}, vector(rows), 0, 0x1,
                  std::move(offsets), e.name);
  }
  if (e.name == "csr_to_dense_matrix" && e.args.size() == 5) {
    // Each cell of the dense matrix is one entry of w or zero: a gather
    // from w with a zero appended.
    const Val rows_v = expr(e.args[0]), cols_v = expr(e.args[1]);
    if (!rows_v.known || !cols_v.known) refuse(e.name + ": unknown extents");
    const int64_t rows = (int64_t)rows_v.kv[0], cols = (int64_t)cols_v.kv[0];
    const auto defer_mat = [&](MessageError err, const std::string& msg) {
      deferred_error(err, msg);
      const int64_t rr = std::max<int64_t>(rows, 0);
      const int64_t cc = std::max<int64_t>(cols, 0);
      Val z = matrix(rr, cc);
      z.known = true;
      z.kv.assign((size_t)(rr * cc), 0.0);
      return z;
    };
    if (rows <= 0)
      return defer_mat(MessageError::Domain, e.name + ": m is " +
                                                 std::to_string(rows) +
                                                 ", but must be positive!");
    if (cols <= 0)
      return defer_mat(MessageError::Domain, e.name + ": n is " +
                                                 std::to_string(cols) +
                                                 ", but must be positive!");
    const Val w = to_real(expr(e.args[2]));
    const Val v = expr(e.args[3]), u = expr(e.args[4]);
    if (!v.known || !u.known) refuse(e.name + ": unknown sparsity pattern");
    if (w.kind != ViewKind::Vector) refuse(e.name + ": w must be a vector");
    const int64_t nnz = w.len;
    if ((int64_t)u.kv.size() != rows + 1)
      return defer_mat(MessageError::InvalidArgument,
                       e.name + ": m (" + std::to_string(rows) + ") and u (" +
                           std::to_string((int64_t)u.kv.size() - 1) +
                           ") must match in size");
    if ((int64_t)v.kv.size() != nnz)
      return defer_mat(MessageError::InvalidArgument,
                       e.name + ": w (" + std::to_string(nnz) + ") and v (" +
                           std::to_string(v.kv.size()) +
                           ") must match in size");
    if ((int64_t)u.kv.back() - 1 != nnz)
      return defer_mat(MessageError::InvalidArgument,
                       e.name + ": u/z (" +
                           std::to_string((int64_t)u.kv.back() - 1) +
                           ") and v (" + std::to_string(v.kv.size()) +
                           ") must match in size");
    for (double c : v.kv) {
      if (c < 1 || c > (double)cols)
        return defer_mat(MessageError::OutOfRange,
                         index_out_of_range_message((e.name + ": v[]").c_str(),
                                                    cols, (long)c));
    }
    if (u.kv.front() != 1)
      return defer_mat(MessageError::InvalidArgument,
                       e.name + ": u does not describe the requested rows");
    Val out = matrix(rows, cols);
    if (nnz == 0) {
      out.known = true;
      out.kv.assign((size_t)(rows * cols), 0.0);
      return out;
    }
    if (nnz > std::numeric_limits<int32_t>::max() - 1)
      refuse(e.name + ": too many entries");
    std::vector<int32_t> gather((size_t)(rows * cols), (int32_t)nnz);
    for (int64_t row = 0; row < rows; ++row) {
      const int64_t begin = (int64_t)u.kv[(size_t)row] - 1;
      const int64_t end = (int64_t)u.kv[(size_t)row + 1] - 1;
      if (begin < 0 || end < begin || end > nnz)
        return defer_mat(MessageError::OutOfRange,
                         e.name + ": u is not monotone or is out of range");
      for (int64_t k = begin; k < end; ++k) {
        const double column = v.kv[(size_t)k];
        gather[(size_t)(((int64_t)column - 1) * rows + row)] = (int32_t)k;
      }
    }
    Val zero = vector(1);
    zero.known = true;
    zero.kv = {0.0};
    out.v = b_.gather(b_.concat({materialize(w), materialize(zero)}),
                      b_.constant_ivec(gather));
    return out;
  }
  if (e.name == "gaussian_dlm_obs_lpdf" && e.args.size() == 7) {
    std::vector<Val> a;
    bool active = false;
    for (const mir::Expr& x : e.args) {
      a.push_back(to_real(expr(x)));
      active = active || autodiff(x);
    }
    if (a[0].kind != ViewKind::Matrix || a[2].kind != ViewKind::Matrix)
      refuse(e.name + ": y and G must be matrices");
    // A kernel call takes six inputs, so the six model matrices travel as one.
    std::vector<ValueId> parts;
    int64_t len = 0;
    for (size_t k = 1; k < 7; ++k) {
      parts.push_back(materialize(a[k]));
      len += a[k].scalar() ? 1 : a[k].len;
    }
    Val packed = vector(len);
    packed.v = b_.concat(parts);
    const bool propto = propto_active(e);
    Val out;
    return kernel(OP_GAUSSIAN_DLM_OBS_LPDF, {a[0], packed}, out,
                  (uint8_t)((propto ? 1u : 0u) |
                            (propto && active ? kMatrixActiveForward : 0u)),
                  0x3,
                  {(int32_t)a[0].rows, (int32_t)a[0].cols, (int32_t)a[2].rows,
                   a[3].kind == ViewKind::Matrix ? 1 : 0},
                  e.name);
  }
  return std::nullopt;
}

Val Lowerer::call(const mir::Expr& e) {
  if (mir::stateful_intrinsic_kind(e)) {
    if (!track_target_) refuse("target() in this context");
    if (whole_model_) {
      // CmdStan's get_lp: lp__ (the Jacobians so far) plus the
      // accumulator's sum.
      Val out = known_scalar(0.0, false);
      out.known = false;
      out.kv.clear();
      out.v = b_.binary(BinaryOp::Add,
                        jac_sum_ ? materialize(*jac_sum_) : b_.constant(0.0),
                        materialize(scopes_.front()[kTargetDelta].val));
      return out;
    }
    // The caller's target before the region, plus the region's own terms.
    Binding* prefix = scopes_.front().count(kTargetPrefix)
                          ? &scopes_.front()[kTargetPrefix]
                          : extern_binding(kTargetPrefix, true);
    if (!prefix || !prefix->val.scalar() || prefix->val.is_int)
      refuse("target() is unavailable in this context");
    Val out = known_scalar(0.0, false);
    out.known = false;
    out.kv.clear();
    out.v = b_.binary(BinaryOp::Add, materialize(prefix->val),
                      materialize(scopes_.front()[kTargetDelta].val));
    return out;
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
    refuse("higher-order call " + e.name);
  }
  if (e.fn_lib == mir::Expr::Lib::StanLib) {
    if (stdlib_depth_ > 0 && stdlib_intrinsic(e.name))
      return stdlib_intrinsic_call(e);
    // A stdlib density stays its kernel call until
    // pass_inline_stdlib_densities, after the passes that match density
    // calls (stdlib_mir.hpp). Square non-periodic GP covariance kernels stay
    // on OP_GP_COV (matrix_function) without decoding the stdlib GP program.
    const std::optional<GpCov> gp = gp_cov_family(e.name);
    const bool native_gp =
        gp && *gp != kGpPeriodic &&
        (int)e.args.size() == 1 + gp_cov_hyperparameters(*gp);
    if (!stdlib_density_name(e.name) && !native_gp) {
      std::vector<mir::UnsizedView> views;
      for (const mir::Expr& a : e.args) views.push_back(a.unsized);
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
        if (std::optional<Val> out = stdlib_call(e, *f, elementwise))
          return std::move(*out);
    }
  }
  if (e.fn_lib == mir::Expr::Lib::UserDefined) {
    const mir::FunDef& udf = user_function(e);
    if (opts.extern_real && e.data_only &&
        mir::is_unsized(e, mir::UnsizedLeaf::Real)) {
      mir::Expr literal = e;
      double value = 0;
      if (literalize_locals(&literal) && opts.extern_real(literal, &value))
        return known_scalar(value, false);
    }
    return user_call(e, udf, false);
  }
  // A shape query reads the local's size, which a zero-size local takes
  // from the path that assigned it.
  const auto arg_shape = [&](const mir::Expr& a) {
    if (a.kind == mir::Expr::Var) {
      require_assigned(a.name);
      if (const Binding* b = find_local(a.name)) return b->val;
    }
    return expr(a);
  };
  if (e.fn_lib == mir::Expr::Lib::Internal) {
    if (e.name == "FnMakeArray" || e.name == "FnMakeRowVec")
      return make_array(e);
    if (e.name == "FnLength" && e.args.size() == 1) {
      const Val v = arg_shape(e.args[0]);
      const BuiltinSpec* q =
          shaped_builtin_spec("size", 1, BuiltinShapePolicy::ShapeQuery);
      if (std::optional<Val> bq = try_bounded_shape_query(e, *q, v)) return *bq;
      try {
        return known_scalar((double)builtin_shape_query(
                                *q, shape_of(v, e.args[0].unsized.leaf ==
                                                    mir::UnsizedLeaf::Int))
                                .front(),
                            true);
      } catch (const std::invalid_argument& error) {
        refuse(e.name + ": " + error.what());
      }
    }
    refuse("internal function " + e.name);
  }
  if (e.fn_suffix == mir::FnSuffix::Rng) return rng(e);
  if (skip_bounded_expr_ == &e) {
    skip_bounded_expr_ = nullptr;
  } else {
    if (std::optional<Val> br = try_bounded_reduction(e)) return *br;
    if (std::optional<Val> bl = try_bounded_linalg(e)) return *bl;
    if (std::optional<Val> be = try_bounded_elementwise(e)) return *be;
    if (std::optional<Val> red = ranged_reduction(e)) return *red;
    if (std::optional<Val> dot = dot_product_of_runtime_ranges(e)) return *dot;
    if (std::optional<Val> sl = runtime_slice_loop(e)) return *sl;
  }
  CallableTransformSpec transform_spec;
  if (callable_transform(e.name, &transform_spec))
    return transform(e, transform_spec);
  if (e.args.size() == 1)
    if (const BuiltinSpec* q =
            shaped_builtin_spec(e.name, 1, BuiltinShapePolicy::ShapeQuery)) {
      const Val v = arg_shape(e.args[0]);
      if (std::optional<Val> bq = try_bounded_shape_query(e, *q, v)) return *bq;
      std::vector<int64_t> extents;
      try {
        extents = builtin_shape_query(
            *q, shape_of(v, e.args[0].unsized.leaf == mir::UnsizedLeaf::Int));
      } catch (const std::invalid_argument& error) {
        refuse(e.name + ": " + error.what());
      }
      if (q->shape_query != BuiltinShapeQueryKind::Dims)
        return known_scalar((double)extents.front(), true);
      return known_int_array(std::vector<long>(extents.begin(), extents.end()),
                             {});
    }
  if (e.name == "eval" && e.args.size() == 1) return expr(e.args[0]);

  if (std::optional<Val> m = matrix_function(e)) return *m;
  const FunctionSpec* registered = function_spec(e);
  const BuiltinSpec* builtin =
      registered != nullptr ? registered->builtin() : nullptr;

  if (const BuiltinSpec* ctor = shaped_builtin_spec(
          e.name, e.args.size(), BuiltinShapePolicy::Constructor))
    return call_constructor(e, *ctor);

  if (const BuiltinSpec* slice = shaped_builtin_spec(
          e.name, e.args.size(), BuiltinShapePolicy::SliceView))
    return call_slice_view(e, *slice);

  if (const BuiltinSpec* paired = shaped_builtin_spec(
          e.name, e.args.size(), BuiltinShapePolicy::PairedReduction)) {
    const Val a = to_real(expr(e.args[0]));
    const Val b = paired->arity == 2 ? to_real(expr(e.args[1])) : a;
    if (a.is_bounded() || b.is_bounded())
      refuse(e.name + ": bounded container is not supported");
    return paired_reduction(e, *paired, a, b);
  }

  if (const BuiltinSpec* grouped = shaped_builtin_spec(
          e.name, e.args.size(), BuiltinShapePolicy::GroupedReduction)) {
    const Val a = to_real(expr(e.args[0]));
    const Val b = grouped->arity == 2 ? to_real(expr(e.args[1])) : a;
    if (a.is_bounded() || b.is_bounded())
      refuse(e.name + ": bounded container is not supported");
    BuiltinGroupedDotMap map;
    try {
      map = builtin_grouped_dot_map(*grouped, shape_of(a, false),
                                    shape_of(b, false));
    } catch (const std::invalid_argument& error) {
      refuse(e.name + ": " + error.what());
    }
    Val out;
    out.kind = function_view_kind(map.result.container);
    out.len = map.groups;
    if (out.scalar() && out.len != 1) out.kind = ViewKind::Vector;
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
      if (a.is_bounded())
        refuse(e.name + ": bounded container is not supported");
      try {
        (void)builtin_layout(*reduction, {shape_of(a, false)}, e.name,
                             any_autodiff(e));
      } catch (const std::invalid_argument& error) {
        refuse(builtin_error_message(e.name, error));
      }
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
          a.len > 0 && (int64_t)a.kv.size() == a.len)
        return known_scalar(
            reduce_row_value(ReduceOp::Sum, variant, 0, a.kv.data(), a.len) /
                static_cast<double>(a.len),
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
    std::vector<Val> args;
    for (int k = 0; k < nargs; ++k) args.push_back(to_real(expr(e.args[k])));
    int64_t lanes = 1;
    bool has_container = false;
    for (const Val& a : args) {
      if (!a.scalar()) {
        if (!has_container) {
          lanes = a.len;
          has_container = true;
        } else if (a.len != lanes) {
          refuse(e.name + ": arguments differ in length");
        }
      }
    }
    if (has_container && lanes == 0)
      for (const Val& a : args)
        if (a.scalar()) refuse(e.name + ": arguments differ in length");
    int active = 0;
    std::vector<ValueId> parts;
    for (int k = 0; k < nargs; ++k) {
      if (autodiff(e.args[k])) active |= 1 << k;
      const ValueId mv = materialize(args[k]);
      parts.push_back(args[k].scalar() && lanes > 1
                          ? b_.broadcast(mv, Type::vec((int32_t)lanes))
                          : mv);
    }
    Val packed;
    packed.kind = ViewKind::Vector;
    packed.len = nargs * lanes;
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
  if (e.promoted && e.fn_lib == mir::Expr::Lib::StanLib &&
      (e.name == "min" || e.name == "max") &&
      mir::is_unsized(e, mir::UnsizedLeaf::Real)) {
    mir::ExtremaCall integer;
    integer.kind =
        e.name == "max" ? mir::ExtremaKind::Max : mir::ExtremaKind::Min;
    if (e.args.size() == 2 &&
        mir::is_unsized(e.args[0], mir::UnsizedLeaf::Int) &&
        mir::is_unsized(e.args[1], mir::UnsizedLeaf::Int))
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
    const auto extents = [](const Val& v) -> std::pair<int64_t, int64_t> {
      if (v.kind == ViewKind::Matrix) return {v.rows, v.cols};
      if (v.kind == ViewKind::RowVector) return {1, v.len};
      return {v.len, 1};
    };
    Val shape = a;
    size_t first = 0;
    bool have_container = !a.scalar();
    for (size_t k = 0; k < 3; ++k) {
      const Val* x = args[k];
      if (x->is_bounded())
        refuse(e.name + ": bounded container is not supported");
      if (x->kind == ViewKind::Array) refuse("array arithmetic in " + e.name);
      if (x->scalar()) continue;
      if (have_container &&
          (shape.kind != x->kind || shape.len != x->len ||
           (shape.kind == ViewKind::Matrix &&
            (shape.rows != x->rows || shape.cols != x->cols)))) {
        const auto [ra, ca] = extents(shape);
        const auto [rb, cb] = extents(*x);
        const char n1 = "xyz"[first];
        const char n2 = "xyz"[k];
        deferred_error(MessageError::InvalidArgument,
                       std::string("fma: ") + n1 + " (" + std::to_string(ra) +
                           ", " + std::to_string(ca) + ") and " + n2 + " (" +
                           std::to_string(rb) + ", " + std::to_string(cb) +
                           ") must match in size");
        return shape;
      }
      if (!have_container) first = k;
      have_container = true;
      shape = *x;
    }
    shape.known = false;
    shape.kv.clear();
    shape.v = b_.fma(materialize(a), materialize(b), materialize(c));
    return shape;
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
    Val r;
    r.v = b_.emit1(OpKind::Ternary, (uint16_t)TernaryOp::LogMix, {x, y, z}, ty);
    return r;
  }

  if (e.args.size() == 2) return call_binary_op(e);

  if ((e.name == "csr_extract_w" || e.name == "csr_extract_v" ||
       e.name == "csr_extract_u") &&
      e.args.size() == 1) {
    if (std::optional<CsrTriple> csr = extract_csr_expr(e.args[0], e.name)) {
      Val out;
      out.known = true;
      if (e.name == "csr_extract_w") {
        out.kind = ViewKind::Vector;
        out.len = (int64_t)csr->w.size();
        out.kv = std::move(csr->w);
      } else {
        out.kind = ViewKind::Array;
        out.is_int = true;
        out.kv =
            e.name == "csr_extract_v" ? std::move(csr->v) : std::move(csr->u);
        out.len = (int64_t)out.kv.size();
        out.dims = {out.len};
      }
      return out;
    }
    refuse(csr_values_message(e.name));
  }

  if (e.args.size() == 1) return call_unary_op(e);
  refuse("function " + e.name);
}

Val Lowerer::call_linspaced_runtime(const mir::Expr& e, const BuiltinSpec& ctor,
                                    int64_t n, const std::vector<Val>& arg_vals,
                                    bool integer_result) {
  const auto make_ctor_shape = [&](int64_t len, bool is_int) -> Val {
    Val out;
    out.len = len;
    out.is_int = is_int;
    switch (ctor.constructor_container) {
      case FunctionContainerKind::Vector:
        out.kind = ViewKind::Vector;
        break;
      case FunctionContainerKind::RowVector:
        out.kind = ViewKind::RowVector;
        break;
      case FunctionContainerKind::Matrix:
        out.kind = ViewKind::Matrix;
        out.rows = len;
        out.cols = len;
        break;
      default:
        out.kind = ViewKind::Array;
        out.dims = {len};
        break;
    }
    return out;
  };
  const bool int_ctor = ctor.result == FunctionArgumentKind::Integer;
  if (int_ctor) {
    if (!arg_vals[1].is_int || !arg_vals[2].is_int)
      refuse(e.name + ": bounds must be integers");
    const ValueId low_v = materialize(arg_vals[1]);
    const ValueId high_v = materialize(arg_vals[2]);
    const ValueId checked_hi = b_.if_else(
        b_.cmp(CmpOp::Lt, high_v, low_v),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::Domain;
          spec.chunks = {e.name + ": high is ",
                         ", but must be greater than or equal to ", ""};
          MessageShape sh;
          sh.integer = true;
          spec.shapes = {sh, sh};
          b_.message(OpKind::Reject, spec, {high_v, low_v});
          return std::vector<ValueId>{high_v};
        },
        [&] { return std::vector<ValueId>{high_v}; })[0];
    if (n == 0) {
      Val out = make_ctor_shape(0, integer_result);
      out.known = true;
      return out;
    }
    Val out = make_ctor_shape(n, integer_result);
    if (n == 1) {
      out.v = b_.broadcast(b_.cast(CastOp::ToF64, checked_hi), Type::vec(1));
      return out;
    }
    // Exact match with Eigen::VectorXi::LinSpaced(n, low, high).
    const ValueId nv = b_.constant_i32((int32_t)n);
    const ValueId nm1 = b_.constant_i32((int32_t)(n - 1));
    const ValueId diff = b_.binary(BinaryOp::ISub, checked_hi, low_v);
    const ValueId abs_diff = b_.unary(UnaryOp::IAbs, diff);
    const ValueId multiplier = b_.binary(BinaryOp::IDiv, diff, nm1);
    const ValueId abs_p1 =
        b_.binary(BinaryOp::IAdd, abs_diff, b_.constant_i32(1));
    const ValueId denom =
        b_.select(b_.cmp(CmpOp::Eq, abs_p1, b_.constant_i32(0)),
                  b_.constant_i32(1), abs_p1);
    const ValueId signed_n = b_.select(b_.cmp(CmpOp::Ge, checked_hi, low_v), nv,
                                       b_.unary(UnaryOp::INeg, nv));
    const ValueId raw_divisor = b_.binary(
        BinaryOp::IDiv, b_.binary(BinaryOp::IAdd, signed_n, diff), denom);
    const ValueId use_divisor = b_.cmp(CmpOp::Lt, abs_p1, nv);
    const ValueId safe_divisor =
        b_.select(b_.cmp(CmpOp::Eq, raw_divisor, b_.constant_i32(0)),
                  b_.constant_i32(1), raw_divisor);
    const ValueId zeros = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)n));
    out.v = b_.for_loop(
        b_.constant_i32(0), nm1, {zeros},
        [&](ValueId k, const std::vector<ValueId>& carried) {
          const ValueId v_div =
              b_.binary(BinaryOp::IAdd, low_v,
                        b_.binary(BinaryOp::IDiv, k, safe_divisor));
          const ValueId v_mul = b_.binary(
              BinaryOp::IAdd, low_v, b_.binary(BinaryOp::IMul, k, multiplier));
          const ValueId vi = b_.select(use_divisor, v_div, v_mul);
          return std::vector<ValueId>{
              b_.insert(carried[0], {k}, b_.cast(CastOp::ToF64, vi))};
        })[0];
    return out;
  }
  // Real linspaced_{vector,row_vector,array}.
  const double inf = std::numeric_limits<double>::infinity();
  const auto check_fin = [&](ValueId v, const char* label) {
    const ValueId nonfin = b_.binary(
        BinaryOp::Or, b_.cmp(CmpOp::Ne, v, v),
        b_.cmp(CmpOp::Eq, b_.unary(UnaryOp::Fabs, v), b_.constant(inf)));
    return b_.if_else(
        nonfin,
        [&] {
          MessageSpec spec;
          spec.error = MessageError::Domain;
          spec.chunks = {e.name + ": " + std::string(label) + " is ",
                         ", but must be finite"};
          spec.shapes = {MessageShape{}};
          b_.message(OpKind::Reject, spec, {v});
          return std::vector<ValueId>{v};
        },
        [&] { return std::vector<ValueId>{v}; })[0];
  };
  const ValueId low_v = check_fin(materialize(to_real(arg_vals[1])), "low");
  const ValueId high_raw = check_fin(materialize(to_real(arg_vals[2])), "high");
  const ValueId high_v = b_.if_else(
      b_.cmp(CmpOp::Lt, high_raw, low_v),
      [&] {
        MessageSpec spec;
        spec.error = MessageError::Domain;
        spec.chunks = {e.name + ": high is ",
                       ", but must be greater than or equal to ", ""};
        spec.shapes = {MessageShape{}, MessageShape{}};
        b_.message(OpKind::Reject, spec, {high_raw, low_v});
        return std::vector<ValueId>{high_raw};
      },
      [&] { return std::vector<ValueId>{high_raw}; })[0];
  if (n == 0) {
    Val out = make_ctor_shape(0, false);
    out.known = true;
    return out;
  }
  Val out = make_ctor_shape(n, false);
  if (n == 1) {
    out.v = b_.broadcast(high_v, Type::vec(1));
    return out;
  }
  // Exact match with Eigen::VectorXd::LinSpaced(n, low, high) + full AD.
  const ValueId nm1_i = b_.constant_i32((int32_t)(n - 1));
  const ValueId step =
      b_.binary(BinaryOp::Div, b_.binary(BinaryOp::Sub, high_v, low_v),
                b_.constant((double)(n - 1)));
  const ValueId flip = b_.cmp(CmpOp::Lt, b_.unary(UnaryOp::Fabs, high_v),
                              b_.unary(UnaryOp::Fabs, low_v));
  const ValueId zeros = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)n));
  out.v = b_.for_loop(
      b_.constant_i32(0), nm1_i, {zeros},
      [&](ValueId k, const std::vector<ValueId>& carried) {
        const ValueId kf = b_.cast(CastOp::ToF64, k);
        const ValueId rem =
            b_.cast(CastOp::ToF64, b_.binary(BinaryOp::ISub, nm1_i, k));
        const ValueId v_flip =
            b_.select(b_.cmp(CmpOp::Eq, k, b_.constant_i32(0)), low_v,
                      b_.binary(BinaryOp::Sub, high_v,
                                b_.binary(BinaryOp::Mul, rem, step)));
        const ValueId v_norm =
            b_.select(b_.cmp(CmpOp::Eq, k, nm1_i), high_v,
                      b_.binary(BinaryOp::Add, low_v,
                                b_.binary(BinaryOp::Mul, kf, step)));
        return std::vector<ValueId>{
            b_.insert(carried[0], {k}, b_.select(flip, v_flip, v_norm))};
      })[0];
  return out;
}

Val Lowerer::call_constructor(const mir::Expr& e, const BuiltinSpec& ctor) {
  const auto make_ctor_shape = [&](int64_t len, bool is_int) -> Val {
    Val out;
    out.len = len;
    out.is_int = is_int;
    switch (ctor.constructor_container) {
      case FunctionContainerKind::Vector:
        out.kind = ViewKind::Vector;
        break;
      case FunctionContainerKind::RowVector:
        out.kind = ViewKind::RowVector;
        break;
      case FunctionContainerKind::Matrix:
        out.kind = ViewKind::Matrix;
        out.rows = len;
        out.cols = len;
        break;
      default:
        out.kind = ViewKind::Array;
        out.dims = {len};
        break;
    }
    return out;
  };
  const auto defer_ctor_error = [&](const std::exception& error) -> Val {
    std::string msg = error.what();
    if (msg.rfind(e.name + ":", 0) != 0) msg = e.name + ": " + msg;
    deferred_error(message_error_of(error), msg);
    Val empty;
    empty.len = 0;
    empty.is_int = e.unsized.leaf == mir::UnsizedLeaf::Int;
    empty.known = true;
    const ViewKind leaf = leaf_of_unsized(e.unsized.leaf);
    if (e.unsized.depth > 0) {
      empty.kind = ViewKind::Array;
      empty.leaf = leaf;
      empty.dims.assign(e.unsized.depth + leaf_rank(leaf), 0);
    } else if (leaf != ViewKind::Flat) {
      empty.kind = leaf;
    } else {
      switch (ctor.constructor_container) {
        case FunctionContainerKind::Vector:
          empty.kind = ViewKind::Vector;
          break;
        case FunctionContainerKind::RowVector:
          empty.kind = ViewKind::RowVector;
          break;
        case FunctionContainerKind::Matrix:
          empty.kind = ViewKind::Matrix;
          break;
        default:
          empty.kind = ViewKind::Array;
          empty.dims = {0};
          break;
      }
    }
    return empty;
  };
  const bool integer_result = e.unsized.leaf == mir::UnsizedLeaf::Int;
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
  std::vector<double> values;
  std::vector<Val> arg_vals;
  bool all_known = true;
  for (size_t k = 0; k < e.args.size(); ++k) {
    if (bounded_fill_ctor && !in_prepare_data_ &&
        !should_prefer_unroll(UnrollSite::BoundedDeclare)) {
      const Val nv = eval_extent_int(e.args[k]);
      if (!nv.scalar() || !nv.is_int)
        refuse(e.name + ": extent must be an integer");
      if (!nv.known) {
        const std::optional<int64_t> hi = int_hi_of(nv);
        if (!hi || *hi < 0 || *hi > kMaxBoundedCap)
          refuse_unknown_int(
              "an extent or index is not an integer known at compile time" +
              brief(e.args[k]));
        const ValueId n_checked =
            check_bounded_dim(materialize(nv), *hi, (e.name + ": n").c_str());
        const ViewKind kind =
            ctor.constructor_container == FunctionContainerKind::Vector
                ? ViewKind::Vector
            : ctor.constructor_container == FunctionContainerKind::RowVector
                ? ViewKind::RowVector
                : ViewKind::Array;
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
      if (e.args[k].unsized.leaf == mir::UnsizedLeaf::Int &&
          e.args[k].unsized.depth == 0) {
        const int64_t iv = int_of(e.args[k]);
        values.push_back((double)iv);
        arg_vals.push_back(known_scalar((double)iv, true));
        continue;
      }
      const Val v = expr(e.args[k]);
      if (!v.known || !v.scalar()) refuse(e.name + ": arguments must be known");
      values.push_back(v.kv[0]);
      arg_vals.push_back(v);
      continue;
    }
    const Val v = expr(e.args[k]);
    if (!v.scalar()) refuse(e.name + ": arguments must be scalar");
    arg_vals.push_back(v);
    if (v.known) {
      values.push_back(v.kv[0]);
    } else {
      all_known = false;
      values.push_back(0.0);
    }
  }
  if (!all_known && ctor.constructor == BuiltinConstructor::OneHot) {
    const int64_t n = (int64_t)values[0];
    if (n <= 0) {
      try {
        (void)evaluate_constructor_builtin(ctor, {values[0], 1.0});
      } catch (const std::domain_error& error) {
        return defer_ctor_error(error);
      }
    }
    if (!arg_vals[1].is_int) refuse(e.name + ": k must be an integer");
    const ValueId kv = materialize(arg_vals[1]);
    const ValueId checked_k = b_.if_else(
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, kv, b_.constant_i32(1)),
                  b_.cmp(CmpOp::Gt, kv, b_.constant_i32((int32_t)n))),
        [&] {
          MessageSpec spec;
          spec.error = MessageError::Domain;
          spec.chunks = {
              e.name + ": k is ",
              ", but must be in the interval [1, " + std::to_string(n) + "]"};
          MessageShape sh;
          sh.integer = true;
          spec.shapes = {sh};
          b_.message(OpKind::Reject, spec, {kv});
          return std::vector<ValueId>{kv};
        },
        [&] { return std::vector<ValueId>{kv}; })[0];
    Val out = make_ctor_shape(n, integer_result);
    const ValueId zeros = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)n));
    const ValueId idx0 =
        b_.binary(BinaryOp::ISub, checked_k, b_.constant_i32(1));
    out.v = b_.insert(zeros, {idx0}, b_.constant(1.0));
    return out;
  }
  if (!all_known && ctor.constructor == BuiltinConstructor::LinSpaced) {
    const int64_t n = (int64_t)values[0];
    if (n < 0) {
      try {
        (void)evaluate_constructor_builtin(ctor, {values[0], 0.0, 0.0});
      } catch (const std::domain_error& error) {
        return defer_ctor_error(error);
      }
    }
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
  Val out;
  out.known = true;
  out.kv = built.values;
  out.len = (int64_t)built.values.size();
  out.is_int = integer_result;
  if (out.is_int && out.kv.empty())
    for (int x : built.integers) out.kv.push_back(x);
  out.len = (int64_t)out.kv.size();
  switch (ctor.constructor_container) {
    case FunctionContainerKind::Vector:
      out.kind = ViewKind::Vector;
      break;
    case FunctionContainerKind::RowVector:
      out.kind = ViewKind::RowVector;
      break;
    case FunctionContainerKind::Matrix:
      out.kind = ViewKind::Matrix;
      out.rows = built.dimensions[0];
      out.cols = built.dimensions[1];
      break;
    default:
      out.kind = ViewKind::Array;
      out.dims = built.dimensions;
      break;
  }
  return out;
}

Val Lowerer::call_slice_view(const mir::Expr& e, const BuiltinSpec& slice) {
  const bool integer = e.unsized.leaf == mir::UnsizedLeaf::Int;
  const Val a = expr(e.args[0]);
  Val b;
  BuiltinSliceMap map;
  const bool append = builtin_slice_is_append(slice.slice);
  // A matrix slice whose row or column position is known only at run
  // time and whose extents are known: the static map at position 1,
  // shifted at run time, after Stan Math's checks of the positions.
  ValueId shift;
  try {
    if (append) {
      b = expr(e.args[1]);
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
      std::vector<int64_t> indexes;
      std::vector<Val> runtime(e.args.size() - 1);
      bool all_known = true;
      if (try_bounded_rep) {
        std::vector<Val> ext_vals;
        bool any_dyn =
            slice.slice == BuiltinSlice::RepMatrix && e.args.size() == 2 &&
            a.is_bounded() &&
            (a.kind == ViewKind::Vector || a.kind == ViewKind::RowVector);
        for (size_t k = 1; k < e.args.size(); ++k) {
          const Val v = eval_extent_int(e.args[k]);
          if (!v.scalar() || !v.is_int)
            refuse_unknown_int(
                "an extent or index is not an integer known at compile "
                "time" +
                brief(e.args[k]));
          ext_vals.push_back(v);
          if (!v.known) any_dyn = true;
        }
        if (!any_dyn) {
          for (const Val& v : ext_vals) indexes.push_back((long)v.kv[0]);
        } else {
          const auto checked_ext = [&](const Val& v, const mir::Expr& ex,
                                       const char* lbl,
                                       int64_t* cap_out) -> ValueId {
            if (v.known) {
              const int64_t kv = (int64_t)v.kv[0];
              if (kv < 0 || kv > kMaxBoundedCap)
                refuse_unknown_int(
                    "an extent or index is not an integer known at compile "
                    "time" +
                    brief(ex));
              *cap_out = kv;
              return b_.constant_i32((int32_t)kv);
            }
            const std::optional<int64_t> hi = int_hi_of(v);
            if (!hi || *hi < 0 || *hi > kMaxBoundedCap)
              refuse_unknown_int(
                  "an extent or index is not an integer known at compile "
                  "time" +
                  brief(ex));
            *cap_out = *hi;
            return check_bounded_dim(materialize(v), *hi, lbl);
          };
          if ((slice.slice == BuiltinSlice::RepVector ||
               slice.slice == BuiltinSlice::RepRowVector) &&
              e.args.size() == 2 && a.scalar()) {
            int64_t cap = 0;
            const ValueId n_c =
                checked_ext(ext_vals[0], e.args[1], "rep_vector: n", &cap);
            const ViewKind kind = slice.slice == BuiltinSlice::RepVector
                                      ? ViewKind::Vector
                                      : ViewKind::RowVector;
            return bounded_fill_scalar(kind, cap, 0, n_c, ValueId{}, false, a);
          }
          if (slice.slice == BuiltinSlice::RepMatrix && e.args.size() == 3 &&
              a.scalar()) {
            int64_t cap_r = 0, cap_c = 0;
            const ValueId r_c =
                checked_ext(ext_vals[0], e.args[1], "rep_matrix: rows", &cap_r);
            const ValueId c_c =
                checked_ext(ext_vals[1], e.args[2], "rep_matrix: cols", &cap_c);
            if (cap_r > 0 && cap_c > kMaxBoundedCap / cap_r)
              refuse_unknown_int("bounded matrix capacity exceeds limit");
            return bounded_fill_scalar(ViewKind::Matrix, cap_r, cap_c, r_c, c_c,
                                       false, a);
          }
          if (slice.slice == BuiltinSlice::RepMatrix && e.args.size() == 2 &&
              (a.kind == ViewKind::Vector || a.kind == ViewKind::RowVector)) {
            const bool by_rows = a.kind == ViewKind::RowVector;
            int64_t cap_cnt = 0;
            const ValueId cnt_c = checked_ext(
                ext_vals[0], e.args[1],
                by_rows ? "rep_matrix: rows" : "rep_matrix: cols", &cap_cnt);
            const int64_t max_r = by_rows ? cap_cnt : a.len;
            const int64_t max_c = by_rows ? a.len : cap_cnt;
            if (max_r > 0 && max_c > kMaxBoundedCap / max_r)
              refuse_unknown_int("bounded matrix capacity exceeds limit");
            const ValueId rt_r = by_rows ? cnt_c : active_len(a);
            const ValueId rt_c = by_rows ? active_len(a) : cnt_c;
            Val out = bounded_zero_container(ViewKind::Matrix, ViewKind::Flat,
                                             max_r, max_c, max_r * max_c, {},
                                             false, rt_r, rt_c);
            if (max_r * max_c == 0) return out;
            const ValueId av = materialize(to_real(a));
            const ValueId zero_i = b_.constant_i32(0);
            const ValueId ld = b_.constant_i32((int32_t)max_r);
            const ValueId nonempty =
                b_.binary(BinaryOp::And, b_.cmp(CmpOp::Gt, rt_r, zero_i),
                          b_.cmp(CmpOp::Gt, rt_c, zero_i));
            out.v = b_.if_else(
                nonempty,
                [&] {
                  const ValueId rm1 =
                      b_.binary(BinaryOp::ISub, rt_r, b_.constant_i32(1));
                  const ValueId cm1 =
                      b_.binary(BinaryOp::ISub, rt_c, b_.constant_i32(1));
                  return std::vector<ValueId>{b_.for_loop(
                      zero_i, cm1, {out.v},
                      [&](ValueId j, const std::vector<ValueId>& outer_c) {
                        const ValueId col_off =
                            b_.binary(BinaryOp::IMul, j, ld);
                        return std::vector<ValueId>{b_.for_loop(
                            zero_i, rm1, {outer_c[0]},
                            [&](ValueId i,
                                const std::vector<ValueId>& inner_c) {
                              const ValueId didx =
                                  b_.binary(BinaryOp::IAdd, col_off, i);
                              const ValueId elem =
                                  b_.extract(av, {by_rows ? j : i});
                              return std::vector<ValueId>{
                                  b_.insert(inner_c[0], {didx}, elem)};
                            })[0]};
                      })[0]};
                },
                [&] { return std::vector<ValueId>{out.v}; })[0];
            return out;
          }
          if (slice.slice == BuiltinSlice::RepArray && e.args.size() == 2 &&
              a.scalar()) {
            int64_t cap = 0;
            const ValueId n_c =
                checked_ext(ext_vals[0], e.args[1], "rep_array: n", &cap);
            return bounded_fill_scalar(ViewKind::Array, cap, 0, n_c, ValueId{},
                                       integer, a);
          }
          refuse_unknown_int(
              "an extent or index is not an integer known at compile time" +
              brief(e));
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
          if (!v.scalar() || !v.is_int)
            refuse_unknown_int(
                "an extent or index is not an integer known at compile "
                "time" +
                brief(e.args[k]));
          runtime[k - 1] = v;
          indexes.push_back(1);
          all_known = false;
        }
      }
      if (all_known) {
        map = builtin_slice_map(slice, shape_of(a, integer), indexes);
      } else {
        // The known positions join the runtime ones, so that Stan Math's
        // checks of all of them run in its order and the static map at
        // position 1 checks only the extents.
        for (size_t k = 0; k < runtime.size(); ++k) {
          if (runtime[k].v.valid() || !slice_position_axis(slice.slice, k))
            continue;
          runtime[k].v = b_.constant_i32((int32_t)indexes[k]);
          indexes[k] = 1;
        }
        try {
          map = builtin_slice_map(slice, shape_of(a, integer), indexes);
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
      refuse(e.name + ": " + error.what());
    // Stan Math throws when the call runs, which in a region may be never;
    // until then the value is an empty container of the declared type.
    deferred_error(message_error_of(error), error.what());
    Val empty;
    empty.len = 0;
    empty.is_int = integer;
    empty.known = true;
    const ViewKind leaf = leaf_of_unsized(e.unsized.leaf);
    if (e.unsized.depth > 0) {
      empty.kind = ViewKind::Array;
      empty.leaf = leaf;
      empty.dims.assign(e.unsized.depth + leaf_rank(leaf), 0);
    } else if (leaf != ViewKind::Flat) {
      empty.kind = leaf;
    } else {
      return known_scalar(0, integer);
    }
    return empty;
  } catch (const std::exception& error) {
    refuse(e.name + ": " + error.what());
  }
  Val out = shaped(Val{}, map.result);
  out.is_int = integer;
  if (out.scalar()) out.len = 1;
  if (a.is_bounded()) {
    if (map.kind == BuiltinSliceMap::Kind::Transpose) {
      if (a.kind == ViewKind::Vector || a.kind == ViewKind::RowVector) {
        out.v = a.v;
        out.known = a.known;
        out.kv = a.kv;
        out.set_rt_rows(a.rt_rows());
        out.set_rt_cols(ValueId{});
        return out;
      }
      if (a.kind == ViewKind::Matrix && out.kind == ViewKind::Matrix) {
        const ValueId rt_r = active_rows(a);
        const ValueId rt_c = active_cols(a);
        Val t = bounded_zero_container(ViewKind::Matrix, ViewKind::Flat, a.cols,
                                       a.rows, a.cols * a.rows, {}, a.is_int,
                                       rt_c, rt_r);
        if (a.len == 0) return t;
        const ValueId av = materialize(a);
        const ValueId zero_i = b_.constant_i32(0);
        const ValueId src_ld = b_.constant_i32((int32_t)a.rows);
        const ValueId dst_ld = b_.constant_i32((int32_t)a.cols);
        const ValueId nonempty =
            b_.binary(BinaryOp::And, b_.cmp(CmpOp::Gt, rt_r, zero_i),
                      b_.cmp(CmpOp::Gt, rt_c, zero_i));
        t.v = b_.if_else(
            nonempty,
            [&] {
              const ValueId rm1 =
                  b_.binary(BinaryOp::ISub, rt_r, b_.constant_i32(1));
              const ValueId cm1 =
                  b_.binary(BinaryOp::ISub, rt_c, b_.constant_i32(1));
              return std::vector<ValueId>{b_.for_loop(
                  zero_i, cm1, {t.v},
                  [&](ValueId j, const std::vector<ValueId>& outer_c) {
                    const ValueId src_col =
                        b_.binary(BinaryOp::IMul, j, src_ld);
                    return std::vector<ValueId>{b_.for_loop(
                        zero_i, rm1, {outer_c[0]},
                        [&](ValueId i, const std::vector<ValueId>& inner_c) {
                          const ValueId sidx =
                              b_.binary(BinaryOp::IAdd, src_col, i);
                          const ValueId didx = b_.binary(
                              BinaryOp::IAdd,
                              b_.binary(BinaryOp::IMul, i, dst_ld), j);
                          return std::vector<ValueId>{b_.insert(
                              inner_c[0], {didx}, b_.extract(av, {sidx}))};
                        })[0]};
                  })[0]};
            },
            [&] { return std::vector<ValueId>{t.v}; })[0];
        return t;
      }
    }
    if (builtin_slice_is_reshape(slice.slice) &&
        map.kind == BuiltinSliceMap::Kind::Contiguous && map.count == a.len &&
        a.kind != ViewKind::Matrix && out.kind != ViewKind::Matrix) {
      out.v = a.v;
      out.known = a.known;
      out.kv = a.kv;
      out.set_rt_rows(a.rt_rows());
      out.set_rt_cols(ValueId{});
      return out;
    }
    refuse(e.name + ": unsupported operation on bounded container");
  }
  if (builtin_slice_is_reshape(slice.slice) &&
      map.kind == BuiltinSliceMap::Kind::Contiguous && map.count == a.len) {
    out.v = a.v;
    out.known = a.known;
    out.kv = a.kv;
    return out;
  }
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
    src.len = a.len + b.len;
    if (a.known && b.known) {
      src.kv.insert(src.kv.end(), b.kv.begin(), b.kv.end());
    } else {
      std::vector<ValueId> runs;
      for (const Val* q : {&a, static_cast<const Val*>(&b)}) {
        if (!q->scalar() && q->len == 0) continue;
        ValueId v = materialize(*q);
        if (q->scalar() && q->is_int) v = b_.cast(CastOp::ToF64, v);
        runs.push_back(v);
      }
      src.known = false;
      src.kv.clear();
      src.v = runs.size() == 1 ? runs[0] : b_.concat(runs);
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

Val Lowerer::call_builtin(const mir::Expr& e, const BuiltinSpec& builtin) {
  if (builtin.shape == BuiltinShapePolicy::Ordering)
    return builtin_kernel(e, builtin);
  const bool integer = builtin.result == FunctionArgumentKind::Integer;
  const uint16_t op = builtin.opcode;
  // sort_asc and sort_desc of integers: the ordering kernel.
  if (integer && op == OP_ORDERING) return builtin_kernel(e, builtin);
  // The arguments that the branches below lower, for builtin_kernel.
  std::vector<Val> lowered;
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
      Val out = a;
      out.is_int = true;
      out.known = false;
      out.kv.clear();
      return kernel(OP_TO_INT, {a}, out, 0, 0x0, {}, "to_int");
    }
    if (integer) {
      if (op == OP_NEG) return elementwise_unary(UnaryOp::INeg, 0, a, true);
      if (op == OP_ABS) return elementwise_unary(UnaryOp::IAbs, 0, a, true);
      refuse("integer function " + e.name);
    }
    // A double container's log is Eigen's packet log in Stan Math
    // (packet_unary.hpp); a var's is libm's, element by element.
    if (op == OP_LOGV && !a.scalar() && a.len > 1 && !autodiff(e.args[0])) {
      int64_t unit = a.len;
      if (a.kind == ViewKind::Array && !a.dims.empty()) {
        const size_t rank = leaf_rank(a.leaf);
        const size_t from =
            rank == 0 ? a.dims.size() - 1
                      : (a.dims.size() >= rank ? a.dims.size() - rank : 0);
        unit = 1;
        for (size_t d = from; d < a.dims.size(); ++d) unit *= a.dims[d];
        if (unit <= 0 || a.len % unit != 0) unit = a.len;
      }
      Val out = to_real(a);
      out.known = false;
      out.kv.clear();
      return kernel(op, {to_real(a)}, out, kPacketUnaryVariant, 0x0,
                    {(int32_t)unit}, e.name);
    }
    switch (op) {
      case OP_NEG:
        return elementwise_unary(UnaryOp::Neg, 0, a, false);
      case OP_EXPV:
        return elementwise_unary(UnaryOp::Exp, 0, a, false);
      case OP_LOGV:
        return elementwise_unary(UnaryOp::Log, 0, a, false);
      case OP_SQRT:
        return elementwise_unary(UnaryOp::Sqrt, 0, a, false);
      case OP_SQUARE:
        return elementwise_unary(UnaryOp::Square, 0, a, false);
      case OP_INV:
        return elementwise_unary(UnaryOp::Inv, 0, a, false);
      case OP_ABS:
        return elementwise_unary(UnaryOp::Fabs, 0, a, false);
      case OP_INV_LOGIT:
        return elementwise_unary(UnaryOp::InvLogit, 0, a, false);
      case OP_LOG1M:
        return elementwise_unary(UnaryOp::Log1m, 0, a, false);
      case OP_TANHV:
        return elementwise_unary(UnaryOp::Tanh, 0, a, false);
      default:
        break;
    }
    // Table rows whose value and pullback are a native op's, bit for
    // bit (unary_value, unary_pullback), lower to that op: generated code
    // then computes them inline or with one libm call. log1p keeps Stan
    // Math's domain check (aux kLog1pChecked).
    switch (op) {
      case OP_LOG1P:
        return elementwise_unary(UnaryOp::Log1p, kLog1pChecked, a, false);
      case OP_EXPM1:
        return elementwise_unary(UnaryOp::Expm1, 0, a, false);
      case OP_SIN:
        return elementwise_unary(UnaryOp::Sin, 0, a, false);
      case OP_COS:
        return elementwise_unary(UnaryOp::Cos, 0, a, false);
      case OP_TAN:
        return elementwise_unary(UnaryOp::Tan, 0, a, false);
      case OP_ASIN:
        return elementwise_unary(UnaryOp::Asin, 0, a, false);
      case OP_ACOS:
        return elementwise_unary(UnaryOp::Acos, 0, a, false);
      case OP_ATAN:
        return elementwise_unary(UnaryOp::Atan, 0, a, false);
      case OP_SINH:
        return elementwise_unary(UnaryOp::Sinh, 0, a, false);
      case OP_COSH:
        return elementwise_unary(UnaryOp::Cosh, 0, a, false);
      case OP_ERF:
        return elementwise_unary(UnaryOp::Erf, 0, a, false);
      case OP_ERFC:
        return elementwise_unary(UnaryOp::Erfc, 0, a, false);
      case OP_LGAMMA:
        return elementwise_unary(UnaryOp::Lgamma, 0, a, false);
      case OP_DIGAMMA:
        return elementwise_unary(UnaryOp::Digamma, 0, a, false);
      case OP_LOG1P_EXP:
        return elementwise_unary(UnaryOp::Log1pExp, 0, a, false);
      case OP_PHI:
        return elementwise_unary(UnaryOp::Phi, 0, a, false);
      case OP_INV_PHI:
        return elementwise_unary(UnaryOp::InvPhi, 0, a, false);
      default:
        break;
    }
    if (is_table_unary(op))
      return elementwise_unary(UnaryOp::Table, op, a, false);
  } else if (e.args.size() == 2) {
    const Val a = expr(e.args[0]), b = expr(e.args[1]);
    lowered = {a, b};
    std::optional<BinaryOp> bop;
    uint8_t law = 0;
    switch (op) {
      case OP_ADD:
        bop = integer ? BinaryOp::IAdd : BinaryOp::Add;
        break;
      case OP_SUB:
        bop = integer ? BinaryOp::ISub : BinaryOp::Sub;
        break;
      case OP_MUL:
        bop = integer ? BinaryOp::IMul : BinaryOp::Mul;
        break;
      case OP_DIV:
        bop = integer ? BinaryOp::IDiv : BinaryOp::Div;
        break;
      case OP_POW:
        if (autodiff(e.args[0]) && !autodiff(e.args[1]))
          if (std::optional<Val> r = var_pow(a, b)) return *r;
        bop = BinaryOp::Pow;
        law = mir::pow_zero_base_law(e.args[0], e.args[1],
                                     var_operand(e.args[1]));
        break;
      case OP_FMAX:
      case OP_FMIN:
        bop = op == OP_FMAX ? BinaryOp::Fmax : BinaryOp::Fmin;
        law = (uint8_t)((var_operand(e.args[0]) ? 1 : 0) |
                        (var_operand(e.args[1]) ? 2 : 0));
        break;
      case OP_LSE2:
        bop = BinaryOp::LogSumExp;
        break;
      case OP_LOG_DIFF_EXP:
        bop = BinaryOp::LogDiffExp;
        break;
      case OP_LMULTIPLY:
        bop = BinaryOp::MultiplyLog;
        break;
      case OP_ATAN2:
        bop = BinaryOp::Atan2;
        break;
      case OP_HYPOT:
        bop = BinaryOp::Hypot;
        break;
      default:
        break;
    }
    // Scalar lbeta is one op. Stan Math's lbeta checks that both
    // arguments are nonnegative, so it may throw until prove_no_throw
    // shows that they are.
    if (op == OP_LBETA && a.scalar() && b.scalar() && !(a.known && b.known)) {
      const ValueId x = materialize(to_real(a)), y = materialize(to_real(b));
      Type out = Type::scalar(Elem::F64);
      out.flags = (uint8_t)((m_.type(x).flags | m_.type(y).flags) & kStaticVar);
      Val r = to_real(a);
      r.known = false;
      r.kv.clear();
      r.v = b_.emit1(OpKind::Binary, (uint16_t)BinaryOp::Lbeta, {x, y}, out, 0,
                     0, kMayThrow);
      return r;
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

Val Lowerer::call_solve(const mir::Expr& e, const BuiltinSpec& solve) {
  std::vector<Val> args;
  for (const mir::Expr& a : e.args) {
    Val v = to_real(expr(a));
    if (v.is_bounded()) refuse(e.name + ": bounded container is not supported");
    args.push_back(std::move(v));
  }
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
        a.rows != a.cols) {
      deferred_error(MessageError::InvalidArgument,
                     "mdivide_left_tri_low: Expecting a square matrix; "
                     "rows of A (" +
                         std::to_string(a.rows) + ") and columns of A (" +
                         std::to_string(a.cols) + ") must match in size");
      return args[1];
    }
    refuse(e.name + ": " + error.what());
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

Val Lowerer::call_binary_op(const mir::Expr& e) {
  const bool integer = mir::is_unsized(e, mir::UnsizedLeaf::Int);
  if ((e.name == "Times__" || e.name == "multiply") &&
      !mir::language_scalar(e.args[0]) && !mir::language_scalar(e.args[1])) {
    const Val a = to_real(expr(e.args[0])), b = to_real(expr(e.args[1]));
    if (a.is_bounded() || b.is_bounded())
      refuse(e.name + ": bounded container is not supported");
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
          deferred_error(MessageError::InvalidArgument, error.what());
        else
          refuse(builtin_error_message(e.name, error));
      }
      const int64_t rows = a.kind == ViewKind::Matrix ? a.rows : a.len;
      const int64_t cols = b.kind == ViewKind::Matrix ? b.cols : b.len;
      Val out;
      if (a.kind == ViewKind::RowVector && b.kind == ViewKind::Vector) {
        out.kind = ViewKind::Flat;
        out.len = 1;
      } else if (b.kind == ViewKind::Vector) {
        out.kind = ViewKind::Vector;
        out.len = rows;
      } else if (a.kind == ViewKind::RowVector) {
        out.kind = ViewKind::RowVector;
        out.len = cols;
      } else {
        out.kind = ViewKind::Matrix;
        out.rows = rows;
        out.cols = cols;
        out.len = rows * cols;
      }
      return filler(out);
    }
    Val out = shaped(Val{}, map.result);
    if (out.scalar()) out.len = 1;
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
      refuse(e.name + " of these types");
    if ((pre ? m.rows : m.cols) != v.len)
      refuse(e.name + ": the vector and the matrix do not conform");
    Val out;
    out.kind = ViewKind::Matrix;
    out.rows = m.rows;
    out.cols = m.cols;
    out.len = m.len;
    const uint8_t mask = (uint8_t)((autodiff(e.args[0]) ? 1 : 0) |
                                   (autodiff(e.args[1]) ? 2 : 0));
    return kernel(OP_DIAG_MULTIPLY, {a, b}, out, pre ? 0 : 1, mask,
                  {(int32_t)m.rows, (int32_t)m.cols}, e.name);
  }
  const Val a = expr(e.args[0]), b = expr(e.args[1]);
  if (const BuiltinSpec* pred =
          shaped_builtin_spec(e.name, 2, BuiltinShapePolicy::Predicate)) {
    switch (pred->predicate) {
      case BuiltinPredicate::Gt:
        return compare(CmpOp::Gt, a, b);
      case BuiltinPredicate::Gte:
        return compare(CmpOp::Ge, a, b);
      case BuiltinPredicate::Lt:
        return compare(CmpOp::Lt, a, b);
      case BuiltinPredicate::Lte:
        return compare(CmpOp::Le, a, b);
      case BuiltinPredicate::Eq:
        return compare(CmpOp::Eq, a, b);
      case BuiltinPredicate::Neq:
        return compare(CmpOp::Ne, a, b);
      case BuiltinPredicate::And:
      case BuiltinPredicate::Or: {
        const Val x = compare(CmpOp::Ne, a, known_scalar(0, true));
        const Val y = compare(CmpOp::Ne, b, known_scalar(0, true));
        if (x.known && y.known) {
          const bool both = x.kv[0] != 0 && y.kv[0] != 0;
          const bool any = x.kv[0] != 0 || y.kv[0] != 0;
          return known_scalar(
              (pred->predicate == BuiltinPredicate::And ? both : any) ? 1 : 0,
              true);
        }
        const ValueId xi = as_i1(x), yi = as_i1(y);
        Val r;
        r.is_int = true;
        r.v = b_.cast(
            CastOp::ToI32,
            b_.binary(pred->predicate == BuiltinPredicate::And ? BinaryOp::And
                                                               : BinaryOp::Or,
                      xi, yi));
        return r;
      }
      default:
        break;
    }
  }
  if (a.kind == ViewKind::Array || b.kind == ViewKind::Array)
    refuse("array arithmetic in " + e.name);
  if (!a.scalar() && !b.scalar() && !same_shape(a, b))
    return view_mismatch(e, a, b);
  std::optional<BinaryOp> op;
  uint8_t law = 0;
  if (e.name == "Plus__" || e.name == "add")
    op = integer ? BinaryOp::IAdd : BinaryOp::Add;
  else if (e.name == "Minus__" || e.name == "subtract")
    op = integer ? BinaryOp::ISub : BinaryOp::Sub;
  else if (e.name == "Times__" || e.name == "EltTimes__" ||
           e.name == "multiply" || e.name == "elt_multiply")
    op = integer ? BinaryOp::IMul : BinaryOp::Mul;
  else if (e.name == "IntDivide__" || e.name == "Modulo__" ||
           (e.name == "Divide__" && a.is_int && b.is_int && a.scalar() &&
            b.scalar())) {
    // Integer operators: stanc types a promoted result as real, but the
    // operation is on the integers, and the promotion comes after.
    if (!a.is_int || !b.is_int) refuse(e.name + " of a real operand");
    const Val r = elementwise_binary(
        e.name == "Modulo__" ? BinaryOp::IMod : BinaryOp::IDiv, a, b, 0, true);
    return integer ? r : to_real(r);
  } else if (e.name == "Divide__" || e.name == "EltDivide__" ||
             e.name == "divide" || e.name == "elt_divide")
    op = integer ? BinaryOp::IDiv : BinaryOp::Div;
  else if (e.name == "Pow__" || e.name == "pow") {
    op = BinaryOp::Pow;
    law = mir::pow_zero_base_law(e.args[0], e.args[1], var_operand(e.args[1]));
  } else if (e.name == "fmax" || e.name == "fmin") {
    op = e.name == "fmax" ? BinaryOp::Fmax : BinaryOp::Fmin;
    law = (uint8_t)((var_operand(e.args[0]) ? 1 : 0) |
                    (var_operand(e.args[1]) ? 2 : 0));
  } else if (e.name == "log_sum_exp") {
    op = BinaryOp::LogSumExp;
  } else if (e.name == "log_diff_exp") {
    op = BinaryOp::LogDiffExp;
  }
  if (op) {
    const bool int_op = *op == BinaryOp::IAdd || *op == BinaryOp::ISub ||
                        *op == BinaryOp::IMul || *op == BinaryOp::IDiv ||
                        *op == BinaryOp::IMod;
    if (int_op && !integer) refuse("integer operator on reals");
    if (*op == BinaryOp::Pow && autodiff(e.args[0]) && !autodiff(e.args[1]))
      if (std::optional<Val> r = var_pow(a, b)) return *r;
    return elementwise_binary(*op, a, b, law, int_op);
  }
  refuse("function " + e.name);
}

Val Lowerer::call_unary_op(const mir::Expr& e) {
  const bool integer = mir::is_unsized(e, mir::UnsizedLeaf::Int);
  const Val a = expr(e.args[0]);
  if (e.name == "sum")
    return sum(
        integer ? a : to_real(a), integer,
        autodiff(e.args[0]) ? SumGrouping::InOrder : SumGrouping::Compensated);
  if (e.name == "prod" && integer) {
    if (a.scalar()) return a;
    if (a.len == 0) return known_scalar(1, true);
    if (a.known && (int64_t)a.kv.size() == a.len) {
      int acc = 1;
      for (double x : a.kv) acc = int_arith(IntOp::Mul, acc, (int)x);
      return known_scalar(acc, true);
    }
    Val r;
    r.is_int = true;
    const ValueId av = materialize(a);
    if (a.len == 1) {
      r.v = b_.cast(CastOp::ToI32, b_.extract(av, {b_.constant_i32(0)}));
      return r;
    }
    r.v = b_.for_loop(b_.constant_i32(0), b_.constant_i32((int32_t)(a.len - 1)),
                      {b_.constant_i32(1)},
                      [&](ValueId i, const std::vector<ValueId>& carried) {
                        const ValueId xi =
                            b_.cast(CastOp::ToI32, b_.extract(av, {i}));
                        return std::vector<ValueId>{
                            b_.binary(BinaryOp::IMul, carried[0], xi)};
                      })[0];
    return r;
  }
  // OP_PROD_VEC multiplies a vector, row vector or real array in
  // ascending order.
  if (e.name == "prod" && !integer && !a.scalar() &&
      (e.args[0].unsized.depth == 0 ||
       (e.args[0].unsized.depth == 1 &&
        e.args[0].unsized.leaf == mir::UnsizedLeaf::Real))) {
    const Val x = to_real(a);
    if (x.len == 0) return known_scalar(1.0, false);
    return kernel(OP_PROD_VEC, {x}, Val{}, 0, 0x1, {}, "prod");
  }
  if (e.name == "log_sum_exp") {
    if (a.scalar()) return to_real(a);
    if (a.len == 0)
      return known_scalar(-std::numeric_limits<double>::infinity(), false);
    Val r;
    r.v = b_.reduce(ReduceOp::LogSumExp, as_real(a));
    return r;
  }
  if (const BuiltinSpec* pred =
          shaped_builtin_spec(e.name, 1, BuiltinShapePolicy::Predicate)) {
    if (!a.scalar()) refuse(e.name + " of a container");
    switch (pred->predicate) {
      case BuiltinPredicate::Negation:
        return compare(CmpOp::Eq, a, known_scalar(0, true));
      case BuiltinPredicate::IntStep:
        return compare(CmpOp::Gt, a, known_scalar(0, true));
      case BuiltinPredicate::IsNan: {
        if (a.known) return known_scalar(std::isnan(a.kv[0]) ? 1 : 0, true);
        const ValueId x = as_real(a);
        Val r;
        r.is_int = true;
        r.v = b_.cast(CastOp::ToI32, b_.cmp(CmpOp::Ne, x, x));
        return r;
      }
      case BuiltinPredicate::IsInf: {
        if (a.known) return known_scalar(std::isinf(a.kv[0]) ? 1 : 0, true);
        const ValueId x = b_.unary(UnaryOp::Fabs, as_real(a));
        Val r;
        r.is_int = true;
        r.v = b_.cast(
            CastOp::ToI32,
            b_.cmp(CmpOp::Eq, x,
                   b_.constant(std::numeric_limits<double>::infinity())));
        return r;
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
  static const std::pair<const char*, UnaryOp> kUnary[] = {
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
  refuse("function " + e.name);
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
std::shared_ptr<StanLirProgram> finish_program(std::shared_ptr<Module> m,
                                               uint32_t fn, bool gradient,
                                               bool multi_sweep,
                                               bool fma = true,
                                               bool joint = false) {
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
  if (debug_env("STANLI_NO_BLOCK_LOOPS"))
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

LowerResult refused(std::string why) {
  LowerResult r;
  r.why = std::move(why);
  return r;
}

bool supported_callback_view(const mir::UnsizedView& view) {
  return view.leaf == mir::UnsizedLeaf::Real ||
         view.leaf == mir::UnsizedLeaf::Int ||
         view.leaf == mir::UnsizedLeaf::Vector ||
         view.leaf == mir::UnsizedLeaf::RowVector ||
         view.leaf == mir::UnsizedLeaf::Matrix;
}

// The view of a formal bound to `len` packed values.
Val callback_view(const mir::UnsizedView& view, int64_t len,
                  const CallbackArg* argument) {
  Val v;
  v.len = len;
  if (view.depth) {
    CallbackArg inferred;
    inferred.len = (int)len;
    v.kind = ViewKind::Array;
    v.leaf = leaf_of_unsized(view.leaf);
    v.dims = callback_array_dimensions(argument ? *argument : inferred, view);
    if (v.leaf == ViewKind::Matrix) {
      v.rows = v.dims[v.dims.size() - 2];
      v.cols = v.dims.back();
    }
  } else if (view.leaf == mir::UnsizedLeaf::Vector) {
    v.kind = ViewKind::Vector;
  } else if (view.leaf == mir::UnsizedLeaf::RowVector) {
    v.kind = ViewKind::RowVector;
  } else if (view.leaf == mir::UnsizedLeaf::Matrix) {
    if (!argument) refuse("matrix callback state has no logical dimensions");
    const std::vector<int64_t> dims = callback_matrix_dimensions(*argument);
    v.kind = ViewKind::Matrix;
    v.rows = dims[0];
    v.cols = dims[1];
  } else if (len != 1) {
    refuse("a scalar formal bound to several values");
  }
  return v;
}

enum class CallbackFamily { Ode, Dae, Algebra, Quadrature };

// `values_only`: no derivative of the solve leaves it (write_array, data,
// no active input, or inside a @vjp primal), so a user @vjp callback, or a
// user @vjp function that it calls, runs its primal alone, and the solver
// differentiates that as the C++ backend does. Otherwise custom_vjp_call
// refuses it: a solver differentiates its callback itself and has no use
// for a pullback. Nothing else changes: stdlib pullbacks stay either way.
LowerResult lower_callback(const mir::FunDef& f, const FunMap& funs, int n_y,
                           const std::vector<CallbackArg>& args,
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
    return refused(
        std::string(what) + " takes " + std::to_string(f.arg_names.size()) +
        " arguments, the call passes " + std::to_string(args.size() + lead));
  if (f.arg_views.size() != f.arg_names.size())
    return refused(std::string(what) + " has incomplete argument metadata");
  for (size_t i = 0; i < f.arg_views.size(); ++i)
    if (!supported_callback_view(f.arg_views[i]))
      return refused(std::string(what) + " argument " + std::to_string(i + 1) +
                     " has an unsupported logical view");
  RetryState retry;
  auto make_err = [](std::string why, int restarts) {
    LowerResult res = refused(std::move(why));
    res.restarts = restarts;
    return res;
  };
  return run_with_restarts_catching(
      &retry, /*allow_unroll_retry=*/false, /*allow_version=*/false,
      /*count_restarts=*/true,
      [&](std::vector<const mir::Stmt*>*) -> LowerResult {
        auto m = std::make_shared<Module>();
        Lowerer L(*m, &funs);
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
        std::vector<LiveIn> ins;
        // t: the solvers never need its derivative.
        const ValueId t = b.param(Type::scalar(), false, false);
        ins.push_back(LiveIn{"t", 1, false, false});
        const auto state = [&](const char* name) {
          const bool scalar = quadrature;
          const ValueId v =
              b.param(scalar ? Type::scalar() : Type::vec(n_y), true, true);
          ins.push_back(LiveIn{name, scalar ? 1 : n_y, true, true});
          return v;
        };
        const ValueId y = state("y");
        const ValueId yp = dae ? state("yp") : ValueId{};
        const ValueId th =
            n_th ? b.param(Type::vec((int32_t)n_th), true, true) : ValueId{};
        if (n_th) ins.push_back(LiveIn{"theta", n_th, true, true});
        const ValueId xr =
            n_xr ? b.param(Type::vec((int32_t)n_xr), false, false) : ValueId{};
        if (n_xr) ins.push_back(LiveIn{"x_r", n_xr, false, false});

        std::vector<Val> vals;
        std::vector<bool> vars;
        Val tv;
        tv.v = t;
        vals.push_back(tv);
        vars.push_back(false);
        Val yv =
            quadrature ? Val{} : callback_view(f.arg_views[1], n_y, nullptr);
        yv.v = y;
        vals.push_back(yv);
        vars.push_back(true);
        if (dae) {
          Val ypv = callback_view(f.arg_views[2], n_y, nullptr);
          ypv.v = yp;
          vals.push_back(ypv);
          vars.push_back(true);
        }
        int64_t th_at = 0, xr_at = 0;
        for (size_t k = 0; k < args.size(); ++k) {
          const CallbackArg& a = args[k];
          const mir::UnsizedView& view = f.arg_views[k + lead];
          if (a.is_int && !a.is_param) {
            if (view.depth) {
              const std::vector<int64_t> dims =
                  callback_array_dimensions(a, view);
              std::vector<long> values(a.ints.begin(), a.ints.end());
              vals.push_back(known_int_array(values, dims));
            } else {
              if (a.ints.size() != 1)
                refuse("an integer formal with several values");
              vals.push_back(known_scalar(a.ints[0], true));
            }
            vars.push_back(false);
            continue;
          }
          if (binds_as_constant(a)) {
            Val v = callback_view(view, a.len, &a);
            if (v.scalar()) v = known_scalar(a.reals[0], false);
            v.known = true;
            v.kv = a.reals;
            vals.push_back(v);
            vars.push_back(false);
            continue;
          }
          const ValueId src = a.is_param ? th : xr;
          int64_t& at = a.is_param ? th_at : xr_at;
          Val v = callback_view(view, a.len, &a);
          v.is_int = a.is_int;
          if (v.scalar()) {
            ValueId x = b.extract(src, {b.constant_i32((int32_t)at)});
            if (a.is_int) x = b.cast(CastOp::ToI32, x);
            v.v = x;
          } else if (a.len == 0) {
            v.known = true;
          } else {
            ValueId x;
            if (at == 0 && a.len == (a.is_param ? n_th : n_xr)) {
              x = src;
            } else {
              std::vector<int32_t> idx;
              for (int64_t i = 0; i < a.len; ++i)
                idx.push_back((int32_t)(at + i));
              x = b.gather(src, b.constant_ivec(idx));
            }
            if (a.is_int) x = b.cast(CastOp::ToI32, x);
            v.v = x;
          }
          at += a.len;
          vals.push_back(v);
          vars.push_back(a.is_param && !a.is_int);
        }
        if (quadrature) vals[1].v = y;
        // f returns n_y values, as its state does: a vector, or an array of
        // reals in the integrate_ode_* interface (an integrand returns a real).
        std::optional<Val> shape;
        if (!quadrature && f.results.size() == 1 &&
            (mir::is_unsized(f.results[0], mir::UnsizedLeaf::Vector) ||
             (f.results[0].depth == 1 &&
              f.results[0].leaf == mir::UnsizedLeaf::Real)))
          shape = callback_view(f.results[0], n_y, nullptr);
        std::optional<Val> out;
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
          std::vector<Val> orig_vals(vals.begin() + 1, vals.end());
          std::vector<bool> orig_vars(vars.begin() + 1, vars.end());
          out = L.callee_body(orig, orig_vals, orig_vars, false,
                              shape ? &*shape : nullptr);
        } else {
          out = L.callee_body(f, vals, vars, false, shape ? &*shape : nullptr);
        }
        if (!out) refuse(std::string(what) + " returns no value");
        const int64_t n_out = out->scalar() ? 1 : out->len;
        const int64_t want = quadrature ? 1 : n_y;
        // An ODE right-hand side or an algebraic system of the wrong size
        // compiles: the solver, as Stan Math's, rejects the size when it runs.
        const bool solver_checks =
            family == CallbackFamily::Ode || family == CallbackFamily::Algebra;
        if (n_out != want && !solver_checks)
          refuse(std::string(what) + " returns " + std::to_string(n_out) +
                 " values for " + std::to_string(want) + " states");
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
        LowerResult r;
        r.ok = true;
        r.program = std::move(p);
        r.restarts = retry.restarts;
        return r;
      },
      make_err,
      [&](const Refuse& r, int restarts) { return make_err(r.why, restarts); },
      [&](const std::exception& error, int restarts) {
        return make_err(error.what(), restarts);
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

LowerResult lower_reduce_chunk(const FunMap* funs, const mir::FunDef& f,
                               const std::vector<Val>& args,
                               const std::vector<bool>& live,
                               const std::vector<bool>& vars, bool propto,
                               bool values_only, const ModelPasses& passes,
                               const HigherOrderFn& higher_order) {
  ModelPasses chunk_passes = passes;
  chunk_passes.after_stage = nullptr;
  // As lower_model: loops stay rolled, and a loop whose rolled body refuses
  // unrolls on the next attempt.
  RetryState state;
  return run_with_restarts_catching(
      &state, /*allow_unroll_retry=*/true, /*allow_version=*/false,
      /*count_restarts=*/false,
      [&](std::vector<const mir::Stmt*>* int_loops) -> LowerResult {
        auto m = std::make_shared<Module>();
        Lowerer L(*m, funs);
        ExportIntLoops export_loops{L.int_loops_, int_loops};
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
        std::vector<Val> vals = args;
        std::vector<LiveIn> ins;
        for (size_t k = 0; k < vals.size(); ++k) {
          if (!live[k]) continue;
          Val& v = vals[k];
          v.known = false;
          v.kv.clear();
          v.v = L.param(v, vars[k], vars[k]);
          ins.push_back(
              LiveIn{"(reduce_sum argument " + std::to_string(k) + ")",
                     v.scalar() ? 1 : v.len, (bool)vars[k], (bool)vars[k]});
        }
        const std::optional<Val> out = L.callee_body(f, vals, vars, propto);
        if (!out || !out->scalar() || out->is_int)
          refuse("reduce_sum: partial sum is not a real");
        if (has_op(*m, {OpKind::TargetAdd}))
          refuse("callback changes target/Jacobian state");
        L.builder().set_results({L.materialize(*out)});
        mark_unread_ops(*m, L.fn_, false, &L.grad_values_);
        run_model_pipeline(*m, L.fn_, chunk_passes, false, false);
        auto p = finish_program(m, L.fn_, true, false);
        p->kind = ProgramKind::Function;
        p->ins = std::move(ins);
        p->outs = {LiveOut{"value", 1, false}};
        LowerResult r;
        r.ok = true;
        r.program = std::move(p);
        return r;
      },
      [](std::string why, int) { return refused(std::move(why)); },
      [](const Refuse& r, int) { return refused(r.why); },
      [](const std::exception& error, int) { return refused(error.what()); });
}

LowerResult lower_model_once(const std::vector<mir::Stmt>& body,
                             const ModelLowerOptions& options,
                             const ModelPasses& passes, int64_t unroll_max,
                             RetryState* state,
                             std::vector<const mir::Stmt*>* int_loops) {
  auto m = std::make_shared<Module>();
  Lowerer L(*m, options.funs);
  ExportIntLoops export_loops{L.int_loops_, int_loops};
  L.opts = options;
  L.roll_first_ = true;
  L.unroll_loops_ = &state->unroll_loops;
  L.version_stmts_ = &state->version_stmts;
  L.unroll_max = unroll_max;
  L.local_shapes = state->local_shapes;
  L.whole_model_ = true;
  L.passes_ = &passes;
  for (const mir::Stmt& st : body) {
    std::vector<std::string> names;
    std::set<std::string> declared;
    assigned_in(st, &names, &declared);
    L.region_assigned_.insert(names.begin(), names.end());
  }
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
  {
    std::set<std::string> names;
    for (const mir::Stmt& st : body) mir::collect_names(st, &names);
    L.prebinding_ = true;
    for (const std::string& name : names) L.data_binding(name);
    L.prebinding_ = false;
  }
  // write_array keeps a target of its own, as CmdStan's does: no
  // Jacobian, only the increments of _lp functions that it calls.
  {
    std::set<std::string> seen;
    for (const mir::Stmt& st : body)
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
  std::vector<ValueId> results;
  std::vector<LiveOut> outs;
  std::vector<OuterValue> views;
  const std::vector<Val>& values = wa ? L.columns_ : L.param_vals_;
  for (size_t k = 0; k < values.size(); ++k) {
    const Val& v = values[k];
    if (!v.scalar() && v.len == 0) {
      views.push_back(outer_of(v));
      outs.push_back(LiveOut{result_key(k), 0, v.is_int});
      continue;
    }
    results.push_back(L.as_real(v));
    outs.push_back(LiveOut{result_key(k), v.scalar() ? 1 : v.len, v.is_int});
    views.push_back(outer_of(v));
  }
  b.set_results(results);
  if (options.max_plain_ops != 0 && m->num_ops() > options.max_plain_ops)
    return refused("body program too large: " + std::to_string(m->num_ops()) +
                   " ops");
  // Before any pass: the ops that nothing reads now are the model's own,
  // which Stan evaluates; a pass may later leave its own ops unread.
  mark_unread_ops(*m, L.fn_, wa, &L.grad_values_);
  if (!wa && passes.pre_opt_hook) passes.pre_opt_hook(*m, L.fn_);
  run_model_pipeline(*m, L.fn_, passes, wa, !wa && passes.outline_parfor);
  auto p = finish_program(m, L.fn_, !wa, false, true, !wa);
  if (wa) p->wa_fn = L.fn_;
  p->kind = ProgramKind::Model;
  p->ins = L.ins_;
  // Zero-length outputs have no result; the runner sees only the others.
  std::vector<LiveOut> live;
  for (const LiveOut& o : outs)
    if (o.len != 0) live.push_back(o);
  p->outs = std::move(live);
  LowerResult r;
  r.ok = true;
  r.program = std::move(p);
  r.out_views = std::move(views);
  if (wa) r.columns = std::move(L.column_info_);
  r.reduce_sum_fallbacks = std::move(L.reduce_sum_fallbacks_);
  r.reduce_sum_chunks = std::move(L.reduce_sum_chunks_);
  r.reduce_sum_notice = std::move(L.reduce_sum_notice_);
  r.jacobian_terms = L.jacobian_terms_;
  r.used_rng = L.used_rng_;
  r.restarts = state->restarts;
  return r;
}

LowerResult lower_model(const std::vector<mir::Stmt>& body,
                        const ModelLowerOptions& options,
                        const ModelPasses& passes, int64_t unroll_max) {
  RetryState state;
  auto make_err = [](std::string why, int restarts) {
    LowerResult r = refused(std::move(why));
    r.restarts = restarts;
    return r;
  };
  return run_with_restarts_catching(
      &state, /*allow_unroll_retry=*/true, /*allow_version=*/true,
      /*count_restarts=*/true,
      [&](std::vector<const mir::Stmt*>* int_loops) {
        LowerResult r = lower_model_once(body, options, passes, unroll_max,
                                         &state, int_loops);
        r.restarts = state.restarts;
        return r;
      },
      make_err,
      [&](const Refuse& r, int restarts) { return make_err(r.why, restarts); },
      [&](const std::exception& error, int restarts) {
        return make_err(error.what(), restarts);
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
  auto make_err = [](std::string why, int restarts) {
    LowerResult res = refused(std::move(why));
    res.restarts = restarts;
    return res;
  };
  return run_with_restarts_catching(
      &state, /*allow_unroll_retry=*/true, /*allow_version=*/true,
      /*count_restarts=*/true,
      [&](std::vector<const mir::Stmt*>* int_loops) -> LowerResult {
        auto m = std::make_shared<Module>();
        Lowerer L(*m, &funs);
        ExportIntLoops export_loops{L.int_loops_, int_loops};
        L.opts.funs = &funs;
        L.opts.fold_reals = fold_reals;
        L.opts.allow_rng = allow_rng;
        L.opts.higher_order = higher_order;
        L.roll_first_ = true;
        L.unroll_loops_ = &state.unroll_loops;
        L.version_stmts_ = &state.version_stmts;
        L.unroll_max = kUnrollMax;
        L.local_shapes = state.local_shapes;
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
            if (fold_reals && !a.reals.empty()) {
              if (view.depth) {
                if ((int64_t)a.reals.size() != a.len)
                  refuse("integer array values do not match its length");
                Val v;
                v.kind = ViewKind::Array;
                v.dims = callback_array_dimensions(a, view);
                v.len = a.len;
                v.is_int = true;
                v.known = true;
                v.kv = a.reals;
                vals.push_back(std::move(v));
              } else {
                if (a.reals.size() != 1)
                  refuse("an integer formal with several values");
                vals.push_back(known_scalar(a.reals[0], true));
              }
              continue;
            }
            if (view.depth) {
              std::vector<long> values(a.ints.begin(), a.ints.end());
              vals.push_back(
                  known_int_array(values, callback_array_dimensions(a, view)));
            } else {
              if (a.ints.size() != 1)
                refuse("an integer formal with several values");
              vals.push_back(known_scalar(a.ints[0], true));
            }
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
          const Val& v = leaves[k];
          const int64_t n_out = v.scalar() ? 1 : v.len;
          OuterValue view = outer_of(v);
          view.active = false;
          view.static_var = false;
          views.push_back(std::move(view));
          if (!v.scalar() && v.len == 0) continue;
          results.push_back(L.as_real(v));
          const std::string out_name =
              leaves.size() == 1 ? "result" : "result." + std::to_string(k + 1);
          outs.push_back(LiveOut{out_name, n_out, v.is_int});
        }
        b.set_results(results);
        auto p = finish_program(m, L.fn_, false, false);
        p->kind = ProgramKind::Function;
        p->ins = std::move(ins);
        p->outs = std::move(outs);
        LowerResult r;
        r.ok = true;
        r.program = std::move(p);
        r.out_views = std::move(views);
        r.used_rng = L.used_rng_;
        r.restarts = state.restarts;
        return r;
      },
      make_err,
      [&](const Refuse& r, int restarts) { return make_err(r.why, restarts); },
      [&](const std::exception& error, int restarts) {
        return make_err(error.what(), restarts);
      });
}

namespace {

LowerResult lower_transform_inits_once(
    const std::vector<mir::Stmt>& body, const TransformInitsOptions& options,
    int64_t unroll_max, RetryState* state,
    std::vector<const mir::Stmt*>* int_loops) {
  auto m = std::make_shared<Module>();
  Lowerer L(*m, options.funs);
  ExportIntLoops export_loops{L.int_loops_, int_loops};
  L.opts.funs = options.funs;
  L.opts.in_write_array = true;
  L.opts.include_jacobian = false;
  L.opts.bind_data = options.bind_data;
  L.roll_first_ = true;
  L.unroll_loops_ = &state->unroll_loops;
  L.version_stmts_ = &state->version_stmts;
  L.unroll_max = unroll_max;
  L.local_shapes = state->local_shapes;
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
  for (const mir::Stmt& st : body) {
    std::vector<std::string> names;
    std::set<std::string> declared;
    assigned_in(st, &names, &declared);
    L.region_assigned_.insert(names.begin(), names.end());
  }
  L.begin(FunctionRole::Callback);
  Builder& b = L.builder();
  std::vector<LiveIn> ins;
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
  {
    std::set<std::string> names;
    for (const mir::Stmt& st : body) mir::collect_names(st, &names);
    L.prebinding_ = true;
    for (const std::string& name : names)
      if (L.init_params_by_name_.count(name) == 0) L.data_binding(name);
    L.prebinding_ = false;
  }
  L.push_scope();
  L.stmts(body);
  L.pop_scope();
  if (L.init_free_cursor_ != options.total_free)
    L.refuse("the init section produced " +
             std::to_string(L.init_free_cursor_) + " free values, expected " +
             std::to_string(options.total_free));
  std::vector<ValueId> results;
  std::vector<LiveOut> outs;
  results.reserve(L.init_outputs_.size());
  outs.reserve(L.init_outputs_.size());
  for (size_t k = 0; k < L.init_outputs_.size(); ++k) {
    results.push_back(L.init_outputs_[k].first);
    outs.push_back(
        LiveOut{"free." + std::to_string(k), L.init_outputs_[k].second, false});
  }
  b.set_results(results);
  auto p = finish_program(m, L.fn_, false, false);
  p->kind = ProgramKind::Function;
  p->ins = std::move(ins);
  p->outs = std::move(outs);
  LowerResult r;
  r.ok = true;
  r.program = std::move(p);
  r.restarts = state->restarts;
  return r;
}

}  // namespace

LowerResult lower_mir_transform_inits(const std::vector<mir::Stmt>& body,
                                      const TransformInitsOptions& options) {
  RetryState state;
  auto make_err = [](std::string why, int restarts) {
    LowerResult r = refused(std::move(why));
    r.restarts = restarts;
    return r;
  };
  return run_with_restarts_catching(
      &state, /*allow_unroll_retry=*/true, /*allow_version=*/true,
      /*count_restarts=*/true,
      [&](std::vector<const mir::Stmt*>* int_loops) {
        LowerResult r = lower_transform_inits_once(body, options, kUnrollMax,
                                                   &state, int_loops);
        r.restarts = state.restarts;
        return r;
      },
      make_err,
      [&](const Refuse& r, int restarts) { return make_err(r.why, restarts); },
      [&](const std::exception& error, int restarts) {
        return make_err(error.what(), restarts);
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

bool is_prebound_input_stmt(const mir::Stmt& s,
                            const std::set<std::string>& inputs) {
  if (s.kind == mir::Stmt::Decl && inputs.count(s.decl_id) != 0) return true;
  return mir::internal_name(s) == "FnReadData" && s.fn_args.size() == 3 &&
         s.fn_args[0].kind == mir::Expr::Var &&
         inputs.count(s.fn_args[0].name) != 0;
}

void collect_top_decls(const mir::Stmt& st, std::set<std::string>* out) {
  if (st.kind == mir::Stmt::Decl && !st.decl_id.empty()) {
    out->insert(st.decl_id);
  } else if (st.kind == mir::Stmt::SList) {
    for (const mir::Stmt& child : st.body) collect_top_decls(child, out);
  }
}

void collect_expr_names(const mir::Expr& e, std::set<std::string>* out) {
  if (e.kind == mir::Expr::Var && !e.name.empty()) out->insert(e.name);
  for (const mir::Expr& a : e.args) collect_expr_names(a, out);
}

PrepareDataResult lower_prepare_data_once(
    const std::vector<mir::Stmt>& body, size_t start, size_t end,
    const PrepareDataOptions& options, int64_t unroll_max, RetryState* state,
    std::vector<Lowerer::CsrTriple>& csr_memo, std::vector<long>& int_memo,
    size_t* current_stmt_out, std::vector<const mir::Stmt*>* int_loops) {
  auto m = std::make_shared<Module>();
  Lowerer L(*m, options.funs);
  ExportIntLoops export_loops{L.int_loops_, int_loops};
  L.opts.funs = options.funs;
  L.opts.in_write_array = true;
  L.opts.allow_rng = options.allow_rng;
  L.opts.suppress_print = options.suppress_print;
  L.opts.fold_reals = options.fold_reals;
  L.opts.include_jacobian = false;
  L.opts.propto = options.propto;
  L.opts.refuse_propto = options.refuse_propto;
  L.opts.bind_data = options.bind_data;
  L.opts.read_data = options.read_data;
  L.opts.higher_order = options.higher_order;
  L.in_prepare_data_ = true;
  L.prepare_input_names_ = options.input_names;
  L.prepare_rng_ = options.rng;
  L.csr_memo_ = &csr_memo;
  L.csr_memo_cursor_ = 0;
  L.int_memo_ = &int_memo;
  L.int_memo_cursor_ = 0;
  L.fallback_int_ = options.fallback_int;
  L.roll_first_ = true;
  L.unroll_loops_ = &state->unroll_loops;
  L.version_stmts_ = &state->version_stmts;
  L.unroll_max = unroll_max;
  L.local_shapes = state->local_shapes;
  for (size_t i = start; i < end; ++i) {
    if (options.skip_prebound_inputs &&
        is_prebound_input_stmt(body[i], *options.skip_prebound_inputs))
      continue;
    std::vector<std::string> names;
    std::set<std::string> declared;
    assigned_in(body[i], &names, &declared);
    L.region_assigned_.insert(names.begin(), names.end());
  }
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
      std::set<std::string> top_decls;
      std::set<std::string> names;
      for (size_t i = start; i < end; ++i) {
        if (options.skip_prebound_inputs &&
            is_prebound_input_stmt(body[i], *options.skip_prebound_inputs))
          continue;
        collect_top_decls(body[i], &top_decls);
        mir::collect_names(body[i], &names);
      }
      L.prebinding_ = true;
      for (const std::string& name : names)
        if (!top_decls.count(name)) L.data_binding(name);
      L.prebinding_ = false;
    }
    L.push_scope();
    for (size_t i = start; i < end; ++i) {
      current_stmt = i;
      const mir::Stmt& st = body[i];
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
    std::vector<PrepareDataOutput> outputs;
    std::vector<ValueId> results;
    std::vector<LiveOut> outs;
    std::set<std::string> exported;
    const auto export_var = [&](const std::string& name, const Val& v) {
      if (name.empty() || name[0] == '\x01') return;
      if (!exported.insert(name).second) return;
      PrepareDataOutput out;
      out.name = name;
      out.view = outer_of(v);
      out.view.active = false;
      out.view.static_var = false;
      if (v.known) {
        out.known = true;
        out.known_values = v.kv;
      } else if (!v.scalar() && v.len == 0) {
        out.known = true;
      } else if (v.v.valid() && L.data_at_of(v.v.v) >= 0) {
        const int64_t at = L.data_at_of(v.v.v);
        out.known = true;
        out.known_values.assign(m->data_pool.begin() + at,
                                m->data_pool.begin() + at + v.len);
      } else {
        out.known = false;
        out.output_index = static_cast<int>(results.size());
        results.push_back(L.as_real(v));
        outs.push_back(LiveOut{name, v.scalar() ? 1 : v.len, v.is_int});
      }
      outputs.push_back(std::move(out));
    };
    for (const auto& [name, binding] : std::as_const(L.scopes_[1]))
      export_var(name, binding.val);
    for (const std::string& name : L.assigned_outer) {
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
      auto p = finish_program(m, L.fn_, /*gradient=*/false,
                              /*multi_sweep=*/false);
      p->kind = ProgramKind::Function;
      p->outs = std::move(outs);
      r.program = std::move(p);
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
  return run_with_restarts(
      &state, /*allow_unroll_retry=*/true, /*allow_version=*/true,
      /*count_restarts=*/false,
      [&](std::vector<const mir::Stmt*>* int_loops) {
        return lower_prepare_data_once(body, start, end, options, kUnrollMax,
                                       &state, csr_memo, int_memo,
                                       &current_stmt, int_loops);
      },
      [&](std::string why, int) {
        PrepareDataResult r;
        r.ok = false;
        r.why = std::move(why);
        r.refused_stmt_index = start;
        r.recoverable_refusal = true;
        return r;
      },
      [&](const Refuse& r, int) {
        PrepareDataResult out;
        out.ok = false;
        out.why = r.why;
        out.refused_stmt_index = current_stmt;
        out.recoverable_refusal = true;
        return out;
      });
}

EvalExprResult eval_mir_expr(const mir::Expr& e,
                             const EvalExprOptions& options) {
  RetryState state;
  return run_with_restarts(
      &state, /*allow_unroll_retry=*/true, /*allow_version=*/true,
      /*count_restarts=*/false,
      [&](std::vector<const mir::Stmt*>* int_loops) -> EvalExprResult {
        auto m = std::make_shared<Module>();
        Lowerer L(*m, options.funs);
        ExportIntLoops export_loops{L.int_loops_, int_loops};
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
        L.roll_first_ = true;
        L.unroll_loops_ = &state.unroll_loops;
        L.version_stmts_ = &state.version_stmts;
        L.unroll_max = kUnrollMax;
        L.local_shapes = state.local_shapes;
        L.begin(FunctionRole::LogProb);
        Builder& b = L.builder();
        L.frame().propto = options.propto;
        {
          std::set<std::string> names;
          collect_expr_names(e, &names);
          L.prebinding_ = true;
          for (const std::string& name : names) L.data_binding(name);
          L.prebinding_ = false;
        }
        const Val v = L.expr(e);
        OuterValue view = outer_of(v);
        view.active = false;
        view.static_var = false;
        const bool effects = has_runtime_effect(*m);
        // O(1) fast path: constant-folded expression with no runtime effects
        // skips StanLirProgram and StanLirRunner construction completely.
        if (!effects) {
          if (v.known) {
            EvalExprResult r;
            r.ok = true;
            r.view = std::move(view);
            r.values = v.kv;
            r.used_rng = L.used_rng_;
            return r;
          }
          if (!v.scalar() && v.len == 0) {
            EvalExprResult r;
            r.ok = true;
            r.view = std::move(view);
            r.used_rng = L.used_rng_;
            return r;
          }
          if (v.v.valid() && L.data_at_of(v.v.v) >= 0) {
            const int64_t at = L.data_at_of(v.v.v);
            EvalExprResult r;
            r.ok = true;
            r.view = std::move(view);
            r.values.assign(m->data_pool.begin() + at,
                            m->data_pool.begin() + at + v.len);
            r.used_rng = L.used_rng_;
            return r;
          }
        }
        const int64_t len = v.scalar() ? 1 : v.len;
        std::vector<ValueId> results;
        std::vector<LiveOut> outs;
        if (v.scalar() || len > 0) {
          results.push_back(L.as_real(v));
          outs.push_back(LiveOut{"result", len, v.is_int});
        }
        b.set_results(results);
        auto p = finish_program(m, L.fn_, /*gradient=*/false,
                                /*multi_sweep=*/false);
        p->kind = ProgramKind::Function;
        p->outs = std::move(outs);
        std::vector<double> out(static_cast<size_t>(len));
        StanLirRunner runner(p, /*allow_native=*/false);
        runner.forward_values(nullptr, out.empty() ? nullptr : out.data(),
                              options.rng);
        EvalExprResult r;
        r.ok = true;
        r.view = std::move(view);
        r.values = std::move(out);
        r.used_rng = L.used_rng_;
        return r;
      },
      [](std::string why, int) {
        EvalExprResult r;
        r.ok = false;
        r.why = std::move(why);
        return r;
      },
      [](const Refuse& r, int) {
        EvalExprResult out;
        out.ok = false;
        out.why = r.why;
        return out;
      });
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
  while (!stack.empty()) {
    const Region& r = m.region(stack.back());
    stack.pop_back();
    for (OpId oi : r.ops) {
      const ir::Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
      switch (op.kind) {
        case OpKind::Const:
        case OpKind::Arg:
        case OpKind::Copy:
        case OpKind::Cmp:
        case OpKind::Select:
        case OpKind::Cast:
        case OpKind::Extract:
        case OpKind::Insert:
        case OpKind::Gather:
        case OpKind::Concat:
        case OpKind::Broadcast:
        case OpKind::Reshape:
        case OpKind::For:
        case OpKind::While:
        case OpKind::If:
        case OpKind::Yield:
        case OpKind::Print:
        case OpKind::CheckIndex:
          break;
        case OpKind::Unary:
          switch ((UnaryOp)op.sub) {
            case UnaryOp::Neg:
            case UnaryOp::Exp:
            case UnaryOp::Log:
            case UnaryOp::Sqrt:
            case UnaryOp::Square:
            case UnaryOp::Inv:
            case UnaryOp::Fabs:
            case UnaryOp::InvLogit:
            case UnaryOp::Log1m:
            case UnaryOp::Log1pExp:
            case UnaryOp::Tanh:
            case UnaryOp::INeg:
            case UnaryOp::IAbs:
            case UnaryOp::Not:
              break;
            case UnaryOp::Table:
              if (op.aux == OP_LOG1P_EXP) break;
              return no("unary table row " + std::to_string(op.aux));
            default:
              return no("unary op " + std::to_string(op.sub));
          }
          break;
        case OpKind::Binary:
          switch ((BinaryOp)op.sub) {
            case BinaryOp::Fmax:
            case BinaryOp::Fmin:
            case BinaryOp::Atan2:
            case BinaryOp::Hypot:
            case BinaryOp::LogDiffExp:
            case BinaryOp::MultiplyLog:
              return no("binary op " + std::to_string(op.sub));
            default:
              break;
          }
          break;
        case OpKind::Ternary:
          break;
        case OpKind::Reduce:
          // A Compensated sum, or an extremum that propagates NaN, reads
          // only data, so the double and the autodiff evaluation compute it
          // alike.
          if ((ReduceOp)op.sub == ReduceOp::Sum &&
              (SumGrouping)op.law == SumGrouping::Pairwise)
            return no("a grouped reduction");
          break;
        case OpKind::ScatterAdd:
        case OpKind::CallKernel:
        case OpKind::TargetAdd:
        case OpKind::Reject:
        case OpKind::FatalError:
        case OpKind::Rng:
        case OpKind::TapePushF64:
        case OpKind::TapePopF64:
        case OpKind::TapePushBit:
        case OpKind::TapePopBit:
        case OpKind::TapePushTrip:
        case OpKind::TapePopTrip:
        case OpKind::TapeReadF64:
        case OpKind::TapeReadBit:
        case OpKind::TapeReadTrip:
        case OpKind::AdjAccum:
        case OpKind::AdjZero:
        case OpKind::AdjRead:
        case OpKind::DotRun:
        case OpKind::CustomVjp:
        case OpKind::Count_:
          return no("op kind " + std::to_string((int)op.kind));
      }
    }
  }
  return true;
}

}  // namespace ir
}  // namespace stanli
