// The portable StanLIR interpreter, the tape storage, and the noexcept
// runtime callouts that generated code shares with it.
#include <stanli/adjoint_rules.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/jit_tier1.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/rejection.hpp>
#include <stanli/short_lse.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/stanlir_semantics.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/block_math.hpp>
#include "jit_veclift.hpp"
#include "stanlir_block_prog.hpp"
#include "stanlir_kernel_exec.hpp"
#include "stanlir_vm_vec.hpp"

#include <stan/math/prim/fun/log_mix.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/max.hpp>
#include <stan/math/prim/fun/min.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <new>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
extern "C" double jit_unary_pullback(uint32_t op, double x, double y,
                                     double seed, double acc) noexcept;
extern "C" void jit_binary_pullback(uint32_t op, uint32_t law, double a,
                                    double b, double y, double seed,
                                    double* adj) noexcept;
}  // namespace

namespace stanli {
namespace ir {

// ---------------------------------------------------------------------------
// TapeArena

namespace {

// The tape lives in malloc storage so that growing it can use realloc,
// which can extend a large block in place or move it by remapping pages
// (mremap on Linux, vm_copy on macOS) instead of copying it into a second
// buffer. On ctsem_ctsm_post4_100 that removed about half of the peak that
// the old copy-and-free growth added (235 MB to 225 MB; a tape sized up
// front peaks at 215 MB).
template <typename T>
void tape_free(T* p) noexcept {
  std::free(p);
}

template <typename T>
void tape_regrow(T*& data, int64_t& cap, int64_t need) {
  int64_t n = std::max<int64_t>({need, cap * 2, 64});
  void* fresh = std::realloc(data, (size_t)n * sizeof(T));
  if (!fresh) throw std::bad_alloc();
  data = static_cast<T*>(fresh);
  cap = n;
}

void tape_free_aligned(double* p) noexcept {
#ifdef _WIN32
  _aligned_free(p);
#else
  std::free(p);
#endif
}

// TapeArena::f64 must be 64-byte aligned so aligned scratch slabs
// (kScratchAlignment = 8 doubles) land on 64-byte boundaries on every
// platform (glibc malloc/realloc only guarantees 16-byte alignment).
void tape_regrow_aligned(double*& data, int64_t& cap, int64_t need) {
  int64_t n = std::max<int64_t>({need, cap * 2, 64});
  size_t bytes = (size_t)n * sizeof(double);
  void* fresh = nullptr;
#ifdef _WIN32
  fresh = _aligned_malloc(bytes, 64);
  if (!fresh) throw std::bad_alloc();
#else
  if (posix_memalign(&fresh, 64, bytes) != 0 || !fresh) throw std::bad_alloc();
#endif
  if (data && cap > 0) std::memcpy(fresh, data, (size_t)cap * sizeof(double));
  tape_free_aligned(data);
  data = static_cast<double*>(fresh);
  cap = n;
}

}  // namespace

void TapeArena::swap(TapeArena& o) noexcept {
  std::swap(f64, o.f64);
  std::swap(f64_top, o.f64_top);
  std::swap(f64_cap, o.f64_cap);
  std::swap(f64_cursor, o.f64_cursor);
  std::swap(bits, o.bits);
  std::swap(bit_top, o.bit_top);
  std::swap(bit_cap, o.bit_cap);
  std::swap(bit_cursor, o.bit_cursor);
  std::swap(trips, o.trips);
  std::swap(trip_top, o.trip_top);
  std::swap(trip_cap, o.trip_cap);
  std::swap(trip_cursor, o.trip_cursor);
}

void TapeArena::release() noexcept {
  tape_free_aligned(f64);
  tape_free(bits);
  tape_free(trips);
  f64 = nullptr;
  bits = nullptr;
  trips = nullptr;
  f64_cap = bit_cap = trip_cap = 0;
  reset();
}

void TapeArena::grow(int which, int64_t need) {
  switch (which) {
    case 0:
      if (need > f64_cap) tape_regrow_aligned(f64, f64_cap, need);
      break;
    case 1:
      if (need > bit_cap) {
        int64_t words = bit_cap / 64;
        tape_regrow(bits, words, (need + 63) / 64);
        bit_cap = words * 64;
      }
      break;
    case 2:
      if (need > trip_cap) tape_regrow(trips, trip_cap, need);
      break;
    default:
      throw std::logic_error("StanLIR: unknown tape stack");
  }
}

size_t kernel_call_ops(const Module& m) {
  size_t n = 0;
  for (uint32_t k = 0; k < (uint32_t)m.num_ops(); ++k) {
    const Op op = m.op(OpId{k});
    n += op.kind == OpKind::CallKernel || op.kind == OpKind::Rng;
  }
  return n;
}

// ---------------------------------------------------------------------------
// The interpreter

// The rows of STANLI_SCALAR_UNARY_LIST, by graph opcode: the same value and
// pullback expressions the graph kernels and the register programs use
// (UnaryRule, through table_value_of and table_pullback_of).
double table_value(uint32_t opcode, double x) {
  switch (opcode) {
#define STANLI_IR_TABLE_VALUE(code, name, VAL, DELTA, TOPOLOGY) \
  case code:                                                    \
    return table_value_of<code>(x);
    STANLI_SCALAR_UNARY_LIST(STANLI_IR_TABLE_VALUE)
#undef STANLI_IR_TABLE_VALUE
    default:
      break;
  }
  throw std::logic_error("StanLIR: opcode " + std::to_string(opcode) +
                         " is not a scalar unary table row");
}

double eval_unary_value(UnaryOp op, uint32_t aux, double x) {
  return unary_value(op, aux, x);
}

double eval_binary_value(BinaryOp op, double a, double b) {
  return binary_value(op, a, b);
}

double eval_contracted_fma(double a, double b, double c) {
  return contracted_fma(a, b, c);
}

STANLI_ALIGN_FUNCTION_64 void dot_pullback(double* __restrict c,
                                           const double* __restrict x,
                                           int64_t n, double seed) noexcept {
  if (n >= jit_tier1::kMinPullbackN) {
    if (const auto* k = jit_tier1::dispatch()) {
      call_jit(k->dot_pullback, c, x, n, seed);
      return;
    }
  }
  for (int64_t k = 0; k < n; ++k) c[k] += seed * x[k];
}

bool is_table_unary(uint32_t opcode) {
  switch (opcode) {
#define STANLI_IR_TABLE_CASE(code, name, VAL, DELTA, TOPOLOGY) case code:
    STANLI_SCALAR_UNARY_LIST(STANLI_IR_TABLE_CASE)
#undef STANLI_IR_TABLE_CASE
    return true;
    default:
      return false;
  }
}

void table_pullback(uint32_t opcode, double x, double y, double seed,
                    double& acc) {
  switch (opcode) {
#define STANLI_IR_TABLE_PULLBACK(code, name, VAL, DELTA, TOPOLOGY) \
  case code:                                                       \
    table_pullback_of<code>(x, y, seed, acc);                      \
    return;
    STANLI_SCALAR_UNARY_LIST(STANLI_IR_TABLE_PULLBACK)
#undef STANLI_IR_TABLE_PULLBACK
    default:
      break;
  }
  throw std::logic_error("StanLIR: opcode " + std::to_string(opcode) +
                         " is not a scalar unary table row");
}

double special_value(uint32_t id, double a, double b, double c) {
  switch (id) {
    case STANLI_JIT_SPECIAL_LOG1M:
      return unary_value_of<UnaryOp::Log1m>(0, a);
    case STANLI_JIT_SPECIAL_LOG_SUM_EXP:
      return binary_value_of<BinaryOp::LogSumExp>(a, b);
    case STANLI_JIT_SPECIAL_LOG_DIFF_EXP:
      return binary_value_of<BinaryOp::LogDiffExp>(a, b);
    case STANLI_JIT_SPECIAL_MULTIPLY_LOG:
      return binary_value_of<BinaryOp::MultiplyLog>(a, b);
    case STANLI_JIT_SPECIAL_LOG_MIX:
      return stan::math::log_mix(a, b, c);
    default:
      break;
  }
  throw std::logic_error("StanLIR: bad special function");
}

// The partials of special_value, times t, into adj[0..2]: the pullbacks of
// stanlir_semantics.hpp, and log_mix's rule in adjoint_rules.hpp.
void special_pullback(uint32_t id, double a, double b, double c, double y,
                      double t, double* adj) {
  switch (id) {
    case STANLI_JIT_SPECIAL_LOG1M:
      unary_pullback_of<UnaryOp::Log1m>(0, a, y, t, adj[0]);
      return;
    case STANLI_JIT_SPECIAL_LOG_SUM_EXP:
      binary_pullback_of<BinaryOp::LogSumExp>(0, a, b, y, t, adj[0], adj[1]);
      return;
    case STANLI_JIT_SPECIAL_LOG_DIFF_EXP:
      binary_pullback_of<BinaryOp::LogDiffExp>(0, a, b, y, t, adj[0], adj[1]);
      return;
    case STANLI_JIT_SPECIAL_MULTIPLY_LOG:
      binary_pullback_of<BinaryOp::MultiplyLog>(0, a, b, y, t, adj[0], adj[1]);
      return;
    case STANLI_JIT_SPECIAL_LOG_MIX:
      log_mix_rule(t, a, b, c, adj[0], adj[1], adj[2]);
      return;
    default:
      break;
  }
  throw std::logic_error("StanLIR: bad special function");
}

namespace {

[[noreturn]] void index_error(int64_t index, int64_t size) {
  throw std::out_of_range(
      "index " + std::to_string(index + 1) +
      " out of range; expecting index to be between 1 and " +
      std::to_string(size));
}

// A stored integer as an index into `size` elements.
int64_t checked_index(double raw, int64_t size) {
  if (!(raw >= -9.0e15 && raw <= 9.0e15) || raw != std::trunc(raw))
    throw std::domain_error("StanLIR: index is not an integer");
  const int64_t i = (int64_t)raw;
  if (i < 0 || i >= size) index_error(i, size);
  return i;
}

// The start of a run of n elements of a value of `size` (kGatherRun),
// checked as a run Gather checks it: the start, then the end.
int64_t run_start(double raw, int64_t n, int64_t size) {
  const int64_t start = checked_index(raw, size);
  if (n > size - start) checked_index((double)size, size);
  return start;
}

bool cmp_value(CmpOp op, double a, double b) {
  switch (op) {
    case CmpOp::Lt:
      return a < b;
    case CmpOp::Le:
      return a <= b;
    case CmpOp::Gt:
      return a > b;
    case CmpOp::Ge:
      return a >= b;
    case CmpOp::Eq:
      return a == b;
    case CmpOp::Ne:
      return a != b;
    case CmpOp::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad comparison");
}

void append_value(std::ostringstream& s, const double* x, int64_t n) {
  if (n == 1) {
    s << x[0];
    return;
  }
  s << '[';
  for (int64_t k = 0; k < n; ++k) s << (k ? "," : "") << x[k];
  s << ']';
}

// The text of message `aux` with `n` operands (operand k: lens[k] values
// at values[k]), rendered through its template when it has one.
std::string op_message(const Module& m, uint32_t aux, size_t n,
                       const double* const* values, const int64_t* lens) {
  if (aux < m.message_specs.size() && !m.message_specs[aux].chunks.empty()) {
    const MessageSpec& spec = m.message_specs[aux];
    return render_message(
        spec, n,
        [&](size_t k) -> const MessageShape& { return spec.shapes.at(k); },
        [&](size_t k, int64_t i) { return values[k][i]; });
  }
  if (aux >= m.messages.size())
    throw std::logic_error("StanLIR: message " + std::to_string(aux) +
                           " does not exist");
  std::ostringstream s;
  s << m.messages[aux];
  for (size_t k = 0; k < n; ++k) append_value(s, values[k], lens[k]);
  return s.str();
}

// Reject (kind 1), FatalError (2) or Print (0) of that message.
void run_message(const Module& m, int32_t kind, uint32_t aux,
                 const std::string& text, std::string* print_sink) {
  if (kind == 0) {
    if (print_sink)
      *print_sink += text + "\n";
    else
      execute_message(MessageAction::Print, text);
    return;
  }
  if (kind == 2) throw FatalError(text);
  const bool has_spec =
      aux < m.message_specs.size() && !m.message_specs[aux].chunks.empty();
  throw_message(has_spec ? m.message_specs[aux].error : MessageError::Domain,
                text);
}

// CheckIndex failing for `raw` against `size`; `sub` is the op's sub.
[[noreturn]] void check_index_fail(const Module& m, double raw, int64_t size,
                                   uint32_t sub) {
  if (raw != raw) throw std::domain_error("StanLIR: index is NaN");
  if (sub) {
    if (sub - 1u >= m.messages.size())
      throw std::logic_error("StanLIR: CheckIndex label does not exist");
    throw std::out_of_range(index_out_of_range_message(
        m.messages[sub - 1u].c_str(), size, (int64_t)raw));
  }
  index_error((int64_t)raw - 1, size);
}

// The short log_sum_exp that stanlir.hpp states (kShortLogSumExp), from
// short_lse.hpp: inline vectorizable exponentials cost less than a libm call
// per element, and less than Eigen's array exp and redux on a few elements.
double short_log_sum_exp(const double* x, int64_t n) {
  return short_lse_row(x, n);
}

}  // namespace

double log_sum_exp_value(const double* x, int64_t n) {
  const double y =
      stan::math::log_sum_exp(Eigen::Map<const Eigen::VectorXd>(x, n));
  if (std::isinf(y))
    for (int64_t i = 0; i < n; ++i)
      if (std::isnan(x[i])) return x[i];
  return y;
}

double extremum_value(const double* x, int64_t n, bool maximum,
                      bool propagate_nan) {
  double r = maximum ? -std::numeric_limits<double>::infinity()
                     : std::numeric_limits<double>::infinity();
  if (n > 0) r = x[0];
  for (int64_t k = 0; k < n; ++k) {
    const double v = x[k];
    if (propagate_nan && std::isnan(v)) return v;
    if (maximum ? v > r : v < r) r = v;
  }
  return r;
}

namespace {

// ReduceOp `op` over xv[0, n), with the op's law (a SumGrouping for Sum).
double reduce_value(ReduceOp op, uint8_t law, uint32_t aux, const double* xv,
                    int64_t n) {
  (void)aux;
  switch (op) {
    case ReduceOp::Sum:
      return sum_grouped(xv, n, (SumGrouping)law);
    case ReduceOp::Max:
    case ReduceOp::Min:
      return extremum_value(xv, n, op == ReduceOp::Max,
                            law == kExtremaPropagateNan);
    case ReduceOp::LogSumExp:
      if (n <= kShortLogSumExp) return short_log_sum_exp(xv, n);
      return log_sum_exp_value(xv, n);
    default:
      break;
  }
  throw std::logic_error("StanLIR: bad reduction");
}

// The pullback of reduce_value with result y and seed t, into c[0, n).
void reduce_pullback(ReduceOp op, const double* x, int64_t n, double y,
                     double t, double* c) {
  switch (op) {
    case ReduceOp::Sum:
      for (int64_t k = 0; k < n; ++k) c[k] += t;
      return;
    case ReduceOp::Max:
    case ReduceOp::Min:
      for (int64_t k = 0; k < n; ++k) {
        const double xv = x[k];
        if (xv == y || (std::isnan(xv) && std::isnan(y))) {
          c[k] += t;
          break;
        }
      }
      return;
    case ReduceOp::LogSumExp: {
      if (n <= kShortLogSumExp) {
        short_lse_row_pullback(x, n, y, t, c);
        return;
      }
      // Stan Math's reverse mode (and OP_LOG_SUM_EXP) takes the partials as
      // one Eigen array exp, whose packet exp can round a last bit away
      // from std::exp. The partials go through an aligned stack buffer in
      // chunks whose length is a multiple of every packet size, so the
      // same elements take the packet exp and the scalar tail as in one
      // aligned ArrayXd of length n, without allocating on every call.
      constexpr int64_t kChunk = 64;
      alignas(64) double partials[kChunk];
      for (int64_t at = 0; at < n; at += kChunk) {
        const int64_t m = std::min(kChunk, n - at);
        Eigen::Map<Eigen::ArrayXd, Eigen::AlignedMax>(partials,
                                                      (Eigen::Index)m) =
            (Eigen::Map<const Eigen::ArrayXd>(x + at, (Eigen::Index)m) - y)
                .exp();
        for (int64_t k = 0; k < m; ++k) c[at + k] += t * partials[k];
      }
      return;
    }
    default:
      break;
  }
  throw std::logic_error("StanLIR: bad reduction");
}

// The Const and Arg ops whose outputs a runner's vals hold already (see
// InterpRunner::Prefill): skip[op] is 1 for a Const and 2 for an Arg, whose
// slots hold the data at `data` (null: none). Empty for a frame that
// nothing filled.
struct Skips {
  const uint8_t* skip = nullptr;
  size_t n = 0;
  const double* data = nullptr;
  // Per value: the Const or Arg op whose source generated code reads the
  // value from (Prefill), or -1.
  const int32_t* source = nullptr;
  size_t n_source = 0;
};

}  // namespace

namespace blk {

template <UnaryOp U>
void unary_loop(const double* __restrict x, double* __restrict y, int64_t n,
                uint32_t aux) {
  for (int64_t l = 0; l < n; ++l) y[l] = unary_value_of<U>(aux, x[l]);
}
template <BinaryOp O>
void binary_loop(const double* __restrict a, const double* __restrict b,
                 double* __restrict y, int64_t n) {
  for (int64_t l = 0; l < n; ++l) y[l] = binary_value_of<O>(a[l], b[l]);
}
template <UnaryOp U>
void unary_pb_loop(const double* x, const double* y, const double* t,
                   double* acc, int64_t n, uint32_t aux) {
  if constexpr (!unary_has_pullback(U)) return;
  for (int64_t l = 0; l < n; ++l) {
    if constexpr (unary_block_pb_lane_call(U)) {
      // The out-of-line call that the scalar path and the JIT make: inlined
      // here, the compiler may regroup the rule and flip a NaN's sign.
      acc[l] = jit_unary_pullback((uint32_t)U | (aux << 16), x[l], y[l], t[l],
                                  acc[l]);
    } else {
      unary_pullback_of<U>(aux, x[l], y[l], t[l], acc[l]);
    }
  }
}
template <BinaryOp O>
void binary_pb_loop(const double* a, const double* b, const double* y,
                    const double* t, double* da, double* db, int64_t n,
                    uint8_t law) {
  if constexpr (!binary_has_pullback(O)) return;
  for (int64_t l = 0; l < n; ++l) {
    if constexpr (binary_block_pb_lane_call(O)) {
      // The out-of-line call that the scalar path and the JIT make.
      double adj[2] = {da[l], db[l]};
      jit_binary_pullback((uint32_t)O, law, a[l], b[l], y[l], t[l], adj);
      da[l] = adj[0];
      db[l] = adj[1];
    } else {
      binary_pullback_of<O>(law, a[l], b[l], y[l], t[l], da[l], db[l]);
    }
  }
}

template <size_t... I>
constexpr std::array<UnaryLoop, sizeof...(I)> unary_loops(
    std::index_sequence<I...>) {
  return {&unary_loop<(UnaryOp)I>...};
}
template <size_t... I>
constexpr std::array<UnaryPbLoop, sizeof...(I)> unary_pb_loops(
    std::index_sequence<I...>) {
  return {&unary_pb_loop<(UnaryOp)I>...};
}
template <size_t... I>
constexpr std::array<BinaryLoop, sizeof...(I)> binary_loops(
    std::index_sequence<I...>) {
  return {&binary_loop<(BinaryOp)I>...};
}
template <size_t... I>
constexpr std::array<BinaryPbLoop, sizeof...(I)> binary_pb_loops(
    std::index_sequence<I...>) {
  return {&binary_pb_loop<(BinaryOp)I>...};
}
constexpr auto kUnaryLoops =
    unary_loops(std::make_index_sequence<(size_t)UnaryOp::Count_>{});
constexpr auto kUnaryPbLoops =
    unary_pb_loops(std::make_index_sequence<(size_t)UnaryOp::Count_>{});
constexpr auto kBinaryLoops =
    binary_loops(std::make_index_sequence<(size_t)BinaryOp::Count_>{});
constexpr auto kBinaryPbLoops =
    binary_pb_loops(std::make_index_sequence<(size_t)BinaryOp::Count_>{});
void log_mix_loop(const double* __restrict a, const double* __restrict b,
                  const double* __restrict c, double* __restrict y, int64_t n) {
  for (int64_t l = 0; l < n; ++l)
    y[l] = special_value(STANLI_JIT_SPECIAL_LOG_MIX, a[l], b[l], c[l]);
}
void log_mix_pb_loop(const double* a, const double* b, const double* c,
                     const double* y, const double* t, double* da, double* db,
                     double* dc, int64_t n) {
  for (int64_t l = 0; l < n; ++l) {
    double adj[3] = {da[l], db[l], dc[l]};
    special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, a[l], b[l], c[l], y[l], t[l],
                     adj);
    da[l] = adj[0];
    db[l] = adj[1];
    dc[l] = adj[2];
  }
}

}  // namespace blk

// Plans block loop `oi` into its slot of `cache`, the first time it runs.
[[gnu::noinline]] const CachedBlockPlan& plan_block_loop_into(
    const Module& m, const Function& fn, OpId oi, const Op& op,
    BlockPlanCache& cache) {
  if (cache.plans.size() <= oi.v) cache.plans.resize(m.num_ops());
  std::unique_ptr<CachedBlockPlan>& slot = cache.plans[oi.v];
  slot = std::make_unique<CachedBlockPlan>();
  CachedBlockPlan& cp = *slot;
  cp.checked = true;
  if (cache.consts_fn != &fn) {
    cache.consts = collect_fn_consts(m, fn);
    cache.consts_fn = &fn;
  }
  // Both bounds are Const ops at the top of the function's body.
  const auto& top = cache.consts.top_level;
  cp.const_bounds =
      top.count(m.in(op, 0).v) != 0 && top.count(m.in(op, 1).v) != 0;
  cp.eligible =
      plan_block_loop(m, fn, op.first_region, &cp.plan, &cache.consts);
  if (cp.eligible) {
    compile_block_prog(m, fn, op, cp.plan, cp.prog);
    cp.eligible = cp.prog.ok;
    // Masked active-If loops cannot use fuse_chunk/single_run_commit, so a
    // loop shorter than one full 64-lane tile runs faster as a plain scalar
    // loop in both VM and JIT.
    if (cp.eligible && cp.prog.has_if_mask && cp.const_bounds) {
      const auto ilo = cache.consts.vals.find(m.in(op, 0).v);
      const auto ihi = cache.consts.vals.find(m.in(op, 1).v);
      if (ilo != cache.consts.vals.end() && ihi != cache.consts.vals.end() &&
          std::isfinite(ilo->second) && std::isfinite(ihi->second) &&
          (int64_t)ihi->second - (int64_t)ilo->second + 1 < blk::kTile)
        cp.eligible = false;
    }
  }
  return cp;
}

const CachedBlockPlan& find_or_plan_block_loop(const Module& m,
                                               const Function& fn, OpId oi,
                                               const Op& op,
                                               BlockPlanCache& cache) {
  if (oi.v < cache.plans.size() && cache.plans[oi.v]) return *cache.plans[oi.v];
  return plan_block_loop_into(m, fn, oi, op, cache);
}

// Compiles the body of an eligible kForBlock loop into a blk::Prog. Leaves
// prog.ok false for an op that it does not know, and the loop then runs
// scalar.
void compile_block_prog(const Module& m, const Function& fn, const Op& loop,
                        const BlockLoopPlan& plan, blk::Prog& p) {
  using blk::Instr;
  using blk::K;
  p = blk::Prog{};
  // Maps, not vectors sized to the module: one function may hold thousands
  // of block loops.
  std::unordered_map<uint32_t, int32_t> tile_of;
  std::unordered_set<uint32_t> in_body;
  const auto tile = [&](ValueId v) -> int32_t {
    const auto it = tile_of.find(v.v);
    return it == tile_of.end() ? -1 : it->second;
  };
  int32_t nt = 0;
  for (uint32_t v : plan.body_vals) {
    tile_of[v] = nt++;
    in_body.insert(v);
  }
  const Region& body = m.region(loop, 0);
  p.iv = tile(body.args[0]);
  const int32_t cell0 = nt;
  nt += (int32_t)plan.cell_tiles.size();
  p.shadow0 = nt;
  nt += (int32_t)plan.shadow_writes.size();
  p.shadow_partial.assign(plan.shadow_writes.size(), 0);
  p.shadow_mask.assign(plan.shadow_writes.size(), blk::Prog::MaskRef{});
  p.sink = nt++;
  p.scratch = nt++;
  const auto get_if_slot = [&](int32_t cond_tile) -> int32_t {
    for (size_t i = 0; i < p.if_conds.size(); ++i)
      if (p.if_conds[i] == cond_tile) return (int32_t)i;
    p.if_conds.push_back(cond_tile);
    return (int32_t)p.if_conds.size() - 1;
  };
  blk::Prog::MaskRef cur_mask{};
  const auto operand = [&](ValueId v) -> int32_t {
    if (const int32_t t = tile(v); t >= 0) return t;
    tile_of[v.v] = nt;
    p.splats.push_back({v.v, nt});
    return nt++;
  };
  const auto local_cell = [&](ValueId v) -> int32_t {
    if (!(v.v < fn.val_to_adj_cell.size() && fn.val_to_adj_cell[v.v] != kNone))
      return -1;
    const int64_t off = fn.adj_cell_offset[fn.val_to_adj_cell[v.v]];
    const auto it =
        std::lower_bound(plan.cell_tiles.begin(), plan.cell_tiles.end(), off);
    if (it == plan.cell_tiles.end() || *it != off) return -1;
    return cell0 + (int32_t)(it - plan.cell_tiles.begin());
  };
  size_t sw = 0;
  bool ok = true;
  // A destination: the local cell's tile, or the next shadow write's.
  const auto dst = [&](ValueId v, bool partial) -> int32_t {
    const int32_t t = local_cell(v);
    if (t >= 0) return t;
    if (sw >= plan.shadow_writes.size()) {
      ok = false;
      return p.sink;
    }
    if (partial || cur_mask.slot >= 0) p.shadow_partial[sw] = 1;
    if (cur_mask.slot >= 0) p.shadow_mask[sw] = cur_mask;
    return p.shadow0 + (int32_t)sw++;
  };
  const auto callout_of = [](const BlockCalloutInfo* info) -> const void* {
    return stanli_jit_default_fns()[info->jit_fn_id];
  };

  // `pure`: an op of an If's value region, which never calls out.
  const auto emit_op = [&](OpId oi, bool pure, const auto& self) -> void {
    const Op x = m.op(oi);
    const auto in = [&](int k) { return m.in(x, k); };
    const auto out = [&](int k) { return tile(m.out(x, k)); };
    Instr I{};
    switch (x.kind) {
      case OpKind::Yield:
      case OpKind::TargetAdd:
        return;
      case OpKind::Const:
        p.consts.push_back({out(0), m.pool[x.aux]});
        return;
      case OpKind::Unary: {
        const ValueId xv = in(0);
        const auto u = (UnaryOp)x.sub;
        if (!in_body.count(xv.v) && cur_mask.slot < 0) {
          // The JIT calls once and splats too. Never hoist out of an active
          // If arm, since the op may reject when the arm is never taken.
          p.inv_unary.push_back({operand(xv), out(0), u, x.aux});
          return;
        }
        I.k = K::Unary;
        I.sub = x.sub;
        I.a = operand(xv);
        I.y = out(0);
        I.aux = x.aux;
        I.lane = reinterpret_cast<void (*)()>(blk::kUnaryLoops[(size_t)u]);
        if (!pure) {
          if (u == UnaryOp::Table && (x.aux == OP_PHI || x.aux == OP_INV_PHI)) {
            Instr chk{};
            chk.k = K::RejectNonFinite;
            chk.a = I.a;
            chk.flag = x.aux == OP_PHI ? 0 : 2;
            p.code.push_back(chk);
          }
          if (const auto* info =
                  find_block_callout(OpKind::Unary, x.sub, x.aux);
              info && (!info->for_block_req_aux0 || x.aux == 0))
            I.callout = callout_of(info);
        }
        break;
      }
      case OpKind::Binary:
        I.k = K::Binary;
        I.sub = x.sub;
        I.a = operand(in(0));
        I.b = operand(in(1));
        I.y = out(0);
        I.lane = reinterpret_cast<void (*)()>(blk::kBinaryLoops[x.sub]);
        if (!pure)
          if (const auto* info = find_block_callout(OpKind::Binary, x.sub))
            I.callout = callout_of(info);
        break;
      case OpKind::Ternary:
        if ((TernaryOp)x.sub == TernaryOp::LogMix) {
          if (!pure) {
            Instr chk_th{};
            chk_th.k = K::RejectNonFinite;
            chk_th.a = operand(in(0));
            chk_th.flag = 2;  // theta outside [0, 1] or NaN replays scalar
            p.code.push_back(chk_th);
            for (int k = 1; k <= 2; ++k) {
              Instr chk{};
              chk.k = K::RejectNonFinite;
              chk.a = operand(in(k));
              chk.flag = 0;  // NaN log-density replays scalar
              p.code.push_back(chk);
            }
          }
          I.k = K::LogMix;
          I.a = operand(in(0));
          I.b = operand(in(1));
          I.c = operand(in(2));
          I.y = out(0);
          I.lane = reinterpret_cast<void (*)()>(&blk::log_mix_loop);
          if (!pure)
            if (const auto* info = find_block_callout(OpKind::Ternary, x.sub))
              I.callout = callout_of(info);
          break;
        }
        I.k = K::Fma;
        I.a = operand(in(0));
        I.b = operand(in(1));
        I.c = operand(in(2));
        I.y = out(0);
        I.flag = (x.aux & kFmaContracted)
                     ? (uint8_t)(((x.aux & kFmaNegProduct) ? 1 : 0) |
                                 ((x.aux & kFmaNegAddend) ? 2 : 0))
                     : (uint8_t)4;  // explicit fma: one rounding

        break;
      case OpKind::Cmp:
        I.k = K::Cmp;
        I.a = operand(in(0));
        I.b = operand(in(1));
        I.y = out(0);
        I.flag = (uint8_t)x.sub;
        break;
      case OpKind::Select:
        I.k = K::Select;
        I.c = operand(in(0));
        I.a = operand(in(1));
        I.b = operand(in(2));
        I.y = out(0);
        break;
      case OpKind::Cast: {
        const auto cop = (CastOp)x.sub;
        I.k = cop == CastOp::ToF64          ? K::Copy
              : pure || cop == CastOp::ToI1 ? K::Bool
                                            : K::CastI32;
        I.a = operand(in(0));
        I.y = out(0);
        break;
      }
      case OpKind::Extract:
        if (pure) {
          ok = false;
          return;
        }
        I.k = K::Extract;
        I.v = in(0).v;
        I.a = operand(in(1));
        I.y = out(0);
        // An index that is the induction variable plus a constant reads
        // consecutive elements.
        for (const auto& af : plan.affine_iv)
          if (af.val == in(1).v && !af.wrapped) I.flag = 1;
        break;
      case OpKind::CheckIndex:
        if (pure) {
          ok = false;
          return;
        }
        I.k = K::CheckIndex;
        I.a = operand(in(0));
        I.aux = x.aux;
        I.y = out(0);
        break;
      case OpKind::If: {
        if (pure) {
          ok = false;
          return;
        }
        const int32_t cond = operand(in(0));
        if (x.n_out == 0) {
          bool is_rej = false;
          bool reject_on_true = true;
          for (const auto& ri : plan.reject_ifs)
            if (ri.op_idx == oi.v) {
              is_rej = true;
              reject_on_true = ri.reject_on_true;
              break;
            }
          if (is_rej) {
            I.k = K::Reject;
            I.a = cond;
            I.flag = reject_on_true ? 1 : 0;
            break;
          }
          // Non-nested active If: emit IfBegin/IfEnd per non-empty arm.
          const int32_t slot = get_if_slot(cond);
          const blk::Prog::MaskRef saved = cur_mask;
          for (int r = 0; r < 2; ++r) {
            const auto& rops = m.regions[x.first_region + r].ops;
            if (rops.empty()) continue;
            Instr beg{};
            beg.k = K::IfBegin;
            beg.a = cond;
            beg.flag = (uint8_t)r;  // 0: then (cond != 0), 1: else (cond == 0)
            beg.d = slot;
            const size_t beg_idx = p.code.size();
            p.code.push_back(beg);
            cur_mask = {slot, (uint8_t)(r == 0 ? 1 : 0)};
            for (OpId roi : rops) self(roi, false, self);
            cur_mask = saved;
            Instr end{};
            end.k = K::IfEnd;
            end.d = slot;
            p.code.push_back(end);
            p.code[beg_idx].y = (int32_t)p.code.size();
          }
          return;
        }
        OpId yield[2];
        for (int r = 0; r < 2; ++r) {
          for (OpId roi : m.regions[x.first_region + r].ops) {
            if (m.op(roi).kind == OpKind::Yield) {
              yield[r] = roi;
              break;
            }
            self(roi, true, self);
          }
        }
        if (!yield[0].valid() || !yield[1].valid()) {
          ok = false;
          return;
        }
        const Op yt = m.op(yield[0]), ye = m.op(yield[1]);
        for (int k = 0; k < x.n_out; ++k) {
          Instr S{};
          S.k = K::Select;
          S.c = cond;
          S.a = operand(m.in(yt, k));
          S.b = operand(m.in(ye, k));
          S.y = out(k);
          p.code.push_back(S);
        }
        return;
      }
      case OpKind::AdjZero:
        if (x.law & kAdjZeroRange) {
          ok = false;
          return;
        }
        I.k = K::AdjZero;
        I.da = local_cell(in(0));
        if (I.da < 0) ok = false;
        break;
      case OpKind::AdjRead:
        I.k = K::Copy;
        I.a = local_cell(in(0));
        I.y = out(0);
        if (I.a < 0) ok = false;
        break;
      case OpKind::AdjAccum: {
        const auto mode = (AdjMode)x.sub;
        switch (mode) {
          case AdjMode::Whole:
            I.k = K::AccAdd;
            I.a = operand(in(1));
            I.da = dst(in(0), false);
            break;
          case AdjMode::Assign:
            // A shadow written by Assign is never committed (its mask
            // stays 0), as before.
            I.k = K::Copy;
            I.a = operand(in(1));
            I.y = dst(in(0), true);
            break;
          case AdjMode::Lp:
            I.k = K::AccLp;
            I.da = dst(in(0), false);
            break;
          case AdjMode::SelectRoute:
            I.k = K::AccSelect;
            I.c = operand(in(1));
            I.a = operand(in(2));
            I.flag = x.aux != 0 ? 1 : 0;
            I.da = dst(in(0), true);
            I.d = I.da >= p.shadow0 && I.da < p.shadow0 + (int32_t)sw
                      ? I.da - p.shadow0
                      : -1;
            break;
          case AdjMode::Index:
            I.k = K::AccIndex;
            I.v = in(0).v;
            I.a = operand(in(1));
            I.b = operand(in(2));
            for (const auto& af : plan.affine_iv)
              if (af.val == in(2).v && !af.wrapped) I.flag = 1;
            p.has_index = true;
            break;
          case AdjMode::UnaryRule: {
            const auto u = (UnaryOp)(x.aux & 0xFFFFu);
            I.k = K::AccUnary;
            I.sub = (uint16_t)u;
            I.a = operand(in(1));
            I.b = operand(in(2));
            I.c = operand(in(3));
            I.aux = x.aux >> 16;
            I.da = dst(in(0), false);
            I.lane =
                reinterpret_cast<void (*)()>(blk::kUnaryPbLoops[(size_t)u]);
            if (const auto* info =
                    find_block_callout(OpKind::Unary, (uint16_t)u, I.aux);
                info && info->adj_slope_fn_id >= 0)
              I.callout = stanli_jit_default_fns()[info->adj_slope_fn_id];
            break;
          }
          case AdjMode::BinaryRule: {
            I.k = K::AccBinary;
            I.sub = (uint16_t)(x.aux & 0xFFFFu);  // the BinaryOp
            I.a = operand(in(2));
            I.b = operand(in(3));
            I.c = operand(in(4));
            I.d = operand(in(5));
            I.law = x.law;
            I.da = ((x.aux >> 16) & 1u) ? dst(in(0), false) : p.sink;
            I.db = ((x.aux >> 17) & 1u) ? dst(in(1), false) : p.sink;
            I.lane = reinterpret_cast<void (*)()>(
                blk::kBinaryPbLoops[x.aux & 0xFFFFu]);
            break;
          }
          case AdjMode::TernaryRule:
            if ((TernaryOp)(x.aux & 0xFFFFu) == TernaryOp::LogMix) {
              I.k = K::AccLogMix;
              I.a = operand(in(3));
              I.b = operand(in(4));
              I.c = operand(in(5));
              I.d = operand(in(6));
              // Seed tile index stored in I.y (unused on AccLogMix).
              I.y = operand(in(7));
              I.da = ((x.aux >> 16) & 1u) ? dst(in(0), false) : p.sink;
              I.db = ((x.aux >> 17) & 1u) ? dst(in(1), false) : p.sink;
              I.dc = ((x.aux >> 18) & 1u) ? dst(in(2), false) : p.sink;
              I.lane = reinterpret_cast<void (*)()>(&blk::log_mix_pb_loop);
              break;
            }
            I.k = K::AccTernary;
            I.a = operand(in(3));
            I.b = operand(in(4));
            I.c = operand(in(7));
            I.da = ((x.aux >> 16) & 1u) ? dst(in(0), false) : p.sink;
            I.db = ((x.aux >> 17) & 1u) ? dst(in(1), false) : p.sink;
            I.dc = ((x.aux >> 18) & 1u) ? dst(in(2), false) : p.sink;
            I.flag = (uint8_t)(((x.aux & kRuleNegProduct) ? 1 : 0) |
                               ((x.aux & kRuleNegAddend) ? 2 : 0));
            break;
          default:
            ok = false;
            return;
        }
        break;
      }
      default:
        ok = false;
        return;
    }
    p.code.push_back(I);
  };
  size_t next_skip = 0;
  for (OpId oi : body.ops) {
    const size_t first = p.code.size();
    emit_op(oi, false, emit_op);
    if (!ok) return;
    // The op's arm guards (plan.arm_skips is in body order).
    uint16_t guards = 0;
    for (; next_skip < plan.arm_skips.size() &&
           plan.arm_skips[next_skip].op_idx == oi.v;
         ++next_skip) {
      // A skip that these instructions cannot honour is dropped: the op
      // then always runs.
      const auto& sk = plan.arm_skips[next_skip];
      if (sk.guard >= 16 || (sk.fill_mask && p.code.size() != first + 1))
        continue;
      guards |= (uint16_t)(1u << sk.guard);
      if (!sk.fill_mask) continue;
      const Instr& W = p.code.back();
      const int32_t dsts[3] = {W.da, W.db, W.dc};
      for (int k = 0; k < 3; ++k)
        if ((sk.fill_mask >> k) & 1u)
          p.fills.push_back({dsts[k], sk.guard, sk.fill[k]});
    }
    for (size_t i = first; i < p.code.size(); ++i) p.code[i].guards = guards;
  }
  if (next_skip != plan.arm_skips.size()) return;
  for (const auto& g : plan.arm_guards)
    p.guards.push_back({operand(ValueId{g.cond})});
  for (size_t g = 0; g < p.guards.size(); ++g)
    for (size_t h = 0; h < p.guards.size(); ++h)
      if (p.guards[h].cond == p.guards[g].cond) {
        p.guards[g].same |= 1u << h;
        if (plan.arm_guards[h].when_true) p.guards[g].same_true |= 1u << h;
      }
  if (sw != plan.shadow_writes.size()) return;
  for (const auto& ta : plan.target_adds) {
    p.target_tiles.push_back(operand(ValueId{ta.val}));
    if (ta.mask_cond != kNone) {
      const int32_t slot = get_if_slot(operand(ValueId{ta.mask_cond}));
      p.target_masks.push_back(
          {slot, ta.mask_when_true ? (uint8_t)1 : (uint8_t)0});
    } else {
      p.target_masks.push_back({-1, 0});
    }
  }
  p.ntiles = nt;

  // Schedule within the loop (the values do not change): a read of a local
  // cell that holds 0 or 0 + lp_adj becomes a loop constant, an op whose
  // operands are all loop constants runs once per loop (ops that call out
  // stay, since a full block and a partial block may give different bits),
  // and a local cell that nothing reads loses its writes.
  std::vector<uint8_t> inv((size_t)nt, 0);
  for (const auto& s : p.splats) inv[s.tile] = 1;
  for (const auto& c : p.consts) inv[c.tile] = 1;
  for (const auto& u : p.inv_unary) inv[u.tile] = 1;
  const int32_t cell_end = cell0 + (int32_t)plan.cell_tiles.size();
  const auto is_cell = [&](int32_t t) { return t >= cell0 && t < cell_end; };
  enum : uint8_t { kUnknown, kZero, kLp };
  std::vector<uint8_t> state(plan.cell_tiles.size(), kUnknown);
  const auto kill = [&](int32_t t) {
    if (is_cell(t)) state[t - cell0] = kUnknown;
  };
  std::vector<Instr> kept;
  int if_depth = 0;
  for (const Instr& I : p.code) {
    if (I.k == K::IfBegin) {
      ++if_depth;
      std::fill(state.begin(), state.end(), kUnknown);
      kept.push_back(I);
      continue;
    }
    if (I.k == K::IfEnd) {
      if (if_depth > 0) --if_depth;
      std::fill(state.begin(), state.end(), kUnknown);
      kept.push_back(I);
      continue;
    }
    switch (I.k) {
      case K::AdjZero:
        kept.push_back(I);
        if (if_depth == 0) state[I.da - cell0] = kZero;
        continue;
      case K::AccLp:
        kept.push_back(I);
        if (if_depth == 0 && is_cell(I.da))
          state[I.da - cell0] = state[I.da - cell0] == kZero ? kLp : kUnknown;
        continue;
      case K::Copy:
        if (if_depth == 0 && is_cell(I.a) && state[I.a - cell0] != kUnknown) {
          if (state[I.a - cell0] == kZero)
            p.consts.push_back({I.y, 0.0});
          else
            p.lp_tiles.push_back(I.y);
          inv[I.y] = 1;
          continue;
        }
        break;
      default:
        break;
    }
    const bool pure_lane = (I.k == K::Unary || I.k == K::Binary)
                               ? I.callout == nullptr
                               : I.k == K::Fma || I.k == K::Cmp ||
                                     I.k == K::Select || I.k == K::Bool ||
                                     I.k == K::Copy;
    if (pure_lane && if_depth == 0 && I.y >= 0 && I.y < cell0 &&
        !is_cell(I.a) && (I.a < 0 || inv[I.a]) && (I.b < 0 || inv[I.b]) &&
        (I.c < 0 || inv[I.c])) {
      p.hoisted.push_back(I);
      inv[I.y] = 1;
      continue;
    }
    kill(I.y);
    kill(I.da);
    kill(I.db);
    kill(I.dc);
    kept.push_back(I);
  }
  // Local cells that no op reads.
  std::vector<uint8_t> read(plan.cell_tiles.size(), 0);
  for (const Instr& I : kept)
    if (I.k == K::Copy && is_cell(I.a)) read[I.a - cell0] = 1;
  const auto dead = [&](int32_t t) { return is_cell(t) && !read[t - cell0]; };
  p.code.clear();
  for (Instr I : kept) {
    if ((I.k == K::AdjZero || I.k == K::AccLp || I.k == K::AccAdd ||
         I.k == K::AccSelect) &&
        dead(I.da))
      continue;
    if (I.k == K::Copy && dead(I.y)) continue;
    if (I.k == K::AccUnary || I.k == K::AccBinary || I.k == K::AccTernary ||
        I.k == K::AccLogMix) {
      if (dead(I.da)) I.da = p.sink;
      if (dead(I.db)) I.db = p.sink;
      if (dead(I.dc)) I.dc = p.sink;
      if (I.da == p.sink && (I.k == K::AccUnary || I.db == p.sink) &&
          ((I.k != K::AccTernary && I.k != K::AccLogMix) || I.dc == p.sink))
        continue;
    }
    if (I.k == K::AccTernary)
      I.flag |= (uint8_t)((I.da != p.sink ? 4 : 0) | (I.db != p.sink ? 8 : 0) |
                          (I.dc != p.sink ? 16 : 0));
    p.code.push_back(I);
  }
  // Values that only a reject's message reads (the If's region, which a
  // tile never runs: a failing lane replays the trips scalar) are dead here.
  // Ops that may fail stay.
  {
    std::vector<uint8_t> live((size_t)nt, 0);
    for (int32_t t : p.target_tiles) live[t] = 1;
    std::vector<uint8_t> keep(p.code.size(), 1);
    for (size_t i = p.code.size(); i-- > 0;) {
      const Instr& I = p.code[i];
      const bool pure = I.k == K::Unary || I.k == K::Binary || I.k == K::Fma ||
                        I.k == K::LogMix || I.k == K::Cmp || I.k == K::Select ||
                        I.k == K::Bool || (I.k == K::Copy && I.y < cell0);
      if (pure && !live[I.y]) {
        keep[i] = 0;
        continue;
      }
      if (I.k == K::IfBegin) {
        if (I.a >= 0) live[I.a] = 1;
        continue;
      }
      if (I.k == K::IfEnd) continue;
      for (int32_t t : {I.a, I.b, I.c, I.d})
        if (t >= 0) live[t] = 1;
      if (I.k == K::AccLogMix && I.y >= 0) live[I.y] = 1;
    }
    std::vector<Instr> code;
    for (size_t i = 0; i < p.code.size(); ++i)
      if (keep[i]) code.push_back(p.code[i]);
    p.code.swap(code);
  }
  // The finiteness check lowers to Or(Eq(fabs(x), +inf), Ne(x, x)) feeding a
  // reject; it fails exactly when !isfinite(x), which one pass over x tests.
  // The four ops go when nothing else reads what they write.
  {
    std::vector<int32_t> uses((size_t)nt, 0);
    for (const Instr& I : p.code) {
      if (I.k == K::IfBegin) {
        if (I.a >= 0) ++uses[I.a];
        continue;
      }
      if (I.k == K::IfEnd) continue;
      for (int32_t t : {I.a, I.b, I.c, I.d})
        if (t >= 0) ++uses[t];
      if (I.k == K::AccLogMix && I.y >= 0) ++uses[I.y];
    }
    for (int32_t t : p.target_tiles) ++uses[t];
    const auto def_of = [&](size_t before, int32_t t) -> int64_t {
      for (size_t j = before; j-- > 0;)
        if (p.code[j].k != K::AccLogMix && p.code[j].k != K::IfBegin &&
            p.code[j].k != K::IfEnd && p.code[j].y == t)
          return (int64_t)j;
      return -1;
    };
    const auto is_inf_const = [&](int32_t t) {
      constexpr double inf = std::numeric_limits<double>::infinity();
      for (const auto& c : p.consts)
        if (c.tile == t) return c.c == inf;
      for (const auto& sp : p.splats) {
        if (sp.tile != t) continue;
        for (OpId coi : m.region(fn.body).ops) {
          const Op def = m.op(coi);
          if (def.n_out == 1 && m.out(def, 0).v == sp.v)
            return def.kind == OpKind::Const && m.pool[def.aux] == inf;
        }
      }
      return false;
    };
    std::vector<uint8_t> drop(p.code.size(), 0);
    for (size_t i = 0; i < p.code.size(); ++i) {
      Instr& R = p.code[i];
      if (R.k != K::Reject || R.flag != 1 || uses[R.a] != 1) continue;
      const int64_t io = def_of(i, R.a);
      if (io >= 0 && p.code[io].k == K::Cmp &&
          p.code[io].flag == (uint8_t)CmpOp::Ne &&
          p.code[io].a == p.code[io].b) {
        // Ne(x, x) alone: fail on NaN only.
        drop[io] = 1;
        uses[p.code[io].a] -= 1;
        R.k = K::RejectNonFinite;
        R.a = p.code[io].a;
        R.flag = 0;
        continue;
      }
      if (io < 0 || p.code[io].k != K::Binary ||
          p.code[io].sub != (uint16_t)BinaryOp::Or || p.code[io].callout)
        continue;
      int64_t ie = def_of(io, p.code[io].a), in = def_of(io, p.code[io].b);
      const auto is_ne_self = [&](int64_t j) {
        return j >= 0 && p.code[j].k == K::Cmp &&
               p.code[j].flag == (uint8_t)CmpOp::Ne &&
               p.code[j].a == p.code[j].b;
      };
      if (is_ne_self(ie)) std::swap(ie, in);
      if (!is_ne_self(in) || ie < 0) continue;
      const Instr& E = p.code[ie];
      if (E.k != K::Cmp ||
          !(E.flag == (uint8_t)CmpOp::Eq || E.flag == (uint8_t)CmpOp::Ge) ||
          !is_inf_const(E.b))
        continue;
      const int64_t ia = def_of(ie, E.a);
      if (ia < 0 || p.code[ia].k != K::Unary ||
          p.code[ia].sub != (uint16_t)UnaryOp::Fabs || p.code[ia].callout ||
          p.code[ia].a != p.code[in].a)
        continue;
      const int32_t x = p.code[in].a;
      if (uses[p.code[io].a] != 1 || uses[p.code[io].b] != 1 || uses[E.a] != 1)
        continue;
      drop[io] = drop[ie] = drop[in] = drop[ia] = 1;
      uses[x] -= 2;
      R.k = K::RejectNonFinite;
      R.a = x;
      R.flag = 1;
    }
    std::vector<Instr> code;
    for (size_t i = 0; i < p.code.size(); ++i)
      if (!drop[i]) code.push_back(p.code[i]);
    p.code.swap(code);
  }
  // A read of a tile that nothing writes later in the block (CheckIndex, and
  // Copy into a value) may alias it instead of copying.
  for (size_t i = 0; i < p.code.size(); ++i) {
    Instr& I = p.code[i];
    if (!((I.k == K::Copy && I.y < cell0) || I.k == K::CheckIndex)) continue;
    bool written = false;
    for (size_t j = i + 1; j < p.code.size() && !written; ++j) {
      const Instr& J = p.code[j];
      written = (J.k != K::IfBegin && J.k != K::IfEnd && J.k != K::AccLogMix &&
                 J.y == I.a) ||
                J.da == I.a || J.db == I.a || J.dc == I.a;
    }
    if (!written) I.flag = 1;
  }
  // Arithmetic with a loop-constant operand reads it as a scalar. A shadow
  // tile is written by one op per block; when that op adds onto the -0.0 it
  // starts from, it assigns instead (-0.0 + x is x).
  const auto is_shadow = [&](int32_t t) {
    return t >= p.shadow0 && t < p.shadow0 + (int32_t)plan.shadow_writes.size();
  };
  p.shadow_fill.assign(plan.shadow_writes.size(), 0);
  for (Instr& I : p.code) {
    if (I.k == K::Binary && I.callout == nullptr &&
        (I.sub == (uint16_t)BinaryOp::Add || I.sub == (uint16_t)BinaryOp::Sub ||
         I.sub == (uint16_t)BinaryOp::Mul ||
         I.sub == (uint16_t)BinaryOp::Div)) {
      if (inv[I.b]) {
        I.k = K::BinVS;
      } else if (inv[I.a]) {
        I.k = K::BinSV;
      }
    }
    const bool assigns = I.k == K::AccAdd || I.k == K::AccLp ||
                         I.k == K::AccTernary || I.k == K::AccSelect;
    const int32_t dsts[3] = {I.da, I.db, I.dc};
    for (int k = 0; k < 3; ++k) {
      if (!is_shadow(dsts[k])) continue;
      if (assigns)
        I.asg |= (uint8_t)(1u << k);
      else
        p.shadow_fill[dsts[k] - p.shadow0] = 1;
    }
  }
  // A guard is usable only where its condition's tile has been written.
  {
    std::vector<uint8_t> written(inv.begin(), inv.end());
    uint32_t off = 0;
    for (const Instr& I : p.code) {
      for (uint32_t g = 0; g < p.guards.size(); ++g)
        if (((I.guards >> g) & 1u) && !written[p.guards[g].cond])
          off |= 1u << g;
      if (I.k != K::AccLogMix && I.k != K::IfBegin && I.k != K::IfEnd &&
          I.y >= 0)
        written[I.y] = 1;
    }
    for (Instr& I : p.code) I.guards &= (uint16_t)~off;
  }
  // Recompute IfBegin skip targets after instruction removal passes.
  {
    std::vector<size_t> if_stack;
    for (size_t i = 0; i < p.code.size(); ++i) {
      if (p.code[i].k == K::IfBegin) {
        if_stack.push_back(i);
      } else if (p.code[i].k == K::IfEnd) {
        if (!if_stack.empty()) {
          p.code[if_stack.back()].y = (int32_t)(i + 1);
          if_stack.pop_back();
        }
      }
    }
    p.has_if_mask = !p.if_conds.empty();
  }
  p.ok = true;
}

namespace {

std::atomic<uint64_t> g_block_runs{0};

struct VmLoopFrame {
  int64_t cur;
  int64_t end;
  int64_t trip;
};

// Per-runner scratch for exec_block_plan_for (owned by VmScratch rather than
// thread_local: MinGW-w64 static-posix DLLs crash in __cxa_thread_atexit when
// a worker thread with a non-trivial thread_local destructor exits).
struct BlockScratch {
  std::unique_ptr<double[]> raw;
  double* bank = nullptr;
  size_t cap = 0;
  std::vector<uint8_t> smask;
  struct DeferredIdx {
    double* dst;
    int64_t len;    // of the array at dst
    int64_t first;  // the first index of consecutive ones, or -1
    const double* val;
    const double* idx;
  };
  std::vector<DeferredIdx> deferred;
  struct TentCell {
    double* cell;
    double* comp;
    double s;
    double e;
  };
  std::vector<TentCell> tent_cells;
  struct ShadowRt {
    double* cell;
    double* comp;
    uint32_t tent;
  };
  std::vector<ShadowRt> shadows;
  std::vector<double*> ptr;
  std::vector<uint64_t> if_masks;
  std::vector<uint8_t> if_mask_ready;
};

struct ChunkSite {
  uint32_t oi;
  bool compensated;
  double lanes[64];
};
struct ChunkTerm {
  double v;
  bool compensated;
};
struct ChunkCapture {
  std::vector<ChunkSite> sites;
  std::vector<ChunkTerm> log;
  int64_t lane = 0;

  void record(uint32_t oi, bool comp, double v) {
    ChunkSite* dst = nullptr;
    for (ChunkSite& s : sites) {
      if (s.oi == oi) {
        dst = &s;
        break;
      }
    }
    if (!dst) {
      sites.push_back(ChunkSite{oi, comp, {}});
      dst = &sites.back();
    }
    dst->lanes[lane] += v;
    log.push_back(ChunkTerm{v, comp});
  }
};

struct VmScratch {
  std::vector<VmLoopFrame> loop_overflow;
  std::vector<double> par_buf;
  BlockScratch block;
  // The lanes of the kForChunkReduce loop that vm_run_chunk_for runs, which
  // VmOp::TargetAddCapture records into while `capture` points at it.
  ChunkCapture chunk;
  ChunkCapture* capture = nullptr;
};

int32_t vm_run_block_for(const Module& m, uint32_t fn_idx, IrFrame& f,
                         Skips skips, VmScratch& sc, OpId oi, int64_t lo,
                         int64_t trip, BlockPlanCache* block_plans);

// The ops that the bytecode VM has no instruction for, which it runs one at
// a time through VmOp::FallbackOp (and interpret_op's kernel calls): kernel
// calls with run-time lengths or a compensated fold, messages, ScatterAdd,
// Concat, DotRun, multi-index Extract, Insert, AdjZero and AdjRead, vector
// casts and LogMix, and the AdjAccum modes of exec_adj_accum.
struct ColdCtx {
  const Module& m_;
  const Function& fn_;
  IrFrame& f_;
  Skips skips_;

  double* V(ValueId v) const { return f_.vals + m_.val_offset[v.v]; }
  int64_t L(ValueId v) const { return m_.types[v.v].size(); }
  double* K(ValueId v) const {
    if (v.v < skips_.n_source && skips_.source[v.v] >= 0) {
      const Op op = m_.op(OpId{(uint32_t)skips_.source[v.v]});
      const double* pool =
          f_.pool ? f_.pool : (m_.pool.empty() ? nullptr : m_.pool.data());
      const double* base = op.kind == OpKind::Const ? pool : f_.data;
      if (base) return const_cast<double*>(base + op.aux);
    }
    return V(v);
  }
  ValueId in(const Op& op, int k) const { return m_.in(op, k); }
  ValueId out(const Op& op, int k = 0) const { return m_.out(op, k); }
  bool has_cell(ValueId v) const {
    return v.v < fn_.val_to_adj_cell.size() &&
           fn_.val_to_adj_cell[v.v] != kNone;
  }
  double* C(ValueId v) const {
    if (!has_cell(v))
      throw std::logic_error("StanLIR: adjoint of a value without a cell");
    return f_.adj + fn_.adj_cell_offset[fn_.val_to_adj_cell[v.v]];
  }
  double* comp_of(ValueId v) const {
    if (fn_.comp_cell.empty() || v.v >= fn_.val_to_adj_cell.size())
      return nullptr;
    const uint32_t cell = fn_.val_to_adj_cell[v.v];
    if (cell == kNone || cell >= fn_.comp_cell.size()) return nullptr;
    const uint32_t comp = fn_.comp_cell[cell];
    return comp == kNone ? nullptr : f_.adj + fn_.adj_cell_offset[comp];
  }
  int64_t flat_index(const Op& op, int first, int count, const Type& t) const {
    const int64_t size = t.size();
    if (count == 1 && t.rank != 1 && L(in(op, first)) == 1)
      return checked_index(V(in(op, first))[0], size);
    if (count != t.rank)
      throw std::logic_error("StanLIR: index count does not match rank");
    int64_t flat = 0, stride = 1;
    for (int j = 0; j < count; ++j) {
      const int d = j;
      const int64_t i =
          checked_index(V(in(op, first + d))[0], t.dims[(size_t)d]);
      flat += i * stride;
      stride *= t.dims[(size_t)d];
    }
    return flat;
  }
  std::string message(const Op& op) const {
    std::vector<const double*> values((size_t)op.n_in);
    std::vector<int64_t> lens((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      values[(size_t)k] = V(in(op, k));
      lens[(size_t)k] = L(in(op, k));
    }
    return op_message(m_, op.aux, (size_t)op.n_in, values.data(), lens.data());
  }
  void exec_insert(const Op& op) const {
    const ValueId x = in(op, 0), v = in(op, op.n_in - 1), y = out(op);
    const int n_idx = op.n_in - 2;
    const int64_t size = L(x), lv = L(v);
    if (op.law & kInsertRun) {
      const int64_t start = checked_index(V(in(op, 1))[0], size);
      if (lv > size - start) checked_index((double)size, size);
      if (op.law & kInsertSaveOld) f_.tape.push_f64(V(x) + start, lv);
      if (V(y) != V(x)) std::memcpy(V(y), V(x), (size_t)size * sizeof(double));
      std::memmove(V(y) + start, V(v), (size_t)lv * sizeof(double));
      return;
    }
    const bool multi = n_idx == 1 && m_.type(in(op, 1)).rank >= 1;
    if (multi) {
      const ValueId idx = in(op, 1);
      const int64_t n = L(idx);
      if (lv != n && lv != 1)
        throw std::invalid_argument("StanLIR: assignment size mismatch");
      std::vector<int64_t> at((size_t)n);
      for (int64_t k = 0; k < n; ++k)
        at[(size_t)k] = checked_index(V(idx)[k], size);
      if (op.law & kInsertSaveOld) {
        f_.tape.reserve_f64(f_.tape.f64_top + n);
        for (int64_t k = 0; k < n; ++k)
          f_.tape.f64[f_.tape.f64_top + k] = V(x)[at[(size_t)k]];
        f_.tape.f64_top += n;
      }
      if (V(y) != V(x)) std::memcpy(V(y), V(x), (size_t)size * sizeof(double));
      for (int64_t k = 0; k < n; ++k)
        V(y)[at[(size_t)k]] = V(v)[lv == 1 ? 0 : k];
    } else {
      const int64_t at = flat_index(op, 1, n_idx, m_.type(x));
      if (op.law & kInsertSaveOld) f_.tape.push_f64(V(x) + at, 1);
      if (!(op.law & kInsertSkipBase) && V(y) != V(x))
        std::memcpy(V(y), V(x), (size_t)size * sizeof(double));
      V(y)[at] = V(v)[0];
    }
  }

  void exec_density_backward(const Op& op) const {
    const KernelSite& site = m_.sites[op.aux];
    const int n = op.law;
    const DensityMode mode = DensityMode::of(site.variant);
    const ValueId out0 = in(op, 2 * n);
    density_bwd_apply(f_.tape, site.scratch_len,
                      (KernelCall)op.sub == KernelCall::DensityBackwardRead,
                      (op.flags & kAdjOverwrite) != 0,
                      has_cell(out0) ? C(out0) : nullptr, [&](auto&& apply) {
                        int64_t off = 0;
                        for (int k = 0; k < n; ++k) {
                          const ValueId orig = in(op, k);
                          const int64_t lk = L(in(op, n + k));
                          if (mode.is_active(k) &&
                              ((site.adjoint_mask >> k) & 1u) && has_cell(orig))
                            apply(C(orig), off, lk);
                          off += lk;
                        }
                      });
  }

  // The views of the call's context: its inputs and outputs, and for a
  // backward call the adjoints and the output's seed.
  void bind_kernel_views(const Op& op, const KernelSite& site, KernelCtx& ctx,
                         bool backward) const {
    if (!backward) {
      const int n = op.n_in;
      if (n > 6) throw std::logic_error("StanLIR: a kernel takes at most 6");
      for (int k = 0; k < n; ++k) ctx.in[k] = Desc{K(in(op, k)), L(in(op, k))};
      ctx.n_in = n;
      ctx.out = Desc{V(out(op, 0)), L(out(op, 0))};
      ctx.out2 =
          op.n_out > 1 ? Desc{V(out(op, 1)), L(out(op, 1))} : Desc{nullptr, 0};
      ctx.out_adj = 0.0;
      ctx.out_adj_vec = Desc{nullptr, 0};
      ctx.out2_adj = 0.0;
      return;
    }
    const int n = op.law;
    const int k_out = (op.n_in - 2 * n) / 2;
    for (int k = 0; k < n; ++k) {
      const ValueId orig = in(op, k), val = in(op, n + k);
      ctx.in[k] = Desc{K(val), L(val)};
      const bool receives = has_cell(orig) && ((site.adjoint_mask >> k) & 1u);
      ctx.in_adj[k] = Desc{receives ? C(orig) : nullptr, L(orig)};
    }
    ctx.n_in = n;
    const ValueId out0 = in(op, 2 * n), val0 = in(op, 2 * n + k_out);
    ctx.out = Desc{V(val0), L(val0)};
    if (has_cell(out0)) {
      ctx.out_adj_vec = Desc{C(out0), L(out0)};
      ctx.out_adj = L(out0) > 0 ? C(out0)[0] : 0.0;
    } else {
      ctx.out_adj_vec = Desc{nullptr, L(out0)};
      ctx.out_adj = 0.0;
    }
    if (k_out > 1) {
      const ValueId out1 = in(op, 2 * n + 1), val1 = in(op, 2 * n + k_out + 1);
      ctx.out2 = Desc{V(val1), L(val1)};
      ctx.out2_adj = has_cell(out1) && L(out1) > 0 ? C(out1)[0] : 0.0;
    } else {
      ctx.out2 = Desc{nullptr, 0};
      ctx.out2_adj = 0.0;
    }
  }

  uint8_t unit_seed(const Op& op, const KernelSite& site) const {
    return (uint8_t)((site.unit_seed ? kCtxUnitSeed : 0) |
                     ((op.flags & kAdjOverwrite) ? kCtxAdjOverwrite : 0));
  }

  int32_t exec_kernel_cold(const Op& op) const {
    if (op.kind == OpKind::CallKernel &&
        op.sub >= (uint16_t)KernelCall::DensityBackwardPop) {
      exec_density_backward(op);
      return 0;
    }
    const KernelSite& site = m_.sites[op.aux];
    const KernelCall call = (KernelCall)op.sub;
    bool pushed_state = false;
    KernelState* const state =
        acquire_kernel_state(f_, op.aux, site, call, pushed_state);
    KernelCtx& ctx = f_.ctxs[op.aux];
    init_kernel_ctx_meta(ctx, site, unit_seed(op, site), f_.eval_state, state);
    const bool backward =
        call == KernelCall::BackwardPop || call == KernelCall::BackwardRead;
    TapeArena& tape = f_.tape;
    bind_kernel_views(op, site, ctx, backward);
    const int64_t len = site.scratch_len;
    if (backward) {
      ctx.scratch = len > 0 ? tape_pop_scratch(tape, len,
                                               call == KernelCall::BackwardRead)
                            : nullptr;
      return stanli_ir_call(&ctx, site.backward, &f_);
    }
    const int64_t saved_top = tape.f64_top;
    int64_t pad = 0;
    ctx.scratch = tape_alloc_scratch(tape, len, pad);
    const int32_t status = stanli_ir_call(&ctx, site.forward, &f_);
    if (status != 0) return status;
    tape_commit_scratch(tape, saved_top, len, pad,
                        call == KernelCall::ForwardSaveScratch);
    commit_kernel_state(f_, op.aux, pushed_state);
    return 0;
  }

  int32_t exec_kernel_fold(const Op& op) const {
    const KernelSite& site = m_.sites[op.aux];
    FoldCell cells[kMaxFoldCells];
    const int n_fold =
        collect_fold_cells(site.adjoint_mask, std::min<int>(op.law, op.n_in),
                           cells, [&](int k, FoldCell& c) {
                             const ValueId v = in(op, k);
                             double* comp = comp_of(v);
                             if (!comp) return false;
                             c = FoldCell{C(v) - f_.adj, comp - f_.adj, L(v)};
                             return true;
                           });
    if (n_fold < 0)
      throw std::logic_error("StanLIR: too many compensated kernel inputs");
    if (n_fold == 0) return exec_kernel_cold(op);
    if (kernel_fold_direct_eligible(site, n_fold)) {
      KernelCtx& ctx = f_.ctxs[op.aux];
      init_kernel_ctx_meta(ctx, site, unit_seed(op, site), f_.eval_state,
                           nullptr);
      bind_kernel_views(op, site, ctx, true);
      ctx.scratch = f_.adj + cells[0].comp;
      site.backward(ctx);
      ctx.scratch = nullptr;
      return 0;
    }
    return run_kernel_fold_cells(f_.adj, cells, n_fold,
                                 [&] { return exec_kernel_cold(op); });
  }

  // AdjAccum ops that the VM sends here: the modes that it has no
  // instruction for (Scatter, GatherFrom, InsertPull, SelectRoute, DotRule,
  // a LogMix TernaryRule, a multi-index Index, an Assign), every
  // kCompensated rule but the FMA fold, and the ones whose cell is missing
  // (which throw). A kComp rule folds each term into its cell with
  // fold_add, compensated into the cell's compensation when it has one;
  // otherwise it adds. Only a plain TernaryRule honors kAdjOverwrite: the VM
  // runs the other overwriting rules.
  template <bool kComp>
  void exec_adj_accum(const Op& op) const {
    const AdjMode mode = (AdjMode)op.sub;
    const bool ow = !kComp && (op.flags & kAdjOverwrite) != 0;
    struct Acc {
      double *c, *e;
      void operator()(int64_t i, double x) const {
        if (kComp && e)
          fold_add(c[i], x, e[i]);
        else
          c[i] += x;
      }
    };
    const auto acc = [&](int k) __attribute__((always_inline)) {
      const ValueId v = in(op, k);
      return Acc{C(v), kComp ? comp_of(v) : nullptr};
    };
    switch (mode) {
      case AdjMode::Assign: {
        const ValueId dst = in(op, 0), src = in(op, 1);
        std::memcpy(C(dst), V(src), (size_t)L(dst) * sizeof(double));
        return;
      }
      case AdjMode::Whole: {
        const Acc c = acc(0);
        const ValueId src = in(op, 1);
        const double* sv = V(src);
        const int64_t ld = L(in(op, 0)), ls = L(src);
        if (ld == ls)
          for (int64_t n = 0; n < ld; ++n) c(n, sv[n]);
        else if (ld == 1)
          for (int64_t n = 0; n < ls; ++n) c(0, sv[n]);
        else if (ls == 1)
          for (int64_t n = 0; n < ld; ++n) c(n, sv[0]);
        else
          throw std::logic_error("StanLIR: adjoint size mismatch");
        return;
      }
      case AdjMode::Index: {
        const Acc c = acc(0);
        c(flat_index(op, 2, op.n_in - 2, m_.type(in(op, 0))), V(in(op, 1))[0]);
        return;
      }
      case AdjMode::Slice: {
        const Acc c = acc(0);
        const double* sv = V(in(op, 1));
        for (int64_t n = 0, len = L(in(op, 0)); n < len; ++n)
          c(n, sv[op.aux + n]);
        return;
      }
      case AdjMode::Scatter: {
        const Acc c = acc(0);
        const ValueId dst = in(op, 0), src = in(op, 1), idx = in(op, 2);
        const double *sv = V(src), *iv = V(idx);
        const int64_t ld = L(dst), ls = L(src);
        if (op.law & kGatherRun) {
          const int64_t start = checked_index(iv[0], ld);
          if (ls > ld - start) checked_index((double)ld, ld);
          for (int64_t n = 0; n < ls; ++n) c(start + n, sv[n]);
          return;
        }
        const int64_t n_idx = L(idx);
        const bool desc = (op.law & kDescending) != 0;
        // A plain sum over equal consecutive indices stays in a register:
        // the same adds in the same order as one per element.
        int64_t prev = -1;
        double run = 0.0;
        for (int64_t k = 0; k < n_idx; ++k) {
          const int64_t n = desc ? n_idx - 1 - k : k;
          const double raw = iv[n];
          if (!(raw >= 0.0 && raw < (double)ld && raw == std::trunc(raw))) {
            if (!kComp && prev >= 0) c.c[prev] = run;
            checked_index(raw, ld);
          }
          const int64_t at = (int64_t)raw;
          const double x = sv[ls == 1 ? 0 : n];
          if constexpr (kComp) {
            c(at, x);
          } else if (at == prev) {
            run += x;
          } else {
            if (prev >= 0) c.c[prev] = run;
            run = c.c[at] + x;
            prev = at;
          }
        }
        if (!kComp && prev >= 0) c.c[prev] = run;
        return;
      }
      case AdjMode::GatherFrom: {
        const Acc c = acc(0);
        const ValueId dst = in(op, 0), src = in(op, 1), idx = in(op, 2);
        const int64_t size = L(src), ld = L(dst);
        for (int64_t n = 0, n_idx = L(idx); n < n_idx; ++n)
          c(ld == 1 ? 0 : n, V(src)[checked_index(V(idx)[n], size)]);
        return;
      }
      case AdjMode::InsertPull: {
        const Acc cv = acc(0);
        const ValueId dst = in(op, 0), xp = in(op, 1);
        double* cx = C(xp);
        const int64_t lv = L(dst), size = L(xp);
        if (op.law & kInsertRun) {
          const int64_t start = checked_index(V(in(op, 2))[0], size);
          if (lv > size - start) checked_index((double)size, size);
          for (int64_t k = 0; k < lv; ++k) {
            cv(k, cx[start + k]);
            cx[start + k] = 0.0;
          }
        } else if (op.n_in == 3 && m_.type(in(op, 2)).rank >= 1) {
          const ValueId idx = in(op, 2);
          for (int64_t k = L(idx) - 1; k >= 0; --k) {
            const int64_t at = checked_index(V(idx)[k], size);
            cv(lv == 1 ? 0 : k, cx[at]);
            cx[at] = 0.0;
          }
        } else {
          const int64_t at = flat_index(op, 2, op.n_in - 2, m_.type(xp));
          cv(0, cx[at]);
          cx[at] = 0.0;
        }
        return;
      }
      case AdjMode::Lp: {
        const Acc c = acc(0);
        for (int64_t n = 0, len = L(in(op, 0)); n < len; ++n) c(n, f_.lp_adj);
        return;
      }
      case AdjMode::SelectRoute: {
        // The cell is looked up when a lane first routes to it, so a
        // missing cell is an error only then.
        const ValueId dst = in(op, 0), c = in(op, 1), seed = in(op, 2);
        const int64_t lc = L(c), ld = L(dst);
        const bool want = op.aux != 0;
        const double *cv = V(c), *sv = V(seed);
        const int64_t len = L(seed);
        if (!kComp && ld == 1) {  // the plain sum stays in a register
          double* cd = nullptr;
          double a = 0.0;
          for (int64_t n = 0; n < len; ++n)
            if ((cv[lc == 1 ? 0 : n] != 0.0) == want) {
              if (!cd) {
                cd = C(dst);
                a = cd[0];
              }
              a += sv[n];
            }
          if (cd) cd[0] = a;
          return;
        }
        Acc cd{nullptr, nullptr};
        for (int64_t n = 0; n < len; ++n)
          if ((cv[lc == 1 ? 0 : n] != 0.0) == want) {
            if (!cd.c) cd = acc(0);
            cd(ld == 1 ? 0 : n, sv[n]);
          }
        return;
      }
      case AdjMode::UnaryRule: {
        const Acc c = acc(0);
        const ValueId dst = in(op, 0), x = in(op, 1), y = in(op, 2),
                      seed = in(op, 3);
        const int64_t ld = L(dst);
        for (int64_t n = 0, len = L(seed); n < len; ++n) {
          double t = -0.0;
          unary_pullback((UnaryOp)(op.aux & 0xFFFFu), op.aux >> 16, V(x)[n],
                         V(y)[n], V(seed)[n], t);
          c(ld == 1 ? 0 : n, t);
        }
        return;
      }
      case AdjMode::BinaryRule: {
        const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
        const Acc ca = act_a ? acc(0) : Acc{nullptr, nullptr};
        const Acc cb = act_b ? acc(1) : Acc{nullptr, nullptr};
        const ValueId a = in(op, 2), b = in(op, 3), y = in(op, 4),
                      seed = in(op, 5);
        const int64_t la = L(a), lb = L(b);
        const BinaryOp bop = (BinaryOp)(op.aux & 0xFFFFu);
        const double *av = V(a), *bv = V(b), *yv = V(y), *sv = V(seed);
        const auto loop = [&](auto rule) __attribute__((always_inline)) {
          for (int64_t n = 0, len = L(seed); n < len; ++n) {
            const int64_t ia = la == 1 ? 0 : n, ib = lb == 1 ? 0 : n;
            double ta = -0.0, tb = -0.0;
            rule(av[ia], bv[ib], yv[n], sv[n], ta, tb);
            if (act_a) ca(ia, ta);
            if (act_b) cb(ib, tb);
          }
        };
        switch (bop) {
          case BinaryOp::Add:
            loop([](double, double, double, double t, double& ta, double& tb) {
              ta += t;
              tb += t;
            });
            break;
          case BinaryOp::Sub:
            loop([](double, double, double, double t, double& ta, double& tb) {
              ta += t;
              tb -= t;
            });
            break;
          case BinaryOp::Mul:
            loop([](double a, double b, double, double t, double& ta,
                    double& tb) {
              ta += t * b;
              tb += t * a;
            });
            break;
          default: {
            const uint8_t law = op.law;
            loop([bop, law](double a, double b, double y, double t, double& ta,
                            double& tb) {
              binary_pullback(bop, law, a, b, y, t, ta, tb);
            });
            break;
          }
        }
        return;
      }
      case AdjMode::TernaryRule: {
        const ValueId a = in(op, 3), b = in(op, 4), c = in(op, 5);
        const ValueId y = in(op, 6), seed = in(op, 7);
        const int64_t la = L(a), lb = L(b), lc = L(c);
        const double *av = V(a), *bv = V(b), *cv = V(c), *yv = V(y),
                     *sv = V(seed);
        const Acc none{nullptr, nullptr};
        const Acc ca = ((op.aux >> 16) & 1u) ? acc(0) : none;
        const Acc cb = ((op.aux >> 17) & 1u) ? acc(1) : none;
        const Acc cc = ((op.aux >> 18) & 1u) ? acc(2) : none;
        const bool mix = (TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix;
        const bool neg_p = (op.aux & kRuleNegProduct) != 0;
        const bool neg_c = (op.aux & kRuleNegAddend) != 0;
        // An overwriting rule stores 0.0 + its term (a cell that a
        // broadcast operand names keeps the last).
        const auto put = [&](const Acc& to, int64_t i, double x) {
          if (!to.c) return;
          if constexpr (!kComp) {
            if (ow) {
              to.c[i] = x;
              return;
            }
          }
          to(i, x);
        };
        const double z = ow ? 0.0 : -0.0;
        for (int64_t n = 0, len = L(seed); n < len; ++n) {
          const double t = sv[n];
          const int64_t ia = la == 1 ? 0 : n, ib = lb == 1 ? 0 : n,
                        ic = lc == 1 ? 0 : n;
          if (mix) {
            double d[3] = {z, z, z};
            special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, av[ia], bv[ib], cv[ic],
                             yv[n], t, d);
            put(ca, ia, d[0]);
            put(cb, ib, d[1]);
            put(cc, ic, d[2]);
            continue;
          }
          const double pa = t * bv[ib], pb = t * av[ia];
          put(ca, ia, neg_p ? z - pa : z + pa);
          put(cb, ib, neg_p ? z - pb : z + pb);
          put(cc, ic, neg_c ? z - t : z + t);
        }
        return;
      }
      case AdjMode::ReduceRule:
        throw std::logic_error(
            "StanLIR: non-Core AdjMode::ReduceRule must be lowered");
      case AdjMode::DotRule: {
        const int64_t n = (int64_t)op.aux;
        const ValueId a = in(op, 2), b = in(op, 4);
        const double t = V(in(op, 6))[0];
        const int64_t sa = (int64_t)V(in(op, 3))[0];
        const int64_t sb = (int64_t)V(in(op, 5))[0];
        std::vector<double> tmp(kComp ? (size_t)n : 0);
        for (int side = 0; side < 2; ++side) {
          if (!((op.law >> side) & 1u)) continue;
          const double* x = V(side == 0 ? b : a) + (side == 0 ? sb : sa);
          const int64_t at = side == 0 ? sa : sb;
          const Acc c = acc(side);
          if (!kComp) {
            dot_pullback(c.c + at, x, n, t);
            continue;
          }
          std::fill(tmp.begin(), tmp.end(), -0.0);
          dot_pullback(tmp.data(), x, n, t);
          for (int64_t k = 0; k < n; ++k) c(at + k, tmp[(size_t)k]);
        }
        return;
      }
      case AdjMode::Count_:
        break;
    }
    throw std::logic_error("StanLIR: bad adjoint mode");
  }

  [[gnu::noinline]] int32_t exec_fallback_op(OpId oi) const {
    const Op op = m_.op(oi);
    switch (op.kind) {
      case OpKind::Ternary: {  // a LogMix over vectors
        const ValueId a = in(op, 0), b = in(op, 1), c = in(op, 2), y = out(op);
        const int64_t la = L(a), lb = L(b), lc = L(c);
        double* yv = V(y);
        const double *ap = V(a), *bp = V(b), *cp = V(c);
        for (int64_t n = 0, len = L(y); n < len; ++n)
          yv[n] = special_value(STANLI_JIT_SPECIAL_LOG_MIX, ap[la == 1 ? 0 : n],
                                bp[lb == 1 ? 0 : n], cp[lc == 1 ? 0 : n]);
        return 0;
      }
      case OpKind::Cast: {
        const ValueId x = in(op, 0), y = out(op);
        const double* xv = V(x);
        double* yv = V(y);
        const int64_t len = L(y);
        switch ((CastOp)op.sub) {
          case CastOp::ToF64:
            for (int64_t n = 0; n < len; ++n) yv[n] = xv[n];
            break;
          case CastOp::ToI32:
            for (int64_t n = 0; n < len; ++n) {
              const double v = xv[n];
              if (!(v >= (double)INT_MIN && v <= (double)INT_MAX))
                throw std::domain_error(
                    "StanLIR: real value out of the range of int");
              yv[n] = std::trunc(v);
            }
            break;
          case CastOp::ToI1:
            for (int64_t n = 0; n < len; ++n) yv[n] = xv[n] != 0.0 ? 1.0 : 0.0;
            break;
          default:
            throw std::logic_error("StanLIR: bad cast");
        }
        return 0;
      }
      case OpKind::Extract: {
        const ValueId x = in(op, 0);
        V(out(op))[0] = V(x)[flat_index(op, 1, op.n_in - 1, m_.type(x))];
        return 0;
      }
      case OpKind::Insert:
        exec_insert(op);
        return 0;
      case OpKind::ScatterAdd: {
        const ValueId base = in(op, 0), idx = in(op, 1), v = in(op, 2);
        const ValueId y = out(op);
        const int64_t size = L(y), n_idx = L(idx), lv = L(v);
        if (V(y) != V(base))
          std::memcpy(V(y), V(base), (size_t)size * sizeof(double));
        for (int64_t k = 0; k < n_idx; ++k) {
          const int64_t n = (op.law & kDescending) ? n_idx - 1 - k : k;
          V(y)[checked_index(V(idx)[n], size)] += V(v)[lv == 1 ? 0 : n];
        }
        return 0;
      }
      case OpKind::Reshape:  // the VM copies a Reshape of equal lengths
        throw std::logic_error("StanLIR: copy size mismatch");
      case OpKind::Copy:
      case OpKind::CustomVjp:
      case OpKind::Reduce:
        throw std::logic_error(std::string("StanLIR: non-Core op ") +
                               op_kind_name(op.kind) + " must be lowered");
      case OpKind::Concat: {
        double* yv = V(out(op));
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId x = in(op, k);
          std::memcpy(yv, V(x), (size_t)L(x) * sizeof(double));
          yv += L(x);
        }
        return 0;
      }
      case OpKind::CallKernel:
      case OpKind::Rng:
        if (op.flags & kCompensated) return exec_kernel_fold(op);
        return exec_kernel_cold(op);
      case OpKind::Reject:
        run_message(m_, 1, op.aux, message(op), f_.print_sink);
        return 1;
      case OpKind::FatalError:
        run_message(m_, 2, op.aux, message(op), f_.print_sink);
        return 1;
      case OpKind::Print:
        run_message(m_, 0, op.aux, message(op), f_.print_sink);
        return 0;
      case OpKind::AdjAccum:
        if (op.flags & kCompensated)
          exec_adj_accum<true>(op);
        else
          exec_adj_accum<false>(op);
        return 0;
      case OpKind::AdjZero: {
        const ValueId v = in(op, 0);
        double* c = C(v);
        if (op.n_in == 1) {
          std::fill(c, c + L(v), 0.0);
        } else if (op.law & kAdjZeroRange) {
          const CheckedRange r =
              checked_range(V(in(op, 1))[0], V(in(op, 2))[0], L(v));
          if (r.len > 0) std::fill(c + r.begin, c + r.begin + r.len, 0.0);
        } else if (op.law & kInsertRun) {
          const int64_t size = L(v), n = (int64_t)op.aux;
          const int64_t start = checked_index(V(in(op, 1))[0], size);
          if (n > size - start) checked_index((double)size, size);
          std::fill(c + start, c + start + n, 0.0);
        } else if (op.n_in == 2 && m_.type(in(op, 1)).rank >= 1) {
          const ValueId idx = in(op, 1);
          for (int64_t k = 0, n = L(idx); k < n; ++k)
            c[checked_index(V(idx)[k], L(v))] = 0.0;
        } else {
          c[flat_index(op, 1, op.n_in - 1, m_.type(v))] = 0.0;
        }
        return 0;
      }
      case OpKind::AdjRead: {
        const ValueId v = in(op, 0), y = out(op);
        const double* c = C(v);
        if (op.n_in == 1)
          std::memcpy(V(y), c, (size_t)L(y) * sizeof(double));
        else
          V(y)[0] = c[flat_index(op, 1, op.n_in - 1, m_.type(v))];
        return 0;
      }
      case OpKind::DotRun: {
        const ValueId a = in(op, 0), b = in(op, 2);
        const int64_t n = (int64_t)op.aux;
        const int64_t sa = run_start(V(in(op, 1))[0], n, L(a));
        const int64_t sb = run_start(V(in(op, 3))[0], n, L(b));
        V(out(op))[0] = dot_value(V(a) + sa, V(b) + sb, n, op.sub);
        return 0;
      }
      default:
        throw std::logic_error("StanLIR: bad op kind");
    }
  }
};

int32_t vm_replay_for_body(const Module& m, uint32_t fn_idx, const Region& body,
                           IrFrame& f, Skips skips, VmScratch& sc,
                           BlockPlanCache* block_cache, ValueId iv_val,
                           int64_t lo, int64_t start, int64_t count);

// Plan-driven 64-lane executor for forward kForBlock loops. Every build runs
// it, so the interpreter and the JIT (natively and in WebAssembly) give the
// same bits for kForChunkReduce sums. `B` lanes run per full block
// (0: no full block); the trips after the last full block run as one partial
// block with the scalar loop's semantics (see blk::Prog).
// Kept out of line: inlined into vm_run_block_for it makes the small loops
// of an interpreted gradient slower.
[[gnu::noinline]] int32_t exec_block_plan_for(
    const Module& m_, uint32_t fn_idx, IrFrame& f_, Skips skips_,
    VmScratch& vm_sc_, BlockPlanCache* block_cache_, const Op& op,
    const CachedBlockPlan& cp, int64_t lo, int64_t trip, int64_t B,
    bool chunk_reduce) {
  const Function& fn_ = m_.functions[fn_idx];
  const auto V = [&](ValueId v) -> double* {
    return f_.vals + m_.val_offset[v.v];
  };
  const auto L = [&](ValueId v) -> int64_t { return m_.types[v.v].size(); };
  const auto real_cell = [&](ValueId v) -> double* {
    if (v.v >= fn_.val_to_adj_cell.size() || fn_.val_to_adj_cell[v.v] == kNone)
      throw std::logic_error("StanLIR: adjoint of a value without a cell");
    return f_.adj + fn_.adj_cell_offset[fn_.val_to_adj_cell[v.v]];
  };
  const auto comp_of = [&](ValueId v) -> double* {
    if (fn_.comp_cell.empty() || v.v >= fn_.val_to_adj_cell.size())
      return nullptr;
    const uint32_t cell = fn_.val_to_adj_cell[v.v];
    if (cell == kNone || cell >= fn_.comp_cell.size()) return nullptr;
    const uint32_t comp = fn_.comp_cell[cell];
    return comp == kNone ? nullptr : f_.adj + fn_.adj_cell_offset[comp];
  };
  using blk::K;
  using blk::kTile;
  const BlockLoopPlan& plan = cp.plan;
  const blk::Prog& p = cp.prog;
  BlockScratch& sc = vm_sc_.block;
  const size_t need = (size_t)p.ntiles * kTile;
  if (sc.cap < need) {
    // Zeroed: a Select reads the operand of an arm that was skipped and
    // discards it, so no tile is read before it is first written.
    sc.raw.reset(new double[need + 8]());
    sc.bank = reinterpret_cast<double*>(
        (reinterpret_cast<uintptr_t>(sc.raw.get()) + 63) & ~uintptr_t{63});
    sc.cap = need;
  }
  double* const T = sc.bank;
  // Tile t lives at P[t]: its own storage, or what it aliases this block.
  sc.ptr.resize((size_t)p.ntiles);
  double** const P = sc.ptr.data();
  for (int32_t t = 0; t < p.ntiles; ++t) P[t] = T + (size_t)t * kTile;
  const auto tile = [P](int32_t t) { return P[t]; };
  const size_t n_sh = plan.shadow_writes.size();
  sc.smask.resize(n_sh * (size_t)kTile);

  // Once per loop: invariant operands, constants and unary ops of
  // invariants.
  // Lanes that any tile of this loop uses.
  const int64_t W = B > 0 ? kTile : std::min<int64_t>(trip, kTile);
  for (const auto& s : p.splats)
    std::fill_n(tile(s.tile), W, V(ValueId{s.v})[0]);
  for (const auto& c : p.consts) std::fill_n(tile(c.tile), W, c.c);
  for (const auto& u : p.inv_unary)
    std::fill_n(tile(u.tile), W, unary_value(u.u, u.aux, tile(u.x)[0]));
  for (size_t k = 0; k < n_sh; ++k)
    std::fill_n(sc.smask.data() + k * kTile, kTile,
                (uint8_t)(p.shadow_partial[k] ? 0 : 1));
  // The outer cells of the shadow writes, and one tentative sum per cell.
  sc.shadows.resize(n_sh);
  sc.tent_cells.clear();
  for (size_t k = 0; k < n_sh; ++k) {
    const BlockShadowWrite& sw = plan.shadow_writes[k];
    double* cell = f_.adj + sw.adj_off;
    double* comp = sw.compensated ? comp_of(ValueId{sw.dst}) : nullptr;
    uint32_t t = 0;
    while (t < sc.tent_cells.size() && sc.tent_cells[t].cell != cell) ++t;
    if (t == sc.tent_cells.size()) sc.tent_cells.push_back({cell, comp, 0, 0});
    if (comp && !sc.tent_cells[t].comp) sc.tent_cells[t].comp = comp;
    sc.shadows[k] = {cell, comp, t};
  }

  const Region& body = m_.region(op, 0);
  const ValueId iv_val = body.args[0];
  double* const iv = tile(p.iv);
  double tmpA[64];

  const double lp_adj = f_.lp_adj;
  const int32_t cell0 = p.shadow0 - (int32_t)plan.cell_tiles.size();
  const auto is_local_cell = [&](int32_t t) {
    return t >= cell0 && t < p.shadow0;
  };
  const auto ensure_if_mask = [&](int32_t slot, int64_t n) -> uint64_t {
    if (!sc.if_mask_ready[(size_t)slot]) {
      const double* c = tile(p.if_conds[(size_t)slot]);
      uint64_t m = 0;
      for (int64_t l = 0; l < n; ++l)
        if (c[l] != 0.0) m |= uint64_t{1} << l;
      sc.if_masks[(size_t)slot] = m;
      sc.if_mask_ready[(size_t)slot] = 1;
    }
    return sc.if_masks[(size_t)slot];
  };
  const auto ref_mask = [&](const blk::Prog::MaskRef& mr, int64_t n,
                            uint64_t all_mask) -> uint64_t {
    const uint64_t m = ensure_if_mask(mr.slot, n);
    return mr.want_true ? m : (~m & all_mask);
  };
  // Runs one instruction over n lanes; false when a lane fails.
  const auto step = [&](const blk::Instr& I, int64_t n, bool full,
                        uint64_t cur_mask, uint64_t all_mask) -> bool {
    const bool masked = cur_mask != all_mask;
    switch (I.k) {
      case K::IfBegin:
      case K::IfEnd:
        return true;
      case K::Unary:
        if (masked) {
          const double* a = tile(I.a);
          double* y = tile(I.y);
          auto fn_lane = reinterpret_cast<blk::UnaryLoop>(I.lane);
          for (int64_t l = 0; l < n; ++l)
            if ((cur_mask >> l) & 1u) fn_lane(a + l, y + l, 1, I.aux);
        } else if (full && I.callout) {
          reinterpret_cast<stanli_jit_block_unary_fn>(
              const_cast<void*>(I.callout))(tile(I.a), tile(I.y), (int32_t)n);
        } else {
          reinterpret_cast<blk::UnaryLoop>(I.lane)(tile(I.a), tile(I.y), n,
                                                   I.aux);
        }
        break;
      case K::Binary:
        if (masked) {
          const double* a = tile(I.a);
          const double* b = tile(I.b);
          double* y = tile(I.y);
          auto fn_lane = reinterpret_cast<blk::BinaryLoop>(I.lane);
          for (int64_t l = 0; l < n; ++l)
            if ((cur_mask >> l) & 1u) fn_lane(a + l, b + l, y + l, 1);
        } else if (full && I.callout) {
          reinterpret_cast<stanli_jit_block_binary_fn>(const_cast<void*>(
              I.callout))(tile(I.a), tile(I.b), tile(I.y), (int32_t)n);
        } else {
          reinterpret_cast<blk::BinaryLoop>(I.lane)(tile(I.a), tile(I.b),
                                                    tile(I.y), n);
        }
        break;
      case K::LogMix:
        if (masked) {
          const double* a = tile(I.a);
          const double* b = tile(I.b);
          const double* c = tile(I.c);
          double* y = tile(I.y);
          auto fn_lane = reinterpret_cast<blk::TernaryLoop>(I.lane);
          for (int64_t l = 0; l < n; ++l)
            if ((cur_mask >> l) & 1u) fn_lane(a + l, b + l, c + l, y + l, 1);
        } else if (full && I.callout) {
          reinterpret_cast<stanli_jit_block_ternary_fn>(
              const_cast<void*>(I.callout))(tile(I.a), tile(I.b), tile(I.c),
                                            tile(I.y), (int32_t)n);
        } else {
          reinterpret_cast<blk::TernaryLoop>(I.lane)(tile(I.a), tile(I.b),
                                                     tile(I.c), tile(I.y), n);
        }
        break;
      case K::AccLogMix: {
        if (masked) {
          auto fn_lane = reinterpret_cast<blk::TernaryPbLoop>(I.lane);
          for (int64_t l = 0; l < n; ++l)
            if ((cur_mask >> l) & 1u)
              fn_lane(tile(I.a) + l, tile(I.b) + l, tile(I.c) + l,
                      tile(I.d) + l, tile(I.y) + l, tile(I.da) + l,
                      tile(I.db) + l, tile(I.dc) + l, 1);
        } else {
          reinterpret_cast<blk::TernaryPbLoop>(I.lane)(
              tile(I.a), tile(I.b), tile(I.c), tile(I.d), tile(I.y), tile(I.da),
              tile(I.db), tile(I.dc), n);
        }
        break;
      }
      case K::Fma: {
        const double* __restrict a = tile(I.a);
        const double* __restrict b = tile(I.b);
        const double* __restrict c = tile(I.c);
        double* __restrict y = tile(I.y);
        switch (I.flag) {
          case 0:
            for (int64_t l = 0; l < n; ++l)
              y[l] = contracted_fma(a[l], b[l], c[l]);
            break;
          case 1:
            for (int64_t l = 0; l < n; ++l)
              y[l] = contracted_fma(-a[l], b[l], c[l]);
            break;
          case 2:
            for (int64_t l = 0; l < n; ++l)
              y[l] = contracted_fma(a[l], b[l], -c[l]);
            break;
          case 4:
            for (int64_t l = 0; l < n; ++l) y[l] = std::fma(a[l], b[l], c[l]);
            break;
          default:
            for (int64_t l = 0; l < n; ++l)
              y[l] = contracted_fma(-a[l], b[l], -c[l]);
            break;
        }
        break;
      }
      case K::Cmp: {
        const double* __restrict a = tile(I.a);
        const double* __restrict b = tile(I.b);
        double* __restrict y = tile(I.y);
        switch ((CmpOp)I.flag) {
          case CmpOp::Lt:
            for (int64_t l = 0; l < n; ++l) y[l] = a[l] < b[l] ? 1.0 : 0.0;
            break;
          case CmpOp::Le:
            for (int64_t l = 0; l < n; ++l) y[l] = a[l] <= b[l] ? 1.0 : 0.0;
            break;
          case CmpOp::Gt:
            for (int64_t l = 0; l < n; ++l) y[l] = a[l] > b[l] ? 1.0 : 0.0;
            break;
          case CmpOp::Ge:
            for (int64_t l = 0; l < n; ++l) y[l] = a[l] >= b[l] ? 1.0 : 0.0;
            break;
          case CmpOp::Eq:
            for (int64_t l = 0; l < n; ++l) y[l] = a[l] == b[l] ? 1.0 : 0.0;
            break;
          default:
            for (int64_t l = 0; l < n; ++l) y[l] = a[l] != b[l] ? 1.0 : 0.0;
            break;
        }
        break;
      }
      case K::Select: {
        const double* __restrict c = tile(I.c);
        const double* __restrict a = tile(I.a);
        const double* __restrict b = tile(I.b);
        double* __restrict y = tile(I.y);
        for (int64_t l = 0; l < n; ++l) y[l] = c[l] != 0.0 ? a[l] : b[l];
        break;
      }
      case K::Copy:
        if (masked && is_local_cell(I.y)) {
          const double* a = tile(I.a);
          double* y = tile(I.y);
          for (int64_t l = 0; l < n; ++l)
            if ((cur_mask >> l) & 1u) y[l] = a[l];
        } else if (I.flag) {
          P[I.y] = P[I.a];
        } else {
          std::memcpy(tile(I.y), tile(I.a), (size_t)n * sizeof(double));
        }
        break;
      case K::Bool: {
        const double* __restrict a = tile(I.a);
        double* __restrict y = tile(I.y);
        for (int64_t l = 0; l < n; ++l) y[l] = a[l] != 0.0 ? 1.0 : 0.0;
        break;
      }
      case K::CastI32: {
        const double* a = tile(I.a);
        double* y = tile(I.y);
        for (int64_t l = 0; l < n; ++l) {
          const double v = a[l];
          if (!(v >= (double)INT_MIN && v <= (double)INT_MAX)) return false;
          y[l] = std::trunc(v);
        }
        break;
      }
      case K::Extract: {
        const ValueId base{I.v};
        const double* bp = V(base);
        const int64_t blen = L(base);
        const double* ix = tile(I.a);
        double* y = tile(I.y);
        if (I.flag) {
          const double first = ix[0];
          if (!(first >= 0.0 && first + (double)n <= (double)blen))
            return false;
          P[I.y] = const_cast<double*>(bp) + (int64_t)first;
          break;
        }
        for (int64_t l = 0; l < n; ++l)
          if (!index_in_bounds(ix[l], blen)) return false;
        for (int64_t l = 0; l < n; ++l) y[l] = bp[(int64_t)ix[l]];
        break;
      }
      case K::CheckIndex: {
        const double* a = tile(I.a);
        const double size = (double)I.aux;
        for (int64_t l = 0; l < n; ++l) {
          const double v = a[l];
          if (!(v >= 1.0 && v <= size && v == std::trunc(v))) return false;
        }
        if (I.flag)
          P[I.y] = P[I.a];
        else
          std::memcpy(tile(I.y), a, (size_t)n * sizeof(double));
        break;
      }
      case K::Reject: {
        const double* c = tile(I.a);
        const bool on_true = I.flag != 0;
        bool hit = false;
        for (int64_t l = 0; l < n; ++l)
          if (!masked || ((cur_mask >> l) & 1u))
            hit |= (c[l] != 0.0) == on_true;
        if (hit) return false;
        break;
      }
      case K::RejectNonFinite: {
        const double* __restrict a = tile(I.a);
        bool hit = false;
        if (I.flag == 1)
          for (int64_t l = 0; l < n; ++l) {
            if (!masked || ((cur_mask >> l) & 1u))
              hit |=
                  !(std::fabs(a[l]) < std::numeric_limits<double>::infinity());
          }
        else if (I.flag == 2)
          for (int64_t l = 0; l < n; ++l) {
            if (!masked || ((cur_mask >> l) & 1u))
              hit |= !(a[l] >= 0.0 && a[l] <= 1.0);
          }
        else
          for (int64_t l = 0; l < n; ++l) {
            if (!masked || ((cur_mask >> l) & 1u)) hit |= a[l] != a[l];
          }
        if (hit) return false;
        break;
      }
      case K::AdjZero:
        if (!masked) {
          std::fill_n(tile(I.da), n, 0.0);
        } else {
          double* d = tile(I.da);
          for (int64_t l = 0; l < n; ++l)
            if ((cur_mask >> l) & 1u) d[l] = 0.0;
        }
        break;
      case K::AccAdd: {
        const double* __restrict a = tile(I.a);
        double* __restrict d = tile(I.da);
        const bool mcell = masked && is_local_cell(I.da);
        if (mcell) {
          if (I.asg) {
            for (int64_t l = 0; l < n; ++l)
              if ((cur_mask >> l) & 1u) d[l] = a[l];
          } else {
            for (int64_t l = 0; l < n; ++l)
              if ((cur_mask >> l) & 1u) d[l] += a[l];
          }
        } else if (I.asg) {
          std::memcpy(d, a, (size_t)n * sizeof(double));
        } else {
          for (int64_t l = 0; l < n; ++l) d[l] += a[l];
        }
        break;
      }
      case K::AccLp: {
        double* d = tile(I.da);
        const bool mcell = masked && is_local_cell(I.da);
        if (mcell) {
          if (I.asg) {
            for (int64_t l = 0; l < n; ++l)
              if ((cur_mask >> l) & 1u) d[l] = lp_adj;
          } else {
            for (int64_t l = 0; l < n; ++l)
              if ((cur_mask >> l) & 1u) d[l] += lp_adj;
          }
        } else if (I.asg) {
          std::fill_n(d, n, lp_adj);
        } else {
          for (int64_t l = 0; l < n; ++l) d[l] += lp_adj;
        }
        break;
      }
      case K::AccSelect: {
        const double* c = tile(I.c);
        const double* a = tile(I.a);
        double* d = tile(I.da);
        const bool want = I.flag != 0;
        const bool mcell = masked && is_local_cell(I.da);
        if (I.asg)
          for (int64_t l = 0; l < n; ++l) {
            if (mcell && !((cur_mask >> l) & 1u)) continue;
            d[l] = (c[l] != 0.0) == want ? a[l] : -0.0;
          }
        else
          for (int64_t l = 0; l < n; ++l) {
            if (mcell && !((cur_mask >> l) & 1u)) continue;
            if ((c[l] != 0.0) == want) d[l] += a[l];
          }
        if (I.d >= 0) {
          uint8_t* msk = sc.smask.data() + (size_t)I.d * kTile;
          for (int64_t l = 0; l < n; ++l)
            if ((!masked || ((cur_mask >> l) & 1u)) && (c[l] != 0.0) == want)
              msk[l] = 1;
        }
        break;
      }
      case K::AccIndex: {
        const ValueId dv{I.v};
        const int64_t dlen = L(dv);
        const double* ix = tile(I.b);
        if (I.flag) {
          if (!(ix[0] >= 0.0 && ix[0] + (double)n <= (double)dlen))
            return false;
        } else {
          for (int64_t l = 0; l < n; ++l)
            if (!index_in_bounds(ix[l], dlen)) return false;
        }
        sc.deferred.push_back(
            {real_cell(dv), dlen, I.flag ? (int64_t)ix[0] : -1, tile(I.a), ix});
        break;
      }
      case K::AccUnary: {
        if (masked) {
          auto fn_lane = reinterpret_cast<blk::UnaryPbLoop>(I.lane);
          for (int64_t l = 0; l < n; ++l)
            if ((cur_mask >> l) & 1u)
              fn_lane(tile(I.a) + l, tile(I.b) + l, tile(I.c) + l,
                      tile(I.da) + l, 1, I.aux);
        } else if (full && I.callout) {
          double* slope = tile(p.scratch);
          reinterpret_cast<stanli_jit_block_unary_fn>(
              const_cast<void*>(I.callout))(tile(I.a), slope, (int32_t)n);
          const double* __restrict t = tile(I.c);
          double* __restrict d = tile(I.da);
          for (int64_t l = 0; l < n; ++l) d[l] += t[l] * slope[l];
        } else {
          reinterpret_cast<blk::UnaryPbLoop>(I.lane)(
              tile(I.a), tile(I.b), tile(I.c), tile(I.da), n, I.aux);
        }
        break;
      }
      case K::AccBinary: {
        if (masked) {
          auto fn_lane = reinterpret_cast<blk::BinaryPbLoop>(I.lane);
          for (int64_t l = 0; l < n; ++l)
            if ((cur_mask >> l) & 1u)
              fn_lane(tile(I.a) + l, tile(I.b) + l, tile(I.c) + l,
                      tile(I.d) + l, tile(I.da) + l, tile(I.db) + l, 1, I.law);
        } else {
          reinterpret_cast<blk::BinaryPbLoop>(I.lane)(
              tile(I.a), tile(I.b), tile(I.c), tile(I.d), tile(I.da),
              tile(I.db), n, I.law);
        }
        break;
      }
      case K::AccTernary: {
        const double* a = tile(I.a);
        const double* b = tile(I.b);
        const double* t = tile(I.c);
        double* da = tile(I.da);
        double* db = tile(I.db);
        double* dc = tile(I.dc);
        const bool neg_p = (I.flag & 1) != 0, neg_c = (I.flag & 2) != 0;
        const bool ma = masked && is_local_cell(I.da);
        const bool mb = masked && is_local_cell(I.db);
        const bool mc = masked && is_local_cell(I.dc);
        if (I.flag & 4) {
          if (I.asg & 1)
            for (int64_t l = 0; l < n; ++l) {
              if (ma && !((cur_mask >> l) & 1u)) continue;
              da[l] = neg_p ? -(t[l] * b[l]) : (t[l] * b[l]);
            }
          else
            for (int64_t l = 0; l < n; ++l) {
              if (ma && !((cur_mask >> l) & 1u)) continue;
              da[l] += neg_p ? -(t[l] * b[l]) : (t[l] * b[l]);
            }
        }
        if (I.flag & 8) {
          if (I.asg & 2)
            for (int64_t l = 0; l < n; ++l) {
              if (mb && !((cur_mask >> l) & 1u)) continue;
              db[l] = neg_p ? -(t[l] * a[l]) : (t[l] * a[l]);
            }
          else
            for (int64_t l = 0; l < n; ++l) {
              if (mb && !((cur_mask >> l) & 1u)) continue;
              db[l] += neg_p ? -(t[l] * a[l]) : (t[l] * a[l]);
            }
        }
        if (I.flag & 16) {
          if (I.asg & 4)
            for (int64_t l = 0; l < n; ++l) {
              if (mc && !((cur_mask >> l) & 1u)) continue;
              dc[l] = neg_c ? -t[l] : t[l];
            }
          else
            for (int64_t l = 0; l < n; ++l) {
              if (mc && !((cur_mask >> l) & 1u)) continue;
              dc[l] += neg_c ? -t[l] : t[l];
            }
        }
        break;
      }
      case K::BinVS:
      case K::BinSV: {
        const bool vs = I.k == K::BinVS;
        const double* __restrict v = tile(vs ? I.a : I.b);
        const double sc0 = tile(vs ? I.b : I.a)[0];
        double* __restrict y = tile(I.y);
        switch ((BinaryOp)I.sub) {
          case BinaryOp::Add:
            if (vs)
              for (int64_t l = 0; l < n; ++l) y[l] = v[l] + sc0;
            else
              for (int64_t l = 0; l < n; ++l) y[l] = sc0 + v[l];
            break;
          case BinaryOp::Mul:
            if (vs)
              for (int64_t l = 0; l < n; ++l) y[l] = v[l] * sc0;
            else
              for (int64_t l = 0; l < n; ++l) y[l] = sc0 * v[l];
            break;
          case BinaryOp::Sub:
            if (vs)
              for (int64_t l = 0; l < n; ++l) y[l] = v[l] - sc0;
            else
              for (int64_t l = 0; l < n; ++l) y[l] = sc0 - v[l];
            break;
          default:
            if (vs)
              for (int64_t l = 0; l < n; ++l) y[l] = v[l] / sc0;
            else
              for (int64_t l = 0; l < n; ++l) y[l] = sc0 / v[l];
            break;
        }
        break;
      }
    }
    return true;
  };
  for (int32_t t : p.lp_tiles) std::fill_n(tile(t), W, 0.0 + lp_adj);
  for (const blk::Instr& I : p.hoisted)
    step(I, W, false, ~uint64_t{0}, ~uint64_t{0});

  // The arm guards whose invariants are finite for this loop.
  uint32_t guards_ok = 0;
  for (size_t g = 0; g < p.guards.size(); ++g) {
    bool fin = true;
    for (uint32_t v : plan.arm_guards[g].finite)
      fin = fin && std::isfinite(V(ValueId{v})[0]);
    if (fin) guards_ok |= 1u << g;
  }

  // Runs the body over n lanes from trip s; returns false when a lane fails
  // (the caller replays those trips scalar).
  const auto run_tiles = [&](int64_t s, int64_t n, bool full) -> bool {
    for (int64_t l = 0; l < n; ++l) iv[l] = (double)(lo + s + l);
    for (size_t k = 0; k < n_sh; ++k) {
      if (p.shadow_fill[k]) std::fill_n(tile(p.shadow0 + (int32_t)k), n, -0.0);
      if (p.shadow_partial[k])
        std::fill_n(sc.smask.data() + k * kTile, n, uint8_t{0});
    }
    sc.deferred.clear();
    const uint64_t all_mask = n >= 64 ? ~uint64_t{0} : ((uint64_t{1} << n) - 1);
    uint64_t cur_mask = all_mask;
    if (p.has_if_mask) {
      sc.if_masks.assign(p.if_conds.size(), 0);
      sc.if_mask_ready.assign(p.if_conds.size(), 0);
    }
    // Which guards hold on these lanes, found when an op first asks.
    uint32_t known = 0, holds = 0;
    for (size_t pc = 0; pc < p.code.size(); ++pc) {
      const blk::Instr& I = p.code[pc];
      if (I.k == K::IfBegin) {
        const uint64_t m = ensure_if_mask(I.d, n);
        cur_mask = I.flag ? (~m & all_mask) : m;
        if (cur_mask == 0) {
          pc = (size_t)I.y - 1;
          cur_mask = all_mask;
        }
        continue;
      }
      if (I.k == K::IfEnd) {
        cur_mask = all_mask;
        continue;
      }
      if (I.guards) {
        for (uint32_t ask = I.guards & guards_ok & ~known; ask;
             ask &= ask - 1) {
          const blk::Prog::Guard& G = p.guards[(size_t)__builtin_ctz(ask)];
          if (known & G.same) continue;
          // One pass decides every guard on this condition.
          const double* c = tile(G.cond);
          int64_t n_true = 0;
          for (int64_t l = 0; l < n; ++l) n_true += c[l] != 0.0;
          known |= G.same;
          if (n_true == n)
            holds |= guards_ok & G.same_true;
          else if (n_true == 0)
            holds |= guards_ok & G.same & ~G.same_true;
        }
        if (I.guards & holds) {
          // A skipped write to a shadow leaves the bits that it would have.
          for (const int32_t t : {I.da, I.db, I.dc}) {
            if (t < p.shadow0 || t >= p.shadow0 + (int32_t)n_sh) continue;
            for (const blk::Prog::Fill& F : p.fills)
              if (F.tile == t && ((holds >> F.guard) & 1u)) {
                std::fill_n(tile(t), n, F.v);
                break;
              }
          }
          continue;
        }
      }
      if (!step(I, n, full, cur_mask, all_mask)) return false;
    }
    return true;
  };

  // Adds lane by lane, in trip order, what the scalar loop would add.
  const auto commit_lanes = [&](int64_t n) {
    const uint64_t all_mask = n >= 64 ? ~uint64_t{0} : ((uint64_t{1} << n) - 1);
    for (int64_t l = 0; l < n; ++l) {
      for (size_t k = 0; k < plan.target_adds.size(); ++k) {
        if (p.has_if_mask && p.target_masks[k].slot >= 0) {
          const uint64_t am = ref_mask(p.target_masks[k], n, all_mask);
          if (!((am >> l) & 1u)) continue;
        }
        const double v = tile(p.target_tiles[k])[l];
        if (plan.target_adds[k].compensated)
          fold_add(f_.lp, v, f_.lp_comp);
        else
          f_.lp += v;
      }
      for (size_t k = 0; k < n_sh; ++k) {
        if (p.has_if_mask && p.shadow_mask[k].slot >= 0) {
          const uint64_t am = ref_mask(p.shadow_mask[k], n, all_mask);
          if (!((am >> l) & 1u)) continue;
        } else if (!sc.smask[k * kTile + (size_t)l]) {
          continue;
        }
        const double v = tile(p.shadow0 + (int32_t)k)[l];
        double* cell = sc.shadows[k].cell;
        double* comp = sc.shadows[k].comp;
        if (comp)
          fold_add(*cell, v, *comp);
        else
          *cell += v;
      }
    }
  };
  const auto commit_deferred = [&](int64_t n) {
    // A scatter to consecutive elements adds once to each element, so when
    // every scatter is one, each element still gets its adds in trip order
    // if they run scatter by scatter, unless two of them add to overlapping
    // memory at different elements in one trip: x[n] and x[n - 1], or two
    // cells that overlap at different bases read with one index. An element
    // then takes one trip's add from the second scatter before a later
    // trip's add from the first. Two scatters may overlap only when they
    // read the same index and start at the same base, so that each trip
    // adds to the same element through both. Otherwise they run lane by
    // lane. BlockGen::commit_deferred makes the same choice.
    bool consecutive = true;
    for (size_t a = 0; a < sc.deferred.size() && consecutive; ++a) {
      const auto& da = sc.deferred[a];
      consecutive = da.first >= 0;
      for (size_t b = 0; b < a && consecutive; ++b) {
        const auto& db = sc.deferred[b];
        consecutive = (db.idx == da.idx && db.dst == da.dst) ||
                      da.dst + da.len <= db.dst || db.dst + db.len <= da.dst;
      }
    }
    if (consecutive) {
      for (const auto& di : sc.deferred) {
        double* __restrict d = di.dst + di.first;
        const double* __restrict v = di.val;
        for (int64_t l = 0; l < n; ++l) d[l] += v[l];
      }
      return;
    }
    for (int64_t l = 0; l < n; ++l)
      for (const auto& di : sc.deferred)
        di.dst[(int64_t)di.idx[l]] += di.val[l];
  };
  const auto replay_scalar = [&](int64_t start, int64_t count) -> int32_t {
    return vm_replay_for_body(m_, fn_idx, body, f_, skips_, vm_sc_,
                              block_cache_, iv_val, lo, start, count);
  };

  int64_t s = 0;
  for (; B > 0 && s + B <= trip; s += B) {
    g_block_runs.fetch_add(1, std::memory_order_relaxed);
    if (!run_tiles(s, B, true)) {
      if (replay_scalar(s, B) != 0) return 1;
      continue;
    }
    bool committed = false;
    if (chunk_reduce) {
      double tent_lp = f_.lp, tent_lp_comp = f_.lp_comp;
      bool ok = true;
      for (size_t k = 0; k < plan.target_adds.size(); ++k) {
        const double* tv = tile(p.target_tiles[k]);
        if (p.has_if_mask && p.target_masks[k].slot >= 0) {
          const uint64_t am = ref_mask(p.target_masks[k], 64, ~uint64_t{0});
          if (am == 0) continue;
          if (am != ~uint64_t{0}) {
            for (int64_t l = 0; l < 64; ++l)
              tmpA[l] = ((am >> l) & 1u) ? tv[l] : -0.0;
            tv = tmpA;
          }
        }
        const double cs = chunk_reduce_64_plain(tv);
        if (plan.target_adds[k].compensated) {
          if (!try_combine_chunk_comp(tent_lp, tent_lp_comp, cs, tent_lp,
                                      tent_lp_comp)) {
            ok = false;
            break;
          }
        } else if (!try_combine_chunk_plain(tent_lp, cs, tent_lp)) {
          ok = false;
          break;
        }
      }
      for (auto& tc : sc.tent_cells) {
        tc.s = *tc.cell;
        tc.e = tc.comp ? *tc.comp : 0.0;
      }
      for (size_t k = 0; ok && k < n_sh; ++k) {
        const double* sv = tile(p.shadow0 + (int32_t)k);
        if (p.has_if_mask && p.shadow_mask[k].slot >= 0) {
          const uint64_t am = ref_mask(p.shadow_mask[k], 64, ~uint64_t{0});
          if (am == 0) continue;
          if (am != ~uint64_t{0}) {
            for (int64_t l = 0; l < 64; ++l)
              tmpA[l] = ((am >> l) & 1u) ? sv[l] : -0.0;
            sv = tmpA;
          }
        } else if (p.shadow_partial[k]) {
          const uint8_t* msk = sc.smask.data() + k * kTile;
          bool any = false;
          for (int64_t l = 0; l < 64; ++l) {
            if (msk[l]) {
              tmpA[l] = sv[l];
              any = true;
            } else {
              tmpA[l] = -0.0;
            }
          }
          if (!any) continue;
          sv = tmpA;
        }
        const double* comp = sc.shadows[k].comp;
        auto& tc = sc.tent_cells[sc.shadows[k].tent];
        const double cs = chunk_reduce_64_plain(sv);
        if (comp) {
          if (!try_combine_chunk_comp(tc.s, tc.e, cs, tc.s, tc.e)) ok = false;
        } else if (!try_combine_chunk_plain(tc.s, cs, tc.s)) {
          ok = false;
        }
      }
      if (ok) {
        if (!plan.target_adds.empty()) {
          f_.lp = tent_lp;
          f_.lp_comp = tent_lp_comp;
        }
        for (const auto& tc : sc.tent_cells) {
          *tc.cell = tc.s;
          if (tc.comp) *tc.comp = tc.e;
        }
        committed = true;
      }
    }
    if (!committed) commit_lanes(B);
    commit_deferred(B);
  }
  if (B == 64 && s > 0 && s < trip && (trip - s) >= 4) {
    const int64_t nt = (trip - s) & ~int64_t{3};
    g_block_runs.fetch_add(1, std::memory_order_relaxed);
    if (run_tiles(s, nt, true)) {
      commit_lanes(nt);
      commit_deferred(nt);
    } else if (replay_scalar(s, nt) != 0) {
      return 1;
    }
    s += nt;
  }
  if (s < trip) {
    const int64_t n = trip - s;
    if (n <= kTile && run_tiles(s, n, false)) {
      commit_lanes(n);
      commit_deferred(n);
      V(iv_val)[0] = (double)(lo + trip - 1);
    } else if (replay_scalar(s, n) != 0) {
      return 1;
    }
  } else if (trip > 0) {
    V(iv_val)[0] = (double)(lo + trip - 1);
  }
  return 0;
}

// Dispatches a kForBlock loop via exec_block_plan_for when eligible and
// affine-index bounds hold. Returns 0 on success, 1 on runtime error, or -1
// to fall through to the VM's scalar loop.
[[gnu::noinline]] int32_t vm_run_block_for(const Module& m, uint32_t fn_idx,
                                           IrFrame& f, Skips skips,
                                           VmScratch& sc, OpId oi, int64_t lo,
                                           int64_t trip,
                                           BlockPlanCache* block_plans) {
  if (lo < std::numeric_limits<int32_t>::min() ||
      lo > std::numeric_limits<int32_t>::max() ||
      trip > (int64_t)std::numeric_limits<int32_t>::max() - lo + 1)
    return -1;
  const Function& fn = m.functions[fn_idx];
  const Op op = m.op(oi);
  // Built only without a cache: a gradient runs this for every block loop.
  std::optional<BlockPlanCache> local_cache;
  BlockPlanCache& cache = block_plans ? *block_plans : local_cache.emplace();
  const CachedBlockPlan& cp = find_or_plan_block_loop(m, fn, oi, op, cache);
  if (!cp.eligible) return -1;
  for (const auto& cc : cp.plan.contig_checks) {
    const int64_t size = m.types[cc.base].size();
    const int64_t first =
        cc.wrapped
            ? (int64_t)(int32_t)((uint32_t)(int32_t)lo + (uint32_t)cc.off)
            : lo + (int64_t)cc.off;
    if (size < trip || first < 0 || first > size - trip) return -1;
  }
  int64_t B = (cp.const_bounds && trip < 64) ? (trip & ~int64_t{3}) : 64;
  if (trip < kMinBlockTrips || trip < B) B = 0;
  const bool chunk_reduce = B == 64 && (op.law & kForChunkReduce) != 0;
  return exec_block_plan_for(m, fn_idx, f, skips, sc, block_plans, op, cp, lo,
                             trip, B, chunk_reduce);
}

}  // namespace

double reduce_row_value(ReduceOp op, uint8_t law, uint32_t aux, const double* x,
                        int64_t n) {
  return reduce_value(op, law, aux, x, n);
}
void reduce_row_pullback(ReduceOp op, const double* x, int64_t n, double y,
                         double t, double* c) {
  reduce_pullback(op, x, n, y, t, c);
}

void reduce_short_lse_fwd_kernel(KernelCtx& ctx) noexcept {
  ctx.out.data[0] = short_log_sum_exp(ctx.in[0].data, ctx.in[0].len);
}

void reduce_short_lse_bwd_kernel(KernelCtx& ctx) noexcept {
  double* c = ctx.in_adj[0].data;
  if (!c) return;
  const double* x = ctx.in[0].data;
  const int64_t n = ctx.in_adj[0].len;
  const double y = ctx.out.data[0];
  const double t = ctx.in[1].data[0];
  short_lse_row_pullback(x, n, y, t, c);
}

void reduce_plain_sum_fwd_kernel(KernelCtx& ctx) noexcept {
  const double* x = ctx.in[0].data;
  const int64_t n = ctx.in[0].len;
  double s = 0.0;
  for (int64_t k = 0; k < n; ++k) s += x[k];
  ctx.out.data[0] = s;
}

void reduce_sum_bwd_kernel(KernelCtx& ctx) noexcept {
  double* c = ctx.in_adj[0].data;
  if (!c) return;
  const int64_t n = ctx.in_adj[0].len;
  const double t = ctx.in[1].data[0];
  for (int64_t k = 0; k < n; ++k) c[k] += t;
}

void reduce_plain_max_fwd_kernel(KernelCtx& ctx) noexcept {
  ctx.out.data[0] = extremum_value(ctx.in[0].data, ctx.in[0].len, true, false);
}

void reduce_plain_min_fwd_kernel(KernelCtx& ctx) noexcept {
  ctx.out.data[0] = extremum_value(ctx.in[0].data, ctx.in[0].len, false, false);
}

void reduce_extrema_bwd_kernel(KernelCtx& ctx) noexcept {
  double* c = ctx.in_adj[0].data;
  if (!c) return;
  const double* x = ctx.in[0].data;
  const int64_t n = ctx.in_adj[0].len;
  const double y = ctx.out.data[0];
  const double t = ctx.in[1].data[0];
  for (int64_t k = 0; k < n; ++k) {
    const double xv = x[k];
    if (xv == y || (std::isnan(xv) && std::isnan(y))) {
      c[k] += t;
      break;
    }
  }
}

void reduce_generic_fwd_kernel(KernelCtx& ctx) noexcept {
  const auto op = static_cast<ReduceOp>(ctx.idata[0]);
  const auto law = static_cast<uint8_t>(ctx.idata[1]);
  const auto aux = static_cast<uint32_t>(ctx.idata[2]);
  ctx.out.data[0] = reduce_value(op, law, aux, ctx.in[0].data, ctx.in[0].len);
}

void reduce_generic_bwd_kernel(KernelCtx& ctx) noexcept {
  double* c = ctx.in_adj[0].data;
  if (!c) return;
  const auto op = static_cast<ReduceOp>(ctx.idata[0]);
  reduce_pullback(op, ctx.in[0].data, ctx.in_adj[0].len, ctx.out.data[0],
                  ctx.in[1].data[0], c);
}

uint64_t interp_block_runs() { return g_block_runs.load(); }

// ---------------------------------------------------------------------------
// Values filled once

// The outputs of Const and Arg ops whose vals slots hold a copy of the pool
// or the data that never changes: written by that op alone in the whole
// module (no other op output, no region argument), no other value of the
// module overlaps the slots, and no function has the value as a parameter
// or result, which the caller writes or reads. A Const must lie inside the
// pool, and an Arg inside the module's data. No op writes such slots (an op
// writes only its outputs, and a kernel only its outputs and adjoints), and
// the runner holds the module, its pool and its data as const. So the
// runner fills the slots once, on construction, and the interpreter skips
// their ops. An Arg is skipped only while the module's own data is bound:
// a caller that binds other data with set_data may change it in place
// between runs, so its Args copy it on every run.
//
// The JIT (jit_veclift.hpp) applies the same rule to values of two or
// more elements and reads them from the pool or the data
// on every run; these slots hold them for readers outside generated code.
struct InterpRunner::Prefill {
  struct Fill {
    int64_t off;
    int64_t len;
    uint32_t src;
  };
  std::vector<uint8_t> skip;    // per op, as Skips::skip
  std::vector<int32_t> source;  // per value, as Skips::source
  std::vector<Fill> args;
  // The module's data while it is bound and the Args' slots hold it; null
  // otherwise.
  const double* data = nullptr;
};

// Per op of `m`: 1 for a Const and 2 for an Arg whose output the rule above
// lets a runner fill once; 0 otherwise. Empty when there is none.
std::vector<uint8_t> fill_once_ops(const Module& m) {
  const size_t nv = m.types.size();
  // Walk only reachable ops in m.functions: m.ops is append-only and retains
  // superseded ops (for example, a Gather constant-folded into a Const).
  std::vector<OpId> live_ops;
  std::vector<uint8_t> live_val(nv, 0);
  auto mark_val = [&](ValueId v) {
    if (v.v < nv) live_val[v.v] = 1;
  };
  std::vector<RegionId> stack;
  std::vector<uint8_t> seen_reg(m.regions.size(), 0);
  for (const Function& f : m.functions) {
    for (ValueId p : f.params) mark_val(p);
    for (ValueId r : f.results) mark_val(r);
    if (f.body.valid() && !seen_reg[f.body.v]) {
      seen_reg[f.body.v] = 1;
      stack.push_back(f.body);
    }
  }
  while (!stack.empty()) {
    const Region& r = m.region(stack.back());
    stack.pop_back();
    for (ValueId a : r.args) mark_val(a);
    for (OpId oi : r.ops) {
      live_ops.push_back(oi);
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) mark_val(m.in(op, k));
      for (int k = 0; k < op.n_out; ++k) mark_val(m.out(op, k));
      for (int k = 0; k < op.n_regions; ++k) {
        const RegionId cr = op.region_id(k);
        if (cr.valid() && !seen_reg[cr.v]) {
          seen_reg[cr.v] = 1;
          stack.push_back(cr);
        }
      }
    }
  }

  // 0 = unseen, 1 = all writers are identical Const ops,
  // 2 = all writers are identical Arg ops, 3 = disqualified.
  std::vector<uint8_t> state(nv, 0);
  std::vector<uint32_t> aux(nv, 0);
  auto disqualify = [&](ValueId v) {
    if (v.v < nv) state[v.v] = 3;
  };
  for (OpId oi : live_ops) {
    const Op op = m.op(oi);
    if ((op.kind == OpKind::Const || op.kind == OpKind::Arg) && op.n_out == 1) {
      const ValueId y = m.out(op, 0);
      if (y.v < nv) {
        const uint8_t want = op.kind == OpKind::Const ? 1 : 2;
        if (state[y.v] == 0) {
          state[y.v] = want;
          aux[y.v] = op.aux;
        } else if (state[y.v] != want || aux[y.v] != op.aux) {
          state[y.v] = 3;
        }
      }
      continue;
    }
    for (int k = 0; k < op.n_out; ++k) disqualify(m.out(op, k));
  }
  for (size_t ri = 0; ri < m.regions.size(); ++ri) {
    if (!seen_reg[ri]) continue;
    for (ValueId a : m.regions[ri].args) disqualify(a);
  }
  for (const Function& f : m.functions) {
    for (ValueId p : f.params) disqualify(p);
    for (ValueId r : f.results) disqualify(r);
  }
  // Values that share a slot with another live value.
  std::vector<uint32_t> by_start;
  for (uint32_t v = 0; v < (uint32_t)nv; ++v)
    if (live_val[v] && m.types[v].size() > 0 && m.val_offset[v] >= 0)
      by_start.push_back(v);
  std::sort(by_start.begin(), by_start.end(), [&](uint32_t a, uint32_t b) {
    return m.val_offset[a] < m.val_offset[b];
  });
  std::vector<uint8_t> overlaps(nv, 0);
  int64_t reach = std::numeric_limits<int64_t>::min();
  for (size_t i = 0; i < by_start.size(); ++i) {
    const uint32_t v = by_start[i];
    const int64_t off = m.val_offset[v], end = off + m.types[v].size();
    if (off < reach ||
        (i + 1 < by_start.size() && m.val_offset[by_start[i + 1]] < end))
      overlaps[v] = 1;
    reach = std::max(reach, end);
  }
  std::vector<uint8_t> skip;
  for (OpId oi : live_ops) {
    const Op op = m.op(oi);
    if ((op.kind != OpKind::Const && op.kind != OpKind::Arg) || op.n_out != 1)
      continue;
    const ValueId y = m.out(op, 0);
    if (y.v >= nv || (state[y.v] != 1 && state[y.v] != 2)) continue;
    const int64_t len = m.types[y.v].size();
    if (len < 1 || m.val_offset[y.v] < 0 || overlaps[y.v] ||
        m.val_offset[y.v] + len > m.n_vals)
      continue;
    if (op.kind == OpKind::Const &&
        (int64_t)op.aux + len > (int64_t)m.pool.size())
      continue;
    if (skip.empty()) skip.assign(m.num_ops(), 0);
    skip[oi.v] = state[y.v];
  }
  return skip;
}

void InterpRunner::fill_args() {
  Prefill& p = *prefill_;
  const bool own = frame_.data && frame_.data == m_.data_pool.data();
  // Filled again whenever the module's data comes back: while other data
  // was bound, the Arg ops copied that data into these slots.
  if (own)
    for (const Prefill::Fill& a : p.args)
      std::memcpy(vals_.data() + a.off, frame_.data + a.src,
                  (size_t)a.len * sizeof(double));
  p.data = own ? frame_.data : nullptr;
}

// ---------------------------------------------------------------------------
// Flat pre-decoded bytecode VM
//
// Lowers verified StanLIR-Core functions into a flat array of fixed-width
// monomorphic instructions with pre-resolved vals/adj offsets, pre-bound
// kernel call descriptors, and flattened control-flow jumps. Rare or
// dynamic-shape ops emit VmOp::FallbackOp referencing their original OpId and
// run through ColdCtx.

namespace {

enum class VmOp : uint8_t {
  Halt = 0,
  FallbackOp,
  Fail,  // throws vm_fail_message(flags): malformed control flow
  // Constants & copies
  ConstS,
  ConstV,
  ArgCopy,
  SCopy,
  VCopy,
  Broadcast,
  AssignParallel,
  // Scalar unary
  SNeg,
  SExp,
  SLog,
  SSqrt,
  SSquare,
  SInv,
  SFabs,
  SInvLogit,
  SLog1pExp,
  SLgamma,
  SLog1p,
  SLog1m,
  SNot,
  SUnaryGen,
  // Vector unary
  VUnary,
  // Scalar binary
  SAdd,
  SSub,
  SMul,
  SDiv,
  SPow,
  SBinGen,
  // Vector binary (same-len and broadcast)
  VAdd,
  VSub,
  VMul,
  VDiv,
  VBinGen,
  // Ternary
  SFmaStd,
  SFmaContracted,
  SLogMix,
  VFma,
  // Comparisons & select & casts
  SLt,
  SLe,
  SGt,
  SGe,
  SEq,
  SNe,
  VCmp,
  SSelect,
  VSelect,
  SCastI1,
  SCastI32,
  // Indexing & gather
  Extract1D,
  Extract2D,
  Insert1DInPlace,
  GatherRun,
  Gather,
  CheckIndex,
  // Target
  TargetAddS,
  TargetAddSComp,
  TargetAddV,
  TargetAddVComp,
  TargetAddCapture,
  // Tape
  TapePushF64S,
  TapePushF64V,
  TapeCheckF64,
  TapePopF64S,
  TapePopF64V,
  TapeReadF64S,
  TapeReadF64V,
  TapePushBit,
  TapePushBitConst,
  TapePopBit,
  TapeReadBit,
  TapePushTrip,
  TapePopTrip,
  TapeReadTrip,
  // Adjoint zero / read
  AdjZeroPrefix,
  AdjZeroS,
  AdjZeroV,
  AdjReadS,
  AdjReadV,
  AdjRead1D,
  // Adjoint accumulate
  AdjWholeS,
  AdjWholeSOw,
  AdjWholeV,
  AdjWholeSum,
  AdjWholeBcast,
  AdjLpS,
  AdjLpSOw,
  AdjLpV,
  AdjIndex1D,
  AdjUnaryNegS,
  AdjUnaryExpS,
  AdjUnaryLogS,
  AdjUnarySquareS,
  AdjUnarySqrtS,
  AdjUnaryGenS,
  AdjUnaryV,
  AdjBinAddS,
  AdjBinSubS,
  AdjBinMulS,
  AdjBinGen,
  AdjFmaRule,
  AdjFmaFold,
  // Kernels
  CallKernelNoexceptFwd,
  CallKernelNoexceptBwd,
  CallKernelFwd,
  CallKernelBwd,
  DensityBwd,
  // Control flow
  Jump,
  JumpIfZero,
  ForBlockCheck,
  ForChunk,
  ForFwdInit,
  ForFwdNext,
  ForPushTrip,
  ForRevInit,
  ForRevNext,
  WhileInit,
  WhileInc,
  Count_
};

struct VmInst {
  uint8_t op = 0;
  uint8_t flags = 0;
  uint16_t aux = 0;
  uint32_t a = 0;
  uint32_t b = 0;
  uint32_t c = 0;
  uint32_t d = 0;
  uint32_t e = 0;
};
static_assert(sizeof(VmInst) == 24, "VmInst must stay compact (24 bytes)");

struct VmCopyPair {
  uint32_t src;
  uint32_t dst;
  uint32_t len;
};

using namespace vmvec;

struct VmDensityArg {
  uint32_t adj_off;
  uint32_t len;
  // 64 bits: a kernel that repeats one operand can need more scratch than
  // the frame has values.
  int64_t scratch_off;
};

struct VmDensityBwd {
  int64_t scratch_len;
  uint32_t out_adj_off;  // kNone if inactive
  uint32_t first_arg;
  uint32_t n_args;
  uint8_t is_read;
  uint8_t ow;
};

struct VmKernelCall {
  KernelCtx* ctx;
  KernelFn fn;
  const KernelSite* site;
  const int32_t* idata;
  int64_t n_idata;
  KernelState* state;
  int64_t scratch_len;
  Desc in[6];
  Desc in_adj[6];
  Desc out;
  Desc out2;
  Desc out_adj_vec;
  const double* out_adj_ptr;
  const double* out2_adj_ptr;
  uint8_t unit_seed;
  uint8_t n_in;
  uint8_t save_or_read;  // ForwardSaveScratch / BackwardRead
};

struct VmFunc {
  static constexpr uint32_t kInlineCap = 8;
  VmInst inline_code[kInlineCap];
  uint32_t inline_len = 0;
  bool spilled = false;
  std::vector<VmInst> code;
  std::vector<VmCopyPair> copy_pairs;
  std::vector<VmBinRule> bin_rules;
  std::vector<VmFmaRule> fma_rules;
  std::vector<VmFmaFoldRule> fma_fold_rules;
  std::vector<VmUnaryVRule> unary_v_rules;
  std::vector<VmDensityArg> density_args;
  std::vector<VmDensityBwd> density_bwds;
  std::vector<VmKernelCall> kernels;
  // The bodies of the kForChunkReduce loops that VmOp::ForChunk runs,
  // compiled with their TargetAdds recording into VmScratch::capture, and
  // the offset of each loop's induction variable.
  struct ChunkLoop {
    std::unique_ptr<VmFunc> body;
    uint32_t iv;
  };
  std::vector<ChunkLoop> chunk_loops;
  const double* bound_data = nullptr;

  const VmInst* code_data() const {
    return spilled ? code.data() : inline_code;
  }
};

enum class VmFail : uint8_t { YieldArity, WhileCondition };

const char* vm_fail_message(uint8_t why) {
  return (VmFail)why == VmFail::WhileCondition
             ? "StanLIR: while condition"
             : "StanLIR: yield arity mismatch";
}

inline int64_t vm_checked_index(double raw, int64_t size) {
  if (raw >= 0.0 && raw < (double)size) [[likely]] {
    const int64_t i = (int64_t)raw;
    if ((double)i == raw) [[likely]]
      return i;
  }
  return checked_index(raw, size);
}

class VmCompiler {
 public:
  // `capture`: the body of a kForChunkReduce loop for vm_run_chunk_for,
  // whose TargetAdds record into VmScratch::capture.
  VmCompiler(const Module& m, const Function& fn, IrFrame& f, Skips skips,
             BlockPlanCache* block_plans = nullptr, bool capture = false)
      : m_(m),
        fn_(fn),
        f_(f),
        skips_(skips),
        block_plans_(block_plans),
        capture_(capture) {
    // Instructions hold value and adjoint offsets in 32 bits.
    if (m.n_vals > (int64_t)kNone || fn.n_adj > (int64_t)kNone)
      throw std::length_error(
          "StanLIR: the interpreter takes at most 2^32 - 1 values and "
          "adjoints");
  }

  void compile_into(VmFunc& out) {
    vm_ = &out;
    vm_->bound_data = f_.data;
    const size_t est = m_.region(fn_.body).ops.size() + 1;
    reserve_hint_ = est + 16;
    if (est > VmFunc::kInlineCap) {
      vm_->code.reserve(reserve_hint_);
      vm_->spilled = true;
    }
    OpId y;
    compile_region(m_.region(fn_.body), y);
    emit(VmOp::Halt);
  }

  std::unique_ptr<VmFunc> compile() {
    auto out = std::make_unique<VmFunc>();
    compile_into(*out);
    return out;
  }

  void compile_single_op_into(OpId oi, VmFunc& out) {
    vm_ = &out;
    vm_->bound_data = f_.data;
    reserve_hint_ = VmFunc::kInlineCap;
    compile_op(oi, m_.op(oi));
    emit(VmOp::Halt);
  }

  void compile_region_into(const Region& r, VmFunc& out) {
    vm_ = &out;
    vm_->bound_data = f_.data;
    const size_t est = r.ops.size() + 1;
    reserve_hint_ = est + 8;
    if (est > VmFunc::kInlineCap) {
      vm_->code.reserve(reserve_hint_);
      vm_->spilled = true;
    }
    OpId y;
    compile_region(r, y);
    emit(VmOp::Halt);
  }

 private:
  uint32_t voff(ValueId v) const { return (uint32_t)m_.val_offset[v.v]; }
  int64_t vlen(ValueId v) const { return m_.types[v.v].size(); }
  bool has_cell(ValueId v) const {
    return v.v < fn_.val_to_adj_cell.size() &&
           fn_.val_to_adj_cell[v.v] != kNone;
  }
  uint32_t coff(ValueId v) const {
    return (uint32_t)fn_.adj_cell_offset[fn_.val_to_adj_cell[v.v]];
  }
  uint32_t comp_off(ValueId v) const {
    if (fn_.comp_cell.empty() || v.v >= fn_.val_to_adj_cell.size())
      return kNone;
    const uint32_t cell = fn_.val_to_adj_cell[v.v];
    if (cell == kNone || cell >= fn_.comp_cell.size()) return kNone;
    const uint32_t comp = fn_.comp_cell[cell];
    return comp == kNone ? kNone : (uint32_t)fn_.adj_cell_offset[comp];
  }
  double* kptr(ValueId v) const {
    if (v.v < skips_.n_source && skips_.source[v.v] >= 0) {
      const Op sop = m_.op(OpId{(uint32_t)skips_.source[v.v]});
      const double* pool =
          f_.pool ? f_.pool : (m_.pool.empty() ? nullptr : m_.pool.data());
      const double* base = sop.kind == OpKind::Const ? pool : f_.data;
      if (base) return const_cast<double*>(base + sop.aux);
    }
    return f_.vals + m_.val_offset[v.v];
  }
  bool filled_const(OpId oi) const {
    return oi.v < skips_.n && skips_.skip[oi.v] == 1;
  }
  bool filled_arg(OpId oi) const {
    return f_.data != nullptr && f_.data == skips_.data && oi.v < skips_.n &&
           skips_.skip[oi.v] == 2;
  }
  static bool ranges_overlap(uint32_t a0, int64_t alen, uint32_t b0,
                             int64_t blen) {
    return (int64_t)a0 < (int64_t)b0 + blen && (int64_t)b0 < (int64_t)a0 + alen;
  }

  uint32_t code_size() const {
    return vm_->spilled ? (uint32_t)vm_->code.size() : vm_->inline_len;
  }
  VmInst& inst_at(uint32_t pc) {
    return vm_->spilled ? vm_->code[pc] : vm_->inline_code[pc];
  }

  uint32_t emit(VmOp op, uint8_t flags = 0, uint16_t aux = 0, uint32_t a = 0,
                uint32_t b = 0, uint32_t c = 0, uint32_t d = 0,
                uint32_t e = 0) {
    const VmInst inst{(uint8_t)op, flags, aux, a, b, c, d, e};
    if (!vm_->spilled && vm_->inline_len < VmFunc::kInlineCap) {
      const uint32_t pc = vm_->inline_len++;
      vm_->inline_code[pc] = inst;
      return pc;
    }
    if (!vm_->spilled) {
      vm_->code.reserve(std::max<size_t>(16, reserve_hint_));
      vm_->code.assign(vm_->inline_code, vm_->inline_code + vm_->inline_len);
      vm_->spilled = true;
    }
    const uint32_t pc = (uint32_t)vm_->code.size();
    vm_->code.push_back(inst);
    return pc;
  }

  void emit_fallback(OpId oi) { emit(VmOp::FallbackOp, 0, 0, oi.v); }
  void emit_fail(VmFail why) { emit(VmOp::Fail, (uint8_t)why); }

  bool region_has_loop(const Region& r) const {
    for (OpId oi : r.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::For || op.kind == OpKind::While) return true;
      for (int k = 0; k < op.n_regions; ++k)
        if (region_has_loop(m_.region(op, k))) return true;
    }
    return false;
  }

  void emit_assign(const ValueId* src, const ValueId* dst, size_t n,
                   bool parallel) {
    if (n == 0) return;
    if (parallel && n > 1) {
      // Check if any dst overlaps a later src.
      bool overlap = false;
      for (size_t j = 0; j < n && !overlap; ++j) {
        const uint32_t d0 = voff(dst[j]);
        const uint32_t s0 = voff(src[j]);
        if (d0 == s0) continue;
        const int64_t dlen = vlen(dst[j]);
        for (size_t k = j + 1; k < n; ++k) {
          const uint32_t sk = voff(src[k]);
          const int64_t slen = vlen(src[k]);
          if (sk < d0 + dlen && d0 < sk + slen) {
            overlap = true;
            break;
          }
        }
      }
      if (overlap) {
        const uint32_t first = (uint32_t)vm_->copy_pairs.size();
        uint32_t count = 0;
        for (size_t k = 0; k < n; ++k) {
          const uint32_t s = voff(src[k]), d = voff(dst[k]);
          if (s != d) {
            vm_->copy_pairs.push_back({s, d, (uint32_t)vlen(dst[k])});
            ++count;
          }
        }
        if (count > 0) emit(VmOp::AssignParallel, 0, 0, first, count);
        return;
      }
    }
    for (size_t k = 0; k < n; ++k) {
      const uint32_t s = voff(src[k]), d = voff(dst[k]);
      if (s == d) continue;
      const int64_t len = vlen(dst[k]);
      if (len == 1)
        emit(VmOp::SCopy, 0, 0, d, s);
      else if (len > 1)
        emit(VmOp::VCopy, 0, 0, d, s, (uint32_t)len);
    }
  }

  void compile_region(const Region& r, OpId& yield) {
    yield = OpId{};
    for (OpId oi : r.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Yield) {
        yield = oi;
        return;
      }
      compile_op(oi, op);
    }
  }

  void compile_op(OpId oi, const Op& op) { compile_op_body(oi, op); }

  void compile_op_body(OpId oi, const Op& op) {
    switch (op.kind) {
      case OpKind::Const: {
        if (filled_const(oi)) return;
        const ValueId y = m_.out(op);
        const int64_t len = vlen(y);
        if (len == 1)
          emit(VmOp::ConstS, 0, 0, voff(y), op.aux);
        else if (len > 1)
          emit(VmOp::ConstV, 0, 0, voff(y), op.aux, (uint32_t)len);
        return;
      }
      case OpKind::Arg: {
        if (filled_arg(oi)) return;
        const ValueId y = m_.out(op);
        if (const int64_t len = vlen(y); len > 0)
          emit(VmOp::ArgCopy, 0, 0, voff(y), op.aux, (uint32_t)len);
        return;
      }
      case OpKind::Unary: {
        const ValueId x = m_.in(op, 0), y = m_.out(op);
        const int64_t len = vlen(y);
        const uint32_t yo = voff(y), xo = voff(x);
        if (len == 1) {
          switch ((UnaryOp)op.sub) {
            case UnaryOp::Neg:
              emit(VmOp::SNeg, 0, 0, yo, xo);
              return;
            case UnaryOp::Exp:
              emit(VmOp::SExp, 0, 0, yo, xo);
              return;
            case UnaryOp::Log:
              emit(VmOp::SLog, 0, 0, yo, xo);
              return;
            case UnaryOp::Sqrt:
              emit(VmOp::SSqrt, 0, 0, yo, xo);
              return;
            case UnaryOp::Square:
              emit(VmOp::SSquare, 0, 0, yo, xo);
              return;
            case UnaryOp::Inv:
              emit(VmOp::SInv, 0, 0, yo, xo);
              return;
            case UnaryOp::Fabs:
              emit(VmOp::SFabs, 0, 0, yo, xo);
              return;
            case UnaryOp::InvLogit:
              emit(VmOp::SInvLogit, 0, 0, yo, xo);
              return;
            case UnaryOp::Log1pExp:
              emit(VmOp::SLog1pExp, 0, 0, yo, xo);
              return;
            case UnaryOp::Lgamma:
              emit(VmOp::SLgamma, 0, 0, yo, xo);
              return;
            case UnaryOp::Log1p:
              emit(VmOp::SLog1p, 0, (uint16_t)op.aux, yo, xo);
              return;
            case UnaryOp::Log1m:
              emit(VmOp::SLog1m, 0, 0, yo, xo);
              return;
            case UnaryOp::Not:
              emit(VmOp::SNot, 0, 0, yo, xo);
              return;
            default:
              emit(VmOp::SUnaryGen, (uint8_t)op.sub, 0, yo, xo, op.aux);
              return;
          }
        }
        const uint16_t alias = ranges_overlap(yo, len, xo, vlen(x)) ? 1u : 0u;
        emit(VmOp::VUnary, (uint8_t)op.sub, alias, yo, xo, (uint32_t)len,
             op.aux);
        return;
      }
      case OpKind::Binary: {
        const ValueId a = m_.in(op, 0), b = m_.in(op, 1), y = m_.out(op);
        const int64_t len = vlen(y);
        const uint32_t yo = voff(y), ao = voff(a), bo = voff(b);
        if (len == 1) {
          switch ((BinaryOp)op.sub) {
            case BinaryOp::Add:
              emit(VmOp::SAdd, 0, 0, yo, ao, bo);
              return;
            case BinaryOp::Sub:
              emit(VmOp::SSub, 0, 0, yo, ao, bo);
              return;
            case BinaryOp::Mul:
              emit(VmOp::SMul, 0, 0, yo, ao, bo);
              return;
            case BinaryOp::Div:
              emit(VmOp::SDiv, 0, 0, yo, ao, bo);
              return;
            case BinaryOp::Pow:
              emit(VmOp::SPow, 0, 0, yo, ao, bo);
              return;
            default:
              emit(VmOp::SBinGen, (uint8_t)op.sub, 0, yo, ao, bo);
              return;
          }
        }
        const int64_t la = vlen(a), lb = vlen(b);
        const uint8_t sa = la == 1 ? 0 : 1;
        const uint8_t sb = lb == 1 ? 0 : 1;
        const uint8_t alias =
            (ranges_overlap(yo, len, ao, la) || ranges_overlap(yo, len, bo, lb))
                ? 4u
                : 0u;
        const uint8_t strides = (uint8_t)((sa << 1) | sb | alias);
        switch ((BinaryOp)op.sub) {
          case BinaryOp::Add:
            emit(VmOp::VAdd, strides, 0, yo, ao, bo, (uint32_t)len);
            return;
          case BinaryOp::Sub:
            emit(VmOp::VSub, strides, 0, yo, ao, bo, (uint32_t)len);
            return;
          case BinaryOp::Mul:
            emit(VmOp::VMul, strides, 0, yo, ao, bo, (uint32_t)len);
            return;
          case BinaryOp::Div:
            emit(VmOp::VDiv, strides, 0, yo, ao, bo, (uint32_t)len);
            return;
          default:
            emit(VmOp::VBinGen, (uint8_t)op.sub, (uint16_t)((sa << 1) | sb), yo,
                 ao, bo, (uint32_t)len);
            return;
        }
      }
      case OpKind::Ternary: {
        const ValueId a = m_.in(op, 0), b = m_.in(op, 1), c = m_.in(op, 2),
                      y = m_.out(op);
        const int64_t len = vlen(y);
        const bool mix = (TernaryOp)op.sub == TernaryOp::LogMix;
        if (len == 1) {
          if (mix) {
            emit(VmOp::SLogMix, 0, 0, voff(y), voff(a), voff(b), voff(c));
          } else if (op.aux & kFmaContracted) {
            emit(VmOp::SFmaContracted, (uint8_t)op.aux, 0, voff(y), voff(a),
                 voff(b), voff(c));
          } else {
            emit(VmOp::SFmaStd, 0, 0, voff(y), voff(a), voff(b), voff(c));
          }
          return;
        }
        if (!mix) {
          const int64_t la = vlen(a), lb = vlen(b), lc = vlen(c);
          const uint32_t yo = voff(y), ao = voff(a), bo = voff(b), co = voff(c);
          const uint8_t sa = la == 1 ? 0 : 1;
          const uint8_t sb = lb == 1 ? 0 : 1;
          const uint8_t sc = lc == 1 ? 0 : 1;
          const uint16_t alias = (ranges_overlap(yo, len, ao, la) ||
                                  ranges_overlap(yo, len, bo, lb) ||
                                  ranges_overlap(yo, len, co, lc))
                                     ? 8u
                                     : 0u;
          const uint16_t strides =
              (uint16_t)((sa << 2) | (sb << 1) | sc | alias);
          emit(VmOp::VFma, (uint8_t)op.aux, strides, yo, ao, bo, co,
               (uint32_t)len);
          return;
        }
        emit_fallback(oi);
        return;
      }
      case OpKind::Cmp: {
        const ValueId a = m_.in(op, 0), b = m_.in(op, 1), y = m_.out(op);
        const int64_t len = vlen(y);
        const uint32_t yo = voff(y), ao = voff(a), bo = voff(b);
        if (len == 1) {
          switch ((CmpOp)op.sub) {
            case CmpOp::Lt:
              emit(VmOp::SLt, 0, 0, yo, ao, bo);
              return;
            case CmpOp::Le:
              emit(VmOp::SLe, 0, 0, yo, ao, bo);
              return;
            case CmpOp::Gt:
              emit(VmOp::SGt, 0, 0, yo, ao, bo);
              return;
            case CmpOp::Ge:
              emit(VmOp::SGe, 0, 0, yo, ao, bo);
              return;
            case CmpOp::Eq:
              emit(VmOp::SEq, 0, 0, yo, ao, bo);
              return;
            case CmpOp::Ne:
              emit(VmOp::SNe, 0, 0, yo, ao, bo);
              return;
            default:
              emit_fallback(oi);
              return;
          }
        }
        const uint8_t sa = vlen(a) == 1 ? 0 : 1;
        const uint8_t sb = vlen(b) == 1 ? 0 : 1;
        emit(VmOp::VCmp, (uint8_t)op.sub, (uint16_t)((sa << 1) | sb), yo, ao,
             bo, (uint32_t)len);
        return;
      }
      case OpKind::Select: {
        const ValueId c = m_.in(op, 0), a = m_.in(op, 1), b = m_.in(op, 2),
                      y = m_.out(op);
        const int64_t len = vlen(y);
        if (len == 1) {
          emit(VmOp::SSelect, 0, 0, voff(y), voff(c), voff(a), voff(b));
          return;
        }
        const uint8_t sc = vlen(c) == 1 ? 0 : 1;
        const uint8_t sa = vlen(a) == 1 ? 0 : 1;
        const uint8_t sb = vlen(b) == 1 ? 0 : 1;
        emit(VmOp::VSelect, (uint8_t)((sc << 2) | (sa << 1) | sb), 0, voff(y),
             voff(c), voff(a), voff(b), (uint32_t)len);
        return;
      }
      case OpKind::Cast: {
        const ValueId x = m_.in(op, 0), y = m_.out(op);
        const int64_t len = vlen(y);
        if (len == 1) {
          switch ((CastOp)op.sub) {
            case CastOp::ToF64:
              if (voff(y) != voff(x)) emit(VmOp::SCopy, 0, 0, voff(y), voff(x));
              return;
            case CastOp::ToI1:
              emit(VmOp::SCastI1, 0, 0, voff(y), voff(x));
              return;
            case CastOp::ToI32:
              emit(VmOp::SCastI32, 0, 0, voff(y), voff(x));
              return;
            default:
              break;
          }
        }
        emit_fallback(oi);
        return;
      }
      case OpKind::Extract: {
        const ValueId x = m_.in(op, 0), y = m_.out(op);
        const Type& t = m_.type(x);
        if (op.n_in == 2 && (t.rank == 1 || vlen(m_.in(op, 1)) == 1)) {
          emit(VmOp::Extract1D, 0, 0, voff(y), voff(x), voff(m_.in(op, 1)),
               (uint32_t)t.size());
          return;
        }
        if (op.n_in == 3 && t.rank == 2 && t.dims[0] <= UINT16_MAX &&
            t.dims[1] <= UINT16_MAX) {
          emit(VmOp::Extract2D, 0, (uint16_t)t.dims[1], voff(y), voff(x),
               voff(m_.in(op, 1)), voff(m_.in(op, 2)), (uint32_t)t.dims[0]);
          return;
        }
        emit_fallback(oi);
        return;
      }
      case OpKind::Insert: {
        const ValueId x = m_.in(op, 0), v = m_.in(op, op.n_in - 1),
                      y = m_.out(op);
        const Type& t = m_.type(x);
        if (!(op.law & (kInsertRun | kInsertSaveOld)) && op.n_in == 3 &&
            t.rank == 1 && m_.type(m_.in(op, 1)).rank == 0 &&
            voff(y) == voff(x)) {
          emit(VmOp::Insert1DInPlace, 0, 0, voff(x), voff(m_.in(op, 1)),
               voff(v), (uint32_t)t.size());
          return;
        }
        emit_fallback(oi);
        return;
      }
      case OpKind::Gather: {
        const ValueId x = m_.in(op, 0), idx = m_.in(op, 1), y = m_.out(op);
        emit((op.law & kGatherRun) ? VmOp::GatherRun : VmOp::Gather, 0, 0,
             voff(y), voff(x), voff(idx), (uint32_t)vlen(x), (uint32_t)vlen(y));
        return;
      }
      case OpKind::Broadcast: {
        const ValueId x = m_.in(op, 0), y = m_.out(op);
        emit(VmOp::Broadcast, 0, 0, voff(y), voff(x), (uint32_t)vlen(y));
        return;
      }
      case OpKind::Reshape: {
        const ValueId x = m_.in(op, 0), y = m_.out(op);
        const int64_t len = vlen(y);
        if (vlen(x) != len) {
          emit_fallback(oi);
          return;
        }
        if (voff(x) == voff(y)) return;
        if (len == 1)
          emit(VmOp::SCopy, 0, 0, voff(y), voff(x));
        else if (len > 1)
          emit(VmOp::VCopy, 0, 0, voff(y), voff(x), (uint32_t)len);
        return;
      }
      case OpKind::TargetAdd: {
        const ValueId x = m_.in(op, 0);
        const int64_t len = vlen(x);
        const bool comp = (op.flags & kCompensated) != 0;
        if (capture_)
          emit(VmOp::TargetAddCapture, comp ? 1 : 0, 0, voff(x), (uint32_t)len,
               oi.v);
        else if (len == 1)
          emit(comp ? VmOp::TargetAddSComp : VmOp::TargetAddS, 0, 0, voff(x));
        else
          emit(comp ? VmOp::TargetAddVComp : VmOp::TargetAddV, 0, 0, voff(x),
               (uint32_t)len);
        return;
      }
      case OpKind::CheckIndex: {
        const uint32_t out_o = op.n_out > 0 ? voff(m_.out(op, 0)) : kNone;
        emit(VmOp::CheckIndex, 0, (uint16_t)op.sub, voff(m_.in(op, 0)), out_o,
             op.aux, op.sub);
        return;
      }
      case OpKind::TapePushF64: {
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId x = m_.in(op, k);
          const int64_t len = vlen(x);
          if (len == 1)
            emit(VmOp::TapePushF64S, 0, 0, voff(x));
          else if (len > 0)
            emit(VmOp::TapePushF64V, 0, 0, voff(x), (uint32_t)len);
        }
        return;
      }
      case OpKind::TapePopF64:
      case OpKind::TapeReadF64: {
        const bool read = op.kind == OpKind::TapeReadF64;
        if (op.n_out > 1) {
          int64_t total = 0;
          for (int k = 0; k < op.n_out; ++k) total += vlen(m_.out(op, k));
          if (total > 0)
            emit(VmOp::TapeCheckF64, read ? 1 : 0, 0, (uint32_t)total);
        }
        for (int k = op.n_out - 1; k >= 0; --k) {
          const ValueId y = m_.out(op, k);
          const int64_t len = vlen(y);
          if (len == 1)
            emit(read ? VmOp::TapeReadF64S : VmOp::TapePopF64S, 0, 0, voff(y));
          else if (len > 0)
            emit(read ? VmOp::TapeReadF64V : VmOp::TapePopF64V, 0, 0, voff(y),
                 (uint32_t)len);
        }
        return;
      }
      case OpKind::TapePushBit:
        emit(VmOp::TapePushBit, 0, 0, voff(m_.in(op, 0)));
        return;
      case OpKind::TapePopBit:
        emit(VmOp::TapePopBit, 0, 0, voff(m_.out(op)));
        return;
      case OpKind::TapeReadBit:
        emit(VmOp::TapeReadBit, 0, 0, voff(m_.out(op)));
        return;
      case OpKind::TapePushTrip:
        emit(VmOp::TapePushTrip, 0, 0, voff(m_.in(op, 0)));
        return;
      case OpKind::TapePopTrip:
        emit(VmOp::TapePopTrip, 0, 0, voff(m_.out(op)));
        return;
      case OpKind::TapeReadTrip:
        emit(VmOp::TapeReadTrip, 0, 0, voff(m_.out(op)));
        return;
      case OpKind::AdjZero: {
        if (op.law & kAdjZeroPrefix) {
          if (op.aux > 0) emit(VmOp::AdjZeroPrefix, 0, 0, op.aux);
          return;
        }
        const ValueId v = m_.in(op, 0);
        if (op.n_in == 1 && has_cell(v)) {
          const int64_t len = vlen(v);
          if (len == 1)
            emit(VmOp::AdjZeroS, 0, 0, coff(v));
          else if (len > 1)
            emit(VmOp::AdjZeroV, 0, 0, coff(v), (uint32_t)len);
          return;
        }
        emit_fallback(oi);
        return;
      }
      case OpKind::AdjRead: {
        const ValueId v = m_.in(op, 0), y = m_.out(op);
        if (!has_cell(v)) {
          emit_fallback(oi);
          return;
        }
        if (op.n_in == 1) {
          const int64_t len = vlen(y);
          if (len == 1)
            emit(VmOp::AdjReadS, 0, 0, voff(y), coff(v));
          else if (len > 1)
            emit(VmOp::AdjReadV, 0, 0, voff(y), coff(v), (uint32_t)len);
          return;
        }
        if (op.n_in == 2 && (m_.type(v).rank == 1 || vlen(m_.in(op, 1)) == 1)) {
          emit(VmOp::AdjRead1D, 0, 0, voff(y), coff(v), voff(m_.in(op, 1)),
               (uint32_t)vlen(v));
          return;
        }
        emit_fallback(oi);
        return;
      }
      case OpKind::AdjAccum:
        compile_adj_accum(oi, op);
        return;
      case OpKind::CallKernel:
      case OpKind::Rng:
        compile_kernel(oi, op);
        return;
      case OpKind::If:
        compile_if(oi, op);
        return;
      case OpKind::For:
        compile_for(oi, op);
        return;
      case OpKind::While:
        compile_while(oi, op);
        return;
      case OpKind::Yield:
        return;
      default:
        emit_fallback(oi);
        return;
    }
  }

  void compile_adj_accum(OpId oi, const Op& op) {
    if (op.flags & kCompensated) {
      if ((AdjMode)op.sub == AdjMode::TernaryRule &&
          (TernaryOp)(op.aux & 0xFFFFu) != TernaryOp::LogMix) {
        const ValueId da = m_.in(op, 0), db = m_.in(op, 1), dc = m_.in(op, 2);
        const ValueId a = m_.in(op, 3), b = m_.in(op, 4), c = m_.in(op, 5),
                      seed = m_.in(op, 7);
        const bool act_a = ((op.aux >> 16) & 1u) != 0;
        const bool act_b = ((op.aux >> 17) & 1u) != 0;
        const bool act_c = ((op.aux >> 18) & 1u) != 0;
        if ((!act_a || has_cell(da)) && (!act_b || has_cell(db)) &&
            (!act_c || has_cell(dc))) {
          const uint32_t ca = act_a ? coff(da) : kNone;
          const uint32_t cb = act_b ? coff(db) : kNone;
          const uint32_t cc = act_c ? coff(dc) : kNone;
          const uint32_t ea = act_a ? comp_off(da) : kNone;
          const uint32_t eb = act_b ? comp_off(db) : kNone;
          const uint32_t ec = act_c ? comp_off(dc) : kNone;
          const bool distinct = (ca == kNone || (ca != cb && ca != cc)) &&
                                (cb == kNone || cb != cc);
          if (distinct) {
            const uint8_t fl =
                (uint8_t)(((op.aux & kRuleNegProduct) ? 1u : 0u) |
                          ((op.aux & kRuleNegAddend) ? 2u : 0u));
            const uint32_t idx = (uint32_t)vm_->fma_fold_rules.size();
            vm_->fma_fold_rules.push_back(
                {ca, ea, cb, eb, cc, ec, voff(a), voff(b), voff(seed),
                 (uint32_t)vlen(seed), (uint8_t)(vlen(a) == 1 ? 0 : 1),
                 (uint8_t)(vlen(b) == 1 ? 0 : 1),
                 (uint8_t)(vlen(c) == 1 ? 0 : 1), fl});
            emit(VmOp::AdjFmaFold, 0, 0, idx);
            return;
          }
        }
      }
      emit_fallback(oi);
      return;
    }
    const bool ow = (op.flags & kAdjOverwrite) != 0;
    const AdjMode mode = (AdjMode)op.sub;
    switch (mode) {
      case AdjMode::Whole: {
        const ValueId dst = m_.in(op, 0), src = m_.in(op, 1);
        if (!has_cell(dst)) {
          emit_fallback(oi);
          return;
        }
        const int64_t ld = vlen(dst), ls = vlen(src);
        const uint32_t co = coff(dst), so = voff(src);
        if (ld == 1 && ls == 1) {
          emit(ow ? VmOp::AdjWholeSOw : VmOp::AdjWholeS, 0, 0, co, so);
        } else if (ld == ls) {
          emit(VmOp::AdjWholeV, ow ? 1 : 0, 0, co, so, (uint32_t)ld);
        } else if (ld == 1) {
          emit(VmOp::AdjWholeSum, ow ? 1 : 0, 0, co, so, (uint32_t)ls);
        } else if (ls == 1) {
          emit(VmOp::AdjWholeBcast, ow ? 1 : 0, 0, co, so, (uint32_t)ld);
        } else {
          emit_fallback(oi);
        }
        return;
      }
      case AdjMode::Assign: {
        const ValueId dst = m_.in(op, 0), src = m_.in(op, 1);
        if (!has_cell(dst)) {
          emit_fallback(oi);
          return;
        }
        const int64_t ld = vlen(dst);
        if (ld == 1)
          emit(VmOp::AdjWholeSOw, 0, 0, coff(dst), voff(src));
        else
          emit(VmOp::AdjWholeV, 1, 0, coff(dst), voff(src), (uint32_t)ld);
        return;
      }
      case AdjMode::Slice: {
        const ValueId dst = m_.in(op, 0), src = m_.in(op, 1);
        if (!has_cell(dst)) {
          emit_fallback(oi);
          return;
        }
        const int64_t ld = vlen(dst);
        const uint32_t so = voff(src) + op.aux;
        if (ld == 1)
          emit(ow ? VmOp::AdjWholeSOw : VmOp::AdjWholeS, 0, 0, coff(dst), so);
        else
          emit(VmOp::AdjWholeV, ow ? 1 : 0, 0, coff(dst), so, (uint32_t)ld);
        return;
      }
      case AdjMode::Lp: {
        const ValueId dst = m_.in(op, 0);
        if (!has_cell(dst)) {
          emit_fallback(oi);
          return;
        }
        const int64_t ld = vlen(dst);
        if (ld == 1)
          emit(ow ? VmOp::AdjLpSOw : VmOp::AdjLpS, 0, 0, coff(dst));
        else
          emit(VmOp::AdjLpV, ow ? 1 : 0, 0, coff(dst), (uint32_t)ld);
        return;
      }
      case AdjMode::Index: {
        const ValueId dst = m_.in(op, 0);
        if (has_cell(dst) && op.n_in == 3 &&
            (m_.type(dst).rank == 1 || vlen(m_.in(op, 2)) == 1)) {
          emit(VmOp::AdjIndex1D, 0, 0, coff(dst), voff(m_.in(op, 1)),
               voff(m_.in(op, 2)), (uint32_t)vlen(dst));
          return;
        }
        emit_fallback(oi);
        return;
      }
      case AdjMode::UnaryRule: {
        const ValueId dst = m_.in(op, 0), x = m_.in(op, 1), y = m_.in(op, 2),
                      seed = m_.in(op, 3);
        if (!has_cell(dst)) {
          emit_fallback(oi);
          return;
        }
        const int64_t len = vlen(seed);
        const uint32_t co = coff(dst), xo = voff(x), yo = voff(y),
                       so = voff(seed);
        if (len == 1) {
          const UnaryOp uop = (UnaryOp)(op.aux & 0xFFFFu);
          switch (uop) {
            case UnaryOp::Neg:
              emit(VmOp::AdjUnaryNegS, ow ? 1 : 0, 0, co, so);
              return;
            case UnaryOp::Exp:
              emit(VmOp::AdjUnaryExpS, ow ? 1 : 0, 0, co, yo, so);
              return;
            case UnaryOp::Log:
              emit(VmOp::AdjUnaryLogS, ow ? 1 : 0, 0, co, xo, so);
              return;
            case UnaryOp::Square:
              emit(VmOp::AdjUnarySquareS, ow ? 1 : 0, 0, co, xo, so);
              return;
            case UnaryOp::Sqrt:
              emit(VmOp::AdjUnarySqrtS, ow ? 1 : 0, 0, co, yo, so);
              return;
            default:
              emit(VmOp::AdjUnaryGenS, ow ? 1 : 0, 0, co, xo, yo, so, op.aux);
              return;
          }
        }
        const uint32_t idx = (uint32_t)vm_->unary_v_rules.size();
        vm_->unary_v_rules.push_back(
            {co, xo, yo, so, (uint32_t)len, op.aux, (uint8_t)(ow ? 1 : 0)});
        emit(VmOp::AdjUnaryV, 0, 0, idx);
        return;
      }
      case AdjMode::BinaryRule: {
        const ValueId da = m_.in(op, 0), db = m_.in(op, 1), a = m_.in(op, 2),
                      b = m_.in(op, 3), y = m_.in(op, 4), seed = m_.in(op, 5);
        const bool act_a = ((op.aux >> 16) & 1u) != 0;
        const bool act_b = ((op.aux >> 17) & 1u) != 0;
        if ((act_a && !has_cell(da)) || (act_b && !has_cell(db))) {
          emit_fallback(oi);
          return;
        }
        const uint32_t ca = act_a ? coff(da) : kNone;
        const uint32_t cb = act_b ? coff(db) : kNone;
        const int64_t len = vlen(seed);
        const BinaryOp bop = (BinaryOp)(op.aux & 0xFFFFu);
        if (len == 1) {
          switch (bop) {
            case BinaryOp::Add:
              emit(VmOp::AdjBinAddS, ow ? 1 : 0, 0, ca, cb, voff(seed));
              return;
            case BinaryOp::Sub:
              emit(VmOp::AdjBinSubS, ow ? 1 : 0, 0, ca, cb, voff(seed));
              return;
            case BinaryOp::Mul:
              emit(VmOp::AdjBinMulS, ow ? 1 : 0, 0, ca, cb, voff(a), voff(b),
                   voff(seed));
              return;
            default:
              break;
          }
        }
        const uint32_t idx = (uint32_t)vm_->bin_rules.size();
        vm_->bin_rules.push_back(
            {ca, cb, voff(a), voff(b), voff(y), voff(seed), (uint32_t)len,
             (uint8_t)bop, op.law, (uint8_t)(vlen(a) == 1 ? 0 : 1),
             (uint8_t)(vlen(b) == 1 ? 0 : 1), (uint8_t)(ow ? 1 : 0)});
        emit(VmOp::AdjBinGen, 0, 0, idx);
        return;
      }
      case AdjMode::TernaryRule: {
        const bool mix = (TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix;
        if (mix) {
          emit_fallback(oi);
          return;
        }
        const ValueId da = m_.in(op, 0), db = m_.in(op, 1), dc = m_.in(op, 2);
        const ValueId a = m_.in(op, 3), b = m_.in(op, 4), c = m_.in(op, 5),
                      seed = m_.in(op, 7);
        const bool act_a = ((op.aux >> 16) & 1u) != 0;
        const bool act_b = ((op.aux >> 17) & 1u) != 0;
        const bool act_c = ((op.aux >> 18) & 1u) != 0;
        if ((act_a && !has_cell(da)) || (act_b && !has_cell(db)) ||
            (act_c && !has_cell(dc))) {
          emit_fallback(oi);
          return;
        }
        const uint8_t fl =
            (uint8_t)((ow ? 1u : 0u) | ((op.aux & kRuleNegProduct) ? 2u : 0u) |
                      ((op.aux & kRuleNegAddend) ? 4u : 0u));
        const uint32_t idx = (uint32_t)vm_->fma_rules.size();
        vm_->fma_rules.push_back(
            {act_a ? coff(da) : kNone, act_b ? coff(db) : kNone,
             act_c ? coff(dc) : kNone, voff(a), voff(b), voff(seed),
             (uint32_t)vlen(seed), (uint8_t)(vlen(a) == 1 ? 0 : 1),
             (uint8_t)(vlen(b) == 1 ? 0 : 1), (uint8_t)(vlen(c) == 1 ? 0 : 1),
             fl});
        emit(VmOp::AdjFmaRule, 0, 0, idx);
        return;
      }
      default:
        emit_fallback(oi);
        return;
    }
  }

  void compile_kernel(OpId oi, const Op& op) {
    if (op.flags & kCompensated) {
      emit_fallback(oi);
      return;
    }
    if (op.kind == OpKind::CallKernel &&
        op.sub >= (uint16_t)KernelCall::DensityBackwardPop) {
      const KernelSite& site = m_.sites[op.aux];
      const int n = op.law;
      const DensityMode mode = DensityMode::of(site.variant);
      const ValueId out0 = m_.in(op, 2 * n);
      const uint32_t first_arg = (uint32_t)vm_->density_args.size();
      int64_t off = 0;
      for (int k = 0; k < n; ++k) {
        const ValueId orig = m_.in(op, k);
        const int64_t lk = vlen(m_.in(op, n + k));
        if (mode.is_active(k) && ((site.adjoint_mask >> k) & 1u) &&
            has_cell(orig)) {
          vm_->density_args.push_back({coff(orig), (uint32_t)lk, off});
        }
        off += lk;
      }
      const uint32_t n_args = (uint32_t)vm_->density_args.size() - first_arg;
      const uint32_t idx = (uint32_t)vm_->density_bwds.size();
      vm_->density_bwds.push_back(
          {site.scratch_len, has_cell(out0) ? coff(out0) : kNone, first_arg,
           n_args,
           (uint8_t)((KernelCall)op.sub == KernelCall::DensityBackwardRead),
           (uint8_t)((op.flags & kAdjOverwrite) != 0)});
      emit(VmOp::DensityBwd, 0, 0, idx);
      return;
    }
    const KernelSite& site = m_.sites[op.aux];
    if (site.state_stack) {
      emit_fallback(oi);
      return;
    }
    const KernelCall call = (KernelCall)op.sub;
    const bool backward =
        call == KernelCall::BackwardPop || call == KernelCall::BackwardRead;
    if (!backward && op.n_in > 6) {
      emit_fallback(oi);
      return;
    }
    if (backward && op.law > 6) {
      emit_fallback(oi);
      return;
    }
    VmKernelCall kc{};
    kc.ctx = &f_.ctxs[op.aux];
    kc.fn = backward ? site.backward : site.forward;
    kc.site = &site;
    kc.idata = site.idata.empty() ? nullptr : site.idata.data();
    kc.n_idata = (int64_t)site.idata.size();
    kc.state = f_.states ? f_.states[op.aux] : nullptr;
    kc.scratch_len = site.scratch_len;
    kc.unit_seed =
        (uint8_t)((site.unit_seed ? kCtxUnitSeed : 0) |
                  ((op.flags & kAdjOverwrite) ? kCtxAdjOverwrite : 0));
    if (!backward) {
      kc.n_in = (uint8_t)op.n_in;
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = m_.in(op, k);
        kc.in[k] = Desc{kptr(v), vlen(v)};
      }
      const ValueId o0 = m_.out(op, 0);
      kc.out = Desc{f_.vals + voff(o0), vlen(o0)};
      if (op.n_out > 1) {
        const ValueId o1 = m_.out(op, 1);
        kc.out2 = Desc{f_.vals + voff(o1), vlen(o1)};
      } else {
        kc.out2 = Desc{nullptr, 0};
      }
      kc.save_or_read = (uint8_t)(call == KernelCall::ForwardSaveScratch);
    } else {
      const int n = op.law;
      const int k_out = (op.n_in - 2 * n) / 2;
      kc.n_in = (uint8_t)n;
      for (int k = 0; k < n; ++k) {
        const ValueId orig = m_.in(op, k), val = m_.in(op, n + k);
        kc.in[k] = Desc{kptr(val), vlen(val)};
        const bool receives = has_cell(orig) && ((site.adjoint_mask >> k) & 1u);
        kc.in_adj[k] =
            Desc{receives ? (f_.adj + coff(orig)) : nullptr, vlen(orig)};
      }
      const ValueId out0 = m_.in(op, 2 * n), val0 = m_.in(op, 2 * n + k_out);
      kc.out = Desc{f_.vals + voff(val0), vlen(val0)};
      if (has_cell(out0)) {
        double* c0 = f_.adj + coff(out0);
        kc.out_adj_vec = Desc{c0, vlen(out0)};
        kc.out_adj_ptr = vlen(out0) > 0 ? c0 : nullptr;
      } else {
        kc.out_adj_vec = Desc{nullptr, vlen(out0)};
        kc.out_adj_ptr = nullptr;
      }
      if (k_out > 1) {
        const ValueId out1 = m_.in(op, 2 * n + 1),
                      val1 = m_.in(op, 2 * n + k_out + 1);
        kc.out2 = Desc{f_.vals + voff(val1), vlen(val1)};
        kc.out2_adj_ptr =
            has_cell(out1) && vlen(out1) > 0 ? (f_.adj + coff(out1)) : nullptr;
      } else {
        kc.out2 = Desc{nullptr, 0};
        kc.out2_adj_ptr = nullptr;
      }
      kc.save_or_read = (uint8_t)(call == KernelCall::BackwardRead);
    }
    const uint32_t idx = (uint32_t)vm_->kernels.size();
    vm_->kernels.push_back(kc);
    if (calls_directly(site)) {
      emit(backward ? VmOp::CallKernelNoexceptBwd : VmOp::CallKernelNoexceptFwd,
           0, 0, idx);
    } else {
      emit(backward ? VmOp::CallKernelBwd : VmOp::CallKernelFwd, 0, 0, idx);
    }
  }

  // The copies of a yield's operands from `first` on into dst, or, when it
  // has another number of them, an instruction that throws if it runs.
  void emit_yield(OpId y, int first, const ValueId* dst, size_t n,
                  bool parallel) {
    if (!y.valid() || (size_t)(m_.op(y).n_in - first) != n) {
      emit_fail(VmFail::YieldArity);
      return;
    }
    if (n == 0) return;
    emit_assign(m_.operands.data() + m_.op(y).first_in + (uint32_t)first, dst,
                n, parallel);
  }

  void compile_if(OpId, const Op& op) {
    const Region& rt = m_.region(op, 0);
    const Region& re = m_.region(op, 1);
    // An If without results may be the module's last op, so first_out can
    // be one past the end of operands.
    const ValueId* outs =
        op.n_out ? m_.operands.data() + op.first_out : nullptr;
    const uint32_t jz_pc = emit(VmOp::JumpIfZero, 0, 0, voff(m_.in(op, 0)), 0);
    OpId yt;
    compile_region(rt, yt);
    if (op.n_out > 0) emit_yield(yt, 0, outs, op.n_out, false);
    if (op.law & kIfPushBit) emit(VmOp::TapePushBitConst, 1);
    const bool has_else = !re.ops.empty() || (op.law & kIfPushBit);
    uint32_t jmp_pc = kNone;
    if (has_else) jmp_pc = emit(VmOp::Jump, 0, 0, 0);
    inst_at(jz_pc).b = code_size();
    if (has_else) {
      OpId ye;
      compile_region(re, ye);
      if (op.n_out > 0) emit_yield(ye, 0, outs, op.n_out, false);
      if (op.law & kIfPushBit) emit(VmOp::TapePushBitConst, 0);
      inst_at(jmp_pc).a = code_size();
    }
  }

  void compile_for(OpId oi, const Op& op) {
    const Region& body = m_.region(op, 0);
    if (op.law & kForReverse) {
      const uint32_t init_pc =
          emit(VmOp::ForRevInit, 0, 0, voff(m_.in(op, 0)), 0, kNone);
      const uint32_t body_pc = code_size();
      OpId y;
      compile_region(body, y);
      emit(VmOp::ForRevNext, 0, 0, body_pc);
      inst_at(init_pc).b = code_size();
      return;
    }
    // A loop that the block executor takes when it can (ForBlockCheck), or
    // a kForChunkReduce loop that it cannot take, which runs its full
    // chunks of 64 trips through vm_run_chunk_for (ForChunk). Either then
    // skips the scalar loop below, or ForChunk enters it for the trips
    // after the last full chunk.
    uint32_t pre_pc = kNone;
    if ((op.law & (kForBlock | kForChunkReduce)) && !(op.law & kLoopPushTrip) &&
        op.n_out == 0 && op.n_regions == 1) {
      bool eligible = false;
      if (op.law & kForBlock) {
        if (block_plans_) {
          eligible =
              find_or_plan_block_loop(m_, fn_, oi, op, *block_plans_).eligible;
        } else {
          eligible = plan_block_loop(m_, fn_, op.first_region, nullptr);
        }
      }
      if (eligible) {
        const uint8_t min_trip = static_cast<uint8_t>(kMinTileTrips);
        pre_pc = emit(VmOp::ForBlockCheck, min_trip, 0, voff(m_.in(op, 0)),
                      voff(m_.in(op, 1)), oi.v, 0);
      } else if ((op.law & kForChunkReduce) && !region_has_loop(body)) {
        VmFunc::ChunkLoop cl{std::make_unique<VmFunc>(), voff(body.args[0])};
        VmCompiler(m_, fn_, f_, skips_, block_plans_, true)
            .compile_region_into(body, *cl.body);
        const uint32_t idx = (uint32_t)vm_->chunk_loops.size();
        vm_->chunk_loops.push_back(std::move(cl));
        pre_pc = emit(VmOp::ForChunk, 0, 0, voff(m_.in(op, 0)),
                      voff(m_.in(op, 1)), idx, 0, 0);
      }
    }
    const size_t n_carried = body.args.size() - 1;
    const ValueId* carried = body.args.data() + 1;
    if (n_carried > 0)
      emit_assign(m_.operands.data() + op.first_in + 2, carried, n_carried,
                  false);
    const uint8_t push_trip = (op.law & kLoopPushTrip) ? 1 : 0;
    const uint32_t init_pc =
        emit(VmOp::ForFwdInit, push_trip, 0, voff(m_.in(op, 0)),
             voff(m_.in(op, 1)), voff(body.args[0]), 0);
    const uint32_t body_pc = code_size();
    OpId y;
    compile_region(body, y);
    if (n_carried > 0) emit_yield(y, 0, carried, n_carried, true);
    emit(VmOp::ForFwdNext, push_trip, 0, voff(body.args[0]), body_pc);
    inst_at(init_pc).d = code_size();
    if (n_carried > 0)
      emit_assign(carried, m_.operands.data() + op.first_out, n_carried, false);
    if (push_trip) emit(VmOp::ForPushTrip);
    if (pre_pc != kNone) {
      inst_at(pre_pc).d = code_size();
      inst_at(pre_pc).e = body_pc;
    }
  }

  void compile_while(OpId oi, const Op& op) {
    const Region& before = m_.region(op, 0);
    const Region& after = m_.region(op, 1);
    if (!before.args.empty())
      emit_assign(m_.operands.data() + op.first_in, before.args.data(),
                  before.args.size(), false);
    const bool push_trip = (op.law & kLoopPushTrip) != 0;
    if (push_trip) emit(VmOp::WhileInit);
    const uint32_t before_pc = code_size();
    OpId yb;
    compile_region(before, yb);
    if (!yb.valid() || m_.op(yb).n_in < 1) {
      emit_fail(VmFail::WhileCondition);
      return;
    }
    const Op ybo = m_.op(yb);
    const uint32_t exit_jmp =
        emit(VmOp::JumpIfZero, 0, 0, voff(m_.in(ybo, 0)), 0);
    if (!after.args.empty())
      emit_yield(yb, 1, after.args.data(), after.args.size(), false);
    OpId ya;
    compile_region(after, ya);
    if (!before.args.empty())
      emit_yield(ya, 0, before.args.data(), before.args.size(), true);
    if (push_trip) emit(VmOp::WhileInc);
    emit(VmOp::Jump, 0, 0, before_pc);
    inst_at(exit_jmp).b = code_size();
    if (op.n_out > 0)
      emit_yield(yb, 1, m_.operands.data() + op.first_out, op.n_out, false);
    if (push_trip) emit(VmOp::ForPushTrip);
  }

  const Module& m_;
  const Function& fn_;
  IrFrame& f_;
  Skips skips_;
  BlockPlanCache* block_plans_ = nullptr;
  bool capture_ = false;
  size_t reserve_hint_ = 0;
  VmFunc* vm_ = nullptr;
};

[[gnu::noinline]] int32_t vm_run_fallback(const Module& m, uint32_t fn_idx,
                                          IrFrame& f, Skips skips,
                                          uint32_t op_id) {
  return ColdCtx{m, m.functions[fn_idx], f, skips}.exec_fallback_op(
      OpId{op_id});
}

[[noreturn, gnu::noinline]] void vm_fail(uint8_t why) {
  throw std::logic_error(vm_fail_message(why));
}

int32_t vm_run_chunk_for(const VmFunc::ChunkLoop& cl, const Module& m,
                         uint32_t fn_idx, IrFrame& f, Skips skips,
                         VmScratch& sc, BlockPlanCache* block_plans, int64_t lo,
                         int64_t trip, int64_t& done);

[[gnu::noinline]] void vm_assign_parallel(VmScratch& sc, double* vals,
                                          const VmCopyPair* pairs,
                                          uint32_t count) {
  sc.par_buf.clear();
  for (uint32_t k = 0; k < count; ++k) {
    const VmCopyPair& p = pairs[k];
    sc.par_buf.insert(sc.par_buf.end(), vals + p.src, vals + p.src + p.len);
  }
  size_t at = 0;
  for (uint32_t k = 0; k < count; ++k) {
    const VmCopyPair& p = pairs[k];
    std::memcpy(vals + p.dst, sc.par_buf.data() + at,
                (size_t)p.len * sizeof(double));
    at += p.len;
  }
}

[[gnu::noinline]] void vm_density_bwd(const VmDensityBwd& d,
                                      const VmDensityArg* args, TapeArena& tape,
                                      double* __restrict adj) {
  density_bwd_apply(tape, d.scratch_len, d.is_read, d.ow,
                    d.out_adj_off != kNone ? adj + d.out_adj_off : nullptr,
                    [&](auto&& apply) {
                      for (uint32_t k = 0; k < d.n_args; ++k)
                        apply(adj + args[k].adj_off, args[k].scratch_off,
                              args[k].len);
                    });
}

// The fields that VmCompiler::compile_kernel bound, and the call's views.
void vm_bind_kernel(const VmKernelCall& kc, IrFrame& f, bool backward) {
  KernelCtx& ctx = *kc.ctx;
  init_kernel_ctx_meta(ctx, *kc.site, kc.unit_seed, f.eval_state, kc.state);
  ctx.n_in = kc.n_in;
  for (uint8_t k = 0; k < kc.n_in; ++k) {
    ctx.in[k] = kc.in[k];
    if (backward) ctx.in_adj[k] = kc.in_adj[k];
  }
  ctx.out = kc.out;
  ctx.out2 = kc.out2;
  if (backward) {
    ctx.out_adj_vec = kc.out_adj_vec;
    ctx.out_adj = kc.out_adj_ptr ? *kc.out_adj_ptr : 0.0;
    ctx.out2_adj = kc.out2_adj_ptr ? *kc.out2_adj_ptr : 0.0;
  } else {
    ctx.out_adj = 0.0;
    ctx.out_adj_vec = Desc{nullptr, 0};
    ctx.out2_adj = 0.0;
  }
}

[[gnu::noinline]] int32_t vm_call_kernel_fwd(const VmKernelCall& kc,
                                             IrFrame& f) {
  vm_bind_kernel(kc, f, false);
  KernelCtx& ctx = *kc.ctx;
  TapeArena& tape = f.tape;
  const int64_t len = kc.scratch_len;
  const int64_t saved_top = tape.f64_top;
  int64_t pad = 0;
  ctx.scratch = tape_alloc_scratch(tape, len, pad);
  if (stanli_ir_call(&ctx, kc.fn, &f) != 0) return 1;
  tape_commit_scratch(tape, saved_top, len, pad, kc.save_or_read);
  return 0;
}

[[gnu::noinline]] int32_t vm_call_kernel_bwd(const VmKernelCall& kc,
                                             IrFrame& f) {
  vm_bind_kernel(kc, f, true);
  KernelCtx& ctx = *kc.ctx;
  const int64_t len = kc.scratch_len;
  ctx.scratch =
      len > 0 ? tape_pop_scratch(f.tape, len, kc.save_or_read) : nullptr;
  return stanli_ir_call(&ctx, kc.fn, &f);
}

int32_t exec_vm(const VmFunc& vm, const Module& m, uint32_t fn_idx, IrFrame& f,
                Skips skips, VmScratch& sc,
                BlockPlanCache* block_plans = nullptr) {
  double* const vals = f.vals;
  double* const adj = f.adj;
  const double* const pool =
      f.pool ? f.pool : (m.pool.empty() ? nullptr : m.pool.data());
  const VmInst* const code = vm.code_data();
  TapeArena& tape = f.tape;
  uint32_t pc = 0;

  VmLoopFrame loop_buf[8];
  size_t loop_sp = 0;
  sc.loop_overflow.clear();
  auto push_loop = [&](VmLoopFrame lf) {
    if (loop_sp < 8) [[likely]] {
      loop_buf[loop_sp++] = lf;
    } else {
      sc.loop_overflow.push_back(lf);
      ++loop_sp;
    }
  };
  auto top_loop = [&]() -> VmLoopFrame& {
    return loop_sp <= 8 ? loop_buf[loop_sp - 1] : sc.loop_overflow[loop_sp - 9];
  };
  auto pop_loop = [&]() {
    if (loop_sp > 8) [[unlikely]]
      sc.loop_overflow.pop_back();
    --loop_sp;
  };

#if (defined(__GNUC__) || defined(__clang__)) && !defined(__wasm__)
#define STANLI_VM_THREADED 1
  constexpr size_t kVmOps = (size_t)VmOp::Count_;
  // Threaded dispatch uses two GNU extensions: label addresses (&&L) and
  // computed gotos (goto *p). __extension__ marks both as intended, so
  // -Wpedantic stays quiet; VM_DISPATCH wraps its goto in a statement
  // expression because __extension__ applies only to an expression.
  __extension__ static const void* const dispatch_table[kVmOps] = {
      &&L_Halt,
      &&L_FallbackOp,
      &&L_Fail,
      &&L_ConstS,
      &&L_ConstV,
      &&L_ArgCopy,
      &&L_SCopy,
      &&L_VCopy,
      &&L_Broadcast,
      &&L_AssignParallel,
      &&L_SNeg,
      &&L_SExp,
      &&L_SLog,
      &&L_SSqrt,
      &&L_SSquare,
      &&L_SInv,
      &&L_SFabs,
      &&L_SInvLogit,
      &&L_SLog1pExp,
      &&L_SLgamma,
      &&L_SLog1p,
      &&L_SLog1m,
      &&L_SNot,
      &&L_SUnaryGen,
      &&L_VUnary,
      &&L_SAdd,
      &&L_SSub,
      &&L_SMul,
      &&L_SDiv,
      &&L_SPow,
      &&L_SBinGen,
      &&L_VAdd,
      &&L_VSub,
      &&L_VMul,
      &&L_VDiv,
      &&L_VBinGen,
      &&L_SFmaStd,
      &&L_SFmaContracted,
      &&L_SLogMix,
      &&L_VFma,
      &&L_SLt,
      &&L_SLe,
      &&L_SGt,
      &&L_SGe,
      &&L_SEq,
      &&L_SNe,
      &&L_VCmp,
      &&L_SSelect,
      &&L_VSelect,
      &&L_SCastI1,
      &&L_SCastI32,
      &&L_Extract1D,
      &&L_Extract2D,
      &&L_Insert1DInPlace,
      &&L_GatherRun,
      &&L_Gather,
      &&L_CheckIndex,
      &&L_TargetAddS,
      &&L_TargetAddSComp,
      &&L_TargetAddV,
      &&L_TargetAddVComp,
      &&L_TargetAddCapture,
      &&L_TapePushF64S,
      &&L_TapePushF64V,
      &&L_TapeCheckF64,
      &&L_TapePopF64S,
      &&L_TapePopF64V,
      &&L_TapeReadF64S,
      &&L_TapeReadF64V,
      &&L_TapePushBit,
      &&L_TapePushBitConst,
      &&L_TapePopBit,
      &&L_TapeReadBit,
      &&L_TapePushTrip,
      &&L_TapePopTrip,
      &&L_TapeReadTrip,
      &&L_AdjZeroPrefix,
      &&L_AdjZeroS,
      &&L_AdjZeroV,
      &&L_AdjReadS,
      &&L_AdjReadV,
      &&L_AdjRead1D,
      &&L_AdjWholeS,
      &&L_AdjWholeSOw,
      &&L_AdjWholeV,
      &&L_AdjWholeSum,
      &&L_AdjWholeBcast,
      &&L_AdjLpS,
      &&L_AdjLpSOw,
      &&L_AdjLpV,
      &&L_AdjIndex1D,
      &&L_AdjUnaryNegS,
      &&L_AdjUnaryExpS,
      &&L_AdjUnaryLogS,
      &&L_AdjUnarySquareS,
      &&L_AdjUnarySqrtS,
      &&L_AdjUnaryGenS,
      &&L_AdjUnaryV,
      &&L_AdjBinAddS,
      &&L_AdjBinSubS,
      &&L_AdjBinMulS,
      &&L_AdjBinGen,
      &&L_AdjFmaRule,
      &&L_AdjFmaFold,
      &&L_CallKernelNoexceptFwd,
      &&L_CallKernelNoexceptBwd,
      &&L_CallKernelFwd,
      &&L_CallKernelBwd,
      &&L_DensityBwd,
      &&L_Jump,
      &&L_JumpIfZero,
      &&L_ForBlockCheck,
      &&L_ForChunk,
      &&L_ForFwdInit,
      &&L_ForFwdNext,
      &&L_ForPushTrip,
      &&L_ForRevInit,
      &&L_ForRevNext,
      &&L_WhileInit,
      &&L_WhileInc};
#define VM_DISPATCH() __extension__({ goto* dispatch_table[code[pc].op]; })
#define VM_CASE(name) \
  L_##name : {        \
    [[maybe_unused]] const VmInst& ins = code[pc++];
#define VM_NEXT() \
  VM_DISPATCH();  \
  }
  VM_DISPATCH();
#else
#define VM_CASE(name) case VmOp::name: {
#define VM_NEXT() \
  break;          \
  }
  for (;;) {
    const VmInst& ins = code[pc++];
    switch ((VmOp)ins.op) {
#endif

  VM_CASE(Halt)
  return 0;
  VM_NEXT()

  VM_CASE(FallbackOp)
  if (vm_run_fallback(m, fn_idx, f, skips, ins.a) != 0) return 1;
  VM_NEXT()

  VM_CASE(Fail)
  vm_fail(ins.flags);
  VM_NEXT()

  VM_CASE(ConstS)
  vals[ins.a] = pool[ins.b];
  VM_NEXT()

  VM_CASE(ConstV)
  std::memcpy(vals + ins.a, pool + ins.b, (size_t)ins.c * sizeof(double));
  VM_NEXT()

  VM_CASE(ArgCopy)
  if (ins.c > 0) {
    if (!f.data) throw std::logic_error("StanLIR: no data bound");
    std::memcpy(vals + ins.a, f.data + ins.b, (size_t)ins.c * sizeof(double));
  }
  VM_NEXT()

  VM_CASE(SCopy)
  vals[ins.a] = vals[ins.b];
  VM_NEXT()

  VM_CASE(VCopy)
  std::memcpy(vals + ins.a, vals + ins.b, (size_t)ins.c * sizeof(double));
  VM_NEXT()

  VM_CASE(Broadcast)
  std::fill_n(vals + ins.a, ins.c, vals[ins.b]);
  VM_NEXT()

  VM_CASE(AssignParallel)
  vm_assign_parallel(sc, vals, vm.copy_pairs.data() + ins.a, ins.b);
  VM_NEXT()

  VM_CASE(SNeg)
  vals[ins.a] = -vals[ins.b];
  VM_NEXT()

  VM_CASE(SExp)
  vals[ins.a] = unary_value_of<UnaryOp::Exp>(0, vals[ins.b]);
  VM_NEXT()

  VM_CASE(SLog)
  vals[ins.a] = unary_value_of<UnaryOp::Log>(0, vals[ins.b]);
  VM_NEXT()

  VM_CASE(SSqrt)
  vals[ins.a] = std::sqrt(vals[ins.b]);
  VM_NEXT()

  VM_CASE(SSquare) {
    const double x = vals[ins.b];
    vals[ins.a] = x * x;
  }
  VM_NEXT()

  VM_CASE(SInv)
  vals[ins.a] = 1.0 / vals[ins.b];
  VM_NEXT()

  VM_CASE(SFabs)
  vals[ins.a] = std::fabs(vals[ins.b]);
  VM_NEXT()

  VM_CASE(SInvLogit)
  vals[ins.a] = stan::math::inv_logit(vals[ins.b]);
  VM_NEXT()

  VM_CASE(SLog1pExp)
  vals[ins.a] = stan::math::log1p_exp(vals[ins.b]);
  VM_NEXT()

  VM_CASE(SLgamma)
  vals[ins.a] = unary_value_of<UnaryOp::Lgamma>(0, vals[ins.b]);
  VM_NEXT()

  VM_CASE(SLog1p)
  vals[ins.a] = unary_value_of<UnaryOp::Log1p>(ins.aux, vals[ins.b]);
  VM_NEXT()

  VM_CASE(SLog1m)
  vals[ins.a] = unary_value_of<UnaryOp::Log1m>(0, vals[ins.b]);
  VM_NEXT()

  VM_CASE(SNot)
  vals[ins.a] = vals[ins.b] == 0.0 ? 1.0 : 0.0;
  VM_NEXT()

  VM_CASE(SUnaryGen)
  vals[ins.a] = unary_value((UnaryOp)ins.flags, ins.c, vals[ins.b]);
  VM_NEXT()

  VM_CASE(VUnary)
  if (ins.aux)
    vm_vunary_alias(vals + ins.a, vals + ins.b, ins.c, (UnaryOp)ins.flags,
                    ins.d);
  else
    vm_vunary_disjoint(vals + ins.a, vals + ins.b, ins.c, (UnaryOp)ins.flags,
                       ins.d);
  VM_NEXT()

  VM_CASE(SAdd)
  vals[ins.a] = vals[ins.b] + vals[ins.c];
  VM_NEXT()

  VM_CASE(SSub)
  vals[ins.a] = vals[ins.b] - vals[ins.c];
  VM_NEXT()

  VM_CASE(SMul)
  vals[ins.a] = vals[ins.b] * vals[ins.c];
  VM_NEXT()

  VM_CASE(SDiv)
  vals[ins.a] = vals[ins.b] / vals[ins.c];
  VM_NEXT()

  VM_CASE(SPow)
  vals[ins.a] = binary_value_of<BinaryOp::Pow>(vals[ins.b], vals[ins.c]);
  VM_NEXT()

  VM_CASE(SBinGen)
  vals[ins.a] = binary_value((BinaryOp)ins.flags, vals[ins.b], vals[ins.c]);
  VM_NEXT()

  VM_CASE(VAdd)
  if (ins.flags & 4u)
    vm_vbin_alias<BinaryOp::Add>(vals + ins.a, vals + ins.b, vals + ins.c,
                                 ins.d, ins.flags & 3u);
  else
    vm_vbin_disjoint<BinaryOp::Add>(vals + ins.a, vals + ins.b, vals + ins.c,
                                    ins.d, ins.flags);
  VM_NEXT()

  VM_CASE(VSub)
  if (ins.flags & 4u)
    vm_vbin_alias<BinaryOp::Sub>(vals + ins.a, vals + ins.b, vals + ins.c,
                                 ins.d, ins.flags & 3u);
  else
    vm_vbin_disjoint<BinaryOp::Sub>(vals + ins.a, vals + ins.b, vals + ins.c,
                                    ins.d, ins.flags);
  VM_NEXT()

  VM_CASE(VMul)
  if (ins.flags & 4u)
    vm_vbin_alias<BinaryOp::Mul>(vals + ins.a, vals + ins.b, vals + ins.c,
                                 ins.d, ins.flags & 3u);
  else
    vm_vbin_disjoint<BinaryOp::Mul>(vals + ins.a, vals + ins.b, vals + ins.c,
                                    ins.d, ins.flags);
  VM_NEXT()

  VM_CASE(VDiv)
  if (ins.flags & 4u)
    vm_vbin_alias<BinaryOp::Div>(vals + ins.a, vals + ins.b, vals + ins.c,
                                 ins.d, ins.flags & 3u);
  else
    vm_vbin_disjoint<BinaryOp::Div>(vals + ins.a, vals + ins.b, vals + ins.c,
                                    ins.d, ins.flags);
  VM_NEXT()

  VM_CASE(VBinGen) {
    double* const yv = vals + ins.a;
    const double* const av = vals + ins.b;
    const double* const bv = vals + ins.c;
    const uint32_t len = ins.d;
    const BinaryOp bop = (BinaryOp)ins.flags;
    const uint32_t sa = (ins.aux >> 1) & 1u, sb = ins.aux & 1u;
    // Must stay above jit_veclift's kMaxUnroll (16) so JIT and interp match
    // bit for bit on small unrolled Pow ops.
    if (bop == BinaryOp::Pow && sa == 1 && sb == 1 && len > 16 &&
        len <= static_cast<uint32_t>(std::numeric_limits<int>::max())) {
      stanli::block_math::block_pow(av, bv, yv, static_cast<int>(len));
    } else {
      for (uint32_t n = 0; n < len; ++n)
        yv[n] = binary_value(bop, av[n * sa], bv[n * sb]);
    }
  }
  VM_NEXT()

  VM_CASE(SFmaStd)
  vals[ins.a] = std::fma(vals[ins.b], vals[ins.c], vals[ins.d]);
  VM_NEXT()

  VM_CASE(SFmaContracted) {
    double av = vals[ins.b], bv = vals[ins.c], cv = vals[ins.d];
    if (ins.flags & kFmaNegProduct) av = -av;
    if (ins.flags & kFmaNegAddend) cv = -cv;
    vals[ins.a] = contracted_fma(av, bv, cv);
  }
  VM_NEXT()

  VM_CASE(SLogMix)
  vals[ins.a] = special_value(STANLI_JIT_SPECIAL_LOG_MIX, vals[ins.b],
                              vals[ins.c], vals[ins.d]);
  VM_NEXT()

  VM_CASE(VFma)
  if (ins.aux & 8u)
    vm_vfma_alias(vals + ins.a, vals + ins.b, vals + ins.c, vals + ins.d, ins.e,
                  ins.flags, ins.aux & 7u);
  else
    vm_vfma_disjoint(vals + ins.a, vals + ins.b, vals + ins.c, vals + ins.d,
                     ins.e, ins.flags, ins.aux);
  VM_NEXT()

  VM_CASE(SLt)
  vals[ins.a] = vals[ins.b] < vals[ins.c] ? 1.0 : 0.0;
  VM_NEXT()

  VM_CASE(SLe)
  vals[ins.a] = vals[ins.b] <= vals[ins.c] ? 1.0 : 0.0;
  VM_NEXT()

  VM_CASE(SGt)
  vals[ins.a] = vals[ins.b] > vals[ins.c] ? 1.0 : 0.0;
  VM_NEXT()

  VM_CASE(SGe)
  vals[ins.a] = vals[ins.b] >= vals[ins.c] ? 1.0 : 0.0;
  VM_NEXT()

  VM_CASE(SEq)
  vals[ins.a] = vals[ins.b] == vals[ins.c] ? 1.0 : 0.0;
  VM_NEXT()

  VM_CASE(SNe)
  vals[ins.a] = vals[ins.b] != vals[ins.c] ? 1.0 : 0.0;
  VM_NEXT()

  VM_CASE(VCmp) {
    double* const yv = vals + ins.a;
    const double* const av = vals + ins.b;
    const double* const bv = vals + ins.c;
    const uint32_t len = ins.d;
    const uint32_t sa = (ins.aux >> 1) & 1u, sb = ins.aux & 1u;
    const CmpOp cop = (CmpOp)ins.flags;
    for (uint32_t n = 0; n < len; ++n)
      yv[n] = cmp_value(cop, av[n * sa], bv[n * sb]) ? 1.0 : 0.0;
  }
  VM_NEXT()

  VM_CASE(SSelect)
  vals[ins.a] = vals[ins.b] != 0.0 ? vals[ins.c] : vals[ins.d];
  VM_NEXT()

  VM_CASE(VSelect) {
    double* const yv = vals + ins.a;
    const double* const cv = vals + ins.b;
    const double* const av = vals + ins.c;
    const double* const bv = vals + ins.d;
    const uint32_t len = ins.e;
    const uint32_t sc = (ins.flags >> 2) & 1u, sa = (ins.flags >> 1) & 1u,
                   sb = ins.flags & 1u;
    for (uint32_t n = 0; n < len; ++n)
      yv[n] = cv[n * sc] != 0.0 ? av[n * sa] : bv[n * sb];
  }
  VM_NEXT()

  VM_CASE(SCastI1)
  vals[ins.a] = vals[ins.b] != 0.0 ? 1.0 : 0.0;
  VM_NEXT()

  VM_CASE(SCastI32) {
    const double v = vals[ins.b];
    if (!(v >= (double)INT_MIN && v <= (double)INT_MAX))
      throw std::domain_error("StanLIR: real value out of the range of int");
    vals[ins.a] = std::trunc(v);
  }
  VM_NEXT()

  VM_CASE(Extract1D)
  vals[ins.a] = vals[ins.b + vm_checked_index(vals[ins.c], (int64_t)ins.d)];
  VM_NEXT()

  VM_CASE(Extract2D) {
    const int64_t d0 = (int64_t)ins.e, d1 = (int64_t)ins.aux;
    const int64_t i0 = vm_checked_index(vals[ins.c], d0);
    const int64_t i1 = vm_checked_index(vals[ins.d], d1);
    vals[ins.a] = vals[ins.b + i0 + i1 * d0];
  }
  VM_NEXT()

  VM_CASE(Insert1DInPlace)
  vals[ins.a + vm_checked_index(vals[ins.b], (int64_t)ins.d)] = vals[ins.c];
  VM_NEXT()

  VM_CASE(GatherRun) {
    const int64_t size = (int64_t)ins.d, len = (int64_t)ins.e;
    const int64_t start = vm_checked_index(vals[ins.c], size);
    if (len > size - start) checked_index((double)size, size);
    std::memcpy(vals + ins.a, vals + ins.b + start,
                (size_t)len * sizeof(double));
  }
  VM_NEXT()

  VM_CASE(Gather) {
    double* const yv = vals + ins.a;
    const double* const xv = vals + ins.b;
    const double* const iv = vals + ins.c;
    const int64_t size = (int64_t)ins.d;
    const uint32_t len = ins.e;
    for (uint32_t n = 0; n < len; ++n)
      yv[n] = xv[vm_checked_index(iv[n], size)];
  }
  VM_NEXT()

  VM_CASE(CheckIndex) {
    const double raw = vals[ins.a];
    const int64_t size = (int64_t)ins.c;
    if (!(raw >= 1.0 && raw <= (double)size))
      check_index_fail(m, raw, size, ins.d);
    if (ins.b != kNone && ins.b != ins.a) vals[ins.b] = raw;
  }
  VM_NEXT()

  VM_CASE(TargetAddS)
  f.lp += vals[ins.a];
  VM_NEXT()

  VM_CASE(TargetAddSComp)
  fold_add(f.lp, vals[ins.a], f.lp_comp);
  VM_NEXT()

  VM_CASE(TargetAddV)
  for (uint32_t n = 0; n < ins.b; ++n) f.lp += vals[ins.a + n];
  VM_NEXT()

  VM_CASE(TargetAddVComp)
  for (uint32_t n = 0; n < ins.b; ++n)
    fold_add(f.lp, vals[ins.a + n], f.lp_comp);
  VM_NEXT()

  VM_CASE(TargetAddCapture)
  for (uint32_t n = 0; n < ins.b; ++n)
    sc.capture->record(ins.c, ins.flags != 0, vals[ins.a + n]);
  VM_NEXT()

  VM_CASE(TapePushF64S)
  if (tape.f64_top < tape.f64_cap) [[likely]]
    tape.f64[tape.f64_top++] = vals[ins.a];
  else
    tape.push_f64(vals + ins.a, 1);
  VM_NEXT()

  VM_CASE(TapePushF64V)
  tape.push_f64(vals + ins.a, (int64_t)ins.b);
  VM_NEXT()

  VM_CASE(TapeCheckF64) {
    const int64_t pos = ins.flags ? tape.f64_cursor : tape.f64_top;
    if (pos < (int64_t)ins.a) [[unlikely]]
      throw std::logic_error("StanLIR: f64 tape underflow");
  }
  VM_NEXT()

  VM_CASE(TapePopF64S)
  if (tape.f64_top < 1) [[unlikely]]
    throw std::logic_error("StanLIR: f64 tape underflow");
  vals[ins.a] = tape.f64[--tape.f64_top];
  VM_NEXT()

  VM_CASE(TapePopF64V)
  if (tape.f64_top < (int64_t)ins.b) [[unlikely]]
    throw std::logic_error("StanLIR: f64 tape underflow");
  tape.f64_top -= (int64_t)ins.b;
  std::memcpy(vals + ins.a, tape.f64 + tape.f64_top,
              (size_t)ins.b * sizeof(double));
  VM_NEXT()

  VM_CASE(TapeReadF64S)
  if (tape.f64_cursor < 1) [[unlikely]]
    throw std::logic_error("StanLIR: f64 tape underflow");
  vals[ins.a] = tape.f64[--tape.f64_cursor];
  VM_NEXT()

  VM_CASE(TapeReadF64V)
  if (tape.f64_cursor < (int64_t)ins.b) [[unlikely]]
    throw std::logic_error("StanLIR: f64 tape underflow");
  tape.f64_cursor -= (int64_t)ins.b;
  std::memcpy(vals + ins.a, tape.f64 + tape.f64_cursor,
              (size_t)ins.b * sizeof(double));
  VM_NEXT()

  VM_CASE(TapePushBit)
  tape.push_bit(vals[ins.a] != 0.0);
  VM_NEXT()

  VM_CASE(TapePushBitConst)
  tape.push_bit(ins.flags != 0);
  VM_NEXT()

  VM_CASE(TapePopBit)
  if (tape.bit_top < 1) [[unlikely]]
    throw std::logic_error("StanLIR: bit tape underflow");
  vals[ins.a] = tape.bit_at(--tape.bit_top) ? 1.0 : 0.0;
  VM_NEXT()

  VM_CASE(TapeReadBit)
  if (tape.bit_cursor < 1) [[unlikely]]
    throw std::logic_error("StanLIR: bit tape underflow");
  vals[ins.a] = tape.bit_at(--tape.bit_cursor) ? 1.0 : 0.0;
  VM_NEXT()

  VM_CASE(TapePushTrip)
  tape.push_trip((int64_t)vals[ins.a]);
  VM_NEXT()

  VM_CASE(TapePopTrip)
  if (tape.trip_top < 1) [[unlikely]]
    throw std::logic_error("StanLIR: trip tape underflow");
  vals[ins.a] = (double)tape.trips[--tape.trip_top];
  VM_NEXT()

  VM_CASE(TapeReadTrip)
  if (tape.trip_cursor < 1) [[unlikely]]
    throw std::logic_error("StanLIR: trip tape underflow");
  vals[ins.a] = (double)tape.trips[--tape.trip_cursor];
  VM_NEXT()

  VM_CASE(AdjZeroPrefix)
  if (!f.skip_adj_zero_prefix) {
    if (ins.a <= 16) {
      for (uint32_t k = 0; k < ins.a; ++k) adj[k] = 0.0;
    } else {
      std::memset(adj, 0, (size_t)ins.a * sizeof(double));
    }
  }
  VM_NEXT()

  VM_CASE(AdjZeroS)
  adj[ins.a] = 0.0;
  VM_NEXT()

  VM_CASE(AdjZeroV)
  if (ins.b <= 16) {
    for (uint32_t k = 0; k < ins.b; ++k) adj[ins.a + k] = 0.0;
  } else {
    std::memset(adj + ins.a, 0, (size_t)ins.b * sizeof(double));
  }
  VM_NEXT()

  VM_CASE(AdjReadS)
  vals[ins.a] = adj[ins.b];
  VM_NEXT()

  VM_CASE(AdjReadV)
  std::memcpy(vals + ins.a, adj + ins.b, (size_t)ins.c * sizeof(double));
  VM_NEXT()

  VM_CASE(AdjRead1D)
  vals[ins.a] = adj[ins.b + vm_checked_index(vals[ins.c], (int64_t)ins.d)];
  VM_NEXT()

  VM_CASE(AdjWholeS)
  adj[ins.a] += vals[ins.b];
  VM_NEXT()

  VM_CASE(AdjWholeSOw)
  adj[ins.a] = vals[ins.b];
  VM_NEXT()

  VM_CASE(AdjWholeV)
  if (ins.flags) {
    std::memcpy(adj + ins.a, vals + ins.b, (size_t)ins.c * sizeof(double));
  } else {
    double* const c = adj + ins.a;
    const double* const s = vals + ins.b;
    for (uint32_t n = 0; n < ins.c; ++n) c[n] += s[n];
  }
  VM_NEXT()

  VM_CASE(AdjWholeSum) {
    double acc = ins.flags ? 0.0 : adj[ins.a];
    const double* const s = vals + ins.b;
    for (uint32_t n = 0; n < ins.c; ++n) acc += s[n];
    adj[ins.a] = acc;
  }
  VM_NEXT()

  VM_CASE(AdjWholeBcast) {
    double* const c = adj + ins.a;
    const double s0 = vals[ins.b];
    if (ins.flags) {
      std::fill_n(c, ins.c, s0);
    } else {
      for (uint32_t n = 0; n < ins.c; ++n) c[n] += s0;
    }
  }
  VM_NEXT()

  VM_CASE(AdjLpS)
  adj[ins.a] += f.lp_adj;
  VM_NEXT()

  VM_CASE(AdjLpSOw)
  adj[ins.a] = f.lp_adj;
  VM_NEXT()

  VM_CASE(AdjLpV)
  if (ins.flags) {
    std::fill_n(adj + ins.a, ins.b, f.lp_adj);
  } else {
    double* const c = adj + ins.a;
    for (uint32_t n = 0; n < ins.b; ++n) c[n] += f.lp_adj;
  }
  VM_NEXT()

  VM_CASE(AdjIndex1D)
  adj[ins.a + vm_checked_index(vals[ins.c], (int64_t)ins.d)] += vals[ins.b];
  VM_NEXT()

  VM_CASE(AdjUnaryNegS)
  if (ins.flags) {
    double acc = 0.0;
    acc -= vals[ins.b];
    adj[ins.a] = acc;
  } else {
    adj[ins.a] -= vals[ins.b];
  }
  VM_NEXT()

  VM_CASE(AdjUnaryExpS)
  if (ins.flags) {
    double acc = 0.0;
    acc += vals[ins.c] * vals[ins.b];
    adj[ins.a] = acc;
  } else {
    adj[ins.a] += vals[ins.c] * vals[ins.b];
  }
  VM_NEXT()

  VM_CASE(AdjUnaryLogS)
  if (ins.flags) {
    double acc = 0.0;
    acc += vals[ins.c] / vals[ins.b];
    adj[ins.a] = acc;
  } else {
    adj[ins.a] += vals[ins.c] / vals[ins.b];
  }
  VM_NEXT()

  VM_CASE(AdjUnarySquareS)
  if (ins.flags) {
    double acc = 0.0;
    acc += vals[ins.c] * 2.0 * vals[ins.b];
    adj[ins.a] = acc;
  } else {
    adj[ins.a] += vals[ins.c] * 2.0 * vals[ins.b];
  }
  VM_NEXT()

  VM_CASE(AdjUnarySqrtS) {
    double acc = ins.flags ? 0.0 : adj[ins.a];
    const double y = vals[ins.b];
    if (y != 0.0) acc += vals[ins.c] / (2.0 * y);
    adj[ins.a] = acc;
  }
  VM_NEXT()

  VM_CASE(AdjUnaryGenS) {
    double acc = ins.flags ? 0.0 : adj[ins.a];
    unary_pullback((UnaryOp)(ins.e & 0xFFFFu), ins.e >> 16, vals[ins.b],
                   vals[ins.c], vals[ins.d], acc);
    adj[ins.a] = acc;
  }
  VM_NEXT()

  VM_CASE(AdjUnaryV)
  vm_adj_unary_v(vm.unary_v_rules[ins.a], vals, adj);
  VM_NEXT()

  VM_CASE(AdjBinAddS) {
    const double t = vals[ins.c];
    if (ins.flags) {
      if (ins.a != kNone) adj[ins.a] = t;
      if (ins.b != kNone) adj[ins.b] = t;
    } else {
      if (ins.a != kNone) adj[ins.a] += t;
      if (ins.b != kNone) adj[ins.b] += t;
    }
  }
  VM_NEXT()

  VM_CASE(AdjBinSubS) {
    const double t = vals[ins.c];
    if (ins.flags) {
      if (ins.a != kNone) adj[ins.a] = t;
      if (ins.b != kNone) adj[ins.b] = -t;
    } else {
      if (ins.a != kNone) adj[ins.a] += t;
      if (ins.b != kNone) adj[ins.b] -= t;
    }
  }
  VM_NEXT()

  VM_CASE(AdjBinMulS) {
    const double t = vals[ins.e];
    if (ins.flags) {
      if (ins.a != kNone) adj[ins.a] = t * vals[ins.d];
      if (ins.b != kNone) adj[ins.b] = t * vals[ins.c];
    } else {
      if (ins.a != kNone) adj[ins.a] += t * vals[ins.d];
      if (ins.b != kNone) adj[ins.b] += t * vals[ins.c];
    }
  }
  VM_NEXT()

  VM_CASE(AdjBinGen)
  vm_adj_bin_gen(vm.bin_rules[ins.a], vals, adj);
  VM_NEXT()

  VM_CASE(AdjFmaRule)
  vm_adj_fma_rule(vm.fma_rules[ins.a], vals, adj);
  VM_NEXT()

  VM_CASE(AdjFmaFold)
  vm_adj_fma_fold(vm.fma_fold_rules[ins.a], vals, adj);
  VM_NEXT()

  VM_CASE(CallKernelNoexceptFwd) {
    const VmKernelCall& kc = vm.kernels[ins.a];
    KernelCtx& ctx = *kc.ctx;
    ctx.idata = kc.idata;
    ctx.n_idata = kc.n_idata;
    ctx.n_in = kc.n_in;
    for (uint8_t k = 0; k < kc.n_in; ++k) ctx.in[k] = kc.in[k];
    ctx.out = kc.out;
    kc.fn(ctx);
  }
  VM_NEXT()

  VM_CASE(CallKernelNoexceptBwd) {
    const VmKernelCall& kc = vm.kernels[ins.a];
    KernelCtx& ctx = *kc.ctx;
    ctx.idata = kc.idata;
    ctx.n_idata = kc.n_idata;
    ctx.n_in = kc.n_in;
    for (uint8_t k = 0; k < kc.n_in; ++k) {
      ctx.in[k] = kc.in[k];
      ctx.in_adj[k] = kc.in_adj[k];
    }
    ctx.out = kc.out;
    ctx.unit_seed = kc.unit_seed & kCtxAdjOverwrite;
    kc.fn(ctx);
  }
  VM_NEXT()

  VM_CASE(CallKernelFwd)
  if (vm_call_kernel_fwd(vm.kernels[ins.a], f) != 0) return 1;
  VM_NEXT()

  VM_CASE(CallKernelBwd)
  if (vm_call_kernel_bwd(vm.kernels[ins.a], f) != 0) return 1;
  VM_NEXT()

  VM_CASE(DensityBwd) {
    const VmDensityBwd& d = vm.density_bwds[ins.a];
    vm_density_bwd(d, vm.density_args.data() + d.first_arg, tape, adj);
  }
  VM_NEXT()

  VM_CASE(Jump)
  pc = ins.a;
  VM_NEXT()

  VM_CASE(JumpIfZero)
  if (vals[ins.a] == 0.0) pc = ins.b;
  VM_NEXT()

  VM_CASE(ForBlockCheck) {
    const int64_t lo = (int64_t)vals[ins.a];
    const int64_t hi = (int64_t)vals[ins.b];
    const int64_t trip = hi - lo + 1;
    if (trip >= (int64_t)ins.flags) {
      const int32_t brc = vm_run_block_for(m, fn_idx, f, skips, sc, OpId{ins.c},
                                           lo, trip, block_plans);
      if (brc > 0) return 1;
      if (brc == 0) pc = ins.d;
    }
  }
  VM_NEXT()

  VM_CASE(ForChunk) {
    const int64_t lo = (int64_t)vals[ins.a];
    const int64_t trip = (int64_t)vals[ins.b] - lo + 1;
    if (trip >= 64) {
      const VmFunc::ChunkLoop& cl = vm.chunk_loops[ins.c];
      int64_t done = 0;
      if (vm_run_chunk_for(cl, m, fn_idx, f, skips, sc, block_plans, lo, trip,
                           done) != 0)
        return 1;
      if (done == trip) {
        pc = ins.d;
      } else {  // the rest of the trips in the scalar loop
        vals[cl.iv] = (double)(lo + done);
        push_loop({lo + done, lo + trip, trip});
        pc = ins.e;
      }
    }
  }
  VM_NEXT()

  VM_CASE(ForFwdInit) {
    const int64_t lo = (int64_t)vals[ins.a];
    const int64_t hi = (int64_t)vals[ins.b];
    const int64_t trip = std::max<int64_t>(0, hi - lo + 1);
    if (trip <= 0) {
      if (ins.flags) push_loop({0, 0, 0});
      pc = ins.d;
    } else {
      vals[ins.c] = (double)lo;
      push_loop({lo, lo + trip, trip});
    }
  }
  VM_NEXT()

  VM_CASE(ForFwdNext) {
    VmLoopFrame& lf = top_loop();
    if (++lf.cur < lf.end) {
      vals[ins.a] = (double)lf.cur;
      pc = ins.b;
    } else if (!ins.flags) {
      pop_loop();
    }
  }
  VM_NEXT()

  VM_CASE(ForPushTrip)
  tape.push_trip(top_loop().trip);
  pop_loop();
  VM_NEXT()

  VM_CASE(ForRevInit) {
    const int64_t trip = (int64_t)vals[ins.a];
    if (trip <= 0) {
      pc = ins.b;
    } else {
      push_loop({trip, 0, trip});
    }
  }
  VM_NEXT()

  VM_CASE(ForRevNext) {
    VmLoopFrame& lf = top_loop();
    if (--lf.cur > 0) {
      pc = ins.a;
    } else {
      pop_loop();
    }
  }
  VM_NEXT()

  VM_CASE(WhileInit)
  push_loop({0, 0, 0});
  VM_NEXT()

  VM_CASE(WhileInc)
  ++top_loop().trip;
  VM_NEXT()

#ifndef STANLI_VM_THREADED
  default:
    throw std::logic_error("StanLIR: bad VM opcode");
}
}
#endif
#undef VM_CASE
#undef VM_NEXT
#ifdef STANLI_VM_THREADED
#undef VM_DISPATCH
#undef STANLI_VM_THREADED
#endif
}

int32_t vm_replay_for_body(const Module& m, uint32_t fn_idx, const Region& body,
                           IrFrame& f, Skips skips, VmScratch& sc,
                           BlockPlanCache* block_cache, ValueId iv_val,
                           int64_t lo, int64_t start, int64_t count) {
  VmCompiler compiler(m, m.functions[fn_idx], f, skips, block_cache);
  VmFunc vm;
  compiler.compile_region_into(body, vm);
  double* iv_ptr = f.vals + m.val_offset[iv_val.v];
  struct ReplayGuard {
    VmScratch& sc;
    std::vector<VmLoopFrame> saved_loops;
    ~ReplayGuard() { sc.loop_overflow.swap(saved_loops); }
  } guard{sc, {}};
  guard.saved_loops.swap(sc.loop_overflow);
  for (int64_t t = start; t < start + count; ++t) {
    *iv_ptr = (double)(lo + t);
    const int32_t rc = exec_vm(vm, m, fn_idx, f, skips, sc, block_cache);
    if (rc != 0) return 1;
  }
  return 0;
}

// The full chunks of 64 trips of a kForChunkReduce loop that the block
// executor cannot take, with the 64-lane sum that the block executor and
// the JIT give: each TargetAdd site's terms go into its own lane array,
// which chunk_reduce_64_plain sums and try_combine_chunk_* adds to the
// target. When the combine overflows, or a trip fails or throws, the terms
// are added one by one in trip order instead, as the scalar loop adds them.
// Sets `done` to the trips run.
int32_t vm_run_chunk_for(const VmFunc::ChunkLoop& cl, const Module& m,
                         uint32_t fn_idx, IrFrame& f, Skips skips,
                         VmScratch& sc, BlockPlanCache* block_plans, int64_t lo,
                         int64_t trip, int64_t& done) {
  // A chunk loop inside another one's kernel callback takes a capture of
  // its own.
  std::unique_ptr<ChunkCapture> own;
  ChunkCapture* const outer = sc.capture;
  if (outer) own = std::make_unique<ChunkCapture>();
  ChunkCapture& cap = outer ? *own : sc.chunk;
  double* const iv = f.vals + cl.iv;
  // exec_vm starts with an empty loop_overflow; the enclosing loops' frames
  // come back after.
  struct Guard {
    VmScratch& sc;
    ChunkCapture* outer;
    std::vector<VmLoopFrame> saved_loops;
    ~Guard() {
      sc.capture = outer;
      sc.loop_overflow.swap(saved_loops);
    }
  } guard{sc, outer, {}};
  guard.saved_loops.swap(sc.loop_overflow);
  const auto replay_log = [&]() {
    for (const ChunkTerm& t : cap.log) {
      if (t.compensated)
        fold_add(f.lp, t.v, f.lp_comp);
      else
        f.lp += t.v;
    }
  };
  done = 0;
  for (; done + 64 <= trip; done += 64) {
    cap.sites.clear();
    cap.log.clear();
    sc.capture = &cap;
    for (int64_t l = 0; l < 64; ++l) {
      cap.lane = l;
      *iv = (double)(lo + done + l);
      int32_t rc = 0;
      try {
        rc = exec_vm(*cl.body, m, fn_idx, f, skips, sc, block_plans);
      } catch (...) {
        sc.capture = outer;
        replay_log();
        throw;
      }
      if (rc != 0) {
        sc.capture = outer;
        replay_log();
        return 1;
      }
    }
    sc.capture = outer;
    double tent_lp = f.lp;
    double tent_comp = f.lp_comp;
    bool ok = true;
    for (const ChunkSite& site : cap.sites) {
      const double cs = chunk_reduce_64_plain(site.lanes);
      if (site.compensated) {
        if (!try_combine_chunk_comp(tent_lp, tent_comp, cs, tent_lp,
                                    tent_comp)) {
          ok = false;
          break;
        }
      } else if (!try_combine_chunk_plain(tent_lp, cs, tent_lp)) {
        ok = false;
        break;
      }
    }
    if (ok) {
      f.lp = tent_lp;
      f.lp_comp = tent_comp;
    } else {
      replay_log();
    }
  }
  return 0;
}

// Runs a compiled VM function on `frame`, saving any thrown exception on it.
int32_t run_vm_function(const VmFunc& vm, const Module& m, uint32_t fn_idx,
                        IrFrame& frame, Skips skips, VmScratch& sc,
                        BlockPlanCache* block_plans = nullptr) noexcept {
  try {
    const double outer_comp = frame.lp_comp;
    frame.lp_comp = 0.0;
    const int32_t rc = exec_vm(vm, m, fn_idx, frame, skips, sc, block_plans);
    sc.loop_overflow.clear();
    if (rc == 0) frame.lp += frame.lp_comp;
    frame.lp_comp = rc == 0 ? outer_comp : 0.0;
    return rc;
  } catch (...) {
    sc.loop_overflow.clear();
    frame.lp_comp = 0.0;
    frame.exception = std::current_exception();
    return 1;
  }
}

}  // namespace

int32_t interpret(const Module& m, uint32_t fn_idx, IrFrame& frame) noexcept {
  try {
    BlockPlanCache block_plans;
    VmCompiler compiler(m, m.functions[fn_idx], frame, Skips{}, &block_plans);
    VmFunc vm;
    compiler.compile_into(vm);
    VmScratch sc;
    return run_vm_function(vm, m, fn_idx, frame, Skips{}, sc, &block_plans);
  } catch (...) {
    frame.lp_comp = 0.0;
    frame.exception = std::current_exception();
    return 1;
  }
}

int32_t interpret_op(const Module& m, uint32_t fn_idx, IrFrame& frame,
                     OpId oi) noexcept {
  try {
    const Op op = m.op(oi);
    if (op.kind == OpKind::CallKernel || op.kind == OpKind::Rng) {
      return ColdCtx{m, m.functions[fn_idx], frame, Skips{}}.exec_fallback_op(
          oi);
    }
    VmCompiler compiler(m, m.functions[fn_idx], frame, Skips{});
    VmFunc vm;
    compiler.compile_single_op_into(oi, vm);
    VmScratch sc;
    return exec_vm(vm, m, fn_idx, frame, Skips{}, sc);
  } catch (...) {
    frame.exception = std::current_exception();
    return 1;
  }
}

// The JIT's per-op fallback (jit_veclift.hpp): interpret_op with the op's
// VM code compiled once and kept, and a block-plan cache of its own, so
// that an op that the JIT does not lower costs what it costs in the VM.
struct CachedOpVm {
  VmFunc vm;
  BlockPlanCache plans;
  VmScratch sc;
  const double* data = nullptr;
  bool kernel = false;
  Skips skips;
};

void* interpret_op_prepare(const Module& m, uint32_t fn_idx, IrFrame& frame,
                           OpId oi, const FallbackSkips& sk) noexcept {
  try {
    auto c = std::make_unique<CachedOpVm>();
    const Op op = m.op(oi);
    c->kernel = op.kind == OpKind::CallKernel || op.kind == OpKind::Rng;
    c->data = frame.data;
    c->skips = Skips{sk.skip, sk.n, sk.data, sk.source, sk.n_source};
    if (!c->kernel) {
      VmCompiler compiler(m, m.functions[fn_idx], frame, c->skips, &c->plans);
      compiler.compile_single_op_into(oi, c->vm);
    }
    return c.release();
  } catch (...) {
    return nullptr;
  }
}

void interpret_op_release(void* p) noexcept {
  delete static_cast<CachedOpVm*>(p);
}

int32_t interpret_op_cached(void* p, const Module& m, uint32_t fn_idx,
                            IrFrame& frame, OpId oi) noexcept {
  auto* c = static_cast<CachedOpVm*>(p);
  if (!c || (!c->kernel && c->data != frame.data))
    return interpret_op(m, fn_idx, frame, oi);
  try {
    if (c->kernel)
      return ColdCtx{m, m.functions[fn_idx], frame, c->skips}.exec_fallback_op(
          oi);
    return exec_vm(c->vm, m, fn_idx, frame, c->skips, c->sc, &c->plans);
  } catch (...) {
    frame.exception = std::current_exception();
    return 1;
  }
}

struct InterpRunner::VmCache {
  struct Slot {
    std::unique_ptr<VmFunc> func;
    BlockPlanCache block_plans;
  };
  std::vector<Slot> slots;
  VmScratch scratch;
};

// ---------------------------------------------------------------------------
// InterpRunner

SiteStorage::SiteStorage(const Module& m) {
  ctxs_.resize(m.sites.size() + kernel_call_ops(m));
  states_.resize(m.sites.size());
  state_ptrs_.assign(m.sites.size(), nullptr);
  bool any_state_stack = false;
  for (size_t k = 0; k < m.sites.size(); ++k) {
    const KernelSite& s = m.sites[k];
    if (s.make_state) {
      states_[k].reset(s.make_state(kernel_shape(s)));
      state_ptrs_[k] = states_[k].get();
      if (s.state_stack) any_state_stack = true;
    }
  }
  if (any_state_stack) state_stacks_.resize(m.sites.size());
}

void SiteStorage::bind(const Module& m, IrFrame& frame, EvalState& eval) {
  eval.work = &scratch_;
  frame.data = m.data_pool.empty() ? nullptr : m.data_pool.data();
  eval.data_rebound = false;
  frame.pool = m.pool.data();
  frame.ctxs = ctxs_.data();
  frame.n_ctxs = (int64_t)ctxs_.size();
  frame.eval_state = &eval;
  frame.states = state_ptrs_.data();
  frame.state_stacks = state_stacks_.empty() ? nullptr : state_stacks_.data();
  frame.module = &m;
  frame.op_cache = &op_cache_;
}

void SiteStorage::reset_state_stacks() noexcept {
  if (state_stacks_.empty()) return;
  for (KernelStateStack& s : state_stacks_) s.reset();
}

void SiteStorage::rewind_state_stacks() noexcept {
  if (state_stacks_.empty()) return;
  for (KernelStateStack& s : state_stacks_) s.rewind_cursor();
}

FrameOpCache::~FrameOpCache() {
  for (auto& kv : ops) interpret_op_release(kv.second);
}

namespace {
// `m`, after checking (under STANLI_VERIFY_IR) that it is at IrStage::Core,
// before anything is built from it.
const Module& verified_core(const Module& m) {
  assert_module_valid(m, IrStage::Core, "InterpRunner");
  return m;
}
}  // namespace

InterpRunner::InterpRunner(const Module& m, AdResult ad, uint32_t logprob_fn,
                           uint32_t wa_fn)
    : m_(verified_core(m)),
      ad_(ad),
      lp_fn_(logprob_fn),
      wa_fn_(wa_fn),
      sites_(m) {
  if (m.val_offset.size() != m.types.size())
    throw std::logic_error("StanLIR: call layout_values before running");
  vals_.assign((size_t)m.n_vals, 0.0);
  if (ad.fwdbwd_fn != kNone || ad.bwd_fn != kNone) {
    const uint32_t adj_fn = ad.fwdbwd_fn != kNone ? ad.fwdbwd_fn : ad.bwd_fn;
    const uint32_t io_fn = ad.fwdbwd_fn != kNone ? ad.fwdbwd_fn : ad.fwd_fn;
    const Function& bwd = m.functions[adj_fn];
    adj_.assign((size_t)bwd.n_adj, 0.0);
    adj_zero_ = bwd.n_adj_entry >= 0 ? bwd.n_adj_entry : (int64_t)adj_.size();
    const auto cells = [&](const std::vector<ValueId>& vs) {
      std::vector<CellAt> out;
      for (ValueId v : vs) {
        const uint32_t c =
            v.v < bwd.val_to_adj_cell.size() ? bwd.val_to_adj_cell[v.v] : kNone;
        out.push_back({c == kNone ? -1 : (int64_t)bwd.adj_cell_offset[c],
                       m.type(v).size()});
      }
      return out;
    };
    param_cells_ = cells(m.functions[io_fn].params);
    result_cells_ = cells(m.functions[io_fn].results);
    const auto values = [&](const std::vector<ValueId>& vs) {
      std::vector<CellAt> out;
      for (ValueId v : vs)
        out.push_back({(int64_t)m.val_offset[v.v], m.type(v).size()});
      return out;
    };
    param_vals_ = values(m.functions[io_fn].params);
    result_vals_ = values(m.functions[io_fn].results);
    if (ad.fwdbwd_fn != kNone && adj_zero_ == 0) {
      // Only allow skipping AdjZero(kAdjZeroPrefix) when the function contains
      // exactly one such op across all regions, that op is directly at the top
      // level of the entry region, no preceding top-level op (or anything
      // nested inside one) may touch adjoint state, and non-overlapping
      // parameter cells cover every element in [0, single_prefix).
      auto op_may_touch_adj = [&](auto&& self, const Op& op) -> bool {
        if (op.kind == OpKind::AdjZero || op.kind == OpKind::AdjRead ||
            op.kind == OpKind::AdjAccum)
          return true;
        if (op.kind == OpKind::CallKernel &&
            op.sub != (uint16_t)KernelCall::Forward &&
            op.sub != (uint16_t)KernelCall::ForwardSaveScratch)
          return true;
        for (int k = 0; k < op.n_regions; ++k) {
          for (OpId q : m.region(op.region_id(k)).ops)
            if (self(self, m.op(q))) return true;
        }
        return false;
      };
      int64_t prefix_count = 0;
      std::function<void(RegionId)> count_prefixes = [&](RegionId r) {
        for (OpId oi : m.region(r).ops) {
          const Op& op = m.op(oi);
          if (op.kind == OpKind::AdjZero && (op.law & kAdjZeroPrefix))
            ++prefix_count;
          for (int k = 0; k < op.n_regions; ++k)
            count_prefixes(op.region_id(k));
        }
      };
      const RegionId entry_body = m.functions[ad.fwdbwd_fn].body;
      count_prefixes(entry_body);
      int64_t single_prefix = 0;
      bool safe_top_level = false;
      if (prefix_count == 1) {
        for (OpId oi : m.region(entry_body).ops) {
          const Op& op = m.op(oi);
          if (op.kind == OpKind::AdjZero && (op.law & kAdjZeroPrefix)) {
            single_prefix = (int64_t)op.aux;
            safe_top_level = true;
            break;
          }
          if (op_may_touch_adj(op_may_touch_adj, op)) break;
        }
      }
      if (safe_top_level && single_prefix > 0 &&
          single_prefix <= (int64_t)adj_.size()) {
        std::vector<uint8_t> covered((size_t)single_prefix, 0);
        bool overlap = false;
        int64_t count = 0;
        for (const CellAt& p : param_cells_) {
          if (p.off < 0) continue;
          const int64_t end = std::min<int64_t>(p.off + p.len, single_prefix);
          for (int64_t j = p.off; j < end; ++j) {
            if (covered[(size_t)j]) {
              overlap = true;
              break;
            }
            covered[(size_t)j] = 1;
            ++count;
          }
          if (overlap) break;
        }
        if (!overlap && count == single_prefix) {
          az_prefix_ = single_prefix;
          prefix_covered_by_params_ = true;
        }
      }
    }
  }
  if (lp_fn_ != kNone) {
    const auto values = [&](const std::vector<ValueId>& vs) {
      std::vector<CellAt> out;
      for (ValueId v : vs)
        out.push_back({(int64_t)m.val_offset[v.v], m.type(v).size()});
      return out;
    };
    plain_param_vals_ = values(m.functions[lp_fn_].params);
    plain_result_vals_ = values(m.functions[lp_fn_].results);
  }
  frame_.vals = vals_.data();
  frame_.n_vals = (int64_t)vals_.size();
  frame_.adj = adj_.data();
  frame_.n_adj = (int64_t)adj_.size();
  sites_.bind(m, frame_, eval_);
  frame_.multi_sweep = ad.bwd_fn != kNone && m.functions[ad.bwd_fn].multi_sweep;
  std::vector<uint8_t> skip = fill_once_ops(m);
  if (!skip.empty()) {
    prefill_ = std::make_shared<Prefill>();
    std::vector<uint8_t> filled(m.types.size(), 0);
    for (uint32_t oi = 0; oi < (uint32_t)skip.size(); ++oi) {
      if (!skip[oi]) continue;
      const Op op = m.op(OpId{oi});
      const ValueId y = m.out(op, 0);
      if (filled[y.v]) continue;
      filled[y.v] = 1;
      const int64_t off = m.val_offset[y.v], len = m.types[y.v].size();
      if (skip[oi] == 1)
        std::memcpy(vals_.data() + off, m.pool.data() + op.aux,
                    (size_t)len * sizeof(double));
      else if ((size_t)op.aux + (size_t)len <= m.data_pool.size())
        prefill_->args.push_back({off, len, op.aux});
      else {
        // Outside the module's data: every duplicate op for y.v must copy.
        for (uint32_t oj = 0; oj < (uint32_t)skip.size(); ++oj)
          if (skip[oj] == 2 && m.out(m.op(OpId{oj}), 0).v == y.v) skip[oj] = 0;
      }
    }
    // Generated code reads values of two or more elements in place.
    for (uint32_t oi = 0; oi < (uint32_t)skip.size(); ++oi) {
      if (!skip[oi]) continue;
      const ValueId y = m.out(m.op(OpId{oi}), 0);
      if (m.types[y.v].size() < 2) continue;
      if (prefill_->source.empty()) prefill_->source.assign(m.types.size(), -1);
      prefill_->source[y.v] = (int32_t)oi;
    }
    prefill_->skip = std::move(skip);
    fill_args();
  }
}

int64_t InterpRunner::n_params() const {
  const uint32_t fn = ad_.fwdbwd_fn != kNone ? ad_.fwdbwd_fn
                      : ad_.fwd_fn != kNone  ? ad_.fwd_fn
                      : lp_fn_ != kNone      ? lp_fn_
                                             : wa_fn_;
  int64_t n = 0;
  for (ValueId p : m_.functions[fn].params) n += m_.type(p).size();
  return n;
}

int64_t InterpRunner::n_results() const {
  const uint32_t fn = ad_.fwdbwd_fn != kNone ? ad_.fwdbwd_fn
                      : ad_.fwd_fn != kNone  ? ad_.fwd_fn
                      : lp_fn_ != kNone      ? lp_fn_
                                             : wa_fn_;
  int64_t n = 0;
  for (ValueId r : m_.functions[fn].results) n += m_.type(r).size();
  return n;
}

// Inline: a small model's whole evaluation costs a few times this setup,
// and every caller is in this file.
inline void InterpRunner::prepare_eval(int32_t /*mode*/, bool values_only) {
  // set_data may have bound other data, or the module's again.
  if (prefill_ && frame_.data != prefill_->data) fill_args();
  frame_.reverse_ready = false;
  // Cleared only when set: releasing an exception_ptr costs a call even
  // when it is empty.
  if (frame_.exception) frame_.exception = nullptr;
  eval_.values_only = values_only;
  eval_.no_reverse = values_only;
  eval_.wa_rng = nullptr;
}

inline void InterpRunner::prepare(int32_t mode, bool values_only) {
  prepare_eval(mode, values_only);
  frame_.tape.reset();
  sites_.reset_state_stacks();
  frame_.lp = 0.0;
  frame_.mode = mode;
}

namespace {
// Callbacks copy a few scalars per call, where a call to memcpy costs more
// than the copy.
inline void copy_values(double* dst, const double* src, int64_t n) {
  if (n <= 4) {
    for (int64_t k = 0; k < n; ++k) dst[k] = src[k];
  } else {
    std::memcpy(dst, src, (size_t)n * sizeof(double));
  }
}
}  // namespace

// Runs fn through direct_'s entry `entry` when its code is current, and
// through run_or_throw otherwise. A fork leaves direct_'s entries stale:
// run_or_throw installs the code again, and direct_ takes the new entries.
#define STANLI_RUN_DIRECT(entry, fn)                                           \
  do {                                                                         \
    if (direct_ && JitRunner::current(direct_)) {                              \
      if (stanli::call_jit(direct_.entry, &frame_, direct_.base) != 0)         \
        throw_failure();                                                       \
    } else if (direct_) {                                                      \
      direct_ = JitDirect();                                                   \
      update_fast_grad();                                                      \
      run_or_throw(fn);                                                        \
      direct_ = ad_.fwdbwd_fn != kNone ? jit_->direct(ad_.fwdbwd_fn, kNone)    \
                                       : jit_->direct(ad_.fwd_fn, ad_.bwd_fn); \
      update_fast_grad();                                                      \
    } else {                                                                   \
      run_or_throw(fn);                                                        \
    }                                                                          \
  } while (0)

void InterpRunner::load_params(const Function& fn, const double* params) {
  for (ValueId p : fn.params) {
    const int64_t len = m_.type(p).size();
    copy_values(vals_.data() + m_.val_offset[p.v], params, len);
    params += len;
  }
}

struct InterpRunner::FastGradState {
  static constexpr size_t kMaxInlineScalars = 16;

  IrFrame* frame = nullptr;
  EvalState* eval = nullptr;
  JitDirect::EntryFn fwd = nullptr;
  JitDirect::EntryFn bwd = nullptr;
  const void* base = nullptr;
  const void* exec = nullptr;
  const double* expected_data = nullptr;
  double* vals = nullptr;
  double* adj = nullptr;
  size_t adj_zero = 0;
  const CellAt* param_vals = nullptr;
  const CellAt* param_cells = nullptr;
  size_t n_param_vals = 0;
  size_t n_param_cells = 0;
  size_t n_scalar = 0;
  int64_t val_offs[kMaxInlineScalars]{};
  int64_t adj_offs[kMaxInlineScalars]{};
  FastGradFn fn;

#ifdef STANLI_HAS_JIT
  static inline bool current(const FastGradState& s) noexcept {
    return s.exec != nullptr &&
           cppjit::is_current(*static_cast<const cppjit::ExecMem*>(s.exec)) &&
           s.frame->data == s.expected_data;
  }

  static inline void prepare(const FastGradState& s) noexcept {
    IrFrame* f = s.frame;
    f->reverse_ready = false;
    if (f->exception) [[unlikely]]
      f->exception = nullptr;
    EvalState* ev = s.eval;
    ev->values_only = false;
    ev->no_reverse = false;
    ev->wa_rng = nullptr;
    f->tape.reset();
    f->lp = 0.0;
    f->lp_adj = 1.0;
    f->mode = 0;
  }

  template <bool Negate>
  static int32_t joint_scalar(void* ctx, const double* q, double* lp_out,
                              double* grad_out) noexcept {
    const auto& s = *static_cast<const FastGradState*>(ctx);
    if (!current(s)) [[unlikely]]
      return -1;
    prepare(s);
    double* vals = s.vals;
    double* adj = s.adj;
    const size_t n = s.n_scalar;
    for (size_t i = 0; i < n; ++i) vals[s.val_offs[i]] = q[i];
    zero_values(adj, s.adj_zero);
    if (stanli::call_jit(s.fwd, s.frame, s.base) != 0) [[unlikely]]
      return 1;
    if constexpr (Negate) {
      for (size_t i = 0; i < n; ++i) grad_out[i] = -adj[s.adj_offs[i]];
      *lp_out = -s.frame->lp;
    } else {
      for (size_t i = 0; i < n; ++i) grad_out[i] = adj[s.adj_offs[i]];
      *lp_out = s.frame->lp;
    }
    return 0;
  }

  template <bool Negate>
  static void write_out(const FastGradState& s, double* lp_out,
                        double* grad_out) noexcept {
    double* adj = s.adj;
    for (size_t i = 0; i < s.n_param_cells; ++i) {
      const auto p = s.param_cells[i];
      if (p.off >= 0) {
        if constexpr (Negate) {
          for (int64_t k = 0; k < p.len; ++k) grad_out[k] = -adj[p.off + k];
        } else {
          copy_values(grad_out, adj + p.off, p.len);
        }
      } else {
        for (int64_t k = 0; k < p.len; ++k) grad_out[k] = Negate ? -0.0 : 0.0;
      }
      grad_out += p.len;
    }
    *lp_out = Negate ? -s.frame->lp : s.frame->lp;
  }

  template <bool Negate>
  static int32_t joint(void* ctx, const double* q, double* lp_out,
                       double* grad_out) noexcept {
    const auto& s = *static_cast<const FastGradState*>(ctx);
    if (!current(s)) [[unlikely]]
      return -1;
    prepare(s);
    double* vals = s.vals;
    for (size_t i = 0; i < s.n_param_vals; ++i) {
      const auto p = s.param_vals[i];
      copy_values(vals + p.off, q, p.len);
      q += p.len;
    }
    zero_values(s.adj, s.adj_zero);
    if (stanli::call_jit(s.fwd, s.frame, s.base) != 0) [[unlikely]]
      return 1;
    write_out<Negate>(s, lp_out, grad_out);
    return 0;
  }

  template <bool Negate>
  static int32_t split(void* ctx, const double* q, double* lp_out,
                       double* grad_out) noexcept {
    const auto& s = *static_cast<const FastGradState*>(ctx);
    if (!current(s)) [[unlikely]]
      return -1;
    prepare(s);
    double* vals = s.vals;
    for (size_t i = 0; i < s.n_param_vals; ++i) {
      const auto p = s.param_vals[i];
      copy_values(vals + p.off, q, p.len);
      q += p.len;
    }
    if (stanli::call_jit(s.fwd, s.frame, s.base) != 0) [[unlikely]]
      return 1;
    zero_values(s.adj, s.adj_zero);
    s.frame->lp_adj = 1.0;
    s.frame->mode = 0;
    if (stanli::call_jit(s.bwd, s.frame, s.base) != 0) [[unlikely]]
      return 1;
    write_out<Negate>(s, lp_out, grad_out);
    return 0;
  }
#endif
};

void InterpRunner::update_fast_grad() {
  if (fast_grad_) {
    fast_grad_->exec = nullptr;
    fast_grad_->fwd = nullptr;
    fast_grad_->bwd = nullptr;
    fast_grad_->base = nullptr;
    fast_grad_->fn = FastGradFn{};
  }
#ifdef STANLI_HAS_JIT
  if (!direct_ || !jit_ || frame_.state_stacks || frame_.multi_sweep) return;
  if (prefill_ && frame_.data != prefill_->data) return;
  if (ad_.fwdbwd_fn == kNone &&
      (ad_.fwd_fn == kNone || ad_.bwd_fn == kNone || !direct_.bwd))
    return;
  if (!JitRunner::current(direct_)) return;
  if (!fast_grad_) fast_grad_ = std::make_shared<FastGradState>();
  FastGradState* s = fast_grad_.get();
  s->frame = &frame_;
  s->eval = &eval_;
  s->fwd = direct_.fwd;
  s->bwd = ad_.fwdbwd_fn != kNone ? nullptr : direct_.bwd;
  s->base = direct_.base;
  s->expected_data = frame_.data;
  s->vals = vals_.data();
  s->adj = adj_.data();
  s->adj_zero = static_cast<size_t>(adj_zero_);
  s->param_vals = param_vals_.data();
  s->param_cells = param_cells_.data();
  s->n_param_vals = param_vals_.size();
  s->n_param_cells = param_cells_.size();
  s->fn.ctx = s;
  if (ad_.fwdbwd_fn != kNone) {
    bool scalar_ok = param_vals_.size() == param_cells_.size() &&
                     param_vals_.size() <= FastGradState::kMaxInlineScalars;
    for (size_t i = 0; scalar_ok && i < param_vals_.size(); ++i) {
      if (param_vals_[i].len != 1 || param_cells_[i].len != 1 ||
          param_cells_[i].off < 0)
        scalar_ok = false;
    }
    if (scalar_ok) {
      s->n_scalar = param_vals_.size();
      for (size_t i = 0; i < s->n_scalar; ++i) {
        s->val_offs[i] = param_vals_[i].off;
        s->adj_offs[i] = param_cells_[i].off;
      }
      s->fn.fn = &FastGradState::joint_scalar<false>;
      s->fn.fn_neg = &FastGradState::joint_scalar<true>;
    } else {
      s->fn.fn = &FastGradState::joint<false>;
      s->fn.fn_neg = &FastGradState::joint<true>;
    }
  } else {
    s->fn.fn = &FastGradState::split<false>;
    s->fn.fn_neg = &FastGradState::split<true>;
  }
  s->exec = direct_.exec;
#endif
}

FastGradFn InterpRunner::fast_grad() const noexcept {
  return fast_grad_ ? fast_grad_->fn : FastGradFn{};
}

FastCallbackFn InterpRunner::fast_callback() const noexcept {
  FastCallbackFn fc;
#ifdef STANLI_HAS_JIT
  if (!direct_ || !jit_ || frame_.state_stacks) return fc;
  if (prefill_ && frame_.data != prefill_->data) return fc;
  if (!JitRunner::current(direct_)) return fc;
  fc.frame = const_cast<IrFrame*>(&frame_);
  fc.eval = const_cast<EvalState*>(&eval_);
  fc.base = direct_.base;
  if (ad_.fwdbwd_fn == kNone && ad_.fwd_fn != kNone && ad_.bwd_fn != kNone &&
      direct_.bwd) {
    fc.fwd = direct_.fwd;
    fc.bwd = direct_.bwd;
    fc.jac = direct_.jac;
    fc.vals = const_cast<double*>(vals_.data());
    fc.adj = const_cast<double*>(adj_.data());
    fc.adj_zero = static_cast<size_t>(adj_zero_);
    fc.param_vals = param_vals_.data();
    fc.n_param_vals = param_vals_.size();
    fc.param_cells = param_cells_.data();
    fc.n_param_cells = param_cells_.size();
    fc.result_cells = result_cells_.data();
    fc.n_result_cells = result_cells_.size();
  }
  if (lp_fn_ != kNone && direct_.plain) {
    fc.plain = direct_.plain;
    fc.vals = const_cast<double*>(vals_.data());
    fc.plain_param_vals = plain_param_vals_.data();
    fc.n_plain_param_vals = plain_param_vals_.size();
    fc.plain_result_vals = plain_result_vals_.data();
    fc.n_plain_result_vals = plain_result_vals_.size();
  }
#endif
  return fc;
}

void InterpRunner::set_jit(std::shared_ptr<const JitRunner> code) {
  jit_ = std::move(code);
  direct_ = JitDirect();
  // Generated code reads each site's idata and udata from the frame.
  if (jit_) {
    JitRunner::bind_sites(m_, frame_);
    if (ad_.fwdbwd_fn != kNone)
      direct_ = jit_->direct(ad_.fwdbwd_fn, kNone, lp_fn_);
    else if (ad_.fwd_fn != kNone && ad_.bwd_fn != kNone)
      direct_ = jit_->direct(ad_.fwd_fn, ad_.bwd_fn, lp_fn_);
    else if (lp_fn_ != kNone)
      direct_ = jit_->direct(lp_fn_, kNone, lp_fn_);
  }
  update_fast_grad();
}

void InterpRunner::set_values_jit(std::shared_ptr<const JitRunner> code) {
  values_jit_ = std::move(code);
  if (values_jit_) JitRunner::bind_sites(m_, frame_);
}

void InterpRunner::throw_failure() {
  frame_.reverse_ready = false;
  sites_.reset_state_stacks();
  // A failed C++ JIT entry returns without touching lp_comp; leave it as a
  // failed run_vm_function does.
  frame_.lp_comp = 0.0;
  std::exception_ptr e = frame_.exception;
  frame_.exception = nullptr;
  if (!e) throw std::logic_error("StanLIR: failure without an exception");
  std::rethrow_exception(e);
}

void InterpRunner::run_or_throw(uint32_t fn) {
  Skips skips;
  if (prefill_) {
    // A backward runs without prepare; set_data may have come between.
    if (frame_.data != prefill_->data) fill_args();
    skips.skip = prefill_->skip.data();
    skips.n = prefill_->skip.size();
    skips.data = prefill_->data;
    skips.source = prefill_->source.data();
    skips.n_source = prefill_->source.size();
  }
  const JitRunner* code =
      values_jit_ && fn == lp_fn_ ? values_jit_.get() : jit_.get();
  int32_t status = 0;
  if (code) {
    status = code->run(m_, fn, frame_);
  } else {
    if (!vm_cache_) {
      auto cache = std::make_shared<VmCache>();
      cache->slots.resize(m_.functions.size());
      vm_cache_ = std::move(cache);
    }
    VmCache::Slot& slot = vm_cache_->slots[fn];
    if (!slot.func || slot.func->bound_data != frame_.data) {
      VmCompiler compiler(m_, m_.functions[fn], frame_, skips,
                          &slot.block_plans);
      slot.func = compiler.compile();
    }
    status = run_vm_function(*slot.func, m_, fn, frame_, skips,
                             vm_cache_->scratch, &slot.block_plans);
  }
  if (status != 0) throw_failure();
}

double InterpRunner::forward(const double* params) {
  if (ad_.fwdbwd_fn != kNone) {
    const int64_t np = n_params();
    last_params_.assign(params, params + np);
    if (lp_fn_ != kNone) {
      const double lp = forward_double(params);
      frame_.reverse_ready = true;
      return lp;
    }
    prepare(0, false);
    const double* src = params;
    for (const CellAt& p : param_vals_) {
      copy_values(vals_.data() + p.off, src, p.len);
      src += p.len;
    }
    zero_values(adj_.data(), (size_t)adj_zero_);
    frame_.lp_adj = 1.0;
    STANLI_RUN_DIRECT(fwd, ad_.fwdbwd_fn);
    frame_.reverse_ready = true;
    return frame_.lp;
  }
  prepare(0, false);
  if (ad_.bwd_fn != kNone) {
    // param_vals_ holds the forward's parameters (the constructor's).
    for (const CellAt& p : param_vals_) {
      copy_values(vals_.data() + p.off, params, p.len);
      params += p.len;
    }
    STANLI_RUN_DIRECT(fwd, ad_.fwd_fn);
  } else {
    load_params(m_.functions[ad_.fwd_fn], params);
    run_or_throw(ad_.fwd_fn);
  }
  frame_.reverse_ready = true;
  return frame_.lp;
}

double InterpRunner::gradient(const double* params, double lp_adj,
                              double* grad) {
  if (ad_.fwdbwd_fn == kNone) {
    const double lp = forward(params);
    run_backward(nullptr, lp_adj, grad);
    return lp;
  }
  prepare(0, false);
  for (const CellAt& p : param_vals_) {
    copy_values(vals_.data() + p.off, params, p.len);
    params += p.len;
  }
  zero_values(adj_.data(), (size_t)adj_zero_);
  frame_.lp_adj = lp_adj;
  STANLI_RUN_DIRECT(fwd, ad_.fwdbwd_fn);
  for (const CellAt& p : param_cells_) {
    if (p.off >= 0)
      copy_values(grad, adj_.data() + p.off, p.len);
    else
      std::fill(grad, grad + p.len, 0.0);
    grad += p.len;
  }
  return frame_.lp;
}

std::vector<int64_t> InterpRunner::param_lengths() const {
  std::vector<int64_t> out;
  out.reserve(param_vals_.size());
  for (const CellAt& p : param_vals_) out.push_back(p.len);
  return out;
}

bool InterpRunner::gradient_chunk_add(const double* params, bool reload_all,
                                      bool skip_prefix, double* const* dst_ptrs,
                                      size_t n_dsts, double* lp_out,
                                      bool* prefix_clean_out) {
  if (ad_.fwdbwd_fn == kNone || param_vals_.size() < 2 ||
      param_vals_[0].len != 1 || param_vals_[1].len != 1 ||
      n_dsts != param_cells_.size())
    return false;
  prepare(0, false);
  if (reload_all) {
    const double* src = params;
    for (const CellAt& p : param_vals_) {
      copy_values(vals_.data() + p.off, src, p.len);
      src += p.len;
    }
  } else {
    vals_[param_vals_[0].off] = params[0];
    vals_[param_vals_[1].off] = params[1];
  }
  zero_values(adj_.data(), (size_t)adj_zero_);
  frame_.lp_adj = 1.0;
  const bool use_skip = skip_prefix && prefix_covered_by_params_;
  struct SkipGuard {
    int32_t& flag;
    ~SkipGuard() { flag = 0; }
  };
  frame_.skip_adj_zero_prefix = use_skip ? 1 : 0;
  SkipGuard skip_guard{frame_.skip_adj_zero_prefix};
  STANLI_RUN_DIRECT(fwd, ad_.fwdbwd_fn);
  if (prefix_covered_by_params_ && prefix_clean_out) {
    for (size_t i = 0; i < n_dsts; ++i) {
      const CellAt& p = param_cells_[i];
      if (p.off < 0) continue;
      double* src = adj_.data() + p.off;
      double* dst = dst_ptrs[i];
      if (dst) {
        for (int64_t k = 0; k < p.len; ++k) {
          dst[k] += src[k];
          src[k] = 0.0;
        }
      } else if (p.off < az_prefix_) {
        const int64_t zlen = std::min<int64_t>(p.len, az_prefix_ - p.off);
        zero_values(src, (size_t)zlen);
      }
    }
    *prefix_clean_out = true;
  } else {
    for (size_t i = 0; i < n_dsts; ++i) {
      double* dst = dst_ptrs[i];
      if (!dst) continue;
      const CellAt& p = param_cells_[i];
      if (p.off < 0) continue;
      const double* src = adj_.data() + p.off;
      for (int64_t k = 0; k < p.len; ++k) dst[k] += src[k];
    }
    if (prefix_clean_out) *prefix_clean_out = false;
  }
  *lp_out = frame_.lp;
  return true;
}

void InterpRunner::run_backward(const double* seeds, double lp_adj,
                                double* grad, bool continue_params) {
  if (ad_.fwdbwd_fn != kNone) {
    if (!frame_.reverse_ready)
      throw std::logic_error(
          "StanLIR: a reverse sweep needs a successful forward first");
    if (seeds || continue_params)
      throw std::logic_error(
          "StanLIR: joint FwdBwd does not support seeded or continued reverse");
    frame_.reverse_ready = false;
    (void)gradient(last_params_.data(), lp_adj, grad);
    return;
  }
  if (!frame_.reverse_ready)
    throw std::logic_error(
        "StanLIR: a reverse sweep needs a successful forward first");
  zero_values(adj_.data(), (size_t)adj_zero_);
  if (frame_.multi_sweep) {
    frame_.tape.rewind_cursors();
    sites_.rewind_state_stacks();
  } else {
    frame_.reverse_ready = false;
  }
  frame_.lp_adj = lp_adj;
  frame_.mode = 0;
  // adj_ is zero here, so each seed adds to its cell: a cell that several
  // parameters or results share gets their sum, in this order.
  if (continue_params) {
    // The parameters' adjoints so far come first: everything this sweep
    // adds to them happens after them, as in the caller's own order.
    const double* start = grad;
    for (const CellAt& p : param_cells_) {
      if (p.off >= 0) {
        double* c = adj_.data() + p.off;
        for (int64_t k = 0; k < p.len; ++k) c[k] += start[k];
      }
      start += p.len;
    }
  }
  if (seeds) {
    for (const CellAt& r : result_cells_) {
      if (r.off >= 0) {
        double* c = adj_.data() + r.off;
        for (int64_t k = 0; k < r.len; ++k) c[k] += seeds[k];
      }
      seeds += r.len;
    }
  }
  STANLI_RUN_DIRECT(bwd, ad_.bwd_fn);
  for (const CellAt& p : param_cells_) {
    if (p.off >= 0)
      copy_values(grad, adj_.data() + p.off, p.len);
    else if (!continue_params)
      std::fill(grad, grad + p.len, 0.0);
    grad += p.len;
  }
}

void InterpRunner::callback_jacobian(const JacobianIo& io) {
  if (ad_.bwd_fn == kNone)
    throw std::logic_error("StanLIR: the program has no reverse function");
  // One fork check for the whole Jacobian.
  bool native = direct_ && JitRunner::current(direct_);
  if (native && direct_.jac) {
    // The entry loads the inputs and sets the tape, lp, lp_adj and mode.
    prepare_eval(0, false);
    if (stanli::call_jit(direct_.jac, &frame_, direct_.base, &io) != 0)
      throw_failure();
    frame_.reverse_ready = true;
    return;
  }
  prepare(0, false);
  for (size_t p = 0; p < param_vals_.size(); ++p)
    copy_values(vals_.data() + param_vals_[p].off, io.inputs[p],
                param_vals_[p].len);
  if (native) {
    if (stanli::call_jit(direct_.fwd, &frame_, direct_.base) != 0)
      throw_failure();
  } else if (direct_) {
    // Installed before a fork: run() installs the code again, and direct_
    // takes its new entries.
    direct_ = JitDirect();
    run_or_throw(ad_.fwd_fn);
    direct_ = jit_->direct(ad_.fwd_fn, ad_.bwd_fn, lp_fn_);
    native = direct_ && JitRunner::current(direct_);
  } else {
    run_or_throw(ad_.fwd_fn);
  }
  frame_.reverse_ready = true;
  if (double* out = io.results)
    for (const CellAt& r : result_vals_) {
      copy_values(out, vals_.data() + r.off, r.len);
      out += r.len;
    }
  if (!jac_zero_ready_) {
    const Function& fwd = m_.functions[ad_.fwd_fn];
    std::vector<ValueId> ends = fwd.params;
    ends.insert(ends.end(), fwd.results.begin(), fwd.results.end());
    jac_zero_ = touched_adjoint_ranges(m_, ad_.bwd_fn, ends);
    jac_zero_ready_ = true;
  }
  double* const adj = adj_.data();
  int64_t row = 0;
  for (const CellAt& r : result_cells_) {
    for (int64_t k = 0; k < r.len; ++k, ++row) {
      if (!frame_.reverse_ready)
        throw std::logic_error(
            "StanLIR: a reverse sweep needs a successful forward first");
      // The sweep reads and writes no cell outside jac_zero_, so this is
      // the sweep from an all-zero array. A callback's array is often a few
      // dozen cells, where stores cost less than a call to memset; the
      // compiler fence (no instruction) keeps the compiler from turning
      // the loop into one.
      for (const AdjRange& z : jac_zero_) {
        double* d = adj + z.begin;
        const int64_t n = z.end - z.begin;
        if (n > 64) {
          std::memset(d, 0, (size_t)n * sizeof(double));
          continue;
        }
        for (int64_t k = 0; k < n; ++k) {
          d[k] = 0.0;
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }
      }
      if (frame_.multi_sweep) {
        frame_.tape.rewind_cursors();
        sites_.rewind_state_stacks();
      } else {
        frame_.reverse_ready = false;
      }
      frame_.lp_adj = 0.0;
      frame_.mode = 0;
      if (r.off >= 0) adj[r.off + k] = 1.0;
      if (native) {
        if (stanli::call_jit(direct_.bwd, &frame_, direct_.base) != 0)
          throw_failure();
      } else {
        run_or_throw(ad_.bwd_fn);
      }
      for (size_t p = 0; p < param_cells_.size(); ++p) {
        double* dst = io.cols[p];
        if (!dst) continue;
        dst += row * io.row_stride[p];
        const CellAt& c = param_cells_[p];
        if (c.off >= 0)
          copy_values(dst, adj + c.off, c.len);
        else
          for (int64_t j = 0; j < c.len; ++j) dst[j] = 0.0;
      }
    }
  }
}

#undef STANLI_RUN_DIRECT

void InterpRunner::backward(double* grad) { run_backward(nullptr, 1.0, grad); }

void InterpRunner::reverse(const double* seeds, double lp_adj, double* grad) {
  run_backward(seeds, lp_adj, grad);
}

void InterpRunner::reverse_continue(const double* seeds, double lp_adj,
                                    double* grad) {
  run_backward(seeds, lp_adj, grad, true);
}

void InterpRunner::read_results(uint32_t fn, double* out) const {
  if ((fn == ad_.fwdbwd_fn && ad_.fwdbwd_fn != kNone) ||
      (fn == ad_.fwd_fn && ad_.bwd_fn != kNone)) {
    // result_vals_ holds the forward's results (the constructor's).
    for (const CellAt& r : result_vals_) {
      copy_values(out, vals_.data() + r.off, r.len);
      out += r.len;
    }
    return;
  }
  for (ValueId r : m_.functions[fn].results) {
    const int64_t len = m_.type(r).size();
    std::memcpy(out, vals_.data() + m_.val_offset[r.v],
                (size_t)len * sizeof(double));
    out += len;
  }
}

double InterpRunner::forward_double(const double* params, WaRng* rng) {
  const uint32_t fn = lp_fn_ != kNone          ? lp_fn_
                      : ad_.fwdbwd_fn != kNone ? ad_.fwdbwd_fn
                                               : ad_.fwd_fn;
  prepare(1, true);
  eval_.wa_rng = rng;
  load_params(m_.functions[fn], params);
  run_or_throw(fn);
  frame_.tape.reset();
  sites_.reset_state_stacks();
  return frame_.lp;
}

void InterpRunner::write_array(const double* params, double* out, WaRng* rng) {
  if (wa_fn_ == kNone)
    throw std::logic_error("StanLIR: no write_array function");
  prepare(2, true);
  eval_.wa_rng = rng;
  const Function& fn = m_.functions[wa_fn_];
  load_params(fn, params);
  run_or_throw(wa_fn_);
  frame_.tape.reset();
  sites_.reset_state_stacks();
  for (ValueId r : fn.results) {
    const int64_t len = m_.type(r).size();
    std::memcpy(out, vals_.data() + m_.val_offset[r.v],
                (size_t)len * sizeof(double));
    out += len;
  }
}

void InterpRunner::callback_forward(const double* params, double* results) {
  forward(params);
  for (ValueId r : m_.functions[ad_.fwd_fn].results) {
    const int64_t len = m_.type(r).size();
    copy_values(results, vals_.data() + m_.val_offset[r.v], len);
    results += len;
  }
}

void InterpRunner::callback_backward(const double* seeds, double* grad) {
  run_backward(seeds, 0.0, grad);
}

}  // namespace ir
}  // namespace stanli

// ---------------------------------------------------------------------------
// C callouts

using stanli::KernelCtx;
using stanli::ir::IrFrame;
using stanli::ir::KernelFn;

extern "C" int32_t stanli_ir_call(KernelCtx* ctx, KernelFn fn,
                                  IrFrame* frame) noexcept {
  try {
    if (!fn) throw std::logic_error("StanLIR: kernel without an entry");
    fn(*ctx);
    return 0;
  } catch (...) {
    frame->exception = std::current_exception();
    return 1;
  }
}

namespace {

extern "C" double jit_unary_pullback(uint32_t op, double x, double y,
                                     double seed, double acc) noexcept {
  try {
    stanli::ir::unary_pullback((stanli::ir::UnaryOp)(op & 0xFFFFu), op >> 16, x,
                               y, seed, acc);
  } catch (...) {
    acc = std::numeric_limits<double>::quiet_NaN();
  }
  return acc;
}
// Flattened so that the compiler inlines binary_pullback here, whatever else
// this file holds: the JIT calls this once per lane of a block loop's
// pullback.
extern "C" [[gnu::flatten]] void jit_binary_pullback(uint32_t op, uint32_t law,
                                                     double a, double b,
                                                     double y, double seed,
                                                     double* adj) noexcept {
  try {
    stanli::ir::binary_pullback((stanli::ir::BinaryOp)op, (uint8_t)law, a, b, y,
                                seed, adj[0], adj[1]);
  } catch (...) {
    adj[0] = adj[1] = std::numeric_limits<double>::quiet_NaN();
  }
}

// Bulk moves for long values (jit_veclift_vec.cpp). Each element gets the
// bits that the interpreter's element-by-element loop gives it; the
// compiler may vectorize these loops because the ranges do not overlap.
extern "C" void jit_bulk_copy(double* dst, const double* src,
                              int64_t n) noexcept {
  std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(double));
}
extern "C" STANLI_ALIGN_FUNCTION_64 void jit_bulk_add_adj(
    double* __restrict dst, const double* __restrict src, int64_t n) noexcept {
  if (n >= stanli::jit_tier1::kMinBulkAddN) {
    if (const auto* k = stanli::jit_tier1::dispatch()) {
      stanli::call_jit(k->bulk_add_adj, dst, src, n);
      return;
    }
  }
  for (int64_t k = 0; k < n; ++k) dst[k] += src[k];
}

#define STANLI_DEFINE_JIT_BLOCK_FN_1(WRAPPER, C_FN)      \
  extern "C" void WRAPPER(const double* in, double* out, \
                          int32_t nb) noexcept {         \
    stanli::block_math::C_FN(in, out, nb);               \
  }
#define STANLI_DEFINE_JIT_BLOCK_FN_2(WRAPPER, C_FN)                      \
  extern "C" void WRAPPER(const double* a, const double* b, double* out, \
                          int32_t nb) noexcept {                         \
    stanli::block_math::C_FN(a, b, out, nb);                             \
  }
#define STANLI_DEFINE_JIT_BLOCK_FN_3(WRAPPER, C_FN)                          \
  extern "C" void WRAPPER(const double* a, const double* b, const double* c, \
                          double* out, int32_t nb) noexcept {                \
    stanli::block_math::C_FN(a, b, c, out, nb);                              \
  }
#define STANLI_DEFINE_JIT_BLOCK_CALLOUT(suffix, wrapper, c_fn, kind, sub, \
                                        arity, ...)                       \
  STANLI_DEFINE_JIT_BLOCK_FN_##arity(wrapper, c_fn)
STANLI_BLOCK_CALLOUT_LIST(STANLI_DEFINE_JIT_BLOCK_CALLOUT)
#undef STANLI_DEFINE_JIT_BLOCK_CALLOUT
#undef STANLI_DEFINE_JIT_BLOCK_FN_3
#undef STANLI_DEFINE_JIT_BLOCK_FN_2
#undef STANLI_DEFINE_JIT_BLOCK_FN_1

template <typename F>
const void* fn_ptr(F* f) {
  return reinterpret_cast<const void*>(f);
}

}  // namespace

// Each callout has its ABI type.
#define STANLI_JIT_CHECK_FN(fn, type)                            \
  static_assert(std::is_convertible<decltype(&fn), type>::value, \
                #fn " does not have the ABI type " #type)
#define STANLI_JIT_CHECK_BLOCK_FN(suffix, wrapper, c_fn, kind, sub, arity, \
                                  abi_ty, ...)                             \
  STANLI_JIT_CHECK_FN(wrapper, abi_ty);
STANLI_BLOCK_CALLOUT_LIST(STANLI_JIT_CHECK_BLOCK_FN)
#undef STANLI_JIT_CHECK_BLOCK_FN
#undef STANLI_JIT_CHECK_FN
static_assert(offsetof(IrFrame, states) % alignof(void*) == 0 &&
                  offsetof(IrFrame, state_stacks) % alignof(void*) == 0 &&
                  offsetof(IrFrame, module) % alignof(void*) == 0 &&
                  offsetof(IrFrame, ctx_bound) % alignof(uint64_t) == 0 &&
                  offsetof(KernelCtx, state) % alignof(void*) == 0,
              "generated code loads these pointers aligned");

// compile_block_prog reads the block callouts (and their slopes) from this
// table for the lane loops that the interpreter and the JIT share.
extern "C" const void* const* stanli_jit_default_fns() noexcept {
  static const std::array<const void*, STANLI_JIT_FN_COUNT> table = [] {
    std::array<const void*, STANLI_JIT_FN_COUNT> t{};
#define STANLI_JIT_BLOCK_TABLE_ENTRY(suffix, wrapper, ...) \
  t[STANLI_JIT_FN_##suffix] = fn_ptr(&wrapper);
    STANLI_BLOCK_CALLOUT_LIST(STANLI_JIT_BLOCK_TABLE_ENTRY)
#undef STANLI_JIT_BLOCK_TABLE_ENTRY
    return t;
  }();
  return table.data();
}
