// The portable StanLIR interpreter, the tape storage, and the noexcept
// runtime callouts that generated code shares with it.
#include <stanli/adjoint_rules.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/jit_tier1.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/poison_scratch.hpp>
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
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <new>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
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

#ifdef STANLI_DYN_TELEMETRY
namespace {
std::atomic<uint64_t> g_dyn_ops_executed{0};
std::atomic<uint64_t> g_dyn_kernels_executed{0};
inline void count_dyn_op_exec() noexcept {
  g_dyn_ops_executed.fetch_add(1, std::memory_order_relaxed);
}
inline void count_dyn_kernel_exec() noexcept {
  g_dyn_kernels_executed.fetch_add(1, std::memory_order_relaxed);
}
}  // namespace
void dyn_telemetry_reset() noexcept {
  g_dyn_ops_executed.store(0, std::memory_order_relaxed);
  g_dyn_kernels_executed.store(0, std::memory_order_relaxed);
}
uint64_t dyn_telemetry_ops_executed() noexcept {
  return g_dyn_ops_executed.load(std::memory_order_relaxed);
}
uint64_t dyn_telemetry_kernels_executed() noexcept {
  return g_dyn_kernels_executed.load(std::memory_order_relaxed);
}
#else
namespace {
inline void count_dyn_op_exec() noexcept {}
inline void count_dyn_kernel_exec() noexcept {}
}  // namespace
void dyn_telemetry_reset() noexcept {}
uint64_t dyn_telemetry_ops_executed() noexcept { return 0; }
uint64_t dyn_telemetry_kernels_executed() noexcept { return 0; }
#endif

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
  const int64_t old_cap = cap;
  int64_t n = std::max<int64_t>({need, cap * 2, 64});
  void* fresh = std::realloc(data, (size_t)n * sizeof(T));
  if (!fresh) throw std::bad_alloc();
  data = static_cast<T*>(fresh);
  if (n > old_cap) {
    if constexpr (std::is_same_v<T, int64_t>) {
      poison_i64(data + old_cap, static_cast<size_t>(n - old_cap));
    } else {
      poison_bytes(data + old_cap,
                   static_cast<size_t>(n - old_cap) * sizeof(T));
    }
  }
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
  const int64_t old_cap = cap;
  tape_free_aligned(data);
  data = static_cast<double*>(fresh);
  if (n > old_cap)
    poison_doubles(data + old_cap, static_cast<size_t>(n - old_cap));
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
namespace {
// Share one out-of-line copy of the scalar helpers across the ordinal ops so
// stanlir_interp.cpp stays well within the code-size budget while keeping
// exp_tab inline in the hot value/tail paths.
[[gnu::noinline]] double ordinal_log1p_unit_signed(double u) noexcept {
  return ordinal_log1p_unit_signed_inline(u);
}

[[gnu::noinline]] double ordinal_expm1(double x) noexcept {
  return block_math::expm1_scalar(x);
}

struct OutOfLineLog1p {
  double operator()(double u) const noexcept {
    return ordinal_log1p_unit_signed(u);
  }
};
struct OutOfLineExpm1 {
  double operator()(double x) const noexcept { return ordinal_expm1(x); }
};
using DoubleOrdinalOps = OrdinalDoubleOps<OutOfLineLog1p, OutOfLineExpm1>;

double ordinal_log_inv_logit_impl(double x) noexcept {
  DoubleOrdinalOps ops;
  return log_inv_logit_value_ops(ops, x, block_math::kExpTabMaxAbs,
                                 UnaryRule<OP_LOG_INV_LOGIT>::value);
}
}  // namespace

double ordinal_log_inv_logit(double x) noexcept {
  return ordinal_log_inv_logit_impl(x);
}

double ordinal_log1m_inv_logit(double x) noexcept {
  return ordinal_log_inv_logit_impl(-x);
}

double ordinal_log1m_exp(double x) noexcept {
  DoubleOrdinalOps ops;
  return log1m_exp_value_ops(ops, x, block_math::kExpTabMaxAbs,
                             UnaryRule<OP_LOG1M_EXP>::value);
}

[[gnu::noinline]] double ordinal_log_inv_logit_slope(double y) noexcept {
  DoubleOrdinalOps ops;
  return log_inv_logit_slope_ops(ops, y, /*negate=*/false);
}

double ordinal_log1m_inv_logit_slope(double y) noexcept {
  return -ordinal_log_inv_logit_slope(y);
}

double ordinal_log1m_exp_delta(double x, double seed) noexcept {
  DoubleOrdinalOps ops;
  return log1m_exp_delta_ops(
      ops, x, seed, block_math::kExpTabMaxAbs, [](double v, double sv) {
        return UnaryRule<OP_LOG1M_EXP>::delta(v, 0.0, sv);
      });
}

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
    if (const auto fp = jit_tier1::dispatch_op<jit_tier1::DotPullbackFn>(
            jit_tier1::Op::dot_pullback)) {
      call_jit(fp, c, x, n, seed);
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
  return vmvec::checked_index_value(raw, size);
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
    std::vector<MessageShape> dyn_shapes;
    std::vector<const double*> resolved_vals(n, nullptr);
    bool any_dyn = false;
    for (size_t k = 0; k < n; ++k) {
      if ((k < spec.shapes.size() && spec.shapes[k].is_dyn) || lens[k] < 0) {
        any_dyn = true;
        break;
      }
      resolved_vals[k] = values[k];
    }
    if (any_dyn) {
      dyn_shapes = spec.shapes;
      for (size_t k = 0; k < n; ++k) {
        if ((k < spec.shapes.size() && spec.shapes[k].is_dyn) || lens[k] < 0) {
          const DynBuf b = load_dyn_buf(values[k]);
          if (b.rank() < 1 || b.rank() > 4)
            throw std::logic_error(
                "StanLIR: dynamic message rank out of range");
          const int64_t n_el = checked_dyn_product(b.rank(), b.dims_ptr());
          if (n_el != b.len())
            throw std::logic_error("StanLIR: dynamic message length mismatch");
          if (k < dyn_shapes.size()) {
            dyn_shapes[k].dims.resize(b.rank());
            for (uint32_t d = 0; d < b.rank(); ++d)
              dyn_shapes[k].dims[d] = static_cast<int64_t>(b.dim(d));
          }
          resolved_vals[k] = b.cdata();
        } else {
          resolved_vals[k] = values[k];
        }
      }
      return render_message(
          spec, n,
          [&](size_t k) -> const MessageShape& { return dyn_shapes.at(k); },
          [&](size_t k, int64_t i) { return resolved_vals[k][i]; });
    }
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
  for (size_t k = 0; k < n; ++k) {
    if (lens[k] < 0) {
      const DynBuf b = load_dyn_buf(values[k]);
      append_value(s, b.cdata(), b.len());
    } else {
      append_value(s, values[k], lens[k]);
    }
  }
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

void exec_op_message(const Module& m, IrFrame& f, int32_t kind, uint32_t aux,
                     size_t n, const double* const* values,
                     const int64_t* lens) {
  run_message(m, kind, aux, op_message(m, aux, n, values, lens), f.print_sink);
}

[[noreturn]] void exec_check_index_fail(const Module& m, double raw,
                                        int64_t size, uint32_t sub) {
  check_index_fail(m, raw, size, sub);
}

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
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
double lbeta_negative_fallback(double a, double b) {
  return stan::math::lbeta(a, b);
}

template <BinaryOp O>
void binary_loop(const double* __restrict a, const double* __restrict b,
                 double* __restrict y, int64_t n) {
  if constexpr (O == BinaryOp::Lbeta) {
    // Route non-negative lanes through the shared out-of-line block kernel
    // instead of inlining lgamma_scalar and stan::math::lbeta into this loop;
    // keep per-lane order so the first negative input throws.
    for (int64_t l = 0; l < n; ++l) {
      if (a[l] < 0.0 || b[l] < 0.0) {
        y[l] = lbeta_negative_fallback(a[l], b[l]);
      } else {
        stanli::block_math::block_lbeta(a + l, b + l, y + l, 1);
      }
    }
    return;
  }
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
  if constexpr (O == BinaryOp::Pow) {
    for (int64_t l = 0; l < n; ++l)
      binary_pullback_of<O>(law, a[l], b[l], y[l], t[l], da[l], db[l]);
    return;
  }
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

#define STANLI_LOOP_TABLE(NAME, FN_TYPE, ENUM, LOOP_FN)  \
  template <size_t... I>                                 \
  constexpr std::array<FN_TYPE, sizeof...(I)> NAME##_mk( \
      std::index_sequence<I...>) {                       \
    return {&LOOP_FN<(ENUM)I>...};                       \
  }                                                      \
  constexpr auto NAME =                                  \
      NAME##_mk(std::make_index_sequence<(size_t)ENUM::Count_>{});
STANLI_LOOP_TABLE(kUnaryLoops, UnaryLoop, UnaryOp, unary_loop)
STANLI_LOOP_TABLE(kUnaryPbLoops, UnaryPbLoop, UnaryOp, unary_pb_loop)
STANLI_LOOP_TABLE(kBinaryLoops, BinaryLoop, BinaryOp, binary_loop)
STANLI_LOOP_TABLE(kBinaryPbLoops, BinaryPbLoop, BinaryOp, binary_pb_loop)
#undef STANLI_LOOP_TABLE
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
  // Open-addressed table sized to the block loop, not the module: one function
  // may hold thousands of block loops.
  struct FlatTileMap {
    enum : uint32_t { kEmpty = UINT32_MAX };
    std::vector<std::pair<uint32_t, int32_t>> slots;
    size_t count = 0;
    explicit FlatTileMap(size_t expected) {
      size_t cap = 16;
      while (cap < expected * 2) cap <<= 1;
      slots.assign(cap, {kEmpty, -1});
    }
    static size_t find_slot(const std::vector<std::pair<uint32_t, int32_t>>& s,
                            uint32_t k) {
      uint32_t h = k;
      h ^= h >> 16;
      h *= 0x7feb352du;
      h ^= h >> 15;
      h *= 0x846ca68bu;
      h ^= h >> 16;
      const size_t mask = s.size() - 1;
      size_t i = h & mask;
      while (s[i].first != kEmpty && s[i].first != k) i = (i + 1) & mask;
      return i;
    }
    int32_t get(uint32_t k) const {
      const auto& slot = slots[find_slot(slots, k)];
      return slot.first == kEmpty ? -1 : slot.second;
    }
    void set(uint32_t k, int32_t val) {
      if ((count + 1) * 2 > slots.size()) {
        std::vector<std::pair<uint32_t, int32_t>> next(slots.size() * 2,
                                                       {kEmpty, -1});
        for (const auto& kv : slots)
          if (kv.first != kEmpty) next[find_slot(next, kv.first)] = kv;
        slots.swap(next);
      }
      auto& slot = slots[find_slot(slots, k)];
      if (slot.first == kEmpty) ++count;
      slot = {k, val};
    }
  };
  const int32_t n_body = (int32_t)plan.body_vals.size();
  FlatTileMap tile_of(plan.body_vals.size() + 8);
  const auto tile = [&](ValueId v) -> int32_t { return tile_of.get(v.v); };
  int32_t nt = 0;
  for (uint32_t v : plan.body_vals) tile_of.set(v, nt++);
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
    tile_of.set(v.v, nt);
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
  const auto push_nonfinite_chk = [&](int32_t a, uint8_t flag) {
    Instr chk{};
    chk.k = K::RejectNonFinite;
    chk.a = a;
    chk.flag = flag;
    p.code.push_back(chk);
  };
  const auto set_callout = [](Instr& I, OpKind kind, uint16_t sub,
                              uint32_t aux = 0, bool req_aux0 = false) {
    if (const auto* info = find_block_callout(kind, sub, aux);
        info && (!req_aux0 || !info->for_block_req_aux0 || aux == 0))
      I.callout = stanli_jit_default_fns()[info->jit_fn_id];
  };
  const auto is_affine_iv = [&](ValueId v) {
    for (const auto& af : plan.affine_iv)
      if (af.val == v.v && !af.wrapped) return uint8_t{1};
    return uint8_t{0};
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
        const int32_t xt = tile(xv);
        if (!(xt >= 0 && xt < n_body) && cur_mask.slot < 0) {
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
          if (u == UnaryOp::Phi || u == UnaryOp::InvPhi)
            push_nonfinite_chk(I.a, u == UnaryOp::Phi ? 0 : 2);
          set_callout(I, OpKind::Unary, x.sub, x.aux, true);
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
        if (!pure) set_callout(I, OpKind::Binary, x.sub);
        break;
      case OpKind::Ternary:
        I.a = operand(in(0));
        I.b = operand(in(1));
        I.c = operand(in(2));
        I.y = out(0);
        if ((TernaryOp)x.sub == TernaryOp::LogMix) {
          if (!pure) {
            push_nonfinite_chk(I.a, 2);
            push_nonfinite_chk(I.b, 0);
            push_nonfinite_chk(I.c, 0);
          }
          I.k = K::LogMix;
          I.lane = reinterpret_cast<void (*)()>(&blk::log_mix_loop);
          if (!pure) set_callout(I, OpKind::Ternary, x.sub);
        } else {
          I.k = K::Fma;
          I.flag = (x.aux & kFmaContracted)
                       ? (uint8_t)(((x.aux & kFmaNegProduct) ? 1 : 0) |
                                   ((x.aux & kFmaNegAddend) ? 2 : 0))
                       : (uint8_t)4;  // explicit fma: one rounding
        }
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
        if (pure) return (void)(ok = false);
        I.k = K::Extract;
        I.v = in(0).v;
        I.a = operand(in(1));
        I.y = out(0);
        I.flag = is_affine_iv(in(1));
        break;
      case OpKind::CheckIndex:
        if (pure) return (void)(ok = false);
        I.k = K::CheckIndex;
        I.a = operand(in(0));
        I.aux = x.aux;
        I.y = out(0);
        break;
      case OpKind::If: {
        if (pure) return (void)(ok = false);
        const int32_t cond = operand(in(0));
        if (x.n_out == 0) {
          for (const auto& ri : plan.reject_ifs)
            if (ri.op_idx == oi.v) {
              I.k = K::Reject;
              I.a = cond;
              I.flag = ri.reject_on_true ? 1 : 0;
              p.code.push_back(I);
              return;
            }
          // Non-nested active If: emit IfBegin/IfEnd per non-empty arm.
          const int32_t slot = get_if_slot(cond);
          const blk::Prog::MaskRef saved = cur_mask;
          for (int r = 0; r < 2; ++r) {
            const auto& rops = m.regions[x.first_region + r].ops;
            if (rops.empty()) continue;
            const size_t beg_idx = p.code.size();
            Instr beg{};
            beg.k = K::IfBegin;
            beg.a = cond;
            beg.flag = (uint8_t)r;  // 0: then (cond != 0), 1: else (cond == 0)
            beg.d = slot;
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
        for (int r = 0; r < 2; ++r)
          for (OpId roi : m.regions[x.first_region + r].ops) {
            if (m.op(roi).kind == OpKind::Yield) {
              yield[r] = roi;
              break;
            }
            self(roi, true, self);
          }
        if (!yield[0].valid() || !yield[1].valid()) return (void)(ok = false);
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
            I.aux = (x.flags & kCompensated) ? 1u : 0u;
            I.flag = is_affine_iv(in(2));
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
            I.a = operand(in(3));
            I.b = operand(in(4));
            I.da = ((x.aux >> 16) & 1u) ? dst(in(0), false) : p.sink;
            I.db = ((x.aux >> 17) & 1u) ? dst(in(1), false) : p.sink;
            I.dc = ((x.aux >> 18) & 1u) ? dst(in(2), false) : p.sink;
            if ((TernaryOp)(x.aux & 0xFFFFu) == TernaryOp::LogMix) {
              I.k = K::AccLogMix;
              I.c = operand(in(5));
              I.d = operand(in(6));
              I.y = operand(in(7));  // seed tile (unused on AccLogMix)
              I.lane = reinterpret_cast<void (*)()>(&blk::log_mix_pb_loop);
            } else {
              I.k = K::AccTernary;
              I.c = operand(in(7));
              I.flag = (uint8_t)(((x.aux & kRuleNegProduct) ? 1 : 0) |
                                 ((x.aux & kRuleNegAddend) ? 2 : 0));
            }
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
    if (I.k == K::IfBegin || I.k == K::IfEnd) {
      if_depth += I.k == K::IfBegin ? 1 : (if_depth > 0 ? -1 : 0);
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
    if (((I.k == K::AdjZero || I.k == K::AccLp || I.k == K::AccAdd ||
          I.k == K::AccSelect) &&
         dead(I.da)) ||
        (I.k == K::Copy && dead(I.y)))
      continue;
    if (I.k == K::AccUnary || I.k == K::AccBinary || I.k == K::AccTernary ||
        I.k == K::AccLogMix) {
      for (int32_t* d : {&I.da, &I.db, &I.dc})
        if (dead(*d)) *d = p.sink;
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
  const auto is_data_op = [](const Instr& I) {
    return I.k != K::IfBegin && I.k != K::IfEnd && I.k != K::AccLogMix;
  };
  const auto for_each_read = [](const Instr& I, auto&& fn) {
    if (I.k == K::IfBegin) {
      if (I.a >= 0) fn(I.a);
      return;
    }
    if (I.k == K::IfEnd) return;
    for (int32_t t : {I.a, I.b, I.c, I.d})
      if (t >= 0) fn(t);
    if (I.k == K::AccLogMix && I.y >= 0) fn(I.y);
  };
  const auto compact_code = [](std::vector<Instr>& code,
                               const std::vector<uint8_t>& keep) {
    size_t w = 0;
    for (size_t i = 0; i < code.size(); ++i)
      if (keep[i]) code[w++] = code[i];
    code.resize(w);
  };
  {
    std::vector<uint8_t> live((size_t)nt, 0), keep(p.code.size(), 1);
    for (int32_t t : p.target_tiles) live[t] = 1;
    for (size_t i = p.code.size(); i-- > 0;) {
      const Instr& I = p.code[i];
      const bool pure = I.k == K::Unary || I.k == K::Binary || I.k == K::Fma ||
                        I.k == K::LogMix || I.k == K::Cmp || I.k == K::Select ||
                        I.k == K::Bool || (I.k == K::Copy && I.y < cell0);
      if (pure && !live[I.y])
        keep[i] = 0;
      else
        for_each_read(I, [&](int32_t t) { live[t] = 1; });
    }
    compact_code(p.code, keep);
  }
  // The finiteness check lowers to Or(Eq(fabs(x), +inf), Ne(x, x)) feeding a
  // reject; it fails exactly when !isfinite(x), which one pass over x tests.
  {
    std::vector<int32_t> uses((size_t)nt, 0);
    for (const Instr& I : p.code)
      for_each_read(I, [&](int32_t t) { ++uses[t]; });
    for (int32_t t : p.target_tiles) ++uses[t];
    const auto def_of = [&](size_t before, int32_t t) -> int64_t {
      for (size_t j = before; j-- > 0;)
        if (is_data_op(p.code[j]) && p.code[j].y == t) return (int64_t)j;
      return -1;
    };
    const auto is_ne_self = [&](int64_t j) {
      return j >= 0 && p.code[j].k == K::Cmp &&
             p.code[j].flag == (uint8_t)CmpOp::Ne && p.code[j].a == p.code[j].b;
    };
    const auto is_inf_const = [&](int32_t t) {
      constexpr double inf = std::numeric_limits<double>::infinity();
      for (const auto& c : p.consts)
        if (c.tile == t) return c.c == inf;
      for (const auto& sp : p.splats)
        if (sp.tile == t)
          for (OpId coi : m.region(fn.body).ops) {
            const Op def = m.op(coi);
            if (def.n_out == 1 && m.out(def, 0).v == sp.v)
              return def.kind == OpKind::Const && m.pool[def.aux] == inf;
          }
      return false;
    };
    std::vector<uint8_t> keep(p.code.size(), 1);
    for (size_t i = 0; i < p.code.size(); ++i) {
      Instr& R = p.code[i];
      if (R.k != K::Reject || R.flag != 1 || uses[R.a] != 1) continue;
      const int64_t io = def_of(i, R.a);
      if (is_ne_self(io)) {
        keep[io] = 0;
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
          p.code[ia].a != p.code[in].a || uses[p.code[io].a] != 1 ||
          uses[p.code[io].b] != 1 || uses[E.a] != 1)
        continue;
      keep[io] = keep[ie] = keep[in] = keep[ia] = 0;
      uses[p.code[in].a] -= 2;
      R.k = K::RejectNonFinite;
      R.a = p.code[in].a;
      R.flag = 1;
    }
    compact_code(p.code, keep);
  }
  // A read of a tile that nothing writes later in the block may alias it.
  for (size_t i = 0; i < p.code.size(); ++i) {
    Instr& I = p.code[i];
    if (!((I.k == K::Copy && I.y < cell0) || I.k == K::CheckIndex)) continue;
    bool written = false;
    for (size_t j = i + 1; j < p.code.size() && !written; ++j) {
      const Instr& J = p.code[j];
      written = (is_data_op(J) && J.y == I.a) || J.da == I.a || J.db == I.a ||
                J.dc == I.a;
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
      if (is_data_op(I) && I.y >= 0) written[I.y] = 1;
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

uint32_t find_comp_cell(const Function& fn, ValueId v) {
  if (fn.comp_cell.empty() || v.v >= fn.val_to_adj_cell.size()) return kNone;
  const uint32_t cell = fn.val_to_adj_cell[v.v];
  if (cell == kNone || cell >= fn.comp_cell.size()) return kNone;
  return fn.comp_cell[cell];
}

inline bool try_combine_chunk(bool comp, double& s, double& e, double cs) {
  return comp ? try_combine_chunk_comp(s, e, cs, s, e)
              : try_combine_chunk_plain(s, cs, s);
}

std::atomic<uint64_t> g_block_runs{0};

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
    double* comp;   // compensation cell array when kCompensated, else nullptr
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

struct VmScratch {
  std::vector<double> par_buf;
  BlockScratch block;
};

int32_t vm_run_block_for(const Module& m, uint32_t fn_idx, IrFrame& f,
                         Skips skips, VmScratch& sc, OpId oi, int64_t lo,
                         int64_t trip, BlockPlanCache* block_plans);

// Shared helpers for the direct StanLIR interpreter: kernel dispatch,
// density pullbacks, Insert, messages, and general/compensated AdjAccum.
struct ColdCtx {
  const Module& m_;
  const Function& fn_;
  IrFrame& f_;
  Skips skips_;

  double* V(ValueId v) const { return f_.vals + m_.val_offset[v.v]; }
  int64_t L(ValueId v) const {
    const Type& t = m_.types[v.v];
    if (t.rank == 0) [[likely]]
      return 1;
    if (t.rank == 1) return t.dims[0];
    return t.size();
  }
  double* K(ValueId v) const {
    if (v.v < skips_.n_source && skips_.source[v.v] >= 0) [[unlikely]] {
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
  uint32_t adj_cell_of(ValueId v) const {
    return v.v < fn_.val_to_adj_cell.size() ? fn_.val_to_adj_cell[v.v] : kNone;
  }
  double* adj_ptr(uint32_t cell) const {
    const int64_t off = fn_.adj_cell_offset[cell];
    return off == 0 ? f_.adj : f_.adj + off;
  }
  double* C_opt(ValueId v) const {
    const uint32_t cell = adj_cell_of(v);
    return cell == kNone ? nullptr : adj_ptr(cell);
  }
  double* C(ValueId v) const {
    const uint32_t cell = adj_cell_of(v);
    if (cell == kNone) [[unlikely]]
      throw std::logic_error("StanLIR: adjoint of a value without a cell");
    return adj_ptr(cell);
  }
  double* comp_of(ValueId v) const {
    const uint32_t comp = find_comp_cell(fn_, v);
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
      const ValueId iv = in(op, k);
      values[(size_t)k] = V(iv);
      lens[(size_t)k] = m_.type(iv).is_dyn() ? -1 : L(iv);
    }
    return op_message(m_, op.aux, (size_t)op.n_in, values.data(), lens.data());
  }
  void exec_insert(const Op& op) const {
    const ValueId x = in(op, 0), v = in(op, op.n_in - 1), y = out(op);
    const int n_idx = op.n_in - 2;
    const int64_t size = L(x), lv = L(v);
    if (op.law & kInsertRun) {
      const int64_t start = run_start(V(in(op, 1))[0], lv, size);
      if (op.law & kInsertSaveOld) f_.tape.push_f64(V(x) + start, lv);
      if (V(y) != V(x)) std::memcpy(V(y), V(x), (size_t)size * sizeof(double));
      std::memmove(V(y) + start, V(v), (size_t)lv * sizeof(double));
      return;
    }
    const bool multi = n_idx == 1 && m_.type(in(op, 1)).rank >= 1;
    if (multi) {
      const ValueId idx = in(op, 1);
      vmvec::insert_vec_apply(
          f_.vals, (int64_t)(V(x) - f_.vals), (int64_t)(V(y) - f_.vals),
          (int64_t)(V(v) - f_.vals), (int64_t)(V(idx) - f_.vals), size, lv,
          L(idx), (op.law & kInsertSaveOld) != 0, f_.tape);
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
    density_bwd_apply(
        f_.tape, site.scratch_len,
        (KernelCall)op.sub == KernelCall::DensityBackwardRead,
        (op.flags & kAdjOverwrite) != 0, C_opt(out0), [&](auto&& apply) {
          int64_t off = 0;
          for (int k = 0; k < n; ++k) {
            const ValueId orig = in(op, k);
            const int64_t lk = L(in(op, n + k));
            if (mode.is_active(k) && ((site.adjoint_mask >> k) & 1u)) {
              if (double* c = C_opt(orig)) apply(c, off, lk);
            }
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
      for (int k = 0; k < n; ++k) {
        const ValueId v = in(op, k);
        ctx.in[k] = Desc{K(v), L(v)};
      }
      ctx.n_in = n;
      const ValueId o0 = out(op, 0);
      ctx.out = Desc{V(o0), L(o0)};
      ctx.out2 =
          op.n_out > 1 ? Desc{V(out(op, 1)), L(out(op, 1))} : Desc{nullptr, 0};
      ctx.out_adj = ctx.out2_adj = 0.0;
      ctx.out_adj_vec = Desc{nullptr, 0};
      return;
    }
    const int n = op.law, k_out = (op.n_in - 2 * n) / 2;
    for (int k = 0; k < n; ++k) {
      const ValueId orig = in(op, k), val = in(op, n + k);
      ctx.in[k] = Desc{K(val), L(val)};
      double* c = ((site.adjoint_mask >> k) & 1u) ? C_opt(orig) : nullptr;
      ctx.in_adj[k] = Desc{c, L(orig)};
    }
    ctx.n_in = n;
    const ValueId out0 = in(op, 2 * n), val0 = in(op, 2 * n + k_out);
    ctx.out = Desc{V(val0), L(val0)};
    const int64_t l0 = L(out0);
    double* c0 = C_opt(out0);
    ctx.out_adj_vec = Desc{c0, l0};
    ctx.out_adj = (c0 && l0 > 0) ? c0[0] : 0.0;
    if (k_out > 1) {
      const ValueId out1 = in(op, 2 * n + 1), val1 = in(op, 2 * n + k_out + 1);
      ctx.out2 = Desc{V(val1), L(val1)};
      double* c1 = C_opt(out1);
      ctx.out2_adj = (c1 && L(out1) > 0) ? c1[0] : 0.0;
    } else {
      ctx.out2 = Desc{nullptr, 0};
      ctx.out2_adj = 0.0;
    }
  }

  uint8_t unit_seed(const Op& op, const KernelSite& site) const {
    return (uint8_t)((site.unit_seed ? kCtxUnitSeed : 0) |
                     ((op.flags & kAdjOverwrite) ? kCtxAdjOverwrite : 0));
  }

  DynStoragePool& dyn_pool() const {
    if (!f_.dyn_pool) throw std::logic_error("StanLIR: missing dyn_pool");
    return *f_.dyn_pool;
  }
  HomeId primal_home(ValueId v) const {
    uint32_t r = v.v;
    while (r < m_.storage_of.size() && m_.storage_of[r] != r)
      r = m_.storage_of[r];
    return HomeId{r + 1};
  }
  HomeId adj_home(uint32_t cell) const {
    return HomeId{static_cast<uint32_t>(m_.types.size()) + 1 + cell};
  }
  double* ensure_dyn_adj(ValueId v, uint32_t rank, const int32_t* dims) const {
    const uint32_t cell = adj_cell_of(v);
    if (cell == kNone) return nullptr;
    double* slot = adj_ptr(cell);
    DynBuf b = load_dyn_buf(slot);
    const int64_t need = checked_dyn_product(rank, dims);
    if (need == 0) {
      if (!b.is_empty() && b.len() != 0)
        throw std::invalid_argument(
            "StanLIR: dynamic adjoint shape mismatch (need=0)");
      return nullptr;
    }
    if (b.is_empty() && !b.home().valid()) {
      const HomeId h = adj_home(cell);
      double* p = dyn_pool().resize_zero(h.id, need);
      b = DynBuf::owned(p, h, rank, dims);
      store_dyn_buf(slot, b);
      return p;
    }
    if (b.len() != need)
      throw std::invalid_argument(
          "StanLIR: dynamic adjoint shape mismatch (cell=" +
          std::to_string(cell) + " have=" + std::to_string(b.len()) + " need=" +
          std::to_string(need) + " have_rank=" + std::to_string(b.rank()) +
          " need_rank=" + std::to_string(rank) + ")");
    return b.data();
  }
  int64_t checked_i32_scalar(double raw) const {
    if (!std::isfinite(raw) || raw != std::trunc(raw) ||
        raw < static_cast<double>(INT32_MIN) ||
        raw > static_cast<double>(INT32_MAX))
      throw std::domain_error("StanLIR: dynamic index/dim is not a finite i32");
    return static_cast<int64_t>(raw);
  }
  int64_t dyn_linear_index0(const DynBuf& b, const Op& op, int first_idx,
                            int n_idx, bool matrix_leaf) const {
    if (n_idx != static_cast<int>(b.rank()))
      throw std::invalid_argument("StanLIR: dynamic index rank mismatch");
    int64_t idxs[4] = {0, 0, 0, 0};
    for (int k = 0; k < n_idx; ++k)
      idxs[k] = checked_i32_scalar(V(in(op, first_idx + k))[0]);
    return dyn_storage_offset(b.rank(), b.dims_ptr(), idxs, matrix_leaf);
  }
  void exec_dyn_adj_accum(const Op& op) const {
    const AdjMode mode = static_cast<AdjMode>(op.sub);
    const bool ow = (op.flags & kAdjOverwrite) != 0;
    if (mode == AdjMode::Whole || mode == AdjMode::Assign) {
      const ValueId dst_v = in(op, 0), src_v = in(op, 1);
      const bool ddyn = m_.type(dst_v).is_dyn();
      const bool sdyn = m_.type(src_v).is_dyn();
      if (ddyn && sdyn) {
        const DynBuf sb = load_dyn_buf(K(src_v));
        const uint32_t cell = adj_cell_of(dst_v);
        if (cell == kNone) return;
        double* slot = adj_ptr(cell);
        if (sb.is_empty()) {
          if (mode == AdjMode::Assign || ow)
            store_dyn_buf(slot, DynBuf::empty());
          return;
        }
        DynBuf db = load_dyn_buf(slot);
        if (mode == AdjMode::Assign || ow ||
            (db.is_empty() && !db.home().valid())) {
          const HomeId h = adj_home(cell);
          double* p = dyn_pool().resize(h.id, sb.len());
          if (sb.len() > 0)
            std::memcpy(p, sb.cdata(), (size_t)sb.len() * sizeof(double));
          store_dyn_buf(slot, DynBuf::owned(p, h, sb.rank(), sb.dims_ptr()));
        } else {
          if (db.len() != sb.len())
            throw std::invalid_argument("StanLIR: dyn AdjAccum len mismatch");
          double* dp = db.data();
          const double* sp = sb.cdata();
          for (int64_t k = 0; k < db.len(); ++k) dp[k] += sp[k];
        }
        return;
      }
      if (!ddyn && sdyn) {
        const DynBuf sb = load_dyn_buf(K(src_v));
        if (sb.is_empty()) return;
        const int64_t dlen = L(dst_v);
        if (sb.len() != dlen)
          throw std::invalid_argument(
              "StanLIR: dyn->static AdjAccum len mismatch");
        double* dp = C(dst_v);
        const double* sp = sb.cdata();
        if (mode == AdjMode::Assign || ow)
          std::memcpy(dp, sp, (size_t)dlen * sizeof(double));
        else
          for (int64_t k = 0; k < dlen; ++k) dp[k] += sp[k];
        return;
      }
      if (ddyn && !sdyn) {
        const Type& st = m_.type(src_v);
        int32_t dims[4] = {1, 1, 1, 1};
        for (int k = 0; k < st.rank; ++k) dims[k] = st.dims[(size_t)k];
        double* dp = ensure_dyn_adj(dst_v, st.rank, dims);
        const double* sp = K(src_v);
        const int64_t slen = L(src_v);
        if (mode == AdjMode::Assign || ow)
          std::memcpy(dp, sp, (size_t)slen * sizeof(double));
        else
          for (int64_t k = 0; k < slen; ++k) dp[k] += sp[k];
        return;
      }
      return;
    }
    if (mode == AdjMode::DynFillPull) {
      const DynBuf sb = load_dyn_buf(K(in(op, 1)));
      if (sb.is_empty()) return;
      double acc = 0.0;
      const double* sp = sb.cdata();
      for (int64_t k = 0; k < sb.len(); ++k) acc += sp[k];
      C(in(op, 0))[0] += acc;
      return;
    }
    if (mode == AdjMode::DynViewPull) {
      const ValueId base_v = in(op, 0), base_p = in(op, 1);
      const DynBuf sb = load_dyn_buf(K(in(op, 2)));
      if (sb.is_empty()) return;
      const int64_t lo0 = checked_i32_scalar(V(in(op, 3))[0]);
      const int64_t len = sb.len();
      if (len == 0) return;
      double* dp = nullptr;
      int64_t dlen = 0;
      if (m_.type(base_v).is_dyn() != m_.type(base_p).is_dyn())
        throw std::logic_error(
            "StanLIR: DynViewPull base/primal representation mismatch");
      if (m_.type(base_v).is_dyn()) {
        const DynBuf pb = load_dyn_buf(K(base_p));
        dp = ensure_dyn_adj(base_v, pb.rank(), pb.dims_ptr());
        dlen = pb.len();
      } else {
        dp = C(base_v);
        dlen = L(base_v);
      }
      if (lo0 < 0 || lo0 > dlen || len > dlen - lo0)
        throw std::out_of_range("StanLIR: DynViewPull range out of bounds");
      const double* sp = sb.cdata();
      for (int64_t k = 0; k < len; ++k) dp[lo0 + k] += sp[k];
      return;
    }
    if (mode == AdjMode::DynLoadPull) {
      const ValueId base_v = in(op, 0), base_p = in(op, 1);
      const double dy = V(in(op, 2))[0];
      const DynBuf pb = load_dyn_buf(K(base_p));
      double* dp = ensure_dyn_adj(base_v, pb.rank(), pb.dims_ptr());
      if (!dp) return;
      const int64_t idx0 = dyn_linear_index0(pb, op, 3, op.n_in - 3,
                                             m_.type(base_p).has(kMatrixLeaf));
      dp[idx0] += dy;
      return;
    }
    if (mode == AdjMode::DynStorePull) {
      const DynBuf sb = load_dyn_buf(K(in(op, 1)));
      if (sb.is_empty() || sb.len() == 0) return;
      const int64_t idx0 = dyn_linear_index0(
          sb, op, 2, op.n_in - 2, m_.type(in(op, 1)).has(kMatrixLeaf));
      C(in(op, 0))[0] += sb.cdata()[idx0];
      return;
    }
    if (mode == AdjMode::DynZeroSlot) {
      const DynBuf db = load_dyn_buf(C(in(op, 0)));
      if (!db.data()) return;
      const int64_t idx0 = dyn_linear_index0(
          db, op, 1, op.n_in - 1, m_.type(in(op, 0)).has(kMatrixLeaf));
      db.data()[idx0] = 0.0;
      return;
    }
    if (mode == AdjMode::DynSkipIdx) {
      const DynBuf sb = load_dyn_buf(K(in(op, 1)));
      if (sb.is_empty()) return;
      double* dp = ensure_dyn_adj(in(op, 0), sb.rank(), sb.dims_ptr());
      if (!dp) return;
      const int64_t skip0 = dyn_linear_index0(
          sb, op, 2, op.n_in - 2, m_.type(in(op, 1)).has(kMatrixLeaf));
      const double* sp = sb.cdata();
      for (int64_t k = 0; k < sb.len(); ++k) {
        if (ow)
          dp[k] = (k == skip0) ? 0.0 : sp[k];
        else if (k != skip0)
          dp[k] += sp[k];
      }
      return;
    }
    if (mode == AdjMode::DynGatherPull) {
      const ValueId base_v = in(op, 0), base_p = in(op, 1);
      const DynBuf sb = load_dyn_buf(K(in(op, 2)));
      if (sb.is_empty()) return;
      const ValueId idx_v = in(op, 3);
      const double* iv =
          m_.type(idx_v).is_dyn() ? load_dyn_buf(K(idx_v)).cdata() : K(idx_v);
      const int64_t n_idx =
          m_.type(idx_v).is_dyn() ? load_dyn_buf(K(idx_v)).len() : L(idx_v);
      double* dp = nullptr;
      int64_t dlen = 0;
      if (m_.type(base_v).is_dyn() != m_.type(base_p).is_dyn())
        throw std::logic_error(
            "StanLIR: DynGatherPull base/primal representation mismatch");
      if (m_.type(base_v).is_dyn()) {
        const DynBuf pb = load_dyn_buf(K(base_p));
        dp = ensure_dyn_adj(base_v, pb.rank(), pb.dims_ptr());
        dlen = pb.len();
      } else {
        dp = C(base_v);
        dlen = L(base_v);
      }
      if (!dp) return;
      const double* sp = sb.cdata();
      for (int64_t k = 0; k < n_idx; ++k)
        dp[checked_index(iv[k], dlen)] += sp[k];
      return;
    }
    if (mode == AdjMode::DynScatterAddPull) {
      const ValueId dv = in(op, 0), dp_v = in(op, 1);
      const DynBuf sb = load_dyn_buf(K(in(op, 2)));
      if (sb.is_empty()) return;
      const ValueId idx_v = in(op, 3);
      const double* iv =
          m_.type(idx_v).is_dyn() ? load_dyn_buf(K(idx_v)).cdata() : K(idx_v);
      const int64_t n_idx =
          m_.type(idx_v).is_dyn() ? load_dyn_buf(K(idx_v)).len() : L(idx_v);
      double* dp = nullptr;
      int64_t lv = 0;
      if (m_.type(dv).is_dyn() != m_.type(dp_v).is_dyn())
        throw std::logic_error(
            "StanLIR: DynScatterAddPull value/primal representation mismatch");
      if (m_.type(dv).is_dyn()) {
        const DynBuf pb = load_dyn_buf(K(dp_v));
        dp = ensure_dyn_adj(dv, pb.rank(), pb.dims_ptr());
        lv = pb.len();
      } else {
        dp = C(dv);
        lv = L(dv);
      }
      if (!dp) return;
      const double* sp = sb.cdata();
      for (int64_t k = 0; k < n_idx; ++k)
        dp[lv == 1 ? 0 : k] += sp[checked_index(iv[k], sb.len())];
      return;
    }
    if (mode == AdjMode::DynScatterAssignPull) {
      const ValueId base_v = in(op, 0), vals_v = in(op, 1);
      const ValueId base_p = in(op, 2), vals_p = in(op, 3);
      const DynBuf sb = load_dyn_buf(K(in(op, 4)));
      if (sb.is_empty()) return;
      const int64_t olen = sb.len();
      if (olen == 0) return;
      const ValueId idx_v = in(op, 5);
      const double* iv =
          m_.type(idx_v).is_dyn() ? load_dyn_buf(K(idx_v)).cdata() : K(idx_v);
      const int64_t n_idx =
          m_.type(idx_v).is_dyn() ? load_dyn_buf(K(idx_v)).len() : L(idx_v);
      double* ba = nullptr;
      if (has_cell(base_v)) {
        if (!m_.type(base_v).is_dyn() || !m_.type(base_p).is_dyn())
          throw std::logic_error(
              "StanLIR: DynScatterAssignPull base/primal must be dynamic");
        const DynBuf pb = load_dyn_buf(K(base_p));
        ba = ensure_dyn_adj(base_v, pb.rank(), pb.dims_ptr());
      }
      double* va = nullptr;
      int64_t lv = 0;
      if (has_cell(vals_v)) {
        if (m_.type(vals_v).is_dyn() != m_.type(vals_p).is_dyn())
          throw std::logic_error(
              "StanLIR: DynScatterAssignPull vals/primal representation "
              "mismatch");
        if (m_.type(vals_v).is_dyn()) {
          const DynBuf pb = load_dyn_buf(K(vals_p));
          va = ensure_dyn_adj(vals_v, pb.rank(), pb.dims_ptr());
          lv = pb.len();
        } else {
          va = C(vals_v);
          lv = L(vals_v);
        }
      }
      std::vector<uint8_t> seen(static_cast<size_t>(olen), 0);
      const double* sp = sb.cdata();
      // Reverse traversal implements Stan's last-write-wins masking on
      // duplicates.
      for (int64_t k = n_idx - 1; k >= 0; --k) {
        const int64_t p = checked_index(iv[k], olen);
        if (!seen[static_cast<size_t>(p)]) {
          seen[static_cast<size_t>(p)] = 1;
          if (va) va[lv == 1 ? 0 : k] += sp[p];
        }
      }
      if (ba) {
        for (int64_t p = 0; p < olen; ++p)
          if (!seen[static_cast<size_t>(p)]) ba[p] += sp[p];
      }
      return;
    }
    throw std::logic_error("StanLIR: unhandled dyn AdjMode");
  }
  int32_t exec_dyn_kernel(const Op& op, const KernelSite& site, KernelCall call,
                          bool backward) const {
    const DynKernelSpec* spec = dyn_kernel_spec(site.opcode);
    if (!spec)
      throw std::logic_error(
          std::string("StanLIR: kernel opcode not in dynamic whitelist: ") +
          opcode_name(site.opcode));
    if ((site.stateful || site.make_state) && !spec->allow_stateful)
      throw std::logic_error(
          "StanLIR: stateful kernels are refused on dynamic operands");
    auto dyn_in_elem_ok = [&](int k, Elem e) -> bool {
      if (e == Elem::F64) return true;
      return e == Elem::I32 && k >= 0 && k < 8 &&
             ((spec->allow_i32_in_mask >> k) & 1u) != 0 &&
             ((site.adjoint_mask >> k) & 1u) == 0;
    };
    auto dyn_out_elem_ok = [&](Elem e) -> bool {
      if (e == Elem::F64) return true;
      return e == Elem::I32 && spec->allow_i32_out && site.adjoint_mask == 0;
    };
    count_dyn_kernel_exec();
    bool pushed_state = false;
    KernelState* const state =
        spec->allow_stateful
            ? acquire_kernel_state(f_, op.aux, site, call, pushed_state)
            : nullptr;
    KernelCtx& ctx = f_.ctxs[op.aux];
    init_kernel_ctx_meta(ctx, site, unit_seed(op, site), f_.eval_state, state);
    DynKernelShape in_shapes[6]{};
    int32_t idata_buf[16]{};
    TapeArena& tape = f_.tape;
    if (!backward) {
      const int n = op.n_in;
      if (n > 6) throw std::logic_error("StanLIR: a kernel takes at most 6");
      for (int k = 0; k < n; ++k) {
        const ValueId v = in(op, k);
        const Type& vt = m_.type(v);
        if (!dyn_in_elem_ok(k, vt.elem))
          throw std::invalid_argument(
              "StanLIR: dynamic CallKernel input element type disallowed");
        if (k < 8 && ((spec->req_matrix_leaf_mask >> k) & 1u) != 0 &&
            vt.is_dyn() && vt.rank >= 2 && !vt.has(kMatrixLeaf))
          throw std::invalid_argument(
              "StanLIR: dynamic CallKernel matrix input requires kMatrixLeaf");
        if (vt.is_dyn()) {
          const DynBuf b = load_dyn_buf(K(v));
          ctx.in[k] = Desc{b.data(), b.len()};
          in_shapes[k].rank = b.rank();
          for (uint32_t d = 0; d < 4; ++d)
            in_shapes[k].dims[d] = b.dims_ptr()[d];
          in_shapes[k].len = b.len();
        } else {
          ctx.in[k] = Desc{K(v), L(v)};
          in_shapes[k].rank = vt.rank;
          for (uint32_t d = 0; d < 4; ++d)
            in_shapes[k].dims[d] = vt.dims[(size_t)d];
          in_shapes[k].len = vt.size();
        }
      }
      ctx.n_in = n;
      DynKernelShape out_shape{};
      if (!spec->validate_and_shape(in_shapes, n, site.variant, &out_shape))
        throw std::invalid_argument(
            std::string("StanLIR: invalid dynamic shape for ") +
            opcode_name(site.opcode));
      if (op.n_out != 1)
        throw std::logic_error(
            "StanLIR: dynamic CallKernel requires exactly 1 output");
      {
        const ValueId o0 = out(op, 0);
        const Type& ot = m_.type(o0);
        if (!dyn_out_elem_ok(ot.elem))
          throw std::invalid_argument(
              "StanLIR: dynamic CallKernel output element type disallowed");
        if (spec->out_matrix_leaf && ot.is_dyn() && ot.rank >= 2 &&
            !ot.has(kMatrixLeaf))
          throw std::invalid_argument(
              "StanLIR: dynamic CallKernel matrix output requires kMatrixLeaf");
        if (ot.is_dyn()) {
          if (out_shape.rank != ot.rank)
            throw std::invalid_argument(
                "StanLIR: dynamic kernel output rank mismatch");
          for (uint32_t d = 0; d < ot.rank; ++d) {
            if (ot.dims[d] != kDyn && out_shape.dims[d] != ot.dims[d])
              throw std::invalid_argument(
                  "StanLIR: dynamic kernel fixed output dim mismatch");
          }
          const HomeId h = primal_home(o0);
          double* p = dyn_pool().resize(h.id, out_shape.len);
          store_dyn_buf(V(o0),
                        DynBuf::owned(p, h, out_shape.rank, out_shape.dims));
          ctx.out = Desc{p, out_shape.len};
        } else {
          if (L(o0) != out_shape.len)
            throw std::invalid_argument(
                "StanLIR: dynamic kernel static out mismatch");
          ctx.out = Desc{V(o0), L(o0)};
        }
      }
      ctx.out2 = Desc{nullptr, 0};
      ctx.out_adj = ctx.out2_adj = 0.0;
      ctx.out_adj_vec = Desc{nullptr, 0};
      const int64_t nid =
          spec->fill_idata(in_shapes, n, site.variant, idata_buf, 16);
      if (nid > 0) {
        ctx.idata = idata_buf;
        ctx.n_idata = nid;
      }
      const int64_t live_scratch =
          spec->scratch_doubles(in_shapes, n, site.variant, site.unit_seed);
      const int64_t saved_top = tape.f64_top;
      int64_t pad = 0;
      if (live_scratch > 0) {
        const int64_t start = tape.f64_top;
        pad =
            (kScratchAlignment - start % kScratchAlignment) % kScratchAlignment;
        tape.reserve_f64(start + pad + live_scratch + 2);
        ctx.scratch = tape.f64 + start + pad;
        poison_doubles(ctx.scratch, static_cast<size_t>(live_scratch));
      } else {
        if (spec->may_use_scratch && call == KernelCall::ForwardSaveScratch)
          tape.reserve_f64(saved_top + 2);
        ctx.scratch = nullptr;
      }
      const int32_t status = stanli_ir_call(&ctx, site.forward, &f_);
      if (status != 0) {
        tape.f64_top = saved_top;
        return status;
      }
      if (spec->allow_stateful) commit_kernel_state(f_, op.aux, pushed_state);
      if (spec->may_use_scratch && call == KernelCall::ForwardSaveScratch) {
        tape.f64[saved_top + pad + live_scratch] =
            static_cast<double>(live_scratch);
        tape.f64[saved_top + pad + live_scratch + 1] = static_cast<double>(pad);
        tape.f64_top = saved_top + pad + live_scratch + 2;
      }
      return 0;
    }
    const int n = op.law;
    if (2 * n > static_cast<int>(op.n_in) ||
        (static_cast<int>(op.n_in) - 2 * n) != 2)
      throw std::logic_error(
          "StanLIR: dynamic backward CallKernel requires exactly 1 output "
          "pair");
    const int k_out = 1;
    for (int k = 0; k < n; ++k) {
      const ValueId orig = in(op, k), val = in(op, n + k);
      if (m_.type(orig).is_dyn() != m_.type(val).is_dyn() ||
          !dyn_in_elem_ok(k, m_.type(orig).elem) ||
          !dyn_in_elem_ok(k, m_.type(val).elem))
        throw std::invalid_argument(
            "StanLIR: dynamic backward CallKernel input type mismatch");
      if (k < 8 && ((spec->req_matrix_leaf_mask >> k) & 1u) != 0 &&
          m_.type(val).is_dyn() && m_.type(val).rank >= 2 &&
          (!m_.type(val).has(kMatrixLeaf) || !m_.type(orig).has(kMatrixLeaf)))
        throw std::invalid_argument(
            "StanLIR: dynamic backward CallKernel matrix input requires "
            "kMatrixLeaf");
      if (m_.type(val).is_dyn()) {
        const DynBuf vb = load_dyn_buf(K(val));
        ctx.in[k] = Desc{vb.data(), vb.len()};
        in_shapes[k].rank = vb.rank();
        for (uint32_t d = 0; d < 4; ++d)
          in_shapes[k].dims[d] = vb.dims_ptr()[d];
        in_shapes[k].len = vb.len();
        double* ap = ((site.adjoint_mask >> k) & 1u)
                         ? ensure_dyn_adj(orig, vb.rank(), vb.dims_ptr())
                         : nullptr;
        ctx.in_adj[k] = Desc{ap, vb.len()};
      } else {
        const Type& t = m_.type(val);
        ctx.in[k] = Desc{K(val), L(val)};
        in_shapes[k].rank = t.rank;
        for (uint32_t d = 0; d < 4; ++d)
          in_shapes[k].dims[d] = t.dims[(size_t)d];
        in_shapes[k].len = t.size();
        double* c = ((site.adjoint_mask >> k) & 1u) ? C_opt(orig) : nullptr;
        ctx.in_adj[k] = Desc{c, L(orig)};
      }
    }
    ctx.n_in = n;
    const ValueId out0 = in(op, 2 * n), val0 = in(op, 2 * n + k_out);
    if (m_.type(out0).is_dyn() != m_.type(val0).is_dyn() ||
        !dyn_out_elem_ok(m_.type(out0).elem) ||
        !dyn_out_elem_ok(m_.type(val0).elem))
      throw std::invalid_argument(
          "StanLIR: dynamic backward CallKernel output type mismatch");
    if (spec->out_matrix_leaf && m_.type(val0).is_dyn() &&
        m_.type(val0).rank >= 2 &&
        (!m_.type(val0).has(kMatrixLeaf) || !m_.type(out0).has(kMatrixLeaf)))
      throw std::invalid_argument(
          "StanLIR: dynamic backward CallKernel matrix output requires "
          "kMatrixLeaf");
    if (m_.type(out0).is_dyn()) {
      const DynBuf vb0 = load_dyn_buf(K(val0));
      const int64_t vlen = vb0.is_empty() ? 0 : vb0.len();
      ctx.out = Desc{vb0.data(), vlen};
      const DynBuf ab0 = load_dyn_buf(C(out0));
      if (ab0.is_empty() && vlen > 0) {
        double* ap = ensure_dyn_adj(out0, vb0.rank(), vb0.dims_ptr());
        ctx.out_adj_vec = Desc{ap, vlen};
        ctx.out_adj = 0.0;
      } else {
        const int64_t ab0_len = ab0.is_empty() ? 0 : ab0.len();
        if (ab0_len != vlen)
          throw std::invalid_argument(
              "StanLIR: dynamic kernel output adjoint shape mismatch");
        ctx.out_adj_vec = Desc{ab0.data(), ab0_len};
        ctx.out_adj = (ab0.data() && ab0_len > 0) ? ab0.data()[0] : 0.0;
      }
    } else {
      ctx.out = Desc{V(val0), L(val0)};
      const int64_t l0 = L(out0);
      double* c0 = C_opt(out0);
      ctx.out_adj_vec = Desc{c0, l0};
      ctx.out_adj = (c0 && l0 > 0) ? c0[0] : 0.0;
    }
    ctx.out2 = Desc{nullptr, 0};
    ctx.out2_adj = 0.0;
    // Never allow kCtxAdjOverwrite when two active inputs alias the same
    // adjoint buffer (e.g. OP_DOT(x, x)); the second write would clobber the
    // first.
    if ((ctx.unit_seed & kCtxAdjOverwrite) != 0) {
      bool aliased = false;
      for (int i = 0; i < n && !aliased; ++i)
        for (int j = i + 1; j < n && !aliased; ++j)
          if (ctx.in_adj[i].data && ctx.in_adj[i].data == ctx.in_adj[j].data)
            aliased = true;
      if (aliased)
        ctx.unit_seed = static_cast<uint8_t>(ctx.unit_seed & ~kCtxAdjOverwrite);
    }
    const int64_t nid =
        spec->fill_idata(in_shapes, n, site.variant, idata_buf, 16);
    if (nid > 0) {
      ctx.idata = idata_buf;
      ctx.n_idata = nid;
    }
    const int64_t expected_scratch =
        spec->scratch_doubles(in_shapes, n, site.variant, site.unit_seed);
    if (spec->may_use_scratch) {
      int64_t& pos =
          call == KernelCall::BackwardRead ? tape.f64_cursor : tape.f64_top;
      if (pos < 2) throw std::logic_error("StanLIR: dyn scratch underflow");
      const double raw_pad = tape.f64[pos - 1];
      const double raw_slen = tape.f64[pos - 2];
      if (!std::isfinite(raw_pad) || raw_pad != std::trunc(raw_pad) ||
          raw_pad < 0.0 || raw_pad > static_cast<double>(kScratchAlignment) ||
          !std::isfinite(raw_slen) || raw_slen != std::trunc(raw_slen) ||
          raw_slen < 0.0 || raw_slen > static_cast<double>(pos - 2))
        throw std::logic_error("StanLIR: dyn scratch metadata corrupt");
      const int64_t pad = static_cast<int64_t>(raw_pad);
      const int64_t slen = static_cast<int64_t>(raw_slen);
      if (slen != expected_scratch || pos < slen + pad + 2)
        throw std::logic_error("StanLIR: dyn scratch size mismatch");
      ctx.scratch =
          expected_scratch > 0 ? (tape.f64 + pos - 2 - slen) : nullptr;
      pos -= (slen + pad + 2);
    } else {
      ctx.scratch = nullptr;
    }
    return stanli_ir_call(&ctx, site.backward, &f_);
  }

  int32_t exec_kernel_cold(const Op& op) const {
    if (op.kind == OpKind::CallKernel &&
        op.sub >= (uint16_t)KernelCall::DensityBackwardPop) {
      exec_density_backward(op);
      return 0;
    }
    const KernelSite& site = m_.sites[op.aux];
    const KernelCall call = (KernelCall)op.sub;
    const bool backward =
        call == KernelCall::BackwardPop || call == KernelCall::BackwardRead;
    if (!backward && site.forward == nullptr)
      throw std::logic_error(
          std::string("un-inlined stdlib density call reached interpreter: ") +
          opcode_name(site.opcode));
    bool any_dyn = false;
    for (int k = 0; k < op.n_in; ++k)
      if (m_.type(in(op, k)).is_dyn()) any_dyn = true;
    for (int k = 0; k < op.n_out; ++k)
      if (m_.type(out(op, k)).is_dyn()) any_dyn = true;
    if (any_dyn) return exec_dyn_kernel(op, site, call, backward);
    auto bind_direct = [&](KernelCtx& ctx, bool is_bwd) {
      init_kernel_ctx_meta(ctx, site, unit_seed(op, site), f_.eval_state,
                           nullptr);
      bind_kernel_views(op, site, ctx, is_bwd);
    };
    if (calls_directly(site) && !site.state_stack) {
      KernelCtx& ctx = f_.ctxs[op.aux];
      bind_direct(ctx, backward);
      ctx.scratch = nullptr;
      (backward ? site.backward : site.forward)(ctx);
      return 0;
    }
    bool pushed_state = false;
    KernelState* const state =
        acquire_kernel_state(f_, op.aux, site, call, pushed_state);
    KernelCtx& ctx = f_.ctxs[op.aux];
    init_kernel_ctx_meta(ctx, site, unit_seed(op, site), f_.eval_state, state);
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
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#elif defined(_MSC_VER)
  __declspec(noinline)
#endif
  void exec_adj_accum(const Op& op, bool kComp) const {
    const AdjMode mode = (AdjMode)op.sub;
    const bool ow = !kComp && (op.flags & kAdjOverwrite) != 0;
    struct Acc {
      double *c, *e;
      void operator()(int64_t i, double x) const {
        if (e)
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
        if (kComp) {
          const ValueId dst = in(op, 0), src = in(op, 1);
          std::memcpy(C(dst), V(src), (size_t)L(dst) * sizeof(double));
        }
        return;
      }
      case AdjMode::Whole: {
        if (kComp) {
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
        }
        return;
      }
      case AdjMode::Index: {
        if (kComp) {
          const Acc c = acc(0);
          c(flat_index(op, 2, op.n_in - 2, m_.type(in(op, 0))),
            V(in(op, 1))[0]);
        }
        return;
      }
      case AdjMode::Slice: {
        if (kComp) {
          const Acc c = acc(0);
          const double* sv = V(in(op, 1));
          for (int64_t n = 0, len = L(in(op, 0)); n < len; ++n)
            c(n, sv[op.aux + n]);
        }
        return;
      }
      case AdjMode::Scatter: {
        const Acc c = acc(0);
        const ValueId dst = in(op, 0), src = in(op, 1), idx = in(op, 2);
        const double *sv = V(src), *iv = V(idx);
        const int64_t ld = L(dst), ls = L(src);
        if (op.law & kGatherRun) {
          const int64_t start = run_start(iv[0], ls, ld);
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
          if (kComp) {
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
        auto pull = [&](int64_t dk, int64_t at) {
          cv(dk, cx[at]);
          cx[at] = 0.0;
        };
        if (op.law & kInsertRun) {
          const int64_t start = run_start(V(in(op, 2))[0], lv, size);
          for (int64_t k = 0; k < lv; ++k) pull(k, start + k);
        } else if (op.n_in == 3 && m_.type(in(op, 2)).rank >= 1) {
          const ValueId idx = in(op, 2);
          for (int64_t k = L(idx) - 1; k >= 0; --k)
            pull(lv == 1 ? 0 : k, checked_index(V(idx)[k], size));
        } else {
          pull(0, flat_index(op, 2, op.n_in - 2, m_.type(xp)));
        }
        return;
      }
      case AdjMode::Lp: {
        if (kComp) {
          const Acc c = acc(0);
          for (int64_t n = 0, len = L(in(op, 0)); n < len; ++n) c(n, f_.lp_adj);
        }
        return;
      }
      case AdjMode::SelectRoute: {
        // The cell is looked up when a lane first routes to it, so a
        // missing cell is an error only then.
        const ValueId dst = in(op, 0), c = in(op, 1), seed = in(op, 2);
        const int64_t lc = L(c), ld = L(dst), len = L(seed);
        const bool want = op.aux != 0;
        const double *cv = V(c), *sv = V(seed);
        double a = 0.0;
        Acc cd{nullptr, nullptr};
        const bool reg_sum = !kComp && ld == 1;
        for (int64_t n = 0; n < len; ++n)
          if ((cv[lc == 1 ? 0 : n] != 0.0) == want) {
            if (!cd.c) {
              cd = acc(0);
              if (reg_sum) a = cd.c[0];
            }
            if (reg_sum)
              a += sv[n];
            else
              cd(ld == 1 ? 0 : n, sv[n]);
          }
        if (reg_sum && cd.c) cd.c[0] = a;
        return;
      }
      case AdjMode::UnaryRule: {
        if (kComp) {
          const ValueId dst = in(op, 0), x = in(op, 1), y = in(op, 2),
                        seed = in(op, 3);
          vmvec::adj_unary_fold_loop((UnaryOp)(op.aux & 0xFFFFu), op.aux >> 16,
                                     V(x), V(y), V(seed), C(dst), comp_of(dst),
                                     L(seed), L(dst) == 1 ? 0 : 1);
        }
        return;
      }
      case AdjMode::BinaryRule: {
        if (kComp) {
          const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
          const ValueId da = in(op, 0), db = in(op, 1);
          const ValueId a = in(op, 2), b = in(op, 3), y = in(op, 4),
                        seed = in(op, 5);
          vmvec::adj_binary_fold_loop(
              (BinaryOp)(op.aux & 0xFFFFu), op.law, V(a), V(b), V(y), V(seed),
              act_a ? C(da) : nullptr, act_b ? C(db) : nullptr,
              act_a ? comp_of(da) : nullptr, act_b ? comp_of(db) : nullptr,
              L(seed), L(a) == 1 ? 0 : 1, L(b) == 1 ? 0 : 1);
        }
        return;
      }
      case AdjMode::TernaryRule: {
        const ValueId a = in(op, 3), b = in(op, 4), c = in(op, 5);
        const ValueId y = in(op, 6), seed = in(op, 7);
        const int64_t sa = L(a) == 1 ? 0 : 1, sb = L(b) == 1 ? 0 : 1,
                      sc = L(c) == 1 ? 0 : 1;
        const bool act_a = ((op.aux >> 16) & 1u) != 0;
        const bool act_b = ((op.aux >> 17) & 1u) != 0;
        const bool act_c = ((op.aux >> 18) & 1u) != 0;
        const bool mix = (TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix;
        if (mix) {
          if (kComp) {
            int64_t cell[3], comp[3];
            for (int k = 0; k < 3; ++k) {
              const bool act = ((op.aux >> (16 + k)) & 1u) != 0;
              const double* e = act ? comp_of(in(op, k)) : nullptr;
              cell[k] = act ? (int64_t)(C(in(op, k)) - f_.adj) : -1;
              comp[k] = e ? (int64_t)(e - f_.adj) : -1;
            }
            vmvec::log_mix_fold_loop(V(a), V(b), V(c), V(seed), f_.adj, cell,
                                     comp, L(seed), sa, sb, sc);
          } else {
            vmvec::log_mix_pb_loop(
                V(a), V(b), V(c), V(y), V(seed), act_a ? C(in(op, 0)) : nullptr,
                act_b ? C(in(op, 1)) : nullptr, act_c ? C(in(op, 2)) : nullptr,
                L(seed), sa, sb, sc, ow);
          }
          return;
        }
        if (!act_a && !act_b && !act_c) break;
        const auto act_acc = [&](int k) -> Acc {
          return ((op.aux >> (16 + k)) & 1u) ? acc(k) : Acc{nullptr, nullptr};
        };
        if (kComp) {
          const Acc ca = act_acc(0), cb = act_acc(1), cc = act_acc(2);
          const bool neg_p = (op.aux & kRuleNegProduct) != 0;
          const bool neg_c = (op.aux & kRuleNegAddend) != 0;
          const double *av = V(a), *bv = V(b), *sv = V(seed);
          const double z = ow ? 0.0 : -0.0;
          for (int64_t n = 0, len = L(seed); n < len; ++n) {
            const int64_t ia = n * sa, ib = n * sb, ic = n * sc;
            vmvec::fma_pb_elem(
                av[ia], bv[ib], sv[n], z, neg_p, neg_c,
                [&](double x) {
                  if (ca.c) ca(ia, x);
                },
                [&](double x) {
                  if (cb.c) cb(ib, x);
                },
                [&](double x) {
                  if (cc.c) cc(ic, x);
                });
          }
        }
        return;
      }
      case AdjMode::ReduceRule:
        throw std::logic_error(
            "StanLIR: non-Core AdjMode::ReduceRule must be lowered");
      case AdjMode::DynFillPull:
      case AdjMode::DynViewPull:
      case AdjMode::DynLoadPull:
      case AdjMode::DynStorePull:
      case AdjMode::DynSkipIdx:
      case AdjMode::DynGatherPull:
      case AdjMode::DynScatterAddPull:
      case AdjMode::DynScatterAssignPull:
      case AdjMode::DynZeroSlot:
        throw std::logic_error("StanLIR: dyn AdjMode reached ColdCtx");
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

  int32_t exec_kernel_op(const Op& op) const {
    if (op.flags & kCompensated) [[unlikely]]
      return exec_kernel_fold(op);
    return exec_kernel_cold(op);
  }
};

struct GuardedChunkCapture {
  struct Site {
    uint32_t op_idx = 0;
    bool compensated = false;
    bool any = false;
    std::array<double, 64> vals{};
  };
  int64_t lane = 0;
  std::vector<Site> target_sites;
};

int32_t vm_replay_for_body(const Module& m, uint32_t fn_idx, const Region& body,
                           IrFrame& f, Skips skips, VmScratch& sc,
                           BlockPlanCache* block_cache, ValueId iv_val,
                           int64_t lo, int64_t start, int64_t count);

int32_t vm_run_chunk_reduce_scalar(const Module& m, uint32_t fn_idx, IrFrame& f,
                                   Skips skips, VmScratch& sc,
                                   BlockPlanCache* block_cache, const Op& op,
                                   const CachedBlockPlan& cp, int64_t lo,
                                   int64_t trip);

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
    const uint32_t comp = find_comp_cell(fn_, v);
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
  const auto run_masked = [&](int64_t n, bool masked, uint64_t cur_mask,
                              auto&& fn) {
    if (masked) {
      for (int64_t l = 0; l < n; ++l)
        if ((cur_mask >> l) & 1u) fn(l, 1);
    } else {
      fn(0, n);
    }
  };
  const auto dispatch_op = [&](const blk::Instr& I, int64_t n, bool full,
                               bool masked, uint64_t cur_mask,
                               auto call_callout, auto call_lane) {
    if (!masked && full && I.callout)
      call_callout();
    else
      run_masked(n, masked, cur_mask, call_lane);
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
        dispatch_op(
            I, n, full, masked, cur_mask,
            [&] {
              ((stanli_jit_block_unary_fn) const_cast<void*>(I.callout))(
                  tile(I.a), tile(I.y), (int32_t)n);
            },
            [&](int64_t l, int64_t len) {
              ((blk::UnaryLoop)I.lane)(tile(I.a) + l, tile(I.y) + l, len,
                                       I.aux);
            });
        break;
      case K::Binary:
        dispatch_op(
            I, n, full, masked, cur_mask,
            [&] {
              ((stanli_jit_block_binary_fn) const_cast<void*>(I.callout))(
                  tile(I.a), tile(I.b), tile(I.y), (int32_t)n);
            },
            [&](int64_t l, int64_t len) {
              ((blk::BinaryLoop)I.lane)(tile(I.a) + l, tile(I.b) + l,
                                        tile(I.y) + l, len);
            });
        break;
      case K::LogMix:
        dispatch_op(
            I, n, full, masked, cur_mask,
            [&] {
              ((stanli_jit_block_ternary_fn) const_cast<void*>(I.callout))(
                  tile(I.a), tile(I.b), tile(I.c), tile(I.y), (int32_t)n);
            },
            [&](int64_t l, int64_t len) {
              ((blk::TernaryLoop)I.lane)(tile(I.a) + l, tile(I.b) + l,
                                         tile(I.c) + l, tile(I.y) + l, len);
            });
        break;
      case K::AccLogMix:
        run_masked(n, masked, cur_mask, [&](int64_t l, int64_t len) {
          ((blk::TernaryPbLoop)I.lane)(tile(I.a) + l, tile(I.b) + l,
                                       tile(I.c) + l, tile(I.d) + l,
                                       tile(I.y) + l, tile(I.da) + l,
                                       tile(I.db) + l, tile(I.dc) + l, len);
        });
        break;
      case K::Fma: {
        const double* __restrict a = tile(I.a);
        const double* __restrict b = tile(I.b);
        const double* __restrict c = tile(I.c);
        double* __restrict y = tile(I.y);
        if (I.flag == 4) {
          for (int64_t l = 0; l < n; ++l) y[l] = std::fma(a[l], b[l], c[l]);
        } else {
          const bool neg_p = (I.flag & 1) != 0, neg_c = (I.flag & 2) != 0;
          for (int64_t l = 0; l < n; ++l)
            y[l] = contracted_fma(neg_p ? -a[l] : a[l], b[l],
                                  neg_c ? -c[l] : c[l]);
        }
        break;
      }
      case K::Cmp: {
        const double* __restrict a = tile(I.a);
        const double* __restrict b = tile(I.b);
        double* __restrict y = tile(I.y);
        const CmpOp cop = (CmpOp)I.flag;
        for (int64_t l = 0; l < n; ++l)
          y[l] = cmp_value(cop, a[l], b[l]) ? 1.0 : 0.0;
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
        auto any_bad = [&](auto bad) {
          bool hit = false;
          for (int64_t l = 0; l < n; ++l)
            if (!masked || ((cur_mask >> l) & 1u)) hit |= bad(a[l]);
          return hit;
        };
        const bool hit =
            I.flag == 1 ? any_bad([](double v) {
              return !(std::fabs(v) < std::numeric_limits<double>::infinity());
            })
            : I.flag == 2
                ? any_bad([](double v) { return !(v >= 0.0 && v <= 1.0); })
                : any_bad([](double v) { return v != v; });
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
      case K::AccAdd:
      case K::AccLp: {
        const bool is_lp = I.k == K::AccLp;
        const double* __restrict a = is_lp ? nullptr : tile(I.a);
        double* __restrict d = tile(I.da);
        const bool mcell = masked && is_local_cell(I.da);
        for (int64_t l = 0; l < n; ++l) {
          if (mcell && !((cur_mask >> l) & 1u)) continue;
          const double v = is_lp ? lp_adj : a[l];
          d[l] = I.asg ? v : (d[l] + v);
        }
        break;
      }
      case K::AccSelect: {
        const double* c = tile(I.c);
        const double* a = tile(I.a);
        double* d = tile(I.da);
        const bool want = I.flag != 0;
        const bool mcell = masked && is_local_cell(I.da);
        for (int64_t l = 0; l < n; ++l) {
          if (mcell && !((cur_mask >> l) & 1u)) continue;
          if ((c[l] != 0.0) == want)
            d[l] = I.asg ? a[l] : (d[l] + a[l]);
          else if (I.asg)
            d[l] = -0.0;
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
        sc.deferred.push_back({real_cell(dv), I.aux ? comp_of(dv) : nullptr,
                               dlen, I.flag ? (int64_t)ix[0] : -1, tile(I.a),
                               ix});
        break;
      }
      case K::AccUnary:
        dispatch_op(
            I, n, full, masked, cur_mask,
            [&] {
              double* slope = tile(p.scratch);
              ((stanli_jit_block_unary_fn) const_cast<void*>(I.callout))(
                  tile(I.a), slope, (int32_t)n);
              const double* __restrict t = tile(I.c);
              double* __restrict d = tile(I.da);
              for (int64_t l = 0; l < n; ++l) d[l] += t[l] * slope[l];
            },
            [&](int64_t l, int64_t len) {
              ((blk::UnaryPbLoop)I.lane)(tile(I.a) + l, tile(I.b) + l,
                                         tile(I.c) + l, tile(I.da) + l, len,
                                         I.aux);
            });
        break;
      case K::AccBinary:
        run_masked(n, masked, cur_mask, [&](int64_t l, int64_t len) {
          ((blk::BinaryPbLoop)I.lane)(
              tile(I.a) + l, tile(I.b) + l, tile(I.c) + l, tile(I.d) + l,
              tile(I.da) + l, tile(I.db) + l, len, I.law);
        });
        break;
      case K::AccTernary: {
        const double* a = tile(I.a);
        const double* b = tile(I.b);
        const double* t = tile(I.c);
        const bool neg_p = (I.flag & 1) != 0, neg_c = (I.flag & 2) != 0;
        auto arm = [&](uint8_t act_bit, uint8_t asg_bit, int32_t dst_tile,
                       auto term) {
          if (!(I.flag & act_bit)) return;
          double* d = tile(dst_tile);
          const bool m = masked && is_local_cell(dst_tile);
          const bool asg = (I.asg & asg_bit) != 0;
          for (int64_t l = 0; l < n; ++l) {
            if (m && !((cur_mask >> l) & 1u)) continue;
            const double v = term(l);
            if (asg)
              d[l] = v;
            else
              d[l] += v;
          }
        };
        arm(4, 1, I.da,
            [&](int64_t l) { return neg_p ? -(t[l] * b[l]) : (t[l] * b[l]); });
        arm(8, 2, I.db,
            [&](int64_t l) { return neg_p ? -(t[l] * a[l]) : (t[l] * a[l]); });
        arm(16, 4, I.dc, [&](int64_t l) { return neg_c ? -t[l] : t[l]; });
        break;
      }
      case K::BinVS:
      case K::BinSV: {
        const bool vs = I.k == K::BinVS;
        const double* __restrict v = tile(vs ? I.a : I.b);
        const double sc0 = tile(vs ? I.b : I.a)[0];
        double* __restrict y = tile(I.y);
        const BinaryOp bop = (BinaryOp)I.sub;
        for (int64_t l = 0; l < n; ++l) {
          const double x = vs ? v[l] : sc0, z = vs ? sc0 : v[l];
          y[l] = bop == BinaryOp::Add   ? (x + z)
                 : bop == BinaryOp::Mul ? (x * z)
                 : bop == BinaryOp::Sub ? (x - z)
                                        : (x / z);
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
  const auto fold_or_add = [](double& cell, double* comp, double v) {
    if (comp)
      fold_add(cell, v, *comp);
    else
      cell += v;
  };
  const auto commit_lanes = [&](int64_t n) {
    const uint64_t all_mask = n >= 64 ? ~uint64_t{0} : ((uint64_t{1} << n) - 1);
    for (int64_t l = 0; l < n; ++l) {
      for (size_t k = 0; k < plan.target_adds.size(); ++k) {
        if (p.has_if_mask && p.target_masks[k].slot >= 0 &&
            !((ref_mask(p.target_masks[k], n, all_mask) >> l) & 1u))
          continue;
        fold_or_add(f_.lp,
                    plan.target_adds[k].compensated ? &f_.lp_comp : nullptr,
                    tile(p.target_tiles[k])[l]);
      }
      for (size_t k = 0; k < n_sh; ++k) {
        if (p.has_if_mask && p.shadow_mask[k].slot >= 0) {
          if (!((ref_mask(p.shadow_mask[k], n, all_mask) >> l) & 1u)) continue;
        } else if (!sc.smask[k * kTile + (size_t)l]) {
          continue;
        }
        fold_or_add(*sc.shadows[k].cell, sc.shadows[k].comp,
                    tile(p.shadow0 + (int32_t)k)[l]);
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
        const bool same =
            db.idx == da.idx && db.dst == da.dst && db.comp == da.comp;
        auto disjoint = [&](const double* p1, int64_t l1, const double* p2,
                            int64_t l2) {
          return !p1 || !p2 || p1 + l1 <= p2 || p2 + l2 <= p1;
        };
        consecutive = same || (disjoint(da.dst, da.len, db.dst, db.len) &&
                               disjoint(da.dst, da.len, db.comp, db.len) &&
                               disjoint(da.comp, da.len, db.dst, db.len) &&
                               disjoint(da.comp, da.len, db.comp, db.len));
      }
    }
    if (consecutive) {
      for (const auto& di : sc.deferred) {
        double* __restrict d = di.dst + di.first;
        const double* __restrict v = di.val;
        if (di.comp) {
          double* __restrict c = di.comp + di.first;
          for (int64_t l = 0; l < n; ++l) fold_add(d[l], v[l], c[l]);
        } else {
          for (int64_t l = 0; l < n; ++l) d[l] += v[l];
        }
      }
      return;
    }
    for (int64_t l = 0; l < n; ++l)
      for (const auto& di : sc.deferred) {
        const int64_t at = (int64_t)di.idx[l];
        fold_or_add(di.dst[at], di.comp ? di.comp + at : nullptr, di.val[l]);
      }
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
      auto mask_into_tmp = [&](const double*& v, auto keep) -> bool {
        bool any = false;
        for (int64_t l = 0; l < 64; ++l) {
          if (keep(l)) {
            tmpA[l] = v[l];
            any = true;
          } else {
            tmpA[l] = -0.0;
          }
        }
        if (any) v = tmpA;
        return any;
      };
      auto apply_if_mask = [&](const blk::Prog::MaskRef& mr,
                               const double*& v) -> bool {
        const uint64_t am = ref_mask(mr, 64, ~uint64_t{0});
        if (am == 0) return false;
        if (am != ~uint64_t{0})
          return mask_into_tmp(v, [&](int64_t l) { return (am >> l) & 1u; });
        return true;
      };
      for (size_t k = 0; k < plan.target_adds.size(); ++k) {
        const double* tv = tile(p.target_tiles[k]);
        if (p.has_if_mask && p.target_masks[k].slot >= 0 &&
            !apply_if_mask(p.target_masks[k], tv))
          continue;
        if (!try_combine_chunk(plan.target_adds[k].compensated, tent_lp,
                               tent_lp_comp, chunk_reduce_64_plain(tv))) {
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
          if (!apply_if_mask(p.shadow_mask[k], sv)) continue;
        } else if (p.shadow_partial[k]) {
          const uint8_t* msk = sc.smask.data() + k * kTile;
          if (!mask_into_tmp(sv, [&](int64_t l) { return msk[l] != 0; }))
            continue;
        }
        auto& tc = sc.tent_cells[sc.shadows[k].tent];
        if (!try_combine_chunk(sc.shadows[k].comp != nullptr, tc.s, tc.e,
                               chunk_reduce_64_plain(sv)))
          ok = false;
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
  bool contig_ok = true;
  for (const auto& cc : cp.plan.contig_checks) {
    const int64_t size = m.types[cc.base].size();
    const int64_t first =
        cc.wrapped
            ? (int64_t)(int32_t)((uint32_t)(int32_t)lo + (uint32_t)cc.off)
            : lo + (int64_t)cc.off;
    if (size < trip || first < 0 || first > size - trip) {
      contig_ok = false;
      break;
    }
  }
  if (!contig_ok) {
    if ((op.law & kForChunkReduce) != 0 && trip >= 64 && cp.prog.has_if_mask)
      return vm_run_chunk_reduce_scalar(m, fn_idx, f, skips, sc, block_plans,
                                        op, cp, lo, trip);
    return -1;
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
  if (double* c = ctx.in_adj[0].data)
    reduce_pullback(ReduceOp::Sum, nullptr, ctx.in_adj[0].len, 0.0,
                    ctx.in[1].data[0], c);
}

void reduce_plain_max_fwd_kernel(KernelCtx& ctx) noexcept {
  ctx.out.data[0] = extremum_value(ctx.in[0].data, ctx.in[0].len, true, false);
}

void reduce_plain_min_fwd_kernel(KernelCtx& ctx) noexcept {
  ctx.out.data[0] = extremum_value(ctx.in[0].data, ctx.in[0].len, false, false);
}

void reduce_extrema_bwd_kernel(KernelCtx& ctx) noexcept {
  if (double* c = ctx.in_adj[0].data)
    reduce_pullback(ReduceOp::Max, ctx.in[0].data, ctx.in_adj[0].len,
                    ctx.out.data[0], ctx.in[1].data[0], c);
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
  auto is_const_or_arg = [](const Op& op) {
    return (op.kind == OpKind::Const || op.kind == OpKind::Arg) &&
           op.n_out == 1;
  };
  auto disqualify = [&](ValueId v) {
    if (v.v < nv) state[v.v] = 3;
  };
  for (OpId oi : live_ops) {
    const Op op = m.op(oi);
    if (is_const_or_arg(op)) {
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
  for (size_t ri = 0; ri < m.regions.size(); ++ri)
    if (seen_reg[ri])
      for (ValueId a : m.regions[ri].args) disqualify(a);
  for (const Function& f : m.functions) {
    for (ValueId p : f.params) disqualify(p);
    for (ValueId r : f.results) disqualify(r);
  }
  // Values that share a slot with another live value.
  std::vector<std::pair<int64_t, int64_t>> by_start;
  for (uint32_t v = 0; v < (uint32_t)nv; ++v)
    if (live_val[v] && m.types[v].storage_doubles() > 0 && m.val_offset[v] >= 0)
      by_start.emplace_back(m.val_offset[v], (int64_t)v);
  std::sort(by_start.begin(), by_start.end());
  std::vector<uint8_t> overlaps(nv, 0);
  int64_t reach = std::numeric_limits<int64_t>::min();
  for (size_t i = 0; i < by_start.size(); ++i) {
    const uint32_t v = (uint32_t)by_start[i].second;
    const int64_t off = by_start[i].first,
                  end = off + m.types[v].storage_doubles();
    if (off < reach || (i + 1 < by_start.size() && by_start[i + 1].first < end))
      overlaps[v] = 1;
    reach = std::max(reach, end);
  }
  std::vector<uint8_t> skip;
  for (OpId oi : live_ops) {
    const Op op = m.op(oi);
    if (!is_const_or_arg(op)) continue;
    const ValueId y = m.out(op, 0);
    if (y.v >= nv || m.types[y.v].is_dyn() ||
        (state[y.v] != 1 && state[y.v] != 2))
      continue;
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
      std::memcpy(vals_.get() + a.off, frame_.data + a.src,
                  (size_t)a.len * sizeof(double));
  p.data = own ? frame_.data : nullptr;
}

// ---------------------------------------------------------------------------
// Direct StanLIR-Core interpreter
//
// Walks verified StanLIR-Core regions directly, sharing exec_block_plan_for
// (64-lane block-SIMD loops) and vmvec::* (vector elementwise & adjoint loops)
// with the JIT so both engines produce identical bits.

namespace {

using namespace vmvec;

inline int64_t vm_checked_index(double raw, int64_t size) {
  if (raw >= 0.0 && raw < (double)size) [[likely]] {
    const int64_t i = (int64_t)raw;
    if ((double)i == raw) [[likely]]
      return i;
  }
  return checked_index(raw, size);
}

[[gnu::noinline]] double vm_unary_value(UnaryOp op, uint32_t aux, double x) {
  return unary_value(op, aux, x);
}

[[gnu::noinline]] double vm_binary_value(BinaryOp op, double a, double b) {
  return binary_value(op, a, b);
}

[[gnu::noinline]] void vm_unary_pullback(uint32_t op_aux, double x, double y,
                                         double t, double& acc) {
  unary_pullback((UnaryOp)(op_aux & 0xFFFFu), op_aux >> 16, x, y, t, acc);
}

struct DirectEval : ColdCtx {
  uint32_t fn_idx_;
  VmScratch& sc_;
  BlockPlanCache* block_plans_;
  GuardedChunkCapture* chunk_cap_;
  const double* pool_;

  DirectEval(const Module& m, uint32_t fn_idx, IrFrame& f, Skips skips,
             VmScratch& sc, BlockPlanCache* block_plans = nullptr,
             GuardedChunkCapture* chunk_cap = nullptr)
      : ColdCtx{m, m.functions[fn_idx], f, skips},
        fn_idx_(fn_idx),
        sc_(sc),
        block_plans_(block_plans),
        chunk_cap_(chunk_cap),
        pool_(f.pool ? f.pool : (m.pool.empty() ? nullptr : m.pool.data())) {
    if (m.n_vals > (int64_t)kNone || fn_.n_adj > (int64_t)kNone) [[unlikely]]
      throw std::length_error(
          "StanLIR: the interpreter takes at most 2^32 - 1 values and "
          "adjoints");
  }

  uint32_t voff(ValueId v) const { return (uint32_t)m_.val_offset[v.v]; }
  uint32_t coff(ValueId v) const {
    return (uint32_t)fn_.adj_cell_offset[fn_.val_to_adj_cell[v.v]];
  }
  uint32_t comp_off(ValueId v) const {
    const uint32_t comp = find_comp_cell(fn_, v);
    return comp == kNone ? kNone : (uint32_t)fn_.adj_cell_offset[comp];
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

  void assign_values(const ValueId* src, const ValueId* dst, size_t n,
                     bool parallel) {
    if (n == 0) return;
    double* const vals = f_.vals;
    bool any_dyn = false;
    for (size_t k = 0; k < n; ++k) {
      if (m_.types[dst[k].v].is_dyn() || m_.types[src[k].v].is_dyn()) {
        any_dyn = true;
        break;
      }
    }
    if (any_dyn) {
      // Independent home-buffer ownership on carried/merged kDyn transfers:
      // snapshot all dynamic sources whenever parallel or any src/dst share a
      // slot or HomeId so swaps and self-updates never alias or UAF.
      struct DynSnap {
        bool has_shape = false;
        uint32_t rank = 1;
        int32_t dims[4] = {0, 1, 1, 1};
        std::vector<double> data;
      };
      std::vector<DynSnap> snaps(n);
      for (size_t k = 0; k < n; ++k) {
        if (!m_.types[dst[k].v].is_dyn()) continue;
        const DynBuf sb = load_dyn_buf(vals + voff(src[k]));
        DynSnap sn;
        if (sb.rank() >= 1 && sb.rank() <= 4 &&
            (!sb.is_empty() || sb.home().valid() ||
             sb.rank() == m_.types[dst[k].v].rank)) {
          sn.has_shape = true;
          sn.rank = sb.rank();
          for (uint32_t d = 0; d < 4; ++d) sn.dims[d] = sb.dims_ptr()[d];
          const int64_t len = sb.len();
          if (len > 0) sn.data.assign(sb.cdata(), sb.cdata() + len);
        } else {
          sn.has_shape = false;
          sn.rank = m_.types[dst[k].v].rank;
        }
        snaps[k] = std::move(sn);
      }
      // Snapshot static values too if parallel or overlapping.
      std::vector<std::vector<double>> static_snaps;
      bool static_snap_needed = false;
      if (parallel && n > 1) {
        for (size_t j = 0; j < n && !static_snap_needed; ++j) {
          if (m_.types[dst[j].v].is_dyn()) continue;
          const uint32_t d0 = voff(dst[j]);
          const int64_t dlen = m_.types[dst[j].v].storage_doubles();
          for (size_t k = j + 1; k < n && !static_snap_needed; ++k)
            static_snap_needed = ranges_overlap(
                d0, dlen, voff(src[k]), m_.types[src[k].v].storage_doubles());
        }
      }
      if (static_snap_needed) {
        static_snaps.resize(n);
        for (size_t k = 0; k < n; ++k) {
          if (m_.types[dst[k].v].is_dyn()) continue;
          const int64_t len = m_.types[dst[k].v].storage_doubles();
          const double* sp = vals + voff(src[k]);
          if (len > 0) static_snaps[k].assign(sp, sp + len);
        }
      }
      for (size_t k = 0; k < n; ++k) {
        const uint32_t d = voff(dst[k]);
        if (m_.types[dst[k].v].is_dyn()) {
          const DynSnap& sn = snaps[k];
          if (!sn.has_shape) {
            store_dyn_buf(vals + d, DynBuf::empty(sn.rank));
          } else {
            const HomeId h = primal_home(dst[k]);
            const int64_t len = static_cast<int64_t>(sn.data.size());
            double* p = dyn_pool().resize(h.id, len);
            if (len > 0)
              std::memcpy(p, sn.data.data(),
                          static_cast<size_t>(len) * sizeof(double));
            store_dyn_buf(vals + d, DynBuf::owned(p, h, sn.rank, sn.dims));
          }
        } else {
          const int64_t len = m_.types[dst[k].v].storage_doubles();
          if (static_snap_needed) {
            if (len > 0)
              std::memcpy(vals + d, static_snaps[k].data(),
                          static_cast<size_t>(len) * sizeof(double));
          } else {
            const uint32_t s = voff(src[k]);
            if (s != d) copy_small_or_mem(vals + d, vals + s, len);
          }
        }
      }
      return;
    }
    if (parallel && n > 1) {
      bool overlap = false;
      for (size_t j = 0; j < n && !overlap; ++j) {
        const uint32_t d0 = voff(dst[j]), s0 = voff(src[j]);
        if (d0 == s0) continue;
        const int64_t dlen = m_.types[dst[j].v].storage_doubles();
        for (size_t k = j + 1; k < n && !overlap; ++k)
          overlap = ranges_overlap(d0, dlen, voff(src[k]),
                                   m_.types[src[k].v].storage_doubles());
      }
      if (overlap) {
        struct Pair {
          uint32_t src, dst;
          int64_t len;
        };
        std::vector<Pair> pairs;
        pairs.reserve(n);
        size_t total = 0;
        for (size_t k = 0; k < n; ++k) {
          const uint32_t s = voff(src[k]), d = voff(dst[k]);
          if (s != d) {
            const int64_t len = m_.types[dst[k].v].storage_doubles();
            pairs.push_back(Pair{s, d, len});
            total += (size_t)len;
          }
        }
        sc_.par_buf.resize(total);
        vmvec::copy_parallel_pairs(vals, pairs.data(), pairs.size(),
                                   sc_.par_buf.data());
        return;
      }
    }
    for (size_t k = 0; k < n; ++k) {
      const uint32_t s = voff(src[k]), d = voff(dst[k]);
      if (s != d)
        copy_small_or_mem(vals + d, vals + s,
                          m_.types[dst[k].v].storage_doubles());
    }
  }

  void exec_yield(OpId y, int first, const ValueId* dst, size_t n,
                  bool parallel) {
    if (!y.valid() || (size_t)(m_.op(y).n_in - first) != n) [[unlikely]]
      throw std::logic_error("StanLIR: yield arity mismatch");
    if (n == 0) return;
    assign_values(m_.operands.data() + m_.op(y).first_in + (uint32_t)first, dst,
                  n, parallel);
  }

  int32_t exec_region(const Region& r, OpId& yield) {
    yield = OpId{};
    for (OpId oi : r.ops) {
      const Op& op = m_.op(oi);
      if (op.kind == OpKind::Yield) {
        yield = oi;
        return 0;
      }
      if (exec_op(oi, op) != 0) [[unlikely]]
        return 1;
    }
    return 0;
  }

  static void accum_vec(double* c, const double* sv, int64_t ld, bool ow) {
    if (ld == 1) {
      c[0] = ow ? sv[0] : (c[0] + sv[0]);
    } else if (ow) {
      if (ld > 0) std::memcpy(c, sv, (size_t)ld * sizeof(double));
    } else {
      for (int64_t n = 0; n < ld; ++n) c[n] += sv[n];
    }
  }
  static void accum_fill(double* c, double v, int64_t ld, bool ow) {
    if (ld == 1) {
      c[0] = ow ? v : (c[0] + v);
    } else if (ow) {
      if (ld > 0) std::fill_n(c, ld, v);
    } else {
      for (int64_t n = 0; n < ld; ++n) c[n] += v;
    }
  }

  void exec_adj_accum_fast(const Op& op) const {
    const AdjMode dm = static_cast<AdjMode>(op.sub);
    if (dm >= AdjMode::DynFillPull && dm <= AdjMode::DynZeroSlot) {
      exec_dyn_adj_accum(op);
      return;
    }
    if ((dm == AdjMode::Whole || dm == AdjMode::Assign) && op.n_in == 2 &&
        (m_.type(in(op, 0)).is_dyn() || m_.type(in(op, 1)).is_dyn())) {
      exec_dyn_adj_accum(op);
      return;
    }
    if (op.flags & kCompensated) {
      if ((AdjMode)op.sub == AdjMode::TernaryRule &&
          (TernaryOp)(op.aux & 0xFFFFu) != TernaryOp::LogMix) {
        const ValueId da = in(op, 0), db = in(op, 1), dc = in(op, 2);
        const ValueId a = in(op, 3), b = in(op, 4), c = in(op, 5),
                      seed = in(op, 7);
        const bool act_a = ((op.aux >> 16) & 1u) != 0;
        const bool act_b = ((op.aux >> 17) & 1u) != 0;
        const bool act_c = ((op.aux >> 18) & 1u) != 0;
        if ((!act_a || has_cell(da)) && (!act_b || has_cell(db)) &&
            (!act_c || has_cell(dc))) {
          const uint32_t ca = act_a ? coff(da) : kNone;
          const uint32_t cb = act_b ? coff(db) : kNone;
          const uint32_t cc = act_c ? coff(dc) : kNone;
          const bool distinct = (ca == kNone || (ca != cb && ca != cc)) &&
                                (cb == kNone || cb != cc);
          if (distinct) {
            const uint8_t fl =
                (uint8_t)(((op.aux & kRuleNegProduct) ? 1u : 0u) |
                          ((op.aux & kRuleNegAddend) ? 2u : 0u));
            const VmFmaFoldRule rule{ca,
                                     act_a ? comp_off(da) : kNone,
                                     cb,
                                     act_b ? comp_off(db) : kNone,
                                     cc,
                                     act_c ? comp_off(dc) : kNone,
                                     voff(a),
                                     voff(b),
                                     voff(seed),
                                     (uint32_t)L(seed),
                                     (uint8_t)(L(a) == 1 ? 0 : 1),
                                     (uint8_t)(L(b) == 1 ? 0 : 1),
                                     (uint8_t)(L(c) == 1 ? 0 : 1),
                                     fl};
            vm_adj_fma_fold(rule, f_.vals, f_.adj);
            return;
          }
        }
      }
      exec_adj_accum(op, true);
      return;
    }
    const bool ow = (op.flags & kAdjOverwrite) != 0;
    const AdjMode mode = (AdjMode)op.sub;
    switch (mode) {
      case AdjMode::Whole: {
        const ValueId dst = in(op, 0), src = in(op, 1);
        double* const c = C(dst);
        const double* const sv = V(src);
        const int64_t ld = L(dst), ls = L(src);
        if (ld == ls) {
          accum_vec(c, sv, ld, ow);
        } else if (ld == 1) {
          double acc = ow ? 0.0 : c[0];
          for (int64_t n = 0; n < ls; ++n) acc += sv[n];
          c[0] = acc;
        } else if (ls == 1) {
          accum_fill(c, sv[0], ld, ow);
        } else {
          throw std::logic_error("StanLIR: adjoint size mismatch");
        }
        return;
      }
      case AdjMode::Assign: {
        const ValueId dst = in(op, 0), src = in(op, 1);
        accum_vec(C(dst), V(src), L(dst), true);
        return;
      }
      case AdjMode::Slice: {
        const ValueId dst = in(op, 0), src = in(op, 1);
        accum_vec(C(dst), V(src) + op.aux, L(dst), ow);
        return;
      }
      case AdjMode::Lp: {
        const ValueId dst = in(op, 0);
        accum_fill(C(dst), f_.lp_adj, L(dst), ow);
        return;
      }
      case AdjMode::Index: {
        const ValueId dst = in(op, 0);
        double* const c = C(dst);
        if (op.n_in == 3 && (m_.type(dst).rank == 1 || L(in(op, 2)) == 1))
          c[vm_checked_index(V(in(op, 2))[0], L(dst))] += V(in(op, 1))[0];
        else
          c[flat_index(op, 2, op.n_in - 2, m_.type(dst))] += V(in(op, 1))[0];
        return;
      }
      case AdjMode::UnaryRule: {
        const ValueId dst = in(op, 0), x = in(op, 1), y = in(op, 2),
                      seed = in(op, 3);
        double* const c = C(dst);
        const int64_t len = L(seed);
        if (len == 1) {
          double acc = ow ? 0.0 : c[0];
          const double t = V(seed)[0];
          switch ((UnaryOp)(op.aux & 0xFFFFu)) {
            case UnaryOp::Neg:
              acc -= t;
              break;
            case UnaryOp::Exp:
              acc += t * V(y)[0];
              break;
            case UnaryOp::Log:
              acc += t / V(x)[0];
              break;
            case UnaryOp::Square:
              acc += t * 2.0 * V(x)[0];
              break;
            case UnaryOp::Sqrt: {
              const double yv = V(y)[0];
              if (yv != 0.0) acc += t / (2.0 * yv);
              break;
            }
            default:
              vm_unary_pullback(op.aux, V(x)[0], V(y)[0], t, acc);
              break;
          }
          c[0] = acc;
          return;
        }
        if (len == 0) return;
        const VmUnaryVRule rule{coff(dst),
                                voff(x),
                                voff(y),
                                voff(seed),
                                (uint32_t)len,
                                op.aux,
                                (uint8_t)(ow ? 1 : 0)};
        vm_adj_unary_v(rule, f_.vals, f_.adj);
        return;
      }
      case AdjMode::BinaryRule: {
        const ValueId da = in(op, 0), db = in(op, 1), a = in(op, 2),
                      b = in(op, 3), y = in(op, 4), seed = in(op, 5);
        const bool act_a = ((op.aux >> 16) & 1u) != 0;
        const bool act_b = ((op.aux >> 17) & 1u) != 0;
        double* const ca = act_a ? C(da) : nullptr;
        double* const cb = act_b ? C(db) : nullptr;
        const int64_t len = L(seed);
        const BinaryOp bop = (BinaryOp)(op.aux & 0xFFFFu);
        if (len == 1 && (bop == BinaryOp::Add || bop == BinaryOp::Sub ||
                         bop == BinaryOp::Mul)) {
          const double t = V(seed)[0];
          const double ga = bop == BinaryOp::Mul ? t * V(b)[0] : t;
          const double gb = bop == BinaryOp::Add   ? t
                            : bop == BinaryOp::Sub ? -t
                                                   : t * V(a)[0];
          if (ca) ca[0] = ow ? ga : (ca[0] + ga);
          if (cb) cb[0] = ow ? gb : (cb[0] + gb);
          return;
        }
        if (len == 0) return;
        const VmBinRule rule{act_a ? coff(da) : kNone,
                             act_b ? coff(db) : kNone,
                             voff(a),
                             voff(b),
                             voff(y),
                             voff(seed),
                             (uint32_t)len,
                             (uint8_t)bop,
                             op.law,
                             (uint8_t)(L(a) == 1 ? 0 : 1),
                             (uint8_t)(L(b) == 1 ? 0 : 1),
                             (uint8_t)(ow ? 1 : 0)};
        vm_adj_bin_gen(rule, f_.vals, f_.adj);
        return;
      }
      case AdjMode::TernaryRule: {
        if ((TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix) {
          exec_adj_accum(op, false);
          return;
        }
        const ValueId da = in(op, 0), db = in(op, 1), dc = in(op, 2);
        const ValueId a = in(op, 3), b = in(op, 4), c = in(op, 5),
                      seed = in(op, 7);
        const bool act_a = ((op.aux >> 16) & 1u) != 0;
        const bool act_b = ((op.aux >> 17) & 1u) != 0;
        const bool act_c = ((op.aux >> 18) & 1u) != 0;
        if (act_a) (void)C(da);
        if (act_b) (void)C(db);
        if (act_c) (void)C(dc);
        const int64_t len = L(seed);
        if (len == 0) return;
        const uint8_t fl =
            (uint8_t)((ow ? 1u : 0u) | ((op.aux & kRuleNegProduct) ? 2u : 0u) |
                      ((op.aux & kRuleNegAddend) ? 4u : 0u));
        const VmFmaRule rule{act_a ? coff(da) : kNone,
                             act_b ? coff(db) : kNone,
                             act_c ? coff(dc) : kNone,
                             voff(a),
                             voff(b),
                             voff(seed),
                             (uint32_t)len,
                             (uint8_t)(L(a) == 1 ? 0 : 1),
                             (uint8_t)(L(b) == 1 ? 0 : 1),
                             (uint8_t)(L(c) == 1 ? 0 : 1),
                             fl};
        vm_adj_fma_rule(rule, f_.vals, f_.adj);
        return;
      }
      default:
        exec_adj_accum(op, false);
        return;
    }
  }

  int32_t exec_if(const Op& op) {
    const bool cond = V(in(op, 0))[0] != 0.0;
    const ValueId* outs =
        op.n_out ? m_.operands.data() + op.first_out : nullptr;
    const Region& r = m_.region(op, cond ? 0 : 1);
    OpId y;
    if (exec_region(r, y) != 0) return 1;
    if (op.n_out > 0) exec_yield(y, 0, outs, op.n_out, false);
    if (op.law & kIfPushBit) f_.tape.push_bit(cond);
    return 0;
  }

  int32_t exec_for(OpId oi, const Op& op) {
    const Region& body = m_.region(op, 0);
    if (op.law & kForReverse) {
      const int64_t trip = (int64_t)V(in(op, 0))[0];
      for (int64_t t = 0; t < trip; ++t) {
        OpId y;
        if (exec_region(body, y) != 0) return 1;
      }
      return 0;
    }
    const int64_t lo = (int64_t)V(in(op, 0))[0];
    const int64_t hi = (int64_t)V(in(op, 1))[0];
    const int64_t trip = std::max<int64_t>(0, hi - lo + 1);
    const size_t n_carried = body.args.size() - 1;
    const ValueId* carried = n_carried ? body.args.data() + 1 : nullptr;
    const bool push_trip = (op.law & kLoopPushTrip) != 0;
    if ((op.law & kForBlock) && !push_trip && op.n_out == 0 &&
        op.n_regions == 1 && n_carried == 0 && trip >= kMinTileTrips) {
      const int32_t brc = vm_run_block_for(m_, fn_idx_, f_, skips_, sc_, oi, lo,
                                           trip, block_plans_);
      if (brc > 0) return 1;
      if (brc == 0) return 0;
    }
    if (n_carried > 0)
      assign_values(m_.operands.data() + op.first_in + 2, carried, n_carried,
                    false);
    double* const iv = V(body.args[0]);
    for (int64_t i = lo; i < lo + trip; ++i) {
      *iv = (double)i;
      OpId y;
      if (exec_region(body, y) != 0) return 1;
      if (n_carried > 0) exec_yield(y, 0, carried, n_carried, true);
    }
    if (n_carried > 0)
      assign_values(carried, m_.operands.data() + op.first_out, n_carried,
                    false);
    if (push_trip) f_.tape.push_trip(trip);
    return 0;
  }

  int32_t exec_while(const Op& op) {
    const Region& before = m_.region(op, 0);
    const Region& after = m_.region(op, 1);
    if (!before.args.empty())
      assign_values(m_.operands.data() + op.first_in, before.args.data(),
                    before.args.size(), false);
    const bool push_trip = (op.law & kLoopPushTrip) != 0;
    int64_t trips = 0;
    for (;;) {
      OpId yb;
      if (exec_region(before, yb) != 0) return 1;
      if (!yb.valid() || m_.op(yb).n_in < 1) [[unlikely]]
        throw std::logic_error("StanLIR: while condition");
      const Op& ybo = m_.op(yb);
      if (V(in(ybo, 0))[0] == 0.0) {
        if (op.n_out > 0)
          exec_yield(yb, 1, m_.operands.data() + op.first_out, op.n_out, false);
        if (push_trip) f_.tape.push_trip(trips);
        return 0;
      }
      if (!after.args.empty())
        exec_yield(yb, 1, after.args.data(), after.args.size(), false);
      OpId ya;
      if (exec_region(after, ya) != 0) return 1;
      if (!before.args.empty())
        exec_yield(ya, 0, before.args.data(), before.args.size(), true);
      ++trips;
    }
  }

  int32_t exec_unary_op(const Op& op) {
    const ValueId x = in(op, 0), y = out(op);
    const int64_t len = L(y);
    const UnaryOp uop = (UnaryOp)op.sub;
    if (len == 1) {
      const double xv = V(x)[0];
      double r;
      switch (uop) {
        case UnaryOp::Neg:
          r = -xv;
          break;
        case UnaryOp::Square:
          r = xv * xv;
          break;
        case UnaryOp::Inv:
          r = 1.0 / xv;
          break;
        case UnaryOp::Sqrt:
          r = std::sqrt(xv);
          break;
        case UnaryOp::Fabs:
          r = std::fabs(xv);
          break;
        case UnaryOp::Not:
          r = xv == 0.0 ? 1.0 : 0.0;
          break;
        case UnaryOp::Exp:
          r = unary_value_of<UnaryOp::Exp>(0, xv);
          break;
        case UnaryOp::Log:
          r = unary_value_of<UnaryOp::Log>(0, xv);
          break;
        case UnaryOp::InvLogit:
          r = stan::math::inv_logit(xv);
          break;
        case UnaryOp::Log1pExp:
          r = stan::math::log1p_exp(xv);
          break;
        default:
          r = vm_unary_value(uop, op.aux, xv);
          break;
      }
      V(y)[0] = r;
      return 0;
    }
    const uint32_t yo = voff(y), xo = voff(x);
    if (ranges_overlap(yo, len, xo, L(x)))
      vm_vunary_alias(f_.vals + yo, f_.vals + xo, (uint32_t)len, uop, op.aux);
    else
      vm_vunary_disjoint(f_.vals + yo, f_.vals + xo, (uint32_t)len, uop,
                         op.aux);
    return 0;
  }

  int32_t exec_binary_op(const Op& op) {
    const ValueId a = in(op, 0), b = in(op, 1), y = out(op);
    const int64_t len = L(y);
    const BinaryOp bop = (BinaryOp)op.sub;
    if (len == 1) {
      const double av = V(a)[0], bv = V(b)[0];
      double r;
      switch (bop) {
        case BinaryOp::Add:
          r = av + bv;
          break;
        case BinaryOp::Sub:
          r = av - bv;
          break;
        case BinaryOp::Mul:
          r = av * bv;
          break;
        case BinaryOp::Div:
          r = av / bv;
          break;
        default:
          r = vm_binary_value(bop, av, bv);
          break;
      }
      V(y)[0] = r;
      return 0;
    }
    const int64_t la = L(a), lb = L(b);
    const uint32_t yo = voff(y), ao = voff(a), bo = voff(b);
    const uint8_t sa = la == 1 ? 0 : 1, sb = lb == 1 ? 0 : 1;
    const uint8_t strides = (uint8_t)((sa << 1) | sb);
    const bool alias =
        ranges_overlap(yo, len, ao, la) || ranges_overlap(yo, len, bo, lb);
    vmvec::velem_bin_dispatch(f_.vals + yo, f_.vals + ao, f_.vals + bo,
                              (uint32_t)len, bop, strides, alias);
    return 0;
  }

  int32_t exec_ternary_op(const Op& op) {
    const ValueId a = in(op, 0), b = in(op, 1), c = in(op, 2), y = out(op);
    const int64_t len = L(y);
    if ((TernaryOp)op.sub == TernaryOp::LogMix) {
      vmvec::log_mix_val_loop(V(y), V(a), V(b), V(c), len, L(a) == 1 ? 0 : 1,
                              L(b) == 1 ? 0 : 1, L(c) == 1 ? 0 : 1);
      return 0;
    }
    if (len == 1) {
      double av = V(a)[0], bv = V(b)[0], cv = V(c)[0];
      if (op.aux & kFmaContracted) {
        if (op.aux & kFmaNegProduct) av = -av;
        if (op.aux & kFmaNegAddend) cv = -cv;
        V(y)[0] = contracted_fma(av, bv, cv);
      } else {
        V(y)[0] = std::fma(av, bv, cv);
      }
      return 0;
    }
    const int64_t la = L(a), lb = L(b), lc = L(c);
    const uint32_t yo = voff(y), ao = voff(a), bo = voff(b), co = voff(c);
    const uint16_t strides =
        (uint16_t)(((la == 1 ? 0 : 1) << 2) | ((lb == 1 ? 0 : 1) << 1) |
                   (lc == 1 ? 0 : 1));
    if (ranges_overlap(yo, len, ao, la) || ranges_overlap(yo, len, bo, lb) ||
        ranges_overlap(yo, len, co, lc))
      vm_vfma_alias(f_.vals + yo, f_.vals + ao, f_.vals + bo, f_.vals + co,
                    (uint32_t)len, (uint8_t)op.aux, strides);
    else
      vm_vfma_disjoint(f_.vals + yo, f_.vals + ao, f_.vals + bo, f_.vals + co,
                       (uint32_t)len, (uint8_t)op.aux, strides);
    return 0;
  }

  int32_t exec_cast_op(const Op& op) {
    const ValueId x = in(op, 0), y = out(op);
    const double* xv = V(x);
    double* yv = V(y);
    const int64_t len = L(y);
    switch ((CastOp)op.sub) {
      case CastOp::ToF64:
        if (yv != xv) std::memcpy(yv, xv, (size_t)len * sizeof(double));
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

  int32_t exec_tape_op(const Op& op, TapeArena& tape) {
    switch (op.kind) {
      case OpKind::TapePushF64:
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId x = in(op, k);
          if (m_.type(x).is_dyn()) {
            const DynBuf b = load_dyn_buf(K(x));
            const bool has_shape = b.rank() >= 1 && b.rank() <= 4;
            int32_t zdims[4] = {0, 1, 1, 1};
            const uint32_t rank = has_shape ? b.rank() : m_.type(x).rank;
            if (!has_shape) {
              for (uint32_t d = 0; d < rank && d < 4; ++d) zdims[d] = 0;
            }
            const int32_t* dp = has_shape ? b.dims_ptr() : zdims;
            const int64_t len = has_shape ? b.len() : 0;
            tape.reserve_f64(tape.f64_top + len + 6);
            if (len > 0) tape.push_f64(b.cdata(), len);
            double meta[6] = {
                static_cast<double>(dp[0]), static_cast<double>(dp[1]),
                static_cast<double>(dp[2]), static_cast<double>(dp[3]),
                static_cast<double>(rank),  static_cast<double>(len),
            };
            tape.push_f64(meta, 6);
            continue;
          }
          const int64_t len = L(x);
          if (len == 1 && tape.f64_top < tape.f64_cap) [[likely]]
            tape.f64[tape.f64_top++] = V(x)[0];
          else if (len > 0)
            tape.push_f64(V(x), len);
        }
        return 0;
      case OpKind::TapePopF64:
      case OpKind::TapeReadF64: {
        int64_t& pos =
            op.kind == OpKind::TapeReadF64 ? tape.f64_cursor : tape.f64_top;
        auto checked_tape_i32 = [](double raw, const char* what) -> int32_t {
          if (!std::isfinite(raw) || raw != std::trunc(raw) ||
              raw < static_cast<double>(INT32_MIN) ||
              raw > static_cast<double>(INT32_MAX))
            throw std::logic_error(std::string("StanLIR: corrupt tape ") +
                                   what);
          return static_cast<int32_t>(raw);
        };
        auto checked_tape_i64 = [](double raw, int64_t max_v,
                                   const char* what) -> int64_t {
          if (!std::isfinite(raw) || raw != std::trunc(raw) || raw < 0.0 ||
              raw > static_cast<double>(max_v))
            throw std::logic_error(std::string("StanLIR: corrupt tape ") +
                                   what);
          return static_cast<int64_t>(raw);
        };
        int64_t scan = pos;
        for (int k = op.n_out - 1; k >= 0; --k) {
          const ValueId y = out(op, k);
          if (m_.type(y).is_dyn()) {
            if (scan < 6) [[unlikely]]
              throw std::logic_error("StanLIR: kDyn f64 tape underflow (meta)");
            scan -= 6;
            const int32_t dims[4] = {
                checked_tape_i32(tape.f64[scan + 0], "dim0"),
                checked_tape_i32(tape.f64[scan + 1], "dim1"),
                checked_tape_i32(tape.f64[scan + 2], "dim2"),
                checked_tape_i32(tape.f64[scan + 3], "dim3"),
            };
            const int32_t rank_i = checked_tape_i32(tape.f64[scan + 4], "rank");
            if (rank_i < 1 || rank_i > 4 ||
                static_cast<uint32_t>(rank_i) != m_.type(y).rank)
              throw std::logic_error("StanLIR: kDyn f64 tape rank mismatch");
            const uint32_t rank = static_cast<uint32_t>(rank_i);
            const int64_t len =
                checked_tape_i64(tape.f64[scan + 5], scan, "len");
            if (checked_dyn_product(rank, dims) != len)
              throw std::logic_error(
                  "StanLIR: kDyn f64 tape product/len mismatch");
            scan -= len;
          } else {
            const int64_t len = L(y);
            if (len > 0 && scan < len) [[unlikely]]
              throw std::logic_error("StanLIR: f64 tape underflow");
            if (len > 0) scan -= len;
          }
        }
        // All metadata and lengths validated; pre-size dynamic home buffers
        // before committing cursor update.
        int64_t cur = pos;
        struct DynTarget {
          ValueId y;
          double* dst;
          int64_t src_off;
          int64_t len;
          uint32_t rank;
          int32_t dims[4];
        };
        std::vector<DynTarget> dyn_targets;
        for (int k = op.n_out - 1; k >= 0; --k) {
          const ValueId y = out(op, k);
          if (m_.type(y).is_dyn()) {
            cur -= 6;
            DynTarget dt;
            dt.y = y;
            for (int d = 0; d < 4; ++d)
              dt.dims[d] = static_cast<int32_t>(tape.f64[cur + d]);
            dt.rank = static_cast<uint32_t>(tape.f64[cur + 4]);
            dt.len = static_cast<int64_t>(tape.f64[cur + 5]);
            cur -= dt.len;
            dt.src_off = cur;
            const HomeId h = primal_home(y);
            dt.dst = dyn_pool().resize(h.id, dt.len);
            dyn_targets.push_back(dt);
          } else {
            const int64_t len = L(y);
            if (len > 0) cur -= len;
          }
        }
        // Commit writes & cursor atomically (no throwing ops below).
        cur = pos;
        size_t di = 0;
        for (int k = op.n_out - 1; k >= 0; --k) {
          const ValueId y = out(op, k);
          if (m_.type(y).is_dyn()) {
            const DynTarget& dt = dyn_targets[di++];
            if (dt.len > 0)
              std::memcpy(dt.dst, tape.f64 + dt.src_off,
                          static_cast<size_t>(dt.len) * sizeof(double));
            store_dyn_buf(
                V(y), DynBuf::owned(dt.dst, primal_home(y), dt.rank, dt.dims));
            cur = dt.src_off;
            continue;
          }
          const int64_t len = L(y);
          if (len <= 0) continue;
          cur -= len;
          if (len == 1)
            V(y)[0] = tape.f64[cur];
          else
            std::memcpy(V(y), tape.f64 + cur, (size_t)len * sizeof(double));
        }
        pos = cur;
        return 0;
      }
      case OpKind::TapePushBit:
        tape.push_bit(V(in(op, 0))[0] != 0.0);
        return 0;
      case OpKind::TapePushTrip:
        tape.push_trip((int64_t)V(in(op, 0))[0]);
        return 0;
      case OpKind::TapePopBit:
      case OpKind::TapeReadBit:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadTrip: {
        const bool is_bit =
            op.kind == OpKind::TapePopBit || op.kind == OpKind::TapeReadBit;
        const bool is_read =
            op.kind == OpKind::TapeReadBit || op.kind == OpKind::TapeReadTrip;
        int64_t& pos = is_bit ? (is_read ? tape.bit_cursor : tape.bit_top)
                              : (is_read ? tape.trip_cursor : tape.trip_top);
        if (pos < 1) [[unlikely]]
          throw std::logic_error(is_bit ? "StanLIR: bit tape underflow"
                                        : "StanLIR: trip tape underflow");
        --pos;
        V(out(op))
        [0] = is_bit ? (tape.bit_at(pos) ? 1.0 : 0.0) : (double)tape.trips[pos];
        return 0;
      }
      default:
        break;
    }
    throw std::logic_error("StanLIR: bad tape op");
  }

  double elem_at(const Op& op, int first, ValueId base,
                 const double* ptr) const {
    const Type& t = m_.type(base);
    if (op.n_in == first + 1 && (t.rank == 1 || L(in(op, first)) == 1))
      return ptr[vm_checked_index(V(in(op, first))[0], L(base))];
    if (op.n_in == first + 2 && t.rank == 2) {
      const int64_t d0 = t.dims[0], d1 = t.dims[1];
      return ptr[vm_checked_index(V(in(op, first))[0], d0) +
                 vm_checked_index(V(in(op, first + 1))[0], d1) * d0];
    }
    return ptr[flat_index(op, first, op.n_in - first, t)];
  }
  static void zero_small(double* p, int64_t n) {
    if (n <= 16) {
      for (int64_t k = 0; k < n; ++k) p[k] = 0.0;
    } else {
      std::memset(p, 0, (size_t)n * sizeof(double));
    }
  }
  static void copy_small_or_mem(double* dst, const double* src, int64_t len) {
    if (len == 1)
      dst[0] = src[0];
    else if (len > 1)
      std::memcpy(dst, src, (size_t)len * sizeof(double));
  }

  int32_t exec_adj_zero(const Op& op) {
    if (op.law & kAdjZeroPrefix) {
      if (!f_.skip_adj_zero_prefix && op.aux > 0) zero_small(f_.adj, op.aux);
      return 0;
    }
    const ValueId v = in(op, 0);
    if (m_.type(v).is_dyn()) {
      if (op.n_in != 1 || (op.law & (kAdjZeroRange | kInsertRun)) != 0)
        throw std::logic_error(
            "StanLIR: partial/indexed/range AdjZero is unsupported on kDyn");
      store_dyn_buf(C(v), DynBuf::empty(m_.type(v).rank));
      return 0;
    }
    double* c = C(v);
    if (op.n_in == 1) {
      zero_small(c, L(v));
    } else if (op.law & kAdjZeroRange) {
      const CheckedRange r =
          checked_range(V(in(op, 1))[0], V(in(op, 2))[0], L(v));
      if (r.len > 0) std::fill(c + r.begin, c + r.begin + r.len, 0.0);
    } else if (op.law & kInsertRun) {
      const int64_t size = L(v), n = (int64_t)op.aux;
      const int64_t start = run_start(V(in(op, 1))[0], n, size);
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

  int32_t exec_op(OpId oi, const Op& op) {
    if (is_dyn_op(op.kind)) count_dyn_op_exec();
    TapeArena& tape = f_.tape;
    switch (op.kind) {
      case OpKind::Const:
        if (!filled_const(oi))
          copy_small_or_mem(V(out(op)), pool_ + op.aux, L(out(op)));
        return 0;
      case OpKind::Arg: {
        if (filled_arg(oi)) return 0;
        const ValueId y = out(op);
        const int64_t len = L(y);
        if (len > 0) {
          if (!f_.data) throw std::logic_error("StanLIR: no data bound");
          std::memcpy(V(y), f_.data + op.aux, (size_t)len * sizeof(double));
        }
        return 0;
      }
      case OpKind::Unary:
        return exec_unary_op(op);
      case OpKind::Binary:
        return exec_binary_op(op);
      case OpKind::Ternary:
        return exec_ternary_op(op);
      case OpKind::Cmp: {
        const ValueId a = in(op, 0), b = in(op, 1), y = out(op);
        const int64_t len = L(y);
        const CmpOp cop = (CmpOp)op.sub;
        const double *av = V(a), *bv = V(b);
        double* const yv = V(y);
        const int64_t sa = L(a) == 1 ? 0 : 1, sb = L(b) == 1 ? 0 : 1;
        for (int64_t n = 0; n < len; ++n)
          yv[n] = cmp_value(cop, av[n * sa], bv[n * sb]) ? 1.0 : 0.0;
        return 0;
      }
      case OpKind::Select: {
        const ValueId c = in(op, 0), a = in(op, 1), b = in(op, 2), y = out(op);
        const int64_t len = L(y);
        const double *cv = V(c), *av = V(a), *bv = V(b);
        double* const yv = V(y);
        const int64_t sc = L(c) == 1 ? 0 : 1, sa = L(a) == 1 ? 0 : 1,
                      sb = L(b) == 1 ? 0 : 1;
        for (int64_t n = 0; n < len; ++n)
          yv[n] = cv[n * sc] != 0.0 ? av[n * sa] : bv[n * sb];
        return 0;
      }
      case OpKind::Cast:
        return exec_cast_op(op);
      case OpKind::Extract: {
        const ValueId x = in(op, 0);
        V(out(op))[0] = elem_at(op, 1, x, V(x));
        return 0;
      }
      case OpKind::Insert: {
        const ValueId x = in(op, 0), v = in(op, op.n_in - 1), y = out(op);
        const Type& t = m_.type(x);
        if (!(op.law & (kInsertRun | kInsertSaveOld)) && op.n_in == 3 &&
            t.rank == 1 && m_.type(in(op, 1)).rank == 0 && V(y) == V(x)) {
          V(x)[vm_checked_index(V(in(op, 1))[0], t.dims[0])] = V(v)[0];
        } else {
          exec_insert(op);
        }
        return 0;
      }
      case OpKind::Gather: {
        const ValueId x = in(op, 0), idx = in(op, 1), y = out(op);
        const int64_t size = L(x), len = L(y);
        if (op.law & kGatherRun) {
          const int64_t start = vm_checked_index(V(idx)[0], size);
          if (len > size - start) checked_index((double)size, size);
          std::memcpy(V(y), V(x) + start, (size_t)len * sizeof(double));
        } else {
          double* const yv = V(y);
          const double *xv = V(x), *iv = V(idx);
          for (int64_t n = 0; n < len; ++n)
            yv[n] = xv[vm_checked_index(iv[n], size)];
        }
        return 0;
      }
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
      case OpKind::Broadcast: {
        const ValueId x = in(op, 0), y = out(op);
        std::fill_n(V(y), L(y), V(x)[0]);
        return 0;
      }
      case OpKind::Reshape: {
        const ValueId x = in(op, 0), y = out(op);
        const int64_t len = L(y);
        if (L(x) != len) throw std::logic_error("StanLIR: copy size mismatch");
        if (V(x) != V(y)) copy_small_or_mem(V(y), V(x), len);
        return 0;
      }
      case OpKind::Concat: {
        double* yv = V(out(op));
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId x = in(op, k);
          const int64_t lx = L(x);
          std::memcpy(yv, V(x), (size_t)lx * sizeof(double));
          yv += lx;
        }
        return 0;
      }
      case OpKind::Copy: {
        const ValueId x = in(op, 0), y = out(op);
        const Type& xt = m_.type(x);
        const Type& yt = m_.type(y);
        if (xt.is_dyn() || yt.is_dyn()) {
          if (!xt.is_dyn() || !yt.is_dyn() || xt.elem != yt.elem ||
              xt.rank != yt.rank)
            throw std::logic_error(
                "StanLIR: dynamic Copy requires matching dynamic operands");
          const DynBuf sb = load_dyn_buf(K(x));
          if (sb.rank() >= 1 && sb.rank() <= 4) {
            if (sb.rank() != yt.rank)
              throw std::invalid_argument(
                  "StanLIR: dynamic Copy runtime rank mismatch");
            for (uint32_t d = 0; d < yt.rank; ++d) {
              if (yt.dims[d] != kDyn && sb.dim(d) != yt.dims[d])
                throw std::invalid_argument(
                    "StanLIR: dynamic Copy fixed dimension mismatch");
            }
          }
          assign_values(&x, &y, 1, false);
          return 0;
        }
        throw std::logic_error(std::string("StanLIR: non-Core op ") +
                               op_kind_name(op.kind) + " must be lowered");
      }
      case OpKind::CustomVjp:
      case OpKind::Reduce:
        throw std::logic_error(std::string("StanLIR: non-Core op ") +
                               op_kind_name(op.kind) + " must be lowered");
      case OpKind::CallKernel:
      case OpKind::Rng:
        return exec_kernel_op(op);
      case OpKind::CallUdf:
        return exec_call_udf_trampoline(m_, fn_idx_, f_, oi);
      case OpKind::For:
        return exec_for(oi, op);
      case OpKind::While:
        return exec_while(op);
      case OpKind::If:
        return exec_if(op);
      case OpKind::Yield:
        return 0;
      case OpKind::TargetAdd: {
        const ValueId x = in(op, 0);
        const double* const xv = V(x);
        const int64_t len = L(x);
        const bool comp = (op.flags & kCompensated) != 0;
        if (chunk_cap_ && len == 1) {
          for (auto& s : chunk_cap_->target_sites) {
            if (s.op_idx == oi.v) {
              s.vals[(size_t)chunk_cap_->lane] = xv[0];
              s.any = true;
              return 0;
            }
          }
        }
        if (comp)
          for (int64_t n = 0; n < len; ++n) fold_add(f_.lp, xv[n], f_.lp_comp);
        else
          for (int64_t n = 0; n < len; ++n) f_.lp += xv[n];
        return 0;
      }
      case OpKind::Reject:
        run_message(m_, 1, op.aux, message(op), f_.print_sink);
        return 1;
      case OpKind::FatalError:
        run_message(m_, 2, op.aux, message(op), f_.print_sink);
        return 1;
      case OpKind::Print:
        run_message(m_, 0, op.aux, message(op), f_.print_sink);
        return 0;
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapeReadF64:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapeReadBit:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadTrip:
        return exec_tape_op(op, tape);
      case OpKind::AdjAccum:
        exec_adj_accum_fast(op);
        return 0;
      case OpKind::AdjZero:
        return exec_adj_zero(op);
      case OpKind::AdjRead: {
        const ValueId v = in(op, 0), y = out(op);
        if (m_.type(v).is_dyn()) {
          if (op.n_in != 1 || !m_.type(y).is_dyn() ||
              m_.type(y).rank != m_.type(v).rank)
            throw std::logic_error(
                "StanLIR: dynamic AdjRead requires matching dynamic result");
          // Deep-snapshot adjoint payload into y's own HomeId buffer so a
          // subsequent AdjZero on v cannot clobber this snapshot!
          const DynBuf sb = load_dyn_buf(C(v));
          if (sb.is_empty() && !sb.home().valid()) {
            store_dyn_buf(V(y), DynBuf::empty(m_.type(v).rank));
            return 0;
          }
          const HomeId h = primal_home(y);
          const int64_t slen = sb.len();
          double* p = dyn_pool().resize(h.id, slen);
          if (slen > 0)
            std::memcpy(p, sb.cdata(), (size_t)slen * sizeof(double));
          store_dyn_buf(V(y), DynBuf::owned(p, h, sb.rank(), sb.dims_ptr()));
          return 0;
        }
        const double* c = C(v);
        if (op.n_in == 1)
          copy_small_or_mem(V(y), c, L(y));
        else
          V(y)[0] = elem_at(op, 1, v, c);
        return 0;
      }
      case OpKind::DynAlloc: {
        const uint32_t rank = op.law;
        int32_t dims[4] = {1, 1, 1, 1};
        for (uint32_t k = 0; k < rank; ++k) {
          const int64_t d = checked_i32_scalar(V(in(op, (int)k))[0]);
          if (d < 0)
            throw std::domain_error("StanLIR: DynAlloc negative dimension");
          dims[k] = static_cast<int32_t>(d);
        }
        const int64_t n = checked_dyn_product(rank, dims);
        const ValueId y = out(op, 0);
        const auto init = static_cast<DynInitKind>(op.aux);
        const HomeId h = primal_home(y);
        double* p = init == DynInitKind::Zero ? dyn_pool().resize_zero(h.id, n)
                                              : dyn_pool().resize(h.id, n);
        if (n > 0 && p) {
          if (init == DynInitKind::ScalarFill) {
            const double fill = V(in(op, (int)rank))[0];
            std::fill_n(p, static_cast<size_t>(n), fill);
          } else if (init == DynInitKind::SentinelNaN) {
            std::fill_n(p, static_cast<size_t>(n),
                        std::numeric_limits<double>::quiet_NaN());
          } else if (init == DynInitKind::SentinelIntMin) {
            std::fill_n(
                p, static_cast<size_t>(n),
                static_cast<double>(std::numeric_limits<int32_t>::min()));
          }
        }
        store_dyn_buf(V(y), DynBuf::owned(p, h, rank, dims));
        return 0;
      }
      case OpKind::DynView: {
        // Conservative Phase 1 view: copies into its own HomeId buffer so a
        // live view can never be mutated underneath by base writes.
        const ValueId base_v = in(op, 0), y = out(op, 0);
        const double* bv = m_.type(base_v).is_dyn()
                               ? load_dyn_buf(K(base_v)).cdata()
                               : K(base_v);
        const int64_t blen = m_.type(base_v).is_dyn()
                                 ? load_dyn_buf(K(base_v)).len()
                                 : L(base_v);
        const int64_t lo0 = checked_i32_scalar(V(in(op, 1))[0]);
        const int64_t len0 = checked_i32_scalar(V(in(op, 2))[0]);
        if (lo0 < 0 || len0 < 0 || lo0 > blen || len0 > blen - lo0)
          throw std::out_of_range("StanLIR: DynView range out of bounds");
        int32_t dims[4] = {1, 1, 1, 1};
        uint32_t rank = 1;
        if (op.n_in >= 5) {
          rank = static_cast<uint32_t>(op.n_in - 3);
          if (rank > 4)
            throw std::invalid_argument("StanLIR: DynView rank out of range");
          for (uint32_t k = 0; k < rank; ++k) {
            const int64_t dk = checked_i32_scalar(V(in(op, 3 + (int)k))[0]);
            if (dk < 0)
              throw std::invalid_argument("StanLIR: DynView negative dim");
            dims[k] = static_cast<int32_t>(dk);
          }
          if (checked_dyn_product(rank, dims) != len0)
            throw std::invalid_argument("StanLIR: DynView dims mismatch");
        } else {
          dims[0] = static_cast<int32_t>(len0);
        }
        if (len0 == 0) {
          store_dyn_buf(V(y), DynBuf::empty(rank, dims));
          return 0;
        }
        const HomeId h = primal_home(y);
        double* p = dyn_pool().resize(h.id, len0);
        std::memcpy(p, bv + lo0, checked_dyn_bytes(len0));
        store_dyn_buf(V(y), DynBuf::owned(p, h, rank, dims));
        return 0;
      }
      case OpKind::DynDim: {
        const ValueId base_v = in(op, 0), y = out(op, 0);
        if (m_.type(base_v).is_dyn()) {
          V(y)[0] = static_cast<double>(load_dyn_buf(K(base_v)).dim(op.aux));
        } else {
          V(y)[0] = static_cast<double>(m_.type(base_v).dims[op.aux]);
        }
        return 0;
      }
      case OpKind::DynLoad: {
        const DynBuf b = load_dyn_buf(K(in(op, 0)));
        const int64_t idx0 = dyn_linear_index0(
            b, op, 1, op.n_in - 1, m_.type(in(op, 0)).has(kMatrixLeaf));
        V(out(op, 0))[0] = b.cdata()[idx0];
        return 0;
      }
      case OpKind::DynStore: {
        const DynBuf src = load_dyn_buf(K(in(op, 0)));
        const int64_t idx0 = dyn_linear_index0(
            src, op, 1, op.n_in - 2, m_.type(in(op, 0)).has(kMatrixLeaf));
        const double new_val = V(in(op, op.n_in - 1))[0];
        const ValueId y = out(op, 0);
        if (op.law & kDynStoreInPlace) {
          if (fn_.multi_sweep)
            throw std::logic_error(
                "StanLIR: kDynStoreInPlace is illegal in multi_sweep");
          if (!src.home().valid())
            throw std::logic_error(
                "StanLIR: kDynStoreInPlace requires owned DynBuf");
          if (op.law & kDynStoreSaveOld) {
            const double old_val = src.cdata()[idx0];
            if (tape.f64_top < tape.f64_cap) [[likely]]
              tape.f64[tape.f64_top++] = old_val;
            else
              tape.push_f64(&old_val, 1);
          }
          src.data()[idx0] = new_val;
          store_dyn_buf(V(y), src);
        } else {
          const int64_t n = src.len();
          const HomeId h = primal_home(y);
          double* p = dyn_pool().resize(h.id, n);
          if (n > 0 && p != src.cdata())
            std::memcpy(p, src.cdata(), (size_t)n * sizeof(double));
          p[idx0] = new_val;
          store_dyn_buf(V(y), DynBuf::owned(p, h, src.rank(), src.dims_ptr()));
        }
        return 0;
      }
      case OpKind::DynGather: {
        const ValueId base_v = in(op, 0), idx_v = in(op, 1), y = out(op, 0);
        const double* bv = m_.type(base_v).is_dyn()
                               ? load_dyn_buf(K(base_v)).cdata()
                               : K(base_v);
        const int64_t blen = m_.type(base_v).is_dyn()
                                 ? load_dyn_buf(K(base_v)).len()
                                 : L(base_v);
        const double* iv =
            m_.type(idx_v).is_dyn() ? load_dyn_buf(K(idx_v)).cdata() : K(idx_v);
        const int64_t n_idx =
            m_.type(idx_v).is_dyn() ? load_dyn_buf(K(idx_v)).len() : L(idx_v);
        int32_t dims[4] = {static_cast<int32_t>(n_idx), 1, 1, 1};
        const HomeId h = primal_home(y);
        double* p = dyn_pool().resize(h.id, n_idx);
        for (int64_t k = 0; k < n_idx; ++k)
          p[k] = bv[checked_index(iv[k], blen)];
        store_dyn_buf(V(y), DynBuf::owned(p, h, 1, dims));
        return 0;
      }
      case OpKind::DynScatterAdd:
      case OpKind::DynScatterAssign: {
        const DynBuf bb = load_dyn_buf(K(in(op, 0)));
        const ValueId idx_v = in(op, 1), val_v = in(op, 2), y = out(op, 0);
        const double* iv =
            m_.type(idx_v).is_dyn() ? load_dyn_buf(K(idx_v)).cdata() : K(idx_v);
        const int64_t n_idx =
            m_.type(idx_v).is_dyn() ? load_dyn_buf(K(idx_v)).len() : L(idx_v);
        const double* vv =
            m_.type(val_v).is_dyn() ? load_dyn_buf(K(val_v)).cdata() : K(val_v);
        const int64_t lv =
            m_.type(val_v).is_dyn() ? load_dyn_buf(K(val_v)).len() : L(val_v);
        if (lv != 1 && lv != n_idx)
          throw std::invalid_argument(
              "StanLIR: DynScatter value length mismatch");
        const int64_t n = bb.len();
        const HomeId h = primal_home(y);
        double* p = dyn_pool().resize(h.id, n);
        // Overlap-safe snapshot if vals aliases destination buffer.
        std::vector<double> snap;
        const double* vsrc = vv;
        if (n_idx > 0 && vv >= p && vv < p + n) {
          snap.assign(vv, vv + lv);
          vsrc = snap.data();
        }
        if (n > 0 && p != bb.cdata())
          std::memcpy(p, bb.cdata(), (size_t)n * sizeof(double));
        const bool is_add = op.kind == OpKind::DynScatterAdd;
        for (int64_t k = 0; k < n_idx; ++k) {
          const int64_t slot = checked_index(iv[k], n);
          const double v = vsrc[lv == 1 ? 0 : k];
          if (is_add)
            p[slot] += v;
          else
            p[slot] = v;
        }
        store_dyn_buf(V(y), DynBuf::owned(p, h, bb.rank(), bb.dims_ptr()));
        return 0;
      }
      case OpKind::DynMaterialize: {
        const ValueId s = in(op, 0), d = out(op, 0);
        const Type& st = m_.type(s);
        int32_t dims[4] = {1, 1, 1, 1};
        for (int k = 0; k < st.rank; ++k) dims[k] = st.dims[(size_t)k];
        const int64_t n = st.size();
        const HomeId h = primal_home(d);
        double* p = dyn_pool().resize(h.id, n);
        if (n > 0) std::memcpy(p, K(s), (size_t)n * sizeof(double));
        store_dyn_buf(V(d), DynBuf::owned(p, h, st.rank, dims));
        return 0;
      }
      case OpKind::DynNarrowToStatic: {
        const DynBuf sb = load_dyn_buf(K(in(op, 0)));
        const ValueId d = out(op, 0);
        const Type& dt = m_.type(d);
        if (sb.rank() != dt.rank)
          throw std::invalid_argument(
              "StanLIR: DynNarrowToStatic rank mismatch");
        for (uint32_t k = 0; k < dt.rank; ++k) {
          if (sb.dim(k) != dt.dims[k])
            throw std::invalid_argument(
                "StanLIR: DynNarrowToStatic shape mismatch");
        }
        const int64_t dlen = L(d);
        if (dlen > 0)
          std::memcpy(V(d), sb.cdata(), (size_t)dlen * sizeof(double));
        return 0;
      }
      case OpKind::CheckIndex: {
        const ValueId x = in(op, 0);
        const double raw = V(x)[0];
        const int64_t size = (int64_t)op.aux;
        if (!(raw >= 1.0 && raw <= (double)size)) [[unlikely]]
          check_index_fail(m_, raw, size, op.sub);
        if (op.n_out > 0) {
          const ValueId y = out(op, 0);
          if (V(y) != V(x)) V(y)[0] = raw;
        }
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
      case OpKind::Count_:
        break;
    }
    throw std::logic_error("StanLIR: bad op kind");
  }
};

int32_t vm_replay_for_body(const Module& m, uint32_t fn_idx, const Region& body,
                           IrFrame& f, Skips skips, VmScratch& sc,
                           BlockPlanCache* block_cache, ValueId iv_val,
                           int64_t lo, int64_t start, int64_t count) {
  DirectEval eval(m, fn_idx, f, skips, sc, block_cache);
  double* const iv_ptr = f.vals + m.val_offset[iv_val.v];
  for (int64_t t = start; t < start + count; ++t) {
    *iv_ptr = (double)(lo + t);
    OpId y;
    if (eval.exec_region(body, y) != 0) return 1;
  }
  return 0;
}

// Preserves 64-lane canonical chunk-reduction semantics when a valid
// kForChunkReduce loop fails runtime contig_checks (e.g., an Extract inside an
// active If guard on an array shorter than the loop trip count).
int32_t vm_run_chunk_reduce_scalar(const Module& m, uint32_t fn_idx, IrFrame& f,
                                   Skips skips, VmScratch& sc,
                                   BlockPlanCache* block_cache, const Op& op,
                                   const CachedBlockPlan& cp, int64_t lo,
                                   int64_t trip) {
  const Function& fn = m.functions[fn_idx];
  const Region& body = m.region(op, 0);
  const ValueId iv_val = body.args[0];
  double* const iv_ptr = f.vals + m.val_offset[iv_val.v];

  GuardedChunkCapture cap;
  struct IndexBackup {
    int64_t off = 0;
    int64_t len = 0;
    std::vector<double> saved;
  };
  std::vector<IndexBackup> idx_backups;
  const auto collect_ops = [&](const auto& self, uint32_t reg_id) -> void {
    for (OpId oi : m.regions[reg_id].ops) {
      const Op x = m.op(oi);
      if (x.kind == OpKind::TargetAdd) {
        cap.target_sites.push_back(
            {oi.v, (x.flags & kCompensated) != 0, false, {}});
      } else if (x.kind == OpKind::AdjAccum &&
                 (AdjMode)x.sub == AdjMode::Index && x.n_in == 3) {
        const ValueId d = m.in(x, 0);
        if (d.v < fn.val_to_adj_cell.size() &&
            fn.val_to_adj_cell[d.v] != kNone) {
          const int64_t off = fn.adj_cell_offset[fn.val_to_adj_cell[d.v]];
          const int64_t len = m.types[d.v].size();
          bool seen = false;
          for (const auto& b : idx_backups)
            if (b.off == off && b.len == len) seen = true;
          if (!seen && f.adj && off >= 0 && len > 0)
            idx_backups.push_back({off, len, std::vector<double>((size_t)len)});
        }
      } else if (x.kind == OpKind::If && x.n_out == 0 && x.n_regions == 2) {
        self(self, x.first_region);
        self(self, x.first_region + 1);
      }
    }
  };
  collect_ops(collect_ops, op.first_region);

  struct ShadowSlot {
    double* cell = nullptr;
    double* comp = nullptr;
    double saved_s = 0.0;
    double saved_e = 0.0;
    std::array<double, 64> vals{};
  };
  std::vector<ShadowSlot> shadows;
  bool shadows_distinct = true;
  for (const auto& sw : cp.plan.shadow_writes) {
    double* cell = f.adj + sw.adj_off;
    const uint32_t comp_c =
        sw.compensated ? find_comp_cell(fn, ValueId{sw.dst}) : kNone;
    double* comp =
        comp_c == kNone ? nullptr : f.adj + fn.adj_cell_offset[comp_c];
    for (const auto& existing : shadows)
      if (existing.cell == cell) shadows_distinct = false;
    shadows.push_back({cell, comp, *cell, comp ? *comp : 0.0, {}});
  }
  if (!shadows_distinct) {
    // Multiple ops accumulate into the same shadow cell; replay in exact
    // chunk-free scalar order rather than conflating per-op sites.
    return vm_replay_for_body(m, fn_idx, body, f, skips, sc, block_cache,
                              iv_val, lo, 0, trip);
  }

  DirectEval eval(m, fn_idx, f, skips, sc, block_cache, &cap);
  int64_t s = 0;
  auto for_each_idx = [&](auto&& fn) {
    for (auto& ib : idx_backups) fn(ib);
  };
  for (; s + 64 <= trip; s += 64) {
    const double saved_lp = f.lp, saved_lp_comp = f.lp_comp;
    for (auto& ts : cap.target_sites) {
      ts.any = false;
      ts.vals.fill(-0.0);
    }
    for (auto& sh : shadows) {
      sh.saved_s = *sh.cell;
      sh.saved_e = sh.comp ? *sh.comp : 0.0;
      sh.vals.fill(-0.0);
    }
    for_each_idx([&](IndexBackup& ib) {
      std::memcpy(ib.saved.data(), f.adj + ib.off,
                  (size_t)ib.len * sizeof(double));
    });
    const auto restore_lp_sh = [&]() {
      f.lp = saved_lp;
      f.lp_comp = saved_lp_comp;
      for (auto& sh : shadows) {
        *sh.cell = sh.saved_s;
        if (sh.comp) *sh.comp = sh.saved_e;
      }
    };
    const auto restore_idx = [&]() {
      for_each_idx([&](const IndexBackup& ib) {
        std::memcpy(f.adj + ib.off, ib.saved.data(),
                    (size_t)ib.len * sizeof(double));
      });
    };
    int64_t failed_at = -1;
    for (int64_t l = 0; l < 64; ++l) {
      for (auto& sh : shadows) {
        *sh.cell = -0.0;
        if (sh.comp) *sh.comp = 0.0;
      }
      cap.lane = l;
      *iv_ptr = (double)(lo + s + l);
      OpId y;
      int32_t rc = 0;
      try {
        rc = eval.exec_region(body, y);
      } catch (...) {
        f.exception = std::current_exception();
        rc = 1;
      }
      if (rc != 0) {
        failed_at = l;
        break;
      }
      for (auto& sh : shadows) sh.vals[(size_t)l] = *sh.cell;
    }
    if (failed_at >= 0) {
      restore_lp_sh();
      restore_idx();
      f.exception = nullptr;
      return vm_replay_for_body(m, fn_idx, body, f, skips, sc, block_cache,
                                iv_val, lo, s, failed_at + 1);
    }
    restore_lp_sh();
    double tent_lp = f.lp, tent_lp_comp = f.lp_comp;
    bool ok = true;
    for (const auto& ts : cap.target_sites)
      if (ts.any &&
          !(ok = try_combine_chunk(ts.compensated, tent_lp, tent_lp_comp,
                                   chunk_reduce_64_plain(ts.vals.data()))))
        break;
    std::vector<std::pair<double, double>> tent_sh(shadows.size());
    for (size_t k = 0; ok && k < shadows.size(); ++k) {
      const auto& sh = shadows[k];
      double ns = sh.saved_s, ne = sh.saved_e;
      ok = try_combine_chunk(sh.comp != nullptr, ns, ne,
                             chunk_reduce_64_plain(sh.vals.data()));
      tent_sh[k] = {ns, ne};
    }
    if (ok) {
      if (!cap.target_sites.empty()) {
        f.lp = tent_lp;
        f.lp_comp = tent_lp_comp;
      }
      for (size_t k = 0; k < shadows.size(); ++k) {
        *shadows[k].cell = tent_sh[k].first;
        if (shadows[k].comp) *shadows[k].comp = tent_sh[k].second;
      }
    } else {
      restore_idx();
      if (vm_replay_for_body(m, fn_idx, body, f, skips, sc, block_cache, iv_val,
                             lo, s, 64) != 0)
        return 1;
    }
  }
  if (s < trip) {
    if (vm_replay_for_body(m, fn_idx, body, f, skips, sc, block_cache, iv_val,
                           lo, s, trip - s) != 0)
      return 1;
  } else if (trip > 0) {
    *iv_ptr = (double)(lo + trip - 1);
  }
  return 0;
}

int32_t run_direct_function(const Module& m, uint32_t fn_idx, IrFrame& frame,
                            Skips skips, VmScratch& sc,
                            BlockPlanCache* block_plans = nullptr) noexcept {
  try {
    const double outer_comp = frame.lp_comp;
    frame.lp_comp = 0.0;
    DirectEval eval(m, fn_idx, frame, skips, sc, block_plans);
    OpId y;
    const int32_t rc = eval.exec_region(m.region(m.functions[fn_idx].body), y);
    if (rc == 0) frame.lp += frame.lp_comp;
    frame.lp_comp = rc == 0 ? outer_comp : 0.0;
    return rc;
  } catch (...) {
    frame.lp_comp = 0.0;
    frame.exception = std::current_exception();
    return 1;
  }
}

}  // namespace

static void init_activation_sites(const Module& m, UdfActivation& act);

namespace {

inline HomeId udf_primal_home(const Module& m, ValueId v) noexcept {
  uint32_t r = v.v;
  while (r < m.storage_of.size() && m.storage_of[r] != r) r = m.storage_of[r];
  return HomeId{r + 1};
}

inline HomeId udf_adj_home(const Module& m, uint32_t cell) noexcept {
  return HomeId{static_cast<uint32_t>(m.types.size()) + 1 + cell};
}

inline uint32_t udf_adj_cell_of(const Function& fn, ValueId v) noexcept {
  return v.v < fn.val_to_adj_cell.size() ? fn.val_to_adj_cell[v.v] : kNone;
}

inline void udf_copy_val(const Module& m, const IrFrame& src_f, ValueId src_v,
                         IrFrame& dst_f, ValueId dst_v) {
  const Type& st = m.type(src_v);
  const Type& dt = m.type(dst_v);
  if (dt.is_dyn() || st.is_dyn()) {
    if (!dt.is_dyn() || !st.is_dyn())
      throw std::logic_error("StanLIR: CallUdf dyn/static value mismatch");
    const DynBuf sb = load_dyn_buf(src_f.vals + m.val_offset[src_v.v]);
    double* dst_slot = dst_f.vals + m.val_offset[dst_v.v];
    if (sb.is_empty() && !sb.home().valid()) {
      if (sb.rank() >= 1 && sb.rank() <= 4)
        store_dyn_buf(dst_slot, DynBuf::empty(sb.rank(), sb.dims_ptr()));
      else
        store_dyn_buf(dst_slot, DynBuf::empty(dt.rank));
      return;
    }
    if (!dst_f.dyn_pool) throw std::logic_error("StanLIR: missing dyn_pool");
    const int64_t len = sb.len();
    const HomeId h = udf_primal_home(m, dst_v);
    double* p = dst_f.dyn_pool->resize(h.id, len);
    if (len > 0)
      std::memcpy(p, sb.cdata(), static_cast<size_t>(len) * sizeof(double));
    store_dyn_buf(dst_slot, DynBuf::owned(p, h, sb.rank(), sb.dims_ptr()));
    return;
  }
  const int64_t len = dt.storage_doubles();
  if (len == 1)
    dst_f.vals[m.val_offset[dst_v.v]] = src_f.vals[m.val_offset[src_v.v]];
  else if (len > 1)
    std::memcpy(dst_f.vals + m.val_offset[dst_v.v],
                src_f.vals + m.val_offset[src_v.v],
                static_cast<size_t>(len) * sizeof(double));
}

inline void udf_accum_adj(const Module& m, uint32_t src_fn_idx,
                          const IrFrame& src_f, ValueId src_v,
                          uint32_t dst_fn_idx, IrFrame& dst_f, ValueId dst_v) {
  const Function& sfn = m.functions[src_fn_idx];
  const Function& dfn = m.functions[dst_fn_idx];
  const uint32_t sc = udf_adj_cell_of(sfn, src_v);
  const uint32_t dc = udf_adj_cell_of(dfn, dst_v);
  if (sc == kNone || dc == kNone || !src_f.adj || !dst_f.adj) return;
  double* sslot = src_f.adj + sfn.adj_cell_offset[sc];
  double* dslot = dst_f.adj + dfn.adj_cell_offset[dc];
  const Type& dt = m.type(dst_v);
  if (dt.is_dyn()) {
    const DynBuf sb = load_dyn_buf(sslot);
    if (sb.is_empty()) return;
    if (!dst_f.dyn_pool) throw std::logic_error("StanLIR: missing dyn_pool");
    const int64_t need = checked_dyn_product(sb.rank(), sb.dims_ptr());
    if (need == 0) return;
    DynBuf db = load_dyn_buf(dslot);
    double* dp = nullptr;
    if (db.is_empty() && !db.home().valid()) {
      const HomeId h = udf_adj_home(m, dc);
      dp = dst_f.dyn_pool->resize_zero(h.id, need);
      db = DynBuf::owned(dp, h, sb.rank(), sb.dims_ptr());
      store_dyn_buf(dslot, db);
    } else {
      if (db.len() != need)
        throw std::invalid_argument(
            "StanLIR: CallUdf dynamic adjoint shape mismatch");
      dp = db.data();
    }
    const double* sp = sb.cdata();
    for (int64_t k = 0; k < need; ++k) dp[k] += sp[k];
    return;
  }
  const int64_t len = dt.storage_doubles();
  for (int64_t k = 0; k < len; ++k) dslot[k] += sslot[k];
}

inline void udf_charge(UdfActivationPool& pool, UdfActivation& act) {
  const size_t now = act.approx_bytes();
  if (now >= act.charged_bytes) {
    pool.live_bytes += (now - act.charged_bytes);
  } else {
    const size_t dec = act.charged_bytes - now;
    pool.live_bytes = pool.live_bytes > dec ? (pool.live_bytes - dec) : 0;
  }
  act.charged_bytes = now;
  if (pool.live_bytes > pool.byte_limit)
    throw std::runtime_error(
        "StanLIR: recursive UDF activation memory budget exceeded");
}

inline void udf_drop(UdfActivationPool& pool,
                     std::unique_ptr<UdfActivation> act) noexcept {
  if (!act) return;
  if (pool.live_bytes >= act->charged_bytes)
    pool.live_bytes -= act->charged_bytes;
  else
    pool.live_bytes = 0;
  act->charged_bytes = 0;
  act.reset();
}

inline void udf_recycle(UdfActivationPool& pool,
                        std::unique_ptr<UdfActivation> act) noexcept {
  if (!act) return;
  // Refresh charge without throwing so live_bytes reflects retained cache.
  const size_t now = act->approx_bytes();
  if (now >= act->charged_bytes) {
    pool.live_bytes += (now - act->charged_bytes);
  } else {
    const size_t dec = act->charged_bytes - now;
    pool.live_bytes = pool.live_bytes > dec ? (pool.live_bytes - dec) : 0;
  }
  act->charged_bytes = now;
  act->reset_for_reuse();
  if (pool.live_bytes > pool.byte_limit) {
    udf_drop(pool, std::move(act));
    return;
  }
  try {
    pool.free_list.push_back(std::move(act));
  } catch (...) {
    udf_drop(pool, std::move(act));
  }
}

inline std::unique_ptr<UdfActivation> udf_acquire(const Module& m,
                                                  UdfActivationPool& pool) {
  std::unique_ptr<UdfActivation> act;
  if (!pool.free_list.empty()) {
    act = std::move(pool.free_list.back());
    pool.free_list.pop_back();
    act->reset_for_reuse();
  } else {
    act = std::make_unique<UdfActivation>();
  }
  try {
    if (!act->sites_ready) {
      init_activation_sites(m, *act);
      act->sites_ready = true;
    }
    if (act->vals.size() < static_cast<size_t>(m.n_vals))
      act->vals.resize(static_cast<size_t>(m.n_vals), 0.0);
    udf_charge(pool, *act);
  } catch (...) {
    udf_drop(pool, std::move(act));
    throw;
  }
  return act;
}

}  // namespace

int32_t exec_call_udf_trampoline(const Module& m, uint32_t caller_fn,
                                 IrFrame& caller_frame, OpId call_op) {
  UdfActivationPool local_pool;
  UdfActivationPool& pool =
      caller_frame.udf_ctx
          ? *static_cast<UdfActivationPool*>(caller_frame.udf_ctx)
          : local_pool;
  const Op root_op = m.op(call_op);
  if (root_op.sub == static_cast<uint16_t>(CallUdfMode::ReadTarget)) {
    const ValueId out_v = m.out(root_op, 0);
    caller_frame.vals[m.val_offset[out_v.v]] = caller_frame.effective_lp();
    return 0;
  }
  if (root_op.sub == static_cast<uint16_t>(CallUdfMode::AccumLpAdj)) {
    const Function& cfn = m.functions[caller_fn];
    const uint32_t c = udf_adj_cell_of(cfn, m.in(root_op, 0));
    if (c != kNone && caller_frame.adj)
      caller_frame.lp_adj += caller_frame.adj[cfn.adj_cell_offset[c]];
    return 0;
  }
  const bool is_bwd =
      root_op.sub == static_cast<uint16_t>(CallUdfMode::Backward);

  struct RegFrame {
    enum Kind : uint8_t {
      Body = 0,
      IfBranch = 1,
      ForFwd = 2,
      ForRev = 3,
      WhileBefore = 4,
      WhileAfter = 5,
    };
    uint32_t region_id = 0;
    size_t pc = 0;
    Kind kind = Body;
    OpId parent_op{};
    int64_t loop_i = 0;
    int64_t loop_end = 0;
    size_t n_carried = 0;
    bool cond = false;
    bool push_trip = false;
  };

  struct StackEntry {
    std::unique_ptr<UdfActivation> owned;
    UdfActivation* act = nullptr;
    uint32_t exec_fn = kNone;
    OpId call_oi{};
    double entry_lp_adj = 0.0;
    std::vector<RegFrame> regs;
  };

  std::vector<StackEntry> act_stack;
  struct UnwindGuard {
    UdfActivationPool& pool;
    std::vector<StackEntry>& stack;
    bool committed = false;
    ~UnwindGuard() {
      if (committed) return;
      while (!stack.empty()) {
        if (stack.back().owned)
          udf_recycle(pool, std::move(stack.back().owned));
        stack.pop_back();
      }
      pool.reset_all();
    }
  } guard{pool, act_stack};

  size_t cont_bytes = 0;
  auto check_overhead_budget = [&]() {
    size_t extra =
        act_stack.capacity() * sizeof(StackEntry) +
        pool.retained.capacity() * sizeof(std::unique_ptr<UdfActivation>) +
        pool.free_list.capacity() * sizeof(std::unique_ptr<UdfActivation>) +
        cont_bytes;
    if (pool.live_bytes + extra > pool.byte_limit)
      throw std::runtime_error(
          "StanLIR: recursive UDF activation memory budget exceeded");
  };
  auto check_budget = [&](size_t next_depth) {
    if (pool.interrupt_check && pool.interrupt_check())
      throw std::runtime_error("StanLIR: recursive UDF execution interrupted");
    if (next_depth > pool.depth_limit)
      throw std::runtime_error("StanLIR: recursive UDF depth limit exceeded");
    check_overhead_budget();
  };

  auto push_forward = [&](uint32_t parent_fn, IrFrame& parent_f, OpId oi) {
    (void)parent_fn;
    const Op op = m.op(oi);
    if (op.aux >= m.functions.size())
      throw std::logic_error("StanLIR: CallUdf callee out of range");
    const Function& callee = m.functions[op.aux];
    if (!callee.callable_udf)
      throw std::logic_error("StanLIR: CallUdf callee not callable_udf");
    if (static_cast<size_t>(op.n_in) != callee.params.size() ||
        static_cast<size_t>(op.n_out) != callee.results.size())
      throw std::logic_error("StanLIR: CallUdf forward arity mismatch");
    check_budget(act_stack.size() + 1);
    std::unique_ptr<UdfActivation> owned = udf_acquire(m, pool);
    UdfActivation* act = owned.get();
    StackEntry e;
    e.owned = std::move(owned);
    e.act = act;
    e.exec_fn = op.aux;
    e.call_oi = oi;
    RegFrame rf;
    rf.region_id = callee.body.v;
    rf.kind = RegFrame::Body;
    try {
      e.regs.push_back(rf);
      act_stack.push_back(std::move(e));
    } catch (...) {
      udf_drop(pool, std::move(e.owned));
      throw;
    }
    act->fn_idx = op.aux;
    act->bwd_fn = callee.udf_bwd_fn;
    act->is_lp = (op.law & kCallUdfLp) != 0;
    act->compensated = (op.law & kCallUdfCompensated) != 0;
    act->bind_frame(m, parent_f);
    act->frame.lp_prefix = parent_f.effective_lp();
    act->frame.lp = 0.0;
    act->frame.lp_comp = 0.0;
    act->frame.skip_adj_zero_prefix = 0;
    for (int k = 0; k < op.n_in; ++k)
      udf_copy_val(m, parent_f, m.in(op, k), act->frame,
                   callee.params[static_cast<size_t>(k)]);
    udf_charge(pool, *act);
  };

  auto push_backward = [&](uint32_t parent_fn, IrFrame& parent_f, OpId oi) {
    const Op op = m.op(oi);
    if (op.aux >= m.functions.size())
      throw std::logic_error("StanLIR: CallUdf callee out of range");
    const Function& callee = m.functions[op.aux];
    if (!callee.callable_udf)
      throw std::logic_error("StanLIR: CallUdf callee not callable_udf");
    if (callee.udf_bwd_fn == kNone || callee.udf_bwd_fn >= m.functions.size())
      throw std::logic_error("StanLIR: CallUdf missing udf_bwd_fn");
    check_budget(act_stack.size() + 1);
    std::unique_ptr<UdfActivation> owned;
    UdfActivation* act = nullptr;
    if (caller_frame.multi_sweep) {
      if (pool.act_cursor == 0)
        throw std::logic_error("StanLIR: CallUdf activation cursor underflow");
      act = pool.retained[--pool.act_cursor].get();
      if (act->fn_idx != op.aux)
        throw std::logic_error(
            "StanLIR: CallUdf activation callee mismatch (multi_sweep)");
      act->rewind_for_sweep();
    } else {
      if (pool.retained.empty())
        throw std::logic_error(
            "StanLIR: CallUdf retained activation underflow");
      owned = std::move(pool.retained.back());
      pool.retained.pop_back();
      act = owned.get();
      if (act->fn_idx != op.aux) {
        udf_recycle(pool, std::move(owned));
        throw std::logic_error("StanLIR: CallUdf activation callee mismatch");
      }
      act->frame.tape.rewind_cursors();
      for (KernelStateStack& s : act->state_stacks) s.rewind_cursor();
    }
    const uint32_t bwd_fn = callee.udf_bwd_fn;
    const Function& bfn = m.functions[bwd_fn];
    StackEntry e;
    e.owned = std::move(owned);
    e.act = act;
    e.exec_fn = bwd_fn;
    e.call_oi = oi;
    e.entry_lp_adj = (op.law & kCallUdfLp) ? parent_f.lp_adj : 0.0;
    RegFrame rf;
    rf.region_id = bfn.body.v;
    rf.kind = RegFrame::Body;
    try {
      e.regs.push_back(rf);
      act_stack.push_back(std::move(e));
    } catch (...) {
      udf_drop(pool, std::move(e.owned));
      throw;
    }
    if (act->adj.size() < static_cast<size_t>(bfn.n_adj))
      act->adj.resize(static_cast<size_t>(bfn.n_adj), 0.0);
    if (!act->adj.empty())
      std::memset(act->adj.data(), 0,
                  static_cast<size_t>(bfn.n_adj) * sizeof(double));
    act->bind_frame(m, parent_f);
    act->frame.lp_adj = (op.law & kCallUdfLp) ? parent_f.lp_adj : 0.0;
    act->frame.skip_adj_zero_prefix = 1;
    const size_t n_res = callee.results.size();
    for (size_t k = 0; k < n_res; ++k)
      udf_accum_adj(m, parent_fn, parent_f, m.in(op, static_cast<int>(k)),
                    bwd_fn, act->frame, callee.results[k]);
    udf_charge(pool, *act);
  };

  try {
    VmScratch sc;
    if (is_bwd)
      push_backward(caller_fn, caller_frame, call_op);
    else
      push_forward(caller_fn, caller_frame, call_op);

    size_t dispatch_tick = 0;
    while (!act_stack.empty()) {
      if (pool.interrupt_check && pool.interrupt_check())
        throw std::runtime_error(
            "StanLIR: recursive UDF execution interrupted");
      if ((++dispatch_tick & 63u) == 0) {
        cont_bytes = 0;
        for (const StackEntry& se : act_stack)
          cont_bytes += se.regs.capacity() * sizeof(RegFrame);
        udf_charge(pool, *act_stack.back().act);
        check_overhead_budget();
      }
      const size_t top_idx = act_stack.size() - 1;
      UdfActivation* cur_act = act_stack[top_idx].act;
      const uint32_t cur_fn = act_stack[top_idx].exec_fn;
      if (act_stack[top_idx].regs.empty()) {
        // Complete activation and return to parent.
        StackEntry done = std::move(act_stack.back());
        act_stack.pop_back();
        const Op done_op = m.op(done.call_oi);
        uint32_t parent_fn =
            act_stack.empty() ? caller_fn : act_stack.back().exec_fn;
        IrFrame& parent_f =
            act_stack.empty() ? caller_frame : act_stack.back().act->frame;
        if (!is_bwd) {
          const Function& callee = m.functions[done_op.aux];
          if (done.act->is_lp) {
            const double delta = done.act->frame.lp + done.act->frame.lp_comp;
            if (done.act->compensated)
              fold_add(parent_f.lp, delta, parent_f.lp_comp);
            else
              parent_f.lp += delta;
          }
          for (int k = 0; k < done_op.n_out; ++k)
            udf_copy_val(m, done.act->frame,
                         callee.results[static_cast<size_t>(k)], parent_f,
                         m.out(done_op, k));
          try {
            udf_charge(pool, *done.act);
            pool.retained.push_back(std::move(done.owned));
            pool.act_cursor = pool.retained.size();
            check_overhead_budget();
          } catch (...) {
            udf_drop(pool, std::move(done.owned));
            throw;
          }
        } else {
          const Function& callee = m.functions[done_op.aux];
          const size_t n_res = callee.results.size();
          for (size_t k = 0; k < callee.params.size(); ++k)
            udf_accum_adj(m, done.exec_fn, done.act->frame, callee.params[k],
                          parent_fn, parent_f,
                          m.in(done_op, static_cast<int>(n_res + k)));
          if (done_op.law & kCallUdfLp)
            parent_f.lp_adj += (done.act->frame.lp_adj - done.entry_lp_adj);
          try {
            udf_charge(pool, *done.act);
          } catch (...) {
            if (done.owned) udf_drop(pool, std::move(done.owned));
            throw;
          }
          if (done.owned) udf_recycle(pool, std::move(done.owned));
        }
        continue;
      }

      RegFrame& rf = act_stack[top_idx].regs.back();
      const Region& reg = m.regions[rf.region_id];
      DirectEval eval(m, cur_fn, cur_act->frame, Skips{}, sc);

      auto finish_reg = [&](OpId yield_oi) {
        const RegFrame finished = act_stack[top_idx].regs.back();
        if (finished.kind == RegFrame::Body) {
          act_stack[top_idx].regs.pop_back();
          return;
        }
        const Op pop = m.op(finished.parent_op);
        if (finished.kind == RegFrame::IfBranch) {
          if (pop.n_out > 0)
            eval.exec_yield(yield_oi, 0, m.operands.data() + pop.first_out,
                            pop.n_out, false);
          if (pop.law & kIfPushBit) cur_act->frame.tape.push_bit(finished.cond);
          act_stack[top_idx].regs.pop_back();
          return;
        }
        if (finished.kind == RegFrame::ForRev) {
          int64_t next_t = finished.loop_i + 1;
          if (next_t < finished.loop_end) {
            act_stack[top_idx].regs.back().loop_i = next_t;
            act_stack[top_idx].regs.back().pc = 0;
          } else {
            act_stack[top_idx].regs.pop_back();
          }
          return;
        }
        if (finished.kind == RegFrame::ForFwd) {
          const Region& body = m.region(pop, 0);
          const ValueId* carried =
              finished.n_carried ? body.args.data() + 1 : nullptr;
          if (finished.n_carried > 0)
            eval.exec_yield(yield_oi, 0, carried, finished.n_carried, true);
          const int64_t next_i = finished.loop_i + 1;
          if (next_i < finished.loop_end) {
            cur_act->frame.vals[m.val_offset[body.args[0].v]] =
                static_cast<double>(next_i);
            act_stack[top_idx].regs.back().loop_i = next_i;
            act_stack[top_idx].regs.back().pc = 0;
          } else {
            if (finished.n_carried > 0)
              eval.assign_values(carried, m.operands.data() + pop.first_out,
                                 finished.n_carried, false);
            if (finished.push_trip) {
              const int64_t lo = static_cast<int64_t>(
                  cur_act->frame.vals[m.val_offset[m.in(pop, 0).v]]);
              cur_act->frame.tape.push_trip(finished.loop_end - lo);
            }
            act_stack[top_idx].regs.pop_back();
          }
          return;
        }
        if (finished.kind == RegFrame::WhileBefore) {
          if (!yield_oi.valid() || m.op(yield_oi).n_in < 1)
            throw std::logic_error("StanLIR: while condition");
          const Op& ybo = m.op(yield_oi);
          const Region& after = m.region(pop, 1);
          const ValueId cond_v = m.in(ybo, 0);
          if (cur_act->frame.vals[m.val_offset[cond_v.v]] == 0.0) {
            if (pop.n_out > 0)
              eval.exec_yield(yield_oi, 1, m.operands.data() + pop.first_out,
                              pop.n_out, false);
            if (finished.push_trip)
              cur_act->frame.tape.push_trip(finished.loop_i);
            act_stack[top_idx].regs.pop_back();
          } else {
            if (!after.args.empty())
              eval.exec_yield(yield_oi, 1, after.args.data(), after.args.size(),
                              false);
            RegFrame& mut = act_stack[top_idx].regs.back();
            mut.kind = RegFrame::WhileAfter;
            mut.region_id = pop.first_region + 1;
            mut.pc = 0;
          }
          return;
        }
        if (finished.kind == RegFrame::WhileAfter) {
          const Region& before = m.region(pop, 0);
          if (!before.args.empty())
            eval.exec_yield(yield_oi, 0, before.args.data(), before.args.size(),
                            true);
          RegFrame& mut = act_stack[top_idx].regs.back();
          mut.loop_i += 1;
          mut.kind = RegFrame::WhileBefore;
          mut.region_id = pop.first_region;
          mut.pc = 0;
          return;
        }
      };

      if (rf.pc >= reg.ops.size()) {
        finish_reg(OpId{});
        continue;
      }

      const OpId oi = reg.ops[rf.pc++];
      const Op op = m.op(oi);
      if (op.kind == OpKind::Yield) {
        finish_reg(oi);
        continue;
      }
      if (op.kind == OpKind::If) {
        const bool cond =
            cur_act->frame.vals[m.val_offset[m.in(op, 0).v]] != 0.0;
        RegFrame nr;
        nr.region_id = op.first_region + (cond ? 0u : 1u);
        nr.kind = RegFrame::IfBranch;
        nr.parent_op = oi;
        nr.cond = cond;
        act_stack[top_idx].regs.push_back(nr);
        continue;
      }
      if (op.kind == OpKind::For) {
        const Region& body = m.region(op, 0);
        if (op.law & kForReverse) {
          const int64_t trip = static_cast<int64_t>(
              cur_act->frame.vals[m.val_offset[m.in(op, 0).v]]);
          if (trip > 0) {
            RegFrame nr;
            nr.region_id = op.first_region;
            nr.kind = RegFrame::ForRev;
            nr.parent_op = oi;
            nr.loop_i = 0;
            nr.loop_end = trip;
            act_stack[top_idx].regs.push_back(nr);
          }
        } else {
          const int64_t lo = static_cast<int64_t>(
              cur_act->frame.vals[m.val_offset[m.in(op, 0).v]]);
          const int64_t hi = static_cast<int64_t>(
              cur_act->frame.vals[m.val_offset[m.in(op, 1).v]]);
          const int64_t trip = std::max<int64_t>(0, hi - lo + 1);
          const size_t n_carried = body.args.size() - 1;
          const ValueId* carried = n_carried ? body.args.data() + 1 : nullptr;
          const bool push_trip = (op.law & kLoopPushTrip) != 0;
          if (n_carried > 0)
            eval.assign_values(m.operands.data() + op.first_in + 2, carried,
                               n_carried, false);
          if (trip > 0) {
            cur_act->frame.vals[m.val_offset[body.args[0].v]] =
                static_cast<double>(lo);
            RegFrame nr;
            nr.region_id = op.first_region;
            nr.kind = RegFrame::ForFwd;
            nr.parent_op = oi;
            nr.loop_i = lo;
            nr.loop_end = lo + trip;
            nr.n_carried = n_carried;
            nr.push_trip = push_trip;
            act_stack[top_idx].regs.push_back(nr);
          } else {
            if (n_carried > 0)
              eval.assign_values(carried, m.operands.data() + op.first_out,
                                 n_carried, false);
            if (push_trip) cur_act->frame.tape.push_trip(0);
          }
        }
        continue;
      }
      if (op.kind == OpKind::While) {
        const Region& before = m.region(op, 0);
        if (!before.args.empty())
          eval.assign_values(m.operands.data() + op.first_in,
                             before.args.data(), before.args.size(), false);
        RegFrame nr;
        nr.region_id = op.first_region;
        nr.kind = RegFrame::WhileBefore;
        nr.parent_op = oi;
        nr.loop_i = 0;
        nr.push_trip = (op.law & kLoopPushTrip) != 0;
        act_stack[top_idx].regs.push_back(nr);
        continue;
      }
      if (op.kind == OpKind::CallUdf) {
        if (op.sub == static_cast<uint16_t>(CallUdfMode::ReadTarget)) {
          const ValueId out_v = m.out(op, 0);
          cur_act->frame.vals[m.val_offset[out_v.v]] =
              cur_act->frame.effective_lp();
          continue;
        }
        if (op.sub == static_cast<uint16_t>(CallUdfMode::AccumLpAdj)) {
          const Function& cfn = m.functions[cur_fn];
          const uint32_t c = udf_adj_cell_of(cfn, m.in(op, 0));
          if (c != kNone && cur_act->frame.adj)
            cur_act->frame.lp_adj += cur_act->frame.adj[cfn.adj_cell_offset[c]];
          continue;
        }
        const bool sub_bwd =
            op.sub == static_cast<uint16_t>(CallUdfMode::Backward);
        if (sub_bwd != is_bwd)
          throw std::logic_error(
              "StanLIR: mixed Forward/Backward CallUdf inside trampoline");
        if (sub_bwd)
          push_backward(cur_fn, cur_act->frame, oi);
        else
          push_forward(cur_fn, cur_act->frame, oi);
        continue;
      }
      if (eval.exec_op(oi, op) != 0) [[unlikely]] {
        caller_frame.exception = cur_act->frame.exception;
        return 1;
      }
      if (op.kind == OpKind::TapePushF64 || op.kind == OpKind::TapePushBit ||
          op.kind == OpKind::DynAlloc || op.kind == OpKind::DynStore ||
          op.kind == OpKind::DynMaterialize || op.kind == OpKind::DynView ||
          op.kind == OpKind::DynGather || op.kind == OpKind::DynScatterAdd ||
          op.kind == OpKind::DynScatterAssign ||
          op.kind == OpKind::CallKernel) {
        udf_charge(pool, *cur_act);
        check_overhead_budget();
      }
    }

    check_overhead_budget();
    guard.committed = true;
    return 0;
  } catch (...) {
    caller_frame.exception = std::current_exception();
    return 1;
  }
}

int32_t interpret(const Module& m, uint32_t fn_idx, IrFrame& frame) noexcept {
  BlockPlanCache block_plans;
  VmScratch sc;
  return run_direct_function(m, fn_idx, frame, Skips{}, sc, &block_plans);
}

int32_t interpret_op(const Module& m, uint32_t fn_idx, IrFrame& frame,
                     OpId oi) noexcept {
  try {
    VmScratch sc;
    DirectEval eval(m, fn_idx, frame, Skips{}, sc);
    return eval.exec_op(oi, m.op(oi));
  } catch (...) {
    frame.exception = std::current_exception();
    return 1;
  }
}

int32_t interpret_assign_values(const Module& m, uint32_t fn_idx,
                                IrFrame& frame, const ValueId* src,
                                const ValueId* dst, size_t n,
                                bool parallel) noexcept {
  try {
    VmScratch sc;
    DirectEval eval(m, fn_idx, frame, Skips{}, sc);
    eval.assign_values(src, dst, n, parallel);
    return 0;
  } catch (...) {
    frame.exception = std::current_exception();
    return 1;
  }
}

struct InterpRunner::VmCache {
  std::vector<BlockPlanCache> block_plans;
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

static void init_activation_sites(const Module& m, UdfActivation& act) {
  act.ctxs.resize(m.sites.size() + kernel_call_ops(m));
  act.states.resize(m.sites.size());
  act.state_ptrs.assign(m.sites.size(), nullptr);
  bool any_state_stack = false;
  for (size_t k = 0; k < m.sites.size(); ++k) {
    const KernelSite& s = m.sites[k];
    if (s.make_state) {
      act.states[k].reset(s.make_state(kernel_shape(s)));
      act.state_ptrs[k] = act.states[k].get();
      if (s.state_stack) any_state_stack = true;
    }
  }
  if (any_state_stack) act.state_stacks.resize(m.sites.size());
}

namespace {

bool dk_dot_shape(const DynKernelShape* ins, int n_in, uint8_t variant,
                  DynKernelShape* out) {
  if (variant == 1) {
    if (n_in != 1 || ins[0].len < 0) return false;
  } else {
    if (n_in != 2 || ins[0].len != ins[1].len || ins[0].len < 0) return false;
  }
  *out = DynKernelShape{0, {1, 1, 1, 1}, 1};
  return true;
}
bool dk_red1_shape(const DynKernelShape* ins, int n_in, uint8_t,
                   DynKernelShape* out) {
  if (n_in != 1 || ins[0].len < 0) return false;
  *out = DynKernelShape{0, {1, 1, 1, 1}, 1};
  return true;
}
bool dk_chol_shape(const DynKernelShape* ins, int n_in, uint8_t,
                   DynKernelShape* out) {
  if (n_in != 1 || ins[0].rank != 2 || ins[0].dims[0] != ins[0].dims[1] ||
      ins[0].dims[0] < 0)
    return false;
  *out = ins[0];
  return true;
}
bool dk_det_shape(const DynKernelShape* ins, int n_in, uint8_t,
                  DynKernelShape* out) {
  if (n_in != 1 || ins[0].rank != 2 || ins[0].dims[0] != ins[0].dims[1] ||
      ins[0].dims[0] < 0)
    return false;
  *out = DynKernelShape{0, {1, 1, 1, 1}, 1};
  return true;
}
bool dk_mvn_chol_shape(const DynKernelShape* ins, int n_in, uint8_t,
                       DynKernelShape* out) {
  if (n_in != 3 || ins[0].rank != 1 || ins[1].rank != 1 || ins[2].rank != 2)
    return false;
  const int32_t n = ins[0].dims[0];
  if (n < 0 || ins[1].dims[0] != n || ins[2].dims[0] != n ||
      ins[2].dims[1] != n)
    return false;
  *out = DynKernelShape{0, {1, 1, 1, 1}, 1};
  return true;
}
bool dk_tri_low_shape(const DynKernelShape* ins, int n_in, uint8_t,
                      DynKernelShape* out) {
  if (n_in != 2 || ins[0].rank != 2 || ins[0].dims[0] != ins[0].dims[1] ||
      ins[0].dims[0] < 0)
    return false;
  const int32_t n = ins[0].dims[0];
  if (ins[1].rank == 1) {
    if (ins[1].dims[0] != n) return false;
    *out = ins[1];
    return true;
  }
  if (ins[1].rank == 2 && ins[1].dims[0] == n) {
    *out = ins[1];
    return true;
  }
  return false;
}
bool dk_ordering_shape(const DynKernelShape* ins, int n_in, uint8_t variant,
                       DynKernelShape* out) {
  const auto kind = static_cast<BuiltinOrdering>(variant);
  switch (kind) {
    case BuiltinOrdering::SortAsc:
    case BuiltinOrdering::SortDesc:
    case BuiltinOrdering::IndicesAsc:
    case BuiltinOrdering::IndicesDesc:
      if (n_in != 1 || ins[0].rank != 1 || ins[0].len < 0) return false;
      *out = ins[0];
      return true;
    case BuiltinOrdering::Rank:
      if (n_in != 2 || ins[0].rank != 1 || ins[0].len < 0 || ins[1].rank != 0)
        return false;
      *out = DynKernelShape{0, {1, 1, 1, 1}, 1};
      return true;
    default:
      return false;
  }
}
bool dk_qf_shape(const DynKernelShape* ins, int n_in, uint8_t variant,
                 DynKernelShape* out) {
  if (n_in != 2 || ins[0].rank != 2 || ins[0].dims[0] != ins[0].dims[1] ||
      ins[0].dims[0] < 0)
    return false;
  const int32_t n = ins[0].dims[0];
  if (variant & 1u) {
    if (ins[1].len != n) return false;
    *out = DynKernelShape{0, {1, 1, 1, 1}, 1};
    return true;
  }
  if (ins[1].rank != 2 || ins[1].dims[0] != n) return false;
  const int32_t m = ins[1].dims[1];
  if (m < 0) return false;
  *out = DynKernelShape{2, {m, m, 1, 1}, static_cast<int64_t>(m) * m};
  return true;
}
int64_t dk_zero_scratch(const DynKernelShape*, int, uint8_t, bool) { return 0; }
int64_t dk_lse_scratch(const DynKernelShape* ins, int, uint8_t, bool) {
  return ins[0].len;
}
int64_t dk_mvn_scratch(const DynKernelShape* ins, int n_in, uint8_t, bool) {
  int64_t total = 0;
  for (int k = 0; k < n_in; ++k) total += ins[k].len;
  return total;
}
int64_t dk_no_idata(const DynKernelShape*, int, uint8_t, int32_t*, int64_t) {
  return 0;
}
int64_t dk_chol_idata(const DynKernelShape* ins, int, uint8_t, int32_t* dst,
                      int64_t cap) {
  if (cap < 1) throw std::logic_error("dyn_kernel_spec: idata overflow");
  dst[0] = ins[0].dims[0];
  return 1;
}
int64_t dk_mvn_idata(const DynKernelShape* ins, int, uint8_t, int32_t* dst,
                     int64_t cap) {
  if (cap < 4) throw std::logic_error("dyn_kernel_spec: idata overflow");
  dst[0] = ins[0].dims[0];
  dst[1] = 1;
  dst[2] = 1;
  dst[3] = 0;
  return 4;
}
int64_t dk_tri_low_idata(const DynKernelShape* ins, int, uint8_t, int32_t* dst,
                         int64_t cap) {
  if (cap < 2) throw std::logic_error("dyn_kernel_spec: idata overflow");
  dst[0] = ins[0].dims[0];
  dst[1] = ins[1].rank == 2 ? ins[1].dims[1] : 1;
  return 2;
}
int64_t dk_qf_idata(const DynKernelShape* ins, int, uint8_t variant,
                    int32_t* dst, int64_t cap) {
  if (cap < 2) throw std::logic_error("dyn_kernel_spec: idata overflow");
  dst[0] = ins[0].dims[0];
  dst[1] = (variant & 1u) ? 1 : ins[1].dims[1];
  return 2;
}

}  // namespace

const DynKernelSpec* dyn_kernel_spec(uint16_t opcode) noexcept {
  static const DynKernelSpec kSpecs[] = {
      {OP_DOT, dk_dot_shape, dk_zero_scratch, dk_no_idata, false},
      {OP_SUM_VEC, dk_red1_shape, dk_zero_scratch, dk_no_idata, false},
      {OP_PROD_VEC, dk_red1_shape, dk_zero_scratch, dk_no_idata, false},
      {OP_LOG_SUM_EXP, dk_red1_shape, dk_lse_scratch, dk_no_idata, true},
      {OP_MEAN, dk_red1_shape, dk_zero_scratch, dk_no_idata, false},
      {OP_SD, dk_red1_shape, dk_lse_scratch, dk_no_idata, true},
      {OP_VARIANCE, dk_red1_shape, dk_lse_scratch, dk_no_idata, true},
      {OP_CHOLESKY, dk_chol_shape, dk_zero_scratch, dk_chol_idata, false, false,
       0u, false, 1u, true},
      {OP_DETERMINANT, dk_det_shape, dk_zero_scratch, dk_chol_idata, false,
       false, 0u, false, 1u, false},
      {OP_NORM2, dk_red1_shape, dk_zero_scratch, dk_no_idata, false},
      {OP_MULTI_NORMAL_CHOL_LPDF, dk_mvn_chol_shape, dk_mvn_scratch,
       dk_mvn_idata, true, false, 0u, false, 4u, false},
      {OP_MDIVIDE_LEFT_TRI_LOW, dk_tri_low_shape, dk_zero_scratch,
       dk_tri_low_idata, false, false, 0u, false, 3u, true},
      {OP_QUAD_FORM, dk_qf_shape, dk_zero_scratch, dk_qf_idata, false, false,
       0u, false, 3u, true},
      {OP_QUAD_FORM_SYM, dk_qf_shape, dk_zero_scratch, dk_qf_idata, false,
       false, 0u, false, 3u, true},
      {OP_ORDERING, dk_ordering_shape, dk_zero_scratch, dk_no_idata, false,
       false, 3u, true, 0u, false},
  };
  for (const DynKernelSpec& s : kSpecs)
    if (s.opcode == opcode) return &s;
  return nullptr;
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
  frame.dyn_pool = &dyn_pool_;
}

void SiteStorage::reset_state_stacks() noexcept {
  if (state_stacks_.empty()) return;
  for (KernelStateStack& s : state_stacks_) s.reset();
}

void SiteStorage::rewind_state_stacks() noexcept {
  if (state_stacks_.empty()) return;
  for (KernelStateStack& s : state_stacks_) s.rewind_cursor();
}

UdfActivation::UdfActivation() noexcept = default;
UdfActivation::~UdfActivation() = default;

size_t UdfActivation::approx_bytes() const noexcept {
  size_t total = sizeof(UdfActivation);
  total += vals.capacity() * sizeof(double);
  total += adj.capacity() * sizeof(double);
  total += static_cast<size_t>(frame.tape.f64_cap) * sizeof(double);
  total += (static_cast<size_t>(frame.tape.bit_cap) + 7u) / 8u;
  total += static_cast<size_t>(frame.tape.trip_cap) * sizeof(int64_t);
  total += dyn_pool.bytes_allocated();
  total += ctxs.capacity() * sizeof(KernelCtx);
  total += states.capacity() * sizeof(std::unique_ptr<KernelState>);
  total += state_ptrs.capacity() * sizeof(KernelState*);
  total += state_stacks.capacity() * sizeof(KernelStateStack);
  for (const KernelStateStack& s : state_stacks)
    total += s.pool.capacity() * sizeof(std::unique_ptr<KernelState>);
  return total;
}

void UdfActivation::reset_for_reuse() noexcept {
  frame.tape.reset();
  for (KernelStateStack& s : state_stacks) s.reset();
  frame.lp = 0.0;
  frame.lp_comp = 0.0;
  frame.lp_prefix = 0.0;
  frame.lp_adj = 1.0;
  frame.exception = nullptr;
  frame.reverse_ready = false;
  fn_idx = kNone;
  bwd_fn = kNone;
  is_lp = false;
  compensated = false;
}

void UdfActivation::rewind_for_sweep() noexcept {
  frame.tape.rewind_cursors();
  for (KernelStateStack& s : state_stacks) s.rewind_cursor();
  frame.exception = nullptr;
}

void UdfActivationPool::reset_all() noexcept {
  for (auto& a : retained) {
    if (!a) continue;
    const size_t now = a->approx_bytes();
    if (now >= a->charged_bytes) {
      live_bytes += (now - a->charged_bytes);
    } else {
      const size_t dec = a->charged_bytes - now;
      live_bytes = live_bytes > dec ? (live_bytes - dec) : 0;
    }
    a->charged_bytes = now;
    a->reset_for_reuse();
    if (live_bytes > byte_limit) {
      live_bytes -= a->charged_bytes;
      a->charged_bytes = 0;
      a.reset();
      continue;
    }
    try {
      free_list.push_back(std::move(a));
    } catch (...) {
      if (live_bytes >= a->charged_bytes)
        live_bytes -= a->charged_bytes;
      else
        live_bytes = 0;
      a->charged_bytes = 0;
      a.reset();
    }
  }
  retained.clear();
  act_cursor = 0;
}

void UdfActivationPool::release_free_list() noexcept {
  for (auto& a : free_list) {
    if (!a) continue;
    if (live_bytes >= a->charged_bytes)
      live_bytes -= a->charged_bytes;
    else
      live_bytes = 0;
    a->charged_bytes = 0;
  }
  free_list.clear();
}

size_t UdfActivationPool::free_list_bytes() const noexcept {
  size_t total = 0;
  for (const auto& a : free_list)
    if (a) total += a->charged_bytes;
  return total;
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
      wa_has_dyn_(wa_fn != kNone && has_dyn_types(m, wa_fn)),
      sites_(m) {
  if (m.val_offset.size() != m.types.size())
    throw std::logic_error("StanLIR: call layout_values before running");
  if (m.n_vals < 0) throw std::length_error("StanLIR: negative n_vals");
  n_vals_ = static_cast<size_t>(m.n_vals);
  if (n_vals_ > 0) {
    void* raw = std::calloc(n_vals_, sizeof(double));
    if (!raw) throw std::bad_alloc();
    vals_.reset(static_cast<double*>(raw));
    poison_doubles(vals_.get(), n_vals_);
  }
  const auto values = [&](const std::vector<ValueId>& vs) {
    std::vector<CellAt> out;
    out.reserve(vs.size());
    for (ValueId v : vs)
      out.push_back({(int64_t)m.val_offset[v.v], m.type(v).storage_doubles()});
    return out;
  };
  if (ad.fwdbwd_fn != kNone || ad.bwd_fn != kNone) {
    const uint32_t adj_fn = ad.fwdbwd_fn != kNone ? ad.fwdbwd_fn : ad.bwd_fn;
    const uint32_t io_fn = ad.fwdbwd_fn != kNone ? ad.fwdbwd_fn : ad.fwd_fn;
    const Function& bwd = m.functions[adj_fn];
    adj_.assign((size_t)bwd.n_adj, 0.0);
    poison_doubles(adj_.data(), adj_.size());
    adj_zero_ = bwd.n_adj_entry >= 0 ? bwd.n_adj_entry : (int64_t)adj_.size();
    const auto cells = [&](const std::vector<ValueId>& vs) {
      std::vector<CellAt> out;
      for (ValueId v : vs) {
        const uint32_t c =
            v.v < bwd.val_to_adj_cell.size() ? bwd.val_to_adj_cell[v.v] : kNone;
        out.push_back({c == kNone ? -1 : (int64_t)bwd.adj_cell_offset[c],
                       m.type(v).storage_doubles()});
      }
      return out;
    };
    param_cells_ = cells(m.functions[io_fn].params);
    result_cells_ = cells(m.functions[io_fn].results);
    param_vals_ = values(m.functions[io_fn].params);
    result_vals_ = values(m.functions[io_fn].results);
    if (ad.fwdbwd_fn != kNone && adj_zero_ == 0) {
      int64_t prefix_count = 0, single_prefix = 0;
      auto scan = [&](auto&& self, RegionId r, bool check_top) -> bool {
        bool touched = false;
        for (OpId oi : m.region(r).ops) {
          const Op& op = m.op(oi);
          if (op.kind == OpKind::AdjZero && (op.law & kAdjZeroPrefix)) {
            ++prefix_count;
            if (check_top && !touched) single_prefix = (int64_t)op.aux;
            touched = true;
          } else if (op.kind == OpKind::AdjZero || op.kind == OpKind::AdjRead ||
                     op.kind == OpKind::AdjAccum ||
                     (op.kind == OpKind::CallKernel &&
                      op.sub != (uint16_t)KernelCall::Forward &&
                      op.sub != (uint16_t)KernelCall::ForwardSaveScratch)) {
            touched = true;
          }
          for (int k = 0; k < op.n_regions; ++k)
            if (self(self, op.region_id(k), false)) touched = true;
        }
        return touched;
      };
      scan(scan, m.functions[ad.fwdbwd_fn].body, true);
      if (prefix_count == 1 && single_prefix > 0 &&
          single_prefix <= (int64_t)adj_.size()) {
        std::vector<uint8_t> covered((size_t)single_prefix, 0);
        bool overlap = false;
        int64_t count = 0;
        for (const CellAt& p : param_cells_) {
          if (p.off < 0) continue;
          const int64_t end = std::min<int64_t>(p.off + p.len, single_prefix);
          for (int64_t j = p.off; j < end && !overlap; ++j) {
            overlap = covered[(size_t)j] != 0;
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
    plain_param_vals_ = values(m.functions[lp_fn_].params);
    plain_result_vals_ = values(m.functions[lp_fn_].results);
  }
  frame_.vals = vals_.get();
  frame_.n_vals = (int64_t)n_vals_;
  frame_.adj = adj_.data();
  frame_.n_adj = (int64_t)adj_.size();
  sites_.bind(m, frame_, eval_);
  frame_.udf_ctx = &udf_pool_;
  frame_.multi_sweep = ad.bwd_fn != kNone && m.functions[ad.bwd_fn].multi_sweep;
  std::vector<uint8_t> skip = fill_once_ops(m);
  auto for_each_live_skip = [&](auto&& fn) {
    for (uint32_t oi = 0; oi < (uint32_t)skip.size(); ++oi)
      if (skip[oi]) fn(oi, m.out(m.op(OpId{oi}), 0));
  };
  if (!skip.empty()) {
    prefill_ = std::make_shared<Prefill>();
    std::vector<uint8_t> filled(m.types.size(), 0);
    for_each_live_skip([&](uint32_t oi, ValueId y) {
      if (filled[y.v]) return;
      filled[y.v] = 1;
      const Op op = m.op(OpId{oi});
      const int64_t off = m.val_offset[y.v],
                    len = m.types[y.v].storage_doubles();
      if (skip[oi] == 1)
        std::memcpy(vals_.get() + off, m.pool.data() + op.aux,
                    (size_t)len * sizeof(double));
      else if ((size_t)op.aux + (size_t)len <= m.data_pool.size())
        prefill_->args.push_back({off, len, op.aux});
      else {
        // Outside the module's data: every duplicate op for y.v must copy.
        for (uint32_t oj = 0; oj < (uint32_t)skip.size(); ++oj)
          if (skip[oj] == 2 && m.out(m.op(OpId{oj}), 0).v == y.v) skip[oj] = 0;
      }
    });
    // Generated code reads values of two or more elements in place.
    for_each_live_skip([&](uint32_t oi, ValueId y) {
      if (m.types[y.v].is_dyn() || m.types[y.v].size() < 2) return;
      if (prefill_->source.empty()) prefill_->source.assign(m.types.size(), -1);
      prefill_->source[y.v] = (int32_t)oi;
    });
    prefill_->skip = std::move(skip);
    fill_args();
  }
#ifdef STANLI_HAVE_POISON_SCRATCH
  for (const CellAt& p : param_cells_) n_total_params_ += p.len;
  if (poison_scratch_enabled() && n_vals_ > 0) {
    if (!prefill_) {
      poison_vals_ranges_.emplace_back(0, static_cast<int64_t>(n_vals_));
    } else {
      std::vector<uint8_t> keep(n_vals_, 0);
      for (uint32_t oi = 0; oi < (uint32_t)prefill_->skip.size(); ++oi) {
        if (!prefill_->skip[oi]) continue;
        const ValueId y = m.out(m.op(OpId{oi}), 0);
        const size_t off = static_cast<size_t>(m.val_offset[y.v]);
        const size_t end =
            std::min(off + static_cast<size_t>(m.types[y.v].storage_doubles()),
                     keep.size());
        std::fill(keep.begin() + (ptrdiff_t)off, keep.begin() + (ptrdiff_t)end,
                  uint8_t{1});
      }
      for (size_t k = 0; k < keep.size();) {
        while (k < keep.size() && keep[k]) ++k;
        const size_t begin = k;
        while (k < keep.size() && !keep[k]) ++k;
        if (k > begin)
          poison_vals_ranges_.emplace_back((int64_t)begin, (int64_t)k);
      }
    }
  }
#endif
}

inline void rewind_frame_for_sweep(IrFrame& frame,
                                   SiteStorage& sites) noexcept {
  if (frame.multi_sweep) {
    frame.tape.rewind_cursors();
    sites.rewind_state_stacks();
    if (frame.udf_ctx)
      static_cast<UdfActivationPool*>(frame.udf_ctx)->rewind_cursor();
  } else {
    frame.reverse_ready = false;
  }
}

#ifdef STANLI_HAVE_POISON_SCRATCH
inline void poison_val_ranges(double* base,
                              const std::pair<int64_t, int64_t>* ranges,
                              size_t n) noexcept {
  for (size_t i = 0; i < n; ++i)
    poison_doubles_unchecked(
        base + ranges[i].first,
        static_cast<size_t>(ranges[i].second - ranges[i].first));
}

inline void poison_grad_if_safe(double* dst, const double* src,
                                size_t n) noexcept {
  if (dst && !poison_ranges_overlap(dst, n, src, n)) poison_doubles(dst, n);
}

void InterpRunner::poison_working_vals() noexcept {
  if (!poison_scratch_enabled()) return;
  poison_val_ranges(vals_.get(), poison_vals_ranges_.data(),
                    poison_vals_ranges_.size());
}

void InterpRunner::poison_all_adj() noexcept {
  if (!poison_scratch_enabled()) return;
  poison_doubles_unchecked(adj_.data(), adj_.size());
}
#endif

namespace {
inline int64_t sum_value_sizes(const Module& m,
                               const std::vector<ValueId>& vs) noexcept {
  int64_t n = 0;
  for (ValueId v : vs) n += m.type(v).storage_doubles();
  return n;
}
inline uint32_t primary_fn_of(const AdResult& ad, uint32_t lp_fn,
                              uint32_t wa_fn) noexcept {
  return ad.fwdbwd_fn != kNone ? ad.fwdbwd_fn
         : ad.fwd_fn != kNone  ? ad.fwd_fn
         : lp_fn != kNone      ? lp_fn
                               : wa_fn;
}
}  // namespace

int64_t InterpRunner::n_params() const {
  return sum_value_sizes(
      m_, m_.functions[primary_fn_of(ad_, lp_fn_, wa_fn_)].params);
}

int64_t InterpRunner::n_results() const {
  return sum_value_sizes(
      m_, m_.functions[primary_fn_of(ad_, lp_fn_, wa_fn_)].results);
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
  udf_pool_.reset_all();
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

inline void load_cell_ranges(double* vals, const CellAt* cells, size_t n,
                             const double* src) noexcept {
  for (size_t i = 0; i < n; ++i) {
    const CellAt p = cells[i];
    copy_values(vals + p.off, src, p.len);
    src += p.len;
  }
}

template <bool Negate = false>
inline void store_cell_ranges(double* dst, const double* adj,
                              const CellAt* cells, size_t n,
                              bool zero_missing = true) noexcept {
  for (size_t i = 0; i < n; ++i) {
    const CellAt p = cells[i];
    if (p.off >= 0) {
      if constexpr (Negate) {
        for (int64_t k = 0; k < p.len; ++k) dst[k] = -adj[p.off + k];
      } else {
        copy_values(dst, adj + p.off, p.len);
      }
    } else if (zero_missing) {
      for (int64_t k = 0; k < p.len; ++k) dst[k] = Negate ? -0.0 : 0.0;
    }
    dst += p.len;
  }
}

inline void add_seed_cells(double* adj, const CellAt* cells, size_t n,
                           const double* seeds) noexcept {
  for (size_t i = 0; i < n; ++i) {
    const CellAt r = cells[i];
    if (r.off >= 0) {
      double* c = adj + r.off;
      for (int64_t k = 0; k < r.len; ++k) c[k] += seeds[k];
    }
    seeds += r.len;
  }
}

inline void copy_cell_vals(double* dst, const double* vals, const CellAt* cells,
                           size_t n) noexcept {
  store_cell_ranges(dst, vals, cells, n, false);
}

inline void load_cell_ptrs(double* vals, const CellAt* cells, size_t n,
                           const double* const* ptrs) noexcept {
  for (size_t i = 0; i < n; ++i)
    copy_values(vals + cells[i].off, ptrs[i], cells[i].len);
}

inline void copy_fn_results(const Module& m, uint32_t fn, const double* vals,
                            double* out) noexcept {
  for (ValueId r : m.functions[fn].results) {
    if (m.type(r).is_dyn()) {
      const DynBuf b = load_dyn_buf(vals + m.val_offset[r.v]);
      const int64_t len = b.len();
      if (len > 0) std::memcpy(out, b.cdata(), (size_t)len * sizeof(double));
      out += len;
    } else {
      const int64_t len = m.type(r).size();
      std::memcpy(out, vals + m.val_offset[r.v], (size_t)len * sizeof(double));
      out += len;
    }
  }
}

}  // namespace

// Runs fn through direct_'s entry `entry` when its code is current, and
// through run_or_throw otherwise. A fork leaves direct_'s entries stale:
// run_or_throw installs the code again, and direct_ takes the new entries.
#define STANLI_RUN_DIRECT(entry, fn)                                   \
  do {                                                                 \
    if (direct_ && JitRunner::current(direct_)) {                      \
      if (stanli::call_jit(direct_.entry, &frame_, direct_.base) != 0) \
        throw_failure();                                               \
    } else if (direct_) {                                              \
      direct_ = JitDirect();                                           \
      update_fast_grad();                                              \
      update_fast_callback();                                          \
      run_or_throw(fn);                                                \
      direct_ = ad_.fwdbwd_fn != kNone                                 \
                    ? jit_->direct(ad_.fwdbwd_fn, kNone, lp_fn_)       \
                    : jit_->direct(ad_.fwd_fn, ad_.bwd_fn, lp_fn_);    \
      update_fast_grad();                                              \
      update_fast_callback();                                          \
    } else {                                                           \
      run_or_throw(fn);                                                \
    }                                                                  \
  } while (0)

void InterpRunner::load_params(const Function& fn, const double* params) {
  for (ValueId p : fn.params) {
    const int64_t len = m_.type(p).size();
    copy_values(vals_.get() + m_.val_offset[p.v], params, len);
    params += len;
  }
}

namespace {

#ifdef STANLI_HAS_JIT
inline bool fast_exec_current(const void* exec, const IrFrame* frame,
                              const double* expected_data) noexcept {
  return exec != nullptr &&
         cppjit::is_current(*static_cast<const cppjit::ExecMem*>(exec)) &&
         frame->data == expected_data;
}

inline void prepare_fast_frame(IrFrame* f, EvalState* ev, int32_t mode,
                               bool values_only, bool reset_tape,
                               double lp_adj) noexcept {
  f->reverse_ready = false;
  if (f->exception) [[unlikely]]
    f->exception = nullptr;
  ev->values_only = values_only;
  ev->no_reverse = values_only;
  ev->wa_rng = nullptr;
  if (reset_tape) {
    f->tape.reset();
    f->lp = 0.0;
    f->lp_adj = lp_adj;
    f->mode = mode;
  }
}
#endif

struct FastStateBase {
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
#ifdef STANLI_HAVE_POISON_SCRATCH
  size_t n_adj = 0;
  size_t n_total_params = 0;
  const std::pair<int64_t, int64_t>* poison_vals = nullptr;
  size_t n_poison_vals = 0;
#endif
  const CellAt* param_vals = nullptr;
  size_t n_param_vals = 0;
  const CellAt* param_cells = nullptr;
  size_t n_param_cells = 0;

  void bind_common(IrFrame* f, EvalState* e, const JitDirect& d,
                   double* vals_buf, const std::vector<double>& adj_buf,
                   int64_t adj_zero_count, const std::vector<CellAt>& pv,
                   const std::vector<CellAt>& pc) noexcept {
    frame = f;
    eval = e;
    base = d.base;
    expected_data = f->data;
    vals = vals_buf;
    adj = const_cast<double*>(adj_buf.data());
    adj_zero = static_cast<size_t>(adj_zero_count);
    param_vals = pv.data();
    n_param_vals = pv.size();
    param_cells = pc.data();
    n_param_cells = pc.size();
  }

#ifdef STANLI_HAVE_POISON_SCRATCH
  void bind_poison(
      size_t n_adj_in, size_t n_params_in,
      const std::vector<std::pair<int64_t, int64_t>>& pv) noexcept {
    n_adj = n_adj_in;
    n_total_params = n_params_in;
    poison_vals = pv.data();
    n_poison_vals = pv.size();
  }
#endif

#ifdef STANLI_HAS_JIT
  static inline bool current(const FastStateBase& s) noexcept {
    return fast_exec_current(s.exec, s.frame, s.expected_data);
  }
#ifdef STANLI_HAVE_POISON_SCRATCH
  static inline void poison_vals_if_on(const FastStateBase& s) noexcept {
    if (poison_scratch_enabled())
      poison_val_ranges(s.vals, s.poison_vals, s.n_poison_vals);
  }
  static inline void poison_adj_if_on(const FastStateBase& s) noexcept {
    if (poison_scratch_enabled()) poison_doubles_unchecked(s.adj, s.n_adj);
  }
  static inline void poison_grad_if_on(const FastStateBase& s, const double* q,
                                       double* lp_out, double* grad_out,
                                       size_t n) noexcept {
    if (lp_out) poison_double(*lp_out);
    poison_grad_if_safe(grad_out, q, n);
  }
#endif
#endif
};

}  // namespace

struct InterpRunner::FastGradState : FastStateBase {
  static constexpr size_t kMaxInlineScalars = 16;

  size_t n_scalar = 0;
  int64_t val_offs[kMaxInlineScalars]{};
  int64_t adj_offs[kMaxInlineScalars]{};
  FastGradFn fn;

#ifdef STANLI_HAS_JIT
  static inline void prepare(const FastGradState& s) noexcept {
    prepare_fast_frame(s.frame, s.eval, 0, false, true, 1.0);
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
#ifdef STANLI_HAVE_POISON_SCRATCH
    poison_vals_if_on(s);
    poison_adj_if_on(s);
    poison_grad_if_on(s, q, lp_out, grad_out, n);
#endif
    for (size_t i = 0; i < n; ++i) vals[s.val_offs[i]] = q[i];
    zero_values(adj, s.adj_zero);
    if (stanli::call_jit(s.fwd, s.frame, s.base) != 0) [[unlikely]]
      return 1;
    for (size_t i = 0; i < n; ++i)
      grad_out[i] = Negate ? -adj[s.adj_offs[i]] : adj[s.adj_offs[i]];
    *lp_out = Negate ? -s.frame->lp : s.frame->lp;
    return 0;
  }

  template <bool Negate, bool Split>
  static int32_t eval_full(void* ctx, const double* q, double* lp_out,
                           double* grad_out) noexcept {
    const auto& s = *static_cast<const FastGradState*>(ctx);
    if (!current(s)) [[unlikely]]
      return -1;
    prepare(s);
#ifdef STANLI_HAVE_POISON_SCRATCH
    poison_vals_if_on(s);
    if constexpr (!Split) poison_adj_if_on(s);
    poison_grad_if_on(s, q, lp_out, grad_out, s.n_total_params);
#endif
    load_cell_ranges(s.vals, s.param_vals, s.n_param_vals, q);
    if constexpr (!Split) zero_values(s.adj, s.adj_zero);
    if (stanli::call_jit(s.fwd, s.frame, s.base) != 0) [[unlikely]]
      return 1;
    if constexpr (Split) {
#ifdef STANLI_HAVE_POISON_SCRATCH
      poison_adj_if_on(s);
#endif
      zero_values(s.adj, s.adj_zero);
      s.frame->lp_adj = 1.0;
      s.frame->mode = 0;
      if (stanli::call_jit(s.bwd, s.frame, s.base) != 0) [[unlikely]]
        return 1;
    }
    store_cell_ranges<Negate>(grad_out, s.adj, s.param_cells, s.n_param_cells);
    *lp_out = Negate ? -s.frame->lp : s.frame->lp;
    return 0;
  }
#endif
};

void InterpRunner::update_fast_grad() {
  if (fast_grad_) *fast_grad_ = FastGradState{};
#ifdef STANLI_HAS_JIT
  if (!direct_ || !jit_ || frame_.state_stacks || frame_.multi_sweep ||
      (prefill_ && frame_.data != prefill_->data) ||
      (ad_.fwdbwd_fn == kNone &&
       (ad_.fwd_fn == kNone || ad_.bwd_fn == kNone || !direct_.bwd)) ||
      !JitRunner::current(direct_))
    return;
  if (!fast_grad_) fast_grad_ = std::make_shared<FastGradState>();
  FastGradState* s = fast_grad_.get();
  s->bind_common(&frame_, &eval_, direct_, vals_.get(), adj_, adj_zero_,
                 param_vals_, param_cells_);
  s->fwd = direct_.fwd;
  s->bwd = ad_.fwdbwd_fn != kNone ? nullptr : direct_.bwd;
#ifdef STANLI_HAVE_POISON_SCRATCH
  s->bind_poison(adj_.size(), static_cast<size_t>(n_total_params_),
                 poison_vals_ranges_);
#endif
  if (ad_.fwdbwd_fn != kNone) {
    bool scalar_ok = param_vals_.size() == param_cells_.size() &&
                     param_vals_.size() <= FastGradState::kMaxInlineScalars;
    for (size_t i = 0; scalar_ok && i < param_vals_.size(); ++i)
      scalar_ok = param_vals_[i].len == 1 && param_cells_[i].len == 1 &&
                  param_cells_[i].off >= 0;
    if (scalar_ok) {
      s->n_scalar = param_vals_.size();
      for (size_t i = 0; i < s->n_scalar; ++i) {
        s->val_offs[i] = param_vals_[i].off;
        s->adj_offs[i] = param_cells_[i].off;
      }
      s->fn = {&FastGradState::joint_scalar<false>,
               &FastGradState::joint_scalar<true>, s};
    } else {
      s->fn = {&FastGradState::eval_full<false, false>,
               &FastGradState::eval_full<true, false>, s};
    }
  } else {
    s->fn = {&FastGradState::eval_full<false, true>,
             &FastGradState::eval_full<true, true>, s};
  }
  s->exec = direct_.exec;
#endif
}

FastGradFn InterpRunner::fast_grad() const noexcept {
  return fast_grad_ ? fast_grad_->fn : FastGradFn{};
}

struct InterpRunner::FastCallbackState : FastStateBase {
  InterpRunner* owner = nullptr;
  JitDirect::EntryFn plain = nullptr;
  JitDirect::JacobianFn jac = nullptr;
  const CellAt* result_cells = nullptr;
  size_t n_result_cells = 0;
  const CellAt* plain_param_vals = nullptr;
  size_t n_plain_param_vals = 0;
  const CellAt* plain_result_vals = nullptr;
  size_t n_plain_result_vals = 0;
  FastCallbackFn fn;

#ifdef STANLI_HAS_JIT
  static bool call_values(void* ctx, const double* const* inputs,
                          size_t n_inputs, double* out) {
    const auto& s = *static_cast<const FastCallbackState*>(ctx);
    if (!current(s)) [[unlikely]]
      return false;
    IrFrame* frame = s.frame;
    prepare_fast_frame(frame, s.eval, 1, true, true, 0.0);
    double* vals = s.vals;
#ifdef STANLI_HAVE_POISON_SCRATCH
    poison_vals_if_on(s);
#endif
    load_cell_ptrs(vals, s.plain_param_vals,
                   std::min(s.n_plain_param_vals, n_inputs), inputs);
    const int32_t rc = stanli::call_jit(s.plain, frame, s.base);
    frame->tape.reset();
    if (rc != 0) [[unlikely]]
      s.owner->rethrow_failure();
    if (out)
      copy_cell_vals(out, vals, s.plain_result_vals, s.n_plain_result_vals);
    return true;
  }

  static bool call_jac(void* ctx, const JacobianIo& io) {
    const auto& s = *static_cast<const FastCallbackState*>(ctx);
    if (!current(s)) [[unlikely]]
      return false;
    prepare_fast_frame(s.frame, s.eval, 0, false, false, 0.0);
#ifdef STANLI_HAVE_POISON_SCRATCH
    poison_vals_if_on(s);
    poison_adj_if_on(s);
#endif
    if (stanli::call_jit(s.jac, s.frame, s.base, &io) != 0) [[unlikely]]
      s.owner->rethrow_failure();
    return true;
  }

  static bool call_vjp(void* ctx, const double* const* inputs,
                       const double* seeds, double* grad, bool reuse_fwd) {
    const auto& s = *static_cast<const FastCallbackState*>(ctx);
    if (!current(s)) [[unlikely]]
      return false;
    IrFrame* frame = s.frame;
    prepare_fast_frame(frame, s.eval, 0, false, !reuse_fwd, 0.0);
    if (!reuse_fwd) {
#ifdef STANLI_HAVE_POISON_SCRATCH
      poison_vals_if_on(s);
#endif
      load_cell_ptrs(s.vals, s.param_vals, s.n_param_vals, inputs);
      if (stanli::call_jit(s.fwd, frame, s.base) != 0) [[unlikely]]
        s.owner->rethrow_failure();
    }
#ifdef STANLI_HAVE_POISON_SCRATCH
    poison_adj_if_on(s);
#endif
    zero_values(s.adj, s.adj_zero);
    frame->tape.rewind_cursors();
    frame->lp_adj = 0.0;
    frame->mode = 0;
    add_seed_cells(s.adj, s.result_cells, s.n_result_cells, seeds);
#ifdef STANLI_HAVE_POISON_SCRATCH
    if (grad) poison_doubles(grad, s.n_total_params);
#endif
    if (stanli::call_jit(s.bwd, frame, s.base) != 0) [[unlikely]]
      s.owner->rethrow_failure();
    store_cell_ranges(grad, s.adj, s.param_cells, s.n_param_cells);
    return true;
  }
#endif
};

void InterpRunner::update_fast_callback() {
  if (fast_cb_) *fast_cb_ = FastCallbackState{};
#ifdef STANLI_HAS_JIT
  if (!direct_ || !jit_ || frame_.state_stacks ||
      (prefill_ && frame_.data != prefill_->data) ||
      !JitRunner::current(direct_))
    return;
  const bool has_ad = ad_.fwdbwd_fn == kNone && ad_.fwd_fn != kNone &&
                      ad_.bwd_fn != kNone && direct_.bwd != nullptr;
  const bool has_plain = lp_fn_ != kNone && direct_.plain != nullptr;
  if (!has_ad && !has_plain) return;
  if (!fast_cb_) fast_cb_ = std::make_shared<FastCallbackState>();
  FastCallbackState* s = fast_cb_.get();
  s->owner = this;
  s->bind_common(&frame_, &eval_, direct_, vals_.get(), adj_, adj_zero_,
                 param_vals_, param_cells_);
  s->fn.ctx = s;
#ifdef STANLI_HAVE_POISON_SCRATCH
  s->bind_poison(adj_.size(), static_cast<size_t>(n_total_params_),
                 poison_vals_ranges_);
#endif
  if (has_ad) {
    s->fwd = direct_.fwd;
    s->bwd = direct_.bwd;
    s->jac = direct_.jac;
    s->result_cells = result_cells_.data();
    s->n_result_cells = result_cells_.size();
    s->fn.vjp_fn = &FastCallbackState::call_vjp;
    if (direct_.jac) s->fn.jac_fn = &FastCallbackState::call_jac;
  }
  if (has_plain) {
    s->plain = direct_.plain;
    s->plain_param_vals = plain_param_vals_.data();
    s->n_plain_param_vals = plain_param_vals_.size();
    s->plain_result_vals = plain_result_vals_.data();
    s->n_plain_result_vals = plain_result_vals_.size();
    s->fn.values_fn = &FastCallbackState::call_values;
  }
  s->exec = direct_.exec;
#endif
}

FastCallbackFn InterpRunner::fast_callback() const noexcept {
  if (!fast_cb_ || (prefill_ && frame_.data != prefill_->data))
    return FastCallbackFn{};
  return fast_cb_->fn;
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
  update_fast_callback();
}

void InterpRunner::set_values_jit(std::shared_ptr<const JitRunner> code) {
  values_jit_ = std::move(code);
  if (values_jit_) JitRunner::bind_sites(m_, frame_);
}

void InterpRunner::throw_failure() {
  frame_.reverse_ready = false;
  sites_.reset_state_stacks();
  udf_pool_.reset_all();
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
      cache->block_plans.resize(m_.functions.size());
      vm_cache_ = std::move(cache);
    }
    status = run_direct_function(m_, fn, frame_, skips, vm_cache_->scratch,
                                 &vm_cache_->block_plans[fn]);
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
#ifdef STANLI_HAVE_POISON_SCRATCH
    poison_working_vals();
    poison_all_adj();
#endif
    load_cell_ranges(vals_.get(), param_vals_.data(), param_vals_.size(),
                     params);
    zero_values(adj_.data(), (size_t)adj_zero_);
    frame_.lp_adj = 1.0;
    STANLI_RUN_DIRECT(fwd, ad_.fwdbwd_fn);
    frame_.reverse_ready = true;
    return frame_.lp;
  }
  prepare(0, false);
#ifdef STANLI_HAVE_POISON_SCRATCH
  poison_working_vals();
#endif
  if (ad_.bwd_fn != kNone) {
    // param_vals_ holds the forward's parameters (the constructor's).
    load_cell_ranges(vals_.get(), param_vals_.data(), param_vals_.size(),
                     params);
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
#ifdef STANLI_HAVE_POISON_SCRATCH
  poison_working_vals();
  poison_all_adj();
  poison_grad_if_safe(grad, params, static_cast<size_t>(n_total_params_));
#endif
  load_cell_ranges(vals_.get(), param_vals_.data(), param_vals_.size(), params);
  zero_values(adj_.data(), (size_t)adj_zero_);
  frame_.lp_adj = lp_adj;
  STANLI_RUN_DIRECT(fwd, ad_.fwdbwd_fn);
  store_cell_ranges(grad, adj_.data(), param_cells_.data(),
                    param_cells_.size());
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
#ifdef STANLI_HAVE_POISON_SCRATCH
    poison_working_vals();
#endif
    load_cell_ranges(vals_.get(), param_vals_.data(), param_vals_.size(),
                     params);
  } else {
    vals_[param_vals_[0].off] = params[0];
    vals_[param_vals_[1].off] = params[1];
  }
  const bool use_skip = skip_prefix && prefix_covered_by_params_;
#ifdef STANLI_HAVE_POISON_SCRATCH
  if (poison_scratch_enabled()) {
    const size_t start = use_skip ? static_cast<size_t>(az_prefix_) : 0;
    if (start < adj_.size())
      poison_doubles_unchecked(adj_.data() + start, adj_.size() - start);
  }
#endif
  zero_values(adj_.data(), (size_t)adj_zero_);
  frame_.lp_adj = 1.0;
  struct SkipGuard {
    int32_t& flag;
    ~SkipGuard() { flag = 0; }
  };
  frame_.skip_adj_zero_prefix = use_skip ? 1 : 0;
  SkipGuard skip_guard{frame_.skip_adj_zero_prefix};
  STANLI_RUN_DIRECT(fwd, ad_.fwdbwd_fn);
  const bool clear_src = prefix_covered_by_params_ && prefix_clean_out;
  for (size_t i = 0; i < n_dsts; ++i) {
    const CellAt& p = param_cells_[i];
    if (p.off < 0) continue;
    double* src = adj_.data() + p.off;
    double* dst = dst_ptrs[i];
    if (dst) {
      for (int64_t k = 0; k < p.len; ++k) {
        dst[k] += src[k];
        if (clear_src) src[k] = 0.0;
      }
    } else if (clear_src && p.off < az_prefix_) {
      zero_values(src, (size_t)std::min<int64_t>(p.len, az_prefix_ - p.off));
    }
  }
  if (prefix_clean_out) *prefix_clean_out = clear_src;
  *lp_out = frame_.lp;
  return true;
}

void InterpRunner::run_backward(const double* seeds, double lp_adj,
                                double* grad, bool continue_params) {
  if (!frame_.reverse_ready)
    throw std::logic_error(
        "StanLIR: a reverse sweep needs a successful forward first");
  if (ad_.fwdbwd_fn != kNone) {
    if (seeds || continue_params)
      throw std::logic_error(
          "StanLIR: joint FwdBwd does not support seeded or continued reverse");
    frame_.reverse_ready = false;
    (void)gradient(last_params_.data(), lp_adj, grad);
    return;
  }
#ifdef STANLI_HAVE_POISON_SCRATCH
  poison_all_adj();
#endif
  zero_values(adj_.data(), (size_t)adj_zero_);
  rewind_frame_for_sweep(frame_, sites_);
  frame_.lp_adj = lp_adj;
  frame_.mode = 0;
  // adj_ is zero here, so each seed adds to its cell: a cell that several
  // parameters or results share gets their sum, in this order.
  if (continue_params)
    add_seed_cells(adj_.data(), param_cells_.data(), param_cells_.size(), grad);
  if (seeds)
    add_seed_cells(adj_.data(), result_cells_.data(), result_cells_.size(),
                   seeds);
#ifdef STANLI_HAVE_POISON_SCRATCH
  if (!continue_params && grad)
    poison_doubles(grad, static_cast<size_t>(n_total_params_));
#endif
  STANLI_RUN_DIRECT(bwd, ad_.bwd_fn);
  store_cell_ranges(grad, adj_.data(), param_cells_.data(), param_cells_.size(),
                    !continue_params);
}

void InterpRunner::callback_jacobian(const JacobianIo& io) {
  if (ad_.bwd_fn == kNone)
    throw std::logic_error("StanLIR: the program has no reverse function");
  // One fork check for the whole Jacobian.
  bool native = direct_ && JitRunner::current(direct_);
  if (native && direct_.jac) {
    // The entry loads the inputs and sets the tape, lp, lp_adj and mode.
    prepare_eval(0, false);
#ifdef STANLI_HAVE_POISON_SCRATCH
    poison_working_vals();
    poison_all_adj();
#endif
    if (stanli::call_jit(direct_.jac, &frame_, direct_.base, &io) != 0)
      throw_failure();
    frame_.reverse_ready = true;
    return;
  }
  prepare(0, false);
#ifdef STANLI_HAVE_POISON_SCRATCH
  poison_working_vals();
#endif
  load_cell_ptrs(vals_.get(), param_vals_.data(), param_vals_.size(),
                 io.inputs);
  if (native) {
    if (stanli::call_jit(direct_.fwd, &frame_, direct_.base) != 0)
      throw_failure();
  } else if (direct_) {
    direct_ = JitDirect();
    update_fast_callback();
    run_or_throw(ad_.fwd_fn);
    direct_ = jit_->direct(ad_.fwd_fn, ad_.bwd_fn, lp_fn_);
    update_fast_callback();
    native = direct_ && JitRunner::current(direct_);
  } else {
    run_or_throw(ad_.fwd_fn);
  }
  frame_.reverse_ready = true;
  if (double* out = io.results)
    copy_cell_vals(out, vals_.get(), result_vals_.data(), result_vals_.size());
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
#ifdef STANLI_HAVE_POISON_SCRATCH
      poison_all_adj();
#endif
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
      rewind_frame_for_sweep(frame_, sites_);
      frame_.lp_adj = 0.0;
      frame_.mode = 0;
      if (r.off >= 0) adj[r.off + k] = 1.0;
      const bool ok =
          native ? (stanli::call_jit(direct_.bwd, &frame_, direct_.base) == 0)
                 : (run_or_throw(ad_.bwd_fn), true);
      if (!ok) throw_failure();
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
    copy_cell_vals(out, vals_.get(), result_vals_.data(), result_vals_.size());
    return;
  }
  copy_fn_results(m_, fn, vals_.get(), out);
}

double InterpRunner::forward_double(const double* params, WaRng* rng) {
  const uint32_t fn = lp_fn_ != kNone          ? lp_fn_
                      : ad_.fwdbwd_fn != kNone ? ad_.fwdbwd_fn
                                               : ad_.fwd_fn;
  prepare(1, true);
#ifdef STANLI_HAVE_POISON_SCRATCH
  poison_working_vals();
#endif
  eval_.wa_rng = rng;
  load_params(m_.functions[fn], params);
  run_or_throw(fn);
  frame_.tape.reset();
  sites_.reset_state_stacks();
  udf_pool_.reset_all();
  return frame_.lp;
}

void InterpRunner::write_array(const double* params, double* out, WaRng* rng) {
  if (wa_fn_ == kNone)
    throw std::logic_error("StanLIR: no write_array function");
  prepare(2, true);
  eval_.wa_rng = rng;
  const Function& fn = m_.functions[wa_fn_];
#ifdef STANLI_HAVE_POISON_SCRATCH
  poison_working_vals();
  if (out && !wa_has_dyn_) {
    const size_t wa_n_results =
        static_cast<size_t>(sum_value_sizes(m_, fn.results));
    const size_t wa_n_params =
        static_cast<size_t>(sum_value_sizes(m_, fn.params));
    if (!poison_ranges_overlap(out, wa_n_results, params, wa_n_params))
      poison_doubles(out, wa_n_results);
  }
#endif
  load_params(fn, params);
  run_or_throw(wa_fn_);
  copy_fn_results(m_, wa_fn_, vals_.get(), out);
  frame_.tape.reset();
  sites_.reset_state_stacks();
  udf_pool_.reset_all();
}

void InterpRunner::callback_forward(const double* params, double* results) {
  forward(params);
  copy_fn_results(m_, ad_.fwd_fn, vals_.get(), results);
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
    if (const auto fp =
            stanli::jit_tier1::dispatch_op<stanli::jit_tier1::BulkAddAdjFn>(
                stanli::jit_tier1::Op::bulk_add_adj)) {
      stanli::call_jit(fp, dst, src, n);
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
